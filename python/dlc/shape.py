"""Shape inference over the DLC graph IR.

A DLC records the shape of every tensor, so onnx2dlc has to work them out: ONNX
models normally carry shapes only for the graph inputs and outputs.  Inference
runs on the DLC side rather than the ONNX side because the op set is smaller and
already in one layout, which keeps the rules short.

Everything here is NHWC, the layout SNPE uses.
"""

from .model import Tensor


class ShapeError(Exception):
    pass


def _broadcast(a, b):
    if a is None or b is None:
        return None
    n = max(len(a), len(b))
    a = [1] * (n - len(a)) + list(a)
    b = [1] * (n - len(b)) + list(b)
    out = []
    for x, y in zip(a, b):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            raise ShapeError('cannot broadcast %s with %s' % (a, b))
    return out


def _spatial(size, kernel, stride, dilation, pad_before, pad_after):
    eff = dilation * (kernel - 1) + 1
    return (size + pad_before + pad_after - eff) // stride + 1


def _conv_out(node, shape, weight_shape, transposed=False):
    if shape is None or len(shape) != 4 or weight_shape is None:
        return None
    n, h, w, _ = shape
    kh, kw = weight_shape[0], weight_shape[1]
    cout = weight_shape[3]
    stride = node.ints('stride', [1, 1])
    dil = node.ints('dilation', [1, 1])
    pad = node.ints('pad_amount', [0, 0, 0, 0])
    if transposed:
        oh = (h - 1) * stride[0] - pad[0] - pad[1] + dil[0] * (kh - 1) + 1
        ow = (w - 1) * stride[1] - pad[2] - pad[3] + dil[1] * (kw - 1) + 1
        cout = weight_shape[2] * max(1, node.attr('group', 1))
    else:
        oh = _spatial(h, kh, stride[0], dil[0], pad[0], pad[1])
        ow = _spatial(w, kw, stride[1], dil[1], pad[2], pad[3])
    return [n, oh, ow, cout]


def _resolve_reshape(target, total):
    out = list(target)
    neg = [i for i, d in enumerate(out) if d < 0]
    known = 1
    for d in out:
        if d > 0:
            known *= d
    if neg:
        if len(neg) > 1:
            raise ShapeError('reshape has more than one free dimension')
        out[neg[0]] = total // known if known else 0
    return out


def _axis(node, shape, default=0):
    """ONNX allows a negative axis; resolve it against the rank."""
    axis = int(node.attr('axis', default))
    if axis < 0 and shape:
        axis += len(shape)
    return axis


def infer_node(node, ins):
    """Shapes of one node's outputs given its input shapes, or None each."""
    t = node.type
    out = None

    if t in ('Conv2d', 'Convolutional', 'DepthWiseConv2d'):
        w = ins[1] if len(ins) > 1 else None
        out = [_conv_out(node, ins[0], w)]
    elif t in ('TransposeConv2d', 'Deconvolution'):
        w = ins[1] if len(ins) > 1 else None
        out = [_conv_out(node, ins[0], w, transposed=True)]
    elif t in ('Pool', 'Pooling', 'PoolMax2d', 'PoolAvg2d'):
        s = ins[0]
        if s and len(s) == 4:
            k = node.ints('filter_size', [1, 1])
            st = node.ints('stride', [1, 1])
            pad = node.ints('pad_amount', [0, 0, 0, 0])
            out = [[s[0],
                    _spatial(s[1], k[0], st[0], 1, pad[0], pad[1]),
                    _spatial(s[2], k[1], st[1], 1, pad[2], pad[3]),
                    s[3]]]
    elif t in ('Neuron', 'Relu', 'ReLU', 'Sigmoid', 'SoftMax', 'Softmax',
               'Prelu', 'Batchnorm', 'BatchNorm', 'Eltwise_Unary', 'Cast',
               'Dropout', 'Lrn', 'InstanceNorm', 'LayerNorm'):
        out = [ins[0]]
    elif t == 'Eltwise_Binary':
        acc = ins[0]
        for other in ins[1:]:
            acc = _broadcast(acc, other)
        out = [acc]
    elif t == 'Concat':
        axis = _axis(node, ins[0])
        if all(s is not None for s in ins) and ins:
            acc = list(ins[0])
            acc[axis] = sum(s[axis] for s in ins)
            out = [acc]
    elif t == 'Split':
        axis = _axis(node, ins[0])
        cuts = node.ints('split_index', []) or []
        s = ins[0]
        if s is not None:
            bounds = [0] + list(cuts) + [s[axis]]
            out = []
            for i in range(len(node.outputs)):
                piece = list(s)
                piece[axis] = bounds[i + 1] - bounds[i]
                out.append(piece)
    elif t == 'Reshape':
        target = node.ints('shape')
        if target is not None and ins[0] is not None:
            total = 1
            for d in ins[0]:
                total *= d
            out = [_resolve_reshape(target, total)]
    elif t in ('Transpose', 'Permute'):
        perm = node.ints('perm', [])
        if ins[0] is not None and perm:
            out = [[ins[0][i] for i in perm]]
    elif t == 'StridedSlice':
        ranges = node.ints('ranges', []) or []
        s = ins[0]
        if s is not None and len(ranges) == 3 * len(s):
            piece = []
            for i in range(len(s)):
                b, e, st = ranges[3 * i], ranges[3 * i + 1], ranges[3 * i + 2]
                st = st or 1
                piece.append(max(0, (e - b + st - 1) // st))
            out = [piece]
    elif t in ('ResizeNearestNeighbor', 'ResizeBilinear', 'Resize'):
        s = ins[0]
        sh = float(node.attr('scale_height', 0.0) or 0.0)
        sw = float(node.attr('scale_width', 0.0) or 0.0)
        if s is not None and len(s) == 4 and sh and sw:
            out = [[s[0], int(round(s[1] * sh)), int(round(s[2] * sw)),
                    s[3]]]
    elif t == 'FullyConnected':
        w = ins[1] if len(ins) > 1 else None
        if ins[0] is not None and w is not None:
            out = [[ins[0][0], w[0]]]
    elif t == 'MatMul':
        a, bshape = ins[0], ins[1] if len(ins) > 1 else None
        if a is not None and bshape is not None:
            out = [list(a[:-1]) + [bshape[-1]]]
    elif t == 'Gather':
        axis = _axis(node, ins[0])
        data, idx = ins[0], ins[1] if len(ins) > 1 else None
        if data is not None and idx is not None:
            out = [list(data[:axis]) + list(idx) + list(data[axis + 1:])]
    elif t == 'Pad':
        pads = node.ints('pad_amount', []) or []
        s = ins[0]
        if s is not None and len(pads) == 2 * len(s):
            out = [[s[i] + pads[2 * i] + pads[2 * i + 1]
                    for i in range(len(s))]]
    elif t == 'Input':
        out = [ins[0]]

    if out is None:
        out = [None] * len(node.outputs)
    while len(out) < len(node.outputs):
        out.append(None)
    return out


def infer(graph, overwrite=False):
    """Fill in tensor shapes.  Returns the names it could not resolve."""
    shapes = {}
    for name, t in graph.tensors.items():
        if t.shape:
            shapes[name] = list(t.shape)

    unknown = []
    for node in graph.nodes:
        out = infer_node(node, [shapes.get(x) for x in node.inputs])
        for name, s in zip(node.outputs, out):
            if s is None:
                unknown.append(name)
                continue
            if overwrite or name not in shapes:
                shapes[name] = [int(d) for d in s]

    for name, s in shapes.items():
        t = graph.tensors.get(name)
        if t is None:
            t = Tensor(name)
            graph.tensors[name] = t
        if overwrite or not t.shape:
            t.shape = list(s)
    return [n for n in unknown if not graph.tensors.get(n, Tensor(n)).shape]
