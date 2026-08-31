"""DLC graph IR -> ONNX.

Two things make this more than a rename table.

Layout.  SNPE keeps activations in NHWC and convolution weights in HWIO, while
ONNX wants NCHW and OIHW.  Rather than trying to rewrite every axis attribute in
the graph, the spatial ops are wrapped in Transpose pairs and the redundant ones
are folded away afterwards.  That is always correct and, once folded, produces a
graph with transposes only where the original model genuinely changed layout.

Fusion.  snpe-onnx-to-dlc folds batch norm into convolution and rewrites
activations into a single Neuron op, so the result is numerically equivalent to
the original ONNX but not structurally identical to it.  Nothing can undo that;
the weights simply no longer exist separately.
"""

import struct

from . import onnx_proto as op
from . import schema
from .model import Tensor

NHWC_TO_NCHW = [0, 3, 1, 2]
NCHW_TO_NHWC = [0, 2, 3, 1]


class ConvertError(Exception):
    pass


def _permute(perm, seq):
    return [seq[i] for i in perm]


def _transpose_bytes(raw, shape, perm, itemsize):
    """Transpose a packed C-order buffer without numpy."""
    n = 1
    for d in shape:
        n *= d
    out = bytearray(n * itemsize)
    dst_shape = _permute(perm, shape)
    src_stride = [0] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        src_stride[i] = acc
        acc *= shape[i]
    # walk the destination in order, computing the matching source offset
    idx = [0] * len(dst_shape)
    for pos in range(n):
        src = 0
        for d, i in enumerate(idx):
            src += i * src_stride[perm[d]]
        out[pos * itemsize:(pos + 1) * itemsize] = \
            raw[src * itemsize:(src + 1) * itemsize]
        for d in range(len(dst_shape) - 1, -1, -1):
            idx[d] += 1
            if idx[d] < dst_shape[d]:
                break
            idx[d] = 0
    return bytes(out), dst_shape


_QFMT = {8: ('b', 'B', 1), 16: ('h', 'H', 2), 32: ('i', 'I', 4)}


def _dequantize(raw, dtype, quant, shape):
    """Fixed point -> float32 using the SNPE encoding real = (q + offset) * scale.

    Confirmed against models/sample.dlc and models/inception_v3_quantized.dlc,
    where feeding q = 0 and q = 255 through it reproduces the stored min and
    max exactly.  Bias tensors are qint32, not qint8, so the element width
    comes from the encoding rather than being assumed.
    """
    if quant is None:
        raise ConvertError('quantized tensor without an encoding')
    signed = dtype.startswith(('qint', 'int'))
    # the element width comes from the type name, not the encoding: a per axis
    # encoding leaves its bitwidth field at 8 even for a qint32 bias
    bits = (schema.dtype_size(dtype) or 1) * 8
    if bits not in _QFMT:
        raise ConvertError('unsupported quantized width %r' % bits)
    code = _QFMT[bits][0 if signed else 1]
    size = _QFMT[bits][2]
    n = len(raw) // size
    qs = struct.unpack_from('<%d%s' % (n, code), raw, 0)

    if quant.per_axis:
        axis = quant.axis if quant.axis is not None else 0
        inner = 1
        for d in shape[axis + 1:]:
            inner *= d
        chans = shape[axis] if axis < len(shape) else 1
        vals = []
        for i, q in enumerate(qs):
            c = (i // inner) % chans if inner and chans else 0
            s = quant.scales[c] if c < len(quant.scales) else 1.0
            z = quant.offsets[c] if quant.offsets and c < len(quant.offsets)                 else 0
            vals.append((q + z) * s)
    else:
        s = quant.scale or 1.0
        z = quant.offset or 0
        vals = [(q + z) * s for q in qs]
    return struct.pack('<%df' % len(vals), *vals)


class Builder:
    def __init__(self, graph, opset=13, dequantize=True):
        self.g = graph
        self.opset = opset
        self.dequantize = dequantize
        self.nodes = []          # dicts: op, inputs, outputs, name, attrs
        self.inits = {}          # name -> (dims, dtype, raw)
        self.used = set()
        self.counter = 0
        self.warnings = []

    # -- helpers ------------------------------------------------------------
    def fresh(self, stem):
        self.counter += 1
        return '%s__%d' % (stem, self.counter)

    def add(self, op_type, inputs, outputs, name=None, attrs=None):
        self.nodes.append({
            'op': op_type,
            'inputs': list(inputs),
            'outputs': list(outputs),
            'name': name or self.fresh(op_type.lower()),
            'attrs': list(attrs or []),
        })

    def const_i64(self, values, stem='const'):
        name = self.fresh(stem)
        raw = struct.pack('<%dq' % len(values), *[int(v) for v in values])
        self.inits[name] = ([len(values)], op.INT64, raw)
        return name

    def const_f32(self, values, stem='const'):
        name = self.fresh(stem)
        raw = struct.pack('<%df' % len(values), *[float(v) for v in values])
        self.inits[name] = ([len(values)], op.FLOAT, raw)
        return name

    def tensor_data(self, t):
        """Static tensor bytes, dequantized to float32 when asked."""
        raw = t.data
        dtype = t.dtype
        if raw is None:
            raise ConvertError('static tensor %r has no data' % t.name)
        if self.dequantize and (dtype.startswith(('qint', 'quint'))
                                or (t.quant is not None
                                    and dtype in ('uint8', 'int8'))):
            raw = _dequantize(raw, dtype, t.quant, t.shape)
            dtype = 'float32'
        return raw, dtype

    def initializer(self, t, shape=None, raw=None, dtype=None, name=None):
        name = name or t.name
        if name in self.inits:
            return name
        if raw is None:
            raw, dtype = self.tensor_data(t)
        dtype = dtype or t.dtype
        code = op.DTYPE_FROM_DLC.get(dtype)
        if code is None:
            raise ConvertError('no ONNX type for %r' % dtype)
        self.inits[name] = (list(shape if shape is not None else t.shape),
                            code, raw)
        return name

    def to_nchw(self, name, stem='pre'):
        out = self.fresh(stem + '_nchw')
        self.add('Transpose', [name], [out],
                 attrs=[('perm', NHWC_TO_NCHW, op.A_INTS)])
        return out

    def to_nhwc(self, name, stem='post'):
        out = self.fresh(stem + '_nhwc')
        self.add('Transpose', [name], [out],
                 attrs=[('perm', NCHW_TO_NHWC, op.A_INTS)])
        return out

    def shape_of(self, name):
        t = self.g.tensors.get(name)
        return t.shape if t else None


# ---------------------------------------------------------------------------
NEURON = {
    'Relu': ('Relu', None),
    'ReLU': ('Relu', None),
    'Sigmoid': ('Sigmoid', None),
    'Logistic': ('Sigmoid', None),
    'Tanh': ('Tanh', None),
    'Elu': ('Elu', None),
    'Gelu': ('Gelu', None),
    'Softplus': ('Softplus', None),
    'HardSwish': ('HardSwish', None),
    'Hswish': ('HardSwish', None),
    'RELU_MIN_MAX': ('Clip', 'minmax'),
    'ReluMinMax': ('Clip', 'minmax'),
    'Relu6': ('Clip', 'relu6'),
}

BINARY = {
    'ElementWiseAdd': 'Add',
    'ElementWiseSubtract': 'Sub',
    'ElementWiseMultiply': 'Mul',
    'ElementWiseDivide': 'Div',
    'ElementWiseMaximum': 'Max',
    'ElementWiseMinimum': 'Min',
    'ElementWisePower': 'Pow',
    'ElementWiseEqual': 'Equal',
    'ElementWiseGreater': 'Greater',
    'ElementWiseGreaterEqual': 'GreaterOrEqual',
    'ElementWiseLess': 'Less',
    'ElementWiseLessEqual': 'LessOrEqual',
    'ElementWiseNotEqual': 'Equal',
    'ElementWiseAnd': 'And',
    'ElementWiseOr': 'Or',
    'ElementWiseSelect': 'Where',
    'ElementWiseFloorDiv': 'Div',
    'ElementWiseMod': 'Mod',
}

UNARY = {
    'ElementWiseAbs': 'Abs',
    'ElementWiseCeil': 'Ceil',
    'ElementWiseExp': 'Exp',
    'ElementWiseFloor': 'Floor',
    'ElementWiseLog': 'Log',
    'ElementWiseNeg': 'Neg',
    'ElementWiseNot': 'Not',
    'ElementWiseRound': 'Round',
    'ElementWiseRsqrt': 'Rsqrt',
    'ElementWiseSin': 'Sin',
    'ElementWiseCos': 'Cos',
    'ElementWiseSqrt': 'Sqrt',
    'ElementWiseSquareRoot': 'Sqrt',
    'ElementWiseSign': 'Sign',
}

REDUCE = {
    'Max': 'ReduceMax',
    'Min': 'ReduceMin',
    'Sum': 'ReduceSum',
    'Mean': 'ReduceMean',
    'Prod': 'ReduceProd',
    'ReduceSum': 'ReduceSum',
    'ReduceMean': 'ReduceMean',
    'ReduceMax': 'ReduceMax',
    'ReduceMin': 'ReduceMin',
    'ReduceProd': 'ReduceProd',
}


def _pads(node, rank=2):
    """DLC pad_amount is [[before, after]] per spatial axis; ONNX wants all
    the befores then all the afters."""
    p = node.ints('pad_amount')
    if not p:
        return [0] * (2 * rank)
    before = [p[2 * i] for i in range(rank)]
    after = [p[2 * i + 1] for i in range(rank)]
    return before + after


def _conv(b, n, transposed=False):
    x = n.inputs[0]
    wname = n.inputs[1] if len(n.inputs) > 1 else None
    bname = n.inputs[2] if len(n.inputs) > 2 else None
    if wname is None:
        raise ConvertError('%s %r has no weights' % (n.type, n.name))
    w = b.g.tensors[wname]
    raw, dtype = b.tensor_data(w)
    size = op.DTYPE_FROM_DLC[dtype]
    itemsize = 4 if dtype in ('float32', 'int32', 'uint32') else \
        (2 if dtype in ('float16', 'int16', 'uint16') else 1)
    # HWIO -> OIHW (depthwise HWIM maps the same way and becomes group=C)
    perm = [3, 2, 0, 1]
    wraw, wshape = _transpose_bytes(raw, w.shape, perm, itemsize)
    wonnx = b.initializer(w, shape=wshape, raw=wraw, dtype=dtype,
                          name=w.name + '_oihw')

    inputs = [None, wonnx]
    if bname:
        inputs.append(b.initializer(b.g.tensors[bname]))

    group = n.attr('group', 1) or 1
    if n.type == 'DepthWiseConv2d':
        # SNPE stores [H, W, 1, C*mult]; ONNX needs group == input channels
        group = wshape[0] // max(1, wshape[1])
    attrs = [
        ('strides', n.ints('stride', [1, 1]), op.A_INTS),
        ('dilations', n.ints('dilation', [1, 1]), op.A_INTS),
        ('pads', _pads(n), op.A_INTS),
        ('group', int(group), op.A_INT),
        ('kernel_shape', wshape[2:], op.A_INTS),
    ]
    if transposed:
        out_shape = b.shape_of(n.outputs[0])
        if out_shape and len(out_shape) == 4:
            attrs.append(('output_shape',
                          _permute(NHWC_TO_NCHW, out_shape), op.A_INTS))

    xn = b.to_nchw(x, n.name)
    inputs[0] = xn
    mid = b.fresh(n.name + '_out')
    b.add('ConvTranspose' if transposed else 'Conv', inputs, [mid],
          name=n.name, attrs=attrs)
    b.add('Transpose', [mid], [n.outputs[0]],
          name=b.fresh(n.name + '_post'),
          attrs=[('perm', NCHW_TO_NHWC, op.A_INTS)])


def _pool(b, n):
    # the kind is an attribute in most writers and the op name itself in some
    kind = n.attr('pool_type', '') or n.type
    if 'Max' in kind:
        onnx_op = 'MaxPool'
    elif 'Avg' in kind:
        onnx_op = 'AveragePool'
    else:
        raise ConvertError('unsupported pool type %r' % kind)
    attrs = [
        ('kernel_shape', n.ints('filter_size', [1, 1]), op.A_INTS),
        ('strides', n.ints('stride', [1, 1]), op.A_INTS),
        ('pads', _pads(n), op.A_INTS),
    ]
    if onnx_op == 'AveragePool':
        attrs.append(('count_include_pad',
                      1 if n.attr('count_pad_for_edges', False) else 0,
                      op.A_INT))
    xn = b.to_nchw(n.inputs[0], n.name)
    mid = b.fresh(n.name + '_out')
    b.add(onnx_op, [xn], [mid], name=n.name, attrs=attrs)
    b.add('Transpose', [mid], [n.outputs[0]],
          name=b.fresh(n.name + '_post'),
          attrs=[('perm', NCHW_TO_NHWC, op.A_INTS)])


def _resize(b, n, mode):
    out_shape = b.shape_of(n.outputs[0])
    if not out_shape or len(out_shape) != 4:
        raise ConvertError('%s %r has no 4D output shape' % (n.type, n.name))
    sizes = b.const_i64(_permute(NHWC_TO_NCHW, out_shape), n.name + '_sizes')
    empty = ''
    align = bool(n.attr('align_corners', False))
    half = bool(n.attr('half_pixel_centers', False))
    if align:
        ctm = 'align_corners'
    elif half:
        ctm = 'half_pixel'
    else:
        ctm = 'asymmetric'
    attrs = [('mode', mode, op.A_STRING),
             ('coordinate_transformation_mode', ctm, op.A_STRING)]
    if mode == 'nearest':
        attrs.append(('nearest_mode', 'floor', op.A_STRING))
    xn = b.to_nchw(n.inputs[0], n.name)
    mid = b.fresh(n.name + '_out')
    b.add('Resize', [xn, empty, empty, sizes], [mid], name=n.name, attrs=attrs)
    b.add('Transpose', [mid], [n.outputs[0]],
          name=b.fresh(n.name + '_post'),
          attrs=[('perm', NCHW_TO_NHWC, op.A_INTS)])


def _split(b, n):
    axis = int(n.attr('axis', 0))
    cuts = n.ints('split_index', []) or []
    shape = b.shape_of(n.inputs[0])
    outs = list(n.outputs)
    if shape and axis < len(shape) and cuts:
        # split_index holds cut positions, ONNX wants section lengths
        total = shape[axis]
        bounds = [0] + list(cuts) + [total]
        sizes = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
    else:
        sizes = None
    attrs = [('axis', axis, op.A_INT)]
    inputs = [n.inputs[0]]
    if sizes and len(sizes) == len(outs):
        inputs.append(b.const_i64(sizes, n.name + '_split'))
    b.add('Split', inputs, outs, name=n.name, attrs=attrs)


def _strided_slice(b, n):
    ranges = n.ints('ranges', []) or []
    rank = len(ranges) // 3
    starts = [ranges[3 * i] for i in range(rank)]
    ends = [ranges[3 * i + 1] for i in range(rank)]
    steps = [ranges[3 * i + 2] for i in range(rank)]
    axes = list(range(rank))
    inputs = [n.inputs[0],
              b.const_i64(starts, n.name + '_starts'),
              b.const_i64(ends, n.name + '_ends'),
              b.const_i64(axes, n.name + '_axes'),
              b.const_i64(steps, n.name + '_steps')]
    b.add('Slice', inputs, n.outputs, name=n.name)


def _reshape(b, n):
    shape = n.ints('shape')
    if shape is None:
        raise ConvertError('Reshape %r has no shape attribute' % n.name)
    b.add('Reshape', [n.inputs[0], b.const_i64(shape, n.name + '_shape')],
          n.outputs, name=n.name)


def _reduce(b, n, onnx_op):
    axes = n.ints('axes', []) or []
    keep = 1 if n.attr('keep_dims', True) else 0
    attrs = [('keepdims', keep, op.A_INT)]
    if onnx_op == 'ReduceSum' and b.opset >= 13:
        # ReduceSum moved axes from attribute to input in opset 13
        inputs = [n.inputs[0], b.const_i64(axes, n.name + '_axes')]
        return b.add(onnx_op, inputs, n.outputs, name=n.name, attrs=attrs)
    attrs.append(('axes', axes, op.A_INTS))
    return b.add(onnx_op, [n.inputs[0]], n.outputs, name=n.name, attrs=attrs)


def _neuron(b, n):
    kind = n.attr('neuron_type', '')
    entry = NEURON.get(kind)
    if entry is None:
        raise ConvertError('unsupported neuron type %r' % kind)
    onnx_op, special = entry
    if special == 'relu6':
        lo = b.const_f32([0.0], n.name + '_min')
        hi = b.const_f32([6.0], n.name + '_max')
        b.add('Clip', [n.inputs[0], lo, hi], n.outputs, name=n.name)
        return
    if special == 'minmax':
        lo = b.const_f32([float(n.attr('min_value', 0.0))], n.name + '_min')
        hi = b.const_f32([float(n.attr('max_value', 6.0))], n.name + '_max')
        b.add('Clip', [n.inputs[0], lo, hi], n.outputs, name=n.name)
        return
    attrs = []
    if onnx_op == 'Elu':
        attrs.append(('alpha', float(n.attr('alpha', 1.0)), op.A_FLOAT))
    b.add(onnx_op, [n.inputs[0]], n.outputs, name=n.name, attrs=attrs)


def _fully_connected(b, n):
    x = n.inputs[0]
    # SNPE flattens anything past rank 2; ONNX Gemm insists on rank 2
    src = b.shape_of(n.inputs[0])
    if src and len(src) != 2:
        flat = b.fresh(n.name + '_flat')
        b.add('Reshape', [x, b.const_i64([src[0], -1], n.name + '_flatshape')],
              [flat], name=b.fresh(n.name + '_reshape'))
        x = flat
    w = b.g.tensors[n.inputs[1]]
    raw, dtype = b.tensor_data(w)
    inputs = [x, b.initializer(w, raw=raw, dtype=dtype)]
    attrs = [('transB', 1, op.A_INT)]
    if len(n.inputs) > 2:
        inputs.append(b.initializer(b.g.tensors[n.inputs[2]]))
    b.add('Gemm', inputs, n.outputs, name=n.name, attrs=attrs)


def _batchnorm(b, n):
    # SNPE stores the folded scale and shift, so this is a plain affine op
    x = n.inputs[0]
    if len(n.inputs) < 3:
        raise ConvertError('Batchnorm %r lacks weights' % n.name)
    w = b.initializer(b.g.tensors[n.inputs[1]])
    bias = b.initializer(b.g.tensors[n.inputs[2]])
    mid = b.fresh(n.name + '_scaled')
    b.add('Mul', [x, w], [mid], name=n.name + '_mul')
    b.add('Add', [mid, bias], n.outputs, name=n.name)


def convert_node(b, n):
    t = n.type
    if t in ('Conv2d', 'Convolutional', 'DepthWiseConv2d'):
        return _conv(b, n)
    if t in ('TransposeConv2d', 'Deconvolution'):
        return _conv(b, n, transposed=True)
    if t in ('Pool', 'Pooling', 'PoolMax2d', 'PoolAvg2d'):
        return _pool(b, n)
    if t == 'Neuron':
        return _neuron(b, n)
    if t in ('Relu', 'ReLU'):
        return b.add('Relu', [n.inputs[0]], n.outputs, name=n.name)
    if t == 'Sigmoid':
        return b.add('Sigmoid', [n.inputs[0]], n.outputs, name=n.name)
    if t == 'Prelu':
        slope = b.initializer(b.g.tensors[n.inputs[1]])
        return b.add('PRelu', [n.inputs[0], slope], n.outputs, name=n.name)
    if t == 'Eltwise_Binary':
        kind = n.attr('eltwise_type', '')
        onnx_op = BINARY.get(kind)
        if onnx_op is None:
            raise ConvertError('unsupported eltwise type %r' % kind)
        return b.add(onnx_op, n.inputs, n.outputs, name=n.name)
    if t == 'Eltwise_Unary':
        kind = n.attr('eltwise_type', '')
        onnx_op = UNARY.get(kind)
        if onnx_op is None:
            raise ConvertError('unsupported unary eltwise type %r' % kind)
        return b.add(onnx_op, n.inputs, n.outputs, name=n.name)
    if t == 'Concat':
        return b.add('Concat', n.inputs, n.outputs, name=n.name,
                     attrs=[('axis', int(n.attr('axis', 0)), op.A_INT)])
    if t == 'Split':
        return _split(b, n)
    if t == 'Reshape':
        return _reshape(b, n)
    if t in ('Transpose', 'Permute'):
        return b.add('Transpose', [n.inputs[0]], n.outputs, name=n.name,
                     attrs=[('perm', n.ints('perm', []), op.A_INTS)])
    if t in ('SoftMax', 'Softmax'):
        return b.add('Softmax', [n.inputs[0]], n.outputs, name=n.name,
                     attrs=[('axis', int(n.attr('axis', -1)), op.A_INT)])
    if t == 'StridedSlice':
        return _strided_slice(b, n)
    if t == 'ResizeNearestNeighbor':
        return _resize(b, n, 'nearest')
    if t in ('ResizeBilinear', 'Resize'):
        return _resize(b, n, 'linear')
    if t == 'FullyConnected':
        return _fully_connected(b, n)
    if t in ('Batchnorm', 'BatchNorm'):
        return _batchnorm(b, n)
    if t == 'MatMul':
        return b.add('MatMul', n.inputs, n.outputs, name=n.name)
    if t == 'Gather':
        return b.add('Gather', n.inputs, n.outputs, name=n.name,
                     attrs=[('axis', int(n.attr('axis', 0)), op.A_INT)])
    if t == 'Tile':
        return b.add('Tile', n.inputs, n.outputs, name=n.name)
    if t == 'Cast':
        return b.add('Cast', [n.inputs[0]], n.outputs, name=n.name,
                     attrs=[('to', op.FLOAT, op.A_INT)])
    if t == 'Pad':
        pads = n.ints('pad_amount', []) or []
        rank = len(pads) // 2
        flat = [pads[2 * i] for i in range(rank)] + \
               [pads[2 * i + 1] for i in range(rank)]
        return b.add('Pad', [n.inputs[0], b.const_i64(flat, n.name + '_pads')],
                     n.outputs, name=n.name,
                     attrs=[('mode', 'constant', op.A_STRING)])
    if t in REDUCE:
        return _reduce(b, n, REDUCE[t])
    if t in BINARY:
        # SNPE 2.5 names the op directly instead of tagging Eltwise_Binary
        return b.add(BINARY[t], n.inputs, n.outputs, name=n.name)
    if t in UNARY:
        return b.add(UNARY[t], [n.inputs[0]], n.outputs, name=n.name)
    if t == 'Reduce':
        kind = n.attr('reduce_type', '')
        onnx_op = REDUCE.get(kind) or REDUCE.get('Reduce' + kind)
        if onnx_op is None:
            raise ConvertError('unsupported reduce type %r' % kind)
        return _reduce(b, n, onnx_op)
    if t == 'Input':
        return None
    raise ConvertError(
        'unsupported DLC op %r (node %r, attributes: %s)'
        % (t, n.name, ', '.join(sorted(n.attrs))))


# ---------------------------------------------------------------------------
def _attr(node, name):
    for a in node['attrs']:
        if a[0] == name:
            return a[1]
    return None


def _fold_transposes(nodes):
    """Remove Transpose pairs that compose to the identity.

    Wrapping every spatial op leaves NCHW->NHWC immediately followed by
    NHWC->NCHW all through the graph; cancelling them is what turns the output
    into a normal looking ONNX model.
    """
    consumers = {}
    for i, n in enumerate(nodes):
        for name in n['inputs']:
            consumers.setdefault(name, []).append(i)
    producer = {}
    for i, n in enumerate(nodes):
        for name in n['outputs']:
            producer[name] = i

    dead = set()
    rewrite = {}
    for i, n in enumerate(nodes):
        if n['op'] != 'Transpose' or i in dead:
            continue
        src = n['inputs'][0]
        j = producer.get(src)
        if j is None or nodes[j]['op'] != 'Transpose' or j in dead:
            continue
        if len(consumers.get(src, [])) != 1:
            continue
        p1 = _attr(nodes[j], 'perm')
        p2 = _attr(n, 'perm')
        if p1 is None or p2 is None or len(p1) != len(p2):
            continue
        if [p1[k] for k in p2] != list(range(len(p2))):
            continue
        # first -> second is the identity: forward the original tensor
        rewrite[n['outputs'][0]] = nodes[j]['inputs'][0]
        dead.add(i)
        dead.add(j)

    # chains matter: three pooling ops in a row fold pairwise, so a rewrite
    # target can itself have been rewritten away
    def resolve(name):
        seen = set()
        while name in rewrite and name not in seen:
            seen.add(name)
            name = rewrite[name]
        return name

    rewrite = {k: resolve(k) for k in rewrite}
    out = []
    for i, n in enumerate(nodes):
        if i in dead:
            continue
        n['inputs'] = [rewrite.get(x, x) for x in n['inputs']]
        out.append(n)
    # a folded tensor may itself be a graph output; keep those alive
    return out, rewrite


def convert(model, graph_index=0, opset=13, dequantize=True, nchw_io=False,
            fold=True):
    """Return (onnx_bytes, report)."""
    g = model.graphs[graph_index]
    b = Builder(g, opset=opset, dequantize=dequantize)

    consumed = set()
    for n in g.nodes:
        consumed.update(n.inputs)
    produced = set()
    for n in g.nodes:
        produced.update(n.outputs)

    weight_inputs = set()
    for n in g.nodes:
        if n.type in ('Conv2d', 'Convolutional', 'DepthWiseConv2d',
                      'TransposeConv2d', 'Deconvolution', 'FullyConnected',
                      'Batchnorm', 'BatchNorm', 'Prelu'):
            weight_inputs.update(n.inputs[1:])

    for n in g.nodes:
        convert_node(b, n)

    # any remaining static tensor referenced by a node becomes an initializer
    referenced = set()
    for n in b.nodes:
        referenced.update(n['inputs'])
    for name in referenced:
        t = g.tensors.get(name)
        if t is not None and t.is_static and t.data is not None:
            b.initializer(t)

    nodes = b.nodes
    rewrite = {}
    if fold:
        nodes, rewrite = _fold_transposes(nodes)

    # `location` is not a reliable input marker across SNPE versions, so the
    # boundary is found structurally (see model.Graph.inputs)
    graph_inputs = [t for t in g.inputs if t.name not in b.inits]
    graph_outputs = list(g.outputs)

    # tensors dropped by the fold pass must be reintroduced if they were the
    # graph boundary
    live = set()
    for n in nodes:
        live.update(n['outputs'])
    for t in graph_outputs:
        if t.name not in live and t.name in rewrite:
            nodes.append({'op': 'Identity', 'inputs': [rewrite[t.name]],
                          'outputs': [t.name],
                          'name': b.fresh('identity'), 'attrs': []})

    input_protos = []
    for t in graph_inputs:
        shape = list(t.shape)
        name = t.name
        if nchw_io and len(shape) == 4:
            outer = name
            name = name + '_nchw_input'
            shape = _permute(NHWC_TO_NCHW, shape)
            nodes.insert(0, {'op': 'Transpose', 'inputs': [name],
                             'outputs': [outer],
                             'name': b.fresh('input_to_nhwc'),
                             'attrs': [('perm', NCHW_TO_NHWC, op.A_INTS)]})
        dt = op.DTYPE_FROM_DLC.get(
            'float32' if dequantize and t.dtype.startswith(('qint', 'quint'))
            else t.dtype, op.FLOAT)
        input_protos.append(op.value_info(name, dt, shape))

    output_protos = []
    for t in graph_outputs:
        dt = op.DTYPE_FROM_DLC.get(
            'float32' if dequantize and t.dtype.startswith(('qint', 'quint'))
            else t.dtype, op.FLOAT)
        output_protos.append(op.value_info(t.name, dt, t.shape))

    node_protos = []
    for n in nodes:
        attrs = [op.attribute(name, value, kind)
                 for name, value, kind in n['attrs']]
        node_protos.append(op.node_proto(n['op'], n['inputs'], n['outputs'],
                                         n['name'], attrs))

    init_protos = [op.tensor_proto(name, dims, code, raw)
                   for name, (dims, code, raw) in b.inits.items()]

    doc = 'converted from %s by dlc2onnx' % (
        model.metadata.get('converter-command', 'a DLC container').split(' ')[0])
    gp = op.graph_proto(node_protos, g.name or 'dlc', init_protos,
                        input_protos, output_protos)
    mp = op.model_proto(gp, ir_version=7 if opset <= 13 else 8, opset=opset,
                        doc=doc)

    report = {
        'nodes_in': len(g.nodes),
        'nodes_out': len(nodes),
        'initializers': len(b.inits),
        'inputs': [t.name for t in graph_inputs],
        'outputs': [t.name for t in graph_outputs],
        'warnings': b.warnings,
    }
    return mp, report
