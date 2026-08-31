"""Normalise a DLC v3 graph into the v4 vocabulary.

SNPE 1.x and SNPE 2.x describe the same networks with different names: v3 has
`Convolutional` with scalar `stride`/`stride_y` attributes and a `Neuron` whose
activation is an integer enum, where v4 has `Conv2d` with a `stride` tensor and
a `neuron_type` string.  Translating at read time means the ONNX converter only
ever has to know one dialect.

Every enum value below was pinned by cross reading the two representations of
the same network (models/yolov8n.dlc against models/yolov8n_op11_v1.dlc) or by
matching a node's own name, never guessed; unknown values raise rather than
silently pick a wrong op.
"""

import struct

from .model import Attr, Node, Tensor

# ElementwiseBinaryOp.op, confirmed against the v4 build of the same yolov8n
ELTWISE = {
    0: 'ElementWiseAdd',
    1: 'ElementWiseMultiply',
    3: 'ElementWiseSubtract',
    4: 'ElementWiseDivide',
}

# Neuron.type; 1 and 3 confirmed by node name, the rest left unmapped
NEURON = {
    1: 'Relu',
    3: 'Sigmoid',
}

# Pooling.type, confirmed against InceptionV3's own max/avg pool node names
POOL = {
    0: 'PoolMax2d',
    1: 'PoolAvg2d',
}

# Scaling.resize_mode
RESIZE = {
    0: 'ResizeBilinear',
    1: 'ResizeNearestNeighbor',
}


class V3Error(Exception):
    pass


def _uints(name, values, dims=None):
    raw = struct.pack('<%di' % len(values), *[int(v) for v in values])
    return Tensor(name, dims if dims is not None else [len(values)],
                  'uint32', location=4, data=raw)


def _ints(name, values, dims=None):
    raw = struct.pack('<%di' % len(values), *[int(v) for v in values])
    return Tensor(name, dims if dims is not None else [len(values)],
                  'int32', location=4, data=raw)


def _split_weights(node):
    """v3 appends weights and bias in params order; sort them by name."""
    x = node.inputs[:1]
    weights = [n for n in node.inputs[1:] if 'weight' in n.rsplit('.', 1)[-1]]
    bias = [n for n in node.inputs[1:] if 'bias' in n.rsplit('.', 1)[-1]]
    rest = [n for n in node.inputs[1:] if n not in weights and n not in bias]
    return x + weights + bias + rest


def _conv(node, graph):
    node.inputs = _split_weights(node)
    w = graph.tensors.get(node.inputs[1]) if len(node.inputs) > 1 else None
    group = int(node.attr('groups', 1) or 1)
    sy = int(node.attr('stride_y', 1) or 1)
    sx = int(node.attr('stride', 1) or 1)
    py = int(node.attr('padding_y', 0) or 0)
    px = int(node.attr('padding', 0) or 0)
    dy = int(node.attr('dilation_y', 1) or 1)
    dx = int(node.attr('dilation_x', 1) or 1)
    attrs = [
        Attr('stride', _uints(node.name + '.stride', [sy, sx]), 'tensor'),
        Attr('dilation', _uints(node.name + '.dilation', [dy, dx]), 'tensor'),
        Attr('pad_amount', _uints(node.name + '.pad', [py, py, px, px],
                                  [2, 2]), 'tensor'),
        Attr('group', group, 'int32'),
        Attr('padding_size_strategy',
             int(node.attr('padding_strategy', 5) or 5), 'int32'),
        Attr('bias_op_name',
             node.inputs[2] if len(node.inputs) > 2 else '', 'string'),
    ]
    depthwise = (w is not None and len(w.shape) == 4 and w.shape[2] == 1
                 and group > 1)
    node.type = 'DepthWiseConv2d' if depthwise else 'Conv2d'
    node.attrs = {a.name: a for a in attrs}


def _neuron(node):
    kind = int(node.attr('type', 0) or 0)
    if kind not in NEURON:
        raise V3Error('unknown v3 Neuron type %d on node %r'
                      % (kind, node.name))
    attrs = [Attr('neuron_type', NEURON[kind], 'string')]
    lo = float(node.attr('min_clamp', 0.0) or 0.0)
    hi = float(node.attr('max_clamp', 0.0) or 0.0)
    if hi != 0.0:
        attrs = [Attr('neuron_type', 'ReluMinMax', 'string'),
                 Attr('min_value', lo, 'float32'),
                 Attr('max_value', hi, 'float32')]
    node.attrs = {a.name: a for a in attrs}


def _pool(node):
    kind = int(node.attr('type', 0) or 0)
    if kind not in POOL:
        raise V3Error('unknown v3 Pooling type %d on node %r'
                      % (kind, node.name))
    sy = int(node.attr('size_y', 1) or 1)
    sx = int(node.attr('size_x', 1) or 1)
    ty = int(node.attr('stride_y', 1) or 1)
    tx = int(node.attr('stride_x', 1) or 1)
    py = int(node.attr('pad_y', 0) or 0)
    px = int(node.attr('pad_x', 0) or 0)
    attrs = [
        Attr('pool_type', POOL[kind], 'string'),
        Attr('filter_size', _uints(node.name + '.filter', [sy, sx]), 'tensor'),
        Attr('stride', _uints(node.name + '.stride', [ty, tx]), 'tensor'),
        Attr('pad_amount', _uints(node.name + '.pad', [py, py, px, px],
                                  [2, 2]), 'tensor'),
        Attr('padding_size_strategy',
             int(node.attr('padding_size_strategy', 5) or 5), 'int32'),
        Attr('count_pad_for_edges',
             bool(node.attr('pool_region_include_padding', False)), 'boolean'),
    ]
    node.type = 'Pool'
    node.attrs = {a.name: a for a in attrs}


def _eltwise(node):
    op = int(node.attr('op', -1))
    if op not in ELTWISE:
        raise V3Error('unknown v3 ElementwiseBinaryOp op %d on node %r'
                      % (op, node.name))
    node.type = 'Eltwise_Binary'
    node.attrs = {'eltwise_type': Attr('eltwise_type', ELTWISE[op], 'string')}


def _permute(node):
    order = node.attr('order') or []
    node.type = 'Transpose'
    node.attrs = {'perm': Attr('perm', _uints(node.name + '.perm', order),
                               'tensor')}


def _slice(node, graph):
    # v3 stores the cut points as a byte list; the values are unsigned even
    # though the container type is signed, so 0x80 means 128, not -128
    points = [p & 0xFF for p in (node.attr('slice_points') or [])]
    axis = int(node.attr('axis', 0) or 0)
    node.type = 'Split'
    node.attrs = {
        'axis': Attr('axis', axis, 'int32'),
        'split_index': Attr('split_index',
                            _uints(node.name + '.split', points), 'tensor'),
    }


def _scaling(node):
    mode = int(node.attr('resize_mode', 0) or 0)
    if mode not in RESIZE:
        raise V3Error('unknown v3 Scaling resize_mode %d on node %r'
                      % (mode, node.name))
    attrs = [
        Attr('scale_height', float(node.attr('scale_h', 0.0) or 0.0),
             'float32'),
        Attr('scale_width', float(node.attr('scale_w', 0.0) or 0.0),
             'float32'),
        Attr('align_corners', bool(node.attr('align_corners', False)),
             'boolean'),
        Attr('half_pixel_centers',
             bool(node.attr('half_pixel_centers', False)), 'boolean'),
    ]
    node.type = RESIZE[mode]
    node.attrs = {a.name: a for a in attrs}


def _reshape(node, graph):
    # v3 has no shape attribute: the target is simply the output shape
    out = graph.tensors.get(node.outputs[0])
    if out is None or not out.shape:
        raise V3Error('Reshape %r has no output shape' % node.name)
    node.attrs = {'shape': Attr('shape', _ints(node.name + '.shape',
                                               out.shape), 'tensor')}


def _softmax(node, graph):
    out = graph.tensors.get(node.outputs[0])
    rank = len(out.shape) if out is not None and out.shape else 2
    node.type = 'Softmax'
    node.attrs = {'axis': Attr('axis', rank - 1, 'int32'),
                  'beta': Attr('beta', 1.0, 'float32')}


def normalize(graph):
    """Rewrite a v3 graph in place; returns the list of graph input names."""
    inputs = []
    keep = []
    for node in graph.nodes:
        t = node.type
        if t == 'Input':
            for name in node.outputs:
                tensor = graph.tensors.get(name)
                if tensor is not None:
                    tensor.location = 0
                inputs.append(name)
            continue
        if t == 'Const':
            # the constant's data arrived as a node weight; move it onto the
            # tensor the rest of the graph refers to
            out = node.outputs[0]
            src = None
            for name in node.inputs:
                cand = graph.tensors.get(name)
                if cand is not None and cand.data:
                    src = cand
                    break
            dst = graph.tensors.setdefault(out, Tensor(out))
            if src is not None:
                dst.data = src.data
                dst.dtype = dst.output_dtype = src.dtype
                if src.shape:
                    dst.shape = list(src.shape)
                graph.tensors.pop(src.name, None)
            dst.location = 4
            continue
        if t == 'Convolutional':
            _conv(node, graph)
        elif t == 'Deconvolution':
            _conv(node, graph)
            node.type = 'TransposeConv2d'
        elif t == 'Neuron':
            _neuron(node)
        elif t == 'Pooling':
            _pool(node)
        elif t == 'ElementwiseBinaryOp':
            _eltwise(node)
        elif t == 'Permute':
            _permute(node)
        elif t == 'Slice':
            _slice(node, graph)
        elif t == 'Scaling':
            _scaling(node)
        elif t == 'Reshape':
            _reshape(node, graph)
        elif t in ('SoftMax', 'Softmax'):
            _softmax(node, graph)
        elif t == 'Batchnorm':
            node.inputs = _split_weights(node)
        # v3 carries per layer bookkeeping the v4 vocabulary has no place
        # for (FxpData encodings, layer_affinity); the encodings were already
        # consumed when the weights were read
        node.attrs = {k: a for k, a in node.attrs.items()
                      if not isinstance(a.value, (list, tuple))
                      and a.value is not None
                      or isinstance(a.value, Tensor)}
        keep.append(node)
    graph.nodes = keep
    return inputs
