"""ONNX -> DLC graph IR.

The mirror of convert.py.  Two jobs beyond op renaming:

Layout.  ONNX activations are NCHW and convolution weights OIHW; SNPE wants
NHWC and HWIO.  Spatial ops are wrapped in Transpose pairs and the redundant
ones folded away, exactly as the reverse direction does.

Constant folding.  A DLC graph is fully static: there is no Shape op and no
runtime-computed Reshape target.  Anything computable from constants and known
shapes is evaluated here instead of being emitted, which is what SNPE's own
converter does.
"""

import struct

from . import onnx_read as O
from . import schema
from . import shape as shapes_mod
from .model import Attr, Graph, Model, Node, Tensor

NCHW_TO_NHWC = [0, 2, 3, 1]
NHWC_TO_NCHW = [0, 3, 1, 2]

PACKAGE = 'qti.aisw'


class ToDlcError(Exception):
    pass


def _permute(perm, seq):
    return [seq[i] for i in perm]


def _transpose_bytes(raw, shape, perm, itemsize):
    n = 1
    for d in shape:
        n *= d
    out = bytearray(n * itemsize)
    dst_shape = _permute(perm, shape)
    stride = [0] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        stride[i] = acc
        acc *= shape[i]
    idx = [0] * len(dst_shape)
    for pos in range(n):
        src = 0
        for d, i in enumerate(idx):
            src += i * stride[perm[d]]
        out[pos * itemsize:(pos + 1) * itemsize] = \
            raw[src * itemsize:(src + 1) * itemsize]
        for d in range(len(dst_shape) - 1, -1, -1):
            idx[d] += 1
            if idx[d] < dst_shape[d]:
                break
            idx[d] = 0
    return bytes(out), dst_shape


NEURON_FROM_ONNX = {
    'Relu': 'Relu',
    'Sigmoid': 'Sigmoid',
    'Tanh': 'Tanh',
    'Elu': 'Elu',
    'Softplus': 'Softplus',
    'HardSwish': 'HardSwish',
    'Gelu': 'Gelu',
}

BINARY_FROM_ONNX = {
    'Add': 'ElementWiseAdd',
    'Sub': 'ElementWiseSubtract',
    'Mul': 'ElementWiseMultiply',
    'Div': 'ElementWiseDivide',
    'Max': 'ElementWiseMaximum',
    'Min': 'ElementWiseMinimum',
    'Pow': 'ElementWisePower',
    'And': 'ElementWiseAnd',
    'Or': 'ElementWiseOr',
    'Equal': 'ElementWiseEqual',
    'Greater': 'ElementWiseGreater',
    'Less': 'ElementWiseLess',
    'Where': 'ElementWiseSelect',
}

UNARY_FROM_ONNX = {
    'Abs': 'ElementWiseAbs',
    'Ceil': 'ElementWiseCeil',
    'Exp': 'ElementWiseExp',
    'Floor': 'ElementWiseFloor',
    'Log': 'ElementWiseLog',
    'Neg': 'ElementWiseNeg',
    'Not': 'ElementWiseNot',
    'Round': 'ElementWiseRound',
    'Sin': 'ElementWiseSin',
    'Cos': 'ElementWiseCos',
    'Sqrt': 'ElementWiseSqrt',
    'Sign': 'ElementWiseSign',
}

FOLDABLE = {
    'Constant', 'Shape', 'Gather', 'Concat', 'Slice', 'Unsqueeze', 'Squeeze',
    'Cast', 'Add', 'Sub', 'Mul', 'Div', 'Range', 'ConstantOfShape', 'Reshape',
    'Identity',
}


_INT_FMT = {'int64': ('q', 8), 'uint64': ('Q', 8),
            'int32': ('i', 4), 'uint32': ('I', 4),
            'int16': ('h', 2), 'uint16': ('H', 2),
            'int8': ('b', 1), 'uint8': ('B', 1), 'boolean': ('B', 1)}


def _ints_of(t):
    fmt = _INT_FMT.get(t.dtype)
    if fmt is not None:
        n = len(t.data) // fmt[1]
        return list(struct.unpack_from('<%d%s' % (n, fmt[0]), t.data, 0))
    if t.dtype == 'float32':
        n = len(t.data) // 4
        return [int(v) for v in struct.unpack_from('<%df' % n, t.data, 0)]
    raise ToDlcError('cannot read %r as integers' % t.name)


def _int_tensor(name, values, dims=None, dtype='uint32'):
    """Attribute tensor.  SNPE stores these as 4 byte ints: uint32 for sizes
    and strides, int32 where a -1 has to fit (reshape targets, slice ranges).
    """
    raw = struct.pack('<%di' % len(values), *[int(v) for v in values])
    return Tensor(name, dims if dims is not None else [len(values)],
                  dtype, location=4, data=raw)


class Converter:
    def __init__(self, onnx_model, keep_nchw_input=False):
        self.om = onnx_model
        self.og = onnx_model.graph
        self.keep_nchw_input = keep_nchw_input
        self.g = Graph(self.og.name or 'graph')
        self.consts = {}       # name -> Tensor (static)
        self.shapes = {}       # name -> list
        self.counter = 0
        self.warnings = []

    # -- helpers ------------------------------------------------------------
    def fresh(self, stem):
        self.counter += 1
        return '%s__%d' % (stem, self.counter)

    def emit(self, type_, name, inputs, outputs, attrs=()):
        attrs = list(attrs) + [Attr('packageName', PACKAGE, 'string')]
        node = Node(name, type_, inputs, outputs, attrs)
        self.g.nodes.append(node)
        ins = [self.shapes.get(x) for x in inputs]
        for out, s in zip(outputs, shapes_mod.infer_node(node, ins)):
            if s is not None:
                self.shapes[out] = [int(d) for d in s]
        return node

    def tensor(self, name, shape=None, dtype='float32', location=3):
        t = self.g.tensors.get(name)
        if t is None:
            t = Tensor(name, shape, dtype, location=location)
            self.g.tensors[name] = t
        if shape and not t.shape:
            t.shape = list(shape)
        return t

    def static(self, t):
        """Register an ONNX initializer style tensor as a DLC static tensor."""
        self.g.tensors[t.name] = t
        self.shapes[t.name] = list(t.shape)
        return t.name

    def const_tensor(self, name):
        t = self.consts.get(name)
        if t is None:
            raise ToDlcError('%r is not a constant' % name)
        return t

    def to_nhwc(self, name, stem):
        out = self.fresh(stem + '_nhwc')
        self.emit('Transpose', self.fresh(stem + '_to_nhwc'), [name], [out],
                  [Attr('perm', _int_tensor(self.fresh('perm'),
                                            NCHW_TO_NHWC), 'tensor')])
        return out

    def from_nhwc(self, name, out, stem):
        self.emit('Transpose', self.fresh(stem + '_to_nchw'), [name], [out],
                  [Attr('perm', _int_tensor(self.fresh('perm'),
                                            NHWC_TO_NCHW), 'tensor')])

    # -- constant folding ---------------------------------------------------
    def fold(self, n):
        """Return True when the node was evaluated into a constant."""
        t = n.op_type
        if t == 'Constant':
            v = n.attr('value')
            if v is None:
                return False
            self.consts[n.outputs[0]] = Tensor(
                n.outputs[0], list(v.dims), v.dtype, location=4, data=v.raw)
            return True
        if t == 'Shape':
            s = self.shapes.get(n.inputs[0])
            if s is None:
                return False
            start = int(n.attr('start', 0))
            end = int(n.attr('end', len(s)))
            self.consts[n.outputs[0]] = _int_tensor(n.outputs[0], s[start:end])
            return True
        if any(i not in self.consts for i in n.inputs if i):
            return False
        ins = [self.consts[i] for i in n.inputs if i]
        if t == 'Identity':
            self.consts[n.outputs[0]] = ins[0]
            return True
        if t == 'Gather':
            data = _ints_of(ins[0])
            idx = _ints_of(ins[1])
            vals = [data[i] for i in idx]
            dims = [] if not ins[1].shape else [len(vals)]
            self.consts[n.outputs[0]] = _int_tensor(n.outputs[0], vals, dims)
            return True
        if t == 'Concat':
            vals = []
            for t_ in ins:
                vals.extend(_ints_of(t_))
            self.consts[n.outputs[0]] = _int_tensor(n.outputs[0], vals)
            return True
        if t in ('Add', 'Sub', 'Mul', 'Div'):
            a, b = _ints_of(ins[0]), _ints_of(ins[1])
            n_out = max(len(a), len(b))
            a = a * n_out if len(a) == 1 else a
            b = b * n_out if len(b) == 1 else b
            fn = {'Add': lambda x, y: x + y, 'Sub': lambda x, y: x - y,
                  'Mul': lambda x, y: x * y,
                  'Div': lambda x, y: x // y}[t]
            vals = [fn(x, y) for x, y in zip(a, b)]
            dims = list(ins[0].shape) if len(ins[0].shape) else \
                list(ins[1].shape)
            self.consts[n.outputs[0]] = _int_tensor(n.outputs[0], vals, dims)
            return True
        if t in ('Unsqueeze', 'Squeeze', 'Cast'):
            self.consts[n.outputs[0]] = _int_tensor(n.outputs[0],
                                                    _ints_of(ins[0]))
            return True
        if t == 'Range':
            start, limit, delta = (_ints_of(x)[0] for x in ins[:3])
            self.consts[n.outputs[0]] = _int_tensor(
                n.outputs[0], list(range(start, limit, delta)))
            return True
        if t == 'Slice':
            data = _ints_of(ins[0])
            starts = _ints_of(ins[1])
            ends = _ints_of(ins[2])
            self.consts[n.outputs[0]] = _int_tensor(
                n.outputs[0], data[starts[0]:ends[0]])
            return True
        return False

    # -- op conversion ------------------------------------------------------
    def conv(self, n, transposed=False):
        wname = n.inputs[1]
        w = self.consts.get(wname)
        if w is None:
            raise ToDlcError('%s %r has non constant weights' % (n.op_type,
                                                                n.name))
        itemsize = 4
        # OIHW -> HWIO (ConvTranspose weights are IOHW, giving HWOI)
        perm = [2, 3, 1, 0]
        raw, wshape = _transpose_bytes(w.data, w.shape, perm, itemsize)
        wnhwc = Tensor(wname, wshape, w.dtype, location=4, data=raw)
        self.static(wnhwc)

        inputs = [None, wname]
        bias_name = ''
        if len(n.inputs) > 2 and n.inputs[2]:
            bias_name = n.inputs[2]
            self.static(self.consts[bias_name])
            inputs.append(bias_name)

        kernel = n.attr('kernel_shape') or wshape[:2]
        strides = n.attr('strides') or [1] * len(kernel)
        dil = n.attr('dilations') or [1] * len(kernel)
        pads = n.attr('pads') or [0] * (2 * len(kernel))
        half = len(pads) // 2
        pad_amount = []
        for i in range(half):
            pad_amount.extend([pads[i], pads[i + half]])
        group = int(n.attr('group', 1))

        attrs = [
            Attr('stride', _int_tensor(self.fresh('stride'), strides,
                                       [len(strides)]), 'tensor'),
            Attr('dilation', _int_tensor(self.fresh('dilation'), dil,
                                         [len(dil)]), 'tensor'),
            Attr('pad_amount', _int_tensor(self.fresh('pad'), pad_amount,
                                           [half, 2]), 'tensor'),
            Attr('group', group, 'int32'),
            Attr('padding_size_strategy', 5, 'int32'),
            Attr('bias_op_name', bias_name, 'string'),
        ]
        if transposed:
            dlc_type = 'TransposeConv2d'
        elif group > 1 and group == wshape[3] and wshape[2] == 1:
            dlc_type = 'DepthWiseConv2d'
        else:
            dlc_type = 'Conv2d'

        x = self.to_nhwc(n.inputs[0], n.name)
        inputs[0] = x
        mid = self.fresh(n.name + '_out')
        self.emit(dlc_type, n.name, inputs, [mid], attrs)
        self.from_nhwc(mid, n.outputs[0], n.name)

    def pool(self, n, kind):
        kernel = n.attr('kernel_shape') or [1, 1]
        strides = n.attr('strides') or [1] * len(kernel)
        pads = n.attr('pads') or [0] * (2 * len(kernel))
        half = len(pads) // 2
        pad_amount = []
        for i in range(half):
            pad_amount.extend([pads[i], pads[i + half]])
        attrs = [
            Attr('filter_size', _int_tensor(self.fresh('filter'), kernel,
                                            [len(kernel)]), 'tensor'),
            Attr('stride', _int_tensor(self.fresh('stride'), strides,
                                       [len(strides)]), 'tensor'),
            Attr('pad_amount', _int_tensor(self.fresh('pad'), pad_amount,
                                           [half, 2]), 'tensor'),
            Attr('padding_size_strategy', 5, 'int32'),
            Attr('pool_type', kind, 'string'),
        ]
        if kind == 'PoolAvg2d':
            attrs.append(Attr('count_pad_for_edges',
                              bool(n.attr('count_include_pad', 0)), 'boolean'))
        x = self.to_nhwc(n.inputs[0], n.name)
        mid = self.fresh(n.name + '_out')
        self.emit('Pool', n.name, [x], [mid], attrs)
        self.from_nhwc(mid, n.outputs[0], n.name)

    def resize(self, n):
        mode = n.attr('mode', 'nearest')
        scale_h = scale_w = 0.0
        if len(n.inputs) > 2 and n.inputs[2] and n.inputs[2] in self.consts:
            t = self.consts[n.inputs[2]]
            vals = struct.unpack_from('<%df' % (len(t.data) // 4), t.data, 0)
            if len(vals) == 4:
                scale_h, scale_w = float(vals[2]), float(vals[3])
        if (not scale_h or not scale_w) and len(n.inputs) > 3 and n.inputs[3] \
                and n.inputs[3] in self.consts:
            sizes = _ints_of(self.consts[n.inputs[3]])
            src = self.shapes.get(n.inputs[0])
            if src and len(sizes) == 4:
                scale_h = sizes[2] / float(src[2])
                scale_w = sizes[3] / float(src[3])
        if not scale_h or not scale_w:
            raise ToDlcError('Resize %r has neither scales nor sizes' % n.name)
        ctm = n.attr('coordinate_transformation_mode', 'half_pixel')
        attrs = [
            Attr('scale_height', scale_h, 'float32'),
            Attr('scale_width', scale_w, 'float32'),
            Attr('align_corners', ctm == 'align_corners', 'boolean'),
            Attr('half_pixel_centers', ctm == 'half_pixel', 'boolean'),
        ]
        dlc_type = 'ResizeNearestNeighbor' if mode == 'nearest' \
            else 'ResizeBilinear'
        x = self.to_nhwc(n.inputs[0], n.name)
        mid = self.fresh(n.name + '_out')
        self.emit(dlc_type, n.name, [x], [mid], attrs)
        self.from_nhwc(mid, n.outputs[0], n.name)

    def split(self, n):
        axis = int(n.attr('axis', 0))
        src_shape = self.shapes.get(n.inputs[0])
        if axis < 0 and src_shape:
            axis += len(src_shape)
        sizes = n.attr('split')
        if sizes is None and len(n.inputs) > 1 and n.inputs[1] in self.consts:
            sizes = _ints_of(self.consts[n.inputs[1]])
        if sizes is None:
            src = self.shapes.get(n.inputs[0])
            if src is None:
                raise ToDlcError('Split %r has no sizes' % n.name)
            k = len(n.outputs)
            sizes = [src[axis] // k] * k
        cuts = []
        acc = 0
        for s in sizes[:-1]:
            acc += s
            cuts.append(acc)
        attrs = [
            Attr('axis', axis, 'int32'),
            Attr('split_index', _int_tensor(self.fresh('split'), cuts,
                                            [len(cuts)]), 'tensor'),
        ]
        self.emit('Split', n.name, [n.inputs[0]], n.outputs, attrs)

    def slice_(self, n):
        src = self.shapes.get(n.inputs[0])
        if src is None:
            raise ToDlcError('Slice %r has an unknown input shape' % n.name)
        starts = _ints_of(self.const_tensor(n.inputs[1]))
        ends = _ints_of(self.const_tensor(n.inputs[2]))
        axes = _ints_of(self.const_tensor(n.inputs[3])) \
            if len(n.inputs) > 3 and n.inputs[3] else list(range(len(starts)))
        steps = _ints_of(self.const_tensor(n.inputs[4])) \
            if len(n.inputs) > 4 and n.inputs[4] else [1] * len(starts)
        ranges = []
        for dim in range(len(src)):
            if dim in axes:
                i = axes.index(dim)
                b, e, s = starts[i], ends[i], steps[i]
                if b < 0:
                    b += src[dim]
                if e < 0:
                    e += src[dim]
                e = min(e, src[dim])
            else:
                b, e, s = 0, src[dim], 1
            ranges.extend([b, e, s])
        attrs = [Attr('ranges', _int_tensor(self.fresh('ranges'), ranges,
                                            [len(src), 3], 'int32'),
                      'tensor')]
        self.emit('StridedSlice', n.name, [n.inputs[0]], n.outputs, attrs)

    def reshape(self, n):
        target = _ints_of(self.const_tensor(n.inputs[1]))
        src = self.shapes.get(n.inputs[0])
        if src is not None:
            target = list(target)
            for i, d in enumerate(target):
                if d == 0 and i < len(src):
                    target[i] = src[i]
        attrs = [Attr('shape', _int_tensor(self.fresh('shape'), target,
                                           [len(target)], 'int32'), 'tensor')]
        self.emit('Reshape', n.name, [n.inputs[0]], n.outputs, attrs)

    def gemm(self, n):
        w = self.const_tensor(n.inputs[1])
        if not int(n.attr('transB', 0)):
            raw, wshape = _transpose_bytes(w.data, w.shape, [1, 0], 4)
            w = Tensor(w.name, wshape, w.dtype, location=4, data=raw)
        self.static(w)
        inputs = [n.inputs[0], w.name]
        if len(n.inputs) > 2 and n.inputs[2]:
            inputs.append(self.static(self.consts[n.inputs[2]]))
        self.emit('FullyConnected', n.name, inputs, n.outputs)

    def node(self, n):
        t = n.op_type
        if t == 'Conv':
            return self.conv(n)
        if t == 'ConvTranspose':
            return self.conv(n, transposed=True)
        if t == 'MaxPool':
            return self.pool(n, 'PoolMax2d')
        if t in ('AveragePool', 'GlobalAveragePool'):
            if t == 'GlobalAveragePool':
                src = self.shapes.get(n.inputs[0])
                if src is None:
                    raise ToDlcError('GlobalAveragePool %r needs a shape'
                                     % n.name)
                n.attrs['kernel_shape'] = O.Attribute(
                    'kernel_shape', O.A_INTS, [src[2], src[3]])
            return self.pool(n, 'PoolAvg2d')
        if t == 'Resize':
            return self.resize(n)
        if t == 'Split':
            return self.split(n)
        if t == 'Slice':
            return self.slice_(n)
        if t == 'Reshape':
            return self.reshape(n)
        if t == 'Gemm':
            return self.gemm(n)
        if t in NEURON_FROM_ONNX:
            return self.emit('Neuron', n.name, [n.inputs[0]], n.outputs,
                             [Attr('neuron_type', NEURON_FROM_ONNX[t],
                                   'string')])
        if t == 'Clip':
            lo = hi = None
            if len(n.inputs) > 1 and n.inputs[1] in self.consts:
                lo = struct.unpack_from(
                    '<f', self.consts[n.inputs[1]].data, 0)[0]
            if len(n.inputs) > 2 and n.inputs[2] in self.consts:
                hi = struct.unpack_from(
                    '<f', self.consts[n.inputs[2]].data, 0)[0]
            lo = float(n.attr('min', 0.0) if lo is None else lo)
            hi = float(n.attr('max', 6.0) if hi is None else hi)
            return self.emit('Neuron', n.name, [n.inputs[0]], n.outputs,
                             [Attr('neuron_type', 'ReluMinMax', 'string'),
                              Attr('min_value', lo, 'float32'),
                              Attr('max_value', hi, 'float32')])
        if t in BINARY_FROM_ONNX:
            for name in n.inputs:
                if name in self.consts and name not in self.g.tensors:
                    self.static(self.consts[name])
            return self.emit('Eltwise_Binary', n.name, n.inputs, n.outputs,
                             [Attr('eltwise_type', BINARY_FROM_ONNX[t],
                                   'string')])
        if t in UNARY_FROM_ONNX:
            return self.emit('Eltwise_Unary', n.name, [n.inputs[0]], n.outputs,
                             [Attr('eltwise_type', UNARY_FROM_ONNX[t],
                                   'string')])
        if t == 'Concat':
            for name in n.inputs:
                if name in self.consts and name not in self.g.tensors:
                    self.static(self.consts[name])
            axis = int(n.attr('axis', 0))
            src = self.shapes.get(n.inputs[0])
            if axis < 0 and src:
                axis += len(src)
            return self.emit('Concat', n.name, n.inputs, n.outputs,
                             [Attr('axis', axis, 'int32')])
        if t == 'Transpose':
            perm = n.attr('perm') or []
            return self.emit('Transpose', n.name, [n.inputs[0]], n.outputs,
                             [Attr('perm', _int_tensor(self.fresh('perm'),
                                                       perm, [len(perm)]),
                                   'tensor')])
        if t == 'Softmax':
            axis = int(n.attr('axis', -1))
            src = self.shapes.get(n.inputs[0])
            if axis < 0 and src:
                axis += len(src)
            return self.emit('Softmax', n.name, [n.inputs[0]], n.outputs,
                             [Attr('axis', axis, 'int32'),
                              Attr('beta', 1.0, 'float32')])
        if t == 'MatMul':
            for name in n.inputs:
                if name in self.consts and name not in self.g.tensors:
                    self.static(self.consts[name])
            return self.emit('MatMul', n.name, n.inputs, n.outputs)
        if t == 'PRelu':
            self.static(self.consts[n.inputs[1]])
            return self.emit('Prelu', n.name, n.inputs, n.outputs)
        if t == 'BatchNormalization':
            raise ToDlcError(
                'BatchNormalization %r must be folded into the preceding '
                'convolution before conversion' % n.name)
        raise ToDlcError('unsupported ONNX op %r (node %r)' % (t, n.name))

    # -- driver -------------------------------------------------------------
    def run(self):
        for name, t in self.og.initializers.items():
            self.consts[name] = Tensor(name, list(t.dims), t.dtype,
                                       location=4, data=t.raw)
            self.shapes[name] = list(t.dims)
        for vi in self.og.inputs:
            shape = [d if d and d > 0 else 1 for d in vi.shape]
            dtype = O.DLC_FROM_DTYPE.get(vi.data_type, 'float32')
            self.tensor(vi.name, shape, dtype, location=0)
            self.shapes[vi.name] = shape

        for n in self.og.nodes:
            if n.op_type in FOLDABLE and self.fold(n):
                continue
            self.node(n)

        fold_transposes(self.g)

        # every tensor a node touches needs an entry in the tensor table
        for node in self.g.nodes:
            for name in list(node.inputs) + list(node.outputs):
                t = self.tensor(name, self.shapes.get(name))
                if t.location == 3 and name in self.consts and not t.data:
                    src = self.consts[name]
                    t.dtype = t.output_dtype = src.dtype
                    t.location = 4
                    t.data = src.data
                    t.shape = list(src.shape)
        shapes_mod.infer(self.g)
        return self.g


def fold_transposes(graph):
    """Drop Transpose pairs that compose to the identity."""
    consumers = {}
    for i, n in enumerate(graph.nodes):
        for name in n.inputs:
            consumers.setdefault(name, []).append(i)
    producer = {}
    for i, n in enumerate(graph.nodes):
        for name in n.outputs:
            producer[name] = i

    consumed_names = set()
    for n in graph.nodes:
        consumed_names.update(n.inputs)
    graph_outputs = {name for name in producer if name not in consumed_names}

    dead = set()
    rewrite = {}
    for i, n in enumerate(graph.nodes):
        if n.type != 'Transpose' or i in dead:
            continue
        if n.outputs[0] in graph_outputs:
            continue
        src = n.inputs[0]
        j = producer.get(src)
        if j is None or graph.nodes[j].type != 'Transpose' or j in dead:
            continue
        if len(consumers.get(src, [])) != 1:
            continue
        p1 = graph.nodes[j].ints('perm')
        p2 = n.ints('perm')
        if not p1 or not p2 or len(p1) != len(p2):
            continue
        if [p1[k] for k in p2] != list(range(len(p2))):
            continue
        rewrite[n.outputs[0]] = graph.nodes[j].inputs[0]
        dead.add(i)
        dead.add(j)

    def resolve(name):
        seen = set()
        while name in rewrite and name not in seen:
            seen.add(name)
            name = rewrite[name]
        return name

    rewrite = {k: resolve(k) for k in rewrite}
    kept = []
    for i, n in enumerate(graph.nodes):
        if i in dead:
            continue
        n.inputs = [rewrite.get(x, x) for x in n.inputs]
        kept.append(n)
    graph.nodes = kept
    return rewrite


def convert(onnx_model, metadata=None, keep_nchw_input=False):
    c = Converter(onnx_model, keep_nchw_input=keep_nchw_input)
    graph = c.run()
    model = Model()
    model.version = (4, 0)
    model.metadata = dict(metadata or {})
    model.metadata.setdefault(
        'converter-command',
        'onnx2dlc (opset %d, producer %s)' % (onnx_model.opset,
                                              onnx_model.producer or '?'))
    model.metadata.setdefault('converter-version', 'dlc2onnx_cpp')
    model.graphs.append(graph)
    report = {
        'nodes_in': len(onnx_model.graph.nodes),
        'nodes_out': len(graph.nodes),
        'folded_constants': len(c.consts),
        'tensors': len(graph.tensors),
        'warnings': c.warnings,
    }
    return model, report
