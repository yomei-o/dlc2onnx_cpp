"""Minimal ONNX reader.

The mirror image of onnx_proto.py: a generic protobuf field walker plus just
enough ONNX message knowledge to rebuild a graph.  Keeping it dependency free
means onnx2dlc runs in the same places dlc2onnx does, and keeps the Python and
C++ ports line for line comparable.
"""

import struct

from .onnx_proto import (FLOAT, UINT8, INT8, UINT16, INT16, INT32, INT64,
                         STRING, BOOL, FLOAT16, DOUBLE, UINT32, UINT64,
                         A_FLOAT, A_INT, A_STRING, A_TENSOR, A_FLOATS,
                         A_INTS, A_STRINGS)

DLC_FROM_DTYPE = {
    FLOAT: 'float32',
    FLOAT16: 'float16',
    DOUBLE: 'float64',
    INT8: 'int8',
    INT16: 'int16',
    INT32: 'int32',
    INT64: 'int64',
    UINT8: 'uint8',
    UINT16: 'uint16',
    UINT32: 'uint32',
    UINT64: 'uint64',
    BOOL: 'boolean',
}

ITEMSIZE = {
    FLOAT: 4, FLOAT16: 2, DOUBLE: 8,
    INT8: 1, INT16: 2, INT32: 4, INT64: 8,
    UINT8: 1, UINT16: 2, UINT32: 4, UINT64: 8,
    BOOL: 1,
}


class OnnxError(Exception):
    pass


def _varint(buf, pos):
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, pos
        shift += 7


def fields(buf, start=0, end=None):
    """Decode a protobuf message into {field number: [value, ...]}.

    Values are ints for varint/fixed fields and memoryview slices for length
    delimited ones, so nested messages cost nothing until they are read.
    """
    if end is None:
        end = len(buf)
    out = {}
    pos = start
    while pos < end:
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, pos = _varint(buf, pos)
        elif wire == 1:
            v = struct.unpack_from('<Q', buf, pos)[0]
            pos += 8
        elif wire == 2:
            n, pos = _varint(buf, pos)
            v = buf[pos:pos + n]
            pos += n
        elif wire == 5:
            v = struct.unpack_from('<I', buf, pos)[0]
            pos += 4
        else:
            raise OnnxError('unsupported protobuf wire type %d' % wire)
        out.setdefault(field, []).append(v)
    return out


def _first(f, num, default=None):
    v = f.get(num)
    return v[0] if v else default


def _str(f, num, default=''):
    v = _first(f, num)
    return bytes(v).decode('utf-8', 'replace') if v is not None else default


def _unpack_packed(raw, fmt):
    n = len(raw) // struct.calcsize(fmt)
    return list(struct.unpack_from('<%d%s' % (n, fmt), raw, 0))


def _varints(raw):
    out = []
    pos = 0
    while pos < len(raw):
        v, pos = _varint(raw, pos)
        if v >= 1 << 63:
            v -= 1 << 64
        out.append(v)
    return out


class Tensor:
    def __init__(self, name, dims, data_type, raw):
        self.name = name
        self.dims = dims
        self.data_type = data_type
        self.raw = raw

    @property
    def dtype(self):
        return DLC_FROM_DTYPE.get(self.data_type, 'unknown')

    @property
    def count(self):
        n = 1
        for d in self.dims:
            n *= d
        return n

    def ints(self):
        if self.data_type == INT64:
            return list(struct.unpack_from('<%dq' % self.count, self.raw, 0))
        if self.data_type == INT32:
            return list(struct.unpack_from('<%di' % self.count, self.raw, 0))
        raise OnnxError('tensor %r is not integral' % self.name)

    def floats(self):
        return list(struct.unpack_from('<%df' % self.count, self.raw, 0))

    def __repr__(self):
        return 'Tensor(%s, %s, %s)' % (self.name, self.dims, self.dtype)


def _tensor(raw):
    f = fields(raw)
    dims = [v for v in f.get(1, [])]
    data_type = _first(f, 2, FLOAT)
    name = _str(f, 8)
    data = _first(f, 9)
    if data is not None:
        blob = bytes(data)
    elif 4 in f:                       # float_data
        blob = struct.pack('<%df' % len(f[4]),
                           *[struct.unpack('<f', struct.pack('<I', v))[0]
                             for v in f[4]])
    elif 7 in f:                       # int64_data, packed or repeated
        vals = _varints(f[7][0]) if len(f[7]) == 1 and \
            isinstance(f[7][0], (bytes, memoryview)) else list(f[7])
        blob = struct.pack('<%dq' % len(vals), *vals)
    elif 5 in f:                       # int32_data
        vals = list(f[5])
        blob = struct.pack('<%di' % len(vals), *vals)
    else:
        blob = b''
    if _first(f, 14):
        raise OnnxError('tensor %r uses external data, which is not supported'
                        % name)
    return Tensor(name, dims, data_type, blob)


class Attribute:
    def __init__(self, name, kind, value):
        self.name = name
        self.kind = kind
        self.value = value

    def __repr__(self):
        return '%s=%r' % (self.name, self.value)


def _attribute(raw):
    f = fields(raw)
    name = _str(f, 1)
    kind = _first(f, 20, 0)
    if kind == A_FLOAT:
        bits = _first(f, 2, 0)
        return Attribute(name, kind, struct.unpack('<f',
                                                   struct.pack('<I', bits))[0])
    if kind == A_INT:
        v = _first(f, 3, 0)
        if v >= 1 << 63:
            v -= 1 << 64
        return Attribute(name, kind, v)
    if kind == A_STRING:
        return Attribute(name, kind, _str(f, 4))
    if kind == A_TENSOR:
        return Attribute(name, kind, _tensor(_first(f, 5)))
    if kind == A_FLOATS:
        vals = []
        for v in f.get(7, []):
            if isinstance(v, int):
                vals.append(struct.unpack('<f', struct.pack('<I', v))[0])
            else:
                vals.extend(_unpack_packed(bytes(v), 'f'))
        return Attribute(name, kind, vals)
    if kind == A_INTS:
        vals = []
        for v in f.get(8, []):
            if isinstance(v, int):
                vals.append(v - (1 << 64) if v >= 1 << 63 else v)
            else:
                vals.extend(_varints(bytes(v)))
        return Attribute(name, kind, vals)
    if kind == A_STRINGS:
        return Attribute(name, kind,
                         [bytes(v).decode('utf-8', 'replace')
                          for v in f.get(9, [])])
    return Attribute(name, kind, None)


class Node:
    def __init__(self, op_type, inputs, outputs, name, attrs, domain):
        self.op_type = op_type
        self.inputs = inputs
        self.outputs = outputs
        self.name = name
        self.attrs = {a.name: a for a in attrs}
        self.domain = domain

    def attr(self, name, default=None):
        a = self.attrs.get(name)
        return default if a is None else a.value

    def __repr__(self):
        return 'Node(%s: %s, in=%s, out=%s)' % (
            self.op_type, self.name, self.inputs, self.outputs)


class ValueInfo:
    def __init__(self, name, data_type, shape):
        self.name = name
        self.data_type = data_type
        self.shape = shape

    def __repr__(self):
        return 'ValueInfo(%s, %s, %s)' % (self.name, self.data_type,
                                          self.shape)


def _value_info(raw):
    f = fields(raw)
    name = _str(f, 1)
    tp = _first(f, 2)
    if tp is None:
        return ValueInfo(name, FLOAT, [])
    tf = fields(tp)
    tensor_type = _first(tf, 1)
    if tensor_type is None:
        return ValueInfo(name, FLOAT, [])
    ttf = fields(tensor_type)
    elem = _first(ttf, 1, FLOAT)
    shape = []
    sp = _first(ttf, 2)
    if sp is not None:
        for dim in fields(sp).get(1, []):
            df = fields(dim)
            if 1 in df:
                shape.append(df[1][0])
            else:
                shape.append(-1)
    return ValueInfo(name, elem, shape)


class Graph:
    def __init__(self):
        self.name = ''
        self.nodes = []
        self.initializers = {}
        self.inputs = []
        self.outputs = []
        self.value_info = {}

    def shape_of(self, name):
        for v in list(self.inputs) + list(self.outputs):
            if v.name == name:
                return v.shape
        v = self.value_info.get(name)
        if v is not None:
            return v.shape
        t = self.initializers.get(name)
        return list(t.dims) if t is not None else None


class Model:
    def __init__(self):
        self.ir_version = 0
        self.opset = 0
        self.producer = ''
        self.graph = None


def load(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        raw = bytes(path_or_bytes)
    else:
        with open(path_or_bytes, 'rb') as f:
            raw = f.read()

    f = fields(raw)
    model = Model()
    model.ir_version = _first(f, 1, 0)
    model.producer = _str(f, 2)
    for entry in f.get(8, []):
        ef = fields(entry)
        domain = _str(ef, 1)
        if domain in ('', 'ai.onnx'):
            model.opset = _first(ef, 2, 0)

    gp = _first(f, 7)
    if gp is None:
        raise OnnxError('model has no graph')
    gf = fields(gp)
    g = Graph()
    g.name = _str(gf, 2)
    for raw_node in gf.get(1, []):
        nf = fields(raw_node)
        g.nodes.append(Node(
            _str(nf, 4),
            [bytes(v).decode('utf-8', 'replace') for v in nf.get(1, [])],
            [bytes(v).decode('utf-8', 'replace') for v in nf.get(2, [])],
            _str(nf, 3),
            [_attribute(a) for a in nf.get(5, [])],
            _str(nf, 7)))
    for raw_init in gf.get(5, []):
        t = _tensor(raw_init)
        g.initializers[t.name] = t
    for raw_vi in gf.get(11, []):
        g.inputs.append(_value_info(raw_vi))
    for raw_vi in gf.get(12, []):
        g.outputs.append(_value_info(raw_vi))
    for raw_vi in gf.get(13, []):
        v = _value_info(raw_vi)
        g.value_info[v.name] = v
    # ONNX lists initializers among the graph inputs; SNPE does not
    g.inputs = [v for v in g.inputs if v.name not in g.initializers]
    model.graph = g
    return model
