"""Minimal ONNX writer.

Emits a ModelProto by hand rather than depending on the onnx package, so the
converter runs anywhere Python does and stays line for line comparable with the
C++ port in cpp/dlc_flat/onnx_proto.hpp.

Only the protobuf wire types ONNX actually needs are implemented: varint (0)
and length delimited (2), plus fixed32 (5) for float attributes.
"""

import struct

# TensorProto.DataType
FLOAT = 1
UINT8 = 2
INT8 = 3
UINT16 = 4
INT16 = 5
INT32 = 6
INT64 = 7
STRING = 8
BOOL = 9
FLOAT16 = 10
DOUBLE = 11
UINT32 = 12
UINT64 = 13

DTYPE_FROM_DLC = {
    'float32': FLOAT,
    'float16': FLOAT16,
    'int8': INT8,
    'int16': INT16,
    'int32': INT32,
    'int64': INT64,
    'uint8': UINT8,
    'uint16': UINT16,
    'uint32': UINT32,
    'uint64': UINT64,
    'boolean': BOOL,
    'qint8': INT8,
    'qint16': INT16,
    'qint32': INT32,
    'quint8': UINT8,
    'quint16': UINT16,
    'quint32': UINT32,
}

# AttributeProto.AttributeType
A_FLOAT = 1
A_INT = 2
A_STRING = 3
A_TENSOR = 4
A_FLOATS = 6
A_INTS = 7
A_STRINGS = 8


def _varint(v):
    if v < 0:
        v += 1 << 64
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _tag(field, wire):
    return _varint(field << 3 | wire)


def varint(field, v):
    return _tag(field, 0) + _varint(v)


def blob(field, b):
    if isinstance(b, str):
        b = b.encode('utf-8')
    return _tag(field, 2) + _varint(len(b)) + b


def fixed32(field, v):
    return _tag(field, 5) + struct.pack('<f', v)


def packed_i64(field, values):
    body = b''.join(_varint(v) for v in values)
    return _tag(field, 2) + _varint(len(body)) + body


def packed_f32(field, values):
    body = struct.pack('<%df' % len(values), *values)
    return _tag(field, 2) + _varint(len(body)) + body


# ---------------------------------------------------------------------------
def tensor_proto(name, dims, data_type, raw):
    """TensorProto with raw_data; ONNX requires little endian raw bytes."""
    out = b''.join(varint(1, d) for d in dims)
    out += varint(2, data_type)
    out += blob(8, name)
    out += blob(9, bytes(raw))
    return out


def attribute(name, value, kind=None):
    """AttributeProto.  kind is inferred from value when omitted."""
    out = blob(1, name)
    if kind is None:
        if isinstance(value, bool):
            kind = A_INT
        elif isinstance(value, int):
            kind = A_INT
        elif isinstance(value, float):
            kind = A_FLOAT
        elif isinstance(value, (str, bytes)):
            kind = A_STRING
        elif isinstance(value, (list, tuple)):
            kind = A_FLOATS if any(isinstance(v, float) for v in value) \
                else A_INTS
        else:
            raise TypeError('cannot infer attribute type for %r' % (value,))
    if kind == A_INT:
        out += varint(3, int(value))
    elif kind == A_FLOAT:
        out += fixed32(2, float(value))
    elif kind == A_STRING:
        out += blob(4, value)
    elif kind == A_TENSOR:
        out += blob(5, value)
    elif kind == A_INTS:
        out += packed_i64(8, [int(v) for v in value])
    elif kind == A_FLOATS:
        out += packed_f32(7, [float(v) for v in value])
    elif kind == A_STRINGS:
        for v in value:
            out += blob(9, v)
    else:
        raise TypeError('unsupported attribute type %r' % (kind,))
    out += varint(20, kind)
    return out


def node_proto(op_type, inputs, outputs, name='', attributes=(), domain=''):
    out = b''
    for i in inputs:
        out += blob(1, i)
    for o in outputs:
        out += blob(2, o)
    if name:
        out += blob(3, name)
    out += blob(4, op_type)
    for a in attributes:
        out += blob(5, a)
    if domain:
        out += blob(7, domain)
    return out


def value_info(name, elem_type, shape):
    """ValueInfoProto.  A None or negative dim becomes a symbolic dimension."""
    dims = b''
    for i, d in enumerate(shape or []):
        if d is None or d < 0:
            dims += blob(1, blob(2, 'd%d' % i))
        else:
            dims += blob(1, varint(1, d))
    tensor_type = varint(1, elem_type) + blob(2, dims)
    type_proto = blob(1, tensor_type)
    return blob(1, name) + blob(2, type_proto)


def graph_proto(nodes, name, initializers, inputs, outputs, value_infos=()):
    out = b''
    for n in nodes:
        out += blob(1, n)
    out += blob(2, name)
    for t in initializers:
        out += blob(5, t)
    for v in inputs:
        out += blob(11, v)
    for v in outputs:
        out += blob(12, v)
    for v in value_infos:
        out += blob(13, v)
    return out


def model_proto(graph, ir_version=7, opset=13, producer='dlc2onnx',
                producer_version='0.1', doc=''):
    out = varint(1, ir_version)
    out += blob(2, producer)
    out += blob(3, producer_version)
    if doc:
        out += blob(6, doc)
    out += blob(7, graph)
    out += blob(8, blob(1, '') + varint(2, opset))
    return out
