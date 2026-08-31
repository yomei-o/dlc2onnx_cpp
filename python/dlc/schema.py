"""Reverse engineered DLC FlatBuffers field offsets.

Qualcomm ships no .fbs, so every number below is a vtable slot discovered by
inspecting real containers.  Slot n of a table lives at offset 4 + 2*n, which is
why the values start at 4 and step by 2.  Layout cross-checked against Netron's
dlc-schema.js (MIT) and verified byte-for-byte on the models in models/.
"""

# ---------------------------------------------------------------------------
# data types: high byte is the family, low byte the width in bits.
_FAMILY = {0x00: 'int', 0x01: 'uint', 0x02: 'float', 0x03: 'qint', 0x04: 'quint'}

_DTYPE_EXTRA = {
    0x0508: 'boolean',
    0x0608: 'string',
    0x7fffffff: 'undefined',
}


def data_type(code):
    if code in _DTYPE_EXTRA:
        return _DTYPE_EXTRA[code]
    family = _FAMILY.get((code >> 8) & 0xff)
    # the low byte spells the bit width in hex digits: 0x32 -> 32, 0x08 -> 8
    width = int('%02x' % (code & 0xff))
    if family is None or width == 0:
        return 'unknown(0x%x)' % code
    return '%s%d' % (family, width)


_CODE_FROM_NAME = None


def dtype_code(name):
    """Inverse of data_type()."""
    global _CODE_FROM_NAME
    if _CODE_FROM_NAME is None:
        table = {}
        for fam, prefix in _FAMILY.items():
            for width in (4, 8, 16, 32, 64):
                code = fam << 8 | int(str(width), 16)
                table['%s%d' % (prefix, width)] = code
        table.update({v: k for k, v in _DTYPE_EXTRA.items()})
        _CODE_FROM_NAME = table
    if name not in _CODE_FROM_NAME:
        raise KeyError('no DLC data type code for %r' % name)
    return _CODE_FROM_NAME[name]


def dtype_size(name):
    for n in (64, 32, 16, 8, 4):
        if name.endswith(str(n)):
            return max(1, n // 8)
    if name == 'boolean':
        return 1
    return 0


# ---------------------------------------------------------------------------
# v4: model = NETD flatbuffer, weights = NETP / NR64 flatbuffer
class V4:
    MODEL_GRAPHS = 4

    GRAPH_NAME = 4
    GRAPH_NODES = 6
    GRAPH_TENSORS = 8

    NODE_NAME = 4
    NODE_TYPE = 6
    NODE_INPUTS = 8
    NODE_OUTPUTS = 10
    NODE_ATTRIBUTES = 12

    ATTR_NAME = 4
    ATTR_KIND = 6          # 0 = scalar Value, 1 = Tensor
    ATTR_FLAG = 8
    ATTR_VALUE = 10
    ATTR_TENSOR = 12

    VALUE_KIND = 4
    VALUE_INT32 = 6
    VALUE_FLOAT32 = 8
    VALUE_STRING = 10

    TENSOR_UNK1 = 4
    TENSOR_NAME = 6
    TENSOR_LOCATION = 8    # 0 = graph input, 3 = activation, 4 = static weight
    TENSOR_SHAPE = 10
    TENSOR_UNK2 = 12
    TENSOR_INFO = 14
    TENSOR_DTYPE = 16
    TENSOR_OUTPUT_DTYPE = 18

    INFO_I1 = 4
    INFO_B1 = 6
    INFO_A = 8             # TensorInfo1: per tensor quantisation encoding
    INFO_B = 10            # TensorInfo2: per axis encoding list

    # field order pinned against models/sample.dlc, where
    # (0 + offset) * scale reproduces min and (255 + offset) * scale the max
    ENC_BITWIDTH = 4
    ENC_MIN = 6
    ENC_MAX = 8
    ENC_SCALE = 10
    ENC_OFFSET = 12

    AXIS_ENC_I1 = 4
    AXIS_ENC_LIST = 6

    PARAMS64_BUFFERS = 4
    PARAMS64_PARAMS = 6

    BUFFER_BYTES = 4

    PARAMS_GRAPHS = 4
    GPARAMS_NAME = 4
    GPARAMS_TENSORS = 6
    GPARAMS_NODES = 8
    NPARAMS_TENSORS = 4
    TDATA_NAME = 4
    TDATA_BYTES = 6


# ---------------------------------------------------------------------------
# v3: older layout, one graph per container, weights attached per node
class V3:
    MODEL_UNK1 = 4
    MODEL_NODES = 6
    MODEL_UNK2 = 8
    MODEL_UNK3 = 10
    MODEL_ATTRIBUTES = 12

    NODE_INDEX = 4
    NODE_NAME = 6
    NODE_TYPE = 8
    NODE_INPUTS = 10
    NODE_OUTPUTS = 12
    NODE_ATTRIBUTES = 14

    TENSOR_NAME = 4
    TENSOR_SHAPE = 6
    TENSOR_DATA = 8
    TENSOR_ATTRIBUTES = 10

    TDATA_DTYPE = 4
    TDATA_BYTES = 6
    TDATA_FLOATS = 8

    ATTR_NAME = 4
    ATTR_TYPE = 6
    ATTR_BOOL = 8
    ATTR_INT32 = 10
    ATTR_UINT32 = 12
    ATTR_FLOAT32 = 14
    ATTR_STRING = 16
    ATTR_UNK6 = 18
    ATTR_BYTE_LIST = 20
    ATTR_INT32_LIST = 22
    ATTR_FLOAT32_LIST = 24
    ATTR_UNK10 = 26
    ATTR_ATTRIBUTES = 28

    PARAMS_NODES = 4
    NPARAMS_NAME = 4
    NPARAMS_WEIGHTS = 6

    # v3 stores tensor element types as a small enum, not the 16 bit code
    DTYPE = {6: 'uint8', 9: 'float32', 10: 'float16', 11: 'int32',
             12: 'int8', 13: 'uint32'}

    # attribute type tags used by the v3 encoding
    T_BOOL = 1
    T_INT32 = 2
    T_UINT32 = 3
    T_FLOAT32 = 4
    T_STRING = 5
    T_BYTE_LIST = 7
    T_INT32_LIST = 8
    T_FLOAT32_LIST = 9
    T_ATTRIBUTES = 11
