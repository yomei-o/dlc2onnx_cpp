// Reverse engineered DLC FlatBuffers field offsets; the C++ twin of
// python/dlc/schema.py.  Qualcomm ships no .fbs, so every number here is a
// vtable slot discovered by inspecting real containers.  Slot n lives at byte
// offset 4 + 2n, which is why the values start at 4 and step by 2.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>

namespace dlcflat {

// Data types encode the family in the high byte and the bit width in the low
// byte, spelled in hex digits: 0x0232 is float32, 0x0108 is uint8.
inline std::string data_type_name(int32_t code) {
    switch (code) {
        case 0x0508: return "boolean";
        case 0x0608: return "string";
        case 0x7fffffff: return "undefined";
        default: break;
    }
    const char* family = nullptr;
    switch ((code >> 8) & 0xff) {
        case 0x00: family = "int"; break;
        case 0x01: family = "uint"; break;
        case 0x02: family = "float"; break;
        case 0x03: family = "qint"; break;
        case 0x04: family = "quint"; break;
        default: break;
    }
    const int low = code & 0xff;
    const int width = ((low >> 4) & 0xf) * 10 + (low & 0xf);
    if (!family || width == 0) return "unknown";
    return std::string(family) + std::to_string(width);
}

inline int32_t data_type_code(const std::string& name) {
    static std::map<std::string, int32_t> table;
    if (table.empty()) {
        const char* families[] = {"int", "uint", "float", "qint", "quint"};
        for (int f = 0; f < 5; ++f) {
            for (int w : {4, 8, 16, 32, 64}) {
                const int low = (w / 10) * 16 + (w % 10);
                table[std::string(families[f]) + std::to_string(w)] =
                    (f << 8) | low;
            }
        }
        table["boolean"] = 0x0508;
        table["string"] = 0x0608;
        table["undefined"] = 0x7fffffff;
    }
    auto it = table.find(name);
    if (it == table.end())
        throw std::runtime_error("no DLC data type code for '" + name + "'");
    return it->second;
}

inline size_t dtype_size(const std::string& name) {
    for (int n : {64, 32, 16, 8, 4}) {
        const std::string suffix = std::to_string(n);
        if (name.size() >= suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
            return n / 8 ? static_cast<size_t>(n / 8) : 1;
    }
    if (name == "boolean") return 1;
    return 0;
}

// v4: model = NETD flatbuffer, weights = NETP / NR64 flatbuffer
namespace v4 {
enum {
    MODEL_GRAPHS = 4,

    GRAPH_NAME = 4,
    GRAPH_NODES = 6,
    GRAPH_TENSORS = 8,

    NODE_NAME = 4,
    NODE_TYPE = 6,
    NODE_INPUTS = 8,
    NODE_OUTPUTS = 10,
    NODE_ATTRIBUTES = 12,

    ATTR_NAME = 4,
    ATTR_KIND = 6,      // 0 = scalar Value, 1 = Tensor
    ATTR_FLAG = 8,
    ATTR_VALUE = 10,
    ATTR_TENSOR = 12,

    VALUE_KIND = 4,
    VALUE_INT32 = 6,
    VALUE_FLOAT32 = 8,
    VALUE_STRING = 10,

    TENSOR_UNK1 = 4,
    TENSOR_NAME = 6,
    TENSOR_LOCATION = 8,
    TENSOR_SHAPE = 10,
    TENSOR_UNK2 = 12,
    TENSOR_INFO = 14,
    TENSOR_DTYPE = 16,
    TENSOR_OUTPUT_DTYPE = 18,

    INFO_I1 = 4,
    INFO_B1 = 6,
    INFO_A = 8,         // per tensor encoding
    INFO_B = 10,        // per axis encoding list

    // pinned against models/sample.dlc, where (0 + offset) * scale reproduces
    // the stored min and (255 + offset) * scale the stored max
    ENC_BITWIDTH = 4,
    ENC_MIN = 6,
    ENC_MAX = 8,
    ENC_SCALE = 10,
    ENC_OFFSET = 12,

    AXIS_ENC_I1 = 4,
    AXIS_ENC_LIST = 6,

    PARAMS64_BUFFERS = 4,
    PARAMS64_PARAMS = 6,
    BUFFER_BYTES = 4,

    PARAMS_GRAPHS = 4,
    GPARAMS_NAME = 4,
    GPARAMS_TENSORS = 6,
    GPARAMS_NODES = 8,
    NPARAMS_TENSORS = 4,
    TDATA_NAME = 4,
    TDATA_BYTES = 6
};
}  // namespace v4

// v3: one graph per container, weights attached per node
namespace v3 {
enum {
    MODEL_UNK1 = 4,
    MODEL_NODES = 6,
    MODEL_ATTRIBUTES = 12,

    NODE_INDEX = 4,
    NODE_NAME = 6,
    NODE_TYPE = 8,
    NODE_INPUTS = 10,
    NODE_OUTPUTS = 12,
    NODE_ATTRIBUTES = 14,

    TENSOR_NAME = 4,
    TENSOR_SHAPE = 6,
    TENSOR_DATA = 8,
    TENSOR_ATTRIBUTES = 10,

    TDATA_DTYPE = 4,
    TDATA_BYTES = 6,
    TDATA_FLOATS = 8,

    ATTR_NAME = 4,
    ATTR_TYPE = 6,
    ATTR_BOOL = 8,
    ATTR_INT32 = 10,
    ATTR_UINT32 = 12,
    ATTR_FLOAT32 = 14,
    ATTR_STRING = 16,
    ATTR_UNK6 = 18,
    ATTR_BYTE_LIST = 20,
    ATTR_INT32_LIST = 22,
    ATTR_FLOAT32_LIST = 24,
    ATTR_ATTRIBUTES = 28,

    T_BOOL = 1,
    T_INT32 = 2,
    T_UINT32 = 3,
    T_FLOAT32 = 4,
    T_STRING = 5,
    T_BYTE_LIST = 7,
    T_INT32_LIST = 8,
    T_FLOAT32_LIST = 9,
    T_ATTRIBUTES = 11,

    PARAMS_NODES = 4,
    NPARAMS_NAME = 4,
    NPARAMS_WEIGHTS = 6
};

// v3 names element types with a small enum instead of the 16 bit code
inline std::string dtype_name(uint8_t code) {
    switch (code) {
        case 6: return "uint8";
        case 9: return "float32";
        case 10: return "float16";
        case 11: return "int32";
        case 12: return "int8";
        case 13: return "uint32";
        default: return "float32";
    }
}
}  // namespace v3

}  // namespace dlcflat
