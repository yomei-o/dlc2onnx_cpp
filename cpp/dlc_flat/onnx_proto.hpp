// Minimal ONNX writer; the C++ twin of python/dlc/onnx_proto.py.
//
// Emits a ModelProto by hand rather than linking libonnx, so the converter has
// no dependencies at all.  Only the protobuf wire types ONNX needs are here:
// varint (0), length delimited (2) and fixed32 (5).
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace dlcflat {
namespace onnxpb {

using Bytes = std::vector<uint8_t>;

// TensorProto.DataType
enum {
    FLOAT = 1, UINT8 = 2, INT8 = 3, UINT16 = 4, INT16 = 5, INT32 = 6,
    INT64 = 7, STRING = 8, BOOL = 9, FLOAT16 = 10, DOUBLE = 11, UINT32 = 12,
    UINT64 = 13
};

// AttributeProto.AttributeType
enum {
    A_FLOAT = 1, A_INT = 2, A_STRING = 3, A_TENSOR = 4, A_FLOATS = 6,
    A_INTS = 7, A_STRINGS = 8
};

inline int dtype_from_dlc(const std::string& name) {
    static const std::map<std::string, int> table = {
        {"float32", FLOAT}, {"float16", FLOAT16}, {"float64", DOUBLE},
        {"int8", INT8}, {"int16", INT16}, {"int32", INT32}, {"int64", INT64},
        {"uint8", UINT8}, {"uint16", UINT16}, {"uint32", UINT32},
        {"uint64", UINT64}, {"boolean", BOOL},
        {"qint8", INT8}, {"qint16", INT16}, {"qint32", INT32},
        {"quint8", UINT8}, {"quint16", UINT16}, {"quint32", UINT32},
    };
    auto it = table.find(name);
    if (it == table.end())
        throw std::runtime_error("no ONNX type for '" + name + "'");
    return it->second;
}

inline void put_varint(Bytes& out, uint64_t v) {
    for (;;) {
        const uint8_t b = static_cast<uint8_t>(v & 0x7F);
        v >>= 7;
        if (v) {
            out.push_back(b | 0x80);
        } else {
            out.push_back(b);
            return;
        }
    }
}

inline void put_tag(Bytes& out, int field, int wire) {
    put_varint(out, static_cast<uint64_t>(field) << 3 | wire);
}

inline void varint(Bytes& out, int field, int64_t v) {
    put_tag(out, field, 0);
    put_varint(out, static_cast<uint64_t>(v));
}

inline void blob(Bytes& out, int field, const uint8_t* p, size_t n) {
    put_tag(out, field, 2);
    put_varint(out, n);
    out.insert(out.end(), p, p + n);
}

inline void blob(Bytes& out, int field, const Bytes& b) {
    blob(out, field, b.data(), b.size());
}

inline void blob(Bytes& out, int field, const std::string& s) {
    blob(out, field, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

inline void fixed32(Bytes& out, int field, float v) {
    put_tag(out, field, 5);
    uint8_t tmp[4];
    std::memcpy(tmp, &v, 4);
    out.insert(out.end(), tmp, tmp + 4);
}

inline void packed_i64(Bytes& out, int field, const std::vector<int64_t>& v) {
    Bytes body;
    for (int64_t x : v) put_varint(body, static_cast<uint64_t>(x));
    blob(out, field, body);
}

inline void packed_f32(Bytes& out, int field, const std::vector<float>& v) {
    Bytes body(v.size() * 4);
    if (!v.empty()) std::memcpy(body.data(), v.data(), body.size());
    blob(out, field, body);
}

// -- messages ---------------------------------------------------------------
inline Bytes tensor_proto(const std::string& name,
                          const std::vector<int64_t>& dims, int data_type,
                          const Bytes& raw) {
    Bytes out;
    for (int64_t d : dims) varint(out, 1, d);
    varint(out, 2, data_type);
    blob(out, 8, name);
    blob(out, 9, raw);
    return out;
}

struct Attribute {
    std::string name;
    int kind = A_INT;
    int64_t i = 0;
    float f = 0.0f;
    std::string s;
    std::vector<int64_t> ints;
    std::vector<float> floats;
};

inline Attribute attr_int(const std::string& name, int64_t v) {
    Attribute a;
    a.name = name;
    a.kind = A_INT;
    a.i = v;
    return a;
}

inline Attribute attr_float(const std::string& name, float v) {
    Attribute a;
    a.name = name;
    a.kind = A_FLOAT;
    a.f = v;
    return a;
}

inline Attribute attr_string(const std::string& name, const std::string& v) {
    Attribute a;
    a.name = name;
    a.kind = A_STRING;
    a.s = v;
    return a;
}

inline Attribute attr_ints(const std::string& name,
                           const std::vector<int64_t>& v) {
    Attribute a;
    a.name = name;
    a.kind = A_INTS;
    a.ints = v;
    return a;
}

inline Attribute attr_ints(const std::string& name,
                           const std::vector<int32_t>& v) {
    std::vector<int64_t> wide(v.begin(), v.end());
    return attr_ints(name, wide);
}

inline Bytes attribute_proto(const Attribute& a) {
    Bytes out;
    blob(out, 1, a.name);
    switch (a.kind) {
        case A_INT: varint(out, 3, a.i); break;
        case A_FLOAT: fixed32(out, 2, a.f); break;
        case A_STRING: blob(out, 4, a.s); break;
        case A_INTS: packed_i64(out, 8, a.ints); break;
        case A_FLOATS: packed_f32(out, 7, a.floats); break;
        default: throw std::runtime_error("unsupported ONNX attribute type");
    }
    varint(out, 20, a.kind);
    return out;
}

inline Bytes node_proto(const std::string& op_type,
                        const std::vector<std::string>& inputs,
                        const std::vector<std::string>& outputs,
                        const std::string& name,
                        const std::vector<Attribute>& attributes) {
    Bytes out;
    for (const std::string& i : inputs) blob(out, 1, i);
    for (const std::string& o : outputs) blob(out, 2, o);
    if (!name.empty()) blob(out, 3, name);
    blob(out, 4, op_type);
    for (const Attribute& a : attributes) blob(out, 5, attribute_proto(a));
    return out;
}

inline Bytes value_info(const std::string& name, int elem_type,
                        const std::vector<int32_t>& shape) {
    Bytes dims;
    for (size_t i = 0; i < shape.size(); ++i) {
        Bytes dim;
        if (shape[i] < 0) {
            blob(dim, 2, "d" + std::to_string(i));
        } else {
            varint(dim, 1, shape[i]);
        }
        blob(dims, 1, dim);
    }
    Bytes tensor_type;
    varint(tensor_type, 1, elem_type);
    blob(tensor_type, 2, dims);
    Bytes type_proto;
    blob(type_proto, 1, tensor_type);
    Bytes out;
    blob(out, 1, name);
    blob(out, 2, type_proto);
    return out;
}

inline Bytes graph_proto(const std::vector<Bytes>& nodes,
                         const std::string& name,
                         const std::vector<Bytes>& initializers,
                         const std::vector<Bytes>& inputs,
                         const std::vector<Bytes>& outputs) {
    Bytes out;
    for (const Bytes& n : nodes) blob(out, 1, n);
    blob(out, 2, name);
    for (const Bytes& t : initializers) blob(out, 5, t);
    for (const Bytes& v : inputs) blob(out, 11, v);
    for (const Bytes& v : outputs) blob(out, 12, v);
    return out;
}

inline Bytes model_proto(const Bytes& graph, int ir_version, int opset,
                         const std::string& producer = "dlc2onnx",
                         const std::string& producer_version = "0.1",
                         const std::string& doc = std::string()) {
    Bytes out;
    varint(out, 1, ir_version);
    blob(out, 2, producer);
    blob(out, 3, producer_version);
    if (!doc.empty()) blob(out, 6, doc);
    blob(out, 7, graph);
    Bytes opset_entry;
    blob(opset_entry, 1, std::string());
    varint(opset_entry, 2, opset);
    blob(out, 8, opset_entry);
    return out;
}

}  // namespace onnxpb
}  // namespace dlcflat
