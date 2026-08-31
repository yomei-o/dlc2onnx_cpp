// Minimal ONNX reader; the C++ twin of python/dlc/onnx_read.py.
//
// The mirror image of onnx_proto.hpp: a generic protobuf field walker plus just
// enough ONNX message knowledge to rebuild a graph, so onnx2dlc runs with no
// dependencies either.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "onnx_proto.hpp"

namespace dlcflat {
namespace onnxin {

using Bytes = std::vector<uint8_t>;

struct Value {
    uint64_t u = 0;              // varint / fixed payload
    const uint8_t* p = nullptr;  // length delimited payload
    size_t n = 0;
};

using Fields = std::map<int, std::vector<Value>>;

inline uint64_t read_varint(const uint8_t* buf, size_t& pos, size_t end) {
    uint64_t v = 0;
    int shift = 0;
    for (;;) {
        if (pos >= end) throw std::runtime_error("truncated protobuf varint");
        const uint8_t b = buf[pos++];
        v |= static_cast<uint64_t>(b & 0x7F) << shift;
        if (!(b & 0x80)) return v;
        shift += 7;
    }
}

// Decode a protobuf message into {field number: [value, ...]}.  Nested
// messages stay as slices and cost nothing until they are read.
inline Fields decode(const uint8_t* buf, size_t start, size_t end) {
    Fields out;
    size_t pos = start;
    while (pos < end) {
        const uint64_t key = read_varint(buf, pos, end);
        const int field = static_cast<int>(key >> 3);
        const int wire = static_cast<int>(key & 7);
        Value v;
        switch (wire) {
            case 0:
                v.u = read_varint(buf, pos, end);
                break;
            case 1:
                if (pos + 8 > end) throw std::runtime_error("truncated protobuf");
                std::memcpy(&v.u, buf + pos, 8);
                pos += 8;
                break;
            case 2: {
                const uint64_t n = read_varint(buf, pos, end);
                if (pos + n > end) throw std::runtime_error("truncated protobuf");
                v.p = buf + pos;
                v.n = static_cast<size_t>(n);
                pos += static_cast<size_t>(n);
                break;
            }
            case 5: {
                if (pos + 4 > end) throw std::runtime_error("truncated protobuf");
                uint32_t x;
                std::memcpy(&x, buf + pos, 4);
                v.u = x;
                pos += 4;
                break;
            }
            default:
                throw std::runtime_error("unsupported protobuf wire type");
        }
        out[field].push_back(v);
    }
    return out;
}

inline Fields decode(const Value& v) { return decode(v.p, 0, v.n); }

inline const Value* first(const Fields& f, int num) {
    auto it = f.find(num);
    return it == f.end() || it->second.empty() ? nullptr : &it->second.front();
}

inline int64_t get_int(const Fields& f, int num, int64_t dflt = 0) {
    const Value* v = first(f, num);
    return v ? static_cast<int64_t>(v->u) : dflt;
}

inline std::string get_str(const Fields& f, int num,
                           const std::string& dflt = std::string()) {
    const Value* v = first(f, num);
    return v ? std::string(reinterpret_cast<const char*>(v->p), v->n) : dflt;
}

inline float bits_to_float(uint64_t bits) {
    const uint32_t x = static_cast<uint32_t>(bits);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline std::vector<int64_t> unpack_varints(const Value& v) {
    std::vector<int64_t> out;
    size_t pos = 0;
    while (pos < v.n) out.push_back(static_cast<int64_t>(read_varint(v.p, pos, v.n)));
    return out;
}

// -- messages ---------------------------------------------------------------
struct Tensor {
    std::string name;
    std::vector<int64_t> dims;
    int data_type = onnxpb::FLOAT;
    Bytes raw;

    int64_t count() const {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        return n;
    }

    std::vector<int64_t> ints() const {
        std::vector<int64_t> out;
        if (data_type == onnxpb::INT64) {
            out.resize(raw.size() / 8);
            if (!out.empty()) std::memcpy(out.data(), raw.data(), raw.size());
        } else if (data_type == onnxpb::INT32) {
            const size_t n = raw.size() / 4;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                int32_t v;
                std::memcpy(&v, &raw[i * 4], 4);
                out[i] = v;
            }
        } else if (data_type == onnxpb::FLOAT) {
            const size_t n = raw.size() / 4;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                float v;
                std::memcpy(&v, &raw[i * 4], 4);
                out[i] = static_cast<int64_t>(v);
            }
        } else {
            throw std::runtime_error("tensor '" + name + "' is not integral");
        }
        return out;
    }

    std::vector<float> floats() const {
        std::vector<float> out(raw.size() / 4);
        if (!out.empty()) std::memcpy(out.data(), raw.data(), raw.size());
        return out;
    }

    std::string dlc_dtype() const {
        switch (data_type) {
            case onnxpb::FLOAT: return "float32";
            case onnxpb::FLOAT16: return "float16";
            case onnxpb::INT8: return "int8";
            case onnxpb::INT16: return "int16";
            case onnxpb::INT32: return "int32";
            case onnxpb::INT64: return "int64";
            case onnxpb::UINT8: return "uint8";
            case onnxpb::UINT16: return "uint16";
            case onnxpb::UINT32: return "uint32";
            case onnxpb::UINT64: return "uint64";
            case onnxpb::BOOL: return "boolean";
            default: return "float32";
        }
    }
};

inline Tensor read_tensor(const Value& raw) {
    const Fields f = decode(raw);
    Tensor t;
    auto it = f.find(1);
    if (it != f.end())
        for (const Value& v : it->second) t.dims.push_back(static_cast<int64_t>(v.u));
    t.data_type = static_cast<int>(get_int(f, 2, onnxpb::FLOAT));
    t.name = get_str(f, 8);
    if (first(f, 14))
        throw std::runtime_error("tensor '" + t.name +
                                 "' uses external data, which is not supported");
    if (const Value* v = first(f, 9)) {
        t.raw.assign(v->p, v->p + v->n);
    } else if ((it = f.find(4)) != f.end()) {          // float_data
        for (const Value& v : it->second) {
            const float x = bits_to_float(v.u);
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&x);
            t.raw.insert(t.raw.end(), p, p + 4);
        }
    } else if ((it = f.find(7)) != f.end()) {          // int64_data
        std::vector<int64_t> vals;
        if (it->second.size() == 1 && it->second[0].p)
            vals = unpack_varints(it->second[0]);
        else
            for (const Value& v : it->second) vals.push_back(static_cast<int64_t>(v.u));
        t.raw.resize(vals.size() * 8);
        if (!vals.empty()) std::memcpy(t.raw.data(), vals.data(), t.raw.size());
    } else if ((it = f.find(5)) != f.end()) {          // int32_data
        for (const Value& v : it->second) {
            const int32_t x = static_cast<int32_t>(v.u);
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&x);
            t.raw.insert(t.raw.end(), p, p + 4);
        }
    }
    return t;
}

struct Attribute {
    std::string name;
    int kind = 0;
    int64_t i = 0;
    float f = 0.0f;
    std::string s;
    std::vector<int64_t> ints;
    std::vector<float> floats;
    Tensor tensor;
};

inline Attribute read_attribute(const Value& raw) {
    const Fields f = decode(raw);
    Attribute a;
    a.name = get_str(f, 1);
    a.kind = static_cast<int>(get_int(f, 20, 0));
    switch (a.kind) {
        case onnxpb::A_FLOAT:
            a.f = bits_to_float(static_cast<uint64_t>(get_int(f, 2, 0)));
            break;
        case onnxpb::A_INT:
            a.i = get_int(f, 3, 0);
            break;
        case onnxpb::A_STRING:
            a.s = get_str(f, 4);
            break;
        case onnxpb::A_TENSOR:
            if (const Value* v = first(f, 5)) a.tensor = read_tensor(*v);
            break;
        case onnxpb::A_FLOATS: {
            auto it = f.find(7);
            if (it != f.end())
                for (const Value& v : it->second) {
                    if (v.p) {
                        for (size_t i = 0; i + 4 <= v.n; i += 4) {
                            float x;
                            std::memcpy(&x, v.p + i, 4);
                            a.floats.push_back(x);
                        }
                    } else {
                        a.floats.push_back(bits_to_float(v.u));
                    }
                }
            break;
        }
        case onnxpb::A_INTS: {
            auto it = f.find(8);
            if (it != f.end())
                for (const Value& v : it->second) {
                    if (v.p) {
                        const std::vector<int64_t> vals = unpack_varints(v);
                        a.ints.insert(a.ints.end(), vals.begin(), vals.end());
                    } else {
                        a.ints.push_back(static_cast<int64_t>(v.u));
                    }
                }
            break;
        }
        default:
            break;
    }
    return a;
}

struct Node {
    std::string op_type;
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<Attribute> attrs;

    const Attribute* find(const std::string& key) const {
        for (const Attribute& a : attrs)
            if (a.name == key) return &a;
        return nullptr;
    }

    int64_t attr_int(const std::string& key, int64_t dflt = 0) const {
        const Attribute* a = find(key);
        return a ? a->i : dflt;
    }

    float attr_float(const std::string& key, float dflt = 0.0f) const {
        const Attribute* a = find(key);
        return a ? a->f : dflt;
    }

    std::string attr_str(const std::string& key,
                         const std::string& dflt = std::string()) const {
        const Attribute* a = find(key);
        return a ? a->s : dflt;
    }

    std::vector<int64_t> attr_ints(const std::string& key) const {
        const Attribute* a = find(key);
        return a ? a->ints : std::vector<int64_t>();
    }
};

struct ValueInfo {
    std::string name;
    int data_type = onnxpb::FLOAT;
    std::vector<int32_t> shape;
};

inline ValueInfo read_value_info(const Value& raw) {
    const Fields f = decode(raw);
    ValueInfo vi;
    vi.name = get_str(f, 1);
    const Value* tp = first(f, 2);
    if (!tp) return vi;
    const Fields tf = decode(*tp);
    const Value* tt = first(tf, 1);
    if (!tt) return vi;
    const Fields ttf = decode(*tt);
    vi.data_type = static_cast<int>(get_int(ttf, 1, onnxpb::FLOAT));
    if (const Value* sp = first(ttf, 2)) {
        const Fields sf = decode(*sp);
        auto it = sf.find(1);
        if (it != sf.end())
            for (const Value& d : it->second) {
                const Fields df = decode(d);
                const Value* dv = first(df, 1);
                vi.shape.push_back(dv ? static_cast<int32_t>(dv->u) : -1);
            }
    }
    return vi;
}

struct Graph {
    std::string name;
    std::vector<Node> nodes;
    std::map<std::string, Tensor> initializers;
    std::vector<ValueInfo> inputs;
    std::vector<ValueInfo> outputs;
    std::map<std::string, ValueInfo> value_info;
};

struct Model {
    int64_t ir_version = 0;
    int64_t opset = 0;
    std::string producer;
    Graph graph;
    Bytes storage;   // keeps the buffer the slices point into alive
};

inline void load_into(Model& model, Bytes&& raw) {
    model.storage = std::move(raw);
    const Bytes& buf = model.storage;
    const Fields f = decode(buf.data(), 0, buf.size());
    model.ir_version = get_int(f, 1, 0);
    model.producer = get_str(f, 2);
    auto it = f.find(8);
    if (it != f.end())
        for (const Value& v : it->second) {
            const Fields ef = decode(v);
            const std::string domain = get_str(ef, 1);
            if (domain.empty() || domain == "ai.onnx")
                model.opset = get_int(ef, 2, 0);
        }

    const Value* gp = first(f, 7);
    if (!gp) throw std::runtime_error("model has no graph");
    const Fields gf = decode(*gp);
    Graph& g = model.graph;
    g.name = get_str(gf, 2);

    it = gf.find(1);
    if (it != gf.end())
        for (const Value& v : it->second) {
            const Fields nf = decode(v);
            Node n;
            n.op_type = get_str(nf, 4);
            n.name = get_str(nf, 3);
            auto e = nf.find(1);
            if (e != nf.end())
                for (const Value& s : e->second)
                    n.inputs.emplace_back(reinterpret_cast<const char*>(s.p), s.n);
            e = nf.find(2);
            if (e != nf.end())
                for (const Value& s : e->second)
                    n.outputs.emplace_back(reinterpret_cast<const char*>(s.p), s.n);
            e = nf.find(5);
            if (e != nf.end())
                for (const Value& a : e->second)
                    n.attrs.push_back(read_attribute(a));
            g.nodes.push_back(std::move(n));
        }

    it = gf.find(5);
    if (it != gf.end())
        for (const Value& v : it->second) {
            Tensor t = read_tensor(v);
            g.initializers[t.name] = std::move(t);
        }
    it = gf.find(11);
    if (it != gf.end())
        for (const Value& v : it->second) g.inputs.push_back(read_value_info(v));
    it = gf.find(12);
    if (it != gf.end())
        for (const Value& v : it->second) g.outputs.push_back(read_value_info(v));
    it = gf.find(13);
    if (it != gf.end())
        for (const Value& v : it->second) {
            ValueInfo vi = read_value_info(v);
            g.value_info[vi.name] = vi;
        }

    // ONNX lists initializers among the graph inputs; SNPE does not
    std::vector<ValueInfo> real_inputs;
    for (const ValueInfo& vi : g.inputs)
        if (!g.initializers.count(vi.name)) real_inputs.push_back(vi);
    g.inputs.swap(real_inputs);
}

}  // namespace onnxin
}  // namespace dlcflat
