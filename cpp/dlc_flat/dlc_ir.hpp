// The neutral graph IR both converters work on; the C++ twin of the classes in
// python/dlc/model.py.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace dlcflat {

using Bytes = std::vector<uint8_t>;

// Per tensor or per axis quantisation encoding.
struct Quant {
    bool valid = false;
    float scale = 0.0f;
    float min = 0.0f;
    float max = 0.0f;
    int32_t offset = 0;
    int32_t bitwidth = 8;
    int32_t axis = 0;
    std::vector<float> scales;
    std::vector<int32_t> offsets;

    bool per_axis() const { return scales.size() > 1; }
};

struct Tensor {
    std::string name;
    std::vector<int32_t> shape;
    std::string dtype = "float32";
    std::string output_dtype = "float32";
    int32_t location = 3;   // 0 input, 3 activation, 4 static weight
    Bytes data;
    Quant quant;

    bool is_static() const { return location == 4 || !data.empty(); }

    int64_t count() const {
        int64_t n = 1;
        for (int32_t d : shape) n *= d;
        return shape.empty() ? 0 : n;
    }
};

struct Attr {
    std::string name;
    std::string kind = "int32";   // int32 uint32 float32 boolean string tensor
                                  // attributes none
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    Tensor tensor;
    std::vector<Attr> children;   // v3 nested attribute lists
    std::vector<int32_t> ints;    // v3 int32/byte lists
    std::vector<float> floats;
};

struct Node {
    std::string name;
    std::string type;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<Attr> attrs;

    const Attr* find(const std::string& key) const {
        for (const Attr& a : attrs)
            if (a.name == key) return &a;
        return nullptr;
    }

    Attr* find(const std::string& key) {
        for (Attr& a : attrs)
            if (a.name == key) return &a;
        return nullptr;
    }

    void set(const Attr& a) {
        for (Attr& existing : attrs) {
            if (existing.name == a.name) {
                existing = a;
                return;
            }
        }
        attrs.push_back(a);
    }

    void erase(const std::string& key) {
        for (size_t i = 0; i < attrs.size(); ++i) {
            if (attrs[i].name == key) {
                attrs.erase(attrs.begin() + static_cast<long>(i));
                return;
            }
        }
    }

    int64_t attr_int(const std::string& key, int64_t dflt = 0) const {
        const Attr* a = find(key);
        return a ? a->i : dflt;
    }

    double attr_float(const std::string& key, double dflt = 0.0) const {
        const Attr* a = find(key);
        return a ? a->f : dflt;
    }

    bool attr_bool(const std::string& key, bool dflt = false) const {
        const Attr* a = find(key);
        return a ? a->i != 0 : dflt;
    }

    std::string attr_str(const std::string& key,
                         const std::string& dflt = std::string()) const {
        const Attr* a = find(key);
        return a ? a->s : dflt;
    }

    // Attribute stored as a 4 byte int tensor, flattened.
    std::vector<int32_t> attr_ints(const std::string& key) const {
        std::vector<int32_t> out;
        const Attr* a = find(key);
        if (!a) return out;
        if (a->kind == "tensor") {
            const Bytes& d = a->tensor.data;
            out.resize(d.size() / 4);
            if (!out.empty()) std::memcpy(out.data(), d.data(), out.size() * 4);
            return out;
        }
        return a->ints;
    }

    std::vector<int32_t> attr_ints(const std::string& key,
                                   const std::vector<int32_t>& dflt) const {
        std::vector<int32_t> out = attr_ints(key);
        return out.empty() ? dflt : out;
    }
};

struct Graph {
    std::string name;
    std::vector<Node> nodes;
    std::map<std::string, Tensor> tensors;

    Tensor* find(const std::string& name) {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const Tensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    std::set<std::string> produced() const {
        std::set<std::string> out;
        for (const Node& n : nodes)
            for (const std::string& o : n.outputs) out.insert(o);
        return out;
    }

    std::set<std::string> consumed() const {
        std::set<std::string> out;
        for (const Node& n : nodes)
            for (const std::string& i : n.inputs) out.insert(i);
        return out;
    }

    // `location` is not a reliable input marker across SNPE versions: 2.15
    // marks activations 3 and only the real input 0, while 2.5 marks nearly
    // everything 0.  What every writer agrees on is that a weight carries
    // data, so an input is anything consumed, never produced and dataless.
    std::vector<const Tensor*> inputs() const {
        const std::set<std::string> prod = produced();
        std::vector<const Tensor*> out;
        for (const std::string& name : consumed()) {
            if (prod.count(name)) continue;
            const Tensor* t = find(name);
            if (t && !t->is_static()) out.push_back(t);
        }
        return out;
    }

    std::vector<const Tensor*> outputs() const {
        const std::set<std::string> cons = consumed();
        std::vector<const Tensor*> out;
        for (const std::string& name : produced()) {
            if (cons.count(name)) continue;
            const Tensor* t = find(name);
            if (t) out.push_back(t);
        }
        return out;
    }
};

struct Model {
    int major = 0;
    int minor = 0;
    std::map<std::string, std::string> metadata;
    std::vector<Graph> graphs;

    std::string source() const {
        auto it = metadata.find("converter-command");
        if (it == metadata.end()) return std::string();
        const size_t sp = it->second.find(' ');
        return sp == std::string::npos ? it->second : it->second.substr(0, sp);
    }

    std::string converter_version() const {
        auto it = metadata.find("converter-version");
        return it == metadata.end() ? std::string() : it->second;
    }
};

inline Tensor int_tensor(const std::string& name,
                         const std::vector<int32_t>& values,
                         const std::vector<int32_t>& dims = {},
                         const std::string& dtype = "uint32") {
    Tensor t;
    t.name = name;
    t.dtype = t.output_dtype = dtype;
    t.location = 4;
    t.shape = dims.empty()
                  ? std::vector<int32_t>{static_cast<int32_t>(values.size())}
                  : dims;
    t.data.resize(values.size() * 4);
    if (!values.empty())
        std::memcpy(t.data.data(), values.data(), t.data.size());
    return t;
}

inline Attr tensor_attr(const std::string& name, const Tensor& t) {
    Attr a;
    a.name = name;
    a.kind = "tensor";
    a.tensor = t;
    return a;
}

inline Attr int_attr(const std::string& name, int64_t v,
                     const std::string& kind = "int32") {
    Attr a;
    a.name = name;
    a.kind = kind;
    a.i = v;
    return a;
}

inline Attr float_attr(const std::string& name, double v) {
    Attr a;
    a.name = name;
    a.kind = "float32";
    a.f = v;
    return a;
}

inline Attr string_attr(const std::string& name, const std::string& v) {
    Attr a;
    a.name = name;
    a.kind = "string";
    a.s = v;
    return a;
}

inline Attr bool_attr(const std::string& name, bool v) {
    Attr a;
    a.name = name;
    a.kind = "boolean";
    a.i = v ? 1 : 0;
    return a;
}

}  // namespace dlcflat
