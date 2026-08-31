// Read a .dlc container into the graph IR; the C++ twin of python/dlc/model.py
// and python/dlc/v3norm.py.
//
// A DLC is a stored zip holding three members:
//   dlc.metadata   text  key=value lines, including the original converter cmd
//   model          bin   8 byte header + FlatBuffers 'NETD' graph definition
//   model.params   bin   8 byte header + FlatBuffers 'NETP'/'NR64' weights
// The header is D5 0A <major:u16> <minor:u16> 00 00; major 2 is a protobuf
// encoding, 3 and 4 are FlatBuffers.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "dlc_ir.hpp"
#include "dlc_schema.hpp"
#include "fb_read.hpp"
#include "zip_store.hpp"

namespace dlcflat {

inline Bytes read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    Bytes out(static_cast<size_t>(n < 0 ? 0 : n));
    if (!out.empty() && std::fread(out.data(), 1, out.size(), f) != out.size()) {
        std::fclose(f);
        throw std::runtime_error("short read on " + path);
    }
    std::fclose(f);
    return out;
}

inline void write_file(const std::string& path, const Bytes& data) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    if (!data.empty()) std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
}

namespace detail {

struct Header {
    int major = 0;
    int minor = 0;
    size_t offset = 0;
    bool present = false;
};

inline Header parse_header(const Bytes& buf) {
    Header h;
    if (buf.size() >= 8 && buf[0] == 0xD5 && buf[1] == 0x0A) {
        h.major = buf[2] | buf[3] << 8;
        h.minor = buf[4] | buf[5] << 8;
        h.offset = 8;
        h.present = true;
    }
    return h;
}

inline std::string identifier(const Bytes& buf, size_t off) {
    if (buf.size() < off + 8) return std::string();
    return std::string(reinterpret_cast<const char*>(buf.data() + off + 4), 4);
}

// -- v4 ---------------------------------------------------------------------
inline Quant read_quant(const FbReader& r, size_t info) {
    Quant q;
    if (!info) return q;
    const size_t a = r.table(info, v4::INFO_A);
    const size_t b = r.table(info, v4::INFO_B);
    if (a) {
        const float scale = r.float32(a, v4::ENC_SCALE);
        const float mn = r.float32(a, v4::ENC_MIN);
        const float mx = r.float32(a, v4::ENC_MAX);
        const int32_t offset = r.int32(a, v4::ENC_OFFSET);
        if (scale != 0.0f || offset != 0 || mn != 0.0f || mx != 0.0f) {
            q.valid = true;
            q.scale = scale;
            q.min = mn;
            q.max = mx;
            q.offset = offset;
            q.bitwidth = r.int32(a, v4::ENC_BITWIDTH, 8);
        }
    }
    if (b) {
        const std::vector<size_t> entries = r.tables(b, v4::AXIS_ENC_LIST);
        if (!entries.empty()) {
            q.valid = true;
            q.axis = r.int32(b, v4::AXIS_ENC_I1);
            for (size_t e : entries) {
                q.scales.push_back(r.float32(e, v4::ENC_SCALE));
                q.offsets.push_back(r.int32(e, v4::ENC_OFFSET));
            }
        }
    }
    return q;
}

inline Tensor read_tensor_v4(const FbReader& r, size_t pos) {
    Tensor t;
    t.name = r.str(pos, v4::TENSOR_NAME);
    t.shape = r.int32s(pos, v4::TENSOR_SHAPE);
    t.location = r.int32(pos, v4::TENSOR_LOCATION);
    t.dtype = data_type_name(r.int32(pos, v4::TENSOR_DTYPE));
    t.output_dtype = data_type_name(r.int32(pos, v4::TENSOR_OUTPUT_DTYPE));
    t.quant = read_quant(r, r.table(pos, v4::TENSOR_INFO));
    return t;
}

inline Attr read_attr_v4(const FbReader& r, size_t pos) {
    Attr a;
    a.name = r.str(pos, v4::ATTR_NAME);
    if (r.int32(pos, v4::ATTR_KIND) == 1) {
        a.kind = "tensor";
        a.tensor = read_tensor_v4(r, r.table(pos, v4::ATTR_TENSOR));
        return a;
    }
    const size_t vp = r.table(pos, v4::ATTR_VALUE);
    if (!vp) {
        a.kind = "none";
        return a;
    }
    switch (r.int32(vp, v4::VALUE_KIND)) {
        case 0x7fffffff:
        case 0x0608:
            a.kind = "string";
            a.s = r.str(vp, v4::VALUE_STRING);
            break;
        case 0x0232:
            a.kind = "float32";
            a.f = r.float32(vp, v4::VALUE_FLOAT32);
            break;
        case 0x0508:
            a.kind = "boolean";
            a.i = r.int32(vp, v4::VALUE_INT32) != 0 ? 1 : 0;
            break;
        default:
            a.kind = "int32";
            a.i = r.int32(vp, v4::VALUE_INT32);
            break;
    }
    return a;
}

inline void read_model_v4(Model& model, const Bytes& buf, size_t off) {
    FbReader r(buf.data(), buf.size(), off);
    for (size_t gp : r.tables(r.root(), v4::MODEL_GRAPHS)) {
        Graph g;
        g.name = r.str(gp, v4::GRAPH_NAME);
        for (size_t tp : r.tables(gp, v4::GRAPH_TENSORS)) {
            Tensor t = read_tensor_v4(r, tp);
            g.tensors[t.name] = t;
        }
        for (size_t np : r.tables(gp, v4::GRAPH_NODES)) {
            Node n;
            n.name = r.str(np, v4::NODE_NAME);
            n.type = r.str(np, v4::NODE_TYPE);
            n.inputs = r.strings(np, v4::NODE_INPUTS);
            n.outputs = r.strings(np, v4::NODE_OUTPUTS);
            for (size_t ap : r.tables(np, v4::NODE_ATTRIBUTES))
                n.attrs.push_back(read_attr_v4(r, ap));
            g.nodes.push_back(std::move(n));
        }
        model.graphs.push_back(std::move(g));
    }
}

inline void read_params_v4(Model& model, const Bytes& buf) {
    const Header h = parse_header(buf);
    const std::string ident = identifier(buf, h.offset);
    FbReader r(buf.data(), buf.size(), h.offset);

    std::vector<Bytes> buffers;
    Bytes nested;
    bool positional = false;
    if (ident == "NR64") {
        // NR64 wraps the real NETP payload: a list of raw blobs plus the
        // nested parameter table.  Buffer.bytes carries a 64 bit length while
        // the nested payload keeps a 32 bit one; reading both as 32 bit is
        // what an off-by-four in every weight tensor looks like.
        const size_t root = r.root();
        for (size_t b : r.tables(root, v4::PARAMS64_BUFFERS))
            buffers.push_back(r.raw(b, v4::BUFFER_BYTES, 1, true));
        nested = r.raw(root, v4::PARAMS64_PARAMS);
        r = FbReader(nested.data(), nested.size(), 0);
        positional = true;
    } else if (ident != "NETP") {
        throw std::runtime_error("expected NETP/NR64 parameters, found '" +
                                 ident + "'");
    }

    std::map<std::string, std::map<std::string, Bytes>> by_graph;
    std::map<std::string, std::vector<std::map<std::string, Bytes>>> by_node;
    const size_t root = r.root();
    for (size_t gp : r.tables(root, v4::PARAMS_GRAPHS)) {
        const std::string gname = r.str(gp, v4::GPARAMS_NAME);
        std::map<std::string, Bytes> tmap;
        for (size_t tp : r.tables(gp, v4::GPARAMS_TENSORS))
            tmap[r.str(tp, v4::TDATA_NAME)] = r.raw(tp, v4::TDATA_BYTES);
        by_graph[gname] = std::move(tmap);
        std::vector<std::map<std::string, Bytes>> per_node;
        for (size_t np : r.tables(gp, v4::GPARAMS_NODES)) {
            std::map<std::string, Bytes> d;
            for (size_t tp : r.tables(np, v4::NPARAMS_TENSORS))
                d[r.str(tp, v4::TDATA_NAME)] = r.raw(tp, v4::TDATA_BYTES);
            per_node.push_back(std::move(d));
        }
        by_node[gname] = std::move(per_node);
    }

    // The NR64 blob list is positional: static graph tensors first, sorted by
    // name, then every tensor valued node attribute in node order.
    size_t index = 0;
    for (Graph& g : model.graphs) {
        std::map<std::string, Bytes>& tmap = by_graph[g.name];
        for (auto& kv : g.tensors) {
            Tensor& t = kv.second;
            if (t.location != 4) continue;
            if (positional && index < buffers.size()) {
                t.data = buffers[index++];
            } else {
                auto it = tmap.find(kv.first);
                if (it != tmap.end()) t.data = it->second;
            }
        }
        std::vector<std::map<std::string, Bytes>>& per_node = by_node[g.name];
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            for (Attr& a : g.nodes[i].attrs) {
                if (a.kind != "tensor") continue;
                if (positional && index < buffers.size()) {
                    a.tensor.data = buffers[index++];
                } else if (i < per_node.size()) {
                    auto it = per_node[i].find(a.tensor.name);
                    if (it != per_node[i].end()) a.tensor.data = it->second;
                }
            }
        }
    }
}

// -- v3 ---------------------------------------------------------------------
inline Attr read_attr_v3(const FbReader& r, size_t pos) {
    Attr a;
    a.name = r.str(pos, v3::ATTR_NAME);
    const uint8_t t = r.uint8(pos, v3::ATTR_TYPE);
    switch (t) {
        case v3::T_BOOL:
            a.kind = "boolean";
            a.i = r.boolean(pos, v3::ATTR_BOOL) ? 1 : 0;
            break;
        case v3::T_INT32:
            a.kind = "int32";
            a.i = r.int32(pos, v3::ATTR_INT32);
            break;
        case v3::T_UINT32:
            a.kind = "uint32";
            a.i = r.uint32(pos, v3::ATTR_UINT32);
            break;
        case v3::T_FLOAT32:
            a.kind = "float32";
            a.f = r.float32(pos, v3::ATTR_FLOAT32);
            break;
        case v3::T_STRING:
            a.kind = "string";
            a.s = r.str(pos, v3::ATTR_STRING);
            break;
        case v3::T_BYTE_LIST: {
            a.kind = "int32[]";
            for (uint8_t b : r.raw(pos, v3::ATTR_BYTE_LIST, 1))
                a.ints.push_back(b);
            break;
        }
        case v3::T_INT32_LIST:
            a.kind = "int32[]";
            a.ints = r.int32s(pos, v3::ATTR_INT32_LIST);
            break;
        case v3::T_FLOAT32_LIST: {
            a.kind = "float32[]";
            const Bytes raw = r.raw(pos, v3::ATTR_FLOAT32_LIST, 4);
            a.floats.resize(raw.size() / 4);
            if (!a.floats.empty())
                std::memcpy(a.floats.data(), raw.data(), raw.size());
            break;
        }
        case v3::T_ATTRIBUTES:
            a.kind = "attributes";
            for (size_t p : r.tables(pos, v3::ATTR_ATTRIBUTES))
                a.children.push_back(read_attr_v3(r, p));
            break;
        default:
            a.kind = "none";
            break;
    }
    return a;
}

inline void read_model_v3(Model& model, const Bytes& buf, size_t off) {
    FbReader r(buf.data(), buf.size(), off);
    Graph g;
    g.name = "graph";
    for (size_t np : r.tables(r.root(), v3::MODEL_NODES)) {
        Node n;
        n.name = r.str(np, v3::NODE_NAME);
        n.type = r.str(np, v3::NODE_TYPE);
        n.inputs = r.strings(np, v3::NODE_INPUTS);
        n.outputs = r.strings(np, v3::NODE_OUTPUTS);
        std::vector<std::vector<int32_t>> shapes;
        for (size_t ap : r.tables(np, v3::NODE_ATTRIBUTES)) {
            Attr a = read_attr_v3(r, ap);
            // v3 carries output shapes on an OutputDims attribute instead of a
            // separate tensor table
            if (a.name == "OutputDims" && a.kind == "attributes") {
                for (const Attr& dim : a.children) shapes.push_back(dim.ints);
                continue;
            }
            n.attrs.push_back(std::move(a));
        }
        for (size_t i = 0; i < n.outputs.size(); ++i) {
            Tensor& t = g.tensors[n.outputs[i]];
            if (t.name.empty()) t.name = n.outputs[i];
            if (t.shape.empty() && i < shapes.size()) t.shape = shapes[i];
        }
        for (const std::string& in : n.inputs) {
            Tensor& t = g.tensors[in];
            if (t.name.empty()) t.name = in;
        }
        if (n.type == "Input") {
            for (const std::string& name : n.outputs) g.tensors[name].location = 0;
            for (const std::string& name : n.inputs) g.tensors[name].location = 0;
        }
        g.nodes.push_back(std::move(n));
    }
    model.graphs.push_back(std::move(g));
}

// v3 stores encodings as a nested FxpData attribute list.  Verified against
// InceptionV3: (0 + offset) * delta reproduces the stored min and
// (255 + offset) * delta the stored max, which pins the dequantise formula.
inline Quant fxp_quant(const Attr& a) {
    Quant q;
    for (const Attr& group : a.children) {
        bool have = false;
        Quant tmp;
        for (const Attr& f : group.children) {
            if (f.name == "delta") { tmp.scale = static_cast<float>(f.f); have = true; }
            else if (f.name == "offset") tmp.offset = static_cast<int32_t>(f.f);
            else if (f.name == "min") tmp.min = static_cast<float>(f.f);
            else if (f.name == "max") tmp.max = static_cast<float>(f.f);
        }
        if (have) {
            tmp.valid = true;
            return tmp;
        }
    }
    return q;
}

inline void read_params_v3(Model& model, const Bytes& buf) {
    const Header h = parse_header(buf);
    const std::string ident = identifier(buf, h.offset);
    if (ident != "NETP" && ident != "NR64")
        throw std::runtime_error("expected NETP parameters, found '" + ident + "'");
    FbReader r(buf.data(), buf.size(), h.offset);
    Graph& g = model.graphs[0];
    std::map<std::string, Node*> by_name;
    for (Node& n : g.nodes) by_name[n.name] = &n;

    for (size_t np : r.tables(r.root(), v3::PARAMS_NODES)) {
        const std::string name = r.str(np, v3::NPARAMS_NAME);
        auto it = by_name.find(name);
        if (it == by_name.end()) continue;
        Node* node = it->second;
        const std::vector<size_t> weights = r.tables(np, v3::NPARAMS_WEIGHTS);
        for (size_t i = 0; i < weights.size(); ++i) {
            const size_t tp = weights[i];
            std::string local = r.str(tp, v3::TENSOR_NAME);
            if (local.empty()) local = "w" + std::to_string(i);
            Tensor t;
            // v3 names weights per node ('weights_0', 'bias'), so they collide
            // across the graph unless qualified
            t.name = name + "." + local;
            t.shape = r.int32s(tp, v3::TENSOR_SHAPE);
            t.location = 4;
            const size_t dp = r.table(tp, v3::TENSOR_DATA);
            if (dp) {
                t.dtype = v3::dtype_name(r.uint8(dp, v3::TDATA_DTYPE));
                const size_t size = dtype_size(t.dtype) ? dtype_size(t.dtype) : 1;
                // float weights sit in the float vector, quantized ones in the
                // byte vector; either way the count is in elements
                t.data = r.raw(dp, v3::TDATA_BYTES, size);
                if (t.data.empty()) t.data = r.raw(dp, v3::TDATA_FLOATS, size);
            }
            for (size_t ap : r.tables(tp, v3::TENSOR_ATTRIBUTES)) {
                const Attr a = read_attr_v3(r, ap);
                if (a.name == "FxpData" && a.kind == "attributes")
                    t.quant = fxp_quant(a);
            }
            if (t.quant.valid && (t.dtype == "uint8" || t.dtype == "int8"))
                t.dtype = "q" + t.dtype;
            t.output_dtype = t.dtype;
            g.tensors[t.name] = t;
            node->inputs.push_back(t.name);
        }
    }
}

}  // namespace detail

inline void normalize_v3(Graph& g);   // defined in dlc_v3norm.hpp

inline Model dlc_load(const Bytes& raw) {
    Bytes model_buf, params_buf;
    std::string meta_text;

    if (raw.size() >= 2 && raw[0] == 'P' && raw[1] == 'K') {
        std::map<std::string, Bytes> members = zip_read(raw);
        auto it = members.find("model");
        if (it != members.end()) model_buf = it->second;
        it = members.find("model.params");
        if (it != members.end()) params_buf = it->second;
        it = members.find("dlc.metadata");
        if (it != members.end())
            meta_text.assign(it->second.begin(), it->second.end());
    } else {
        model_buf = raw;
    }
    if (model_buf.empty())
        throw std::runtime_error("container has no 'model' member");

    Model model;
    std::istringstream lines(meta_text);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string value = line.substr(eq + 1);
        while (!value.empty() && (value.back() == '\r' || value.back() == ' '))
            value.pop_back();
        model.metadata[key] = value;
    }

    detail::Header h = detail::parse_header(model_buf);
    const std::string ident = detail::identifier(model_buf, h.offset);
    if (!h.present) {
        h.major = ident == "NETD" ? 3 : 0;
        h.offset = 0;
    }
    model.major = h.major;
    model.minor = h.minor;

    if (h.major == 2)
        throw std::runtime_error(
            "DLC v2 (SNPE 1.x, protobuf encoded) is not supported yet; this "
            "container was written by " + model.converter_version());
    if (ident != "NETD")
        throw std::runtime_error("expected a NETD graph, found '" + ident + "'");

    if (h.major >= 4) {
        detail::read_model_v4(model, model_buf, h.offset);
        if (!params_buf.empty()) detail::read_params_v4(model, params_buf);
    } else {
        detail::read_model_v3(model, model_buf, h.offset);
        if (!params_buf.empty()) detail::read_params_v3(model, params_buf);
        for (Graph& g : model.graphs) normalize_v3(g);
    }
    return model;
}

inline Model dlc_load_file(const std::string& path) {
    return dlc_load(read_file(path));
}

}  // namespace dlcflat
