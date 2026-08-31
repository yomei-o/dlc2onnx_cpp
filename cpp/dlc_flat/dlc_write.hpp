// Write a DLC v4 container from the graph IR; the C++ twin of
// python/dlc/dlc_write.py.
//
// Produces the same three zip members SNPE's own converter does:
//   dlc.metadata   text  key=value lines
//   model          D5 0A 04 00 ... + FlatBuffers 'NETD'
//   model.params   D5 0A 04 00 ... + FlatBuffers 'NETP'
//
// The NETP form is used rather than NR64: the 64 bit blob list only earns its
// keep past 2 GB of weights, and NETP addresses weights by name instead of by
// position, which is far easier to get right.
#pragma once

#include <string>
#include <vector>

#include "dlc_ir.hpp"
#include "dlc_schema.hpp"
#include "fb_write.hpp"
#include "zip_store.hpp"

namespace dlcflat {

namespace detail {

inline FbBuilder::Offset write_tensor_info(FbBuilder& b, const Quant& q) {
    if (!q.valid) return 0;
    FbBuilder::Offset enc = 0;
    {
        b.start_table();
        b.add_i32(v4::ENC_BITWIDTH, q.bitwidth);
        b.add_f32(v4::ENC_MIN, q.min);
        b.add_f32(v4::ENC_MAX, q.max);
        b.add_f32(v4::ENC_SCALE, q.scale);
        b.add_i32(v4::ENC_OFFSET, q.offset);
        enc = b.end_table();
    }
    FbBuilder::Offset axis_enc = 0;
    if (!q.scales.empty()) {
        std::vector<FbBuilder::Offset> entries;
        for (size_t i = 0; i < q.scales.size(); ++i) {
            b.start_table();
            b.add_i32(v4::ENC_BITWIDTH, q.bitwidth);
            b.add_f32(v4::ENC_SCALE, q.scales[i]);
            b.add_i32(v4::ENC_OFFSET, i < q.offsets.size() ? q.offsets[i] : 0);
            entries.push_back(b.end_table());
        }
        const FbBuilder::Offset vec = b.offset_vector(entries);
        b.start_table();
        b.add_i32(v4::AXIS_ENC_I1, q.axis);
        b.add_offset(v4::AXIS_ENC_LIST, vec);
        axis_enc = b.end_table();
    }
    b.start_table();
    b.add_offset(v4::INFO_A, enc);
    b.add_offset(v4::INFO_B, axis_enc);
    return b.end_table();
}

inline FbBuilder::Offset write_tensor(FbBuilder& b, const Tensor& t) {
    const FbBuilder::Offset name = b.string(t.name);
    const FbBuilder::Offset shape =
        t.shape.empty() ? 0 : b.scalar_vector(t.shape);
    const FbBuilder::Offset info = write_tensor_info(b, t.quant);
    b.start_table();
    b.add_offset(v4::TENSOR_NAME, name);
    b.add_i32(v4::TENSOR_LOCATION, t.location);
    b.add_offset(v4::TENSOR_SHAPE, shape);
    b.add_offset(v4::TENSOR_INFO, info);
    b.add_i32(v4::TENSOR_DTYPE, data_type_code(t.dtype));
    b.add_i32(v4::TENSOR_OUTPUT_DTYPE, data_type_code(t.output_dtype));
    return b.end_table();
}

inline FbBuilder::Offset write_attr(FbBuilder& b, const Attr& a) {
    const FbBuilder::Offset name = b.string(a.name);
    if (a.kind == "tensor") {
        const FbBuilder::Offset tensor = write_tensor(b, a.tensor);
        b.start_table();
        b.add_offset(v4::ATTR_NAME, name);
        b.add_i32(v4::ATTR_KIND, 1);
        b.add_offset(v4::ATTR_TENSOR, tensor);
        return b.end_table();
    }
    FbBuilder::Offset string_off = 0;
    if (a.kind == "string") string_off = b.string(a.s);
    b.start_table();
    if (a.kind == "string") {
        b.add_i32(v4::VALUE_KIND, 0x0608);
        b.add_offset(v4::VALUE_STRING, string_off);
    } else if (a.kind == "float32") {
        b.add_i32(v4::VALUE_KIND, 0x0232);
        b.add_f32(v4::VALUE_FLOAT32, static_cast<float>(a.f));
    } else if (a.kind == "boolean") {
        b.add_i32(v4::VALUE_KIND, 0x0508);
        b.add_i32(v4::VALUE_INT32, a.i ? 1 : 0);
    } else {
        b.add_i32(v4::VALUE_KIND, 0x0132);
        b.add_i32(v4::VALUE_INT32, static_cast<int32_t>(a.i));
    }
    const FbBuilder::Offset value = b.end_table();

    b.start_table();
    b.add_offset(v4::ATTR_NAME, name);
    b.add_i32(v4::ATTR_KIND, 0);
    b.add_offset(v4::ATTR_VALUE, value);
    return b.end_table();
}

inline FbBuilder::Offset write_node(FbBuilder& b, const Node& n) {
    const FbBuilder::Offset name = b.string(n.name);
    const FbBuilder::Offset type = b.string(n.type);
    const FbBuilder::Offset inputs =
        n.inputs.empty() ? 0 : b.string_vector(n.inputs);
    const FbBuilder::Offset outputs =
        n.outputs.empty() ? 0 : b.string_vector(n.outputs);
    FbBuilder::Offset attrs = 0;
    if (!n.attrs.empty()) {
        // keep a stable order so two writes of the same graph are identical
        std::vector<const Attr*> sorted;
        for (const Attr& a : n.attrs) sorted.push_back(&a);
        std::sort(sorted.begin(), sorted.end(),
                  [](const Attr* x, const Attr* y) { return x->name < y->name; });
        std::vector<FbBuilder::Offset> offs;
        for (const Attr* a : sorted) offs.push_back(write_attr(b, *a));
        attrs = b.offset_vector(offs);
    }
    b.start_table();
    b.add_offset(v4::NODE_NAME, name);
    b.add_offset(v4::NODE_TYPE, type);
    b.add_offset(v4::NODE_INPUTS, inputs);
    b.add_offset(v4::NODE_OUTPUTS, outputs);
    b.add_offset(v4::NODE_ATTRIBUTES, attrs);
    return b.end_table();
}

inline FbBuilder::Offset write_tensor_data(FbBuilder& b, const std::string& name,
                                           const Bytes& raw) {
    const FbBuilder::Offset n = b.string(name);
    const FbBuilder::Offset data = b.bytes_vector(raw);
    b.start_table();
    b.add_offset(v4::TDATA_NAME, n);
    b.add_offset(v4::TDATA_BYTES, data);
    return b.end_table();
}

}  // namespace detail

inline Bytes build_dlc_model(const Model& model) {
    FbBuilder b;
    std::vector<FbBuilder::Offset> graphs;
    for (const Graph& g : model.graphs) {
        const FbBuilder::Offset name = b.string(g.name.empty() ? "graph" : g.name);
        std::vector<FbBuilder::Offset> tensor_offs;
        for (const auto& kv : g.tensors)
            tensor_offs.push_back(detail::write_tensor(b, kv.second));
        const FbBuilder::Offset tensors = b.offset_vector(tensor_offs);
        std::vector<FbBuilder::Offset> node_offs;
        for (const Node& n : g.nodes) node_offs.push_back(detail::write_node(b, n));
        const FbBuilder::Offset nodes = b.offset_vector(node_offs);
        b.start_table();
        b.add_offset(v4::GRAPH_NAME, name);
        b.add_offset(v4::GRAPH_NODES, nodes);
        b.add_offset(v4::GRAPH_TENSORS, tensors);
        graphs.push_back(b.end_table());
    }
    const FbBuilder::Offset vec = b.offset_vector(graphs);
    b.start_table();
    b.add_offset(v4::MODEL_GRAPHS, vec);
    const FbBuilder::Offset root = b.end_table();
    return b.finish(root, "NETD", dlc_header(4));
}

inline Bytes build_dlc_params(const Model& model) {
    FbBuilder b;
    std::vector<FbBuilder::Offset> graphs;
    for (const Graph& g : model.graphs) {
        const FbBuilder::Offset name = b.string(g.name.empty() ? "graph" : g.name);
        std::vector<FbBuilder::Offset> entries;
        for (const auto& kv : g.tensors) {
            const Tensor& t = kv.second;
            if (t.is_static() && !t.data.empty())
                entries.push_back(detail::write_tensor_data(b, t.name, t.data));
        }
        const FbBuilder::Offset tensors = b.offset_vector(entries);
        std::vector<FbBuilder::Offset> node_entries;
        for (const Node& n : g.nodes) {
            std::vector<const Attr*> sorted;
            for (const Attr& a : n.attrs)
                if (a.kind == "tensor" && !a.tensor.data.empty())
                    sorted.push_back(&a);
            std::sort(sorted.begin(), sorted.end(),
                      [](const Attr* x, const Attr* y) { return x->name < y->name; });
            std::vector<FbBuilder::Offset> per_node;
            for (const Attr* a : sorted)
                per_node.push_back(
                    detail::write_tensor_data(b, a->tensor.name, a->tensor.data));
            const FbBuilder::Offset vec = b.offset_vector(per_node);
            b.start_table();
            b.add_offset(v4::NPARAMS_TENSORS, vec);
            node_entries.push_back(b.end_table());
        }
        const FbBuilder::Offset nodes = b.offset_vector(node_entries);
        b.start_table();
        b.add_offset(v4::GPARAMS_NAME, name);
        b.add_offset(v4::GPARAMS_TENSORS, tensors);
        b.add_offset(v4::GPARAMS_NODES, nodes);
        graphs.push_back(b.end_table());
    }
    const FbBuilder::Offset vec = b.offset_vector(graphs);
    b.start_table();
    b.add_offset(v4::PARAMS_GRAPHS, vec);
    const FbBuilder::Offset root = b.end_table();
    return b.finish(root, "NETP", dlc_header(4));
}

inline Bytes build_dlc_metadata(const Model& model) {
    static const char* keys[] = {"converter-command", "converter-version",
                                 "model-copyright", "model-version",
                                 "quantizer-command"};
    std::string out;
    for (const char* key : keys) {
        auto it = model.metadata.find(key);
        std::string value = it == model.metadata.end()
                                ? (std::string(key) == "converter-command"
                                       ? "onnx2dlc" : "N/A")
                                : it->second;
        out += std::string(key) + "=" + value + "\n";
    }
    for (const auto& kv : model.metadata) {
        bool known = false;
        for (const char* key : keys) known = known || kv.first == key;
        if (!known) out += kv.first + "=" + kv.second + "\n";
    }
    return Bytes(out.begin(), out.end());
}

inline Bytes dlc_dumps(const Model& model) {
    std::vector<ZipMember> members = {
        {"dlc.metadata", build_dlc_metadata(model)},
        {"model", build_dlc_model(model)},
        {"model.params", build_dlc_params(model)},
    };
    return zip_write(members);
}

}  // namespace dlcflat
