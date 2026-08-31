// Normalise a DLC v3 graph into the v4 vocabulary; the C++ twin of
// python/dlc/v3norm.py.
//
// SNPE 1.x and 2.x describe the same networks with different names: v3 has
// `Convolutional` with scalar stride/stride_y attributes and a `Neuron` whose
// activation is an integer enum, where v4 has `Conv2d` with a stride tensor and
// a neuron_type string.  Translating at read time means the ONNX converter only
// ever has to know one dialect.
//
// Every enum value below was pinned by cross reading the two representations of
// the same network (models/yolov8n.dlc against models/yolov8n_op11_v1.dlc) or
// by matching a node's own name; unknown values raise rather than guess.
#pragma once

#include <stdexcept>

#include "dlc_ir.hpp"

namespace dlcflat {

inline std::string v3_eltwise(int op) {
    switch (op) {
        case 0: return "ElementWiseAdd";
        case 1: return "ElementWiseMultiply";
        case 3: return "ElementWiseSubtract";
        case 4: return "ElementWiseDivide";
        default: return std::string();
    }
}

inline std::string v3_neuron(int kind) {
    switch (kind) {
        case 1: return "Relu";
        case 3: return "Sigmoid";
        default: return std::string();
    }
}

inline std::string v3_pool(int kind) {
    switch (kind) {
        case 0: return "PoolMax2d";
        case 1: return "PoolAvg2d";
        default: return std::string();
    }
}

inline std::string v3_resize(int mode) {
    switch (mode) {
        case 0: return "ResizeBilinear";
        case 1: return "ResizeNearestNeighbor";
        default: return std::string();
    }
}

namespace detail {

inline bool ends_with_word(const std::string& name, const std::string& word) {
    const size_t dot = name.rfind('.');
    const std::string tail = dot == std::string::npos ? name
                                                      : name.substr(dot + 1);
    return tail.find(word) != std::string::npos;
}

// v3 appends weights and bias in params order; sort them by name so the IR
// always reads [x, weights, bias] like v4 does.
inline void sort_weight_inputs(Node& n) {
    if (n.inputs.size() < 2) return;
    std::vector<std::string> x(n.inputs.begin(), n.inputs.begin() + 1);
    std::vector<std::string> weights, bias, rest;
    for (size_t i = 1; i < n.inputs.size(); ++i) {
        const std::string& name = n.inputs[i];
        if (ends_with_word(name, "weight")) weights.push_back(name);
        else if (ends_with_word(name, "bias")) bias.push_back(name);
        else rest.push_back(name);
    }
    n.inputs = x;
    n.inputs.insert(n.inputs.end(), weights.begin(), weights.end());
    n.inputs.insert(n.inputs.end(), bias.begin(), bias.end());
    n.inputs.insert(n.inputs.end(), rest.begin(), rest.end());
}

inline void v3_conv(Node& n, Graph& g) {
    sort_weight_inputs(n);
    const Tensor* w = n.inputs.size() > 1 ? g.find(n.inputs[1]) : nullptr;
    const int group = static_cast<int>(n.attr_int("groups", 1));
    const int sy = static_cast<int>(n.attr_int("stride_y", 1));
    const int sx = static_cast<int>(n.attr_int("stride", 1));
    const int py = static_cast<int>(n.attr_int("padding_y", 0));
    const int px = static_cast<int>(n.attr_int("padding", 0));
    const int dy = static_cast<int>(n.attr_int("dilation_y", 1));
    const int dx = static_cast<int>(n.attr_int("dilation_x", 1));
    const std::string bias = n.inputs.size() > 2 ? n.inputs[2] : std::string();

    const bool depthwise = w && w->shape.size() == 4 && w->shape[2] == 1 &&
                           group > 1;
    n.type = depthwise ? "DepthWiseConv2d" : "Conv2d";
    n.attrs.clear();
    n.attrs.push_back(tensor_attr("stride", int_tensor(n.name + ".stride", {sy, sx})));
    n.attrs.push_back(tensor_attr("dilation", int_tensor(n.name + ".dilation", {dy, dx})));
    n.attrs.push_back(tensor_attr(
        "pad_amount", int_tensor(n.name + ".pad", {py, py, px, px}, {2, 2})));
    n.attrs.push_back(int_attr("group", group));
    n.attrs.push_back(string_attr("bias_op_name", bias));
}

inline void v3_neuron_node(Node& n) {
    const int kind = static_cast<int>(n.attr_int("type", 0));
    const std::string name = v3_neuron(kind);
    const double lo = n.attr_float("min_clamp", 0.0);
    const double hi = n.attr_float("max_clamp", 0.0);
    std::vector<Attr> attrs;
    if (hi != 0.0) {
        attrs.push_back(string_attr("neuron_type", "ReluMinMax"));
        attrs.push_back(float_attr("min_value", lo));
        attrs.push_back(float_attr("max_value", hi));
    } else {
        if (name.empty())
            throw std::runtime_error("unknown v3 Neuron type " +
                                     std::to_string(kind) + " on node '" +
                                     n.name + "'");
        attrs.push_back(string_attr("neuron_type", name));
    }
    n.attrs = attrs;
}

inline void v3_pool_node(Node& n) {
    const int kind = static_cast<int>(n.attr_int("type", 0));
    const std::string name = v3_pool(kind);
    if (name.empty())
        throw std::runtime_error("unknown v3 Pooling type " +
                                 std::to_string(kind) + " on node '" + n.name + "'");
    const int sy = static_cast<int>(n.attr_int("size_y", 1));
    const int sx = static_cast<int>(n.attr_int("size_x", 1));
    const int ty = static_cast<int>(n.attr_int("stride_y", 1));
    const int tx = static_cast<int>(n.attr_int("stride_x", 1));
    const int py = static_cast<int>(n.attr_int("pad_y", 0));
    const int px = static_cast<int>(n.attr_int("pad_x", 0));
    const bool include_pad = n.attr_bool("pool_region_include_padding", false);
    n.type = "Pool";
    n.attrs.clear();
    n.attrs.push_back(string_attr("pool_type", name));
    n.attrs.push_back(tensor_attr("filter_size", int_tensor(n.name + ".filter", {sy, sx})));
    n.attrs.push_back(tensor_attr("stride", int_tensor(n.name + ".stride", {ty, tx})));
    n.attrs.push_back(tensor_attr(
        "pad_amount", int_tensor(n.name + ".pad", {py, py, px, px}, {2, 2})));
    n.attrs.push_back(bool_attr("count_pad_for_edges", include_pad));
}

inline void v3_eltwise_node(Node& n) {
    const int op = static_cast<int>(n.attr_int("op", -1));
    const std::string name = v3_eltwise(op);
    if (name.empty())
        throw std::runtime_error("unknown v3 ElementwiseBinaryOp op " +
                                 std::to_string(op) + " on node '" + n.name + "'");
    n.type = "Eltwise_Binary";
    n.attrs.clear();
    n.attrs.push_back(string_attr("eltwise_type", name));
}

inline void v3_permute(Node& n) {
    const std::vector<int32_t> order = n.attr_ints("order");
    n.type = "Transpose";
    n.attrs.clear();
    n.attrs.push_back(tensor_attr("perm", int_tensor(n.name + ".perm", order)));
}

inline void v3_slice(Node& n) {
    // v3 stores the cut points as a byte list; the values are unsigned even
    // though the container type is signed, so 0x80 means 128, not -128
    std::vector<int32_t> points;
    for (int32_t p : n.attr_ints("slice_points")) points.push_back(p & 0xFF);
    const int axis = static_cast<int>(n.attr_int("axis", 0));
    n.type = "Split";
    n.attrs.clear();
    n.attrs.push_back(int_attr("axis", axis));
    n.attrs.push_back(tensor_attr("split_index",
                                  int_tensor(n.name + ".split", points)));
}

inline void v3_scaling(Node& n) {
    const int mode = static_cast<int>(n.attr_int("resize_mode", 0));
    const std::string name = v3_resize(mode);
    if (name.empty())
        throw std::runtime_error("unknown v3 Scaling resize_mode " +
                                 std::to_string(mode) + " on node '" + n.name + "'");
    const double sh = n.attr_float("scale_h", 0.0);
    const double sw = n.attr_float("scale_w", 0.0);
    const bool align = n.attr_bool("align_corners", false);
    const bool half = n.attr_bool("half_pixel_centers", false);
    n.type = name;
    n.attrs.clear();
    n.attrs.push_back(float_attr("scale_height", sh));
    n.attrs.push_back(float_attr("scale_width", sw));
    n.attrs.push_back(bool_attr("align_corners", align));
    n.attrs.push_back(bool_attr("half_pixel_centers", half));
}

inline void v3_reshape(Node& n, Graph& g) {
    // v3 has no shape attribute: the target is simply the output shape
    const Tensor* out = g.find(n.outputs[0]);
    if (!out || out->shape.empty())
        throw std::runtime_error("Reshape '" + n.name + "' has no output shape");
    n.attrs.clear();
    n.attrs.push_back(tensor_attr(
        "shape", int_tensor(n.name + ".shape", out->shape, {}, "int32")));
}

inline void v3_softmax(Node& n, Graph& g) {
    const Tensor* out = g.find(n.outputs[0]);
    const int rank = out && !out->shape.empty()
                         ? static_cast<int>(out->shape.size()) : 2;
    n.type = "Softmax";
    n.attrs.clear();
    n.attrs.push_back(int_attr("axis", rank - 1));
    n.attrs.push_back(float_attr("beta", 1.0));
}

}  // namespace detail

inline void normalize_v3(Graph& g) {
    std::vector<Node> keep;
    keep.reserve(g.nodes.size());
    for (Node& n : g.nodes) {
        const std::string t = n.type;
        if (t == "Input") {
            for (const std::string& name : n.outputs) {
                Tensor& tensor = g.tensors[name];
                if (tensor.name.empty()) tensor.name = name;
                tensor.location = 0;
            }
            continue;
        }
        if (t == "Const") {
            // the constant's data arrived as a node weight; move it onto the
            // tensor the rest of the graph refers to
            const std::string out = n.outputs.empty() ? std::string()
                                                      : n.outputs[0];
            if (out.empty()) continue;
            Tensor& dst = g.tensors[out];
            if (dst.name.empty()) dst.name = out;
            for (const std::string& in : n.inputs) {
                Tensor* src = g.find(in);
                if (src && !src->data.empty()) {
                    dst.data = src->data;
                    dst.dtype = dst.output_dtype = src->dtype;
                    dst.quant = src->quant;
                    if (!src->shape.empty()) dst.shape = src->shape;
                    g.tensors.erase(in);
                    break;
                }
            }
            dst.location = 4;
            continue;
        }
        if (t == "Convolutional") {
            detail::v3_conv(n, g);
        } else if (t == "Deconvolution") {
            detail::v3_conv(n, g);
            n.type = "TransposeConv2d";
        } else if (t == "Neuron") {
            detail::v3_neuron_node(n);
        } else if (t == "Pooling") {
            detail::v3_pool_node(n);
        } else if (t == "ElementwiseBinaryOp") {
            detail::v3_eltwise_node(n);
        } else if (t == "Permute") {
            detail::v3_permute(n);
        } else if (t == "Slice") {
            detail::v3_slice(n);
        } else if (t == "Scaling") {
            detail::v3_scaling(n);
        } else if (t == "Reshape") {
            detail::v3_reshape(n, g);
        } else if (t == "SoftMax" || t == "Softmax") {
            detail::v3_softmax(n, g);
        } else if (t == "Batchnorm") {
            detail::sort_weight_inputs(n);
        }

        // v3 carries per layer bookkeeping the v4 vocabulary has no place for
        // (FxpData encodings, layer_affinity); the encodings were already
        // consumed when the weights were read
        std::vector<Attr> kept;
        for (Attr& a : n.attrs)
            if (a.kind != "attributes" && a.kind != "none") kept.push_back(a);
        n.attrs = kept;
        keep.push_back(n);
    }
    g.nodes = keep;
}

}  // namespace dlcflat
