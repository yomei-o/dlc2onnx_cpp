// Shape inference over the DLC graph IR; the C++ twin of python/dlc/shape.py.
//
// A DLC records the shape of every tensor, so onnx2dlc has to work them out:
// ONNX normally carries shapes only for the graph boundary.  Inference runs on
// the DLC side because the op set is smaller and already in one layout.
// Everything here is NHWC, the layout SNPE uses.
#pragma once

#include <stdexcept>
#include <vector>

#include "dlc_ir.hpp"

namespace dlcflat {

using Shape = std::vector<int32_t>;

// An empty shape means "not known"; callers must not treat it as rank 0.
inline bool known(const Shape& s) { return !s.empty(); }

inline Shape broadcast(const Shape& a, const Shape& b) {
    if (!known(a) || !known(b)) return Shape();
    const size_t n = a.size() > b.size() ? a.size() : b.size();
    Shape x(n, 1), y(n, 1), out(n, 1);
    std::copy(a.begin(), a.end(), x.begin() + (n - a.size()));
    std::copy(b.begin(), b.end(), y.begin() + (n - b.size()));
    for (size_t i = 0; i < n; ++i) {
        if (x[i] == y[i] || y[i] == 1) out[i] = x[i];
        else if (x[i] == 1) out[i] = y[i];
        else throw std::runtime_error("cannot broadcast shapes");
    }
    return out;
}

inline int32_t spatial_out(int32_t size, int32_t kernel, int32_t stride,
                           int32_t dilation, int32_t before, int32_t after) {
    if (stride <= 0) stride = 1;
    const int32_t eff = dilation * (kernel - 1) + 1;
    return (size + before + after - eff) / stride + 1;
}

inline Shape conv_out(const Node& n, const Shape& in, const Shape& w,
                      bool transposed) {
    if (in.size() != 4 || w.size() != 4) return Shape();
    const std::vector<int32_t> stride = n.attr_ints("stride", {1, 1});
    const std::vector<int32_t> dil = n.attr_ints("dilation", {1, 1});
    const std::vector<int32_t> pad = n.attr_ints("pad_amount", {0, 0, 0, 0});
    const int32_t kh = w[0], kw = w[1];
    int32_t cout = w[3];
    int32_t oh, ow;
    if (transposed) {
        cout = w[2] * static_cast<int32_t>(n.attr_int("group", 1) > 0
                                               ? n.attr_int("group", 1) : 1);
        oh = (in[1] - 1) * stride[0] - pad[0] - pad[1] + dil[0] * (kh - 1) + 1;
        ow = (in[2] - 1) * stride[1] - pad[2] - pad[3] + dil[1] * (kw - 1) + 1;
    } else {
        oh = spatial_out(in[1], kh, stride[0], dil[0], pad[0], pad[1]);
        ow = spatial_out(in[2], kw, stride[1], dil[1], pad[2], pad[3]);
    }
    return Shape{in[0], oh, ow, cout};
}

inline Shape resolve_reshape(const std::vector<int32_t>& target,
                             const Shape& src) {
    Shape out(target.begin(), target.end());
    int64_t total = 1;
    for (int32_t d : src) total *= d;
    int64_t known_product = 1;
    int free_index = -1;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] < 0) free_index = static_cast<int>(i);
        else known_product *= out[i];
    }
    if (free_index >= 0 && known_product > 0)
        out[free_index] = static_cast<int32_t>(total / known_product);
    return out;
}

// Shapes of one node's outputs given its input shapes; unknown entries stay
// empty.
inline std::vector<Shape> infer_node(const Node& n,
                                     const std::vector<Shape>& in) {
    const std::string& t = n.type;
    std::vector<Shape> out;
    const Shape empty;
    const Shape& a = in.empty() ? empty : in[0];

    if (t == "Conv2d" || t == "Convolutional" || t == "DepthWiseConv2d") {
        out.push_back(conv_out(n, a, in.size() > 1 ? in[1] : empty, false));
    } else if (t == "TransposeConv2d" || t == "Deconvolution") {
        out.push_back(conv_out(n, a, in.size() > 1 ? in[1] : empty, true));
    } else if (t == "Pool" || t == "Pooling" || t == "PoolMax2d" ||
               t == "PoolAvg2d") {
        if (a.size() == 4) {
            const std::vector<int32_t> k = n.attr_ints("filter_size", {1, 1});
            const std::vector<int32_t> s = n.attr_ints("stride", {1, 1});
            const std::vector<int32_t> p = n.attr_ints("pad_amount", {0, 0, 0, 0});
            out.push_back(Shape{a[0],
                                spatial_out(a[1], k[0], s[0], 1, p[0], p[1]),
                                spatial_out(a[2], k[1], s[1], 1, p[2], p[3]),
                                a[3]});
        }
    } else if (t == "Neuron" || t == "Relu" || t == "ReLU" || t == "Sigmoid" ||
               t == "SoftMax" || t == "Softmax" || t == "Prelu" ||
               t == "Batchnorm" || t == "BatchNorm" || t == "Eltwise_Unary" ||
               t == "Cast" || t == "Dropout" || t == "Lrn" ||
               t.rfind("ElementWise", 0) == 0) {
        if (t.rfind("ElementWise", 0) == 0 && in.size() > 1) {
            Shape acc = a;
            for (size_t i = 1; i < in.size(); ++i) acc = broadcast(acc, in[i]);
            out.push_back(acc);
        } else {
            out.push_back(a);
        }
    } else if (t == "Eltwise_Binary") {
        Shape acc = a;
        for (size_t i = 1; i < in.size(); ++i) acc = broadcast(acc, in[i]);
        out.push_back(acc);
    } else if (t == "Concat") {
        const int axis = static_cast<int>(n.attr_int("axis", 0));
        bool ok = !in.empty();
        for (const Shape& s : in) ok = ok && known(s);
        if (ok) {
            Shape acc = a;
            int32_t total = 0;
            for (const Shape& s : in) total += s[axis];
            acc[axis] = total;
            out.push_back(acc);
        }
    } else if (t == "Split") {
        const int axis = static_cast<int>(n.attr_int("axis", 0));
        const std::vector<int32_t> cuts = n.attr_ints("split_index");
        if (known(a)) {
            std::vector<int32_t> bounds;
            bounds.push_back(0);
            for (int32_t c : cuts) bounds.push_back(c);
            bounds.push_back(a[axis]);
            for (size_t i = 0; i + 1 < bounds.size(); ++i) {
                Shape piece = a;
                piece[axis] = bounds[i + 1] - bounds[i];
                out.push_back(piece);
            }
        }
    } else if (t == "Reshape") {
        const std::vector<int32_t> target = n.attr_ints("shape");
        if (!target.empty() && known(a)) out.push_back(resolve_reshape(target, a));
    } else if (t == "Transpose" || t == "Permute") {
        const std::vector<int32_t> perm = n.attr_ints("perm");
        if (known(a) && !perm.empty()) {
            Shape piece;
            for (int32_t p : perm) piece.push_back(a[p]);
            out.push_back(piece);
        }
    } else if (t == "StridedSlice") {
        const std::vector<int32_t> ranges = n.attr_ints("ranges");
        if (known(a) && ranges.size() == 3 * a.size()) {
            Shape piece;
            for (size_t i = 0; i < a.size(); ++i) {
                const int32_t b = ranges[3 * i], e = ranges[3 * i + 1];
                int32_t s = ranges[3 * i + 2];
                if (s == 0) s = 1;
                const int32_t n_out = (e - b + s - 1) / s;
                piece.push_back(n_out > 0 ? n_out : 0);
            }
            out.push_back(piece);
        }
    } else if (t == "ResizeNearestNeighbor" || t == "ResizeBilinear" ||
               t == "Resize") {
        const double sh = n.attr_float("scale_height", 0.0);
        const double sw = n.attr_float("scale_width", 0.0);
        if (a.size() == 4 && sh > 0.0 && sw > 0.0)
            out.push_back(Shape{a[0], static_cast<int32_t>(a[1] * sh + 0.5),
                                static_cast<int32_t>(a[2] * sw + 0.5), a[3]});
    } else if (t == "FullyConnected") {
        if (known(a) && in.size() > 1 && known(in[1]))
            out.push_back(Shape{a[0], in[1][0]});
    } else if (t == "MatMul") {
        if (known(a) && in.size() > 1 && known(in[1])) {
            Shape piece(a.begin(), a.end() - 1);
            piece.push_back(in[1].back());
            out.push_back(piece);
        }
    } else if (t == "Gather") {
        const int axis = static_cast<int>(n.attr_int("axis", 0));
        if (known(a) && in.size() > 1 && known(in[1])) {
            Shape piece(a.begin(), a.begin() + axis);
            piece.insert(piece.end(), in[1].begin(), in[1].end());
            piece.insert(piece.end(), a.begin() + axis + 1, a.end());
            out.push_back(piece);
        }
    } else if (t == "Pad") {
        const std::vector<int32_t> pads = n.attr_ints("pad_amount");
        if (known(a) && pads.size() == 2 * a.size()) {
            Shape piece;
            for (size_t i = 0; i < a.size(); ++i)
                piece.push_back(a[i] + pads[2 * i] + pads[2 * i + 1]);
            out.push_back(piece);
        }
    } else if (t == "Reduce" || t.rfind("Reduce", 0) == 0) {
        const std::vector<int32_t> axes = n.attr_ints("axes");
        const bool keep = n.attr_bool("keep_dims", true);
        if (known(a)) {
            Shape piece;
            for (size_t i = 0; i < a.size(); ++i) {
                const bool reduced =
                    std::find(axes.begin(), axes.end(),
                              static_cast<int32_t>(i)) != axes.end();
                if (!reduced) piece.push_back(a[i]);
                else if (keep) piece.push_back(1);
            }
            out.push_back(piece);
        }
    } else if (t == "Input") {
        out.push_back(a);
    }

    while (out.size() < n.outputs.size()) out.push_back(Shape());
    return out;
}

// Fill in every tensor shape that can be derived.
inline void infer_graph(Graph& g) {
    std::map<std::string, Shape> shapes;
    for (const auto& kv : g.tensors)
        if (!kv.second.shape.empty()) shapes[kv.first] = kv.second.shape;

    for (const Node& n : g.nodes) {
        std::vector<Shape> in;
        in.reserve(n.inputs.size());
        for (const std::string& name : n.inputs) {
            auto it = shapes.find(name);
            in.push_back(it == shapes.end() ? Shape() : it->second);
        }
        const std::vector<Shape> out = infer_node(n, in);
        for (size_t i = 0; i < n.outputs.size(); ++i) {
            if (!known(out[i])) continue;
            if (shapes.find(n.outputs[i]) == shapes.end())
                shapes[n.outputs[i]] = out[i];
        }
    }
    for (const auto& kv : shapes) {
        Tensor& t = g.tensors[kv.first];
        if (t.name.empty()) t.name = kv.first;
        if (t.shape.empty()) t.shape = kv.second;
    }
}

}  // namespace dlcflat
