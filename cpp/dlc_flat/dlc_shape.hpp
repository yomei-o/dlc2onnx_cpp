// Shape inference over the DLC graph IR; the C++ twin of python/dlc/shape.py.
//
// A DLC records the shape of every tensor, so onnx2dlc has to work them out:
// ONNX normally carries shapes only for the graph boundary.  Inference runs on
// the DLC side because the op set is smaller and already in one layout.
// Everything here is NHWC, the layout SNPE uses.
//
// A rank 0 scalar and an unknown shape are both "empty" as a vector, and
// conflating them makes `Div(x, 2.0)` poison every shape downstream of it, so
// OptShape carries the distinction explicitly.
#pragma once

#include <algorithm>
#include <map>
#include <stdexcept>
#include <vector>

#include "dlc_ir.hpp"

namespace dlcflat {

using Shape = std::vector<int32_t>;

struct OptShape {
    bool has = false;
    Shape v;

    OptShape() = default;
    OptShape(const Shape& s) : has(true), v(s) {}          // NOLINT
    static OptShape unknown() { return OptShape(); }

    explicit operator bool() const { return has; }
    size_t rank() const { return v.size(); }
    int32_t operator[](size_t i) const { return v[i]; }
};

inline OptShape broadcast(const OptShape& a, const OptShape& b) {
    if (!a || !b) return OptShape::unknown();
    const size_t n = a.rank() > b.rank() ? a.rank() : b.rank();
    Shape x(n, 1), y(n, 1), out(n, 1);
    std::copy(a.v.begin(), a.v.end(), x.begin() + (n - a.rank()));
    std::copy(b.v.begin(), b.v.end(), y.begin() + (n - b.rank()));
    for (size_t i = 0; i < n; ++i) {
        if (x[i] == y[i] || y[i] == 1) out[i] = x[i];
        else if (x[i] == 1) out[i] = y[i];
        else throw std::runtime_error("cannot broadcast shapes");
    }
    return OptShape(out);
}

inline int32_t spatial_out(int32_t size, int32_t kernel, int32_t stride,
                           int32_t dilation, int32_t before, int32_t after) {
    if (stride <= 0) stride = 1;
    const int32_t eff = dilation * (kernel - 1) + 1;
    return (size + before + after - eff) / stride + 1;
}

inline OptShape conv_out(const Node& n, const OptShape& in, const OptShape& w,
                         bool transposed) {
    if (!in || !w || in.rank() != 4 || w.rank() != 4) return OptShape::unknown();
    const std::vector<int32_t> stride = n.attr_ints("stride", {1, 1});
    const std::vector<int32_t> dil = n.attr_ints("dilation", {1, 1});
    const std::vector<int32_t> pad = n.attr_ints("pad_amount", {0, 0, 0, 0});
    const int32_t kh = w[0], kw = w[1];
    int32_t cout = w[3];
    int32_t oh, ow;
    if (transposed) {
        const int32_t group =
            n.attr_int("group", 1) > 0 ? static_cast<int32_t>(n.attr_int("group", 1)) : 1;
        cout = w[2] * group;
        oh = (in[1] - 1) * stride[0] - pad[0] - pad[1] + dil[0] * (kh - 1) + 1;
        ow = (in[2] - 1) * stride[1] - pad[2] - pad[3] + dil[1] * (kw - 1) + 1;
    } else {
        oh = spatial_out(in[1], kh, stride[0], dil[0], pad[0], pad[1]);
        ow = spatial_out(in[2], kw, stride[1], dil[1], pad[2], pad[3]);
    }
    return OptShape(Shape{in[0], oh, ow, cout});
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

// ONNX allows a negative axis, so it is resolved against the rank first.
inline int axis_of(const Node& n, const OptShape& s, int dflt = 0) {
    int axis = static_cast<int>(n.attr_int("axis", dflt));
    if (axis < 0) axis += static_cast<int>(s.rank());
    return axis;
}

// Shapes of one node's outputs given its input shapes.
inline std::vector<OptShape> infer_node(const Node& n,
                                        const std::vector<OptShape>& in) {
    const std::string& t = n.type;
    std::vector<OptShape> out;
    const OptShape none;
    const OptShape& a = in.empty() ? none : in[0];
    const OptShape& b = in.size() > 1 ? in[1] : none;
    const bool elementwise_named = t.rfind("ElementWise", 0) == 0;

    if (t == "Conv2d" || t == "Convolutional" || t == "DepthWiseConv2d") {
        out.push_back(conv_out(n, a, b, false));
    } else if (t == "TransposeConv2d" || t == "Deconvolution") {
        out.push_back(conv_out(n, a, b, true));
    } else if (t == "Pool" || t == "Pooling" || t == "PoolMax2d" ||
               t == "PoolAvg2d") {
        if (a && a.rank() == 4) {
            const std::vector<int32_t> k = n.attr_ints("filter_size", {1, 1});
            const std::vector<int32_t> s = n.attr_ints("stride", {1, 1});
            const std::vector<int32_t> p = n.attr_ints("pad_amount", {0, 0, 0, 0});
            out.push_back(OptShape(Shape{
                a[0], spatial_out(a[1], k[0], s[0], 1, p[0], p[1]),
                spatial_out(a[2], k[1], s[1], 1, p[2], p[3]), a[3]}));
        }
    } else if (t == "Eltwise_Binary" || (elementwise_named && in.size() > 1)) {
        OptShape acc = a;
        for (size_t i = 1; i < in.size(); ++i) acc = broadcast(acc, in[i]);
        out.push_back(acc);
    } else if (t == "Neuron" || t == "Relu" || t == "ReLU" || t == "Sigmoid" ||
               t == "SoftMax" || t == "Softmax" || t == "Prelu" ||
               t == "Batchnorm" || t == "BatchNorm" || t == "Eltwise_Unary" ||
               t == "Cast" || t == "Dropout" || t == "Lrn" || t == "Input" ||
               elementwise_named) {
        out.push_back(a);
    } else if (t == "Concat") {
        const int axis = axis_of(n, a);
        bool ok = !in.empty() && a && axis >= 0 &&
                  axis < static_cast<int>(a.rank());
        for (const OptShape& s : in) ok = ok && static_cast<bool>(s);
        if (ok) {
            Shape acc = a.v;
            int32_t total = 0;
            for (const OptShape& s : in) total += s[axis];
            acc[axis] = total;
            out.push_back(OptShape(acc));
        }
    } else if (t == "Split") {
        const int axis = axis_of(n, a);
        const std::vector<int32_t> cuts = n.attr_ints("split_index");
        if (a && axis >= 0 && axis < static_cast<int>(a.rank())) {
            std::vector<int32_t> bounds;
            bounds.push_back(0);
            for (int32_t c : cuts) bounds.push_back(c);
            bounds.push_back(a[axis]);
            for (size_t i = 0; i + 1 < bounds.size(); ++i) {
                Shape piece = a.v;
                piece[axis] = bounds[i + 1] - bounds[i];
                out.push_back(OptShape(piece));
            }
        }
    } else if (t == "Reshape") {
        const std::vector<int32_t> target = n.attr_ints("shape");
        if (!target.empty() && a) out.push_back(OptShape(resolve_reshape(target, a.v)));
    } else if (t == "Transpose" || t == "Permute") {
        const std::vector<int32_t> perm = n.attr_ints("perm");
        if (a && !perm.empty() && perm.size() == a.rank()) {
            Shape piece;
            for (int32_t p : perm) piece.push_back(a[p]);
            out.push_back(OptShape(piece));
        }
    } else if (t == "StridedSlice") {
        const std::vector<int32_t> ranges = n.attr_ints("ranges");
        if (a && ranges.size() == 3 * a.rank()) {
            Shape piece;
            for (size_t i = 0; i < a.rank(); ++i) {
                const int32_t lo = ranges[3 * i], hi = ranges[3 * i + 1];
                int32_t step = ranges[3 * i + 2];
                if (step == 0) step = 1;
                const int32_t count = (hi - lo + step - 1) / step;
                piece.push_back(count > 0 ? count : 0);
            }
            out.push_back(OptShape(piece));
        }
    } else if (t == "ResizeNearestNeighbor" || t == "ResizeBilinear" ||
               t == "Resize") {
        const double sh = n.attr_float("scale_height", 0.0);
        const double sw = n.attr_float("scale_width", 0.0);
        if (a && a.rank() == 4 && sh > 0.0 && sw > 0.0)
            out.push_back(OptShape(Shape{a[0],
                                         static_cast<int32_t>(a[1] * sh + 0.5),
                                         static_cast<int32_t>(a[2] * sw + 0.5),
                                         a[3]}));
    } else if (t == "FullyConnected") {
        if (a && b) out.push_back(OptShape(Shape{a[0], b[0]}));
    } else if (t == "MatMul") {
        if (a && b && a.rank() > 0) {
            Shape piece(a.v.begin(), a.v.end() - 1);
            piece.push_back(b.v.back());
            out.push_back(OptShape(piece));
        }
    } else if (t == "Gather") {
        const int axis = axis_of(n, a);
        if (a && b && axis >= 0 && axis < static_cast<int>(a.rank())) {
            Shape piece(a.v.begin(), a.v.begin() + axis);
            piece.insert(piece.end(), b.v.begin(), b.v.end());
            piece.insert(piece.end(), a.v.begin() + axis + 1, a.v.end());
            out.push_back(OptShape(piece));
        }
    } else if (t == "Pad") {
        const std::vector<int32_t> pads = n.attr_ints("pad_amount");
        if (a && pads.size() == 2 * a.rank()) {
            Shape piece;
            for (size_t i = 0; i < a.rank(); ++i)
                piece.push_back(a[i] + pads[2 * i] + pads[2 * i + 1]);
            out.push_back(OptShape(piece));
        }
    } else if (t == "Reduce" || t.rfind("Reduce", 0) == 0) {
        const std::vector<int32_t> axes = n.attr_ints("axes");
        const bool keep = n.attr_bool("keep_dims", true);
        if (a) {
            Shape piece;
            for (size_t i = 0; i < a.rank(); ++i) {
                const bool reduced =
                    std::find(axes.begin(), axes.end(),
                              static_cast<int32_t>(i)) != axes.end();
                if (!reduced) piece.push_back(a[i]);
                else if (keep) piece.push_back(1);
            }
            out.push_back(OptShape(piece));
        }
    }

    while (out.size() < n.outputs.size()) out.push_back(OptShape::unknown());
    return out;
}

// Fill in every tensor shape that can be derived.
inline void infer_graph(Graph& g) {
    std::map<std::string, Shape> shapes;
    for (const auto& kv : g.tensors)
        if (!kv.second.shape.empty()) shapes[kv.first] = kv.second.shape;

    for (const Node& n : g.nodes) {
        std::vector<OptShape> in;
        in.reserve(n.inputs.size());
        for (const std::string& name : n.inputs) {
            auto it = shapes.find(name);
            in.push_back(it == shapes.end() ? OptShape::unknown()
                                            : OptShape(it->second));
        }
        const std::vector<OptShape> out = infer_node(n, in);
        for (size_t i = 0; i < n.outputs.size(); ++i) {
            if (!out[i]) continue;
            if (shapes.find(n.outputs[i]) == shapes.end())
                shapes[n.outputs[i]] = out[i].v;
        }
    }
    for (const auto& kv : shapes) {
        Tensor& t = g.tensors[kv.first];
        if (t.name.empty()) t.name = kv.first;
        if (t.shape.empty()) t.shape = kv.second;
    }
}

}  // namespace dlcflat
