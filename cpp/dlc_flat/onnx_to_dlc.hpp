// ONNX -> DLC graph IR; the C++ twin of python/dlc/to_dlc.py.
//
// Layout.  ONNX activations are NCHW and convolution weights OIHW; SNPE wants
// NHWC and HWIO.  Spatial ops are wrapped in Transpose pairs and the redundant
// ones folded away, exactly as the reverse direction does.
//
// Constant folding.  A DLC graph is fully static: there is no Shape op and no
// runtime computed Reshape target.  Anything computable from constants and
// known shapes is evaluated here instead of being emitted, which is what SNPE's
// own converter does.
#pragma once

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "dlc_ir.hpp"
#include "dlc_shape.hpp"
#include "dlc_to_onnx.hpp"   // transpose_bytes
#include "onnx_read.hpp"

namespace dlcflat {
namespace todlc {

const std::vector<int32_t> NCHW_TO_NHWC = {0, 2, 3, 1};
const std::vector<int32_t> NHWC_TO_NCHW = {0, 3, 1, 2};
const char* const PACKAGE = "qti.aisw";

struct Report {
    size_t nodes_in = 0;
    size_t nodes_out = 0;
    size_t tensors = 0;
    size_t folded_constants = 0;
};

inline const std::map<std::string, std::string>& neuron_from_onnx() {
    static const std::map<std::string, std::string> t = {
        {"Relu", "Relu"}, {"Sigmoid", "Sigmoid"}, {"Tanh", "Tanh"},
        {"Elu", "Elu"}, {"Softplus", "Softplus"}, {"HardSwish", "HardSwish"},
        {"Gelu", "Gelu"},
    };
    return t;
}

inline const std::map<std::string, std::string>& binary_from_onnx() {
    static const std::map<std::string, std::string> t = {
        {"Add", "ElementWiseAdd"}, {"Sub", "ElementWiseSubtract"},
        {"Mul", "ElementWiseMultiply"}, {"Div", "ElementWiseDivide"},
        {"Max", "ElementWiseMaximum"}, {"Min", "ElementWiseMinimum"},
        {"Pow", "ElementWisePower"}, {"And", "ElementWiseAnd"},
        {"Or", "ElementWiseOr"}, {"Equal", "ElementWiseEqual"},
        {"Greater", "ElementWiseGreater"}, {"Less", "ElementWiseLess"},
        {"Where", "ElementWiseSelect"},
    };
    return t;
}

inline const std::map<std::string, std::string>& unary_from_onnx() {
    static const std::map<std::string, std::string> t = {
        {"Abs", "ElementWiseAbs"}, {"Ceil", "ElementWiseCeil"},
        {"Exp", "ElementWiseExp"}, {"Floor", "ElementWiseFloor"},
        {"Log", "ElementWiseLog"}, {"Neg", "ElementWiseNeg"},
        {"Not", "ElementWiseNot"}, {"Round", "ElementWiseRound"},
        {"Sin", "ElementWiseSin"}, {"Cos", "ElementWiseCos"},
        {"Sqrt", "ElementWiseSqrt"}, {"Sign", "ElementWiseSign"},
    };
    return t;
}

inline bool foldable(const std::string& op) {
    static const std::set<std::string> t = {
        "Constant", "Shape", "Gather", "Concat", "Slice", "Unsqueeze",
        "Squeeze", "Cast", "Add", "Sub", "Mul", "Div", "Range",
        "ConstantOfShape", "Reshape", "Identity"};
    return t.count(op) != 0;
}

inline std::vector<int64_t> ints_of(const Tensor& t) {
    std::vector<int64_t> out;
    const size_t size = dtype_size(t.dtype) ? dtype_size(t.dtype) : 1;
    const size_t n = t.data.size() / size;
    const bool sign = t.dtype[0] == 'i' || t.dtype[0] == 'q';
    for (size_t i = 0; i < n; ++i) {
        if (t.dtype == "float32") {
            float v;
            std::memcpy(&v, &t.data[i * 4], 4);
            out.push_back(static_cast<int64_t>(v));
        } else if (size == 8) {
            int64_t v;
            std::memcpy(&v, &t.data[i * 8], 8);
            out.push_back(v);
        } else if (size == 4) {
            uint32_t v;
            std::memcpy(&v, &t.data[i * 4], 4);
            if (sign) out.push_back(static_cast<int32_t>(v));
            else out.push_back(v);
        } else if (size == 2) {
            uint16_t v;
            std::memcpy(&v, &t.data[i * 2], 2);
            if (sign) out.push_back(static_cast<int16_t>(v));
            else out.push_back(v);
        } else {
            if (sign) out.push_back(static_cast<int8_t>(t.data[i]));
            else out.push_back(t.data[i]);
        }
    }
    return out;
}

inline Tensor make_int_tensor(const std::string& name,
                              const std::vector<int64_t>& values,
                              const std::vector<int32_t>& dims = {},
                              const std::string& dtype = "uint32") {
    std::vector<int32_t> narrow(values.begin(), values.end());
    return int_tensor(name, narrow, dims, dtype);
}

class Converter {
public:
    Converter(const onnxin::Model& model) : om_(model), og_(model.graph) {
        g_.name = og_.name.empty() ? "graph" : og_.name;
    }

    Graph run();
    size_t folded() const { return consts_.size(); }

private:
    std::string fresh(const std::string& stem) {
        return stem + "__" + std::to_string(++counter_);
    }

    void emit(const std::string& type, const std::string& name,
              const std::vector<std::string>& inputs,
              const std::vector<std::string>& outputs,
              std::vector<Attr> attrs = {}) {
        attrs.push_back(string_attr("packageName", PACKAGE));
        Node n;
        n.name = name;
        n.type = type;
        n.inputs = inputs;
        n.outputs = outputs;
        n.attrs = attrs;
        // presence in shapes_ is what "known" means, so a rank 0 scalar
        // stays distinct from a shape we could not work out
        std::vector<OptShape> in;
        for (const std::string& s : inputs) {
            auto it = shapes_.find(s);
            in.push_back(it == shapes_.end() ? OptShape::unknown()
                                             : OptShape(it->second));
        }
        const std::vector<OptShape> out = infer_node(n, in);
        for (size_t i = 0; i < outputs.size(); ++i)
            if (out[i]) shapes_[outputs[i]] = out[i].v;
        g_.nodes.push_back(std::move(n));
    }

    Tensor& tensor(const std::string& name) {
        Tensor& t = g_.tensors[name];
        if (t.name.empty()) t.name = name;
        return t;
    }

    std::string add_static(const Tensor& t) {
        g_.tensors[t.name] = t;
        shapes_[t.name] = t.shape;
        return t.name;
    }

    const Tensor& const_tensor(const std::string& name) const {
        auto it = consts_.find(name);
        if (it == consts_.end())
            throw std::runtime_error("'" + name + "' is not a constant");
        return it->second;
    }

    // the fresh() calls are hoisted because function argument evaluation is
    // unsequenced in C++: leaving them inline makes the generated names
    // depend on the compiler and diverge from the Python port
    std::string to_nhwc(const std::string& name, const std::string& stem) {
        const std::string out = fresh(stem + "_nhwc");
        const std::string node = fresh(stem + "_to_nhwc");
        const std::string perm = fresh("perm");
        emit("Transpose", node, {name}, {out},
             {tensor_attr("perm", int_tensor(perm, NCHW_TO_NHWC))});
        return out;
    }

    void from_nhwc(const std::string& name, const std::string& out,
                   const std::string& stem) {
        const std::string node = fresh(stem + "_to_nchw");
        const std::string perm = fresh("perm");
        emit("Transpose", node, {name}, {out},
             {tensor_attr("perm", int_tensor(perm, NHWC_TO_NCHW))});
    }

    bool fold(const onnxin::Node& n);
    void convert(const onnxin::Node& n);
    void conv(const onnxin::Node& n, bool transposed);
    void pool(const onnxin::Node& n, const std::string& kind,
              const std::vector<int64_t>& kernel_override);
    void resize(const onnxin::Node& n);
    void split(const onnxin::Node& n);
    void slice(const onnxin::Node& n);
    void reshape(const onnxin::Node& n);
    void gemm(const onnxin::Node& n);

    const onnxin::Model& om_;
    const onnxin::Graph& og_;
    Graph g_;
    std::map<std::string, Tensor> consts_;
    std::map<std::string, Shape> shapes_;
    size_t counter_ = 0;
};

inline bool Converter::fold(const onnxin::Node& n) {
    const std::string& t = n.op_type;
    if (t == "Constant") {
        const onnxin::Attribute* a = n.find("value");
        if (!a) return false;
        Tensor c;
        c.name = n.outputs[0];
        c.shape.assign(a->tensor.dims.begin(), a->tensor.dims.end());
        c.dtype = c.output_dtype = a->tensor.dlc_dtype();
        c.location = 4;
        c.data = a->tensor.raw;
        consts_[c.name] = c;
        return true;
    }
    if (t == "Shape") {
        auto it = shapes_.find(n.inputs[0]);
        if (it == shapes_.end()) return false;
        const Shape& s = it->second;
        const int64_t start = n.attr_int("start", 0);
        const int64_t end = n.attr_int("end", static_cast<int64_t>(s.size()));
        std::vector<int64_t> vals(s.begin() + start, s.begin() + end);
        consts_[n.outputs[0]] = make_int_tensor(n.outputs[0], vals);
        return true;
    }
    std::vector<const Tensor*> in;
    for (const std::string& name : n.inputs) {
        if (name.empty()) continue;
        auto it = consts_.find(name);
        if (it == consts_.end()) return false;
        in.push_back(&it->second);
    }
    if (t == "Identity") {
        consts_[n.outputs[0]] = *in[0];
        return true;
    }
    if (t == "Gather") {
        const std::vector<int64_t> data = ints_of(*in[0]);
        const std::vector<int64_t> idx = ints_of(*in[1]);
        std::vector<int64_t> vals;
        for (int64_t i : idx) vals.push_back(data[static_cast<size_t>(i)]);
        const std::vector<int32_t> dims =
            in[1]->shape.empty() ? std::vector<int32_t>{}
                                 : std::vector<int32_t>{
                                       static_cast<int32_t>(vals.size())};
        consts_[n.outputs[0]] = make_int_tensor(n.outputs[0], vals, dims);
        return true;
    }
    if (t == "Concat") {
        std::vector<int64_t> vals;
        for (const Tensor* c : in) {
            const std::vector<int64_t> v = ints_of(*c);
            vals.insert(vals.end(), v.begin(), v.end());
        }
        consts_[n.outputs[0]] = make_int_tensor(n.outputs[0], vals);
        return true;
    }
    if (t == "Add" || t == "Sub" || t == "Mul" || t == "Div") {
        std::vector<int64_t> a = ints_of(*in[0]), b = ints_of(*in[1]);
        const size_t n_out = a.size() > b.size() ? a.size() : b.size();
        if (a.size() == 1) a.assign(n_out, a[0]);
        if (b.size() == 1) b.assign(n_out, b[0]);
        std::vector<int64_t> vals(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            if (t == "Add") vals[i] = a[i] + b[i];
            else if (t == "Sub") vals[i] = a[i] - b[i];
            else if (t == "Mul") vals[i] = a[i] * b[i];
            else vals[i] = b[i] ? a[i] / b[i] : 0;
        }
        const std::vector<int32_t> dims =
            !in[0]->shape.empty() ? in[0]->shape : in[1]->shape;
        consts_[n.outputs[0]] = make_int_tensor(n.outputs[0], vals, dims);
        return true;
    }
    if (t == "Unsqueeze" || t == "Squeeze" || t == "Cast") {
        consts_[n.outputs[0]] = make_int_tensor(n.outputs[0], ints_of(*in[0]));
        return true;
    }
    if (t == "Range") {
        const int64_t start = ints_of(*in[0])[0];
        const int64_t limit = ints_of(*in[1])[0];
        const int64_t delta = ints_of(*in[2])[0];
        std::vector<int64_t> vals;
        for (int64_t v = start; delta > 0 ? v < limit : v > limit; v += delta)
            vals.push_back(v);
        consts_[n.outputs[0]] = make_int_tensor(n.outputs[0], vals);
        return true;
    }
    if (t == "Slice") {
        const std::vector<int64_t> data = ints_of(*in[0]);
        const int64_t start = ints_of(*in[1])[0];
        int64_t end = ints_of(*in[2])[0];
        if (end > static_cast<int64_t>(data.size()))
            end = static_cast<int64_t>(data.size());
        std::vector<int64_t> vals(data.begin() + start, data.begin() + end);
        consts_[n.outputs[0]] = make_int_tensor(n.outputs[0], vals);
        return true;
    }
    return false;
}

inline void Converter::conv(const onnxin::Node& n, bool transposed) {
    auto it = consts_.find(n.inputs[1]);
    if (it == consts_.end())
        throw std::runtime_error(n.op_type + " '" + n.name +
                                 "' has non constant weights");
    const Tensor& w = it->second;
    std::vector<int32_t> wshape;
    // OIHW -> HWIO (ConvTranspose weights are IOHW, giving HWOI)
    const Bytes raw = onnxconv::transpose_bytes(w.data, w.shape, {2, 3, 1, 0},
                                                4, &wshape);
    Tensor wn = w;
    wn.shape = wshape;
    wn.data = raw;
    add_static(wn);

    std::vector<std::string> inputs = {std::string(), w.name};
    std::string bias_name;
    if (n.inputs.size() > 2 && !n.inputs[2].empty()) {
        bias_name = n.inputs[2];
        add_static(consts_.at(bias_name));
        inputs.push_back(bias_name);
    }

    std::vector<int64_t> kernel = n.attr_ints("kernel_shape");
    if (kernel.empty()) kernel = {wshape[0], wshape[1]};
    std::vector<int64_t> strides = n.attr_ints("strides");
    if (strides.empty()) strides.assign(kernel.size(), 1);
    std::vector<int64_t> dil = n.attr_ints("dilations");
    if (dil.empty()) dil.assign(kernel.size(), 1);
    std::vector<int64_t> pads = n.attr_ints("pads");
    if (pads.empty()) pads.assign(2 * kernel.size(), 0);
    const size_t half = pads.size() / 2;
    std::vector<int64_t> pad_amount;
    for (size_t i = 0; i < half; ++i) {
        pad_amount.push_back(pads[i]);
        pad_amount.push_back(pads[i + half]);
    }
    const int64_t group = n.attr_int("group", 1);

    std::vector<Attr> attrs = {
        tensor_attr("stride", make_int_tensor(fresh("stride"), strides)),
        tensor_attr("dilation", make_int_tensor(fresh("dilation"), dil)),
        tensor_attr("pad_amount",
                    make_int_tensor(fresh("pad"), pad_amount,
                                    {static_cast<int32_t>(half), 2})),
        int_attr("group", group),
        int_attr("padding_size_strategy", 5),
        string_attr("bias_op_name", bias_name),
    };

    std::string type = "Conv2d";
    if (transposed) type = "TransposeConv2d";
    else if (group > 1 && group == wshape[3] && wshape[2] == 1)
        type = "DepthWiseConv2d";

    inputs[0] = to_nhwc(n.inputs[0], n.name);
    const std::string mid = fresh(n.name + "_out");
    emit(type, n.name, inputs, {mid}, attrs);
    from_nhwc(mid, n.outputs[0], n.name);
}

inline void Converter::pool(const onnxin::Node& n, const std::string& kind,
                            const std::vector<int64_t>& kernel_override) {
    std::vector<int64_t> kernel = kernel_override.empty()
                                      ? n.attr_ints("kernel_shape")
                                      : kernel_override;
    if (kernel.empty()) kernel = {1, 1};
    std::vector<int64_t> strides = n.attr_ints("strides");
    if (strides.empty()) strides.assign(kernel.size(), 1);
    std::vector<int64_t> pads = n.attr_ints("pads");
    if (pads.empty()) pads.assign(2 * kernel.size(), 0);
    const size_t half = pads.size() / 2;
    std::vector<int64_t> pad_amount;
    for (size_t i = 0; i < half; ++i) {
        pad_amount.push_back(pads[i]);
        pad_amount.push_back(pads[i + half]);
    }
    std::vector<Attr> attrs = {
        string_attr("pool_type", kind),
        tensor_attr("filter_size", make_int_tensor(fresh("filter"), kernel)),
        tensor_attr("stride", make_int_tensor(fresh("stride"), strides)),
        tensor_attr("pad_amount",
                    make_int_tensor(fresh("pad"), pad_amount,
                                    {static_cast<int32_t>(half), 2})),
        int_attr("padding_size_strategy", 5),
    };
    if (kind == "PoolAvg2d")
        attrs.push_back(bool_attr("count_pad_for_edges",
                                  n.attr_int("count_include_pad", 0) != 0));
    const std::string x = to_nhwc(n.inputs[0], n.name);
    const std::string mid = fresh(n.name + "_out");
    emit("Pool", n.name, {x}, {mid}, attrs);
    from_nhwc(mid, n.outputs[0], n.name);
}

inline void Converter::resize(const onnxin::Node& n) {
    const std::string mode = n.attr_str("mode", "nearest");
    double sh = 0.0, sw = 0.0;
    if (n.inputs.size() > 2 && !n.inputs[2].empty()) {
        auto it = consts_.find(n.inputs[2]);
        if (it != consts_.end() && it->second.data.size() == 16) {
            float v[4];
            std::memcpy(v, it->second.data.data(), 16);
            sh = v[2];
            sw = v[3];
        }
    }
    if ((sh == 0.0 || sw == 0.0) && n.inputs.size() > 3 && !n.inputs[3].empty()) {
        auto it = consts_.find(n.inputs[3]);
        auto sit = shapes_.find(n.inputs[0]);
        if (it != consts_.end() && sit != shapes_.end() && sit->second.size() == 4) {
            const std::vector<int64_t> sizes = ints_of(it->second);
            if (sizes.size() == 4) {
                sh = static_cast<double>(sizes[2]) / sit->second[2];
                sw = static_cast<double>(sizes[3]) / sit->second[3];
            }
        }
    }
    if (sh == 0.0 || sw == 0.0)
        throw std::runtime_error("Resize '" + n.name +
                                 "' has neither scales nor sizes");
    const std::string ctm =
        n.attr_str("coordinate_transformation_mode", "half_pixel");
    std::vector<Attr> attrs = {
        float_attr("scale_height", sh),
        float_attr("scale_width", sw),
        bool_attr("align_corners", ctm == "align_corners"),
        bool_attr("half_pixel_centers", ctm == "half_pixel"),
    };
    const std::string type =
        mode == "nearest" ? "ResizeNearestNeighbor" : "ResizeBilinear";
    const std::string x = to_nhwc(n.inputs[0], n.name);
    const std::string mid = fresh(n.name + "_out");
    emit(type, n.name, {x}, {mid}, attrs);
    from_nhwc(mid, n.outputs[0], n.name);
}

inline void Converter::split(const onnxin::Node& n) {
    int axis = static_cast<int>(n.attr_int("axis", 0));
    {
        auto it = shapes_.find(n.inputs[0]);
        if (axis < 0 && it != shapes_.end())
            axis += static_cast<int>(it->second.size());
    }
    std::vector<int64_t> sizes = n.attr_ints("split");
    if (sizes.empty() && n.inputs.size() > 1) {
        auto it = consts_.find(n.inputs[1]);
        if (it != consts_.end()) sizes = ints_of(it->second);
    }
    if (sizes.empty()) {
        auto it = shapes_.find(n.inputs[0]);
        if (it == shapes_.end())
            throw std::runtime_error("Split '" + n.name + "' has no sizes");
        const size_t k = n.outputs.size();
        sizes.assign(k, it->second[axis] / static_cast<int32_t>(k));
    }
    std::vector<int64_t> cuts;
    int64_t acc = 0;
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
        acc += sizes[i];
        cuts.push_back(acc);
    }
    emit("Split", n.name, {n.inputs[0]}, n.outputs,
         {int_attr("axis", axis),
          tensor_attr("split_index", make_int_tensor(fresh("split"), cuts))});
}

inline void Converter::slice(const onnxin::Node& n) {
    auto sit = shapes_.find(n.inputs[0]);
    if (sit == shapes_.end())
        throw std::runtime_error("Slice '" + n.name +
                                 "' has an unknown input shape");
    const Shape& src = sit->second;
    const std::vector<int64_t> starts = ints_of(const_tensor(n.inputs[1]));
    const std::vector<int64_t> ends = ints_of(const_tensor(n.inputs[2]));
    std::vector<int64_t> axes, steps;
    if (n.inputs.size() > 3 && !n.inputs[3].empty())
        axes = ints_of(const_tensor(n.inputs[3]));
    else
        for (size_t i = 0; i < starts.size(); ++i) axes.push_back(i);
    if (n.inputs.size() > 4 && !n.inputs[4].empty())
        steps = ints_of(const_tensor(n.inputs[4]));
    else
        steps.assign(starts.size(), 1);

    std::vector<int64_t> ranges;
    for (size_t dim = 0; dim < src.size(); ++dim) {
        int64_t b = 0, e = src[dim], s = 1;
        auto ai = std::find(axes.begin(), axes.end(), static_cast<int64_t>(dim));
        if (ai != axes.end()) {
            const size_t i = static_cast<size_t>(ai - axes.begin());
            b = starts[i];
            e = ends[i];
            s = steps[i];
            if (b < 0) b += src[dim];
            if (e < 0) e += src[dim];
            if (e > src[dim]) e = src[dim];
        }
        ranges.push_back(b);
        ranges.push_back(e);
        ranges.push_back(s);
    }
    emit("StridedSlice", n.name, {n.inputs[0]}, n.outputs,
         {tensor_attr("ranges",
                      make_int_tensor(fresh("ranges"), ranges,
                                      {static_cast<int32_t>(src.size()), 3},
                                      "int32"))});
}

inline void Converter::reshape(const onnxin::Node& n) {
    std::vector<int64_t> target = ints_of(const_tensor(n.inputs[1]));
    auto it = shapes_.find(n.inputs[0]);
    if (it != shapes_.end())
        for (size_t i = 0; i < target.size(); ++i)
            if (target[i] == 0 && i < it->second.size()) target[i] = it->second[i];
    emit("Reshape", n.name, {n.inputs[0]}, n.outputs,
         {tensor_attr("shape",
                      make_int_tensor(fresh("shape"), target, {}, "int32"))});
}

inline void Converter::gemm(const onnxin::Node& n) {
    Tensor w = const_tensor(n.inputs[1]);
    if (!n.attr_int("transB", 0)) {
        std::vector<int32_t> wshape;
        w.data = onnxconv::transpose_bytes(w.data, w.shape, {1, 0}, 4, &wshape);
        w.shape = wshape;
    }
    add_static(w);
    std::vector<std::string> inputs = {n.inputs[0], w.name};
    if (n.inputs.size() > 2 && !n.inputs[2].empty())
        inputs.push_back(add_static(consts_.at(n.inputs[2])));
    emit("FullyConnected", n.name, inputs, n.outputs);
}

inline void Converter::convert(const onnxin::Node& n) {
    const std::string& t = n.op_type;
    if (t == "Conv") return conv(n, false);
    if (t == "ConvTranspose") return conv(n, true);
    if (t == "MaxPool") return pool(n, "PoolMax2d", {});
    if (t == "AveragePool") return pool(n, "PoolAvg2d", {});
    if (t == "GlobalAveragePool") {
        auto it = shapes_.find(n.inputs[0]);
        if (it == shapes_.end())
            throw std::runtime_error("GlobalAveragePool '" + n.name +
                                     "' needs a shape");
        return pool(n, "PoolAvg2d", {it->second[2], it->second[3]});
    }
    if (t == "Resize") return resize(n);
    if (t == "Split") return split(n);
    if (t == "Slice") return slice(n);
    if (t == "Reshape") return reshape(n);
    if (t == "Gemm") return gemm(n);
    {
        auto it = neuron_from_onnx().find(t);
        if (it != neuron_from_onnx().end())
            return emit("Neuron", n.name, {n.inputs[0]}, n.outputs,
                        {string_attr("neuron_type", it->second)});
    }
    if (t == "Clip") {
        float lo = n.attr_float("min", 0.0f), hi = n.attr_float("max", 6.0f);
        if (n.inputs.size() > 1 && consts_.count(n.inputs[1]))
            std::memcpy(&lo, consts_.at(n.inputs[1]).data.data(), 4);
        if (n.inputs.size() > 2 && consts_.count(n.inputs[2]))
            std::memcpy(&hi, consts_.at(n.inputs[2]).data.data(), 4);
        return emit("Neuron", n.name, {n.inputs[0]}, n.outputs,
                    {string_attr("neuron_type", "ReluMinMax"),
                     float_attr("min_value", lo), float_attr("max_value", hi)});
    }
    {
        auto it = binary_from_onnx().find(t);
        if (it != binary_from_onnx().end()) {
            for (const std::string& name : n.inputs)
                if (consts_.count(name) && !g_.tensors.count(name))
                    add_static(consts_.at(name));
            return emit("Eltwise_Binary", n.name, n.inputs, n.outputs,
                        {string_attr("eltwise_type", it->second)});
        }
    }
    {
        auto it = unary_from_onnx().find(t);
        if (it != unary_from_onnx().end())
            return emit("Eltwise_Unary", n.name, {n.inputs[0]}, n.outputs,
                        {string_attr("eltwise_type", it->second)});
    }
    if (t == "Concat") {
        for (const std::string& name : n.inputs)
            if (consts_.count(name) && !g_.tensors.count(name))
                add_static(consts_.at(name));
        int64_t axis = n.attr_int("axis", 0);
        auto it = shapes_.find(n.inputs[0]);
        if (axis < 0 && it != shapes_.end())
            axis += static_cast<int64_t>(it->second.size());
        return emit("Concat", n.name, n.inputs, n.outputs,
                    {int_attr("axis", axis)});
    }
    if (t == "Transpose") {
        const std::vector<int64_t> perm = n.attr_ints("perm");
        return emit("Transpose", n.name, {n.inputs[0]}, n.outputs,
                    {tensor_attr("perm", make_int_tensor(fresh("perm"), perm))});
    }
    if (t == "Softmax") {
        int64_t axis = n.attr_int("axis", -1);
        auto it = shapes_.find(n.inputs[0]);
        if (axis < 0 && it != shapes_.end())
            axis += static_cast<int64_t>(it->second.size());
        return emit("Softmax", n.name, {n.inputs[0]}, n.outputs,
                    {int_attr("axis", axis), float_attr("beta", 1.0)});
    }
    if (t == "MatMul") {
        for (const std::string& name : n.inputs)
            if (consts_.count(name) && !g_.tensors.count(name))
                add_static(consts_.at(name));
        return emit("MatMul", n.name, n.inputs, n.outputs);
    }
    if (t == "PRelu") {
        add_static(consts_.at(n.inputs[1]));
        return emit("Prelu", n.name, n.inputs, n.outputs);
    }
    if (t == "BatchNormalization")
        throw std::runtime_error(
            "BatchNormalization '" + n.name + "' must be folded into the "
            "preceding convolution before conversion");
    throw std::runtime_error("unsupported ONNX op '" + t + "' (node '" +
                             n.name + "')");
}

// Drop Transpose pairs that compose to the identity.
inline std::map<std::string, std::string> fold_transposes(Graph& g) {
    std::map<std::string, std::vector<size_t>> consumers;
    std::map<std::string, size_t> producer;
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        for (const std::string& in : g.nodes[i].inputs) consumers[in].push_back(i);
        for (const std::string& out : g.nodes[i].outputs) producer[out] = i;
    }
    std::set<std::string> graph_outputs;
    for (const auto& kv : producer)
        if (!consumers.count(kv.first)) graph_outputs.insert(kv.first);

    std::set<size_t> dead;
    std::map<std::string, std::string> rewrite;
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        Node& n = g.nodes[i];
        if (n.type != "Transpose" || dead.count(i)) continue;
        if (graph_outputs.count(n.outputs[0])) continue;
        auto p = producer.find(n.inputs[0]);
        if (p == producer.end()) continue;
        const size_t j = p->second;
        if (g.nodes[j].type != "Transpose" || dead.count(j)) continue;
        if (consumers[n.inputs[0]].size() != 1) continue;
        const std::vector<int32_t> p1 = g.nodes[j].attr_ints("perm");
        const std::vector<int32_t> p2 = n.attr_ints("perm");
        if (p1.empty() || p1.size() != p2.size()) continue;
        bool identity = true;
        for (size_t k = 0; k < p2.size(); ++k)
            if (p1[p2[k]] != static_cast<int32_t>(k)) identity = false;
        if (!identity) continue;
        rewrite[n.outputs[0]] = g.nodes[j].inputs[0];
        dead.insert(i);
        dead.insert(j);
    }
    for (auto& kv : rewrite) {
        std::string name = kv.second;
        std::set<std::string> seen;
        while (rewrite.count(name) && !seen.count(name)) {
            seen.insert(name);
            name = rewrite[name];
        }
        kv.second = name;
    }
    std::vector<Node> kept;
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (dead.count(i)) continue;
        for (std::string& in : g.nodes[i].inputs) {
            auto it = rewrite.find(in);
            if (it != rewrite.end()) in = it->second;
        }
        kept.push_back(std::move(g.nodes[i]));
    }
    g.nodes.swap(kept);
    return rewrite;
}

inline Graph Converter::run() {
    for (const auto& kv : og_.initializers) {
        Tensor c;
        c.name = kv.first;
        c.shape.assign(kv.second.dims.begin(), kv.second.dims.end());
        c.dtype = c.output_dtype = kv.second.dlc_dtype();
        c.location = 4;
        c.data = kv.second.raw;
        consts_[c.name] = c;
        shapes_[c.name] = c.shape;
    }
    for (const onnxin::ValueInfo& vi : og_.inputs) {
        Shape shape;
        for (int32_t d : vi.shape) shape.push_back(d > 0 ? d : 1);
        Tensor& t = tensor(vi.name);
        t.shape = shape;
        t.location = 0;
        onnxin::Tensor probe;
        probe.data_type = vi.data_type;
        t.dtype = t.output_dtype = probe.dlc_dtype();
        shapes_[vi.name] = shape;
    }

    for (const onnxin::Node& n : og_.nodes) {
        if (foldable(n.op_type) && fold(n)) continue;
        convert(n);
    }

    fold_transposes(g_);

    // every tensor a node touches needs an entry in the tensor table
    for (const Node& node : g_.nodes) {
        std::vector<std::string> names = node.inputs;
        names.insert(names.end(), node.outputs.begin(), node.outputs.end());
        for (const std::string& name : names) {
            Tensor& t = tensor(name);
            auto s = shapes_.find(name);
            if (t.shape.empty() && s != shapes_.end()) t.shape = s->second;
            if (t.location == 3 && t.data.empty()) {
                auto c = consts_.find(name);
                if (c != consts_.end()) {
                    t.dtype = t.output_dtype = c->second.dtype;
                    t.location = 4;
                    t.data = c->second.data;
                    t.shape = c->second.shape;
                }
            }
        }
    }
    infer_graph(g_);
    return g_;
}

}  // namespace todlc

inline Model onnx_to_dlc(const onnxin::Model& src, todlc::Report* report = nullptr) {
    todlc::Converter c(src);
    Graph g = c.run();
    Model out;
    out.major = 4;
    out.minor = 0;
    out.metadata["converter-command"] =
        "onnx2dlc (opset " + std::to_string(src.opset) + ", producer " +
        (src.producer.empty() ? std::string("?") : src.producer) + ")";
    out.metadata["converter-version"] = "dlc2onnx_cpp";
    if (report) {
        report->nodes_in = src.graph.nodes.size();
        report->nodes_out = g.nodes.size();
        report->tensors = g.tensors.size();
        report->folded_constants = c.folded();
    }
    out.graphs.push_back(std::move(g));
    return out;
}

}  // namespace dlcflat
