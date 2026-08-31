// DLC graph IR -> ONNX; the C++ twin of python/dlc/convert.py.
//
// Layout.  SNPE keeps activations in NHWC and convolution weights in HWIO,
// while ONNX wants NCHW and OIHW.  Rather than rewriting every axis attribute,
// the spatial ops are wrapped in Transpose pairs and the redundant ones folded
// away afterwards.  That is always correct and, once folded, leaves transposes
// only where the original model genuinely changed layout.
//
// Fusion.  snpe-onnx-to-dlc folds batch norm into convolution and rewrites
// activations into a single Neuron op, so the result is numerically equivalent
// to the original ONNX but not structurally identical to it.  Nothing can undo
// that; the weights no longer exist separately.
#pragma once

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "dlc_ir.hpp"
#include "dlc_schema.hpp"
#include "dlc_shape.hpp"
#include "onnx_proto.hpp"

namespace dlcflat {

namespace onnxconv {

const std::vector<int32_t> NHWC_TO_NCHW = {0, 3, 1, 2};
const std::vector<int32_t> NCHW_TO_NHWC = {0, 2, 3, 1};

struct Options {
    int opset = 13;
    bool dequantize = true;
    bool nchw_io = false;
    bool fold = true;
};

struct Report {
    size_t nodes_in = 0;
    size_t nodes_out = 0;
    size_t initializers = 0;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

struct OnnxNode {
    std::string op;
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<onnxpb::Attribute> attrs;
};

inline std::vector<int32_t> permute(const std::vector<int32_t>& perm,
                                    const std::vector<int32_t>& seq) {
    std::vector<int32_t> out;
    out.reserve(perm.size());
    for (int32_t p : perm) out.push_back(seq[p]);
    return out;
}

// Transpose a packed C-order buffer.
inline Bytes transpose_bytes(const Bytes& raw, const std::vector<int32_t>& shape,
                             const std::vector<int32_t>& perm, size_t itemsize,
                             std::vector<int32_t>* out_shape) {
    size_t n = 1;
    for (int32_t d : shape) n *= static_cast<size_t>(d);
    Bytes out(n * itemsize);
    *out_shape = permute(perm, shape);
    std::vector<size_t> stride(shape.size(), 1);
    size_t acc = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        stride[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    std::vector<int32_t> idx(out_shape->size(), 0);
    for (size_t pos = 0; pos < n; ++pos) {
        size_t src = 0;
        for (size_t d = 0; d < idx.size(); ++d)
            src += static_cast<size_t>(idx[d]) * stride[perm[d]];
        std::memcpy(&out[pos * itemsize], &raw[src * itemsize], itemsize);
        for (size_t d = out_shape->size(); d-- > 0;) {
            if (++idx[d] < (*out_shape)[d]) break;
            idx[d] = 0;
        }
    }
    return out;
}

// Fixed point -> float32 using the SNPE encoding real = (q + offset) * scale.
// Confirmed against models/sample.dlc and models/inception_v3_quantized.dlc,
// where q = 0 and q = 255 reproduce the stored min and max exactly.  Bias
// tensors are qint32, not qint8, so the element width comes from the type name:
// a per axis encoding leaves its bitwidth field at 8 even for a qint32 bias.
inline Bytes dequantize(const Bytes& raw, const std::string& dtype,
                        const Quant& quant, const std::vector<int32_t>& shape) {
    if (!quant.valid) throw std::runtime_error("quantized tensor without an encoding");
    const bool sign = dtype.rfind("qint", 0) == 0 || dtype.rfind("int", 0) == 0;
    const size_t size = dtype_size(dtype) ? dtype_size(dtype) : 1;
    const size_t n = raw.size() / size;

    std::vector<float> vals(n);
    size_t inner = 1, chans = 1;
    if (quant.per_axis()) {
        const size_t axis = static_cast<size_t>(quant.axis);
        for (size_t i = axis + 1; i < shape.size(); ++i)
            inner *= static_cast<size_t>(shape[i]);
        chans = axis < shape.size() ? static_cast<size_t>(shape[axis]) : 1;
    }
    for (size_t i = 0; i < n; ++i) {
        // note: a ?: between int32_t and uint32_t has common type uint32_t,
        // which silently drops the sign, so the branches assign separately
        int64_t q = 0;
        if (size == 1) {
            if (sign) q = static_cast<int8_t>(raw[i]);
            else q = raw[i];
        } else if (size == 2) {
            uint16_t v;
            std::memcpy(&v, &raw[i * 2], 2);
            if (sign) q = static_cast<int16_t>(v);
            else q = v;
        } else {
            uint32_t v;
            std::memcpy(&v, &raw[i * 4], 4);
            if (sign) q = static_cast<int32_t>(v);
            else q = v;
        }
        float scale = quant.scale;
        int32_t offset = quant.offset;
        if (quant.per_axis() && inner && chans) {
            const size_t c = (i / inner) % chans;
            if (c < quant.scales.size()) scale = quant.scales[c];
            if (c < quant.offsets.size()) offset = quant.offsets[c];
        }
        vals[i] = static_cast<float>((q + offset) * static_cast<double>(scale));
    }
    Bytes out(vals.size() * 4);
    if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

// -- op tables --------------------------------------------------------------
inline const std::map<std::string, std::string>& neuron_table() {
    static const std::map<std::string, std::string> t = {
        {"Relu", "Relu"}, {"ReLU", "Relu"}, {"Sigmoid", "Sigmoid"},
        {"Logistic", "Sigmoid"}, {"Tanh", "Tanh"}, {"Elu", "Elu"},
        {"Gelu", "Gelu"}, {"Softplus", "Softplus"}, {"HardSwish", "HardSwish"},
        {"Hswish", "HardSwish"},
    };
    return t;
}

inline const std::map<std::string, std::string>& binary_table() {
    static const std::map<std::string, std::string> t = {
        {"ElementWiseAdd", "Add"}, {"ElementWiseSubtract", "Sub"},
        {"ElementWiseMultiply", "Mul"}, {"ElementWiseDivide", "Div"},
        {"ElementWiseMaximum", "Max"}, {"ElementWiseMinimum", "Min"},
        {"ElementWisePower", "Pow"}, {"ElementWiseEqual", "Equal"},
        {"ElementWiseGreater", "Greater"}, {"ElementWiseLess", "Less"},
        {"ElementWiseAnd", "And"}, {"ElementWiseOr", "Or"},
        {"ElementWiseSelect", "Where"}, {"ElementWiseFloorDiv", "Div"},
    };
    return t;
}

inline const std::map<std::string, std::string>& unary_table() {
    static const std::map<std::string, std::string> t = {
        {"ElementWiseAbs", "Abs"}, {"ElementWiseCeil", "Ceil"},
        {"ElementWiseExp", "Exp"}, {"ElementWiseFloor", "Floor"},
        {"ElementWiseLog", "Log"}, {"ElementWiseNeg", "Neg"},
        {"ElementWiseNot", "Not"}, {"ElementWiseRound", "Round"},
        {"ElementWiseSin", "Sin"}, {"ElementWiseCos", "Cos"},
        {"ElementWiseSqrt", "Sqrt"}, {"ElementWiseSquareRoot", "Sqrt"},
        {"ElementWiseSign", "Sign"},
    };
    return t;
}

inline std::string reduce_name(const std::string& kind) {
    static const std::map<std::string, std::string> t = {
        {"Max", "ReduceMax"}, {"Min", "ReduceMin"}, {"Sum", "ReduceSum"},
        {"Mean", "ReduceMean"}, {"Prod", "ReduceProd"},
        {"ReduceMax", "ReduceMax"}, {"ReduceMin", "ReduceMin"},
        {"ReduceSum", "ReduceSum"}, {"ReduceMean", "ReduceMean"},
        {"ReduceProd", "ReduceProd"},
    };
    auto it = t.find(kind);
    return it == t.end() ? std::string() : it->second;
}

// -- builder ----------------------------------------------------------------
class Builder {
public:
    Builder(const Graph& g, const Options& opt) : g_(g), opt_(opt) {}

    std::string fresh(const std::string& stem) {
        return stem + "__" + std::to_string(++counter_);
    }

    void add(const std::string& op, const std::vector<std::string>& inputs,
             const std::vector<std::string>& outputs,
             const std::string& name = std::string(),
             const std::vector<onnxpb::Attribute>& attrs = {}) {
        OnnxNode n;
        n.op = op;
        n.inputs = inputs;
        n.outputs = outputs;
        n.name = name.empty() ? fresh(op) : name;
        n.attrs = attrs;
        nodes.push_back(std::move(n));
    }

    std::string const_i64(const std::vector<int64_t>& v,
                          const std::string& stem) {
        const std::string name = fresh(stem);
        Bytes raw(v.size() * 8);
        if (!v.empty()) std::memcpy(raw.data(), v.data(), raw.size());
        put_init(name, {static_cast<int64_t>(v.size())}, onnxpb::INT64, raw);
        return name;
    }

    std::string const_i64(const std::vector<int32_t>& v,
                          const std::string& stem) {
        return const_i64(std::vector<int64_t>(v.begin(), v.end()), stem);
    }

    std::string const_f32(const std::vector<float>& v,
                          const std::string& stem) {
        const std::string name = fresh(stem);
        Bytes raw(v.size() * 4);
        if (!v.empty()) std::memcpy(raw.data(), v.data(), raw.size());
        put_init(name, {static_cast<int64_t>(v.size())}, onnxpb::FLOAT, raw);
        return name;
    }

    // Static tensor bytes, dequantized to float32 when asked.
    void tensor_data(const Tensor& t, Bytes* raw, std::string* dtype) const {
        if (t.data.empty())
            throw std::runtime_error("static tensor '" + t.name + "' has no data");
        *raw = t.data;
        *dtype = t.dtype;
        const bool fixed = t.dtype.rfind("qint", 0) == 0 ||
                           t.dtype.rfind("quint", 0) == 0 ||
                           (t.quant.valid &&
                            (t.dtype == "uint8" || t.dtype == "int8"));
        if (opt_.dequantize && fixed) {
            *raw = dequantize(t.data, t.dtype, t.quant, t.shape);
            *dtype = "float32";
        }
    }

    std::string initializer(const Tensor& t) {
        if (has_init(t.name)) return t.name;
        Bytes raw;
        std::string dtype;
        tensor_data(t, &raw, &dtype);
        put_init(t.name, std::vector<int64_t>(t.shape.begin(), t.shape.end()),
                 onnxpb::dtype_from_dlc(dtype), raw);
        return t.name;
    }

    std::string initializer(const std::string& name,
                            const std::vector<int32_t>& shape,
                            const std::string& dtype, const Bytes& raw) {
        if (has_init(name)) return name;
        put_init(name, std::vector<int64_t>(shape.begin(), shape.end()),
                 onnxpb::dtype_from_dlc(dtype), raw);
        return name;
    }

    std::string to_nchw(const std::string& name, const std::string& stem) {
        const std::string out = fresh(stem + "_nchw");
        add("Transpose", {name}, {out}, std::string(),
            {onnxpb::attr_ints("perm", NHWC_TO_NCHW)});
        return out;
    }

    std::vector<int32_t> shape_of(const std::string& name) const {
        const Tensor* t = g_.find(name);
        return t ? t->shape : std::vector<int32_t>();
    }

    const Graph& graph() const { return g_; }
    const Options& options() const { return opt_; }

    bool has_init(const std::string& name) const {
        return init_index_.count(name) != 0;
    }

    struct Init {
        std::string name;
        std::vector<int64_t> dims;
        int code;
        Bytes raw;
    };

    std::vector<OnnxNode> nodes;
    std::vector<Init> inits;

private:
    void put_init(const std::string& name, const std::vector<int64_t>& dims,
                  int code, const Bytes& raw) {
        if (has_init(name)) return;
        init_index_[name] = inits.size();
        inits.push_back(Init{name, dims, code, raw});
    }

    const Graph& g_;
    Options opt_;
    std::map<std::string, size_t> init_index_;
    size_t counter_ = 0;
};

// DLC pad_amount is [before, after] per spatial axis; ONNX wants all the
// befores then all the afters.
inline std::vector<int64_t> onnx_pads(const Node& n, size_t rank = 2) {
    const std::vector<int32_t> p = n.attr_ints("pad_amount");
    std::vector<int64_t> out(2 * rank, 0);
    if (p.size() < 2 * rank) return out;
    for (size_t i = 0; i < rank; ++i) {
        out[i] = p[2 * i];
        out[i + rank] = p[2 * i + 1];
    }
    return out;
}

inline void emit_conv(Builder& b, const Node& n, bool transposed) {
    if (n.inputs.size() < 2)
        throw std::runtime_error(n.type + " '" + n.name + "' has no weights");
    const Tensor* w = b.graph().find(n.inputs[1]);
    if (!w) throw std::runtime_error("missing weight tensor " + n.inputs[1]);

    Bytes raw;
    std::string dtype;
    b.tensor_data(*w, &raw, &dtype);
    const size_t itemsize = dtype_size(dtype) ? dtype_size(dtype) : 1;
    std::vector<int32_t> wshape;
    // HWIO -> OIHW; depthwise HWIM maps the same way and becomes group = C
    const Bytes woihw = transpose_bytes(raw, w->shape, {3, 2, 0, 1}, itemsize,
                                        &wshape);
    const std::string wname =
        b.initializer(w->name + "_oihw", wshape, dtype, woihw);

    std::vector<std::string> inputs = {std::string(), wname};
    if (n.inputs.size() > 2 && !n.inputs[2].empty()) {
        const Tensor* bias = b.graph().find(n.inputs[2]);
        if (bias) inputs.push_back(b.initializer(*bias));
    }

    int64_t group = n.attr_int("group", 1);
    if (group <= 0) group = 1;
    if (n.type == "DepthWiseConv2d") group = wshape[0] / (wshape[1] ? wshape[1] : 1);

    std::vector<onnxpb::Attribute> attrs = {
        onnxpb::attr_ints("strides", n.attr_ints("stride", {1, 1})),
        onnxpb::attr_ints("dilations", n.attr_ints("dilation", {1, 1})),
        onnxpb::attr_ints("pads", onnx_pads(n)),
        onnxpb::attr_int("group", group),
        onnxpb::attr_ints("kernel_shape",
                          std::vector<int32_t>(wshape.begin() + 2, wshape.end())),
    };
    if (transposed) {
        const std::vector<int32_t> out_shape = b.shape_of(n.outputs[0]);
        if (out_shape.size() == 4)
            attrs.push_back(onnxpb::attr_ints("output_shape",
                                              permute(NHWC_TO_NCHW, out_shape)));
    }

    inputs[0] = b.to_nchw(n.inputs[0], n.name);
    const std::string mid = b.fresh(n.name + "_out");
    b.add(transposed ? "ConvTranspose" : "Conv", inputs, {mid}, n.name, attrs);
    b.add("Transpose", {mid}, {n.outputs[0]}, b.fresh(n.name + "_post"),
          {onnxpb::attr_ints("perm", NCHW_TO_NHWC)});
}

inline void emit_pool(Builder& b, const Node& n) {
    // the kind is an attribute in most writers and the op name itself in some
    std::string kind = n.attr_str("pool_type");
    if (kind.empty()) kind = n.type;
    std::string op;
    if (kind.find("Max") != std::string::npos) op = "MaxPool";
    else if (kind.find("Avg") != std::string::npos) op = "AveragePool";
    else throw std::runtime_error("unsupported pool type '" + kind + "'");

    std::vector<onnxpb::Attribute> attrs = {
        onnxpb::attr_ints("kernel_shape", n.attr_ints("filter_size", {1, 1})),
        onnxpb::attr_ints("strides", n.attr_ints("stride", {1, 1})),
        onnxpb::attr_ints("pads", onnx_pads(n)),
    };
    if (op == "AveragePool")
        attrs.push_back(onnxpb::attr_int(
            "count_include_pad", n.attr_bool("count_pad_for_edges", false) ? 1 : 0));

    const std::string x = b.to_nchw(n.inputs[0], n.name);
    const std::string mid = b.fresh(n.name + "_out");
    b.add(op, {x}, {mid}, n.name, attrs);
    b.add("Transpose", {mid}, {n.outputs[0]}, b.fresh(n.name + "_post"),
          {onnxpb::attr_ints("perm", NCHW_TO_NHWC)});
}

inline void emit_resize(Builder& b, const Node& n, const std::string& mode) {
    const std::vector<int32_t> out_shape = b.shape_of(n.outputs[0]);
    if (out_shape.size() != 4)
        throw std::runtime_error(n.type + " '" + n.name +
                                 "' has no 4D output shape");
    const std::string sizes =
        b.const_i64(permute(NHWC_TO_NCHW, out_shape), n.name + "_sizes");
    const bool align = n.attr_bool("align_corners", false);
    const bool half = n.attr_bool("half_pixel_centers", false);
    const std::string ctm = align ? "align_corners"
                                  : (half ? "half_pixel" : "asymmetric");
    std::vector<onnxpb::Attribute> attrs = {
        onnxpb::attr_string("mode", mode),
        onnxpb::attr_string("coordinate_transformation_mode", ctm),
    };
    if (mode == "nearest")
        attrs.push_back(onnxpb::attr_string("nearest_mode", "floor"));

    const std::string x = b.to_nchw(n.inputs[0], n.name);
    const std::string mid = b.fresh(n.name + "_out");
    b.add("Resize", {x, "", "", sizes}, {mid}, n.name, attrs);
    b.add("Transpose", {mid}, {n.outputs[0]}, b.fresh(n.name + "_post"),
          {onnxpb::attr_ints("perm", NCHW_TO_NHWC)});
}

inline void emit_split(Builder& b, const Node& n) {
    const int axis = static_cast<int>(n.attr_int("axis", 0));
    const std::vector<int32_t> cuts = n.attr_ints("split_index");
    const std::vector<int32_t> src = b.shape_of(n.inputs[0]);
    std::vector<std::string> inputs = {n.inputs[0]};
    if (!src.empty() && axis < static_cast<int>(src.size()) && !cuts.empty()) {
        // split_index holds cut positions, ONNX wants section lengths
        std::vector<int32_t> bounds;
        bounds.push_back(0);
        for (int32_t c : cuts) bounds.push_back(c);
        bounds.push_back(src[axis]);
        std::vector<int64_t> sizes;
        for (size_t i = 0; i + 1 < bounds.size(); ++i)
            sizes.push_back(bounds[i + 1] - bounds[i]);
        if (sizes.size() == n.outputs.size())
            inputs.push_back(b.const_i64(sizes, n.name + "_split"));
    }
    b.add("Split", inputs, n.outputs, n.name, {onnxpb::attr_int("axis", axis)});
}

inline void emit_strided_slice(Builder& b, const Node& n) {
    const std::vector<int32_t> ranges = n.attr_ints("ranges");
    const size_t rank = ranges.size() / 3;
    std::vector<int64_t> starts, ends, steps, axes;
    for (size_t i = 0; i < rank; ++i) {
        starts.push_back(ranges[3 * i]);
        ends.push_back(ranges[3 * i + 1]);
        steps.push_back(ranges[3 * i + 2]);
        axes.push_back(static_cast<int64_t>(i));
    }
    b.add("Slice",
          {n.inputs[0], b.const_i64(starts, n.name + "_starts"),
           b.const_i64(ends, n.name + "_ends"),
           b.const_i64(axes, n.name + "_axes"),
           b.const_i64(steps, n.name + "_steps")},
          n.outputs, n.name);
}

inline void emit_reduce(Builder& b, const Node& n, const std::string& op) {
    const std::vector<int32_t> axes = n.attr_ints("axes");
    std::vector<onnxpb::Attribute> attrs = {
        onnxpb::attr_int("keepdims", n.attr_bool("keep_dims", true) ? 1 : 0)};
    if (op == "ReduceSum" && b.options().opset >= 13) {
        // ReduceSum moved axes from attribute to input in opset 13
        b.add(op, {n.inputs[0], b.const_i64(axes, n.name + "_axes")}, n.outputs,
              n.name, attrs);
        return;
    }
    attrs.push_back(onnxpb::attr_ints("axes", axes));
    b.add(op, {n.inputs[0]}, n.outputs, n.name, attrs);
}

inline void emit_neuron(Builder& b, const Node& n) {
    const std::string kind = n.attr_str("neuron_type");
    if (kind == "ReluMinMax" || kind == "RELU_MIN_MAX" || kind == "Relu6") {
        const float lo = kind == "Relu6"
                             ? 0.0f
                             : static_cast<float>(n.attr_float("min_value", 0.0));
        const float hi = kind == "Relu6"
                             ? 6.0f
                             : static_cast<float>(n.attr_float("max_value", 6.0));
        b.add("Clip",
              {n.inputs[0], b.const_f32({lo}, n.name + "_min"),
               b.const_f32({hi}, n.name + "_max")},
              n.outputs, n.name);
        return;
    }
    auto it = neuron_table().find(kind);
    if (it == neuron_table().end())
        throw std::runtime_error("unsupported neuron type '" + kind + "'");
    std::vector<onnxpb::Attribute> attrs;
    if (it->second == "Elu")
        attrs.push_back(onnxpb::attr_float(
            "alpha", static_cast<float>(n.attr_float("alpha", 1.0))));
    b.add(it->second, {n.inputs[0]}, n.outputs, n.name, attrs);
}

inline void emit_fully_connected(Builder& b, const Node& n) {
    std::string x = n.inputs[0];
    // SNPE flattens anything past rank 2; ONNX Gemm insists on rank 2
    const std::vector<int32_t> src = b.shape_of(n.inputs[0]);
    if (src.size() != 2 && !src.empty()) {
        const std::string flat = b.fresh(n.name + "_flat");
        b.add("Reshape",
              {x, b.const_i64(std::vector<int64_t>{src[0], -1},
                              n.name + "_flatshape")},
              {flat}, b.fresh(n.name + "_reshape"));
        x = flat;
    }
    const Tensor* w = b.graph().find(n.inputs[1]);
    std::vector<std::string> inputs = {x, b.initializer(*w)};
    if (n.inputs.size() > 2) {
        const Tensor* bias = b.graph().find(n.inputs[2]);
        if (bias) inputs.push_back(b.initializer(*bias));
    }
    b.add("Gemm", inputs, n.outputs, n.name, {onnxpb::attr_int("transB", 1)});
}

inline void convert_node(Builder& b, const Node& n) {
    const std::string& t = n.type;
    if (t == "Conv2d" || t == "Convolutional" || t == "DepthWiseConv2d")
        return emit_conv(b, n, false);
    if (t == "TransposeConv2d" || t == "Deconvolution")
        return emit_conv(b, n, true);
    if (t == "Pool" || t == "Pooling" || t == "PoolMax2d" || t == "PoolAvg2d")
        return emit_pool(b, n);
    if (t == "Neuron") return emit_neuron(b, n);
    if (t == "Relu" || t == "ReLU")
        return b.add("Relu", {n.inputs[0]}, n.outputs, n.name);
    if (t == "Sigmoid")
        return b.add("Sigmoid", {n.inputs[0]}, n.outputs, n.name);
    if (t == "Prelu") {
        const Tensor* slope = b.graph().find(n.inputs[1]);
        return b.add("PRelu", {n.inputs[0], b.initializer(*slope)}, n.outputs,
                     n.name);
    }
    if (t == "Eltwise_Binary") {
        const std::string kind = n.attr_str("eltwise_type");
        auto it = binary_table().find(kind);
        if (it == binary_table().end())
            throw std::runtime_error("unsupported eltwise type '" + kind + "'");
        return b.add(it->second, n.inputs, n.outputs, n.name);
    }
    if (t == "Eltwise_Unary") {
        const std::string kind = n.attr_str("eltwise_type");
        auto it = unary_table().find(kind);
        if (it == unary_table().end())
            throw std::runtime_error("unsupported unary eltwise type '" + kind + "'");
        return b.add(it->second, {n.inputs[0]}, n.outputs, n.name);
    }
    if (t == "Concat")
        return b.add("Concat", n.inputs, n.outputs, n.name,
                     {onnxpb::attr_int("axis", n.attr_int("axis", 0))});
    if (t == "Split") return emit_split(b, n);
    if (t == "Reshape") {
        const std::vector<int32_t> shape = n.attr_ints("shape");
        if (shape.empty())
            throw std::runtime_error("Reshape '" + n.name + "' has no shape");
        return b.add("Reshape",
                     {n.inputs[0], b.const_i64(shape, n.name + "_shape")},
                     n.outputs, n.name);
    }
    if (t == "Transpose" || t == "Permute")
        return b.add("Transpose", {n.inputs[0]}, n.outputs, n.name,
                     {onnxpb::attr_ints("perm", n.attr_ints("perm"))});
    if (t == "SoftMax" || t == "Softmax")
        return b.add("Softmax", {n.inputs[0]}, n.outputs, n.name,
                     {onnxpb::attr_int("axis", n.attr_int("axis", -1))});
    if (t == "StridedSlice") return emit_strided_slice(b, n);
    if (t == "ResizeNearestNeighbor") return emit_resize(b, n, "nearest");
    if (t == "ResizeBilinear" || t == "Resize") return emit_resize(b, n, "linear");
    if (t == "FullyConnected") return emit_fully_connected(b, n);
    if (t == "Batchnorm" || t == "BatchNorm") {
        // SNPE stores the folded scale and shift, so this is a plain affine op
        const Tensor* w = b.graph().find(n.inputs[1]);
        const Tensor* bias = b.graph().find(n.inputs[2]);
        const std::string mid = b.fresh(n.name + "_scaled");
        b.add("Mul", {n.inputs[0], b.initializer(*w)}, {mid}, n.name + "_mul");
        return b.add("Add", {mid, b.initializer(*bias)}, n.outputs, n.name);
    }
    if (t == "MatMul") return b.add("MatMul", n.inputs, n.outputs, n.name);
    if (t == "Gather")
        return b.add("Gather", n.inputs, n.outputs, n.name,
                     {onnxpb::attr_int("axis", n.attr_int("axis", 0))});
    if (t == "Tile") return b.add("Tile", n.inputs, n.outputs, n.name);
    if (t == "Pad") {
        const std::vector<int32_t> pads = n.attr_ints("pad_amount");
        const size_t rank = pads.size() / 2;
        std::vector<int64_t> flat(2 * rank, 0);
        for (size_t i = 0; i < rank; ++i) {
            flat[i] = pads[2 * i];
            flat[i + rank] = pads[2 * i + 1];
        }
        return b.add("Pad", {n.inputs[0], b.const_i64(flat, n.name + "_pads")},
                     n.outputs, n.name,
                     {onnxpb::attr_string("mode", "constant")});
    }
    if (t == "Reduce") {
        const std::string op = reduce_name(n.attr_str("reduce_type"));
        if (op.empty())
            throw std::runtime_error("unsupported reduce type '" +
                                     n.attr_str("reduce_type") + "'");
        return emit_reduce(b, n, op);
    }
    {
        // SNPE 2.5 names elementwise and reduce ops directly instead of
        // tagging a generic node
        auto bin = binary_table().find(t);
        if (bin != binary_table().end())
            return b.add(bin->second, n.inputs, n.outputs, n.name);
        auto un = unary_table().find(t);
        if (un != unary_table().end())
            return b.add(un->second, {n.inputs[0]}, n.outputs, n.name);
        const std::string red = reduce_name(t);
        if (!red.empty()) return emit_reduce(b, n, red);
    }
    if (t == "Input") return;

    std::string attrs;
    for (const Attr& a : n.attrs) attrs += (attrs.empty() ? "" : ", ") + a.name;
    throw std::runtime_error("unsupported DLC op '" + t + "' (node '" + n.name +
                             "', attributes: " + attrs + ")");
}

inline const std::vector<int64_t>* perm_of(const OnnxNode& n) {
    for (const onnxpb::Attribute& a : n.attrs)
        if (a.name == "perm") return &a.ints;
    return nullptr;
}

// Remove Transpose pairs that compose to the identity.  Wrapping every spatial
// op leaves NCHW->NHWC immediately followed by NHWC->NCHW all through the
// graph; cancelling them is what turns the output into a normal looking model.
inline std::map<std::string, std::string> fold_transposes(
    std::vector<OnnxNode>& nodes) {
    std::map<std::string, std::vector<size_t>> consumers;
    std::map<std::string, size_t> producer;
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (const std::string& in : nodes[i].inputs) consumers[in].push_back(i);
        for (const std::string& out : nodes[i].outputs) producer[out] = i;
    }

    std::set<size_t> dead;
    std::map<std::string, std::string> rewrite;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].op != "Transpose" || dead.count(i)) continue;
        const std::string& src = nodes[i].inputs[0];
        auto p = producer.find(src);
        if (p == producer.end()) continue;
        const size_t j = p->second;
        if (nodes[j].op != "Transpose" || dead.count(j)) continue;
        if (consumers[src].size() != 1) continue;
        const std::vector<int64_t>* p1 = perm_of(nodes[j]);
        const std::vector<int64_t>* p2 = perm_of(nodes[i]);
        if (!p1 || !p2 || p1->size() != p2->size()) continue;
        bool identity = true;
        for (size_t k = 0; k < p2->size(); ++k)
            if ((*p1)[(*p2)[k]] != static_cast<int64_t>(k)) identity = false;
        if (!identity) continue;
        rewrite[nodes[i].outputs[0]] = nodes[j].inputs[0];
        dead.insert(i);
        dead.insert(j);
    }

    // chains matter: three pooling ops in a row fold pairwise, so a rewrite
    // target can itself have been rewritten away
    for (auto& kv : rewrite) {
        std::string name = kv.second;
        std::set<std::string> seen;
        while (rewrite.count(name) && !seen.count(name)) {
            seen.insert(name);
            name = rewrite[name];
        }
        kv.second = name;
    }

    std::vector<OnnxNode> kept;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (dead.count(i)) continue;
        for (std::string& in : nodes[i].inputs) {
            auto it = rewrite.find(in);
            if (it != rewrite.end()) in = it->second;
        }
        kept.push_back(std::move(nodes[i]));
    }
    nodes.swap(kept);
    return rewrite;
}

}  // namespace onnxconv

inline Bytes dlc_to_onnx(const Model& model, size_t graph_index,
                         const onnxconv::Options& opt,
                         onnxconv::Report* report = nullptr) {
    using namespace onnxconv;
    if (graph_index >= model.graphs.size())
        throw std::runtime_error("graph index out of range");
    const Graph& g = model.graphs[graph_index];
    Builder b(g, opt);

    for (const Node& n : g.nodes) convert_node(b, n);

    // any remaining static tensor a node references becomes an initializer
    std::set<std::string> referenced;
    for (const OnnxNode& n : b.nodes)
        for (const std::string& in : n.inputs) referenced.insert(in);
    for (const std::string& name : referenced) {
        const Tensor* t = g.find(name);
        if (t && t->is_static() && !t->data.empty()) b.initializer(*t);
    }

    std::map<std::string, std::string> rewrite;
    if (opt.fold) rewrite = fold_transposes(b.nodes);

    // `location` is not a reliable input marker across SNPE versions, so the
    // boundary is found structurally (see Graph::inputs)
    std::vector<const Tensor*> graph_inputs;
    for (const Tensor* t : g.inputs())
        if (!b.has_init(t->name)) graph_inputs.push_back(t);
    const std::vector<const Tensor*> graph_outputs = g.outputs();

    std::set<std::string> live;
    for (const OnnxNode& n : b.nodes)
        for (const std::string& out : n.outputs) live.insert(out);
    for (const Tensor* t : graph_outputs) {
        if (live.count(t->name)) continue;
        auto it = rewrite.find(t->name);
        if (it != rewrite.end())
            b.add("Identity", {it->second}, {t->name}, b.fresh("identity"));
    }

    std::vector<Bytes> input_protos, output_protos, node_protos, init_protos;
    for (const Tensor* t : graph_inputs) {
        std::string name = t->name;
        std::vector<int32_t> shape = t->shape;
        if (opt.nchw_io && shape.size() == 4) {
            const std::string outer = name;
            name = name + "_nchw_input";
            shape = permute(NHWC_TO_NCHW, shape);
            OnnxNode tr;
            tr.op = "Transpose";
            tr.name = b.fresh("input_to_nhwc");
            tr.inputs = {name};
            tr.outputs = {outer};
            tr.attrs = {onnxpb::attr_ints("perm", NCHW_TO_NHWC)};
            b.nodes.insert(b.nodes.begin(), tr);
        }
        const bool fixed = t->dtype.rfind("qint", 0) == 0 ||
                           t->dtype.rfind("quint", 0) == 0;
        const int code = onnxpb::dtype_from_dlc(
            opt.dequantize && fixed ? "float32" : t->dtype);
        input_protos.push_back(onnxpb::value_info(name, code, shape));
    }
    for (const Tensor* t : graph_outputs) {
        const bool fixed = t->dtype.rfind("qint", 0) == 0 ||
                           t->dtype.rfind("quint", 0) == 0;
        const int code = onnxpb::dtype_from_dlc(
            opt.dequantize && fixed ? "float32" : t->dtype);
        output_protos.push_back(onnxpb::value_info(t->name, code, t->shape));
    }
    for (const OnnxNode& n : b.nodes)
        node_protos.push_back(
            onnxpb::node_proto(n.op, n.inputs, n.outputs, n.name, n.attrs));
    for (const Builder::Init& i : b.inits)
        init_protos.push_back(
            onnxpb::tensor_proto(i.name, i.dims, i.code, i.raw));

    const Bytes gp = onnxpb::graph_proto(node_protos,
                                         g.name.empty() ? "dlc" : g.name,
                                         init_protos, input_protos,
                                         output_protos);
    const Bytes mp = onnxpb::model_proto(gp, opt.opset <= 13 ? 7 : 8, opt.opset,
                                         "dlc2onnx", "0.1",
                                         "converted from a DLC container by "
                                         "dlc2onnx");
    if (report) {
        report->nodes_in = g.nodes.size();
        report->nodes_out = b.nodes.size();
        report->initializers = b.inits.size();
        for (const Tensor* t : graph_inputs) report->inputs.push_back(t->name);
        for (const Tensor* t : graph_outputs) report->outputs.push_back(t->name);
    }
    return mp;
}

}  // namespace dlcflat
