"""Write a DLC v4 container from the graph IR.

The inverse of model.py.  Produces the same three zip members SNPE's own
converter does:

    dlc.metadata   text  key=value lines
    model          D5 0A 04 00 ... + FlatBuffers 'NETD'
    model.params   D5 0A 04 00 ... + FlatBuffers 'NETP'

The NETP form is used rather than NR64: the 64 bit blob list only earns its
keep past 2 GB of weights, and NETP keeps the weight tensors addressed by name
instead of by position, which is far easier to get right.
"""

import io
import struct
import zipfile

from . import schema
from .fbwrite import Builder, dlc_header
from .model import Tensor

V4 = schema.V4


def _write_tensor_info(b, quant):
    """TensorInfo{i1, b1, a: TensorInfo1, b: TensorInfo2}."""
    if quant is None:
        return 0
    enc = 0
    if quant.scale is not None or quant.offset is not None:
        b.start_table()
        b.add_i32(V4.ENC_BITWIDTH, int(getattr(quant, 'bitwidth', 8) or 8))
        b.add_f32(V4.ENC_MIN, float(quant.min or 0.0))
        b.add_f32(V4.ENC_MAX, float(quant.max or 0.0))
        b.add_f32(V4.ENC_SCALE, float(quant.scale or 0.0))
        b.add_i32(V4.ENC_OFFSET, int(quant.offset or 0))
        enc = b.end_table()
    axis_enc = 0
    if quant.scales:
        entries = []
        for i, s in enumerate(quant.scales):
            b.start_table()
            b.add_i32(V4.ENC_BITWIDTH, int(getattr(quant, 'bitwidth', 8) or 8))
            b.add_f32(V4.ENC_SCALE, float(s))
            b.add_i32(V4.ENC_OFFSET,
                      int(quant.offsets[i]) if quant.offsets else 0)
            entries.append(b.end_table())
        vec = b.offset_vector(entries)
        b.start_table()
        b.add_i32(V4.AXIS_ENC_I1, int(quant.axis or 0))
        b.add_offset(V4.AXIS_ENC_LIST, vec)
        axis_enc = b.end_table()
    b.start_table()
    b.add_offset(V4.INFO_A, enc)
    b.add_offset(V4.INFO_B, axis_enc)
    return b.end_table()


def _write_tensor(b, t):
    name = b.string(t.name)
    shape = b.i32_vector(t.shape) if t.shape else 0
    info = _write_tensor_info(b, t.quant)
    b.start_table()
    b.add_offset(V4.TENSOR_NAME, name)
    b.add_i32(V4.TENSOR_LOCATION, int(t.location))
    b.add_offset(V4.TENSOR_SHAPE, shape)
    b.add_offset(V4.TENSOR_INFO, info)
    b.add_i32(V4.TENSOR_DTYPE, schema.dtype_code(t.dtype))
    b.add_i32(V4.TENSOR_OUTPUT_DTYPE, schema.dtype_code(t.output_dtype))
    return b.end_table()


def _write_attr(b, attr):
    name = b.string(attr.name)
    if isinstance(attr.value, Tensor):
        tensor = _write_tensor(b, attr.value)
        b.start_table()
        b.add_offset(V4.ATTR_NAME, name)
        b.add_i32(V4.ATTR_KIND, 1)
        b.add_offset(V4.ATTR_TENSOR, tensor)
        return b.end_table()

    v = attr.value
    kind = attr.kind
    string_off = 0
    if kind == 'string' or isinstance(v, str):
        string_off = b.string(v or '')
    b.start_table()
    if kind == 'string' or isinstance(v, str):
        b.add_i32(V4.VALUE_KIND, 0x0608)
        b.add_offset(V4.VALUE_STRING, string_off)
    elif kind == 'float32' or isinstance(v, float):
        b.add_i32(V4.VALUE_KIND, 0x0232)
        b.add_f32(V4.VALUE_FLOAT32, float(v))
    elif kind == 'boolean' or isinstance(v, bool):
        b.add_i32(V4.VALUE_KIND, 0x0508)
        b.add_i32(V4.VALUE_INT32, 1 if v else 0)
    else:
        b.add_i32(V4.VALUE_KIND, 0x0132)
        b.add_i32(V4.VALUE_INT32, int(v or 0))
    value = b.end_table()

    b.start_table()
    b.add_offset(V4.ATTR_NAME, name)
    b.add_i32(V4.ATTR_KIND, 0)
    b.add_offset(V4.ATTR_VALUE, value)
    return b.end_table()


def _write_node(b, n):
    name = b.string(n.name)
    type_ = b.string(n.type)
    inputs = b.string_vector(n.inputs) if n.inputs else 0
    outputs = b.string_vector(n.outputs) if n.outputs else 0
    attrs = 0
    if n.attrs:
        # keep a stable order so two writes of the same graph are identical
        attrs = b.offset_vector([_write_attr(b, n.attrs[k])
                                 for k in sorted(n.attrs)])
    b.start_table()
    b.add_offset(V4.NODE_NAME, name)
    b.add_offset(V4.NODE_TYPE, type_)
    b.add_offset(V4.NODE_INPUTS, inputs)
    b.add_offset(V4.NODE_OUTPUTS, outputs)
    b.add_offset(V4.NODE_ATTRIBUTES, attrs)
    return b.end_table()


def build_model(model):
    b = Builder()
    graphs = []
    for g in model.graphs:
        name = b.string(g.name or 'graph')
        tensors = b.offset_vector([_write_tensor(b, g.tensors[k])
                                   for k in sorted(g.tensors)])
        nodes = b.offset_vector([_write_node(b, n) for n in g.nodes])
        b.start_table()
        b.add_offset(V4.GRAPH_NAME, name)
        b.add_offset(V4.GRAPH_NODES, nodes)
        b.add_offset(V4.GRAPH_TENSORS, tensors)
        graphs.append(b.end_table())
    vec = b.offset_vector(graphs)
    b.start_table()
    b.add_offset(V4.MODEL_GRAPHS, vec)
    root = b.end_table()
    return b.finish(root, 'NETD', dlc_header(4))


def _write_tensor_data(b, name, raw):
    n = b.string(name)
    data = b.bytes_vector(raw)
    b.start_table()
    b.add_offset(V4.TDATA_NAME, n)
    b.add_offset(V4.TDATA_BYTES, data)
    return b.end_table()


def build_params(model):
    b = Builder()
    graphs = []
    for g in model.graphs:
        name = b.string(g.name or 'graph')
        entries = []
        for key in sorted(g.tensors):
            t = g.tensors[key]
            if t.is_static and t.data:
                entries.append(_write_tensor_data(b, t.name, t.data))
        tensors = b.offset_vector(entries)
        node_entries = []
        for n in g.nodes:
            per_node = []
            for k in sorted(n.attrs):
                a = n.attrs[k]
                if isinstance(a.value, Tensor) and a.value.data:
                    per_node.append(
                        _write_tensor_data(b, a.value.name, a.value.data))
            vec = b.offset_vector(per_node)
            b.start_table()
            b.add_offset(V4.NPARAMS_TENSORS, vec)
            node_entries.append(b.end_table())
        nodes = b.offset_vector(node_entries)
        b.start_table()
        b.add_offset(V4.GPARAMS_NAME, name)
        b.add_offset(V4.GPARAMS_TENSORS, tensors)
        b.add_offset(V4.GPARAMS_NODES, nodes)
        graphs.append(b.end_table())
    vec = b.offset_vector(graphs)
    b.start_table()
    b.add_offset(V4.PARAMS_GRAPHS, vec)
    root = b.end_table()
    return b.finish(root, 'NETP', dlc_header(4))


def build_metadata(model):
    keys = ['converter-command', 'converter-version', 'model-copyright',
            'model-version', 'quantizer-command']
    lines = []
    for k in keys:
        v = model.metadata.get(k)
        if v is None:
            v = 'onnx2dlc' if k == 'converter-command' else 'N/A'
        lines.append('%s=%s' % (k, v))
    for k in sorted(model.metadata):
        if k not in keys:
            lines.append('%s=%s' % (k, model.metadata[k]))
    return ('\n'.join(lines) + '\n').encode('utf-8')


def save(model, path):
    """Write `model` (a dlc.model.Model) as a .dlc container."""
    blob = dumps(model)
    with open(path, 'wb') as f:
        f.write(blob)
    return len(blob)


def dumps(model):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        z.writestr('dlc.metadata', build_metadata(model))
        z.writestr('model', build_model(model))
        z.writestr('model.params', build_params(model))
    return buf.getvalue()
