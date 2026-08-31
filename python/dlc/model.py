"""DLC container reader: .dlc -> neutral graph IR.

A DLC is a stored (uncompressed) zip holding three members:

    dlc.metadata   text  key=value lines, including the original converter cmd
    model          bin   8 byte header + FlatBuffers 'NETD' graph definition
    model.params   bin   8 byte header + FlatBuffers 'NETP'/'NR64' weight blobs

Older containers are a bare stream rather than a zip.  The 8 byte header is
D5 0A <major:u16> <minor:u16> 00 00; major 2 is a protobuf encoding, 3 and 4 are
FlatBuffers.
"""

import io
import struct
import zipfile

from . import schema
from .flatbuf import Reader


class Quant:
    """Per tensor or per axis quantisation encoding."""

    def __init__(self, scale=None, offset=None, mn=None, mx=None, axis=None,
                 scales=None, offsets=None):
        self.scale = scale
        self.offset = offset
        self.min = mn
        self.max = mx
        self.axis = axis
        self.scales = scales
        self.offsets = offsets

    @property
    def per_axis(self):
        return self.scales is not None and len(self.scales) > 1

    def __repr__(self):
        if self.per_axis:
            return 'Quant(axis=%s, n=%d)' % (self.axis, len(self.scales))
        return 'Quant(scale=%s, offset=%s)' % (self.scale, self.offset)


class Tensor:
    def __init__(self, name, shape=None, dtype='float32', location=3,
                 data=None, quant=None, output_dtype=None):
        self.name = name
        self.shape = list(shape) if shape else []
        self.dtype = dtype
        self.output_dtype = output_dtype or dtype
        self.location = location
        self.data = data
        self.quant = quant

    @property
    def is_static(self):
        return self.location == 4

    @property
    def is_input(self):
        return self.location == 0

    @property
    def count(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def __repr__(self):
        return 'Tensor(%s, %s, %s, loc=%d%s)' % (
            self.name, self.shape, self.dtype, self.location,
            ', %dB' % len(self.data) if self.data else '')


class Attr:
    def __init__(self, name, value, kind='int32'):
        self.name = name
        self.value = value
        self.kind = kind

    def __repr__(self):
        v = self.value
        if isinstance(v, Tensor):
            v = '%s%s' % (v.dtype, v.shape)
        return '%s=%s' % (self.name, v)


class Node:
    def __init__(self, name, type_, inputs, outputs, attrs):
        self.name = name
        self.type = type_
        self.inputs = list(inputs)
        self.outputs = list(outputs)
        self.attrs = {a.name: a for a in attrs}

    def attr(self, name, default=None):
        a = self.attrs.get(name)
        return default if a is None else a.value

    def ints(self, name, default=None):
        """Attribute stored as an int tensor, returned as a flat list."""
        a = self.attrs.get(name)
        if a is None or not isinstance(a.value, Tensor):
            return default
        t = a.value
        if t.data is None:
            return default
        n = t.count or (len(t.data) // 4)
        return list(struct.unpack_from('<%di' % n, t.data, 0))

    def __repr__(self):
        return 'Node(%s: %s, in=%s, out=%s)' % (
            self.type, self.name, self.inputs, self.outputs)


class Graph:
    def __init__(self, name):
        self.name = name
        self.nodes = []
        self.tensors = {}

    def tensor(self, name):
        return self.tensors.get(name)

    @property
    def inputs(self):
        return [t for t in self.tensors.values() if t.location == 0]


class Model:
    def __init__(self):
        self.version = (0, 0)
        self.metadata = {}
        self.graphs = []

    @property
    def source(self):
        cmd = self.metadata.get('converter-command', '')
        return cmd.split(' ', 1)[0] if cmd else ''

    @property
    def converter_version(self):
        return self.metadata.get('converter-version', '')


class DlcError(Exception):
    pass


def _header(buf):
    """Return (major, minor, payload offset)."""
    if len(buf) >= 8 and buf[0] == 0xD5 and buf[1] == 0x0A:
        major = buf[2] | buf[3] << 8
        minor = buf[4] | buf[5] << 8
        return major, minor, 8
    return None, None, 0


def _identifier(buf, off):
    return buf[off + 4:off + 8].decode('latin1')


def load(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        raw = bytes(path_or_bytes)
    else:
        with open(path_or_bytes, 'rb') as f:
            raw = f.read()

    model_buf = params_buf = None
    meta_text = ''
    if raw[:2] == b'PK':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = set(z.namelist())
            for info in z.infolist():
                if info.compress_type not in (zipfile.ZIP_STORED,
                                              zipfile.ZIP_DEFLATED):
                    raise DlcError('unsupported zip compression %d for %r'
                                   % (info.compress_type, info.filename))
            if 'model' in names:
                model_buf = z.read('model')
            if 'model.params' in names:
                params_buf = z.read('model.params')
            if 'dlc.metadata' in names:
                meta_text = z.read('dlc.metadata').decode('utf-8', 'replace')
    else:
        model_buf = raw

    if model_buf is None:
        raise DlcError('container has no "model" member')

    model = Model()
    for line in meta_text.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            model.metadata[k.strip()] = v.strip()

    major, minor, off = _header(model_buf)
    ident = _identifier(model_buf, off)
    if major is None:
        major, minor = (3, 0) if ident == 'NETD' else (0, 0)
    model.version = (major, minor)

    if major == 2:
        raise DlcError(
            'DLC v2 (SNPE 1.x, protobuf encoded) is not supported yet; '
            'this container was written by %s'
            % (model.converter_version or '?'))
    if ident != 'NETD':
        raise DlcError('expected a NETD graph, found %r' % ident)

    if major >= 4:
        _read_model_v4(model, model_buf, off)
        if params_buf is not None:
            _read_params_v4(model, params_buf)
    else:
        _read_model_v3(model, model_buf, off)
        if params_buf is not None:
            _read_params_v3(model, params_buf)
    return model


# --------------------------------------------------------------------------
# v4
def _read_quant(r, info):
    if info is None:
        return None
    a = r.table_(info, schema.V4.INFO_A)
    b = r.table_(info, schema.V4.INFO_B)
    q = None
    if a is not None:
        scale = r.float32_(a, schema.V4.ENC_SCALE)
        mn = r.float32_(a, schema.V4.ENC_MIN)
        mx = r.float32_(a, schema.V4.ENC_MAX)
        offset = r.int32_(a, schema.V4.ENC_OFFSET)
        axis = r.int32_(a, schema.V4.ENC_AXIS)
        if scale != 0.0 or offset != 0 or mn != 0.0 or mx != 0.0:
            q = Quant(scale=scale, offset=offset, mn=mn, mx=mx, axis=axis)
    if b is not None:
        entries = r.tables(b, schema.V4.AXIS_ENC_LIST)
        if entries:
            scales, offsets = [], []
            for e in entries:
                scales.append(r.float32_(e, schema.V4.ENC_SCALE))
                offsets.append(r.int32_(e, schema.V4.ENC_OFFSET))
            axis = r.int32_(b, schema.V4.AXIS_ENC_I1)
            if q is None:
                q = Quant()
            q.scales, q.offsets, q.axis = scales, offsets, axis
    return q


def _read_tensor_v4(r, pos):
    t = Tensor(
        name=r.string_(pos, schema.V4.TENSOR_NAME),
        shape=r.array(pos, schema.V4.TENSOR_SHAPE, 'i') or [],
        dtype=schema.data_type(r.int32_(pos, schema.V4.TENSOR_DTYPE)),
        location=r.int32_(pos, schema.V4.TENSOR_LOCATION),
        output_dtype=schema.data_type(
            r.int32_(pos, schema.V4.TENSOR_OUTPUT_DTYPE)),
    )
    t.quant = _read_quant(r, r.table_(pos, schema.V4.TENSOR_INFO))
    return t


_VALUE_KIND = {
    0x7fffffff: 'string',
    0x0032: 'int32',
    0x0108: 'int8',
    0x0132: 'int32',
    0x0232: 'float32',
    0x0508: 'boolean',
    0x0608: 'string',
}


def _read_attr_v4(r, pos):
    name = r.string_(pos, schema.V4.ATTR_NAME)
    kind = r.int32_(pos, schema.V4.ATTR_KIND)
    if kind == 1:
        tp = r.table_(pos, schema.V4.ATTR_TENSOR)
        return Attr(name, _read_tensor_v4(r, tp), 'tensor')
    vp = r.table_(pos, schema.V4.ATTR_VALUE)
    if vp is None:
        return Attr(name, None, 'none')
    vk = r.int32_(vp, schema.V4.VALUE_KIND)
    kindname = _VALUE_KIND.get(vk, 'int32')
    if kindname == 'string':
        return Attr(name, r.string_(vp, schema.V4.VALUE_STRING), 'string')
    if kindname == 'float32':
        return Attr(name, r.float32_(vp, schema.V4.VALUE_FLOAT32), 'float32')
    v = r.int32_(vp, schema.V4.VALUE_INT32)
    if kindname == 'boolean':
        return Attr(name, v != 0, 'boolean')
    return Attr(name, v, kindname)


def _read_model_v4(model, buf, off):
    r = Reader(buf, off)
    for gp in r.tables(r.root, schema.V4.MODEL_GRAPHS):
        g = Graph(r.string_(gp, schema.V4.GRAPH_NAME))
        for tp in r.tables(gp, schema.V4.GRAPH_TENSORS):
            t = _read_tensor_v4(r, tp)
            g.tensors[t.name] = t
        for np_ in r.tables(gp, schema.V4.GRAPH_NODES):
            attrs = [_read_attr_v4(r, ap)
                     for ap in r.tables(np_, schema.V4.NODE_ATTRIBUTES)]
            g.nodes.append(Node(
                r.string_(np_, schema.V4.NODE_NAME),
                r.string_(np_, schema.V4.NODE_TYPE),
                r.strings(np_, schema.V4.NODE_INPUTS),
                r.strings(np_, schema.V4.NODE_OUTPUTS),
                attrs))
        model.graphs.append(g)


def _read_params_v4(model, buf):
    major, minor, off = _header(buf)
    ident = _identifier(buf, off)
    r = Reader(buf, off)

    buffers = None
    if ident == 'NR64':
        # NR64 wraps the real NETP payload: a list of raw blobs plus the
        # nested parameter table describing which graph they belong to.
        root = r.root
        buffers = [r.array(b, schema.V4.BUFFER_BYTES, wide=True)
                   for b in r.tables(root, schema.V4.PARAMS64_BUFFERS)]
        # Buffer.bytes carries a 64 bit length; the nested NETP payload does
        # not, even inside an NR64 container.
        nested = r.array(root, schema.V4.PARAMS64_PARAMS)
        r = Reader(nested, 0)
    elif ident != 'NETP':
        raise DlcError('expected NETP/NR64 parameters, found %r' % ident)

    root = r.root
    by_name = {}
    node_tensors = {}
    for gp in r.tables(root, schema.V4.PARAMS_GRAPHS):
        gname = r.string_(gp, schema.V4.GPARAMS_NAME)
        tmap = {}
        for tp in r.tables(gp, schema.V4.GPARAMS_TENSORS):
            tmap[r.string_(tp, schema.V4.TDATA_NAME)] = \
                r.array(tp, schema.V4.TDATA_BYTES)
        by_name[gname] = tmap
        per_node = []
        for np_ in r.tables(gp, schema.V4.GPARAMS_NODES):
            d = {}
            for tp in r.tables(np_, schema.V4.NPARAMS_TENSORS):
                d[r.string_(tp, schema.V4.TDATA_NAME)] = \
                    r.array(tp, schema.V4.TDATA_BYTES)
            per_node.append(d)
        node_tensors[gname] = per_node

    # The NR64 blob list is positional: static graph tensors first, sorted by
    # name, then every tensor valued node attribute in node order.
    index = 0
    for g in model.graphs:
        tmap = by_name.get(g.name, {})
        for name in sorted(g.tensors):
            t = g.tensors[name]
            if not t.is_static:
                continue
            if buffers is not None and index < len(buffers):
                t.data = buffers[index]
                index += 1
            elif name in tmap:
                t.data = tmap[name]
        per_node = node_tensors.get(g.name, [])
        for i, node in enumerate(g.nodes):
            local = per_node[i] if i < len(per_node) else {}
            for a in node.attrs.values():
                if not isinstance(a.value, Tensor):
                    continue
                if buffers is not None and index < len(buffers):
                    a.value.data = buffers[index]
                    index += 1
                elif a.value.name in local:
                    a.value.data = local[a.value.name]


# --------------------------------------------------------------------------
# v3
def _read_attr_v3(r, pos):
    name = r.string_(pos, schema.V3.ATTR_NAME)
    t = r.uint8_(pos, schema.V3.ATTR_TYPE)
    V3 = schema.V3
    if t == V3.T_BOOL:
        return Attr(name, r.bool_(pos, V3.ATTR_BOOL), 'boolean')
    if t == V3.T_INT32:
        return Attr(name, r.int32_(pos, V3.ATTR_INT32), 'int32')
    if t == V3.T_UINT32:
        return Attr(name, r.uint32_(pos, V3.ATTR_UINT32), 'uint32')
    if t == V3.T_FLOAT32:
        return Attr(name, r.float32_(pos, V3.ATTR_FLOAT32), 'float32')
    if t == V3.T_STRING:
        return Attr(name, r.string_(pos, V3.ATTR_STRING), 'string')
    if t == V3.T_BYTE_LIST:
        return Attr(name, r.array(pos, V3.ATTR_BYTE_LIST, 'b') or [], 'int8[]')
    if t == V3.T_INT32_LIST:
        return Attr(name, r.array(pos, V3.ATTR_INT32_LIST, 'i') or [],
                    'int32[]')
    if t == V3.T_FLOAT32_LIST:
        return Attr(name, r.array(pos, V3.ATTR_FLOAT32_LIST, 'f') or [],
                    'float32[]')
    if t == V3.T_ATTRIBUTES:
        sub = [_read_attr_v3(r, p) for p in r.tables(pos, V3.ATTR_ATTRIBUTES)]
        return Attr(name, sub, 'attributes')
    return Attr(name, None, 'unknown(%d)' % t)


def _read_model_v3(model, buf, off):
    r = Reader(buf, off)
    root = r.root
    g = Graph(model.metadata.get('model-version') or 'graph')
    for np_ in r.tables(root, schema.V3.MODEL_NODES):
        attrs = [_read_attr_v3(r, ap)
                 for ap in r.tables(np_, schema.V3.NODE_ATTRIBUTES)]
        node = Node(
            r.string_(np_, schema.V3.NODE_NAME),
            r.string_(np_, schema.V3.NODE_TYPE),
            r.strings(np_, schema.V3.NODE_INPUTS),
            r.strings(np_, schema.V3.NODE_OUTPUTS),
            attrs)
        g.nodes.append(node)
        # v3 carries output shapes on an OutputDims attribute instead of a
        # separate tensor table.
        dims = node.attrs.pop('OutputDims', None)
        shapes = []
        if dims is not None and dims.kind == 'attributes':
            shapes = [d.value for d in dims.value]
        for i, name in enumerate(node.outputs):
            t = g.tensors.setdefault(name, Tensor(name))
            if i < len(shapes) and isinstance(shapes[i], list):
                t.shape = shapes[i]
        for name in node.inputs:
            g.tensors.setdefault(name, Tensor(name))
        if node.type == 'Input':
            for name in node.inputs + node.outputs:
                g.tensors[name].location = 0
    model.graphs.append(g)


def _read_params_v3(model, buf):
    major, minor, off = _header(buf)
    ident = _identifier(buf, off)
    if ident not in ('NETP', 'NR64'):
        raise DlcError('expected NETP parameters, found %r' % ident)
    r = Reader(buf, off)
    g = model.graphs[0]
    by_node = {n.name: n for n in g.nodes}
    for np_ in r.tables(r.root, schema.V3.PARAMS_NODES):
        name = r.string_(np_, schema.V3.NPARAMS_NAME)
        node = by_node.get(name)
        if node is None:
            continue
        for i, tp in enumerate(r.tables(np_, schema.V3.NPARAMS_WEIGHTS)):
            tname = r.string_(tp, schema.V3.TENSOR_NAME)
            shape = r.array(tp, schema.V3.TENSOR_SHAPE, 'i') or []
            dp = r.table_(tp, schema.V3.TENSOR_DATA)
            data = None
            dtype = 'float32'
            if dp is not None:
                dtype = schema.data_type(r.uint8_(dp, schema.V3.TDATA_DTYPE))
                data = r.array(dp, schema.V3.TDATA_BYTES)
                if data is None:
                    data = r.array(dp, schema.V3.TDATA_FLOATS)
            t = Tensor(tname or '%s.w%d' % (name, i), shape, dtype,
                       location=4, data=data)
            g.tensors[t.name] = t
            node.inputs.append(t.name)
