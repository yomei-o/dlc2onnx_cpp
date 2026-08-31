"""Minimal read-only FlatBuffers decoder.

DLC stores its graph as FlatBuffers tables but Qualcomm never published the
schema, so there is no generated code to lean on.  Field offsets come from the
reverse engineered layout in schema.py; everything here is the generic wire
format: a table is a signed offset back to a vtable, the vtable holds the byte
offset of every field inside the table, and 0 means "field absent, use default".
"""

import struct


class Reader:
    def __init__(self, buf, base=0):
        self.buf = buf
        self.base = base

    # --- scalars -----------------------------------------------------------
    def u8(self, p):
        return self.buf[p]

    def i8(self, p):
        return struct.unpack_from('<b', self.buf, p)[0]

    def u16(self, p):
        return struct.unpack_from('<H', self.buf, p)[0]

    def i32(self, p):
        return struct.unpack_from('<i', self.buf, p)[0]

    def u32(self, p):
        return struct.unpack_from('<I', self.buf, p)[0]

    def f32(self, p):
        return struct.unpack_from('<f', self.buf, p)[0]

    # --- structure ---------------------------------------------------------
    @property
    def identifier(self):
        return self.buf[self.base + 4:self.base + 8].decode('latin1')

    @property
    def root(self):
        return self.base + self.u32(self.base)

    def _field(self, table, off):
        vtable = table - self.i32(table)
        if off >= self.u16(vtable):
            return 0
        return self.u16(vtable + off)

    def bool_(self, table, off, default=False):
        f = self._field(table, off)
        return bool(self.u8(table + f)) if f else default

    def uint8_(self, table, off, default=0):
        f = self._field(table, off)
        return self.u8(table + f) if f else default

    def int32_(self, table, off, default=0):
        f = self._field(table, off)
        return self.i32(table + f) if f else default

    def uint32_(self, table, off, default=0):
        f = self._field(table, off)
        return self.u32(table + f) if f else default

    def float32_(self, table, off, default=0.0):
        f = self._field(table, off)
        return self.f32(table + f) if f else default

    def string_(self, table, off, default=None):
        f = self._field(table, off)
        if not f:
            return default
        p = table + f
        s = p + self.u32(p)
        n = self.u32(s)
        return self.buf[s + 4:s + 4 + n].decode('utf-8', 'replace')

    def u64(self, p):
        return struct.unpack_from('<Q', self.buf, p)[0]

    def _vector(self, table, off, wide=False):
        """Return (first element position, count) or None.

        FlatBuffers vectors carry a uint32 length; the 64 bit extension used by
        the NR64 weight blobs carries a uint64 one, so the payload starts eight
        bytes in rather than four.
        """
        f = self._field(table, off)
        if not f:
            return None
        p = table + f
        v = p + self.u32(p)
        if wide:
            return v + 8, self.u64(v)
        return v + 4, self.u32(v)

    def array(self, table, off, fmt=None, wide=False):
        """Raw vector.  fmt None yields the bytes, otherwise a struct code."""
        v = self._vector(table, off, wide)
        if v is None:
            return None
        pos, n = v
        if fmt is None:
            return self.buf[pos:pos + n]
        return list(struct.unpack_from('<%d%s' % (n, fmt), self.buf, pos))

    def raw(self, table, off, itemsize=1, wide=False):
        """Vector payload as raw bytes.

        A FlatBuffers vector counts elements, not bytes, so reading a float
        vector as bytes needs the element size; v3 stores float weights in a
        float vector and quantized ones in a byte vector.
        """
        v = self._vector(table, off, wide)
        if v is None:
            return None
        pos, n = v
        return self.buf[pos:pos + n * itemsize]

    def table_(self, table, off):
        f = self._field(table, off)
        if not f:
            return None
        p = table + f
        return p + self.u32(p)

    def tables(self, table, off):
        v = self._vector(table, off)
        if v is None:
            return []
        pos, n = v
        return [pos + 4 * i + self.u32(pos + 4 * i) for i in range(n)]

    def strings(self, table, off):
        v = self._vector(table, off)
        if v is None:
            return []
        pos, n = v
        out = []
        for i in range(n):
            s = pos + 4 * i + self.u32(pos + 4 * i)
            ln = self.u32(s)
            out.append(self.buf[s + 4:s + 4 + ln].decode('utf-8', 'replace'))
        return out
