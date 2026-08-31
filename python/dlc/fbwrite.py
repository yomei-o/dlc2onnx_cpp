"""Minimal FlatBuffers builder.

FlatBuffers are assembled back to front: children are written before the parents
that point at them, and every offset is a positive delta towards the end of the
buffer.  Rather than repeatedly prepending to one array, which would be
quadratic once weight blobs are involved, chunks are appended to a list and
reversed at the end.  Positions are therefore tracked as a distance from the end
of the finished buffer, which is what `head` counts.

Only what the DLC container needs is implemented: tables with u8/i32/u32/f32
scalar fields, strings, vectors of scalars, vectors of tables, and the 64 bit
length byte vector that NR64 weight blobs use.
"""

import struct


class Builder:
    def __init__(self):
        self.chunks = []      # reverse order; the final buffer is reversed
        self.head = 0         # bytes written so far == distance from the end
        self.min_align = 1
        self._table_start = None
        self._slots = {}

    # -- raw emission -------------------------------------------------------
    def _emit(self, data):
        self.chunks.append(data)
        self.head += len(data)
        return self.head

    def prep(self, size, additional=0):
        """Pad so the next `size` sized write lands on a `size` boundary."""
        if size > self.min_align:
            self.min_align = size
        pad = (-(self.head + additional)) % size
        if pad:
            self._emit(b'\0' * pad)

    def _scalar(self, fmt, value, size):
        self.prep(size)
        return self._emit(struct.pack(fmt, value))

    def u8(self, v):
        return self._scalar('<B', v & 0xFF, 1)

    def i16(self, v):
        return self._scalar('<h', v, 2)

    def u16(self, v):
        return self._scalar('<H', v, 2)

    def i32(self, v):
        return self._scalar('<i', v, 4)

    def u32(self, v):
        return self._scalar('<I', v, 4)

    def u64(self, v):
        return self._scalar('<Q', v, 8)

    def f32(self, v):
        return self._scalar('<f', v, 4)

    # -- strings and vectors ------------------------------------------------
    def string(self, s):
        if isinstance(s, str):
            s = s.encode('utf-8')
        payload = s + b'\0'
        self.prep(4, len(payload))
        self.prep(1, len(payload))
        self._emit(payload)
        return self.u32(len(s))

    def bytes_vector(self, data, wide=False):
        """Vector of ubyte.  wide=True writes the 64 bit length NR64 uses."""
        n = len(data)
        prefix = 8 if wide else 4
        self.prep(prefix, n)
        self.prep(1, n)
        self._emit(bytes(data))
        return self.u64(n) if wide else self.u32(n)

    def scalar_vector(self, fmt, values, size):
        n = len(values)
        self.prep(4, n * size)
        self.prep(size, n * size)
        if n:
            self._emit(struct.pack('<%d%s' % (n, fmt), *values))
        return self.u32(n)

    def i32_vector(self, values):
        return self.scalar_vector('i', [int(v) for v in values], 4)

    def f32_vector(self, values):
        return self.scalar_vector('f', [float(v) for v in values], 4)

    def offset_vector(self, offsets):
        """Vector of uoffsets, used for vectors of tables and of strings."""
        n = len(offsets)
        self.prep(4, n * 4)
        self.prep(4, n * 4)
        for off in reversed(offsets):
            # each slot stores the delta from its own position to the child
            self._emit(struct.pack('<I', self.head + 4 - off))
        return self.u32(n)

    def string_vector(self, values):
        return self.offset_vector([self.string(v) for v in values])

    # -- tables -------------------------------------------------------------
    def start_table(self):
        self._table_start = self.head
        self._slots = {}

    def _slot(self, slot, position):
        self._slots[slot] = position

    def add_u8(self, slot, value, default=0):
        if value != default:
            self._slot(slot, self.u8(value))

    def add_i32(self, slot, value, default=0):
        if value != default:
            self._slot(slot, self.i32(value))

    def add_u32(self, slot, value, default=0):
        if value != default:
            self._slot(slot, self.u32(value))

    def add_f32(self, slot, value, default=0.0):
        if value != default:
            self._slot(slot, self.f32(value))

    def add_offset(self, slot, offset):
        """Point a field at an already written child object."""
        if offset:
            self.prep(4)
            pos = self._emit(struct.pack('<I', self.head + 4 - offset))
            self._slot(slot, pos)

    def end_table(self):
        start = self._table_start
        slots = self._slots
        self._table_start = None
        self._slots = {}

        self.prep(4)
        placeholder = bytearray(4)
        table = self._emit(placeholder)          # the table's soffset word
        table_size = table - start

        max_slot = max(slots) if slots else 2
        # slot numbers are byte offsets already (4, 6, 8, ...)
        vt_size = max(max_slot + 2, 4)
        vt = bytearray(vt_size)
        struct.pack_into('<HH', vt, 0, vt_size, table_size)
        for slot, pos in slots.items():
            struct.pack_into('<H', vt, slot, table - pos)

        self.prep(2, len(vt))
        vtable = self._emit(bytes(vt))
        struct.pack_into('<i', placeholder, 0, vtable - table)
        return table

    # -- finishing ----------------------------------------------------------
    def finish(self, root, identifier=None, header=None):
        ident = (identifier or '').encode('ascii')
        extra = 4 + len(ident)
        self.prep(self.min_align, extra)
        if ident:
            self._emit(ident)
        self._emit(struct.pack('<I', self.head + 4 - root))
        body = b''.join(reversed(self.chunks))
        return (header or b'') + body


def dlc_header(major, minor=0):
    return struct.pack('<BBHHH', 0xD5, 0x0A, major, minor, 0)
