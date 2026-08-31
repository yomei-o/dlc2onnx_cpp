// Minimal read-only FlatBuffers decoder; the C++ twin of python/dlc/flatbuf.py.
//
// Qualcomm never published a .fbs for DLC, so there is no generated code to use
// and every field is addressed by the vtable slot numbers recorded in
// dlc_schema.hpp.  A table is a signed offset back to its vtable, the vtable
// holds each field's byte offset inside the table, and a zero there means the
// field is absent and the default applies.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace dlcflat {

class FbReader {
public:
    FbReader() = default;
    FbReader(const uint8_t* buf, size_t size, size_t base = 0)
        : buf_(buf), size_(size), base_(base) {}

    const uint8_t* data() const { return buf_; }
    size_t size() const { return size_; }

    std::string identifier() const {
        check(base_ + 8);
        return std::string(reinterpret_cast<const char*>(buf_ + base_ + 4), 4);
    }

    size_t root() const { return base_ + u32(base_); }

    uint8_t u8(size_t p) const { check(p + 1); return buf_[p]; }

    uint16_t u16(size_t p) const {
        check(p + 2);
        uint16_t v;
        std::memcpy(&v, buf_ + p, 2);
        return v;
    }

    int32_t i32(size_t p) const {
        check(p + 4);
        int32_t v;
        std::memcpy(&v, buf_ + p, 4);
        return v;
    }

    uint32_t u32(size_t p) const {
        check(p + 4);
        uint32_t v;
        std::memcpy(&v, buf_ + p, 4);
        return v;
    }

    uint64_t u64(size_t p) const {
        check(p + 8);
        uint64_t v;
        std::memcpy(&v, buf_ + p, 8);
        return v;
    }

    float f32(size_t p) const {
        check(p + 4);
        float v;
        std::memcpy(&v, buf_ + p, 4);
        return v;
    }

    // Byte offset of a field inside a table, or 0 when absent.
    uint16_t field(size_t table, int slot) const {
        const size_t vtable = table - static_cast<size_t>(i32(table));
        if (static_cast<size_t>(slot) >= u16(vtable)) return 0;
        return u16(vtable + slot);
    }

    bool has(size_t table, int slot) const { return field(table, slot) != 0; }

    bool boolean(size_t table, int slot, bool dflt = false) const {
        const uint16_t f = field(table, slot);
        return f ? buf_[table + f] != 0 : dflt;
    }

    uint8_t uint8(size_t table, int slot, uint8_t dflt = 0) const {
        const uint16_t f = field(table, slot);
        return f ? u8(table + f) : dflt;
    }

    int32_t int32(size_t table, int slot, int32_t dflt = 0) const {
        const uint16_t f = field(table, slot);
        return f ? i32(table + f) : dflt;
    }

    uint32_t uint32(size_t table, int slot, uint32_t dflt = 0) const {
        const uint16_t f = field(table, slot);
        return f ? u32(table + f) : dflt;
    }

    float float32(size_t table, int slot, float dflt = 0.0f) const {
        const uint16_t f = field(table, slot);
        return f ? f32(table + f) : dflt;
    }

    std::string str(size_t table, int slot,
                    const std::string& dflt = std::string()) const {
        const uint16_t f = field(table, slot);
        if (!f) return dflt;
        const size_t p = table + f;
        const size_t s = p + u32(p);
        const uint32_t n = u32(s);
        check(s + 4 + n);
        return std::string(reinterpret_cast<const char*>(buf_ + s + 4), n);
    }

    size_t table(size_t tbl, int slot) const {
        const uint16_t f = field(tbl, slot);
        if (!f) return 0;
        const size_t p = tbl + f;
        return p + u32(p);
    }

    // (first element position, element count); wide picks the 64 bit length
    // prefix that NR64 weight blobs use.
    bool vector(size_t tbl, int slot, size_t* pos, uint64_t* count,
                bool wide = false) const {
        const uint16_t f = field(tbl, slot);
        if (!f) return false;
        const size_t p = tbl + f;
        const size_t v = p + u32(p);
        if (wide) {
            *count = u64(v);
            *pos = v + 8;
        } else {
            *count = u32(v);
            *pos = v + 4;
        }
        return true;
    }

    std::vector<size_t> tables(size_t tbl, int slot) const {
        size_t pos = 0;
        uint64_t n = 0;
        std::vector<size_t> out;
        if (!vector(tbl, slot, &pos, &n)) return out;
        out.reserve(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
            const size_t p = pos + 4 * static_cast<size_t>(i);
            out.push_back(p + u32(p));
        }
        return out;
    }

    std::vector<std::string> strings(size_t tbl, int slot) const {
        size_t pos = 0;
        uint64_t n = 0;
        std::vector<std::string> out;
        if (!vector(tbl, slot, &pos, &n)) return out;
        out.reserve(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
            const size_t p = pos + 4 * static_cast<size_t>(i);
            const size_t s = p + u32(p);
            const uint32_t len = u32(s);
            check(s + 4 + len);
            out.emplace_back(reinterpret_cast<const char*>(buf_ + s + 4), len);
        }
        return out;
    }

    std::vector<int32_t> int32s(size_t tbl, int slot) const {
        size_t pos = 0;
        uint64_t n = 0;
        std::vector<int32_t> out;
        if (!vector(tbl, slot, &pos, &n)) return out;
        out.resize(static_cast<size_t>(n));
        check(pos + 4 * static_cast<size_t>(n));
        std::memcpy(out.data(), buf_ + pos, 4 * static_cast<size_t>(n));
        return out;
    }

    // Vector payload as raw bytes.  A FlatBuffers vector counts elements, not
    // bytes, so reading a float vector as bytes needs the element size; DLC v3
    // stores float weights in a float vector and quantized ones in a byte one.
    std::vector<uint8_t> raw(size_t tbl, int slot, size_t itemsize = 1,
                             bool wide = false) const {
        size_t pos = 0;
        uint64_t n = 0;
        std::vector<uint8_t> out;
        if (!vector(tbl, slot, &pos, &n, wide)) return out;
        const size_t bytes = static_cast<size_t>(n) * itemsize;
        check(pos + bytes);
        out.assign(buf_ + pos, buf_ + pos + bytes);
        return out;
    }

private:
    void check(size_t end) const {
        if (end > size_) throw std::runtime_error("flatbuffer read out of range");
    }

    const uint8_t* buf_ = nullptr;
    size_t size_ = 0;
    size_t base_ = 0;
};

}  // namespace dlcflat
