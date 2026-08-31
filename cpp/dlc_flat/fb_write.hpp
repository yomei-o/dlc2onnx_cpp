// Minimal FlatBuffers builder; the C++ twin of python/dlc/fbwrite.py.
//
// FlatBuffers are assembled back to front, so positions are tracked as a
// distance from the end of the finished buffer (`head`).  Chunks are appended
// to a list and reversed once at the end rather than prepended one at a time,
// which keeps a 12 MB weight blob from turning the build quadratic.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace dlcflat {

class FbBuilder {
public:
    using Offset = size_t;

    // -- raw emission -------------------------------------------------------
    Offset emit(const uint8_t* p, size_t n) {
        chunks_.emplace_back(p, p + n);
        head_ += n;
        return head_;
    }

    Offset emit(const std::vector<uint8_t>& v) { return emit(v.data(), v.size()); }

    void prep(size_t size, size_t additional = 0) {
        if (size > min_align_) min_align_ = size;
        const size_t pad = (size - (head_ + additional) % size) % size;
        if (pad) {
            static const uint8_t zeros[16] = {0};
            size_t left = pad;
            while (left) {
                const size_t take = left > 16 ? 16 : left;
                emit(zeros, take);
                left -= take;
            }
        }
    }

    template <typename T>
    Offset scalar(T v) {
        prep(sizeof(T));
        uint8_t tmp[sizeof(T)];
        std::memcpy(tmp, &v, sizeof(T));
        return emit(tmp, sizeof(T));
    }

    // -- strings and vectors ------------------------------------------------
    Offset string(const std::string& s) {
        prep(4, s.size() + 1);
        prep(1, s.size() + 1);
        std::vector<uint8_t> payload(s.begin(), s.end());
        payload.push_back(0);
        emit(payload);
        return scalar<uint32_t>(static_cast<uint32_t>(s.size()));
    }

    Offset bytes_vector(const std::vector<uint8_t>& data, bool wide = false) {
        const size_t n = data.size();
        prep(wide ? 8 : 4, n);
        prep(1, n);
        emit(data);
        if (wide) return scalar<uint64_t>(n);
        return scalar<uint32_t>(static_cast<uint32_t>(n));
    }

    template <typename T>
    Offset scalar_vector(const std::vector<T>& values) {
        const size_t n = values.size();
        prep(4, n * sizeof(T));
        prep(sizeof(T), n * sizeof(T));
        if (n) {
            std::vector<uint8_t> raw(n * sizeof(T));
            std::memcpy(raw.data(), values.data(), raw.size());
            emit(raw);
        }
        return scalar<uint32_t>(static_cast<uint32_t>(n));
    }

    Offset offset_vector(const std::vector<Offset>& offsets) {
        const size_t n = offsets.size();
        prep(4, n * 4);
        prep(4, n * 4);
        for (size_t i = n; i-- > 0;) {
            const uint32_t delta = static_cast<uint32_t>(head_ + 4 - offsets[i]);
            uint8_t tmp[4];
            std::memcpy(tmp, &delta, 4);
            emit(tmp, 4);
        }
        return scalar<uint32_t>(static_cast<uint32_t>(n));
    }

    Offset string_vector(const std::vector<std::string>& values) {
        std::vector<Offset> offs;
        offs.reserve(values.size());
        for (const std::string& s : values) offs.push_back(string(s));
        return offset_vector(offs);
    }

    // -- tables -------------------------------------------------------------
    void start_table() {
        table_start_ = head_;
        slots_.clear();
    }

    void add_u8(int slot, uint8_t v, uint8_t dflt = 0) {
        if (v != dflt) slots_[slot] = scalar<uint8_t>(v);
    }

    void add_i32(int slot, int32_t v, int32_t dflt = 0) {
        if (v != dflt) slots_[slot] = scalar<int32_t>(v);
    }

    void add_f32(int slot, float v, float dflt = 0.0f) {
        if (v != dflt) slots_[slot] = scalar<float>(v);
    }

    void add_offset(int slot, Offset child) {
        if (!child) return;
        prep(4);
        const uint32_t delta = static_cast<uint32_t>(head_ + 4 - child);
        uint8_t tmp[4];
        std::memcpy(tmp, &delta, 4);
        slots_[slot] = emit(tmp, 4);
    }

    Offset end_table() {
        const size_t start = table_start_;
        std::map<int, Offset> slots;
        slots.swap(slots_);
        table_start_ = 0;

        prep(4);
        const size_t placeholder_chunk = chunks_.size();
        const uint8_t zero4[4] = {0, 0, 0, 0};
        const Offset table = emit(zero4, 4);
        const uint16_t table_size = static_cast<uint16_t>(table - start);

        int max_slot = 2;
        for (const auto& kv : slots)
            if (kv.first > max_slot) max_slot = kv.first;
        const uint16_t vt_size = static_cast<uint16_t>(max_slot + 2);
        std::vector<uint8_t> vt(vt_size, 0);
        std::memcpy(&vt[0], &vt_size, 2);
        std::memcpy(&vt[2], &table_size, 2);
        for (const auto& kv : slots) {
            const uint16_t off = static_cast<uint16_t>(table - kv.second);
            std::memcpy(&vt[kv.first], &off, 2);
        }
        prep(2, vt.size());
        const Offset vtable = emit(vt);

        const int32_t soffset = static_cast<int32_t>(vtable - table);
        std::memcpy(chunks_[placeholder_chunk].data(), &soffset, 4);
        return table;
    }

    // -- finishing ----------------------------------------------------------
    std::vector<uint8_t> finish(Offset root, const std::string& identifier,
                                const std::vector<uint8_t>& header = {}) {
        prep(min_align_, 4 + identifier.size());
        if (!identifier.empty())
            emit(reinterpret_cast<const uint8_t*>(identifier.data()),
                 identifier.size());
        const uint32_t delta = static_cast<uint32_t>(head_ + 4 - root);
        uint8_t tmp[4];
        std::memcpy(tmp, &delta, 4);
        emit(tmp, 4);

        std::vector<uint8_t> out;
        out.reserve(head_ + header.size());
        out.insert(out.end(), header.begin(), header.end());
        for (size_t i = chunks_.size(); i-- > 0;)
            out.insert(out.end(), chunks_[i].begin(), chunks_[i].end());
        return out;
    }

private:
    std::vector<std::vector<uint8_t>> chunks_;  // reverse order
    size_t head_ = 0;
    size_t min_align_ = 1;
    size_t table_start_ = 0;
    std::map<int, Offset> slots_;
};

inline std::vector<uint8_t> dlc_header(uint16_t major, uint16_t minor = 0) {
    std::vector<uint8_t> h(8, 0);
    h[0] = 0xD5;
    h[1] = 0x0A;
    h[2] = static_cast<uint8_t>(major);
    h[3] = static_cast<uint8_t>(major >> 8);
    h[4] = static_cast<uint8_t>(minor);
    h[5] = static_cast<uint8_t>(minor >> 8);
    return h;
}

}  // namespace dlcflat
