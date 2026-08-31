// Minimal zip reader and writer for the DLC container.
//
// A .dlc is a zip holding `dlc.metadata`, `model` and `model.params`.  Every
// container SNPE writes stores its members uncompressed, which is what makes a
// 12 MB weight blob readable without copying it through an inflate; deflated
// members are reported rather than silently mishandled.
//
// zip64 is handled on read (SNPE writes zip64 headers even for small files)
// and emitted on write only when a member actually needs it.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace dlcflat {

using Bytes = std::vector<uint8_t>;

inline uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | p[1] << 8);
}

inline uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
           static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24;
}

inline uint64_t rd64(const uint8_t* p) {
    return static_cast<uint64_t>(rd32(p)) |
           static_cast<uint64_t>(rd32(p + 4)) << 32;
}

inline void wr16(Bytes& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v));
    out.push_back(static_cast<uint8_t>(v >> 8));
}

inline void wr32(Bytes& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

inline void wr64(Bytes& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

// Read every member of a stored zip.  Returns name -> contents.
inline std::map<std::string, Bytes> zip_read(const Bytes& buf) {
    const size_t n = buf.size();
    if (n < 22) throw std::runtime_error("not a zip: too short");

    // end of central directory, scanning back over the comment field
    size_t eocd = 0;
    bool found = false;
    const size_t limit = n > 66000 ? n - 66000 : 0;
    for (size_t i = n - 22 + 1; i-- > limit;) {
        if (rd32(&buf[i]) == 0x06054b50) {
            eocd = i;
            found = true;
            break;
        }
    }
    if (!found) throw std::runtime_error("not a zip: no end of central directory");

    uint64_t count = rd16(&buf[eocd + 10]);
    uint64_t cd_offset = rd32(&buf[eocd + 16]);

    // zip64 locator sits immediately before the end record
    if (eocd >= 20 && rd32(&buf[eocd - 20]) == 0x07064b50) {
        const uint64_t z64 = rd64(&buf[eocd - 20 + 8]);
        if (z64 + 56 <= n && rd32(&buf[z64]) == 0x06064b50) {
            count = rd64(&buf[z64 + 32]);
            cd_offset = rd64(&buf[z64 + 48]);
        }
    }

    std::map<std::string, Bytes> out;
    size_t p = static_cast<size_t>(cd_offset);
    for (uint64_t i = 0; i < count; ++i) {
        if (p + 46 > n || rd32(&buf[p]) != 0x02014b50)
            throw std::runtime_error("corrupt zip central directory");
        const uint16_t method = rd16(&buf[p + 10]);
        uint64_t csize = rd32(&buf[p + 20]);
        uint64_t usize = rd32(&buf[p + 24]);
        const uint16_t name_len = rd16(&buf[p + 28]);
        const uint16_t extra_len = rd16(&buf[p + 30]);
        const uint16_t comment_len = rd16(&buf[p + 32]);
        uint64_t local = rd32(&buf[p + 42]);
        const std::string name(reinterpret_cast<const char*>(&buf[p + 46]),
                               name_len);

        // zip64 extended information overrides whatever was 0xffffffff
        size_t ex = p + 46 + name_len;
        const size_t ex_end = ex + extra_len;
        while (ex + 4 <= ex_end) {
            const uint16_t tag = rd16(&buf[ex]);
            const uint16_t len = rd16(&buf[ex + 2]);
            size_t f = ex + 4;
            if (tag == 0x0001) {
                if (usize == 0xffffffffu && f + 8 <= ex_end) { usize = rd64(&buf[f]); f += 8; }
                if (csize == 0xffffffffu && f + 8 <= ex_end) { csize = rd64(&buf[f]); f += 8; }
                if (local == 0xffffffffu && f + 8 <= ex_end) { local = rd64(&buf[f]); }
            }
            ex += 4 + len;
        }

        if (method != 0)
            throw std::runtime_error("zip member '" + name +
                                     "' is deflated; only stored members are "
                                     "supported (SNPE writes stored)");

        if (local + 30 > n || rd32(&buf[local]) != 0x04034b50)
            throw std::runtime_error("corrupt zip local header for '" + name + "'");
        const size_t data = static_cast<size_t>(local) + 30 +
                            rd16(&buf[local + 26]) + rd16(&buf[local + 28]);
        if (data + csize > n)
            throw std::runtime_error("zip member '" + name + "' runs past the file");
        out[name] = Bytes(buf.begin() + data,
                          buf.begin() + data + static_cast<size_t>(csize));
        p = ex_end + comment_len;
    }
    return out;
}

inline uint32_t crc32_of(const Bytes& data) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (uint8_t b : data) c = table[(c ^ b) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

struct ZipMember {
    std::string name;
    Bytes data;
};

// Write a stored zip.  Members keep the order given.
inline Bytes zip_write(const std::vector<ZipMember>& members) {
    Bytes out;
    struct Entry {
        uint64_t offset;
        uint64_t size;
        uint32_t crc;
    };
    std::vector<Entry> entries;

    for (const ZipMember& m : members) {
        Entry e{out.size(), m.data.size(), crc32_of(m.data)};
        const bool big = e.size >= 0xffffffffull;
        wr32(out, 0x04034b50);
        wr16(out, big ? 45 : 20);            // version needed
        wr16(out, 0);                        // flags
        wr16(out, 0);                        // stored
        wr16(out, 0);                        // time
        wr16(out, 0);                        // date
        wr32(out, e.crc);
        wr32(out, big ? 0xffffffffu : static_cast<uint32_t>(e.size));
        wr32(out, big ? 0xffffffffu : static_cast<uint32_t>(e.size));
        wr16(out, static_cast<uint16_t>(m.name.size()));
        wr16(out, big ? 20 : 0);
        out.insert(out.end(), m.name.begin(), m.name.end());
        if (big) {
            wr16(out, 0x0001);
            wr16(out, 16);
            wr64(out, e.size);
            wr64(out, e.size);
        }
        out.insert(out.end(), m.data.begin(), m.data.end());
        entries.push_back(e);
    }

    const uint64_t cd_start = out.size();
    for (size_t i = 0; i < members.size(); ++i) {
        const ZipMember& m = members[i];
        const Entry& e = entries[i];
        const bool big = e.size >= 0xffffffffull || e.offset >= 0xffffffffull;
        wr32(out, 0x02014b50);
        wr16(out, big ? 45 : 20);            // version made by
        wr16(out, big ? 45 : 20);            // version needed
        wr16(out, 0);
        wr16(out, 0);
        wr16(out, 0);
        wr16(out, 0);
        wr32(out, e.crc);
        wr32(out, big ? 0xffffffffu : static_cast<uint32_t>(e.size));
        wr32(out, big ? 0xffffffffu : static_cast<uint32_t>(e.size));
        wr16(out, static_cast<uint16_t>(m.name.size()));
        wr16(out, big ? 28 : 0);
        wr16(out, 0);                        // comment length
        wr16(out, 0);                        // disk number
        wr16(out, 0);                        // internal attributes
        wr32(out, 0);                        // external attributes
        wr32(out, big ? 0xffffffffu : static_cast<uint32_t>(e.offset));
        out.insert(out.end(), m.name.begin(), m.name.end());
        if (big) {
            wr16(out, 0x0001);
            wr16(out, 24);
            wr64(out, e.size);
            wr64(out, e.size);
            wr64(out, e.offset);
        }
    }
    const uint64_t cd_size = out.size() - cd_start;

    const bool big = cd_start >= 0xffffffffull || members.size() >= 0xffff;
    if (big) {
        const uint64_t z64 = out.size();
        wr32(out, 0x06064b50);
        wr64(out, 44);
        wr16(out, 45);
        wr16(out, 45);
        wr32(out, 0);
        wr32(out, 0);
        wr64(out, members.size());
        wr64(out, members.size());
        wr64(out, cd_size);
        wr64(out, cd_start);
        wr32(out, 0x07064b50);
        wr32(out, 0);
        wr64(out, z64);
        wr32(out, 1);
    }
    wr32(out, 0x06054b50);
    wr16(out, 0);
    wr16(out, 0);
    wr16(out, big ? 0xffff : static_cast<uint16_t>(members.size()));
    wr16(out, big ? 0xffff : static_cast<uint16_t>(members.size()));
    wr32(out, big ? 0xffffffffu : static_cast<uint32_t>(cd_size));
    wr32(out, big ? 0xffffffffu : static_cast<uint32_t>(cd_start));
    wr16(out, 0);
    return out;
}

}  // namespace dlcflat
