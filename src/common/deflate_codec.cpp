// src/common/deflate_codec.cpp
#include "common/deflate_codec.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace ps2::common {

namespace {

inline constexpr uint16_t kLenBase[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};

inline constexpr uint8_t kLenExtra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};

inline constexpr uint16_t kDistBase[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};

inline constexpr uint8_t kDistExtra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};

inline constexpr uint8_t kCodeLenOrder[19] = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

[[nodiscard]] inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

[[nodiscard]] inline uint32_t read_u32_be(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u)  |
           static_cast<uint32_t>(p[3]);
}

[[nodiscard]] inline uint32_t reverse_bits(uint32_t code, uint32_t bits) noexcept {
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; ++i) {
        r = (r << 1u) | (code & 1u);
        code >>= 1u;
    }
    return r;
}

struct BitReader {
    const uint8_t* data    = nullptr;
    std::size_t    size    = 0u;
    std::size_t    pos     = 0u;
    uint64_t       bit_buf = 0u;
    uint32_t       bit_cnt = 0u;

    inline void fill() noexcept {
        while (bit_cnt <= 56u && pos < size) {
            bit_buf |= static_cast<uint64_t>(data[pos++]) << bit_cnt;
            bit_cnt += 8u;
        }
    }

    [[nodiscard]] inline bool read_bits(uint32_t n, uint32_t& out) noexcept {
        if (n == 0u) {
            out = 0u;
            return true;
        }
        if (bit_cnt < n) {
            fill();
            if (bit_cnt < n) return false;
        }
        out = static_cast<uint32_t>(bit_buf & ((1ULL << n) - 1ULL));
        bit_buf >>= n;
        bit_cnt -= n;
        return true;
    }

    inline void align_byte() noexcept {
        const uint32_t drop = bit_cnt & 7u;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }

    [[nodiscard]] inline bool read_aligned_bytes(uint8_t* dst, std::size_t n) noexcept {
        align_byte();
        while (n > 0u && bit_cnt >= 8u) {
            *dst++ = static_cast<uint8_t>(bit_buf & 0xFFu);
            bit_buf >>= 8u;
            bit_cnt -= 8u;
            --n;
        }
        if (n > size - pos) return false;
        if (n > 0u) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }

    [[nodiscard]] inline std::size_t aligned_byte_pos() noexcept {
        align_byte();
        const std::size_t buffered = static_cast<std::size_t>(bit_cnt >> 3u);
        bit_buf = 0u;
        bit_cnt = 0u;
        pos -= buffered;
        return pos;
    }
};

// SOTA Fast Huffman Table: 9-bit single-load lookup for <= 9-bit codes + canonical slow path (10..15 bits)
struct FastHuffman {
    static constexpr uint32_t kMaxBits  = 15u;
    static constexpr uint32_t kFastBits = 9u;
    static constexpr uint32_t kFastSize = 1u << kFastBits;
    static constexpr uint32_t kFastMask = kFastSize - 1u;

    // Fast entry packing: bits [0..3] = code bit length (0 = invalid / > kFastBits), bits [4..15] = symbol
    std::array<uint16_t, kFastSize>     fast{};
    std::array<uint16_t, kMaxBits + 1u> counts{};
    std::array<uint16_t, 320u>          symbols{};
    uint32_t                            max_bits = 0u;
    bool                                empty    = true;

    [[nodiscard]] bool build(const uint8_t* lengths, std::size_t count, bool allow_empty) noexcept {
        fast.fill(0u);
        counts.fill(0u);
        max_bits = 0u;
        std::size_t nonzero = 0u;

        for (std::size_t i = 0u; i < count; ++i) {
            const uint8_t l = lengths[i];
            if (l > kMaxBits) return false;
            if (l > 0u) {
                ++counts[l];
                if (l > max_bits) max_bits = l;
                ++nonzero;
            }
        }
        if (nonzero == 0u) {
            empty = true;
            return allow_empty;
        }
        empty = false;

        // Validate Kraft inequality (reject oversubscribed trees; allow 1-code trees)
        int32_t left = 1;
        for (uint32_t len = 1u; len <= kMaxBits; ++len) {
            left <<= 1;
            left -= static_cast<int32_t>(counts[len]);
            if (left < 0) return false;
        }
        if (left > 0 && !(nonzero == 1u && max_bits == 1u)) {
            return false;
        }

        std::array<uint16_t, kMaxBits + 1u> offsets{};
        std::array<uint32_t, kMaxBits + 1u> next_code{};
        uint16_t sum = 0u;
        uint32_t code = 0u;
        for (uint32_t len = 1u; len <= kMaxBits; ++len) {
            offsets[len] = sum;
            sum = static_cast<uint16_t>(sum + counts[len]);
            code = (code + counts[len - 1u]) << 1u;
            next_code[len] = code;
        }

        for (std::size_t sym = 0u; sym < count; ++sym) {
            const uint8_t l = lengths[sym];
            if (l > 0u) {
                symbols[offsets[l]++] = static_cast<uint16_t>(sym);
                const uint32_t c = next_code[l]++;
                if (l <= kFastBits) {
                    const uint32_t rev = reverse_bits(c, l);
                    const uint16_t entry = static_cast<uint16_t>((static_cast<uint32_t>(sym) << 4u) | l);
                    const uint32_t step = 1u << l;
                    for (uint32_t idx = rev; idx < kFastSize; idx += step) {
                        fast[idx] = entry;
                    }
                }
            }
        }
        return true;
    }

    [[nodiscard]] inline bool decode(BitReader& br, uint16_t& out_sym) const noexcept {
        if (empty) return false;
        if (br.bit_cnt < kFastBits) {
            br.fill();
        }
        const uint16_t fe = fast[static_cast<std::size_t>(br.bit_buf & kFastMask)];
        const uint32_t flen = static_cast<uint32_t>(fe & 0x0Fu);
        if (flen != 0u && br.bit_cnt >= flen) {
            br.bit_buf >>= flen;
            br.bit_cnt -= flen;
            out_sym = static_cast<uint16_t>(fe >> 4u);
            return true;
        }

        // Slow canonical fallback (codes 10..15 bits or short end-of-stream)
        int32_t code  = 0;
        int32_t first = 0;
        int32_t index = 0;
        for (uint32_t len = 1u; len <= max_bits; ++len) {
            uint32_t bit = 0u;
            if (!br.read_bits(1u, bit)) return false;
            code |= static_cast<int32_t>(bit);
            const int32_t c = static_cast<int32_t>(counts[len]);
            if (code - c < first) {
                out_sym = symbols[static_cast<std::size_t>(index + (code - first))];
                return true;
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        return false;
    }
};

struct FixedTables {
    FastHuffman lit{};
    FastHuffman dist{};

    FixedTables() noexcept {
        std::array<uint8_t, 288> ll{};
        for (std::size_t i = 0u; i <= 143u; ++i) ll[i] = 8u;
        for (std::size_t i = 144u; i <= 255u; ++i) ll[i] = 9u;
        for (std::size_t i = 256u; i <= 279u; ++i) ll[i] = 7u;
        for (std::size_t i = 280u; i <= 287u; ++i) ll[i] = 8u;
        std::array<uint8_t, 32> dl{};
        dl.fill(5u);
        (void)lit.build(ll.data(), ll.size(), false);
        (void)dist.build(dl.data(), dl.size(), false);
    }
};

[[nodiscard]] const FixedTables& get_fixed_tables() noexcept {
    static const FixedTables kTables{};
    return kTables;
}

template <typename OutputSink>
[[nodiscard]] bool inflate_core(
    BitReader&   br,
    OutputSink&  sink) noexcept
{
    const FixedTables& fixed = get_fixed_tables();

    uint32_t bfinal = 0u;
    do {
        uint32_t btype = 0u;
        if (!br.read_bits(1u, bfinal) || !br.read_bits(2u, btype)) {
            return false;
        }
        if (btype == 0u) {
            uint8_t hdr[4]{};
            if (!br.read_aligned_bytes(hdr, 4u)) return false;
            const uint16_t len  = read_u16_le(hdr);
            const uint16_t nlen = read_u16_le(hdr + 2u);
            if (static_cast<uint16_t>(len ^ 0xFFFFu) != nlen) return false;
            uint8_t* dst = sink.reserve_for_write(len);
            if (dst == nullptr) return false;
            if (len > 0u && !br.read_aligned_bytes(dst, len)) return false;
            sink.commit_write(len);
        } else if (btype == 1u || btype == 2u) {
            FastHuffman dyn_lit{};
            FastHuffman dyn_dist{};
            const FastHuffman* lit_tree  = &fixed.lit;
            const FastHuffman* dist_tree = &fixed.dist;

            if (btype == 2u) {
                uint32_t hlit = 0u, hdist = 0u, hclen = 0u;
                if (!br.read_bits(5u, hlit) || !br.read_bits(5u, hdist) || !br.read_bits(4u, hclen)) {
                    return false;
                }
                hlit  += 257u;
                hdist += 1u;
                hclen += 4u;
                if (hlit > 286u || hdist > 30u) return false;

                std::array<uint8_t, 19> cl_lens{};
                for (uint32_t i = 0u; i < hclen; ++i) {
                    uint32_t v = 0u;
                    if (!br.read_bits(3u, v)) return false;
                    cl_lens[kCodeLenOrder[i]] = static_cast<uint8_t>(v);
                }
                FastHuffman cl_tree{};
                if (!cl_tree.build(cl_lens.data(), cl_lens.size(), false)) return false;

                const std::size_t total_lens = static_cast<std::size_t>(hlit) + hdist;
                std::array<uint8_t, 320> lens{};
                std::size_t idx = 0u;
                while (idx < total_lens) {
                    uint16_t sym = 0u;
                    if (!cl_tree.decode(br, sym)) return false;
                    if (sym < 16u) {
                        lens[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16u) {
                        if (idx == 0u) return false;
                        uint32_t extra = 0u;
                        if (!br.read_bits(2u, extra)) return false;
                        const std::size_t rep = 3u + extra;
                        if (idx + rep > total_lens) return false;
                        const uint8_t prev = lens[idx - 1u];
                        for (std::size_t r = 0u; r < rep; ++r) lens[idx++] = prev;
                    } else if (sym == 17u) {
                        uint32_t extra = 0u;
                        if (!br.read_bits(3u, extra)) return false;
                        const std::size_t rep = 3u + extra;
                        if (idx + rep > total_lens) return false;
                        for (std::size_t r = 0u; r < rep; ++r) lens[idx++] = 0u;
                    } else if (sym == 18u) {
                        uint32_t extra = 0u;
                        if (!br.read_bits(7u, extra)) return false;
                        const std::size_t rep = 11u + extra;
                        if (idx + rep > total_lens) return false;
                        for (std::size_t r = 0u; r < rep; ++r) lens[idx++] = 0u;
                    } else {
                        return false;
                    }
                }
                if (!dyn_lit.build(lens.data(), hlit, false)) return false;
                if (!dyn_dist.build(lens.data() + hlit, hdist, true)) return false;
                lit_tree  = &dyn_lit;
                dist_tree = &dyn_dist;
            }

            for (;;) {
                uint16_t sym = 0u;
                if (!lit_tree->decode(br, sym)) return false;
                if (sym < 256u) {
                    if (!sink.push_byte(static_cast<uint8_t>(sym))) return false;
                } else if (sym == 256u) {
                    break;
                } else if (sym <= 285u) {
                    const uint32_t li = static_cast<uint32_t>(sym - 257u);
                    uint32_t lextra = 0u;
                    if (kLenExtra[li] > 0u && !br.read_bits(kLenExtra[li], lextra)) return false;
                    const std::size_t match_len = static_cast<std::size_t>(kLenBase[li]) + lextra;

                    uint16_t dsym = 0u;
                    if (!dist_tree->decode(br, dsym) || dsym >= 30u) return false;
                    uint32_t dextra = 0u;
                    if (kDistExtra[dsym] > 0u && !br.read_bits(kDistExtra[dsym], dextra)) return false;
                    const std::size_t dist = static_cast<std::size_t>(kDistBase[dsym]) + dextra;

                    if (!sink.copy_match(dist, match_len)) return false;
                } else {
                    return false;
                }
            }
        } else {
            return false; // btype == 3 is reserved/invalid
        }
    } while (bfinal == 0u);

    return true;
}

struct FixedBufSink {
    uint8_t*    dst      = nullptr;
    std::size_t capacity = 0u;
    std::size_t written  = 0u;

    [[nodiscard]] inline uint8_t* reserve_for_write(std::size_t n) noexcept {
        if (n > capacity - written) return nullptr;
        return dst + written;
    }

    inline void commit_write(std::size_t n) noexcept {
        written += n;
    }

    [[nodiscard]] inline bool push_byte(uint8_t b) noexcept {
        if (written >= capacity) return false;
        dst[written++] = b;
        return true;
    }

    [[nodiscard]] inline bool copy_match(std::size_t dist, std::size_t len) noexcept {
        if (dist == 0u || dist > written || len > capacity - written) return false;
        uint8_t* out = dst + written;
        const uint8_t* src = out - dist;
        if (dist == 1u) {
            std::memset(out, src[0], len);
        } else if (dist >= len) {
            std::memcpy(out, src, len);
        } else {
            for (std::size_t i = 0u; i < len; ++i) {
                out[i] = src[i];
            }
        }
        written += len;
        return true;
    }
};

struct VectorSink {
    std::vector<uint8_t>& vec;
    std::size_t           max_bytes = 0u;

    [[nodiscard]] inline uint8_t* reserve_for_write(std::size_t n) noexcept {
        if (n > max_bytes - vec.size()) return nullptr;
        const std::size_t old_sz = vec.size();
        vec.resize(old_sz + n);
        return vec.data() + old_sz;
    }

    inline void commit_write(std::size_t /*n*/) noexcept {}

    [[nodiscard]] inline bool push_byte(uint8_t b) noexcept {
        if (vec.size() >= max_bytes) return false;
        vec.push_back(b);
        return true;
    }

    [[nodiscard]] inline bool copy_match(std::size_t dist, std::size_t len) noexcept {
        const std::size_t cur = vec.size();
        if (dist == 0u || dist > cur || len > max_bytes - cur) return false;
        vec.resize(cur + len);
        uint8_t* out = vec.data() + cur;
        const uint8_t* src = out - dist;
        if (dist == 1u) {
            std::memset(out, src[0], len);
        } else if (dist >= len) {
            std::memcpy(out, src, len);
        } else {
            for (std::size_t i = 0u; i < len; ++i) {
                out[i] = src[i];
            }
        }
        return true;
    }
};

// Bit writer for RFC 1951 Fixed Huffman / Stored compression
struct BitWriter {
    std::vector<uint8_t> out{};
    uint64_t             bit_buf = 0u;
    uint32_t             bit_cnt = 0u;

    inline void write_bits(uint32_t val, uint32_t n) {
        bit_buf |= static_cast<uint64_t>(val) << bit_cnt;
        bit_cnt += n;
        while (bit_cnt >= 8u) {
            out.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf >>= 8u;
            bit_cnt -= 8u;
        }
    }

    inline void flush() {
        if (bit_cnt > 0u) {
            out.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf = 0u;
            bit_cnt = 0u;
        }
    }
};

struct FixedEncodeTables {
    std::array<uint16_t, 288> lit_code{};
    std::array<uint8_t,  288> lit_bits{};
    std::array<uint16_t, 30>  dist_code{};

    FixedEncodeTables() noexcept {
        for (uint32_t i = 0u; i <= 143u; ++i) {
            lit_code[i] = static_cast<uint16_t>(reverse_bits(0x30u + i, 8u));
            lit_bits[i] = 8u;
        }
        for (uint32_t i = 144u; i <= 255u; ++i) {
            lit_code[i] = static_cast<uint16_t>(reverse_bits(0x190u + (i - 144u), 9u));
            lit_bits[i] = 9u;
        }
        for (uint32_t i = 256u; i <= 279u; ++i) {
            lit_code[i] = static_cast<uint16_t>(reverse_bits(i - 256u, 7u));
            lit_bits[i] = 7u;
        }
        for (uint32_t i = 280u; i <= 287u; ++i) {
            lit_code[i] = static_cast<uint16_t>(reverse_bits(0xC0u + (i - 280u), 8u));
            lit_bits[i] = 8u;
        }
        for (uint32_t i = 0u; i < 30u; ++i) {
            dist_code[i] = static_cast<uint16_t>(reverse_bits(i, 5u));
        }
    }
};

[[nodiscard]] const FixedEncodeTables& get_fixed_encode_tables() noexcept {
    static const FixedEncodeTables kEnc{};
    return kEnc;
}

[[nodiscard]] inline uint32_t lz77_hash3(const uint8_t* p) noexcept {
    const uint32_t v = static_cast<uint32_t>(p[0]) |
                       (static_cast<uint32_t>(p[1]) << 8u) |
                       (static_cast<uint32_t>(p[2]) << 16u);
    return ((v * 0x1E35A7BDu) >> 17u) & 0x7FFFu; // 15-bit hash (32768 buckets)
}

void emit_stored_blocks(const uint8_t* src, std::size_t src_len, std::vector<uint8_t>& out) {
    out.clear();
    if (src_len == 0u) {
        out = {0x01u, 0x00u, 0x00u, 0xFFu, 0xFFu};
        return;
    }
    const std::size_t blocks = (src_len + 65534u) / 65535u;
    out.reserve(src_len + blocks * 5u);
    std::size_t pos = 0u;
    while (pos < src_len) {
        const std::size_t chunk = std::min<std::size_t>(src_len - pos, 65535u);
        const bool is_final = (pos + chunk == src_len);
        out.push_back(is_final ? 0x01u : 0x00u);
        const uint16_t len  = static_cast<uint16_t>(chunk);
        const uint16_t nlen = static_cast<uint16_t>(~len);
        out.push_back(static_cast<uint8_t>(len & 0xFFu));
        out.push_back(static_cast<uint8_t>(len >> 8u));
        out.push_back(static_cast<uint8_t>(nlen & 0xFFu));
        out.push_back(static_cast<uint8_t>(nlen >> 8u));
        out.insert(out.end(), src + pos, src + pos + chunk);
        pos += chunk;
    }
}

} // namespace

uint32_t compute_crc32(const uint8_t* data, std::size_t len, uint32_t seed) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = seed;
    for (std::size_t i = 0u; i < len; ++i) {
        c = kTable[(c ^ data[i]) & 0xFFu] ^ (c >> 8u);
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t compute_adler32(const uint8_t* data, std::size_t len) noexcept {
    constexpr uint32_t kMod = 65521u;
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    std::size_t i = 0u;
    while (i < len) {
        const std::size_t chunk = std::min<std::size_t>(len - i, 5552u);
        for (std::size_t j = 0u; j < chunk; ++j) {
            s1 += data[i + j];
            s2 += s1;
        }
        s1 %= kMod;
        s2 %= kMod;
        i += chunk;
    }
    return (s2 << 16u) | s1;
}

bool inflate_raw_deflate_into(
    const uint8_t* src,
    std::size_t    src_len,
    uint8_t*       dst,
    std::size_t    dst_capacity,
    std::size_t&   out_written) noexcept
{
    out_written = 0u;
    if (src == nullptr || src_len == 0u) return false;
    if (dst == nullptr && dst_capacity > 0u) return false;

    BitReader br{};
    br.data = src;
    br.size = src_len;

    FixedBufSink sink{dst, dst_capacity, 0u};
    if (!inflate_core(br, sink)) return false;
    out_written = sink.written;
    return true;
}

bool inflate_raw_deflate(
    const uint8_t*        src,
    std::size_t           src_len,
    std::vector<uint8_t>& out,
    std::size_t           max_out_bytes)
{
    out.clear();
    if (src == nullptr || src_len == 0u) return false;

    BitReader br{};
    br.data = src;
    br.size = src_len;

    VectorSink sink{out, max_out_bytes};
    if (!inflate_core(br, sink)) {
        out.clear();
        return false;
    }
    return true;
}

bool inflate_zlib(
    const uint8_t*        src,
    std::size_t           src_len,
    std::vector<uint8_t>& out,
    std::size_t           max_out_bytes)
{
    out.clear();
    if (src == nullptr || src_len < 6u) return false;

    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u) return false;
    if ((cmf >> 4u) > 7u) return false;
    if (((static_cast<uint32_t>(cmf) << 8u) | flg) % 31u != 0u) return false;
    if ((flg & 0x20u) != 0u) return false; // preset dict unsupported

    BitReader br{};
    br.data = src + 2u;
    br.size = src_len - 6u;

    VectorSink sink{out, max_out_bytes};
    if (!inflate_core(br, sink)) {
        out.clear();
        return false;
    }

    const std::size_t deflate_consumed = br.aligned_byte_pos();
    if (2u + deflate_consumed + 4u != src_len) {
        out.clear();
        return false;
    }

    const uint32_t expected_adler = read_u32_be(src + 2u + deflate_consumed);
    const uint32_t actual_adler   = compute_adler32(out.data(), out.size());
    if (expected_adler != actual_adler) {
        out.clear();
        return false;
    }
    return true;
}

std::vector<uint8_t> deflate_compress_raw(const uint8_t* src, std::size_t src_len) {
    if (src == nullptr || src_len == 0u) {
        // Valid empty BFINAL=1, BTYPE=1 (Fixed Huffman), single EOB symbol (256 -> 7 zero bits)
        return {0x03u, 0x00u};
    }

    const FixedEncodeTables& enc = get_fixed_encode_tables();
    BitWriter bw{};
    bw.out.reserve(src_len / 2u + 32u);

    // Single BFINAL=1, BTYPE=1 (Fixed Huffman) block
    bw.write_bits(1u, 1u);
    bw.write_bits(1u, 2u);

    constexpr std::size_t kWindowSize  = 32768u;
    constexpr std::size_t kWindowMask  = kWindowSize - 1u;
    constexpr std::size_t kHashSize    = 32768u;
    constexpr uint32_t    kInvalidPos  = 0xFFFFFFFFu;
    constexpr uint32_t    kMaxChain    = 32u;

    std::vector<uint32_t> head(kHashSize, kInvalidPos);
    std::vector<uint32_t> prev(kWindowSize, kInvalidPos);

    auto insert_hash = [&](std::size_t pos) noexcept {
        if (pos + 2u < src_len) {
            const uint32_t h = lz77_hash3(src + pos);
            prev[pos & kWindowMask] = head[h];
            head[h] = static_cast<uint32_t>(pos);
        }
    };

    std::size_t pos = 0u;
    while (pos < src_len) {
        std::size_t best_len  = 0u;
        std::size_t best_dist = 0u;

        if (pos + 2u < src_len) {
            const uint32_t h = lz77_hash3(src + pos);
            uint32_t cand = head[h];
            prev[pos & kWindowMask] = cand;
            head[h] = static_cast<uint32_t>(pos);

            const std::size_t max_len = std::min<std::size_t>(258u, src_len - pos);
            uint32_t chain = kMaxChain;
            while (cand != kInvalidPos && chain-- > 0u) {
                if (pos <= cand) break;
                const std::size_t dist = pos - cand;
                if (dist > kWindowSize) break;

                if (src[cand + best_len] == src[pos + best_len] &&
                    src[cand] == src[pos] && src[cand + 1u] == src[pos + 1u] && src[cand + 2u] == src[pos + 2u]) {
                    std::size_t len = 3u;
                    while (len < max_len && src[cand + len] == src[pos + len]) {
                        ++len;
                    }
                    if (len > best_len) {
                        best_len  = len;
                        best_dist = dist;
                        if (best_len == max_len) break;
                    }
                }
                const uint32_t next_cand = prev[cand & kWindowMask];
                if (next_cand >= cand) break;
                cand = next_cand;
            }
        }

        if (best_len >= 3u) {
            // Find length code (0..28 -> symbols 257..285)
            uint32_t li = 28u;
            if (best_len < 258u) {
                for (uint32_t i = 0u; i < 28u; ++i) {
                    if (best_len < kLenBase[i + 1u]) {
                        li = i;
                        break;
                    }
                }
            }
            const uint32_t lsym = 257u + li;
            bw.write_bits(enc.lit_code[lsym], enc.lit_bits[lsym]);
            if (kLenExtra[li] > 0u) {
                bw.write_bits(static_cast<uint32_t>(best_len - kLenBase[li]), kLenExtra[li]);
            }

            // Find distance code (0..29)
            uint32_t di = 29u;
            for (uint32_t i = 0u; i < 29u; ++i) {
                if (best_dist < kDistBase[i + 1u]) {
                    di = i;
                    break;
                }
            }
            bw.write_bits(enc.dist_code[di], 5u);
            if (kDistExtra[di] > 0u) {
                bw.write_bits(static_cast<uint32_t>(best_dist - kDistBase[di]), kDistExtra[di]);
            }

            // Update hash chain for skipped interior positions (up to 16 steps to keep fast on long RLE)
            const std::size_t hash_steps = std::min<std::size_t>(best_len, 16u);
            for (std::size_t k = 1u; k < hash_steps; ++k) {
                insert_hash(pos + k);
            }
            pos += best_len;
        } else {
            const uint8_t lit = src[pos];
            bw.write_bits(enc.lit_code[lit], enc.lit_bits[lit]);
            ++pos;
        }
    }

    // End-of-block symbol 256
    bw.write_bits(enc.lit_code[256u], enc.lit_bits[256u]);
    bw.flush();

    // If incompressible data expanded beyond Stored-block size, emit Stored blocks instead
    const std::size_t stored_size = src_len + ((src_len + 65534u) / 65535u) * 5u;
    if (bw.out.size() > stored_size) {
        std::vector<uint8_t> stored{};
        emit_stored_blocks(src, src_len, stored);
        return stored;
    }

    return bw.out;
}

std::vector<uint8_t> zlib_compress(const uint8_t* src, std::size_t src_len) {
    std::vector<uint8_t> raw = deflate_compress_raw(src, src_len);
    std::vector<uint8_t> out{};
    out.reserve(2u + raw.size() + 4u);
    // CMF=0x78 (DEFLATE, 32K window), FLG=0x9C (default level, 0x789C % 31 == 0)
    out.push_back(0x78u);
    out.push_back(0x9Cu);
    out.insert(out.end(), raw.begin(), raw.end());
    const uint32_t adler = (src != nullptr && src_len > 0u) ? compute_adler32(src, src_len) : 1u;
    out.push_back(static_cast<uint8_t>((adler >> 24u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((adler >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((adler >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>(adler & 0xFFu));
    return out;
}

} // namespace ps2::common
