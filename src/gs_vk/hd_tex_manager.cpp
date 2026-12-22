// src/gs_vk/hd_tex_manager.cpp
#include "gs_vk/hd_tex_manager.hpp"

#include "common/xxh3_64.hpp"
#include "gs_vk/gs_texture_key.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ps2::gs_vk {

namespace {

inline constexpr uint32_t kMaxHdDim       = 8192u;
inline constexpr std::size_t kMaxFileSize = 256u * 1024u * 1024u; // 256 MiB safety cap

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint16_t read_u16_be(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint32_t>(p[0]) << 8u) | static_cast<uint32_t>(p[1]));
}

inline uint32_t read_u32_be(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

inline std::string_view trim_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1u);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1u);
    }
    return s;
}

inline std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

inline bool parse_u64_hex(std::string_view s, uint64_t& out) noexcept {
    s = trim_ws(s);
    if (s.size() >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s.remove_prefix(2u);
    }
    if (s.empty() || s.size() > 16u) return false;
    uint64_t v = 0u;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v, 16);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

inline bool parse_u32_auto(std::string_view s, uint32_t& out) noexcept {
    s = trim_ws(s);
    if (s.empty()) return false;
    int base = 10;
    if (s.size() >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s.remove_prefix(2u);
        base = 16;
    }
    if (s.empty()) return false;
    uint32_t v = 0u;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v, base);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

inline bool parse_psm_field(std::string_view s, uint32_t& out) noexcept {
    if (parse_u32_auto(s, out)) return true;
    const std::string low = to_lower_ascii(trim_ws(s));
    if (low == "psmct32") { out = 0x00u; return true; }
    if (low == "psmct24") { out = 0x01u; return true; }
    if (low == "psmct16") { out = 0x02u; return true; }
    if (low == "psmct16s") { out = 0x0Au; return true; }
    if (low == "psmt8") { out = 0x13u; return true; }
    if (low == "psmt4") { out = 0x14u; return true; }
    if (low == "psmt8h") { out = 0x1Bu; return true; }
    if (low == "psmt4hl") { out = 0x24u; return true; }
    if (low == "psmt4hh") { out = 0x2Cu; return true; }
    if (low == "psmz32") { out = 0x30u; return true; }
    if (low == "psmz24") { out = 0x31u; return true; }
    if (low == "psmz16") { out = 0x32u; return true; }
    if (low == "psmz16s") { out = 0x3Au; return true; }
    return false;
}

inline HdTexFormat parse_format_field(std::string_view s) {
    const std::string low = to_lower_ascii(trim_ws(s));
    if (low == "bc7" || low == "dds" || low == "dds_bc7" || low == "bc7_unorm" || low == "dds-bc7") {
        return HdTexFormat::DdsBc7;
    }
    if (low == "png" || low == "png_rgba8" || low == "rgba8" || low == "png-rgba8") {
        return HdTexFormat::PngRgba8;
    }
    return HdTexFormat::Unknown;
}

inline bool parse_alpha_mode_field(std::string_view s, HdAlphaMode& out) {
    const std::string low = to_lower_ascii(trim_ws(s));
    if (low == "ps2_128" || low == "ps2" || low == "ps2-128") {
        out = HdAlphaMode::Ps2_128;
        return true;
    }
    if (low == "full_255" || low == "full" || low == "unorm8" || low == "full-255") {
        out = HdAlphaMode::Full_255;
        return true;
    }
    return false;
}

inline bool parse_float_field(std::string_view s, float& out) {
    const std::string low = to_lower_ascii(trim_ws(s));
    if (low == "left") { out = 0.0f; return true; }
    if (low == "center" || low == "centre") { out = 0.5f; return true; }
    if (low == "right") { out = 1.0f; return true; }
    if (low.empty()) return false;
    char* endp = nullptr;
    const float v = std::strtof(low.c_str(), &endp);
    if (endp == low.c_str() || *endp != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool read_file_bytes(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    std::error_code ec;
    const auto fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz == 0u || fsz > kMaxFileSize) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    out.resize(static_cast<std::size_t>(fsz));
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return ifs.gcount() == static_cast<std::streamsize>(out.size());
}

inline bool path_has_symlink_or_reparse(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(p, ec);
    if (ec || std::filesystem::is_symlink(st)) {
        return true;
    }
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
        return true;
    }
#endif
    return false;
}

// ============================================================================
// IEEE CRC-32 & Adler-32 (RFC 1950 / PNG Spec)
// ============================================================================

inline uint32_t compute_crc32(const uint8_t* data, std::size_t len, uint32_t seed = 0xFFFFFFFFu) noexcept {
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

inline uint32_t compute_adler32(const uint8_t* data, std::size_t len) noexcept {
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

// ============================================================================
// Pure C++20 RFC 1950/1951 Zlib + DEFLATE Inflater
// ============================================================================

struct DeflateBitReader {
    const uint8_t* data    = nullptr;
    std::size_t    size    = 0u;
    std::size_t    pos     = 0u;
    uint64_t       bit_buf = 0u;
    uint32_t       bit_cnt = 0u;

    void fill() noexcept {
        while (bit_cnt <= 56u && pos < size) {
            bit_buf |= static_cast<uint64_t>(data[pos++]) << bit_cnt;
            bit_cnt += 8u;
        }
    }

    [[nodiscard]] bool read_bits(uint32_t n, uint32_t& out) noexcept {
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

    void align_byte() noexcept {
        const uint32_t drop = bit_cnt & 7u;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }

    [[nodiscard]] bool read_aligned_bytes(uint8_t* dst, std::size_t n) noexcept {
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

    [[nodiscard]] std::size_t byte_pos_after_align() noexcept {
        align_byte();
        const std::size_t buffered_bytes = static_cast<std::size_t>(bit_cnt >> 3u);
        bit_buf = 0u;
        bit_cnt = 0u;
        pos -= buffered_bytes;
        return pos;
    }
};

struct CanonicalHuffman {
    static constexpr uint32_t kMaxBits = 15u;
    std::array<uint16_t, kMaxBits + 1u> counts{};
    std::array<uint16_t, 320u>          symbols{};
    uint32_t                            max_bits = 0u;
    bool                                empty    = true;

    [[nodiscard]] bool build(const uint8_t* lengths, std::size_t count, bool allow_empty) noexcept {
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
            // Incomplete tree with >1 symbols is invalid in DEFLATE
            return false;
        }

        std::array<uint16_t, kMaxBits + 1u> offsets{};
        uint16_t sum = 0u;
        for (uint32_t len = 1u; len <= kMaxBits; ++len) {
            offsets[len] = sum;
            sum = static_cast<uint16_t>(sum + counts[len]);
        }
        for (std::size_t sym = 0u; sym < count; ++sym) {
            const uint8_t l = lengths[sym];
            if (l > 0u) {
                symbols[offsets[l]++] = static_cast<uint16_t>(sym);
            }
        }
        return true;
    }

    [[nodiscard]] bool decode(DeflateBitReader& br, uint16_t& out_sym) const noexcept {
        if (empty) return false;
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

[[nodiscard]] bool inflate_zlib(
    const uint8_t* src, std::size_t src_len,
    std::size_t expected_out_size,
    std::vector<uint8_t>& out,
    std::string* out_err)
{
    auto fail = [&](const char* msg) {
        if (out_err) *out_err = msg;
        return false;
    };
    if (src == nullptr || src_len < 6u) return fail("zlib stream too short");

    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u) return fail("unsupported zlib compression method");
    if ((cmf >> 4u) > 7u) return fail("invalid zlib window size");
    if (((static_cast<uint32_t>(cmf) << 8u) | flg) % 31u != 0u) return fail("invalid zlib header checksum");
    if ((flg & 0x20u) != 0u) return fail("preset zlib dictionary not allowed in PNG");

    DeflateBitReader br{};
    br.data = src + 2u;
    br.size = src_len - 6u; // reserve 4-byte Adler-32 trailer

    out.clear();
    out.reserve(expected_out_size);

    static constexpr uint16_t kLenBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr uint16_t kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr uint8_t kCodeLenOrder[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    CanonicalHuffman fixed_lit{};
    CanonicalHuffman fixed_dist{};
    {
        std::array<uint8_t, 288> ll{};
        for (std::size_t i = 0u; i <= 143u; ++i) ll[i] = 8u;
        for (std::size_t i = 144u; i <= 255u; ++i) ll[i] = 9u;
        for (std::size_t i = 256u; i <= 279u; ++i) ll[i] = 7u;
        for (std::size_t i = 280u; i <= 287u; ++i) ll[i] = 8u;
        std::array<uint8_t, 32> dl{};
        dl.fill(5u);
        (void)fixed_lit.build(ll.data(), ll.size(), false);
        (void)fixed_dist.build(dl.data(), dl.size(), false);
    }

    uint32_t bfinal = 0u;
    do {
        uint32_t btype = 0u;
        if (!br.read_bits(1u, bfinal) || !br.read_bits(2u, btype)) {
            return fail("truncated DEFLATE block header");
        }
        if (btype == 0u) {
            uint8_t hdr[4]{};
            if (!br.read_aligned_bytes(hdr, 4u)) return fail("truncated stored DEFLATE block");
            const uint16_t len  = read_u16_le(hdr);
            const uint16_t nlen = read_u16_le(hdr + 2u);
            if (static_cast<uint16_t>(len ^ 0xFFFFu) != nlen) return fail("corrupt stored DEFLATE LEN/NLEN");
            if (out.size() + len > expected_out_size) return fail("DEFLATE output exceeds expected PNG size");
            const std::size_t old_sz = out.size();
            out.resize(old_sz + len);
            if (len > 0u && !br.read_aligned_bytes(out.data() + old_sz, len)) {
                return fail("truncated stored DEFLATE payload");
            }
        } else if (btype == 1u || btype == 2u) {
            CanonicalHuffman dyn_lit{};
            CanonicalHuffman dyn_dist{};
            const CanonicalHuffman* lit_tree  = &fixed_lit;
            const CanonicalHuffman* dist_tree = &fixed_dist;

            if (btype == 2u) {
                uint32_t hlit = 0u, hdist = 0u, hclen = 0u;
                if (!br.read_bits(5u, hlit) || !br.read_bits(5u, hdist) || !br.read_bits(4u, hclen)) {
                    return fail("truncated dynamic Huffman header");
                }
                hlit += 257u;
                hdist += 1u;
                hclen += 4u;
                if (hlit > 286u || hdist > 30u) return fail("invalid HLIT/HDIST in dynamic Huffman block");

                std::array<uint8_t, 19> cl_lens{};
                for (uint32_t i = 0u; i < hclen; ++i) {
                    uint32_t v = 0u;
                    if (!br.read_bits(3u, v)) return fail("truncated code-length table");
                    cl_lens[kCodeLenOrder[i]] = static_cast<uint8_t>(v);
                }
                CanonicalHuffman cl_tree{};
                if (!cl_tree.build(cl_lens.data(), cl_lens.size(), false)) {
                    return fail("invalid code-length Huffman tree");
                }

                const std::size_t total_lens = static_cast<std::size_t>(hlit) + hdist;
                std::array<uint8_t, 320> lens{};
                std::size_t idx = 0u;
                while (idx < total_lens) {
                    uint16_t sym = 0u;
                    if (!cl_tree.decode(br, sym)) return fail("invalid symbol in code-length stream");
                    if (sym < 16u) {
                        lens[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16u) {
                        if (idx == 0u) return fail("DEFLATE repeat code 16 with no previous length");
                        uint32_t extra = 0u;
                        if (!br.read_bits(2u, extra)) return fail("truncated code 16 extra bits");
                        const std::size_t rep = 3u + extra;
                        if (idx + rep > total_lens) return fail("DEFLATE code-length repeat overflow");
                        const uint8_t prev = lens[idx - 1u];
                        for (std::size_t r = 0u; r < rep; ++r) lens[idx++] = prev;
                    } else if (sym == 17u) {
                        uint32_t extra = 0u;
                        if (!br.read_bits(3u, extra)) return fail("truncated code 17 extra bits");
                        const std::size_t rep = 3u + extra;
                        if (idx + rep > total_lens) return fail("DEFLATE code-length zero repeat overflow");
                        for (std::size_t r = 0u; r < rep; ++r) lens[idx++] = 0u;
                    } else if (sym == 18u) {
                        uint32_t extra = 0u;
                        if (!br.read_bits(7u, extra)) return fail("truncated code 18 extra bits");
                        const std::size_t rep = 11u + extra;
                        if (idx + rep > total_lens) return fail("DEFLATE code-length long zero repeat overflow");
                        for (std::size_t r = 0u; r < rep; ++r) lens[idx++] = 0u;
                    } else {
                        return fail("invalid code-length symbol");
                    }
                }
                if (!dyn_lit.build(lens.data(), hlit, false)) return fail("invalid literal/length Huffman tree");
                if (!dyn_dist.build(lens.data() + hlit, hdist, true)) return fail("invalid distance Huffman tree");
                lit_tree  = &dyn_lit;
                dist_tree = &dyn_dist;
            }

            for (;;) {
                uint16_t sym = 0u;
                if (!lit_tree->decode(br, sym)) return fail("failed decoding literal/length symbol");
                if (sym < 256u) {
                    if (out.size() >= expected_out_size) return fail("DEFLATE literal overflow");
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256u) {
                    break;
                } else if (sym <= 285u) {
                    const uint32_t li = static_cast<uint32_t>(sym - 257u);
                    uint32_t lextra = 0u;
                    if (!br.read_bits(kLenExtra[li], lextra)) return fail("truncated length extra bits");
                    const std::size_t match_len = static_cast<std::size_t>(kLenBase[li]) + lextra;

                    uint16_t dsym = 0u;
                    if (!dist_tree->decode(br, dsym) || dsym >= 30u) {
                        return fail("invalid DEFLATE distance symbol");
                    }
                    uint32_t dextra = 0u;
                    if (!br.read_bits(kDistExtra[dsym], dextra)) return fail("truncated distance extra bits");
                    const std::size_t dist = static_cast<std::size_t>(kDistBase[dsym]) + dextra;
                    if (dist == 0u || dist > out.size()) return fail("DEFLATE back-reference out of range");
                    if (out.size() + match_len > expected_out_size) return fail("DEFLATE match exceeds expected PNG size");

                    const std::size_t old_sz = out.size();
                    out.resize(old_sz + match_len);
                    uint8_t* dst_p = out.data() + old_sz;
                    const uint8_t* src_p = dst_p - dist;
                    for (std::size_t k = 0u; k < match_len; ++k) {
                        dst_p[k] = src_p[k];
                    }
                } else {
                    return fail("invalid DEFLATE literal/length code > 285");
                }
            }
        } else {
            return fail("reserved DEFLATE block type 3");
        }
    } while (bfinal == 0u);

    const std::size_t consumed = br.byte_pos_after_align();
    if (consumed > src_len - 6u) return fail("DEFLATE overran zlib trailer");
    const uint32_t expected_adler = read_u32_be(src + 2u + consumed);
    const uint32_t actual_adler   = compute_adler32(out.data(), out.size());
    if (actual_adler != expected_adler) return fail("zlib Adler-32 checksum mismatch");
    if (out.size() != expected_out_size) return fail("inflated PNG scanline size mismatch");
    return true;
}

inline uint8_t paeth_predictor(int a, int b, int c) noexcept {
    const int p  = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

[[nodiscard]] bool unfilter_scanlines(
    const uint8_t* raw, uint32_t w, uint32_t h, uint32_t bpp,
    std::vector<uint8_t>& out_pixels, std::string* out_err)
{
    const std::size_t stride = static_cast<std::size_t>(w) * bpp;
    out_pixels.resize(stride * h);
    for (uint32_t y = 0u; y < h; ++y) {
        const uint8_t* src_row = raw + static_cast<std::size_t>(y) * (stride + 1u);
        const uint8_t  ftype   = src_row[0];
        const uint8_t* in      = src_row + 1u;
        uint8_t*       cur     = out_pixels.data() + static_cast<std::size_t>(y) * stride;
        const uint8_t* prev    = (y > 0u) ? (cur - stride) : nullptr;

        switch (ftype) {
            case 0u: // None
                std::memcpy(cur, in, stride);
                break;
            case 1u: // Sub
                for (std::size_t i = 0u; i < stride; ++i) {
                    const uint8_t a = (i >= bpp) ? cur[i - bpp] : uint8_t{0u};
                    cur[i] = static_cast<uint8_t>(in[i] + a);
                }
                break;
            case 2u: // Up
                for (std::size_t i = 0u; i < stride; ++i) {
                    const uint8_t b = prev ? prev[i] : uint8_t{0u};
                    cur[i] = static_cast<uint8_t>(in[i] + b);
                }
                break;
            case 3u: // Average
                for (std::size_t i = 0u; i < stride; ++i) {
                    const uint32_t a = (i >= bpp) ? cur[i - bpp] : 0u;
                    const uint32_t b = prev ? prev[i] : 0u;
                    cur[i] = static_cast<uint8_t>(in[i] + ((a + b) >> 1u));
                }
                break;
            case 4u: // Paeth
                for (std::size_t i = 0u; i < stride; ++i) {
                    const int a = (i >= bpp) ? cur[i - bpp] : 0;
                    const int b = prev ? prev[i] : 0;
                    const int c = (prev && i >= bpp) ? prev[i - bpp] : 0;
                    cur[i] = static_cast<uint8_t>(in[i] + paeth_predictor(a, b, c));
                }
                break;
            default:
                if (out_err) *out_err = "invalid PNG scanline filter type";
                return false;
        }
    }
    return true;
}

// ============================================================================
// Spec-Compliant CPU BC7 Block Decoder (Modes 0..7, Khronos / D3D11 Spec)
// ============================================================================

struct Bc7BitReader {
    uint64_t lo = 0u;
    uint64_t hi = 0u;
    uint32_t pos = 0u;

    explicit Bc7BitReader(const uint8_t block[16]) noexcept {
        std::memcpy(&lo, block, 8u);
        std::memcpy(&hi, block + 8u, 8u);
    }

    uint32_t read(uint32_t count) noexcept {
        if (count == 0u) return 0u;
        uint32_t val = 0u;
        if (pos < 64u) {
            const uint32_t avail = 64u - pos;
            if (count <= avail) {
                val = static_cast<uint32_t>((lo >> pos) & ((1ULL << count) - 1ULL));
            } else {
                const uint32_t lo_part = static_cast<uint32_t>(lo >> pos);
                const uint32_t rem     = count - avail;
                const uint32_t hi_part = static_cast<uint32_t>(hi & ((1ULL << rem) - 1ULL));
                val = lo_part | (hi_part << avail);
            }
        } else {
            const uint32_t hpos = pos - 64u;
            val = static_cast<uint32_t>((hi >> hpos) & ((1ULL << count) - 1ULL));
        }
        pos += count;
        return val;
    }
};

constexpr uint16_t kBc7PartitionTable2[64] = {
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u,
    0xC800u, 0xFFECu, 0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u,
    0xF710u, 0x008Eu, 0x7100u, 0x08CEu, 0x008Cu, 0x7310u, 0x3100u, 0x8CCEu,
    0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u, 0x718Eu, 0x399Cu,
    0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u,
    0x0272u, 0x04E4u, 0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu,
    0x9336u, 0x9CC6u, 0x817Eu, 0xE718u, 0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u,
};

constexpr uint32_t kBc7PartitionTable3[64] = {
    0xAA685050u, 0x6A5A5040u, 0x5A5A4200u, 0x5450A0A8u, 0xA5A50000u, 0xA0A05050u, 0x5555A0A0u, 0x5A5A5050u,
    0xAA550000u, 0xAA555500u, 0xAAAA5500u, 0x90909090u, 0x94949494u, 0xA4A4A4A4u, 0xA9A59450u, 0x2A0A4250u,
    0xA5945040u, 0x0A425054u, 0xA5A5A500u, 0x55A0A0A0u, 0xA8A85454u, 0x6A6A4040u, 0xA4A45000u, 0x1A1A0500u,
    0x0050A4A4u, 0xAAA59090u, 0x14696914u, 0x69691400u, 0xA08585A0u, 0xAA821414u, 0x50A4A450u, 0x6A5A0200u,
    0xA9A58000u, 0x5090A0A8u, 0xA8A09050u, 0x24242424u, 0x00AA5500u, 0x24924924u, 0x24499224u, 0x50A50A50u,
    0x500AA550u, 0xAAAA4444u, 0x66660000u, 0xA5A0A5A0u, 0x50A050A0u, 0x69286928u, 0x44AAAA44u, 0x66666600u,
    0xAA444444u, 0x54A854A8u, 0x95809580u, 0x96969600u, 0xA85454A8u, 0x80959580u, 0xAA141414u, 0x96960000u,
    0xAAAA1414u, 0xA05050A0u, 0xA0A5A5A0u, 0x96000000u, 0x40804080u, 0xA9A8A9A8u, 0xAAAAAA44u, 0x2A4A5254u,
};

constexpr uint8_t kBc7AnchorIndex2[64] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15,  2,  8,  2,  2,  8,  8, 15,  2,  8,  2,  2,  8,  8,  2,  2,
    15, 15,  6,  8,  2,  8, 15, 15,  2,  8,  2,  2,  2, 15, 15,  6,
     6,  2,  6,  8, 15, 15,  2,  2, 15, 15, 15, 15, 15,  2,  2, 15,
};

constexpr uint8_t kBc7AnchorIndex3A[64] = {
     3,  3, 15, 15,  8,  3, 15, 15,  8,  8,  6,  6,  6,  5,  3,  3,
     3,  3,  8, 15,  3,  3,  6, 10,  5,  8,  8,  6,  8,  5, 15, 15,
     8, 15,  3,  5,  6, 10,  8, 15, 15,  3, 15,  5, 15, 15, 15, 15,
     3, 15,  5,  5,  5,  8,  5, 10,  5, 10,  8, 13, 15, 12,  3,  3,
};

constexpr uint8_t kBc7AnchorIndex3B[64] = {
    15,  8,  8,  3, 15, 15,  3,  8, 15, 15, 15, 15, 15, 15, 15,  8,
    15,  8, 15,  3, 15,  8, 15,  8,  3, 15,  6, 10, 15, 15, 10,  8,
    15,  3, 15, 10, 10,  8,  9, 10,  6, 15,  8, 15,  3,  6,  6,  8,
    15,  3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,  3, 15, 15,  8,
};

struct Bc7ModeInfo {
    uint8_t ns;  // subsets: 1, 2, or 3
    uint8_t pb;  // partition bits
    uint8_t rb;  // rotation bits
    uint8_t isb; // index selection bits
    uint8_t cb;  // color bits
    uint8_t ab;  // alpha bits
    uint8_t epb; // endpoint p-bits (1 per endpoint)
    uint8_t spb; // shared p-bits (1 per subset)
    uint8_t ib;  // primary index bits
    uint8_t ib2; // secondary index bits
};

constexpr Bc7ModeInfo kBc7Modes[8] = {
    {3u, 4u, 0u, 0u, 4u, 0u, 1u, 0u, 3u, 0u}, // Mode 0
    {2u, 6u, 0u, 0u, 6u, 0u, 0u, 1u, 3u, 0u}, // Mode 1
    {3u, 6u, 0u, 0u, 5u, 0u, 0u, 0u, 2u, 0u}, // Mode 2
    {2u, 6u, 0u, 0u, 7u, 0u, 1u, 0u, 2u, 0u}, // Mode 3
    {1u, 0u, 2u, 1u, 5u, 6u, 0u, 0u, 2u, 3u}, // Mode 4
    {1u, 0u, 2u, 0u, 7u, 8u, 0u, 0u, 2u, 2u}, // Mode 5
    {1u, 0u, 0u, 0u, 7u, 7u, 1u, 0u, 4u, 0u}, // Mode 6
    {2u, 6u, 0u, 0u, 5u, 5u, 1u, 0u, 2u, 0u}, // Mode 7
};

constexpr uint8_t kBc7Weights2[4]  = {0, 21, 43, 64};
constexpr uint8_t kBc7Weights3[8]  = {0, 9, 18, 27, 37, 46, 55, 64};
constexpr uint8_t kBc7Weights4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

inline uint8_t bc7_unquantize(uint32_t val, uint32_t bits) noexcept {
    val <<= (8u - bits);
    return static_cast<uint8_t>(val | (val >> bits));
}

inline uint8_t bc7_interp(uint8_t e0, uint8_t e1, uint32_t idx, uint32_t ibits) noexcept {
    uint32_t w = 0u;
    if (ibits == 2u)      w = kBc7Weights2[idx & 3u];
    else if (ibits == 3u) w = kBc7Weights3[idx & 7u];
    else                  w = kBc7Weights4[idx & 15u];
    return static_cast<uint8_t>(((64u - w) * static_cast<uint32_t>(e0) + w * static_cast<uint32_t>(e1) + 32u) >> 6u);
}

// ============================================================================
// Minimal Zero-Dependency TOML Parser for pack.toml
// ============================================================================

inline bool parse_toml_string(std::string_view raw, std::string& out) {
    raw = trim_ws(raw);
    if (raw.size() < 2u) return false;
    const char q = raw.front();
    if ((q != '"' && q != '\'') || raw.back() != q) return false;
    out.clear();
    if (q == '\'') {
        out.assign(raw.substr(1u, raw.size() - 2u));
        return true;
    }
    for (std::size_t i = 1u; i + 1u < raw.size(); ++i) {
        char c = raw[i];
        if (c == '\\' && i + 2u < raw.size()) {
            const char nxt = raw[++i];
            switch (nxt) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return true;
}

inline std::string_view strip_toml_comment(std::string_view line) noexcept {
    bool in_dq = false;
    bool in_sq = false;
    bool esc   = false;
    for (std::size_t i = 0u; i < line.size(); ++i) {
        const char c = line[i];
        if (in_dq) {
            if (esc) { esc = false; }
            else if (c == '\\') { esc = true; }
            else if (c == '"') { in_dq = false; }
        } else if (in_sq) {
            if (c == '\'') in_sq = false;
        } else {
            if (c == '"') in_dq = true;
            else if (c == '\'') in_sq = true;
            else if (c == '#') return line.substr(0u, i);
        }
    }
    return line;
}

inline bool parse_pack_toml(std::string_view text, HdPackManifest& out, std::string* out_err) {
    out = HdPackManifest{};
    if (text.size() >= 3u &&
        static_cast<uint8_t>(text[0]) == 0xEFu &&
        static_cast<uint8_t>(text[1]) == 0xBBu &&
        static_cast<uint8_t>(text[2]) == 0xBFu) {
        text.remove_prefix(3u);
    }

    std::string section{};
    std::size_t pos = 0u;
    while (pos < text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        std::string_view line = trim_ws(strip_toml_comment(text.substr(pos, nl - pos)));
        pos = (nl < text.size()) ? (nl + 1u) : text.size();
        if (line.empty()) continue;

        if (line.front() == '[' && line.back() == ']') {
            section = to_lower_ascii(trim_ws(line.substr(1u, line.size() - 2u)));
            continue;
        }

        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            if (out_err) *out_err = "malformed line in pack.toml";
            return false;
        }
        const std::string key = to_lower_ascii(trim_ws(line.substr(0u, eq)));
        const std::string_view val = trim_ws(line.substr(eq + 1u));
        if (key.empty() || val.empty()) {
            if (out_err) *out_err = "empty key or value in pack.toml";
            return false;
        }

        // Accept keys at top-level or under [pack] / [manifest]
        if (!section.empty() && section != "pack" && section != "manifest") {
            continue;
        }

        if (key == "format_version") {
            std::string clean;
            for (char c : val) {
                if (c != '_') clean.push_back(c);
            }
            if (!parse_u32_auto(clean, out.format_version)) {
                if (out_err) *out_err = "invalid format_version in pack.toml";
                return false;
            }
        } else if (key == "game_id") {
            if (!parse_toml_string(val, out.game_id)) return false;
        } else if (key == "hash_spec") {
            if (!parse_toml_string(val, out.hash_spec)) return false;
        } else if (key == "index") {
            if (!parse_toml_string(val, out.index)) return false;
        } else if (key == "widescreen_index") {
            if (!parse_toml_string(val, out.widescreen_index)) return false;
        } else if (key == "name") {
            if (!parse_toml_string(val, out.name)) return false;
        } else if (key == "author") {
            if (!parse_toml_string(val, out.author)) return false;
        } else if (key == "version") {
            if (!parse_toml_string(val, out.version)) return false;
        }
    }

    if (out.format_version != 1u) {
        if (out_err) *out_err = "pack.toml format_version must be 1";
        return false;
    }
    if (out.hash_spec != "ps2t-v1-xxh3-64") {
        if (out_err) *out_err = "pack.toml hash_spec must be ps2t-v1-xxh3-64";
        return false;
    }
    if (out.index.empty()) {
        out.index = "textures.tsv";
    }
    return true;
}

inline void split_tsv_line(std::string_view line, std::vector<std::string_view>& cols) {
    cols.clear();
    std::size_t start = 0u;
    while (start <= line.size()) {
        const std::size_t tab = line.find('\t', start);
        if (tab == std::string_view::npos) {
            cols.push_back(trim_ws(line.substr(start)));
            break;
        }
        cols.push_back(trim_ws(line.substr(start, tab - start)));
        start = tab + 1u;
    }
}

} // namespace

// ============================================================================
// Public Path Security & Image Decoders
// ============================================================================

bool is_safe_pack_rel_path(std::string_view rel_path) noexcept {
    if (rel_path.empty()) return false;
    if (rel_path.front() == '/' || rel_path.back() == '/') return false;
    for (char c : rel_path) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc < 0x20u || c == '\\' || c == ':') return false;
    }
    std::size_t start = 0u;
    while (start < rel_path.size()) {
        std::size_t slash = rel_path.find('/', start);
        if (slash == std::string_view::npos) slash = rel_path.size();
        const std::string_view seg = rel_path.substr(start, slash - start);
        if (seg.empty() || seg == "." || seg == "..") return false;
        start = (slash < rel_path.size()) ? (slash + 1u) : rel_path.size();
    }
    return true;
}

bool resolve_safe_pack_file_path(
    const std::filesystem::path& pack_root,
    std::string_view rel_path,
    std::filesystem::path& out_path)
{
    if (!is_safe_pack_rel_path(rel_path)) return false;
    if (pack_root.empty()) return false;

    std::error_code ec;
    if (!std::filesystem::exists(pack_root, ec) || ec || !std::filesystem::is_directory(pack_root, ec)) {
        return false;
    }

    std::filesystem::path cur = pack_root;
    std::size_t start = 0u;
    while (start < rel_path.size()) {
        std::size_t slash = rel_path.find('/', start);
        if (slash == std::string_view::npos) slash = rel_path.size();
        const std::string_view seg = rel_path.substr(start, slash - start);
        cur /= std::filesystem::path(seg);
        if (path_has_symlink_or_reparse(cur)) {
            return false;
        }
        start = (slash < rel_path.size()) ? (slash + 1u) : rel_path.size();
    }

    const auto st = std::filesystem::symlink_status(cur, ec);
    if (ec || !std::filesystem::is_regular_file(st)) {
        return false;
    }
    out_path = std::move(cur);
    return true;
}

void compute_rgba8_alpha_range(
    const uint8_t* rgba8, std::size_t pixel_count,
    HdAlphaMode alpha_mode,
    uint8_t& out_min_ps2, uint8_t& out_max_ps2) noexcept
{
    if (rgba8 == nullptr || pixel_count == 0u) {
        out_min_ps2 = 0u;
        out_max_ps2 = (alpha_mode == HdAlphaMode::Ps2_128) ? 128u : 255u;
        return;
    }
    uint8_t lo = 255u;
    uint8_t hi = 0u;
    for (std::size_t i = 0u; i < pixel_count; ++i) {
        const uint8_t d = rgba8[i * 4u + 3u];
        const uint8_t a = (alpha_mode == HdAlphaMode::Ps2_128) ? disk_alpha_to_ps2(d) : d;
        if (a < lo) lo = a;
        if (a > hi) hi = a;
        if (lo == 0u && hi == (alpha_mode == HdAlphaMode::Ps2_128 ? 128u : 255u)) break;
    }
    out_min_ps2 = lo;
    out_max_ps2 = hi;
}

void decode_bc7_block_rgba8(const uint8_t block[16], uint8_t out_rgba_4x4[64]) noexcept {
    if (block[0] == 0u) {
        std::memset(out_rgba_4x4, 0, 64u);
        return;
    }
    const uint32_t mode = static_cast<uint32_t>(std::countr_zero(block[0]));
    if (mode > 7u) {
        std::memset(out_rgba_4x4, 0, 64u);
        return;
    }

    const Bc7ModeInfo& m = kBc7Modes[mode];
    Bc7BitReader br(block);
    (void)br.read(mode + 1u);

    const uint32_t part = br.read(m.pb);
    const uint32_t rot  = br.read(m.rb);
    const uint32_t isb  = br.read(m.isb);

    const uint32_t num_ep = static_cast<uint32_t>(m.ns) * 2u;
    uint32_t ep_r[6]{}, ep_g[6]{}, ep_b[6]{}, ep_a[6]{};
    for (uint32_t i = 0u; i < num_ep; ++i) ep_r[i] = br.read(m.cb);
    for (uint32_t i = 0u; i < num_ep; ++i) ep_g[i] = br.read(m.cb);
    for (uint32_t i = 0u; i < num_ep; ++i) ep_b[i] = br.read(m.cb);
    if (m.ab > 0u) {
        for (uint32_t i = 0u; i < num_ep; ++i) ep_a[i] = br.read(m.ab);
    }

    uint32_t c_bits = m.cb;
    uint32_t a_bits = m.ab;
    if (m.epb > 0u) {
        for (uint32_t i = 0u; i < num_ep; ++i) {
            const uint32_t pbit = br.read(1u);
            ep_r[i] = (ep_r[i] << 1u) | pbit;
            ep_g[i] = (ep_g[i] << 1u) | pbit;
            ep_b[i] = (ep_b[i] << 1u) | pbit;
            if (m.ab > 0u) ep_a[i] = (ep_a[i] << 1u) | pbit;
        }
        ++c_bits;
        if (m.ab > 0u) ++a_bits;
    } else if (m.spb > 0u) {
        for (uint32_t s = 0u; s < m.ns; ++s) {
            const uint32_t pbit = br.read(1u);
            for (uint32_t e = 0u; e < 2u; ++e) {
                const uint32_t idx = s * 2u + e;
                ep_r[idx] = (ep_r[idx] << 1u) | pbit;
                ep_g[idx] = (ep_g[idx] << 1u) | pbit;
                ep_b[idx] = (ep_b[idx] << 1u) | pbit;
            }
        }
        ++c_bits;
    }

    uint8_t r8[6]{}, g8[6]{}, b8[6]{}, a8[6]{};
    for (uint32_t i = 0u; i < num_ep; ++i) {
        r8[i] = bc7_unquantize(ep_r[i], c_bits);
        g8[i] = bc7_unquantize(ep_g[i], c_bits);
        b8[i] = bc7_unquantize(ep_b[i], c_bits);
        a8[i] = (a_bits > 0u) ? bc7_unquantize(ep_a[i], a_bits) : uint8_t{255u};
    }

    uint8_t subset_of[16]{};
    uint8_t anchor1 = 0xFFu;
    uint8_t anchor2 = 0xFFu;
    if (m.ns == 2u) {
        const uint16_t mask = kBc7PartitionTable2[part & 63u];
        for (uint32_t i = 0u; i < 16u; ++i) {
            subset_of[i] = static_cast<uint8_t>((mask >> i) & 1u);
        }
        anchor1 = kBc7AnchorIndex2[part & 63u];
    } else if (m.ns == 3u) {
        const uint32_t mask = kBc7PartitionTable3[part & 63u];
        for (uint32_t i = 0u; i < 16u; ++i) {
            subset_of[i] = static_cast<uint8_t>((mask >> (i * 2u)) & 3u);
        }
        anchor1 = kBc7AnchorIndex3A[part & 63u];
        anchor2 = kBc7AnchorIndex3B[part & 63u];
    }

    uint8_t idx1[16]{};
    for (uint32_t i = 0u; i < 16u; ++i) {
        const bool is_anchor = (i == 0u) || (i == anchor1) || (i == anchor2);
        idx1[i] = static_cast<uint8_t>(br.read(is_anchor ? (m.ib - 1u) : m.ib));
    }

    uint8_t idx2[16]{};
    if (m.ib2 > 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            const bool is_anchor = (i == 0u);
            idx2[i] = static_cast<uint8_t>(br.read(is_anchor ? (m.ib2 - 1u) : m.ib2));
        }
    }

    const uint32_t color_ib = (m.ib2 > 0u && isb != 0u) ? m.ib2 : m.ib;
    const uint32_t alpha_ib = (m.ib2 > 0u) ? (isb != 0u ? m.ib : m.ib2) : m.ib;

    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t s  = subset_of[i];
        const uint32_t e0 = s * 2u;
        const uint32_t e1 = e0 + 1u;

        const uint32_t c_idx = (m.ib2 > 0u && isb != 0u) ? idx2[i] : idx1[i];
        const uint32_t a_idx = (m.ib2 > 0u) ? (isb != 0u ? idx1[i] : idx2[i]) : idx1[i];

        uint8_t r = bc7_interp(r8[e0], r8[e1], c_idx, color_ib);
        uint8_t g = bc7_interp(g8[e0], g8[e1], c_idx, color_ib);
        uint8_t b = bc7_interp(b8[e0], b8[e1], c_idx, color_ib);
        uint8_t a = (m.ab > 0u) ? bc7_interp(a8[e0], a8[e1], a_idx, alpha_ib) : uint8_t{255u};

        if (rot == 1u)      std::swap(a, r);
        else if (rot == 2u) std::swap(a, g);
        else if (rot == 3u) std::swap(a, b);

        out_rgba_4x4[i * 4u + 0u] = r;
        out_rgba_4x4[i * 4u + 1u] = g;
        out_rgba_4x4[i * 4u + 2u] = b;
        out_rgba_4x4[i * 4u + 3u] = a;
    }
}

bool decode_bc7_mip_to_rgba8(
    const uint8_t* bc7_blocks, std::size_t bc7_bytes,
    uint32_t width, uint32_t height,
    std::vector<uint8_t>& out_rgba8)
{
    if (bc7_blocks == nullptr || width == 0u || height == 0u || width > kMaxHdDim || height > kMaxHdDim) {
        return false;
    }
    const uint32_t bx_cnt = (width + 3u) / 4u;
    const uint32_t by_cnt = (height + 3u) / 4u;
    const std::size_t need = static_cast<std::size_t>(bx_cnt) * static_cast<std::size_t>(by_cnt) * 16u;
    if (bc7_bytes < need) return false;

    out_rgba8.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u);
    uint8_t tile[64]{};
    for (uint32_t by = 0u; by < by_cnt; ++by) {
        for (uint32_t bx = 0u; bx < bx_cnt; ++bx) {
            const uint8_t* blk = bc7_blocks + (static_cast<std::size_t>(by) * bx_cnt + bx) * 16u;
            decode_bc7_block_rgba8(blk, tile);
            const uint32_t max_py = std::min(4u, height - by * 4u);
            const uint32_t max_px = std::min(4u, width - bx * 4u);
            for (uint32_t py = 0u; py < max_py; ++py) {
                const std::size_t dst_ofs =
                    (static_cast<std::size_t>(by * 4u + py) * width + bx * 4u) * 4u;
                std::memcpy(out_rgba8.data() + dst_ofs, tile + static_cast<std::size_t>(py) * 16u,
                            static_cast<std::size_t>(max_px) * 4u);
            }
        }
    }
    return true;
}

bool parse_dds_dx10_bc7(
    const uint8_t* dds_bytes, std::size_t dds_size,
    DecodedDdsBc7& out, std::string* out_err)
{
    auto fail = [&](const char* msg) {
        if (out_err) *out_err = msg;
        return false;
    };
    if (dds_bytes == nullptr || dds_size <= 148u) return fail("DDS file too small for DX10 header");
    if (read_u32_le(dds_bytes) != 0x20534444u) return fail("invalid DDS magic");

    const uint8_t* hdr = dds_bytes + 4u;
    if (read_u32_le(hdr + 0u) != 124u) return fail("invalid DDS_HEADER.dwSize");
    const uint32_t flags   = read_u32_le(hdr + 4u);
    const uint32_t height  = read_u32_le(hdr + 8u);
    const uint32_t width   = read_u32_le(hdr + 12u);
    const uint32_t raw_mip = read_u32_le(hdr + 24u);
    if (width == 0u || height == 0u || width > kMaxHdDim || height > kMaxHdDim) {
        return fail("DDS dimensions out of supported 1..8192 range");
    }

    const uint8_t* ddspf = hdr + 72u;
    if (read_u32_le(ddspf + 0u) != 32u) return fail("invalid DDS_PIXELFORMAT.dwSize");
    if ((read_u32_le(ddspf + 4u) & 0x4u) == 0u) return fail("DDS missing DDPF_FOURCC");
    if (read_u32_le(ddspf + 8u) != 0x30315844u) return fail("DDS FourCC is not DX10");

    const uint8_t* dx10 = dds_bytes + 128u;
    const uint32_t dxgi_format = read_u32_le(dx10 + 0u);
    const uint32_t res_dim     = read_u32_le(dx10 + 4u);
    const uint32_t array_size  = read_u32_le(dx10 + 12u);
    if (dxgi_format != 98u) return fail("DDS DX10 format is not DXGI_FORMAT_BC7_UNORM (98)");
    if (res_dim != 3u) return fail("DDS DX10 resourceDimension is not Texture2D (3)");
    if (array_size != 1u) return fail("DDS DX10 arraySize must be 1");

    const uint32_t mip_count = ((flags & 0x20000u) != 0u && raw_mip > 0u) ? raw_mip : 1u;
    const uint32_t max_mips  = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
    if (mip_count == 0u || mip_count > max_mips) return fail("invalid DDS mip count");

    out = DecodedDdsBc7{};
    out.width     = width;
    out.height    = height;
    out.mip_count = mip_count;
    out.mips.reserve(mip_count);

    std::size_t offset = 0u;
    const std::size_t payload_bytes = dds_size - 148u;
    for (uint32_t m = 0u; m < mip_count; ++m) {
        const uint32_t mw = std::max(1u, width >> m);
        const uint32_t mh = std::max(1u, height >> m);
        const uint64_t bx = (static_cast<uint64_t>(mw) + 3u) / 4u;
        const uint64_t by = (static_cast<uint64_t>(mh) + 3u) / 4u;
        const uint64_t sz = bx * by * 16u;
        if (sz > payload_bytes || offset > payload_bytes - static_cast<std::size_t>(sz)) {
            return fail("DDS BC7 mip chain exceeds file size");
        }
        out.mips.push_back(DecodedMipLevel{mw, mh, offset, static_cast<std::size_t>(sz)});
        offset += static_cast<std::size_t>(sz);
    }
    if (offset != payload_bytes) {
        return fail("DDS BC7 payload size does not match mip chain");
    }

    out.data.assign(dds_bytes + 148u, dds_bytes + dds_size);
    return true;
}

bool decode_png_rgba8(
    const uint8_t* png_bytes, std::size_t png_size,
    HdAlphaMode alpha_mode, DecodedPngRgba8& out, std::string* out_err)
{
    auto fail = [&](const char* msg) {
        if (out_err) *out_err = msg;
        return false;
    };
    static constexpr uint8_t kSig[8] = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    if (png_bytes == nullptr || png_size < 33u || std::memcmp(png_bytes, kSig, 8u) != 0) {
        return fail("invalid PNG signature");
    }

    bool seen_ihdr = false;
    bool seen_iend = false;
    bool seen_plte = false;
    bool seen_trns = false;

    uint32_t width = 0u, height = 0u;
    uint8_t bit_depth = 0u, color_type = 0u, interlace = 0u;
    std::array<uint8_t, 256u * 3u> palette{};
    uint32_t palette_entries = 0u;
    std::array<uint8_t, 256u> trns_alpha{};
    trns_alpha.fill(255u);
    uint16_t trns_gray = 0u;
    uint16_t trns_r = 0u, trns_g = 0u, trns_b = 0u;

    std::vector<uint8_t> idat{};
    std::size_t pos = 8u;
    while (pos < png_size) {
        if (png_size - pos < 12u) return fail("truncated PNG chunk");
        const uint32_t clen = read_u32_be(png_bytes + pos);
        if (clen > 0x7FFFFFFFu || clen > (png_size - pos - 12u)) {
            return fail("PNG chunk length out of bounds");
        }
        const uint8_t* ctype = png_bytes + pos + 4u;
        const uint8_t* cdata = png_bytes + pos + 8u;
        const uint32_t file_crc = read_u32_be(cdata + clen);
        const uint32_t calc_crc = compute_crc32(ctype, static_cast<std::size_t>(clen) + 4u);
        if (calc_crc != file_crc) return fail("PNG chunk CRC-32 mismatch");

        if (std::memcmp(ctype, "IHDR", 4u) == 0) {
            if (seen_ihdr || clen != 13u) return fail("invalid or duplicate IHDR chunk");
            width      = read_u32_be(cdata + 0u);
            height     = read_u32_be(cdata + 4u);
            bit_depth  = cdata[8];
            color_type = cdata[9];
            if (cdata[10] != 0u || cdata[11] != 0u) return fail("unsupported PNG compression/filter method");
            interlace  = cdata[12];
            if (width == 0u || height == 0u || width > kMaxHdDim || height > kMaxHdDim) {
                return fail("PNG dimensions out of supported 1..8192 range");
            }
            if (bit_depth != 8u) return fail("only 8-bit PNG bit depth is supported");
            if (color_type != 0u && color_type != 2u && color_type != 3u && color_type != 4u && color_type != 6u) {
                return fail("unsupported PNG color type");
            }
            if (interlace != 0u && interlace != 1u) return fail("invalid PNG interlace method");
            seen_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4u) == 0) {
            if (!seen_ihdr || clen == 0u || (clen % 3u) != 0u || clen > 768u) {
                return fail("invalid PLTE chunk");
            }
            palette_entries = clen / 3u;
            std::memcpy(palette.data(), cdata, clen);
            seen_plte = true;
        } else if (std::memcmp(ctype, "tRNS", 4u) == 0) {
            if (!seen_ihdr) return fail("tRNS before IHDR");
            if (color_type == 3u) {
                if (!seen_plte || clen > palette_entries) return fail("invalid indexed tRNS chunk");
                std::memcpy(trns_alpha.data(), cdata, clen);
                seen_trns = true;
            } else if (color_type == 0u) {
                if (clen != 2u) return fail("invalid grayscale tRNS chunk");
                trns_gray = read_u16_be(cdata);
                seen_trns = true;
            } else if (color_type == 2u) {
                if (clen != 6u) return fail("invalid RGB tRNS chunk");
                trns_r = read_u16_be(cdata + 0u);
                trns_g = read_u16_be(cdata + 2u);
                trns_b = read_u16_be(cdata + 4u);
                seen_trns = true;
            }
        } else if (std::memcmp(ctype, "IDAT", 4u) == 0) {
            if (!seen_ihdr) return fail("IDAT before IHDR");
            if (idat.size() + clen > kMaxFileSize) return fail("PNG IDAT exceeds safety cap");
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4u) == 0) {
            if (clen != 0u) return fail("non-empty IEND chunk");
            seen_iend = true;
            break;
        } else if (!seen_ihdr) {
            return fail("first PNG chunk is not IHDR");
        }
        pos += 12u + static_cast<std::size_t>(clen);
    }

    if (!seen_ihdr || !seen_iend || idat.empty()) return fail("incomplete PNG stream");
    if (color_type == 3u && !seen_plte) return fail("indexed PNG missing PLTE chunk");

    uint32_t bpp = 4u;
    switch (color_type) {
        case 0u: bpp = 1u; break;
        case 2u: bpp = 3u; break;
        case 3u: bpp = 1u; break;
        case 4u: bpp = 2u; break;
        case 6u: bpp = 4u; break;
        default: return fail("unsupported PNG color type");
    }

    static constexpr uint32_t kAdam7X0[7] = {0, 4, 0, 2, 0, 1, 0};
    static constexpr uint32_t kAdam7Y0[7] = {0, 0, 4, 0, 2, 0, 1};
    static constexpr uint32_t kAdam7Dx[7] = {8, 8, 4, 4, 2, 2, 1};
    static constexpr uint32_t kAdam7Dy[7] = {8, 8, 8, 4, 4, 2, 2};

    std::size_t expected_inflated = 0u;
    if (interlace == 0u) {
        expected_inflated = static_cast<std::size_t>(height) * (1u + static_cast<std::size_t>(width) * bpp);
    } else {
        for (int p = 0; p < 7; ++p) {
            const uint32_t pw = (width > kAdam7X0[p]) ? ((width - kAdam7X0[p] + kAdam7Dx[p] - 1u) / kAdam7Dx[p]) : 0u;
            const uint32_t ph = (height > kAdam7Y0[p]) ? ((height - kAdam7Y0[p] + kAdam7Dy[p] - 1u) / kAdam7Dy[p]) : 0u;
            if (pw > 0u && ph > 0u) {
                expected_inflated += static_cast<std::size_t>(ph) * (1u + static_cast<std::size_t>(pw) * bpp);
            }
        }
    }

    std::vector<uint8_t> inflated{};
    if (!inflate_zlib(idat.data(), idat.size(), expected_inflated, inflated, out_err)) {
        return false;
    }

    auto convert_pixel = [&](const uint8_t* src_px, uint8_t* dst_rgba) -> bool {
        switch (color_type) {
            case 0u: { // Gray
                const uint8_t g = src_px[0];
                dst_rgba[0] = g;
                dst_rgba[1] = g;
                dst_rgba[2] = g;
                dst_rgba[3] = (seen_trns && static_cast<uint16_t>(g) == trns_gray) ? uint8_t{0u} : uint8_t{255u};
                return true;
            }
            case 2u: { // RGB
                dst_rgba[0] = src_px[0];
                dst_rgba[1] = src_px[1];
                dst_rgba[2] = src_px[2];
                const bool is_t = seen_trns &&
                                  static_cast<uint16_t>(src_px[0]) == trns_r &&
                                  static_cast<uint16_t>(src_px[1]) == trns_g &&
                                  static_cast<uint16_t>(src_px[2]) == trns_b;
                dst_rgba[3] = is_t ? uint8_t{0u} : uint8_t{255u};
                return true;
            }
            case 3u: { // Indexed
                const uint32_t idx = src_px[0];
                if (idx >= palette_entries) return false;
                dst_rgba[0] = palette[idx * 3u + 0u];
                dst_rgba[1] = palette[idx * 3u + 1u];
                dst_rgba[2] = palette[idx * 3u + 2u];
                dst_rgba[3] = trns_alpha[idx];
                return true;
            }
            case 4u: { // Gray + Alpha
                const uint8_t g = src_px[0];
                dst_rgba[0] = g;
                dst_rgba[1] = g;
                dst_rgba[2] = g;
                dst_rgba[3] = src_px[1];
                return true;
            }
            case 6u: // RGBA
                dst_rgba[0] = src_px[0];
                dst_rgba[1] = src_px[1];
                dst_rgba[2] = src_px[2];
                dst_rgba[3] = src_px[3];
                return true;
            default:
                return false;
        }
    };

    out = DecodedPngRgba8{};
    out.width  = width;
    out.height = height;
    out.rgba8.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u);

    if (interlace == 0u) {
        std::vector<uint8_t> raw_px{};
        if (!unfilter_scanlines(inflated.data(), width, height, bpp, raw_px, out_err)) {
            return false;
        }
        if (color_type == 6u) {
            out.rgba8 = std::move(raw_px);
        } else {
            const std::size_t total = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
            for (std::size_t i = 0u; i < total; ++i) {
                if (!convert_pixel(raw_px.data() + i * bpp, out.rgba8.data() + i * 4u)) {
                    return fail("PNG palette index out of bounds");
                }
            }
        }
    } else {
        std::size_t raw_ofs = 0u;
        std::vector<uint8_t> pass_px{};
        for (int p = 0; p < 7; ++p) {
            const uint32_t pw = (width > kAdam7X0[p]) ? ((width - kAdam7X0[p] + kAdam7Dx[p] - 1u) / kAdam7Dx[p]) : 0u;
            const uint32_t ph = (height > kAdam7Y0[p]) ? ((height - kAdam7Y0[p] + kAdam7Dy[p] - 1u) / kAdam7Dy[p]) : 0u;
            if (pw == 0u || ph == 0u) continue;
            if (!unfilter_scanlines(inflated.data() + raw_ofs, pw, ph, bpp, pass_px, out_err)) {
                return false;
            }
            raw_ofs += static_cast<std::size_t>(ph) * (1u + static_cast<std::size_t>(pw) * bpp);
            for (uint32_t py = 0u; py < ph; ++py) {
                const uint32_t dy = kAdam7Y0[p] + py * kAdam7Dy[p];
                for (uint32_t px = 0u; px < pw; ++px) {
                    const uint32_t dx = kAdam7X0[p] + px * kAdam7Dx[p];
                    const std::size_t s_ofs = (static_cast<std::size_t>(py) * pw + px) * bpp;
                    const std::size_t d_ofs = (static_cast<std::size_t>(dy) * width + dx) * 4u;
                    if (!convert_pixel(pass_px.data() + s_ofs, out.rgba8.data() + d_ofs)) {
                        return fail("PNG Adam7 palette index out of bounds");
                    }
                }
            }
        }
    }

    compute_rgba8_alpha_range(out.rgba8.data(),
                              static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                              alpha_mode, out.min_ps2_alpha, out.max_ps2_alpha);
    return true;
}

// ============================================================================
// HdTexturePack Implementation
// ============================================================================

void HdTexturePack::clear() noexcept {
    root_dir_.clear();
    manifest_ = HdPackManifest{};
    textures_.clear();
    widescreen_.clear();
    loaded_ = false;
}

const HdTexEntry* HdTexturePack::find_texture(uint64_t canonical_key) const noexcept {
    auto it = textures_.find(canonical_key);
    return (it != textures_.end()) ? &it->second : nullptr;
}

const HdWidescreenEntry* HdTexturePack::find_widescreen(uint64_t scene_key) const noexcept {
    auto it = widescreen_.find(scene_key);
    return (it != widescreen_.end()) ? &it->second : nullptr;
}

bool HdTexturePack::load_from_dir(const std::string& pack_dir, bool verify_files, std::string* out_err) {
    clear();
    auto fail = [&](const std::string& msg) {
        if (out_err) *out_err = msg;
        clear();
        return false;
    };
    if (pack_dir.empty()) return fail("empty pack_dir");

    std::error_code ec;
    const std::filesystem::path root(pack_dir);
    if (!std::filesystem::exists(root, ec) || ec || !std::filesystem::is_directory(root, ec) ||
        path_has_symlink_or_reparse(root)) {
        return fail("pack directory missing or unsafe");
    }

    std::filesystem::path toml_path{};
    if (!resolve_safe_pack_file_path(root, "pack.toml", toml_path)) {
        return fail("pack.toml missing or unsafe");
    }
    std::vector<uint8_t> toml_bytes{};
    if (!read_file_bytes(toml_path, toml_bytes)) {
        return fail("failed reading pack.toml");
    }
    const std::string_view toml_text(reinterpret_cast<const char*>(toml_bytes.data()), toml_bytes.size());
    if (!parse_pack_toml(toml_text, manifest_, out_err)) {
        clear();
        return false;
    }

    // Parse textures.tsv
    std::filesystem::path index_path{};
    if (!resolve_safe_pack_file_path(root, manifest_.index, index_path)) {
        return fail("textures index missing or unsafe: " + manifest_.index);
    }
    std::vector<uint8_t> tsv_bytes{};
    if (!read_file_bytes(index_path, tsv_bytes)) {
        return fail("failed reading textures index");
    }
    std::string_view tsv_text(reinterpret_cast<const char*>(tsv_bytes.data()), tsv_bytes.size());
    if (tsv_text.size() >= 3u &&
        static_cast<uint8_t>(tsv_text[0]) == 0xEFu &&
        static_cast<uint8_t>(tsv_text[1]) == 0xBBu &&
        static_cast<uint8_t>(tsv_text[2]) == 0xBFu) {
        tsv_text.remove_prefix(3u);
    }

    std::vector<std::string_view> cols;
    std::size_t pos = 0u;
    while (pos < tsv_text.size()) {
        std::size_t nl = tsv_text.find('\n', pos);
        if (nl == std::string_view::npos) nl = tsv_text.size();
        const std::string_view line = trim_ws(tsv_text.substr(pos, nl - pos));
        pos = (nl < tsv_text.size()) ? (nl + 1u) : tsv_text.size();
        if (line.empty() || line.front() == '#') continue;

        split_tsv_line(line, cols);
        if (cols.size() >= 1u && to_lower_ascii(cols[0]) == "key") continue; // Header line
        if (cols.size() < 9u) return fail("textures.tsv row has fewer than 9 columns");

        HdTexEntry e{};
        if (!parse_u64_hex(cols[0], e.key) || e.key == 0u) return fail("invalid key in textures.tsv");
        if (!parse_u32_auto(cols[1], e.orig_w) || !parse_u32_auto(cols[2], e.orig_h) ||
            e.orig_w == 0u || e.orig_h == 0u || e.orig_w > 1024u || e.orig_h > 1024u) {
            return fail("invalid orig_w/orig_h in textures.tsv");
        }
        if (!parse_u32_auto(cols[3], e.scale) || e.scale == 0u || e.scale > 16u) {
            return fail("invalid scale in textures.tsv");
        }
        e.format = parse_format_field(cols[4]);
        if (e.format == HdTexFormat::Unknown) return fail("unsupported format in textures.tsv");
        if (!parse_psm_field(cols[5], e.psm)) return fail("invalid psm in textures.tsv");
        if (!parse_alpha_mode_field(cols[6], e.alpha_mode)) return fail("invalid alpha_mode in textures.tsv");
        if (!cols[7].empty() && cols[7] != "-" && cols[7] != "0") {
            if (!parse_u64_hex(cols[7], e.file_xxh3)) return fail("invalid file_xxh3 in textures.tsv");
        }
        if (!is_safe_pack_rel_path(cols[8])) {
            return fail("unsafe rel_path in textures.tsv: " + std::string(cols[8]));
        }
        e.rel_path.assign(cols[8]);

        std::filesystem::path resolved{};
        if (!resolve_safe_pack_file_path(root, e.rel_path, resolved)) {
            return fail("texture file missing or unsafe: " + e.rel_path);
        }
        if (verify_files && e.file_xxh3 != 0u) {
            std::vector<uint8_t> fbytes{};
            if (!read_file_bytes(resolved, fbytes)) return fail("failed reading file for verification: " + e.rel_path);
            if (ps2::common::xxh3_64(fbytes.data(), fbytes.size()) != e.file_xxh3) {
                return fail("file_xxh3 mismatch for: " + e.rel_path);
            }
        }
        textures_[e.key] = std::move(e);
    }

    // Optional widescreen.tsv
    if (!manifest_.widescreen_index.empty()) {
        std::filesystem::path ws_path{};
        if (!resolve_safe_pack_file_path(root, manifest_.widescreen_index, ws_path)) {
            return fail("widescreen index missing or unsafe: " + manifest_.widescreen_index);
        }
        std::vector<uint8_t> ws_bytes{};
        if (!read_file_bytes(ws_path, ws_bytes)) {
            return fail("failed reading widescreen index");
        }
        std::string_view ws_text(reinterpret_cast<const char*>(ws_bytes.data()), ws_bytes.size());
        if (ws_text.size() >= 3u &&
            static_cast<uint8_t>(ws_text[0]) == 0xEFu &&
            static_cast<uint8_t>(ws_text[1]) == 0xBBu &&
            static_cast<uint8_t>(ws_text[2]) == 0xBFu) {
            ws_text.remove_prefix(3u);
        }
        std::size_t wpos = 0u;
        while (wpos < ws_text.size()) {
            std::size_t nl = ws_text.find('\n', wpos);
            if (nl == std::string_view::npos) nl = ws_text.size();
            const std::string_view line = trim_ws(ws_text.substr(wpos, nl - wpos));
            wpos = (nl < ws_text.size()) ? (nl + 1u) : ws_text.size();
            if (line.empty() || line.front() == '#') continue;

            split_tsv_line(line, cols);
            if (cols.size() >= 1u && to_lower_ascii(cols[0]) == "key") continue;
            if (cols.size() < 10u) return fail("widescreen.tsv row has fewer than 10 columns");

            HdWidescreenEntry w{};
            if (!parse_u64_hex(cols[0], w.key) || w.key == 0u) return fail("invalid key in widescreen.tsv");
            if (!parse_u32_auto(cols[1], w.orig_w) || !parse_u32_auto(cols[2], w.orig_h) ||
                !parse_u32_auto(cols[3], w.wide_w) || w.orig_w == 0u || w.orig_h == 0u || w.wide_w == 0u) {
                return fail("invalid dimensions in widescreen.tsv");
            }
            if (!parse_u32_auto(cols[4], w.scale) || w.scale == 0u || w.scale > 16u) {
                return fail("invalid scale in widescreen.tsv");
            }
            if (!parse_float_field(cols[5], w.anchor_x)) return fail("invalid anchor_x in widescreen.tsv");
            w.format = parse_format_field(cols[6]);
            if (w.format == HdTexFormat::Unknown) return fail("unsupported format in widescreen.tsv");
            if (!parse_alpha_mode_field(cols[7], w.alpha_mode)) return fail("invalid alpha_mode in widescreen.tsv");
            if (!cols[8].empty() && cols[8] != "-" && cols[8] != "0") {
                if (!parse_u64_hex(cols[8], w.file_xxh3)) return fail("invalid file_xxh3 in widescreen.tsv");
            }
            if (!is_safe_pack_rel_path(cols[9])) {
                return fail("unsafe rel_path in widescreen.tsv: " + std::string(cols[9]));
            }
            w.rel_path.assign(cols[9]);

            std::filesystem::path resolved{};
            if (!resolve_safe_pack_file_path(root, w.rel_path, resolved)) {
                return fail("widescreen asset missing or unsafe: " + w.rel_path);
            }
            if (verify_files && w.file_xxh3 != 0u) {
                std::vector<uint8_t> fbytes{};
                if (!read_file_bytes(resolved, fbytes)) return fail("failed reading widescreen file");
                if (ps2::common::xxh3_64(fbytes.data(), fbytes.size()) != w.file_xxh3) {
                    return fail("file_xxh3 mismatch for widescreen asset: " + w.rel_path);
                }
            }
            widescreen_[w.key] = std::move(w);
        }
    }

    root_dir_ = root;
    loaded_   = true;
    return true;
}

// ============================================================================
// HdTexManager (Lock-Free Async Streaming + Vulkan GPU Upload & LRU Eviction)
// ============================================================================

#if PS2_HAS_VULKAN_HEADERS

HdTexManager::~HdTexManager() {
    shutdown();
}

uint32_t HdTexManager::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mp);
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool HdTexManager::init(
    VkDevice device, VkPhysicalDevice phys_dev, VkSemaphore timeline_sem,
    VkBindlessTable* bindless, const HdTexManagerConfig& cfg, std::string* out_err)
{
    shutdown();
    if (device == VK_NULL_HANDLE || phys_dev == VK_NULL_HANDLE || bindless == nullptr) {
        if (out_err) *out_err = "invalid Vulkan handles for HdTexManager";
        return false;
    }
    device_       = device;
    phys_dev_     = phys_dev;
    timeline_sem_ = timeline_sem;
    bindless_     = bindless;
    cfg_          = cfg;

    if (cfg_.pack_dir.empty()) {
        return true;
    }
    if (!pack_.load_from_dir(cfg_.pack_dir, cfg_.verify_files, out_err)) {
        return false;
    }

    stop_worker_.store(false, std::memory_order_release);
    if (!cfg_.sync_load && pack_.texture_count() > 0u) {
        worker_ = std::thread([this]() { worker_loop(); });
    }
    return true;
}

void HdTexManager::destroy_deferred_entry(DeferredResource& res) noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    if (res.slot != VkBindlessTable::kInvalidSlot && bindless_ != nullptr) {
        bindless_->release_texture_slot(res.slot);
        res.slot = VkBindlessTable::kInvalidSlot;
    }
    if (res.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device_, res.view, nullptr);
        res.view = VK_NULL_HANDLE;
    }
    if (res.image != VK_NULL_HANDLE) {
        vkDestroyImage(device_, res.image, nullptr);
        res.image = VK_NULL_HANDLE;
    }
    if (res.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, res.buffer, nullptr);
        res.buffer = VK_NULL_HANDLE;
    }
    if (res.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, res.memory, nullptr);
        res.memory = VK_NULL_HANDLE;
    }
}

void HdTexManager::reset_gpu_resources() noexcept {
    const bool restart_worker = worker_.joinable();
    if (restart_worker) {
        stop_worker_.store(true, std::memory_order_release);
        wake_worker();
        worker_.join();
    }

    // Worker is stopped/joined: safely drain both SPSC queues so no in-flight decode races or leaks
    uint64_t dummy_req = 0u;
    while (request_queue_.try_pop(dummy_req)) {}

    DecodedUploadPayload* p = nullptr;
    while (completed_queue_.try_pop(p)) {
        delete p;
    }

    for (auto& pu : pending_uploads_) {
        if (device_ != VK_NULL_HANDLE) {
            if (pu.staging != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, pu.staging, nullptr);
                pu.staging = VK_NULL_HANDLE;
            }
            if (pu.stag_mem != VK_NULL_HANDLE) {
                vkFreeMemory(device_, pu.stag_mem, nullptr);
                pu.stag_mem = VK_NULL_HANDLE;
            }
        }
    }
    pending_uploads_.clear();

    for (auto& d : deferred_destroys_) {
        destroy_deferred_entry(d);
    }
    deferred_destroys_.clear();

    for (auto& [k, tex] : resident_) {
        (void)k;
        DeferredResource dr{};
        dr.slot   = tex.slot;
        dr.view   = tex.view;
        dr.image  = tex.image;
        dr.memory = tex.memory;
        destroy_deferred_entry(dr);
    }
    resident_.clear();
    pending_keys_.clear();
    failed_keys_.clear();
    resident_vram_bytes_ = 0u;

    if (restart_worker && !cfg_.sync_load && pack_.texture_count() > 0u) {
        stop_worker_.store(false, std::memory_order_release);
        request_queue_.set_consumer_sleeping(false);
        try {
            worker_ = std::thread([this]() { worker_loop(); });
        } catch (...) {
            cfg_.sync_load = true;
        }
    }
}

void HdTexManager::shutdown() noexcept {
    stop_worker_.store(true, std::memory_order_release);
    wake_worker();
    if (worker_.joinable()) {
        worker_.join();
    }

    // Worker is stopped: reset_gpu_resources() drains request_queue_ & completed_queue_ and frees GPU objects
    reset_gpu_resources();
    pack_.clear();
    last_submitted_val_ = 0u;
    device_             = VK_NULL_HANDLE;
    phys_dev_           = VK_NULL_HANDLE;
    timeline_sem_       = VK_NULL_HANDLE;
    bindless_           = nullptr;
}

void HdTexManager::wake_worker() noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (request_queue_.consumer_sleeping() || stop_worker_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(wake_mtx_);
        wake_cv_.notify_one();
    }
}

std::unique_ptr<HdTexManager::DecodedUploadPayload> HdTexManager::decode_entry_from_disk(
    const HdTexEntry& entry) const
{
    auto payload = std::make_unique<DecodedUploadPayload>();
    payload->canonical_key = entry.key;
    payload->alpha_mode    = entry.alpha_mode;

    std::filesystem::path resolved{};
    if (!resolve_safe_pack_file_path(pack_.root_dir(), entry.rel_path, resolved)) {
        return payload;
    }
    std::vector<uint8_t> raw{};
    if (!read_file_bytes(resolved, raw)) {
        return payload;
    }
    if (cfg_.verify_files && entry.file_xxh3 != 0u) {
        if (ps2::common::xxh3_64(raw.data(), raw.size()) != entry.file_xxh3) {
            return payload;
        }
    }

    if (entry.format == HdTexFormat::PngRgba8) {
        DecodedPngRgba8 png{};
        if (!decode_png_rgba8(raw.data(), raw.size(), entry.alpha_mode, png)) {
            return payload;
        }
        payload->width         = png.width;
        payload->height        = png.height;
        payload->mip_count     = 1u;
        payload->min_ps2_alpha = png.min_ps2_alpha;
        payload->max_ps2_alpha = png.max_ps2_alpha;
        payload->is_bc7_gpu    = false;
        payload->mips.push_back(DecodedMipLevel{png.width, png.height, 0u, png.rgba8.size()});
        payload->bytes         = std::move(png.rgba8);
        payload->ok            = true;
        return payload;
    }

    if (entry.format == HdTexFormat::DdsBc7) {
        DecodedDdsBc7 dds{};
        if (!parse_dds_dx10_bc7(raw.data(), raw.size(), dds)) {
            return payload;
        }

        payload->width     = dds.width;
        payload->height    = dds.height;
        payload->mip_count = dds.mip_count;

        if (cfg_.bc7_gpu_supported) {
            // Zero-allocation fast alpha scan over mip 0 BC7 blocks:
            // Modes 0..3 have implicit opaque alpha 255; only modes 4..7 decode a 64B stack tile.
            const uint8_t* m0_ptr   = dds.data.data() + dds.mips[0].byte_offset;
            const uint32_t bx_cnt   = (dds.width + 3u) / 4u;
            const uint32_t by_cnt   = (dds.height + 3u) / 4u;
            const uint8_t  max_cap  = (entry.alpha_mode == HdAlphaMode::Ps2_128) ? uint8_t{128u} : uint8_t{255u};
            uint8_t lo = 255u, hi = 0u;
            uint8_t tile[64]{};
            bool saturated = false;
            for (uint32_t by = 0u; by < by_cnt && !saturated; ++by) {
                const uint32_t max_py = std::min(4u, dds.height - by * 4u);
                for (uint32_t bx = 0u; bx < bx_cnt && !saturated; ++bx) {
                    const uint8_t* blk = m0_ptr + (static_cast<std::size_t>(by) * bx_cnt + bx) * 16u;
                    if ((blk[0] & 0x0Fu) != 0u) {
                        // Modes 0..3: always opaque (disk 255 -> ps2 128 or full 255)
                        if (max_cap < lo) lo = max_cap;
                        if (max_cap > hi) hi = max_cap;
                    } else {
                        decode_bc7_block_rgba8(blk, tile);
                        const uint32_t max_px = std::min(4u, dds.width - bx * 4u);
                        for (uint32_t py = 0u; py < max_py; ++py) {
                            for (uint32_t px = 0u; px < max_px; ++px) {
                                const uint8_t d = tile[(py * 4u + px) * 4u + 3u];
                                const uint8_t a = (entry.alpha_mode == HdAlphaMode::Ps2_128) ? disk_alpha_to_ps2(d) : d;
                                if (a < lo) lo = a;
                                if (a > hi) hi = a;
                            }
                        }
                    }
                    if (lo == 0u && hi == max_cap) saturated = true;
                }
            }
            payload->min_ps2_alpha = (lo <= hi) ? lo : uint8_t{0u};
            payload->max_ps2_alpha = (lo <= hi) ? hi : max_cap;
            payload->is_bc7_gpu    = true;
            payload->mips          = std::move(dds.mips);
            payload->bytes         = std::move(dds.data);
            payload->ok            = true;
            return payload;
        }

        // Automatic CPU BC7 -> RGBA8 fallback when GPU/software ICD lacks textureCompressionBC
        payload->is_bc7_gpu = false;
        payload->mips.reserve(dds.mip_count);
        std::size_t total_rgba_bytes = 0u;
        for (const auto& ml : dds.mips) {
            total_rgba_bytes += static_cast<std::size_t>(ml.width) * static_cast<std::size_t>(ml.height) * 4u;
        }
        payload->bytes.reserve(total_rgba_bytes);
        for (uint32_t m = 0u; m < dds.mip_count; ++m) {
            const auto& ml = dds.mips[m];
            const std::size_t ofs = payload->bytes.size();
            std::vector<uint8_t> m_rgba{};
            if (!decode_bc7_mip_to_rgba8(dds.data.data() + ml.byte_offset, ml.byte_size,
                                         ml.width, ml.height, m_rgba)) {
                return payload;
            }
            if (m == 0u) {
                compute_rgba8_alpha_range(m_rgba.data(),
                                          static_cast<std::size_t>(dds.width) * static_cast<std::size_t>(dds.height),
                                          entry.alpha_mode, payload->min_ps2_alpha, payload->max_ps2_alpha);
            }
            payload->bytes.insert(payload->bytes.end(), m_rgba.begin(), m_rgba.end());
            const std::size_t sz = payload->bytes.size() - ofs;
            payload->mips.push_back(DecodedMipLevel{ml.width, ml.height, ofs, sz});
        }
        payload->ok = true;
        return payload;
    }

    return payload;
}

void HdTexManager::worker_loop() noexcept {
    for (;;) {
        uint64_t key = 0u;
        while (request_queue_.try_pop(key)) {
            if (stop_worker_.load(std::memory_order_acquire)) return;
            const HdTexEntry* entry = pack_.find_texture(key);
            if (entry == nullptr) continue;

            std::unique_ptr<DecodedUploadPayload> payload;
            try {
                payload = decode_entry_from_disk(*entry);
            } catch (...) {
                payload = std::make_unique<DecodedUploadPayload>();
                payload->canonical_key = key;
                payload->ok = false;
            }
            DecodedUploadPayload* raw_ptr = payload.release();
            while (!completed_queue_.try_push(raw_ptr)) {
                if (stop_worker_.load(std::memory_order_acquire)) {
                    delete raw_ptr;
                    return;
                }
                std::this_thread::yield();
            }
        }
        if (stop_worker_.load(std::memory_order_acquire)) return;

        std::unique_lock<std::mutex> lk(wake_mtx_);
        request_queue_.set_consumer_sleeping(true);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (request_queue_.empty() && !stop_worker_.load(std::memory_order_acquire)) {
            wake_cv_.wait(lk, [this]() {
                return !request_queue_.empty() || stop_worker_.load(std::memory_order_acquire);
            });
        }
        request_queue_.set_consumer_sleeping(false);
    }
}

void HdTexManager::evict_lru_if_needed(std::size_t incoming_bytes, uint64_t current_frame) noexcept {
    while ((resident_.size() >= cfg_.max_resident_textures) ||
           (resident_vram_bytes_ + incoming_bytes > cfg_.max_vram_bytes && !resident_.empty())) {
        auto victim = resident_.end();
        uint64_t oldest = UINT64_MAX;
        for (auto it = resident_.begin(); it != resident_.end(); ++it) {
            // Never evict a texture already bound in the current frame
            if (it->second.last_used_frame >= current_frame) continue;
            if (it->second.last_used_frame < oldest) {
                oldest = it->second.last_used_frame;
                victim = it;
            }
        }
        if (victim == resident_.end()) break;

        // If the evicted image was never yet recorded into a command buffer, drop its unrecorded upload cleanly
        for (std::size_t pi = 0u; pi < pending_uploads_.size(); ) {
            if (pending_uploads_[pi].image == victim->second.image) {
                if (pending_uploads_[pi].staging != VK_NULL_HANDLE) vkDestroyBuffer(device_, pending_uploads_[pi].staging, nullptr);
                if (pending_uploads_[pi].stag_mem != VK_NULL_HANDLE) vkFreeMemory(device_, pending_uploads_[pi].stag_mem, nullptr);
                pending_uploads_.erase(pending_uploads_.begin() + static_cast<std::ptrdiff_t>(pi));
            } else {
                ++pi;
            }
        }

        DeferredResource dr{};
        dr.retire_val = 0u; // waits for next submit + completion so in-flight frames_[0..1] stay valid
        dr.image      = victim->second.image;
        dr.view       = victim->second.view;
        dr.memory     = victim->second.memory;
        dr.slot       = victim->second.slot;
        deferred_destroys_.push_back(dr);

        resident_vram_bytes_ = (resident_vram_bytes_ >= victim->second.vram_bytes)
                                   ? (resident_vram_bytes_ - victim->second.vram_bytes)
                                   : 0u;
        resident_.erase(victim);
    }
}

bool HdTexManager::stage_decoded_texture(DecodedUploadPayload& payload, uint64_t current_frame) noexcept {
    if (!payload.ok || payload.bytes.empty() || payload.mips.empty() ||
        device_ == VK_NULL_HANDLE || bindless_ == nullptr) {
        return false;
    }
    if (resident_.find(payload.canonical_key) != resident_.end()) {
        return true;
    }

    collect_garbage();
    evict_lru_if_needed(payload.bytes.size(), current_frame);

    const VkFormat vk_fmt = payload.is_bc7_gpu ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM;

    // 1) Create optimal device-local VkImage with full mip chain
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = vk_fmt;
    ici.extent        = {payload.width, payload.height, 1u};
    ici.mipLevels     = payload.mip_count;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage img = VK_NULL_HANDLE;
    if (vkCreateImage(device_, &ici, nullptr, &img) != VK_SUCCESS) return false;

    VkMemoryRequirements ireq{};
    vkGetImageMemoryRequirements(device_, img, &ireq);
    uint32_t imem_type = find_memory_type(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (imem_type == UINT32_MAX) {
        imem_type = find_memory_type(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (imem_type == UINT32_MAX) {
        vkDestroyImage(device_, img, nullptr);
        return false;
    }
    VkDeviceMemory imem = VK_NULL_HANDLE;
    VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, ireq.size, imem_type};
    if (vkAllocateMemory(device_, &imai, nullptr, &imem) != VK_SUCCESS) {
        vkDestroyImage(device_, img, nullptr);
        return false;
    }
    if (vkBindImageMemory(device_, img, imem, 0u) != VK_SUCCESS) {
        vkDestroyImage(device_, img, nullptr);
        vkFreeMemory(device_, imem, nullptr);
        return false;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image                           = img;
    ivci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format                          = vk_fmt;
    ivci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel   = 0u;
    ivci.subresourceRange.levelCount     = payload.mip_count;
    ivci.subresourceRange.baseArrayLayer = 0u;
    ivci.subresourceRange.layerCount     = 1u;

    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(device_, &ivci, nullptr, &view) != VK_SUCCESS) {
        vkDestroyImage(device_, img, nullptr);
        vkFreeMemory(device_, imem, nullptr);
        return false;
    }

    // 2) Allocate host-visible staging buffer for all mip levels (retired after GPU finishes copy)
    VkBuffer stag_buf = VK_NULL_HANDLE;
    VkDeviceMemory stag_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = static_cast<VkDeviceSize>(payload.bytes.size());
    bci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &stag_buf) != VK_SUCCESS) {
        vkDestroyImageView(device_, view, nullptr);
        vkDestroyImage(device_, img, nullptr);
        vkFreeMemory(device_, imem, nullptr);
        return false;
    }
    VkMemoryRequirements breq{};
    vkGetBufferMemoryRequirements(device_, stag_buf, &breq);
    const uint32_t smem_type = find_memory_type(
        breq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (smem_type == UINT32_MAX) {
        vkDestroyBuffer(device_, stag_buf, nullptr);
        vkDestroyImageView(device_, view, nullptr);
        vkDestroyImage(device_, img, nullptr);
        vkFreeMemory(device_, imem, nullptr);
        return false;
    }
    VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, breq.size, smem_type};
    if (vkAllocateMemory(device_, &smai, nullptr, &stag_mem) != VK_SUCCESS ||
        vkBindBufferMemory(device_, stag_buf, stag_mem, 0u) != VK_SUCCESS) {
        if (stag_mem != VK_NULL_HANDLE) vkFreeMemory(device_, stag_mem, nullptr);
        vkDestroyBuffer(device_, stag_buf, nullptr);
        vkDestroyImageView(device_, view, nullptr);
        vkDestroyImage(device_, img, nullptr);
        vkFreeMemory(device_, imem, nullptr);
        return false;
    }
    void* mapped = nullptr;
    if (vkMapMemory(device_, stag_mem, 0u, bci.size, 0u, &mapped) != VK_SUCCESS || mapped == nullptr) {
        vkDestroyBuffer(device_, stag_buf, nullptr);
        vkFreeMemory(device_, stag_mem, nullptr);
        vkDestroyImageView(device_, view, nullptr);
        vkDestroyImage(device_, img, nullptr);
        vkFreeMemory(device_, imem, nullptr);
        return false;
    }
    std::memcpy(mapped, payload.bytes.data(), payload.bytes.size());
    vkUnmapMemory(device_, stag_mem);

    // 3) Bindless slot allocation & descriptor update
    const uint32_t slot = bindless_->allocate_texture_slot();
    if (slot == VkBindlessTable::kInvalidSlot) {
        vkDestroyBuffer(device_, stag_buf, nullptr);
        vkFreeMemory(device_, stag_mem, nullptr);
        vkDestroyImageView(device_, view, nullptr);
        vkDestroyImage(device_, img, nullptr);
        vkFreeMemory(device_, imem, nullptr);
        return false;
    }
    bindless_->update_texture_view(slot, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // 4) Queue GPU transfer copy for next record_pending_uploads(cmd)
    PendingGpuUpload pu{};
    pu.image     = img;
    pu.mip_count = payload.mip_count;
    pu.staging   = stag_buf;
    pu.stag_mem  = stag_mem;
    pu.regions.reserve(payload.mip_count);
    for (uint32_t m = 0u; m < payload.mip_count; ++m) {
        const auto& ml = payload.mips[m];
        VkBufferImageCopy bic{};
        bic.bufferOffset      = static_cast<VkDeviceSize>(ml.byte_offset);
        bic.bufferRowLength   = 0u;
        bic.bufferImageHeight = 0u;
        bic.imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u};
        bic.imageOffset       = {0, 0, 0};
        bic.imageExtent       = {ml.width, ml.height, 1u};
        pu.regions.push_back(bic);
    }
    pending_uploads_.push_back(std::move(pu));

    HdResidentTexture rt{};
    rt.canonical_key   = payload.canonical_key;
    rt.width           = payload.width;
    rt.height          = payload.height;
    rt.mip_count       = payload.mip_count;
    rt.slot            = slot;
    rt.alpha_mode      = payload.alpha_mode;
    rt.min_ps2_alpha   = payload.min_ps2_alpha;
    rt.max_ps2_alpha   = payload.max_ps2_alpha;
    rt.is_bc7_gpu      = payload.is_bc7_gpu;
    rt.image           = img;
    rt.memory          = imem;
    rt.view            = view;
    rt.vram_bytes      = static_cast<std::size_t>(ireq.size);
    rt.last_used_frame = current_frame;

    resident_vram_bytes_ += rt.vram_bytes;
    resident_[payload.canonical_key] = rt;
    ++total_uploads_;
    return true;
}

void HdTexManager::pump_completed_uploads(uint64_t current_frame) noexcept {
    DecodedUploadPayload* raw_ptr = nullptr;
    while (completed_queue_.try_pop(raw_ptr)) {
        std::unique_ptr<DecodedUploadPayload> payload(raw_ptr);
        const uint64_t key = payload->canonical_key;
        pending_keys_.erase(key);
        if (resident_.find(key) != resident_.end()) {
            continue;
        }
        if (!payload->ok || !stage_decoded_texture(*payload, current_frame)) {
            failed_keys_.insert(key);
        }
    }
}

const HdResidentTexture* HdTexManager::resolve_or_request(
    uint64_t canonical_key, uint64_t current_frame) noexcept
{
    if (!has_pack() || canonical_key == 0u) return nullptr;

    pump_completed_uploads(current_frame);

    if (auto it = resident_.find(canonical_key); it != resident_.end()) {
        it->second.last_used_frame = current_frame;
        return &it->second;
    }

    if (failed_keys_.find(canonical_key) != failed_keys_.end()) {
        return nullptr;
    }

    const HdTexEntry* entry = pack_.find_texture(canonical_key);
    if (entry == nullptr) {
        return nullptr;
    }

    if (cfg_.sync_load) {
        std::unique_ptr<DecodedUploadPayload> payload;
        try {
            payload = decode_entry_from_disk(*entry);
        } catch (...) {
            failed_keys_.insert(canonical_key);
            return nullptr;
        }
        if (!payload || !payload->ok || !stage_decoded_texture(*payload, current_frame)) {
            failed_keys_.insert(canonical_key);
            return nullptr;
        }
        auto it = resident_.find(canonical_key);
        return (it != resident_.end()) ? &it->second : nullptr;
    }

    // Async non-blocking request on render thread
    if (pending_keys_.find(canonical_key) == pending_keys_.end()) {
        if (request_queue_.try_push(canonical_key)) {
            pending_keys_.insert(canonical_key);
            wake_worker();
        }
    }
    return nullptr;
}

void HdTexManager::record_pending_uploads(VkCommandBuffer cmd) noexcept {
    if (pending_uploads_.empty() || cmd == VK_NULL_HANDLE) return;

    pre_barriers_.clear();
    post_barriers_.clear();
    pre_barriers_.reserve(pending_uploads_.size());
    post_barriers_.reserve(pending_uploads_.size());

    for (const auto& pu : pending_uploads_) {
        VkImageMemoryBarrier2 pre{};
        pre.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre.srcStageMask        = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        pre.srcAccessMask       = 0;
        pre.dstStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
        pre.dstAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
        pre.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre.image               = pu.image;
        pre.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, pu.mip_count, 0u, 1u};
        pre_barriers_.push_back(pre);

        VkImageMemoryBarrier2 post = pre;
        post.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
        post.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        post.dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        post.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        post.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_barriers_.push_back(post);
    }

    VkDependencyInfo pre_dep{};
    pre_dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    pre_dep.imageMemoryBarrierCount = static_cast<uint32_t>(pre_barriers_.size());
    pre_dep.pImageMemoryBarriers    = pre_barriers_.data();
    vkCmdPipelineBarrier2(cmd, &pre_dep);

    for (const auto& pu : pending_uploads_) {
        vkCmdCopyBufferToImage(cmd, pu.staging, pu.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(pu.regions.size()), pu.regions.data());

        // Retire staging buffer once the submitted command buffer finishes on GPU
        DeferredResource dr{};
        dr.retire_val = 0u;
        dr.buffer     = pu.staging;
        dr.memory     = pu.stag_mem;
        deferred_destroys_.push_back(dr);
    }

    VkDependencyInfo post_dep{};
    post_dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    post_dep.imageMemoryBarrierCount = static_cast<uint32_t>(post_barriers_.size());
    post_dep.pImageMemoryBarriers    = post_barriers_.data();
    vkCmdPipelineBarrier2(cmd, &post_dep);

    pending_uploads_.clear();
}

void HdTexManager::mark_submitted(uint64_t signal_val) noexcept {
    if (signal_val > last_submitted_val_) {
        last_submitted_val_ = signal_val;
    }
    for (auto& dr : deferred_destroys_) {
        if (dr.retire_val == 0u) {
            dr.retire_val = signal_val;
        }
    }
}

void HdTexManager::collect_garbage() noexcept {
    if (deferred_destroys_.empty() || device_ == VK_NULL_HANDLE || timeline_sem_ == VK_NULL_HANDLE) {
        return;
    }
    uint64_t completed = 0u;
    if (vkGetSemaphoreCounterValue(device_, timeline_sem_, &completed) != VK_SUCCESS) {
        return;
    }
    std::size_t write_idx = 0u;
    for (std::size_t i = 0u; i < deferred_destroys_.size(); ++i) {
        auto& dr = deferred_destroys_[i];
        if (dr.retire_val > 0u && dr.retire_val <= completed) {
            destroy_deferred_entry(dr);
        } else {
            if (write_idx != i) deferred_destroys_[write_idx] = dr;
            ++write_idx;
        }
    }
    deferred_destroys_.resize(write_idx);
}

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::gs_vk
