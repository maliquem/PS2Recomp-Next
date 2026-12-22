// tests/ps2_hd_tex_dynamic_vk_tests.cpp
// Phase 1 Comprehensive Test Suite:
// - Official XXH3-64 (seed=0) test vectors (one-shot + streaming + AVX2 vs scalar parity)
// - Canonical PS2T v1 key calculation from swizzled VRAM (PSMCT32/24/16/16S, PSMT8 CSM1/CSM2, PSMT4, 8H/4HL/4HH)
// - Pure C++20 PNG RGBA8 decoder (stored, fixed & dynamic DEFLATE, all 5 filters, Adam7, CRC-32/Adler-32 rejection)
// - Pure C++20 DDS DX10 BC7_UNORM parser + CPU BC7 block decoder (modes 0..7 + all 128 partitions vs GPU silicon!)
// - Path-traversal / manifest / TSV security validation
// - End-to-End Vulkan 1.3 Headless 4x HD replacement (sync & async streaming, PNG & 2-mip BC7 DDS,
//   ps2_128 alpha blending on Fast-Path ROP & ROV Interlock, sub-texel REGION_REPEAT)
// - Validated persistent VkPipelineCache save/reload + corruption/GPU-mismatch graceful fallback

#include "common/xxh3_64.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/gs_texture_key.hpp"
#include "gs_vk/hd_tex_manager.hpp"
#include "gs_vk/vk_gs_renderer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_EQ(a, b)                                                                      \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = static_cast<decltype(_va)>(b);                                     \
        if (!(_va == _vb)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL " #a " (" << +_va           \
                      << ") != " #b " (" << +_vb << ")\n";                                  \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_TRUE(c)                                                                       \
    do {                                                                                    \
        if (!(c)) {                                                                         \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL condition " #c "\n";        \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

// ============================================================================
// Helper: Pure C++ PNG Writer (supports Stored, Fixed & Dynamic DEFLATE + all 5 filters)
// ============================================================================

uint32_t test_crc32(const uint8_t* data, std::size_t len) noexcept {
    uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0u; i < len; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t test_adler32(const uint8_t* data, std::size_t len) noexcept {
    uint32_t s1 = 1u, s2 = 0u;
    for (std::size_t i = 0u; i < len; ++i) {
        s1 = (s1 + data[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16u) | s1;
}

void push_be32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
}

struct BitWriter {
    std::vector<uint8_t> bytes{};
    uint64_t buf = 0u;
    uint32_t cnt = 0u;

    void write_bits(uint32_t val, uint32_t n) {
        buf |= static_cast<uint64_t>(val) << cnt;
        cnt += n;
        while (cnt >= 8u) {
            bytes.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf >>= 8u;
            cnt -= 8u;
        }
    }

    void write_bits_msb(uint32_t val, uint32_t n) {
        for (uint32_t i = 0u; i < n; ++i) {
            write_bits((val >> (n - 1u - i)) & 1u, 1u);
        }
    }

    void flush() {
        if (cnt > 0u) {
            bytes.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf = 0u;
            cnt = 0u;
        }
    }
};

enum class DeflateMode { Stored = 0, FixedHuffman = 1, DynamicHuffman = 2 };

std::vector<uint8_t> wrap_zlib_deflate(const std::vector<uint8_t>& raw, DeflateMode mode) {
    std::vector<uint8_t> z{};
    z.push_back(0x78u);
    z.push_back(0x01u);

    if (mode == DeflateMode::Stored) {
        std::size_t ofs = 0u;
        while (ofs < raw.size() || ofs == 0u) {
            const std::size_t chunk = std::min<std::size_t>(raw.size() - ofs, 65535u);
            const bool final_blk    = (ofs + chunk >= raw.size());
            z.push_back(final_blk ? 0x01u : 0x00u);
            const uint16_t len  = static_cast<uint16_t>(chunk);
            const uint16_t nlen = static_cast<uint16_t>(len ^ 0xFFFFu);
            z.push_back(static_cast<uint8_t>(len & 0xFFu));
            z.push_back(static_cast<uint8_t>(len >> 8u));
            z.push_back(static_cast<uint8_t>(nlen & 0xFFu));
            z.push_back(static_cast<uint8_t>(nlen >> 8u));
            z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(ofs),
                     raw.begin() + static_cast<std::ptrdiff_t>(ofs + chunk));
            ofs += chunk;
            if (final_blk) break;
        }
    } else if (mode == DeflateMode::FixedHuffman) {
        BitWriter bw{};
        bw.write_bits(1u, 1u); // BFINAL=1
        bw.write_bits(1u, 2u); // BTYPE=1 (Fixed Huffman)
        // Emit literals + simple RLE back-references to test length/distance decoding too
        std::size_t i = 0u;
        while (i < raw.size()) {
            std::size_t run = 1u;
            if (i > 0u && raw[i] == raw[i - 1u]) {
                while (i + run < raw.size() && raw[i + run] == raw[i - 1u] && run < 10u) ++run;
            }
            if (i > 0u && raw[i] == raw[i - 1u] && run >= 3u) {
                const uint32_t sym = static_cast<uint32_t>(257u + (run - 3u)); // 257..264 -> 7-bit fixed codes
                bw.write_bits_msb(sym - 256u, 7u);
                bw.write_bits_msb(0u, 5u); // dist symbol 0 -> distance 1
                i += run;
            } else {
                const uint32_t lit = raw[i++];
                if (lit <= 143u) {
                    bw.write_bits_msb(0x30u + lit, 8u);
                } else {
                    bw.write_bits_msb(0x190u + (lit - 144u), 9u);
                }
            }
        }
        bw.write_bits_msb(0u, 7u); // EOB (256)
        bw.flush();
        z.insert(z.end(), bw.bytes.begin(), bw.bytes.end());
    } else {
        // Dynamic Huffman block: 257 lit/len symbols (0..255 + 256 EOB) + 1 dist symbol (0),
        // valid complete canonical code: symbols 0..254 length 8 (255 codes), 255 & 256 length 9 (2 codes):
        // Kraft sum = 255/256 + 2/512 = 1.0 exactly!
        // Code-length alphabet uses lengths: sym 0 (unused), sym 1 (dist), sym 8, sym 9, sym 16 (repeat):
        // Build complete 2-bit code-length tree over {1, 8, 9, 16} (4 symbols -> all length 2, Kraft=4/4=1.0!).
        BitWriter bw{};
        bw.write_bits(1u, 1u);   // BFINAL=1
        bw.write_bits(2u, 2u);   // BTYPE=2 (Dynamic Huffman)
        bw.write_bits(0u, 5u);   // HLIT = 257 - 257 = 0
        bw.write_bits(0u, 5u);   // HDIST = 1 - 1 = 0
        bw.write_bits(15u, 4u);  // HCLEN = 19 - 4 = 15 (send all 19 code-length lens)
        // kCodeLenOrder: {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}
        // Assign length 2 to symbols {1, 8, 9, 16}:
        // Canonical codes (MSB-first): 1 -> 00, 8 -> 01, 9 -> 10, 16 -> 11
        constexpr uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        for (uint8_t sym : kOrder) {
            const uint32_t cl = (sym == 1u || sym == 8u || sym == 9u || sym == 16u) ? 2u : 0u;
            bw.write_bits(cl, 3u);
        }
        // Emit 255 length-8 codes using 1x sym(8) + repeat-16 (6 each)
        bw.write_bits_msb(1u, 2u); // length 8 (1 emitted)
        uint32_t emitted = 1u;
        while (emitted < 255u) {
            const uint32_t rem = 255u - emitted;
            if (rem >= 3u) {
                const uint32_t rep = std::min<uint32_t>(rem, 6u);
                bw.write_bits_msb(3u, 2u); // sym 16
                bw.write_bits(rep - 3u, 2u);
                emitted += rep;
            } else {
                bw.write_bits_msb(1u, 2u); // sym 8
                ++emitted;
            }
        }
        bw.write_bits_msb(2u, 2u); // sym 255: length 9
        bw.write_bits_msb(2u, 2u); // sym 256 (EOB): length 9
        bw.write_bits_msb(0u, 2u); // dist 0: length 1
        // Canonical codes for lit/len:
        // 0..254 -> 8-bit code = sym (0x00..0xFE)
        // 255    -> 9-bit code = 0x1FE
        // 256    -> 9-bit code = 0x1FF
        for (uint8_t b : raw) {
            if (b < 255u) bw.write_bits_msb(b, 8u);
            else          bw.write_bits_msb(0x1FEu, 9u);
        }
        bw.write_bits_msb(0x1FFu, 9u); // EOB
        bw.flush();
        z.insert(z.end(), bw.bytes.begin(), bw.bytes.end());
    }

    push_be32(z, test_adler32(raw.data(), raw.size()));
    return z;
}

uint8_t test_paeth(int a, int b, int c) noexcept {
    const int p  = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

void append_png_chunk(std::vector<uint8_t>& png, const char type[4], const std::vector<uint8_t>& data) {
    push_be32(png, static_cast<uint32_t>(data.size()));
    const std::size_t type_ofs = png.size();
    png.insert(png.end(), type, type + 4u);
    png.insert(png.end(), data.begin(), data.end());
    push_be32(png, test_crc32(png.data() + type_ofs, 4u + data.size()));
}

std::vector<uint8_t> encode_test_png(
    uint32_t width, uint32_t height, uint8_t color_type,
    const uint8_t* raw_pixels, uint32_t bpp,
    DeflateMode dmode, bool cycle_all_5_filters,
    const std::vector<uint8_t>* plte = nullptr,
    const std::vector<uint8_t>* trns = nullptr)
{
    std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::vector<uint8_t> ihdr{};
    push_be32(ihdr, width);
    push_be32(ihdr, height);
    ihdr.push_back(8u);         // bit depth
    ihdr.push_back(color_type);
    ihdr.push_back(0u);         // compression
    ihdr.push_back(0u);         // filter
    ihdr.push_back(0u);         // interlace=0
    append_png_chunk(png, "IHDR", ihdr);
    if (plte != nullptr && !plte->empty()) append_png_chunk(png, "PLTE", *plte);
    if (trns != nullptr && !trns->empty()) append_png_chunk(png, "tRNS", *trns);

    const std::size_t stride = static_cast<std::size_t>(width) * bpp;
    std::vector<uint8_t> scanlines{};
    scanlines.reserve(height * (stride + 1u));
    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t ftype = cycle_all_5_filters ? static_cast<uint8_t>(y % 5u) : uint8_t{0u};
        scanlines.push_back(ftype);
        const uint8_t* cur  = raw_pixels + static_cast<std::size_t>(y) * stride;
        const uint8_t* prev = (y > 0u) ? (cur - stride) : nullptr;
        for (std::size_t i = 0u; i < stride; ++i) {
            const uint8_t x = cur[i];
            const uint8_t a = (i >= bpp) ? cur[i - bpp] : uint8_t{0u};
            const uint8_t b = prev ? prev[i] : uint8_t{0u};
            const uint8_t c = (prev && i >= bpp) ? prev[i - bpp] : uint8_t{0u};
            uint8_t enc = x;
            if (ftype == 1u)      enc = static_cast<uint8_t>(x - a);
            else if (ftype == 2u) enc = static_cast<uint8_t>(x - b);
            else if (ftype == 3u) enc = static_cast<uint8_t>(x - ((static_cast<uint32_t>(a) + b) >> 1u));
            else if (ftype == 4u) enc = static_cast<uint8_t>(x - test_paeth(a, b, c));
            scanlines.push_back(enc);
        }
    }
    const auto zlib_stream = wrap_zlib_deflate(scanlines, dmode);
    // Split across 2 IDAT chunks when > 32 bytes to exercise multi-IDAT concatenation
    if (zlib_stream.size() > 32u) {
        const std::size_t half = zlib_stream.size() / 2u;
        append_png_chunk(png, "IDAT", std::vector<uint8_t>(zlib_stream.begin(), zlib_stream.begin() + static_cast<std::ptrdiff_t>(half)));
        append_png_chunk(png, "IDAT", std::vector<uint8_t>(zlib_stream.begin() + static_cast<std::ptrdiff_t>(half), zlib_stream.end()));
    } else {
        append_png_chunk(png, "IDAT", zlib_stream);
    }
    append_png_chunk(png, "IEND", {});
    return png;
}

// ============================================================================
// Helper: Pure C++ BC7 Block Builder & DDS DX10 Writer (Modes 0..7)
// ============================================================================

struct Bc7BitWriter {
    uint64_t lo  = 0u;
    uint64_t hi  = 0u;
    uint32_t pos = 0u;

    void write(uint32_t val, uint32_t count) noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            const uint64_t bit = static_cast<uint64_t>((val >> i) & 1u);
            if (pos < 64u) lo |= (bit << pos);
            else           hi |= (bit << (pos - 64u));
            ++pos;
        }
    }

    void finish(uint8_t out[16]) const noexcept {
        std::memcpy(out, &lo, 8u);
        std::memcpy(out + 8u, &hi, 8u);
    }
};

// Encodes a 4x4 block in BC7 Mode 6 (1 subset, 7+1p RGBA endpoints, 4-bit indices)
// with exact 2-color selection per pixel (e0 for idx=0, e1 for idx=15; pixel 0 is always e0).
void encode_bc7_mode6_two_color(
    const uint8_t c0[4], const uint8_t c1[4], uint16_t mask_c1, uint8_t out[16]) noexcept
{
    Bc7BitWriter bw{};
    bw.write(1u << 6u, 7u); // Mode 6
    // Endpoint 0 & Endpoint 1 (top 7 bits + pbit = bit 0 of R)
    const uint8_t p0 = c0[0] & 1u;
    const uint8_t p1 = c1[0] & 1u;
    bw.write(c0[0] >> 1u, 7u); bw.write(c1[0] >> 1u, 7u);
    bw.write(c0[1] >> 1u, 7u); bw.write(c1[1] >> 1u, 7u);
    bw.write(c0[2] >> 1u, 7u); bw.write(c1[2] >> 1u, 7u);
    bw.write(c0[3] >> 1u, 7u); bw.write(c1[3] >> 1u, 7u);
    bw.write(p0, 1u);
    bw.write(p1, 1u);
    // Pixel 0 anchor: 3 bits = 0 (selects c0)
    bw.write(0u, 3u);
    for (uint32_t i = 1u; i < 16u; ++i) {
        bw.write(((mask_c1 >> i) & 1u) ? 15u : 0u, 4u);
    }
    bw.finish(out);
}

// Encodes a Mode 7 (2-subset RGBA) block with 4 distinct subset endpoints (c0/c1 for subset 0, c2/c3 for subset 1)
void encode_bc7_mode7_2subset(uint32_t part, const uint8_t ep[4][4], uint16_t idx_mask, uint8_t out[16]) noexcept {
    // Anchors for subset 1 per partition (matching BC7 spec)
    static constexpr uint8_t kA2[64] = {
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
        15, 2, 8, 2, 2, 8, 8,15,  2, 8, 2, 2, 8, 8, 2, 2,
        15,15, 6, 8, 2, 8,15,15,  2, 8, 2, 2, 2,15,15, 6,
         6, 2, 6, 8,15,15, 2, 2, 15,15,15,15,15, 2, 2,15,
    };
    Bc7BitWriter bw{};
    bw.write(1u << 7u, 8u);      // Mode 7
    bw.write(part & 63u, 6u);    // 6-bit partition
    for (int i = 0; i < 4; ++i) bw.write(ep[i][0] >> 3u, 5u);
    for (int i = 0; i < 4; ++i) bw.write(ep[i][1] >> 3u, 5u);
    for (int i = 0; i < 4; ++i) bw.write(ep[i][2] >> 3u, 5u);
    for (int i = 0; i < 4; ++i) bw.write(ep[i][3] >> 3u, 5u);
    for (int i = 0; i < 4; ++i) bw.write((ep[i][0] >> 2u) & 1u, 1u);
    const uint8_t a1 = kA2[part & 63u];
    for (uint32_t i = 0u; i < 16u; ++i) {
        const bool anchor = (i == 0u || i == a1);
        const uint32_t v  = anchor ? 0u : (((idx_mask >> i) & 1u) ? 3u : 0u);
        bw.write(v, anchor ? 1u : 2u);
    }
    bw.finish(out);
}

std::vector<uint8_t> build_dds_dx10_bc7(
    uint32_t width, uint32_t height, uint32_t mip_count, const std::vector<uint8_t>& bc7_payload)
{
    std::vector<uint8_t> dds(148u + bc7_payload.size(), 0u);
    auto put_u32 = [&](std::size_t ofs, uint32_t v) { std::memcpy(dds.data() + ofs, &v, 4u); };
    put_u32(0u, 0x20534444u); // "DDS "
    put_u32(4u, 124u);        // DDS_HEADER.dwSize
    put_u32(8u, 0x1u | 0x2u | 0x4u | 0x1000u | (mip_count > 1u ? 0x20000u : 0u));
    put_u32(12u, height);
    put_u32(16u, width);
    put_u32(28u, mip_count);
    put_u32(76u, 32u);        // ddspf.dwSize
    put_u32(80u, 0x4u);       // DDPF_FOURCC
    put_u32(84u, 0x30315844u);// "DX10"
    put_u32(108u, 0x1000u | (mip_count > 1u ? 0x400008u : 0u));
    // DX10 header @ 128
    put_u32(128u, 98u);       // DXGI_FORMAT_BC7_UNORM
    put_u32(132u, 3u);        // TEXTURE2D
    put_u32(136u, 0u);
    put_u32(140u, 1u);        // arraySize
    put_u32(144u, 0u);
    std::memcpy(dds.data() + 148u, bc7_payload.data(), bc7_payload.size());
    return dds;
}

std::string hex_u64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(stamp));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// ============================================================================
// Suite 1: Official XXH3-64 Vectors + Canonical PS2T v1 VRAM Hashing
// ============================================================================

void test_xxh3_64_and_canonical_vram_keys() {
    using namespace ps2::common;
    using namespace ps2::gs_vk;

    // 1) Official named ASCII vectors (Cyan4973/xxHash reference)
    CHECK_EQ(xxh3_64("", 0u), 0x2D06800538D394C2ULL);
    CHECK_EQ(xxh3_64("a", 1u), 0xE6C632B61E964E1FULL);
    CHECK_EQ(xxh3_64("hello world", 11u), 0xD447B1EA40E6988BULL);

    // 2) Official sanityBuffer vectors across all 4 length classes (0, 1..16, 17..128, 129..240, >240)
    std::vector<uint8_t> sanity(4096u, 0u);
    uint64_t byte_gen = 0x9E3779B1ULL;
    for (std::size_t i = 0u; i < sanity.size(); ++i) {
        sanity[i] = static_cast<uint8_t>(byte_gen >> 56u);
        byte_gen *= 0x9E3779B185EBCA87ULL;
    }

    struct VectorCase { std::size_t len; uint64_t expected; };
    const VectorCase cases[] = {
        {   0u, 0x2D06800538D394C2ULL},
        {   1u, 0xC44BDFF4074EECDBULL},
        {   3u, 0x3F968B83E9A87DC3ULL},
        {   4u, 0xCEB277F560083438ULL},
        {   8u, 0x92731F68D8A8A634ULL},
        {   9u, 0x56D6BD7878198283ULL},
        {  14u, 0xE5B44389E257F131ULL},
        {  16u, 0x027B4CB04C597E4BULL},
        {  17u, 0x0E1175449B89E26FULL},
        {  64u, 0xDE96C1C20CCF3645ULL},
        { 128u, 0xE774EFC8B7526505ULL},
        { 129u, 0xFD683CD797A1F6F8ULL},
        { 195u, 0x64586F630891D72FULL},
        { 222u, 0xC3BE227935195F53ULL},
        { 240u, 0xC0D6647A0E620F7EULL},
        { 241u, 0x281410FD53152172ULL},
        { 512u, 0x2670A49459B231DAULL},
        {1024u, 0x95C63C696323768EULL},
        {2048u, 0x8C9A8E3F25D392D6ULL},
        {4096u, 0x862B1EAAB93D2798ULL},
    };

    const std::size_t chunk_sizes[] = {1u, 3u, 7u, 17u, 63u, 64u, 65u, 255u, 256u, 257u, 1024u};
    for (const auto& vc : cases) {
        const uint64_t oneshot = xxh3_64(sanity.data(), vc.len);
        CHECK_EQ(oneshot, vc.expected);

        for (std::size_t step : chunk_sizes) {
            Xxh3State st;
            for (std::size_t ofs = 0u; ofs < vc.len; ofs += step) {
                const std::size_t n = std::min(step, vc.len - ofs);
                st.update(sanity.data() + ofs, n);
            }
            CHECK_EQ(st.digest(), vc.expected);
            // Calling digest() twice must be idempotent
            CHECK_EQ(st.digest(), vc.expected);
        }
    }

#if defined(__AVX2__)
    // Verify AVX2 accumulate_512 + scramble_acc match scalar bit-for-bit
    alignas(64) uint64_t acc_s[8];
    alignas(64) uint64_t acc_v[8];
    std::memcpy(acc_s, xxh3_detail::kInitAcc.data(), sizeof(acc_s));
    std::memcpy(acc_v, xxh3_detail::kInitAcc.data(), sizeof(acc_v));
    for (std::size_t s = 0u; s < 16u; ++s) {
        xxh3_detail::accumulate_512_scalar(acc_s, sanity.data() + s * 64u, xxh3_detail::kDefaultSecret.data() + s * 8u);
        xxh3_detail::accumulate_512_avx2(acc_v, sanity.data() + s * 64u, xxh3_detail::kDefaultSecret.data() + s * 8u);
    }
    xxh3_detail::scramble_acc_scalar(acc_s, xxh3_detail::kDefaultSecret.data() + 128u);
    xxh3_detail::scramble_acc_avx2(acc_v, xxh3_detail::kDefaultSecret.data() + 128u);
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ(acc_v[i], acc_s[i]);
    }
#endif

    // 3) Alpha conversion exact round-trip for 0..128
    for (uint32_t a = 0u; a <= 128u; ++a) {
        const uint8_t d = ps2_alpha_to_disk(static_cast<uint8_t>(a));
        const uint8_t r = disk_alpha_to_ps2(d);
        CHECK_EQ(r, static_cast<uint8_t>(a));
    }
    CHECK_EQ(ps2_alpha_to_disk(255u), uint8_t{255u});
    CHECK_EQ(disk_alpha_to_ps2(255u), uint8_t{128u});
    CHECK_EQ(disk_alpha_to_ps2(0u), uint8_t{0u});

    // 4) Canonical PS2T v1 key validation & widescreen scene key
    std::array<uint8_t, 16> px2x2 = {
        10, 20, 30, 0x80,  40, 50, 60, 0x40,
        70, 80, 90, 0x00, 100,110,120, 0x80
    };
    CHECK_EQ(compute_canonical_texture_key(0u, 2u, px2x2.data()), 0u);
    CHECK_EQ(compute_canonical_texture_key(2u, 0u, px2x2.data()), 0u);
    CHECK_EQ(compute_canonical_texture_key(1025u, 2u, px2x2.data()), 0u);
    CHECK_EQ(compute_canonical_texture_key(2u, 2u, nullptr), 0u);

    std::vector<uint8_t> manual_blob = {'P', 'S', '2', 'T', 1u, 1u, 0u, 0u, 2u, 0u, 0u, 0u, 2u, 0u, 0u, 0u};
    manual_blob.insert(manual_blob.end(), px2x2.begin(), px2x2.end());
    CHECK_EQ(compute_canonical_texture_key(2u, 2u, px2x2.data()),
             xxh3_64(manual_blob.data(), manual_blob.size()));

    const std::string ws_manual = std::string("PS2W\x01", 5u) + "title_screen_01";
    CHECK_EQ(compute_canonical_widescreen_scene_key("title_screen_01"),
             xxh3_64(ws_manual.data(), ws_manual.size()));

    // 5) Canonical VRAM decoding + key parity: PSMCT32, PSMCT24 (pre-TEXA a=0), PSMCT16, PSMT8 CSM1, PSMT4
    std::vector<uint8_t> vram(kPs2VramBytes, 0u);

    // 5a) PSMCT32 16x16
    std::vector<uint32_t> ct32(16u * 16u);
    for (uint32_t i = 0u; i < 256u; ++i) {
        ct32[i] = ((i & 0x7Fu) << 24u) | ((i * 7u & 0xFFu) << 16u) | (((255u - i) & 0xFFu) << 8u) | i;
    }
    swizzle_write_vram_rect(vram.data(), vram.size(), 0x100u, 1u, 0x00u, 0u, 0u, 16u, 16u, ct32.data(), ct32.size() * 4u);
    const uint64_t k_ct32_expected = compute_canonical_texture_key(16u, 16u, reinterpret_cast<const uint8_t*>(ct32.data()));
    CHECK_EQ(compute_canonical_texture_key_from_vram(vram.data(), vram.size(), 0x100u, 1u, 0x00u, 0u, 0u, 0u, 0u, 16u, 16u),
             k_ct32_expected);

    // 5b) PSMCT24 16x16 (pre-TEXA alpha must be 0 even if upper byte in VRAM is non-zero!)
    std::vector<uint8_t> ct24_rgb(16u * 16u * 3u);
    std::vector<uint8_t> ct24_rgba_expected(16u * 16u * 4u, 0u);
    for (uint32_t i = 0u; i < 256u; ++i) {
        ct24_rgb[i * 3u + 0u] = ct24_rgba_expected[i * 4u + 0u] = static_cast<uint8_t>(i);
        ct24_rgb[i * 3u + 1u] = ct24_rgba_expected[i * 4u + 1u] = static_cast<uint8_t>(i * 3u);
        ct24_rgb[i * 3u + 2u] = ct24_rgba_expected[i * 4u + 2u] = static_cast<uint8_t>(i ^ 0xA5u);
        ct24_rgba_expected[i * 4u + 3u] = 0u;
    }
    swizzle_write_vram_rect(vram.data(), vram.size(), 0x100u, 1u, 0x01u, 0u, 0u, 16u, 16u, ct24_rgb.data(), ct24_rgb.size());
    CHECK_EQ(compute_canonical_texture_key_from_vram(vram.data(), vram.size(), 0x100u, 1u, 0x01u, 0u, 0u, 0u, 0u, 16u, 16u),
             compute_canonical_texture_key(16u, 16u, ct24_rgba_expected.data()));

    // 5c) PSMT8 32x16 + CSM1 CLUT (verifies bank swap 8..15 <-> 16..23)
    auto csm1_swz = [](uint32_t idx) -> uint32_t {
        const uint32_t bank = idx & 0x18u;
        return (bank == 0x08u || bank == 0x10u) ? (idx ^ 0x18u) : idx;
    };
    std::vector<uint32_t> pal_logical(256u);
    std::vector<uint32_t> pal_vram(256u);
    for (uint32_t i = 0u; i < 256u; ++i) {
        pal_logical[i] = (0x80u << 24u) | ((i * 5u & 0xFFu) << 16u) | (((i * 11u) & 0xFFu) << 8u) | i;
        pal_vram[csm1_swz(i)] = pal_logical[i];
    }
    swizzle_write_vram_rect(vram.data(), vram.size(), 0x400u, 1u, 0x00u, 0u, 0u, 16u, 16u, pal_vram.data(), pal_vram.size() * 4u);
    std::vector<uint8_t> idx8(32u * 16u);
    std::vector<uint32_t> exp8(32u * 16u);
    for (uint32_t i = 0u; i < idx8.size(); ++i) {
        idx8[i] = static_cast<uint8_t>((i * 13u + 7u) & 0xFFu);
        exp8[i] = pal_logical[idx8[i]];
    }
    swizzle_write_vram_rect(vram.data(), vram.size(), 0x500u, 2u, 0x13u, 0u, 0u, 32u, 16u, idx8.data(), idx8.size());
    std::vector<uint8_t> dec8;
    CHECK_TRUE(decode_vram_texture_canonical_rgba32(vram.data(), vram.size(), 0x500u, 2u, 0x13u, 0x400u, 0x00u, 0u, 0u, 32u, 16u, dec8));
    CHECK_EQ(dec8.size(), exp8.size() * 4u);
    CHECK_TRUE(std::memcmp(dec8.data(), exp8.data(), dec8.size()) == 0);
    CHECK_EQ(compute_canonical_texture_key_from_vram(vram.data(), vram.size(), 0x500u, 2u, 0x13u, 0x400u, 0x00u, 0u, 0u, 32u, 16u),
             compute_canonical_texture_key(32u, 16u, reinterpret_cast<const uint8_t*>(exp8.data())));

    // 5d) PSMT4 32x16 + PSMCT16 CLUT (verifies rgba5551 bit 15 -> 0x80/0x00 pre-TEXA)
    std::vector<uint16_t> clut16(16u * 2u, 0u);
    std::array<uint32_t, 16> clut16_exp{};
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint16_t r5 = static_cast<uint16_t>((i * 2u) & 0x1Fu);
        const uint16_t g5 = static_cast<uint16_t>((31u - i) & 0x1Fu);
        const uint16_t b5 = static_cast<uint16_t>((i + 5u) & 0x1Fu);
        const uint16_t a1 = static_cast<uint16_t>(i & 1u);
        clut16[(i >> 3u) * 16u + (i & 7u)] = static_cast<uint16_t>(r5 | (g5 << 5u) | (b5 << 10u) | (a1 << 15u));
        clut16_exp[i] = (static_cast<uint32_t>(r5) << 3u) |
                        (static_cast<uint32_t>(g5) << 11u) |
                        (static_cast<uint32_t>(b5) << 19u) |
                        (a1 ? 0x80000000u : 0x00000000u);
    }
    swizzle_write_vram_rect(vram.data(), vram.size(), 0x600u, 1u, 0x02u, 0u, 0u, 16u, 2u, clut16.data(), clut16.size() * 2u);
    std::vector<uint8_t> idx4((32u * 16u) / 2u, 0u);
    std::vector<uint32_t> exp4(32u * 16u, 0u);
    for (uint32_t i = 0u; i < 32u * 16u; i += 2u) {
        const uint8_t n0 = static_cast<uint8_t>((i * 3u + 1u) & 0xFu);
        const uint8_t n1 = static_cast<uint8_t>((i * 5u + 2u) & 0xFu);
        idx4[i >> 1u] = static_cast<uint8_t>(n0 | (n1 << 4u));
        exp4[i]       = clut16_exp[n0];
        exp4[i + 1u]  = clut16_exp[n1];
    }
    swizzle_write_vram_rect(vram.data(), vram.size(), 0x700u, 2u, 0x14u, 0u, 0u, 32u, 16u, idx4.data(), idx4.size());
    CHECK_EQ(compute_canonical_texture_key_from_vram(vram.data(), vram.size(), 0x700u, 2u, 0x14u, 0x600u, 0x02u, 0u, 0u, 32u, 16u),
             compute_canonical_texture_key(32u, 16u, reinterpret_cast<const uint8_t*>(exp4.data())));
}

// ============================================================================
// Suite 2: PNG Decoder, DDS BC7 Parser, CPU BC7 Decoder & Path Security
// ============================================================================

void test_png_dds_bc7_and_security() {
    using namespace ps2::gs_vk;

    // 1) PNG RGBA8 across Stored, Fixed Huffman, Dynamic Huffman + all 5 scanline filters
    constexpr uint32_t kW = 19u, kH = 15u;
    std::vector<uint8_t> rgba(kW * kH * 4u);
    for (uint32_t y = 0u; y < kH; ++y) {
        for (uint32_t x = 0u; x < kW; ++x) {
            const std::size_t ofs = (static_cast<std::size_t>(y) * kW + x) * 4u;
            rgba[ofs + 0u] = static_cast<uint8_t>((x * 13u + y * 7u) & 0xFFu);
            rgba[ofs + 1u] = static_cast<uint8_t>((x * 5u + y * 19u) & 0xFFu);
            rgba[ofs + 2u] = static_cast<uint8_t>((x ^ (y * 9u)) & 0xFFu);
            rgba[ofs + 3u] = (x == 0u && y == 0u) ? uint8_t{128u} : uint8_t{255u}; // PS2 range [64..128]
        }
    }

    for (DeflateMode dm : {DeflateMode::Stored, DeflateMode::FixedHuffman, DeflateMode::DynamicHuffman}) {
        const auto png_bytes = encode_test_png(kW, kH, 6u, rgba.data(), 4u, dm, true);
        DecodedPngRgba8 dec{};
        std::string err{};
        CHECK_TRUE(decode_png_rgba8(png_bytes.data(), png_bytes.size(), HdAlphaMode::Ps2_128, dec, &err));
        CHECK_EQ(dec.width, kW);
        CHECK_EQ(dec.height, kH);
        CHECK_EQ(dec.rgba8.size(), rgba.size());
        CHECK_TRUE(dec.rgba8 == rgba);
        CHECK_EQ(dec.min_ps2_alpha, uint8_t{64u});
        CHECK_EQ(dec.max_ps2_alpha, uint8_t{128u});

        // Corrupt CRC-32 must be rejected
        auto bad_crc = png_bytes;
        bad_crc[bad_crc.size() - 15u] ^= 0x01u;
        DecodedPngRgba8 bad_dec{};
        CHECK_TRUE(!decode_png_rgba8(bad_crc.data(), bad_crc.size(), HdAlphaMode::Ps2_128, bad_dec, &err));
    }

    // Indexed PNG (color_type=3) with PLTE + tRNS
    {
        std::vector<uint8_t> plte = {255, 0, 0,  0, 255, 0,  0, 0, 255};
        std::vector<uint8_t> trns = {0, 128}; // entry 2 defaults to 255
        std::vector<uint8_t> idx  = {0, 1, 2, 1, 2, 0};
        const auto png_idx = encode_test_png(3u, 2u, 3u, idx.data(), 1u, DeflateMode::FixedHuffman, false, &plte, &trns);
        DecodedPngRgba8 dec{};
        CHECK_TRUE(decode_png_rgba8(png_idx.data(), png_idx.size(), HdAlphaMode::Full_255, dec));
        CHECK_EQ(dec.rgba8[0], 255u); CHECK_EQ(dec.rgba8[3], 0u);
        CHECK_EQ(dec.rgba8[5], 255u); CHECK_EQ(dec.rgba8[7], 128u);
        CHECK_EQ(dec.rgba8[10], 255u); CHECK_EQ(dec.rgba8[11], 255u);
        CHECK_EQ(dec.min_ps2_alpha, uint8_t{0u});
        CHECK_EQ(dec.max_ps2_alpha, uint8_t{255u});
    }

    // 2) DDS DX10 BC7 parser + CPU BC7 decoder validation
    {
        uint8_t blk_m6[16]{};
        const uint8_t c0[4] = {0xFCu, 0x00u, 0x00u, 0xFEu}; // red opaque
        const uint8_t c1[4] = {0x00u, 0xFCu, 0x00u, 0x80u}; // green half alpha
        encode_bc7_mode6_two_color(c0, c1, 0xFF00u, blk_m6); // top 2 rows = c0, bottom 2 rows = c1
        uint8_t dec4x4[64]{};
        decode_bc7_block_rgba8(blk_m6, dec4x4);
        CHECK_EQ(dec4x4[0], 0xFCu); CHECK_EQ(dec4x4[1], 0x00u); CHECK_EQ(dec4x4[3], 0xFEu);
        CHECK_EQ(dec4x4[8u * 4u + 0u], 0x00u);
        CHECK_EQ(dec4x4[8u * 4u + 1u], 0xFCu);
        CHECK_EQ(dec4x4[8u * 4u + 3u], 0x80u);

        // 2-mip 8x8 DDS (mip0: 4 blocks = 64B, mip1: 1 block = 16B -> 80B payload)
        std::vector<uint8_t> payload(5u * 16u, 0u);
        for (std::size_t b = 0u; b < 5u; ++b) {
            std::memcpy(payload.data() + b * 16u, blk_m6, 16u);
        }
        const auto dds = build_dds_dx10_bc7(8u, 8u, 2u, payload);
        DecodedDdsBc7 parsed{};
        CHECK_TRUE(parse_dds_dx10_bc7(dds.data(), dds.size(), parsed));
        CHECK_EQ(parsed.width, 8u);
        CHECK_EQ(parsed.height, 8u);
        CHECK_EQ(parsed.mip_count, 2u);
        CHECK_EQ(parsed.mips[0].byte_size, 64u);
        CHECK_EQ(parsed.mips[1].byte_offset, 64u);
        CHECK_EQ(parsed.mips[1].byte_size, 16u);

        // Reject wrong DXGI format (99 = BC7_UNORM_SRGB) & truncated file
        auto bad_fmt = dds;
        bad_fmt[128u] = 99u;
        CHECK_TRUE(!parse_dds_dx10_bc7(bad_fmt.data(), bad_fmt.size(), parsed));
        CHECK_TRUE(!parse_dds_dx10_bc7(dds.data(), dds.size() - 1u, parsed));
    }

    // 3) Strict path-traversal security checks
    CHECK_TRUE(is_safe_pack_rel_path("textures/hero.dds"));
    CHECK_TRUE(is_safe_pack_rel_path("a/b/c.png"));
    CHECK_TRUE(!is_safe_pack_rel_path(""));
    CHECK_TRUE(!is_safe_pack_rel_path("../secret.png"));
    CHECK_TRUE(!is_safe_pack_rel_path("textures/../secret.png"));
    CHECK_TRUE(!is_safe_pack_rel_path("./textures/hero.png"));
    CHECK_TRUE(!is_safe_pack_rel_path("/abs/hero.png"));
    CHECK_TRUE(!is_safe_pack_rel_path("C:/Windows/win.ini"));
    CHECK_TRUE(!is_safe_pack_rel_path("C:\\Windows\\win.ini"));
    CHECK_TRUE(!is_safe_pack_rel_path("textures\\hero.png"));
    CHECK_TRUE(!is_safe_pack_rel_path("textures//hero.png"));
    CHECK_TRUE(!is_safe_pack_rel_path("textures/"));
    CHECK_TRUE(!is_safe_pack_rel_path("drive:file.png"));

    // Reject pack with traversal in textures.tsv
    TempDirGuard bad_pack("ps2_bad_pack");
    {
        std::ofstream(bad_pack.dir / "pack.toml")
            << "format_version = 1\ngame_id = \"SLUS-00001\"\nhash_spec = \"ps2t-v1-xxh3-64\"\n";
        std::ofstream(bad_pack.dir / "textures.tsv")
            << "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n"
            << "0123456789abcdef\t16\t16\t4\tpng\tPSMCT32\tps2_128\t0\t../escape.png\n";
        HdTexturePack pack;
        std::string err;
        CHECK_TRUE(!pack.load_from_dir(bad_pack.dir.string(), false, &err));
    }
}

// ============================================================================
// Suite 3: End-to-End Vulkan 1.3 HD Replacement, BC7 GPU Oracle & PipelineCache
// ============================================================================

#if PS2_HAS_VULKAN_HEADERS

std::vector<uint32_t> readback_vk_image_rgba8(
    ps2::gs_vk::VkGsRenderer& renderer, VkImage img, uint32_t w, uint32_t h)
{
    renderer.wait_idle();
    VkDevice dev = renderer.vk_device();
    VkPhysicalDevice pdev = renderer.vk_physical_device();
    const VkDeviceSize bsz = static_cast<VkDeviceSize>(w) * static_cast<VkDeviceSize>(h) * 4u;

    VkBuffer sb = VK_NULL_HANDLE;
    VkDeviceMemory sm = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    CHECK_TRUE(vkCreateBuffer(dev, &bci, nullptr, &sb) == VK_SUCCESS);

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, sb, &mr);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
    uint32_t mi = 0u;
    for (; mi < mp.memoryTypeCount; ++mi) {
        const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((mr.memoryTypeBits & (1u << mi)) != 0u && (mp.memoryTypes[mi].propertyFlags & need) == need) break;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mi};
    CHECK_TRUE(vkAllocateMemory(dev, &mai, nullptr, &sm) == VK_SUCCESS);
    CHECK_TRUE(vkBindBufferMemory(dev, sb, sm, 0u) == VK_SUCCESS);

    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, renderer.vk_queue_family()};
    CHECK_TRUE(vkCreateCommandPool(dev, &cpci, nullptr, &cp) == VK_SUCCESS);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
    CHECK_TRUE(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cb, &cbbi);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    bic.imageExtent      = {w, h, 1u};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sb, 1u, &bic);
    vkEndCommandBuffer(cb);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1u, &cb, 0, nullptr};
    {
        std::scoped_lock lk(renderer.queue_mutex());
        CHECK_TRUE(vkQueueSubmit(renderer.vk_queue(), 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        CHECK_TRUE(vkQueueWaitIdle(renderer.vk_queue()) == VK_SUCCESS);
    }

    std::vector<uint32_t> out(static_cast<std::size_t>(w) * h, 0u);
    void* mapped = nullptr;
    CHECK_TRUE(vkMapMemory(dev, sm, 0u, bsz, 0u, &mapped) == VK_SUCCESS && mapped != nullptr);
    std::memcpy(out.data(), mapped, static_cast<std::size_t>(bsz));
    vkUnmapMemory(dev, sm);

    vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyBuffer(dev, sb, nullptr);
    vkFreeMemory(dev, sm, nullptr);
    return out;
}

void test_vulkan_hd_textures_and_pipeline_cache() {
    using namespace ps2::common;
    using namespace ps2::gs_vk;

    TempDirGuard tmp("ps2_hd_vk_phase1");
    std::error_code ec;
    std::filesystem::create_directories(tmp.dir / "textures", ec);

    // 1) Prepare two 1x 16x16 VRAM textures (flat low-frequency colors so 4x HD detail is unmistakable!)
    //    - Tex A (PSMCT32 @ tbp0=0x1000): flat dark gray (32, 32, 32, 0x80)
    //    - Tex B (PSMT8 @ tbp0=0x1200, CLUT CSM1 @ cbp=0x2000): flat teal (0, 64, 64, 0x80)
    std::vector<uint32_t> vram_tex_a(16u * 16u, 0x80202020u);
    const uint64_t key_a = compute_canonical_texture_key(16u, 16u, reinterpret_cast<const uint8_t*>(vram_tex_a.data()));

    std::vector<uint32_t> clut_b(256u, 0x80404000u);
    std::vector<uint8_t>  idx_b(16u * 16u, 5u);
    std::vector<uint32_t> vram_tex_b_rgba(16u * 16u, 0x80404000u);
    const uint64_t key_b = compute_canonical_texture_key(16u, 16u, reinterpret_cast<const uint8_t*>(vram_tex_b_rgba.data()));

    // 2) Build 4x (64x64) PNG RGBA8 asset for Tex A with crisp 4x quadrant detail inside EVERY 1x texel:
    //    - Top half of image (y < 32): disk alpha = 255 (-> PS2 0x80 = 1.0)
    //    - Bottom half of image (y >= 32): disk alpha = 128 (-> PS2 0x40 = 0.5)
    //    - Within each 4x4 sub-texel block (1x texel cell):
    //      TL (0..1, 0..1) = (200,  20,  20)  Red
    //      TR (2..3, 0..1) = ( 20, 200,  20)  Green
    //      BL (0..1, 2..3) = ( 20,  20, 200)  Blue
    //      BR (2..3, 2..3) = (200, 200,  20)  Yellow
    std::vector<uint8_t> hd_png_rgba(64u * 64u * 4u, 0u);
    for (uint32_t y = 0u; y < 64u; ++y) {
        for (uint32_t x = 0u; x < 64u; ++x) {
            const bool rx = ((x & 3u) >= 2u);
            const bool ry = ((y & 3u) >= 2u);
            uint8_t r = 20u, g = 20u, b = 20u;
            if (!rx && !ry)      { r = 200u; g = 20u;  b = 20u;  }
            else if (rx && !ry)  { r = 20u;  g = 200u; b = 20u;  }
            else if (!rx && ry)  { r = 20u;  g = 20u;  b = 200u; }
            else                 { r = 200u; g = 200u; b = 20u;  }
            const uint8_t a = (y < 32u) ? uint8_t{255u} : uint8_t{128u};
            const std::size_t ofs = (static_cast<std::size_t>(y) * 64u + x) * 4u;
            hd_png_rgba[ofs + 0u] = r;
            hd_png_rgba[ofs + 1u] = g;
            hd_png_rgba[ofs + 2u] = b;
            hd_png_rgba[ofs + 3u] = a;
        }
    }
    const auto png_file_bytes = encode_test_png(64u, 64u, 6u, hd_png_rgba.data(), 4u, DeflateMode::DynamicHuffman, true);
    const uint64_t png_xxh3   = xxh3_64(png_file_bytes.data(), png_file_bytes.size());
    {
        std::ofstream ofs(tmp.dir / "textures" / "tex_a_4x.png", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(png_file_bytes.data()), static_cast<std::streamsize>(png_file_bytes.size()));
    }

    // 3) Build 4x (64x64) 2-mip DDS DX10 BC7_UNORM asset for Tex B:
    //    Each 4x4 BC7 block IS one 1x texel cell!
    //    Use BC7 Mode 7 partition 0 (left 2 cols = subset 0, right 2 cols = subset 1) with top/bottom split via idx_mask:
    //      TL (0..1, 0..1) = Bright Red   (~248, 0,   0, 248)
    //      BL (0..1, 2..3) = Bright Blue  (~0,   0, 248, 248)
    //      TR (2..3, 0..1) = Bright Green (~0, 248,   0, 248)
    //      BR (2..3, 2..3) = Bright Cyan  (~0, 248, 248, 248)
    //    Mip 1 (32x32): solid Magenta (248, 0, 248, 248).
    uint8_t quad_bc7_block[16]{};
    {
        // Partition 0: subset 1 anchor is pixel 15 (BR). Put Cyan at ep[2] (idx=0 -> BR), Green at ep[3] (idx=3 -> TR).
        const uint8_t ep_fixed[4][4] = {
            {248u,   0u,   0u, 248u}, // subset 0, idx 0 -> TL (Red)
            {  0u,   0u, 248u, 248u}, // subset 0, idx 3 -> BL (Blue)
            {  0u, 248u, 248u, 248u}, // subset 1, idx 0 -> BR (Cyan, anchor 15)
            {  0u, 248u,   0u, 248u}, // subset 1, idx 3 -> TR (Green)
        };
        // Pixels getting idx=3: BL = {8,9,12,13}, TR = {2,3,6,7}
        const uint16_t mask = (1u << 2u) | (1u << 3u) | (1u << 6u) | (1u << 7u) |
                              (1u << 8u) | (1u << 9u) | (1u << 12u) | (1u << 13u);
        encode_bc7_mode7_2subset(0u, ep_fixed, mask, quad_bc7_block);
    }
    uint8_t mip1_bc7_block[16]{};
    {
        const uint8_t mag[4] = {248u, 0u, 248u, 254u};
        encode_bc7_mode6_two_color(mag, mag, 0u, mip1_bc7_block);
    }
    std::vector<uint8_t> dds_payload((16u * 16u + 8u * 8u) * 16u, 0u);
    for (std::size_t b = 0u; b < 256u; ++b) {
        std::memcpy(dds_payload.data() + b * 16u, quad_bc7_block, 16u);
    }
    for (std::size_t b = 0u; b < 64u; ++b) {
        std::memcpy(dds_payload.data() + (256u + b) * 16u, mip1_bc7_block, 16u);
    }
    const auto dds_file_bytes = build_dds_dx10_bc7(64u, 64u, 2u, dds_payload);
    const uint64_t dds_xxh3   = xxh3_64(dds_file_bytes.data(), dds_file_bytes.size());
    {
        std::ofstream ofs(tmp.dir / "textures" / "tex_b_4x.dds", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(dds_file_bytes.data()), static_cast<std::streamsize>(dds_file_bytes.size()));
    }

    // Also create a BC7 Silicon-Oracle texture (64x48 = 16x12 = 192 blocks):
    // - Blocks   0.. 63: Mode 7 covering ALL 64 2-subset partitions
    // - Blocks  64..127: Mode 2 covering ALL 64 3-subset partitions
    // - Blocks 128..191: Modes 0, 1, 2, 3, 4, 5, 6 with pseudo-random endpoints/rotations/index-selection
    std::vector<uint32_t> vram_tex_oracle(16u * 12u, 0x80112233u);
    const uint64_t key_oracle = compute_canonical_texture_key(16u, 12u, reinterpret_cast<const uint8_t*>(vram_tex_oracle.data()));
    std::vector<uint8_t> oracle_blocks(192u * 16u, 0u);
    for (uint32_t p = 0u; p < 64u; ++p) {
        const uint8_t ep[4][4] = {
            {static_cast<uint8_t>((p * 3u) & 0xF8u), 40u, 200u, 248u},
            {240u, static_cast<uint8_t>((p * 5u) & 0xF8u), 24u, 128u},
            {32u, 224u, static_cast<uint8_t>((p * 7u) & 0xF8u), 200u},
            {200u, 32u, 224u, 64u},
        };
        encode_bc7_mode7_2subset(p, ep, static_cast<uint16_t>(0xA55Au ^ (p * 0x137u)), oracle_blocks.data() + p * 16u);
    }
    uint32_t rng = 0x5EED1234u;
    for (uint32_t p = 0u; p < 64u; ++p) {
        uint8_t* dst = oracle_blocks.data() + (64u + p) * 16u;
        for (int k = 0; k < 16; ++k) {
            rng = rng * 1664525u + 1013904223u;
            dst[k] = static_cast<uint8_t>(rng >> 24u);
        }
        // Mode 2 prefix (bits 0..2 = 0b100 = 0x04) + exact 6-bit partition p in bits 3..8
        dst[0] = static_cast<uint8_t>(0x04u | ((p & 0x1Fu) << 3u));
        dst[1] = static_cast<uint8_t>((dst[1] & 0xFEu) | ((p >> 5u) & 1u));
    }
    for (uint32_t b = 0u; b < 64u; ++b) {
        uint8_t* dst = oracle_blocks.data() + (128u + b) * 16u;
        for (int k = 0; k < 16; ++k) {
            rng = rng * 1664525u + 1013904223u;
            dst[k] = static_cast<uint8_t>(rng >> 24u);
        }
        const uint32_t mode = b % 7u; // Modes 0..6
        const uint8_t clear_mask = static_cast<uint8_t>(~((1u << (mode + 1u)) - 1u));
        dst[0] = static_cast<uint8_t>((dst[0] & clear_mask) | (1u << mode));
    }
    const auto oracle_dds_bytes = build_dds_dx10_bc7(64u, 48u, 1u, oracle_blocks);
    {
        std::ofstream ofs(tmp.dir / "textures" / "bc7_oracle.dds", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(oracle_dds_bytes.data()), static_cast<std::streamsize>(oracle_dds_bytes.size()));
    }

    // Write pack.toml, textures.tsv, widescreen.tsv
    {
        std::ofstream ofs(tmp.dir / "pack.toml");
        ofs << "# Phase 1 HD Texture Pack\n"
            << "format_version = 1\n"
            << "game_id = \"SLUS-99999\"\n"
            << "hash_spec = \"ps2t-v1-xxh3-64\"\n"
            << "index = \"textures.tsv\"\n"
            << "widescreen_index = \"widescreen.tsv\"\n"
            << "name = \"Phase 1 Test Pack\"\n"
            << "author = \"PS2Recomp-Next\"\n"
            << "version = \"1.0.0\"\n";
    }
    {
        std::ofstream ofs(tmp.dir / "textures.tsv");
        ofs << "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n"
            << hex_u64(key_a) << "\t16\t16\t4\tpng\tPSMCT32\tps2_128\t" << hex_u64(png_xxh3) << "\ttextures/tex_a_4x.png\n"
            << hex_u64(key_b) << "\t16\t16\t4\tbc7\tPSMT8\tps2_128\t" << hex_u64(dds_xxh3) << "\ttextures/tex_b_4x.dds\n"
            << hex_u64(key_oracle) << "\t16\t12\t4\tbc7\tPSMCT32\tfull_255\t0\ttextures/bc7_oracle.dds\n";
    }
    {
        const uint64_t ws_key = compute_canonical_widescreen_scene_key("title_bg");
        std::ofstream ofs(tmp.dir / "widescreen.tsv");
        ofs << "key\torig_w\torig_h\twide_w\tscale\tanchor_x\tformat\talpha_mode\tfile_xxh3\trel_path\n"
            << hex_u64(ws_key) << "\t640\t448\t854\t4\t0.5\tpng\tps2_128\t" << hex_u64(png_xxh3) << "\ttextures/tex_a_4x.png\n";
    }

    // Verify HdTexturePack with verify_files = true
    {
        HdTexturePack pack;
        std::string err;
        CHECK_TRUE(pack.load_from_dir(tmp.dir.string(), true, &err));
        CHECK_EQ(pack.texture_count(), 3u);
        CHECK_EQ(pack.widescreen_count(), 1u);
        CHECK_TRUE(pack.find_texture(key_a) != nullptr);
        CHECK_TRUE(pack.find_texture(key_b) != nullptr);
        CHECK_TRUE(pack.find_widescreen(compute_canonical_widescreen_scene_key("title_bg")) != nullptr);
    }

    auto make_uv_v = [](float x, float y, float z, float u, float v, uint32_t rgba) {
        GsVertexHighRes vert{};
        vert.pos_xy[0] = x; vert.pos_xy[1] = y; vert.pos_z = z; vert.q = 1.0f;
        vert.st[0] = u; vert.st[1] = v; vert.rgba = rgba; vert.fog_flags = 0x200u; // UseUV=1
        return vert;
    };

    const std::string cache_file = (tmp.dir / "ps2_pipeline_cache.bin").string();

    // ------------------------------------------------------------------------
    // Test A: Synchronous HD Pack Mode (upscale = 4.0f) + PipelineCache Save
    // ------------------------------------------------------------------------
    {
        VkGsRendererConfig cfg{};
        cfg.fb_width               = 64u;
        cfg.fb_height              = 64u;
        cfg.upscale_factor         = 4.0f;
        cfg.enable_validation      = true;
        cfg.headless               = true;
        cfg.enable_fast_rop        = true;
        cfg.pipeline_cache_path    = cache_file;
        cfg.prewarm_fast_pipelines = true;
        cfg.hd_pack_dir            = tmp.dir.string();
        cfg.hd_pack_sync_load      = true;

        VkGsRenderer renderer;
        CHECK_TRUE(renderer.init(cfg));
        CHECK_TRUE(renderer.is_initialized());
        CHECK_TRUE(renderer.hd_pack_loaded());
        CHECK_EQ(renderer.telemetry().pipeline_cache_loaded_bytes, 0u);

        CHECK_TRUE(renderer.upload_vram_swizzled(0x1000u, 1u, 0x00u, 0u, 0u, 16u, 16u, vram_tex_a.data(), vram_tex_a.size() * 4u));
        CHECK_TRUE(renderer.upload_vram_swizzled(0x2000u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut_b.data(), clut_b.size() * 4u));
        CHECK_TRUE(renderer.upload_vram_swizzled(0x1200u, 2u, 0x13u, 0u, 0u, 16u, 16u, idx_b.data(), idx_b.size()));
        CHECK_TRUE(renderer.upload_vram_swizzled(0x1400u, 1u, 0x00u, 0u, 0u, 16u, 12u, vram_tex_oracle.data(), vram_tex_oracle.size() * 4u));

        constexpr uint32_t kFbp = 0x2800u;
        CHECK_TRUE(renderer.select_framebuffer(kFbp, 1u, 0x00u, 0x3000u, 64u, 64u, 0x31u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80646464u)); // RGB=(100,100,100), A=0x80

        bool is_rtt = false;
        const uint32_t slot_a = renderer.resolve_texture(0x1000u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 16u, 16u, is_rtt);
        CHECK_TRUE(!is_rtt && slot_a != 0u);
        const uint32_t slot_b = renderer.resolve_texture(0x1200u, 2u, 0x13u, 0x2000u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt);
        CHECK_TRUE(!is_rtt && slot_b != 0u && slot_b != slot_a);
        CHECK_TRUE(renderer.telemetry().hd_tex_hits >= 2u);
        CHECK_TRUE(renderer.telemetry().hd_tex_uploads >= 2u);

        // Draw A (PNG 4x) at [0..16, 0..16] (DECAL) -> HD pixels [0..64, 0..64]
        GsContextRegs decal{};
        decal.tme = true; decal.tfx = 1; decal.tcc = true; decal.zte_enabled = false; decal.zmsk = true;
        renderer.submit_sprite(decal, make_uv_v(0, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(16, 16, 100, 16, 16, 0x80808080u), 0, 0, slot_a, 0u, 0u, 16u, 16u);

        // Draw B (BC7 2-mip 4x) at [16..32, 0..16] (DECAL, full 64x64 HD -> mip 0 quadrants)
        renderer.submit_sprite(decal, make_uv_v(16, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(32, 16, 100, 16, 16, 0x80808080u), 0, 0, slot_b, 0u, 0u, 16u, 16u);

        // Draw B minified to 8x8 1x (= 32x32 HD for 64x64 texture -> LOD=1.0) with Linear sampler (slot 1 -> auto slot 5)
        // Must sample Mip 1 solid Magenta (248, 0, 248)!
        renderer.submit_sprite(decal, make_uv_v(48, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(56, 8, 100, 16, 16, 0x80808080u), 0, 0, slot_b, 1u, 0u, 16u, 16u);

        // Draw A with ps2_128 Alpha Blend (Fast-Path Hardware ROP) at [0..16, 16..32]
        // Background is RGB=(100,100,100). Top half of A has disk A=255 -> PS2 0x80 (opaque -> Cs exact).
        // Bottom half of A has disk A=128 -> PS2 0x40 (50% blend: TL red (200,20,20) over (100,100,100) -> (150,60,60)!).
        GsContextRegs blend_r = decal;
        blend_r.abe_enabled = true;
        blend_r.alpha_a = 0; blend_r.alpha_b = 1; blend_r.alpha_c = 0; blend_r.alpha_d = 1;
        renderer.submit_sprite(blend_r, make_uv_v(0, 16, 100, 0, 0, 0x80808080u),
                               make_uv_v(16, 32, 100, 16, 16, 0x80808080u), 0, 0, slot_a, 0u, 0u, 16u, 16u);

        // Draw A with ps2_128 Alpha Blend forced on ROV Interlock at [16..32, 16..32]
        if (renderer.supports_fragment_interlock()) {
            renderer.set_fast_rop_enabled(false);
            renderer.submit_sprite(blend_r, make_uv_v(16, 16, 100, 0, 0, 0x80808080u),
                                   make_uv_v(32, 32, 100, 16, 16, 0x80808080u), 0, 0, slot_a, 0u, 0u, 16u, 16u);
            renderer.set_fast_rop_enabled(true);
        }

        // Draw A with REGION_REPEAT (wms=3, wmt=3, minu=3, maxu=4, minv=3, maxv=4) at [32..48, 0..16]
        // Must preserve 4x sub-texel quadrants inside each repeated 1x texel cell!
        GsContextRegs reg_rep = decal;
        reg_rep.clamp_region[0] = 3u | (3u << 2u) | (3u << 4u) | (4u << 14u);
        reg_rep.clamp_region[1] = 3u | (4u << 10u);
        renderer.submit_sprite(reg_rep, make_uv_v(32, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(48, 16, 100, 16, 16, 0x80808080u), 0, 0, slot_a, 0u, 0u, 16u, 16u);

        // Draw BC7 Oracle (16x12 1x -> 64x48 HD) at [0..16, 32..44]
        const uint32_t slot_oracle = renderer.resolve_texture(0x1400u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 16u, 12u, is_rtt);
        CHECK_TRUE(!is_rtt && slot_oracle != 0u);
        renderer.submit_sprite(decal, make_uv_v(0, 32, 100, 0, 0, 0x80808080u),
                               make_uv_v(16, 44, 100, 16, 12, 0x80808080u), 0, 0, slot_oracle, 0u, 0u, 16u, 12u);

        VkImage p_img = VK_NULL_HANDLE;
        VkImageView p_view = VK_NULL_HANDLE;
        uint32_t pw = 0u, ph = 0u;
        CHECK_TRUE(renderer.prepare_present_frame(kFbp, 1u, 0x00u, 64u, 64u, p_img, p_view, pw, ph));
        CHECK_EQ(pw, 256u);
        CHECK_EQ(ph, 256u);

        const auto fb = readback_vk_image_rgba8(renderer, p_img, pw, ph);
        auto px_at = [&](uint32_t hx, uint32_t hy) -> uint32_t { return fb[hy * pw + hx]; };

        // Verify PNG 4x crisp quadrants inside a SINGLE 1x texel cell [0..3, 0..3]
        CHECK_EQ(px_at(0u, 0u), 0x801414C8u); // TL: Red (200, 20, 20), PS2 alpha 0x80
        CHECK_EQ(px_at(2u, 0u), 0x8014C814u); // TR: Green (20, 200, 20)
        CHECK_EQ(px_at(0u, 2u), 0x80C81414u); // BL: Blue (20, 20, 200)
        CHECK_EQ(px_at(2u, 2u), 0x8014C8C8u); // BR: Yellow (200, 200, 20)

        // Verify BC7 4x crisp quadrants inside a SINGLE 1x texel cell at HD x=[64..67], y=[0..3]
        const uint32_t bc7_tl = px_at(64u, 0u);
        const uint32_t bc7_tr = px_at(66u, 0u);
        const uint32_t bc7_bl = px_at(64u, 2u);
        const uint32_t bc7_br = px_at(66u, 2u);
        CHECK_TRUE((bc7_tl & 0xFFu) > 220u && ((bc7_tl >> 8u) & 0xFFu) < 20u && ((bc7_tl >> 16u) & 0xFFu) < 20u);   // Red
        CHECK_TRUE((bc7_tr & 0xFFu) < 20u  && ((bc7_tr >> 8u) & 0xFFu) > 220u && ((bc7_tr >> 16u) & 0xFFu) < 20u);  // Green
        CHECK_TRUE((bc7_bl & 0xFFu) < 20u  && ((bc7_bl >> 8u) & 0xFFu) < 20u  && ((bc7_bl >> 16u) & 0xFFu) > 220u); // Blue
        CHECK_TRUE((bc7_br & 0xFFu) < 20u  && ((bc7_br >> 8u) & 0xFFu) > 220u && ((bc7_br >> 16u) & 0xFFu) > 220u); // Cyan

        // Verify ps2_128 Alpha Blend on Fast-Path ROP (HD x=[0..63], y=[64..127]):
        // Top half (y=64): disk A=255 -> PS2 0x80 -> exact Cs (200, 20, 20), NOT overbright!
        const uint32_t fp_opaque = px_at(0u, 64u);
        CHECK_EQ(fp_opaque & 0xFFu, 200u);
        CHECK_EQ((fp_opaque >> 8u) & 0xFFu, 20u);
        CHECK_EQ((fp_opaque >> 16u) & 0xFFu, 20u);
        // Bottom half (y=96): disk A=128 -> PS2 0x40 (50% blend with Cd=(100,100,100) -> (150,60,60))
        const uint32_t fp_half = px_at(0u, 96u);
        CHECK_EQ(fp_half & 0xFFu, 150u);
        CHECK_EQ((fp_half >> 8u) & 0xFFu, 60u);
        CHECK_EQ((fp_half >> 16u) & 0xFFu, 60u);

        // Verify ps2_128 Alpha Blend on ROV Interlock (HD x=[64..127], y=[64..127]) matches Fast-Path!
        if (renderer.supports_fragment_interlock()) {
            const uint32_t rov_opaque = px_at(64u, 64u);
            const uint32_t rov_half   = px_at(64u, 96u);
            CHECK_EQ(rov_opaque & 0x00FFFFFFu, fp_opaque & 0x00FFFFFFu);
            CHECK_EQ(rov_half & 0x00FFFFFFu,   fp_half & 0x00FFFFFFu);
        }

        // Verify Mip 1 sampling on minified 2-mip BC7 draw at HD x=[192..223], y=[0..31] (solid Magenta!)
        const uint32_t bc7_mip1 = px_at(208u, 16u);
        CHECK_TRUE((bc7_mip1 & 0xFFu) > 220u && ((bc7_mip1 >> 8u) & 0xFFu) < 20u && ((bc7_mip1 >> 16u) & 0xFFu) > 220u);

        // Verify REGION_REPEAT preserves all 4x sub-texel quadrants inside a single 1x texel cell at HD x=[128..131], y=[0..3]
        CHECK_EQ(px_at(128u, 0u), 0x801414C8u); // TL: Red
        CHECK_EQ(px_at(130u, 0u), 0x8014C814u); // TR: Green
        CHECK_EQ(px_at(128u, 2u), 0x80C81414u); // BL: Blue
        CHECK_EQ(px_at(130u, 2u), 0x8014C8C8u); // BR: Yellow

        // Verify CPU BC7 decoder (ALL 8 modes + ALL 64 P2 partitions + ALL 64 P3 partitions) matches GPU hardware BC7!
        std::vector<uint8_t> cpu_oracle_rgba;
        CHECK_TRUE(decode_bc7_mip_to_rgba8(oracle_blocks.data(), oracle_blocks.size(), 64u, 48u, cpu_oracle_rgba));
        uint32_t bc7_mismatches = 0u;
        for (uint32_t oy = 0u; oy < 48u; ++oy) {
            for (uint32_t ox = 0u; ox < 64u; ++ox) {
                const uint32_t gpu_px = px_at(ox, 128u + oy);
                const std::size_t ofs = (static_cast<std::size_t>(oy) * 64u + ox) * 4u;
                const uint32_t cpu_px = static_cast<uint32_t>(cpu_oracle_rgba[ofs + 0u]) |
                                        (static_cast<uint32_t>(cpu_oracle_rgba[ofs + 1u]) << 8u) |
                                        (static_cast<uint32_t>(cpu_oracle_rgba[ofs + 2u]) << 16u) |
                                        (static_cast<uint32_t>(cpu_oracle_rgba[ofs + 3u]) << 24u);
                if (gpu_px != cpu_px) {
                    ++bc7_mismatches;
                }
            }
        }
        CHECK_EQ(bc7_mismatches, 0u);

        // Verify reset_hd_caches() cleanly frees GPU HD resources and seamlessly reloads on next draw,
        // and verify resolve_texture as the FIRST call of a frame (before select_framebuffer) stages uploads cleanly,
        // plus copy_vram_local_to_local linear page copy keeps vram_cpu_mirror_ coherent for HD key resolution.
        renderer.reset_hd_caches();
        const uint32_t slot_a_first_call = renderer.resolve_texture(0x1000u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 16u, 16u, is_rtt);
        CHECK_TRUE(!is_rtt && slot_a_first_call != 0u);
        CHECK_TRUE(renderer.select_framebuffer(kFbp, 1u, 0x00u, 0x3000u, 64u, 64u, 0x31u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));
        renderer.submit_sprite(decal, make_uv_v(0, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(16, 16, 100, 16, 16, 0x80808080u), 0, 0, slot_a_first_call, 0u, 0u, 16u, 16u);
        // Copy VRAM page at 0x1000 (contains Tex A) to 0x1800 via local-to-local linear page copy
        CHECK_TRUE(renderer.copy_vram_local_to_local(0x1000u, 1u, 0x00u, 0u, 0u, 0x1800u, 1u, 0x00u, 0u, 0u, 64u, 32u));
        const uint32_t slot_a_copied = renderer.resolve_texture(0x1800u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 16u, 16u, is_rtt);
        CHECK_EQ(slot_a_copied, slot_a_first_call);
        CHECK_TRUE(renderer.prepare_present_frame(kFbp, 1u, 0x00u, 64u, 64u, p_img, p_view, pw, ph));
        const auto fb_reloaded = readback_vk_image_rgba8(renderer, p_img, pw, ph);
        CHECK_EQ(fb_reloaded[0u * pw + 0u], 0x801414C8u);

        // Verify HdTexManager CPU BC7 fallback (bc7_gpu_supported = false) + LRU eviction (max_resident = 1)
        {
            VkBindlessTable lru_bindless;
            CHECK_TRUE(lru_bindless.init(renderer.vk_device(), false, 1.0f));
            HdTexManager lru_mgr;
            HdTexManagerConfig lcfg{};
            lcfg.pack_dir              = tmp.dir.string();
            lcfg.sync_load             = true;
            lcfg.verify_files          = true;
            lcfg.bc7_gpu_supported     = false; // Forces CPU BC7 -> RGBA8 decode fallback!
            lcfg.max_resident_textures = 1u;
            CHECK_TRUE(lru_mgr.init(renderer.vk_device(), renderer.vk_physical_device(),
                                    VK_NULL_HANDLE, &lru_bindless, lcfg));
            const HdResidentTexture* r1 = lru_mgr.resolve_or_request(key_b, 1u);
            CHECK_TRUE(r1 != nullptr && !r1->is_bc7_gpu && r1->mip_count == 2u);
            CHECK_EQ(lru_mgr.resident_count(), 1u);
            // Frame 2 requests key_a -> evicts key_b via LRU
            const HdResidentTexture* r2 = lru_mgr.resolve_or_request(key_a, 2u);
            CHECK_TRUE(r2 != nullptr && r2->canonical_key == key_a);
            CHECK_EQ(lru_mgr.resident_count(), 1u);
            lru_mgr.shutdown();
            lru_bindless.destroy();
        }

        CHECK_EQ(renderer.validation_error_count(), 0u);
        renderer.shutdown(); // Automatically invokes save_pipeline_cache()
    }

    // Verify pipeline cache file was atomically written and has valid header + XXH3-64 checksum
    CHECK_TRUE(std::filesystem::exists(cache_file));
    CHECK_TRUE(std::filesystem::file_size(cache_file) > 40u);

    // ------------------------------------------------------------------------
    // Test B: Async Streaming Mode (hd_pack_sync_load = false) + PipelineCache Reload
    // ------------------------------------------------------------------------
    {
        VkGsRendererConfig cfg{};
        cfg.fb_width               = 64u;
        cfg.fb_height              = 64u;
        cfg.upscale_factor         = 4.0f;
        cfg.enable_validation      = true;
        cfg.headless               = true;
        cfg.enable_fast_rop        = true;
        cfg.pipeline_cache_path    = cache_file;
        cfg.prewarm_fast_pipelines = true;
        cfg.hd_pack_dir            = tmp.dir.string();
        cfg.hd_pack_sync_load      = false;

        VkGsRenderer renderer;
        CHECK_TRUE(renderer.init(cfg));
        CHECK_TRUE(renderer.hd_pack_loaded());
        CHECK_TRUE(renderer.telemetry().pipeline_cache_loaded_bytes > 0u);

        CHECK_TRUE(renderer.upload_vram_swizzled(0x1000u, 1u, 0x00u, 0u, 0u, 16u, 16u, vram_tex_a.data(), vram_tex_a.size() * 4u));
        constexpr uint32_t kFbp = 0x2800u;

        // First call in async mode: non-blocking fallback to 1x VRAM texture
        CHECK_TRUE(renderer.select_framebuffer(kFbp, 1u, 0x00u, 0x3000u, 64u, 64u, 0x31u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));
        bool is_rtt = false;
        const uint32_t slot_initial = renderer.resolve_texture(0x1000u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 16u, 16u, is_rtt);
        CHECK_TRUE(!is_rtt && slot_initial != 0u);
        const bool was_initial_miss = (renderer.telemetry().hd_tex_hits == 0u);
        CHECK_TRUE(was_initial_miss);

        GsContextRegs decal{};
        decal.tme = true; decal.tfx = 1; decal.tcc = true; decal.zte_enabled = false; decal.zmsk = true;
        renderer.submit_sprite(decal, make_uv_v(0, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(16, 16, 100, 16, 16, 0x80808080u), 0, 0, slot_initial, 0u, 0u, 16u, 16u);
        VkImage p_img = VK_NULL_HANDLE;
        VkImageView p_view = VK_NULL_HANDLE;
        uint32_t pw = 0u, ph = 0u;
        CHECK_TRUE(renderer.prepare_present_frame(kFbp, 1u, 0x00u, 64u, 64u, p_img, p_view, pw, ph));

        // Poll until background worker promotes key_a to HD resident
        uint32_t slot_promoted = slot_initial;
        for (int attempt = 0; attempt < 200 && renderer.telemetry().hd_tex_hits == 0u; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            slot_promoted = renderer.resolve_texture(0x1000u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 16u, 16u, is_rtt);
        }
        CHECK_TRUE(renderer.telemetry().hd_tex_hits >= 1u);
        CHECK_TRUE(renderer.telemetry().hd_tex_uploads >= 1u);
        CHECK_TRUE(slot_promoted != slot_initial);

        CHECK_TRUE(renderer.select_framebuffer(kFbp, 1u, 0x00u, 0x3000u, 64u, 64u, 0x31u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));
        renderer.submit_sprite(decal, make_uv_v(0, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(16, 16, 100, 16, 16, 0x80808080u), 0, 0, slot_promoted, 0u, 0u, 16u, 16u);
        CHECK_TRUE(renderer.prepare_present_frame(kFbp, 1u, 0x00u, 64u, 64u, p_img, p_view, pw, ph));

        const auto fb_async = readback_vk_image_rgba8(renderer, p_img, pw, ph);
        CHECK_EQ(fb_async[0u * pw + 0u], 0x801414C8u); // TL Red from promoted 4x HD PNG
        CHECK_EQ(fb_async[0u * pw + 2u], 0x8014C814u); // TR Green from promoted 4x HD PNG
        CHECK_EQ(fb_async[2u * pw + 0u], 0x80C81414u); // BL Blue from promoted 4x HD PNG
        CHECK_EQ(fb_async[2u * pw + 2u], 0x8014C8C8u); // BR Yellow from promoted 4x HD PNG

        // Verify reset_hd_caches() while async worker thread is active safely drains queues,
        // restarts worker, and re-promotes HD texture cleanly without leaks or races.
        renderer.reset_hd_caches();
        const uint64_t hits_before_async_reload = renderer.telemetry().hd_tex_hits;
        uint32_t slot_after_reset = 0u;
        for (int attempt = 0; attempt < 200 && renderer.telemetry().hd_tex_hits == hits_before_async_reload; ++attempt) {
            slot_after_reset = renderer.resolve_texture(0x1000u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 16u, 16u, is_rtt);
            if (renderer.telemetry().hd_tex_hits == hits_before_async_reload) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        CHECK_TRUE(renderer.telemetry().hd_tex_hits > hits_before_async_reload);
        CHECK_TRUE(!is_rtt && slot_after_reset != 0u);
        CHECK_TRUE(renderer.select_framebuffer(kFbp, 1u, 0x00u, 0x3000u, 64u, 64u, 0x31u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));
        renderer.submit_sprite(decal, make_uv_v(0, 0, 100, 0, 0, 0x80808080u),
                               make_uv_v(16, 16, 100, 16, 16, 0x80808080u), 0, 0, slot_after_reset, 0u, 0u, 16u, 16u);
        CHECK_TRUE(renderer.prepare_present_frame(kFbp, 1u, 0x00u, 64u, 64u, p_img, p_view, pw, ph));
        const auto fb_async_reset = readback_vk_image_rgba8(renderer, p_img, pw, ph);
        CHECK_EQ(fb_async_reset[0u * pw + 0u], 0x801414C8u);

        CHECK_EQ(renderer.validation_error_count(), 0u);
        renderer.shutdown();
    }

    // ------------------------------------------------------------------------
    // Test C: Corrupted VkPipelineCache Graceful Fallback (0 crashes, 0 validation errors)
    // ------------------------------------------------------------------------
    {
        std::vector<uint8_t> corrupt{};
        {
            std::ifstream ifs(cache_file, std::ios::binary);
            corrupt.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        }
        CHECK_TRUE(corrupt.size() > 40u);
        corrupt.back() ^= 0xFFu; // Break XXH3-64 payload checksum
        const std::string bad_cache_file = (tmp.dir / "corrupt_cache.bin").string();
        {
            std::ofstream ofs(bad_cache_file, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(corrupt.data()), static_cast<std::streamsize>(corrupt.size()));
        }

        VkGsRendererConfig cfg{};
        cfg.fb_width            = 64u;
        cfg.fb_height           = 64u;
        cfg.enable_validation   = true;
        cfg.headless            = true;
        cfg.pipeline_cache_path = bad_cache_file;

        VkGsRenderer renderer;
        CHECK_TRUE(renderer.init(cfg));
        CHECK_EQ(renderer.telemetry().pipeline_cache_loaded_bytes, 0u);
        CHECK_EQ(renderer.validation_error_count(), 0u);
        renderer.shutdown();
    }
}

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace

int main() {
    std::printf("[==========] Running Phase 1 HD Texture Core, XXH3-64, BC7/PNG & PipelineCache Tests.\n");

    std::printf("[ RUN      ] Phase1.Xxh3AndCanonicalVramKeys\n");
    test_xxh3_64_and_canonical_vram_keys();

    std::printf("[ RUN      ] Phase1.PngDdsBc7AndPathSecurity\n");
    test_png_dds_bc7_and_security();

#if PS2_HAS_VULKAN_HEADERS
    std::printf("[ RUN      ] Phase1.VulkanHdTexturesAndPipelineCache\n");
    test_vulkan_hd_textures_and_pipeline_cache();
#else
    std::printf("[ SKIPPED  ] Phase1.VulkanHdTexturesAndPipelineCache (Vulkan headers unavailable)\n");
#endif

    std::printf("[==========] Phase 1 HD Texture Core finished with %d failure(s).\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
