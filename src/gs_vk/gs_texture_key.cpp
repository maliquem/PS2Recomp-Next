// src/gs_vk/gs_texture_key.cpp
#include "gs_vk/gs_texture_key.hpp"

#include "common/xxh3_64.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace ps2::gs_vk {

namespace {

constexpr uint32_t kPageSwizzle32[32] = {
     0u,  1u,  4u,  5u, 16u, 17u, 20u, 21u,
     2u,  3u,  6u,  7u, 18u, 19u, 22u, 23u,
     8u,  9u, 12u, 13u, 24u, 25u, 28u, 29u,
    10u, 11u, 14u, 15u, 26u, 27u, 30u, 31u,
};

constexpr uint32_t kPageSwizzleZ32[32] = {
    24u, 25u, 28u, 29u,  8u,  9u, 12u, 13u,
    26u, 27u, 30u, 31u, 10u, 11u, 14u, 15u,
    16u, 17u, 20u, 21u,  0u,  1u,  4u,  5u,
    18u, 19u, 22u, 23u,  2u,  3u,  6u,  7u,
};

constexpr uint32_t kPageSwizzle16[32] = {
     0u,  2u,  8u, 10u,  1u,  3u,  9u, 11u,
     4u,  6u, 12u, 14u,  5u,  7u, 13u, 15u,
    16u, 18u, 24u, 26u, 17u, 19u, 25u, 27u,
    20u, 22u, 28u, 30u, 21u, 23u, 29u, 31u,
};

constexpr uint32_t kPageSwizzle16S[32] = {
     0u,  2u, 16u, 18u,  1u,  3u, 17u, 19u,
     8u, 10u, 24u, 26u,  9u, 11u, 25u, 27u,
     4u,  6u, 20u, 22u,  5u,  7u, 21u, 23u,
    12u, 14u, 28u, 30u, 13u, 15u, 29u, 31u,
};

constexpr uint32_t kColumnSwizzle32[16] = {
    0u, 1u, 4u, 5u, 8u, 9u, 12u, 13u,
    2u, 3u, 6u, 7u, 10u, 11u, 14u, 15u,
};

constexpr uint32_t kColumnSwizzle16[128] = {
      0u,   2u,   8u,  10u,  16u,  18u,  24u,  26u,   1u,   3u,   9u,  11u,  17u,  19u,  25u,  27u,
      4u,   6u,  12u,  14u,  20u,  22u,  28u,  30u,   5u,   7u,  13u,  15u,  21u,  23u,  29u,  31u,
     32u,  34u,  40u,  42u,  48u,  50u,  56u,  58u,  33u,  35u,  41u,  43u,  49u,  51u,  57u,  59u,
     36u,  38u,  44u,  46u,  52u,  54u,  60u,  62u,  37u,  39u,  45u,  47u,  53u,  55u,  61u,  63u,
     64u,  66u,  72u,  74u,  80u,  82u,  88u,  90u,  65u,  67u,  73u,  75u,  81u,  83u,  89u,  91u,
     68u,  70u,  76u,  78u,  84u,  86u,  92u,  94u,  69u,  71u,  77u,  79u,  85u,  87u,  93u,  95u,
     96u,  98u, 104u, 106u, 112u, 114u, 120u, 122u,  97u,  99u, 105u, 107u, 113u, 115u, 121u, 123u,
    100u, 102u, 108u, 110u, 116u, 118u, 124u, 126u, 101u, 103u, 109u, 111u, 117u, 119u, 125u, 127u,
};

constexpr uint32_t kColumnSwizzle8[128] = {
     0u,  4u, 16u, 20u, 32u, 36u, 48u, 52u,  2u,  6u, 18u, 22u, 34u, 38u, 50u, 54u,
     8u, 12u, 24u, 28u, 40u, 44u, 56u, 60u, 10u, 14u, 26u, 30u, 42u, 46u, 58u, 62u,
    33u, 37u, 49u, 53u,  1u,  5u, 17u, 21u, 35u, 39u, 51u, 55u,  3u,  7u, 19u, 23u,
    41u, 45u, 57u, 61u,  9u, 13u, 25u, 29u, 43u, 47u, 59u, 63u, 11u, 15u, 27u, 31u,
    32u, 36u, 48u, 52u,  0u,  4u, 16u, 20u, 34u, 38u, 50u, 54u,  2u,  6u, 18u, 22u,
    40u, 44u, 56u, 60u,  8u, 12u, 24u, 28u, 42u, 46u, 58u, 62u, 10u, 14u, 26u, 30u,
     1u,  5u, 17u, 21u, 33u, 37u, 49u, 53u,  3u,  7u, 19u, 23u, 35u, 39u, 51u, 55u,
     9u, 13u, 25u, 29u, 41u, 45u, 57u, 61u, 11u, 15u, 27u, 31u, 43u, 47u, 59u, 63u,
};

constexpr uint32_t kColumnSwizzle4[256] = {
      0u,   8u,  32u,  40u,  64u,  72u,  96u, 104u,   2u,  10u,  34u,  42u,  66u,  74u,  98u, 106u,
      4u,  12u,  36u,  44u,  68u,  76u, 100u, 108u,   6u,  14u,  38u,  46u,  70u,  78u, 102u, 110u,
     16u,  24u,  48u,  56u,  80u,  88u, 112u, 120u,  18u,  26u,  50u,  58u,  82u,  90u, 114u, 122u,
     20u,  28u,  52u,  60u,  84u,  92u, 116u, 124u,  22u,  30u,  54u,  62u,  86u,  94u, 118u, 126u,
     65u,  73u,  97u, 105u,   1u,   9u,  33u,  41u,  67u,  75u,  99u, 107u,   3u,  11u,  35u,  43u,
     69u,  77u, 101u, 109u,   5u,  13u,  37u,  45u,  71u,  79u, 103u, 111u,   7u,  15u,  39u,  47u,
     81u,  89u, 113u, 121u,  17u,  25u,  49u,  57u,  83u,  91u, 115u, 123u,  19u,  27u,  51u,  59u,
     85u,  93u, 117u, 125u,  21u,  29u,  53u,  61u,  87u,  95u, 119u, 127u,  23u,  31u,  55u,  63u,
     64u,  72u,  96u, 104u,   0u,   8u,  32u,  40u,  66u,  74u,  98u, 106u,   2u,  10u,  34u,  42u,
     68u,  76u, 100u, 108u,   4u,  12u,  36u,  44u,  70u,  78u, 102u, 110u,   6u,  14u,  38u,  46u,
     80u,  88u, 112u, 120u,  16u,  24u,  48u,  56u,  82u,  90u, 114u, 122u,  18u,  26u,  50u,  58u,
     84u,  92u, 116u, 124u,  20u,  28u,  52u,  60u,  86u,  94u, 118u, 126u,  22u,  30u,  54u,  62u,
      1u,   9u,  33u,  41u,  65u,  73u,  97u, 105u,   3u,  11u,  35u,  43u,  67u,  75u,  99u, 107u,
      5u,  13u,  37u,  45u,  69u,  77u, 101u, 109u,   7u,  15u,  39u,  47u,  71u,  79u, 103u, 111u,
     17u,  25u,  49u,  57u,  81u,  89u, 113u, 121u,  19u,  27u,  51u,  59u,  83u,  91u, 115u, 123u,
     21u,  29u,  53u,  61u,  85u,  93u, 117u, 125u,  23u,  31u,  55u,  63u,  87u,  95u, 119u, 127u,
};

inline uint32_t addr_psmct32_word(uint32_t base_block, uint32_t tbw_64px, uint32_t x, uint32_t y, bool is_z) noexcept {
    const uint32_t pitch_pages = std::max(tbw_64px, 1u);
    const uint32_t page_ofs    = (y >> 5u) * pitch_pages + (x >> 6u);
    const uint32_t bx          = (x >> 3u) & 7u;
    const uint32_t by          = (y >> 3u) & 3u;
    const uint32_t blk_in_page = is_z ? kPageSwizzleZ32[by * 8u + bx] : kPageSwizzle32[by * 8u + bx];
    const uint32_t block       = (base_block + (page_ofs << 5u) + blk_in_page) & 0x3FFFu;
    const uint32_t col         = (y >> 1u) & 3u;
    const uint32_t px_in_col   = ((y & 1u) << 3u) | (x & 7u);
    return ((block << 6u) + (col << 4u) + kColumnSwizzle32[px_in_col]) & 0xFFFFFu;
}

inline uint32_t addr_psmct16_byte(uint32_t base_block, uint32_t tbw_64px, uint32_t x, uint32_t y, bool is_16s) noexcept {
    const uint32_t pitch_pages = std::max(tbw_64px, 1u);
    const uint32_t page_ofs    = (y >> 6u) * pitch_pages + (x >> 6u);
    const uint32_t bx          = (x >> 4u) & 3u;
    const uint32_t by          = (y >> 3u) & 7u;
    const uint32_t blk_in_page = is_16s ? kPageSwizzle16S[by * 4u + bx] : kPageSwizzle16[by * 4u + bx];
    const uint32_t block       = (base_block + (page_ofs << 5u) + blk_in_page) & 0x3FFFu;
    const uint32_t hw_in_blk   = kColumnSwizzle16[((y & 7u) << 4u) | (x & 15u)];
    return ((block << 8u) + (hw_in_blk << 1u)) & 0x3FFFFFu;
}

inline uint32_t addr_psmt8_byte(uint32_t base_block, uint32_t tbw_64px, uint32_t x, uint32_t y) noexcept {
    const uint32_t pitch_pages = std::max(tbw_64px >> 1u, 1u);
    const uint32_t page_ofs    = (y >> 6u) * pitch_pages + (x >> 7u);
    const uint32_t bx          = (x >> 4u) & 7u;
    const uint32_t by          = (y >> 4u) & 3u;
    const uint32_t block       = (base_block + (page_ofs << 5u) + kPageSwizzle32[by * 8u + bx]) & 0x3FFFu;
    const uint32_t lx          = x & 15u;
    const uint32_t ly          = y & 15u;
    const uint32_t col         = ly >> 2u;
    const uint32_t byte_in_col = kColumnSwizzle8[((ly << 4u) | lx) & 127u];
    return ((block << 8u) + (col << 6u) + byte_in_col) & 0x3FFFFFu;
}

inline uint32_t addr_psmt4_nibble(uint32_t base_block, uint32_t tbw_64px, uint32_t x, uint32_t y) noexcept {
    const uint32_t pitch_pages = std::max(tbw_64px >> 1u, 1u);
    const uint32_t page_ofs    = (y >> 7u) * pitch_pages + (x >> 7u);
    const uint32_t bx          = (x >> 5u) & 3u;
    const uint32_t by          = (y >> 4u) & 7u;
    const uint32_t block       = (base_block + (page_ofs << 5u) + kPageSwizzle16[by * 4u + bx]) & 0x3FFFu;
    const uint32_t lx          = x & 31u;
    const uint32_t ly          = y & 15u;
    const uint32_t col         = ly >> 2u;
    const uint32_t nib_in_col  = kColumnSwizzle4[((ly & 7u) << 5u) | lx];
    return ((block << 9u) + (col << 7u) + nib_in_col) & 0x7FFFFFu;
}

inline uint32_t read_vram_u32(const uint8_t* vram, uint32_t word_idx) noexcept {
    uint32_t w = 0u;
    std::memcpy(&w, vram + (static_cast<std::size_t>(word_idx & 0xFFFFFu) << 2u), 4u);
    return w;
}

inline uint16_t read_vram_u16(const uint8_t* vram, uint32_t byte_addr) noexcept {
    uint16_t h = 0u;
    std::memcpy(&h, vram + (byte_addr & 0x3FFFFEu), 2u);
    return h;
}

inline uint8_t read_vram_u8(const uint8_t* vram, uint32_t byte_addr) noexcept {
    return vram[byte_addr & 0x3FFFFFu];
}

inline uint8_t read_vram_nibble(const uint8_t* vram, uint32_t nib_addr) noexcept {
    const uint8_t b = vram[(nib_addr >> 1u) & 0x3FFFFFu];
    return static_cast<uint8_t>((b >> ((nib_addr & 1u) << 2u)) & 0xFu);
}

inline void write_vram_u32(uint8_t* vram, uint32_t word_idx, uint32_t val) noexcept {
    std::memcpy(vram + (static_cast<std::size_t>(word_idx & 0xFFFFFu) << 2u), &val, 4u);
}

// Pre-TEXA RGBA5551 -> RGBA8888 (bit 15 -> 0x80 or 0x00)
inline uint32_t rgba5551_to_rgba8888_pre_texa(uint16_t raw16) noexcept {
    const uint32_t r8 = static_cast<uint32_t>(raw16 & 0x1Fu) << 3u;
    const uint32_t g8 = static_cast<uint32_t>((raw16 >> 5u) & 0x1Fu) << 3u;
    const uint32_t b8 = static_cast<uint32_t>((raw16 >> 10u) & 0x1Fu) << 3u;
    const uint32_t a8 = ((raw16 >> 15u) & 1u) ? 0x80u : 0x00u;
    return r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
}

inline uint32_t csm1_swizzle_index(uint32_t idx) noexcept {
    const uint32_t bank = idx & 0x18u;
    return (bank == 0x08u || bank == 0x10u) ? (idx ^ 0x18u) : idx;
}

inline void build_clut_table_pre_texa(
    const uint8_t* vram, uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    bool four_bit, uint32_t* out_clut) noexcept
{
    const uint32_t cp       = cpsm & 0xFu;
    const bool     is_16bit = (cp == 0x02u || cp == 0x0Au);
    const bool     is_24bit = (cp == 0x01u);
    const uint32_t csa_mask = is_16bit ? 0x1Fu : 0x0Fu;
    const uint32_t idx_mask = is_16bit ? 0x1FFu : 0xFFu;
    const uint32_t count    = four_bit ? 16u : 256u;
    const uint32_t cbw      = (csm == 0u) ? 1u : 4u;

    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t logical = (i + ((csa & csa_mask) << 4u)) & idx_mask;
        const uint32_t swz     = (csm == 0u) ? csm1_swizzle_index(logical) : logical;
        const uint32_t cx      = (csm == 0u) ? (swz & 15u) : swz;
        const uint32_t cy      = (csm == 0u) ? (swz >> 4u) : 0u;
        if (is_16bit) {
            const uint32_t byte_addr = addr_psmct16_byte(cbp, cbw, cx, cy, cp == 0x0Au);
            out_clut[i] = rgba5551_to_rgba8888_pre_texa(read_vram_u16(vram, byte_addr));
        } else {
            const uint32_t w = read_vram_u32(vram, addr_psmct32_word(cbp, cbw, cx, cy, false));
            out_clut[i] = is_24bit ? (w & 0x00FFFFFFu) : w;
        }
    }
}

inline void write_ps2t_header(uint8_t (&hdr)[16], uint32_t width, uint32_t height) noexcept {
    hdr[0] = static_cast<uint8_t>(kPs2TKeyMagic & 0xFFu);
    hdr[1] = static_cast<uint8_t>((kPs2TKeyMagic >> 8u) & 0xFFu);
    hdr[2] = static_cast<uint8_t>((kPs2TKeyMagic >> 16u) & 0xFFu);
    hdr[3] = static_cast<uint8_t>((kPs2TKeyMagic >> 24u) & 0xFFu);
    hdr[4] = 1u; // version 1
    hdr[5] = 1u; // format RGBA32
    hdr[6] = 0u;
    hdr[7] = 0u;
    std::memcpy(hdr + 8u, &width, 4u);
    std::memcpy(hdr + 12u, &height, 4u);
}

inline bool is_supported_psm(uint32_t pm) noexcept {
    switch (pm) {
        case 0x00u: case 0x01u: case 0x02u: case 0x0Au:
        case 0x13u: case 0x14u: case 0x1Bu: case 0x24u: case 0x2Cu:
        case 0x30u: case 0x31u: case 0x32u: case 0x3Au:
            return true;
        default:
            return false;
    }
}

inline void decode_vram_row_pre_texa(
    const uint8_t* vram, uint32_t tbp0, uint32_t tbw, uint32_t pm,
    const uint32_t* clut, uint32_t y, uint32_t width, uint32_t* out_row) noexcept
{
    switch (pm) {
        case 0x00u: // PSMCT32
        case 0x30u: // PSMZ32
            for (uint32_t x = 0u; x < width; ++x) {
                out_row[x] = read_vram_u32(vram, addr_psmct32_word(tbp0, tbw, x, y, pm == 0x30u));
            }
            break;
        case 0x01u: // PSMCT24 (pre-TEXA alpha = 0)
        case 0x31u: // PSMZ24
            for (uint32_t x = 0u; x < width; ++x) {
                out_row[x] = read_vram_u32(vram, addr_psmct32_word(tbp0, tbw, x, y, pm == 0x31u)) & 0x00FFFFFFu;
            }
            break;
        case 0x02u: // PSMCT16
        case 0x0Au: // PSMCT16S
        case 0x32u: // PSMZ16
        case 0x3Au: // PSMZ16S
        {
            const bool is_s = (pm == 0x0Au || pm == 0x3Au);
            for (uint32_t x = 0u; x < width; ++x) {
                const uint32_t ba = addr_psmct16_byte(tbp0, tbw, x, y, is_s);
                out_row[x] = rgba5551_to_rgba8888_pre_texa(read_vram_u16(vram, ba));
            }
            break;
        }
        case 0x13u: // PSMT8
            for (uint32_t x = 0u; x < width; ++x) {
                out_row[x] = clut[read_vram_u8(vram, addr_psmt8_byte(tbp0, tbw, x, y))];
            }
            break;
        case 0x14u: // PSMT4
            for (uint32_t x = 0u; x < width; ++x) {
                out_row[x] = clut[read_vram_nibble(vram, addr_psmt4_nibble(tbp0, tbw, x, y))];
            }
            break;
        case 0x1Bu: // PSMT8H
            for (uint32_t x = 0u; x < width; ++x) {
                const uint32_t w = read_vram_u32(vram, addr_psmct32_word(tbp0, tbw, x, y, false));
                out_row[x] = clut[(w >> 24u) & 0xFFu];
            }
            break;
        case 0x24u: // PSMT4HL
            for (uint32_t x = 0u; x < width; ++x) {
                const uint32_t w = read_vram_u32(vram, addr_psmct32_word(tbp0, tbw, x, y, false));
                out_row[x] = clut[(w >> 24u) & 0xFu];
            }
            break;
        case 0x2Cu: // PSMT4HH
            for (uint32_t x = 0u; x < width; ++x) {
                const uint32_t w = read_vram_u32(vram, addr_psmct32_word(tbp0, tbw, x, y, false));
                out_row[x] = clut[(w >> 28u) & 0xFu];
            }
            break;
        default:
            std::memset(out_row, 0, static_cast<std::size_t>(width) * sizeof(uint32_t));
            break;
    }
}

} // namespace

uint64_t compute_canonical_texture_key(uint32_t width, uint32_t height, const uint8_t* rgba32) noexcept {
    if (width == 0u || height == 0u || width > 1024u || height > 1024u || rgba32 == nullptr) {
        return 0u;
    }
    uint8_t hdr[16];
    write_ps2t_header(hdr, width, height);
    ps2::common::Xxh3State st;
    st.update(hdr, sizeof(hdr));
    st.update(rgba32, static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u);
    return st.digest();
}

uint64_t compute_canonical_widescreen_scene_key(std::string_view scene_id) noexcept {
    const uint8_t prefix[5] = {'P', 'S', '2', 'W', 1u};
    ps2::common::Xxh3State st;
    st.update(prefix, sizeof(prefix));
    if (!scene_id.empty()) {
        st.update(scene_id.data(), scene_id.size());
    }
    return st.digest();
}

bool decode_vram_texture_canonical_rgba32(
    const uint8_t* vram_bytes, std::size_t vram_size,
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t width, uint32_t height,
    std::vector<uint8_t>& out_rgba32)
{
    if (vram_bytes == nullptr || vram_size < kPs2VramBytes ||
        width == 0u || height == 0u || width > 1024u || height > 1024u) {
        return false;
    }
    const uint32_t pm = psm & 0x3Fu;
    if (!is_supported_psm(pm)) {
        return false;
    }

    std::array<uint32_t, 256> clut{};
    const bool is_pal8 = (pm == 0x13u || pm == 0x1Bu);
    const bool is_pal4 = (pm == 0x14u || pm == 0x24u || pm == 0x2Cu);
    if (is_pal8 || is_pal4) {
        build_clut_table_pre_texa(vram_bytes, cbp, cpsm, csm, csa, is_pal4, clut.data());
    }

    out_rgba32.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u);
    alignas(32) uint32_t row_buf[1024];
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 4u;
    for (uint32_t y = 0u; y < height; ++y) {
        decode_vram_row_pre_texa(vram_bytes, tbp0, tbw, pm, clut.data(), y, width, row_buf);
        std::memcpy(out_rgba32.data() + static_cast<std::size_t>(y) * row_bytes, row_buf, row_bytes);
    }
    return true;
}

uint64_t compute_canonical_texture_key_from_vram(
    const uint8_t* vram_bytes, std::size_t vram_size,
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t width, uint32_t height) noexcept
{
    if (vram_bytes == nullptr || vram_size < kPs2VramBytes ||
        width == 0u || height == 0u || width > 1024u || height > 1024u) {
        return 0u;
    }
    const uint32_t pm = psm & 0x3Fu;
    if (!is_supported_psm(pm)) {
        return 0u;
    }

    std::array<uint32_t, 256> clut{};
    const bool is_pal8 = (pm == 0x13u || pm == 0x1Bu);
    const bool is_pal4 = (pm == 0x14u || pm == 0x24u || pm == 0x2Cu);
    if (is_pal8 || is_pal4) {
        build_clut_table_pre_texa(vram_bytes, cbp, cpsm, csm, csa, is_pal4, clut.data());
    }

    uint8_t hdr[16];
    write_ps2t_header(hdr, width, height);
    ps2::common::Xxh3State st;
    st.update(hdr, sizeof(hdr));

    alignas(32) uint32_t row_buf[1024];
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 4u;
    for (uint32_t y = 0u; y < height; ++y) {
        decode_vram_row_pre_texa(vram_bytes, tbp0, tbw, pm, clut.data(), y, width, row_buf);
        st.update(row_buf, row_bytes);
    }
    return st.digest();
}

void swizzle_write_vram_rect(
    uint8_t* vram_bytes, std::size_t vram_size,
    uint32_t dbp, uint32_t dbw, uint32_t dpsm,
    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
    const void* src_bytes, std::size_t byte_len) noexcept
{
    if (vram_bytes == nullptr || vram_size < kPs2VramBytes ||
        src_bytes == nullptr || byte_len == 0u || rrw == 0u || rrh == 0u) {
        return;
    }
    const auto* src = static_cast<const uint8_t*>(src_bytes);
    const uint32_t pm = dpsm & 0x3Fu;

    auto read_src_u8 = [&](std::size_t idx) noexcept -> uint8_t {
        return (idx < byte_len) ? src[idx] : uint8_t{0u};
    };

    if (pm == 0x00u || pm == 0x30u) { // PSMCT32 / PSMZ32
        const bool is_z = (pm == 0x30u);
        for (uint32_t gy = 0u; gy < rrh; ++gy) {
            const uint32_t dy = dsay + gy;
            for (uint32_t gx = 0u; gx < rrw; ++gx) {
                const std::size_t ofs = (static_cast<std::size_t>(gy) * rrw + gx) * 4u;
                uint32_t w = 0u;
                if (ofs + 4u <= byte_len) {
                    std::memcpy(&w, src + ofs, 4u);
                } else {
                    w = static_cast<uint32_t>(read_src_u8(ofs)) |
                        (static_cast<uint32_t>(read_src_u8(ofs + 1u)) << 8u) |
                        (static_cast<uint32_t>(read_src_u8(ofs + 2u)) << 16u) |
                        (static_cast<uint32_t>(read_src_u8(ofs + 3u)) << 24u);
                }
                write_vram_u32(vram_bytes, addr_psmct32_word(dbp, dbw, dsax + gx, dy, is_z), w);
            }
        }
    } else if (pm == 0x01u || pm == 0x31u) { // PSMCT24 / PSMZ24 (preserves bits 24..31)
        const bool is_z = (pm == 0x31u);
        for (uint32_t gy = 0u; gy < rrh; ++gy) {
            const uint32_t dy = dsay + gy;
            for (uint32_t gx = 0u; gx < rrw; ++gx) {
                const std::size_t ofs = (static_cast<std::size_t>(gy) * rrw + gx) * 3u;
                const uint32_t rgb24 =
                    static_cast<uint32_t>(read_src_u8(ofs)) |
                    (static_cast<uint32_t>(read_src_u8(ofs + 1u)) << 8u) |
                    (static_cast<uint32_t>(read_src_u8(ofs + 2u)) << 16u);
                const uint32_t wi  = addr_psmct32_word(dbp, dbw, dsax + gx, dy, is_z);
                const uint32_t old = read_vram_u32(vram_bytes, wi);
                write_vram_u32(vram_bytes, wi, (old & 0xFF000000u) | rgb24);
            }
        }
    } else if (pm == 0x02u || pm == 0x0Au || pm == 0x32u || pm == 0x3Au) { // PSMCT16/16S/Z16/16S
        const bool is_s = (pm == 0x0Au || pm == 0x3Au);
        for (uint32_t gy = 0u; gy < rrh; ++gy) {
            const uint32_t dy = dsay + gy;
            for (uint32_t gx = 0u; gx < rrw; ++gx) {
                const std::size_t ofs = (static_cast<std::size_t>(gy) * rrw + gx) * 2u;
                const uint16_t px16 = static_cast<uint16_t>(
                    static_cast<uint32_t>(read_src_u8(ofs)) |
                    (static_cast<uint32_t>(read_src_u8(ofs + 1u)) << 8u));
                const uint32_t ba = addr_psmct16_byte(dbp, dbw, dsax + gx, dy, is_s);
                std::memcpy(vram_bytes + (ba & 0x3FFFFEu), &px16, 2u);
            }
        }
    } else if (pm == 0x13u) { // PSMT8
        for (uint32_t gy = 0u; gy < rrh; ++gy) {
            const uint32_t dy = dsay + gy;
            for (uint32_t gx = 0u; gx < rrw; ++gx) {
                const std::size_t ofs = static_cast<std::size_t>(gy) * rrw + gx;
                vram_bytes[addr_psmt8_byte(dbp, dbw, dsax + gx, dy)] = read_src_u8(ofs);
            }
        }
    } else if (pm == 0x1Bu) { // PSMT8H
        for (uint32_t gy = 0u; gy < rrh; ++gy) {
            const uint32_t dy = dsay + gy;
            for (uint32_t gx = 0u; gx < rrw; ++gx) {
                const std::size_t ofs = static_cast<std::size_t>(gy) * rrw + gx;
                const uint32_t wi  = addr_psmct32_word(dbp, dbw, dsax + gx, dy, false);
                const uint32_t old = read_vram_u32(vram_bytes, wi);
                write_vram_u32(vram_bytes, wi, (old & 0x00FFFFFFu) | (static_cast<uint32_t>(read_src_u8(ofs)) << 24u));
            }
        }
    } else if (pm == 0x24u || pm == 0x2Cu) { // PSMT4HL / PSMT4HH
        const uint32_t shift = (pm == 0x2Cu) ? 28u : 24u;
        const uint32_t mask  = ~(0xFu << shift);
        for (uint32_t gy = 0u; gy < rrh; ++gy) {
            const uint32_t dy = dsay + gy;
            for (uint32_t gx = 0u; gx < rrw; ++gx) {
                const std::size_t linear = static_cast<std::size_t>(gy) * rrw + gx;
                const uint8_t b = read_src_u8(linear >> 1u);
                const uint32_t nib = (linear & 1u) ? ((b >> 4u) & 0xFu) : (b & 0xFu);
                const uint32_t wi  = addr_psmct32_word(dbp, dbw, dsax + gx, dy, false);
                const uint32_t old = read_vram_u32(vram_bytes, wi);
                write_vram_u32(vram_bytes, wi, (old & mask) | (nib << shift));
            }
        }
    } else if (pm == 0x14u) { // PSMT4
        for (uint32_t gy = 0u; gy < rrh; ++gy) {
            const uint32_t dy = dsay + gy;
            for (uint32_t gx = 0u; gx < rrw; ++gx) {
                const std::size_t linear = static_cast<std::size_t>(gy) * rrw + gx;
                const uint8_t sb   = read_src_u8(linear >> 1u);
                const uint8_t nib  = static_cast<uint8_t>((linear & 1u) ? ((sb >> 4u) & 0xFu) : (sb & 0xFu));
                const uint32_t na  = addr_psmt4_nibble(dbp, dbw, dsax + gx, dy);
                uint8_t& dst_b     = vram_bytes[(na >> 1u) & 0x3FFFFFu];
                const uint32_t sh  = (na & 1u) << 2u;
                dst_b = static_cast<uint8_t>((dst_b & ~(0xFu << sh)) | (nib << sh));
            }
        }
    }
}

} // namespace ps2::gs_vk
