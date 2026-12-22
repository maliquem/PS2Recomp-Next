// include/gs_vk/gs_texture_key.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ps2::gs_vk {

inline constexpr std::size_t kPs2VramBytes = 4u * 1024u * 1024u;
inline constexpr uint32_t    kPs2TKeyMagic = 0x54325350u; // "PS2T" LE

// PS2 alpha [0..128] <-> standard 8-bit disk alpha [0..255]
[[nodiscard]] constexpr uint8_t ps2_alpha_to_disk(uint8_t a) noexcept {
    return (a >= 128u) ? uint8_t{255u}
                       : static_cast<uint8_t>((static_cast<uint32_t>(a) * 255u + 64u) >> 7u);
}

[[nodiscard]] constexpr uint8_t disk_alpha_to_ps2(uint8_t d) noexcept {
    return static_cast<uint8_t>((static_cast<uint32_t>(d) * 128u + 127u) / 255u);
}

// Canonical ps2t-v1-xxh3-64 key over 16-byte LE "PS2T" v1 header + row-major pre-TEXA RGBA32 pixels.
// Returns 0 if width/height are outside [1..1024] or rgba32 == nullptr.
[[nodiscard]] uint64_t compute_canonical_texture_key(
    uint32_t width, uint32_t height, const uint8_t* rgba32) noexcept;

// Canonical widescreen scene key ("PS2W\x01" + scene_id via XXH3-64).
[[nodiscard]] uint64_t compute_canonical_widescreen_scene_key(std::string_view scene_id) noexcept;

// Decodes a PS2 GS texture from canonical 4 MiB VRAM into pre-TEXA row-major RGBA32 bytes.
[[nodiscard]] bool decode_vram_texture_canonical_rgba32(
    const uint8_t* vram_bytes, std::size_t vram_size,
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t width, uint32_t height,
    std::vector<uint8_t>& out_rgba32);

// Streaming zero-allocation canonical ps2t-v1-xxh3-64 hash directly from canonical 4 MiB VRAM.
[[nodiscard]] uint64_t compute_canonical_texture_key_from_vram(
    const uint8_t* vram_bytes, std::size_t vram_size,
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t width, uint32_t height) noexcept;

// Mirrors gs_swizzle_upload.comp bit-exact into a 4 MiB CPU VRAM mirror.
void swizzle_write_vram_rect(
    uint8_t* vram_bytes, std::size_t vram_size,
    uint32_t dbp, uint32_t dbw, uint32_t dpsm,
    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
    const void* src_bytes, std::size_t byte_len) noexcept;

} // namespace ps2::gs_vk
