// include/common/deflate_codec.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps2::common {

// IEEE 802.3 CRC-32 (polynomial 0xEDB88320, standard initial seed 0xFFFFFFFF)
[[nodiscard]] uint32_t compute_crc32(const uint8_t* data, std::size_t len, uint32_t seed = 0xFFFFFFFFu) noexcept;

// RFC 1950 Adler-32 checksum
[[nodiscard]] uint32_t compute_adler32(const uint8_t* data, std::size_t len) noexcept;

// Zero-allocation hot-path RFC 1951 raw DEFLATE decompressor (for CHD hunk decompression).
// Returns true on valid complete DEFLATE stream fitting within dst_capacity.
[[nodiscard]] bool inflate_raw_deflate_into(
    const uint8_t* src,
    std::size_t    src_len,
    uint8_t*       dst,
    std::size_t    dst_capacity,
    std::size_t&   out_written) noexcept;

// RFC 1951 raw DEFLATE decompressor into std::vector<uint8_t> with upper output cap.
[[nodiscard]] bool inflate_raw_deflate(
    const uint8_t*        src,
    std::size_t           src_len,
    std::vector<uint8_t>& out,
    std::size_t           max_out_bytes = 64u * 1024u * 1024u);

// RFC 1950 zlib decompressor (validates CMF/FLG mod-31 checksum, rejects preset dict,
// validates big-endian Adler-32 trailer and exact stream end).
[[nodiscard]] bool inflate_zlib(
    const uint8_t*        src,
    std::size_t           src_len,
    std::vector<uint8_t>& out,
    std::size_t           max_out_bytes = 64u * 1024u * 1024u);

// RFC 1951 raw DEFLATE compressor using LZ77 hash-chain + Fixed Huffman (or Stored block if smaller).
[[nodiscard]] std::vector<uint8_t> deflate_compress_raw(const uint8_t* src, std::size_t src_len);

// RFC 1950 zlib compressor (0x78 0x9C header + raw DEFLATE + big-endian Adler-32 trailer).
[[nodiscard]] std::vector<uint8_t> zlib_compress(const uint8_t* src, std::size_t src_len);

} // namespace ps2::common
