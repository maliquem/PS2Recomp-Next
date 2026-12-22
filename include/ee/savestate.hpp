// include/ee/savestate.hpp
#pragma once

#include "ee/ee_kernel.hpp"
#include "ee/fastmem_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps2::iop {
class IopSubsystem;
}

namespace ps2::ee {

inline constexpr uint32_t kPs2sMagic          = 0x53325350u; // "PS2S" little-endian
inline constexpr uint16_t kPs2sFormatMajor    = 1u;
inline constexpr uint16_t kPs2sFormatMinorV10 = 0u;
inline constexpr uint16_t kPs2sFormatMinorV11 = 1u;
inline constexpr uint16_t kPs2sFormatMinor    = kPs2sFormatMinorV11;

inline constexpr uint16_t kPs2sCompNone     = 0u;
inline constexpr uint16_t kPs2sCompLz4Block = 1u;

[[nodiscard]] constexpr uint32_t ps2s_fourcc(char a, char b, char c, char d) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24u);
}

inline constexpr uint32_t kChunkRdram   = ps2s_fourcc('R', 'D', 'R', 'M');
inline constexpr uint32_t kChunkSpram   = ps2s_fourcc('S', 'P', 'R', 'M');
inline constexpr uint32_t kChunkVuMem   = ps2s_fourcc('V', 'U', 'M', 'M');
inline constexpr uint32_t kChunkKernel  = ps2s_fourcc('K', 'R', 'N', 'L');
inline constexpr uint32_t kChunkThreads = ps2s_fourcc('T', 'H', 'R', 'D');
inline constexpr uint32_t kChunkSemas   = ps2s_fourcc('S', 'E', 'M', 'A');
inline constexpr uint32_t kChunkEvfs    = ps2s_fourcc('E', 'V', 'F', 'L');
inline constexpr uint32_t kChunkAlarms  = ps2s_fourcc('A', 'L', 'R', 'M');
inline constexpr uint32_t kChunkTimers  = ps2s_fourcc('T', 'I', 'M', 'R');
inline constexpr uint32_t kChunkIrqs    = ps2s_fourcc('I', 'R', 'Q', 'S');
inline constexpr uint32_t kChunkGsPriv  = ps2s_fourcc('G', 'S', 'P', 'R');
inline constexpr uint32_t kChunkIopm    = ps2s_fourcc('I', 'O', 'P', 'M');
inline constexpr uint32_t kChunkSpu2    = ps2s_fourcc('S', 'P', 'U', '2');

enum class SaveStateStatus : uint8_t {
    Ok = 0,
    ArenaNotInitialized,
    InvalidMagic,
    UnsupportedVersion,
    TruncatedBuffer,
    ChecksumMismatch,
    CorruptDirectory,
    DecompressionFailed,
    MissingRequiredChunk,
    UnsupportedChunkSchema,
    CorruptChunkPayload,
    IoError
};

struct Ps2sHeader {
    uint32_t magic            = kPs2sMagic;
    uint16_t format_major     = kPs2sFormatMajor;
    uint16_t format_minor     = kPs2sFormatMinor;
    uint32_t flags            = 0;
    uint32_t chunk_count      = 0;
    uint64_t directory_offset = 0;
    uint64_t file_xxh3_64     = 0;
    uint64_t timestamp_cycles = 0;
    uint64_t reserved         = 0;
};
static_assert(sizeof(Ps2sHeader) == 48u);

struct Ps2sChunkDirEntry {
    uint32_t tag                  = 0;
    uint16_t schema_version       = 1u;
    uint16_t compression          = kPs2sCompNone;
    uint64_t offset               = 0;
    uint32_t compressed_size      = 0;
    uint32_t uncompressed_size    = 0;
    uint64_t uncompressed_xxh3_64 = 0;
    uint64_t reserved             = 0;
};
static_assert(sizeof(Ps2sChunkDirEntry) == 40u);

struct SaveStateSummary {
    Ps2sHeader                     header{};
    std::vector<Ps2sChunkDirEntry> directory{};
    std::size_t                    total_bytes        = 0;
    std::size_t                    uncompressed_bytes = 0;
};

// ============================================================================
// Zero-Dependency AVX2-Accelerated LZ4-Style Block Codec
// ============================================================================
[[nodiscard]] std::vector<uint8_t> lz4_compress_block(const uint8_t* src, std::size_t src_size);
[[nodiscard]] bool lz4_decompress_block(const uint8_t* src, std::size_t src_size,
                                        uint8_t* dst, std::size_t expected_dst_size) noexcept;

// ============================================================================
// Schema-Versioned PS2S SaveState Manager (Zero Raw Host Stack Pointers)
// ============================================================================
class SaveStateManager {
public:
    struct SaveOptions {
        bool enable_compression = true;
    };

    [[nodiscard]] static SaveStateStatus save_to_buffer(
        const EeKernel& kernel,
        std::vector<uint8_t>& out_buffer,
        SaveOptions options);

    [[nodiscard]] static SaveStateStatus save_to_buffer(
        const EeKernel& kernel,
        std::vector<uint8_t>& out_buffer) {
        return save_to_buffer(kernel, out_buffer, SaveOptions{});
    }

    // PS2S v1.1: saves optional IOPM + SPU2 chunks when iop != nullptr
    [[nodiscard]] static SaveStateStatus save_to_buffer(
        const EeKernel& kernel,
        const ps2::iop::IopSubsystem* iop,
        std::vector<uint8_t>& out_buffer,
        SaveOptions options);

    [[nodiscard]] static SaveStateStatus save_to_buffer(
        const EeKernel& kernel,
        const ps2::iop::IopSubsystem* iop,
        std::vector<uint8_t>& out_buffer) {
        return save_to_buffer(kernel, iop, out_buffer, SaveOptions{});
    }

    // Validates entire file + checksums + decompression atomically before mutating live kernel/arena
    [[nodiscard]] static SaveStateStatus load_from_buffer(
        EeKernel& kernel,
        const uint8_t* data,
        std::size_t size);

    [[nodiscard]] static SaveStateStatus load_from_buffer(
        EeKernel& kernel,
        const std::vector<uint8_t>& buffer) {
        return load_from_buffer(kernel, buffer.data(), buffer.size());
    }

    // PS2S v1.1: restores EE + optional IOPM/SPU2 chunks (backward-compatible with v1.0 EE-only snapshots)
    [[nodiscard]] static SaveStateStatus load_from_buffer(
        EeKernel& kernel,
        ps2::iop::IopSubsystem* iop,
        const uint8_t* data,
        std::size_t size);

    [[nodiscard]] static SaveStateStatus load_from_buffer(
        EeKernel& kernel,
        ps2::iop::IopSubsystem* iop,
        const std::vector<uint8_t>& buffer) {
        return load_from_buffer(kernel, iop, buffer.data(), buffer.size());
    }

    [[nodiscard]] static SaveStateStatus inspect_buffer(
        const uint8_t* data,
        std::size_t size,
        SaveStateSummary& out_summary);

    [[nodiscard]] static SaveStateStatus save_to_file(
        const EeKernel& kernel,
        const std::string& path,
        SaveOptions options);

    [[nodiscard]] static SaveStateStatus save_to_file(
        const EeKernel& kernel,
        const std::string& path) {
        return save_to_file(kernel, path, SaveOptions{});
    }

    [[nodiscard]] static SaveStateStatus load_from_file(
        EeKernel& kernel,
        const std::string& path);

private:
    struct Serializer;
};

} // namespace ps2::ee
