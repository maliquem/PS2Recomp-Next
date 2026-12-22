// include/iop_hle/cdvd_vfs.hpp
#pragma once

#include "iop_hle/iop_core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ps2::iop {

enum class DiscFormat : uint8_t {
    None = 0,
    Iso2048,
    BinRaw2352,
    ChdV5
};

struct CdFileEntry {
    std::string           canonical_path{};
    uint32_t              lba        = 0u;
    uint32_t              size       = 0u;
    bool                  is_dir     = false;
    bool                  is_overlay = false;
    std::filesystem::path overlay_host_path{};
};

// ============================================================================
// CdvdVfs: Fast-HLE Disc Reader (.ISO / .BIN+.CUE / .CHD v5) + ISO-9660 O(1)
//          XXH3-64 Index + Mod/L10N Host Overlay VFS (Virtual LBAs >= 0x00400000)
// ============================================================================
class CdvdVfs {
public:
    static constexpr uint32_t    kSectorUserBytes   = 2048u;
    static constexpr uint32_t    kSectorRawBytes    = 2352u;
    static constexpr uint32_t    kSectorForm2Bytes  = 2324u;
    static constexpr uint32_t    kChdCdFrameBytes   = 2448u; // 2352 raw + 96 subcode
    static constexpr uint32_t    kOverlayBaseLba    = 0x00400000u;
    static constexpr std::size_t kChdLruSlots       = 64u;

    CdvdVfs() = default;
    ~CdvdVfs() = default;

    CdvdVfs(const CdvdVfs&) = delete;
    CdvdVfs& operator=(const CdvdVfs&) = delete;

    void unmount();

    // File-backed mounts
    [[nodiscard]] bool mount_iso(const std::filesystem::path& path);
    [[nodiscard]] bool mount_bin(const std::filesystem::path& path);
    [[nodiscard]] bool mount_cue(const std::filesystem::path& cue_path);
    [[nodiscard]] bool mount_chd(const std::filesystem::path& path);

    // In-memory mounts (zero-copy / hermetic testing)
    [[nodiscard]] bool mount_iso_memory(std::vector<uint8_t> data);
    [[nodiscard]] bool mount_bin_memory(std::vector<uint8_t> data);
    [[nodiscard]] bool mount_chd_memory(std::vector<uint8_t> data);

    // Mod / L10N Host Overlay VFS: overrides existing ISO files (allocating synthetic
    // virtual LBAs >= 0x00400000 so enlarged files never overlap adjacent ISO sectors)
    // and exposes brand-new virtual files seamlessly.
    [[nodiscard]] bool mount_overlay_dir(const std::filesystem::path& overlay_dir);
    void clear_overlay();

    // Canonicalizes PS2 disc paths ("cdrom0:\DIR\FILE.BIN;1" -> "DIR/FILE.BIN")
    [[nodiscard]] static std::string canonicalize_ps2_path(std::string_view raw_path);

    // O(1) XXH3-64 lookup by PS2 path
    [[nodiscard]] bool search_file(std::string_view path, CdFileEntry& out_entry) const;

    // Reads `count` 2048-byte user-data sectors starting at `lba` (disc or virtual overlay LBA)
    [[nodiscard]] bool read_sectors(uint32_t lba, uint32_t count, uint8_t* dst);

    // Reads raw sector payload (up to 2352 bytes for BIN/CHD CD, or 2048 for ISO/DVD)
    [[nodiscard]] bool read_raw_sector(uint32_t lba, uint8_t* dst, uint32_t& out_bytes);

    // Wires this VFS directly to IopCore's ioman / cdvdman HLE callbacks
    void attach_to_iop(IopCore& core) noexcept;

    [[nodiscard]] DiscFormat  format() const noexcept { return format_; }
    [[nodiscard]] uint32_t    total_sectors() const noexcept { return total_sectors_; }
    [[nodiscard]] std::size_t indexed_file_count() const noexcept { return file_index_.size(); }
    [[nodiscard]] uint64_t    chd_cache_hits() const noexcept { return chd_cache_hits_; }
    [[nodiscard]] uint64_t    chd_cache_misses() const noexcept { return chd_cache_misses_; }

    // Spec-compliant MAME CHD v5 (cdzl) builder from 2352-byte raw CD sectors (zero external deps)
    [[nodiscard]] static std::vector<uint8_t> build_chd_v5_cdzl_from_bin(
        const uint8_t* raw2352_data,
        std::size_t    raw2352_size,
        uint32_t       frames_per_hunk = 8u);

private:
    struct ChdMapEntry {
        uint8_t  type   = 0u; // 0..3 = compressor[i], 4 = NONE, 5 = SELF, 0xFF = ZERO
        uint64_t offset = 0u; // file offset (or self hunk index for type == 5)
        uint32_t length = 0u;
        uint16_t crc16  = 0u;
    };

    struct ChdLruSlot {
        uint32_t             hunk_idx = 0xFFFFFFFFu;
        int32_t              prev     = -1;
        int32_t              next     = -1;
        std::vector<uint8_t> data{};
    };

    struct OverlayExtent {
        uint32_t              start_lba   = 0u;
        uint32_t              sector_cnt  = 0u;
        uint32_t              byte_size   = 0u;
        std::filesystem::path host_path{};
    };

    [[nodiscard]] bool read_backing_bytes(uint64_t offset, void* dst, std::size_t len);
    [[nodiscard]] bool parse_chd_v5();
    [[nodiscard]] const uint8_t* fetch_chd_hunk(uint32_t hunk_idx);
    [[nodiscard]] bool decode_chd_hunk_into(uint32_t hunk_idx, uint8_t* dst, uint32_t depth = 0u);
    void lru_move_to_front(int32_t slot) noexcept;
    void init_chd_lru(uint32_t hunk_bytes);

    [[nodiscard]] bool extract_user_sector_from_raw2352(const uint8_t* raw, uint8_t* out2048) const noexcept;
    [[nodiscard]] bool read_disc_sector_2048(uint32_t lba, uint8_t* out2048);
    [[nodiscard]] bool read_overlay_sector_2048(uint32_t lba, uint8_t* out2048);
    [[nodiscard]] bool parse_iso9660_index();
    void index_iso9660_directory(uint32_t dir_lba, uint32_t dir_size, const std::string& prefix, uint32_t depth);

    // Backing store (either file stream or in-memory buffer)
    DiscFormat           format_        = DiscFormat::None;
    bool                 in_memory_     = false;
    std::vector<uint8_t> mem_buf_{};
    std::ifstream        file_{};
    uint64_t             backing_size_  = 0u;
    uint32_t             total_sectors_ = 0u;

    // CHD v5 state + O(1) 64-hunk LRU cache + zero-alloc decompression scratch buffers
    uint32_t                    chd_compressors_[4]{};
    uint64_t                    chd_logical_bytes_ = 0u;
    uint64_t                    chd_map_offset_    = 0u;
    uint32_t                    chd_hunk_bytes_    = 0u;
    uint32_t                    chd_unit_bytes_    = 0u;
    uint32_t                    chd_total_hunks_   = 0u;
    std::vector<ChdMapEntry>    chd_map_{};
    std::array<ChdLruSlot, kChdLruSlots> chd_lru_{};
    int32_t                     chd_lru_head_      = -1;
    int32_t                     chd_lru_tail_      = -1;
    std::unordered_map<uint32_t, int32_t> chd_lru_map_{};
    std::vector<uint8_t>        chd_comp_scratch_{};
    std::vector<uint8_t>        chd_base_scratch_{};
    std::vector<uint8_t>        chd_sub_scratch_{};
    uint64_t                    chd_cache_hits_    = 0u;
    uint64_t                    chd_cache_misses_  = 0u;

    // ISO-9660 O(1) XXH3-64 index (bucket vector handles theoretical hash collisions)
    std::unordered_map<uint64_t, std::vector<CdFileEntry>> file_index_{};
    std::unordered_map<uint64_t, std::vector<CdFileEntry>> base_iso_index_{};

    // Mod / L10N Host Overlay state
    std::vector<OverlayExtent>  overlay_extents_{};
    uint32_t                    next_overlay_lba_ = kOverlayBaseLba;
};

} // namespace ps2::iop
