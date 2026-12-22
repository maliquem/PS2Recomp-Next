// include/iop_hle/mc_pad_hle.hpp
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ps2::iop {

// ============================================================================
// McServHle: Authentic 8 MiB .ps2 Memory Card (16,384 x 528 B + 128 B Hamming ECC)
//            + Virtual Folder Card Mode (Host Directory Cross-Game Save Sharing)
// ============================================================================
enum class McEccStatus : uint8_t {
    Ok = 0,
    CorrectedSingleBit,
    CorrectedEccBit,
    Uncorrectable
};

enum class McCardMode : uint8_t {
    Unmounted = 0,
    Ps2Image,
    VirtualFolder
};

struct McDirEntry {
    std::string name{};
    uint32_t    size    = 0u;
    uint16_t    attr    = 0u; // 0x0020 = dir, 0x0010 = file
    bool        is_dir  = false;
};

struct McCardInfo {
    int32_t card_type     = 0; // 0 = none, 2 = PS2 Memory Card
    int32_t free_clusters = 0;
    int32_t formatted     = 0; // 1 = formatted, 0 = unformatted
};

class McServHle {
public:
    static constexpr std::size_t kMaxPorts          = 2u;
    static constexpr std::size_t kMaxSlots          = 4u;
    static constexpr uint32_t    kPageDataBytes     = 512u;
    static constexpr uint32_t    kPageSpareBytes    = 16u;
    static constexpr uint32_t    kPageTotalBytes    = kPageDataBytes + kPageSpareBytes; // 528 B
    static constexpr uint32_t    kPagesPerCluster   = 2u;   // 1024 B
    static constexpr uint32_t    kClustersPerBlock  = 8u;   // 8 KiB
    static constexpr uint32_t    kPagesPerBlock     = kPagesPerCluster * kClustersPerBlock; // 16
    static constexpr uint32_t    kTotalClusters     = 8192u;
    static constexpr uint32_t    kTotalPages        = kTotalClusters * kPagesPerCluster; // 16,384
    static constexpr std::size_t kCardImageBytes    = static_cast<std::size_t>(kTotalPages) * kPageTotalBytes; // 8,650,752 B
    static constexpr uint32_t    kAllocOffset       = 41u;
    static constexpr uint32_t    kAllocEnd          = 8135u;
    static constexpr uint32_t    kIndirectFatCluster = 8u;
    static constexpr uint32_t    kFatStartCluster   = 9u;
    static constexpr uint32_t    kFatClusterCount   = 32u;

    // Sony PS2 MC Open flags
    static constexpr uint32_t kFlagRead   = 0x0001u;
    static constexpr uint32_t kFlagWrite  = 0x0002u;
    static constexpr uint32_t kFlagCreate = 0x0200u;
    static constexpr uint32_t kFlagTrunc  = 0x0400u;

    McServHle() = default;

    // Authentic Sony 128-byte Hamming ECC (SEC-DED: corrects 1-bit errors, detects 2-bit errors)
    static void compute_ecc_128(const uint8_t* data128, uint8_t out_ecc3[3]) noexcept;
    [[nodiscard]] static McEccStatus verify_and_correct_ecc_128(uint8_t* data128, uint8_t ecc3[3]) noexcept;
    static void compute_page_ecc(uint8_t* page528) noexcept;
    [[nodiscard]] static McEccStatus verify_page_ecc(uint8_t* page528) noexcept;

    // Mount / Format / Flush
    [[nodiscard]] bool format_card(uint32_t port, uint32_t slot);
    [[nodiscard]] bool mount_ps2_card(uint32_t port, uint32_t slot, const std::filesystem::path& image_path, bool create_if_missing = true);
    [[nodiscard]] bool mount_folder_card(uint32_t port, uint32_t slot, const std::filesystem::path& host_folder);
    void unmount_card(uint32_t port, uint32_t slot);
    [[nodiscard]] bool flush(uint32_t port, uint32_t slot);

    // Direct 528-byte page inspection (for ECC testing & raw diagnostics)
    [[nodiscard]] uint8_t* raw_page_ptr(uint32_t port, uint32_t slot, uint32_t page_idx) noexcept;
    [[nodiscard]] const uint8_t* raw_card_data(uint32_t port, uint32_t slot) const noexcept;
    [[nodiscard]] std::size_t raw_card_size(uint32_t port, uint32_t slot) const noexcept;

    // Sony McServ File & Directory Operations
    [[nodiscard]] int32_t open(uint32_t port, uint32_t slot, std::string_view path, uint32_t flags);
    int32_t close(int32_t fd);
    [[nodiscard]] int32_t read(int32_t fd, void* dst, uint32_t size);
    [[nodiscard]] int32_t write(int32_t fd, const void* src, uint32_t size);
    [[nodiscard]] int32_t seek(int32_t fd, int32_t offset, int32_t origin);
    [[nodiscard]] int32_t mkdir(uint32_t port, uint32_t slot, std::string_view path);
    [[nodiscard]] int32_t getdir(uint32_t port, uint32_t slot, std::string_view pattern, std::vector<McDirEntry>& out_entries, int32_t max_entries = 256);
    [[nodiscard]] int32_t remove(uint32_t port, uint32_t slot, std::string_view path);
    [[nodiscard]] bool    getinfo(uint32_t port, uint32_t slot, McCardInfo& out_info) const;

    [[nodiscard]] static bool wildcard_match(std::string_view pattern, std::string_view text) noexcept;

private:
    struct CardSlot {
        McCardMode            mode       = McCardMode::Unmounted;
        std::vector<uint8_t>  image{};
        std::filesystem::path backing_path{};
        bool                  formatted  = false;
        bool                  dirty      = false;
    };

    struct OpenHandle {
        bool                  in_use       = false;
        uint32_t              port         = 0u;
        uint32_t              slot         = 0u;
        uint32_t              flags        = 0u;
        uint32_t              pos          = 0u;
        // .ps2 image handle state
        uint32_t              dir_entry_page = 0u;
        uint32_t              start_cluster  = 0xFFFFFFFFu;
        uint32_t              file_size      = 0u;
        // virtual folder handle state
        std::filesystem::path host_file_path{};
    };

    [[nodiscard]] CardSlot*       get_card(uint32_t port, uint32_t slot) noexcept;
    [[nodiscard]] const CardSlot* get_card(uint32_t port, uint32_t slot) const noexcept;

    void     write_page_data(CardSlot& c, uint32_t page_idx, const uint8_t* data512) noexcept;
    void     read_page_data(const CardSlot& c, uint32_t page_idx, uint8_t* out512) const noexcept;
    uint32_t fat_get(const CardSlot& c, uint32_t alloc_cluster) const noexcept;
    void     fat_set(CardSlot& c, uint32_t alloc_cluster, uint32_t val) noexcept;
    uint32_t fat_alloc_cluster(CardSlot& c) noexcept;
    void     fat_free_chain(CardSlot& c, uint32_t start_cluster) noexcept;
    uint32_t count_free_clusters(const CardSlot& c) const noexcept;

    // Directory traversal inside .ps2 card image
    bool find_dir_entry_in_dir(const CardSlot& c, uint32_t dir_cluster, std::string_view name, uint32_t& out_entry_page, uint8_t out_entry512[512]) const noexcept;
    bool resolve_parent_dir(const CardSlot& c, std::string_view path, uint32_t& out_parent_cluster, uint32_t& out_parent_entry_page, std::string& out_leaf) const;
    bool append_dir_entry(CardSlot& c, uint32_t dir_cluster, uint32_t dir_header_page, const uint8_t entry512[512], uint32_t& out_entry_page) noexcept;

    std::array<std::array<CardSlot, kMaxSlots>, kMaxPorts> cards_{};
    std::vector<OpenHandle>                                handles_{};
};

// ============================================================================
// PadManHle: Lock-Free Seq-Lock DualShock 2 Controller State & VBlank DMA Sync
// ============================================================================
struct DualShock2PadState {
    bool                    connected = false;
    uint8_t                 mode_id   = 0x79u;   // 0x41 = Digital, 0x73 = Analog, 0x79 = DS2 Pressure
    uint16_t                buttons   = 0xFFFFu; // Active-low 16-bit mask (0 = pressed, 1 = released)
    uint8_t                 rx        = 0x80u;
    uint8_t                 ry        = 0x80u;
    uint8_t                 lx        = 0x80u;
    uint8_t                 ly        = 0x80u;
    std::array<uint8_t, 12> pressure{};          // Right, Left, Up, Down, Tri, Cir, Cross, Sq, L1, R1, L2, R2
};

class PadManHle {
public:
    static constexpr std::size_t kMaxPorts       = 2u;
    static constexpr std::size_t kMaxSlots       = 4u;
    static constexpr uint8_t     kModeDigital    = 0x41u;
    static constexpr uint8_t     kModeAnalog     = 0x73u;
    static constexpr uint8_t     kModeDualShock2 = 0x79u;
    static constexpr uint8_t     kReadyMarker    = 0x5Au;
    static constexpr std::size_t kPadPacketSize  = 32u;

    // 32-byte PS2 scePad DMA packet byte offsets
    static constexpr std::size_t kOffStatus    = 0u; // 0x00 = OK, 0xFF = disconnected
    static constexpr std::size_t kOffModeId    = 1u; // 0x41 / 0x73 / 0x79
    static constexpr std::size_t kOffMarker    = 2u; // 0x5A
    static constexpr std::size_t kOffButtonsLo = 3u;
    static constexpr std::size_t kOffButtonsHi = 4u;
    static constexpr std::size_t kOffRx        = 5u;
    static constexpr std::size_t kOffRy        = 6u;
    static constexpr std::size_t kOffLx        = 7u;
    static constexpr std::size_t kOffLy        = 8u;
    static constexpr std::size_t kOffPressure  = 9u; // 12 bytes [9..20]

    PadManHle() = default;

    [[nodiscard]] bool open_port(uint32_t port, uint32_t slot, uint32_t ee_dma_buf_phys) noexcept;
    void close_port(uint32_t port, uint32_t slot) noexcept;

    // Host input thread writer (lock-free seq-lock, never stalls EE or IOP)
    void set_host_input(uint32_t port, uint32_t slot, const DualShock2PadState& state) noexcept;
    [[nodiscard]] DualShock2PadState read_host_input(uint32_t port, uint32_t slot) const noexcept;

    // Mode lock & DualShock 2 vibration actuators (lock-free atomic)
    void set_main_mode(uint32_t port, uint32_t slot, uint8_t mode_id, bool lock) noexcept;
    void set_actuators(uint32_t port, uint32_t slot, uint8_t small_motor, uint8_t large_motor) noexcept;
    void get_actuators(uint32_t port, uint32_t slot, uint8_t& small_motor, uint8_t& large_motor) const noexcept;

    // Writes the 32-byte scePad DMA packet directly to EE RDRAM for every open port
    void vblank_dma_sync(uint8_t* ee_rdram, std::size_t rdram_bytes) const noexcept;

private:
    struct alignas(64) PadChannel {
        std::atomic<uint32_t> seq{0u};
        DualShock2PadState    state{};
        std::atomic<bool>     port_open{false};
        std::atomic<uint32_t> ee_dma_buf_phys{0u};
        std::atomic<uint8_t>  mode_override{0u};
        std::atomic<bool>     mode_locked{false};
        std::atomic<uint16_t> actuators{0u}; // lo = small_motor, hi = large_motor
    };

    std::array<std::array<PadChannel, kMaxSlots>, kMaxPorts> channels_{};
};

} // namespace ps2::iop
