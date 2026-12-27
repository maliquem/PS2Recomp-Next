// include/gs_vk/hd_tex_manager.hpp
#pragma once

#include "common/spsc_queue.hpp"
#include "gs_vk/vk_bindless_table.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ps2::gs_vk {

enum class HdTexFormat : uint8_t {
    Unknown  = 0u,
    PngRgba8 = 1u,
    DdsBc7   = 2u,
};

enum class HdAlphaMode : uint8_t {
    Ps2_128  = 0u,
    Full_255 = 1u,
};

struct HdTexEntry {
    uint64_t    key        = 0u;
    uint32_t    orig_w     = 0u;
    uint32_t    orig_h     = 0u;
    uint32_t    scale      = 1u;
    HdTexFormat format     = HdTexFormat::Unknown;
    uint32_t    psm        = 0u;
    HdAlphaMode alpha_mode = HdAlphaMode::Ps2_128;
    uint64_t    file_xxh3  = 0u;
    std::string rel_path{};
    std::string normal_rel_path{}; // Optional sibling <stem>_n.dds or <stem>_n.png
    HdTexFormat normal_format = HdTexFormat::Unknown;
    std::string orm_rel_path{};    // Optional sibling <stem>_orm.dds or <stem>_orm.png
    HdTexFormat orm_format    = HdTexFormat::Unknown;

    [[nodiscard]] bool has_normal_map() const noexcept { return !normal_rel_path.empty(); }
    [[nodiscard]] bool has_orm_map() const noexcept { return !orm_rel_path.empty(); }
};

struct HdWidescreenEntry {
    uint64_t    key        = 0u;
    uint32_t    orig_w     = 0u;
    uint32_t    orig_h     = 0u;
    uint32_t    wide_w     = 0u;
    uint32_t    scale      = 1u;
    float       anchor_x   = 0.5f;
    HdTexFormat format     = HdTexFormat::Unknown;
    HdAlphaMode alpha_mode = HdAlphaMode::Ps2_128;
    uint64_t    file_xxh3  = 0u;
    std::string rel_path{};
};

struct HdPackManifest {
    uint32_t    format_version = 0u;
    std::string game_id{};
    std::string hash_spec{};
    std::string index{"textures.tsv"};
    std::string widescreen_index{};
    std::string name{};
    std::string author{};
    std::string version{};
};

struct DecodedMipLevel {
    uint32_t    width       = 0u;
    uint32_t    height      = 0u;
    std::size_t byte_offset = 0u;
    std::size_t byte_size   = 0u;
};

struct DecodedDdsBc7 {
    uint32_t                     width     = 0u;
    uint32_t                     height    = 0u;
    uint32_t                     mip_count = 0u;
    std::vector<DecodedMipLevel> mips{};
    std::vector<uint8_t>         data{};
};

struct DecodedPngRgba8 {
    uint32_t             width         = 0u;
    uint32_t             height        = 0u;
    std::vector<uint8_t> rgba8{};
    uint8_t              min_ps2_alpha = 0u;
    uint8_t              max_ps2_alpha = 255u;
};

// Path-traversal / symlink / Windows reparse-point security validation
[[nodiscard]] bool is_safe_pack_rel_path(std::string_view rel_path) noexcept;
[[nodiscard]] bool resolve_safe_pack_file_path(
    const std::filesystem::path& pack_root,
    std::string_view rel_path,
    std::filesystem::path& out_path);

// Zero-dependency image decoders (PNG RGBA8 RFC 1950/1951 + DDS DX10 BC7_UNORM + CPU BC7 modes 0..7)
[[nodiscard]] bool decode_png_rgba8(
    const uint8_t* png_bytes, std::size_t png_size,
    HdAlphaMode alpha_mode, DecodedPngRgba8& out, std::string* out_err = nullptr);

[[nodiscard]] bool parse_dds_dx10_bc7(
    const uint8_t* dds_bytes, std::size_t dds_size,
    DecodedDdsBc7& out, std::string* out_err = nullptr);

void decode_bc7_block_rgba8(const uint8_t block[16], uint8_t out_rgba_4x4[64]) noexcept;

[[nodiscard]] bool decode_bc7_mip_to_rgba8(
    const uint8_t* bc7_blocks, std::size_t bc7_bytes,
    uint32_t width, uint32_t height,
    std::vector<uint8_t>& out_rgba8);

void compute_rgba8_alpha_range(
    const uint8_t* rgba8, std::size_t pixel_count,
    HdAlphaMode alpha_mode,
    uint8_t& out_min_ps2, uint8_t& out_max_ps2) noexcept;

// Zero-dependency PNG RGBA8 encoder (using engine RFC 1950 zlib + IEEE CRC-32)
[[nodiscard]] bool encode_png_rgba8(
    const uint8_t* rgba8, uint32_t width, uint32_t height,
    std::vector<uint8_t>& out_png, std::string* out_err = nullptr);

// SIMD/CPU Mode-6 BC7 4x4 block encoder (full 7-bit RGBA endpoints + p-bits + 4-bit indices)
void encode_bc7_block_mode6_rgba8(
    const uint8_t rgba_4x4[64], uint8_t out_block[16]) noexcept;

// Box-filtered mipmap generator + DX10 BC7_UNORM DDS writer
[[nodiscard]] bool bake_rgba8_to_bc7_dds(
    const uint8_t* rgba8, uint32_t width, uint32_t height,
    bool generate_mipmaps,
    std::vector<uint8_t>& out_dds, std::string* out_err = nullptr);

struct HdPackBakeStats {
    uint32_t textures_baked     = 0u;
    uint32_t textures_copied    = 0u;
    uint32_t companions_baked   = 0u;
    uint32_t widescreen_baked   = 0u;
    uint64_t total_output_bytes = 0u;
};

// Converts PNG assets in an HD texture pack into mipmapped BC7 .dds files and emits
// updated pack.toml + textures.tsv (+ optional widescreen.tsv) with verified XXH3-64 hashes.
[[nodiscard]] bool bake_hd_pack_directory(
    const std::string& src_pack_dir,
    const std::string& dst_pack_dir,
    HdPackBakeStats*   out_stats = nullptr,
    std::string*       out_err   = nullptr);

// Parsed immutable HD texture pack (pack.toml + textures.tsv + optional widescreen.tsv)
class HdTexturePack {
    std::filesystem::path                        root_dir_{};
    HdPackManifest                               manifest_{};
    std::unordered_map<uint64_t, HdTexEntry>     textures_{};
    std::unordered_map<uint64_t, HdWidescreenEntry> widescreen_{};
    bool                                         loaded_ = false;

public:
    [[nodiscard]] bool load_from_dir(
        const std::string& pack_dir,
        bool verify_files = false,
        std::string* out_err = nullptr);

    void clear() noexcept;

    [[nodiscard]] bool                         loaded() const noexcept { return loaded_; }
    [[nodiscard]] const HdPackManifest&        manifest() const noexcept { return manifest_; }
    [[nodiscard]] const std::filesystem::path& root_dir() const noexcept { return root_dir_; }
    [[nodiscard]] std::size_t                  texture_count() const noexcept { return textures_.size(); }
    [[nodiscard]] std::size_t                  widescreen_count() const noexcept { return widescreen_.size(); }
    [[nodiscard]] const HdTexEntry*            find_texture(uint64_t canonical_key) const noexcept;
    [[nodiscard]] const HdWidescreenEntry*     find_widescreen(uint64_t scene_key) const noexcept;
    [[nodiscard]] const std::unordered_map<uint64_t, HdTexEntry>&        textures() const noexcept { return textures_; }
    [[nodiscard]] const std::unordered_map<uint64_t, HdWidescreenEntry>& widescreen() const noexcept { return widescreen_; }
};

#if PS2_HAS_VULKAN_HEADERS

struct HdTexManagerConfig {
    std::string pack_dir{};
    bool        sync_load             = false;
    bool        verify_files          = false;
    bool        bc7_gpu_supported     = true;
    std::size_t max_resident_textures = 512u;
    std::size_t max_vram_bytes        = 512u * 1024u * 1024u;
};

struct HdResidentTexture {
    uint64_t       canonical_key   = 0u;
    uint32_t       width           = 0u;
    uint32_t       height          = 0u;
    uint32_t       mip_count       = 1u;
    uint32_t       slot            = VkBindlessTable::kInvalidSlot;
    uint32_t       normal_slot     = VkBindlessTable::kInvalidSlot;
    uint32_t       orm_slot        = VkBindlessTable::kInvalidSlot;
    HdAlphaMode    alpha_mode      = HdAlphaMode::Ps2_128;
    uint8_t        min_ps2_alpha   = 0u;
    uint8_t        max_ps2_alpha   = 128u;
    bool           is_bc7_gpu      = false;
    VkImage        image           = VK_NULL_HANDLE;
    VkDeviceMemory memory          = VK_NULL_HANDLE;
    VkImageView    view            = VK_NULL_HANDLE;
    VkImage        normal_image    = VK_NULL_HANDLE;
    VkDeviceMemory normal_memory   = VK_NULL_HANDLE;
    VkImageView    normal_view     = VK_NULL_HANDLE;
    VkImage        orm_image       = VK_NULL_HANDLE;
    VkDeviceMemory orm_memory      = VK_NULL_HANDLE;
    VkImageView    orm_view        = VK_NULL_HANDLE;
    std::size_t    vram_bytes      = 0u;
    uint64_t       last_used_frame = 0u;

    [[nodiscard]] bool has_normal_map() const noexcept { return normal_slot != VkBindlessTable::kInvalidSlot; }
    [[nodiscard]] bool has_orm_map() const noexcept { return orm_slot != VkBindlessTable::kInvalidSlot; }
};

// Lock-free async streaming HD texture manager integrated with VkGsRenderer & VkBindlessTable
class HdTexManager {
public:
    struct DecodedCompanionSurface {
        uint32_t                     width      = 0u;
        uint32_t                     height     = 0u;
        uint32_t                     mip_count  = 1u;
        bool                         is_bc7_gpu = false;
        bool                         valid      = false;
        std::vector<DecodedMipLevel> mips{};
        std::vector<uint8_t>         bytes{};
    };

    struct DecodedUploadPayload {
        uint64_t                     canonical_key = 0u;
        uint32_t                     width         = 0u;
        uint32_t                     height        = 0u;
        uint32_t                     mip_count     = 1u;
        HdAlphaMode                  alpha_mode    = HdAlphaMode::Ps2_128;
        uint8_t                      min_ps2_alpha = 0u;
        uint8_t                      max_ps2_alpha = 128u;
        bool                         is_bc7_gpu    = false;
        bool                         ok            = false;
        std::vector<DecodedMipLevel> mips{};
        std::vector<uint8_t>         bytes{};
        DecodedCompanionSurface      normal{};
        DecodedCompanionSurface      orm{};
    };

private:
    struct PendingGpuUpload {
        VkImage                        image     = VK_NULL_HANDLE;
        uint32_t                       mip_count = 1u;
        VkBuffer                       staging   = VK_NULL_HANDLE;
        VkDeviceMemory                 stag_mem  = VK_NULL_HANDLE;
        std::vector<VkBufferImageCopy> regions{};
    };

    struct DeferredResource {
        uint64_t       retire_val = 0u; // 0 = attached to currently recording cmdbuf
        VkBuffer       buffer     = VK_NULL_HANDLE;
        VkImage        image      = VK_NULL_HANDLE;
        VkImageView    view       = VK_NULL_HANDLE;
        VkDeviceMemory memory     = VK_NULL_HANDLE;
        uint32_t       slot       = VkBindlessTable::kInvalidSlot;
    };

    VkDevice           device_            = VK_NULL_HANDLE;
    VkPhysicalDevice   phys_dev_          = VK_NULL_HANDLE;
    VkSemaphore        timeline_sem_      = VK_NULL_HANDLE;
    VkBindlessTable*   bindless_          = nullptr;
    HdTexManagerConfig cfg_{};
    HdTexturePack      pack_{};

    // Render-thread owned caches (zero locks on render hot path)
    std::unordered_map<uint64_t, HdResidentTexture> resident_{};
    std::unordered_set<uint64_t>                    pending_keys_{};
    std::unordered_set<uint64_t>                    failed_keys_{};
    std::vector<PendingGpuUpload>                   pending_uploads_{};
    std::vector<DeferredResource>                   deferred_destroys_{};
    std::vector<VkImageMemoryBarrier2>              pre_barriers_{};
    std::vector<VkImageMemoryBarrier2>              post_barriers_{};
    std::size_t                                     resident_vram_bytes_ = 0u;
    uint64_t                                        total_uploads_       = 0u;
    uint64_t                                        last_submitted_val_  = 0u;

    // Lock-free SPSC queues between render thread and background decode worker
    ps2::runtime::SpscRingQueue<uint64_t, 1024u>             request_queue_{};
    ps2::runtime::SpscRingQueue<DecodedUploadPayload*, 256u> completed_queue_{};

    std::mutex              wake_mtx_{};
    std::condition_variable wake_cv_{};
    std::atomic<bool>       stop_worker_{false};
    std::thread             worker_{};

    [[nodiscard]] uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept;
    [[nodiscard]] std::unique_ptr<DecodedUploadPayload> decode_entry_from_disk(const HdTexEntry& entry) const;
    void worker_loop() noexcept;
    void wake_worker() noexcept;
    void evict_lru_if_needed(std::size_t incoming_bytes, uint64_t current_frame) noexcept;
    [[nodiscard]] bool stage_decoded_texture(DecodedUploadPayload& payload, uint64_t current_frame) noexcept;
    void destroy_deferred_entry(DeferredResource& res) noexcept;

public:
    HdTexManager() = default;
    ~HdTexManager();

    HdTexManager(const HdTexManager&) = delete;
    HdTexManager& operator=(const HdTexManager&) = delete;

    [[nodiscard]] bool init(
        VkDevice device, VkPhysicalDevice phys_dev, VkSemaphore timeline_sem,
        VkBindlessTable* bindless, const HdTexManagerConfig& cfg,
        std::string* out_err = nullptr);

    void shutdown() noexcept;
    void reset_gpu_resources() noexcept;

    [[nodiscard]] bool                 has_pack() const noexcept { return pack_.loaded() && pack_.texture_count() > 0u; }
    [[nodiscard]] const HdTexturePack& pack() const noexcept { return pack_; }
    [[nodiscard]] bool                 has_pending_uploads() const noexcept { return !pending_uploads_.empty(); }
    [[nodiscard]] uint64_t             total_uploads() const noexcept { return total_uploads_; }
    [[nodiscard]] std::size_t          resident_count() const noexcept { return resident_.size(); }

    void pump_completed_uploads(uint64_t current_frame) noexcept;
    [[nodiscard]] const HdResidentTexture* resolve_or_request(
        uint64_t canonical_key, uint64_t current_frame) noexcept;

    void record_pending_uploads(VkCommandBuffer cmd) noexcept;
    void mark_submitted(uint64_t signal_val) noexcept;
    void collect_garbage() noexcept;
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::gs_vk
