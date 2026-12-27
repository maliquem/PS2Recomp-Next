// include/gs_vk/vk_gs_renderer.hpp
#pragma once

#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_bindless_table.hpp"
#include "gs_vk/vram_page_tracker.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ps2::gs_vk {

class HdTexManager;

// Interface para substituição HLE de pós-processamento (Channel Shuffle -> 1 Compute Dispatch)
class HlePostProcessShader {
public:
    virtual ~HlePostProcessShader() = default;
    virtual bool execute(const ps2::gif::HlePostProcessDesc& desc) noexcept = 0;
};

// Comando indireto compatível com VkDrawIndexedIndirectCommand (gl_BaseInstance == índice em StateBuffer)
struct GsIndirectDrawCmd {
    uint32_t index_count    = 0;
    uint32_t instance_count = 1;
    uint32_t first_index    = 0;
    int32_t  vertex_offset  = 0;
    uint32_t first_instance = 0;
};

struct VkGsRendererConfig {
    uint32_t                 fb_width                 = 640u;
    uint32_t                 fb_height                = 448u;
    float                    upscale_factor           = 1.0f;
    float                    widescreen_aspect        = 1.0f;
    bool                     enable_validation        = false;
    bool                     headless                 = true;
    bool                     enable_swapchain         = false;
    bool                     enable_fast_rop          = true;
    std::vector<std::string> host_instance_extensions{};
    std::string              shader_dir{};
    std::string              pipeline_cache_path{};
    bool                     prewarm_fast_pipelines   = true;
    std::string              hd_pack_dir{};
    bool                     hd_pack_sync_load        = false;
};

struct VkGsTelemetry {
    double   rov_gpu_ms                  = 0.0;
    double   semaphore_wait_ms           = 0.0;
    double   upload_buffer_mb            = 0.0;
    double   uber_batch_coalescence      = 1.0;
    uint64_t frame_draws                 = 0;
    uint64_t frame_indirect_cmds         = 0;
    uint64_t total_frames                = 0;
    uint64_t rtt_hits                    = 0;
    uint64_t tex_cache_hits              = 0;
    uint64_t tex_cache_misses            = 0;
    uint64_t fast_rop_draws              = 0;
    uint64_t rov_fallback_draws          = 0;
    uint64_t fast_rov_transitions        = 0;
    uint64_t frame_render_passes         = 0;
    uint64_t frame_segments              = 0;
    uint64_t frame_self_rtt_copies       = 0;
    uint64_t frame_hd_copies             = 0;
    uint64_t pipeline_cache_loaded_bytes = 0;
    uint64_t hd_tex_hits                 = 0;
    uint64_t hd_tex_uploads              = 0;
};

// Montador de primitivas sem Geometry Shader (expande SPRITE e TRIANGLE_FAN no CPU/buffer)
class PrimitiveAssembler {
public:
    std::vector<GsVertexHighRes> vertices;
    std::vector<uint32_t>        indices;

    void clear() noexcept {
        vertices.clear();
        indices.clear();
    }

    // Expande SPRITE (2 vértices -> 4 vértices + 6 índices, atributos flat herdados de v1!)
    void append_sprite(const GsVertexHighRes& v0, const GsVertexHighRes& v1) {
        const uint32_t base = static_cast<uint32_t>(vertices.size());
        const float xs[2]{v0.pos_xy[0], v1.pos_xy[0]};
        const float ys[2]{v0.pos_xy[1], v1.pos_xy[1]};
        const float ss[2]{v0.st[0],     v1.st[0]};
        const float ts[2]{v0.st[1],     v1.st[1]};

        for (int corner = 0; corner < 4; ++corner) {
            GsVertexHighRes dst{};
            dst.pos_xy[0] = xs[corner & 1];
            dst.pos_xy[1] = ys[(corner >> 1) & 1];
            dst.pos_z     = v1.pos_z;
            dst.q         = v1.q;
            dst.st[0]     = ss[corner & 1];
            dst.st[1]     = ts[(corner >> 1) & 1];
            dst.rgba      = v1.rgba;
            dst.fog_flags = v1.fog_flags & ~0x100u; // Força IIP=0 (Flat) em SPRITE
            vertices.push_back(dst);
        }

        const uint32_t quad_idx[6]{0u, 1u, 2u, 2u, 1u, 3u};
        for (uint32_t q : quad_idx) {
            indices.push_back(base + q);
        }
    }

    // Expande TRIANGLE_FAN sem Geometry Shader
    void append_triangle_fan(const GsVertexHighRes* fan_verts, std::size_t count) {
        if (count < 3u) return;
        const uint32_t base = static_cast<uint32_t>(vertices.size());
        vertices.insert(vertices.end(), fan_verts, fan_verts + count);
        for (std::size_t i = 1u; i + 1u < count; ++i) {
            indices.push_back(base);
            indices.push_back(base + static_cast<uint32_t>(i));
            indices.push_back(base + static_cast<uint32_t>(i + 1u));
        }
    }

    void append_triangle(const GsVertexHighRes& v0, const GsVertexHighRes& v1, const GsVertexHighRes& v2) {
        const uint32_t base = static_cast<uint32_t>(vertices.size());
        vertices.push_back(v0);
        vertices.push_back(v1);
        vertices.push_back(v2);
        indices.push_back(base + 0u);
        indices.push_back(base + 1u);
        indices.push_back(base + 2u);
    }
};

#if PS2_HAS_VULKAN_HEADERS

struct PresentDepthInfo {
    VkImage       depth_img  = VK_NULL_HANDLE;
    VkImageView   depth_view = VK_NULL_HANDLE;
    uint32_t      width      = 0u;
    uint32_t      height     = 0u;
    VkImageLayout layout     = VK_IMAGE_LAYOUT_UNDEFINED;
    bool          valid      = false;
    bool          reversed_z = true;
    bool          is_2d_only = false;
};

// Renderer Híbrido Vulkan 1.3:
// - VK_KHR_dynamic_rendering, VK_KHR_timeline_semaphore, VK_KHR_buffer_device_address
// - VK_EXT_descriptor_indexing (Bindless), VK_EXT_fragment_shader_interlock (ROV)
// - VRAM de 4 MiB canônica em SSBO + Compute Swizzle/Unswizzle + Fast-Path / Interlock-Path
class VkGsRenderer {
public:
    using PresentDepthInfo = ps2::gs_vk::PresentDepthInfo;
    struct RingBuffer {
        VkBuffer        buffer     = VK_NULL_HANDLE;
        VkDeviceMemory  memory     = VK_NULL_HANDLE;
        void*           mapped     = nullptr;
        VkDeviceAddress bda        = 0;
        VkDeviceSize    size       = 0;
        bool            is_rebar   = false;
    };

    struct PageMask {
        uint64_t w[8]{};
        void reset() noexcept { for (auto& v : w) v = 0u; }
        void set(uint32_t page) noexcept { const uint32_t p = page & 0x1FFu; w[p >> 6] |= (1ULL << (p & 63u)); }
        [[nodiscard]] bool any() const noexcept {
            return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0u;
        }
        [[nodiscard]] bool overlaps(const PageMask& o) const noexcept {
            return ((w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]) | (w[3] & o.w[3]) |
                    (w[4] & o.w[4]) | (w[5] & o.w[5]) | (w[6] & o.w[6]) | (w[7] & o.w[7])) != 0u;
        }
        void unite(const PageMask& o) noexcept {
            for (int i = 0; i < 8; ++i) w[i] |= o.w[i];
        }
    };

    struct DirtyRect {
        uint32_t x0 = UINT32_MAX;
        uint32_t y0 = UINT32_MAX;
        uint32_t x1 = 0u;
        uint32_t y1 = 0u;
        [[nodiscard]] bool empty() const noexcept { return x0 >= x1 || y0 >= y1; }
        void reset() noexcept { x0 = y0 = UINT32_MAX; x1 = y1 = 0u; }
        void unite(uint32_t ax0, uint32_t ay0, uint32_t ax1, uint32_t ay1) noexcept {
            if (ax0 >= ax1 || ay0 >= ay1) return;
            if (ax0 < x0) x0 = ax0;
            if (ay0 < y0) y0 = ay0;
            if (ax1 > x1) x1 = ax1;
            if (ay1 > y1) y1 = ay1;
        }
        void unite(const DirtyRect& o) noexcept {
            if (!o.empty()) unite(o.x0, o.y0, o.x1, o.y1);
        }
        [[nodiscard]] bool overlaps(const DirtyRect& o) const noexcept {
            return !empty() && !o.empty() && x0 < o.x1 && o.x0 < x1 && y0 < o.y1 && o.y0 < y1;
        }
    };

    // Cobertura opaca 1x em tiles 16x16 (ate 1024x1024 = 64x64 tiles) para poda lossless na Command Tape
    struct TileMask {
        uint64_t rows[64]{};
        void reset() noexcept { for (auto& r : rows) r = 0ULL; }
        [[nodiscard]] bool any() const noexcept {
            uint64_t acc = 0ULL;
            for (uint64_t r : rows) acc |= r;
            return acc != 0ULL;
        }
        void set_full(uint32_t w_1x, uint32_t h_1x) noexcept {
            reset();
            const uint32_t tx = std::min((w_1x + 15u) >> 4u, 64u);
            const uint32_t ty = std::min((h_1x + 15u) >> 4u, 64u);
            const uint64_t m  = (tx >= 64u) ? ~0ULL : ((1ULL << tx) - 1ULL);
            for (uint32_t y = 0u; y < ty; ++y) rows[y] = m;
        }
        void mark_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t w_1x, uint32_t h_1x) noexcept {
            if (w_1x == 0u || h_1x == 0u || w_1x > 1024u || h_1x > 1024u || x0 >= x1 || y0 >= y1) return;
            const uint32_t tx_cnt = (w_1x + 15u) >> 4u;
            const uint32_t ty_cnt = (h_1x + 15u) >> 4u;
            const uint32_t tx0    = (x0 + 15u) >> 4u;
            const uint32_t tx1    = (x1 >= w_1x) ? tx_cnt : (x1 >> 4u);
            const uint32_t ty0    = (y0 + 15u) >> 4u;
            const uint32_t ty1    = (y1 >= h_1x) ? ty_cnt : (y1 >> 4u);
            if (tx0 >= tx1 || ty0 >= ty1) return;
            const uint64_t rm = ((tx1 - tx0) >= 64u) ? ~0ULL : (((1ULL << (tx1 - tx0)) - 1ULL) << tx0);
            for (uint32_t ty = ty0; ty < ty1; ++ty) rows[ty] |= rm;
        }
        void clear_mask(const TileMask& kill) noexcept {
            for (int i = 0; i < 64; ++i) rows[i] &= ~kill.rows[i];
        }
    };

    struct DrawAccessInfo {
        bool             writes_color    = true;
        bool             reads_dst_color = false;
        bool             reads_dst_z     = false;
        bool             reads_self_rtt  = false;
        bool             is_pure_kill    = false;
        uint32_t         rtt_src_fbp     = UINT32_MAX;
        const DirtyRect* color_kill_1x   = nullptr;
        const DirtyRect* z_kill_1x       = nullptr;
        uint32_t         fb_w_1x         = 0u;
        uint32_t         fb_h_1x         = 0u;
    };

    struct TwoPassTri2D {
        float x[3]{};
        float y[3]{};
    };

    struct FastDrawState {
        FastRopKey pipe_key{};
        bool       depth_test  = false;
        bool       depth_write = false;
        uint8_t    depth_op    = 1u; // 0=NEVER, 1=ALWAYS, 2=GEQUAL, 3=GREATER
        uint32_t   scissor_x   = 0u;
        uint32_t   scissor_y   = 0u;
        bool operator==(const FastDrawState&) const noexcept = default;
    };

    struct PreambleOp {
        enum class Kind : uint8_t { SwizzleUpload = 0, VramCopyLinear = 1, UnswizzleTex = 2 };
        Kind            kind          = Kind::SwizzleUpload;
        bool            dst_undefined = false;
        PageMask        write_pages{};
        PageMask        read_pages{};
        uint32_t        dbp = 0, dbw = 0, dpsm = 0, dsax = 0, dsay = 0, rrw = 0, rrh = 0, src_word_ofs = 0;
        VkDeviceSize    src_byte_ofs  = 0;
        VkDeviceSize    dst_byte_ofs  = 0;
        VkDeviceSize    copy_bytes    = 0;
        VkImage         dst_img       = VK_NULL_HANDLE;
        VkDescriptorSet unswz_set     = VK_NULL_HANDLE;
        uint32_t        tbp0 = 0, tbw = 0, psm = 0, cbp = 0, cpsm = 0, csm = 0, csa = 0, tex_aem_ta = 0, w = 0, h = 0;
    };

    struct FbKey {
        uint32_t fbp = 0;
        uint32_t fbw = 0;
        uint32_t psm = 0;
        bool operator==(const FbKey& o) const noexcept {
            return fbp == o.fbp && fbw == o.fbw && psm == o.psm;
        }
    };
    struct FbKeyHash {
        std::size_t operator()(const FbKey& k) const noexcept {
            return static_cast<std::size_t>(k.fbp) ^ (static_cast<std::size_t>(k.fbw) << 14) ^
                   (static_cast<std::size_t>(k.psm) << 22);
        }
    };

    struct BodyOp {
        enum class Kind : uint8_t { Draw = 0, ClearFb = 1, HdCopy = 2, SelfRttCopy = 3, PrepareRtt = 4 };
        Kind          kind            = Kind::Draw;
        bool          interlock       = false;
        bool          writes_color    = true;
        bool          writes_z        = false;
        bool          has_reversed_z_write = false;
        bool          reads_dst_color = false;
        bool          reads_dst_z     = false;
        bool          reads_self_rtt  = false;
        bool          is_pure_kill    = false;
        bool          rov_sc_full     = false;
        bool          is_blit         = false;
        FbKey         fb_key{UINT32_MAX, 0u, 0u};
        FbKey         dst_fb_key{UINT32_MAX, 0u, 0u};
        uint64_t      zb_key          = UINT64_MAX;
        FastDrawState fast{};
        DirtyRect     rov_sc_1x{};
        uint32_t      first_cmd       = 0u;
        uint32_t      cmd_count       = 0u;
        uint32_t      clear_rgba      = 0u;
        uint32_t      copy_first      = 0u;
        uint32_t      copy_count      = 0u;
        uint32_t      color_kill_idx  = UINT32_MAX;
        uint32_t      z_kill_idx      = UINT32_MAX;
        uint32_t      rtt_read_first  = 0u;
        uint32_t      rtt_read_count  = 0u;
        VkImageBlit   blit{};
    };

    static constexpr uint32_t kFramesInFlight  = 2u;
    static constexpr uint32_t kGuestVramBlocks = 16384u; // 4 MiB guest GS VRAM = 0x0000..0x3FFF (virtual FBs >= 0x4000u)
    using PreSubmitHook = void (*)(void* user);

private:
    struct FrameSlot {
        VkCommandPool   cmd_pool    = VK_NULL_HANDLE;
        VkCommandBuffer cmd_buf     = VK_NULL_HANDLE;
        VkQueryPool     ts_pool     = VK_NULL_HANDLE;
        uint64_t        pending_val = 0;
        bool            ts_valid    = false;
        bool            recording   = false;
        VkDeviceSize    vb_cursor   = 0;
        VkDeviceSize    ib_cursor   = 0;
        VkDeviceSize    st_cursor   = 0;
        VkDeviceSize    ind_cursor  = 0;
        VkDeviceSize    up_cursor   = 0;
        uint64_t        frame_draws = 0;
        uint64_t        frame_cmds  = 0;
        uint64_t        frame_fast_draws    = 0;
        uint64_t        frame_rov_draws     = 0;
        uint64_t        frame_transitions   = 0;
        uint64_t        frame_render_passes   = 0;
        uint64_t        frame_segments        = 0;
        uint64_t        frame_self_rtt_copies = 0;
        uint64_t        frame_hd_copies       = 0;
        uint64_t        reported_draws        = 0;
        uint64_t        reported_cmds         = 0;
        uint64_t        reported_fast_draws   = 0;
        uint64_t        reported_rov_draws    = 0;
        uint64_t        reported_transitions  = 0;
        uint64_t        reported_render_passes = 0;
        uint64_t        reported_segments     = 0;
        uint64_t        reported_self_rtt_copies = 0;
        uint64_t        reported_hd_copies    = 0;
        VkDeviceSize    flushed_upload_bytes  = 0;
        double          last_wait_ms          = 0.0;
        double          last_gpu_ms           = 0.0;

        void reset_pass_telemetry() noexcept {
            frame_draws              = 0;
            frame_cmds               = 0;
            frame_fast_draws         = 0;
            frame_rov_draws          = 0;
            frame_transitions        = 0;
            frame_render_passes      = 0;
            frame_segments           = 0;
            frame_self_rtt_copies    = 0;
            frame_hd_copies          = 0;
            reported_draws           = 0;
            reported_cmds            = 0;
            reported_fast_draws      = 0;
            reported_rov_draws       = 0;
            reported_transitions     = 0;
            reported_render_passes   = 0;
            reported_segments        = 0;
            reported_self_rtt_copies = 0;
            reported_hd_copies       = 0;
            flushed_upload_bytes     = 0;
            last_wait_ms             = 0.0;
            last_gpu_ms              = 0.0;
        }
        VkImage         present_img         = VK_NULL_HANDLE;
        VkDeviceMemory  present_mem         = VK_NULL_HANDLE;
        VkImageView     present_view        = VK_NULL_HANDLE;
        uint32_t        present_w           = 0;
        uint32_t        present_h           = 0;
        bool            present_init        = false;
        VkImage         present_depth_img   = VK_NULL_HANDLE;
        VkDeviceMemory  present_depth_mem   = VK_NULL_HANDLE;
        VkImageView     present_depth_view  = VK_NULL_HANDLE;
        uint32_t        present_depth_w     = 0;
        uint32_t        present_depth_h     = 0;
        bool            present_depth_init  = false;
    };

    struct ZbufTarget {
        uint32_t        zbp                    = 0;
        uint32_t        hd_width               = 0;
        uint32_t        hd_height              = 0;
        VkImage         depth_img              = VK_NULL_HANDLE;
        VkDeviceMemory  depth_mem              = VK_NULL_HANDLE;
        VkImageView     depth_view_r32ui       = VK_NULL_HANDLE;
        VkImage         fast_depth_img         = VK_NULL_HANDLE;
        VkDeviceMemory  fast_depth_mem         = VK_NULL_HANDLE;
        VkImageView     fast_depth_view        = VK_NULL_HANDLE;
        VkDescriptorSet z_sync_set             = VK_NULL_HANDLE;
        VkImageLayout   fast_depth_layout      = VK_IMAGE_LAYOUT_UNDEFINED;
        bool            initialized            = false;
        bool            fast_depth_needs_clear = true;
        bool            fast_depth_dirty       = false;
        bool            rov_depth_dirty        = false;
        DirtyRect       rov_dirty_rect{};
        DirtyRect       fast_dirty_rect{};
        FbKey           last_writer_fb_key{};
        bool            has_writer_fb          = false;
    };

    struct HdFramebuffer {
        FbKey          key{};
        uint32_t       width_1x         = 0;
        uint32_t       height_1x        = 0;
        uint32_t       hd_width         = 0;
        uint32_t       hd_height        = 0;
        VkImage        color_img        = VK_NULL_HANDLE;
        VkDeviceMemory color_mem        = VK_NULL_HANDLE;
        VkImageView    color_view_unorm = VK_NULL_HANDLE;
        VkImageView    color_view_r32ui = VK_NULL_HANDLE;
        VkImageLayout  color_layout     = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t       bindless_tex_id  = 0;
        bool           initialized      = false;
        bool           rtt_valid          = false;
        bool           dirty_for_sample   = false;
        bool           cpu_needs_rtt_prep = false;
        uint64_t       write_gen          = 0;
        uint64_t       sampled_gen        = 0;
        uint64_t       last_drawn_frame   = 0;
        uint64_t       last_zb_key          = UINT64_MAX;
        bool           depth_written        = false;
        bool           saw_reversed_z_write = false;
        bool           last_reversed_z      = true;
        bool           presented_since_draw = false;
    };

    struct RovPairKey {
        uint64_t color_view = 0;
        uint64_t depth_view = 0;
        bool operator==(const RovPairKey& o) const noexcept {
            return color_view == o.color_view && depth_view == o.depth_view;
        }
    };
    struct RovPairKeyHash {
        std::size_t operator()(const RovPairKey& k) const noexcept {
            return static_cast<std::size_t>(k.color_view ^ (k.depth_view * 0x9E3779B97F4A7C15ULL));
        }
    };

    struct CachedTexture {
        VkImage         img             = VK_NULL_HANDLE;
        VkDeviceMemory  mem             = VK_NULL_HANDLE;
        VkImageView     view            = VK_NULL_HANDLE;
        VkDescriptorSet unswz_set       = VK_NULL_HANDLE;
        uint32_t        width           = 0;
        uint32_t        height          = 0;
        uint32_t        slot            = 0;
        uint64_t        content_gen     = 0;
        uint64_t        checked_gen     = 0;
        uint64_t        used_in_segment = 0;
        uint64_t        last_frame      = 0;
        PageMask        pages{};
        bool            initialized     = false;
    };

    struct HdKeyCache {
        uint64_t canonical_key = 0u;
        uint64_t content_gen   = 0u;
        uint64_t checked_gen   = 0u;
        PageMask pages{};
        bool     valid         = false;
    };

    struct CachedTextureGroup {
        std::vector<CachedTexture> versions;
        HdKeyCache                 hd_key{};
    };

    struct SlotHdMeta {
        uint8_t is_hd        = 0u;
        uint8_t alpha_ps2    = 0u;
        uint8_t mip_count    = 1u;
        uint8_t texa_scale   = 0u;
        uint8_t has_texa_ovr = 0u;
    };

    struct HostTexture {
        VkImage        img     = VK_NULL_HANDLE;
        VkDeviceMemory mem     = VK_NULL_HANDLE;
        VkImageView    view    = VK_NULL_HANDLE;
        uint32_t       width   = 0u;
        uint32_t       height  = 0u;
        uint32_t       slot    = 0u;
        SlotHdMeta     hd_meta{};
    };

    static constexpr std::size_t kMaxCachedTextures = 2560u;

    VkGsRendererConfig       cfg_{};
    std::string              device_name_{};
    float                    timestamp_period_ns_ = 1.0f;
    VkInstance               instance_       = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_msg_      = VK_NULL_HANDLE;
    VkPhysicalDevice         phys_dev_       = VK_NULL_HANDLE;
    VkDevice                 device_         = VK_NULL_HANDLE;
    uint32_t                 queue_family_   = 0;
    VkQueue                  queue_          = VK_NULL_HANDLE;
    std::mutex               queue_mutex_{};
    VkCommandPool            cmd_pool_       = VK_NULL_HANDLE;
    VkCommandBuffer          cmd_buf_        = VK_NULL_HANDLE;
    VkSemaphore              timeline_sem_   = VK_NULL_HANDLE;
    uint64_t                 timeline_val_   = 0;

    std::array<FrameSlot, kFramesInFlight> frames_{};
    uint32_t                 cur_frame_           = 0;
    uint64_t                 frame_counter_       = 1;
    uint64_t                 vram_generation_          = 1;
    std::array<uint64_t, 512> page_gen_{};
    uint64_t                 current_segment_id_       = 1;
    std::size_t              total_cached_textures_    = 0;
    bool                     interlock_supported_      = false;
    bool                     dual_src_blend_supported_ = false;
    bool                     bc7_supported_            = false;
    bool                     d32_blit_supported_       = false;
    bool                     anisotropy_enabled_       = false;
    float                    max_sampler_anisotropy_   = 1.0f;
    uint32_t                 phys_vendor_id_           = 0u;
    uint32_t                 phys_device_id_           = 0u;
    std::array<uint8_t, VK_UUID_SIZE> phys_cache_uuid_{};
    bool                     swapchain_enabled_        = false;
    std::atomic<uint32_t>    validation_errors_{0u};
    VkGsTelemetry            telemetry_{};
    VkPipelineCache          pipeline_cache_           = VK_NULL_HANDLE;
    std::unique_ptr<HdTexManager> hd_tex_mgr_{};
    std::vector<uint8_t>     vram_cpu_mirror_{};
    std::string              texture_dump_dir_{};
    std::unordered_set<uint64_t> dumped_texture_keys_{};
    uint64_t                 dumped_texture_count_     = 0u;

    // VRAM canônica de 4 MiB + Staging upload
    RingBuffer               vram_ssbo_{};
    RingBuffer               upload_staging_{};

    // Resizable BAR Ring Buffers (Vertex, Index, State BDA, Indirect)
    RingBuffer               vb_ring_{};
    RingBuffer               ib_ring_{};
    RingBuffer               state_bda_ring_{};
    RingBuffer               indirect_ring_{};

    // Framebuffer alvo padrão (usado pelos testes headless/Fase 5)
    VkImage                  color_img_       = VK_NULL_HANDLE;
    VkDeviceMemory           color_mem_       = VK_NULL_HANDLE;
    VkImageView              color_view_unorm_ = VK_NULL_HANDLE;
    VkImageView              color_view_r32ui_ = VK_NULL_HANDLE;

    VkImage                  depth_img_       = VK_NULL_HANDLE;
    VkDeviceMemory           depth_mem_       = VK_NULL_HANDLE;
    VkImageView              depth_view_r32ui_ = VK_NULL_HANDLE;

    VkImage                  fast_depth_img_  = VK_NULL_HANDLE;
    VkDeviceMemory           fast_depth_mem_  = VK_NULL_HANDLE;
    VkImageView              fast_depth_view_ = VK_NULL_HANDLE;

    // Multi-Framebuffer HD cache + shared Z-buffer cache + Texture cache
    std::unordered_map<FbKey, HdFramebuffer, FbKeyHash>             fb_cache_{};
    std::unordered_map<uint64_t, ZbufTarget>                        zb_cache_{};
    std::unordered_map<RovPairKey, VkDescriptorSet, RovPairKeyHash> rov_pair_cache_{};
    std::unordered_map<BindlessTextureKey, CachedTextureGroup, BindlessTextureKeyHash> tex_cache_{};
    std::unordered_map<uint32_t, HostTexture>                       host_textures_{};
    HdFramebuffer*           active_fb_       = nullptr;
    ZbufTarget*              active_zb_       = nullptr;
    FbKey                    active_fb_key_{UINT32_MAX, 0u, 0u};
    uint64_t                 active_zb_key_   = UINT64_MAX;
    VkDescriptorSet          active_rov_set_  = VK_NULL_HANDLE;
    uint32_t                 active_fb_w_1x_  = 640u;
    uint32_t                 active_fb_h_1x_  = 448u;
    uint32_t                 active_fb_hd_w_  = 640u;
    uint32_t                 active_fb_hd_h_  = 448u;
    uint32_t                 active_fb_psm_   = 0x00u;
    uint32_t                 active_zpsm_     = 0x31u;
    VkImage                  fallback_tex_img_  = VK_NULL_HANDLE;
    VkDeviceMemory           fallback_tex_mem_  = VK_NULL_HANDLE;
    VkImageView              fallback_tex_view_ = VK_NULL_HANDLE;
    uint32_t                 fallback_tex_slot_ = 0u;
    VkImage                  self_rtt_img_    = VK_NULL_HANDLE;
    VkDeviceMemory           self_rtt_mem_    = VK_NULL_HANDLE;
    VkImageView              self_rtt_view_   = VK_NULL_HANDLE;
    uint32_t                 self_rtt_slot_            = 0u;
    uint32_t                 self_rtt_w_               = 0u;
    uint32_t                 self_rtt_h_               = 0u;
    bool                     self_rtt_img_initialized_ = false;
    bool                     self_rtt_valid_           = false;
    FbKey                    self_rtt_fb_key_{UINT32_MAX, 0u, 0u};
    DirtyRect                self_rtt_dirty_1x_{};
    uint32_t                 self_rtt_bits_w_          = 0u;
    uint32_t                 self_rtt_bits_h_          = 0u;
    std::vector<uint64_t>    self_rtt_dirty_bits_{};
    bool                     self_rtt_pass_active_     = false;
    float                    self_rtt_pass_dx_         = 0.0f;
    float                    self_rtt_pass_dy_         = 0.0f;
    GsPrimitiveState         self_rtt_pass_state_{};

    // Bindless table (Set 0) e Rov targets descriptor set (Set 1)
    VkBindlessTable          bindless_{};
    VkDescriptorSetLayout    rov_set_layout_  = VK_NULL_HANDLE;
    VkDescriptorPool         rov_pool_        = VK_NULL_HANDLE;
    VkDescriptorSet          rov_set_         = VK_NULL_HANDLE;

    // Compute descriptors (Swizzle Upload / Unswizzle CLUT em cache)
    VkDescriptorSetLayout    compute_set_layout_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout    unswizzle_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool         compute_pool_         = VK_NULL_HANDLE;
    VkDescriptorPool         tex_unswz_pool_       = VK_NULL_HANDLE;
    VkDescriptorSet          upload_set_             = VK_NULL_HANDLE;
    VkDescriptorSet          unswizzle_set_          = VK_NULL_HANDLE;
    VkDescriptorSetLayout    z_sync_set_layout_      = VK_NULL_HANDLE;
    VkDescriptorPool         z_sync_pool_            = VK_NULL_HANDLE;
    VkDescriptorSet          z_sync_set_             = VK_NULL_HANDLE;
    VkImageLayout            color_layout_           = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout            fast_depth_layout_      = VK_IMAGE_LAYOUT_UNDEFINED;
    bool                     fast_depth_needs_clear_ = true;
    bool                     fast_depth_dirty_       = false;
    bool                     rov_depth_dirty_        = false;
    DirtyRect                rov_dirty_rect_{};
    DirtyRect                fast_dirty_rect_{};

    // Pipelines e layouts (64 variantes Fast-Path criadas sob demanda + Z-sync D32<->R32)
    VkShaderModule           vert_mod_               = VK_NULL_HANDLE;
    VkShaderModule           fast_frag_mod_          = VK_NULL_HANDLE;
    VkShaderModule           fast_earlyz_frag_mod_   = VK_NULL_HANDLE;
    VkPipelineLayout         gfx_pipe_layout_        = VK_NULL_HANDLE;
    std::array<VkPipeline, kFastRopPipelineCount> fast_pipelines_{};
    VkPipeline               interlock_pipeline_     = VK_NULL_HANDLE;
    VkPipelineLayout         z_sync_pipe_layout_     = VK_NULL_HANDLE;
    VkPipeline               z_d32_to_r32_pipe_      = VK_NULL_HANDLE;
    VkPipeline               z_r32_to_d32_pipe_      = VK_NULL_HANDLE;
    VkPipelineLayout         swizzle_pipe_layout_    = VK_NULL_HANDLE;
    VkPipeline               swizzle_upload_pipe_    = VK_NULL_HANDLE;
    VkPipelineLayout         unswizzle_pipe_layout_  = VK_NULL_HANDLE;
    VkPipeline               unswizzle_clut_pipe_    = VK_NULL_HANDLE;

    // Rastreio conservador de [min_alpha, max_alpha] por coluna de 64 B (65536 colunas) e por slot bindless
    std::array<uint8_t, 65536>                         col_min_alpha_{};
    std::array<uint8_t, 65536>                         col_max_alpha_{};
    std::array<uint8_t, VkBindlessTable::kMaxTextures> slot_min_alpha_{};
    std::array<uint8_t, VkBindlessTable::kMaxTextures> slot_max_alpha_{};
    std::array<uint32_t, VkBindlessTable::kMaxTextures> slot_rtt_fbp_{};
    std::array<SlotHdMeta, VkBindlessTable::kMaxTextures> slot_hd_meta_{};
    uint32_t                                           last_state_idx_[2]{UINT32_MAX, UINT32_MAX};

    struct PendingTwoPassPrim {
        uint32_t     first_idx      = 0u;
        uint32_t     idx_count      = 0u;
        uint32_t     state_idx0     = 0u;
        uint32_t     state_idx1     = 0u;
        uint32_t     rtt_src_fbp    = UINT32_MAX;
        bool         reads_self_rtt = false;
        DirtyRect    drect{};
        TwoPassTri2D tris[2]{};
        uint8_t      tri_count      = 0u;
    };

    static constexpr std::size_t kMaxPendingTwoPass = 512u;

    // Estado CPU do batch/segmento atual (Command Tape: Compute Preamble + Graphics Body)
    ps2::gs::VramBlockTracker                 vram_tracker_{};
    PrimitiveAssembler                        assembler_{};
    std::vector<GsPrimitiveState>             states_{};
    std::vector<PreambleOp>                   preamble_ops_{};
    std::vector<BodyOp>                       body_ops_{};
    std::vector<VkImageCopy>                  body_copies_{};
    std::vector<TileMask>                     body_kill_masks_{};
    std::vector<uint32_t>                     body_rtt_reads_{};
    std::vector<VkDrawIndexedIndirectCommand> tape_cmds_{};
    std::vector<PendingTwoPassPrim>           pending_twopass_{};
    FbKey                                     twopass_fb_key_{UINT32_MAX, 0u, 0u};
    uint64_t                                  twopass_zb_key_          = UINT64_MAX;
    FastDrawState                             twopass_fds0_{};
    FastDrawState                             twopass_fds1_{};
    bool                                      twopass_wz0_             = false;
    bool                                      twopass_wz1_             = false;
    bool                                      twopass_reads_dst_color_ = false;
    bool                                      twopass_reads_dst_z_     = false;
    DirtyRect                                 twopass_dirty_1x_{};
    uint32_t                                  twopass_bits_w_ = 0u;
    uint32_t                                  twopass_bits_h_ = 0u;
    std::vector<uint64_t>                     twopass_dirty_bits_{};
    std::vector<VkImageMemoryBarrier2>        pre_img_barriers_{};
    std::vector<VkImageMemoryBarrier2>        post_img_barriers_{};
    HlePostProcessShader*                     hle_postfx_           = nullptr;
    PreSubmitHook                             pre_submit_hook_      = nullptr;
    void*                                     pre_submit_hook_user_ = nullptr;

    [[nodiscard]] uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept;
    [[nodiscard]] bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                     VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags fallback,
                                     bool query_bda, RingBuffer& out) noexcept;
    void destroy_buffer(RingBuffer& b) noexcept;
    [[nodiscard]] VkShaderModule load_shader_module(const std::string& path) const noexcept;
    [[nodiscard]] bool create_targets() noexcept;
    [[nodiscard]] bool init_pipeline_cache() noexcept;
    [[nodiscard]] bool create_pipelines() noexcept;
    [[nodiscard]] bool ensure_frame_recording() noexcept;
    [[nodiscard]] bool has_pending_hd_uploads() const noexcept;
    [[nodiscard]] bool tape_empty() const noexcept {
        return preamble_ops_.empty() && body_ops_.empty() && pending_twopass_.empty() && !has_pending_hd_uploads();
    }
    void clear_tape() noexcept;
    [[nodiscard]] uint32_t intern_state(const GsPrimitiveState& pst) noexcept;
    void emit_body_draw(const FbKey& fb_key, uint64_t zb_key, bool is_rov, const FastDrawState& fds, bool wz,
                        uint32_t first_idx, uint32_t idx_count, uint32_t state_idx,
                        const uint32_t* rov_scissor,
                        const DrawAccessInfo& access) noexcept;
    void flush_pending_twopass() noexcept;
    void prune_overwritten_body_ops() noexcept;
    [[nodiscard]] bool record_segment(VkCommandBuffer cmd, FrameSlot* slot) noexcept;
    [[nodiscard]] bool flush_segment() noexcept;
    void flush_and_submit_open_slot(bool wait_all_idle) noexcept;
    void ensure_tape_ring_space(std::size_t extra_v, std::size_t extra_i,
                                std::size_t extra_s, std::size_t extra_c) noexcept;
    [[nodiscard]] bool create_cached_texture(uint32_t w, uint32_t h, const PageMask& pages,
                                             CachedTexture& out) noexcept;
    [[nodiscard]] bool is_pages_fresh(const PageMask& pages, uint64_t content_gen, uint64_t& checked_gen) const noexcept;
    [[nodiscard]] bool is_texture_fresh(CachedTexture& ct) const noexcept;
    [[nodiscard]] uint32_t resolve_texture_impl(
        uint32_t tbp0, uint32_t tbw, uint32_t psm,
        uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
        uint32_t tex_aem_ta, uint32_t width, uint32_t height,
        bool allow_hd, bool& out_is_rtt,
        uint32_t* out_rtt_off_x, uint32_t* out_rtt_off_y,
        uint32_t* out_rtt_w, uint32_t* out_rtt_h);
    [[nodiscard]] PageMask active_rt_page_mask() const noexcept;
    void mark_pages_written(const PageMask& pages) noexcept;
    [[nodiscard]] bool queue_vram_linear_page_copy(uint32_t sbp, uint32_t dbp, uint32_t num_pages) noexcept;
    [[nodiscard]] VkDescriptorSet get_or_create_rov_set(VkImageView color_r32ui, VkImageView depth_r32ui) noexcept;
    [[nodiscard]] VkDescriptorSet allocate_z_sync_set(VkImageView depth_r32ui, VkImageView fast_depth_view) noexcept;
    [[nodiscard]] VkPipeline get_or_create_fast_pipeline(FastRopKey key) noexcept;
    bool sync_z_d32_to_r32(VkCommandBuffer cmd, VkImage depth_img, VkImage fast_depth_img,
                           VkImageLayout& fast_depth_layout, VkDescriptorSet z_sync_set,
                           const DirtyRect& rect, uint32_t rt_w, uint32_t rt_h) noexcept;
    void invalidate_self_rtt() noexcept {
        self_rtt_valid_       = false;
        self_rtt_pass_active_ = false;
        self_rtt_fb_key_      = FbKey{UINT32_MAX, 0u, 0u};
        self_rtt_dirty_1x_.reset();
    }
    void invalidate_self_rtt_for(const FbKey& fk) noexcept {
        if (self_rtt_valid_ && self_rtt_fb_key_ == fk) invalidate_self_rtt();
    }
    void submit_indexed(const GsContextRegs& regs, uint32_t first_vtx, uint32_t first_idx, uint32_t idx_count,
                        uint32_t min_vertex_alpha, uint32_t max_vertex_alpha,
                        float xyoff_x, float xyoff_y,
                        uint32_t tex_id, uint32_t sampler_id, uint32_t recomp_tag,
                        uint32_t tex_w, uint32_t tex_h,
                        const DirtyRect* dest_rect_1x = nullptr,
                        const DirtyRect* sample_rect_1x = nullptr,
                        bool is_tiled_sprite = false, float tile_dx = 0.0f, float tile_dy = 0.0f,
                        float tile_w = 0.0f, float tile_h = 0.0f,
                        const DirtyRect* kill_color_1x = nullptr,
                        const DirtyRect* kill_z_1x = nullptr);
    void compute_texture_alpha_range(uint32_t tbp0, uint32_t tbw, uint32_t psm,
                                     uint32_t cbp, uint32_t cpsm, uint32_t csm,
                                     uint32_t csa, uint32_t tex_aem_ta,
                                     uint32_t w, uint32_t h,
                                     uint8_t& out_min, uint8_t& out_max) const noexcept;
    [[nodiscard]] bool ensure_present_image(FrameSlot& slot, uint32_t w, uint32_t h) noexcept;
    [[nodiscard]] bool ensure_present_depth_image(FrameSlot& slot, uint32_t w, uint32_t h) noexcept;
    [[nodiscard]] bool create_host_rgba8_image(uint32_t w, uint32_t h,
                                               VkImage& out_img, VkDeviceMemory& out_mem,
                                               VkImageView& out_view) noexcept;
    [[nodiscard]] bool submit_host_rgba8_copy(VkBuffer src_buf, VkImage dst_img,
                                              uint32_t w, uint32_t h, bool reuse_image) noexcept;
    void destroy_host_textures() noexcept;
    void destroy_hd_caches(bool destroy_present = true) noexcept;
    void destroy_tex_cache(bool destroy_host_textures = false) noexcept;
    void dump_guest_texture_if_needed(uint64_t canonical_key,
                                      uint32_t tbp0, uint32_t tbw, uint32_t psm,
                                      uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
                                      uint32_t w, uint32_t h) noexcept;

public:
    VkGsRenderer();
    ~VkGsRenderer();

    VkGsRenderer(const VkGsRenderer&) = delete;
    VkGsRenderer& operator=(const VkGsRenderer&) = delete;

    [[nodiscard]] bool init(const VkGsRendererConfig& cfg);
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return device_ != VK_NULL_HANDLE; }
    [[nodiscard]] bool supports_fragment_interlock() const noexcept { return interlock_supported_; }
    [[nodiscard]] bool supports_dual_src_blend() const noexcept { return dual_src_blend_supported_; }
    [[nodiscard]] bool supports_bc7() const noexcept { return bc7_supported_; }
    [[nodiscard]] bool hd_pack_loaded() const noexcept;
    [[nodiscard]] bool save_pipeline_cache() const noexcept;
    // Optional unique-key guest texture dumping (writes deduplicated ps2t-v1-<hex>.png + textures.tsv + pack.toml)
    [[nodiscard]] bool set_texture_dump_dir(const std::string& dir);
    [[nodiscard]] const std::string& texture_dump_dir() const noexcept { return texture_dump_dir_; }
    [[nodiscard]] uint64_t dumped_texture_count() const noexcept { return dumped_texture_count_; }
    [[nodiscard]] bool fast_rop_enabled() const noexcept { return cfg_.enable_fast_rop; }
    void set_fast_rop_enabled(bool enabled) noexcept { cfg_.enable_fast_rop = enabled; }
    [[nodiscard]] bool swapchain_enabled() const noexcept { return swapchain_enabled_; }
    [[nodiscard]] uint32_t validation_error_count() const noexcept {
        return validation_errors_.load(std::memory_order_relaxed);
    }
    void increment_validation_error() noexcept {
        validation_errors_.fetch_add(1u, std::memory_order_relaxed);
    }

    // Handles Vulkan para integração zero-copy com swapchain/presenter do host
    [[nodiscard]] VkInstance       vk_instance() const noexcept { return instance_; }
    [[nodiscard]] VkPhysicalDevice vk_physical_device() const noexcept { return phys_dev_; }
    [[nodiscard]] VkDevice         vk_device() const noexcept { return device_; }
    [[nodiscard]] VkQueue          vk_queue() const noexcept { return queue_; }
    [[nodiscard]] uint32_t         vk_queue_family() const noexcept { return queue_family_; }
    [[nodiscard]] std::mutex&      queue_mutex() noexcept { return queue_mutex_; }
    [[nodiscard]] const std::string& device_name() const noexcept { return device_name_; }
    [[nodiscard]] const VkGsTelemetry& telemetry() const noexcept { return telemetry_; }
    void merge_frame_telemetry(const VkGsTelemetry& prev_pass) noexcept;
    void set_pre_submit_hook(PreSubmitHook fn, void* user) noexcept {
        pre_submit_hook_      = fn;
        pre_submit_hook_user_ = user;
    }
    [[nodiscard]] bool has_display_surface(
        uint32_t disp_fbp, uint32_t disp_fbw, uint32_t disp_psm,
        uint32_t disp_w_1x, uint32_t disp_h_1x,
        uint32_t* out_fb_w_1x = nullptr, uint32_t* out_fb_h_1x = nullptr) const noexcept;
    [[nodiscard]] float            upscale_factor() const noexcept { return cfg_.upscale_factor; }

    void set_upscale_factor(float factor) noexcept;
    void reset_hd_caches() noexcept;
    void wait_idle() noexcept;

    void set_hle_postfx_handler(HlePostProcessShader* handler) noexcept { hle_postfx_ = handler; }
    [[nodiscard]] bool dispatch_hle_postfx(const ps2::gif::HlePostProcessDesc& desc) noexcept;

    // Inicializa u_ColorFB e u_DepthZB com valores exatos (para início de frame ou teste determinístico)
    [[nodiscard]] bool clear_targets(uint32_t clear_rgba_u32, uint32_t clear_depth_u32);

    // Sincroniza VRAM canônica de 4 MiB inteira (init / savestate load)
    [[nodiscard]] bool upload_vram_raw(const void* vram_bytes, std::size_t byte_len);

    // Sincroniza apenas as páginas marcadas em `pages` de volta para `vram_ssbo_` (sem invalidar o resto do cache)
    [[nodiscard]] bool upload_vram_pages(const void* vram_bytes, std::size_t byte_len, const PageMask& pages);

    // Lê a VRAM canônica de 4 MiB de volta da GPU sob demanda (TRXDIR=1 / ReadVram / savestate save)
    [[nodiscard]] bool download_vram_raw(void* dst_bytes, std::size_t byte_len);

    // Envia dados HOST->LOCAL para a VRAM canônica de 4 MiB usando gs_swizzle_upload.comp
    [[nodiscard]] bool upload_vram_swizzled(
        uint32_t dbp, uint32_t dbw, uint32_t dpsm,
        uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
        const void* src_bytes, std::size_t byte_len);

    // TRXDIR == 2 (Local->Local): copia/blit HD entre framebuffers ativos e atualiza geração de VRAM
    [[nodiscard]] bool copy_vram_local_to_local(
        uint32_t sbp, uint32_t sbw, uint32_t spsm, uint32_t ssax, uint32_t ssay,
        uint32_t dbp, uint32_t dbw, uint32_t dpsm, uint32_t dsax, uint32_t dsay,
        uint32_t rrw, uint32_t rrh, bool* out_handled_hd = nullptr);

    // Decodifica textura da VRAM canônica + CLUT CSM1/CSM2 usando gs_unswizzle_clut.comp
    [[nodiscard]] bool unswizzle_vram_to_rgba8(
        uint32_t tbp0, uint32_t tbw, uint32_t psm,
        uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
        uint32_t tex_aem_ta, uint32_t width, uint32_t height,
        std::vector<uint32_t>& out_rgba_u32);

    // Runtime contínuo: cache multi-FB HD por (FBP, FBW, PSM) + resolução RTT 6x HD / textura VRAM
    [[nodiscard]] bool select_framebuffer(
        uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t zbp,
        uint32_t width_1x, uint32_t height_1x, uint32_t zpsm = 0x31u);
    [[nodiscard]] bool clear_active_framebuffer(uint32_t clear_rgba_u32);
    [[nodiscard]] uint32_t resolve_texture(
        uint32_t tbp0, uint32_t tbw, uint32_t psm,
        uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
        uint32_t tex_aem_ta, uint32_t width, uint32_t height,
        bool& out_is_rtt,
        uint32_t* out_rtt_off_x = nullptr, uint32_t* out_rtt_off_y = nullptr,
        uint32_t* out_rtt_w = nullptr, uint32_t* out_rtt_h = nullptr);

    // Host-owned RGBA8 bindless texture upload (SDK UI atlases / overlays without touching guest 4 MiB vram_ssbo_)
    [[nodiscard]] uint32_t upload_host_rgba8_texture(uint32_t    width,
                                                     uint32_t    height,
                                                     const void* rgba8_bytes,
                                                     bool        ps2_alpha_range = false,
                                                     uint32_t    existing_slot   = 0u);

    // Submete primitiva (expansão SPRITE / TRIANGLE) selecionando automaticamente Fast-Path vs Interlock
    void begin_batch() noexcept;
    void submit_sprite(const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1,
                       float xyoff_x, float xyoff_y, uint32_t tex_id = 0u, uint32_t sampler_id = 0u,
                       uint32_t recomp_tag = 0u, uint32_t tex_w = 1u, uint32_t tex_h = 1u);
    void submit_triangle(const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1,
                         const GsVertexHighRes& v2, float xyoff_x, float xyoff_y,
                         uint32_t tex_id = 0u, uint32_t sampler_id = 0u, uint32_t recomp_tag = 0u,
                         uint32_t tex_w = 1u, uint32_t tex_h = 1u);

    // Ring-buffer de 2 frames-in-flight com Timeline Semaphore (sem vkQueueWaitIdle por frame!)
    [[nodiscard]] bool prepare_present_frame_ex(
        uint32_t disp_fbp, uint32_t disp_fbw, uint32_t disp_psm,
        uint32_t disp_w_1x, uint32_t disp_h_1x,
        VkImage& out_img, VkImageView& out_view,
        uint32_t& out_w, uint32_t& out_h,
        PresentDepthInfo* out_depth = nullptr);
    [[nodiscard]] bool prepare_present_frame(
        uint32_t disp_fbp, uint32_t disp_fbw, uint32_t disp_psm,
        uint32_t disp_w_1x, uint32_t disp_h_1x,
        VkImage& out_img, VkImageView& out_view,
        uint32_t& out_w, uint32_t& out_h);

    // Grava CommandBuffer Vulkan 1.3 (Dynamic Rendering + BDA + Multi-Draw Indirect) e aguarda Timeline Semaphore
    [[nodiscard]] bool flush_and_wait();

    // Readback exato de u_ColorFB e u_DepthZB para validação contra ps2::gs_oracle
    [[nodiscard]] bool readback_targets(
        std::vector<uint32_t>& out_color_u32,
        std::vector<uint32_t>& out_depth_u32);

    void update_alpha_range_on_upload(uint32_t dbp, uint32_t dbw, uint32_t dpsm,
                                      uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
                                      const void* src_bytes, std::size_t byte_len) noexcept;
    void col_alpha_range(uint32_t col_idx, uint8_t& out_min, uint8_t& out_max) const noexcept {
        const std::size_t idx = col_idx & 0xFFFFu;
        out_min = col_min_alpha_[idx];
        out_max = col_max_alpha_[idx];
    }
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::gs_vk
