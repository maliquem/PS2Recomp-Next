// include/host/vk_frame_graph.hpp
#pragma once

#include "gs_vk/vk_bindless_table.hpp"
#include "host/postfx_profile.hpp"
#include "host/qa_dump.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace ps2::gs_vk {
struct PresentDepthInfo;
} // namespace ps2::gs_vk

namespace ps2::host {

struct VkFrameGraphConfig {
    uint32_t         scene_w           = 640u;
    uint32_t         scene_h           = 448u;
    WidescreenMode   widescreen        = WidescreenMode::Aspect4_3;
    float            widescreen_aspect = 4.0f / 3.0f;
    HdrOutputMode    hdr_mode          = HdrOutputMode::Sdr;
    float            paper_white_nits  = 200.0f;
    float            peak_nits         = 1000.0f;
    SmoothMotionMode smooth_motion     = SmoothMotionMode::Off;
    float            scene_cut_thresh  = 0.35f;
    int32_t          me_search_radius  = 16;
    PostFxConfig     postfx{};
    std::string      shader_dir{};
};

#if PS2_HAS_VULKAN_HEADERS

// Vulkan 1.3 Compute Frame Graph:
//   scene_render -> [smooth_motion (ME 8x8 + bidirectional warp on scene ONLY)]
//                -> [postfx_lighting (Half-Res GTAO+SSGI -> Denoise+PCSS+VolFog -> 5-Mip HDR Bloom -> DLAA+TAA+RCAS)]
//                -> hdr_tonemap (SDR / HDR10 ST.2084 PQ Rec.2020 / scRGB Extended Linear)
//                -> ui_compose (centered unstretched 4:3 UI_2D anchored at paper_white_nits)
class VkFrameGraph {
public:
    static constexpr uint32_t kBloomMipCount = 5u;

    VkFrameGraph() = default;
    ~VkFrameGraph();

    VkFrameGraph(const VkFrameGraph&)            = delete;
    VkFrameGraph& operator=(const VkFrameGraph&) = delete;

    [[nodiscard]] bool init(VkDevice                  device,
                            VkPhysicalDevice          phys_dev,
                            VkQueue                   queue,
                            uint32_t                  queue_family,
                            std::mutex*               queue_mutex,
                            const VkFrameGraphConfig& cfg);

    void shutdown() noexcept;

    [[nodiscard]] bool resize(uint32_t new_scene_w, uint32_t new_scene_h);

    void reset_history() noexcept {
        has_prev_scene_             = false;
        has_curr_scene_             = false;
        pending_prev_scene_promote_ = false;
        last_mv_valid_              = false;
        has_giao_hist_              = false;
        has_dlaa_hist_              = false;
        has_ae_hist_                = false;
    }

    void set_runtime_options(HdrOutputMode    hdr_mode,
                             float            paper_white_nits,
                             float            peak_nits,
                             SmoothMotionMode smooth_motion,
                             WidescreenMode   widescreen,
                             float            widescreen_aspect) noexcept;

    void set_postfx_config(const PostFxConfig& postfx) noexcept;
    [[nodiscard]] const PostFxConfig& postfx_config() const noexcept { return cfg_.postfx; }

    // Overrides the effective scene directional light (e.g. from Vu1SceneProbe) without mutating
    // user-saved PostFxConfig::light_dir or resetting temporal Post-FX histories.
    void set_dynamic_light_dir(const float dir[3], bool active) noexcept;
    [[nodiscard]] std::array<float, 3> effective_light_dir() const noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] const VkFrameGraphConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::vector<std::string>  pass_order() const;

    // Executes one frame through the Vulkan 1.3 compute Frame Graph with optional hardware D32_SFLOAT depth
    // and bandwidth-gated QA storage output writes (omitting the 5 QA diagnostic images when write_qa_outputs=false).
    // External input images are preserved in their original layouts upon return.
    // ui_plane_img may be VK_NULL_HANDLE when no UI overlay is active.
    [[nodiscard]] bool execute_frame_ex(VkImage                             curr_scene_img,
                                        uint32_t                            curr_scene_w,
                                        uint32_t                            curr_scene_h,
                                        VkImageLayout                       curr_scene_layout,
                                        VkImage                             ui_plane_img,
                                        uint32_t                            ui_w,
                                        uint32_t                            ui_h,
                                        VkImageLayout                       ui_layout,
                                        float                               interp_alpha     = 1.0f,
                                        bool                                advance_history  = true,
                                        const ps2::gs_vk::PresentDepthInfo* depth_info       = nullptr,
                                        bool                                write_qa_outputs = false);

    // 100% source-compatible entry point forwarding depth_info=nullptr, write_qa_outputs=false.
    [[nodiscard]] bool execute_frame(VkImage       curr_scene_img,
                                     uint32_t      curr_scene_w,
                                     uint32_t      curr_scene_h,
                                     VkImageLayout curr_scene_layout,
                                     VkImage       ui_plane_img,
                                     uint32_t      ui_w,
                                     uint32_t      ui_h,
                                     VkImageLayout ui_layout,
                                     float         interp_alpha    = 1.0f,
                                     bool          advance_history = true);

    // Lightweight 120-240 Hz VRR sub-frame replay: reuses cached prev_scene_, curr_scene_, ui_src_,
    // mv_field_, and unwarped t=1.0 GI/PCSS/Fog buffers; runs only interp -> optional Bloom -> spatial DLAA+compose
    // without touching temporal GI/DLAA history slots or re-reading external VkGsRenderer FrameSlot handles.
    [[nodiscard]] bool execute_interpolated_subframe(float interp_alpha);

    [[nodiscard]] VkImage     final_sdr_image() const noexcept { return final_sdr_.image; }
    [[nodiscard]] VkImage     final_hdr_image() const noexcept { return final_hdr_.image; }
    [[nodiscard]] VkImageView final_sdr_view() const noexcept { return final_sdr_.view; }
    [[nodiscard]] VkImageView final_hdr_view() const noexcept { return final_hdr_.view; }
    [[nodiscard]] uint32_t    width() const noexcept { return cfg_.scene_w; }
    [[nodiscard]] uint32_t    height() const noexcept { return cfg_.scene_h; }
    [[nodiscard]] uint32_t    mv_width() const noexcept { return mv_w_; }
    [[nodiscard]] uint32_t    mv_height() const noexcept { return mv_h_; }
    [[nodiscard]] uint32_t    half_width() const noexcept { return half_w_; }
    [[nodiscard]] uint32_t    half_height() const noexcept { return half_h_; }
    [[nodiscard]] bool        last_qa_outputs_valid() const noexcept { return last_qa_outputs_valid_; }
    [[nodiscard]] bool        ensure_final_sdr_ready() const noexcept;
    [[nodiscard]] bool        ensure_final_hdr_ready() const noexcept;

    // Synchronous GPU readbacks for QA verification & unit tests
    [[nodiscard]] bool readback_final_sdr_rgba8(std::vector<uint8_t>& out_rgba) const;
    [[nodiscard]] bool readback_final_hdr_rgba16f(std::vector<uint16_t>& out_rgba16f) const;
    [[nodiscard]] bool readback_final_hdr_rgba32f(std::vector<float>& out_rgba32f) const;
    [[nodiscard]] bool readback_mv_field_rgba16f(std::vector<float>& out_mv_xyzw,
                                                 uint32_t&           out_mv_w,
                                                 uint32_t&           out_mv_h) const;
    [[nodiscard]] bool readback_auto_exposure(float& out_adapted_luma, float& out_exposure_mult) const;

    // Emits scene_raw, scene_postfx, ui_plane, final (+ optional native_1x & depth) to QaDumper
    [[nodiscard]] bool dump_frame_to_qa(QaDumper&      dumper,
                                        uint32_t       frame_index,
                                        float          scale_factor,
                                        const uint8_t* optional_native_1x_rgba,
                                        uint32_t       nat_w,
                                        uint32_t       nat_h,
                                        const float*   optional_depth_r32f,
                                        std::string&   out_error) const;

    // Deterministic math/packing helpers
    [[nodiscard]] static float    half_to_float(uint16_t h) noexcept;
    [[nodiscard]] static uint16_t float_to_half(float f) noexcept;
    [[nodiscard]] static uint32_t pack_a2b10g10r10_unorm(float r, float g, float b, float a = 1.0f) noexcept;
    [[nodiscard]] static float    compute_ui_x_scale(WidescreenMode mode, float widescreen_aspect) noexcept;

private:
    struct GpuImage {
        VkImage               image  = VK_NULL_HANDLE;
        VkDeviceMemory        memory = VK_NULL_HANDLE;
        VkImageView           view   = VK_NULL_HANDLE;
        VkFormat              format = VK_FORMAT_UNDEFINED;
        VkImageAspectFlags    aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t              width  = 0u;
        uint32_t              height = 0u;
        mutable VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    struct DlaaComposePushConstants {
        uint32_t out_w                = 0u;
        uint32_t out_h                = 0u;
        uint32_t ui_w                 = 0u;
        uint32_t ui_h                 = 0u;
        uint32_t hdr_mode             = 0u;
        uint32_t output_flags         = 0u;
        uint32_t effect_flags         = 0u;
        uint32_t mv_w                 = 0u;
        uint32_t mv_h                 = 0u;
        float    paper_white_nits     = 200.0f;
        float    peak_nits            = 1000.0f;
        float    ui_x_scale           = 1.0f;
        float    gtao_intensity       = 0.85f;
        float    ssgi_intensity       = 0.70f;
        float    pcss_intensity       = 0.65f;
        float    bloom_intensity      = 0.22f;
        float    dlaa_temporal_weight = 0.85f;
        float    dlaa_rcas_sharpness  = 0.35f;
        float    scene_cut_thresh     = 0.35f;
        float    fog_blend            = 1.0f;
        float    depth_mv_shift       = 0.0f;
        float    ssr_intensity        = 0.45f;
    };
    static_assert(sizeof(DlaaComposePushConstants) == 88u);
    static_assert(sizeof(DlaaComposePushConstants) <= 128u);

    static constexpr VkDeviceSize kAutoExposureBufBytes = 16u;

    [[nodiscard]] uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept;
    [[nodiscard]] VkShaderModule load_shader_module(const std::string& path) const noexcept;
    [[nodiscard]] bool create_gpu_image(uint32_t           w,
                                        uint32_t           h,
                                        VkFormat           fmt,
                                        VkImageUsageFlags  usage,
                                        GpuImage&          out,
                                        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) noexcept;
    void destroy_gpu_image(GpuImage& img) noexcept;

    [[nodiscard]] bool create_fallback_images() noexcept;
    void destroy_fallback_images() noexcept;
    [[nodiscard]] bool create_auto_exposure_buffer() noexcept;
    void destroy_auto_exposure_buffer() noexcept;
    [[nodiscard]] bool create_pipelines() noexcept;
    [[nodiscard]] bool create_size_dependent_resources(uint32_t w, uint32_t h) noexcept;
    void destroy_size_dependent_resources() noexcept;
    [[nodiscard]] bool ensure_ui_src_image(uint32_t w, uint32_t h) noexcept;
    [[nodiscard]] bool ensure_resized_depth_image(uint32_t w, uint32_t h) noexcept;
    [[nodiscard]] bool ensure_readback_buffer(VkDeviceSize min_bytes) const noexcept;
    void update_static_descriptor_sets() noexcept;
    void update_dynamic_descriptor_sets(VkImageView scene_in_view,
                                        VkImageView gtao_scene_view,
                                        VkImageView depth_in_view,
                                        bool        depth_is_external,
                                        VkImageView ae_depth_view,
                                        bool        ae_depth_is_external,
                                        bool        depth_active,
                                        bool        ssr_active,
                                        bool        bloom_active,
                                        uint32_t    giao_out_idx,
                                        uint32_t    dlaa_read_idx,
                                        uint32_t    dlaa_write_idx) noexcept;
    [[nodiscard]] bool materialize_compose_outputs(uint32_t req_flags) const noexcept;
    [[nodiscard]] bool materialize_qa_outputs() const noexcept;

    [[nodiscard]] bool readback_gpu_image(const GpuImage&       img,
                                          uint32_t              bpp,
                                          std::vector<uint8_t>& out_bytes) const;

    VkDevice           device_             = VK_NULL_HANDLE;
    VkPhysicalDevice   phys_dev_           = VK_NULL_HANDLE;
    VkQueue            queue_              = VK_NULL_HANDLE;
    uint32_t           queue_family_       = 0u;
    std::mutex*        queue_mutex_        = nullptr;
    VkFrameGraphConfig cfg_{};
    bool               initialized_        = false;
    bool               d32_blit_supported_ = false;

    uint32_t mv_w_               = 0u;
    uint32_t mv_h_               = 0u;
    uint32_t half_w_             = 0u;
    uint32_t half_h_             = 0u;
    uint32_t giao_hist_idx_      = 0u;
    uint32_t dlaa_hist_idx_      = 0u;
    bool     has_prev_scene_             = false;
    bool     has_curr_scene_             = false;
    bool     pending_prev_scene_promote_ = false;
    bool     last_mv_valid_              = false;
    bool     has_giao_hist_              = false;
    bool     has_dlaa_hist_              = false;
    bool     has_ae_hist_                = false;
    bool     ae_buf_neutral_             = true;
    bool     last_used_smooth_           = false;
    bool     last_depth_active_          = false;
    bool     last_ssr_active_            = false;
    bool     last_ae_active_             = false;
    bool     last_bloom_active_          = false;
    uint32_t last_giao_out_idx_          = 0u;
    uint32_t last_dlaa_read_idx_         = 0u;
    uint32_t last_dlaa_write_idx_        = 1u;

    bool                 has_dynamic_light_dir_ = false;
    std::array<float, 3> dynamic_light_dir_     = {0.420956f, 0.821867f, 0.390888f};

    mutable bool                     has_executed_frame_    = false;
    mutable bool                     last_sdr_valid_        = false;
    mutable bool                     last_hdr_valid_        = false;
    mutable bool                     last_qa_outputs_valid_ = false;
    DlaaComposePushConstants         last_compose_pc_{};

    // Cached dynamic descriptor bindings to skip redundant vkUpdateDescriptorSets calls
    VkImageView bound_gtao_scene_view_    = VK_NULL_HANDLE;
    VkImageView bound_gtao_depth_view_    = VK_NULL_HANDLE;
    VkImageView bound_ssr_scene_view_     = VK_NULL_HANDLE;
    VkImageView bound_ae_scene_view_      = VK_NULL_HANDLE;
    VkImageView bound_ae_depth_view_      = VK_NULL_HANDLE;
    VkImageView bound_bloom0_scene_view_  = VK_NULL_HANDLE;
    VkImageView bound_compose_scene_view_ = VK_NULL_HANDLE;
    VkImageView bound_compose_ui_view_    = VK_NULL_HANDLE;
    VkImageView bound_compose_giao_view_  = VK_NULL_HANDLE;
    VkImageView bound_compose_pcss_view_  = VK_NULL_HANDLE;
    VkImageView bound_compose_fog_view_   = VK_NULL_HANDLE;
    VkImageView bound_compose_ssr_view_   = VK_NULL_HANDLE;
    VkImageView bound_compose_bloom_view_ = VK_NULL_HANDLE;
    VkImageView bound_compose_h_in_view_  = VK_NULL_HANDLE;
    VkImageView bound_compose_h_out_view_ = VK_NULL_HANDLE;

    VkCommandPool   cmd_pool_        = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_         = VK_NULL_HANDLE;
    VkFence         exec_fence_      = VK_NULL_HANDLE;
    VkSampler       linear_sampler_  = VK_NULL_HANDLE;
    VkSampler       nearest_sampler_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout me_set_layout_            = VK_NULL_HANDLE;
    VkDescriptorSetLayout interp_set_layout_        = VK_NULL_HANDLE;
    VkDescriptorSetLayout gtao_ssgi_set_layout_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout fog_pcss_set_layout_      = VK_NULL_HANDLE;
    VkDescriptorSetLayout ssr_set_layout_           = VK_NULL_HANDLE;
    VkDescriptorSetLayout auto_exposure_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout bloom_down_set_layout_    = VK_NULL_HANDLE;
    VkDescriptorSetLayout bloom_up_set_layout_      = VK_NULL_HANDLE;
    VkDescriptorSetLayout dlaa_compose_set_layout_  = VK_NULL_HANDLE;

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    VkDescriptorSet                        me_set_            = VK_NULL_HANDLE;
    VkDescriptorSet                        interp_set_        = VK_NULL_HANDLE;
    VkDescriptorSet                        gtao_ssgi_set_     = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2u>        fog_pcss_sets_{};
    VkDescriptorSet                        ssr_set_           = VK_NULL_HANDLE;
    VkDescriptorSet                        auto_exposure_set_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kBloomMipCount>      bloom_down_sets_{};
    std::array<VkDescriptorSet, kBloomMipCount - 1u> bloom_up_sets_{};
    VkDescriptorSet                        dlaa_compose_set_  = VK_NULL_HANDLE;

    VkPipelineLayout me_pipe_layout_            = VK_NULL_HANDLE;
    VkPipelineLayout interp_pipe_layout_        = VK_NULL_HANDLE;
    VkPipelineLayout gtao_ssgi_pipe_layout_     = VK_NULL_HANDLE;
    VkPipelineLayout fog_pcss_pipe_layout_      = VK_NULL_HANDLE;
    VkPipelineLayout ssr_pipe_layout_           = VK_NULL_HANDLE;
    VkPipelineLayout auto_exposure_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout bloom_down_pipe_layout_    = VK_NULL_HANDLE;
    VkPipelineLayout bloom_up_pipe_layout_      = VK_NULL_HANDLE;
    VkPipelineLayout dlaa_compose_pipe_layout_  = VK_NULL_HANDLE;

    VkPipeline me_pipe_            = VK_NULL_HANDLE;
    VkPipeline interp_pipe_        = VK_NULL_HANDLE;
    VkPipeline gtao_ssgi_pipe_     = VK_NULL_HANDLE;
    VkPipeline fog_pcss_pipe_      = VK_NULL_HANDLE;
    VkPipeline ssr_pipe_           = VK_NULL_HANDLE;
    VkPipeline auto_exposure_pipe_ = VK_NULL_HANDLE;
    VkPipeline bloom_down_pipe_    = VK_NULL_HANDLE;
    VkPipeline bloom_up_pipe_      = VK_NULL_HANDLE;
    VkPipeline dlaa_compose_pipe_  = VK_NULL_HANDLE;

    // Static 1x1 neutral fallbacks (zero cost when Post-FX or depth passes are inactive)
    GpuImage fallback_neutral_giao_{};
    GpuImage fallback_white_pcss_{};
    GpuImage fallback_neutral_fog_{};
    GpuImage fallback_black_ssr_{};
    GpuImage fallback_black_bloom_{};
    GpuImage fallback_depth_{};

    // Persistent GPU Auto-Exposure SSBO (adapted_luma, exposure_mult, initialized, frame_counter)
    VkBuffer       auto_exposure_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory auto_exposure_mem_ = VK_NULL_HANDLE;

    // Full-res core & QA targets
    GpuImage                  prev_scene_{};
    GpuImage                  curr_scene_{};
    GpuImage                  interp_scene_{};
    GpuImage                  mv_field_{};
    GpuImage                  ui_src_{};
    GpuImage                  resized_depth_{};
    std::array<GpuImage, 2u>  dlaa_hist_{};
    GpuImage                  scene_postfx_sdr_{};
    GpuImage                  ui_aligned_sdr_{};
    GpuImage                  final_sdr_{};
    GpuImage                  final_hdr_{};
    GpuImage                  qa_scene_postfx_hdr_{};
    GpuImage                  qa_ui_hdr_{};
    GpuImage                  qa_final_hdr_{};

    // Half-res Next-Gen Post-FX targets
    GpuImage                 gtao_ssgi_raw_{};
    GpuImage                 half_linear_depth_{};
    GpuImage                 half_normal_{};
    std::array<GpuImage, 2u> gtao_ssgi_hist_{};
    GpuImage                 pcss_shadow_{};
    GpuImage                 vol_fog_{};
    GpuImage                 ssr_refl_{};

    // 5-Mip HDR Bloom pyramid (down chain + separate up accumulation chain for zero R/W layout hazards)
    std::array<GpuImage, kBloomMipCount>      bloom_mips_{};
    std::array<GpuImage, kBloomMipCount - 1u> bloom_up_mips_{};

    mutable VkBuffer       readback_buf_    = VK_NULL_HANDLE;
    mutable VkDeviceMemory readback_mem_    = VK_NULL_HANDLE;
    mutable void*          readback_mapped_ = nullptr;
    mutable VkDeviceSize   readback_size_   = 0u;
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::host
