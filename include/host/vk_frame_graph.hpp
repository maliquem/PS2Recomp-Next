// include/host/vk_frame_graph.hpp
#pragma once

#include "gs_vk/vk_bindless_table.hpp"
#include "host/qa_dump.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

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
    std::string      shader_dir{};
};

#if PS2_HAS_VULKAN_HEADERS

// Vulkan 1.3 Compute Frame Graph:
//   scene_render -> [smooth_motion (ME 8x8 + bidirectional warp on scene ONLY)]
//                -> hdr_tonemap (SDR / HDR10 ST.2084 PQ Rec.2020 / scRGB Extended Linear)
//                -> ui_compose (centered unstretched 4:3 UI_2D anchored at paper_white_nits)
class VkFrameGraph {
public:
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

    void reset_history() noexcept { has_prev_scene_ = false; }

    void set_runtime_options(HdrOutputMode    hdr_mode,
                             float            paper_white_nits,
                             float            peak_nits,
                             SmoothMotionMode smooth_motion,
                             WidescreenMode   widescreen,
                             float            widescreen_aspect) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] const VkFrameGraphConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::vector<std::string>  pass_order() const;

    // Executes one frame through the Vulkan 1.3 compute Frame Graph.
    // External input images are preserved in their original layouts upon return.
    // ui_plane_img may be VK_NULL_HANDLE when no UI overlay is active.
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

    [[nodiscard]] VkImage     final_sdr_image() const noexcept { return final_sdr_.image; }
    [[nodiscard]] VkImage     final_hdr_image() const noexcept { return final_hdr_.image; }
    [[nodiscard]] VkImageView final_sdr_view() const noexcept { return final_sdr_.view; }
    [[nodiscard]] VkImageView final_hdr_view() const noexcept { return final_hdr_.view; }
    [[nodiscard]] uint32_t    width() const noexcept { return cfg_.scene_w; }
    [[nodiscard]] uint32_t    height() const noexcept { return cfg_.scene_h; }
    [[nodiscard]] uint32_t    mv_width() const noexcept { return mv_w_; }
    [[nodiscard]] uint32_t    mv_height() const noexcept { return mv_h_; }

    // Synchronous GPU readbacks for QA verification & unit tests
    [[nodiscard]] bool readback_final_sdr_rgba8(std::vector<uint8_t>& out_rgba) const;
    [[nodiscard]] bool readback_final_hdr_rgba16f(std::vector<uint16_t>& out_rgba16f) const;
    [[nodiscard]] bool readback_final_hdr_rgba32f(std::vector<float>& out_rgba32f) const;
    [[nodiscard]] bool readback_mv_field_rgba16f(std::vector<float>& out_mv_xyzw,
                                                 uint32_t&           out_mv_w,
                                                 uint32_t&           out_mv_h) const;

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
        VkImage        image  = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView    view   = VK_NULL_HANDLE;
        VkFormat       format = VK_FORMAT_UNDEFINED;
        uint32_t       width  = 0u;
        uint32_t       height = 0u;
        mutable VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    [[nodiscard]] uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept;
    [[nodiscard]] VkShaderModule load_shader_module(const std::string& path) const noexcept;
    [[nodiscard]] bool create_gpu_image(uint32_t           w,
                                        uint32_t           h,
                                        VkFormat           fmt,
                                        VkImageUsageFlags  usage,
                                        GpuImage&          out) noexcept;
    void destroy_gpu_image(GpuImage& img) noexcept;

    [[nodiscard]] bool create_pipelines() noexcept;
    [[nodiscard]] bool create_size_dependent_resources(uint32_t w, uint32_t h) noexcept;
    void destroy_size_dependent_resources() noexcept;
    [[nodiscard]] bool ensure_ui_src_image(uint32_t w, uint32_t h) noexcept;
    [[nodiscard]] bool ensure_readback_buffer(VkDeviceSize min_bytes) const noexcept;
    void update_descriptor_sets() noexcept;

    [[nodiscard]] bool readback_gpu_image(const GpuImage&       img,
                                          uint32_t              bpp,
                                          std::vector<uint8_t>& out_bytes) const;

    VkDevice          device_       = VK_NULL_HANDLE;
    VkPhysicalDevice  phys_dev_     = VK_NULL_HANDLE;
    VkQueue           queue_        = VK_NULL_HANDLE;
    uint32_t          queue_family_ = 0u;
    std::mutex*       queue_mutex_  = nullptr;
    VkFrameGraphConfig cfg_{};
    bool              initialized_  = false;

    uint32_t mv_w_ = 0u;
    uint32_t mv_h_ = 0u;
    bool     has_prev_scene_        = false;
    bool     last_used_smooth_      = false;

    VkCommandPool   cmd_pool_       = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_        = VK_NULL_HANDLE;
    VkFence         exec_fence_     = VK_NULL_HANDLE;
    VkSampler       linear_sampler_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout me_set_layout_     = VK_NULL_HANDLE;
    VkDescriptorSetLayout interp_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout postfx_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool      desc_pool_         = VK_NULL_HANDLE;
    VkDescriptorSet       me_set_            = VK_NULL_HANDLE;
    VkDescriptorSet       interp_set_        = VK_NULL_HANDLE;
    VkDescriptorSet       postfx_set_        = VK_NULL_HANDLE;

    VkPipelineLayout me_pipe_layout_     = VK_NULL_HANDLE;
    VkPipelineLayout interp_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout postfx_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline       me_pipe_            = VK_NULL_HANDLE;
    VkPipeline       interp_pipe_        = VK_NULL_HANDLE;
    VkPipeline       postfx_pipe_        = VK_NULL_HANDLE;

    GpuImage prev_scene_{};
    GpuImage curr_scene_{};
    GpuImage interp_scene_{};
    GpuImage mv_field_{};
    GpuImage ui_src_{};
    GpuImage scene_postfx_sdr_{};
    GpuImage ui_aligned_sdr_{};
    GpuImage final_sdr_{};
    GpuImage final_hdr_{};
    GpuImage qa_scene_postfx_hdr_{};
    GpuImage qa_ui_hdr_{};
    GpuImage qa_final_hdr_{};

    mutable VkBuffer       readback_buf_    = VK_NULL_HANDLE;
    mutable VkDeviceMemory readback_mem_    = VK_NULL_HANDLE;
    mutable void*          readback_mapped_ = nullptr;
    mutable VkDeviceSize   readback_size_   = 0u;
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::host
