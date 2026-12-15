// include/gs_vk/vk_gs_renderer.hpp
#pragma once

#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_bindless_table.hpp"
#include "gs_vk/vram_page_tracker.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps2::gs_vk {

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
    uint32_t    fb_width              = 640u;
    uint32_t    fb_height             = 448u;
    float       upscale_factor        = 1.0f;
    float       widescreen_aspect     = 1.0f;
    bool        enable_validation     = false;
    bool        headless              = true;
    std::string shader_dir{};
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

// Renderer Híbrido Vulkan 1.3:
// - VK_KHR_dynamic_rendering, VK_KHR_timeline_semaphore, VK_KHR_buffer_device_address
// - VK_EXT_descriptor_indexing (Bindless), VK_EXT_fragment_shader_interlock (ROV)
// - VRAM de 4 MiB canônica em SSBO + Compute Swizzle/Unswizzle + Fast-Path / Interlock-Path
class VkGsRenderer {
public:
    struct RingBuffer {
        VkBuffer        buffer     = VK_NULL_HANDLE;
        VkDeviceMemory  memory     = VK_NULL_HANDLE;
        void*           mapped     = nullptr;
        VkDeviceAddress bda        = 0;
        VkDeviceSize    size       = 0;
        bool            is_rebar   = false;
    };

    struct SubBatch {
        bool                          interlock = false;
        std::vector<GsIndirectDrawCmd> cmds;
    };

private:
    VkGsRendererConfig       cfg_{};
    VkInstance               instance_       = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_msg_      = VK_NULL_HANDLE;
    VkPhysicalDevice         phys_dev_       = VK_NULL_HANDLE;
    VkDevice                 device_         = VK_NULL_HANDLE;
    uint32_t                 queue_family_   = 0;
    VkQueue                  queue_          = VK_NULL_HANDLE;
    VkCommandPool            cmd_pool_       = VK_NULL_HANDLE;
    VkCommandBuffer          cmd_buf_        = VK_NULL_HANDLE;
    VkSemaphore              timeline_sem_   = VK_NULL_HANDLE;
    uint64_t                 timeline_val_   = 0;

    bool                     interlock_supported_ = false;
    uint32_t                 validation_errors_   = 0;

    // VRAM canônica de 4 MiB + Staging upload
    RingBuffer               vram_ssbo_{};
    RingBuffer               upload_staging_{};

    // Resizable BAR Ring Buffers (Vertex, Index, State BDA, Indirect)
    RingBuffer               vb_ring_{};
    RingBuffer               ib_ring_{};
    RingBuffer               state_bda_ring_{};
    RingBuffer               indirect_ring_{};

    // Framebuffer alvo compartilhado (Color Attachment + r32ui Storage Image para Interlock!)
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

    // Bindless table (Set 0) e Rov targets descriptor set (Set 1)
    VkBindlessTable          bindless_{};
    VkDescriptorSetLayout    rov_set_layout_  = VK_NULL_HANDLE;
    VkDescriptorPool         rov_pool_        = VK_NULL_HANDLE;
    VkDescriptorSet          rov_set_         = VK_NULL_HANDLE;

    // Compute descriptors (Swizzle Upload / Unswizzle CLUT em cache)
    VkDescriptorSetLayout    compute_set_layout_   = VK_NULL_HANDLE;
    VkDescriptorSetLayout    unswizzle_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool         compute_pool_         = VK_NULL_HANDLE;
    VkDescriptorSet          upload_set_           = VK_NULL_HANDLE;
    VkDescriptorSet          unswizzle_set_        = VK_NULL_HANDLE;
    bool                     fast_depth_dirty_     = true;

    // Pipelines e layouts
    VkPipelineLayout         gfx_pipe_layout_        = VK_NULL_HANDLE;
    VkPipeline               fast_pipeline_          = VK_NULL_HANDLE;
    VkPipeline               interlock_pipeline_     = VK_NULL_HANDLE;
    VkPipelineLayout         swizzle_pipe_layout_    = VK_NULL_HANDLE;
    VkPipeline               swizzle_upload_pipe_    = VK_NULL_HANDLE;
    VkPipelineLayout         unswizzle_pipe_layout_  = VK_NULL_HANDLE;
    VkPipeline               unswizzle_clut_pipe_    = VK_NULL_HANDLE;

    // Estado CPU do batch atual
    ps2::gs::VramBlockTracker     vram_tracker_{};
    PrimitiveAssembler            assembler_{};
    std::vector<GsPrimitiveState> states_{};
    std::vector<SubBatch>         batches_{};
    HlePostProcessShader*         hle_postfx_ = nullptr;

    [[nodiscard]] uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept;
    [[nodiscard]] bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                     VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags fallback,
                                     bool query_bda, RingBuffer& out) noexcept;
    void destroy_buffer(RingBuffer& b) noexcept;
    [[nodiscard]] VkShaderModule load_shader_module(const std::string& path) const noexcept;
    [[nodiscard]] bool create_targets() noexcept;
    [[nodiscard]] bool create_pipelines() noexcept;

public:
    VkGsRenderer() = default;
    ~VkGsRenderer();

    VkGsRenderer(const VkGsRenderer&) = delete;
    VkGsRenderer& operator=(const VkGsRenderer&) = delete;

    [[nodiscard]] bool init(const VkGsRendererConfig& cfg);
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return device_ != VK_NULL_HANDLE; }
    [[nodiscard]] bool supports_fragment_interlock() const noexcept { return interlock_supported_; }
    [[nodiscard]] uint32_t validation_error_count() const noexcept { return validation_errors_; }
    void increment_validation_error() noexcept { ++validation_errors_; }

    void set_hle_postfx_handler(HlePostProcessShader* handler) noexcept { hle_postfx_ = handler; }
    [[nodiscard]] bool dispatch_hle_postfx(const ps2::gif::HlePostProcessDesc& desc) noexcept;

    // Inicializa u_ColorFB e u_DepthZB com valores exatos (para início de frame ou teste determinístico)
    [[nodiscard]] bool clear_targets(uint32_t clear_rgba_u32, uint32_t clear_depth_u32);

    // Envia dados HOST->LOCAL para a VRAM canônica de 4 MiB usando gs_swizzle_upload.comp
    [[nodiscard]] bool upload_vram_swizzled(
        uint32_t dbp, uint32_t dbw, uint32_t dpsm,
        uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
        const void* src_bytes, std::size_t byte_len);

    // Decodifica textura da VRAM canônica + CLUT CSM1/CSM2 usando gs_unswizzle_clut.comp
    [[nodiscard]] bool unswizzle_vram_to_rgba8(
        uint32_t tbp0, uint32_t tbw, uint32_t psm,
        uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
        uint32_t tex_aem_ta, uint32_t width, uint32_t height,
        std::vector<uint32_t>& out_rgba_u32);

    // Submete primitiva (expansão SPRITE / TRIANGLE) selecionando automaticamente Fast-Path vs Interlock
    void begin_batch() noexcept;
    void submit_sprite(const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1,
                       float xyoff_x, float xyoff_y, uint32_t tex_id = 0u, uint32_t sampler_id = 0u,
                       uint32_t recomp_tag = 0u);
    void submit_triangle(const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1,
                         const GsVertexHighRes& v2, float xyoff_x, float xyoff_y,
                         uint32_t tex_id = 0u, uint32_t sampler_id = 0u, uint32_t recomp_tag = 0u);

    // Grava CommandBuffer Vulkan 1.3 (Dynamic Rendering + BDA + Multi-Draw Indirect) e aguarda Timeline Semaphore
    [[nodiscard]] bool flush_and_wait();

    // Readback exato de u_ColorFB e u_DepthZB para validação contra ps2::gs_oracle
    [[nodiscard]] bool readback_targets(
        std::vector<uint32_t>& out_color_u32,
        std::vector<uint32_t>& out_depth_u32);
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::gs_vk
