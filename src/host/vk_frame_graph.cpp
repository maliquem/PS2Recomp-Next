// src/host/vk_frame_graph.cpp
#include "host/vk_frame_graph.hpp"
#include "gs_vk/vk_gs_renderer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace ps2::host {

#if PS2_HAS_VULKAN_HEADERS

namespace {

constexpr float    kPi            = 3.14159265358979323846f;
constexpr uint32_t kMipFlagSrcSrgb = 0x80000000u;

// gs_postfx_gtao_ssgi.comp flags
constexpr uint32_t kGtaoFlagGtao         = 1u;
constexpr uint32_t kGtaoFlagSsgi         = 2u;
constexpr uint32_t kGtaoFlagReversedZ    = 4u;
constexpr uint32_t kGtaoFlagAuto2dBypass = 8u;

// gs_postfx_fog_pcss.comp flags
constexpr uint32_t kFogFlagDenoiseGiAo  = 1u;
constexpr uint32_t kFogFlagPcss         = 2u;
constexpr uint32_t kFogFlagFog          = 4u;
constexpr uint32_t kFogFlagReversedZ    = 8u;
constexpr uint32_t kFogFlagAuto2dBypass = 16u;
constexpr uint32_t kFogFlagHasHistory   = 32u;
constexpr uint32_t kFogFlagHasMv        = 64u;

// gs_postfx_dlaa_compose.comp output_flags & effect_flags
constexpr uint32_t kOutSdr       = 1u;
constexpr uint32_t kOutHdr       = 2u;
constexpr uint32_t kOutQa        = 4u;

constexpr uint32_t kFxGtao       = 1u;
constexpr uint32_t kFxGtaoMultiB = 2u;
constexpr uint32_t kFxSsgi       = 4u;
constexpr uint32_t kFxPcss       = 8u;
constexpr uint32_t kFxFog        = 16u;
constexpr uint32_t kFxBloom      = 32u;
constexpr uint32_t kFxDlaa         = 64u;
constexpr uint32_t kFxHasHistory   = 128u;
constexpr uint32_t kFxHasMv        = 256u;
constexpr uint32_t kFxHasDepth     = 512u;
constexpr uint32_t kFxSsr          = 1024u;
constexpr uint32_t kFxAutoExposure = 2048u;

// gs_postfx_ssr.comp flags
constexpr uint32_t kSsrFlagEnabled      = 1u;
constexpr uint32_t kSsrFlagAuto2dBypass = 2u;

// gs_postfx_auto_exposure.comp flags
constexpr uint32_t kAeFlagEnabled        = 1u;
constexpr uint32_t kAeFlagReversedZ      = 2u;
constexpr uint32_t kAeFlagAuto2dBypass   = 4u;
constexpr uint32_t kAeFlagHasDepth       = 8u;
constexpr uint32_t kAeFlagForceReset     = 16u;
constexpr uint32_t kAeFlagAdvanceHistory = 32u;

struct MePushConstants {
    uint32_t width          = 0u;
    uint32_t height         = 0u;
    int32_t  search_radius  = 16;
    float    sad_norm_scale = 0.35f;
    uint32_t anchor_curr    = 0u;
};
static_assert(sizeof(MePushConstants) == 20u);

struct InterpPushConstants {
    uint32_t width            = 0u;
    uint32_t height           = 0u;
    uint32_t mv_w             = 0u;
    uint32_t mv_h             = 0u;
    float    alpha_t          = 1.0f;
    float    scene_cut_thresh = 0.35f;
    uint32_t enabled          = 0u;
    uint32_t _pad             = 0u;
};
static_assert(sizeof(InterpPushConstants) == 32u);

struct GtaoSsgiPushConstants {
    uint32_t half_w                 = 0u;
    uint32_t half_h                 = 0u;
    uint32_t full_w                 = 0u;
    uint32_t full_h                 = 0u;
    uint32_t flags                  = 0u;
    uint32_t frame_index            = 0u;
    float    depth_near             = 0.15f;
    float    depth_far              = 250.0f;
    float    tan_half_fov_x         = 0.74f;
    float    tan_half_fov_y         = 0.55f;
    float    gtao_intensity         = 0.85f;
    float    gtao_radius            = 0.85f;
    float    ssgi_intensity         = 0.70f;
    float    ssgi_radius            = 2.20f;
    float    ssgi_bounce_saturation = 1.15f;
    float    ssgi_ambient_boost     = 0.08f;
};
static_assert(sizeof(GtaoSsgiPushConstants) == 64u);

struct FogPcssPushConstants {
    uint32_t half_w              = 0u;
    uint32_t half_h              = 0u;
    uint32_t mv_w                = 0u;
    uint32_t mv_h                = 0u;
    uint32_t flags               = 0u;
    float    depth_near          = 0.15f;
    float    depth_far           = 250.0f;
    float    tan_half_fov_x      = 0.74f;
    float    tan_half_fov_y      = 0.55f;
    float    pcss_intensity      = 0.65f;
    float    pcss_light_size     = 0.08f;
    float    pcss_max_radius     = 10.0f;
    float    light_dir_x         = 0.42f;
    float    light_dir_y         = 0.82f;
    float    light_dir_z         = 0.39f;
    float    fog_density         = 0.025f;
    float    fog_height_falloff  = 0.35f;
    float    fog_anisotropy_g    = 0.62f;
    float    fog_shaft_intensity = 0.45f;
    float    fog_color_r         = 0.58f;
    float    fog_color_g         = 0.66f;
    float    fog_color_b         = 0.78f;
    float    temporal_weight     = 0.85f;
};
static_assert(sizeof(FogPcssPushConstants) == 92u);

struct BloomDownPushConstants {
    uint32_t src_w     = 0u;
    uint32_t src_h     = 0u;
    uint32_t dst_w     = 0u;
    uint32_t dst_h     = 0u;
    uint32_t mip_level = 0u;
    float    threshold = 0.85f;
    float    soft_knee = 0.45f;
    float    clamp_max = 16.0f;
};
static_assert(sizeof(BloomDownPushConstants) == 32u);

struct BloomUpPushConstants {
    uint32_t src_w         = 0u;
    uint32_t src_h         = 0u;
    uint32_t dst_w         = 0u;
    uint32_t dst_h         = 0u;
    float    filter_radius = 1.0f;
    float    blend_weight  = 1.0f;
    uint32_t add_high_mip  = 1u;
    uint32_t _pad          = 0u;
};
static_assert(sizeof(BloomUpPushConstants) == 32u);

struct SsrPushConstants {
    uint32_t half_w            = 0u;
    uint32_t half_h            = 0u;
    uint32_t full_w            = 0u;
    uint32_t full_h            = 0u;
    uint32_t flags             = 0u;
    float    depth_near        = 0.15f;
    float    depth_far         = 250.0f;
    float    tan_half_fov_x    = 0.74f;
    float    tan_half_fov_y    = 0.55f;
    float    ssr_intensity     = 0.45f;
    float    ssr_max_roughness = 0.55f;
    float    _pad0             = 0.0f;
};
static_assert(sizeof(SsrPushConstants) == 48u);

struct AutoExposurePushConstants {
    uint32_t scene_w      = 0u;
    uint32_t scene_h      = 0u;
    uint32_t flags        = 0u;
    float    key_value    = 0.18f;
    float    adapt_speed  = 2.5f;
    float    dt_sec       = 1.0f / 60.0f;
    float    min_exposure = 0.35f;
    float    max_exposure = 2.75f;
};
static_assert(sizeof(AutoExposurePushConstants) == 32u);

struct AutoExposureGpuState {
    float    adapted_luma  = 0.18f;
    float    exposure_mult = 1.0f;
    uint32_t initialized   = 0u;
    uint32_t frame_counter = 0u;
};
static_assert(sizeof(AutoExposureGpuState) == 16u);

void cmd_buffer_barrier2(VkCommandBuffer       cmd,
                         VkBuffer              buffer,
                         VkDeviceSize          size,
                         VkPipelineStageFlags2 src_stage,
                         VkAccessFlags2        src_access,
                         VkPipelineStageFlags2 dst_stage,
                         VkAccessFlags2        dst_access) noexcept {
    VkBufferMemoryBarrier2 barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    barrier.srcStageMask        = src_stage;
    barrier.srcAccessMask       = src_access;
    barrier.dstStageMask        = dst_stage;
    barrier.dstAccessMask       = dst_access;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer              = buffer;
    barrier.offset              = 0u;
    barrier.size                = size;

    VkDependencyInfo dep{};
    dep.sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.bufferMemoryBarrierCount = 1u;
    dep.pBufferMemoryBarriers    = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void cmd_image_barrier2(VkCommandBuffer       cmd,
                        VkImage               image,
                        VkPipelineStageFlags2 src_stage,
                        VkAccessFlags2        src_access,
                        VkPipelineStageFlags2 dst_stage,
                        VkAccessFlags2        dst_access,
                        VkImageLayout         old_layout,
                        VkImageLayout         new_layout,
                        VkImageAspectFlags    aspect = VK_IMAGE_ASPECT_COLOR_BIT) noexcept {
    if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        src_stage  = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        src_access = 0u;
    }

    VkImageMemoryBarrier2 barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask        = src_stage;
    barrier.srcAccessMask       = src_access;
    barrier.dstStageMask        = dst_stage;
    barrier.dstAccessMask       = dst_access;
    barrier.oldLayout           = old_layout;
    barrier.newLayout           = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = image;
    barrier.subresourceRange    = {aspect, 0u, 1u, 0u, 1u};

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1u;
    dep.pImageMemoryBarriers    = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

[[nodiscard]] std::string default_shader_dir() {
#ifdef PS2_SHADER_BIN_DIR
    return std::string(PS2_SHADER_BIN_DIR);
#else
    return std::string("shaders");
#endif
}

} // namespace

// ============================================================================
// Static Math & Packing Helpers
// ============================================================================
float VkFrameGraph::half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127);
            f_bits = sign | (f_exp << 23u) | (m << 13u);
        }
    } else if (exp == 0x1Fu) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        const uint32_t f_exp = exp + (127u - 15u);
        f_bits = sign | (f_exp << 23u) | (mant << 13u);
    }
    return std::bit_cast<float>(f_bits);
}

uint16_t VkFrameGraph::float_to_half(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        const uint16_t nan_mant = static_cast<uint16_t>(std::max<uint32_t>(mant >> 13u, 1u));
        return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
    }

    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (half_exp <= 0) {
        if (half_exp < -10) {
            return sign;
        }
        const uint32_t m     = (mant | 0x00800000u);
        const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
        const uint32_t round = (1u << (shift - 1u)) - 1u + ((m >> shift) & 1u);
        return static_cast<uint16_t>(sign | ((m + round) >> shift));
    }

    const uint32_t round = 0x00000FFFu + ((mant >> 13u) & 1u);
    uint32_t       h_man = mant + round;
    int32_t        h_exp = half_exp;
    if (h_man & 0x00800000u) {
        h_man = 0u;
        ++h_exp;
        if (h_exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10u) | (h_man >> 13u));
}

uint32_t VkFrameGraph::pack_a2b10g10r10_unorm(float r, float g, float b, float a) noexcept {
    auto clamp01 = [](float x) noexcept -> float {
        if (!std::isfinite(x) || x <= 0.0f) return 0.0f;
        if (x >= 1.0f) return 1.0f;
        return x;
    };
    const uint32_t r10 = static_cast<uint32_t>(std::lround(clamp01(r) * 1023.0f)) & 0x3FFu;
    const uint32_t g10 = static_cast<uint32_t>(std::lround(clamp01(g) * 1023.0f)) & 0x3FFu;
    const uint32_t b10 = static_cast<uint32_t>(std::lround(clamp01(b) * 1023.0f)) & 0x3FFu;
    const uint32_t a2  = static_cast<uint32_t>(std::lround(clamp01(a) * 3.0f)) & 0x3u;
    return r10 | (g10 << 10u) | (b10 << 20u) | (a2 << 30u);
}

float VkFrameGraph::compute_ui_x_scale(WidescreenMode mode, float widescreen_aspect) noexcept {
    constexpr float kBaseAspect = 4.0f / 3.0f;
    switch (mode) {
        case WidescreenMode::Aspect4_3:  return 1.0f;
        case WidescreenMode::Aspect16_9: return kBaseAspect / (16.0f / 9.0f); // 0.75
        case WidescreenMode::Aspect21_9: return kBaseAspect / (21.0f / 9.0f); // 4/7
        case WidescreenMode::Custom: {
            const float asp = std::isfinite(widescreen_aspect) ? std::max(widescreen_aspect, kBaseAspect) : kBaseAspect;
            return std::clamp(kBaseAspect / asp, 0.1f, 1.0f);
        }
    }
    return 1.0f;
}

// ============================================================================
// Lifecycle & Internal Helpers
// ============================================================================
VkFrameGraph::~VkFrameGraph() {
    shutdown();
}

uint32_t VkFrameGraph::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mp);
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

VkShaderModule VkFrameGraph::load_shader_module(const std::string& path) const noexcept {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return VK_NULL_HANDLE;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        return VK_NULL_HANDLE;
    }
    std::vector<uint32_t> code(static_cast<std::size_t>(sz) / 4u);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(code.data()), sz)) {
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = static_cast<std::size_t>(sz);
    smci.pCode    = code.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

bool VkFrameGraph::create_gpu_image(uint32_t           w,
                                    uint32_t           h,
                                    VkFormat           fmt,
                                    VkImageUsageFlags  usage,
                                    GpuImage&          out,
                                    VkImageAspectFlags aspect) noexcept {
    destroy_gpu_image(out);

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = fmt;
    ici.extent        = {std::max(w, 1u), std::max(h, 1u), 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = usage;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device_, &ici, nullptr, &out.image) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.image, &req);
    const uint32_t mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_idx == UINT32_MAX) {
        destroy_gpu_image(out);
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        destroy_gpu_image(out);
        return false;
    }
    if (vkBindImageMemory(device_, out.image, out.memory, 0u) != VK_SUCCESS) {
        destroy_gpu_image(out);
        return false;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image            = out.image;
    ivci.viewType         = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format           = fmt;
    ivci.subresourceRange = {aspect, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(device_, &ivci, nullptr, &out.view) != VK_SUCCESS) {
        destroy_gpu_image(out);
        return false;
    }

    out.format = fmt;
    out.aspect = aspect;
    out.width  = ici.extent.width;
    out.height = ici.extent.height;
    out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

void VkFrameGraph::destroy_gpu_image(GpuImage& img) noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (img.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, img.view, nullptr);
        }
        if (img.image != VK_NULL_HANDLE) {
            vkDestroyImage(device_, img.image, nullptr);
        }
        if (img.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device_, img.memory, nullptr);
        }
    }
    img = GpuImage{};
}

bool VkFrameGraph::create_fallback_images() noexcept {
    destroy_fallback_images();

    const VkImageUsageFlags fb_usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!create_gpu_image(1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT, fb_usage, fallback_neutral_giao_) ||
        !create_gpu_image(1u, 1u, VK_FORMAT_R16_SFLOAT,          fb_usage, fallback_white_pcss_)   ||
        !create_gpu_image(1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT, fb_usage, fallback_neutral_fog_)  ||
        !create_gpu_image(1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT, fb_usage, fallback_black_ssr_)    ||
        !create_gpu_image(1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT, fb_usage, fallback_black_bloom_)  ||
        !create_gpu_image(1u, 1u, VK_FORMAT_D32_SFLOAT,          fb_usage, fallback_depth_, VK_IMAGE_ASPECT_DEPTH_BIT)) {
        destroy_fallback_images();
        return false;
    }

    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS) {
        destroy_fallback_images();
        return false;
    }
    if (vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) {
        destroy_fallback_images();
        return false;
    }

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) {
        destroy_fallback_images();
        return false;
    }

    auto clear_color_fb = [&](GpuImage& dst, float r, float g, float b, float a) {
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                           VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_ASPECT_COLOR_BIT);
        VkClearColorValue cv{};
        cv.float32[0] = r;
        cv.float32[1] = g;
        cv.float32[2] = b;
        cv.float32[3] = a;
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(cmd_buf_, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1u, &rng);
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_IMAGE_ASPECT_COLOR_BIT);
        dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    };

    clear_color_fb(fallback_neutral_giao_, 0.0f, 0.0f, 0.0f, 1.0f);
    clear_color_fb(fallback_white_pcss_,   1.0f, 0.0f, 0.0f, 0.0f);
    clear_color_fb(fallback_neutral_fog_,  0.0f, 0.0f, 0.0f, 1.0f);
    clear_color_fb(fallback_black_ssr_,    0.0f, 0.0f, 0.0f, 0.0f);
    clear_color_fb(fallback_black_bloom_,  0.0f, 0.0f, 0.0f, 0.0f);

    cmd_image_barrier2(cmd_buf_, fallback_depth_.image,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_ASPECT_DEPTH_BIT);
    VkClearDepthStencilValue cdv{1.0f, 0u};
    VkImageSubresourceRange  drng{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    vkCmdClearDepthStencilImage(cmd_buf_, fallback_depth_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &cdv, 1u, &drng);
    cmd_image_barrier2(cmd_buf_, fallback_depth_.image,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_ASPECT_DEPTH_BIT);
    fallback_depth_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) {
        destroy_fallback_images();
        return false;
    }

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd_buf_;
    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1u;
    si.pCommandBufferInfos    = &cbsi;

    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, exec_fence_) != VK_SUCCESS) {
            destroy_fallback_images();
            return false;
        }
    }
    if (vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        destroy_fallback_images();
        return false;
    }
    return true;
}

void VkFrameGraph::destroy_fallback_images() noexcept {
    destroy_gpu_image(fallback_neutral_giao_);
    destroy_gpu_image(fallback_white_pcss_);
    destroy_gpu_image(fallback_neutral_fog_);
    destroy_gpu_image(fallback_black_ssr_);
    destroy_gpu_image(fallback_black_bloom_);
    destroy_gpu_image(fallback_depth_);
}

bool VkFrameGraph::create_auto_exposure_buffer() noexcept {
    destroy_auto_exposure_buffer();

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = kAutoExposureBufBytes;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &auto_exposure_buf_) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, auto_exposure_buf_, &req);
    uint32_t mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_idx == UINT32_MAX) {
        mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (mem_idx == UINT32_MAX) {
        destroy_auto_exposure_buffer();
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(device_, &mai, nullptr, &auto_exposure_mem_) != VK_SUCCESS ||
        vkBindBufferMemory(device_, auto_exposure_buf_, auto_exposure_mem_, 0u) != VK_SUCCESS) {
        destroy_auto_exposure_buffer();
        return false;
    }

    // Seed neutral state {adapted_luma=0.18, exposure_mult=1.0, initialized=0, frame_counter=0}
    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS ||
        vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) {
        destroy_auto_exposure_buffer();
        return false;
    }
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) {
        destroy_auto_exposure_buffer();
        return false;
    }
    const AutoExposureGpuState init_state{};
    vkCmdUpdateBuffer(cmd_buf_, auto_exposure_buf_, 0u, kAutoExposureBufBytes, &init_state);
    cmd_buffer_barrier2(cmd_buf_, auto_exposure_buf_, kAutoExposureBufBytes,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) {
        destroy_auto_exposure_buffer();
        return false;
    }

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd_buf_;
    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1u;
    si.pCommandBufferInfos    = &cbsi;
    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, exec_fence_) != VK_SUCCESS) {
            destroy_auto_exposure_buffer();
            return false;
        }
    }
    if (vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        destroy_auto_exposure_buffer();
        return false;
    }
    ae_buf_neutral_ = true;
    has_ae_hist_    = false;
    return true;
}

void VkFrameGraph::destroy_auto_exposure_buffer() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (auto_exposure_buf_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, auto_exposure_buf_, nullptr);
            auto_exposure_buf_ = VK_NULL_HANDLE;
        }
        if (auto_exposure_mem_ != VK_NULL_HANDLE) {
            vkFreeMemory(device_, auto_exposure_mem_, nullptr);
            auto_exposure_mem_ = VK_NULL_HANDLE;
        }
    }
    ae_buf_neutral_ = true;
    has_ae_hist_    = false;
}

bool VkFrameGraph::ensure_readback_buffer(VkDeviceSize min_bytes) const noexcept {
    if (readback_buf_ != VK_NULL_HANDLE && readback_size_ >= min_bytes) {
        return true;
    }
    if (readback_buf_ != VK_NULL_HANDLE) {
        if (readback_mapped_ != nullptr) {
            vkUnmapMemory(device_, readback_mem_);
            readback_mapped_ = nullptr;
        }
        vkDestroyBuffer(device_, readback_buf_, nullptr);
        vkFreeMemory(device_, readback_mem_, nullptr);
        readback_buf_  = VK_NULL_HANDLE;
        readback_mem_  = VK_NULL_HANDLE;
        readback_size_ = 0u;
    }

    const VkDeviceSize alloc_sz = std::max<VkDeviceSize>(min_bytes, 4096u);
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = alloc_sz;
    bci.usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &readback_buf_) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, readback_buf_, &req);
    const uint32_t mem_idx = find_memory_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_idx == UINT32_MAX) {
        vkDestroyBuffer(device_, readback_buf_, nullptr);
        readback_buf_ = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(device_, &mai, nullptr, &readback_mem_) != VK_SUCCESS) {
        vkDestroyBuffer(device_, readback_buf_, nullptr);
        readback_buf_ = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(device_, readback_buf_, readback_mem_, 0u) != VK_SUCCESS) {
        vkDestroyBuffer(device_, readback_buf_, nullptr);
        vkFreeMemory(device_, readback_mem_, nullptr);
        readback_buf_ = VK_NULL_HANDLE;
        readback_mem_ = VK_NULL_HANDLE;
        return false;
    }
    if (vkMapMemory(device_, readback_mem_, 0u, alloc_sz, 0u, &readback_mapped_) != VK_SUCCESS) {
        vkDestroyBuffer(device_, readback_buf_, nullptr);
        vkFreeMemory(device_, readback_mem_, nullptr);
        readback_buf_ = VK_NULL_HANDLE;
        readback_mem_ = VK_NULL_HANDLE;
        return false;
    }
    readback_size_ = alloc_sz;
    return true;
}

bool VkFrameGraph::create_pipelines() noexcept {
    auto make_set_layout = [&](const VkDescriptorSetLayoutBinding* bindings,
                               uint32_t                            count,
                               VkDescriptorSetLayout&              out_layout) -> bool {
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = count;
        dslci.pBindings    = bindings;
        return vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &out_layout) == VK_SUCCESS;
    };

    // 1. Descriptor Set Layouts (7 compute pipelines)
    // 1a. ME: 0=PrevScene(sampler), 1=CurrScene(sampler), 2=MvField(storage)
    const std::array<VkDescriptorSetLayoutBinding, 3> me_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(me_bindings.data(), static_cast<uint32_t>(me_bindings.size()), me_set_layout_)) {
        return false;
    }

    // 1b. Interp: 0=PrevScene, 1=CurrScene, 2=MvField (samplers), 3=InterpSceneOut (storage)
    const std::array<VkDescriptorSetLayoutBinding, 4> interp_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(interp_bindings.data(), static_cast<uint32_t>(interp_bindings.size()), interp_set_layout_)) {
        return false;
    }

    // 1c. GTAO+SSGI: 0=SceneColor, 1=DepthRaw (samplers), 2=HalfLinearDepth, 3=HalfNormal, 4=GiAoRaw (storage)
    const std::array<VkDescriptorSetLayoutBinding, 5> gtao_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(gtao_bindings.data(), static_cast<uint32_t>(gtao_bindings.size()), gtao_ssgi_set_layout_)) {
        return false;
    }

    // 1d. Denoise+Fog+PCSS: 0..4 samplers, 5..7 storage
    const std::array<VkDescriptorSetLayoutBinding, 8> fog_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(fog_bindings.data(), static_cast<uint32_t>(fog_bindings.size()), fog_pcss_set_layout_)) {
        return false;
    }

    // 1e. Half-Res Rough SSR: 0=SceneColor, 1=HalfLinearDepth, 2=HalfNormal (samplers), 3=SsrOut (storage)
    const std::array<VkDescriptorSetLayoutBinding, 4> ssr_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(ssr_bindings.data(), static_cast<uint32_t>(ssr_bindings.size()), ssr_set_layout_)) {
        return false;
    }

    // 1f. GPU Temporal Auto-Exposure: 0=SceneColor, 1=DepthRaw (samplers), 2=AutoExposureState (SSBO)
    const std::array<VkDescriptorSetLayoutBinding, 3> ae_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(ae_bindings.data(), static_cast<uint32_t>(ae_bindings.size()), auto_exposure_set_layout_)) {
        return false;
    }

    // 1g. Bloom Down: 0=SrcTex (sampler), 1=DstOut (storage)
    const std::array<VkDescriptorSetLayoutBinding, 2> bdown_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(bdown_bindings.data(), static_cast<uint32_t>(bdown_bindings.size()), bloom_down_set_layout_)) {
        return false;
    }

    // 1h. Bloom Up: 0=SrcLowMip, 1=SrcHighMip (samplers), 2=DstOut (storage)
    const std::array<VkDescriptorSetLayoutBinding, 3> bup_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    if (!make_set_layout(bup_bindings.data(), static_cast<uint32_t>(bup_bindings.size()), bloom_up_set_layout_)) {
        return false;
    }

    // 1i. DLAA + TAA + RCAS + SSR + AutoExposure + HDR + UI Compose: 0..7 samplers, 8..15 storage, 16=SSR, 17=AutoExp SSBO
    std::array<VkDescriptorSetLayoutBinding, 18> compose_bindings{};
    for (uint32_t b = 0u; b < 8u; ++b) {
        compose_bindings[b] = {b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    for (uint32_t b = 8u; b < 16u; ++b) {
        compose_bindings[b] = {b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    compose_bindings[16] = {16u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    compose_bindings[17] = {17u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    if (!make_set_layout(compose_bindings.data(), static_cast<uint32_t>(compose_bindings.size()), dlaa_compose_set_layout_)) {
        return false;
    }

    // 2. Descriptor Pool + Sets (17 total sets: 44 samplers, 29 storage images, 2 storage buffers)
    const std::array<VkDescriptorPoolSize, 3> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          40u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,          4u},
    }};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 20u;
    dpci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dpci.pPoolSizes    = pool_sizes.data();
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        return false;
    }

    auto alloc_set = [&](VkDescriptorSetLayout layout, VkDescriptorSet& out_set) -> bool {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = desc_pool_;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts        = &layout;
        return vkAllocateDescriptorSets(device_, &dsai, &out_set) == VK_SUCCESS;
    };
    if (!alloc_set(me_set_layout_, me_set_) ||
        !alloc_set(interp_set_layout_, interp_set_) ||
        !alloc_set(gtao_ssgi_set_layout_, gtao_ssgi_set_) ||
        !alloc_set(fog_pcss_set_layout_, fog_pcss_sets_[0]) ||
        !alloc_set(fog_pcss_set_layout_, fog_pcss_sets_[1]) ||
        !alloc_set(ssr_set_layout_, ssr_set_) ||
        !alloc_set(auto_exposure_set_layout_, auto_exposure_set_) ||
        !alloc_set(dlaa_compose_set_layout_, dlaa_compose_set_)) {
        return false;
    }
    for (uint32_t i = 0u; i < kBloomMipCount; ++i) {
        if (!alloc_set(bloom_down_set_layout_, bloom_down_sets_[i])) {
            return false;
        }
    }
    for (uint32_t i = 0u; i + 1u < kBloomMipCount; ++i) {
        if (!alloc_set(bloom_up_set_layout_, bloom_up_sets_[i])) {
            return false;
        }
    }

    // 3. Pipeline Layouts
    auto make_pipe_layout = [&](VkDescriptorSetLayout set_layout, uint32_t pc_size, VkPipelineLayout& out_pl) -> bool {
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset     = 0u;
        pcr.size       = pc_size;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1u;
        plci.pSetLayouts            = &set_layout;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges    = &pcr;
        return vkCreatePipelineLayout(device_, &plci, nullptr, &out_pl) == VK_SUCCESS;
    };
    if (!make_pipe_layout(me_set_layout_,            sizeof(MePushConstants),           me_pipe_layout_)            ||
        !make_pipe_layout(interp_set_layout_,        sizeof(InterpPushConstants),       interp_pipe_layout_)        ||
        !make_pipe_layout(gtao_ssgi_set_layout_,     sizeof(GtaoSsgiPushConstants),     gtao_ssgi_pipe_layout_)     ||
        !make_pipe_layout(fog_pcss_set_layout_,      sizeof(FogPcssPushConstants),      fog_pcss_pipe_layout_)      ||
        !make_pipe_layout(ssr_set_layout_,           sizeof(SsrPushConstants),          ssr_pipe_layout_)           ||
        !make_pipe_layout(auto_exposure_set_layout_, sizeof(AutoExposurePushConstants), auto_exposure_pipe_layout_) ||
        !make_pipe_layout(bloom_down_set_layout_,    sizeof(BloomDownPushConstants),    bloom_down_pipe_layout_)    ||
        !make_pipe_layout(bloom_up_set_layout_,      sizeof(BloomUpPushConstants),      bloom_up_pipe_layout_)      ||
        !make_pipe_layout(dlaa_compose_set_layout_,  sizeof(DlaaComposePushConstants),  dlaa_compose_pipe_layout_)) {
        return false;
    }

    // 4. Load SPIR-V Shaders & Create Compute Pipelines
    const std::filesystem::path sdir = cfg_.shader_dir.empty() ? default_shader_dir() : cfg_.shader_dir;
    const VkShaderModule me_mod      = load_shader_module((sdir / "gs_smooth_motion_me.comp.spv").string());
    const VkShaderModule interp_mod  = load_shader_module((sdir / "gs_smooth_motion_interp.comp.spv").string());
    const VkShaderModule gtao_mod    = load_shader_module((sdir / "gs_postfx_gtao_ssgi.comp.spv").string());
    const VkShaderModule fog_mod     = load_shader_module((sdir / "gs_postfx_fog_pcss.comp.spv").string());
    const VkShaderModule ssr_mod     = load_shader_module((sdir / "gs_postfx_ssr.comp.spv").string());
    const VkShaderModule ae_mod      = load_shader_module((sdir / "gs_postfx_auto_exposure.comp.spv").string());
    const VkShaderModule bdown_mod   = load_shader_module((sdir / "gs_postfx_bloom_down.comp.spv").string());
    const VkShaderModule bup_mod     = load_shader_module((sdir / "gs_postfx_bloom_up.comp.spv").string());
    const VkShaderModule compose_mod = load_shader_module((sdir / "gs_postfx_dlaa_compose.comp.spv").string());

    auto cleanup_mods = [&]() {
        if (me_mod != VK_NULL_HANDLE)      vkDestroyShaderModule(device_, me_mod, nullptr);
        if (interp_mod != VK_NULL_HANDLE)  vkDestroyShaderModule(device_, interp_mod, nullptr);
        if (gtao_mod != VK_NULL_HANDLE)    vkDestroyShaderModule(device_, gtao_mod, nullptr);
        if (fog_mod != VK_NULL_HANDLE)     vkDestroyShaderModule(device_, fog_mod, nullptr);
        if (ssr_mod != VK_NULL_HANDLE)     vkDestroyShaderModule(device_, ssr_mod, nullptr);
        if (ae_mod != VK_NULL_HANDLE)      vkDestroyShaderModule(device_, ae_mod, nullptr);
        if (bdown_mod != VK_NULL_HANDLE)   vkDestroyShaderModule(device_, bdown_mod, nullptr);
        if (bup_mod != VK_NULL_HANDLE)     vkDestroyShaderModule(device_, bup_mod, nullptr);
        if (compose_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, compose_mod, nullptr);
    };

    if (me_mod == VK_NULL_HANDLE || interp_mod == VK_NULL_HANDLE || gtao_mod == VK_NULL_HANDLE ||
        fog_mod == VK_NULL_HANDLE || ssr_mod == VK_NULL_HANDLE || ae_mod == VK_NULL_HANDLE ||
        bdown_mod == VK_NULL_HANDLE || bup_mod == VK_NULL_HANDLE || compose_mod == VK_NULL_HANDLE) {
        cleanup_mods();
        return false;
    }

    auto make_compute_pipe = [&](VkShaderModule mod, VkPipelineLayout layout, VkPipeline& out_pipe) -> bool {
        VkComputePipelineCreateInfo cpci{};
        cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName  = "main";
        cpci.layout       = layout;
        return vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1u, &cpci, nullptr, &out_pipe) == VK_SUCCESS;
    };

    const bool ok = make_compute_pipe(me_mod,      me_pipe_layout_,            me_pipe_)            &&
                    make_compute_pipe(interp_mod,  interp_pipe_layout_,        interp_pipe_)        &&
                    make_compute_pipe(gtao_mod,    gtao_ssgi_pipe_layout_,     gtao_ssgi_pipe_)     &&
                    make_compute_pipe(fog_mod,     fog_pcss_pipe_layout_,      fog_pcss_pipe_)      &&
                    make_compute_pipe(ssr_mod,     ssr_pipe_layout_,           ssr_pipe_)           &&
                    make_compute_pipe(ae_mod,      auto_exposure_pipe_layout_, auto_exposure_pipe_) &&
                    make_compute_pipe(bdown_mod,   bloom_down_pipe_layout_,    bloom_down_pipe_)    &&
                    make_compute_pipe(bup_mod,     bloom_up_pipe_layout_,      bloom_up_pipe_)      &&
                    make_compute_pipe(compose_mod, dlaa_compose_pipe_layout_,  dlaa_compose_pipe_);
    cleanup_mods();
    return ok;
}

bool VkFrameGraph::create_size_dependent_resources(uint32_t w, uint32_t h) noexcept {
    destroy_size_dependent_resources();

    cfg_.scene_w = std::clamp(w, 8u, 8192u);
    cfg_.scene_h = std::clamp(h, 8u, 8192u);
    mv_w_        = (cfg_.scene_w + 7u) / 8u;
    mv_h_        = (cfg_.scene_h + 7u) / 8u;
    half_w_      = std::max((cfg_.scene_w + 1u) / 2u, 1u);
    half_h_      = std::max((cfg_.scene_h + 1u) / 2u, 1u);

    const VkImageUsageFlags scene_usage =
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags storage_sampled_src =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags storage_sampled_src_dst =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags storage_sampled_dst =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags storage_sampled =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags storage_src =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    // Core & QA full-res targets
    if (!create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM,      scene_usage,             prev_scene_)          ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM,      scene_usage,             curr_scene_)          ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM,      storage_sampled_src,     interp_scene_)        ||
        !create_gpu_image(mv_w_,        mv_h_,        VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_src_dst, mv_field_)            ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_dst,     dlaa_hist_[0])        ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_dst,     dlaa_hist_[1])        ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM,      storage_src,             scene_postfx_sdr_)    ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM,      storage_src,             ui_aligned_sdr_)      ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM,      storage_sampled_src,     final_sdr_)           ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_src,     final_hdr_)           ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_src,             qa_scene_postfx_hdr_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_src,             qa_ui_hdr_)           ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_src,             qa_final_hdr_)) {
        destroy_size_dependent_resources();
        return false;
    }

    // Half-res Next-Gen Post-FX targets
    if (!create_gpu_image(half_w_, half_h_, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled,     gtao_ssgi_raw_)     ||
        !create_gpu_image(half_w_, half_h_, VK_FORMAT_R32_SFLOAT,          storage_sampled,     half_linear_depth_) ||
        !create_gpu_image(half_w_, half_h_, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled,     half_normal_)       ||
        !create_gpu_image(half_w_, half_h_, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_dst, gtao_ssgi_hist_[0]) ||
        !create_gpu_image(half_w_, half_h_, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_dst, gtao_ssgi_hist_[1]) ||
        !create_gpu_image(half_w_, half_h_, VK_FORMAT_R16_SFLOAT,          storage_sampled,     pcss_shadow_)       ||
        !create_gpu_image(half_w_, half_h_, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled,     vol_fog_)           ||
        !create_gpu_image(half_w_, half_h_, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled,     ssr_refl_)) {
        destroy_size_dependent_resources();
        return false;
    }

    // 5-Mip HDR Bloom pyramid (down chain + separate up accumulation chain)
    uint32_t mw = half_w_;
    uint32_t mh = half_h_;
    for (uint32_t i = 0u; i < kBloomMipCount; ++i) {
        if (!create_gpu_image(mw, mh, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled, bloom_mips_[i])) {
            destroy_size_dependent_resources();
            return false;
        }
        if (i + 1u < kBloomMipCount) {
            if (!create_gpu_image(mw, mh, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled, bloom_up_mips_[i])) {
                destroy_size_dependent_resources();
                return false;
            }
        }
        mw = std::max((mw + 1u) / 2u, 1u);
        mh = std::max((mh + 1u) / 2u, 1u);
    }

    if (ui_src_.image == VK_NULL_HANDLE) {
        if (!create_gpu_image(1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, ui_src_)) {
            destroy_size_dependent_resources();
            return false;
        }
    }

    giao_hist_idx_              = 0u;
    dlaa_hist_idx_              = 0u;
    has_prev_scene_             = false;
    has_curr_scene_             = false;
    pending_prev_scene_promote_ = false;
    last_mv_valid_              = false;
    has_giao_hist_              = false;
    has_dlaa_hist_              = false;
    has_ae_hist_                = false;
    has_executed_frame_         = false;
    last_sdr_valid_             = false;
    last_hdr_valid_             = false;
    last_qa_outputs_valid_      = false;
    last_ssr_active_            = false;
    last_ae_active_             = false;
    update_static_descriptor_sets();
    return true;
}

void VkFrameGraph::destroy_size_dependent_resources() noexcept {
    destroy_gpu_image(prev_scene_);
    destroy_gpu_image(curr_scene_);
    destroy_gpu_image(interp_scene_);
    destroy_gpu_image(mv_field_);
    destroy_gpu_image(resized_depth_);
    for (auto& h : dlaa_hist_) destroy_gpu_image(h);
    destroy_gpu_image(scene_postfx_sdr_);
    destroy_gpu_image(ui_aligned_sdr_);
    destroy_gpu_image(final_sdr_);
    destroy_gpu_image(final_hdr_);
    destroy_gpu_image(qa_scene_postfx_hdr_);
    destroy_gpu_image(qa_ui_hdr_);
    destroy_gpu_image(qa_final_hdr_);

    destroy_gpu_image(gtao_ssgi_raw_);
    destroy_gpu_image(half_linear_depth_);
    destroy_gpu_image(half_normal_);
    for (auto& h : gtao_ssgi_hist_) destroy_gpu_image(h);
    destroy_gpu_image(pcss_shadow_);
    destroy_gpu_image(vol_fog_);
    destroy_gpu_image(ssr_refl_);

    for (auto& m : bloom_mips_)    destroy_gpu_image(m);
    for (auto& m : bloom_up_mips_) destroy_gpu_image(m);

    mv_w_                       = 0u;
    mv_h_                       = 0u;
    half_w_                     = 0u;
    half_h_                     = 0u;
    giao_hist_idx_              = 0u;
    dlaa_hist_idx_              = 0u;
    has_prev_scene_             = false;
    has_curr_scene_             = false;
    pending_prev_scene_promote_ = false;
    last_mv_valid_              = false;
    has_giao_hist_              = false;
    has_dlaa_hist_              = false;
    has_ae_hist_                = false;
    has_executed_frame_         = false;
    last_sdr_valid_             = false;
    last_hdr_valid_             = false;
    last_qa_outputs_valid_      = false;
    last_ssr_active_            = false;
    last_ae_active_             = false;

    bound_gtao_scene_view_    = VK_NULL_HANDLE;
    bound_gtao_depth_view_    = VK_NULL_HANDLE;
    bound_ssr_scene_view_     = VK_NULL_HANDLE;
    bound_ae_scene_view_      = VK_NULL_HANDLE;
    bound_ae_depth_view_      = VK_NULL_HANDLE;
    bound_bloom0_scene_view_  = VK_NULL_HANDLE;
    bound_compose_scene_view_ = VK_NULL_HANDLE;
    bound_compose_ui_view_    = VK_NULL_HANDLE;
    bound_compose_giao_view_  = VK_NULL_HANDLE;
    bound_compose_pcss_view_  = VK_NULL_HANDLE;
    bound_compose_fog_view_   = VK_NULL_HANDLE;
    bound_compose_ssr_view_   = VK_NULL_HANDLE;
    bound_compose_bloom_view_ = VK_NULL_HANDLE;
    bound_compose_h_in_view_  = VK_NULL_HANDLE;
    bound_compose_h_out_view_ = VK_NULL_HANDLE;
}

bool VkFrameGraph::ensure_ui_src_image(uint32_t w, uint32_t h) noexcept {
    const uint32_t req_w = std::max(w, 1u);
    const uint32_t req_h = std::max(h, 1u);
    if (ui_src_.image != VK_NULL_HANDLE && ui_src_.width == req_w && ui_src_.height == req_h) {
        return true;
    }
    if (!create_gpu_image(req_w, req_h, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, ui_src_)) {
        return false;
    }
    bound_compose_ui_view_ = VK_NULL_HANDLE;
    return true;
}

bool VkFrameGraph::ensure_resized_depth_image(uint32_t w, uint32_t h) noexcept {
    if (resized_depth_.image != VK_NULL_HANDLE && resized_depth_.width == w && resized_depth_.height == h) {
        return true;
    }
    if (!create_gpu_image(w, h, VK_FORMAT_D32_SFLOAT,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          resized_depth_, VK_IMAGE_ASPECT_DEPTH_BIT)) {
        return false;
    }
    bound_gtao_depth_view_ = VK_NULL_HANDLE;
    bound_ae_depth_view_   = VK_NULL_HANDLE;
    return true;
}

void VkFrameGraph::update_static_descriptor_sets() noexcept {
    if (device_ == VK_NULL_HANDLE || desc_pool_ == VK_NULL_HANDLE) {
        return;
    }

    auto make_write = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                         const VkDescriptorImageInfo* info) noexcept -> VkWriteDescriptorSet {
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = set;
        w.dstBinding      = binding;
        w.descriptorCount = 1u;
        w.descriptorType  = type;
        w.pImageInfo      = info;
        return w;
    };

    // 1. ME set
    const VkDescriptorImageInfo me_prev{linear_sampler_, prev_scene_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo me_curr{linear_sampler_, curr_scene_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo me_mv{VK_NULL_HANDLE, mv_field_.view, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 3> me_writes = {{
        make_write(me_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_prev),
        make_write(me_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr),
        make_write(me_set_, 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &me_mv),
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(me_writes.size()), me_writes.data(), 0u, nullptr);

    // 2. Interp set
    const VkDescriptorImageInfo in_mv_lin{linear_sampler_, mv_field_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out_interp{VK_NULL_HANDLE, interp_scene_.view, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 4> interp_writes = {{
        make_write(interp_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_prev),
        make_write(interp_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr),
        make_write(interp_set_, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &in_mv_lin),
        make_write(interp_set_, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &out_interp),
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(interp_writes.size()), interp_writes.data(), 0u, nullptr);

    // 3. GTAO+SSGI set (static outputs + initial safe default inputs)
    const VkDescriptorImageInfo gtao_d0{nearest_sampler_, fallback_depth_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo gtao_out_z{VK_NULL_HANDLE, half_linear_depth_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo gtao_out_n{VK_NULL_HANDLE, half_normal_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo gtao_out_g{VK_NULL_HANDLE, gtao_ssgi_raw_.view, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 5> gtao_writes = {{
        make_write(gtao_ssgi_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr),
        make_write(gtao_ssgi_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gtao_d0),
        make_write(gtao_ssgi_set_, 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &gtao_out_z),
        make_write(gtao_ssgi_set_, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &gtao_out_n),
        make_write(gtao_ssgi_set_, 4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &gtao_out_g),
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(gtao_writes.size()), gtao_writes.data(), 0u, nullptr);
    bound_gtao_scene_view_ = curr_scene_.view;
    bound_gtao_depth_view_ = fallback_depth_.view;

    // 4. Fog + PCSS + Bilateral/Temporal Denoiser ping-pong sets (fully static!)
    const VkDescriptorImageInfo fp_raw{linear_sampler_,  gtao_ssgi_raw_.view,     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo fp_z{nearest_sampler_,   half_linear_depth_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo fp_n{nearest_sampler_,   half_normal_.view,       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo fp_mv{nearest_sampler_,  mv_field_.view,          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo fp_pcss{VK_NULL_HANDLE,  pcss_shadow_.view,       VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo fp_fog{VK_NULL_HANDLE,   vol_fog_.view,           VK_IMAGE_LAYOUT_GENERAL};
    for (uint32_t i = 0u; i < 2u; ++i) {
        const VkDescriptorImageInfo fp_h_in{linear_sampler_, gtao_ssgi_hist_[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo fp_h_out{VK_NULL_HANDLE, gtao_ssgi_hist_[1u - i].view, VK_IMAGE_LAYOUT_GENERAL};
        const std::array<VkWriteDescriptorSet, 8> fp_writes = {{
            make_write(fog_pcss_sets_[i], 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_raw),
            make_write(fog_pcss_sets_[i], 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_h_in),
            make_write(fog_pcss_sets_[i], 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_z),
            make_write(fog_pcss_sets_[i], 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_n),
            make_write(fog_pcss_sets_[i], 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_mv),
            make_write(fog_pcss_sets_[i], 5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &fp_h_out),
            make_write(fog_pcss_sets_[i], 6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &fp_pcss),
            make_write(fog_pcss_sets_[i], 7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &fp_fog),
        }};
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(fp_writes.size()), fp_writes.data(), 0u, nullptr);
    }

    // 4b. Half-Res Rough SSR set (static half-res depth/normal/output + dynamic scene)
    const VkDescriptorImageInfo ssr_out{VK_NULL_HANDLE, ssr_refl_.view, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 4> ssr_writes = {{
        make_write(ssr_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr),
        make_write(ssr_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_z),
        make_write(ssr_set_, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_n),
        make_write(ssr_set_, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &ssr_out),
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(ssr_writes.size()), ssr_writes.data(), 0u, nullptr);
    bound_ssr_scene_view_ = curr_scene_.view;

    // 4c. GPU Temporal Auto-Exposure set (scene + depth + persistent SSBO)
    const VkDescriptorBufferInfo ae_buf_info{auto_exposure_buf_, 0u, kAutoExposureBufBytes};
    VkWriteDescriptorSet ae_buf_write{};
    ae_buf_write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ae_buf_write.dstSet          = auto_exposure_set_;
    ae_buf_write.dstBinding      = 2u;
    ae_buf_write.descriptorCount = 1u;
    ae_buf_write.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ae_buf_write.pBufferInfo     = &ae_buf_info;
    const std::array<VkWriteDescriptorSet, 3> ae_writes = {{
        make_write(auto_exposure_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr),
        make_write(auto_exposure_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gtao_d0),
        ae_buf_write,
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(ae_writes.size()), ae_writes.data(), 0u, nullptr);
    bound_ae_scene_view_ = curr_scene_.view;
    bound_ae_depth_view_ = fallback_depth_.view;

    // 5. 5-Mip Bloom Downsample sets
    for (uint32_t i = 0u; i < kBloomMipCount; ++i) {
        const VkImageView src_v = (i == 0u) ? curr_scene_.view : bloom_mips_[i - 1u].view;
        const VkDescriptorImageInfo bd_src{linear_sampler_, src_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo bd_dst{VK_NULL_HANDLE, bloom_mips_[i].view, VK_IMAGE_LAYOUT_GENERAL};
        const std::array<VkWriteDescriptorSet, 2> bd_writes = {{
            make_write(bloom_down_sets_[i], 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bd_src),
            make_write(bloom_down_sets_[i], 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &bd_dst),
        }};
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(bd_writes.size()), bd_writes.data(), 0u, nullptr);
    }
    bound_bloom0_scene_view_ = curr_scene_.view;

    // 6. 5-Mip Bloom Upsample sets (mips 3->2->1->0, fully static!)
    for (uint32_t i = 0u; i + 1u < kBloomMipCount; ++i) {
        const VkImageView low_v =
            (i + 2u == kBloomMipCount) ? bloom_mips_[kBloomMipCount - 1u].view : bloom_up_mips_[i + 1u].view;
        const VkDescriptorImageInfo bu_low{linear_sampler_,  low_v,                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo bu_high{nearest_sampler_, bloom_mips_[i].view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo bu_dst{VK_NULL_HANDLE,   bloom_up_mips_[i].view, VK_IMAGE_LAYOUT_GENERAL};
        const std::array<VkWriteDescriptorSet, 3> bu_writes = {{
            make_write(bloom_up_sets_[i], 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bu_low),
            make_write(bloom_up_sets_[i], 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bu_high),
            make_write(bloom_up_sets_[i], 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &bu_dst),
        }};
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(bu_writes.size()), bu_writes.data(), 0u, nullptr);
    }

    // 7. DLAA + TAA + RCAS + HDR + UI Compose set (static bindings + safe initial dynamic defaults)
    const VkDescriptorImageInfo c_ui{linear_sampler_,   ui_src_.view,                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo c_giao{linear_sampler_, fallback_neutral_giao_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo c_pcss{linear_sampler_, fallback_white_pcss_.view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo c_fog{linear_sampler_,  fallback_neutral_fog_.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo c_ssr{linear_sampler_,  fallback_black_ssr_.view,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo c_blm{linear_sampler_,  fallback_black_bloom_.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo c_hin{linear_sampler_,  dlaa_hist_[0].view,          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo c_hout{VK_NULL_HANDLE,  dlaa_hist_[1].view,          VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo c_b9{VK_NULL_HANDLE,    scene_postfx_sdr_.view,      VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo c_b10{VK_NULL_HANDLE,   ui_aligned_sdr_.view,        VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo c_b11{VK_NULL_HANDLE,   final_sdr_.view,             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo c_b12{VK_NULL_HANDLE,   final_hdr_.view,             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo c_b13{VK_NULL_HANDLE,   qa_scene_postfx_hdr_.view,   VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo c_b14{VK_NULL_HANDLE,   qa_ui_hdr_.view,             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo c_b15{VK_NULL_HANDLE,   qa_final_hdr_.view,          VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet c_ae_write{};
    c_ae_write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    c_ae_write.dstSet          = dlaa_compose_set_;
    c_ae_write.dstBinding      = 17u;
    c_ae_write.descriptorCount = 1u;
    c_ae_write.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    c_ae_write.pBufferInfo     = &ae_buf_info;

    const std::array<VkWriteDescriptorSet, 18> c_writes = {{
        make_write(dlaa_compose_set_, 0u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr),
        make_write(dlaa_compose_set_, 1u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &c_ui),
        make_write(dlaa_compose_set_, 2u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &c_giao),
        make_write(dlaa_compose_set_, 3u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &c_pcss),
        make_write(dlaa_compose_set_, 4u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &c_fog),
        make_write(dlaa_compose_set_, 5u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &c_blm),
        make_write(dlaa_compose_set_, 6u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &c_hin),
        make_write(dlaa_compose_set_, 7u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fp_mv),
        make_write(dlaa_compose_set_, 8u,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_hout),
        make_write(dlaa_compose_set_, 9u,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_b9),
        make_write(dlaa_compose_set_, 10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_b10),
        make_write(dlaa_compose_set_, 11u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_b11),
        make_write(dlaa_compose_set_, 12u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_b12),
        make_write(dlaa_compose_set_, 13u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_b13),
        make_write(dlaa_compose_set_, 14u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_b14),
        make_write(dlaa_compose_set_, 15u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &c_b15),
        make_write(dlaa_compose_set_, 16u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &c_ssr),
        c_ae_write,
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(c_writes.size()), c_writes.data(), 0u, nullptr);

    bound_compose_scene_view_ = curr_scene_.view;
    bound_compose_ui_view_    = ui_src_.view;
    bound_compose_giao_view_  = fallback_neutral_giao_.view;
    bound_compose_pcss_view_  = fallback_white_pcss_.view;
    bound_compose_fog_view_   = fallback_neutral_fog_.view;
    bound_compose_ssr_view_   = fallback_black_ssr_.view;
    bound_compose_bloom_view_ = fallback_black_bloom_.view;
    bound_compose_h_in_view_  = dlaa_hist_[0].view;
    bound_compose_h_out_view_ = dlaa_hist_[1].view;
}

void VkFrameGraph::update_dynamic_descriptor_sets(VkImageView scene_in_view,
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
                                                  uint32_t    dlaa_write_idx) noexcept {
    constexpr std::size_t                                 kBatchCapacity = 24u;
    std::array<VkDescriptorImageInfo, kBatchCapacity>     infos{};
    std::array<VkWriteDescriptorSet, kBatchCapacity>      writes{};
    uint32_t                                              n = 0u;

    auto push_update = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                           VkSampler sampler, VkImageView view, VkImageLayout layout) {
        if (static_cast<std::size_t>(n) >= infos.size()) {
            vkUpdateDescriptorSets(device_, n, writes.data(), 0u, nullptr);
            n = 0u;
        }
        infos[n] = {sampler, view, layout};
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = set;
        w.dstBinding      = binding;
        w.descriptorCount = 1u;
        w.descriptorType  = type;
        w.pImageInfo      = &infos[n];
        writes[n]         = w;
        ++n;
    };

    if (depth_active) {
        if (bound_gtao_scene_view_ != gtao_scene_view) {
            push_update(gtao_ssgi_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        linear_sampler_, gtao_scene_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            bound_gtao_scene_view_ = gtao_scene_view;
        }
        // Always refresh non-owned external VkImageView handles to avoid recycled-handle ABA hazards.
        if (depth_is_external || bound_gtao_depth_view_ != depth_in_view) {
            push_update(gtao_ssgi_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        nearest_sampler_, depth_in_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            bound_gtao_depth_view_ = depth_in_view;
        }
    }

    if (ssr_active && bound_ssr_scene_view_ != gtao_scene_view) {
        push_update(ssr_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, gtao_scene_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_ssr_scene_view_ = gtao_scene_view;
    }

    if (bound_ae_scene_view_ != gtao_scene_view) {
        push_update(auto_exposure_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, gtao_scene_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_ae_scene_view_ = gtao_scene_view;
    }
    if (ae_depth_is_external || bound_ae_depth_view_ != ae_depth_view) {
        push_update(auto_exposure_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    nearest_sampler_, ae_depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_ae_depth_view_ = ae_depth_view;
    }

    if (bloom_active && bound_bloom0_scene_view_ != scene_in_view) {
        push_update(bloom_down_sets_[0], 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, scene_in_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_bloom0_scene_view_ = scene_in_view;
    }

    const VkImageView giao_v  = depth_active ? gtao_ssgi_hist_[giao_out_idx].view : fallback_neutral_giao_.view;
    const VkImageView pcss_v  = depth_active ? pcss_shadow_.view                  : fallback_white_pcss_.view;
    const VkImageView fog_v   = depth_active ? vol_fog_.view                      : fallback_neutral_fog_.view;
    const VkImageView ssr_v   = ssr_active   ? ssr_refl_.view                     : fallback_black_ssr_.view;
    const VkImageView bloom_v = bloom_active ? bloom_up_mips_[0].view             : fallback_black_bloom_.view;
    const VkImageView hin_v   = dlaa_hist_[dlaa_read_idx].view;
    const VkImageView hout_v  = dlaa_hist_[dlaa_write_idx].view;

    if (bound_compose_scene_view_ != scene_in_view) {
        push_update(dlaa_compose_set_, 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, scene_in_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_scene_view_ = scene_in_view;
    }
    if (bound_compose_ui_view_ != ui_src_.view) {
        push_update(dlaa_compose_set_, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, ui_src_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_ui_view_ = ui_src_.view;
    }
    if (bound_compose_giao_view_ != giao_v) {
        push_update(dlaa_compose_set_, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, giao_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_giao_view_ = giao_v;
    }
    if (bound_compose_pcss_view_ != pcss_v) {
        push_update(dlaa_compose_set_, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, pcss_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_pcss_view_ = pcss_v;
    }
    if (bound_compose_fog_view_ != fog_v) {
        push_update(dlaa_compose_set_, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, fog_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_fog_view_ = fog_v;
    }
    if (bound_compose_bloom_view_ != bloom_v) {
        push_update(dlaa_compose_set_, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, bloom_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_bloom_view_ = bloom_v;
    }
    if (bound_compose_h_in_view_ != hin_v) {
        push_update(dlaa_compose_set_, 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, hin_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_h_in_view_ = hin_v;
    }
    if (bound_compose_h_out_view_ != hout_v) {
        push_update(dlaa_compose_set_, 8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_NULL_HANDLE, hout_v, VK_IMAGE_LAYOUT_GENERAL);
        bound_compose_h_out_view_ = hout_v;
    }
    if (bound_compose_ssr_view_ != ssr_v) {
        push_update(dlaa_compose_set_, 16u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, ssr_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bound_compose_ssr_view_ = ssr_v;
    }

    if (n > 0u) {
        vkUpdateDescriptorSets(device_, n, writes.data(), 0u, nullptr);
    }
}

bool VkFrameGraph::init(VkDevice                  device,
                        VkPhysicalDevice          phys_dev,
                        VkQueue                   queue,
                        uint32_t                  queue_family,
                        std::mutex*               queue_mutex,
                        const VkFrameGraphConfig& cfg) {
    shutdown();

    if (device == VK_NULL_HANDLE || phys_dev == VK_NULL_HANDLE || queue == VK_NULL_HANDLE) {
        return false;
    }

    device_       = device;
    phys_dev_     = phys_dev;
    queue_        = queue;
    queue_family_ = queue_family;
    queue_mutex_  = queue_mutex;
    cfg_          = cfg;
    cfg_.postfx   = sanitize_postfx_config(cfg_.postfx);

    VkFormatProperties d32_fp{};
    vkGetPhysicalDeviceFormatProperties(phys_dev_, VK_FORMAT_D32_SFLOAT, &d32_fp);
    constexpr VkFormatFeatureFlags kDepthBlitFeats =
        VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    d32_blit_supported_ = (d32_fp.optimalTilingFeatures & kDepthBlitFeats) == kDepthBlitFeats;

    VkCommandPoolCreateInfo cpci{};
    cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = cmd_pool_;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(device_, &cbai, &cmd_buf_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device_, &fci, nullptr, &exec_fence_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    VkSamplerCreateInfo sci{};
    sci.sType         = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter     = VK_FILTER_LINEAR;
    sci.minFilter     = VK_FILTER_LINEAR;
    sci.mipmapMode    = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxAnisotropy = 1.0f;
    sci.maxLod        = 0.0f;
    if (vkCreateSampler(device_, &sci, nullptr, &linear_sampler_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(device_, &sci, nullptr, &nearest_sampler_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    if (!create_fallback_images()) {
        shutdown();
        return false;
    }

    if (!create_auto_exposure_buffer()) {
        shutdown();
        return false;
    }

    if (!create_pipelines()) {
        shutdown();
        return false;
    }

    if (!create_size_dependent_resources(cfg_.scene_w, cfg_.scene_h)) {
        shutdown();
        return false;
    }

    initialized_ = true;
    return true;
}

void VkFrameGraph::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (queue_mutex_ != nullptr) {
            std::scoped_lock lk(*queue_mutex_);
            vkQueueWaitIdle(queue_);
        } else if (queue_ != VK_NULL_HANDLE) {
            vkQueueWaitIdle(queue_);
        }

        destroy_size_dependent_resources();
        destroy_gpu_image(ui_src_);
        destroy_fallback_images();
        destroy_auto_exposure_buffer();

        if (readback_buf_ != VK_NULL_HANDLE) {
            if (readback_mapped_ != nullptr) {
                vkUnmapMemory(device_, readback_mem_);
                readback_mapped_ = nullptr;
            }
            vkDestroyBuffer(device_, readback_buf_, nullptr);
            vkFreeMemory(device_, readback_mem_, nullptr);
            readback_buf_  = VK_NULL_HANDLE;
            readback_mem_  = VK_NULL_HANDLE;
            readback_size_ = 0u;
        }

        auto destroy_pipe = [&](VkPipeline& p) {
            if (p != VK_NULL_HANDLE) { vkDestroyPipeline(device_, p, nullptr); p = VK_NULL_HANDLE; }
        };
        auto destroy_pl = [&](VkPipelineLayout& pl) {
            if (pl != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device_, pl, nullptr); pl = VK_NULL_HANDLE; }
        };
        auto destroy_dsl = [&](VkDescriptorSetLayout& dsl) {
            if (dsl != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device_, dsl, nullptr); dsl = VK_NULL_HANDLE; }
        };

        destroy_pipe(me_pipe_);
        destroy_pipe(interp_pipe_);
        destroy_pipe(gtao_ssgi_pipe_);
        destroy_pipe(fog_pcss_pipe_);
        destroy_pipe(ssr_pipe_);
        destroy_pipe(auto_exposure_pipe_);
        destroy_pipe(bloom_down_pipe_);
        destroy_pipe(bloom_up_pipe_);
        destroy_pipe(dlaa_compose_pipe_);

        destroy_pl(me_pipe_layout_);
        destroy_pl(interp_pipe_layout_);
        destroy_pl(gtao_ssgi_pipe_layout_);
        destroy_pl(fog_pcss_pipe_layout_);
        destroy_pl(ssr_pipe_layout_);
        destroy_pl(auto_exposure_pipe_layout_);
        destroy_pl(bloom_down_pipe_layout_);
        destroy_pl(bloom_up_pipe_layout_);
        destroy_pl(dlaa_compose_pipe_layout_);

        if (desc_pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }

        destroy_dsl(me_set_layout_);
        destroy_dsl(interp_set_layout_);
        destroy_dsl(gtao_ssgi_set_layout_);
        destroy_dsl(fog_pcss_set_layout_);
        destroy_dsl(ssr_set_layout_);
        destroy_dsl(auto_exposure_set_layout_);
        destroy_dsl(bloom_down_set_layout_);
        destroy_dsl(bloom_up_set_layout_);
        destroy_dsl(dlaa_compose_set_layout_);

        if (nearest_sampler_ != VK_NULL_HANDLE) { vkDestroySampler(device_, nearest_sampler_, nullptr); nearest_sampler_ = VK_NULL_HANDLE; }
        if (linear_sampler_ != VK_NULL_HANDLE)  { vkDestroySampler(device_, linear_sampler_, nullptr);  linear_sampler_  = VK_NULL_HANDLE; }
        if (exec_fence_ != VK_NULL_HANDLE)      { vkDestroyFence(device_, exec_fence_, nullptr);        exec_fence_      = VK_NULL_HANDLE; }
        if (cmd_pool_ != VK_NULL_HANDLE)        { vkDestroyCommandPool(device_, cmd_pool_, nullptr);    cmd_pool_        = VK_NULL_HANDLE; }
    }

    me_set_            = VK_NULL_HANDLE;
    interp_set_        = VK_NULL_HANDLE;
    gtao_ssgi_set_     = VK_NULL_HANDLE;
    fog_pcss_sets_.fill(VK_NULL_HANDLE);
    ssr_set_           = VK_NULL_HANDLE;
    auto_exposure_set_ = VK_NULL_HANDLE;
    bloom_down_sets_.fill(VK_NULL_HANDLE);
    bloom_up_sets_.fill(VK_NULL_HANDLE);
    dlaa_compose_set_  = VK_NULL_HANDLE;
    cmd_buf_           = VK_NULL_HANDLE;
    device_            = VK_NULL_HANDLE;
    phys_dev_          = VK_NULL_HANDLE;
    queue_             = VK_NULL_HANDLE;
    queue_mutex_       = nullptr;
    initialized_       = false;
    d32_blit_supported_         = false;
    has_prev_scene_             = false;
    has_curr_scene_             = false;
    pending_prev_scene_promote_ = false;
    last_mv_valid_              = false;
    has_giao_hist_              = false;
    has_dlaa_hist_              = false;
    has_ae_hist_                = false;
    ae_buf_neutral_             = true;
    last_used_smooth_           = false;
    last_depth_active_          = false;
    last_ssr_active_            = false;
    last_ae_active_             = false;
    last_bloom_active_          = false;
    has_dynamic_light_dir_      = false;
}

bool VkFrameGraph::resize(uint32_t new_scene_w, uint32_t new_scene_h) {
    if (!initialized_) return false;
    if (new_scene_w == cfg_.scene_w && new_scene_h == cfg_.scene_h) return true;
    if (queue_mutex_ != nullptr) {
        std::scoped_lock lk(*queue_mutex_);
        vkQueueWaitIdle(queue_);
    } else {
        vkQueueWaitIdle(queue_);
    }
    return create_size_dependent_resources(new_scene_w, new_scene_h);
}

void VkFrameGraph::set_runtime_options(HdrOutputMode    hdr_mode,
                                       float            paper_white_nits,
                                       float            peak_nits,
                                       SmoothMotionMode smooth_motion,
                                       WidescreenMode   widescreen,
                                       float            widescreen_aspect) noexcept {
    cfg_.hdr_mode          = hdr_mode;
    cfg_.paper_white_nits  = std::max(paper_white_nits, 10.0f);
    cfg_.peak_nits         = std::max(peak_nits, cfg_.paper_white_nits);
    if (cfg_.smooth_motion != smooth_motion && smooth_motion == SmoothMotionMode::Off) {
        has_prev_scene_             = false;
        pending_prev_scene_promote_ = false;
        last_mv_valid_              = false;
    }
    cfg_.smooth_motion     = smooth_motion;
    cfg_.widescreen        = widescreen;
    cfg_.widescreen_aspect = widescreen_aspect;
}

void VkFrameGraph::set_postfx_config(const PostFxConfig& postfx) noexcept {
    const PostFxConfig next = sanitize_postfx_config(postfx);
    const bool reset_temporal =
        (cfg_.postfx.preset != next.preset) ||
        (cfg_.postfx.gtao_enabled != next.gtao_enabled) ||
        (cfg_.postfx.gtao_multi_bounce != next.gtao_multi_bounce) ||
        (cfg_.postfx.ssgi_enabled != next.ssgi_enabled) ||
        (cfg_.postfx.pcss_enabled != next.pcss_enabled) ||
        (cfg_.postfx.volumetric_fog_enabled != next.volumetric_fog_enabled) ||
        (cfg_.postfx.ssr_enabled != next.ssr_enabled) ||
        (cfg_.postfx.bloom_enabled != next.bloom_enabled) ||
        (cfg_.postfx.dlaa_enabled != next.dlaa_enabled) ||
        (cfg_.postfx.auto_2d_depth_bypass != next.auto_2d_depth_bypass);
    const bool reset_ae =
        (cfg_.postfx.preset != next.preset) ||
        (cfg_.postfx.auto_exposure_enabled != next.auto_exposure_enabled) ||
        (cfg_.postfx.auto_2d_depth_bypass != next.auto_2d_depth_bypass);
    cfg_.postfx = next;
    if (reset_temporal) {
        has_giao_hist_ = false;
        has_dlaa_hist_ = false;
    }
    if (reset_ae) {
        has_ae_hist_ = false;
    }
    if (!cfg_.postfx.auto_vu1_light_probe) {
        has_dynamic_light_dir_ = false;
    }
}

void VkFrameGraph::set_dynamic_light_dir(const float dir[3], bool active) noexcept {
    if (!active || dir == nullptr) {
        has_dynamic_light_dir_ = false;
        return;
    }
    const float x = dir[0];
    const float y = dir[1];
    const float z = dir[2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        has_dynamic_light_dir_ = false;
        return;
    }
    const float len2 = x * x + y * y + z * z;
    if (!std::isfinite(len2) || len2 < 1e-8f) {
        has_dynamic_light_dir_ = false;
        return;
    }
    const float inv_len    = 1.0f / std::sqrt(len2);
    dynamic_light_dir_     = {x * inv_len, y * inv_len, z * inv_len};
    has_dynamic_light_dir_ = true;
}

std::array<float, 3> VkFrameGraph::effective_light_dir() const noexcept {
    if (has_dynamic_light_dir_) {
        return dynamic_light_dir_;
    }
    return {cfg_.postfx.light_dir[0], cfg_.postfx.light_dir[1], cfg_.postfx.light_dir[2]};
}

std::vector<std::string> VkFrameGraph::pass_order() const {
    std::vector<std::string> order;
    order.reserve(5u);
    order.emplace_back("scene_render");
    if (cfg_.smooth_motion != SmoothMotionMode::Off) {
        order.emplace_back("smooth_motion");
    }
    if (cfg_.postfx.any_active()) {
        order.emplace_back("postfx_lighting");
    }
    order.emplace_back("hdr_tonemap");
    order.emplace_back("ui_compose");
    return order;
}

// ============================================================================
// Frame Execution (Vulkan 1.3 Multi-Pass Next-Gen Compute Frame Graph)
// ============================================================================
bool VkFrameGraph::execute_frame(VkImage       curr_scene_img,
                                 uint32_t      curr_scene_w,
                                 uint32_t      curr_scene_h,
                                 VkImageLayout curr_scene_layout,
                                 VkImage       ui_plane_img,
                                 uint32_t      ui_w,
                                 uint32_t      ui_h,
                                 VkImageLayout ui_layout,
                                 float         interp_alpha,
                                 bool          advance_history) {
    return execute_frame_ex(curr_scene_img, curr_scene_w, curr_scene_h, curr_scene_layout,
                            ui_plane_img, ui_w, ui_h, ui_layout,
                            interp_alpha, advance_history, nullptr, false);
}

bool VkFrameGraph::execute_frame_ex(VkImage                             curr_scene_img,
                                    uint32_t                            curr_scene_w,
                                    uint32_t                            curr_scene_h,
                                    VkImageLayout                       curr_scene_layout,
                                    VkImage                             ui_plane_img,
                                    uint32_t                            ui_w,
                                    uint32_t                            ui_h,
                                    VkImageLayout                       ui_layout,
                                    float                               interp_alpha,
                                    bool                                advance_history,
                                    const ps2::gs_vk::PresentDepthInfo* depth_info,
                                    bool                                write_qa_outputs) {
    if (!initialized_ || curr_scene_img == VK_NULL_HANDLE || curr_scene_w == 0u || curr_scene_h == 0u) {
        return false;
    }

    const bool has_ui = (ui_plane_img != VK_NULL_HANDLE && ui_w > 0u && ui_h > 0u);
    if (has_ui) {
        if (!ensure_ui_src_image(ui_w, ui_h)) {
            return false;
        }
    } else if (ui_src_.image == VK_NULL_HANDLE) {
        if (!ensure_ui_src_image(1u, 1u)) {
            return false;
        }
    }

    const bool run_smooth     = (cfg_.smooth_motion != SmoothMotionMode::Off);
    const bool bloom_active   = cfg_.postfx.bloom_enabled && (cfg_.postfx.bloom_intensity > 1e-4f);
    const bool dlaa_active    = cfg_.postfx.dlaa_enabled;
    const bool ae_bypass_2d   = cfg_.postfx.auto_2d_depth_bypass &&
                                (depth_info != nullptr && depth_info->valid && depth_info->is_2d_only);
    const bool ae_active      = cfg_.postfx.auto_exposure_enabled && !ae_bypass_2d;

    bool        depth_active     = false;
    bool        depth_needs_blit = false;
    bool        depth_reversed_z = true;
    VkImageView depth_in_view    = fallback_depth_.view;
    if (cfg_.postfx.needs_depth_passes() &&
        depth_info != nullptr && depth_info->valid &&
        !(cfg_.postfx.auto_2d_depth_bypass && depth_info->is_2d_only) &&
        depth_info->depth_img != VK_NULL_HANDLE && depth_info->depth_view != VK_NULL_HANDLE &&
        depth_info->width > 0u && depth_info->height > 0u) {
        depth_reversed_z = depth_info->reversed_z;
        if (depth_info->width == cfg_.scene_w && depth_info->height == cfg_.scene_h) {
            depth_active  = true;
            depth_in_view = depth_info->depth_view;
        } else if (d32_blit_supported_ && ensure_resized_depth_image(cfg_.scene_w, cfg_.scene_h)) {
            depth_active     = true;
            depth_needs_blit = true;
            depth_in_view    = resized_depth_.view;
        }
    }
    const bool ssr_active = depth_active && cfg_.postfx.ssr_enabled && (cfg_.postfx.ssr_intensity > 1e-4f);

    const bool ae_wants_standalone_depth =
        ae_active && !depth_active && cfg_.postfx.auto_2d_depth_bypass &&
        depth_info != nullptr && depth_info->valid && !depth_info->is_2d_only &&
        depth_info->depth_img != VK_NULL_HANDLE && depth_info->depth_view != VK_NULL_HANDLE &&
        depth_info->width > 0u && depth_info->height > 0u;
    if (ae_wants_standalone_depth) {
        depth_reversed_z = depth_info->reversed_z;
    }

    // Run 4K block-matching optical flow only when Smooth Motion frame interpolation is enabled;
    // DLAA/TAA + GTAO/SSGI rely on YCoCg variance clamping & bilateral AABB clamping without ME overhead.
    const bool run_me = run_smooth;

    const uint32_t giao_read_idx   = giao_hist_idx_;
    const uint32_t giao_write_idx  = 1u - giao_hist_idx_;
    const uint32_t dlaa_read_idx   = dlaa_hist_idx_;
    const uint32_t dlaa_write_idx  = 1u - dlaa_hist_idx_;
    const VkImageView scene_in_view     = run_smooth ? interp_scene_.view : curr_scene_.view;
    // GTAO/SSGI/SSR/AutoExposure sample unwarped curr_scene_ (t=1.0) so color & depth remain 1:1 aligned.
    const VkImageView gtao_scene_view   = curr_scene_.view;
    const bool        depth_is_external = depth_active && !depth_needs_blit;
    const VkImageView ae_depth_view     = depth_active ? depth_in_view
                                                       : (ae_wants_standalone_depth ? depth_info->depth_view
                                                                                    : fallback_depth_.view);
    const bool        ae_depth_external = depth_active ? depth_is_external : ae_wants_standalone_depth;

    update_dynamic_descriptor_sets(scene_in_view, gtao_scene_view, depth_in_view, depth_is_external,
                                   ae_depth_view, ae_depth_external,
                                   depth_active, ssr_active, bloom_active,
                                   giao_write_idx, dlaa_read_idx, dlaa_write_idx);

    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS) return false;
    if (vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) return false;

    auto ensure_color_cleared_read_only = [&](GpuImage& img, float r, float g, float b, float a) {
        if (img.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        if (img.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            cmd_image_barrier2(cmd_buf_, img.image,
                               VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                               VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkClearColorValue cv{};
            cv.float32[0] = r;
            cv.float32[1] = g;
            cv.float32[2] = b;
            cv.float32[3] = a;
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            vkCmdClearColorImage(cmd_buf_, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1u, &rng);
            cmd_image_barrier2(cmd_buf_, img.image,
                               VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        } else {
            cmd_image_barrier2(cmd_buf_, img.image,
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                               VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               img.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    };

    // 1. Promote the previously committed guest frame (curr_scene_ -> prev_scene_) BEFORE overwriting
    //    curr_scene_. Deferred promotion preserves [prev_scene_, curr_scene_] for post-frame VRR sub-frame
    //    replays AND keeps multi-frame advance_history=false -> advance_history=true callers 100% exact.
    if (run_smooth && pending_prev_scene_promote_ && has_curr_scene_) {
        cmd_image_barrier2(cmd_buf_, curr_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                               VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           curr_scene_.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        curr_scene_.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        const bool prev_undef = (prev_scene_.layout == VK_IMAGE_LAYOUT_UNDEFINED);
        cmd_image_barrier2(cmd_buf_, prev_scene_.image,
                           prev_undef ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
                                      : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT),
                           prev_undef ? 0u
                                      : (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT),
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           prev_scene_.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        VkImageCopy prev_copy{};
        prev_copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        prev_copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        prev_copy.extent         = {cfg_.scene_w, cfg_.scene_h, 1u};
        vkCmdCopyImage(cmd_buf_, curr_scene_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       prev_scene_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &prev_copy);

        cmd_image_barrier2(cmd_buf_, prev_scene_.image,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        prev_scene_.layout          = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        has_prev_scene_             = true;
        pending_prev_scene_promote_ = false;
    }

    // Copy/Blit external curr_scene_img -> internal curr_scene_
    cmd_image_barrier2(cmd_buf_, curr_scene_img,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       curr_scene_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    cmd_image_barrier2(cmd_buf_, curr_scene_.image,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       curr_scene_.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    if (curr_scene_w == cfg_.scene_w && curr_scene_h == cfg_.scene_h) {
        VkImageCopy copy{};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        copy.extent         = {cfg_.scene_w, cfg_.scene_h, 1u};
        vkCmdCopyImage(cmd_buf_, curr_scene_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       curr_scene_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);
    } else {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.srcOffsets[0]  = {0, 0, 0};
        blit.srcOffsets[1]  = {static_cast<int32_t>(curr_scene_w), static_cast<int32_t>(curr_scene_h), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.dstOffsets[0]  = {0, 0, 0};
        blit.dstOffsets[1]  = {static_cast<int32_t>(cfg_.scene_w), static_cast<int32_t>(cfg_.scene_h), 1};
        vkCmdBlitImage(cmd_buf_, curr_scene_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       curr_scene_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &blit, VK_FILTER_LINEAR);
    }
    curr_scene_.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    if (curr_scene_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        cmd_image_barrier2(cmd_buf_, curr_scene_img,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curr_scene_layout);
    }

    // 2. Copy external ui_plane_img -> internal ui_src_ (seed initial UNDEFINED ui_src_ once;
    //    skip full-resolution idle clears since compose skips u_UiIn when pc.ui_w == 0)
    if (has_ui) {
        cmd_image_barrier2(cmd_buf_, ui_src_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           ui_src_.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        cmd_image_barrier2(cmd_buf_, ui_plane_img,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           ui_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkImageCopy copy{};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        copy.extent         = {ui_w, ui_h, 1u};
        vkCmdCopyImage(cmd_buf_, ui_plane_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       ui_src_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);
        if (ui_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            cmd_image_barrier2(cmd_buf_, ui_plane_img,
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ui_layout);
        }
        cmd_image_barrier2(cmd_buf_, ui_src_.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        ui_src_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    } else {
        ensure_color_cleared_read_only(ui_src_, 0.0f, 0.0f, 0.0f, 0.0f);
    }

    // 3. Seed prev_scene_ from curr_scene_ on first frame only when Smooth Motion needs optical flow
    if (run_smooth) {
        if (!has_prev_scene_) {
            cmd_image_barrier2(cmd_buf_, curr_scene_.image,
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               curr_scene_.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            curr_scene_.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

            cmd_image_barrier2(cmd_buf_, prev_scene_.image,
                               VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               prev_scene_.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageCopy copy{};
            copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            copy.extent         = {cfg_.scene_w, cfg_.scene_h, 1u};
            vkCmdCopyImage(cmd_buf_, curr_scene_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           prev_scene_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);
            cmd_image_barrier2(cmd_buf_, prev_scene_.image,
                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            prev_scene_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            has_prev_scene_    = true;
        } else if (prev_scene_.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            cmd_image_barrier2(cmd_buf_, prev_scene_.image,
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               prev_scene_.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            prev_scene_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    }

    // Transition curr_scene_ -> SHADER_READ_ONLY_OPTIMAL for compute sampling
    cmd_image_barrier2(cmd_buf_, curr_scene_.image,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       curr_scene_.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    curr_scene_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    const uint32_t groups8_x  = (cfg_.scene_w + 7u) / 8u;
    const uint32_t groups8_y  = (cfg_.scene_h + 7u) / 8u;
    const uint32_t half8_x    = (half_w_ + 7u) / 8u;
    const uint32_t half8_y    = (half_h_ + 7u) / 8u;
    const uint32_t groups16_x = (cfg_.scene_w + 15u) / 16u;
    const uint32_t groups16_y = (cfg_.scene_h + 15u) / 16u;

    // 4a. Optional Motion Estimation (shared by Smooth Motion, SSGI denoiser, and Temporal DLAA)
    if (run_me) {
        cmd_image_barrier2(cmd_buf_, mv_field_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           mv_field_.layout, VK_IMAGE_LAYOUT_GENERAL);

        MePushConstants me_pc{};
        me_pc.width          = cfg_.scene_w;
        me_pc.height         = cfg_.scene_h;
        me_pc.search_radius  = std::clamp(cfg_.me_search_radius, 0, 16);
        me_pc.sad_norm_scale = std::max(cfg_.scene_cut_thresh, 0.05f);
        me_pc.anchor_curr    = run_smooth ? 0u : 1u;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, me_pipe_);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, me_pipe_layout_,
                                0u, 1u, &me_set_, 0u, nullptr);
        vkCmdPushConstants(cmd_buf_, me_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(me_pc), &me_pc);
        vkCmdDispatch(cmd_buf_, mv_w_, mv_h_, 1u);

        cmd_image_barrier2(cmd_buf_, mv_field_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        mv_field_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    } else {
        ensure_color_cleared_read_only(mv_field_, 0.0f, 0.0f, 0.0f, 1.0f);
    }

    // 4b. Optional Bidirectional Motion-Compensated Interpolation (only when smooth_motion != Off)
    if (run_smooth) {
        cmd_image_barrier2(cmd_buf_, interp_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           interp_scene_.layout, VK_IMAGE_LAYOUT_GENERAL);

        InterpPushConstants ipc{};
        ipc.width            = cfg_.scene_w;
        ipc.height           = cfg_.scene_h;
        ipc.mv_w             = mv_w_;
        ipc.mv_h             = mv_h_;
        ipc.alpha_t          = std::clamp(interp_alpha, 0.0f, 1.0f);
        ipc.scene_cut_thresh = std::clamp(cfg_.scene_cut_thresh, 0.05f, 1.0f);
        ipc.enabled          = 1u;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, interp_pipe_);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, interp_pipe_layout_,
                                0u, 1u, &interp_set_, 0u, nullptr);
        vkCmdPushConstants(cmd_buf_, interp_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(ipc), &ipc);
        vkCmdDispatch(cmd_buf_, groups8_x, groups8_y, 1u);

        cmd_image_barrier2(cmd_buf_, interp_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        interp_scene_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    // 5. Optional Half-Res Depth Passes: GTAO + SSGI -> Bilateral/Temporal Denoiser + PCSS + Volumetric Fog
    if (depth_active) {
        const float tan_half_fov_y = std::tan(0.5f * cfg_.postfx.depth_fov_y_deg * (kPi / 180.0f));
        const float aspect         = static_cast<float>(cfg_.scene_w) / static_cast<float>(std::max(cfg_.scene_h, 1u));
        const float tan_half_fov_x = tan_half_fov_y * aspect;

        if (depth_needs_blit) {
            cmd_image_barrier2(cmd_buf_, depth_info->depth_img,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               depth_info->layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
            cmd_image_barrier2(cmd_buf_, resized_depth_.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               resized_depth_.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
            VkImageBlit dblit{};
            dblit.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u};
            dblit.srcOffsets[0]  = {0, 0, 0};
            dblit.srcOffsets[1]  = {static_cast<int32_t>(depth_info->width), static_cast<int32_t>(depth_info->height), 1};
            dblit.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u};
            dblit.dstOffsets[0]  = {0, 0, 0};
            dblit.dstOffsets[1]  = {static_cast<int32_t>(cfg_.scene_w), static_cast<int32_t>(cfg_.scene_h), 1};
            vkCmdBlitImage(cmd_buf_, depth_info->depth_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           resized_depth_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &dblit, VK_FILTER_NEAREST);
            cmd_image_barrier2(cmd_buf_, resized_depth_.image,
                               VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
            resized_depth_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            cmd_image_barrier2(cmd_buf_, depth_info->depth_img,
                               VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depth_info->layout,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
        } else {
            cmd_image_barrier2(cmd_buf_, depth_info->depth_img,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               depth_info->layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
        }

        // 5a. GTAO + SSGI + Half Linear Depth + 3-Tap Normal Reconstruction
        auto prep_half_storage = [&](GpuImage& dst) {
            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               dst.layout, VK_IMAGE_LAYOUT_GENERAL);
            dst.layout = VK_IMAGE_LAYOUT_GENERAL;
        };
        prep_half_storage(half_linear_depth_);
        prep_half_storage(half_normal_);
        prep_half_storage(gtao_ssgi_raw_);

        uint32_t gtao_flags = 0u;
        if (cfg_.postfx.gtao_enabled)         gtao_flags |= kGtaoFlagGtao;
        if (cfg_.postfx.ssgi_enabled)         gtao_flags |= kGtaoFlagSsgi;
        if (depth_reversed_z)                 gtao_flags |= kGtaoFlagReversedZ;
        if (cfg_.postfx.auto_2d_depth_bypass) gtao_flags |= kGtaoFlagAuto2dBypass;

        GtaoSsgiPushConstants gpc{};
        gpc.half_w                 = half_w_;
        gpc.half_h                 = half_h_;
        gpc.full_w                 = cfg_.scene_w;
        gpc.full_h                 = cfg_.scene_h;
        gpc.flags                  = gtao_flags;
        gpc.frame_index            = 0u; // Spatial IGN + 5x5 bilateral + MV temporal reprojection (zero static EMA shimmer)
        gpc.depth_near             = cfg_.postfx.depth_near;
        gpc.depth_far              = cfg_.postfx.depth_far;
        gpc.tan_half_fov_x         = tan_half_fov_x;
        gpc.tan_half_fov_y         = tan_half_fov_y;
        gpc.gtao_intensity         = cfg_.postfx.gtao_intensity;
        gpc.gtao_radius            = cfg_.postfx.gtao_radius;
        gpc.ssgi_intensity         = cfg_.postfx.ssgi_intensity;
        gpc.ssgi_radius            = cfg_.postfx.ssgi_radius;
        gpc.ssgi_bounce_saturation = cfg_.postfx.ssgi_bounce_saturation;
        gpc.ssgi_ambient_boost     = cfg_.postfx.ssgi_ambient_boost;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, gtao_ssgi_pipe_);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, gtao_ssgi_pipe_layout_,
                                0u, 1u, &gtao_ssgi_set_, 0u, nullptr);
        vkCmdPushConstants(cmd_buf_, gtao_ssgi_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(gpc), &gpc);
        vkCmdDispatch(cmd_buf_, half8_x, half8_y, 1u);

        auto finish_half_to_sample = [&](GpuImage& dst) {
            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        };
        finish_half_to_sample(half_linear_depth_);
        finish_half_to_sample(half_normal_);
        finish_half_to_sample(gtao_ssgi_raw_);

        // 5b. 5x5 Bilateral/Temporal GI+AO Denoiser + PCSS Contact-Hardening Shadows + Volumetric Fog
        ensure_color_cleared_read_only(gtao_ssgi_hist_[giao_read_idx], 0.0f, 0.0f, 0.0f, 1.0f);
        prep_half_storage(gtao_ssgi_hist_[giao_write_idx]);
        prep_half_storage(pcss_shadow_);
        prep_half_storage(vol_fog_);

        uint32_t fog_flags = 0u;
        if (cfg_.postfx.gtao_enabled || cfg_.postfx.ssgi_enabled) fog_flags |= kFogFlagDenoiseGiAo;
        if (cfg_.postfx.pcss_enabled)                             fog_flags |= kFogFlagPcss;
        if (cfg_.postfx.volumetric_fog_enabled)                   fog_flags |= kFogFlagFog;
        if (depth_reversed_z)                                     fog_flags |= kFogFlagReversedZ;
        if (cfg_.postfx.auto_2d_depth_bypass)                     fog_flags |= kFogFlagAuto2dBypass;
        if (has_giao_hist_)                                       fog_flags |= kFogFlagHasHistory;
        if (run_me)                                               fog_flags |= kFogFlagHasMv;

        const std::array<float, 3> eff_light = effective_light_dir();
        FogPcssPushConstants fpc{};
        fpc.half_w              = half_w_;
        fpc.half_h              = half_h_;
        fpc.mv_w                = mv_w_;
        fpc.mv_h                = mv_h_;
        fpc.flags               = fog_flags;
        fpc.depth_near          = cfg_.postfx.depth_near;
        fpc.depth_far           = cfg_.postfx.depth_far;
        fpc.tan_half_fov_x      = tan_half_fov_x;
        fpc.tan_half_fov_y      = tan_half_fov_y;
        fpc.pcss_intensity      = cfg_.postfx.pcss_intensity;
        fpc.pcss_light_size     = cfg_.postfx.pcss_light_size;
        fpc.pcss_max_radius     = cfg_.postfx.pcss_max_radius;
        fpc.light_dir_x         = eff_light[0];
        fpc.light_dir_y         = eff_light[1];
        fpc.light_dir_z         = eff_light[2];
        fpc.fog_density         = cfg_.postfx.fog_density;
        fpc.fog_height_falloff  = cfg_.postfx.fog_height_falloff;
        fpc.fog_anisotropy_g    = cfg_.postfx.fog_anisotropy_g;
        fpc.fog_shaft_intensity = cfg_.postfx.fog_shaft_intensity;
        fpc.fog_color_r         = cfg_.postfx.fog_color_rgb[0];
        fpc.fog_color_g         = cfg_.postfx.fog_color_rgb[1];
        fpc.fog_color_b         = cfg_.postfx.fog_color_rgb[2];
        fpc.temporal_weight     = cfg_.postfx.dlaa_temporal_weight;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, fog_pcss_pipe_);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, fog_pcss_pipe_layout_,
                                0u, 1u, &fog_pcss_sets_[giao_read_idx], 0u, nullptr);
        vkCmdPushConstants(cmd_buf_, fog_pcss_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(fpc), &fpc);
        vkCmdDispatch(cmd_buf_, half8_x, half8_y, 1u);

        finish_half_to_sample(gtao_ssgi_hist_[giao_write_idx]);
        finish_half_to_sample(pcss_shadow_);
        finish_half_to_sample(vol_fog_);

        // 5c. Half-Res Rough Screen-Space Reflections (SSR)
        if (ssr_active) {
            prep_half_storage(ssr_refl_);

            uint32_t ssr_flags = kSsrFlagEnabled;
            if (cfg_.postfx.auto_2d_depth_bypass) ssr_flags |= kSsrFlagAuto2dBypass;

            SsrPushConstants spc{};
            spc.half_w            = half_w_;
            spc.half_h            = half_h_;
            spc.full_w            = cfg_.scene_w;
            spc.full_h            = cfg_.scene_h;
            spc.flags             = ssr_flags;
            spc.depth_near        = cfg_.postfx.depth_near;
            spc.depth_far         = cfg_.postfx.depth_far;
            spc.tan_half_fov_x    = tan_half_fov_x;
            spc.tan_half_fov_y    = tan_half_fov_y;
            spc.ssr_intensity     = cfg_.postfx.ssr_intensity;
            spc.ssr_max_roughness = cfg_.postfx.ssr_max_roughness;

            vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, ssr_pipe_);
            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, ssr_pipe_layout_,
                                    0u, 1u, &ssr_set_, 0u, nullptr);
            vkCmdPushConstants(cmd_buf_, ssr_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(spc), &spc);
            vkCmdDispatch(cmd_buf_, half8_x, half8_y, 1u);

            finish_half_to_sample(ssr_refl_);
        }
    }

    // 5d. Single-Workgroup (16x16) GPU Temporal Log-Luminance Auto-Exposure HDR
    const bool dispatch_ae = ae_active || !ae_buf_neutral_;
    if (dispatch_ae) {
        if (ae_wants_standalone_depth) {
            cmd_image_barrier2(cmd_buf_, depth_info->depth_img,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               depth_info->layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
        }

        cmd_buffer_barrier2(cmd_buf_, auto_exposure_buf_, kAutoExposureBufBytes,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        uint32_t ae_flags = 0u;
        if (ae_active) {
            ae_flags |= kAeFlagEnabled;
            if (depth_reversed_z)                                 ae_flags |= kAeFlagReversedZ;
            if (cfg_.postfx.auto_2d_depth_bypass)                 ae_flags |= kAeFlagAuto2dBypass;
            if (depth_active || ae_wants_standalone_depth)        ae_flags |= kAeFlagHasDepth;
            if (!has_ae_hist_)                                    ae_flags |= kAeFlagForceReset;
            if (advance_history)                                  ae_flags |= kAeFlagAdvanceHistory;
        }

        AutoExposurePushConstants aepc{};
        aepc.scene_w      = cfg_.scene_w;
        aepc.scene_h      = cfg_.scene_h;
        aepc.flags        = ae_flags;
        aepc.key_value    = cfg_.postfx.auto_exposure_key;
        aepc.adapt_speed  = cfg_.postfx.auto_exposure_speed;
        aepc.dt_sec       = 1.0f / 60.0f;
        aepc.min_exposure = 0.35f;
        aepc.max_exposure = 2.75f;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, auto_exposure_pipe_);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, auto_exposure_pipe_layout_,
                                0u, 1u, &auto_exposure_set_, 0u, nullptr);
        vkCmdPushConstants(cmd_buf_, auto_exposure_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(aepc), &aepc);
        vkCmdDispatch(cmd_buf_, 1u, 1u, 1u);

        cmd_buffer_barrier2(cmd_buf_, auto_exposure_buf_, kAutoExposureBufBytes,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

        if (ae_wants_standalone_depth && depth_info->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            cmd_image_barrier2(cmd_buf_, depth_info->depth_img,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, depth_info->layout,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
        }
    }

    // Restore external depth layout once after both GTAO+SSGI and Auto-Exposure have finished reading it
    if (depth_active && !depth_needs_blit && depth_info->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        cmd_image_barrier2(cmd_buf_, depth_info->depth_img,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, depth_info->layout,
                           VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    // 6. Optional 5-Mip HDR Bloom Chain (Karis 13-tap Downsample + 9-tap 3x3 Tent Upsample)
    if (bloom_active) {
        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_down_pipe_);
        for (uint32_t mip = 0u; mip < kBloomMipCount; ++mip) {
            GpuImage& dst = bloom_mips_[mip];
            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               dst.layout, VK_IMAGE_LAYOUT_GENERAL);

            BloomDownPushConstants bdpc{};
            bdpc.src_w     = (mip == 0u) ? cfg_.scene_w : bloom_mips_[mip - 1u].width;
            bdpc.src_h     = (mip == 0u) ? cfg_.scene_h : bloom_mips_[mip - 1u].height;
            bdpc.dst_w     = dst.width;
            bdpc.dst_h     = dst.height;
            bdpc.mip_level = (mip == 0u) ? (0u | kMipFlagSrcSrgb) : mip;
            bdpc.threshold = cfg_.postfx.bloom_threshold;
            bdpc.soft_knee = cfg_.postfx.bloom_soft_knee;
            bdpc.clamp_max = 16.0f;

            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_down_pipe_layout_,
                                    0u, 1u, &bloom_down_sets_[mip], 0u, nullptr);
            vkCmdPushConstants(cmd_buf_, bloom_down_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(bdpc), &bdpc);
            vkCmdDispatch(cmd_buf_, (dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1u);

            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_up_pipe_);
        for (int mip = static_cast<int>(kBloomMipCount) - 2; mip >= 0; --mip) {
            const uint32_t m_idx = static_cast<uint32_t>(mip);
            GpuImage&      dst   = bloom_up_mips_[m_idx];
            const GpuImage& low  = (m_idx + 2u == kBloomMipCount) ? bloom_mips_[kBloomMipCount - 1u]
                                                                  : bloom_up_mips_[m_idx + 1u];

            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               dst.layout, VK_IMAGE_LAYOUT_GENERAL);

            BloomUpPushConstants bupc{};
            bupc.src_w         = low.width;
            bupc.src_h         = low.height;
            bupc.dst_w         = dst.width;
            bupc.dst_h         = dst.height;
            bupc.filter_radius = 1.0f;
            bupc.blend_weight  = 1.0f;
            bupc.add_high_mip  = 1u;

            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_up_pipe_layout_,
                                    0u, 1u, &bloom_up_sets_[m_idx], 0u, nullptr);
            vkCmdPushConstants(cmd_buf_, bloom_up_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(bupc), &bupc);
            vkCmdDispatch(cmd_buf_, (dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1u);

            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    }

    // 7. Andreev DLAA + YCoCg TAA + HDR-Safe RCAS + HDR10/scRGB + Semantic Centered 4:3 UI_2D Compose (16x16 WG)
    ensure_color_cleared_read_only(dlaa_hist_[dlaa_read_idx], 0.0f, 0.0f, 0.0f, 1.0f);

    uint32_t out_flags = (cfg_.hdr_mode != HdrOutputMode::Sdr) ? kOutHdr : kOutSdr;
    if (write_qa_outputs) {
        out_flags |= (kOutSdr | kOutHdr | kOutQa);
    }

    auto prep_storage_out = [&](GpuImage& dst, bool written_this_pass) {
        if (!written_this_pass && dst.layout == VK_IMAGE_LAYOUT_GENERAL) {
            return;
        }
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           dst.layout, VK_IMAGE_LAYOUT_GENERAL);
        dst.layout = VK_IMAGE_LAYOUT_GENERAL;
    };

    prep_storage_out(dlaa_hist_[dlaa_write_idx], dlaa_active);
    prep_storage_out(final_sdr_,                 (out_flags & kOutSdr) != 0u);
    prep_storage_out(final_hdr_,                 (out_flags & kOutHdr) != 0u);
    prep_storage_out(scene_postfx_sdr_,          (out_flags & kOutQa)  != 0u);
    prep_storage_out(ui_aligned_sdr_,            (out_flags & kOutQa)  != 0u);
    prep_storage_out(qa_scene_postfx_hdr_,       (out_flags & kOutQa)  != 0u);
    prep_storage_out(qa_ui_hdr_,                 (out_flags & kOutQa)  != 0u);
    prep_storage_out(qa_final_hdr_,              (out_flags & kOutQa)  != 0u);

    uint32_t effect_flags = 0u;
    if (depth_active) {
        effect_flags |= kFxHasDepth;
        if (cfg_.postfx.gtao_enabled) {
            effect_flags |= kFxGtao;
            if (cfg_.postfx.gtao_multi_bounce) effect_flags |= kFxGtaoMultiB;
        }
        if (cfg_.postfx.ssgi_enabled)           effect_flags |= kFxSsgi;
        if (cfg_.postfx.pcss_enabled)           effect_flags |= kFxPcss;
        if (cfg_.postfx.volumetric_fog_enabled) effect_flags |= kFxFog;
        if (ssr_active)                         effect_flags |= kFxSsr;
    }
    if (ae_active)                     effect_flags |= kFxAutoExposure;
    if (bloom_active)                  effect_flags |= kFxBloom;
    if (dlaa_active)                   effect_flags |= kFxDlaa;
    if (dlaa_active && has_dlaa_hist_) effect_flags |= kFxHasHistory;
    if (run_me)                        effect_flags |= kFxHasMv;

    DlaaComposePushConstants dpc{};
    dpc.out_w                = cfg_.scene_w;
    dpc.out_h                = cfg_.scene_h;
    dpc.ui_w                 = has_ui ? ui_w : 0u;
    dpc.ui_h                 = has_ui ? ui_h : 0u;
    dpc.hdr_mode             = static_cast<uint32_t>(cfg_.hdr_mode);
    dpc.output_flags         = out_flags;
    dpc.effect_flags         = effect_flags;
    dpc.mv_w                 = mv_w_;
    dpc.mv_h                 = mv_h_;
    dpc.paper_white_nits     = std::max(cfg_.paper_white_nits, 10.0f);
    dpc.peak_nits            = std::max(cfg_.peak_nits, dpc.paper_white_nits);
    dpc.ui_x_scale           = compute_ui_x_scale(cfg_.widescreen, cfg_.widescreen_aspect);
    dpc.gtao_intensity       = cfg_.postfx.gtao_intensity;
    dpc.ssgi_intensity       = cfg_.postfx.ssgi_intensity;
    dpc.pcss_intensity       = cfg_.postfx.pcss_intensity;
    dpc.bloom_intensity      = cfg_.postfx.bloom_intensity;
    dpc.dlaa_temporal_weight = cfg_.postfx.dlaa_temporal_weight;
    dpc.dlaa_rcas_sharpness  = cfg_.postfx.dlaa_rcas_sharpness;
    dpc.scene_cut_thresh     = std::clamp(cfg_.scene_cut_thresh, 0.05f, 1.0f);
    dpc.fog_blend            = 1.0f;
    dpc.depth_mv_shift       = run_smooth ? (1.0f - std::clamp(interp_alpha, 0.0f, 1.0f)) : 0.0f;
    dpc.ssr_intensity        = cfg_.postfx.ssr_intensity;

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, dlaa_compose_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, dlaa_compose_pipe_layout_,
                            0u, 1u, &dlaa_compose_set_, 0u, nullptr);
    vkCmdPushConstants(cmd_buf_, dlaa_compose_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(dpc), &dpc);
    vkCmdDispatch(cmd_buf_, groups16_x, groups16_y, 1u);

    if (dlaa_active) {
        cmd_image_barrier2(cmd_buf_, dlaa_hist_[dlaa_write_idx].image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        dlaa_hist_[dlaa_write_idx].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    auto finalize_present_out = [&](GpuImage& dst) {
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        dst.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    };
    if ((out_flags & kOutSdr) != 0u) {
        finalize_present_out(final_sdr_);
    }
    if ((out_flags & kOutHdr) != 0u) {
        finalize_present_out(final_hdr_);
    }

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd_buf_;

    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1u;
    si.pCommandBufferInfos    = &cbsi;

    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, exec_fence_) != VK_SUCCESS) {
            return false;
        }
    }

    if (vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }

    last_compose_pc_       = dpc;
    last_used_smooth_      = run_smooth;
    last_mv_valid_         = run_me;
    last_depth_active_     = depth_active;
    last_ssr_active_       = ssr_active;
    last_ae_active_        = ae_active;
    last_bloom_active_     = bloom_active;
    last_giao_out_idx_     = giao_write_idx;
    last_dlaa_read_idx_    = dlaa_read_idx;
    last_dlaa_write_idx_   = dlaa_write_idx;
    has_curr_scene_        = true;
    has_executed_frame_    = true;
    last_sdr_valid_        = (out_flags & kOutSdr) != 0u;
    last_hdr_valid_        = (out_flags & kOutHdr) != 0u;
    last_qa_outputs_valid_ = (out_flags & kOutQa)  != 0u;

    if (ae_active) {
        ae_buf_neutral_ = false;
        if (advance_history || !has_ae_hist_) {
            has_ae_hist_ = true;
        }
    } else if (dispatch_ae) {
        ae_buf_neutral_ = true;
        has_ae_hist_    = false;
    }

    if (advance_history) {
        if (run_smooth) {
            pending_prev_scene_promote_ = true;
        }
        if (depth_active) {
            giao_hist_idx_ = giao_write_idx;
            has_giao_hist_ = true;
        } else {
            has_giao_hist_ = false;
        }
        if (dlaa_active) {
            dlaa_hist_idx_ = dlaa_write_idx;
            has_dlaa_hist_ = true;
        } else {
            has_dlaa_hist_ = false;
        }
    }

    return true;
}

// ============================================================================
// Lightweight 120-240 Hz VRR Sub-Frame Replay (Zero Redundant ME / GI / SSR / Auto-Exposure)
// ============================================================================
bool VkFrameGraph::execute_interpolated_subframe(float interp_alpha) {
    if (!initialized_ || !has_executed_frame_ || !has_curr_scene_) {
        return false;
    }

    const float alpha        = std::isfinite(interp_alpha) ? std::clamp(interp_alpha, 0.0f, 1.0f) : 1.0f;
    const bool  run_smooth   = (cfg_.smooth_motion != SmoothMotionMode::Off) && has_prev_scene_ && last_mv_valid_;
    const bool  depth_active = last_depth_active_;
    const bool  ssr_active   = last_ssr_active_;
    const bool  ae_active    = last_ae_active_;
    const bool  bloom_active = cfg_.postfx.bloom_enabled && (cfg_.postfx.bloom_intensity > 1e-4f);
    const bool  dlaa_active  = cfg_.postfx.dlaa_enabled;

    // Keep live temporal history slots (giao_hist_idx_, dlaa_hist_idx_, auto_exposure_buf_) 100% untouched:
    // - GI/AO/SSR read cached unwarped t=1.0 buffers without re-dispatching SSR or Auto-Exposure
    // - DLAA runs spatial Andreev + HDR-safe RCAS (kFxHasHistory=0) and writes only to scratch slot (1 - dlaa_hist_idx_)
    const uint32_t    giao_out_idx   = last_giao_out_idx_;
    const uint32_t    dlaa_read_idx  = dlaa_hist_idx_;
    const uint32_t    dlaa_write_idx = 1u - dlaa_hist_idx_;
    const VkImageView scene_in_view  = run_smooth ? interp_scene_.view : curr_scene_.view;

    update_dynamic_descriptor_sets(scene_in_view, curr_scene_.view, fallback_depth_.view, false,
                                   fallback_depth_.view, false,
                                   depth_active, ssr_active, bloom_active,
                                   giao_out_idx, dlaa_read_idx, dlaa_write_idx);

    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS) return false;
    if (vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) return false;

    auto ensure_sampled = [&](GpuImage& img) {
        if (img.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        cmd_image_barrier2(cmd_buf_, img.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           img.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    };

    ensure_sampled(curr_scene_);
    ensure_sampled(ui_src_);
    ensure_sampled(mv_field_);
    if (depth_active) {
        ensure_sampled(gtao_ssgi_hist_[giao_out_idx]);
        ensure_sampled(pcss_shadow_);
        ensure_sampled(vol_fog_);
        if (ssr_active) {
            ensure_sampled(ssr_refl_);
        }
    }

    const uint32_t groups8_x  = (cfg_.scene_w + 7u) / 8u;
    const uint32_t groups8_y  = (cfg_.scene_h + 7u) / 8u;
    const uint32_t groups16_x = (cfg_.scene_w + 15u) / 16u;
    const uint32_t groups16_y = (cfg_.scene_h + 15u) / 16u;

    // 1. Bidirectional Motion-Compensated Warp at sub-frame alpha (reusing cached mv_field_)
    if (run_smooth) {
        ensure_sampled(prev_scene_);
        cmd_image_barrier2(cmd_buf_, interp_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           interp_scene_.layout, VK_IMAGE_LAYOUT_GENERAL);

        InterpPushConstants ipc{};
        ipc.width            = cfg_.scene_w;
        ipc.height           = cfg_.scene_h;
        ipc.mv_w             = mv_w_;
        ipc.mv_h             = mv_h_;
        ipc.alpha_t          = alpha;
        ipc.scene_cut_thresh = std::clamp(cfg_.scene_cut_thresh, 0.05f, 1.0f);
        ipc.enabled          = 1u;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, interp_pipe_);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, interp_pipe_layout_,
                                0u, 1u, &interp_set_, 0u, nullptr);
        vkCmdPushConstants(cmd_buf_, interp_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(ipc), &ipc);
        vkCmdDispatch(cmd_buf_, groups8_x, groups8_y, 1u);

        cmd_image_barrier2(cmd_buf_, interp_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        interp_scene_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    // 2. Optional 5-Mip HDR Bloom on the sub-frame scene
    if (bloom_active) {
        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_down_pipe_);
        for (uint32_t mip = 0u; mip < kBloomMipCount; ++mip) {
            GpuImage& dst = bloom_mips_[mip];
            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               dst.layout, VK_IMAGE_LAYOUT_GENERAL);

            BloomDownPushConstants bdpc{};
            bdpc.src_w     = (mip == 0u) ? cfg_.scene_w : bloom_mips_[mip - 1u].width;
            bdpc.src_h     = (mip == 0u) ? cfg_.scene_h : bloom_mips_[mip - 1u].height;
            bdpc.dst_w     = dst.width;
            bdpc.dst_h     = dst.height;
            bdpc.mip_level = (mip == 0u) ? (0u | kMipFlagSrcSrgb) : mip;
            bdpc.threshold = cfg_.postfx.bloom_threshold;
            bdpc.soft_knee = cfg_.postfx.bloom_soft_knee;
            bdpc.clamp_max = 16.0f;

            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_down_pipe_layout_,
                                    0u, 1u, &bloom_down_sets_[mip], 0u, nullptr);
            vkCmdPushConstants(cmd_buf_, bloom_down_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(bdpc), &bdpc);
            vkCmdDispatch(cmd_buf_, (dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1u);

            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_up_pipe_);
        for (int mip = static_cast<int>(kBloomMipCount) - 2; mip >= 0; --mip) {
            const uint32_t  m_idx = static_cast<uint32_t>(mip);
            GpuImage&       dst   = bloom_up_mips_[m_idx];
            const GpuImage& low   = (m_idx + 2u == kBloomMipCount) ? bloom_mips_[kBloomMipCount - 1u]
                                                                   : bloom_up_mips_[m_idx + 1u];

            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               dst.layout, VK_IMAGE_LAYOUT_GENERAL);

            BloomUpPushConstants bupc{};
            bupc.src_w         = low.width;
            bupc.src_h         = low.height;
            bupc.dst_w         = dst.width;
            bupc.dst_h         = dst.height;
            bupc.filter_radius = 1.0f;
            bupc.blend_weight  = 1.0f;
            bupc.add_high_mip  = 1u;

            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_up_pipe_layout_,
                                    0u, 1u, &bloom_up_sets_[m_idx], 0u, nullptr);
            vkCmdPushConstants(cmd_buf_, bloom_up_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(bupc), &bupc);
            vkCmdDispatch(cmd_buf_, (dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1u);

            cmd_image_barrier2(cmd_buf_, dst.image,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    }

    // 3. Spatial Andreev DLAA + HDR-Safe RCAS + HDR10/scRGB + Semantic 4:3 UI Compose
    //    (kFxHasHistory intentionally cleared so moving edges never reproject stale t=0.5 TAA history)
    const uint32_t out_flags = (cfg_.hdr_mode != HdrOutputMode::Sdr) ? kOutHdr : kOutSdr;
    auto prep_storage_out = [&](GpuImage& dst, bool written_this_pass) {
        if (!written_this_pass && dst.layout == VK_IMAGE_LAYOUT_GENERAL) {
            return;
        }
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           dst.layout, VK_IMAGE_LAYOUT_GENERAL);
        dst.layout = VK_IMAGE_LAYOUT_GENERAL;
    };

    prep_storage_out(dlaa_hist_[dlaa_write_idx], dlaa_active);
    prep_storage_out(final_sdr_,                 (out_flags & kOutSdr) != 0u);
    prep_storage_out(final_hdr_,                 (out_flags & kOutHdr) != 0u);
    prep_storage_out(scene_postfx_sdr_,          false);
    prep_storage_out(ui_aligned_sdr_,            false);
    prep_storage_out(qa_scene_postfx_hdr_,       false);
    prep_storage_out(qa_ui_hdr_,                 false);
    prep_storage_out(qa_final_hdr_,              false);

    uint32_t effect_flags = 0u;
    if (depth_active) {
        effect_flags |= kFxHasDepth;
        if (cfg_.postfx.gtao_enabled) {
            effect_flags |= kFxGtao;
            if (cfg_.postfx.gtao_multi_bounce) effect_flags |= kFxGtaoMultiB;
        }
        if (cfg_.postfx.ssgi_enabled)           effect_flags |= kFxSsgi;
        if (cfg_.postfx.pcss_enabled)           effect_flags |= kFxPcss;
        if (cfg_.postfx.volumetric_fog_enabled) effect_flags |= kFxFog;
        if (ssr_active)                         effect_flags |= kFxSsr;
    }
    if (ae_active)    effect_flags |= kFxAutoExposure;
    if (bloom_active) effect_flags |= kFxBloom;
    if (dlaa_active)  effect_flags |= kFxDlaa;
    if (run_smooth)   effect_flags |= kFxHasMv;

    DlaaComposePushConstants dpc{};
    dpc.out_w                = cfg_.scene_w;
    dpc.out_h                = cfg_.scene_h;
    dpc.ui_w                 = last_compose_pc_.ui_w;
    dpc.ui_h                 = last_compose_pc_.ui_h;
    dpc.hdr_mode             = static_cast<uint32_t>(cfg_.hdr_mode);
    dpc.output_flags         = out_flags;
    dpc.effect_flags         = effect_flags;
    dpc.mv_w                 = mv_w_;
    dpc.mv_h                 = mv_h_;
    dpc.paper_white_nits     = std::max(cfg_.paper_white_nits, 10.0f);
    dpc.peak_nits            = std::max(cfg_.peak_nits, dpc.paper_white_nits);
    dpc.ui_x_scale           = compute_ui_x_scale(cfg_.widescreen, cfg_.widescreen_aspect);
    dpc.gtao_intensity       = cfg_.postfx.gtao_intensity;
    dpc.ssgi_intensity       = cfg_.postfx.ssgi_intensity;
    dpc.pcss_intensity       = cfg_.postfx.pcss_intensity;
    dpc.bloom_intensity      = cfg_.postfx.bloom_intensity;
    dpc.dlaa_temporal_weight = cfg_.postfx.dlaa_temporal_weight;
    dpc.dlaa_rcas_sharpness  = cfg_.postfx.dlaa_rcas_sharpness;
    dpc.scene_cut_thresh     = std::clamp(cfg_.scene_cut_thresh, 0.05f, 1.0f);
    dpc.fog_blend            = 1.0f;
    dpc.depth_mv_shift       = run_smooth ? (1.0f - alpha) : 0.0f;
    dpc.ssr_intensity        = cfg_.postfx.ssr_intensity;

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, dlaa_compose_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, dlaa_compose_pipe_layout_,
                            0u, 1u, &dlaa_compose_set_, 0u, nullptr);
    vkCmdPushConstants(cmd_buf_, dlaa_compose_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(dpc), &dpc);
    vkCmdDispatch(cmd_buf_, groups16_x, groups16_y, 1u);

    if (dlaa_active) {
        cmd_image_barrier2(cmd_buf_, dlaa_hist_[dlaa_write_idx].image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        dlaa_hist_[dlaa_write_idx].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    auto finalize_present_out = [&](GpuImage& dst) {
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        dst.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    };
    if ((out_flags & kOutSdr) != 0u) {
        finalize_present_out(final_sdr_);
    }
    if ((out_flags & kOutHdr) != 0u) {
        finalize_present_out(final_hdr_);
    }

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd_buf_;
    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1u;
    si.pCommandBufferInfos    = &cbsi;

    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, exec_fence_) != VK_SUCCESS) {
            return false;
        }
    }
    if (vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }

    last_compose_pc_       = dpc;
    last_used_smooth_      = run_smooth;
    last_bloom_active_     = bloom_active;
    last_dlaa_read_idx_    = dlaa_read_idx;
    last_dlaa_write_idx_   = dlaa_write_idx;
    last_sdr_valid_        = (out_flags & kOutSdr) != 0u;
    last_hdr_valid_        = (out_flags & kOutHdr) != 0u;
    last_qa_outputs_valid_ = false;
    return true;
}

// ============================================================================
// Lazy Non-History-Advancing Compose Pass for On-Demand QA / Readback
// ============================================================================
bool VkFrameGraph::ensure_final_sdr_ready() const noexcept {
    return materialize_compose_outputs(kOutSdr);
}

bool VkFrameGraph::ensure_final_hdr_ready() const noexcept {
    return materialize_compose_outputs(kOutHdr);
}

bool VkFrameGraph::materialize_qa_outputs() const noexcept {
    return materialize_compose_outputs(kOutSdr | kOutHdr | kOutQa);
}

bool VkFrameGraph::materialize_compose_outputs(uint32_t req_flags) const noexcept {
    if (!initialized_ || !has_executed_frame_) {
        return false;
    }
    const bool need_sdr = ((req_flags & kOutSdr) != 0u) &&
                          (!last_sdr_valid_ || final_sdr_.layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    const bool need_hdr = ((req_flags & kOutHdr) != 0u) &&
                          (!last_hdr_valid_ || final_hdr_.layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    const bool need_qa  = ((req_flags & kOutQa)  != 0u) && !last_qa_outputs_valid_;
    if (!need_sdr && !need_hdr && !need_qa) {
        return true;
    }

    uint32_t run_flags = 0u;
    if (need_sdr) run_flags |= kOutSdr;
    if (need_hdr) run_flags |= kOutHdr;
    if (need_qa)  run_flags |= kOutQa;

    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS) return false;
    if (vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) return false;

    auto ensure_sampled = [&](const GpuImage& img) {
        if (img.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        cmd_image_barrier2(cmd_buf_, img.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           img.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    };

    const GpuImage& scene_in = last_used_smooth_ ? interp_scene_ : curr_scene_;
    ensure_sampled(scene_in);
    ensure_sampled(ui_src_);
    ensure_sampled(mv_field_);
    ensure_sampled(dlaa_hist_[last_dlaa_read_idx_]);
    if (last_depth_active_) {
        ensure_sampled(gtao_ssgi_hist_[last_giao_out_idx_]);
        ensure_sampled(pcss_shadow_);
        ensure_sampled(vol_fog_);
        if (last_ssr_active_) {
            ensure_sampled(ssr_refl_);
        }
    }
    if (last_bloom_active_) {
        ensure_sampled(bloom_up_mips_[0]);
    }

    auto prep_out = [&](const GpuImage& dst, bool written_this_pass) {
        if (!written_this_pass && dst.layout == VK_IMAGE_LAYOUT_GENERAL) {
            return;
        }
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           dst.layout, VK_IMAGE_LAYOUT_GENERAL);
        dst.layout = VK_IMAGE_LAYOUT_GENERAL;
    };

    const bool dlaa_on = (last_compose_pc_.effect_flags & kFxDlaa) != 0u;
    prep_out(dlaa_hist_[last_dlaa_write_idx_], dlaa_on);
    prep_out(final_sdr_,                       need_sdr);
    prep_out(final_hdr_,                       need_hdr);
    prep_out(scene_postfx_sdr_,                need_qa);
    prep_out(ui_aligned_sdr_,                  need_qa);
    prep_out(qa_scene_postfx_hdr_,             need_qa);
    prep_out(qa_ui_hdr_,                       need_qa);
    prep_out(qa_final_hdr_,                    need_qa);

    DlaaComposePushConstants qa_pc = last_compose_pc_;
    qa_pc.output_flags             = run_flags;

    const uint32_t groups16_x = (cfg_.scene_w + 15u) / 16u;
    const uint32_t groups16_y = (cfg_.scene_h + 15u) / 16u;

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, dlaa_compose_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, dlaa_compose_pipe_layout_,
                            0u, 1u, &dlaa_compose_set_, 0u, nullptr);
    vkCmdPushConstants(cmd_buf_, dlaa_compose_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(qa_pc), &qa_pc);
    vkCmdDispatch(cmd_buf_, groups16_x, groups16_y, 1u);

    if (dlaa_on) {
        cmd_image_barrier2(cmd_buf_, dlaa_hist_[last_dlaa_write_idx_].image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        dlaa_hist_[last_dlaa_write_idx_].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    auto finalize_present = [&](const GpuImage& dst) {
        if (dst.layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            return;
        }
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        dst.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    };
    if (need_sdr || last_sdr_valid_) {
        finalize_present(final_sdr_);
    }
    if (need_hdr || last_hdr_valid_) {
        finalize_present(final_hdr_);
    }

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd_buf_;
    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1u;
    si.pCommandBufferInfos    = &cbsi;

    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, exec_fence_) != VK_SUCCESS) {
            return false;
        }
    }
    if (vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }

    if (need_sdr) last_sdr_valid_        = true;
    if (need_hdr) last_hdr_valid_        = true;
    if (need_qa)  last_qa_outputs_valid_ = true;
    return true;
}

// ============================================================================
// GPU Readback & QA Dump Integration
// ============================================================================
bool VkFrameGraph::readback_gpu_image(const GpuImage&       img,
                                      uint32_t              bpp,
                                      std::vector<uint8_t>& out_bytes) const {
    if (!initialized_ || img.image == VK_NULL_HANDLE || img.width == 0u || img.height == 0u || bpp == 0u) {
        return false;
    }

    const VkDeviceSize total_bytes =
        static_cast<VkDeviceSize>(img.width) * static_cast<VkDeviceSize>(img.height) * static_cast<VkDeviceSize>(bpp);
    if (!ensure_readback_buffer(total_bytes)) {
        return false;
    }

    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS) return false;
    if (vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) return false;

    const VkImageLayout prev_layout = img.layout;
    cmd_image_barrier2(cmd_buf_, img.image,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       prev_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    region.imageExtent      = {img.width, img.height, 1u};
    vkCmdCopyImageToBuffer(cmd_buf_, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback_buf_, 1u, &region);

    img.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd_buf_;

    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1u;
    si.pCommandBufferInfos    = &cbsi;

    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, exec_fence_) != VK_SUCCESS) {
            return false;
        }
    }

    if (vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }

    out_bytes.resize(static_cast<std::size_t>(total_bytes));
    std::memcpy(out_bytes.data(), readback_mapped_, static_cast<std::size_t>(total_bytes));
    return true;
}

bool VkFrameGraph::readback_final_sdr_rgba8(std::vector<uint8_t>& out_rgba) const {
    if (!last_sdr_valid_ && !materialize_compose_outputs(kOutSdr)) {
        return false;
    }
    return readback_gpu_image(final_sdr_, 4u, out_rgba);
}

bool VkFrameGraph::readback_final_hdr_rgba16f(std::vector<uint16_t>& out_rgba16f) const {
    if (!last_hdr_valid_ && !materialize_compose_outputs(kOutHdr)) {
        return false;
    }
    std::vector<uint8_t> raw;
    if (!readback_gpu_image(final_hdr_, 8u, raw)) {
        return false;
    }
    out_rgba16f.resize(raw.size() / 2u);
    std::memcpy(out_rgba16f.data(), raw.data(), raw.size());
    return true;
}

bool VkFrameGraph::readback_final_hdr_rgba32f(std::vector<float>& out_rgba32f) const {
    std::vector<uint16_t> h;
    if (!readback_final_hdr_rgba16f(h)) {
        return false;
    }
    out_rgba32f.resize(h.size());
    for (std::size_t i = 0u; i < h.size(); ++i) {
        out_rgba32f[i] = half_to_float(h[i]);
    }
    return true;
}

bool VkFrameGraph::readback_mv_field_rgba16f(std::vector<float>& out_mv_xyzw,
                                             uint32_t&           out_mv_w,
                                             uint32_t&           out_mv_h) const {
    std::vector<uint8_t> raw;
    if (!readback_gpu_image(mv_field_, 8u, raw)) {
        return false;
    }
    const std::size_t count = raw.size() / 2u;
    std::vector<uint16_t> h(count);
    std::memcpy(h.data(), raw.data(), raw.size());
    out_mv_xyzw.resize(count);
    for (std::size_t i = 0u; i < count; ++i) {
        out_mv_xyzw[i] = half_to_float(h[i]);
    }
    out_mv_w = mv_w_;
    out_mv_h = mv_h_;
    return true;
}

bool VkFrameGraph::readback_auto_exposure(float& out_adapted_luma, float& out_exposure_mult) const {
    if (!initialized_ || auto_exposure_buf_ == VK_NULL_HANDLE) {
        return false;
    }
    if (!ensure_readback_buffer(kAutoExposureBufBytes)) {
        return false;
    }
    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS) return false;
    if (vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) return false;

    cmd_buffer_barrier2(cmd_buf_, auto_exposure_buf_, kAutoExposureBufBytes,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

    VkBufferCopy copy{0u, 0u, kAutoExposureBufBytes};
    vkCmdCopyBuffer(cmd_buf_, auto_exposure_buf_, readback_buf_, 1u, &copy);

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd_buf_;
    VkSubmitInfo2 si{};
    si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1u;
    si.pCommandBufferInfos    = &cbsi;

    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, exec_fence_) != VK_SUCCESS) {
            return false;
        }
    }
    if (vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }

    AutoExposureGpuState state{};
    std::memcpy(&state, readback_mapped_, sizeof(state));
    out_adapted_luma  = state.adapted_luma;
    out_exposure_mult = state.exposure_mult;
    return true;
}

bool VkFrameGraph::dump_frame_to_qa(QaDumper&      dumper,
                                    uint32_t       frame_index,
                                    float          scale_factor,
                                    const uint8_t* optional_native_1x_rgba,
                                    uint32_t       nat_w,
                                    uint32_t       nat_h,
                                    const float*   optional_depth_r32f,
                                    std::string&   out_error) const {
    if (!initialized_) {
        out_error = "VkFrameGraph is not initialized";
        return false;
    }

    if (!last_qa_outputs_valid_ && !materialize_qa_outputs()) {
        out_error = "Failed to lazily materialize QA outputs";
        return false;
    }

    const uint32_t srgb_flags   = kRqaFlagTopLeftOrigin | kRqaFlagSrgb;
    const uint32_t linear_flags = kRqaFlagTopLeftOrigin;
    const uint32_t depth_flags  = kRqaFlagTopLeftOrigin | kRqaFlagReversedZ;
    const float    sf           = (scale_factor > 0.0f) ? scale_factor : 1.0f;

    // 1. Optional native_1x reference
    if (optional_native_1x_rgba != nullptr && nat_w > 0u && nat_h > 0u) {
        const uint32_t    pitch = nat_w * 4u;
        const std::size_t bytes = static_cast<std::size_t>(pitch) * static_cast<std::size_t>(nat_h);
        if (!dumper.write_buffer(frame_index, RqaSemantic::Native1x, RqaPixelFormat::Rgba8Unorm,
                                 nat_w, nat_h, pitch, 1.0f, 0.0f, 1.0f, srgb_flags,
                                 optional_native_1x_rgba, bytes, out_error)) {
            return false;
        }
    }

    // 2. scene_raw (pre-postfx scene input: interp_scene_ if Smooth Motion active, else curr_scene_)
    std::vector<uint8_t> buf;
    const GpuImage& raw_img = last_used_smooth_ ? interp_scene_ : curr_scene_;
    if (!readback_gpu_image(raw_img, 4u, buf)) {
        out_error = "Failed to read back scene_raw GPU image";
        return false;
    }
    if (!dumper.write_buffer(frame_index, RqaSemantic::SceneRaw, RqaPixelFormat::Rgba8Unorm,
                             cfg_.scene_w, cfg_.scene_h, cfg_.scene_w * 4u, sf, 0.0f, 1.0f, srgb_flags,
                             buf.data(), buf.size(), out_error)) {
        return false;
    }

    // 3. Optional reversed-Z depth buffer (R32f)
    if (optional_depth_r32f != nullptr) {
        const uint32_t    pitch = cfg_.scene_w * 4u;
        const std::size_t bytes = static_cast<std::size_t>(pitch) * static_cast<std::size_t>(cfg_.scene_h);
        if (!dumper.write_buffer(frame_index, RqaSemantic::Depth, RqaPixelFormat::R32f,
                                 cfg_.scene_w, cfg_.scene_h, pitch, sf, 1.0f, 0.0f, depth_flags,
                                 optional_depth_r32f, bytes, out_error)) {
            return false;
        }
    }

    // 4. scene_postfx, ui_plane, final — SDR (Rgba8Unorm + sRGB) or HDR (Rgba16f paper-white linear)
    if (cfg_.hdr_mode == HdrOutputMode::Sdr) {
        if (!readback_gpu_image(scene_postfx_sdr_, 4u, buf) ||
            !dumper.write_buffer(frame_index, RqaSemantic::ScenePostFx, RqaPixelFormat::Rgba8Unorm,
                                 cfg_.scene_w, cfg_.scene_h, cfg_.scene_w * 4u, sf, 0.0f, 1.0f, srgb_flags,
                                 buf.data(), buf.size(), out_error)) {
            if (out_error.empty()) out_error = "Failed dumping SDR scene_postfx";
            return false;
        }
        if (!readback_gpu_image(ui_aligned_sdr_, 4u, buf) ||
            !dumper.write_buffer(frame_index, RqaSemantic::UiPlane, RqaPixelFormat::Rgba8Unorm,
                                 cfg_.scene_w, cfg_.scene_h, cfg_.scene_w * 4u, sf, 0.0f, 1.0f, srgb_flags,
                                 buf.data(), buf.size(), out_error)) {
            if (out_error.empty()) out_error = "Failed dumping SDR ui_plane";
            return false;
        }
        if (!readback_gpu_image(final_sdr_, 4u, buf) ||
            !dumper.write_buffer(frame_index, RqaSemantic::Final, RqaPixelFormat::Rgba8Unorm,
                                 cfg_.scene_w, cfg_.scene_h, cfg_.scene_w * 4u, sf, 0.0f, 1.0f, srgb_flags,
                                 buf.data(), buf.size(), out_error)) {
            if (out_error.empty()) out_error = "Failed dumping SDR final";
            return false;
        }
    } else {
        const uint32_t hdr_pitch = cfg_.scene_w * 8u;
        if (!readback_gpu_image(qa_scene_postfx_hdr_, 8u, buf) ||
            !dumper.write_buffer(frame_index, RqaSemantic::ScenePostFx, RqaPixelFormat::Rgba16f,
                                 cfg_.scene_w, cfg_.scene_h, hdr_pitch, sf, 0.0f, 1.0f, linear_flags,
                                 buf.data(), buf.size(), out_error)) {
            if (out_error.empty()) out_error = "Failed dumping HDR scene_postfx";
            return false;
        }
        if (!readback_gpu_image(qa_ui_hdr_, 8u, buf) ||
            !dumper.write_buffer(frame_index, RqaSemantic::UiPlane, RqaPixelFormat::Rgba16f,
                                 cfg_.scene_w, cfg_.scene_h, hdr_pitch, sf, 0.0f, 1.0f, linear_flags,
                                 buf.data(), buf.size(), out_error)) {
            if (out_error.empty()) out_error = "Failed dumping HDR ui_plane";
            return false;
        }
        if (!readback_gpu_image(qa_final_hdr_, 8u, buf) ||
            !dumper.write_buffer(frame_index, RqaSemantic::Final, RqaPixelFormat::Rgba16f,
                                 cfg_.scene_w, cfg_.scene_h, hdr_pitch, sf, 0.0f, 1.0f, linear_flags,
                                 buf.data(), buf.size(), out_error)) {
            if (out_error.empty()) out_error = "Failed dumping HDR final";
            return false;
        }
    }

    return true;
}

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::host
