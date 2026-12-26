// src/host/vk_frame_graph.cpp
#include "host/vk_frame_graph.hpp"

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

struct MePushConstants {
    uint32_t width          = 0u;
    uint32_t height         = 0u;
    int32_t  search_radius  = 16;
    float    sad_norm_scale = 0.35f;
};
static_assert(sizeof(MePushConstants) == 16u);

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

struct PostFxPushConstants {
    uint32_t out_w            = 0u;
    uint32_t out_h            = 0u;
    uint32_t ui_w             = 0u;
    uint32_t ui_h             = 0u;
    uint32_t hdr_mode         = 0u;
    float    paper_white_nits = 200.0f;
    float    peak_nits        = 1000.0f;
    float    ui_x_scale       = 1.0f;
};
static_assert(sizeof(PostFxPushConstants) == 32u);

void cmd_image_barrier2(VkCommandBuffer       cmd,
                        VkImage               image,
                        VkPipelineStageFlags2 src_stage,
                        VkAccessFlags2        src_access,
                        VkPipelineStageFlags2 dst_stage,
                        VkAccessFlags2        dst_access,
                        VkImageLayout         old_layout,
                        VkImageLayout         new_layout) noexcept {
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
    barrier.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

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

bool VkFrameGraph::create_gpu_image(uint32_t          w,
                                    uint32_t          h,
                                    VkFormat          fmt,
                                    VkImageUsageFlags usage,
                                    GpuImage&         out) noexcept {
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
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (vkCreateImageView(device_, &ivci, nullptr, &out.view) != VK_SUCCESS) {
        destroy_gpu_image(out);
        return false;
    }

    out.format = fmt;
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
    // 1. Descriptor Set Layouts
    // ME: 0=PrevScene(sampler), 1=CurrScene(sampler), 2=MvField(storage)
    const std::array<VkDescriptorSetLayoutBinding, 3> me_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = static_cast<uint32_t>(me_bindings.size());
    dslci.pBindings    = me_bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &me_set_layout_) != VK_SUCCESS) {
        return false;
    }

    // Interp: 0=PrevScene, 1=CurrScene, 2=MvField (samplers), 3=InterpSceneOut (storage)
    const std::array<VkDescriptorSetLayoutBinding, 4> interp_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    dslci.bindingCount = static_cast<uint32_t>(interp_bindings.size());
    dslci.pBindings    = interp_bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &interp_set_layout_) != VK_SUCCESS) {
        return false;
    }

    // PostFx + HDR + UI: 0=SceneIn, 1=UiIn (samplers), 2..8 storage images
    const std::array<VkDescriptorSetLayoutBinding, 9> postfx_bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    dslci.bindingCount = static_cast<uint32_t>(postfx_bindings.size());
    dslci.pBindings    = postfx_bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &postfx_set_layout_) != VK_SUCCESS) {
        return false;
    }

    // 2. Descriptor Pool + Sets
    const std::array<VkDescriptorPoolSize, 2> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          16u},
    }};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 4u;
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
        !alloc_set(postfx_set_layout_, postfx_set_)) {
        return false;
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
    if (!make_pipe_layout(me_set_layout_, sizeof(MePushConstants), me_pipe_layout_) ||
        !make_pipe_layout(interp_set_layout_, sizeof(InterpPushConstants), interp_pipe_layout_) ||
        !make_pipe_layout(postfx_set_layout_, sizeof(PostFxPushConstants), postfx_pipe_layout_)) {
        return false;
    }

    // 4. Load SPIR-V Shaders & Create Compute Pipelines
    const std::filesystem::path sdir = cfg_.shader_dir.empty() ? default_shader_dir() : cfg_.shader_dir;
    const VkShaderModule me_mod     = load_shader_module((sdir / "gs_smooth_motion_me.comp.spv").string());
    const VkShaderModule interp_mod = load_shader_module((sdir / "gs_smooth_motion_interp.comp.spv").string());
    const VkShaderModule postfx_mod = load_shader_module((sdir / "gs_postfx_hdr_ui.comp.spv").string());

    auto cleanup_mods = [&]() {
        if (me_mod != VK_NULL_HANDLE)     vkDestroyShaderModule(device_, me_mod, nullptr);
        if (interp_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, interp_mod, nullptr);
        if (postfx_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, postfx_mod, nullptr);
    };

    if (me_mod == VK_NULL_HANDLE || interp_mod == VK_NULL_HANDLE || postfx_mod == VK_NULL_HANDLE) {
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

    const bool ok = make_compute_pipe(me_mod, me_pipe_layout_, me_pipe_) &&
                    make_compute_pipe(interp_mod, interp_pipe_layout_, interp_pipe_) &&
                    make_compute_pipe(postfx_mod, postfx_pipe_layout_, postfx_pipe_);
    cleanup_mods();
    return ok;
}

bool VkFrameGraph::create_size_dependent_resources(uint32_t w, uint32_t h) noexcept {
    destroy_size_dependent_resources();

    cfg_.scene_w = std::clamp(w, 8u, 8192u);
    cfg_.scene_h = std::clamp(h, 8u, 8192u);
    mv_w_        = (cfg_.scene_w + 7u) / 8u;
    mv_h_        = (cfg_.scene_h + 7u) / 8u;

    const VkImageUsageFlags scene_usage =
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags storage_sampled_src =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags storage_src =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    if (!create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM, scene_usage, prev_scene_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM, scene_usage, curr_scene_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM, storage_sampled_src, interp_scene_) ||
        !create_gpu_image(mv_w_, mv_h_, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_src, mv_field_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM, storage_src, scene_postfx_sdr_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM, storage_src, ui_aligned_sdr_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R8G8B8A8_UNORM, storage_sampled_src, final_sdr_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_sampled_src, final_hdr_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_src, qa_scene_postfx_hdr_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_src, qa_ui_hdr_) ||
        !create_gpu_image(cfg_.scene_w, cfg_.scene_h, VK_FORMAT_R16G16B16A16_SFLOAT, storage_src, qa_final_hdr_)) {
        destroy_size_dependent_resources();
        return false;
    }

    if (ui_src_.image == VK_NULL_HANDLE) {
        if (!create_gpu_image(1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, ui_src_)) {
            destroy_size_dependent_resources();
            return false;
        }
    }

    has_prev_scene_ = false;
    update_descriptor_sets();
    return true;
}

void VkFrameGraph::destroy_size_dependent_resources() noexcept {
    destroy_gpu_image(prev_scene_);
    destroy_gpu_image(curr_scene_);
    destroy_gpu_image(interp_scene_);
    destroy_gpu_image(mv_field_);
    destroy_gpu_image(scene_postfx_sdr_);
    destroy_gpu_image(ui_aligned_sdr_);
    destroy_gpu_image(final_sdr_);
    destroy_gpu_image(final_hdr_);
    destroy_gpu_image(qa_scene_postfx_hdr_);
    destroy_gpu_image(qa_ui_hdr_);
    destroy_gpu_image(qa_final_hdr_);
    mv_w_           = 0u;
    mv_h_           = 0u;
    has_prev_scene_ = false;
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
    update_descriptor_sets();
    return true;
}

void VkFrameGraph::update_descriptor_sets() noexcept {
    if (device_ == VK_NULL_HANDLE || desc_pool_ == VK_NULL_HANDLE) {
        return;
    }

    // ME set
    const VkDescriptorImageInfo me_prev{linear_sampler_, prev_scene_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo me_curr{linear_sampler_, curr_scene_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo me_mv{VK_NULL_HANDLE, mv_field_.view, VK_IMAGE_LAYOUT_GENERAL};

    const std::array<VkWriteDescriptorSet, 3> me_writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, me_set_, 0u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_prev, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, me_set_, 1u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, me_set_, 2u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &me_mv, nullptr, nullptr},
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(me_writes.size()), me_writes.data(), 0u, nullptr);

    // Interp set
    const VkDescriptorImageInfo in_mv{linear_sampler_, mv_field_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out_interp{VK_NULL_HANDLE, interp_scene_.view, VK_IMAGE_LAYOUT_GENERAL};

    const std::array<VkWriteDescriptorSet, 4> interp_writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, interp_set_, 0u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_prev, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, interp_set_, 1u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &me_curr, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, interp_set_, 2u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &in_mv, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, interp_set_, 3u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &out_interp, nullptr, nullptr},
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(interp_writes.size()), interp_writes.data(), 0u, nullptr);

    // PostFx set (binding 0 always reads interp_scene_ when smooth motion ran, updated per frame if needed;
    // default to curr_scene_ when smooth motion is Off)
    const VkImageView scene_in_view =
        (cfg_.smooth_motion != SmoothMotionMode::Off) ? interp_scene_.view : curr_scene_.view;
    const VkDescriptorImageInfo pf_scene{linear_sampler_, scene_in_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo pf_ui{linear_sampler_, ui_src_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo pf_b2{VK_NULL_HANDLE, scene_postfx_sdr_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pf_b3{VK_NULL_HANDLE, ui_aligned_sdr_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pf_b4{VK_NULL_HANDLE, final_sdr_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pf_b5{VK_NULL_HANDLE, final_hdr_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pf_b6{VK_NULL_HANDLE, qa_scene_postfx_hdr_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pf_b7{VK_NULL_HANDLE, qa_ui_hdr_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pf_b8{VK_NULL_HANDLE, qa_final_hdr_.view, VK_IMAGE_LAYOUT_GENERAL};

    const std::array<VkWriteDescriptorSet, 9> pf_writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 0u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &pf_scene, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 1u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &pf_ui, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 2u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pf_b2, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 3u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pf_b3, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 4u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pf_b4, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 5u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pf_b5, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 6u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pf_b6, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 7u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pf_b7, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set_, 8u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pf_b8, nullptr, nullptr},
    }};
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(pf_writes.size()), pf_writes.data(), 0u, nullptr);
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
    sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter    = VK_FILTER_LINEAR;
    sci.minFilter    = VK_FILTER_LINEAR;
    sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxAnisotropy = 1.0f;
    sci.maxLod       = 0.0f;
    if (vkCreateSampler(device_, &sci, nullptr, &linear_sampler_) != VK_SUCCESS) {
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

        if (me_pipe_ != VK_NULL_HANDLE)           vkDestroyPipeline(device_, me_pipe_, nullptr);
        if (interp_pipe_ != VK_NULL_HANDLE)       vkDestroyPipeline(device_, interp_pipe_, nullptr);
        if (postfx_pipe_ != VK_NULL_HANDLE)       vkDestroyPipeline(device_, postfx_pipe_, nullptr);
        if (me_pipe_layout_ != VK_NULL_HANDLE)    vkDestroyPipelineLayout(device_, me_pipe_layout_, nullptr);
        if (interp_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, interp_pipe_layout_, nullptr);
        if (postfx_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, postfx_pipe_layout_, nullptr);
        if (desc_pool_ != VK_NULL_HANDLE)         vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
        if (me_set_layout_ != VK_NULL_HANDLE)     vkDestroyDescriptorSetLayout(device_, me_set_layout_, nullptr);
        if (interp_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, interp_set_layout_, nullptr);
        if (postfx_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, postfx_set_layout_, nullptr);
        if (linear_sampler_ != VK_NULL_HANDLE)    vkDestroySampler(device_, linear_sampler_, nullptr);
        if (exec_fence_ != VK_NULL_HANDLE)        vkDestroyFence(device_, exec_fence_, nullptr);
        if (cmd_pool_ != VK_NULL_HANDLE)          vkDestroyCommandPool(device_, cmd_pool_, nullptr);
    }

    me_pipe_            = VK_NULL_HANDLE;
    interp_pipe_        = VK_NULL_HANDLE;
    postfx_pipe_        = VK_NULL_HANDLE;
    me_pipe_layout_     = VK_NULL_HANDLE;
    interp_pipe_layout_ = VK_NULL_HANDLE;
    postfx_pipe_layout_ = VK_NULL_HANDLE;
    desc_pool_          = VK_NULL_HANDLE;
    me_set_             = VK_NULL_HANDLE;
    interp_set_         = VK_NULL_HANDLE;
    postfx_set_         = VK_NULL_HANDLE;
    me_set_layout_      = VK_NULL_HANDLE;
    interp_set_layout_  = VK_NULL_HANDLE;
    postfx_set_layout_  = VK_NULL_HANDLE;
    linear_sampler_     = VK_NULL_HANDLE;
    exec_fence_         = VK_NULL_HANDLE;
    cmd_pool_           = VK_NULL_HANDLE;
    cmd_buf_            = VK_NULL_HANDLE;
    device_             = VK_NULL_HANDLE;
    phys_dev_           = VK_NULL_HANDLE;
    queue_              = VK_NULL_HANDLE;
    queue_mutex_        = nullptr;
    initialized_        = false;
    has_prev_scene_     = false;
    last_used_smooth_   = false;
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
    const bool smooth_changed = (cfg_.smooth_motion != smooth_motion);
    cfg_.hdr_mode          = hdr_mode;
    cfg_.paper_white_nits  = std::max(paper_white_nits, 10.0f);
    cfg_.peak_nits         = std::max(peak_nits, cfg_.paper_white_nits);
    cfg_.smooth_motion     = smooth_motion;
    cfg_.widescreen        = widescreen;
    cfg_.widescreen_aspect = widescreen_aspect;
    if (initialized_ && smooth_changed) {
        update_descriptor_sets();
    }
}

std::vector<std::string> VkFrameGraph::pass_order() const {
    if (cfg_.smooth_motion != SmoothMotionMode::Off) {
        return {"scene_render", "smooth_motion", "hdr_tonemap", "ui_compose"};
    }
    return {"scene_render", "hdr_tonemap", "ui_compose"};
}

// ============================================================================
// Frame Execution (Vulkan 1.3 Compute Frame Graph)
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

    const bool run_smooth = (cfg_.smooth_motion != SmoothMotionMode::Off);
    if (run_smooth != last_used_smooth_) {
        last_used_smooth_ = run_smooth;
        update_descriptor_sets();
    }

    if (vkResetFences(device_, 1u, &exec_fence_) != VK_SUCCESS) return false;
    if (vkResetCommandPool(device_, cmd_pool_, 0u) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) return false;

    // 1. Copy/Blit external curr_scene_img -> internal curr_scene_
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
    //    skip full-resolution idle clears since gs_postfx_hdr_ui.comp skips u_UiIn when pc.ui_w == 0)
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
    } else if (ui_src_.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        cmd_image_barrier2(cmd_buf_, ui_src_.image,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue zero{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(cmd_buf_, ui_src_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1u, &rng);
        cmd_image_barrier2(cmd_buf_, ui_src_.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        ui_src_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    // 3. Seed prev_scene_ from curr_scene_ on first frame so frame 0 has exact zero motion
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

    // Transition curr_scene_ -> SHADER_READ_ONLY_OPTIMAL for compute sampling
    cmd_image_barrier2(cmd_buf_, curr_scene_.image,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       curr_scene_.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    curr_scene_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    const uint32_t groups_x = (cfg_.scene_w + 7u) / 8u;
    const uint32_t groups_y = (cfg_.scene_h + 7u) / 8u;

    // 4. Optional Smooth Motion Pass (strictly on scene BEFORE hdr_tonemap and ui_compose!)
    if (run_smooth) {
        // 4a. Motion Estimation (8x8 block matching with zero-motion tie-break bias)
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

        // 4b. Bidirectional Motion-Compensated Interpolation with scene-cut fallback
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
        vkCmdDispatch(cmd_buf_, groups_x, groups_y, 1u);

        cmd_image_barrier2(cmd_buf_, interp_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        interp_scene_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    // 5. PostFX + HDR10/scRGB + Semantic Centered UI_2D Compose Pass
    auto prep_storage_out = [&](GpuImage& dst) {
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           dst.layout, VK_IMAGE_LAYOUT_GENERAL);
        dst.layout = VK_IMAGE_LAYOUT_GENERAL;
    };
    prep_storage_out(scene_postfx_sdr_);
    prep_storage_out(ui_aligned_sdr_);
    prep_storage_out(final_sdr_);
    prep_storage_out(final_hdr_);
    prep_storage_out(qa_scene_postfx_hdr_);
    prep_storage_out(qa_ui_hdr_);
    prep_storage_out(qa_final_hdr_);

    PostFxPushConstants ppc{};
    ppc.out_w            = cfg_.scene_w;
    ppc.out_h            = cfg_.scene_h;
    ppc.ui_w             = has_ui ? ui_w : 0u;
    ppc.ui_h             = has_ui ? ui_h : 0u;
    ppc.hdr_mode         = static_cast<uint32_t>(cfg_.hdr_mode);
    ppc.paper_white_nits = std::max(cfg_.paper_white_nits, 10.0f);
    ppc.peak_nits        = std::max(cfg_.peak_nits, ppc.paper_white_nits);
    ppc.ui_x_scale       = compute_ui_x_scale(cfg_.widescreen, cfg_.widescreen_aspect);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, postfx_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, postfx_pipe_layout_,
                            0u, 1u, &postfx_set_, 0u, nullptr);
    vkCmdPushConstants(cmd_buf_, postfx_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, sizeof(ppc), &ppc);
    vkCmdDispatch(cmd_buf_, groups_x, groups_y, 1u);

    // Transition final_sdr_ and final_hdr_ to TRANSFER_SRC_OPTIMAL for swapchain blit / readback
    auto finalize_present_out = [&](GpuImage& dst) {
        cmd_image_barrier2(cmd_buf_, dst.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        dst.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    };
    finalize_present_out(final_sdr_);
    finalize_present_out(final_hdr_);

    // 6. Advance motion history (curr_scene_ -> prev_scene_) when requested
    if (advance_history) {
        cmd_image_barrier2(cmd_buf_, curr_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           curr_scene_.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        curr_scene_.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        cmd_image_barrier2(cmd_buf_, prev_scene_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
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

    return vkWaitForFences(device_, 1u, &exec_fence_, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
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
    return readback_gpu_image(final_sdr_, 4u, out_rgba);
}

bool VkFrameGraph::readback_final_hdr_rgba16f(std::vector<uint16_t>& out_rgba16f) const {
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
