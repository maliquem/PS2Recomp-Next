// src/gs_vk/vk_gs_renderer.cpp
#include "gs_vk/vk_gs_renderer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>

#if PS2_HAS_VULKAN_HEADERS

namespace ps2::gs_vk {

namespace {

struct DrawPushConstants {
    VkDeviceAddress state_buf;
    float           upscale_factor;
    float           widescreen_aspect;
};
static_assert(sizeof(DrawPushConstants) == 16);

struct SwizzleUploadPC {
    uint32_t dbp;
    uint32_t dbw;
    uint32_t dpsm;
    uint32_t dsax;
    uint32_t dsay;
    uint32_t rrw;
    uint32_t rrh;
    uint32_t src_word_ofs;
};

struct UnswizzlePC {
    uint32_t tbp0;
    uint32_t tbw;
    uint32_t psm;
    uint32_t cbp;
    uint32_t cpsm;
    uint32_t csm;
    uint32_t csa;
    uint32_t tex_aem_ta;
    uint32_t width;
    uint32_t height;
};

VKAPI_ATTR VkBool32 VKAPI_CALL debug_messenger_cb(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data)
{
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        auto* renderer = static_cast<VkGsRenderer*>(user_data);
        if (renderer != nullptr) {
            renderer->increment_validation_error();
        }
        std::cerr << "[VK_VALIDATION ERROR] " << (data && data->pMessage ? data->pMessage : "") << "\n";
    } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
        std::cerr << "[VK_VALIDATION WARN] " << (data && data->pMessage ? data->pMessage : "") << "\n";
    }
    return VK_FALSE;
}

inline void cmd_image_barrier2(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2 src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2 dst_access,
    VkImageLayout old_layout,
    VkImageLayout new_layout) noexcept
{
    VkImageMemoryBarrier2 b{};
    b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask                    = src_stage;
    b.srcAccessMask                   = src_access;
    b.dstStageMask                    = dst_stage;
    b.dstAccessMask                   = dst_access;
    b.oldLayout                       = old_layout;
    b.newLayout                       = new_layout;
    b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.image                           = image;
    b.subresourceRange.aspectMask     = aspect;
    b.subresourceRange.baseMipLevel   = 0;
    b.subresourceRange.levelCount     = 1;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount     = 1;

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1u;
    dep.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

VkGsRenderer::~VkGsRenderer() {
    shutdown();
}

uint32_t VkGsRenderer::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VkGsRenderer::create_buffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags fallback,
    bool query_bda,
    RingBuffer& out) noexcept
{
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = usage | (query_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);

    uint32_t mem_idx = find_memory_type(req.memoryTypeBits, preferred);
    out.is_rebar     = (mem_idx != UINT32_MAX) &&
                       ((preferred & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
                        (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
    if (mem_idx == UINT32_MAX) {
        mem_idx = find_memory_type(req.memoryTypeBits, fallback);
    }
    if (mem_idx == UINT32_MAX) {
        destroy_buffer(out);
        return false;
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = query_bda ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0u;

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = query_bda ? &flags_info : nullptr;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;

    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        destroy_buffer(out);
        return false;
    }
    if (vkBindBufferMemory(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
        destroy_buffer(out);
        return false;
    }

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mp);
    if ((mp.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
        if (vkMapMemory(device_, out.memory, 0, size, 0, &out.mapped) != VK_SUCCESS) {
            destroy_buffer(out);
            return false;
        }
    }

    if (query_bda) {
        VkBufferDeviceAddressInfo bda_info{};
        bda_info.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda_info.buffer = out.buffer;
        out.bda         = vkGetBufferDeviceAddress(device_, &bda_info);
    }

    out.size = size;
    return true;
}

void VkGsRenderer::destroy_buffer(RingBuffer& b) noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    if (b.mapped != nullptr && b.memory != VK_NULL_HANDLE) {
        vkUnmapMemory(device_, b.memory);
        b.mapped = nullptr;
    }
    if (b.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, b.buffer, nullptr);
        b.buffer = VK_NULL_HANDLE;
    }
    if (b.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, b.memory, nullptr);
        b.memory = VK_NULL_HANDLE;
    }
    b.bda  = 0;
    b.size = 0;
}

VkShaderModule VkGsRenderer::load_shader_module(const std::string& path) const noexcept {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[VkGsRenderer] Failed to open SPIR-V shader: " << path << "\n";
        return VK_NULL_HANDLE;
    }
    const std::streamsize sz = file.tellg();
    if (sz <= 0 || (sz % 4) != 0) return VK_NULL_HANDLE;

    std::vector<uint32_t> code(static_cast<std::size_t>(sz) / 4u);
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(code.data()), sz);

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

bool VkGsRenderer::init(const VkGsRendererConfig& cfg) {
    cfg_               = cfg;
    validation_errors_ = 0;
    if (cfg_.shader_dir.empty()) {
#ifdef PS2_SHADER_BIN_DIR
        cfg_.shader_dir = PS2_SHADER_BIN_DIR;
#else
        cfg_.shader_dir = "shaders";
#endif
    }

    // 1) Instance Vulkan 1.3 (+ opcional VK_LAYER_KHRONOS_validation)
    VkApplicationInfo app{};
    app.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName   = "ps2_recomp_engine";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName        = "ps2_gs_vk";
    app.engineVersion      = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion         = VK_API_VERSION_1_3;

    std::vector<const char*> layers;
    std::vector<const char*> inst_exts;
    if (cfg_.enable_validation) {
        uint32_t layer_cnt = 0;
        vkEnumerateInstanceLayerProperties(&layer_cnt, nullptr);
        std::vector<VkLayerProperties> avail(layer_cnt);
        vkEnumerateInstanceLayerProperties(&layer_cnt, avail.data());
        for (const auto& lp : avail) {
            if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
                break;
            }
        }
    }

    VkInstanceCreateInfo ici{};
    ici.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo        = &app;
    ici.enabledLayerCount       = static_cast<uint32_t>(layers.size());
    ici.ppEnabledLayerNames     = layers.data();
    ici.enabledExtensionCount   = static_cast<uint32_t>(inst_exts.size());
    ici.ppEnabledExtensionNames = inst_exts.data();

    if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        return false;
    }

    if (!layers.empty()) {
        auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (create_fn != nullptr) {
            VkDebugUtilsMessengerCreateInfoEXT dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            dci.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            dci.messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            dci.pfnUserCallback = debug_messenger_cb;
            dci.pUserData       = this;
            create_fn(instance_, &dci, nullptr, &debug_msg_);
        }
    }

    // 2) Seleciona PhysicalDevice Vulkan 1.3 (preferindo GPU discreta com VK_EXT_fragment_shader_interlock)
    uint32_t dev_cnt = 0;
    vkEnumeratePhysicalDevices(instance_, &dev_cnt, nullptr);
    if (dev_cnt == 0u) {
        shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_cnt);
    vkEnumeratePhysicalDevices(instance_, &dev_cnt, devs.data());

    int best_score = -1;
    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        uint32_t ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, exts.data());
        bool has_interlock = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME) == 0) {
                has_interlock = true;
                break;
            }
        }

        int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 100 : 10) +
                    (has_interlock ? 50 : 0);
        if (score > best_score) {
            best_score           = score;
            phys_dev_            = pd;
            interlock_supported_ = has_interlock;
        }
    }
    if (phys_dev_ == VK_NULL_HANDLE) {
        shutdown();
        return false;
    }

    // 3) Queue Graphics + Compute + Transfer
    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_cnt, qfs.data());
    queue_family_ = UINT32_MAX;
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            queue_family_ = i;
            break;
        }
    }
    if (queue_family_ == UINT32_MAX) {
        shutdown();
        return false;
    }

    // 4) Device Vulkan 1.3 com Dynamic Rendering, Timeline Semaphore, BDA, Descriptor Indexing, Sync2 e Interlock
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock_feat{};
    interlock_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT;
    interlock_feat.fragmentShaderPixelInterlock = VK_TRUE;

    VkPhysicalDeviceVulkan13Features vk13{};
    vk13.sType                          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.pNext                          = interlock_supported_ ? static_cast<void*>(&interlock_feat) : nullptr;
    vk13.dynamicRendering               = VK_TRUE;
    vk13.synchronization2               = VK_TRUE;
    vk13.shaderDemoteToHelperInvocation = VK_TRUE;
    vk13.maintenance4                   = VK_TRUE;

    VkPhysicalDeviceVulkan12Features vk12{};
    vk12.sType                                         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12.pNext                                         = &vk13;
    vk12.timelineSemaphore                             = VK_TRUE;
    vk12.bufferDeviceAddress                           = VK_TRUE;
    vk12.scalarBlockLayout                             = VK_TRUE;
    vk12.descriptorIndexing                            = VK_TRUE;
    vk12.shaderSampledImageArrayNonUniformIndexing     = VK_TRUE;
    vk12.descriptorBindingPartiallyBound               = VK_TRUE;
    vk12.descriptorBindingSampledImageUpdateAfterBind  = VK_TRUE;
    vk12.descriptorBindingUpdateUnusedWhilePending     = VK_TRUE;
    vk12.runtimeDescriptorArray                        = VK_TRUE;

    VkPhysicalDeviceVulkan11Features vk11{};
    vk11.sType                = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vk11.pNext                = &vk12;
    vk11.shaderDrawParameters = VK_TRUE;

    VkPhysicalDeviceFeatures core_feats{};
    core_feats.fragmentStoresAndAtomics  = VK_TRUE;
    core_feats.multiDrawIndirect         = VK_TRUE;
    core_feats.drawIndirectFirstInstance = VK_TRUE;

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount       = 1u;
    qci.pQueuePriorities = &q_prio;

    std::vector<const char*> dev_exts;
    if (interlock_supported_) {
        dev_exts.push_back(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME);
    }

    VkDeviceCreateInfo dci{};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &vk11;
    dci.queueCreateInfoCount    = 1u;
    dci.pQueueCreateInfos       = &qci;
    dci.enabledExtensionCount   = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    dci.pEnabledFeatures        = &core_feats;

    if (vkCreateDevice(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) {
        shutdown();
        return false;
    }
    vkGetDeviceQueue(device_, queue_family_, 0u, &queue_);

    // 5) Command Pool + Command Buffer + Timeline Semaphore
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

    VkSemaphoreTypeCreateInfo sem_type{};
    sem_type.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    sem_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    sem_type.initialValue  = 0u;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &sem_type;
    if (vkCreateSemaphore(device_, &sci, nullptr, &timeline_sem_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    // 6) VRAM canônica de 4 MiB + Staging + Resizable BAR Ring Buffers
    constexpr VkMemoryPropertyFlags kRebar =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (!create_buffer(4u * 1024u * 1024u,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, kHostCoherent, false, vram_ssbo_) ||
        !create_buffer(4u * 1024u * 1024u,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       kHostCoherent, kHostCoherent, false, upload_staging_) ||
        !create_buffer(4u * 1024u * 1024u, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kRebar, kHostCoherent, false, vb_ring_) ||
        !create_buffer(2u * 1024u * 1024u, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,  kRebar, kHostCoherent, false, ib_ring_) ||
        !create_buffer(1u * 1024u * 1024u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kRebar, kHostCoherent, true, state_bda_ring_) ||
        !create_buffer(512u * 1024u, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, kRebar, kHostCoherent, false, indirect_ring_)) {
        shutdown();
        return false;
    }

    if (!bindless_.init(device_) || !create_targets() || !create_pipelines()) {
        shutdown();
        return false;
    }

    return true;
}

bool VkGsRenderer::create_targets() noexcept {
    // Cor compartilhada entre Fast-Path (R8G8B8A8_UNORM) e Interlock-Path (R32_UINT via MUTABLE_FORMAT)
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags         = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent        = {cfg_.fb_width, cfg_.fb_height, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device_, &ici, nullptr, &color_img_) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, color_img_, &req);
    uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &color_mem_) != VK_SUCCESS) return false;
    vkBindImageMemory(device_, color_img_, color_mem_, 0);

    VkImageViewCreateInfo ivci{};
    ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image                           = color_img_;
    ivci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format                          = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount     = 1u;
    ivci.subresourceRange.layerCount     = 1u;
    if (vkCreateImageView(device_, &ivci, nullptr, &color_view_unorm_) != VK_SUCCESS) return false;

    ivci.format = VK_FORMAT_R32_UINT;
    if (vkCreateImageView(device_, &ivci, nullptr, &color_view_r32ui_) != VK_SUCCESS) return false;

    // Depth R32_UINT para Interlock (u_DepthZB)
    ici.flags  = 0;
    ici.format = VK_FORMAT_R32_UINT;
    ici.usage  = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(device_, &ici, nullptr, &depth_img_) != VK_SUCCESS) return false;
    vkGetImageMemoryRequirements(device_, depth_img_, &req);
    m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mai   = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &depth_mem_) != VK_SUCCESS) return false;
    vkBindImageMemory(device_, depth_img_, depth_mem_, 0);

    ivci.image  = depth_img_;
    ivci.format = VK_FORMAT_R32_UINT;
    if (vkCreateImageView(device_, &ivci, nullptr, &depth_view_r32ui_) != VK_SUCCESS) return false;

    // Depth D32_SFLOAT para Fast-Path Hardware Early-Z
    ici.format = VK_FORMAT_D32_SFLOAT;
    ici.usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(device_, &ici, nullptr, &fast_depth_img_) != VK_SUCCESS) return false;
    vkGetImageMemoryRequirements(device_, fast_depth_img_, &req);
    m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mai   = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &fast_depth_mem_) != VK_SUCCESS) return false;
    vkBindImageMemory(device_, fast_depth_img_, fast_depth_mem_, 0);

    ivci.image                       = fast_depth_img_;
    ivci.format                      = VK_FORMAT_D32_SFLOAT;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (vkCreateImageView(device_, &ivci, nullptr, &fast_depth_view_) != VK_SUCCESS) return false;

    // Descriptor Set 1 (u_ColorFB, u_DepthZB) para gs_interlock_rov.frag
    VkDescriptorSetLayoutBinding rov_b[2]{};
    rov_b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    rov_b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, rov_b};
    if (vkCreateDescriptorSetLayout(device_, &dlci, nullptr, &rov_set_layout_) != VK_SUCCESS) return false;

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1u, 1u, &dps};
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &rov_pool_) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, rov_pool_, 1u, &rov_set_layout_};
    if (vkAllocateDescriptorSets(device_, &dsai, &rov_set_) != VK_SUCCESS) return false;

    VkDescriptorImageInfo img_infos[2]{
        {VK_NULL_HANDLE, color_view_r32ui_, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, depth_view_r32ui_, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = rov_set_;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo      = &img_infos[i];
    }
    vkUpdateDescriptorSets(device_, 2u, writes, 0u, nullptr);

    // Compute Descriptor Set Layouts: Upload (2 SSBOs) e Unswizzle (1 SSBO + 1 Storage Image)
    VkDescriptorSetLayoutBinding comp_b[2]{};
    comp_b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    comp_b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo clci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, comp_b};
    if (vkCreateDescriptorSetLayout(device_, &clci, nullptr, &compute_set_layout_) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding unswz_b[2]{};
    unswz_b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    unswz_b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ulci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, unswz_b};
    if (vkCreateDescriptorSetLayout(device_, &ulci, nullptr, &unswizzle_set_layout_) != VK_SUCCESS) return false;

    VkDescriptorPoolSize c_sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  2u},
    };
    VkDescriptorPoolCreateInfo c_pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2u, 2u, c_sizes};
    if (vkCreateDescriptorPool(device_, &c_pci, nullptr, &compute_pool_) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo u_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, compute_pool_, 1u, &compute_set_layout_};
    if (vkAllocateDescriptorSets(device_, &u_ai, &upload_set_) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo unswz_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, compute_pool_, 1u, &unswizzle_set_layout_};
    if (vkAllocateDescriptorSets(device_, &unswz_ai, &unswizzle_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo buf_infos[2]{
        {upload_staging_.buffer, 0, upload_staging_.size},
        {vram_ssbo_.buffer,      0, vram_ssbo_.size},
    };
    VkWriteDescriptorSet c_writes[3]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        c_writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        c_writes[i].dstSet          = upload_set_;
        c_writes[i].dstBinding      = i;
        c_writes[i].descriptorCount = 1u;
        c_writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        c_writes[i].pBufferInfo     = &buf_infos[i];
    }
    c_writes[2].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    c_writes[2].dstSet          = unswizzle_set_;
    c_writes[2].dstBinding      = 0u;
    c_writes[2].descriptorCount = 1u;
    c_writes[2].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    c_writes[2].pBufferInfo     = &buf_infos[1];
    vkUpdateDescriptorSets(device_, 3u, c_writes, 0u, nullptr);

    return true;
}

bool VkGsRenderer::create_pipelines() noexcept {
    // 1) Graphics Pipeline Layout: Set 0 (Bindless) + Set 1 (ROV targets) + Push Constants (16 B)
    VkDescriptorSetLayout set_layouts[2]{bindless_.layout(), rov_set_layout_};
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(DrawPushConstants)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 2u;
    plci.pSetLayouts            = set_layouts;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges    = &pcr;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &gfx_pipe_layout_) != VK_SUCCESS) return false;

    VkShaderModule vert_mod      = load_shader_module(cfg_.shader_dir + "/gs_uber.vert.spv");
    VkShaderModule fast_frag_mod = load_shader_module(cfg_.shader_dir + "/gs_fast.frag.spv");
    VkShaderModule rov_frag_mod  = load_shader_module(cfg_.shader_dir + "/gs_interlock_rov.frag.spv");
    if (vert_mod == VK_NULL_HANDLE || fast_frag_mod == VK_NULL_HANDLE) return false;

    // Vertex Input para GsVertexHighRes (32 bytes)
    VkVertexInputBindingDescription vbind{0u, sizeof(GsVertexHighRes), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[6]{
        {0u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GsVertexHighRes, pos_xy)},
        {1u, 0u, VK_FORMAT_R32_SFLOAT,    offsetof(GsVertexHighRes, pos_z)},
        {2u, 0u, VK_FORMAT_R32_SFLOAT,    offsetof(GsVertexHighRes, q)},
        {3u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GsVertexHighRes, st)},
        {4u, 0u, VK_FORMAT_R32_UINT,      offsetof(GsVertexHighRes, rgba)},
        {5u, 0u, VK_FORMAT_R32_UINT,      offsetof(GsVertexHighRes, fog_flags)},
    };
    VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1u, &vbind, 6u, vattrs};
    VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1u, nullptr, 1u, nullptr};

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkDynamicState dyn_states[2]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2u, dyn_states};

    // Fast-Path Graphics Pipeline (Dynamic Rendering: R8G8B8A8_UNORM + D32_SFLOAT)
    {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fast_frag_mod, "main", nullptr};

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1u;
        cb.pAttachments    = &cba;

        VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo rend{};
        rend.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rend.colorAttachmentCount    = 1u;
        rend.pColorAttachmentFormats = &color_fmt;
        rend.depthAttachmentFormat   = VK_FORMAT_D32_SFLOAT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext               = &rend;
        gpci.stageCount          = 2u;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vis;
        gpci.pInputAssemblyState = &ias;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.pDynamicState       = &dyn;
        gpci.layout              = gfx_pipe_layout_;

        if (vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1u, &gpci, nullptr, &fast_pipeline_) != VK_SUCCESS) {
            vkDestroyShaderModule(device_, vert_mod, nullptr);
            vkDestroyShaderModule(device_, fast_frag_mod, nullptr);
            if (rov_frag_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, rov_frag_mod, nullptr);
            return false;
        }
    }

    // Interlock-Path (ROV) Graphics Pipeline (sem color/depth attachment; escreve em u_ColorFB/u_DepthZB sob pixel_interlock_ordered)
    if (interlock_supported_ && rov_frag_mod != VK_NULL_HANDLE) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, rov_frag_mod, "main", nullptr};

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 0u;

        VkPipelineRenderingCreateInfo rend{};
        rend.sType                = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rend.colorAttachmentCount = 0u;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext               = &rend;
        gpci.stageCount          = 2u;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vis;
        gpci.pInputAssemblyState = &ias;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.pDynamicState       = &dyn;
        gpci.layout              = gfx_pipe_layout_;

        if (vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1u, &gpci, nullptr, &interlock_pipeline_) != VK_SUCCESS) {
            vkDestroyShaderModule(device_, vert_mod, nullptr);
            vkDestroyShaderModule(device_, fast_frag_mod, nullptr);
            vkDestroyShaderModule(device_, rov_frag_mod, nullptr);
            return false;
        }
    }

    vkDestroyShaderModule(device_, vert_mod, nullptr);
    vkDestroyShaderModule(device_, fast_frag_mod, nullptr);
    if (rov_frag_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, rov_frag_mod, nullptr);

    // 2) Compute Pipelines em cache: gs_swizzle_upload.comp.spv e gs_unswizzle_clut.comp.spv
    VkShaderModule swz_mod = load_shader_module(cfg_.shader_dir + "/gs_swizzle_upload.comp.spv");
    if (swz_mod != VK_NULL_HANDLE) {
        VkPushConstantRange spcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SwizzleUploadPC)};
        VkPipelineLayoutCreateInfo splci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &compute_set_layout_, 1u, &spcr};
        if (vkCreatePipelineLayout(device_, &splci, nullptr, &swizzle_pipe_layout_) == VK_SUCCESS) {
            VkComputePipelineCreateInfo cpci{};
            cpci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, swz_mod, "main", nullptr};
            cpci.layout = swizzle_pipe_layout_;
            vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1u, &cpci, nullptr, &swizzle_upload_pipe_);
        }
        vkDestroyShaderModule(device_, swz_mod, nullptr);
    }

    VkShaderModule unswz_mod = load_shader_module(cfg_.shader_dir + "/gs_unswizzle_clut.comp.spv");
    if (unswz_mod != VK_NULL_HANDLE) {
        VkPushConstantRange upcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(UnswizzlePC)};
        VkPipelineLayoutCreateInfo uplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &unswizzle_set_layout_, 1u, &upcr};
        if (vkCreatePipelineLayout(device_, &uplci, nullptr, &unswizzle_pipe_layout_) == VK_SUCCESS) {
            VkComputePipelineCreateInfo cpci{};
            cpci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, unswz_mod, "main", nullptr};
            cpci.layout = unswizzle_pipe_layout_;
            vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1u, &cpci, nullptr, &unswizzle_clut_pipe_);
        }
        vkDestroyShaderModule(device_, unswz_mod, nullptr);
    }

    return true;
}

void VkGsRenderer::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (unswizzle_clut_pipe_ != VK_NULL_HANDLE)   vkDestroyPipeline(device_, unswizzle_clut_pipe_, nullptr);
        if (unswizzle_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, unswizzle_pipe_layout_, nullptr);
        if (swizzle_upload_pipe_ != VK_NULL_HANDLE)   vkDestroyPipeline(device_, swizzle_upload_pipe_, nullptr);
        if (swizzle_pipe_layout_ != VK_NULL_HANDLE)   vkDestroyPipelineLayout(device_, swizzle_pipe_layout_, nullptr);
        if (interlock_pipeline_ != VK_NULL_HANDLE)    vkDestroyPipeline(device_, interlock_pipeline_, nullptr);
        if (fast_pipeline_ != VK_NULL_HANDLE)         vkDestroyPipeline(device_, fast_pipeline_, nullptr);
        if (gfx_pipe_layout_ != VK_NULL_HANDLE)       vkDestroyPipelineLayout(device_, gfx_pipe_layout_, nullptr);

        if (compute_pool_ != VK_NULL_HANDLE)         vkDestroyDescriptorPool(device_, compute_pool_, nullptr);
        if (unswizzle_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, unswizzle_set_layout_, nullptr);
        if (compute_set_layout_ != VK_NULL_HANDLE)   vkDestroyDescriptorSetLayout(device_, compute_set_layout_, nullptr);
        if (rov_pool_ != VK_NULL_HANDLE)           vkDestroyDescriptorPool(device_, rov_pool_, nullptr);
        if (rov_set_layout_ != VK_NULL_HANDLE)     vkDestroyDescriptorSetLayout(device_, rov_set_layout_, nullptr);
        bindless_.destroy();

        if (fast_depth_view_ != VK_NULL_HANDLE)  vkDestroyImageView(device_, fast_depth_view_, nullptr);
        if (fast_depth_img_ != VK_NULL_HANDLE)   vkDestroyImage(device_, fast_depth_img_, nullptr);
        if (fast_depth_mem_ != VK_NULL_HANDLE)   vkFreeMemory(device_, fast_depth_mem_, nullptr);
        if (depth_view_r32ui_ != VK_NULL_HANDLE) vkDestroyImageView(device_, depth_view_r32ui_, nullptr);
        if (depth_img_ != VK_NULL_HANDLE)        vkDestroyImage(device_, depth_img_, nullptr);
        if (depth_mem_ != VK_NULL_HANDLE)        vkFreeMemory(device_, depth_mem_, nullptr);
        if (color_view_r32ui_ != VK_NULL_HANDLE) vkDestroyImageView(device_, color_view_r32ui_, nullptr);
        if (color_view_unorm_ != VK_NULL_HANDLE) vkDestroyImageView(device_, color_view_unorm_, nullptr);
        if (color_img_ != VK_NULL_HANDLE)        vkDestroyImage(device_, color_img_, nullptr);
        if (color_mem_ != VK_NULL_HANDLE)        vkFreeMemory(device_, color_mem_, nullptr);

        destroy_buffer(indirect_ring_);
        destroy_buffer(state_bda_ring_);
        destroy_buffer(ib_ring_);
        destroy_buffer(vb_ring_);
        destroy_buffer(upload_staging_);
        destroy_buffer(vram_ssbo_);

        if (timeline_sem_ != VK_NULL_HANDLE) vkDestroySemaphore(device_, timeline_sem_, nullptr);
        if (cmd_pool_ != VK_NULL_HANDLE)     vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE) {
        if (debug_msg_ != VK_NULL_HANDLE) {
            auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy_fn != nullptr) destroy_fn(instance_, debug_msg_, nullptr);
            debug_msg_ = VK_NULL_HANDLE;
        }
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }

    unswizzle_clut_pipe_ = swizzle_upload_pipe_ = interlock_pipeline_ = fast_pipeline_ = VK_NULL_HANDLE;
    unswizzle_pipe_layout_ = swizzle_pipe_layout_ = gfx_pipe_layout_ = VK_NULL_HANDLE;
    compute_pool_ = rov_pool_ = VK_NULL_HANDLE;
    unswizzle_set_layout_ = compute_set_layout_ = rov_set_layout_ = VK_NULL_HANDLE;
    upload_set_ = unswizzle_set_ = rov_set_ = VK_NULL_HANDLE;
    fast_depth_view_ = depth_view_r32ui_ = color_view_r32ui_ = color_view_unorm_ = VK_NULL_HANDLE;
    fast_depth_img_ = depth_img_ = color_img_ = VK_NULL_HANDLE;
    fast_depth_mem_ = depth_mem_ = color_mem_ = VK_NULL_HANDLE;
    timeline_sem_ = VK_NULL_HANDLE;
    cmd_pool_ = VK_NULL_HANDLE;
}

bool VkGsRenderer::dispatch_hle_postfx(const ps2::gif::HlePostProcessDesc& desc) noexcept {
    if (hle_postfx_ == nullptr) return false;
    return hle_postfx_->execute(desc);
}

bool VkGsRenderer::clear_targets(uint32_t clear_rgba_u32, uint32_t clear_depth_u32) {
    if (device_ == VK_NULL_HANDLE) return false;
    const std::size_t px_count = static_cast<std::size_t>(cfg_.fb_width) * cfg_.fb_height;
    const VkDeviceSize bytes   = px_count * sizeof(uint32_t);
    if (bytes * 2u > upload_staging_.size) return false;

    auto* staging_u32 = static_cast<uint32_t*>(upload_staging_.mapped);
    std::fill_n(staging_u32, px_count, clear_rgba_u32);
    std::fill_n(staging_u32 + px_count, px_count, clear_depth_u32);

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    region.imageExtent      = {cfg_.fb_width, cfg_.fb_height, 1u};
    vkCmdCopyBufferToImage(cmd_buf_, upload_staging_.buffer, color_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

    region.bufferOffset = bytes;
    vkCmdCopyBufferToImage(cmd_buf_, upload_staging_.buffer, depth_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

    cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

    // Inicializa fast_depth_img_ (D32_SFLOAT) com o mesmo valor inicial de u_DepthZB
    cmd_image_barrier2(cmd_buf_, fast_depth_img_, VK_IMAGE_ASPECT_DEPTH_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearDepthStencilValue clear_z{std::clamp(static_cast<float>(clear_depth_u32) * (1.0f / 16777215.0f), 0.0f, 1.0f), 0u};
    VkImageSubresourceRange z_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    vkCmdClearDepthStencilImage(cmd_buf_, fast_depth_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear_z, 1u, &z_range);
    cmd_image_barrier2(cmd_buf_, fast_depth_img_, VK_IMAGE_ASPECT_DEPTH_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    fast_depth_dirty_ = false;

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;

    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    return vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS;
}

bool VkGsRenderer::upload_vram_swizzled(
    uint32_t dbp, uint32_t dbw, uint32_t dpsm,
    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
    const void* src_bytes, std::size_t byte_len)
{
    if (device_ == VK_NULL_HANDLE || swizzle_upload_pipe_ == VK_NULL_HANDLE) return false;
    if (byte_len > upload_staging_.size) return false;
    std::memcpy(upload_staging_.mapped, src_bytes, byte_len);

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_upload_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_pipe_layout_, 0u, 1u, &upload_set_, 0u, nullptr);

    SwizzleUploadPC pc{dbp, dbw, dpsm, dsax, dsay, rrw, rrh, 0u};
    vkCmdPushConstants(cmd_buf_, swizzle_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd_buf_, (rrw + 7u) / 8u, (rrh + 7u) / 8u, 1u);

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;

    vram_tracker_.mark_dma_upload(ps2::gs::VramBlockTracker::compute_surface_range(dbp, dbw, dpsm, rrw, rrh));

    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    return vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS;
}

bool VkGsRenderer::unswizzle_vram_to_rgba8(
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t tex_aem_ta, uint32_t width, uint32_t height,
    std::vector<uint32_t>& out_rgba_u32)
{
    if (device_ == VK_NULL_HANDLE || unswizzle_clut_pipe_ == VK_NULL_HANDLE || width == 0u || height == 0u) return false;

    // Usa o pipeline/layout/descriptor set em cache (sem recarregar SPIR-V nem recriar VkPipeline por chamada)
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent        = {width, height, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage tmp_img = VK_NULL_HANDLE;
    VkDeviceMemory tmp_mem = VK_NULL_HANDLE;
    VkImageView tmp_view = VK_NULL_HANDLE;
    if (vkCreateImage(device_, &ici, nullptr, &tmp_img) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, tmp_img, &req);
    uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &tmp_mem) != VK_SUCCESS) {
        vkDestroyImage(device_, tmp_img, nullptr);
        return false;
    }
    vkBindImageMemory(device_, tmp_img, tmp_mem, 0);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, tmp_img,
                               VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    vkCreateImageView(device_, &ivci, nullptr, &tmp_view);

    VkDescriptorImageInfo ii{VK_NULL_HANDLE, tmp_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, unswizzle_set_, 1u, 0u, 1u,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii, nullptr, nullptr};
    vkUpdateDescriptorSets(device_, 1u, &ws, 0u, nullptr);

    bool ok = false;
    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    cmd_image_barrier2(cmd_buf_, tmp_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, unswizzle_clut_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, unswizzle_pipe_layout_, 0u, 1u, &unswizzle_set_, 0u, nullptr);
    UnswizzlePC pc{tbp0, tbw, psm, cbp, cpsm, csm, csa, tex_aem_ta, width, height};
    vkCmdPushConstants(cmd_buf_, unswizzle_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd_buf_, (width + 7u) / 8u, (height + 7u) / 8u, 1u);

    cmd_image_barrier2(cmd_buf_, tmp_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    reg.imageExtent      = {width, height, 1u};
    vkCmdCopyImageToBuffer(cmd_buf_, tmp_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload_staging_.buffer, 1u, &reg);
    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS) {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
        if (vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS) {
            out_rgba_u32.resize(static_cast<std::size_t>(width) * height);
            std::memcpy(out_rgba_u32.data(), upload_staging_.mapped, out_rgba_u32.size() * sizeof(uint32_t));
            ok = true;
        }
    }

    vkDestroyImageView(device_, tmp_view, nullptr);
    vkDestroyImage(device_, tmp_img, nullptr);
    vkFreeMemory(device_, tmp_mem, nullptr);
    return ok;
}

void VkGsRenderer::begin_batch() noexcept {
    assembler_.clear();
    states_.clear();
    batches_.clear();
}

void VkGsRenderer::submit_sprite(
    const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1,
    float xyoff_x, float xyoff_y, uint32_t tex_id, uint32_t sampler_id, uint32_t recomp_tag)
{
    const uint32_t first_idx = static_cast<uint32_t>(assembler_.indices.size());
    assembler_.append_sprite(v0, v1);
    const uint32_t idx_count = static_cast<uint32_t>(assembler_.indices.size()) - first_idx;

    const bool needs_interlock =
        (requires_interlock_pipeline(regs) || regs.abe_enabled || !regs.zte_enabled ||
         regs.ztst != 2u || regs.zmsk || regs.fb_mask != 0u) && interlock_supported_;
    const GsPrimitiveState st  = regs.to_primitive_state(
        xyoff_x, xyoff_y, cfg_.fb_width, cfg_.fb_height, 1u, 1u, tex_id, sampler_id, recomp_tag);

    if (batches_.empty() || batches_.back().interlock != needs_interlock) {
        batches_.push_back(SubBatch{needs_interlock, {}});
    }

    uint32_t state_idx = 0;
    if (!states_.empty() && states_.back() == st) {
        state_idx = static_cast<uint32_t>(states_.size() - 1u);
        auto& cmds = batches_.back().cmds;
        if (!cmds.empty() && cmds.back().first_index + cmds.back().index_count == first_idx &&
            cmds.back().first_instance == state_idx) {
            cmds.back().index_count += idx_count;
            return;
        }
    } else {
        state_idx = static_cast<uint32_t>(states_.size());
        states_.push_back(st);
    }

    batches_.back().cmds.push_back(GsIndirectDrawCmd{idx_count, 1u, first_idx, 0, state_idx});
}

void VkGsRenderer::submit_triangle(
    const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1, const GsVertexHighRes& v2,
    float xyoff_x, float xyoff_y, uint32_t tex_id, uint32_t sampler_id, uint32_t recomp_tag)
{
    const uint32_t first_idx = static_cast<uint32_t>(assembler_.indices.size());
    assembler_.append_triangle(v0, v1, v2);
    const uint32_t idx_count = static_cast<uint32_t>(assembler_.indices.size()) - first_idx;

    const bool needs_interlock =
        (requires_interlock_pipeline(regs) || regs.abe_enabled || !regs.zte_enabled ||
         regs.ztst != 2u || regs.zmsk || regs.fb_mask != 0u) && interlock_supported_;
    const GsPrimitiveState st  = regs.to_primitive_state(
        xyoff_x, xyoff_y, cfg_.fb_width, cfg_.fb_height, 1u, 1u, tex_id, sampler_id, recomp_tag);

    if (batches_.empty() || batches_.back().interlock != needs_interlock) {
        batches_.push_back(SubBatch{needs_interlock, {}});
    }

    uint32_t state_idx = 0;
    if (!states_.empty() && states_.back() == st) {
        state_idx = static_cast<uint32_t>(states_.size() - 1u);
        auto& cmds = batches_.back().cmds;
        if (!cmds.empty() && cmds.back().first_index + cmds.back().index_count == first_idx &&
            cmds.back().first_instance == state_idx) {
            cmds.back().index_count += idx_count;
            return;
        }
    } else {
        state_idx = static_cast<uint32_t>(states_.size());
        states_.push_back(st);
    }

    batches_.back().cmds.push_back(GsIndirectDrawCmd{idx_count, 1u, first_idx, 0, state_idx});
}

bool VkGsRenderer::flush_and_wait() {
    if (device_ == VK_NULL_HANDLE || batches_.empty()) return true;

    const std::size_t vb_bytes = assembler_.vertices.size() * sizeof(GsVertexHighRes);
    const std::size_t ib_bytes = assembler_.indices.size() * sizeof(uint32_t);
    const std::size_t st_bytes = states_.size() * sizeof(GsPrimitiveState);
    if (vb_bytes > vb_ring_.size || ib_bytes > ib_ring_.size || st_bytes > state_bda_ring_.size) {
        return false;
    }

    std::memcpy(vb_ring_.mapped, assembler_.vertices.data(), vb_bytes);
    std::memcpy(ib_ring_.mapped, assembler_.indices.data(), ib_bytes);
    std::memcpy(state_bda_ring_.mapped, states_.data(), st_bytes);

    // Empacota todos os comandos indiretos no indirect_ring_
    std::vector<VkDrawIndexedIndirectCommand> flat_cmds;
    std::vector<std::pair<uint32_t, uint32_t>> batch_ranges;
    for (const auto& b : batches_) {
        const uint32_t start = static_cast<uint32_t>(flat_cmds.size());
        for (const auto& c : b.cmds) {
            flat_cmds.push_back(VkDrawIndexedIndirectCommand{
                c.index_count, c.instance_count, c.first_index, c.vertex_offset, c.first_instance});
        }
        batch_ranges.emplace_back(start, static_cast<uint32_t>(b.cmds.size()));
    }
    const std::size_t ind_bytes = flat_cmds.size() * sizeof(VkDrawIndexedIndirectCommand);
    if (ind_bytes > indirect_ring_.size) return false;
    std::memcpy(indirect_ring_.mapped, flat_cmds.data(), ind_bytes);

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    VkDescriptorSet sets[2]{bindless_.set(), rov_set_};
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe_layout_, 0u, 2u, sets, 0u, nullptr);

    VkDeviceSize vb_ofs = 0;
    vkCmdBindVertexBuffers(cmd_buf_, 0u, 1u, &vb_ring_.buffer, &vb_ofs);
    vkCmdBindIndexBuffer(cmd_buf_, ib_ring_.buffer, 0u, VK_INDEX_TYPE_UINT32);

    DrawPushConstants pc{state_bda_ring_.bda, cfg_.upscale_factor, cfg_.widescreen_aspect};
    vkCmdPushConstants(cmd_buf_, gfx_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(pc), &pc);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(cfg_.fb_width), static_cast<float>(cfg_.fb_height), 0.0f, 1.0f};
    VkRect2D   sc{{0, 0}, {cfg_.fb_width, cfg_.fb_height}};

    for (std::size_t bi = 0; bi < batches_.size(); ++bi) {
        const bool is_rov = batches_[bi].interlock;
        const auto [start_cmd, count_cmd] = batch_ranges[bi];

        if (is_rov && interlock_pipeline_ != VK_NULL_HANDLE) {
            // Dynamic Rendering sem attachments: rasterizador invoca gs_interlock_rov.frag sobre u_ColorFB/u_DepthZB
            VkRenderingInfo ri{};
            ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea           = sc;
            ri.layerCount           = 1u;
            ri.colorAttachmentCount = 0u;

            vkCmdBeginRendering(cmd_buf_, &ri);
            vkCmdSetViewport(cmd_buf_, 0u, 1u, &vp);
            vkCmdSetScissor(cmd_buf_, 0u, 1u, &sc);
            vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_GRAPHICS, interlock_pipeline_);
            vkCmdDrawIndexedIndirect(cmd_buf_, indirect_ring_.buffer,
                                     static_cast<VkDeviceSize>(start_cmd) * sizeof(VkDrawIndexedIndirectCommand),
                                     count_cmd, sizeof(VkDrawIndexedIndirectCommand));
            vkCmdEndRendering(cmd_buf_);

            cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
            cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
            fast_depth_dirty_ = true;
        } else {
            // Fast-Path Dynamic Rendering com Color Attachment + Hardware Early-Z sincronizado com u_DepthZB
            if (fast_depth_dirty_) {
                cmd_image_barrier2(cmd_buf_, fast_depth_img_, VK_IMAGE_ASPECT_DEPTH_BIT,
                                   VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
            }

            VkRenderingAttachmentInfo color_att{};
            color_att.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color_att.imageView   = color_view_unorm_;
            color_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            color_att.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
            color_att.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingAttachmentInfo depth_att{};
            depth_att.sType                 = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_att.imageView             = fast_depth_view_;
            depth_att.imageLayout           = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp                = fast_depth_dirty_ ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            depth_att.storeOp               = VK_ATTACHMENT_STORE_OP_STORE;
            depth_att.clearValue.depthStencil = {0.0f, 0u};

            VkRenderingInfo ri{};
            ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea           = sc;
            ri.layerCount           = 1u;
            ri.colorAttachmentCount = 1u;
            ri.pColorAttachments    = &color_att;
            ri.pDepthAttachment     = &depth_att;

            vkCmdBeginRendering(cmd_buf_, &ri);
            vkCmdSetViewport(cmd_buf_, 0u, 1u, &vp);
            vkCmdSetScissor(cmd_buf_, 0u, 1u, &sc);
            vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_GRAPHICS, fast_pipeline_);
            vkCmdDrawIndexedIndirect(cmd_buf_, indirect_ring_.buffer,
                                     static_cast<VkDeviceSize>(start_cmd) * sizeof(VkDrawIndexedIndirectCommand),
                                     count_cmd, sizeof(VkDrawIndexedIndirectCommand));
            vkCmdEndRendering(cmd_buf_);
            fast_depth_dirty_ = false;

            // Barreiras explícitas Fast-Path -> Interlock-Path / Transfer para Cor e Z (u_DepthZB)
            cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
            cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
        }
    }

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;

    vram_tracker_.flush_batch();
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    return vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS;
}

bool VkGsRenderer::readback_targets(
    std::vector<uint32_t>& out_color_u32,
    std::vector<uint32_t>& out_depth_u32)
{
    if (device_ == VK_NULL_HANDLE) return false;
    const std::size_t px_count = static_cast<std::size_t>(cfg_.fb_width) * cfg_.fb_height;
    const VkDeviceSize bytes   = px_count * sizeof(uint32_t);
    if (bytes * 2u > upload_staging_.size) return false;

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    reg.imageExtent      = {cfg_.fb_width, cfg_.fb_height, 1u};
    vkCmdCopyImageToBuffer(cmd_buf_, color_img_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload_staging_.buffer, 1u, &reg);

    reg.bufferOffset = bytes;
    vkCmdCopyImageToBuffer(cmd_buf_, depth_img_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload_staging_.buffer, 1u, &reg);

    cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_COPY_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;

    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) != VK_SUCCESS) return false;

    out_color_u32.resize(px_count);
    out_depth_u32.resize(px_count);
    const auto* staging_u32 = static_cast<const uint32_t*>(upload_staging_.mapped);
    std::memcpy(out_color_u32.data(), staging_u32, bytes);
    std::memcpy(out_depth_u32.data(), staging_u32 + px_count, bytes);
    return true;
}

} // namespace ps2::gs_vk

#endif // PS2_HAS_VULKAN_HEADERS
