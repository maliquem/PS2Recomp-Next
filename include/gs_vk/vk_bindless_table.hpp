// include/gs_vk/vk_bindless_table.hpp
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#define PS2_HAS_VULKAN_HEADERS 1
#else
#define PS2_HAS_VULKAN_HEADERS 0
#endif

namespace ps2::gs_vk {

struct BindlessTextureKey {
    uint32_t tbp0       = 0;
    uint32_t tbw        = 0;
    uint32_t psm        = 0;
    uint32_t cbp        = 0;
    uint32_t cpsm       = 0;
    uint32_t csm        = 0;
    uint32_t csa        = 0;
    uint32_t width      = 0;
    uint32_t height     = 0;
    uint64_t page_epoch = 0;

    [[nodiscard]] bool operator==(const BindlessTextureKey& o) const noexcept {
        return tbp0 == o.tbp0 && tbw == o.tbw && psm == o.psm &&
               cbp == o.cbp && cpsm == o.cpsm && csm == o.csm && csa == o.csa &&
               width == o.width && height == o.height && page_epoch == o.page_epoch;
    }
};

struct BindlessTextureKeyHash {
    [[nodiscard]] std::size_t operator()(const BindlessTextureKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.tbp0);
        mix(k.tbw);
        mix(k.psm);
        mix(k.cbp);
        mix(k.cpsm);
        mix(k.csm);
        mix(k.csa);
        mix((uint64_t(k.width) << 32) | k.height);
        mix(k.page_epoch);
        return static_cast<std::size_t>(h);
    }
};

#if PS2_HAS_VULKAN_HEADERS

// Tabela Global Bindless (Set 0): zero VkDescriptorSet por draw (Hard Invariant #6)
class VkBindlessTable {
public:
    static constexpr uint32_t kMaxTextures = 4096u;
    static constexpr uint32_t kMaxSamplers = 8u; // 0..3: 1x PS2 (maxLod=0); 4..7: HD mipmapped (mipmap LINEAR, aniso em 5/7)

private:
    VkDevice              device_         = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_         = VK_NULL_HANDLE;
    VkDescriptorPool      pool_           = VK_NULL_HANDLE;
    VkDescriptorSet       descriptor_set_ = VK_NULL_HANDLE;
    std::array<VkSampler, kMaxSamplers> samplers_{};
    std::vector<uint32_t> free_slots_{};
    uint32_t              next_slot_      = 1u; // Slot 0 reservado exclusivamente para fallback_tex_slot_

public:
    static constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;
    [[nodiscard]] bool init(VkDevice device, bool anisotropy_enabled = false, float max_anisotropy = 1.0f) noexcept {
        device_ = device;

        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding         = 0u;
        bindings[0].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[0].descriptorCount = kMaxTextures;
        bindings[0].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding         = 1u;
        bindings[1].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLER;
        bindings[1].descriptorCount = kMaxSamplers;
        bindings[1].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        const VkDescriptorBindingFlags binding_flags[2] = {
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
        };

        VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{};
        flags_info.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        flags_info.bindingCount  = 2u;
        flags_info.pBindingFlags = binding_flags;

        VkDescriptorSetLayoutCreateInfo layout_info{};
        layout_info.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout_info.pNext        = &flags_info;
        layout_info.flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        layout_info.bindingCount = 2u;
        layout_info.pBindings    = bindings;

        if (vkCreateDescriptorSetLayout(device_, &layout_info, nullptr, &layout_) != VK_SUCCESS) {
            return false;
        }

        VkDescriptorPoolSize pool_sizes[2]{};
        pool_sizes[0].type            = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        pool_sizes[0].descriptorCount = kMaxTextures;
        pool_sizes[1].type            = VK_DESCRIPTOR_TYPE_SAMPLER;
        pool_sizes[1].descriptorCount = kMaxSamplers;

        VkDescriptorPoolCreateInfo pool_info{};
        pool_info.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool_info.flags         = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        pool_info.maxSets       = 1u;
        pool_info.poolSizeCount = 2u;
        pool_info.pPoolSizes    = pool_sizes;

        if (vkCreateDescriptorPool(device_, &pool_info, nullptr, &pool_) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkDescriptorSetAllocateInfo alloc_info{};
        alloc_info.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc_info.descriptorPool     = pool_;
        alloc_info.descriptorSetCount = 1u;
        alloc_info.pSetLayouts        = &layout_;

        if (vkAllocateDescriptorSets(device_, &alloc_info, &descriptor_set_) != VK_SUCCESS) {
            destroy();
            return false;
        }

        // Cria os 8 samplers fixos:
        // - Slots 0..3: 1x PS2 (Nearest/Linear x Clamp/Repeat, MIPMAP_MODE_NEAREST, maxLod=0.0f) -> 100% bit-identico
        // - Slots 4..7: HD mipmapped (Nearest/Linear x Clamp/Repeat, MIPMAP_MODE_LINEAR, maxLod=VK_LOD_CLAMP_NONE, Aniso 8x em 5/7)
        const VkFilter filters[4] = {
            VK_FILTER_NEAREST, VK_FILTER_LINEAR, VK_FILTER_NEAREST, VK_FILTER_LINEAR
        };
        const VkSamplerAddressMode modes[4] = {
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            VK_SAMPLER_ADDRESS_MODE_REPEAT,        VK_SAMPLER_ADDRESS_MODE_REPEAT
        };
        const float clamped_aniso = std::clamp(max_anisotropy, 1.0f, 8.0f);

        std::array<VkDescriptorImageInfo, kMaxSamplers> sampler_infos{};
        for (uint32_t i = 0; i < kMaxSamplers; ++i) {
            const uint32_t base_idx  = i & 3u;
            const bool     is_mip    = (i >= 4u);
            const bool     is_linear = (filters[base_idx] == VK_FILTER_LINEAR);

            VkSamplerCreateInfo sci{};
            sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter    = filters[base_idx];
            sci.minFilter    = filters[base_idx];
            sci.mipmapMode   = is_mip ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = modes[base_idx];
            sci.addressModeV = modes[base_idx];
            sci.addressModeW = modes[base_idx];
            sci.minLod       = 0.0f;
            sci.maxLod       = is_mip ? VK_LOD_CLAMP_NONE : 0.0f;
            if (is_mip && is_linear && anisotropy_enabled && clamped_aniso > 1.0f) {
                sci.anisotropyEnable = VK_TRUE;
                sci.maxAnisotropy    = clamped_aniso;
            }
            if (vkCreateSampler(device_, &sci, nullptr, &samplers_[i]) != VK_SUCCESS) {
                destroy();
                return false;
            }
            sampler_infos[i].sampler = samplers_[i];
        }

        VkWriteDescriptorSet write{};
        write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet          = descriptor_set_;
        write.dstBinding      = 1u;
        write.dstArrayElement = 0u;
        write.descriptorCount = kMaxSamplers;
        write.descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLER;
        write.pImageInfo      = sampler_infos.data();
        vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
        return true;
    }

    void destroy() noexcept {
        if (device_ == VK_NULL_HANDLE) return;
        for (auto& s : samplers_) {
            if (s != VK_NULL_HANDLE) {
                vkDestroySampler(device_, s, nullptr);
                s = VK_NULL_HANDLE;
            }
        }
        if (pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device_, pool_, nullptr);
            pool_ = VK_NULL_HANDLE;
        }
        if (layout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
            layout_ = VK_NULL_HANDLE;
        }
        descriptor_set_ = VK_NULL_HANDLE;
        free_slots_.clear();
        next_slot_ = 1u;
        device_ = VK_NULL_HANDLE;
    }

    [[nodiscard]] uint32_t allocate_texture_slot() noexcept {
        if (!free_slots_.empty()) {
            const uint32_t slot = free_slots_.back();
            free_slots_.pop_back();
            return slot;
        }
        if (next_slot_ < kMaxTextures) {
            return next_slot_++;
        }
        return kInvalidSlot;
    }

    void release_texture_slot(uint32_t slot) {
        if (slot > 0u && slot < kMaxTextures) {
            free_slots_.push_back(slot);
        }
    }

    void update_texture_view(uint32_t slot, VkImageView view,
                             VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) noexcept {
        if (device_ == VK_NULL_HANDLE || slot >= kMaxTextures) return;
        VkDescriptorImageInfo img_info{};
        img_info.imageView   = view;
        img_info.imageLayout = layout;

        VkWriteDescriptorSet write{};
        write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet          = descriptor_set_;
        write.dstBinding      = 0u;
        write.dstArrayElement = slot;
        write.descriptorCount = 1u;
        write.descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo      = &img_info;
        vkUpdateDescriptorSets(device_, 1u, &write, 0u, nullptr);
    }

    [[nodiscard]] VkDescriptorSetLayout layout() const noexcept { return layout_; }
    [[nodiscard]] VkDescriptorSet       set()    const noexcept { return descriptor_set_; }
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::gs_vk
