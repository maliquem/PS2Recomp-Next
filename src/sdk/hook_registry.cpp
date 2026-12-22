// src/sdk/hook_registry.cpp

#include "sdk/hook_registry.hpp"

#include <algorithm>
#include <cstring>

namespace ps2::sdk {

std::string read_guest_cstring(const uint8_t* fastmem_base,
                               uint32_t       guest_addr,
                               std::size_t    max_len) {
    if (fastmem_base == nullptr || guest_addr == 0u || max_len == 0u) {
        return {};
    }
    const char* ptr = reinterpret_cast<const char*>(fastmem_base + static_cast<std::size_t>(guest_addr));
    std::size_t len = 0u;
    while (len < max_len && ptr[len] != '\0') {
        ++len;
    }
    return std::string(ptr, len);
}

std::size_t write_guest_cstring(uint8_t*         fastmem_base,
                                uint32_t         guest_addr,
                                std::string_view text,
                                std::size_t      max_bytes) {
    if (fastmem_base == nullptr || guest_addr == 0u || max_bytes == 0u) {
        return 0u;
    }
    char* dst = reinterpret_cast<char*>(fastmem_base + static_cast<std::size_t>(guest_addr));
    const std::size_t copy_len = std::min(text.size(), max_bytes - 1u);
    if (copy_len > 0u) {
        std::memcpy(dst, text.data(), copy_len);
    }
    dst[copy_len] = '\0';
    return copy_len;
}

HookRegistry::HookRegistry(ps2::ee::FlatFnTable& table, uint8_t* fastmem_base) {
    (void)attach(table, fastmem_base);
}

HookRegistry::~HookRegistry() noexcept {
    detach();
}

std::array<std::atomic<HookRegistry*>, HookRegistry::kMaxRegistries>& HookRegistry::global_slots() noexcept {
    static std::array<std::atomic<HookRegistry*>, kMaxRegistries> slots{};
    return slots;
}

int HookRegistry::acquire_slot() noexcept {
    if (slot_idx_ >= 0) {
        return slot_idx_;
    }
    auto& slots = global_slots();
    for (std::size_t i = 0u; i < kMaxRegistries; ++i) {
        HookRegistry* expected = nullptr;
        if (slots[i].compare_exchange_strong(expected, this, std::memory_order_acq_rel)) {
            slot_idx_ = static_cast<int>(i);
            return slot_idx_;
        }
    }
    return -1;
}

void HookRegistry::release_slot() noexcept {
    if (slot_idx_ >= 0) {
        global_slots()[static_cast<std::size_t>(slot_idx_)].store(nullptr, std::memory_order_release);
        slot_idx_ = -1;
    }
}

bool HookRegistry::attach(ps2::ee::FlatFnTable& table, uint8_t* fastmem_base) {
    if (table_ == &table && slot_idx_ >= 0) {
        fastmem_base_ = fastmem_base;
        return true;
    }
    detach();
    if (acquire_slot() < 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    table_        = &table;
    fastmem_base_ = fastmem_base;
    return true;
}

void HookRegistry::detach() noexcept {
    revert_all_patches();
    clear_hooks();
    std::lock_guard<std::mutex> lock(mutex_);
    table_        = nullptr;
    fastmem_base_ = nullptr;
    release_slot();
}

HookId HookRegistry::add_hook_internal(uint32_t guest_pc, HookNode node) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (table_ == nullptr || slot_idx_ < 0) {
        return 0u;
    }
    const uint32_t phys = canonical_code_phys(guest_pc);
    node.id = next_hook_id_++;

    auto it = chains_.find(phys);
    if (it == chains_.end()) {
        PcChain chain{};
        chain.phys_pc     = phys;
        chain.original_fn = table_->lookup(phys);
        chain.nodes.push_back(std::move(node));
        chains_.emplace(phys, std::move(chain));
        table_->install_replace_hook(phys, kThunks[static_cast<std::size_t>(slot_idx_)]);
    } else {
        it->second.nodes.push_back(std::move(node));
    }
    hook_pc_index_.emplace(next_hook_id_ - 1u, phys);
    return next_hook_id_ - 1u;
}

HookId HookRegistry::add_pre_hook(uint32_t guest_pc, std::string_view name, PreHookFn fn) {
    if (!fn) return 0u;
    HookNode node{};
    node.kind   = HookKind::Pre;
    node.name   = std::string(name);
    node.pre_fn = std::move(fn);
    return add_hook_internal(guest_pc, std::move(node));
}

HookId HookRegistry::add_post_hook(uint32_t guest_pc, std::string_view name, PostHookFn fn) {
    if (!fn) return 0u;
    HookNode node{};
    node.kind    = HookKind::Post;
    node.name    = std::string(name);
    node.post_fn = std::move(fn);
    return add_hook_internal(guest_pc, std::move(node));
}

HookId HookRegistry::add_replace_hook(uint32_t guest_pc, std::string_view name, ReplaceHookFn fn) {
    if (!fn) return 0u;
    HookNode node{};
    node.kind       = HookKind::Replace;
    node.name       = std::string(name);
    node.replace_fn = std::move(fn);
    return add_hook_internal(guest_pc, std::move(node));
}

HookId HookRegistry::add_draw_tag_scope(uint32_t                guest_pc,
                                        std::string_view        name,
                                        ps2::gif::RecompDrawTag tag) {
    HookNode node{};
    node.kind     = HookKind::DrawTagScope;
    node.name     = std::string(name);
    node.draw_tag = tag;
    return add_hook_internal(guest_pc, std::move(node));
}

bool HookRegistry::set_enabled(HookId id, bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto idx_it = hook_pc_index_.find(id);
    if (idx_it == hook_pc_index_.end()) return false;
    auto ch_it = chains_.find(idx_it->second);
    if (ch_it == chains_.end()) return false;
    for (HookNode& node : ch_it->second.nodes) {
        if (node.id == id) {
            node.enabled = enabled;
            return true;
        }
    }
    return false;
}

bool HookRegistry::remove(HookId id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto idx_it = hook_pc_index_.find(id);
    if (idx_it == hook_pc_index_.end()) return false;
    const uint32_t phys = idx_it->second;
    hook_pc_index_.erase(idx_it);

    auto ch_it = chains_.find(phys);
    if (ch_it == chains_.end()) return false;

    auto& nodes = ch_it->second.nodes;
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(),
                               [id](const HookNode& n) { return n.id == id; }),
                nodes.end());
    if (nodes.empty()) {
        if (table_ != nullptr) {
            table_->remove_hooks(phys);
        }
        chains_.erase(ch_it);
    }
    return true;
}

void HookRegistry::remove_all_at(uint32_t guest_pc) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t phys = canonical_code_phys(guest_pc);
    auto ch_it = chains_.find(phys);
    if (ch_it == chains_.end()) return;
    for (const HookNode& n : ch_it->second.nodes) {
        hook_pc_index_.erase(n.id);
    }
    if (table_ != nullptr) {
        table_->remove_hooks(phys);
    }
    chains_.erase(ch_it);
}

void HookRegistry::clear_hooks() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (table_ != nullptr) {
        for (const auto& [phys, chain] : chains_) {
            (void)chain;
            table_->remove_hooks(phys);
        }
    }
    chains_.clear();
    hook_pc_index_.clear();
}

uint64_t HookRegistry::hit_count(HookId id) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    auto idx_it = hook_pc_index_.find(id);
    if (idx_it == hook_pc_index_.end()) return 0u;
    auto ch_it = chains_.find(idx_it->second);
    if (ch_it == chains_.end()) return 0u;
    for (const HookNode& n : ch_it->second.nodes) {
        if (n.id == id) return n.hits;
    }
    return 0u;
}

HookId HookRegistry::find_by_name(std::string_view name) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& [phys, chain] : chains_) {
        (void)phys;
        for (const HookNode& n : chain.nodes) {
            if (n.name == name) return n.id;
        }
    }
    return 0u;
}

std::size_t HookRegistry::active_hook_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return hook_pc_index_.size();
}

void HookRegistry::dispatch_pc(ps2::ee::EEContext& ctx, void* runtime) {
    const uint32_t pc   = ctx.pc;
    const uint32_t phys = canonical_code_phys(pc);

    ps2::ee::FlatFnTable::RecompFn orig_fn = nullptr;
    std::vector<HookNode>          snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = chains_.find(phys);
        if (it == chains_.end()) {
            return;
        }
        orig_fn  = it->second.original_fn;
        snapshot = it->second.nodes;
    }

    std::vector<uint32_t> saved_draw_tags;
    std::vector<HookId>   executed_ids;
    executed_ids.reserve(snapshot.size());

    bool skip_original = false;
    const HookNode* active_replace = nullptr;

    for (const HookNode& node : snapshot) {
        if (!node.enabled) continue;
        if (node.kind == HookKind::Pre && node.pre_fn) {
            executed_ids.push_back(node.id);
            if (node.pre_fn(pc, ctx, runtime) == PreHookAction::SkipOriginal) {
                skip_original = true;
            }
        } else if (node.kind == HookKind::DrawTagScope) {
            executed_ids.push_back(node.id);
            saved_draw_tags.push_back(ctx.current_recomp_draw_tag);
            ctx.current_recomp_draw_tag = static_cast<uint32_t>(node.draw_tag);
        } else if (node.kind == HookKind::Replace && node.replace_fn) {
            active_replace = &node;
        }
    }

    if (!skip_original) {
        if (active_replace != nullptr) {
            executed_ids.push_back(active_replace->id);
            active_replace->replace_fn(pc, ctx, runtime);
        } else if (orig_fn != nullptr) {
            orig_fn(ctx, runtime);
        }
    }

    for (const HookNode& node : snapshot) {
        if (!node.enabled) continue;
        if (node.kind == HookKind::Post && node.post_fn) {
            executed_ids.push_back(node.id);
            node.post_fn(pc, ctx, runtime);
        }
    }

    for (auto it = saved_draw_tags.rbegin(); it != saved_draw_tags.rend(); ++it) {
        ctx.current_recomp_draw_tag = *it;
    }

    if (!executed_ids.empty()) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto ch_it = chains_.find(phys);
        if (ch_it != chains_.end()) {
            for (HookId eid : executed_ids) {
                for (HookNode& n : ch_it->second.nodes) {
                    if (n.id == eid) {
                        ++n.hits;
                        break;
                    }
                }
            }
        }
    }
}

PatchId HookRegistry::write_patch(uint32_t guest_addr, std::span<const uint8_t> bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (fastmem_base_ == nullptr || bytes.empty()) {
        return 0u;
    }
    uint8_t* dst = fastmem_base_ + static_cast<std::size_t>(guest_addr);
    PatchRecord rec{};
    rec.id         = next_patch_id_++;
    rec.guest_addr = guest_addr;
    rec.orig_bytes.resize(bytes.size());
    std::memcpy(rec.orig_bytes.data(), dst, bytes.size());
    std::memcpy(dst, bytes.data(), bytes.size());
    patches_.push_back(std::move(rec));
    return next_patch_id_ - 1u;
}

PatchId HookRegistry::patch_u32(uint32_t guest_addr, uint32_t word) {
    const std::array<uint8_t, 4> bytes = {
        static_cast<uint8_t>(word & 0xFFu),
        static_cast<uint8_t>((word >> 8u) & 0xFFu),
        static_cast<uint8_t>((word >> 16u) & 0xFFu),
        static_cast<uint8_t>((word >> 24u) & 0xFFu),
    };
    return write_patch(guest_addr, bytes);
}

PatchId HookRegistry::patch_mips_nop(uint32_t guest_addr) {
    return patch_u32(guest_addr, 0x00000000u);
}

bool HookRegistry::revert_patch(PatchId id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (fastmem_base_ == nullptr) return false;
    for (auto it = patches_.begin(); it != patches_.end(); ++it) {
        if (it->id == id) {
            uint8_t* dst = fastmem_base_ + static_cast<std::size_t>(it->guest_addr);
            std::memcpy(dst, it->orig_bytes.data(), it->orig_bytes.size());
            patches_.erase(it);
            return true;
        }
    }
    return false;
}

void HookRegistry::revert_all_patches() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (fastmem_base_ != nullptr) {
        for (auto it = patches_.rbegin(); it != patches_.rend(); ++it) {
            uint8_t* dst = fastmem_base_ + static_cast<std::size_t>(it->guest_addr);
            std::memcpy(dst, it->orig_bytes.data(), it->orig_bytes.size());
        }
    }
    patches_.clear();
}

std::size_t HookRegistry::active_patch_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return patches_.size();
}

} // namespace ps2::sdk
