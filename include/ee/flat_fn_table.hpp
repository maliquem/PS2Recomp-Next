// include/ee/flat_fn_table.hpp
#pragma once

#include "ee/ee_context.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>

namespace ps2::ee {

// ============================================================================
// Flat O(1) 2-Level 64 KiB Page Indirect Jump / Function Dispatch Table
// Maps all 8,388,608 4-byte-aligned RDRAM instruction addresses with 0 branches.
// ============================================================================
class FlatFnTable {
public:
    using RecompFn = void (*)(EEContext& ctx, void* runtime_opaque);
    using HookFn   = void (*)(uint32_t guest_pc, EEContext& ctx, void* runtime_opaque, void* user);

    struct FnRegistration {
        uint32_t guest_pc = 0;
        RecompFn fn       = nullptr;
    };

    static constexpr uint32_t    kRdramCodeMask   = 0x01FFFFFCu; // 32 MiB, 4-byte aligned
    static constexpr uint32_t    kPageBytes       = 65536u;      // 64 KiB guest code per L2 page
    static constexpr std::size_t kSlotsPerPage    = 16384u;      // 65536 / 4
    static constexpr std::size_t kNumPages        = 512u;        // 512 * 64 KiB = 32 MiB
    static constexpr std::size_t kMaxHookedTables = 16u;

    using Page = std::array<RecompFn, kSlotsPerPage>;

    static void default_unmapped_handler(EEContext&, void*) noexcept {}

    FlatFnTable()
        : unmapped_handler_(&default_unmapped_handler),
          fallback_page_(std::make_unique<Page>()) {
        fallback_page_->fill(unmapped_handler_);
        l1_.fill(fallback_page_->data());
    }

    ~FlatFnTable() noexcept {
        release_hook_slot();
    }

    FlatFnTable(const FlatFnTable&)            = delete;
    FlatFnTable& operator=(const FlatFnTable&) = delete;
    FlatFnTable(FlatFnTable&&)                 = delete;
    FlatFnTable& operator=(FlatFnTable&&)      = delete;

    // Zero-branch O(1) indirect dispatch
    [[gnu::always_inline]] void dispatch(uint32_t guest_pc, EEContext& ctx, void* runtime_opaque = nullptr) const {
        ctx.pc = guest_pc;
        const uint32_t phys = guest_pc & kRdramCodeMask;
        l1_[phys >> 16u][(phys >> 2u) & 0x3FFFu](ctx, runtime_opaque);
    }

    template <typename RuntimeT>
    [[gnu::always_inline]] void dispatch(uint32_t guest_pc, EEContext& ctx, RuntimeT& runtime) const {
        dispatch(guest_pc, ctx, static_cast<void*>(&runtime));
    }

    [[gnu::always_inline]] [[nodiscard]] RecompFn lookup(uint32_t guest_pc) const noexcept {
        const uint32_t phys = guest_pc & kRdramCodeMask;
        return l1_[phys >> 16u][(phys >> 2u) & 0x3FFFu];
    }

    [[nodiscard]] bool is_mapped(uint32_t guest_pc) const noexcept {
        return lookup(guest_pc) != unmapped_handler_;
    }

    [[nodiscard]] const RecompFn* const* l1_pages() const noexcept { return l1_.data(); }

    void set_unmapped_handler(RecompFn handler) noexcept {
        const RecompFn old_h = unmapped_handler_;
        const RecompFn new_h = (handler != nullptr) ? handler : &default_unmapped_handler;
        if (old_h == new_h) return;

        unmapped_handler_ = new_h;
        fallback_page_->fill(new_h);
        for (std::size_t p = 0u; p < kNumPages; ++p) {
            if (owned_pages_[p] != nullptr) {
                for (RecompFn& slot : *owned_pages_[p]) {
                    if (slot == old_h) {
                        slot = new_h;
                    }
                }
            }
        }
        for (auto& [phys, rec] : hooks_) {
            if (rec.original_fn == old_h) {
                rec.original_fn = new_h;
            }
        }
    }

    void register_fn(uint32_t guest_pc, RecompFn fn) {
        const uint32_t phys = guest_pc & kRdramCodeMask;
        const RecompFn resolved = (fn != nullptr) ? fn : unmapped_handler_;
        auto it = hooks_.find(phys);
        if (it != hooks_.end()) {
            it->second.original_fn = resolved;
            return;
        }
        Page& page = ensure_writable_page(phys >> 16u);
        page[(phys >> 2u) & 0x3FFFu] = resolved;
    }

    void register_batch(std::span<const FnRegistration> batch) {
        for (const FnRegistration& item : batch) {
            register_fn(item.guest_pc, item.fn);
        }
    }

    // Zero-overhead direct slot replacement when no pre/post hooks exist
    void install_replace_hook(uint32_t guest_pc, RecompFn replacement) {
        if (replacement == nullptr) return;
        const uint32_t phys = guest_pc & kRdramCodeMask;
        Page& page          = ensure_writable_page(phys >> 16u);
        const std::size_t slot = (phys >> 2u) & 0x3FFFu;

        auto it = hooks_.find(phys);
        if (it == hooks_.end()) {
            HookRecord rec{};
            rec.original_fn = page[slot];
            rec.replace_fn  = replacement;
            hooks_.emplace(phys, rec);
            page[slot] = replacement; // Direct O(1), zero thunk!
        } else {
            it->second.replace_fn = replacement;
            if (it->second.pre_fn == nullptr && it->second.post_fn == nullptr) {
                page[slot] = replacement;
            }
        }
    }

    // Thunked pre/post hook override (unhooked functions pay zero overhead)
    bool install_pre_post_hook(uint32_t guest_pc, HookFn pre, HookFn post, void* user = nullptr) {
        if (pre == nullptr && post == nullptr) {
            return false;
        }
        const int slot_idx = acquire_hook_slot();
        if (slot_idx < 0) {
            return false;
        }

        const uint32_t phys    = guest_pc & kRdramCodeMask;
        Page& page             = ensure_writable_page(phys >> 16u);
        const std::size_t slot = (phys >> 2u) & 0x3FFFu;

        auto it = hooks_.find(phys);
        if (it == hooks_.end()) {
            HookRecord rec{};
            rec.original_fn = page[slot];
            rec.pre_fn      = pre;
            rec.post_fn     = post;
            rec.user        = user;
            hooks_.emplace(phys, rec);
        } else {
            it->second.pre_fn  = pre;
            it->second.post_fn = post;
            it->second.user    = user;
        }

        page[slot] = kHookThunks[static_cast<std::size_t>(slot_idx)];
        return true;
    }

    void remove_hooks(uint32_t guest_pc) {
        const uint32_t phys = guest_pc & kRdramCodeMask;
        auto it = hooks_.find(phys);
        if (it == hooks_.end()) return;

        const std::size_t page_idx = phys >> 16u;
        const std::size_t slot     = (phys >> 2u) & 0x3FFFu;
        if (owned_pages_[page_idx] != nullptr) {
            (*owned_pages_[page_idx])[slot] =
                (it->second.original_fn != nullptr) ? it->second.original_fn : unmapped_handler_;
        }
        hooks_.erase(it);
    }

    void clear() noexcept {
        hooks_.clear();
        for (std::size_t p = 0u; p < kNumPages; ++p) {
            owned_pages_[p].reset();
            l1_[p] = fallback_page_->data();
        }
    }

    [[nodiscard]] std::size_t mapped_page_count() const noexcept {
        std::size_t count = 0;
        for (const auto& p : owned_pages_) {
            if (p != nullptr) ++count;
        }
        return count;
    }

    [[nodiscard]] std::size_t hook_count() const noexcept { return hooks_.size(); }

private:
    struct HookRecord {
        RecompFn original_fn = nullptr;
        RecompFn replace_fn  = nullptr;
        HookFn   pre_fn      = nullptr;
        HookFn   post_fn     = nullptr;
        void*    user        = nullptr;
    };

    Page& ensure_writable_page(std::size_t page_idx) {
        if (owned_pages_[page_idx] == nullptr) {
            auto p = std::make_unique<Page>();
            p->fill(unmapped_handler_);
            l1_[page_idx]          = p->data();
            owned_pages_[page_idx] = std::move(p);
        }
        return *owned_pages_[page_idx];
    }

    static std::array<std::atomic<const FlatFnTable*>, kMaxHookedTables>& global_slots() noexcept {
        static std::array<std::atomic<const FlatFnTable*>, kMaxHookedTables> slots{};
        return slots;
    }

    int acquire_hook_slot() noexcept {
        if (hook_table_slot_ >= 0) {
            return hook_table_slot_;
        }
        auto& slots = global_slots();
        for (std::size_t i = 0u; i < kMaxHookedTables; ++i) {
            const FlatFnTable* expected = nullptr;
            if (slots[i].compare_exchange_strong(expected, this, std::memory_order_acq_rel)) {
                hook_table_slot_ = static_cast<int>(i);
                return hook_table_slot_;
            }
        }
        return -1;
    }

    void release_hook_slot() noexcept {
        if (hook_table_slot_ >= 0) {
            global_slots()[static_cast<std::size_t>(hook_table_slot_)].store(nullptr, std::memory_order_release);
            hook_table_slot_ = -1;
        }
    }

    void execute_hook_thunk(EEContext& ctx, void* runtime_opaque) const {
        const uint32_t orig_pc = ctx.pc;
        const uint32_t phys    = orig_pc & kRdramCodeMask;
        auto it                = hooks_.find(phys);
        if (it == hooks_.end()) [[unlikely]] {
            unmapped_handler_(ctx, runtime_opaque);
            return;
        }
        const HookRecord rec = it->second;
        if (rec.pre_fn != nullptr) {
            rec.pre_fn(orig_pc, ctx, runtime_opaque, rec.user);
        }
        const RecompFn target = (rec.replace_fn != nullptr)
                                    ? rec.replace_fn
                                    : ((rec.original_fn != nullptr) ? rec.original_fn : unmapped_handler_);
        target(ctx, runtime_opaque);
        if (rec.post_fn != nullptr) {
            rec.post_fn(orig_pc, ctx, runtime_opaque, rec.user);
        }
    }

    template <std::size_t Slot>
    static void hook_thunk_entry(EEContext& ctx, void* runtime_opaque) {
        const FlatFnTable* tbl = global_slots()[Slot].load(std::memory_order_acquire);
        if (tbl != nullptr) [[likely]] {
            tbl->execute_hook_thunk(ctx, runtime_opaque);
        }
    }

    static constexpr std::array<RecompFn, kMaxHookedTables> kHookThunks = {
        &hook_thunk_entry<0>,  &hook_thunk_entry<1>,  &hook_thunk_entry<2>,  &hook_thunk_entry<3>,
        &hook_thunk_entry<4>,  &hook_thunk_entry<5>,  &hook_thunk_entry<6>,  &hook_thunk_entry<7>,
        &hook_thunk_entry<8>,  &hook_thunk_entry<9>,  &hook_thunk_entry<10>, &hook_thunk_entry<11>,
        &hook_thunk_entry<12>, &hook_thunk_entry<13>, &hook_thunk_entry<14>, &hook_thunk_entry<15>,
    };

    std::array<RecompFn*, kNumPages>             l1_{};
    std::array<std::unique_ptr<Page>, kNumPages> owned_pages_{};
    RecompFn                                     unmapped_handler_ = &default_unmapped_handler;
    std::unique_ptr<Page>                        fallback_page_{};
    std::unordered_map<uint32_t, HookRecord>     hooks_{};
    int                                          hook_table_slot_ = -1;
};

} // namespace ps2::ee
