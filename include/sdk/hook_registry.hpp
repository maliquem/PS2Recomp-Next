// include/sdk/hook_registry.hpp
#pragma once

#include "ee/ee_context.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "gif/semantic_tags.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace ps2::sdk {

// ============================================================================
// GuestPtr<T> & GuestSpan<T>: Type-Safe FastMem Guest Memory Accessors
// ============================================================================
template <typename T>
class GuestPtr {
    static_assert(std::is_trivially_copyable_v<T>, "GuestPtr<T> requires trivially copyable T");

public:
    constexpr GuestPtr() noexcept = default;
    constexpr explicit GuestPtr(uint32_t guest_addr) noexcept : addr_(guest_addr) {}

    [[nodiscard]] constexpr uint32_t raw() const noexcept { return addr_; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return addr_ != 0u; }
    [[nodiscard]] constexpr bool operator==(const GuestPtr&) const noexcept = default;

    [[nodiscard]] constexpr GuestPtr<T> at(std::ptrdiff_t index) const noexcept {
        const int64_t byte_delta =
            static_cast<int64_t>(index) * static_cast<int64_t>(sizeof(T));
        return GuestPtr<T>(static_cast<uint32_t>(static_cast<int64_t>(addr_) + byte_delta));
    }

    [[nodiscard]] T read(const uint8_t* fastmem_base) const noexcept {
        if (fastmem_base == nullptr) [[unlikely]] {
            return T{};
        }
        return ps2::ee::fastmem_read<T>(fastmem_base, addr_);
    }

    [[nodiscard]] T read(const ps2::ee::EEContext& ctx) const noexcept {
        if (ctx.fastmem_base != nullptr) [[likely]] {
            return ps2::ee::fastmem_read<T>(ctx.fastmem_base, addr_);
        }
        if (ctx.rdram != nullptr) {
            const uint32_t phys = addr_ & 0x01FFFFFFu;
            if (static_cast<std::size_t>(phys) + sizeof(T) <= ctx.rdram_size) {
                return ps2::ee::fastmem_read<T>(ctx.rdram, phys);
            }
        }
        return T{};
    }

    void write(uint8_t* fastmem_base, const T& value) const noexcept {
        if (fastmem_base == nullptr) [[unlikely]] {
            return;
        }
        ps2::ee::fastmem_write<T>(fastmem_base, addr_, value);
    }

    void write(ps2::ee::EEContext& ctx, const T& value) const noexcept {
        if (ctx.fastmem_base != nullptr) [[likely]] {
            ps2::ee::fastmem_write<T>(ctx.fastmem_base, addr_, value);
            return;
        }
        if (ctx.rdram != nullptr) {
            const uint32_t phys = addr_ & 0x01FFFFFFu;
            if (static_cast<std::size_t>(phys) + sizeof(T) <= ctx.rdram_size) {
                ps2::ee::fastmem_write<T>(ctx.rdram, phys, value);
            }
        }
    }

    [[nodiscard]] T* host_ptr(uint8_t* fastmem_base) const noexcept {
        if (fastmem_base == nullptr) [[unlikely]] {
            return nullptr;
        }
        return reinterpret_cast<T*>(fastmem_base + static_cast<std::size_t>(addr_));
    }

    [[nodiscard]] const T* host_ptr(const uint8_t* fastmem_base) const noexcept {
        if (fastmem_base == nullptr) [[unlikely]] {
            return nullptr;
        }
        return reinterpret_cast<const T*>(fastmem_base + static_cast<std::size_t>(addr_));
    }

private:
    uint32_t addr_ = 0u;
};

template <typename T>
struct GuestSpan {
    GuestPtr<T> base{};
    uint32_t    count = 0u;

    constexpr GuestSpan() noexcept = default;
    constexpr GuestSpan(GuestPtr<T> base_ptr, uint32_t elem_count) noexcept
        : base(base_ptr), count(elem_count) {}
    constexpr GuestSpan(uint32_t guest_addr, uint32_t elem_count) noexcept
        : base(guest_addr), count(elem_count) {}

    [[nodiscard]] std::span<T> resolve(uint8_t* fastmem_base) const noexcept {
        if (!base || fastmem_base == nullptr || count == 0u) {
            return {};
        }
        return std::span<T>(base.host_ptr(fastmem_base), static_cast<std::size_t>(count));
    }

    [[nodiscard]] std::span<const T> resolve(const uint8_t* fastmem_base) const noexcept {
        if (!base || fastmem_base == nullptr || count == 0u) {
            return {};
        }
        return std::span<const T>(base.host_ptr(fastmem_base), static_cast<std::size_t>(count));
    }
};

// Safe guest C-string helpers over FastMem (works across KUSEG/KSEG0/KSEG1 mirrors)
[[nodiscard]] std::string read_guest_cstring(const uint8_t* fastmem_base,
                                             uint32_t       guest_addr,
                                             std::size_t    max_len = 4096u);

std::size_t write_guest_cstring(uint8_t*         fastmem_base,
                                uint32_t         guest_addr,
                                std::string_view text,
                                std::size_t      max_bytes);

// ============================================================================
// MipsAbi: Ergonomic EABI64/N32 Argument & Return Helpers on EEContext
// ============================================================================
struct MipsAbi {
    static constexpr std::size_t kMaxArgRegs = 8u; // $a0..$a3 ($4..$7), $t0..$t3 ($8..$11)

    [[nodiscard]] static inline uint32_t arg_u32(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept {
        return (idx < kMaxArgRegs) ? ctx.gpr_u32(4u + idx) : 0u;
    }

    [[nodiscard]] static inline int32_t arg_s32(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept {
        return (idx < kMaxArgRegs) ? ctx.gpr_s32(4u + idx) : 0;
    }

    [[nodiscard]] static inline uint64_t arg_u64(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept {
        return (idx < kMaxArgRegs) ? ctx.gpr_u64(4u + idx) : 0u;
    }

    template <typename T>
    [[nodiscard]] static inline GuestPtr<T> arg_ptr(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept {
        return GuestPtr<T>(arg_u32(ctx, idx));
    }

    [[nodiscard]] static inline float arg_f32(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept {
        return (idx < kMaxArgRegs) ? ctx.fpr[12u + idx] : 0.0f;
    }

    static inline void set_arg_u32(ps2::ee::EEContext& ctx, std::size_t idx, uint32_t val) noexcept {
        if (idx < kMaxArgRegs) {
            ctx.set_gpr_u32(4u + idx, val);
        }
    }

    static inline void set_arg_s32(ps2::ee::EEContext& ctx, std::size_t idx, int32_t val) noexcept {
        if (idx < kMaxArgRegs) {
            ctx.set_gpr_s32(4u + idx, val);
        }
    }

    static inline void set_arg_u64(ps2::ee::EEContext& ctx, std::size_t idx, uint64_t val) noexcept {
        if (idx < kMaxArgRegs) {
            ctx.set_gpr_u64(4u + idx, val);
        }
    }

    static inline void set_arg_f32(ps2::ee::EEContext& ctx, std::size_t idx, float val) noexcept {
        if (idx < kMaxArgRegs) {
            ctx.fpr[12u + idx] = val;
        }
    }

    [[nodiscard]] static inline uint32_t ret_u32(const ps2::ee::EEContext& ctx) noexcept {
        return ctx.gpr_u32(2u);
    }

    [[nodiscard]] static inline int32_t ret_s32(const ps2::ee::EEContext& ctx) noexcept {
        return ctx.gpr_s32(2u);
    }

    [[nodiscard]] static inline uint64_t ret_u64(const ps2::ee::EEContext& ctx) noexcept {
        return ctx.gpr_u64(2u);
    }

    [[nodiscard]] static inline float ret_f32(const ps2::ee::EEContext& ctx) noexcept {
        return ctx.fpr[0];
    }

    static inline void set_ret_u32(ps2::ee::EEContext& ctx, uint32_t val) noexcept {
        ctx.set_gpr_u32(2u, val);
    }

    static inline void set_ret_s32(ps2::ee::EEContext& ctx, int32_t val) noexcept {
        ctx.set_gpr_s32(2u, val);
    }

    static inline void set_ret_u64(ps2::ee::EEContext& ctx, uint64_t val) noexcept {
        ctx.set_gpr_u64(2u, val);
    }

    static inline void set_ret_f32(ps2::ee::EEContext& ctx, float val) noexcept {
        ctx.fpr[0] = val;
    }

    [[nodiscard]] static inline uint32_t sp(const ps2::ee::EEContext& ctx) noexcept {
        return ctx.gpr_u32(29u);
    }

    [[nodiscard]] static inline uint32_t ra(const ps2::ee::EEContext& ctx) noexcept {
        return ctx.gpr_u32(31u);
    }
};

// ============================================================================
// HookRegistry: Chained Pre/Post/Replace/DrawTag Hooks + Reversible RAM Patches
// ============================================================================
enum class PreHookAction : uint8_t {
    Continue     = 0,
    SkipOriginal = 1,
};

using HookId  = uint64_t;
using PatchId = uint64_t;

class HookRegistry {
public:
    using PreHookFn     = std::function<PreHookAction(uint32_t pc, ps2::ee::EEContext& ctx, void* runtime)>;
    using PostHookFn    = std::function<void(uint32_t pc, ps2::ee::EEContext& ctx, void* runtime)>;
    using ReplaceHookFn = std::function<void(uint32_t pc, ps2::ee::EEContext& ctx, void* runtime)>;

    static constexpr std::size_t kMaxRegistries = 16u;

    HookRegistry() = default;
    explicit HookRegistry(ps2::ee::FlatFnTable& table, uint8_t* fastmem_base = nullptr);
    ~HookRegistry() noexcept;

    HookRegistry(const HookRegistry&)            = delete;
    HookRegistry& operator=(const HookRegistry&) = delete;
    HookRegistry(HookRegistry&&)                 = delete;
    HookRegistry& operator=(HookRegistry&&)      = delete;

    bool attach(ps2::ee::FlatFnTable& table, uint8_t* fastmem_base = nullptr);
    void detach() noexcept;
    void set_fastmem_base(uint8_t* fastmem_base) noexcept { fastmem_base_ = fastmem_base; }
    [[nodiscard]] bool is_attached() const noexcept { return table_ != nullptr && slot_idx_ >= 0; }

    // Function hooks (zero overhead on unhooked PCs)
    [[nodiscard]] HookId add_pre_hook(uint32_t guest_pc, std::string_view name, PreHookFn fn);
    [[nodiscard]] HookId add_post_hook(uint32_t guest_pc, std::string_view name, PostHookFn fn);
    [[nodiscard]] HookId add_replace_hook(uint32_t guest_pc, std::string_view name, ReplaceHookFn fn);
    [[nodiscard]] HookId add_draw_tag_scope(uint32_t                 guest_pc,
                                            std::string_view         name,
                                            ps2::gif::RecompDrawTag  tag);

    bool set_enabled(HookId id, bool enabled);
    bool remove(HookId id);
    void remove_all_at(uint32_t guest_pc);
    void clear_hooks();

    [[nodiscard]] uint64_t    hit_count(HookId id) const noexcept;
    [[nodiscard]] HookId      find_by_name(std::string_view name) const noexcept;
    [[nodiscard]] std::size_t active_hook_count() const noexcept;

    // Reversible binary patches over FastMem
    [[nodiscard]] PatchId write_patch(uint32_t guest_addr, std::span<const uint8_t> bytes);
    [[nodiscard]] PatchId patch_u32(uint32_t guest_addr, uint32_t word);
    [[nodiscard]] PatchId patch_mips_nop(uint32_t guest_addr);
    bool revert_patch(PatchId id);
    void revert_all_patches();
    [[nodiscard]] std::size_t active_patch_count() const noexcept;

private:
    enum class HookKind : uint8_t {
        Pre          = 0,
        Post         = 1,
        Replace      = 2,
        DrawTagScope = 3,
    };

    struct HookNode {
        HookId                  id        = 0u;
        HookKind                kind      = HookKind::Pre;
        std::string             name{};
        bool                    enabled   = true;
        PreHookFn               pre_fn{};
        PostHookFn              post_fn{};
        ReplaceHookFn           replace_fn{};
        ps2::gif::RecompDrawTag draw_tag  = ps2::gif::RecompDrawTag::Default;
        uint64_t                hits      = 0u;
    };

    struct PcChain {
        uint32_t                         phys_pc     = 0u;
        ps2::ee::FlatFnTable::RecompFn   original_fn = nullptr;
        std::vector<HookNode>            nodes{};
    };

    struct PatchRecord {
        PatchId              id         = 0u;
        uint32_t             guest_addr = 0u;
        std::vector<uint8_t> orig_bytes{};
    };

    [[nodiscard]] static std::array<std::atomic<HookRegistry*>, kMaxRegistries>& global_slots() noexcept;
    [[nodiscard]] int acquire_slot() noexcept;
    void release_slot() noexcept;

    [[nodiscard]] static uint32_t canonical_code_phys(uint32_t guest_pc) noexcept {
        return guest_pc & ps2::ee::FlatFnTable::kRdramCodeMask;
    }

    [[nodiscard]] HookId add_hook_internal(uint32_t guest_pc, HookNode node);
    void dispatch_pc(ps2::ee::EEContext& ctx, void* runtime);

    template <std::size_t Slot>
    static void thunk_entry(ps2::ee::EEContext& ctx, void* runtime) {
        HookRegistry* reg = global_slots()[Slot].load(std::memory_order_acquire);
        if (reg != nullptr) [[likely]] {
            reg->dispatch_pc(ctx, runtime);
        }
    }

    static constexpr std::array<ps2::ee::FlatFnTable::RecompFn, kMaxRegistries> kThunks = {
        &thunk_entry<0>,  &thunk_entry<1>,  &thunk_entry<2>,  &thunk_entry<3>,
        &thunk_entry<4>,  &thunk_entry<5>,  &thunk_entry<6>,  &thunk_entry<7>,
        &thunk_entry<8>,  &thunk_entry<9>,  &thunk_entry<10>, &thunk_entry<11>,
        &thunk_entry<12>, &thunk_entry<13>, &thunk_entry<14>, &thunk_entry<15>,
    };

    mutable std::mutex                      mutex_{};
    ps2::ee::FlatFnTable*                   table_        = nullptr;
    uint8_t*                                fastmem_base_ = nullptr;
    int                                     slot_idx_     = -1;
    HookId                                  next_hook_id_ = 1u;
    PatchId                                 next_patch_id_ = 1u;
    std::unordered_map<uint32_t, PcChain>   chains_{};
    std::unordered_map<HookId, uint32_t>    hook_pc_index_{};
    std::vector<PatchRecord>                patches_{};
};

} // namespace ps2::sdk
