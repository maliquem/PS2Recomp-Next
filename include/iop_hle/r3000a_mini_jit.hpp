// include/iop_hle/r3000a_mini_jit.hpp
#pragma once

#include "iop_hle/iop_core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace ps2::iop {

class IopSubsystem;

struct IopCodeHookContext {
    IopSubsystem* iop         = nullptr;
    uint32_t*     gpr         = nullptr; // 32 GPRs of active R3000aState
    uint32_t      pc          = 0u;      // modifiable: if changed by hook, redirects execution immediately!
    uint32_t      module_base = 0u;
    uint64_t      module_hash = 0u;
};

using IopCodeHookFn = std::function<void(IopCodeHookContext&)>;

struct ResolvedIopCodeHook {
    uint32_t      phys_pc     = 0u;
    uint32_t      module_base = 0u;
    uint64_t      module_hash = 0u;
    IopSubsystem* iop         = nullptr;
    IopCodeHookFn fn{};
};

enum class JitMode : uint8_t {
    ForceInterpreter = 0,
    TieredX64        = 1
};

using JitBlockFn = uint32_t (*)(R3000aState* state, IopCore* core, uint8_t* iop_ram) noexcept;

struct JitStats {
    uint64_t interpreter_insns = 0u;
    uint64_t jit_insns         = 0u;
    uint64_t blocks_compiled   = 0u;
    uint64_t invalidations     = 0u;
    uint64_t cache_flushes     = 0u;
    uint64_t thunk_calls       = 0u;
};

// ============================================================================
// R3000aMiniJit: Full MIPS I Reference Interpreter + Native Win64 x86-64 JIT
// ============================================================================
class R3000aMiniJit {
public:
    static constexpr std::size_t kCodeBufferBytes = 4u * 1024u * 1024u; // 4 MiB RX/RWX buffer
    static constexpr uint16_t    kHotThreshold    = 4u;
    static constexpr uint32_t    kMaxBlockInsns   = 64u;
    static constexpr std::size_t kInsnsPerPage    = IopCore::kPageSize / 4u; // 1024

    explicit R3000aMiniJit(JitMode mode = JitMode::TieredX64);
    ~R3000aMiniJit();

    R3000aMiniJit(const R3000aMiniJit&) = delete;
    R3000aMiniJit& operator=(const R3000aMiniJit&) = delete;

    void set_mode(JitMode mode) noexcept { mode_ = mode; }
    [[nodiscard]] JitMode mode() const noexcept { return mode_; }

    void flush_cache() noexcept;

    // Executes a single MIPS I instruction in the reference interpreter (including O(1) stub thunk check).
    // Returns 1 if an instruction/thunk executed, 0 if halted.
    uint32_t step_interpreter(IopCore& core, R3000aState& state) noexcept;

    // Runs up to max_cycles instructions (stopping early on state.halted or reaching stop_pc).
    // Returns exact number of executed cycles.
    uint32_t run_cycles(
        IopCore&     core,
        R3000aState& state,
        uint32_t     max_cycles,
        uint32_t     stop_pc = 0xFFFFFFFFu) noexcept;

    // Convenience helper to invoke a guest IOP function (e.g., IRX module_start or SIF RPC handler).
    // Sets $pc=entry_pc, $sp=stack_top, $gp=gp_val, $ra=IopCore::kGuestCallReturnPc, $a0..$a3=args,
    // and runs until $pc == kGuestCallReturnPc or max_cycles reached. Returns $v0.
    uint32_t call_guest_function(
        IopCore&     core,
        R3000aState& state,
        uint32_t     entry_pc,
        uint32_t     stack_top,
        uint32_t     gp_val,
        uint32_t     a0 = 0u,
        uint32_t     a1 = 0u,
        uint32_t     a2 = 0u,
        uint32_t     a3 = 0u,
        uint32_t     max_cycles = 2000000u) noexcept;

    [[nodiscard]] const JitStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = JitStats{}; }
    [[nodiscard]] bool has_executable_buffer() const noexcept { return code_buf_ != nullptr; }

    // O(1) page-masked IOP PC code hooks (zero overhead on unhooked pages, deterministic in JIT & Interpreter)
    void add_resolved_code_hook(uint32_t phys_pc, ResolvedIopCodeHook hook);
    void clear_code_hooks() noexcept;
    [[nodiscard]] bool has_code_hook_on_page(uint32_t page_idx) const noexcept {
        return (page_idx < IopCore::kPageCount) && (hooked_page_mask_[page_idx] != 0u);
    }
    [[nodiscard]] bool has_code_hook_at(uint32_t phys_pc) const noexcept;
    [[nodiscard]] std::size_t resolved_code_hook_count() const noexcept { return code_hooks_.size(); }

private:
    struct BlockEntry {
        JitBlockFn fn                     = nullptr;
        uint32_t   expected_pc            = 0u;
        uint32_t   expected_page_gen      = 0u;
        uint32_t   end_page_idx           = 0u;
        uint32_t   expected_end_page_gen  = 0u;
        uint16_t   insn_count             = 0u;
        uint16_t   exec_count             = 0u;
    };

    struct BlockPage {
        std::array<BlockEntry, kInsnsPerPage> entries{};
    };

    BlockEntry* get_or_alloc_entry(uint32_t phys_pc);
    bool compile_block(IopCore& core, uint32_t start_pc, BlockEntry& entry) noexcept;
    bool try_fire_code_hook(R3000aState& state) noexcept;

    JitMode   mode_      = JitMode::TieredX64;
    uint8_t*  code_buf_  = nullptr;
    std::size_t code_cap_  = 0u;
    std::size_t code_used_ = 0u;
    std::array<std::unique_ptr<BlockPage>, IopCore::kPageCount> pages_{};
    std::array<uint8_t, IopCore::kPageCount>                    hooked_page_mask_{};
    std::unordered_map<uint32_t, std::vector<ResolvedIopCodeHook>> code_hooks_{};
    JitStats  stats_{};
};

} // namespace ps2::iop
