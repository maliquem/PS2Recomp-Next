// include/vif_vu1/vu1_micro_jit.hpp
// Dynamic fallback VLIW microcode executor/JIT for runtime-patched VU0/VU1 microcode.
// Checks Vu1AotRegistry first; on miss, hashes code window (instant SMC invalidation),
// lifts via ps2::vu1_aot::build_vu1_cfg, caches flattened basic blocks, and executes with
// 100% bit-exact AOT parity under ScopedPs2Mxcsr.
#pragma once

#include "ee/ee_context.hpp"
#include "ee/fastmem_arena.hpp"
#include "vif_vu1/vu1_aot_registry.hpp"
#include "vif_vu1/vu1_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace ps2::vu1_aot {
struct IrVliwPair;
}

namespace ps2::vu1 {

// Canonical alias matching Section 8.2.3 contract (`ps2::vu1::Vu1Context` & `ps2::vu1::VU1Context`)
using Vu1Context = VU1Context;

class Vu1MicroJit {
public:
    Vu1MicroJit();
    ~Vu1MicroJit() noexcept;

    Vu1MicroJit(const Vu1MicroJit&)            = delete;
    Vu1MicroJit& operator=(const Vu1MicroJit&) = delete;
    Vu1MicroJit(Vu1MicroJit&&) noexcept;
    Vu1MicroJit& operator=(Vu1MicroJit&&) noexcept;

    // Section 8.2.3 primary entry point: executes VU1 microcode starting at `start_pc_bytes`
    // from a 16 KiB code buffer (`vu_code_mem`), checking Vu1AotRegistry first.
    bool execute_dynamic(VU1Context& ctx,
                         const uint8_t* vu_code_mem,
                         uint32_t start_pc_bytes,
                         uint32_t max_steps = 65536u) noexcept;

    // Direct 64-bit VLIW qword micro_mem entry point with explicit hash window (`code_qwords`).
    bool execute_or_compile(VU1Context& ctx,
                            const uint64_t* micro_mem,
                            uint16_t entry_pc_qword,
                            std::size_t code_qwords = 2048u,
                            uint32_t max_steps = 65536u) noexcept;

    // O(1) generation-keyed entry point: replaces 16 KiB microcode hashing with a 1-cycle integer
    // generation comparison across repeated MSCAL/MSCNT kicks until VIF1 MPG / ELF load / reset bumps `micro_mem_gen`.
    bool execute_or_compile_with_generation(VU1Context& ctx,
                                            const uint64_t* micro_mem,
                                            uint16_t entry_pc_qword,
                                            uint64_t micro_mem_gen,
                                            std::size_t code_qwords = 2048u,
                                            uint32_t max_steps = 65536u) noexcept;

    // COP2 VU0 Micro Mode bridge (VCALLMS / VCALLMSR): syncs EEContext VU0 state + 4 KiB
    // VU0 code/data memory in FastMemArena, executes microprogram, and commits state back.
    bool execute_vu0_micro(ps2::ee::EEContext& ee_ctx,
                           ps2::ee::FastMemArena& arena,
                           uint32_t start_pc_bytes,
                           uint32_t max_steps = 65536u) noexcept;

    void clear_cache() noexcept;

    [[nodiscard]] uint64_t    aot_hits() const noexcept       { return aot_hits_; }
    [[nodiscard]] uint64_t    jit_cache_hits() const noexcept { return jit_cache_hits_; }
    [[nodiscard]] uint64_t    jit_compiles() const noexcept   { return jit_compiles_; }
    [[nodiscard]] std::size_t cached_programs() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    uint64_t aot_hits_       = 0u;
    uint64_t jit_cache_hits_ = 0u;
    uint64_t jit_compiles_   = 0u;
};

} // namespace ps2::vu1
