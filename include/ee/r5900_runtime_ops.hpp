// include/ee/r5900_runtime_ops.hpp
// Self-contained header-only inline C++20/AVX2/SSE4.1 runtime primitives for
// R5900 / MMI0..3 / COP1 (non-IEEE 754) / COP2 (VU0 Macro) AOT-emitted shards.
// Emitted shards compile standalone with `-Iinclude` and ZERO `.lib` dependencies.
#pragma once

#include "common/simd_ps2_math.hpp"
#include "ee/ee_context.hpp"
#include "ee/fastmem_arena.hpp"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace ps2::ee::aot {

// ============================================================================
// Self-Contained Function-Pointer Runtime Bridge (Zero .lib Link Dependencies)
// Passed via `void* runtime_opaque` into `FlatFnTable::RecompFn`.
// ============================================================================
struct RecompRuntimeCtx {
    using RecompFnPtr = void (*)(EEContext&, void*);

    void* user = nullptr;
    const RecompFnPtr* const* fn_l1_pages = nullptr;

    uint64_t (*mmio_read)(void* user, uint32_t guest_addr, uint8_t width) noexcept = nullptr;
    void     (*mmio_write)(void* user, uint32_t guest_addr, uint64_t val, uint8_t width) noexcept = nullptr;
    __m128i  (*mmio_read128)(void* user, uint32_t guest_addr) noexcept = nullptr;
    void     (*mmio_write128)(void* user, uint32_t guest_addr, __m128i val) noexcept = nullptr;
    void     (*dispatch_syscall)(void* user, EEContext& ctx) noexcept = nullptr;
    bool     (*consume_cycles)(void* user, EEContext& ctx, uint32_t cycles, uint32_t resume_pc) noexcept = nullptr;
    void     (*dispatch_indirect)(void* user, uint32_t target_pc, EEContext& ctx, void* runtime_opaque) noexcept = nullptr;
    void     (*exec_vu0_micro)(void* user, EEContext& ctx, uint32_t entry_byte_addr) noexcept = nullptr;
    void     (*set_interrupts_enabled)(void* user, bool enabled) noexcept = nullptr;
};

// Host-side header-only binder connecting FastMemArena, EeKernel, FlatFnTable, and optional Vu1MicroJit.
template <typename ArenaT, typename KernelT, typename FnTableT, typename VuJitT = void>
struct HostRuntimeBinder {
    ArenaT*   arena    = nullptr;
    KernelT*  kernel   = nullptr;
    FnTableT* fn_table = nullptr;
    VuJitT*   vu_jit   = nullptr;

    [[nodiscard]] RecompRuntimeCtx make_ctx() noexcept {
        RecompRuntimeCtx r{};
        r.user = this;
        if (fn_table != nullptr) {
            r.fn_l1_pages = fn_table->l1_pages();
        }

        r.mmio_read = [](void* u, uint32_t addr, uint8_t width) noexcept -> uint64_t {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            return (self->arena != nullptr) ? self->arena->mmio().read_sized(addr, width) : 0ULL;
        };
        r.mmio_write = [](void* u, uint32_t addr, uint64_t val, uint8_t width) noexcept {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            if (self->arena != nullptr) {
                self->arena->mmio().write_sized(addr, val, width);
            }
        };
        r.mmio_read128 = [](void* u, uint32_t addr) noexcept -> __m128i {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            return (self->arena != nullptr) ? self->arena->mmio().read128(addr) : _mm_setzero_si128();
        };
        r.mmio_write128 = [](void* u, uint32_t addr, __m128i val) noexcept {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            if (self->arena != nullptr) {
                self->arena->mmio().write128(addr, val);
            }
        };
        r.dispatch_syscall = [](void* u, EEContext& ctx) noexcept {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            if (self->kernel != nullptr) {
                (void)self->kernel->dispatch_syscall(ctx);
            }
        };
        r.consume_cycles = [](void* u, EEContext& ctx, uint32_t cycles, uint32_t resume_pc) noexcept -> bool {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            ctx.total_cycles += cycles;
            if (self->kernel != nullptr && self->kernel->current_tid() != 0) {
                return self->kernel->consume_cycles(cycles, resume_pc);
            }
            return false;
        };
        r.dispatch_indirect = [](void* u, uint32_t target_pc, EEContext& ctx, void* opaque) noexcept {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            if (self->fn_table != nullptr) {
                self->fn_table->dispatch(target_pc, ctx, opaque);
            }
        };
        r.exec_vu0_micro = [](void* u, EEContext& ctx, uint32_t entry_byte_addr) noexcept {
            if constexpr (!std::is_void_v<VuJitT>) {
                auto* self = static_cast<HostRuntimeBinder*>(u);
                if (self->vu_jit != nullptr && self->arena != nullptr) {
                    (void)self->vu_jit->execute_vu0_micro(ctx, *self->arena, entry_byte_addr);
                }
            } else {
                (void)u;
                (void)ctx;
                (void)entry_byte_addr;
            }
        };
        r.set_interrupts_enabled = [](void* u, bool enabled) noexcept {
            auto* self = static_cast<HostRuntimeBinder*>(u);
            if (self->kernel != nullptr) {
                if (enabled) (void)self->kernel->enable_interrupts();
                else         (void)self->kernel->disable_interrupts();
            }
        };
        return r;
    }
};

// ============================================================================
// 1. 32/64-bit Scalar Integer, Dual-Pipeline MULT/MADD/DIV & PLZCW Helpers
// ============================================================================
[[gnu::always_inline]] inline constexpr uint64_t sext32_u64(uint32_t v) noexcept {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
}

[[gnu::always_inline]] inline constexpr uint64_t sext8_u64(uint8_t v) noexcept {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(v)));
}

[[gnu::always_inline]] inline constexpr uint64_t sext16_u64(uint16_t v) noexcept {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)));
}

[[gnu::always_inline]] inline uint64_t sra32(uint32_t v, uint32_t sh) noexcept {
    return sext32_u64(static_cast<uint32_t>(static_cast<int32_t>(v) >> (sh & 31u)));
}

[[gnu::always_inline]] inline uint64_t dsra64(uint64_t v, uint32_t sh) noexcept {
    return static_cast<uint64_t>(static_cast<int64_t>(v) >> (sh & 63u));
}

template <std::size_t Pipe>
[[gnu::always_inline]] inline uint64_t mult_pipe(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept {
    static_assert(Pipe < 2u);
    const int64_t prod = static_cast<int64_t>(static_cast<int32_t>(rs)) *
                         static_cast<int64_t>(static_cast<int32_t>(rt));
    ctx.lo[Pipe] = sext32_u64(static_cast<uint32_t>(prod));
    ctx.hi[Pipe] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32u));
    return ctx.lo[Pipe];
}

template <std::size_t Pipe>
[[gnu::always_inline]] inline uint64_t multu_pipe(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept {
    static_assert(Pipe < 2u);
    const uint64_t prod = static_cast<uint64_t>(rs) * static_cast<uint64_t>(rt);
    ctx.lo[Pipe] = sext32_u64(static_cast<uint32_t>(prod));
    ctx.hi[Pipe] = sext32_u64(static_cast<uint32_t>(prod >> 32u));
    return ctx.lo[Pipe];
}

template <std::size_t Pipe>
[[gnu::always_inline]] inline uint64_t madd_pipe(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept {
    static_assert(Pipe < 2u);
    const uint64_t acc_u = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[Pipe])) << 32u) |
                           static_cast<uint32_t>(ctx.lo[Pipe]);
    const int64_t prod = static_cast<int64_t>(acc_u) +
                         static_cast<int64_t>(static_cast<int32_t>(rs)) *
                         static_cast<int64_t>(static_cast<int32_t>(rt));
    ctx.lo[Pipe] = sext32_u64(static_cast<uint32_t>(prod));
    ctx.hi[Pipe] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32u));
    return ctx.lo[Pipe];
}

template <std::size_t Pipe>
[[gnu::always_inline]] inline uint64_t maddu_pipe(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept {
    static_assert(Pipe < 2u);
    const uint64_t acc = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[Pipe])) << 32u) |
                         static_cast<uint32_t>(ctx.lo[Pipe]);
    const uint64_t prod = acc + static_cast<uint64_t>(rs) * static_cast<uint64_t>(rt);
    ctx.lo[Pipe] = sext32_u64(static_cast<uint32_t>(prod));
    ctx.hi[Pipe] = sext32_u64(static_cast<uint32_t>(prod >> 32u));
    return ctx.lo[Pipe];
}

template <std::size_t Pipe>
[[gnu::always_inline]] inline void div_pipe(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept {
    static_assert(Pipe < 2u);
    const int32_t a = static_cast<int32_t>(rs);
    const int32_t b = static_cast<int32_t>(rt);
    if (b == 0) [[unlikely]] {
        ctx.lo[Pipe] = sext32_u64((a < 0) ? 1u : 0xFFFFFFFFu);
        ctx.hi[Pipe] = sext32_u64(rs);
    } else if (a == std::numeric_limits<int32_t>::min() && b == -1) [[unlikely]] {
        ctx.lo[Pipe] = sext32_u64(0x80000000u);
        ctx.hi[Pipe] = 0u;
    } else {
        ctx.lo[Pipe] = sext32_u64(static_cast<uint32_t>(a / b));
        ctx.hi[Pipe] = sext32_u64(static_cast<uint32_t>(a % b));
    }
}

template <std::size_t Pipe>
[[gnu::always_inline]] inline void divu_pipe(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept {
    static_assert(Pipe < 2u);
    if (rt == 0u) [[unlikely]] {
        ctx.lo[Pipe] = sext32_u64(0xFFFFFFFFu);
        ctx.hi[Pipe] = sext32_u64(rs);
    } else {
        ctx.lo[Pipe] = sext32_u64(rs / rt);
        ctx.hi[Pipe] = sext32_u64(rs % rt);
    }
}

[[gnu::always_inline]] inline uint64_t mult_p0(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept  { return mult_pipe<0>(ctx, rs, rt); }
[[gnu::always_inline]] inline uint64_t mult_p1(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept  { return mult_pipe<1>(ctx, rs, rt); }
[[gnu::always_inline]] inline uint64_t multu_p0(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept { return multu_pipe<0>(ctx, rs, rt); }
[[gnu::always_inline]] inline uint64_t multu_p1(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept { return multu_pipe<1>(ctx, rs, rt); }
[[gnu::always_inline]] inline uint64_t madd_p0(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept  { return madd_pipe<0>(ctx, rs, rt); }
[[gnu::always_inline]] inline uint64_t madd_p1(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept  { return madd_pipe<1>(ctx, rs, rt); }
[[gnu::always_inline]] inline uint64_t maddu_p0(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept { return maddu_pipe<0>(ctx, rs, rt); }
[[gnu::always_inline]] inline uint64_t maddu_p1(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept { return maddu_pipe<1>(ctx, rs, rt); }
[[gnu::always_inline]] inline void     div_p0(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept   { div_pipe<0>(ctx, rs, rt); }
[[gnu::always_inline]] inline void     div_p1(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept   { div_pipe<1>(ctx, rs, rt); }
[[gnu::always_inline]] inline void     divu_p0(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept  { divu_pipe<0>(ctx, rs, rt); }
[[gnu::always_inline]] inline void     divu_p1(EEContext& ctx, uint32_t rs, uint32_t rt) noexcept  { divu_pipe<1>(ctx, rs, rt); }

[[gnu::always_inline]] inline uint32_t count_leading_sign_bits32(int32_t v) noexcept {
    const uint32_t u    = static_cast<uint32_t>(v);
    const uint32_t norm = ((u & 0x80000000u) != 0u) ? ~u : u;
    if (norm == 0u) return 31u;
    return static_cast<uint32_t>(std::countl_zero(norm) - 1);
}

[[gnu::always_inline]] inline uint64_t plzcw(uint64_t rs) noexcept {
    const uint32_t lo_cnt = count_leading_sign_bits32(static_cast<int32_t>(rs & 0xFFFFFFFFULL));
    const uint32_t hi_cnt = count_leading_sign_bits32(static_cast<int32_t>(rs >> 32u));
    return static_cast<uint64_t>(lo_cnt) | (static_cast<uint64_t>(hi_cnt) << 32u);
}

[[gnu::always_inline]] inline void mtsab(EEContext& ctx, uint32_t rs, uint32_t imm) noexcept {
    ctx.sa = ((rs & 0xFu) ^ (imm & 0xFu)) << 3u;
}

[[gnu::always_inline]] inline void mtsah(EEContext& ctx, uint32_t rs, uint32_t imm) noexcept {
    ctx.sa = ((rs & 0x7u) ^ (imm & 0x7u)) << 4u;
}

// ============================================================================
// 2. Unaligned Load / Store Helpers (LWL/LWR/LDL/LDR/SWL/SWR/SDL/SDR)
// ============================================================================
[[gnu::always_inline]] inline uint64_t lwl(const uint8_t* base, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift = (ea & 3u) * 8u;
    const uint32_t memw  = fastmem_read<uint32_t>(base, ea & ~3u);
    const uint32_t mask  = (shift == 24u) ? 0u : (0x00FFFFFFu >> shift);
    return sext32_u64((rt32 & mask) | (memw << (24u - shift)));
}

[[gnu::always_inline]] inline uint64_t lwr(const uint8_t* base, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift = (ea & 3u) * 8u;
    const uint32_t memw  = fastmem_read<uint32_t>(base, ea & ~3u);
    const uint32_t mask  = (shift == 0u) ? 0u : (0xFFFFFFFFu << (32u - shift));
    return sext32_u64((rt32 & mask) | (memw >> shift));
}

[[gnu::always_inline]] inline uint64_t ldl(const uint8_t* base, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift = (ea & 7u) * 8u;
    const uint64_t memd  = fastmem_read<uint64_t>(base, ea & ~7u);
    const uint64_t mask  = (shift == 56u) ? 0ULL : (0x00FFFFFFFFFFFFFFULL >> shift);
    return (rt64 & mask) | (memd << (56u - shift));
}

[[gnu::always_inline]] inline uint64_t ldr(const uint8_t* base, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift = (ea & 7u) * 8u;
    const uint64_t memd  = fastmem_read<uint64_t>(base, ea & ~7u);
    const uint64_t mask  = (shift == 0u) ? 0ULL : (0xFFFFFFFFFFFFFFFFULL << (64u - shift));
    return (rt64 & mask) | (memd >> shift);
}

[[gnu::always_inline]] inline void swl(uint8_t* base, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift = (ea & 3u) * 8u;
    const uint32_t aligned = ea & ~3u;
    const uint32_t cur   = fastmem_read<uint32_t>(base, aligned);
    const uint32_t mask  = (shift == 24u) ? 0u : (0xFFFFFF00u << shift);
    fastmem_write<uint32_t>(base, aligned, (cur & mask) | (rt32 >> (24u - shift)));
}

[[gnu::always_inline]] inline void swr(uint8_t* base, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift = (ea & 3u) * 8u;
    const uint32_t aligned = ea & ~3u;
    const uint32_t cur   = fastmem_read<uint32_t>(base, aligned);
    const uint32_t mask  = (shift == 0u) ? 0u : (0xFFFFFFFFu >> (32u - shift));
    fastmem_write<uint32_t>(base, aligned, (cur & mask) | (rt32 << shift));
}

[[gnu::always_inline]] inline void sdl(uint8_t* base, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift = (ea & 7u) * 8u;
    const uint32_t aligned = ea & ~7u;
    const uint64_t cur   = fastmem_read<uint64_t>(base, aligned);
    const uint64_t mask  = (shift == 56u) ? 0ULL : (0xFFFFFFFFFFFFFF00ULL << shift);
    fastmem_write<uint64_t>(base, aligned, (cur & mask) | (rt64 >> (56u - shift)));
}

[[gnu::always_inline]] inline void sdr(uint8_t* base, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift = (ea & 7u) * 8u;
    const uint32_t aligned = ea & ~7u;
    const uint64_t cur   = fastmem_read<uint64_t>(base, aligned);
    const uint64_t mask  = (shift == 0u) ? 0ULL : (0xFFFFFFFFFFFFFFFFULL >> (64u - shift));
    fastmem_write<uint64_t>(base, aligned, (cur & mask) | (rt64 << shift));
}

// Statically folded MMIO unaligned load/store helpers
[[gnu::always_inline]] inline uint64_t mmio_read_safe(const RecompRuntimeCtx* rctx, uint32_t addr, uint8_t width) noexcept {
    return (rctx != nullptr && rctx->mmio_read != nullptr) ? rctx->mmio_read(rctx->user, addr, width) : 0ULL;
}

[[gnu::always_inline]] inline void mmio_write_safe(const RecompRuntimeCtx* rctx, uint32_t addr, uint64_t val, uint8_t width) noexcept {
    if (rctx != nullptr && rctx->mmio_write != nullptr) {
        rctx->mmio_write(rctx->user, addr, val, width);
    }
}

[[gnu::always_inline]] inline __m128i mmio_read128_safe(const RecompRuntimeCtx* rctx, uint32_t addr) noexcept {
    return (rctx != nullptr && rctx->mmio_read128 != nullptr) ? rctx->mmio_read128(rctx->user, addr) : _mm_setzero_si128();
}

[[gnu::always_inline]] inline void mmio_write128_safe(const RecompRuntimeCtx* rctx, uint32_t addr, __m128i val) noexcept {
    if (rctx != nullptr && rctx->mmio_write128 != nullptr) {
        rctx->mmio_write128(rctx->user, addr, val);
    }
}

[[gnu::always_inline]] inline uint64_t lwl_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift = (ea & 3u) * 8u;
    const uint32_t memw  = static_cast<uint32_t>(mmio_read_safe(rctx, ea & ~3u, 4u));
    const uint32_t mask  = (shift == 24u) ? 0u : (0x00FFFFFFu >> shift);
    return sext32_u64((rt32 & mask) | (memw << (24u - shift)));
}

[[gnu::always_inline]] inline uint64_t lwr_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift = (ea & 3u) * 8u;
    const uint32_t memw  = static_cast<uint32_t>(mmio_read_safe(rctx, ea & ~3u, 4u));
    const uint32_t mask  = (shift == 0u) ? 0u : (0xFFFFFFFFu << (32u - shift));
    return sext32_u64((rt32 & mask) | (memw >> shift));
}

[[gnu::always_inline]] inline uint64_t ldl_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift = (ea & 7u) * 8u;
    const uint64_t memd  = mmio_read_safe(rctx, ea & ~7u, 8u);
    const uint64_t mask  = (shift == 56u) ? 0ULL : (0x00FFFFFFFFFFFFFFULL >> shift);
    return (rt64 & mask) | (memd << (56u - shift));
}

[[gnu::always_inline]] inline uint64_t ldr_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift = (ea & 7u) * 8u;
    const uint64_t memd  = mmio_read_safe(rctx, ea & ~7u, 8u);
    const uint64_t mask  = (shift == 0u) ? 0ULL : (0xFFFFFFFFFFFFFFFFULL << (64u - shift));
    return (rt64 & mask) | (memd >> shift);
}

[[gnu::always_inline]] inline void swl_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift   = (ea & 3u) * 8u;
    const uint32_t aligned = ea & ~3u;
    const uint32_t cur     = static_cast<uint32_t>(mmio_read_safe(rctx, aligned, 4u));
    const uint32_t mask    = (shift == 24u) ? 0u : (0xFFFFFF00u << shift);
    mmio_write_safe(rctx, aligned, (cur & mask) | (rt32 >> (24u - shift)), 4u);
}

[[gnu::always_inline]] inline void swr_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint32_t rt32) noexcept {
    const uint32_t shift   = (ea & 3u) * 8u;
    const uint32_t aligned = ea & ~3u;
    const uint32_t cur     = static_cast<uint32_t>(mmio_read_safe(rctx, aligned, 4u));
    const uint32_t mask    = (shift == 0u) ? 0u : (0xFFFFFFFFu >> (32u - shift));
    mmio_write_safe(rctx, aligned, (cur & mask) | (rt32 << shift), 4u);
}

[[gnu::always_inline]] inline void sdl_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift   = (ea & 7u) * 8u;
    const uint32_t aligned = ea & ~7u;
    const uint64_t cur     = mmio_read_safe(rctx, aligned, 8u);
    const uint64_t mask    = (shift == 56u) ? 0ULL : (0xFFFFFFFFFFFFFF00ULL << shift);
    mmio_write_safe(rctx, aligned, (cur & mask) | (rt64 >> (56u - shift)), 8u);
}

[[gnu::always_inline]] inline void sdr_mmio(const RecompRuntimeCtx* rctx, uint32_t ea, uint64_t rt64) noexcept {
    const uint32_t shift   = (ea & 7u) * 8u;
    const uint32_t aligned = ea & ~7u;
    const uint64_t cur     = mmio_read_safe(rctx, aligned, 8u);
    const uint64_t mask    = (shift == 0u) ? 0ULL : (0xFFFFFFFFFFFFFFFFULL >> (64u - shift));
    mmio_write_safe(rctx, aligned, (cur & mask) | (rt64 << shift), 8u);
}

// ============================================================================
// 3. Full 128-bit R5900 MMI0..MMI3 SSE4.1/AVX2 Helpers
// ============================================================================
namespace detail {

[[gnu::always_inline]] inline int32_t clamp_s32(int64_t v) noexcept {
    if (v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::max();
    }
    if (v < static_cast<int64_t>(std::numeric_limits<int32_t>::min())) {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(v);
}

[[gnu::always_inline]] inline int16_t clamp_s16(int32_t v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

} // namespace detail

[[gnu::always_inline]] inline __m128i paddb(__m128i rs, __m128i rt) noexcept  { return _mm_add_epi8(rs, rt); }
[[gnu::always_inline]] inline __m128i paddh(__m128i rs, __m128i rt) noexcept  { return _mm_add_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i paddw(__m128i rs, __m128i rt) noexcept  { return _mm_add_epi32(rs, rt); }
[[gnu::always_inline]] inline __m128i psubb(__m128i rs, __m128i rt) noexcept  { return _mm_sub_epi8(rs, rt); }
[[gnu::always_inline]] inline __m128i psubh(__m128i rs, __m128i rt) noexcept  { return _mm_sub_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i psubw(__m128i rs, __m128i rt) noexcept  { return _mm_sub_epi32(rs, rt); }
[[gnu::always_inline]] inline __m128i paddsb(__m128i rs, __m128i rt) noexcept { return _mm_adds_epi8(rs, rt); }
[[gnu::always_inline]] inline __m128i paddsh(__m128i rs, __m128i rt) noexcept { return _mm_adds_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i psubsb(__m128i rs, __m128i rt) noexcept { return _mm_subs_epi8(rs, rt); }
[[gnu::always_inline]] inline __m128i psubsh(__m128i rs, __m128i rt) noexcept { return _mm_subs_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i paddub(__m128i rs, __m128i rt) noexcept { return _mm_adds_epu8(rs, rt); }
[[gnu::always_inline]] inline __m128i padduh(__m128i rs, __m128i rt) noexcept { return _mm_adds_epu16(rs, rt); }
[[gnu::always_inline]] inline __m128i psubub(__m128i rs, __m128i rt) noexcept { return _mm_subs_epu8(rs, rt); }
[[gnu::always_inline]] inline __m128i psubuh(__m128i rs, __m128i rt) noexcept { return _mm_subs_epu16(rs, rt); }

// Branchless SSE4.1 32-bit signed/unsigned saturating add/sub
[[gnu::always_inline]] inline __m128i paddsw(__m128i rs, __m128i rt) noexcept {
    const __m128i sum = _mm_add_epi32(rs, rt);
    const __m128i ovf = _mm_and_si128(_mm_xor_si128(rs, sum), _mm_xor_si128(rt, sum));
    const __m128i sat = _mm_add_epi32(_mm_set1_epi32(0x7FFFFFFF), _mm_srli_epi32(rs, 31));
    return _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(sum), _mm_castsi128_ps(sat), _mm_castsi128_ps(ovf)));
}

[[gnu::always_inline]] inline __m128i psubsw(__m128i rs, __m128i rt) noexcept {
    const __m128i dif = _mm_sub_epi32(rs, rt);
    const __m128i ovf = _mm_and_si128(_mm_xor_si128(rs, rt), _mm_xor_si128(rs, dif));
    const __m128i sat = _mm_add_epi32(_mm_set1_epi32(0x7FFFFFFF), _mm_srli_epi32(rs, 31));
    return _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(dif), _mm_castsi128_ps(sat), _mm_castsi128_ps(ovf)));
}

[[gnu::always_inline]] inline __m128i padduw(__m128i rs, __m128i rt) noexcept {
    const __m128i room = _mm_xor_si128(rs, _mm_set1_epi32(-1));
    return _mm_add_epi32(rs, _mm_min_epu32(rt, room));
}

[[gnu::always_inline]] inline __m128i psubuw(__m128i rs, __m128i rt) noexcept {
    return _mm_sub_epi32(_mm_max_epu32(rs, rt), rt);
}

[[gnu::always_inline]] inline __m128i pmaxh(__m128i rs, __m128i rt) noexcept  { return _mm_max_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i pminh(__m128i rs, __m128i rt) noexcept  { return _mm_min_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i pmaxw(__m128i rs, __m128i rt) noexcept  { return _mm_max_epi32(rs, rt); }
[[gnu::always_inline]] inline __m128i pminw(__m128i rs, __m128i rt) noexcept  { return _mm_min_epi32(rs, rt); }
[[gnu::always_inline]] inline __m128i pabsh(__m128i rt) noexcept              { return _mm_abs_epi16(rt); }
[[gnu::always_inline]] inline __m128i pabsw(__m128i rt) noexcept              { return _mm_abs_epi32(rt); }
[[gnu::always_inline]] inline __m128i padsbh(__m128i rs, __m128i rt) noexcept {
    return _mm_blend_epi16(_mm_sub_epi16(rs, rt), _mm_add_epi16(rs, rt), 0xF0);
}

[[gnu::always_inline]] inline __m128i pceqb(__m128i rs, __m128i rt) noexcept  { return _mm_cmpeq_epi8(rs, rt); }
[[gnu::always_inline]] inline __m128i pceqh(__m128i rs, __m128i rt) noexcept  { return _mm_cmpeq_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i pceqw(__m128i rs, __m128i rt) noexcept  { return _mm_cmpeq_epi32(rs, rt); }
[[gnu::always_inline]] inline __m128i pcgtb(__m128i rs, __m128i rt) noexcept  { return _mm_cmpgt_epi8(rs, rt); }
[[gnu::always_inline]] inline __m128i pcgth(__m128i rs, __m128i rt) noexcept  { return _mm_cmpgt_epi16(rs, rt); }
[[gnu::always_inline]] inline __m128i pcgtw(__m128i rs, __m128i rt) noexcept  { return _mm_cmpgt_epi32(rs, rt); }

// R5900 PEXTL/PEXTU order: rt in even lanes [0,2,...], rs in odd lanes [1,3,...]
[[gnu::always_inline]] inline __m128i pextlb(__m128i rs, __m128i rt) noexcept { return _mm_unpacklo_epi8(rt, rs); }
[[gnu::always_inline]] inline __m128i pextlh(__m128i rs, __m128i rt) noexcept { return _mm_unpacklo_epi16(rt, rs); }
[[gnu::always_inline]] inline __m128i pextlw(__m128i rs, __m128i rt) noexcept { return _mm_unpacklo_epi32(rt, rs); }
[[gnu::always_inline]] inline __m128i pextub(__m128i rs, __m128i rt) noexcept { return _mm_unpackhi_epi8(rt, rs); }
[[gnu::always_inline]] inline __m128i pextuh(__m128i rs, __m128i rt) noexcept { return _mm_unpackhi_epi16(rt, rs); }
[[gnu::always_inline]] inline __m128i pextuw(__m128i rs, __m128i rt) noexcept { return _mm_unpackhi_epi32(rt, rs); }

[[gnu::always_inline]] inline __m128i ppacb(__m128i rs, __m128i rt) noexcept {
    const __m128i mask = _mm_set1_epi16(0x00FF);
    return _mm_packus_epi16(_mm_and_si128(rt, mask), _mm_and_si128(rs, mask));
}

[[gnu::always_inline]] inline __m128i ppach(__m128i rs, __m128i rt) noexcept {
    const __m128i mask = _mm_set1_epi32(0x0000FFFF);
    return _mm_packus_epi32(_mm_and_si128(rt, mask), _mm_and_si128(rs, mask));
}

[[gnu::always_inline]] inline __m128i ppacw(__m128i rs, __m128i rt) noexcept {
    return _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(rt), _mm_castsi128_ps(rs), _MM_SHUFFLE(2, 0, 2, 0)));
}

[[gnu::always_inline]] inline __m128i ppac5(__m128i rt) noexcept {
    const __m128i rv = _mm_and_si128(_mm_srli_epi32(rt, 3),  _mm_set1_epi32(0x001F));
    const __m128i gv = _mm_and_si128(_mm_srli_epi32(rt, 6),  _mm_set1_epi32(0x03E0));
    const __m128i bv = _mm_and_si128(_mm_srli_epi32(rt, 9),  _mm_set1_epi32(0x7C00));
    const __m128i av = _mm_and_si128(_mm_srli_epi32(rt, 16), _mm_set1_epi32(0x8000));
    return _mm_or_si128(_mm_or_si128(rv, gv), _mm_or_si128(bv, av));
}

[[gnu::always_inline]] inline __m128i pext5(__m128i rt) noexcept {
    const __m128i rv = _mm_slli_epi32(_mm_and_si128(rt, _mm_set1_epi32(0x001F)), 3);
    const __m128i gv = _mm_slli_epi32(_mm_and_si128(rt, _mm_set1_epi32(0x03E0)), 6);
    const __m128i bv = _mm_slli_epi32(_mm_and_si128(rt, _mm_set1_epi32(0x7C00)), 9);
    const __m128i av = _mm_slli_epi32(_mm_and_si128(rt, _mm_set1_epi32(0x8000)), 16);
    return _mm_or_si128(_mm_or_si128(rv, gv), _mm_or_si128(bv, av));
}

[[gnu::always_inline]] inline __m128i pinth(__m128i rs, __m128i rt) noexcept {
    return _mm_unpacklo_epi16(rt, _mm_srli_si128(rs, 8));
}

[[gnu::always_inline]] inline __m128i pinteh(__m128i rs, __m128i rt) noexcept {
    return _mm_or_si128(_mm_and_si128(rt, _mm_set1_epi32(0x0000FFFF)), _mm_slli_epi32(rs, 16));
}

[[gnu::always_inline]] inline __m128i pexeh(__m128i rt) noexcept {
    return _mm_shufflehi_epi16(_mm_shufflelo_epi16(rt, _MM_SHUFFLE(3, 0, 1, 2)), _MM_SHUFFLE(3, 0, 1, 2));
}

[[gnu::always_inline]] inline __m128i pexch(__m128i rt) noexcept {
    return _mm_shufflehi_epi16(_mm_shufflelo_epi16(rt, _MM_SHUFFLE(3, 1, 2, 0)), _MM_SHUFFLE(3, 1, 2, 0));
}

[[gnu::always_inline]] inline __m128i prevh(__m128i rt) noexcept {
    return _mm_shufflehi_epi16(_mm_shufflelo_epi16(rt, _MM_SHUFFLE(0, 1, 2, 3)), _MM_SHUFFLE(0, 1, 2, 3));
}

[[gnu::always_inline]] inline __m128i pexew(__m128i rt) noexcept  { return _mm_shuffle_epi32(rt, _MM_SHUFFLE(3, 0, 1, 2)); }
[[gnu::always_inline]] inline __m128i pexcw(__m128i rt) noexcept  { return _mm_shuffle_epi32(rt, _MM_SHUFFLE(3, 1, 2, 0)); }
[[gnu::always_inline]] inline __m128i prot3w(__m128i rt) noexcept { return _mm_shuffle_epi32(rt, _MM_SHUFFLE(3, 0, 2, 1)); }
[[gnu::always_inline]] inline __m128i pcpyld(__m128i rs, __m128i rt) noexcept { return _mm_unpacklo_epi64(rt, rs); }
[[gnu::always_inline]] inline __m128i pcpyud(__m128i rs, __m128i rt) noexcept { return _mm_unpackhi_epi64(rs, rt); }
[[gnu::always_inline]] inline __m128i pcpyh(__m128i rt) noexcept  { return _mm_shufflehi_epi16(_mm_shufflelo_epi16(rt, 0), 0); }

[[gnu::always_inline]] inline __m128i pand(__m128i rs, __m128i rt) noexcept { return _mm_and_si128(rs, rt); }
[[gnu::always_inline]] inline __m128i por(__m128i rs, __m128i rt) noexcept  { return _mm_or_si128(rs, rt); }
[[gnu::always_inline]] inline __m128i pxor(__m128i rs, __m128i rt) noexcept { return _mm_xor_si128(rs, rt); }
[[gnu::always_inline]] inline __m128i pnor(__m128i rs, __m128i rt) noexcept {
    return _mm_xor_si128(_mm_or_si128(rs, rt), _mm_set1_epi32(-1));
}

template <int Sa>
[[gnu::always_inline]] inline __m128i psllh(__m128i rt) noexcept { return _mm_slli_epi16(rt, Sa & 0xF); }
template <int Sa>
[[gnu::always_inline]] inline __m128i psrlh(__m128i rt) noexcept { return _mm_srli_epi16(rt, Sa & 0xF); }
template <int Sa>
[[gnu::always_inline]] inline __m128i psrah(__m128i rt) noexcept { return _mm_srai_epi16(rt, Sa & 0xF); }
template <int Sa>
[[gnu::always_inline]] inline __m128i psllw(__m128i rt) noexcept { return _mm_slli_epi32(rt, Sa & 0x1F); }
template <int Sa>
[[gnu::always_inline]] inline __m128i psrlw(__m128i rt) noexcept { return _mm_srli_epi32(rt, Sa & 0x1F); }
template <int Sa>
[[gnu::always_inline]] inline __m128i psraw(__m128i rt) noexcept { return _mm_srai_epi32(rt, Sa & 0x1F); }

[[gnu::always_inline]] inline __m128i psllvw(__m128i rs, __m128i rt) noexcept {
    uint64_t s[2], t[2], r[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        r[i] = sext32_u64(static_cast<uint32_t>(t[i]) << (static_cast<uint32_t>(s[i]) & 31u));
    }
    __m128i out;
    std::memcpy(&out, r, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i psrlvw(__m128i rs, __m128i rt) noexcept {
    uint64_t s[2], t[2], r[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        r[i] = sext32_u64(static_cast<uint32_t>(t[i]) >> (static_cast<uint32_t>(s[i]) & 31u));
    }
    __m128i out;
    std::memcpy(&out, r, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i psravw(__m128i rs, __m128i rt) noexcept {
    uint64_t s[2], t[2], r[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        r[i] = sext32_u64(static_cast<uint32_t>(static_cast<int32_t>(static_cast<uint32_t>(t[i])) >> (static_cast<uint32_t>(s[i]) & 31u)));
    }
    __m128i out;
    std::memcpy(&out, r, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i pmultw(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint32_t s[4], t[4];
    uint64_t out64[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        const int64_t val = static_cast<int64_t>(static_cast<int32_t>(s[i * 2])) *
                            static_cast<int64_t>(static_cast<int32_t>(t[i * 2]));
        ctx.lo[i] = sext32_u64(static_cast<uint32_t>(val));
        ctx.hi[i] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(val) >> 32u));
        out64[i]  = static_cast<uint64_t>(val);
    }
    __m128i out;
    std::memcpy(&out, out64, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i pmaddw(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint32_t s[4], t[4];
    uint64_t out64[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        const int64_t prod = static_cast<int64_t>(static_cast<int32_t>(s[i * 2])) *
                             static_cast<int64_t>(static_cast<int32_t>(t[i * 2]));
        const uint64_t acc_u = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[i])) << 32u) |
                               static_cast<uint32_t>(ctx.lo[i]);
        const int64_t val = static_cast<int64_t>(acc_u) + prod;
        ctx.lo[i] = sext32_u64(static_cast<uint32_t>(val));
        ctx.hi[i] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(val) >> 32u));
        out64[i]  = static_cast<uint64_t>(val);
    }
    __m128i out;
    std::memcpy(&out, out64, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i pmsubw(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint32_t s[4], t[4];
    uint64_t out64[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        const int64_t prod = static_cast<int64_t>(static_cast<int32_t>(s[i * 2])) *
                             static_cast<int64_t>(static_cast<int32_t>(t[i * 2]));
        const uint64_t acc_u = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[i])) << 32u) |
                               static_cast<uint32_t>(ctx.lo[i]);
        const int64_t val = static_cast<int64_t>(acc_u) - prod;
        ctx.lo[i] = sext32_u64(static_cast<uint32_t>(val));
        ctx.hi[i] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(val) >> 32u));
        out64[i]  = static_cast<uint64_t>(val);
    }
    __m128i out;
    std::memcpy(&out, out64, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i pmultuw(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint32_t s[4], t[4];
    uint64_t out64[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        const uint64_t val = static_cast<uint64_t>(s[i * 2]) * static_cast<uint64_t>(t[i * 2]);
        ctx.lo[i] = sext32_u64(static_cast<uint32_t>(val));
        ctx.hi[i] = sext32_u64(static_cast<uint32_t>(val >> 32u));
        out64[i]  = val;
    }
    __m128i out;
    std::memcpy(&out, out64, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i pmadduw(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint32_t s[4], t[4];
    uint64_t out64[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        const uint64_t prod = static_cast<uint64_t>(s[i * 2]) * static_cast<uint64_t>(t[i * 2]);
        const uint64_t acc  = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[i])) << 32u) |
                              static_cast<uint32_t>(ctx.lo[i]);
        const uint64_t val = acc + prod;
        ctx.lo[i] = sext32_u64(static_cast<uint32_t>(val));
        ctx.hi[i] = sext32_u64(static_cast<uint32_t>(val >> 32u));
        out64[i]  = val;
    }
    __m128i out;
    std::memcpy(&out, out64, 16u);
    return out;
}

template <int Mode> // 0=PMULTH, 1=PMADDH, 2=PMSUBH, 3=PHMADH, 4=PHMSBH
[[gnu::always_inline]] inline __m128i pmulh_op(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint16_t s[8], t[8];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    int32_t lo_w[4] = {
        static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[0])),
        static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[0] >> 32u)),
        static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[1])),
        static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[1] >> 32u))
    };
    int32_t hi_w[4] = {
        static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[0])),
        static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[0] >> 32u)),
        static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[1])),
        static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[1] >> 32u))
    };
    int32_t p[8];
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<int32_t>(static_cast<int16_t>(s[i])) *
               static_cast<int32_t>(static_cast<int16_t>(t[i]));
    }
    uint32_t out_w[4]{};
    if constexpr (Mode == 0) {
        lo_w[0] = p[0]; lo_w[1] = p[1]; hi_w[0] = p[2]; hi_w[1] = p[3];
        lo_w[2] = p[4]; lo_w[3] = p[5]; hi_w[2] = p[6]; hi_w[3] = p[7];
        out_w[0] = static_cast<uint32_t>(p[0]); out_w[1] = static_cast<uint32_t>(p[2]);
        out_w[2] = static_cast<uint32_t>(p[4]); out_w[3] = static_cast<uint32_t>(p[6]);
    } else if constexpr (Mode == 1 || Mode == 2) {
        constexpr int sign = (Mode == 1) ? 1 : -1;
        lo_w[0] += sign * p[0]; lo_w[1] += sign * p[1]; hi_w[0] += sign * p[2]; hi_w[1] += sign * p[3];
        lo_w[2] += sign * p[4]; lo_w[3] += sign * p[5]; hi_w[2] += sign * p[6]; hi_w[3] += sign * p[7];
        out_w[0] = static_cast<uint32_t>(lo_w[0]); out_w[1] = static_cast<uint32_t>(hi_w[0]);
        out_w[2] = static_cast<uint32_t>(lo_w[2]); out_w[3] = static_cast<uint32_t>(hi_w[2]);
    } else {
        constexpr int sign = (Mode == 3) ? 1 : -1;
        lo_w[0] = p[1] + sign * p[0]; hi_w[0] = p[3] + sign * p[2];
        lo_w[2] = p[5] + sign * p[4]; hi_w[2] = p[7] + sign * p[6];
        out_w[0] = static_cast<uint32_t>(lo_w[0]); out_w[1] = static_cast<uint32_t>(hi_w[0]);
        out_w[2] = static_cast<uint32_t>(lo_w[2]); out_w[3] = static_cast<uint32_t>(hi_w[2]);
    }
    ctx.lo[0] = static_cast<uint64_t>(static_cast<uint32_t>(lo_w[0])) | (static_cast<uint64_t>(static_cast<uint32_t>(lo_w[1])) << 32u);
    ctx.lo[1] = static_cast<uint64_t>(static_cast<uint32_t>(lo_w[2])) | (static_cast<uint64_t>(static_cast<uint32_t>(lo_w[3])) << 32u);
    ctx.hi[0] = static_cast<uint64_t>(static_cast<uint32_t>(hi_w[0])) | (static_cast<uint64_t>(static_cast<uint32_t>(hi_w[1])) << 32u);
    ctx.hi[1] = static_cast<uint64_t>(static_cast<uint32_t>(hi_w[2])) | (static_cast<uint64_t>(static_cast<uint32_t>(hi_w[3])) << 32u);
    __m128i out;
    std::memcpy(&out, out_w, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i pmulth(EEContext& ctx, __m128i rs, __m128i rt) noexcept { return pmulh_op<0>(ctx, rs, rt); }
[[gnu::always_inline]] inline __m128i pmaddh(EEContext& ctx, __m128i rs, __m128i rt) noexcept { return pmulh_op<1>(ctx, rs, rt); }
[[gnu::always_inline]] inline __m128i pmsubh(EEContext& ctx, __m128i rs, __m128i rt) noexcept { return pmulh_op<2>(ctx, rs, rt); }
[[gnu::always_inline]] inline __m128i phmadh(EEContext& ctx, __m128i rs, __m128i rt) noexcept { return pmulh_op<3>(ctx, rs, rt); }
[[gnu::always_inline]] inline __m128i phmsbh(EEContext& ctx, __m128i rs, __m128i rt) noexcept { return pmulh_op<4>(ctx, rs, rt); }

[[gnu::always_inline]] inline void pdivw(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint32_t s[4], t[4];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        const uint32_t a  = s[i * 2];
        const uint32_t b  = t[i * 2];
        const int32_t  sa = static_cast<int32_t>(a);
        const int32_t  sb = static_cast<int32_t>(b);
        if (sb == 0) [[unlikely]] {
            ctx.lo[i] = sext32_u64((sa < 0) ? 1u : 0xFFFFFFFFu);
            ctx.hi[i] = sext32_u64(a);
        } else if (sa == std::numeric_limits<int32_t>::min() && sb == -1) [[unlikely]] {
            ctx.lo[i] = sext32_u64(0x80000000u);
            ctx.hi[i] = 0u;
        } else {
            ctx.lo[i] = sext32_u64(static_cast<uint32_t>(sa / sb));
            ctx.hi[i] = sext32_u64(static_cast<uint32_t>(sa % sb));
        }
    }
}

[[gnu::always_inline]] inline void pdivuw(EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint32_t s[4], t[4];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    for (int i = 0; i < 2; ++i) {
        const uint32_t a = s[i * 2];
        const uint32_t b = t[i * 2];
        if (b == 0u) [[unlikely]] {
            ctx.lo[i] = sext32_u64(0xFFFFFFFFu);
            ctx.hi[i] = sext32_u64(a);
        } else {
            ctx.lo[i] = sext32_u64(a / b);
            ctx.hi[i] = sext32_u64(a % b);
        }
    }
}

[[gnu::always_inline]] inline void pdivbw(EEContext& ctx, __m128i rs, uint32_t rt32) noexcept {
    uint32_t s[4];
    std::memcpy(s, &rs, 16u);
    const int32_t div16 = static_cast<int16_t>(rt32 & 0xFFFFu);
    uint32_t q[4], rem[4];
    for (int i = 0; i < 4; ++i) {
        const int32_t a = static_cast<int32_t>(s[i]);
        if (div16 == 0) [[unlikely]] {
            q[i]   = (a < 0) ? 1u : 0xFFFFFFFFu;
            rem[i] = s[i];
        } else if (a == std::numeric_limits<int32_t>::min() && div16 == -1) [[unlikely]] {
            q[i]   = 0x80000000u;
            rem[i] = 0u;
        } else {
            q[i]   = static_cast<uint32_t>(a / div16);
            rem[i] = static_cast<uint32_t>(a % div16);
        }
    }
    ctx.lo[0] = static_cast<uint64_t>(q[0]) | (static_cast<uint64_t>(q[1]) << 32u);
    ctx.lo[1] = static_cast<uint64_t>(q[2]) | (static_cast<uint64_t>(q[3]) << 32u);
    ctx.hi[0] = static_cast<uint64_t>(rem[0]) | (static_cast<uint64_t>(rem[1]) << 32u);
    ctx.hi[1] = static_cast<uint64_t>(rem[2]) | (static_cast<uint64_t>(rem[3]) << 32u);
}

[[gnu::always_inline]] inline __m128i pmfhi(const EEContext& ctx) noexcept {
    const uint64_t out64[2] = { ctx.hi[0], ctx.hi[1] };
    __m128i out;
    std::memcpy(&out, out64, 16u);
    return out;
}

[[gnu::always_inline]] inline __m128i pmflo(const EEContext& ctx) noexcept {
    const uint64_t out64[2] = { ctx.lo[0], ctx.lo[1] };
    __m128i out;
    std::memcpy(&out, out64, 16u);
    return out;
}

[[gnu::always_inline]] inline void pmthi(EEContext& ctx, __m128i rs) noexcept {
    uint64_t in64[2];
    std::memcpy(in64, &rs, 16u);
    ctx.hi[0] = in64[0];
    ctx.hi[1] = in64[1];
}

[[gnu::always_inline]] inline void pmtlo(EEContext& ctx, __m128i rs) noexcept {
    uint64_t in64[2];
    std::memcpy(in64, &rs, 16u);
    ctx.lo[0] = in64[0];
    ctx.lo[1] = in64[1];
}

[[gnu::always_inline]] inline __m128i pmfhl(const EEContext& ctx, uint32_t fmt) noexcept {
    __m128i out = _mm_setzero_si128();
    switch (fmt) {
        case 0x00u: { // LW
            const uint32_t out_w[4] = {
                static_cast<uint32_t>(ctx.lo[0]),
                static_cast<uint32_t>(ctx.hi[0]),
                static_cast<uint32_t>(ctx.lo[1]),
                static_cast<uint32_t>(ctx.hi[1])
            };
            std::memcpy(&out, out_w, 16u);
            break;
        }
        case 0x01u: { // UW
            const uint32_t out_w[4] = {
                static_cast<uint32_t>(ctx.lo[0] >> 32u),
                static_cast<uint32_t>(ctx.hi[0] >> 32u),
                static_cast<uint32_t>(ctx.lo[1] >> 32u),
                static_cast<uint32_t>(ctx.hi[1] >> 32u)
            };
            std::memcpy(&out, out_w, 16u);
            break;
        }
        case 0x02u: { // SLW
            const uint64_t v0u = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[0])) << 32u) | static_cast<uint32_t>(ctx.lo[0]);
            const uint64_t v1u = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[1])) << 32u) | static_cast<uint32_t>(ctx.lo[1]);
            const uint64_t out64[2] = {
                sext32_u64(static_cast<uint32_t>(detail::clamp_s32(static_cast<int64_t>(v0u)))),
                sext32_u64(static_cast<uint32_t>(detail::clamp_s32(static_cast<int64_t>(v1u))))
            };
            std::memcpy(&out, out64, 16u);
            break;
        }
        case 0x03u: // LH
        case 0x04u: { // SH
            const int32_t src[8] = {
                static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[0])),
                static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[0] >> 32u)),
                static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[0])),
                static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[0] >> 32u)),
                static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[1])),
                static_cast<int32_t>(static_cast<uint32_t>(ctx.lo[1] >> 32u)),
                static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[1])),
                static_cast<int32_t>(static_cast<uint32_t>(ctx.hi[1] >> 32u))
            };
            uint16_t out_h[8];
            for (int i = 0; i < 8; ++i) {
                out_h[i] = (fmt == 0x04u)
                    ? static_cast<uint16_t>(detail::clamp_s16(src[i]))
                    : static_cast<uint16_t>(src[i] & 0xFFFF);
            }
            std::memcpy(&out, out_h, 16u);
            break;
        }
        default: break;
    }
    return out;
}

[[gnu::always_inline]] inline void pmthl(EEContext& ctx, __m128i rs) noexcept {
    uint32_t in_w[4];
    std::memcpy(in_w, &rs, 16u);
    ctx.lo[0] = (ctx.lo[0] & 0xFFFFFFFF00000000ULL) | in_w[0];
    ctx.hi[0] = (ctx.hi[0] & 0xFFFFFFFF00000000ULL) | in_w[1];
    ctx.lo[1] = (ctx.lo[1] & 0xFFFFFFFF00000000ULL) | in_w[2];
    ctx.hi[1] = (ctx.hi[1] & 0xFFFFFFFF00000000ULL) | in_w[3];
}

[[gnu::always_inline]] inline __m128i qfsrv(const EEContext& ctx, __m128i rs, __m128i rt) noexcept {
    uint64_t s[2], t[2], r[2];
    std::memcpy(s, &rs, 16u);
    std::memcpy(t, &rt, 16u);
    const uint32_t sh = ctx.sa & 127u;
    if (sh == 0u) {
        r[0] = t[0];
        r[1] = t[1];
    } else if (sh < 64u) {
        r[0] = (t[0] >> sh) | (t[1] << (64u - sh));
        r[1] = (t[1] >> sh) | (s[0] << (64u - sh));
    } else if (sh == 64u) {
        r[0] = t[1];
        r[1] = s[0];
    } else {
        const uint32_t b = sh - 64u;
        r[0] = (t[1] >> b) | (s[0] << (64u - b));
        r[1] = (s[0] >> b) | (s[1] << (64u - b));
    }
    __m128i out;
    std::memcpy(&out, r, 16u);
    return out;
}

// ============================================================================
// 4. Non-IEEE 754 COP1 Single-Precision FPU Helpers
// ============================================================================
[[gnu::always_inline]] inline float fpu_add(float a, float b) noexcept {
    return ps2::vu1::vu_clamp_finite_scalar(
        ps2::vu1::vu_clamp_finite_scalar(a) + ps2::vu1::vu_clamp_finite_scalar(b));
}

[[gnu::always_inline]] inline float fpu_sub(float a, float b) noexcept {
    return ps2::vu1::vu_clamp_finite_scalar(
        ps2::vu1::vu_clamp_finite_scalar(a) - ps2::vu1::vu_clamp_finite_scalar(b));
}

[[gnu::always_inline]] inline float fpu_mul(float a, float b) noexcept {
    return ps2::vu1::vu_clamp_finite_scalar(
        ps2::vu1::vu_clamp_finite_scalar(a) * ps2::vu1::vu_clamp_finite_scalar(b));
}

[[gnu::always_inline]] inline float fpu_div(float a, float b) noexcept {
    return ps2::vu1::vu_div(ps2::vu1::vu_clamp_finite_scalar(a), ps2::vu1::vu_clamp_finite_scalar(b));
}

[[gnu::always_inline]] inline float fpu_sqrt(float a) noexcept {
    return ps2::vu1::vu_sqrt(a);
}

[[gnu::always_inline]] inline float fpu_rsqrt(float a, float b) noexcept {
    return ps2::vu1::vu_rsqrt(ps2::vu1::vu_clamp_finite_scalar(a), ps2::vu1::vu_clamp_finite_scalar(b));
}

[[gnu::always_inline]] inline float fpu_abs(float a) noexcept {
    return std::bit_cast<float>(std::bit_cast<uint32_t>(a) & 0x7FFFFFFFu);
}

[[gnu::always_inline]] inline float fpu_neg(float a) noexcept {
    return std::bit_cast<float>(std::bit_cast<uint32_t>(a) ^ 0x80000000u);
}

[[gnu::always_inline]] inline float fpu_max(float a, float b) noexcept {
    const float na = ps2::vu1::vu_clamp_finite_scalar(a);
    const float nb = ps2::vu1::vu_clamp_finite_scalar(b);
    return (na >= nb) ? na : nb;
}

[[gnu::always_inline]] inline float fpu_min(float a, float b) noexcept {
    const float na = ps2::vu1::vu_clamp_finite_scalar(a);
    const float nb = ps2::vu1::vu_clamp_finite_scalar(b);
    return (na <= nb) ? na : nb;
}

[[gnu::always_inline]] inline float fpu_cvt_s_w(float a) noexcept {
    return static_cast<float>(std::bit_cast<int32_t>(a));
}

[[gnu::always_inline]] inline float fpu_cvt_w_s(float v) noexcept {
    const float nv = ps2::vu1::vu_clamp_finite_scalar(v);
    int32_t iv = 0;
    if (nv >= 2147483648.0f) {
        iv = std::numeric_limits<int32_t>::max(); // 0x7FFFFFFF (PS2 saturation)
    } else if (nv < -2147483648.0f) {
        iv = std::numeric_limits<int32_t>::min(); // 0x80000000
    } else {
        iv = static_cast<int32_t>(std::trunc(nv));
    }
    return std::bit_cast<float>(iv);
}

[[gnu::always_inline]] inline void fpu_c_eq(EEContext& ctx, float a, float b) noexcept {
    const float na = ps2::vu1::vu_clamp_finite_scalar(a);
    const float nb = ps2::vu1::vu_clamp_finite_scalar(b);
    if (na == nb) ctx.fcr31 |= 0x00800000u; else ctx.fcr31 &= ~0x00800000u;
}

[[gnu::always_inline]] inline void fpu_c_lt(EEContext& ctx, float a, float b) noexcept {
    const float na = ps2::vu1::vu_clamp_finite_scalar(a);
    const float nb = ps2::vu1::vu_clamp_finite_scalar(b);
    if (na < nb) ctx.fcr31 |= 0x00800000u; else ctx.fcr31 &= ~0x00800000u;
}

[[gnu::always_inline]] inline void fpu_c_le(EEContext& ctx, float a, float b) noexcept {
    const float na = ps2::vu1::vu_clamp_finite_scalar(a);
    const float nb = ps2::vu1::vu_clamp_finite_scalar(b);
    if (na <= nb) ctx.fcr31 |= 0x00800000u; else ctx.fcr31 &= ~0x00800000u;
}

// ============================================================================
// 5. Vectorized COP2 VU0 Macro Mode Helpers
// ============================================================================
[[gnu::always_inline]] inline constexpr uint8_t vu0_ps2_to_x86_mask(uint8_t ps2_dest) noexcept {
    return static_cast<uint8_t>(
        ((ps2_dest & 0x8u) >> 3u) |
        ((ps2_dest & 0x4u) >> 1u) |
        ((ps2_dest & 0x2u) << 1u) |
        ((ps2_dest & 0x1u) << 3u)
    );
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline __m128 vu0_blend(__m128 dst, __m128 src) noexcept {
    constexpr uint8_t kX86 = vu0_ps2_to_x86_mask(Ps2Dest);
    return ps2::vu1::vu_blend_mask<kX86>(dst, src);
}

template <uint8_t Lane>
[[gnu::always_inline]] inline __m128 vu0_bcast(__m128 v) noexcept {
    constexpr int kL = static_cast<int>(Lane & 3u);
    return _mm_shuffle_ps(v, v, _MM_SHUFFLE(kL, kL, kL, kL));
}

template <uint8_t Lane>
[[gnu::always_inline]] inline float vu0_lane(__m128 v) noexcept {
    constexpr int kL = static_cast<int>(Lane & 3u);
    return std::bit_cast<float>(static_cast<uint32_t>(_mm_extract_ps(v, kL)));
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_commit_vf(EEContext& ctx, uint8_t fd, __m128 res, bool update_mac) noexcept {
    constexpr uint8_t kX86 = vu0_ps2_to_x86_mask(Ps2Dest);
    if (update_mac) {
        ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, kX86);
    }
    if (fd != 0u) {
        ctx.vu0_vf[fd] = ps2::vu1::vu_blend_mask<kX86>(ctx.vu0_vf[fd], res);
    }
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_commit_acc(EEContext& ctx, __m128 res, bool update_mac) noexcept {
    constexpr uint8_t kX86 = vu0_ps2_to_x86_mask(Ps2Dest);
    if (update_mac) {
        ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, kX86);
    }
    ctx.vu0_acc = ps2::vu1::vu_blend_mask<kX86>(ctx.vu0_acc, res);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_add(EEContext& ctx, uint8_t fd, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, fd, ps2::vu1::vu_add(ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_sub(EEContext& ctx, uint8_t fd, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, fd, ps2::vu1::vu_sub(ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_mul(EEContext& ctx, uint8_t fd, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, fd, ps2::vu1::vu_mul(ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_madd(EEContext& ctx, uint8_t fd, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, fd, ps2::vu1::vu_madd(ctx.vu0_acc, ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_msub(EEContext& ctx, uint8_t fd, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, fd, ps2::vu1::vu_msub(ctx.vu0_acc, ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_max(EEContext& ctx, uint8_t fd, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, fd, ps2::vu1::vu_max(ctx.vu0_vf[fs], ft), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_mini(EEContext& ctx, uint8_t fd, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, fd, ps2::vu1::vu_min(ctx.vu0_vf[fs], ft), false);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_vadda(EEContext& ctx, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_acc<Ps2Dest>(ctx, ps2::vu1::vu_add(ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_vsuba(EEContext& ctx, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_acc<Ps2Dest>(ctx, ps2::vu1::vu_sub(ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_vmula(EEContext& ctx, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_acc<Ps2Dest>(ctx, ps2::vu1::vu_mul(ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_vmadda(EEContext& ctx, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_acc<Ps2Dest>(ctx, ps2::vu1::vu_madd(ctx.vu0_acc, ctx.vu0_vf[fs], ft), true);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_vmsuba(EEContext& ctx, uint8_t fs, __m128 ft) noexcept {
    vu0_commit_acc<Ps2Dest>(ctx, ps2::vu1::vu_msub(ctx.vu0_acc, ctx.vu0_vf[fs], ft), true);
}

[[gnu::always_inline]] inline void vu0_opmula(EEContext& ctx, uint8_t fs, uint8_t ft) noexcept {
    vu0_commit_acc<0xEu>(ctx, ps2::vu1::vu_opmula(ctx.vu0_vf[fs], ctx.vu0_vf[ft]), false);
}
[[gnu::always_inline]] inline void vu0_opmsub(EEContext& ctx, uint8_t fd, uint8_t fs, uint8_t ft) noexcept {
    vu0_commit_vf<0xEu>(ctx, fd, ps2::vu1::vu_opmsub(ctx.vu0_acc, ctx.vu0_vf[fs], ctx.vu0_vf[ft]), false);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_abs(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_abs(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_ftoi0(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_ftoi0(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_ftoi4(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_ftoi4(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_ftoi12(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_ftoi12(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_ftoi15(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_ftoi15(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_itof0(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_itof0(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_itof4(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_itof4(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_itof12(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_itof12(ctx.vu0_vf[fs]), false);
}
template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_itof15(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_itof15(ctx.vu0_vf[fs]), false);
}

[[gnu::always_inline]] inline void vu0_clipw(EEContext& ctx, uint8_t fs, uint8_t ft) noexcept {
    const uint32_t flags = ps2::vu1::vu_aot_clip_xyz_w(ctx.vu0_vf[fs], ctx.vu0_vf[ft]);
    ctx.vu0_clip = ((ctx.vu0_clip << 6u) | (flags & 0x3Fu)) & 0x00FFFFFFu;
}

template <uint8_t Fsf, uint8_t Ftf>
[[gnu::always_inline]] inline void vu0_div(EEContext& ctx, uint8_t fs, uint8_t ft) noexcept {
    ctx.vu0_q = ps2::vu1::vu_div(vu0_lane<Fsf>(ctx.vu0_vf[fs]), vu0_lane<Ftf>(ctx.vu0_vf[ft]));
}

template <uint8_t Ftf>
[[gnu::always_inline]] inline void vu0_sqrt(EEContext& ctx, uint8_t ft) noexcept {
    ctx.vu0_q = ps2::vu1::vu_sqrt(vu0_lane<Ftf>(ctx.vu0_vf[ft]));
}

template <uint8_t Fsf, uint8_t Ftf>
[[gnu::always_inline]] inline void vu0_rsqrt(EEContext& ctx, uint8_t fs, uint8_t ft) noexcept {
    ctx.vu0_q = ps2::vu1::vu_rsqrt(vu0_lane<Fsf>(ctx.vu0_vf[fs]), vu0_lane<Ftf>(ctx.vu0_vf[ft]));
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_move(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ctx.vu0_vf[fs], false);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_mr32(EEContext& ctx, uint8_t ft, uint8_t fs) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, ps2::vu1::vu_mr32(ctx.vu0_vf[fs]), false);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_lqi(EEContext& ctx, uint8_t ft, uint8_t is) noexcept {
    const uint8_t ir  = static_cast<uint8_t>(is & 0xFu);
    const uint32_t ea = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[ir] & 0xFFu) << 4u);
    vu0_commit_vf<Ps2Dest>(ctx, ft, _mm_castsi128_ps(fastmem_lq(ctx.fastmem_base, ea)), false);
    if (ir != 0u) ctx.vu0_vi[ir] = static_cast<uint16_t>(ctx.vu0_vi[ir] + 1u);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_sqi(EEContext& ctx, uint8_t fs, uint8_t it) noexcept {
    const uint8_t ir  = static_cast<uint8_t>(it & 0xFu);
    const uint32_t ea = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[ir] & 0xFFu) << 4u);
    const __m128 cur  = _mm_castsi128_ps(fastmem_lq(ctx.fastmem_base, ea));
    fastmem_sq(ctx.fastmem_base, ea, _mm_castps_si128(vu0_blend<Ps2Dest>(cur, ctx.vu0_vf[fs])));
    if (ir != 0u) ctx.vu0_vi[ir] = static_cast<uint16_t>(ctx.vu0_vi[ir] + 1u);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_lqd(EEContext& ctx, uint8_t ft, uint8_t is) noexcept {
    const uint8_t ir = static_cast<uint8_t>(is & 0xFu);
    if (ir != 0u) ctx.vu0_vi[ir] = static_cast<uint16_t>(ctx.vu0_vi[ir] - 1u);
    const uint32_t ea = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[ir] & 0xFFu) << 4u);
    vu0_commit_vf<Ps2Dest>(ctx, ft, _mm_castsi128_ps(fastmem_lq(ctx.fastmem_base, ea)), false);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_sqd(EEContext& ctx, uint8_t fs, uint8_t it) noexcept {
    const uint8_t ir = static_cast<uint8_t>(it & 0xFu);
    if (ir != 0u) ctx.vu0_vi[ir] = static_cast<uint16_t>(ctx.vu0_vi[ir] - 1u);
    const uint32_t ea = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[ir] & 0xFFu) << 4u);
    const __m128 cur  = _mm_castsi128_ps(fastmem_lq(ctx.fastmem_base, ea));
    fastmem_sq(ctx.fastmem_base, ea, _mm_castps_si128(vu0_blend<Ps2Dest>(cur, ctx.vu0_vf[fs])));
}

template <uint8_t Fsf>
[[gnu::always_inline]] inline void vu0_mtir(EEContext& ctx, uint8_t it, uint8_t fs) noexcept {
    const uint8_t ir = static_cast<uint8_t>(it & 0xFu);
    if (ir != 0u) {
        const uint32_t bits = std::bit_cast<uint32_t>(vu0_lane<Fsf>(ctx.vu0_vf[fs]));
        ctx.vu0_vi[ir] = static_cast<uint16_t>(bits & 0xFFFFu);
    }
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_mfir(EEContext& ctx, uint8_t ft, uint8_t is) noexcept {
    const int32_t sv    = static_cast<int16_t>(ctx.vu0_vi[is & 0xFu]);
    const __m128  bcast = _mm_castsi128_ps(_mm_set1_epi32(sv));
    vu0_commit_vf<Ps2Dest>(ctx, ft, bcast, false);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_ilwr(EEContext& ctx, uint8_t it, uint8_t is) noexcept {
    const uint8_t ir = static_cast<uint8_t>(it & 0xFu);
    if (ir != 0u) {
        constexpr uint32_t lane = (Ps2Dest & 8u) ? 0u : (Ps2Dest & 4u) ? 1u : (Ps2Dest & 2u) ? 2u : 3u;
        const uint32_t ea = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[is & 0xFu] & 0xFFu) << 4u) + lane * 4u;
        ctx.vu0_vi[ir] = static_cast<uint16_t>(fastmem_read<uint32_t>(ctx.fastmem_base, ea) & 0xFFFFu);
    }
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_iswr(EEContext& ctx, uint8_t it, uint8_t is) noexcept {
    constexpr uint32_t lane = (Ps2Dest & 8u) ? 0u : (Ps2Dest & 4u) ? 1u : (Ps2Dest & 2u) ? 2u : 3u;
    const uint32_t ea = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[is & 0xFu] & 0xFFu) << 4u) + lane * 4u;
    fastmem_write<uint32_t>(ctx.fastmem_base, ea, static_cast<uint32_t>(ctx.vu0_vi[it & 0xFu]));
}

template <uint8_t Fsf>
[[gnu::always_inline]] inline void vu0_rinit(EEContext& ctx, uint8_t fs) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(vu0_lane<Fsf>(ctx.vu0_vf[fs]));
    ctx.vu0_p = std::bit_cast<float>(0x3F800000u | (bits & 0x007FFFFFu));
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_rget(EEContext& ctx, uint8_t ft) noexcept {
    vu0_commit_vf<Ps2Dest>(ctx, ft, _mm_set1_ps(ctx.vu0_p), false);
}

template <uint8_t Ps2Dest>
[[gnu::always_inline]] inline void vu0_rnext(EEContext& ctx, uint8_t ft) noexcept {
    uint32_t r = std::bit_cast<uint32_t>(ctx.vu0_p) & 0x007FFFFFu;
    const uint32_t x = ((r >> 4u) ^ (r >> 22u)) & 1u;
    r = ((r << 1u) | x) & 0x007FFFFFu;
    ctx.vu0_p = std::bit_cast<float>(0x3F800000u | r);
    vu0_commit_vf<Ps2Dest>(ctx, ft, _mm_set1_ps(ctx.vu0_p), false);
}

template <uint8_t Fsf>
[[gnu::always_inline]] inline void vu0_rxor(EEContext& ctx, uint8_t fs) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(vu0_lane<Fsf>(ctx.vu0_vf[fs]));
    const uint32_t r    = (std::bit_cast<uint32_t>(ctx.vu0_p) ^ bits) & 0x007FFFFFu;
    ctx.vu0_p = std::bit_cast<float>(0x3F800000u | r);
}

[[gnu::always_inline]] inline uint64_t vu0_cfc2(const EEContext& ctx, uint8_t rd) noexcept {
    uint32_t v = 0u;
    if (rd < 16u)       v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(ctx.vu0_vi[rd])));
    else if (rd == 16u) v = ctx.vu0_status;
    else if (rd == 17u) v = ctx.vu0_mac;
    else if (rd == 18u) v = ctx.vu0_clip;
    else if (rd == 20u) v = std::bit_cast<uint32_t>(ctx.vu0_p);
    else if (rd == 21u) v = std::bit_cast<uint32_t>(ctx.vu0_i);
    else if (rd == 22u) v = std::bit_cast<uint32_t>(ctx.vu0_q);
    return sext32_u64(v);
}

[[gnu::always_inline]] inline void vu0_ctc2(EEContext& ctx, uint8_t rd, uint32_t rt32) noexcept {
    if (rd >= 1u && rd < 16u) ctx.vu0_vi[rd] = static_cast<uint16_t>(rt32);
    else if (rd == 16u)       ctx.vu0_status = rt32;
    else if (rd == 17u)       ctx.vu0_mac    = rt32;
    else if (rd == 18u)       ctx.vu0_clip   = rt32 & 0x00FFFFFFu;
    else if (rd == 20u)       ctx.vu0_p      = std::bit_cast<float>(rt32);
    else if (rd == 21u)       ctx.vu0_i      = std::bit_cast<float>(rt32);
    else if (rd == 22u)       ctx.vu0_q      = std::bit_cast<float>(rt32);
}

[[gnu::always_inline]] inline uint64_t cop0_mfc0(const EEContext& ctx, uint8_t rd) noexcept {
    uint32_t v = 0u;
    if (rd == 9u)       v = ctx.cop0_count;
    else if (rd == 11u) v = ctx.cop0_compare;
    else if (rd == 12u) v = ctx.cop0_status;
    else if (rd == 13u) v = ctx.cop0_cause;
    else if (rd == 14u) v = ctx.cop0_epc;
    return sext32_u64(v);
}

[[gnu::always_inline]] inline void cop0_mtc0(EEContext& ctx, uint8_t rd, uint32_t rt32) noexcept {
    if (rd == 9u)       ctx.cop0_count   = rt32;
    else if (rd == 11u) ctx.cop0_compare = rt32;
    else if (rd == 12u) ctx.cop0_status  = rt32;
    else if (rd == 13u) ctx.cop0_cause   = rt32;
    else if (rd == 14u) ctx.cop0_epc     = rt32;
}

} // namespace ps2::ee::aot
