// tests/ps2_fastmem_tests.cpp
// Phase 2 Test Suite Part 1:
// - 4 GiB Hardware-Mirrored FastMemArena (5 RDRAM mirrors, 2 SPRAM mirrors + 48 KiB guard, 3 VU mirrors)
// - Zero-leak teardown verification across repeated init/shutdown cycles
// - EEContext::bind_fastmem + DmacWalker live Scratchpad integration
// - Typed MMIO bus routing + Win64 VEH / POSIX SIGSEGV dynamic fault trapping & guard-page traps
// - x86-64 memory instruction decoder coverage
// - Stackful x86-64 MicroFiber ABI preservation (GPRs, XMM6..XMM15, MXCSR FTZ/DAZ, Win64 TEB __chkstk)
// - FlatFnTable O(1) 2-level dispatch, zero-overhead ReplaceHook, thunked Pre/Post hooks

#include "common/spsc_queue.hpp"
#include "ee/dmac_walker.hpp"
#include "ee/ee_context.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "ee/micro_fiber.hpp"

#include <immintrin.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

int g_failures = 0;

#define CHECK_EQ(a, b)                                                                      \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = static_cast<decltype(_va)>(b);                                     \
        if (!(_va == _vb)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL " #a " (" << +_va           \
                      << ") != " #b " (" << +_vb << ")\n";                                  \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_TRUE(c)                                                                       \
    do {                                                                                    \
        if (!(c)) {                                                                         \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL condition " #c "\n";        \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

// Prevent compiler from optimizing away volatile/memory instructions tested under VEH
#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE_FN __attribute__((noinline))
#else
#define NOINLINE_FN __declspec(noinline)
#endif

// ============================================================================
// Test 1: 4 GiB Hardware Mirroring (RDRAM x5, Scratchpad x2, VU0/VU1 x3) + LQ/SQ
// ============================================================================
void test_fastmem_hardware_mirrors() {
    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    CHECK_TRUE(arena.is_initialized());
    CHECK_EQ(arena.mapped_view_count(), 10u);

    uint8_t* base = arena.base();

    // 1. Write via KUSEG 0x00123450, read via all 5 RDRAM mirrors
    constexpr uint32_t kTestOfs = 0x00123450u;
    constexpr uint64_t kMagic64 = 0xDEADBEEFCAFEBABEULL;
    ps2::ee::fastmem_write<uint64_t>(base, 0x00000000u + kTestOfs, kMagic64);
    for (uint32_t seg : ps2::ee::kRdramMirrorOffsets) {
        CHECK_EQ(ps2::ee::fastmem_read<uint64_t>(base, seg + kTestOfs), kMagic64);
    }

    // Write via KSEG1 uncached (0xA0000000), observe instantly at KUSEG cached & KSEG0
    constexpr uint32_t kMagic32 = 0x13579BDFu;
    ps2::ee::fastmem_write<uint32_t>(base, 0xA0000000u + 0x01FFFFF0u, kMagic32);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0x00000000u + 0x01FFFFF0u), kMagic32);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0x20000000u + 0x01FFFFF0u), kMagic32);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0x30000000u + 0x01FFFFF0u), kMagic32);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0x80000000u + 0x01FFFFF0u), kMagic32);

    // 2. Scratchpad mirrors: 0x70000000 <-> 0xF0000000 (full 16 KiB boundary)
    ps2::ee::fastmem_write<uint32_t>(base, 0x70000000u, 0xAABBCCDDu);
    ps2::ee::fastmem_write<uint32_t>(base, 0x70003FFCu, 0x55667788u);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0xF0000000u), 0xAABBCCDDu);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0xF0003FFCu), 0x55667788u);

    ps2::ee::fastmem_write<uint16_t>(base, 0xF0002004u, 0x99AAu);
    CHECK_EQ(ps2::ee::fastmem_read<uint16_t>(base, 0x70002004u), 0x99AAu);

    // 3. VU0/VU1 mirrors: 0x11000000 <-> 0x91000000 <-> 0xB1000000
    ps2::ee::fastmem_write<uint32_t>(base, 0x11000000u + ps2::ee::kVu0CodeOffset, 0x11112222u);
    ps2::ee::fastmem_write<uint32_t>(base, 0x91000000u + ps2::ee::kVu0DataOffset, 0x33334444u);
    ps2::ee::fastmem_write<uint32_t>(base, 0xB1000000u + ps2::ee::kVu1CodeOffset, 0x55556666u);
    ps2::ee::fastmem_write<uint32_t>(base, 0x11000000u + ps2::ee::kVu1DataOffset + 0x3FFCu, 0x77778888u);

    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0xB1000000u + ps2::ee::kVu0CodeOffset), 0x11112222u);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0x11000000u + ps2::ee::kVu0DataOffset), 0x33334444u);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0x91000000u + ps2::ee::kVu1CodeOffset), 0x55556666u);
    CHECK_EQ(ps2::ee::fastmem_read<uint32_t>(base, 0xB1000000u + ps2::ee::kVu1DataOffset + 0x3FFCu), 0x77778888u);

    // 4. R5900 LQ / SQ alignment mask semantics (low 4 bits ignored)
    const __m128i q_in = _mm_setr_epi32(0x11223344, 0x55667788, static_cast<int>(0x99AABBCCu), static_cast<int>(0xDDEEFF00u));
    ps2::ee::fastmem_sq(base, 0x0001000Du, q_in); // Must write to 0x00010000!
    const __m128i q_out = ps2::ee::fastmem_lq(base, 0x80010007u); // Must read from 0x80010000!
    alignas(16) uint32_t lanes[4]{};
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), q_out);
    CHECK_EQ(lanes[0], 0x11223344u);
    CHECK_EQ(lanes[1], 0x55667788u);
    CHECK_EQ(lanes[2], 0x99AABBCCu);
    CHECK_EQ(lanes[3], 0xDDEEFF00u);

    // 5. EEContext::bind_fastmem + DmacWalker reading live FastMem Scratchpad @ 0x70000000
    auto ctx = std::make_unique<ps2::ee::EEContext>();
    ctx->init(nullptr, 0u);
    ctx->bind_fastmem(base);
    CHECK_EQ(ctx->fastmem_base, base);
    CHECK_EQ(ctx->scratchpad_ptr, base + 0x70000000u);

    // Write a 2-QW payload in FastMem Scratchpad @ 0x70000100 and DMA Normal transfer it
    for (uint32_t i = 0u; i < 8u; ++i) {
        arena.write<uint32_t>(0x70000100u + i * 4u, 0xF00D0000u + i);
    }
    alignas(64) std::array<uint8_t, 4096> dma_backing{};
    ps2::runtime::FrameLinearArena dma_arena;
    dma_arena.init(dma_backing.data(), dma_backing.size());
    ps2::ee::DmaChannelRegs dregs{};
    dregs.chcr = (1u << 8u); // MOD=0 Normal, STR=1
    dregs.madr = 0x70000100u;
    dregs.qwc  = 2u;
    const auto xfer = ps2::ee::walk_dma_transfer(*ctx, ps2::ee::DmaChannelId::GIF, dregs, dma_arena, false);
    CHECK_EQ(static_cast<uint8_t>(xfer.status), static_cast<uint8_t>(ps2::ee::DmaWalkStatus::Ok));
    CHECK_EQ(xfer.payload_bytes, 32u);
    CHECK_EQ(xfer.spr_bytes_copied, 32u);
    uint32_t first_word = 0u, last_word = 0u;
    std::memcpy(&first_word, xfer.payload_ptr, 4u);
    std::memcpy(&last_word, xfer.payload_ptr + 28u, 4u);
    CHECK_EQ(first_word, 0xF00D0000u);
    CHECK_EQ(last_word, 0xF00D0007u);

    arena.shutdown();
    CHECK_TRUE(!arena.is_initialized());
}

// ============================================================================
// Test 2: Zero Virtual Address / Placeholder Leaks Across Repeated Init/Shutdown
// ============================================================================
void test_fastmem_zero_va_leaks() {
    for (int iter = 0; iter < 16; ++iter) {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        uint8_t* saved_base = arena.base();
        arena.write<uint32_t>(0x00001000u, static_cast<uint32_t>(0xAA000000u + iter));
        CHECK_EQ(arena.read<uint32_t>(0xA0001000u), static_cast<uint32_t>(0xAA000000u + iter));
        arena.shutdown();
        CHECK_EQ(arena.mapped_view_count(), 0u);
        CHECK_EQ(arena.free_placeholder_count(), 0u);

#if defined(_WIN32)
        // Verify mapped views AND placeholder gaps returned to MEM_FREE
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(saved_base, &mbi, sizeof(mbi)) != 0u) {
            CHECK_EQ(mbi.State, static_cast<DWORD>(MEM_FREE));
        }
        if (VirtualQuery(saved_base + 0x70000000u, &mbi, sizeof(mbi)) != 0u) {
            CHECK_EQ(mbi.State, static_cast<DWORD>(MEM_FREE));
        }
        if (VirtualQuery(saved_base + 0x10000000u, &mbi, sizeof(mbi)) != 0u) {
            CHECK_EQ(mbi.State, static_cast<DWORD>(MEM_FREE));
        }
#else
        (void)saved_base;
#endif
    }
}

// ============================================================================
// Test 3: Typed MMIO Bus, x86-64 Instruction Decoder & Live VEH / Guard Traps
// ============================================================================
struct CustomMmioState {
    uint64_t last_write_val  = 0;
    uint32_t last_write_phys = 0;
    uint8_t  last_write_w    = 0;
    uint64_t read_val        = 0x1122334455667788ULL;
};

uint64_t custom_mmio_read(uint32_t /*phys*/, uint8_t width, void* user) noexcept {
    const auto* st = static_cast<const CustomMmioState*>(user);
    if (width == 1u) return st->read_val & 0xFFULL;
    if (width == 2u) return st->read_val & 0xFFFFULL;
    if (width == 4u) return st->read_val & 0xFFFFFFFFULL;
    return st->read_val;
}

void custom_mmio_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept {
    auto* st            = static_cast<CustomMmioState*>(user);
    st->last_write_phys = phys;
    st->last_write_val  = val;
    st->last_write_w    = width;
}

NOINLINE_FN void veh_store32(uint8_t* base, uint32_t addr, uint32_t val) {
    *reinterpret_cast<volatile uint32_t*>(base + static_cast<std::size_t>(addr)) = val;
}
NOINLINE_FN uint32_t veh_load32(const uint8_t* base, uint32_t addr) {
    return *reinterpret_cast<const volatile uint32_t*>(base + static_cast<std::size_t>(addr));
}
NOINLINE_FN void veh_store64(uint8_t* base, uint32_t addr, uint64_t val) {
    *reinterpret_cast<volatile uint64_t*>(base + static_cast<std::size_t>(addr)) = val;
}
NOINLINE_FN uint64_t veh_load64(const uint8_t* base, uint32_t addr) {
    return *reinterpret_cast<const volatile uint64_t*>(base + static_cast<std::size_t>(addr));
}
NOINLINE_FN void veh_store16(uint8_t* base, uint32_t addr, uint16_t val) {
    *reinterpret_cast<volatile uint16_t*>(base + static_cast<std::size_t>(addr)) = val;
}
NOINLINE_FN uint16_t veh_load16(const uint8_t* base, uint32_t addr) {
    return *reinterpret_cast<const volatile uint16_t*>(base + static_cast<std::size_t>(addr));
}
NOINLINE_FN void veh_store8(uint8_t* base, uint32_t addr, uint8_t val) {
    *reinterpret_cast<volatile uint8_t*>(base + static_cast<std::size_t>(addr)) = val;
}
NOINLINE_FN uint8_t veh_load8(const uint8_t* base, uint32_t addr) {
    return *reinterpret_cast<const volatile uint8_t*>(base + static_cast<std::size_t>(addr));
}

struct GuardCapture {
    uint32_t count      = 0;
    uint32_t last_guest = 0;
    bool     last_write = false;
};

bool test_guard_cb(const ps2::ee::GuardFaultInfo& info, void* user) noexcept {
    auto* cap       = static_cast<GuardCapture*>(user);
    ++cap->count;
    cap->last_guest = info.guest_addr;
    cap->last_write = info.is_write;
    return true; // Skip faulting instruction for test verification
}

void test_mmio_decoder_and_veh_traps() {
    // 1. Direct decoder verification across diverse x86-64 encodings
    {
        // MOV [rcx+rdx], eax -> 89 04 11 (3 bytes)
        const uint8_t insn[] = {0x89u, 0x04u, 0x11u};
        ps2::ee::DecodedX86MemOp op{};
        CHECK_TRUE(ps2::ee::decode_x86_64_mem_insn(insn, sizeof(insn), op));
        CHECK_EQ(op.insn_len, 3u);
        CHECK_EQ(op.width_bytes, 4u);
        CHECK_EQ(op.reg_index, 0u);
        CHECK_TRUE(op.is_write);
    }
    {
        // MOV r11, [r8 + 0x10] -> 4D 8B 58 10 (4 bytes)
        const uint8_t insn[] = {0x4Du, 0x8Bu, 0x58u, 0x10u};
        ps2::ee::DecodedX86MemOp op{};
        CHECK_TRUE(ps2::ee::decode_x86_64_mem_insn(insn, sizeof(insn), op));
        CHECK_EQ(op.insn_len, 4u);
        CHECK_EQ(op.width_bytes, 8u);
        CHECK_EQ(op.reg_index, 11u);
        CHECK_TRUE(!op.is_write);
    }
    {
        // MOVZX eax, word ptr [rcx + 0x12345678] -> 0F B7 81 78 56 34 12 (7 bytes)
        const uint8_t insn[] = {0x0Fu, 0xB7u, 0x81u, 0x78u, 0x56u, 0x34u, 0x12u};
        ps2::ee::DecodedX86MemOp op{};
        CHECK_TRUE(ps2::ee::decode_x86_64_mem_insn(insn, sizeof(insn), op));
        CHECK_EQ(op.insn_len, 7u);
        CHECK_EQ(op.width_bytes, 2u);
        CHECK_EQ(op.dest_width, 4u);
        CHECK_TRUE(op.zero_extend_64);
    }
    {
        // MOV dword ptr [rax], 0xCAFEBABE -> C7 00 BE BA FE CA (6 bytes)
        const uint8_t insn[] = {0xC7u, 0x00u, 0xBEu, 0xBAu, 0xFEu, 0xCAu};
        ps2::ee::DecodedX86MemOp op{};
        CHECK_TRUE(ps2::ee::decode_x86_64_mem_insn(insn, sizeof(insn), op));
        CHECK_EQ(op.insn_len, 6u);
        CHECK_TRUE(op.is_write && op.is_imm_store);
        CHECK_EQ(op.imm_value, 0xCAFEBABEULL);
    }
    {
        // MOVSX r10, byte ptr [rdi] -> 4C 0F BE 17 (4 bytes)
        const uint8_t insn[] = {0x4Cu, 0x0Fu, 0xBEu, 0x17u};
        ps2::ee::DecodedX86MemOp op{};
        CHECK_TRUE(ps2::ee::decode_x86_64_mem_insn(insn, sizeof(insn), op));
        CHECK_EQ(op.insn_len, 4u);
        CHECK_EQ(op.width_bytes, 1u);
        CHECK_EQ(op.dest_width, 8u);
        CHECK_EQ(op.reg_index, 10u);
        CHECK_TRUE(op.sign_extend);
    }

    // 2. Live FastMemArena MMIO Bus + VEH Dynamic Trap + Scratchpad Guard Trap
    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    CHECK_TRUE(arena.enable_fault_trap(true));

    // Direct typed MMIO bus (GS Privileged BGCOLOR & KSEG1 alias)
    arena.mmio().write64(0x120000E0u, 0x0011223344556677ULL);
    CHECK_EQ(arena.mmio().read64(0xB20000E0u), 0x0011223344556677ULL);

    // Custom handler override on 0x1000F000..0x1000F020
    CustomMmioState cst{};
    CHECK_TRUE(arena.register_mmio_handler(0x1000F000u, 0x20u, &custom_mmio_read, &custom_mmio_write, &cst));

    // Live VEH-trapped dynamic stores & loads across 8/16/32/64-bit & KSEG1 alias
    veh_store32(arena.base(), 0xB000F000u, 0xDEADC0DEu);
    CHECK_EQ(cst.last_write_phys, 0x1000F000u);
    CHECK_EQ(cst.last_write_val, 0xDEADC0DEULL);
    CHECK_EQ(cst.last_write_w, 4u);

    CHECK_EQ(veh_load32(arena.base(), 0x1000F000u), 0x55667788u);
    CHECK_EQ(veh_load16(arena.base(), 0x9000F000u), 0x7788u);
    CHECK_EQ(veh_load8(arena.base(), 0xB000F000u), 0x88u);
    CHECK_EQ(veh_load64(arena.base(), 0x1000F000u), 0x1122334455667788ULL);

    // Live VEH-trapped GS Privileged register access via KSEG1 0xB20000E0 (BGCOLOR)
    veh_store64(arena.base(), 0xB20000E0u, 0x0000000000FF8040ULL);
    CHECK_EQ(veh_load64(arena.base(), 0x120000E0u), 0x0000000000FF8040ULL);

    veh_store16(arena.base(), 0x1000F010u, 0x4321u);
    CHECK_EQ(cst.last_write_phys, 0x1000F010u);
    CHECK_EQ(cst.last_write_val, 0x4321ULL);
    CHECK_EQ(cst.last_write_w, 2u);

    veh_store8(arena.base(), 0x1000F012u, 0x5Au);
    CHECK_EQ(cst.last_write_phys, 0x1000F012u);
    CHECK_EQ(cst.last_write_val, 0x5AULL);
    CHECK_EQ(cst.last_write_w, 1u);

    CHECK_TRUE(arena.veh_mmio_trap_count() >= 9u);

    // 3. Out-of-bounds Scratchpad trailing 48 KiB guard page must fault deterministically!
    GuardCapture gcap{};
    arena.set_guard_fault_handler(&test_guard_cb, &gcap);

    const uint32_t oob_read_kuseg = veh_load32(arena.base(), 0x70004000u);
    CHECK_EQ(oob_read_kuseg, 0u);
    CHECK_EQ(gcap.count, 1u);
    CHECK_EQ(gcap.last_guest, 0x70004000u);
    CHECK_TRUE(!gcap.last_write);

    veh_store32(arena.base(), 0xF0004004u, 0x12345678u);
    CHECK_EQ(gcap.count, 2u);
    CHECK_EQ(gcap.last_guest, 0xF0004004u);
    CHECK_TRUE(gcap.last_write);

    CHECK_EQ(arena.veh_guard_trap_count(), 2u);
    CHECK_TRUE(arena.enable_fault_trap(false));
    arena.shutdown();
}

// ============================================================================
// Test 4: Stackful x86-64 MicroFiber (XMM6..15, MXCSR FTZ/DAZ, TEB __chkstk, Bench)
// ============================================================================
struct FiberPingPongState {
    ps2::ee::MicroFiberContext host_ctx{};
    ps2::ee::MicroFiber        fiber_a{};
    ps2::ee::MicroFiber        fiber_b{};
    int                        rounds         = 0;
    int                        max_rounds     = 0;
    bool                       chkstk_ok_a    = false;
    bool                       chkstk_ok_b    = false;
    bool                       mxcsr_ftz_ok   = false;
    bool                       xmm_preserve_ok = true;
};

NOINLINE_FN float compute_denormal_mul(float a, float b) {
    volatile float va = a;
    volatile float vb = b;
    return va * vb;
}

NOINLINE_FN void fiber_a_entry(void* user) {
    auto* st = static_cast<FiberPingPongState*>(user);

    // 1. Verify MXCSR has FTZ | DAZ (0x9FC0) enabled natively in hardware
    const uint32_t mx = _mm_getcsr();
    const float flushed = compute_denormal_mul(1.0e-22f, 1.0e-20f); // 1e-42 is subnormal -> flushed to 0!
    st->mxcsr_ftz_ok = ((mx & 0x8040u) == 0x8040u) && (flushed == 0.0f);

    // 2. Force >16 KiB stack frame (__chkstk probe against Win64 TEB StackLimit!)
    volatile uint8_t big_stack[32768];
    for (std::size_t i = 0u; i < sizeof(big_stack); i += 4096u) {
        big_stack[i] = static_cast<uint8_t>(0xA0u + (i >> 12u));
    }
    big_stack[sizeof(big_stack) - 1u] = 0x5Au;

    // 3. Keep live floats across yields (forces Win64 XMM6..XMM15 preservation!)
    __m128 v6  = _mm_setr_ps(1.25f, 2.5f, 3.75f, 4.5f);
    __m128 v7  = _mm_setr_ps(-10.0f, 20.0f, -30.0f, 40.0f);
    __m128 v8  = _mm_setr_ps(0.5f, 1.5f, 2.5f, 3.5f);
    __m128 v9  = _mm_setr_ps(100.0f, 200.0f, 300.0f, 400.0f);
    __m128 v10 = _mm_setr_ps(7.0f, 8.0f, 9.0f, 10.0f);

    while (st->rounds < st->max_rounds) {
        ++st->rounds;
        ps2::ee::MicroFiber::switch_to(st->fiber_a.context(), st->fiber_b.context());
    }

    // Verify large stack frame and XMM registers remained intact after yields
    bool ok = (big_stack[sizeof(big_stack) - 1u] == 0x5Au);
    for (std::size_t i = 0u; i < sizeof(big_stack); i += 4096u) {
        if (big_stack[i] != static_cast<uint8_t>(0xA0u + (i >> 12u))) ok = false;
    }
    st->chkstk_ok_a = ok;

    const __m128 sum = _mm_add_ps(_mm_add_ps(v6, v7), _mm_add_ps(_mm_add_ps(v8, v9), v10));
    alignas(16) float out[4]{};
    _mm_store_ps(out, sum);
    if (std::fabs(out[0] - 98.75f) > 1e-4f || std::fabs(out[1] - 232.0f) > 1e-4f ||
        std::fabs(out[2] - 285.25f) > 1e-4f || std::fabs(out[3] - 458.0f) > 1e-4f) {
        st->xmm_preserve_ok = false;
    }

    ps2::ee::MicroFiber::switch_to(st->fiber_a.context(), st->host_ctx);
}

NOINLINE_FN void fiber_b_entry(void* user) {
    auto* st = static_cast<FiberPingPongState*>(user);

    // Also allocate >16 KiB stack frame on Fiber B to prove independent TEB bounds
    volatile uint8_t big_stack_b[28672];
    for (std::size_t i = 0u; i < sizeof(big_stack_b); i += 4096u) {
        big_stack_b[i] = static_cast<uint8_t>(0xB0u + (i >> 12u));
    }

    // Clobber volatile & callee-saved XMM registers with different values
    volatile __m128 clobber = _mm_set1_ps(9999.0f);
    (void)clobber;

    while (true) {
        bool ok = true;
        for (std::size_t i = 0u; i < sizeof(big_stack_b); i += 4096u) {
            if (big_stack_b[i] != static_cast<uint8_t>(0xB0u + (i >> 12u))) ok = false;
        }
        st->chkstk_ok_b = ok;
        ps2::ee::MicroFiber::switch_to(st->fiber_b.context(), st->fiber_a.context());
    }
}

void test_micro_fiber_abi_and_perf() {
    const uint32_t host_mxcsr_before = _mm_getcsr();

    FiberPingPongState st{};
    st.max_rounds = 64;
    CHECK_TRUE(st.fiber_a.create(128u * 1024u));
    CHECK_TRUE(st.fiber_b.create(128u * 1024u));

    st.fiber_a.reset(&fiber_a_entry, &st);
    st.fiber_b.reset(&fiber_b_entry, &st);
    ps2::ee::MicroFiber::init_from_current_thread(st.host_ctx);

    ps2::ee::MicroFiber::switch_to(st.host_ctx, st.fiber_a.context());

    CHECK_EQ(st.rounds, 64);
    CHECK_TRUE(st.mxcsr_ftz_ok);
    CHECK_TRUE(st.chkstk_ok_a);
    CHECK_TRUE(st.chkstk_ok_b);
    CHECK_TRUE(st.xmm_preserve_ok);
    CHECK_EQ(_mm_getcsr(), host_mxcsr_before); // Host MXCSR restored intact!

    // Benchmark 200,000 pure user-space cooperative fiber switches (100k round-trips)
    st.rounds     = 0;
    st.max_rounds = 100000;
    st.fiber_a.reset(&fiber_a_entry, &st);
    st.fiber_b.reset(&fiber_b_entry, &st);

    const auto t0 = std::chrono::steady_clock::now();
    ps2::ee::MicroFiber::switch_to(st.host_ctx, st.fiber_a.context());
    const auto t1 = std::chrono::steady_clock::now();

    CHECK_EQ(st.rounds, 100000);
    const double ns_total  = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double ns_switch = ns_total / 200000.0;
    std::cout << "[MicroFiber] 200,000 cooperative switches: " << ns_switch << " ns/switch\n";
    CHECK_TRUE(ns_switch < 200.0); // Generous CI margin; typically ~10-20 ns/switch

    // Verify O(1) reset reuse across 100 cycles without reallocating stack
    const uint64_t orig_base = st.fiber_a.stack_base();
    for (int i = 0; i < 100; ++i) {
        st.rounds     = 0;
        st.max_rounds = 2;
        st.fiber_a.reset(&fiber_a_entry, &st);
        st.fiber_b.reset(&fiber_b_entry, &st);
        ps2::ee::MicroFiber::switch_to(st.host_ctx, st.fiber_a.context());
        CHECK_EQ(st.rounds, 2);
    }
    CHECK_EQ(st.fiber_a.stack_base(), orig_base);
}

// ============================================================================
// Test 5: FlatFnTable O(1) 2-Level Dispatch & Hook Override Layer
// ============================================================================
struct DispatchLog {
    std::vector<uint32_t> events{};
    uint32_t              last_unmapped_pc = 0;
};

void fn_orig_a(ps2::ee::EEContext& ctx, void* rt) {
    static_cast<DispatchLog*>(rt)->events.push_back(100u + (ctx.pc & 0xFFu));
}
void fn_repl_a(ps2::ee::EEContext& ctx, void* rt) {
    static_cast<DispatchLog*>(rt)->events.push_back(200u + (ctx.pc & 0xFFu));
}
void fn_unmapped(ps2::ee::EEContext& ctx, void* rt) {
    auto* log             = static_cast<DispatchLog*>(rt);
    log->last_unmapped_pc = ctx.pc;
    log->events.push_back(999u);
}
void hook_pre(uint32_t /*pc*/, ps2::ee::EEContext& /*ctx*/, void* rt, void* user) {
    static_cast<DispatchLog*>(rt)->events.push_back(*static_cast<uint32_t*>(user));
}
void hook_post(uint32_t /*pc*/, ps2::ee::EEContext& /*ctx*/, void* rt, void* user) {
    static_cast<DispatchLog*>(rt)->events.push_back(*static_cast<uint32_t*>(user) + 1u);
}

void test_flat_fn_table() {
    ps2::ee::FlatFnTable tbl;
    auto ctx = std::make_unique<ps2::ee::EEContext>();
    ctx->init(nullptr, 0u);
    DispatchLog log{};

    tbl.set_unmapped_handler(&fn_unmapped);
    CHECK_EQ(tbl.mapped_page_count(), 0u);

    // Unmapped dispatch hits shared fallback page with 0 allocated L2 pages
    tbl.dispatch(0x00100020u, *ctx, &log);
    CHECK_EQ(log.last_unmapped_pc, 0x00100020u);
    CHECK_EQ(log.events.size(), 1u);
    CHECK_EQ(log.events[0], 999u);
    CHECK_EQ(tbl.mapped_page_count(), 0u);

    // Batch registration & KSEG0/KSEG1 canonicalization
    const std::array<ps2::ee::FlatFnTable::FnRegistration, 2> batch = {{
        {0x00100020u, &fn_orig_a},
        {0x80250040u, &fn_orig_a},
    }};
    tbl.register_batch(batch);
    CHECK_EQ(tbl.mapped_page_count(), 2u);
    CHECK_TRUE(tbl.is_mapped(0x00100020u));
    CHECK_TRUE(tbl.is_mapped(0x80100020u));
    CHECK_TRUE(tbl.is_mapped(0xA0100020u));
    CHECK_EQ(tbl.lookup(0x00100020u), &fn_orig_a);

    log.events.clear();
    tbl.dispatch(0x80100020u, *ctx, &log);
    CHECK_EQ(log.events.size(), 1u);
    CHECK_EQ(log.events[0], 132u); // 100 + 0x20

    // Zero-overhead ReplaceHook puts replacement directly in L2 slot
    tbl.install_replace_hook(0x00100020u, &fn_repl_a);
    CHECK_EQ(tbl.lookup(0x00100020u), &fn_repl_a); // Direct pointer, ZERO thunk!

    log.events.clear();
    tbl.dispatch(0x00100020u, *ctx, &log);
    CHECK_EQ(log.events.size(), 1u);
    CHECK_EQ(log.events[0], 232u); // 200 + 0x20

    // Pre/Post hook combined with ReplaceHook -> runs pre -> repl -> post
    uint32_t tag = 500u;
    CHECK_TRUE(tbl.install_pre_post_hook(0x00100020u, &hook_pre, &hook_post, &tag));
    log.events.clear();
    tbl.dispatch(0x00100020u, *ctx, &log);
    CHECK_EQ(log.events.size(), 3u);
    CHECK_EQ(log.events[0], 500u);
    CHECK_EQ(log.events[1], 232u);
    CHECK_EQ(log.events[2], 501u);

    // Removing hooks restores original_fn directly into L2 slot
    tbl.remove_hooks(0x00100020u);
    CHECK_EQ(tbl.lookup(0x00100020u), &fn_orig_a);
    log.events.clear();
    tbl.dispatch(0x00100020u, *ctx, &log);
    CHECK_EQ(log.events.size(), 1u);
    CHECK_EQ(log.events[0], 132u);
}

} // namespace

int main() {
    test_fastmem_hardware_mirrors();
    test_fastmem_zero_va_leaks();
    test_mmio_decoder_and_veh_traps();
    test_micro_fiber_abi_and_perf();
    test_flat_fn_table();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_fastmem_tests: all tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_fastmem_tests: " << g_failures << " failure(s).\n";
    return 1;
}
