// tests/ps2_ee_kernel_tests.cpp
// Phase 2 Test Suite Part 2:
// - Complete Sony PS2 EE OS Kernel (O(1) 128-priority bitmap, preemption, rotate, suspend/waitsuspend, pre-wakeup)
// - Semaphores (FIFO waiters, PollSema, overflow, DeleteSema -> KE_WAIT_DELETE)
// - EventFlags (EA_SINGLE/EA_MULTI, WEF_AND/OR/CLEAR/CLEAR_ALL, ClearEventFlag bitwise AND)
// - Hardware Timers 0..3, INTC (I_STAT W1C / I_MASK toggle / -1 chain stop), DMAC, HSync Alarms & VBlank Start/End
// - Full Sony Numeric Syscall Dispatcher (0x01..0x85, 0xFC/0xFD & negative i* interrupt-safe syscalls)
// - Schema-Versioned PS2S SaveStates (AVX2 LZ4 block codec, XXH3-64 integrity, atomic corrupt rejection,
//   bit-exact multi-thread deterministic replay across fresh FastMemArena/EeKernel instances with 0 host stack ptrs)

#include "common/xxh3_64.hpp"
#include "ee/ee_kernel.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "ee/savestate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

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

// Helper: write a guest struct to RDRAM via FastMemArena
template <typename T>
void write_guest(ps2::ee::FastMemArena& arena, uint32_t addr, const T& val) {
    std::memcpy(arena.base() + static_cast<std::size_t>(addr), &val, sizeof(T));
}

template <typename T>
T read_guest(const ps2::ee::FastMemArena& arena, uint32_t addr) {
    T val{};
    std::memcpy(&val, arena.base() + static_cast<std::size_t>(addr), sizeof(T));
    return val;
}

// ============================================================================
// Test 1: Priority Preemption, Rotate, Pre-Wakeup, Suspend / WAITSUSPEND & ReleaseWait
// ============================================================================
struct SchedTrace {
    std::vector<uint32_t> order{};
    int32_t               low_tid       = 0;
    int32_t               high_tid      = 0;
    int32_t               wait_tid      = 0;
    int32_t               release_rc    = 0;
    int32_t               prewake_cancel = -1;
};

SchedTrace* g_sched_trace = nullptr;

void sched_high_fn(ps2::ee::EEContext& ctx, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    g_sched_trace->order.push_back(10u);
    k->consume_cycles(100u, ctx.pc);
    // Sleep -> will be pre-woken OR suspended in WAITSUSPEND!
    const int32_t rc = k->sleep_thread();
    CHECK_EQ(rc, ps2::ee::KE_OK);
    g_sched_trace->order.push_back(11u);
}

void sched_low_fn(ps2::ee::EEContext& ctx, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    g_sched_trace->order.push_back(20u);

    // Start higher-priority thread (prio 16 < 48): MUST preempt immediately!
    CHECK_EQ(k->start_thread(g_sched_trace->high_tid, 0u), ps2::ee::KE_OK);
    // Resumes here ONLY after high_tid slept!
    g_sched_trace->order.push_back(21u);

    // Suspend sleeping high_tid -> must enter THS_WAITSUSPEND
    CHECK_EQ(k->suspend_thread(g_sched_trace->high_tid), ps2::ee::KE_OK);
    ps2::ee::EeGuestThreadStatus st{};
    CHECK_EQ(k->refer_thread_status(g_sched_trace->high_tid, st), ps2::ee::THS_WAITSUSPEND);

    // Wakeup while WAITSUSPEND -> transitions to THS_SUSPEND (must NOT preempt yet!)
    CHECK_EQ(k->wakeup_thread(g_sched_trace->high_tid), ps2::ee::KE_OK);
    CHECK_EQ(k->refer_thread_status(g_sched_trace->high_tid, st), ps2::ee::THS_SUSPEND);
    g_sched_trace->order.push_back(22u);

    // Pre-wakeup on suspended thread increments wakeup_count -> verify CancelWakeupThread
    CHECK_EQ(k->wakeup_thread(g_sched_trace->high_tid), ps2::ee::KE_OK);
    g_sched_trace->prewake_cancel = k->cancel_wakeup_thread(g_sched_trace->high_tid);

    // Now Resume -> transitions THS_SUSPEND -> THS_READY and immediately preempts low_tid!
    CHECK_EQ(k->resume_thread(g_sched_trace->high_tid), ps2::ee::KE_OK);
    g_sched_trace->order.push_back(23u);
    k->consume_cycles(50u, ctx.pc);
}

void sched_wait_release_fn(ps2::ee::EEContext& /*ctx*/, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    g_sched_trace->release_rc = k->sleep_thread();
}

void test_scheduler_preemption_and_waitsuspend() {
    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    ps2::ee::FlatFnTable tbl;
    ps2::ee::EeKernel kernel(arena, tbl);

    SchedTrace trace{};
    g_sched_trace = &trace;

    tbl.register_fn(0x00100100u, &sched_high_fn);
    tbl.register_fn(0x00100200u, &sched_low_fn);
    tbl.register_fn(0x00100300u, &sched_wait_release_fn);

    ps2::ee::EeGuestThreadParam p_high{};
    p_high.func             = 0x00100100u;
    p_high.stack            = 0x00200000u;
    p_high.stack_size       = 0x4000;
    p_high.initial_priority = 16;
    trace.high_tid = kernel.create_thread(p_high);

    ps2::ee::EeGuestThreadParam p_low{};
    p_low.func             = 0x00100200u;
    p_low.stack            = 0x00210000u;
    p_low.stack_size       = 0x4000;
    p_low.initial_priority = 48;
    trace.low_tid = kernel.create_thread(p_low);

    ps2::ee::EeGuestThreadParam p_wait{};
    p_wait.func             = 0x00100300u;
    p_wait.stack            = 0x00220000u;
    p_wait.stack_size       = 0x4000;
    p_wait.initial_priority = 32;
    trace.wait_tid = kernel.create_thread(p_wait);

    CHECK_EQ(kernel.start_thread(trace.low_tid, 0u), ps2::ee::KE_OK);
    CHECK_EQ(kernel.start_thread(trace.wait_tid, 0u), ps2::ee::KE_OK);
    kernel.run_cycles(10000u);

    // Exact execution sequence: low(20) -> preempt high(10) -> low(21,22) -> resume preempt high(11) -> low(23)
    CHECK_EQ(trace.order.size(), 6u);
    if (trace.order.size() == 6u) {
        CHECK_EQ(trace.order[0], 20u);
        CHECK_EQ(trace.order[1], 10u);
        CHECK_EQ(trace.order[2], 21u);
        CHECK_EQ(trace.order[3], 22u);
        CHECK_EQ(trace.order[4], 11u);
        CHECK_EQ(trace.order[5], 23u);
    }
    CHECK_EQ(trace.prewake_cancel, 1);

    // ReleaseWaitThread on wait_tid must wake it with KE_RELEASE_WAIT
    CHECK_EQ(kernel.release_wait_thread(trace.wait_tid), ps2::ee::KE_OK);
    kernel.run_cycles(5000u);
    CHECK_EQ(trace.release_rc, ps2::ee::KE_RELEASE_WAIT);

    // Delete dormant threads cleanly
    CHECK_EQ(kernel.delete_thread(trace.high_tid), ps2::ee::KE_OK);
    CHECK_EQ(kernel.delete_thread(trace.low_tid), ps2::ee::KE_OK);
    CHECK_EQ(kernel.delete_thread(trace.wait_tid), ps2::ee::KE_OK);
}

// ============================================================================
// Test 2: Semaphores & EventFlags (EA_SINGLE, EA_MULTI, WEF_AND/OR/CLEAR/CLEAR_ALL)
// ============================================================================
struct SyncState {
    int32_t               sema_id       = 0;
    int32_t               evf_single_id = 0;
    int32_t               evf_multi_id  = 0;
    std::vector<int32_t>  sema_wake_order{};
    int32_t               evf_multi_err = 0;
    uint32_t              res_w1        = 0;
    uint32_t              res_w2        = 0;
    int32_t               del_sema_rc   = 0;
};

SyncState* g_sync_state = nullptr;

void sema_waiter_fn(ps2::ee::EEContext& ctx, void* rt) {
    auto* k           = static_cast<ps2::ee::EeKernel*>(rt);
    const int32_t tag = ctx.gpr_s32(4u);
    const int32_t rc  = k->wait_sema(g_sync_state->sema_id);
    if (rc == ps2::ee::KE_OK) {
        g_sync_state->sema_wake_order.push_back(tag);
    } else {
        g_sync_state->del_sema_rc = rc;
    }
}

void evf_single_waiter_fn(ps2::ee::EEContext& ctx, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    uint32_t out = 0u;
    const int32_t rc = k->wait_event_flag(g_sync_state->evf_single_id, 0x01u, ps2::ee::WEF_AND, &out);
    if (ctx.gpr_s32(4u) == 2) {
        g_sync_state->evf_multi_err = rc;
    }
}

void evf_multi_waiter_fn(ps2::ee::EEContext& ctx, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    if (ctx.gpr_s32(4u) == 1) {
        // Wait for bits 0x03 (AND) with WEF_CLEAR -> clears ONLY 0x03, leaving bit 0x04 intact!
        CHECK_EQ(k->wait_event_flag(g_sync_state->evf_multi_id, 0x03u,
                                    ps2::ee::WEF_AND | ps2::ee::WEF_CLEAR, &g_sync_state->res_w1),
                 ps2::ee::KE_OK);
    } else {
        // Wait for bit 0x04 (OR) with WEF_CLEAR_ALL -> sees 0x04 still set, then clears all bits!
        CHECK_EQ(k->wait_event_flag(g_sync_state->evf_multi_id, 0x04u,
                                    ps2::ee::WEF_OR | ps2::ee::WEF_CLEAR_ALL, &g_sync_state->res_w2),
                 ps2::ee::KE_OK);
    }
}

void test_semas_and_event_flags() {
    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    ps2::ee::FlatFnTable tbl;
    ps2::ee::EeKernel kernel(arena, tbl);

    SyncState st{};
    g_sync_state = &st;

    tbl.register_fn(0x00101000u, &sema_waiter_fn);
    tbl.register_fn(0x00101100u, &evf_single_waiter_fn);
    tbl.register_fn(0x00101200u, &evf_multi_waiter_fn);

    ps2::ee::EeGuestSemaParam sp{};
    sp.init_count = 0;
    sp.max_count  = 1;
    st.sema_id    = kernel.create_sema(sp);
    CHECK_TRUE(st.sema_id > 0);
    CHECK_EQ(kernel.poll_sema(st.sema_id), ps2::ee::KE_SEMA_ZERO);

    // Spawn 3 FIFO waiters on sema
    ps2::ee::EeGuestThreadParam tp{};
    tp.func             = 0x00101000u;
    tp.stack            = 0x00240000u;
    tp.stack_size       = 0x2000;
    tp.initial_priority = 32;
    const int32_t t1 = kernel.create_thread(tp);
    const int32_t t2 = kernel.create_thread(tp);
    const int32_t t3 = kernel.create_thread(tp);
    CHECK_EQ(kernel.start_thread(t1, 101u), ps2::ee::KE_OK);
    CHECK_EQ(kernel.start_thread(t2, 102u), ps2::ee::KE_OK);
    CHECK_EQ(kernel.start_thread(t3, 103u), ps2::ee::KE_OK);
    kernel.run_cycles(5000u);

    ps2::ee::EeGuestSemaParam sstat{};
    CHECK_EQ(kernel.refer_sema_status(st.sema_id, sstat), st.sema_id);
    CHECK_EQ(sstat.wait_threads, 3);

    // Signal twice -> wakes t1 then t2 in strict FIFO order
    CHECK_EQ(kernel.signal_sema(st.sema_id), ps2::ee::KE_OK);
    CHECK_EQ(kernel.signal_sema(st.sema_id), ps2::ee::KE_OK);
    kernel.run_cycles(5000u);
    CHECK_EQ(st.sema_wake_order.size(), 2u);
    if (st.sema_wake_order.size() == 2u) {
        CHECK_EQ(st.sema_wake_order[0], 101);
        CHECK_EQ(st.sema_wake_order[1], 102);
    }

    // Deleting sema wakes remaining waiter t3 with KE_WAIT_DELETE
    CHECK_EQ(kernel.delete_sema(st.sema_id), ps2::ee::KE_OK);
    kernel.run_cycles(5000u);
    CHECK_EQ(st.del_sema_rc, ps2::ee::KE_WAIT_DELETE);

    // Overflow test
    const int32_t s_ovf = kernel.create_sema(sp);
    CHECK_EQ(kernel.signal_sema(s_ovf), ps2::ee::KE_OK);
    CHECK_EQ(kernel.signal_sema(s_ovf), ps2::ee::KE_SEMA_OVF);

    // EventFlag EA_SINGLE rejection (KE_EVF_MULTI)
    ps2::ee::EeGuestEventFlagParam ep_single{};
    ep_single.attr      = ps2::ee::EA_SINGLE;
    ep_single.init_bits = 0u;
    st.evf_single_id    = kernel.create_event_flag(ep_single);

    tp.func = 0x00101100u;
    const int32_t es1 = kernel.create_thread(tp);
    const int32_t es2 = kernel.create_thread(tp);
    CHECK_EQ(kernel.start_thread(es1, 1u), ps2::ee::KE_OK);
    CHECK_EQ(kernel.start_thread(es2, 2u), ps2::ee::KE_OK);
    kernel.run_cycles(5000u);
    CHECK_EQ(st.evf_multi_err, ps2::ee::KE_EVF_MULTI);
    CHECK_EQ(kernel.set_event_flag(st.evf_single_id, 0x01u), ps2::ee::KE_OK);
    kernel.run_cycles(2000u);

    // EventFlag EA_MULTI + WEF_AND|WEF_CLEAR + WEF_OR|WEF_CLEAR_ALL + ClearEventFlag
    ps2::ee::EeGuestEventFlagParam ep_multi{};
    ep_multi.attr      = ps2::ee::EA_MULTI;
    ep_multi.init_bits = 0u;
    st.evf_multi_id    = kernel.create_event_flag(ep_multi);

    uint32_t poll_out = 0u;
    CHECK_EQ(kernel.poll_event_flag(st.evf_multi_id, 0u, ps2::ee::WEF_AND, &poll_out), ps2::ee::KE_EVF_ILPAT);
    CHECK_EQ(kernel.poll_event_flag(st.evf_multi_id, 0x01u, ps2::ee::WEF_AND, &poll_out), ps2::ee::KE_EVF_COND);

    tp.func = 0x00101200u;
    const int32_t em1 = kernel.create_thread(tp);
    const int32_t em2 = kernel.create_thread(tp);
    CHECK_EQ(kernel.start_thread(em1, 1u), ps2::ee::KE_OK);
    CHECK_EQ(kernel.start_thread(em2, 2u), ps2::ee::KE_OK);
    kernel.run_cycles(5000u);

    // Set bits 0x0F: em1 matches 0x03 (gets 0x0F, clears 0x03 -> leaves 0x0C),
    // then em2 matches 0x04 (gets 0x0C, WEF_CLEAR_ALL -> leaves 0x00)!
    CHECK_EQ(kernel.set_event_flag(st.evf_multi_id, 0x0Fu), ps2::ee::KE_OK);
    kernel.run_cycles(5000u);

    CHECK_EQ(st.res_w1, 0x0Fu);
    CHECK_EQ(st.res_w2, 0x0Cu);

    ps2::ee::EeGuestEventFlagStatus evf_st{};
    CHECK_EQ(kernel.refer_event_flag_status(st.evf_multi_id, evf_st), ps2::ee::KE_OK);
    CHECK_EQ(evf_st.current_bits, 0u);

    // ClearEventFlag bitwise AND test
    CHECK_EQ(kernel.set_event_flag(st.evf_multi_id, 0xFFu), ps2::ee::KE_OK);
    CHECK_EQ(kernel.clear_event_flag(st.evf_multi_id, ~0x0Fu), ps2::ee::KE_OK);
    CHECK_EQ(kernel.refer_event_flag_status(st.evf_multi_id, evf_st), ps2::ee::KE_OK);
    CHECK_EQ(evf_st.current_bits, 0xF0u);
}

// ============================================================================
// Test 3: Hardware Timers 0..3, INTC/DMAC Chains, HSync Alarms & VBlank Clock
// ============================================================================
struct HwIrqTrace {
    int      tim0_hits       = 0;
    int      vblank_s_hits   = 0;
    int      vblank_e_hits   = 0;
    int      alarm_hits      = 0;
    uint64_t alarm_fire_cyc  = 0;
    int      dmac_ch2_hits   = 0;
    int      chain_stopped   = 0;
    int32_t  wake_tid        = 0;
};

void test_timers_intc_dmac_alarms_vblank() {
    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    ps2::ee::FlatFnTable tbl;
    ps2::ee::EeKernel kernel(arena, tbl);

    HwIrqTrace tr{};

    // Register INTC handlers: test chain ordering & -1 stop semantics on INTC_TIM0
    kernel.add_intc_host_handler(
        ps2::ee::INTC_TIM0,
        [](ps2::ee::EeKernel&, int32_t, uint32_t, void* u) -> int32_t {
            ++static_cast<HwIrqTrace*>(u)->tim0_hits;
            return -1; // Stop chain!
        },
        0, 0u, &tr);
    kernel.add_intc_host_handler(
        ps2::ee::INTC_TIM0,
        [](ps2::ee::EeKernel&, int32_t, uint32_t, void* u) -> int32_t {
            ++static_cast<HwIrqTrace*>(u)->chain_stopped; // Must NEVER be called!
            return 0;
        },
        -1, 0u, &tr);

    kernel.add_intc_host_handler(
        ps2::ee::INTC_VBLANK_S,
        [](ps2::ee::EeKernel&, int32_t, uint32_t, void* u) -> int32_t {
            ++static_cast<HwIrqTrace*>(u)->vblank_s_hits;
            return 0;
        },
        0, 0u, &tr);

    kernel.add_intc_host_handler(
        ps2::ee::INTC_VBLANK_E,
        [](ps2::ee::EeKernel&, int32_t, uint32_t, void* u) -> int32_t {
            ++static_cast<HwIrqTrace*>(u)->vblank_e_hits;
            return 0;
        },
        0, 0u, &tr);

    CHECK_EQ(kernel.enable_intc(ps2::ee::INTC_TIM0), 1);
    CHECK_EQ(kernel.enable_intc(ps2::ee::INTC_VBLANK_S), 1);
    CHECK_EQ(kernel.enable_intc(ps2::ee::INTC_VBLANK_E), 1);

    // Verify I_MASK write-1-to-toggle via MMIO (0x1000F010)
    const uint32_t before_mask = arena.mmio().read32(0x1000F010u);
    arena.mmio().write32(0x1000F010u, 1u << ps2::ee::INTC_TIM1);
    CHECK_EQ(arena.mmio().read32(0x1000F010u), before_mask ^ (1u << ps2::ee::INTC_TIM1));
    arena.mmio().write32(0x1000F010u, 1u << ps2::ee::INTC_TIM1); // Toggle back off
    CHECK_EQ(arena.mmio().read32(0x1000F010u), before_mask);

    // Configure Timer 0 via MMIO: BUSCLK/16 (32 EE cycles/tick), COMP=100, ZRET=1, CUE=1, CMPE=1
    // Expected first compare IRQ at 100 * 32 = 3,200 EE cycles!
    arena.mmio().write32(0x10000000u, 0u);    // T0_COUNT = 0
    arena.mmio().write32(0x10000020u, 100u);  // T0_COMP  = 100
    arena.mmio().write32(0x10000010u, 0x01u | (1u << 6u) | (1u << 7u) | (1u << 8u));

    // Set one-shot HSync Alarm for 5 HSyncs (5 * 18,744 = 93,720 EE cycles)
    const int32_t alarm1 = kernel.set_host_alarm(
        5u,
        [](ps2::ee::EeKernel& k, int32_t, uint16_t, uint32_t, void* u) {
            auto* t           = static_cast<HwIrqTrace*>(u);
            ++t->alarm_hits;
            t->alarm_fire_cyc = k.global_cycles();
        },
        0xCAFEu, &tr);
    CHECK_TRUE(alarm1 > 0);

    // Set and immediately cancel a second alarm
    const int32_t alarm2 = kernel.set_host_alarm(
        2u,
        [](ps2::ee::EeKernel&, int32_t, uint16_t, uint32_t, void* u) {
            ++static_cast<HwIrqTrace*>(u)->chain_stopped; // Must NOT fire
        },
        0u, &tr);
    CHECK_EQ(kernel.release_alarm(alarm2), ps2::ee::KE_OK);

    // Run 100,000 cycles: Timer 0 fires every 3,200 cycles (~31 times), Alarm fires at exact 93,720 cycles!
    kernel.run_cycles(100000u);
    CHECK_EQ(tr.tim0_hits, 31); // floor(100000 / 3200) == 31
    CHECK_EQ(tr.chain_stopped, 0);
    CHECK_EQ(tr.alarm_hits, 1);
    CHECK_EQ(tr.alarm_fire_cyc, 5ULL * ps2::ee::kHsyncEeCycles);

    // Stop Timer 0, clear EQUF flag (write-1-to-clear bit 10)
    arena.mmio().write32(0x10000010u, (1u << 10u));
    CHECK_EQ((arena.mmio().read32(0x10000010u) & (1u << 10u)), 0u);

    // DMAC channel 2 handler + D_STAT toggle/clear
    kernel.add_dmac_host_handler(
        2,
        [](ps2::ee::EeKernel&, int32_t, uint32_t, void* u) -> int32_t {
            ++static_cast<HwIrqTrace*>(u)->dmac_ch2_hits;
            return 0;
        },
        0, 0u, &tr);
    CHECK_EQ(kernel.enable_dmac(2), 1);
    kernel.raise_dmac_irq(2);
    CHECK_EQ(tr.dmac_ch2_hits, 1);

    // Run 2 VBlanks + 200,000 cycles to cover both VBlank Start & VBlank End
    const uint64_t csr_field_before = (arena.mmio().gs_priv().csr >> 13u) & 1u;
    kernel.run_until_vblank(2u);
    kernel.run_cycles(200000u);
    CHECK_EQ(kernel.vblank_count(), 2u);
    CHECK_EQ(tr.vblank_s_hits, 2);
    CHECK_EQ(tr.vblank_e_hits, 2);
    CHECK_EQ((arena.mmio().gs_priv().csr >> 13u) & 1u, csr_field_before); // Toggled twice!

    // Self-rescheduling guest HSync Alarm: returns $v0 = 3 on 1st firing (+3 HSyncs) and $v0 = 0 on 2nd firing
    struct SelfReschedTrace {
        int                   hits = 0;
        std::array<int32_t, 2>  ids{};
        std::array<uint64_t, 2> cycles{};
    };
    static SelfReschedTrace s_resched{};
    s_resched = SelfReschedTrace{};

    constexpr uint32_t kPcSelfReschedAlarm = 0x00105000u;
    tbl.register_fn(kPcSelfReschedAlarm, [](ps2::ee::EEContext& c, void* rt) {
        auto* kr = static_cast<ps2::ee::EeKernel*>(rt);
        const int idx = s_resched.hits++;
        if (idx < 2) {
            s_resched.ids[static_cast<std::size_t>(idx)]    = c.gpr_s32(4u);
            s_resched.cycles[static_cast<std::size_t>(idx)] = kr->global_cycles();
        }
        // Return 3 HSyncs on 1st firing, 0 (one-shot stop) on 2nd firing
        c.set_gpr_s32(2u, (idx == 0) ? 3 : 0);
    });

    const uint64_t resched_base_cycle = kernel.global_cycles();
    const int32_t resched_id          = kernel.set_alarm(2u, kPcSelfReschedAlarm, 0x55AAu, 0u);
    CHECK_TRUE(resched_id > 0);

    // Advance 10 HSyncs (187,440 cycles) — must fire at +2 HSyncs and +5 HSyncs, then stop!
    kernel.run_cycles(10ULL * ps2::ee::kHsyncEeCycles);
    CHECK_EQ(s_resched.hits, 2);
    CHECK_EQ(s_resched.ids[0], resched_id);
    CHECK_EQ(s_resched.ids[1], resched_id);
    CHECK_EQ(s_resched.cycles[0], resched_base_cycle + 2ULL * ps2::ee::kHsyncEeCycles);
    CHECK_EQ(s_resched.cycles[1], resched_base_cycle + 5ULL * ps2::ee::kHsyncEeCycles);
}

// ============================================================================
// Test 4: Full Sony Numeric Syscall Dispatcher (0x01..0x85 & negative i*)
// ============================================================================
void guest_sys_worker(ps2::ee::EEContext& ctx, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    // Invoke syscall 0x44 (WaitSema) with $a0 = semid
    const uint32_t semid = ctx.gpr_u32(4u);
    ctx.set_gpr_s32(3u, 0x44);
    ctx.set_gpr_u32(4u, semid);
    const int32_t rc = k->dispatch_syscall(ctx);
    CHECK_EQ(rc, ps2::ee::KE_OK);
    // Write marker 0x77778888 to RDRAM 0x00180000 after waking!
    k->arena().write<uint32_t>(0x00180000u, 0x77778888u);
}

void test_sony_numeric_syscalls() {
    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    ps2::ee::FlatFnTable tbl;
    ps2::ee::EeKernel kernel(arena, tbl);
    tbl.register_fn(0x00102000u, &guest_sys_worker);

    auto ctx = std::make_unique<ps2::ee::EEContext>();
    ctx->init(arena.base(), ps2::ee::kFastMemRdramBytes);
    ctx->bind_fastmem(arena.base());

    // Syscall 0x7F GetMemorySize -> 32 MiB
    ctx->set_gpr_s32(3u, 0x7F);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), static_cast<int32_t>(ps2::ee::kFastMemRdramBytes));
    CHECK_EQ(ctx->gpr_u32(2u), ps2::ee::kFastMemRdramBytes);

    // Syscall 0x7E MachineType -> 0x10000
    ctx->set_gpr_s32(3u, 0x7E);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0x10000);

    // Syscall 0x71 GsPutIMR & 0x70 GsGetIMR
    ctx->set_gpr_s32(3u, 0x71);
    ctx->set_gpr_u32(4u, 0x0900u);
    (void)kernel.dispatch_syscall(*ctx);
    ctx->set_gpr_s32(3u, 0x70);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0x0900);

    // Syscall 0x79 SifSetReg & 0x7A SifGetReg (including commercial 0x80000000 | reg_num flag)
    ctx->set_gpr_s32(3u, 0x79);
    ctx->set_gpr_u32(4u, 0x80000000u | 4u);
    ctx->set_gpr_u32(5u, 0x12345678u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 1);
    ctx->set_gpr_s32(3u, 0x7A);
    ctx->set_gpr_u32(4u, 4u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0x12345678);
    ctx->set_gpr_s32(3u, -0x7A);
    ctx->set_gpr_u32(4u, 0x80000000u | 4u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0x12345678);

    // Syscalls 0x4A/0x4B & 0x6E/0x6F OSD config param round-trip
    arena.write<uint32_t>(0x00150200u, 0xA55A1234u);
    ctx->set_gpr_s32(3u, 0x4A);
    ctx->set_gpr_u32(4u, 0x00150200u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    arena.write<uint32_t>(0x00150204u, 0u);
    ctx->set_gpr_s32(3u, 0x6F);
    ctx->set_gpr_u32(4u, 0x00150204u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    CHECK_EQ(arena.read<uint32_t>(0x00150204u), 0xA55A1234u);

    // Syscall 0x74 SetSyscall custom guest override (and clear back to 0)
    constexpr uint32_t kPcCustomSyscall = 0x00105100u;
    tbl.register_fn(kPcCustomSyscall, [](ps2::ee::EEContext& c, void*) {
        c.set_gpr_s32(2u, static_cast<int32_t>(c.gpr_u32(4u) + 0x100u));
    });
    ctx->set_gpr_s32(3u, 0x74);
    ctx->set_gpr_s32(4u, 0x60);
    ctx->set_gpr_u32(5u, kPcCustomSyscall);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    ctx->set_gpr_s32(3u, 0x60);
    ctx->set_gpr_u32(4u, 0x23u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0x123);
    // Clear override
    ctx->set_gpr_s32(3u, 0x74);
    ctx->set_gpr_s32(4u, 0x60);
    ctx->set_gpr_u32(5u, 0u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    ctx->set_gpr_s32(3u, 0x60);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_ERROR);

    // Syscalls 0x64 FlushCache / -0x68 iFlushCache
    ctx->set_gpr_s32(3u, 0x64);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    ctx->set_gpr_s32(3u, -0x68);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

    // Syscalls 0x5D DisableIntcHandler / 0x5C EnableIntcHandler
    static int s_masked_intc_hits = 0;
    s_masked_intc_hits = 0;
    const int32_t mask_hid = kernel.add_intc_host_handler(
        ps2::ee::INTC_SBUS,
        [](ps2::ee::EeKernel&, int32_t, uint32_t, void*) -> int32_t {
            ++s_masked_intc_hits;
            return 0;
        },
        0, 0u, nullptr);
    CHECK_TRUE(mask_hid > 0);
    CHECK_EQ(kernel.enable_intc(ps2::ee::INTC_SBUS), 1);
    kernel.raise_intc(ps2::ee::INTC_SBUS);
    CHECK_EQ(s_masked_intc_hits, 1);

    // Disable handler via 0x5D -> returns 1 (was enabled), subsequent IRQ skips handler!
    ctx->set_gpr_s32(3u, 0x5D);
    ctx->set_gpr_s32(4u, mask_hid);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 1);
    kernel.raise_intc(ps2::ee::INTC_SBUS);
    CHECK_EQ(s_masked_intc_hits, 1);

    // Re-enable handler via 0x5C -> returns 0 (was disabled), subsequent IRQ runs handler again!
    ctx->set_gpr_s32(3u, 0x5C);
    ctx->set_gpr_s32(4u, mask_hid);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0);
    kernel.raise_intc(ps2::ee::INTC_SBUS);
    CHECK_EQ(s_masked_intc_hits, 2);

    // Syscalls 0x5F DisableDmacHandler / 0x5E EnableDmacHandler
    static int s_masked_dmac_hits = 0;
    s_masked_dmac_hits = 0;
    const int32_t dmac_hid = kernel.add_dmac_host_handler(
        5,
        [](ps2::ee::EeKernel&, int32_t, uint32_t, void*) -> int32_t {
            ++s_masked_dmac_hits;
            return 0;
        },
        0, 0u, nullptr);
    CHECK_TRUE(dmac_hid > 0);
    CHECK_EQ(kernel.enable_dmac(5), 1);
    ctx->set_gpr_s32(3u, 0x5F);
    ctx->set_gpr_s32(4u, dmac_hid);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 1);
    kernel.raise_dmac_irq(5);
    CHECK_EQ(s_masked_dmac_hits, 0);
    ctx->set_gpr_s32(3u, 0x5E);
    ctx->set_gpr_s32(4u, dmac_hid);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0);
    kernel.raise_dmac_irq(5);
    CHECK_EQ(s_masked_dmac_hits, 1);

    // Authentic Alarm syscalls: +0xFC SetAlarm, +0xFE ReleaseAlarm, -0xFD iSetAlarm, -0xFF iReleaseAlarm
    ctx->set_gpr_s32(3u, 0xFC);
    ctx->set_gpr_u32(4u, 4u);
    ctx->set_gpr_u32(5u, kPcCustomSyscall);
    ctx->set_gpr_u32(6u, 0u);
    const int32_t alt_aid1 = kernel.dispatch_syscall(*ctx);
    CHECK_TRUE(alt_aid1 > 0);
    ctx->set_gpr_s32(3u, 0xFE);
    ctx->set_gpr_s32(4u, alt_aid1);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

    ctx->set_gpr_s32(3u, -0xFD);
    ctx->set_gpr_u32(4u, 4u);
    ctx->set_gpr_u32(5u, kPcCustomSyscall);
    ctx->set_gpr_u32(6u, 0u);
    const int32_t alt_aid2 = kernel.dispatch_syscall(*ctx);
    CHECK_TRUE(alt_aid2 > 0);
    ctx->set_gpr_s32(3u, -0xFF);
    ctx->set_gpr_s32(4u, alt_aid2);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

    // Syscall 0x40 CreateSema from guest RDRAM struct + 0x47/-0x48 ReferSemaStatus returning semid
    ps2::ee::EeGuestSemaParam sp{};
    sp.init_count = 0;
    sp.max_count  = 4;
    write_guest(arena, 0x00150000u, sp);
    ctx->set_gpr_s32(3u, 0x40);
    ctx->set_gpr_u32(4u, 0x00150000u);
    const int32_t semid = kernel.dispatch_syscall(*ctx);
    CHECK_TRUE(semid > 0);

    ctx->set_gpr_s32(3u, 0x47);
    ctx->set_gpr_u32(4u, static_cast<uint32_t>(semid));
    ctx->set_gpr_u32(5u, 0x00150040u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), semid);
    const auto sref = read_guest<ps2::ee::EeGuestSemaParam>(arena, 0x00150040u);
    CHECK_EQ(sref.max_count, 4);

    // Syscall 0x20 CreateThread + 0x22 StartThread from guest RDRAM struct
    ps2::ee::EeGuestThreadParam tp{};
    tp.func             = 0x00102000u;
    tp.stack            = 0x00260000u;
    tp.stack_size       = 0x4000;
    tp.initial_priority = 24;
    write_guest(arena, 0x00150100u, tp);
    ctx->set_gpr_s32(3u, 0x20);
    ctx->set_gpr_u32(4u, 0x00150100u);
    const int32_t tid = kernel.dispatch_syscall(*ctx);
    CHECK_TRUE(tid > 0);

    ctx->set_gpr_s32(3u, 0x22);
    ctx->set_gpr_u32(4u, static_cast<uint32_t>(tid));
    ctx->set_gpr_u32(5u, static_cast<uint32_t>(semid));
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

    kernel.run_cycles(2000u);
    CHECK_EQ(arena.read<uint32_t>(0x00180000u), 0u); // Blocked on WaitSema

    // Negative interrupt-safe syscall -0x43 (iSignalSema) wakes worker!
    ctx->set_gpr_s32(3u, -0x43);
    ctx->set_gpr_u32(4u, static_cast<uint32_t>(semid));
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

    kernel.run_cycles(2000u);
    CHECK_EQ(arena.read<uint32_t>(0x00180000u), 0x77778888u);

    // Authentic Sony PS2 EventFlag syscalls: 0x50..0x5A & negative -0x51/-0x53/-0x55/-0x58/-0x5A
    {
        ps2::ee::EeGuestEventFlagParam ep{};
        ep.attr      = ps2::ee::EA_MULTI;
        ep.init_bits = 0x0Fu;
        write_guest(arena, 0x00150300u, ep);
        ctx->set_gpr_s32(3u, 0x50); // CreateEventFlag
        ctx->set_gpr_u32(4u, 0x00150300u);
        const int32_t evfid = kernel.dispatch_syscall(*ctx);
        CHECK_TRUE(evfid > 0);

        // 0x54 ClearEventFlag (bitwise AND with ~0x03 -> leaves 0x0C)
        ctx->set_gpr_s32(3u, 0x54);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, ~0x03u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

        // -0x55 iClearEventFlag (bitwise AND with ~0x04 -> leaves 0x08)
        ctx->set_gpr_s32(3u, -0x55);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, ~0x04u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

        // 0x59 ReferEventFlagStatus
        ctx->set_gpr_s32(3u, 0x59);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, 0x00150340u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
        CHECK_EQ(read_guest<ps2::ee::EeGuestEventFlagStatus>(arena, 0x00150340u).current_bits, 0x08u);

        // 16-bit sign-extended 0xFFAD -> -0x53 iSetEventFlag (sets 0x10 -> 0x18)
        ctx->set_gpr_s32(3u, 0xFFAD);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, 0x10u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

        // -0x5A iReferEventFlagStatus (must NOT collide with +0x5A Copy no-op!)
        ctx->set_gpr_s32(3u, -0x5A);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, 0x00150380u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
        CHECK_EQ(read_guest<ps2::ee::EeGuestEventFlagStatus>(arena, 0x00150380u).current_bits, 0x18u);

        // +0x5A Copy / no-op returns KE_OK without clobbering status buffer
        ctx->set_gpr_s32(3u, 0x5A);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);

        // 0x57 PollEventFlag (match 0x08, no clear)
        ctx->set_gpr_s32(3u, 0x57);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, 0x08u);
        ctx->set_gpr_u32(6u, ps2::ee::WEF_AND);
        ctx->set_gpr_u32(7u, 0x001503C0u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
        CHECK_EQ(arena.read<uint32_t>(0x001503C0u), 0x18u);

        // -0x58 iPollEventFlag (match 0x10 with WEF_CLEAR -> clears 0x10, leaves 0x08)
        ctx->set_gpr_s32(3u, -0x58);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, 0x10u);
        ctx->set_gpr_u32(6u, ps2::ee::WEF_AND | ps2::ee::WEF_CLEAR);
        ctx->set_gpr_u32(7u, 0x001503C4u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
        CHECK_EQ(arena.read<uint32_t>(0x001503C4u), 0x18u);

        // 0x56 WaitEventFlag (immediately satisfied by remaining bit 0x08 with WEF_CLEAR)
        ctx->set_gpr_s32(3u, 0x56);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        ctx->set_gpr_u32(5u, 0x08u);
        ctx->set_gpr_u32(6u, ps2::ee::WEF_AND | ps2::ee::WEF_CLEAR);
        ctx->set_gpr_u32(7u, 0x001503C8u);
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
        CHECK_EQ(arena.read<uint32_t>(0x001503C8u), 0x08u);

        // -0x51 iDeleteEventFlag
        ctx->set_gpr_s32(3u, -0x51);
        ctx->set_gpr_u32(4u, static_cast<uint32_t>(evfid));
        CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    }

    // Syscall 0x73 SetVSyncFlag -> verify VBlank writes flag=1 and increments counter!
    arena.write<int32_t>(0x00180100u, 0);
    arena.write<uint64_t>(0x00180108u, 10ULL);
    ctx->set_gpr_s32(3u, 0x73);
    ctx->set_gpr_u32(4u, 0x00180100u);
    ctx->set_gpr_u32(5u, 0x00180108u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    kernel.run_until_vblank(1u);
    CHECK_EQ(arena.read<int32_t>(0x00180100u), 1);
    CHECK_EQ(arena.read<uint64_t>(0x00180108u), 11ULL);

    // Syscalls 0x85 DIntr & 0x84 EIntr
    ctx->set_gpr_s32(3u, 0x85);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 1);
    CHECK_TRUE(!kernel.interrupts_enabled());
    ctx->set_gpr_s32(3u, 0x84);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), 0);
    CHECK_TRUE(kernel.interrupts_enabled());

    // Self-audit regression: IRQ iSuspendThread(current_tid) suspends running thread & Exit(42) halts immediately
    {
        ps2::ee::FastMemArena arena2;
        CHECK_TRUE(arena2.init());
        ps2::ee::FlatFnTable tbl2;
        ps2::ee::EeKernel k2(arena2, tbl2);

        static int32_t s_steps = 0;
        static bool s_post_exit_ran = false;
        s_steps = 0;
        s_post_exit_ran = false;

        tbl2.register_fn(0x00104000u, [](ps2::ee::EEContext& c, void* rt) {
            auto* kr = static_cast<ps2::ee::EeKernel*>(rt);
            for (int i = 0; i < 6; ++i) {
                ++s_steps;
                kr->consume_cycles(5000u, 0x00104000u);
            }
            // Invoke Exit(42) syscall inside guest fiber — must halt immediately!
            c.set_gpr_s32(3u, 0x04);
            c.set_gpr_s32(4u, 42);
            (void)kr->dispatch_syscall(c);
            s_post_exit_ran = true; // Must NEVER execute!
        });

        ps2::ee::EeGuestThreadParam p2{};
        p2.func             = 0x00104000u;
        p2.stack            = 0x002B0000u;
        p2.stack_size       = 0x4000;
        p2.initial_priority = 32;
        const int32_t target_tid = k2.create_thread(p2);
        CHECK_EQ(k2.start_thread(target_tid, 0u), ps2::ee::KE_OK);

        // Alarm at 1 HSync (18,744 cycles) suspends running thread via iSuspendThread!
        CHECK_TRUE(k2.set_host_alarm(
            1u,
            [](ps2::ee::EeKernel& kr, int32_t, uint16_t, uint32_t tid_arg, void*) {
                (void)kr.suspend_thread(static_cast<int32_t>(tid_arg), true);
            },
            static_cast<uint32_t>(target_tid)) > 0);

        k2.run_cycles(25000u);
        ps2::ee::EeGuestThreadStatus st2{};
        CHECK_EQ(k2.refer_thread_status(target_tid, st2), ps2::ee::THS_SUSPEND);
        CHECK_EQ(s_steps, 4); // Ran 4*5000=20000 cycles, suspended right after 18,744 HSync alarm!

        // Resume -> completes remaining 2 steps and halts immediately via Exit(42)!
        CHECK_EQ(k2.resume_thread(target_tid), ps2::ee::KE_OK);
        k2.run_cycles(50000u);
        CHECK_EQ(s_steps, 6);
        CHECK_TRUE(k2.is_halted());
        CHECK_EQ(k2.exit_status(), 42);
        CHECK_TRUE(!s_post_exit_ran);
    }
}

// ============================================================================
// Test 5: AVX2 LZ4 Block Codec Edge Cases & Corruption Resistance
// ============================================================================
void test_lz4_codec() {
    // Empty
    {
        auto c = ps2::ee::lz4_compress_block(nullptr, 0u);
        CHECK_TRUE(c.empty());
        CHECK_TRUE(ps2::ee::lz4_decompress_block(nullptr, 0u, nullptr, 0u));
    }

    // Tiny (1..15 bytes)
    for (std::size_t sz = 1u; sz <= 16u; ++sz) {
        std::vector<uint8_t> in(sz);
        for (std::size_t i = 0u; i < sz; ++i) in[i] = static_cast<uint8_t>(i * 17u + 3u);
        auto comp = ps2::ee::lz4_compress_block(in.data(), in.size());
        std::vector<uint8_t> out(sz, 0xCCu);
        CHECK_TRUE(ps2::ee::lz4_decompress_block(comp.data(), comp.size(), out.data(), out.size()));
        CHECK_TRUE(out == in);
    }

    // Long RLE zeroes + patterned memory (1 MiB)
    {
        std::vector<uint8_t> in(1024u * 1024u, 0u);
        for (std::size_t i = 0u; i < 4096u; ++i) {
            in[0x10000u + i] = static_cast<uint8_t>(i & 0x3Fu);
            in[0x50000u + i] = static_cast<uint8_t>((i * 7u) & 0xFFu);
        }
        auto comp = ps2::ee::lz4_compress_block(in.data(), in.size());
        CHECK_TRUE(comp.size() < 32768u); // Massive compression on sparse RAM!
        std::vector<uint8_t> out(in.size(), 0xAAu);
        CHECK_TRUE(ps2::ee::lz4_decompress_block(comp.data(), comp.size(), out.data(), out.size()));
        CHECK_TRUE(out == in);
    }

    // Incompressible PRNG data (64 KiB)
    {
        std::mt19937 rng(0x5A17BEEFu);
        std::vector<uint8_t> in(65536u);
        for (uint8_t& b : in) b = static_cast<uint8_t>(rng() & 0xFFu);
        auto comp = ps2::ee::lz4_compress_block(in.data(), in.size());
        std::vector<uint8_t> out(in.size(), 0u);
        CHECK_TRUE(ps2::ee::lz4_decompress_block(comp.data(), comp.size(), out.data(), out.size()));
        CHECK_TRUE(out == in);
    }

    // Malformed streams (offset == 0, truncated, output overflow) MUST reject safely
    {
        const std::array<uint8_t, 5> bad_zero_ofs = {0x10u, 0x41u, 0x00u, 0x00u, 0x00u};
        std::array<uint8_t, 32> out{};
        CHECK_TRUE(!ps2::ee::lz4_decompress_block(bad_zero_ofs.data(), bad_zero_ofs.size(), out.data(), out.size()));
    }
    {
        const std::array<uint8_t, 3> bad_trunc = {0xF0u, 0xFFu, 0xFFu};
        std::array<uint8_t, 64> out{};
        CHECK_TRUE(!ps2::ee::lz4_decompress_block(bad_trunc.data(), bad_trunc.size(), out.data(), out.size()));
    }
}

// ============================================================================
// Test 6: End-to-End Multi-Thread PS2S SaveState Bit-Exact Deterministic Replay
// Across Fresh FastMemArena + Fresh EeKernel Instances (Zero Host Stack Ptrs!)
// ============================================================================
// Pure guest-state continuation functions (zero host global mutable state!)
// Guest shared state in RDRAM:
//   0x00190000: semid (int32)
//   0x00190004: evfid (int32)
//   0x00190008: shared accumulator (uint32)
//   0x0019000C: timer_irq_count (uint32)
//   0x00190010: alarm_fired_flag (uint32)
//   0x00190014: thread2_done (uint32)
//   0x00190018: thread3_done (uint32)
//   0x0019001C: evf_result_bits (uint32)

constexpr uint32_t kPcT1Loop      = 0x00103000u;
constexpr uint32_t kPcT2Entry     = 0x00103100u;
constexpr uint32_t kPcT2AfterWait = 0x00103104u;
constexpr uint32_t kPcT3Entry     = 0x00103200u;
constexpr uint32_t kPcT3AfterWait = 0x00103204u;
constexpr uint32_t kPcTim0Irq     = 0x00103300u;
constexpr uint32_t kPcAlarmIrq    = 0x00103400u;

void replay_tim0_irq(ps2::ee::EEContext& ctx, void* /*rt*/) {
    uint8_t* base = ctx.fastmem_base;
    const uint32_t prev = ps2::ee::fastmem_read<uint32_t>(base, 0x0019000Cu);
    ps2::ee::fastmem_write<uint32_t>(base, 0x0019000Cu, prev + 1u);
    // Also mutate Scratchpad deterministically
    const uint32_t spr = ps2::ee::fastmem_read<uint32_t>(base, 0x70000040u);
    ps2::ee::fastmem_write<uint32_t>(base, 0x70000040u, spr ^ (0x9E3779B9u + prev));
    ctx.set_gpr_s32(2u, 0);
}

void replay_alarm_irq(ps2::ee::EEContext& ctx, void* rt) {
    auto* k       = static_cast<ps2::ee::EeKernel*>(rt);
    uint8_t* base = ctx.fastmem_base;
    ps2::ee::fastmem_write<uint32_t>(base, 0x00190010u, 0xA1A2A3A4u);
    // Wake Thread 3 via iSetEventFlag (-0x53) from inside the HSync alarm IRQ!
    const uint32_t evfid = ps2::ee::fastmem_read<uint32_t>(base, 0x00190004u);
    ctx.set_gpr_s32(3u, -0x53);
    ctx.set_gpr_u32(4u, evfid);
    ctx.set_gpr_u32(5u, 0x00000005u);
    (void)k->dispatch_syscall(ctx);
}

void replay_t1_loop(ps2::ee::EEContext& ctx, void* rt) {
    auto* k       = static_cast<ps2::ee::EeKernel*>(rt);
    uint8_t* base = ctx.fastmem_base;

    // Iteration counter lives strictly in guest GPR $s0 (reg 16) — ZERO host stack dependency!
    while (ctx.gpr_u32(16u) < 40u) {
        const uint32_t iter = ctx.gpr_u32(16u);
        uint32_t acc        = ps2::ee::fastmem_read<uint32_t>(base, 0x00190008u);
        acc                 = (acc * 1664525u + 1013904223u) ^ iter;
        ps2::ee::fastmem_write<uint32_t>(base, 0x00190008u, acc);
        ps2::ee::fastmem_write<uint32_t>(base, 0x11008000u + iter * 4u, acc); // VU1 code mem
        ctx.set_gpr_u32(16u, iter + 1u);

        // At iter == 25 (AFTER SaveState snapshot!), signal semaphore to wake blocked Thread 2
        if (iter == 25u) {
            const uint32_t semid = ps2::ee::fastmem_read<uint32_t>(base, 0x00190000u);
            ctx.set_gpr_s32(3u, 0x42); // SignalSema
            ctx.set_gpr_u32(4u, semid);
            (void)k->dispatch_syscall(ctx);
        }

        // Consume deterministic cycles and yield with continuation PC == kPcT1Loop
        k->consume_cycles(2000u, kPcT1Loop);
    }
    ctx.pc = ps2::ee::kThreadExitSentinelPc;
}

void replay_t2_entry(ps2::ee::EEContext& ctx, void* rt) {
    auto* k       = static_cast<ps2::ee::EeKernel*>(rt);
    uint8_t* base = ctx.fastmem_base;
    const uint32_t semid = ps2::ee::fastmem_read<uint32_t>(base, 0x00190000u);

    // Record continuation PC BEFORE blocking WaitSema syscall!
    ctx.pc = kPcT2AfterWait;
    ctx.set_gpr_s32(3u, 0x44); // WaitSema
    ctx.set_gpr_u32(4u, semid);
    (void)k->dispatch_syscall(ctx);
    // Live path continues cleanly to kPcT2AfterWait via run_thread_loop (ctx.pc != kPcT2Entry)!
}

void replay_t2_after_wait(ps2::ee::EEContext& ctx, void* /*rt*/) {
    uint8_t* base      = ctx.fastmem_base;
    const int32_t v0   = ctx.gpr_s32(2u);
    const uint32_t acc = ps2::ee::fastmem_read<uint32_t>(base, 0x00190008u);
    ps2::ee::fastmem_write<uint32_t>(base, 0x00190014u, (v0 == ps2::ee::KE_OK) ? (acc ^ 0x22222222u) : 0xBAD00002u);
    ctx.pc = ps2::ee::kThreadExitSentinelPc;
}

void replay_t3_entry(ps2::ee::EEContext& ctx, void* rt) {
    auto* k       = static_cast<ps2::ee::EeKernel*>(rt);
    uint8_t* base = ctx.fastmem_base;
    const uint32_t evfid = ps2::ee::fastmem_read<uint32_t>(base, 0x00190004u);

    ctx.pc = kPcT3AfterWait;
    ctx.set_gpr_s32(3u, 0x56); // WaitEventFlag
    ctx.set_gpr_u32(4u, evfid);
    ctx.set_gpr_u32(5u, 0x05u);
    ctx.set_gpr_u32(6u, ps2::ee::WEF_AND | ps2::ee::WEF_CLEAR);
    ctx.set_gpr_u32(7u, 0x0019001Cu);
    (void)k->dispatch_syscall(ctx);
}

void replay_t3_after_wait(ps2::ee::EEContext& ctx, void* /*rt*/) {
    uint8_t* base       = ctx.fastmem_base;
    const int32_t v0    = ctx.gpr_s32(2u);
    const uint32_t bits = ps2::ee::fastmem_read<uint32_t>(base, 0x0019001Cu);
    ps2::ee::fastmem_write<uint32_t>(base, 0x00190018u, (v0 == ps2::ee::KE_OK) ? (bits | 0x33330000u) : 0xBAD00003u);
    ctx.pc = ps2::ee::kThreadExitSentinelPc;
}

void register_replay_fns(ps2::ee::FlatFnTable& tbl) {
    tbl.register_fn(kPcT1Loop,      &replay_t1_loop);
    tbl.register_fn(kPcT2Entry,     &replay_t2_entry);
    tbl.register_fn(kPcT2AfterWait, &replay_t2_after_wait);
    tbl.register_fn(kPcT3Entry,     &replay_t3_entry);
    tbl.register_fn(kPcT3AfterWait, &replay_t3_after_wait);
    tbl.register_fn(kPcTim0Irq,     &replay_tim0_irq);
    tbl.register_fn(kPcAlarmIrq,    &replay_alarm_irq);
}

void test_savestate_deterministic_replay_and_integrity() {
    // 1. Setup Instance A
    ps2::ee::FastMemArena arena_a;
    CHECK_TRUE(arena_a.init());
    ps2::ee::FlatFnTable tbl_a;
    register_replay_fns(tbl_a);
    ps2::ee::EeKernel kernel_a(arena_a, tbl_a);

    ps2::ee::EeGuestSemaParam sp{};
    sp.init_count = 0;
    sp.max_count  = 4;
    const int32_t semid = kernel_a.create_sema(sp);
    arena_a.write<int32_t>(0x00190000u, semid);

    ps2::ee::EeGuestEventFlagParam ep{};
    ep.attr      = ps2::ee::EA_MULTI;
    ep.init_bits = 0u;
    const int32_t evfid = kernel_a.create_event_flag(ep);
    arena_a.write<int32_t>(0x00190004u, evfid);
    arena_a.write<uint32_t>(0x00190008u, 0x12345678u);

    // Register guest Timer 0 INTC handler & arm Timer 0 (every 4,000 EE cycles)
    kernel_a.add_intc_handler(ps2::ee::INTC_TIM0, kPcTim0Irq, 0, 0u, 0u);
    // Also register a disabled guest handler on INTC_TIM0 to verify IrqHandlerEntry::enabled round-trip!
    const int32_t disabled_tim0_hid = kernel_a.add_intc_handler(ps2::ee::INTC_TIM0, kPcTim0Irq, -1, 0u, 0u);
    CHECK_EQ(kernel_a.disable_intc_handler(disabled_tim0_hid), 1);
    kernel_a.enable_intc(ps2::ee::INTC_TIM0);
    arena_a.mmio().write32(0x10000020u, 125u); // 125 * 32 = 4,000 EE cycles
    arena_a.mmio().write32(0x10000010u, 0x01u | (1u << 6u) | (1u << 7u) | (1u << 8u));

    // Set OSD config param & a syscall override to verify SaveState round-trip persistence
    {
        auto sc_ctx = std::make_unique<ps2::ee::EEContext>();
        sc_ctx->init(arena_a.base(), ps2::ee::kFastMemRdramBytes);
        sc_ctx->bind_fastmem(arena_a.base());
        arena_a.write<uint32_t>(0x00190020u, 0xDEADC0DEu);
        sc_ctx->set_gpr_s32(3u, 0x4A); // SetOsdConfigParam
        sc_ctx->set_gpr_u32(4u, 0x00190020u);
        CHECK_EQ(kernel_a.dispatch_syscall(*sc_ctx), ps2::ee::KE_OK);
        sc_ctx->set_gpr_s32(3u, 0x74); // SetSyscall override on unused code 0x69
        sc_ctx->set_gpr_s32(4u, 0x69);
        sc_ctx->set_gpr_u32(5u, kPcTim0Irq);
        CHECK_EQ(kernel_a.dispatch_syscall(*sc_ctx), ps2::ee::KE_OK);
    }

    // Arm guest HSync Alarm at 3 HSyncs (56,232 EE cycles — fires AFTER our SaveState capture!)
    CHECK_TRUE(kernel_a.set_alarm(3u, kPcAlarmIrq, 0u, 0u) > 0);

    // Create 3 threads: T2 (prio 16, blocks on Sema), T3 (prio 16, blocks on Evf), T1 (prio 32, worker loop)
    ps2::ee::EeGuestThreadParam p{};
    p.stack_size       = 0x4000;
    p.initial_priority = 16;
    p.func             = kPcT2Entry;
    p.stack            = 0x00280000u;
    const int32_t t2 = kernel_a.create_thread(p);

    p.func  = kPcT3Entry;
    p.stack = 0x00290000u;
    const int32_t t3 = kernel_a.create_thread(p);

    p.initial_priority = 32;
    p.func             = kPcT1Loop;
    p.stack            = 0x002A0000u;
    const int32_t t1 = kernel_a.create_thread(p);

    CHECK_EQ(kernel_a.start_thread(t2, 0u), ps2::ee::KE_OK);
    CHECK_EQ(kernel_a.start_thread(t3, 0u), ps2::ee::KE_OK);
    CHECK_EQ(kernel_a.start_thread(t1, 0u), ps2::ee::KE_OK);

    // Advance Instance A halfway (20,000 cycles = ~10 iterations of T1; T2 & T3 are blocked, Alarm not yet fired!)
    kernel_a.run_cycles(20000u);
    CHECK_EQ(arena_a.read<uint32_t>(0x00190014u), 0u); // T2 still blocked
    CHECK_EQ(arena_a.read<uint32_t>(0x00190018u), 0u); // T3 still blocked
    CHECK_EQ(arena_a.read<uint32_t>(0x00190010u), 0u); // Alarm not yet fired

    // Capture compressed PS2S SaveState!
    std::vector<uint8_t> ps2s_blob;
    const auto t_save0 = std::chrono::steady_clock::now();
    CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::save_to_buffer(kernel_a, ps2s_blob)),
             static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
    const auto t_save1 = std::chrono::steady_clock::now();

    ps2::ee::SaveStateSummary summary{};
    CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::inspect_buffer(ps2s_blob.data(), ps2s_blob.size(), summary)),
             static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
    CHECK_EQ(summary.header.magic, ps2::ee::kPs2sMagic);
    CHECK_EQ(summary.header.chunk_count, 11u);
    CHECK_TRUE(ps2s_blob.size() < 512u * 1024u); // 32 MiB sparse RDRAM compressed < 512 KiB!

    const double save_ms = std::chrono::duration<double, std::milli>(t_save1 - t_save0).count();
    std::cout << "[PS2S SaveState] Compressed size: " << ps2s_blob.size()
              << " bytes (from " << summary.uncompressed_bytes << " bytes) in " << save_ms << " ms\n";

    // Corruption resistance tests (invalid magic, unsupported version, 1-bit flip)
    {
        auto bad_magic = ps2s_blob;
        bad_magic[0] ^= 0xFFu;
        ps2::ee::SaveStateSummary bad_sum{};
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::inspect_buffer(bad_magic.data(), bad_magic.size(), bad_sum)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::InvalidMagic));
    }
    {
        auto bad_bit = ps2s_blob;
        bad_bit[bad_bit.size() / 2u] ^= 0x01u;
        ps2::ee::FastMemArena arena_guard;
        CHECK_TRUE(arena_guard.init());
        arena_guard.write<uint32_t>(0x00000100u, 0xCAFEBABEu);
        ps2::ee::FlatFnTable tbl_guard;
        ps2::ee::EeKernel kernel_guard(arena_guard, tbl_guard);
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::load_from_buffer(kernel_guard, bad_bit)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::ChecksumMismatch));
        // Atomic rollback guarantee: live arena untouched on error!
        CHECK_EQ(arena_guard.read<uint32_t>(0x00000100u), 0xCAFEBABEu);
    }

    // Continue Instance A to completion (80,000 more cycles covers remaining loop, T2 wakeup, Alarm, T3 wakeup)
    kernel_a.run_cycles(80000u);
    CHECK_TRUE(arena_a.read<uint32_t>(0x00190014u) != 0u && arena_a.read<uint32_t>(0x00190014u) != 0xBAD00002u);
    CHECK_EQ(arena_a.read<uint32_t>(0x00190018u), 0x33330005u);
    CHECK_EQ(arena_a.read<uint32_t>(0x00190010u), 0xA1A2A3A4u);
    CHECK_EQ(arena_a.read<uint32_t>(0x0019000Cu), 25u); // 100,000 / 4,000 = 25 Timer 0 IRQs!

    const uint64_t hash_rdram_a = ps2::common::xxh3_64(arena_a.rdram_ptr(), ps2::ee::kFastMemRdramBytes);
    const uint64_t hash_spram_a = ps2::common::xxh3_64(arena_a.scratchpad_ptr(), ps2::ee::kFastMemScratchpadActive);
    const uint64_t hash_vumem_a = ps2::common::xxh3_64(arena_a.vu_mem_ptr(), ps2::ee::kFastMemVuMemBytes);

    // 2. Restore into BRAND-NEW Instance B (distinct host VA base, distinct MicroFiber stacks!)
    ps2::ee::FastMemArena arena_b;
    CHECK_TRUE(arena_b.init());
    CHECK_TRUE(arena_b.base() != arena_a.base()); // Distinct 4 GiB VA mapping!
    ps2::ee::FlatFnTable tbl_b;
    register_replay_fns(tbl_b);
    ps2::ee::EeKernel kernel_b(arena_b, tbl_b);

    const auto t_load0 = std::chrono::steady_clock::now();
    CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::load_from_buffer(kernel_b, ps2s_blob)),
             static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::cout << "[PS2S SaveState] Restored fresh instance in " << load_ms << " ms\n";

    // Run Instance B for the exact same remaining 80,000 cycles!
    kernel_b.run_cycles(80000u);

    // Verify OSD config param & syscall override survived PS2S SaveState restore on kernel_b!
    {
        auto sc_ctx_b = std::make_unique<ps2::ee::EEContext>();
        sc_ctx_b->init(arena_b.base(), ps2::ee::kFastMemRdramBytes);
        sc_ctx_b->bind_fastmem(arena_b.base());
        arena_b.write<uint32_t>(0x00190024u, 0u);
        sc_ctx_b->set_gpr_s32(3u, 0x4B); // GetOsdConfigParam
        sc_ctx_b->set_gpr_u32(4u, 0x00190024u);
        CHECK_EQ(kernel_b.dispatch_syscall(*sc_ctx_b), ps2::ee::KE_OK);
        CHECK_EQ(arena_b.read<uint32_t>(0x00190024u), 0xDEADC0DEu);
        // Re-clear 0x00190024u so RDRAM hash matches Instance A bit-for-bit!
        arena_b.write<uint32_t>(0x00190024u, 0u);
        // Verify restored disabled_tim0_hid remained disabled (disable returns 0, not 1)
        CHECK_EQ(kernel_b.disable_intc_handler(disabled_tim0_hid), 0);
    }

    const uint64_t hash_rdram_b = ps2::common::xxh3_64(arena_b.rdram_ptr(), ps2::ee::kFastMemRdramBytes);
    const uint64_t hash_spram_b = ps2::common::xxh3_64(arena_b.scratchpad_ptr(), ps2::ee::kFastMemScratchpadActive);
    const uint64_t hash_vumem_b = ps2::common::xxh3_64(arena_b.vu_mem_ptr(), ps2::ee::kFastMemVuMemBytes);

    // Assert BIT-EXACT deterministic replay across all 32 MiB RDRAM + 16 KiB SPRAM + 64 KiB VU + Kernel clocks!
    CHECK_EQ(kernel_b.global_cycles(), kernel_a.global_cycles());
    CHECK_EQ(kernel_b.vblank_count(), kernel_a.vblank_count());
    CHECK_EQ(hash_rdram_b, hash_rdram_a);
    CHECK_EQ(hash_spram_b, hash_spram_a);
    CHECK_EQ(hash_vumem_b, hash_vumem_a);
    CHECK_EQ(arena_b.read<uint32_t>(0x00190008u), arena_a.read<uint32_t>(0x00190008u));
    CHECK_EQ(arena_b.read<uint32_t>(0x0019000Cu), arena_a.read<uint32_t>(0x0019000Cu));
    CHECK_EQ(arena_b.read<uint32_t>(0x00190010u), arena_a.read<uint32_t>(0x00190010u));
    CHECK_EQ(arena_b.read<uint32_t>(0x00190014u), arena_a.read<uint32_t>(0x00190014u));
    CHECK_EQ(arena_b.read<uint32_t>(0x00190018u), arena_a.read<uint32_t>(0x00190018u));

    // Verify restored SetSyscall(0x69, kPcTim0Irq) override actually dispatches on kernel_b!
    {
        auto sc_ovr = std::make_unique<ps2::ee::EEContext>();
        sc_ovr->init(arena_b.base(), ps2::ee::kFastMemRdramBytes);
        sc_ovr->bind_fastmem(arena_b.base());
        const uint32_t before_cnt = arena_b.read<uint32_t>(0x0019000Cu);
        sc_ovr->set_gpr_s32(3u, 0x69);
        CHECK_EQ(kernel_b.dispatch_syscall(*sc_ovr), 0);
        CHECK_EQ(arena_b.read<uint32_t>(0x0019000Cu), before_cnt + 1u);
        // Restore count & scratchpad so subsequent file round-trip matches hash_rdram_a
        arena_b.write<uint32_t>(0x0019000Cu, before_cnt);
    }

    // File save/load round-trip test
    const auto tmp_path = (std::filesystem::temp_directory_path() / "ps2recomp_phase2_test.ps2s").string();
    CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::save_to_file(kernel_b, tmp_path)),
             static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
    ps2::ee::FastMemArena arena_c;
    CHECK_TRUE(arena_c.init());
    ps2::ee::FlatFnTable tbl_c;
    ps2::ee::EeKernel kernel_c(arena_c, tbl_c);
    CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::load_from_file(kernel_c, tmp_path)),
             static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
    CHECK_EQ(ps2::common::xxh3_64(arena_c.rdram_ptr(), ps2::ee::kFastMemRdramBytes), hash_rdram_a);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

void test_sdk2x_deci2call_and_setsyscall_fallback() {
    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    ps2::ee::FlatFnTable tbl;
    ps2::ee::EeKernel kernel(arena, tbl);

    auto ctx = std::make_unique<ps2::ee::EEContext>();
    ctx->init(arena.base(), ps2::ee::kFastMemRdramBytes);
    ctx->bind_fastmem(arena.base());

    // Deci2Call (0x7C): retail PS2 with no DECI2 TOOL host returns KE_ERROR (-1) and sets $v0 == -1
    ctx->set_gpr_s32(2u, 0);
    ctx->set_gpr_u32(4u, 0x00010000u);
    CHECK_EQ(kernel.dispatch_syscall(0x7C, *ctx), ps2::ee::KE_ERROR);
    CHECK_EQ(ctx->gpr_s32(2u), -1);

    // SetSyscall (0x74): unmapped KSEG0 address (0x80075000) falls through to HLE syscall (GetMemorySize -> 32 MiB)
    ctx->set_gpr_s32(3u, 0x74);
    ctx->set_gpr_s32(4u, 0x7F);
    ctx->set_gpr_u32(5u, 0x80075000u);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    ctx->set_gpr_s32(2u, 0);
    CHECK_EQ(kernel.dispatch_syscall(0x7F, *ctx), static_cast<int32_t>(ps2::ee::kFastMemRdramBytes));
    CHECK_EQ(ctx->gpr_u32(2u), ps2::ee::kFastMemRdramBytes);

    // SetSyscall (0x74): mapped guest PC registered in fn_table dispatches the custom override and returns its $v0
    constexpr uint32_t kPcMappedOverride = 0x00105200u;
    tbl.register_fn(kPcMappedOverride, [](ps2::ee::EEContext& c, void*) {
        c.set_gpr_s32(2u, 0x04000000);
    });
    ctx->set_gpr_s32(3u, 0x74);
    ctx->set_gpr_s32(4u, 0x7F);
    ctx->set_gpr_u32(5u, kPcMappedOverride);
    CHECK_EQ(kernel.dispatch_syscall(*ctx), ps2::ee::KE_OK);
    ctx->set_gpr_s32(2u, 0);
    CHECK_EQ(kernel.dispatch_syscall(0x7F, *ctx), 0x04000000);
    CHECK_EQ(ctx->gpr_s32(2u), 0x04000000);
}

// ============================================================================
// Test 8: Deterministic Spin / Idle Loop Cycle Fast-Forward in consume_cycles
// ============================================================================
struct SpinTestState {
    uint32_t consume_iters   = 0u;
    uint32_t timer_irqs      = 0u;
    uint64_t timer_irq_cycle = 0u;
    uint32_t vblank_irqs     = 0u;
    uint64_t vblank_cycle    = 0u;
    bool     two_block_mode  = false;
    bool     write_mmio      = false;
    uint32_t peer_runs       = 0u;
};

SpinTestState* g_spin_state = nullptr;

void spin_poll_thread_fn(ps2::ee::EEContext& ctx, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    constexpr uint32_t kPcA = 0x00106000u;
    constexpr uint32_t kPcB = 0x00106020u;
    while (g_spin_state->vblank_irqs == 0u && g_spin_state->consume_iters < 2000u) {
        const uint32_t iter = g_spin_state->consume_iters++;
        if (g_spin_state->write_mmio) {
            // Active MMIO write must reset spin_streak so non-idle polling never jumps early
            k->arena().mmio().write32(0x10003C30u, iter); // VIF1_MARK
        }
        const uint32_t pc = (g_spin_state->two_block_mode && ((iter & 1u) != 0u)) ? kPcB : kPcA;
        (void)k->consume_cycles(16u, pc);
    }
    ctx.pc = ps2::ee::kThreadExitSentinelPc;
}

void spin_peer_worker_fn(ps2::ee::EEContext& ctx, void* rt) {
    auto* k = static_cast<ps2::ee::EeKernel*>(rt);
    for (int i = 0; i < 4; ++i) {
        ++g_spin_state->peer_runs;
        (void)k->consume_cycles(100u, 0x00106100u + static_cast<uint32_t>(i) * 4u);
    }
    ctx.pc = ps2::ee::kThreadExitSentinelPc;
}

void test_spin_loop_cycle_fast_forward() {
    // 1. 1-block tight polling loop + Timer 0 (1,000,000 cycles) + VBlank (kVblankPeriodEeCycles)
    for (const bool two_block : {false, true}) {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        ps2::ee::FlatFnTable tbl;
        ps2::ee::EeKernel kernel(arena, tbl);
        kernel.reset();
        kernel.attach_mmio_handlers();

        SpinTestState st{};
        st.two_block_mode = two_block;
        g_spin_state      = &st;

        // Timer 0: BUSCLK/16 (32 EE cycles/tick), comp = 31250 -> exact 1,000,000 EE cycles (one-shot via ZRET=0, CMPE=1)
        constexpr uint64_t kExpectedTimerCycle = 1'000'000ULL;
        CHECK_TRUE(kernel.add_intc_host_handler(
            ps2::ee::INTC_TIM0,
            [](ps2::ee::EeKernel& kr, int32_t, uint32_t, void* u) -> int32_t {
                auto* s = static_cast<SpinTestState*>(u);
                if (s->timer_irqs == 0u) s->timer_irq_cycle = kr.global_cycles();
                ++s->timer_irqs;
                // Stop Timer 0 after first compare fire so VBlank is next event
                kr.arena().mmio().write32(0x10000010u, 0u);
                return 0;
            },
            0, 0u, &st) > 0);
        (void)kernel.enable_intc(ps2::ee::INTC_TIM0);

        CHECK_TRUE(kernel.add_intc_host_handler(
            ps2::ee::INTC_VBLANK_S,
            [](ps2::ee::EeKernel& kr, int32_t, uint32_t, void* u) -> int32_t {
                auto* s = static_cast<SpinTestState*>(u);
                s->vblank_cycle = kr.global_cycles();
                ++s->vblank_irqs;
                return 0;
            },
            0, 0u, &st) > 0);
        (void)kernel.enable_intc(ps2::ee::INTC_VBLANK_S);

        arena.mmio().write32(0x10000020u, 31250u); // T0_COMP = 31250 -> 31250 * 32 = 1,000,000 EE cycles
        arena.mmio().write32(0x10000010u, 0x01u | (1u << 7u) | (1u << 8u)); // CLKS=BUSCLK/16, CUE=1, CMPE=1

        tbl.register_fn(0x00106000u, &spin_poll_thread_fn);
        ps2::ee::EeGuestThreadParam tp{};
        tp.func             = 0x00106000u;
        tp.stack            = 0x00260000u;
        tp.stack_size       = 0x4000;
        tp.initial_priority = 32;
        const int32_t tid = kernel.create_thread(tp);
        CHECK_TRUE(tid > 0);
        CHECK_EQ(kernel.start_thread(tid, 0u), ps2::ee::KE_OK);

        const uint64_t ran = kernel.run_cycles(ps2::ee::kVblankPeriodEeCycles);
        CHECK_EQ(ran, ps2::ee::kVblankPeriodEeCycles);
        CHECK_EQ(kernel.global_cycles(), ps2::ee::kVblankPeriodEeCycles);
        CHECK_EQ(st.timer_irqs, 1u);
        CHECK_EQ(st.timer_irq_cycle, kExpectedTimerCycle);
        CHECK_EQ(st.vblank_irqs, 1u);
        CHECK_EQ(st.vblank_cycle, ps2::ee::kVblankPeriodEeCycles);
        CHECK_EQ(kernel.vblank_count(), 1u);
        CHECK_TRUE(st.consume_iters < 64u);
        g_spin_state = nullptr;
    }

    // 2. MMIO writes reset spin_streak -> no fast-forward while actively writing MMIO
    {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        ps2::ee::FlatFnTable tbl;
        ps2::ee::EeKernel kernel(arena, tbl);
        kernel.reset();
        kernel.attach_mmio_handlers();

        SpinTestState st{};
        st.write_mmio = true;
        g_spin_state  = &st;

        tbl.register_fn(0x00106000u, &spin_poll_thread_fn);
        ps2::ee::EeGuestThreadParam tp{};
        tp.func             = 0x00106000u;
        tp.stack            = 0x00260000u;
        tp.stack_size       = 0x4000;
        tp.initial_priority = 32;
        const int32_t tid = kernel.create_thread(tp);
        CHECK_EQ(kernel.start_thread(tid, 0u), ps2::ee::KE_OK);

        (void)kernel.run_cycles(1600u); // Exactly 100 iterations * 16 cycles without fast-forward
        CHECK_EQ(st.consume_iters, 100u);
        CHECK_EQ(kernel.global_cycles(), 1600u);
        g_spin_state = nullptr;
    }

    // 3. Equal-priority peer thread is NOT starved by a spinning thread (respects cycle_budget timeslice)
    {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        ps2::ee::FlatFnTable tbl;
        ps2::ee::EeKernel kernel(arena, tbl);
        kernel.reset();
        kernel.attach_mmio_handlers();

        SpinTestState st{};
        g_spin_state = &st;

        tbl.register_fn(0x00106000u, &spin_poll_thread_fn);
        tbl.register_fn(0x00106100u, &spin_peer_worker_fn);
        ps2::ee::EeGuestThreadParam tp{};
        tp.func             = 0x00106000u;
        tp.stack            = 0x00260000u;
        tp.stack_size       = 0x4000;
        tp.initial_priority = 32;
        const int32_t t_spin = kernel.create_thread(tp);

        tp.func  = 0x00106100u;
        tp.stack = 0x00270000u;
        const int32_t t_peer = kernel.create_thread(tp);

        CHECK_EQ(kernel.start_thread(t_spin, 0u), ps2::ee::KE_OK);
        CHECK_EQ(kernel.start_thread(t_peer, 0u), ps2::ee::KE_OK);

        (void)kernel.run_cycles(16384u);
        CHECK_EQ(st.peer_runs, 4u);
        CHECK_TRUE(st.consume_iters < 64u);
        g_spin_state = nullptr;
    }

    // 4. Regression (Finding #2): Memory-mutating R5900 loop (.bss clear with SQ/SW) MUST NOT fast-forward
    {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        ps2::ee::FlatFnTable tbl;
        ps2::ee::EeKernel kernel(arena, tbl);
        kernel.reset();
        kernel.attach_mmio_handlers();

        // Write a real R5900 .bss clear loop at 0x00106000:
        //   0x00106000: sq    $zero, 0($a0)      (0x7C800000)
        //   0x00106004: addiu $a0, $a0, 16       (0x24840010)
        //   0x00106008: bne   $a0, $a1, -3       (0x1485FFFD)
        //   0x0010600C: nop                      (0x00000000)
        arena.write<uint32_t>(0x00106000u, 0x7C800000u);
        arena.write<uint32_t>(0x00106004u, 0x24840010u);
        arena.write<uint32_t>(0x00106008u, 0x1485FFFDu);
        arena.write<uint32_t>(0x0010600Cu, 0x00000000u);

        SpinTestState st{};
        g_spin_state = &st;

        tbl.register_fn(0x00106000u, &spin_poll_thread_fn);
        ps2::ee::EeGuestThreadParam tp{};
        tp.func             = 0x00106000u;
        tp.stack            = 0x00260000u;
        tp.stack_size       = 0x4000;
        tp.initial_priority = 32;
        const int32_t tid = kernel.create_thread(tp);
        CHECK_EQ(kernel.start_thread(tid, 0u), ps2::ee::KE_OK);

        // 100 iterations * 16 cycles = exact 1,600 cycles (0 fast-forward inflation, 0 spurious VBlanks)
        (void)kernel.run_cycles(1600u);
        CHECK_EQ(st.consume_iters, 100u);
        CHECK_EQ(kernel.global_cycles(), 1600u);
        CHECK_EQ(kernel.vblank_count(), 0u);
        g_spin_state = nullptr;
    }

    // 5. Regression (Finding #1 & #4): consume_cycles loop inside guest IRQ handler must NOT corrupt
    //    interrupted thread PC or wedge in_irq_, and disabling a pending cause mid-dispatch suppresses it.
    {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        ps2::ee::FlatFnTable tbl;
        ps2::ee::EeKernel kernel(arena, tbl);
        kernel.reset();
        kernel.attach_mmio_handlers();

        struct IrqSafetyState {
            uint32_t irq0_hits = 0u;
            uint32_t irq1_hits = 0u;
            uint32_t saved_pc  = 0u;
        } ist{};

        CHECK_TRUE(kernel.add_intc_host_handler(
            ps2::ee::INTC_TIM0,
            [](ps2::ee::EeKernel& kr, int32_t, uint32_t, void* u) -> int32_t {
                auto* s = static_cast<IrqSafetyState*>(u);
                ++s->irq0_hits;
                // Simulate a 32-iteration lifted loop inside an IRQ handler calling consume_cycles
                for (int i = 0; i < 32; ++i) {
                    CHECK_TRUE(!kr.consume_cycles(200u, 0x00109999u));
                }
                // Mask TIM1 while TIM1 is also pending in I_STAT -> TIM1 handler must NOT fire
                (void)kr.disable_intc(ps2::ee::INTC_TIM1);
                return 0;
            },
            0, 0u, &ist) > 0);
        CHECK_TRUE(kernel.add_intc_host_handler(
            ps2::ee::INTC_TIM1,
            [](ps2::ee::EeKernel&, int32_t, uint32_t, void* u) -> int32_t {
                ++static_cast<IrqSafetyState*>(u)->irq1_hits;
                return 0;
            },
            0, 0u, &ist) > 0);
        (void)kernel.enable_intc(ps2::ee::INTC_TIM0);
        (void)kernel.enable_intc(ps2::ee::INTC_TIM1);

        static IrqSafetyState* s_ist = nullptr;
        s_ist = &ist;
        tbl.register_fn(0x00106200u, [](ps2::ee::EEContext& ctx, void* rt) {
            auto* k = static_cast<ps2::ee::EeKernel*>(rt);
            ctx.pc = 0x00106210u;
            (void)k->disable_interrupts();
            k->raise_intc(ps2::ee::INTC_TIM0);
            k->raise_intc(ps2::ee::INTC_TIM1);
            (void)k->enable_interrupts();
            s_ist->saved_pc = ctx.pc;
            // Verify subsequent IRQ still dispatches cleanly (in_irq_ not wedged!)
            k->raise_intc(ps2::ee::INTC_TIM0);
            ctx.pc = ps2::ee::kThreadExitSentinelPc;
        });

        ps2::ee::EeGuestThreadParam tp{};
        tp.func             = 0x00106200u;
        tp.stack            = 0x00260000u;
        tp.stack_size       = 0x4000;
        tp.initial_priority = 32;
        const int32_t tid = kernel.create_thread(tp);
        CHECK_EQ(kernel.start_thread(tid, 0u), ps2::ee::KE_OK);
        (void)kernel.run_cycles(50000u);

        CHECK_EQ(ist.irq0_hits, 2u);
        CHECK_EQ(ist.irq1_hits, 0u);
        CHECK_EQ(ist.saved_pc, 0x00106210u);
        CHECK_TRUE(!kernel.in_irq());
        s_ist = nullptr;
    }
}

} // namespace

int main() {
    test_scheduler_preemption_and_waitsuspend();
    test_semas_and_event_flags();
    test_timers_intc_dmac_alarms_vblank();
    test_sony_numeric_syscalls();
    test_lz4_codec();
    test_savestate_deterministic_replay_and_integrity();
    test_sdk2x_deci2call_and_setsyscall_fallback();
    test_spin_loop_cycle_fast_forward();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_ee_kernel_tests: all tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_ee_kernel_tests: " << g_failures << " failure(s).\n";
    return 1;
}
