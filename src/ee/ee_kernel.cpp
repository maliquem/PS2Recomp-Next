// src/ee/ee_kernel.cpp
#include "ee/ee_kernel.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace ps2::ee {

namespace {

[[nodiscard]] constexpr uint64_t timer_clock_period_ee(uint32_t mode) noexcept {
    switch (mode & 0x3u) {
        case 0u: return 2ULL;              // BUSCLK / 1 (147.456 MHz)
        case 1u: return 32ULL;             // BUSCLK / 16
        case 2u: return 512ULL;            // BUSCLK / 256
        case 3u: return kHsyncEeCycles;    // HBLNK
        default: return 2ULL;
    }
}

[[nodiscard]] inline bool is_valid_rdram_guest_range(uint32_t guest_addr, std::size_t bytes) noexcept {
    const uint32_t seg = guest_addr & 0xF0000000u;
    if (seg != 0x00000000u && seg != 0x20000000u && seg != 0x30000000u &&
        seg != 0x80000000u && seg != 0xA0000000u) {
        return false;
    }
    const uint32_t phys = guest_addr & 0x0FFFFFFFu;
    return phys <= kFastMemRdramBytes && bytes <= (kFastMemRdramBytes - phys);
}

[[nodiscard]] inline bool is_r5900_store_insn(uint32_t w) noexcept {
    const uint32_t op = w >> 26u;
    return op == 0x1Fu || (op >= 0x28u && op <= 0x2Eu) ||
           op == 0x39u || op == 0x3Eu || op == 0x3Fu;
}

[[nodiscard]] inline bool is_r5900_branch_or_jump(uint32_t w) noexcept {
    const uint32_t op = w >> 26u;
    if (op == 0x00u) {
        const uint32_t fn = w & 0x3Fu;
        return fn == 0x08u || fn == 0x09u; // JR / JALR
    }
    if (op == 0x01u || (op >= 0x02u && op <= 0x07u) || (op >= 0x14u && op <= 0x17u)) {
        return true;
    }
    if (op == 0x11u || op == 0x12u) {
        return ((w >> 21u) & 0x1Fu) == 0x08u; // BC1* / BC2*
    }
    return false;
}

[[nodiscard]] inline bool r5900_block_has_store(const FastMemArena& arena, uint32_t start_pc) noexcept {
    if (!arena.is_initialized() || start_pc == 0u || (start_pc & 3u) != 0u) return false;
    if (!is_valid_rdram_guest_range(start_pc, 4u)) return false;
    const uint8_t* const rdram = arena.rdram_ptr();
    if (rdram == nullptr) return false;

    const uint32_t phys      = start_pc & 0x0FFFFFFFu;
    const uint32_t max_words = std::min<uint32_t>(32u, (kFastMemRdramBytes - phys) / 4u);
    for (uint32_t i = 0u; i < max_words; ++i) {
        uint32_t w = 0u;
        std::memcpy(&w, rdram + phys + i * 4u, 4u);
        if (is_r5900_store_insn(w)) return true;
        if (is_r5900_branch_or_jump(w)) {
            if (i + 1u < max_words) {
                uint32_t ds = 0u;
                std::memcpy(&ds, rdram + phys + (i + 1u) * 4u, 4u);
                if (is_r5900_store_insn(ds)) return true;
            }
            break;
        }
    }
    return false;
}

template <typename T>
[[nodiscard]] inline bool read_guest_struct(const FastMemArena& arena, uint32_t guest_addr, T& out) noexcept {
    if (guest_addr == 0u || !arena.is_initialized()) return false;
    if (!is_valid_rdram_guest_range(guest_addr, sizeof(T))) return false;
    std::memcpy(&out, arena.rdram_ptr() + static_cast<std::size_t>(guest_addr & 0x01FFFFFFu), sizeof(T));
    return true;
}

template <typename T>
[[nodiscard]] inline bool write_guest_struct(FastMemArena& arena, uint32_t guest_addr, const T& in) noexcept {
    if (guest_addr == 0u || !arena.is_initialized()) return false;
    if (!is_valid_rdram_guest_range(guest_addr, sizeof(T))) return false;
    std::memcpy(arena.rdram_ptr() + static_cast<std::size_t>(guest_addr & 0x01FFFFFFu), &in, sizeof(T));
    return true;
}

} // namespace

// ============================================================================
// Construction, Destruction, Reset & MMIO Attachment
// ============================================================================

EeKernel::EeKernel(FastMemArena& arena, FlatFnTable& fn_table)
    : arena_(arena),
      fn_table_(fn_table),
      irq_ctx_(std::make_unique<EEContext>()) {
    reset();
    attach_mmio_handlers();
}

EeKernel::~EeKernel() noexcept {
    detach_mmio_handlers();
}

void EeKernel::reset() noexcept {
    for (auto& slot : threads_) {
        if (slot != nullptr) {
            slot->used                         = false;
            slot->status                       = THS_DORMANT;
            slot->wait_type                    = TSW_NONE;
            slot->wait_id                      = 0u;
            slot->wait_result                  = KE_OK;
            slot->wait_evf_pattern             = 0u;
            slot->wait_evf_mode                = 0u;
            slot->wait_evf_res_addr            = 0u;
            slot->wait_evf_res_host            = nullptr;
            slot->wakeup_count                 = 0u;
            slot->suspend_count                = 0u;
            slot->pending_syscall_result_apply = false;
            slot->has_saved_budget             = false;
            slot->last_consume_pc              = 0u;
            slot->prev_consume_pc              = 0u;
            slot->spin_streak                  = 0u;
            slot->spin_checked_pc0             = 0u;
            slot->spin_checked_pc1             = 0u;
            slot->spin_has_store               = false;
            slot->next_in_queue                = 0;
            slot->prev_in_queue                = 0;
        }
    }

    if (irq_ctx_ != nullptr) {
        irq_ctx_->init(arena_.base(), kFastMemRdramBytes);
        if (arena_.is_initialized()) {
            irq_ctx_->bind_fastmem(arena_.base());
        }
    }

    ready_mask_lo_ = 0u;
    ready_mask_hi_ = 0u;
    ready_head_.fill(0);
    ready_tail_.fill(0);

    current_tid_            = 0;
    dispatch_enabled_       = true;
    ee_ie_enabled_          = true;
    in_irq_                 = false;
    in_hw_event_pass_       = false;
    irq_reschedule_pending_ = false;
    halted_                 = false;
    exit_status_            = 0;
    run_stop_cycle_         = 0u;
    context_switch_count_   = 0u;

    global_cycles_           = 0u;
    next_vblank_start_cycle_ = kVblankPeriodEeCycles;
    next_vblank_end_cycle_   = kVblankPeriodEeCycles + kVblankDurationEeCycles;
    in_vblank_               = false;
    vblank_count_            = 0u;

    for (std::size_t i = 0u; i < kMaxSemas; ++i) {
        semas_[i]    = EeSema{};
        semas_[i].id = static_cast<int32_t>(i);
    }
    for (std::size_t i = 0u; i < kMaxEventFlags; ++i) {
        evfs_[i]    = EeEventFlag{};
        evfs_[i].id = static_cast<int32_t>(i);
    }
    for (HwTimer& t : timers_) {
        t = HwTimer{};
    }

    i_stat_              = 0u;
    i_mask_              = 0u;
    d_stat_              = 0u;
    d_ctrl_              = 0u;
    d_pcr_               = 0u;
    d_sqwc_              = 0u;
    d_rbsr_              = 0u;
    d_rbor_              = 0u;
    d_stadr_             = 0u;
    d_enable_            = 0x1201u;
    for (DmaChannelRegs& ch : dmac_channels_) ch = DmaChannelRegs{};
    gif_mode_            = 0u;
    vif0_mark_           = 0u;
    vif1_mark_           = 0u;
    ipu_cmd_             = 0u;
    ipu_ctrl_            = 0u;
    sbus_f240_           = 0u;
    sbus_f260_           = 0u;
    next_irq_handler_id_ = 1;
    for (auto& v : intc_handlers_) v.clear();
    for (auto& v : dmac_handlers_) v.clear();

    for (AlarmEntry& a : alarms_) a = AlarmEntry{};
    next_alarm_id_ = 1;

    heap_base_          = 0x00100000u;
    heap_cursor_        = 0x00100000u;
    heap_end_           = kMaxGuestHeapEnd;
    vsync_counter_addr_ = 0u;
    vsync_flag_addr_    = 0u;
    next_sif_dma_id_    = 1;
    sif_regs_.fill(0u);
    osd_config_param_   = 0u;
    syscall_overrides_.fill(0u);

    recompute_next_hw_event();
}

void EeKernel::attach_mmio_handlers() noexcept {
    if (mmio_attached_) return;
    MmioBus& bus = arena_.mmio();
    bus.register_handler(0x10000000u, 0x2000u, &EeKernel::mmio_timers_read,      &EeKernel::mmio_timers_write,      this);
    bus.register_handler(0x10002000u, 0x2000u, &EeKernel::mmio_ipu_gif_vif_read, &EeKernel::mmio_ipu_gif_vif_write, this);
    bus.register_handler(0x10008000u, 0x7000u, &EeKernel::mmio_dmac_read,        &EeKernel::mmio_dmac_write,        this);
    bus.register_handler(0x1000F000u, 0x0020u, &EeKernel::mmio_intc_read,        &EeKernel::mmio_intc_write,        this);
    bus.register_handler(0x1000F100u, 0x0500u, &EeKernel::mmio_sbus_misc_read,   &EeKernel::mmio_sbus_misc_write,   this);
    bus.register_handler(0x12000000u, 0x2000u, &EeKernel::mmio_gs_priv_read,     &EeKernel::mmio_gs_priv_write,     this);
    mmio_attached_ = true;
}

void EeKernel::detach_mmio_handlers() noexcept {
    if (!mmio_attached_) return;
    MmioBus& bus = arena_.mmio();
    bus.unregister_handler(0x10000000u, this);
    bus.unregister_handler(0x10002000u, this);
    bus.unregister_handler(0x10008000u, this);
    bus.unregister_handler(0x1000F000u, this);
    bus.unregister_handler(0x1000F100u, this);
    bus.unregister_handler(0x12000000u, this);
    mmio_attached_ = false;
}

// ============================================================================
// Thread Slot & O(1) Priority Bitmap Ready Queue
// ============================================================================

EeKernel::EeThread* EeKernel::get_thread(int32_t tid) noexcept {
    if (tid <= 0 || tid >= static_cast<int32_t>(kMaxThreads)) return nullptr;
    EeThread* t = threads_[static_cast<std::size_t>(tid)].get();
    return (t != nullptr && t->used) ? t : nullptr;
}

const EeKernel::EeThread* EeKernel::get_thread(int32_t tid) const noexcept {
    if (tid <= 0 || tid >= static_cast<int32_t>(kMaxThreads)) return nullptr;
    const EeThread* t = threads_[static_cast<std::size_t>(tid)].get();
    return (t != nullptr && t->used) ? t : nullptr;
}

EeKernel::EeThread* EeKernel::ensure_thread_slot(int32_t tid) {
    if (tid <= 0 || tid >= static_cast<int32_t>(kMaxThreads)) return nullptr;
    auto& ptr = threads_[static_cast<std::size_t>(tid)];
    if (ptr == nullptr) {
        ptr     = std::make_unique<EeThread>();
        ptr->id = tid;
        ptr->trampoline_arg = ThreadTrampolineArg{this, tid};
        if (!ptr->fiber.create(MicroFiber::kDefaultStackBytes)) {
            ptr.reset();
            return nullptr;
        }
    }
    return ptr.get();
}

EEContext* EeKernel::thread_context(int32_t tid) noexcept {
    EeThread* t = get_thread(tid);
    return (t != nullptr) ? &t->ctx : nullptr;
}

const EEContext* EeKernel::thread_context(int32_t tid) const noexcept {
    const EeThread* t = get_thread(tid);
    return (t != nullptr) ? &t->ctx : nullptr;
}

void EeKernel::enqueue_ready_back(int32_t tid) noexcept {
    EeThread* t = get_thread(tid);
    if (t == nullptr) return;
    const int32_t prio = std::clamp(t->current_priority, 1, 127);
    const std::size_t p = static_cast<std::size_t>(prio);

    t->next_in_queue = 0;
    t->prev_in_queue = ready_tail_[p];
    if (ready_tail_[p] != 0) {
        EeThread* tail_t = get_thread(ready_tail_[p]);
        if (tail_t != nullptr) tail_t->next_in_queue = tid;
    } else {
        ready_head_[p] = tid;
    }
    ready_tail_[p] = tid;

    if (prio < 64) {
        ready_mask_lo_ |= (1ULL << static_cast<uint32_t>(prio));
    } else {
        ready_mask_hi_ |= (1ULL << static_cast<uint32_t>(prio - 64));
    }
}

void EeKernel::enqueue_ready_front(int32_t tid) noexcept {
    EeThread* t = get_thread(tid);
    if (t == nullptr) return;
    const int32_t prio = std::clamp(t->current_priority, 1, 127);
    const std::size_t p = static_cast<std::size_t>(prio);

    t->prev_in_queue = 0;
    t->next_in_queue = ready_head_[p];
    if (ready_head_[p] != 0) {
        EeThread* head_t = get_thread(ready_head_[p]);
        if (head_t != nullptr) head_t->prev_in_queue = tid;
    } else {
        ready_tail_[p] = tid;
    }
    ready_head_[p] = tid;

    if (prio < 64) {
        ready_mask_lo_ |= (1ULL << static_cast<uint32_t>(prio));
    } else {
        ready_mask_hi_ |= (1ULL << static_cast<uint32_t>(prio - 64));
    }
}

void EeKernel::remove_from_ready(int32_t tid) noexcept {
    EeThread* t = get_thread(tid);
    if (t == nullptr) return;
    const int32_t prio = std::clamp(t->current_priority, 1, 127);
    const std::size_t p = static_cast<std::size_t>(prio);

    if (t->prev_in_queue != 0) {
        EeThread* prev = get_thread(t->prev_in_queue);
        if (prev != nullptr) prev->next_in_queue = t->next_in_queue;
    } else if (ready_head_[p] == tid) {
        ready_head_[p] = t->next_in_queue;
    }

    if (t->next_in_queue != 0) {
        EeThread* next = get_thread(t->next_in_queue);
        if (next != nullptr) next->prev_in_queue = t->prev_in_queue;
    } else if (ready_tail_[p] == tid) {
        ready_tail_[p] = t->prev_in_queue;
    }

    t->prev_in_queue = 0;
    t->next_in_queue = 0;

    if (ready_head_[p] == 0) {
        if (prio < 64) {
            ready_mask_lo_ &= ~(1ULL << static_cast<uint32_t>(prio));
        } else {
            ready_mask_hi_ &= ~(1ULL << static_cast<uint32_t>(prio - 64));
        }
    }
}

int32_t EeKernel::highest_ready_priority() const noexcept {
    if (ready_mask_lo_ != 0u) {
        return std::countr_zero(ready_mask_lo_);
    }
    if (ready_mask_hi_ != 0u) {
        return 64 + std::countr_zero(ready_mask_hi_);
    }
    return 128; // No ready thread (strictly worse than max priority 127)
}

int32_t EeKernel::pop_highest_ready() noexcept {
    const int32_t prio = highest_ready_priority();
    if (prio >= 128) return 0;
    const int32_t tid = ready_head_[static_cast<std::size_t>(prio)];
    if (tid != 0) {
        remove_from_ready(tid);
    }
    return tid;
}

// ============================================================================
// Intrusive Wait Queue Helpers (Sema / EventFlag)
// ============================================================================

void EeKernel::wait_queue_push_back(int32_t& head, int32_t& tail, int32_t& count, int32_t tid) noexcept {
    EeThread* t = get_thread(tid);
    if (t == nullptr) return;
    t->next_in_queue = 0;
    t->prev_in_queue = tail;
    if (tail != 0) {
        EeThread* tail_t = get_thread(tail);
        if (tail_t != nullptr) tail_t->next_in_queue = tid;
    } else {
        head = tid;
    }
    tail = tid;
    ++count;
}

int32_t EeKernel::wait_queue_pop_front(int32_t& head, int32_t& tail, int32_t& count) noexcept {
    if (head == 0) return 0;
    const int32_t tid = head;
    wait_queue_remove(head, tail, count, tid);
    return tid;
}

void EeKernel::wait_queue_remove(int32_t& head, int32_t& tail, int32_t& count, int32_t tid) noexcept {
    EeThread* t = get_thread(tid);
    if (t == nullptr) return;
    const bool was_in_queue = (head == tid || tail == tid || t->prev_in_queue != 0 || t->next_in_queue != 0);
    if (!was_in_queue) return;

    if (t->prev_in_queue != 0) {
        EeThread* prev = get_thread(t->prev_in_queue);
        if (prev != nullptr) prev->next_in_queue = t->next_in_queue;
    } else if (head == tid) {
        head = t->next_in_queue;
    }

    if (t->next_in_queue != 0) {
        EeThread* next = get_thread(t->next_in_queue);
        if (next != nullptr) next->prev_in_queue = t->prev_in_queue;
    } else if (tail == tid) {
        tail = t->prev_in_queue;
    }

    t->prev_in_queue = 0;
    t->next_in_queue = 0;
    if (count > 0) --count;
}

bool EeKernel::evf_condition_met(uint32_t current_bits, uint32_t pattern, uint32_t mode) noexcept {
    if (pattern == 0u) return false;
    if ((mode & WEF_OR) != 0u) {
        return (current_bits & pattern) != 0u;
    }
    return (current_bits & pattern) == pattern;
}

void EeKernel::evf_apply_clear(uint32_t& current_bits, uint32_t pattern, uint32_t mode) noexcept {
    if ((mode & WEF_CLEAR_ALL) != 0u) {
        current_bits = 0u;
    } else if ((mode & WEF_CLEAR) != 0u) {
        current_bits &= ~pattern;
    }
}

// ============================================================================
// Fiber Entry, Cooperative Switching & Main Execution Drivers
// ============================================================================

void EeKernel::fiber_entry_trampoline(void* arg) {
    const auto* info = static_cast<const ThreadTrampolineArg*>(arg);
    info->kernel->run_thread_loop(info->tid);
}

void EeKernel::run_thread_loop(int32_t tid) {
    EeThread* t = get_thread(tid);
    if (t == nullptr) {
        current_tid_ = 0;
        return;
    }

    // If reconstructed from a SaveState while blocked on a syscall that subsequently woke up,
    // materialize the wakeup return value into $v0 before entering the continuation PC.
    if (t->pending_syscall_result_apply) {
        t->ctx.set_gpr_s32(2u, t->wait_result);
        t->pending_syscall_result_apply = false;
    }

    while (t->status == THS_RUN && !halted_ && t->ctx.pc != kThreadExitSentinelPc) {
        const uint32_t target_pc = t->ctx.pc;
        fn_table_.dispatch(target_pc, t->ctx, dispatch_opaque());
        if (t->status != THS_RUN || halted_) {
            break;
        }
        if (t->ctx.pc == target_pc) {
            // Recompiled function returned normally to $ra
            t->ctx.pc = t->ctx.gpr_u32(31u);
        }
    }

    if (halted_) {
        switch_to_next_or_host(YieldReason::Halted);
        return;
    }

    if (t->status == THS_RUN) {
        exit_thread();
    } else {
        switch_to_next_or_host(YieldReason::Exited);
    }
}

uint64_t EeKernel::compute_slice_for_current() const noexcept {
    uint64_t slice = default_timeslice_cycles_;
    if (run_stop_cycle_ > global_cycles_) {
        slice = std::min(slice, run_stop_cycle_ - global_cycles_);
    } else {
        slice = 1ULL;
    }
    if (next_hw_event_cycle_ > global_cycles_) {
        slice = std::min(slice, next_hw_event_cycle_ - global_cycles_);
    } else {
        slice = 1ULL;
    }
    return std::max<uint64_t>(slice, 1ULL);
}

void EeKernel::switch_to_next_or_host(YieldReason reason) {
    const int32_t cur_tid = current_tid_;
    EeThread* cur = (cur_tid > 0 && cur_tid < static_cast<int32_t>(kMaxThreads))
                        ? threads_[static_cast<std::size_t>(cur_tid)].get()
                        : nullptr;
    if (cur == nullptr) {
        return;
    }

    if (cur->used && cur->status == THS_RUN) {
        if (reason == YieldReason::Preempted || reason == YieldReason::Halted) {
            cur->status = THS_READY;
            enqueue_ready_front(cur_tid);
        } else if (reason == YieldReason::TimeSlice || reason == YieldReason::Rotate) {
            cur->status = THS_READY;
            enqueue_ready_back(cur_tid);
        }
    }

    if (halted_ || global_cycles_ >= run_stop_cycle_) {
        cur->spin_streak      = 0u;
        cur->last_consume_pc  = 0u;
        cur->prev_consume_pc  = 0u;
        cur->spin_checked_pc0 = 0u;
        cur->spin_checked_pc1 = 0u;
        cur->spin_has_store   = false;
        current_tid_          = 0;
        ++context_switch_count_;
        MicroFiber::switch_to(cur->fiber.context(), host_ctx_);
        return;
    }

    const int32_t next_tid = pop_highest_ready();
    if (next_tid == 0) {
        cur->spin_streak      = 0u;
        cur->last_consume_pc  = 0u;
        cur->prev_consume_pc  = 0u;
        cur->spin_checked_pc0 = 0u;
        cur->spin_checked_pc1 = 0u;
        cur->spin_has_store   = false;
        current_tid_          = 0;
        ++context_switch_count_;
        MicroFiber::switch_to(cur->fiber.context(), host_ctx_);
        return;
    }

    EeThread* next = get_thread(next_tid);
    current_tid_   = next_tid;
    next->status   = THS_RUN;

    const uint64_t max_slice = compute_slice_for_current();
    if (next->has_saved_budget && next->ctx.cycle_budget > 0) {
        next->ctx.cycle_budget = std::min<int64_t>(next->ctx.cycle_budget, static_cast<int64_t>(max_slice));
    } else {
        next->ctx.cycle_budget = static_cast<int64_t>(max_slice);
    }
    next->has_saved_budget = false;

    if (next_tid == cur_tid) {
        return; // Same thread won immediately — 0 fiber switches!
    }

    cur->spin_streak       = 0u;
    cur->last_consume_pc   = 0u;
    cur->prev_consume_pc   = 0u;
    cur->spin_checked_pc0  = 0u;
    cur->spin_checked_pc1  = 0u;
    cur->spin_has_store    = false;
    next->spin_streak      = 0u;
    next->last_consume_pc  = 0u;
    next->prev_consume_pc  = 0u;
    next->spin_checked_pc0 = 0u;
    next->spin_checked_pc1 = 0u;
    next->spin_has_store   = false;
    ++context_switch_count_;
    MicroFiber::switch_to(cur->fiber.context(), next->fiber.context());
}

void EeKernel::reset_current_spin_streak() noexcept {
    if (EeThread* cur = get_thread(current_tid_)) {
        cur->spin_streak      = 0u;
        cur->last_consume_pc  = 0u;
        cur->prev_consume_pc  = 0u;
        cur->spin_checked_pc0 = 0u;
        cur->spin_checked_pc1 = 0u;
        cur->spin_has_store   = false;
    }
}

void EeKernel::maybe_preempt(bool from_irq) {
    if (from_irq || in_irq_) {
        irq_reschedule_pending_ = true;
        return;
    }
    if (!dispatch_enabled_ || current_tid_ == 0) return;
    EeThread* cur = get_thread(current_tid_);
    if (cur == nullptr || cur->status != THS_RUN) return;
    if (highest_ready_priority() < cur->current_priority) {
        cur->has_saved_budget = (cur->ctx.cycle_budget > 0);
        switch_to_next_or_host(YieldReason::Preempted);
    }
}

bool EeKernel::consume_cycles(uint32_t superblock_cycles, uint32_t resume_pc) {
    // Never mutate the interrupted thread's PC/budget or yield fibers while executing an IRQ/Alarm handler.
    if (in_irq_) {
        global_cycles_ += superblock_cycles;
        if (irq_ctx_ != nullptr) {
            irq_ctx_->total_cycles += superblock_cycles;
            irq_ctx_->cop0_count   += superblock_cycles;
        }
        return false;
    }

    EeThread* cur = get_thread(current_tid_);
    if (cur == nullptr) return false;

    if (resume_pc != 0u && (resume_pc == cur->last_consume_pc || resume_pc == cur->prev_consume_pc)) {
        ++cur->spin_streak;
    } else {
        cur->spin_streak = 0u;
    }
    cur->prev_consume_pc = cur->last_consume_pc;
    cur->last_consume_pc = resume_pc;

    uint64_t eff_cycles = superblock_cycles;
    if (cur->spin_streak >= 16u && !irq_reschedule_pending_ && !halted_ && cur->status == THS_RUN) {
        // Inspect the guest loop block(s) once per spin episode: memory-mutating loops (.bss clear,
        // memset/memcpy, decompression, skinning) contain R5900 store opcodes and must never fast-forward.
        const uint32_t pc0 = cur->last_consume_pc;
        const uint32_t pc1 = (cur->prev_consume_pc != pc0) ? cur->prev_consume_pc : 0u;
        if (cur->spin_checked_pc0 != pc0 || cur->spin_checked_pc1 != pc1) {
            cur->spin_checked_pc0 = pc0;
            cur->spin_checked_pc1 = pc1;
            cur->spin_has_store   = r5900_block_has_store(arena_, pc0) ||
                                    (pc1 != 0u && r5900_block_has_store(arena_, pc1));
        }

        const uint64_t next_stop = std::min(next_hw_event_cycle_, run_stop_cycle_);
        if (!cur->spin_has_store && global_cycles_ < next_stop) {
            constexpr uint64_t kMaxSafeJump = static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 4);
            const uint64_t to_stop = std::min<uint64_t>(next_stop - global_cycles_, kMaxSafeJump);
            const bool other_ready_can_run = (highest_ready_priority() <= cur->current_priority);
            uint64_t max_jump = 0u;
            if (other_ready_can_run) {
                if (cur->ctx.cycle_budget > static_cast<int64_t>(superblock_cycles)) {
                    max_jump = std::min<uint64_t>(static_cast<uint64_t>(cur->ctx.cycle_budget), to_stop);
                }
            } else {
                max_jump = to_stop;
            }
            // Progressive 4x ramp avoids full-VBlank teleport on short store-free loops / sub-frame polls
            // while still reaching a full 4.92M-cycle VBlank in ~25 iterations.
            const uint32_t ramp_step = std::min<uint32_t>(cur->spin_streak - 16u, 11u);
            const uint64_t ramp_cap  = std::max<uint64_t>(superblock_cycles, 16ULL) << ((ramp_step + 1u) * 2u);
            max_jump                 = std::min(max_jump, ramp_cap);
            if (max_jump > eff_cycles) {
                eff_cycles = max_jump;
            }
        }
    }

    cur->ctx.pc = resume_pc;
    if (eff_cycles > superblock_cycles && static_cast<uint64_t>(std::max<int64_t>(cur->ctx.cycle_budget, 0)) <= eff_cycles) {
        cur->ctx.cycle_budget = 0;
    } else {
        cur->ctx.cycle_budget -= static_cast<int64_t>(eff_cycles);
    }
    cur->ctx.total_cycles += eff_cycles;
    cur->ctx.cop0_count   += static_cast<uint32_t>(eff_cycles);
    global_cycles_        += eff_cycles;

    if (global_cycles_ >= next_hw_event_cycle_) {
        advance_hw_events_to(global_cycles_);
    }

    if (halted_) {
        switch_to_next_or_host(YieldReason::Halted);
        return true;
    }

    if (cur->status != THS_RUN) {
        irq_reschedule_pending_ = false;
        switch_to_next_or_host(YieldReason::Blocked);
        return true;
    }

    if (irq_reschedule_pending_) {
        irq_reschedule_pending_ = false;
        if (dispatch_enabled_ && highest_ready_priority() < cur->current_priority) {
            cur->has_saved_budget = (cur->ctx.cycle_budget > 0);
            switch_to_next_or_host(YieldReason::Preempted);
            return true;
        }
    }

    if (global_cycles_ >= run_stop_cycle_) {
        if (cur->ctx.cycle_budget > 0) {
            cur->has_saved_budget = true;
            switch_to_next_or_host(YieldReason::Preempted);
        } else {
            cur->has_saved_budget = false;
            switch_to_next_or_host(YieldReason::TimeSlice);
        }
        return true;
    }

    if (cur->ctx.cycle_budget <= 0) {
        cur->has_saved_budget = false;
        if (!dispatch_enabled_) {
            cur->ctx.cycle_budget = static_cast<int64_t>(compute_slice_for_current());
            return false;
        }
        switch_to_next_or_host(YieldReason::TimeSlice);
        return true;
    }

    return false;
}

uint64_t EeKernel::run_cycles(uint64_t max_cycles) {
    if (max_cycles == 0u || halted_) return 0u;

    const uint64_t start_cycles = global_cycles_;
    run_stop_cycle_             = global_cycles_ + max_cycles;

    while (global_cycles_ < run_stop_cycle_ && !halted_) {
        if (global_cycles_ >= next_hw_event_cycle_) {
            advance_hw_events_to(global_cycles_);
            if (halted_) break;
        }

        const int32_t next_tid = pop_highest_ready();
        if (next_tid == 0) {
            if (next_hw_event_cycle_ <= run_stop_cycle_) {
                global_cycles_ = next_hw_event_cycle_;
                advance_hw_events_to(global_cycles_);
                continue;
            }
            global_cycles_ = run_stop_cycle_;
            break;
        }

        EeThread* next = get_thread(next_tid);
        current_tid_   = next_tid;
        next->status   = THS_RUN;

        const uint64_t max_slice = compute_slice_for_current();
        if (next->has_saved_budget && next->ctx.cycle_budget > 0) {
            next->ctx.cycle_budget = std::min<int64_t>(next->ctx.cycle_budget, static_cast<int64_t>(max_slice));
        } else {
            next->ctx.cycle_budget = static_cast<int64_t>(max_slice);
        }
        next->has_saved_budget = false;

        ++context_switch_count_;
        MicroFiber::switch_to(host_ctx_, next->fiber.context());
    }

    return global_cycles_ - start_cycles;
}

uint64_t EeKernel::run_until_vblank(uint32_t vblank_delta, uint64_t max_cycles) {
    if (vblank_delta == 0u || halted_) return 0u;
    const uint64_t start_cycles = global_cycles_;
    const uint64_t target_vb    = vblank_count_ + vblank_delta;
    const uint64_t hard_stop    = global_cycles_ + max_cycles;

    while (vblank_count_ < target_vb && global_cycles_ < hard_stop && !halted_) {
        const uint64_t to_vb  = (next_vblank_start_cycle_ > global_cycles_)
                                    ? (next_vblank_start_cycle_ - global_cycles_)
                                    : 1ULL;
        const uint64_t rem    = hard_stop - global_cycles_;
        const uint64_t chunk  = std::min(to_vb, rem);
        (void)run_cycles(chunk);
        if (global_cycles_ >= next_hw_event_cycle_ && !halted_) {
            advance_hw_events_to(global_cycles_);
        }
    }
    return global_cycles_ - start_cycles;
}

uint64_t EeKernel::run_until_idle(uint64_t max_cycles) {
    const uint64_t start_cycles = global_cycles_;
    const uint64_t hard_stop    = global_cycles_ + max_cycles;

    auto any_live_threads = [&]() noexcept -> bool {
        for (const auto& t : threads_) {
            if (t != nullptr && t->used && t->status != THS_DORMANT) {
                return true;
            }
        }
        return false;
    };

    while (global_cycles_ < hard_stop && !halted_ && any_live_threads()) {
        const uint64_t step = std::min<uint64_t>(kVblankPeriodEeCycles, hard_stop - global_cycles_);
        (void)run_cycles(step);
    }
    return global_cycles_ - start_cycles;
}

// ============================================================================
// Sony EE Thread Syscalls
// ============================================================================

uint32_t EeKernel::setup_thread(uint32_t gp, uint32_t stack, int32_t stack_size,
                                uint32_t /*args*/, uint32_t root_func) {
    EeThread* t = ensure_thread_slot(1);
    if (t == nullptr) return 0u;

    const bool was_ready = (t->used && t->status == THS_READY);
    if (was_ready) remove_from_ready(1);

    t->used             = true;
    t->status           = THS_RUN;
    t->entry_pc         = root_func;
    t->stack            = (stack != 0u) ? stack : 0x01FC0000u;
    t->stack_size       = (stack_size > 0) ? stack_size : 0x00020000;
    t->gp_reg           = gp;
    t->initial_priority = 64;
    t->current_priority = 64;
    t->attr             = 0u;
    t->option           = 0u;
    t->wait_type        = TSW_NONE;
    t->wait_id          = 0u;
    t->wakeup_count     = 0u;
    t->suspend_count    = 0u;

    const uint32_t sp = (t->stack + static_cast<uint32_t>(t->stack_size) - 16u) & ~0xFu;
    t->ctx.init(arena_.base(), kFastMemRdramBytes);
    if (arena_.is_initialized()) {
        t->ctx.bind_fastmem(arena_.base());
    }
    t->ctx.set_gpr_u32(28u, gp);
    t->ctx.set_gpr_u32(29u, sp);
    t->ctx.set_gpr_u32(31u, kThreadExitSentinelPc);
    t->ctx.pc = root_func;

    if (current_tid_ == 0) {
        t->status = THS_DORMANT;
        if (root_func != 0u) {
            (void)start_thread(1, 0u);
        }
    }
    return sp;
}

uint32_t EeKernel::setup_heap(uint32_t heap_start, int32_t heap_size) noexcept {
    const uint32_t start_phys = heap_start & 0x01FFFFFFu;
    heap_base_   = std::min(start_phys, kMaxGuestHeapEnd);
    heap_cursor_ = heap_base_;
    if (heap_size < 0) {
        heap_end_ = kMaxGuestHeapEnd;
    } else {
        const uint64_t end64 = static_cast<uint64_t>(heap_base_) + static_cast<uint64_t>(static_cast<uint32_t>(heap_size));
        heap_end_ = static_cast<uint32_t>(std::min<uint64_t>(end64, kMaxGuestHeapEnd));
    }
    return heap_end_;
}

uint32_t EeKernel::alloc_heap_bytes(uint32_t bytes, uint32_t align) noexcept {
    if (bytes == 0u) return heap_cursor_;
    uint32_t a = (align == 0u) ? 1u : align;
    if ((a & (a - 1u)) != 0u) {
        a = 64u;
    }
    const uint64_t aligned = (static_cast<uint64_t>(heap_cursor_) + static_cast<uint64_t>(a - 1u)) &
                             ~static_cast<uint64_t>(a - 1u);
    const uint64_t next    = aligned + static_cast<uint64_t>(bytes);
    if (aligned < heap_cursor_ || next > static_cast<uint64_t>(heap_end_)) {
        return 0u;
    }
    heap_cursor_ = static_cast<uint32_t>(next);
    return static_cast<uint32_t>(aligned);
}

int32_t EeKernel::create_thread(const EeGuestThreadParam& param) {
    if (param.initial_priority < 1 || param.initial_priority >= static_cast<int32_t>(kMaxPriorities)) {
        return KE_ILLEGAL_PRIORITY;
    }

    int32_t free_tid = 0;
    for (int32_t tid = 1; tid < static_cast<int32_t>(kMaxThreads); ++tid) {
        const auto& slot = threads_[static_cast<std::size_t>(tid)];
        if (slot == nullptr || !slot->used) {
            free_tid = tid;
            break;
        }
    }
    if (free_tid == 0) return KE_ERROR;

    EeThread* t = ensure_thread_slot(free_tid);
    if (t == nullptr) return KE_ERROR;

    t->used                         = true;
    t->status                       = THS_DORMANT;
    t->entry_pc                     = param.func;
    t->stack                        = param.stack;
    t->stack_size                   = param.stack_size;
    t->gp_reg                       = param.gp_reg;
    t->initial_priority             = param.initial_priority;
    t->current_priority             = param.initial_priority;
    t->attr                         = param.attr;
    t->option                       = param.option;
    t->wait_type                    = TSW_NONE;
    t->wait_id                      = 0u;
    t->wait_result                  = KE_OK;
    t->wait_evf_pattern             = 0u;
    t->wait_evf_mode                = 0u;
    t->wait_evf_res_addr            = 0u;
    t->wait_evf_res_host            = nullptr;
    t->wakeup_count                 = 0u;
    t->suspend_count                = 0u;
    t->pending_syscall_result_apply = false;
    t->has_saved_budget             = false;
    t->last_consume_pc              = 0u;
    t->prev_consume_pc              = 0u;
    t->spin_streak                  = 0u;
    t->spin_checked_pc0             = 0u;
    t->spin_checked_pc1             = 0u;
    t->spin_has_store               = false;
    t->next_in_queue                = 0;
    t->prev_in_queue                = 0;

    t->ctx.init(arena_.base(), kFastMemRdramBytes);
    if (arena_.is_initialized()) {
        t->ctx.bind_fastmem(arena_.base());
    }
    return free_tid;
}

int32_t EeKernel::delete_thread(int32_t tid) {
    if (tid == current_tid_) return KE_ILLEGAL_THID;
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status != THS_DORMANT) return KE_NOT_DORMANT;
    t->used = false;
    return KE_OK;
}

int32_t EeKernel::start_thread(int32_t tid, uint32_t arg) {
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status != THS_DORMANT) return KE_NOT_DORMANT;

    t->current_priority             = t->initial_priority;
    t->wait_type                    = TSW_NONE;
    t->wait_id                      = 0u;
    t->wait_result                  = KE_OK;
    t->wait_evf_pattern             = 0u;
    t->wait_evf_mode                = 0u;
    t->wait_evf_res_addr            = 0u;
    t->wait_evf_res_host            = nullptr;
    t->wakeup_count                 = 0u;
    t->suspend_count                = 0u;
    t->pending_syscall_result_apply = false;
    t->has_saved_budget             = false;
    t->last_consume_pc              = 0u;
    t->prev_consume_pc              = 0u;
    t->spin_streak                  = 0u;
    t->spin_checked_pc0             = 0u;
    t->spin_checked_pc1             = 0u;
    t->spin_has_store               = false;
    t->next_in_queue                = 0;
    t->prev_in_queue                = 0;

    t->ctx.init(arena_.base(), kFastMemRdramBytes);
    if (arena_.is_initialized()) {
        t->ctx.bind_fastmem(arena_.base());
    }

    const uint32_t sp = (t->stack != 0u && t->stack_size > 0)
                            ? ((t->stack + static_cast<uint32_t>(t->stack_size) - 16u) & ~0xFu)
                            : 0x01FC0000u;
    t->ctx.set_gpr_u32(4u, arg);                  // $a0 = arg
    t->ctx.set_gpr_u32(28u, t->gp_reg);           // $gp
    t->ctx.set_gpr_u32(29u, sp);                  // $sp
    t->ctx.set_gpr_u32(31u, kThreadExitSentinelPc); // $ra
    t->ctx.pc = t->entry_pc;

    t->fiber.reset(&EeKernel::fiber_entry_trampoline, &t->trampoline_arg);
    t->status = THS_READY;
    enqueue_ready_back(tid);

    maybe_preempt(false);
    return KE_OK;
}

void EeKernel::exit_thread() {
    EeThread* cur = get_thread(current_tid_);
    if (cur == nullptr) return;
    cur->status        = THS_DORMANT;
    cur->wait_type     = TSW_NONE;
    cur->wait_id       = 0u;
    cur->wakeup_count  = 0u;
    cur->suspend_count = 0u;
    switch_to_next_or_host(YieldReason::Exited);
}

void EeKernel::exit_delete_thread() {
    EeThread* cur = get_thread(current_tid_);
    if (cur == nullptr) return;
    cur->status        = THS_DORMANT;
    cur->used          = false;
    cur->wait_type     = TSW_NONE;
    cur->wait_id       = 0u;
    cur->wakeup_count  = 0u;
    cur->suspend_count = 0u;
    switch_to_next_or_host(YieldReason::Exited);
}

int32_t EeKernel::terminate_thread(int32_t tid, bool /*from_irq*/) {
    if (tid == current_tid_) return KE_ILLEGAL_THID;
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status == THS_DORMANT) return KE_DORMANT;

    if (t->status == THS_READY) {
        remove_from_ready(tid);
    } else if (t->status == THS_WAIT || t->status == THS_WAITSUSPEND) {
        if (t->wait_type == TSW_SEMA && t->wait_id < kMaxSemas) {
            EeSema& s = semas_[t->wait_id];
            wait_queue_remove(s.wait_head, s.wait_tail, s.wait_threads, tid);
        } else if (t->wait_type == TSW_EVENTFLAG && t->wait_id < kMaxEventFlags) {
            EeEventFlag& e = evfs_[t->wait_id];
            wait_queue_remove(e.wait_head, e.wait_tail, e.wait_threads, tid);
        }
    }

    t->status                       = THS_DORMANT;
    t->wait_type                    = TSW_NONE;
    t->wait_id                      = 0u;
    t->wakeup_count                 = 0u;
    t->suspend_count                = 0u;
    t->pending_syscall_result_apply = false;
    t->has_saved_budget             = false;
    return KE_OK;
}

int32_t EeKernel::disable_dispatch_thread() noexcept {
    const bool prev   = dispatch_enabled_;
    dispatch_enabled_ = false;
    return prev ? 1 : 0;
}

int32_t EeKernel::enable_dispatch_thread() {
    const bool prev   = dispatch_enabled_;
    dispatch_enabled_ = true;
    maybe_preempt(false);
    return prev ? 1 : 0;
}

int32_t EeKernel::change_thread_priority(int32_t tid, int32_t new_priority, bool from_irq) {
    tid = resolve_tid(tid);
    if (new_priority < 1 || new_priority >= static_cast<int32_t>(kMaxPriorities)) {
        return KE_ILLEGAL_PRIORITY;
    }
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status == THS_DORMANT) return KE_DORMANT;

    const int32_t old_prio = t->current_priority;
    if (t->status == THS_READY) {
        remove_from_ready(tid);
        t->current_priority = new_priority;
        enqueue_ready_back(tid);
    } else {
        t->current_priority = new_priority;
    }

    maybe_preempt(from_irq);
    return old_prio;
}

int32_t EeKernel::rotate_thread_ready_queue(int32_t priority, bool from_irq) {
    if (priority == 0) {
        const EeThread* cur = get_thread(current_tid_);
        if (cur == nullptr) return KE_ILLEGAL_PRIORITY;
        priority = cur->current_priority;
    }
    if (priority < 1 || priority >= static_cast<int32_t>(kMaxPriorities)) {
        return KE_ILLEGAL_PRIORITY;
    }

    const bool rotating_current = (!from_irq && !in_irq_ && current_tid_ != 0 &&
                                   get_thread(current_tid_) != nullptr &&
                                   get_thread(current_tid_)->current_priority == priority);
    if (rotating_current) {
        if (dispatch_enabled_) {
            switch_to_next_or_host(YieldReason::Rotate);
        }
        return KE_OK;
    }

    const std::size_t p = static_cast<std::size_t>(priority);
    const int32_t head  = ready_head_[p];
    if (head != 0 && ready_head_[p] != ready_tail_[p]) {
        remove_from_ready(head);
        enqueue_ready_back(head);
    }
    return KE_OK;
}

int32_t EeKernel::release_wait_thread(int32_t tid, bool from_irq) {
    reset_current_spin_streak();
    if (tid == current_tid_) return KE_ILLEGAL_THID;
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status != THS_WAIT && t->status != THS_WAITSUSPEND) {
        return KE_NOT_WAIT;
    }

    if (t->wait_type == TSW_SEMA && t->wait_id < kMaxSemas) {
        EeSema& s = semas_[t->wait_id];
        wait_queue_remove(s.wait_head, s.wait_tail, s.wait_threads, tid);
    } else if (t->wait_type == TSW_EVENTFLAG && t->wait_id < kMaxEventFlags) {
        EeEventFlag& e = evfs_[t->wait_id];
        wait_queue_remove(e.wait_head, e.wait_tail, e.wait_threads, tid);
    }

    t->wait_type   = TSW_NONE;
    t->wait_id     = 0u;
    t->wait_result = KE_RELEASE_WAIT;

    if (t->status == THS_WAITSUSPEND) {
        t->status = THS_SUSPEND;
    } else {
        t->status = THS_READY;
        enqueue_ready_back(tid);
        maybe_preempt(from_irq);
    }
    return KE_OK;
}

int32_t EeKernel::refer_thread_status(int32_t tid, EeGuestThreadStatus& out) const noexcept {
    tid = resolve_tid(tid);
    const EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;

    out.status           = t->status;
    out.func             = t->entry_pc;
    out.stack            = t->stack;
    out.stack_size       = t->stack_size;
    out.gp_reg           = t->gp_reg;
    out.initial_priority = t->initial_priority;
    out.current_priority = t->current_priority;
    out.attr             = t->attr;
    out.option           = t->option;
    out.wait_type        = t->wait_type;
    out.wait_id          = t->wait_id;
    out.wakeup_count     = t->wakeup_count;
    return t->status;
}

int32_t EeKernel::sleep_thread() {
    EeThread* cur = get_thread(current_tid_);
    if (cur == nullptr || in_irq_) return KE_ERROR;

    if (cur->wakeup_count > 0u) {
        --cur->wakeup_count;
        return KE_OK;
    }

    cur->status                       = THS_WAIT;
    cur->wait_type                    = TSW_SLEEP;
    cur->wait_id                      = 0u;
    cur->wait_result                  = KE_OK;
    cur->pending_syscall_result_apply = true;
    switch_to_next_or_host(YieldReason::Blocked);
    cur->pending_syscall_result_apply = false;
    return cur->wait_result;
}

int32_t EeKernel::wakeup_thread(int32_t tid, bool from_irq) {
    reset_current_spin_streak();
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status == THS_DORMANT) return KE_DORMANT;

    if (t->wait_type == TSW_SLEEP && (t->status == THS_WAIT || t->status == THS_WAITSUSPEND)) {
        t->wait_type   = TSW_NONE;
        t->wait_id     = 0u;
        t->wait_result = KE_OK;
        if (t->status == THS_WAITSUSPEND) {
            t->status = THS_SUSPEND;
        } else {
            t->status = THS_READY;
            enqueue_ready_back(tid);
            maybe_preempt(from_irq);
        }
        return KE_OK;
    }

    ++t->wakeup_count;
    return KE_OK;
}

int32_t EeKernel::cancel_wakeup_thread(int32_t tid) noexcept {
    tid = resolve_tid(tid);
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status == THS_DORMANT) return KE_DORMANT;
    const int32_t old = static_cast<int32_t>(t->wakeup_count);
    t->wakeup_count   = 0u;
    return old;
}

int32_t EeKernel::suspend_thread(int32_t tid, bool from_irq) {
    tid = resolve_tid(tid);
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status == THS_DORMANT) return KE_DORMANT;

    if (t->status == THS_RUN) {
        if (from_irq || in_irq_) {
            // Defer suspending the interrupted running thread until IRQ exit / next yield
            t->status        = THS_SUSPEND;
            t->suspend_count = 1u;
            irq_reschedule_pending_ = true;
            return KE_OK;
        }
        t->status        = THS_SUSPEND;
        t->suspend_count = 1u;
        switch_to_next_or_host(YieldReason::Blocked);
        return KE_OK;
    }

    if (t->status == THS_READY) {
        remove_from_ready(tid);
        t->status        = THS_SUSPEND;
        t->suspend_count = 1u;
        return KE_OK;
    }

    if (t->status == THS_WAIT) {
        t->status        = THS_WAITSUSPEND;
        t->suspend_count = 1u;
        return KE_OK;
    }

    if (t->status == THS_SUSPEND || t->status == THS_WAITSUSPEND) {
        ++t->suspend_count;
        return KE_OK;
    }
    return KE_ERROR;
}

int32_t EeKernel::resume_thread(int32_t tid, bool from_irq) {
    EeThread* t = get_thread(tid);
    if (t == nullptr) return KE_UNKNOWN_THID;
    if (t->status != THS_SUSPEND && t->status != THS_WAITSUSPEND) {
        return KE_NOT_SUSPEND;
    }

    if (t->suspend_count > 1u) {
        --t->suspend_count;
        return KE_OK;
    }
    t->suspend_count = 0u;

    if (t->status == THS_WAITSUSPEND) {
        t->status = THS_WAIT;
    } else {
        t->status = THS_READY;
        enqueue_ready_back(tid);
        maybe_preempt(from_irq);
    }
    return KE_OK;
}

// ============================================================================
// Sony EE Semaphores
// ============================================================================

int32_t EeKernel::create_sema(const EeGuestSemaParam& param) {
    if (param.max_count <= 0 || param.init_count < 0 || param.init_count > param.max_count) {
        return KE_ERROR;
    }
    for (int32_t id = 1; id < static_cast<int32_t>(kMaxSemas); ++id) {
        EeSema& s = semas_[static_cast<std::size_t>(id)];
        if (!s.used) {
            s.id           = id;
            s.used         = true;
            s.count        = param.init_count;
            s.max_count    = param.max_count;
            s.init_count   = param.init_count;
            s.attr         = param.attr;
            s.option       = param.option;
            s.wait_head    = 0;
            s.wait_tail    = 0;
            s.wait_threads = 0;
            return id;
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::delete_sema(int32_t semid, bool from_irq) {
    if (semid <= 0 || semid >= static_cast<int32_t>(kMaxSemas)) return KE_UNKNOWN_SEMID;
    EeSema& s = semas_[static_cast<std::size_t>(semid)];
    if (!s.used) return KE_UNKNOWN_SEMID;

    bool woke_any = false;
    while (s.wait_head != 0) {
        const int32_t wtid = wait_queue_pop_front(s.wait_head, s.wait_tail, s.wait_threads);
        EeThread* wt       = get_thread(wtid);
        if (wt == nullptr) continue;
        wt->wait_type   = TSW_NONE;
        wt->wait_id     = 0u;
        wt->wait_result = KE_WAIT_DELETE;
        if (wt->status == THS_WAITSUSPEND) {
            wt->status = THS_SUSPEND;
        } else {
            wt->status = THS_READY;
            enqueue_ready_back(wtid);
            woke_any = true;
        }
    }

    s.used = false;
    if (woke_any) maybe_preempt(from_irq);
    return KE_OK;
}

int32_t EeKernel::signal_sema(int32_t semid, bool from_irq) {
    reset_current_spin_streak();
    if (semid <= 0 || semid >= static_cast<int32_t>(kMaxSemas)) return KE_UNKNOWN_SEMID;
    EeSema& s = semas_[static_cast<std::size_t>(semid)];
    if (!s.used) return KE_UNKNOWN_SEMID;

    if (s.wait_head != 0) {
        const int32_t wtid = wait_queue_pop_front(s.wait_head, s.wait_tail, s.wait_threads);
        EeThread* wt       = get_thread(wtid);
        if (wt != nullptr) {
            wt->wait_type   = TSW_NONE;
            wt->wait_id     = 0u;
            wt->wait_result = KE_OK;
            if (wt->status == THS_WAITSUSPEND) {
                wt->status = THS_SUSPEND;
            } else {
                wt->status = THS_READY;
                enqueue_ready_back(wtid);
                maybe_preempt(from_irq);
            }
        }
        return KE_OK;
    }

    if (s.count >= s.max_count) {
        return KE_SEMA_OVF;
    }
    ++s.count;
    return KE_OK;
}

int32_t EeKernel::wait_sema(int32_t semid) {
    if (semid <= 0 || semid >= static_cast<int32_t>(kMaxSemas)) return KE_UNKNOWN_SEMID;
    EeSema& s = semas_[static_cast<std::size_t>(semid)];
    if (!s.used) return KE_UNKNOWN_SEMID;

    if (s.count > 0) {
        --s.count;
        return KE_OK;
    }

    EeThread* cur = get_thread(current_tid_);
    if (cur == nullptr || in_irq_) return KE_ERROR;

    cur->status                       = THS_WAIT;
    cur->wait_type                    = TSW_SEMA;
    cur->wait_id                      = static_cast<uint32_t>(semid);
    cur->wait_result                  = KE_OK;
    cur->pending_syscall_result_apply = true;
    wait_queue_push_back(s.wait_head, s.wait_tail, s.wait_threads, current_tid_);
    switch_to_next_or_host(YieldReason::Blocked);
    cur->pending_syscall_result_apply = false;
    return cur->wait_result;
}

int32_t EeKernel::poll_sema(int32_t semid) noexcept {
    if (semid <= 0 || semid >= static_cast<int32_t>(kMaxSemas)) return KE_UNKNOWN_SEMID;
    EeSema& s = semas_[static_cast<std::size_t>(semid)];
    if (!s.used) return KE_UNKNOWN_SEMID;
    if (s.count <= 0) return KE_SEMA_ZERO;
    --s.count;
    return KE_OK;
}

int32_t EeKernel::refer_sema_status(int32_t semid, EeGuestSemaParam& out) const noexcept {
    if (semid <= 0 || semid >= static_cast<int32_t>(kMaxSemas)) return KE_UNKNOWN_SEMID;
    const EeSema& s = semas_[static_cast<std::size_t>(semid)];
    if (!s.used) return KE_UNKNOWN_SEMID;
    out.count        = s.count;
    out.max_count    = s.max_count;
    out.init_count   = s.init_count;
    out.wait_threads = s.wait_threads;
    out.attr         = s.attr;
    out.option       = s.option;
    return semid;
}

// ============================================================================
// Sony EE EventFlags (EA_SINGLE / EA_MULTI, WEF_AND / WEF_OR / WEF_CLEAR / WEF_CLEAR_ALL)
// ============================================================================

int32_t EeKernel::create_event_flag(const EeGuestEventFlagParam& param) {
    for (int32_t id = 1; id < static_cast<int32_t>(kMaxEventFlags); ++id) {
        EeEventFlag& e = evfs_[static_cast<std::size_t>(id)];
        if (!e.used) {
            e.id           = id;
            e.used         = true;
            e.attr         = param.attr;
            e.option       = param.option;
            e.init_bits    = param.init_bits;
            e.current_bits = param.init_bits;
            e.wait_head    = 0;
            e.wait_tail    = 0;
            e.wait_threads = 0;
            return id;
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::delete_event_flag(int32_t evfid, bool from_irq) {
    if (evfid <= 0 || evfid >= static_cast<int32_t>(kMaxEventFlags)) return KE_UNKNOWN_EVFID;
    EeEventFlag& e = evfs_[static_cast<std::size_t>(evfid)];
    if (!e.used) return KE_UNKNOWN_EVFID;

    bool woke_any = false;
    while (e.wait_head != 0) {
        const int32_t wtid = wait_queue_pop_front(e.wait_head, e.wait_tail, e.wait_threads);
        EeThread* wt       = get_thread(wtid);
        if (wt == nullptr) continue;
        wt->wait_type         = TSW_NONE;
        wt->wait_id           = 0u;
        wt->wait_evf_res_host = nullptr;
        wt->wait_result       = KE_WAIT_DELETE;
        if (wt->status == THS_WAITSUSPEND) {
            wt->status = THS_SUSPEND;
        } else {
            wt->status = THS_READY;
            enqueue_ready_back(wtid);
            woke_any = true;
        }
    }

    e.used = false;
    if (woke_any) maybe_preempt(from_irq);
    return KE_OK;
}

int32_t EeKernel::set_event_flag(int32_t evfid, uint32_t bits, bool from_irq) {
    reset_current_spin_streak();
    if (evfid <= 0 || evfid >= static_cast<int32_t>(kMaxEventFlags)) return KE_UNKNOWN_EVFID;
    EeEventFlag& e = evfs_[static_cast<std::size_t>(evfid)];
    if (!e.used) return KE_UNKNOWN_EVFID;

    e.current_bits |= bits;

    bool woke_any = false;
    int32_t wtid  = e.wait_head;
    while (wtid != 0) {
        EeThread* wt          = get_thread(wtid);
        const int32_t next_id = (wt != nullptr) ? wt->next_in_queue : 0;
        if (wt != nullptr && evf_condition_met(e.current_bits, wt->wait_evf_pattern, wt->wait_evf_mode)) {
            const uint32_t matched_bits = e.current_bits;
            if (wt->wait_evf_res_host != nullptr) {
                *wt->wait_evf_res_host = matched_bits;
            }
            if (wt->wait_evf_res_addr != 0u) {
                (void)write_guest_struct(arena_, wt->wait_evf_res_addr, matched_bits);
            }
            evf_apply_clear(e.current_bits, wt->wait_evf_pattern, wt->wait_evf_mode);

            wait_queue_remove(e.wait_head, e.wait_tail, e.wait_threads, wtid);
            wt->wait_type         = TSW_NONE;
            wt->wait_id           = 0u;
            wt->wait_evf_res_host = nullptr;
            wt->wait_result       = KE_OK;

            if (wt->status == THS_WAITSUSPEND) {
                wt->status = THS_SUSPEND;
            } else {
                wt->status = THS_READY;
                enqueue_ready_back(wtid);
                woke_any = true;
            }

            if ((e.attr & EA_MULTI) == 0u) {
                break; // EA_SINGLE wakes at most one waiter
            }
        }
        wtid = next_id;
    }

    if (woke_any) maybe_preempt(from_irq);
    return KE_OK;
}

int32_t EeKernel::clear_event_flag(int32_t evfid, uint32_t bit_pattern) noexcept {
    if (evfid <= 0 || evfid >= static_cast<int32_t>(kMaxEventFlags)) return KE_UNKNOWN_EVFID;
    EeEventFlag& e = evfs_[static_cast<std::size_t>(evfid)];
    if (!e.used) return KE_UNKNOWN_EVFID;
    e.current_bits &= bit_pattern;
    return KE_OK;
}

int32_t EeKernel::wait_event_flag(int32_t evfid, uint32_t pattern, uint32_t mode,
                                  uint32_t* res_bits_out, uint32_t guest_res_bits_addr) {
    if (evfid <= 0 || evfid >= static_cast<int32_t>(kMaxEventFlags)) return KE_UNKNOWN_EVFID;
    if (pattern == 0u) return KE_EVF_ILPAT;
    if ((mode & ~(WEF_OR | WEF_CLEAR | WEF_CLEAR_ALL)) != 0u) return KE_ILLEGAL_MODE;

    EeEventFlag& e = evfs_[static_cast<std::size_t>(evfid)];
    if (!e.used) return KE_UNKNOWN_EVFID;

    if (evf_condition_met(e.current_bits, pattern, mode)) {
        const uint32_t matched = e.current_bits;
        if (res_bits_out != nullptr) *res_bits_out = matched;
        if (guest_res_bits_addr != 0u) (void)write_guest_struct(arena_, guest_res_bits_addr, matched);
        evf_apply_clear(e.current_bits, pattern, mode);
        return KE_OK;
    }

    if ((e.attr & EA_MULTI) == 0u && e.wait_threads > 0) {
        return KE_EVF_MULTI;
    }

    EeThread* cur = get_thread(current_tid_);
    if (cur == nullptr || in_irq_) return KE_ERROR;

    cur->status                       = THS_WAIT;
    cur->wait_type                    = TSW_EVENTFLAG;
    cur->wait_id                      = static_cast<uint32_t>(evfid);
    cur->wait_evf_pattern             = pattern;
    cur->wait_evf_mode                = mode;
    cur->wait_evf_res_addr            = guest_res_bits_addr;
    cur->wait_evf_res_host            = res_bits_out;
    cur->wait_result                  = KE_OK;
    cur->pending_syscall_result_apply = true;

    wait_queue_push_back(e.wait_head, e.wait_tail, e.wait_threads, current_tid_);
    switch_to_next_or_host(YieldReason::Blocked);
    cur->pending_syscall_result_apply = false;
    cur->wait_evf_res_host            = nullptr;
    return cur->wait_result;
}

int32_t EeKernel::poll_event_flag(int32_t evfid, uint32_t pattern, uint32_t mode,
                                  uint32_t* res_bits_out) noexcept {
    if (evfid <= 0 || evfid >= static_cast<int32_t>(kMaxEventFlags)) return KE_UNKNOWN_EVFID;
    if (pattern == 0u) return KE_EVF_ILPAT;
    if ((mode & ~(WEF_OR | WEF_CLEAR | WEF_CLEAR_ALL)) != 0u) return KE_ILLEGAL_MODE;

    EeEventFlag& e = evfs_[static_cast<std::size_t>(evfid)];
    if (!e.used) return KE_UNKNOWN_EVFID;

    if (!evf_condition_met(e.current_bits, pattern, mode)) {
        return KE_EVF_COND;
    }

    const uint32_t matched = e.current_bits;
    if (res_bits_out != nullptr) *res_bits_out = matched;
    evf_apply_clear(e.current_bits, pattern, mode);
    return KE_OK;
}

int32_t EeKernel::refer_event_flag_status(int32_t evfid, EeGuestEventFlagStatus& out) const noexcept {
    if (evfid <= 0 || evfid >= static_cast<int32_t>(kMaxEventFlags)) return KE_UNKNOWN_EVFID;
    const EeEventFlag& e = evfs_[static_cast<std::size_t>(evfid)];
    if (!e.used) return KE_UNKNOWN_EVFID;

    out.attr         = e.attr;
    out.option       = e.option;
    out.init_bits    = e.init_bits;
    out.current_bits = e.current_bits;
    out.wait_threads = e.wait_threads;
    out.reserved1    = 0;
    out.reserved2    = 0;
    return KE_OK;
}

// ============================================================================
// HSync Alarms, INTC, DMAC & Master Interrupt Control
// ============================================================================

int32_t EeKernel::set_alarm(uint16_t hsync_ticks, uint32_t handler_pc, uint32_t common_arg, uint32_t gp) {
    for (AlarmEntry& a : alarms_) {
        if (!a.active) {
            const uint64_t ticks = (hsync_ticks == 0u) ? 1ULL : static_cast<uint64_t>(hsync_ticks);
            a.id          = next_alarm_id_++;
            a.hsync_ticks = hsync_ticks;
            a.fire_cycle  = global_cycles_ + ticks * kHsyncEeCycles;
            a.handler_pc  = handler_pc;
            a.gp          = gp;
            a.common_arg  = common_arg;
            a.host_cb     = nullptr;
            a.host_user   = nullptr;
            a.active      = true;
            recompute_next_hw_event();
            return a.id;
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::set_host_alarm(uint16_t hsync_ticks, HostAlarmCallback cb, uint32_t common_arg, void* user) {
    if (cb == nullptr) return KE_ERROR;
    for (AlarmEntry& a : alarms_) {
        if (!a.active) {
            const uint64_t ticks = (hsync_ticks == 0u) ? 1ULL : static_cast<uint64_t>(hsync_ticks);
            a.id          = next_alarm_id_++;
            a.hsync_ticks = hsync_ticks;
            a.fire_cycle  = global_cycles_ + ticks * kHsyncEeCycles;
            a.handler_pc  = 0u;
            a.gp          = 0u;
            a.common_arg  = common_arg;
            a.host_cb     = cb;
            a.host_user   = user;
            a.active      = true;
            recompute_next_hw_event();
            return a.id;
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::release_alarm(int32_t alarm_id) noexcept {
    for (AlarmEntry& a : alarms_) {
        if (a.active && a.id == alarm_id) {
            a = AlarmEntry{};
            recompute_next_hw_event();
            return KE_OK;
        }
    }
    return KE_ERROR;
}

static void insert_irq_entry(std::vector<EeKernel::IrqHandlerEntry>& vec,
                             const EeKernel::IrqHandlerEntry& entry, int32_t next) {
    if (next == 0) {
        vec.insert(vec.begin(), entry);
        return;
    }
    if (next > 0) {
        for (auto it = vec.begin(); it != vec.end(); ++it) {
            if (it->id == next) {
                vec.insert(it, entry);
                return;
            }
        }
    }
    vec.push_back(entry);
}

int32_t EeKernel::add_intc_handler(int32_t cause, uint32_t handler_pc, int32_t next, uint32_t arg, uint32_t gp) {
    if (cause < 0 || cause >= static_cast<int32_t>(kNumIntcCauses)) return KE_ERROR;
    IrqHandlerEntry e{};
    e.id         = next_irq_handler_id_++;
    e.cause      = cause;
    e.handler_pc = handler_pc;
    e.gp         = gp;
    e.arg        = arg;
    e.active     = true;
    insert_irq_entry(intc_handlers_[static_cast<std::size_t>(cause)], e, next);
    return e.id;
}

int32_t EeKernel::add_intc_host_handler(int32_t cause, HostIrqCallback cb, int32_t next, uint32_t arg, void* user) {
    if (cause < 0 || cause >= static_cast<int32_t>(kNumIntcCauses) || cb == nullptr) return KE_ERROR;
    IrqHandlerEntry e{};
    e.id        = next_irq_handler_id_++;
    e.cause     = cause;
    e.arg       = arg;
    e.host_cb   = cb;
    e.host_user = user;
    e.active    = true;
    insert_irq_entry(intc_handlers_[static_cast<std::size_t>(cause)], e, next);
    return e.id;
}

int32_t EeKernel::remove_intc_handler(int32_t cause, int32_t handler_id) noexcept {
    if (cause < 0 || cause >= static_cast<int32_t>(kNumIntcCauses)) return KE_ERROR;
    auto& vec = intc_handlers_[static_cast<std::size_t>(cause)];
    for (auto it = vec.begin(); it != vec.end(); ++it) {
        if (it->id == handler_id) {
            vec.erase(it);
            return static_cast<int32_t>(vec.size());
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::enable_intc_handler(int32_t handler_id) noexcept {
    for (auto& vec : intc_handlers_) {
        for (IrqHandlerEntry& h : vec) {
            if (h.active && h.id == handler_id) {
                const bool prev = h.enabled;
                h.enabled       = true;
                return prev ? 1 : 0;
            }
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::disable_intc_handler(int32_t handler_id) noexcept {
    for (auto& vec : intc_handlers_) {
        for (IrqHandlerEntry& h : vec) {
            if (h.active && h.id == handler_id) {
                const bool prev = h.enabled;
                h.enabled       = false;
                return prev ? 1 : 0;
            }
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::enable_intc(int32_t cause) {
    if (cause < 0 || cause >= static_cast<int32_t>(kNumIntcCauses)) return KE_ERROR;
    const uint32_t bit = 1u << static_cast<uint32_t>(cause);
    const bool was_enabled = (i_mask_ & bit) != 0u;
    i_mask_ |= bit;
    if (!was_enabled && (i_stat_ & bit) != 0u && ee_ie_enabled_ && !in_irq_) {
        dispatch_intc_chain(cause);
        check_pending_interrupts();
    }
    return was_enabled ? 0 : 1; // PS2SDK: returns 1 if mask changed from disabled -> enabled
}

int32_t EeKernel::disable_intc(int32_t cause) noexcept {
    if (cause < 0 || cause >= static_cast<int32_t>(kNumIntcCauses)) return KE_ERROR;
    const uint32_t bit = 1u << static_cast<uint32_t>(cause);
    const bool was_enabled = (i_mask_ & bit) != 0u;
    i_mask_ &= ~bit;
    return was_enabled ? 1 : 0; // PS2SDK: returns 1 if mask changed from enabled -> disabled
}

void EeKernel::raise_intc(int32_t cause) {
    if (cause < 0 || cause >= static_cast<int32_t>(kNumIntcCauses)) return;
    reset_current_spin_streak();
    const uint32_t bit = 1u << static_cast<uint32_t>(cause);
    i_stat_ |= bit;
    if (ee_ie_enabled_ && !in_irq_ && (i_mask_ & bit) != 0u) {
        dispatch_intc_chain(cause);
        check_pending_interrupts();
    }
}

int32_t EeKernel::add_dmac_handler(int32_t channel, uint32_t handler_pc, int32_t next, uint32_t arg, uint32_t gp) {
    if (channel < 0 || channel >= static_cast<int32_t>(kNumDmacChannels)) return KE_ERROR;
    IrqHandlerEntry e{};
    e.id         = next_irq_handler_id_++;
    e.cause      = channel;
    e.handler_pc = handler_pc;
    e.gp         = gp;
    e.arg        = arg;
    e.active     = true;
    insert_irq_entry(dmac_handlers_[static_cast<std::size_t>(channel)], e, next);
    return e.id;
}

int32_t EeKernel::add_dmac_host_handler(int32_t channel, HostIrqCallback cb, int32_t next, uint32_t arg, void* user) {
    if (channel < 0 || channel >= static_cast<int32_t>(kNumDmacChannels) || cb == nullptr) return KE_ERROR;
    IrqHandlerEntry e{};
    e.id        = next_irq_handler_id_++;
    e.cause     = channel;
    e.arg       = arg;
    e.host_cb   = cb;
    e.host_user = user;
    e.active    = true;
    insert_irq_entry(dmac_handlers_[static_cast<std::size_t>(channel)], e, next);
    return e.id;
}

int32_t EeKernel::remove_dmac_handler(int32_t channel, int32_t handler_id) noexcept {
    if (channel < 0 || channel >= static_cast<int32_t>(kNumDmacChannels)) return KE_ERROR;
    auto& vec = dmac_handlers_[static_cast<std::size_t>(channel)];
    for (auto it = vec.begin(); it != vec.end(); ++it) {
        if (it->id == handler_id) {
            vec.erase(it);
            return static_cast<int32_t>(vec.size());
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::enable_dmac_handler(int32_t handler_id) noexcept {
    for (auto& vec : dmac_handlers_) {
        for (IrqHandlerEntry& h : vec) {
            if (h.active && h.id == handler_id) {
                const bool prev = h.enabled;
                h.enabled       = true;
                return prev ? 1 : 0;
            }
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::disable_dmac_handler(int32_t handler_id) noexcept {
    for (auto& vec : dmac_handlers_) {
        for (IrqHandlerEntry& h : vec) {
            if (h.active && h.id == handler_id) {
                const bool prev = h.enabled;
                h.enabled       = false;
                return prev ? 1 : 0;
            }
        }
    }
    return KE_ERROR;
}

int32_t EeKernel::enable_dmac(int32_t channel) {
    if (channel < 0 || channel >= static_cast<int32_t>(kNumDmacChannels)) return KE_ERROR;
    const uint32_t mask_bit = 1u << static_cast<uint32_t>(channel + 16);
    const uint32_t stat_bit = 1u << static_cast<uint32_t>(channel);
    const bool was_enabled  = (d_stat_ & mask_bit) != 0u;
    d_stat_ |= mask_bit;
    if (!was_enabled && (d_stat_ & stat_bit) != 0u && ee_ie_enabled_ && !in_irq_) {
        dispatch_dmac_chain(channel);
        check_pending_interrupts();
    }
    return was_enabled ? 0 : 1;
}

int32_t EeKernel::disable_dmac(int32_t channel) noexcept {
    if (channel < 0 || channel >= static_cast<int32_t>(kNumDmacChannels)) return KE_ERROR;
    const uint32_t mask_bit = 1u << static_cast<uint32_t>(channel + 16);
    const bool was_enabled  = (d_stat_ & mask_bit) != 0u;
    d_stat_ &= ~mask_bit;
    return was_enabled ? 1 : 0;
}

void EeKernel::raise_dmac_irq(int32_t channel) {
    if (channel < 0 || channel >= static_cast<int32_t>(kNumDmacChannels)) return;
    reset_current_spin_streak();
    const uint32_t stat_bit = 1u << static_cast<uint32_t>(channel);
    const uint32_t mask_bit = 1u << static_cast<uint32_t>(channel + 16);
    d_stat_ |= stat_bit;
    if (ee_ie_enabled_ && !in_irq_ && (d_stat_ & mask_bit) != 0u) {
        dispatch_dmac_chain(channel);
        check_pending_interrupts();
    }
}

int32_t EeKernel::enable_interrupts() {
    const bool prev = ee_ie_enabled_;
    ee_ie_enabled_  = true;
    if (EeThread* cur = get_thread(current_tid_)) {
        cur->ctx.cop0_status |= (1u << 16u) | 1u;
    }
    if (!prev) {
        check_pending_interrupts();
    }
    return prev ? 1 : 0;
}

int32_t EeKernel::disable_interrupts() noexcept {
    const bool prev = ee_ie_enabled_;
    ee_ie_enabled_  = false;
    if (EeThread* cur = get_thread(current_tid_)) {
        cur->ctx.cop0_status &= ~(1u << 16u);
    }
    return prev ? 1 : 0;
}

void EeKernel::dispatch_intc_chain(int32_t cause) {
    const uint32_t bit = 1u << static_cast<uint32_t>(cause);
    i_stat_ &= ~bit; // Acknowledge cause before executing chain

    // Copy snapshot of handler list in case a handler removes itself
    const auto chain = intc_handlers_[static_cast<std::size_t>(cause)];
    if (chain.empty()) return;

    const bool prev_in_irq = in_irq_;
    in_irq_ = true;

    for (const IrqHandlerEntry& h : chain) {
        if (!h.enabled) continue;
        int32_t ret = 0;
        if (h.host_cb != nullptr) {
            ret = h.host_cb(*this, cause, h.arg, h.host_user);
        } else if (h.handler_pc != 0u && irq_ctx_ != nullptr) {
            if (arena_.is_initialized()) irq_ctx_->bind_fastmem(arena_.base());
            irq_ctx_->set_gpr_s32(2u, 0);                 // $v0 = 0
            irq_ctx_->set_gpr_s32(4u, cause);             // $a0 = cause
            irq_ctx_->set_gpr_u32(5u, h.arg);             // $a1 = arg
            irq_ctx_->set_gpr_u32(6u, h.handler_pc);      // $a2 = addr
            irq_ctx_->set_gpr_u32(28u, h.gp);             // $gp
            irq_ctx_->set_gpr_u32(29u, kKernelIrqStackTop);
            irq_ctx_->set_gpr_u32(31u, kThreadExitSentinelPc);
            fn_table_.dispatch(h.handler_pc, *irq_ctx_, dispatch_opaque());
            ret = irq_ctx_->gpr_s32(2u);
        }
        if (ret == -1) {
            break; // Sony spec: returning -1 terminates remaining handlers for this cause
        }
    }

    in_irq_ = prev_in_irq;
}

void EeKernel::dispatch_dmac_chain(int32_t channel) {
    const uint32_t bit = 1u << static_cast<uint32_t>(channel);
    d_stat_ &= ~bit;

    const auto chain = dmac_handlers_[static_cast<std::size_t>(channel)];
    if (chain.empty()) return;

    const bool prev_in_irq = in_irq_;
    in_irq_ = true;

    for (const IrqHandlerEntry& h : chain) {
        if (!h.enabled) continue;
        int32_t ret = 0;
        if (h.host_cb != nullptr) {
            ret = h.host_cb(*this, channel, h.arg, h.host_user);
        } else if (h.handler_pc != 0u && irq_ctx_ != nullptr) {
            if (arena_.is_initialized()) irq_ctx_->bind_fastmem(arena_.base());
            irq_ctx_->set_gpr_s32(2u, 0);
            irq_ctx_->set_gpr_s32(4u, channel);
            irq_ctx_->set_gpr_u32(5u, h.arg);
            irq_ctx_->set_gpr_u32(6u, h.handler_pc);
            irq_ctx_->set_gpr_u32(28u, h.gp);
            irq_ctx_->set_gpr_u32(29u, kKernelIrqStackTop);
            irq_ctx_->set_gpr_u32(31u, kThreadExitSentinelPc);
            fn_table_.dispatch(h.handler_pc, *irq_ctx_, dispatch_opaque());
            ret = irq_ctx_->gpr_s32(2u);
        }
        if (ret == -1) break;
    }

    in_irq_ = prev_in_irq;
}

void EeKernel::check_pending_interrupts() {
    if (!ee_ie_enabled_ || in_irq_) return;
    for (uint32_t iter = 0u; iter < 4096u && ee_ie_enabled_ && !in_irq_; ++iter) {
        bool dispatched = false;
        for (int32_t c = 0; c < static_cast<int32_t>(kNumIntcCauses) && ee_ie_enabled_ && !in_irq_; ++c) {
            if (((i_stat_ & i_mask_) & (1u << static_cast<uint32_t>(c))) != 0u) {
                dispatch_intc_chain(c);
                dispatched = true;
            }
        }
        for (int32_t ch = 0; ch < static_cast<int32_t>(kNumDmacChannels) && ee_ie_enabled_ && !in_irq_; ++ch) {
            if (((d_stat_ & (d_stat_ >> 16u)) & (1u << static_cast<uint32_t>(ch))) != 0u) {
                dispatch_dmac_chain(ch);
                dispatched = true;
            }
        }
        if (!dispatched) break;
    }
    if (irq_reschedule_pending_ && !in_irq_ && !in_hw_event_pass_) {
        irq_reschedule_pending_ = false;
        maybe_preempt(false);
    }
}

// ============================================================================
// Hardware Timers 0..3 & Deterministic Event Scheduler
// ============================================================================

void EeKernel::sync_timer(uint32_t idx, uint64_t now_cycle, bool allow_irq) {
    if (idx >= kNumHwTimers) return;
    HwTimer& t = timers_[idx];

    if (now_cycle <= t.last_sync_cycle) return;
    const uint64_t delta = now_cycle - t.last_sync_cycle;
    t.last_sync_cycle    = now_cycle;

    if ((t.mode & (1u << 7u)) == 0u) {
        // CUE == 0 (timer stopped)
        return;
    }

    const uint64_t period    = timer_clock_period_ee(t.mode);
    const uint64_t total_sub = t.sub_cycle_rem + delta;
    const uint64_t ticks     = total_sub / period;
    t.sub_cycle_rem          = total_sub % period;
    if (ticks == 0u) return;

    const bool zret = (t.mode & (1u << 6u)) != 0u;
    const bool cmpe = (t.mode & (1u << 8u)) != 0u;
    const bool ovfe = (t.mode & (1u << 9u)) != 0u;

    const uint64_t ticks_to_comp =
        (t.comp > t.count) ? static_cast<uint64_t>(t.comp - t.count)
                           : (65536ULL - static_cast<uint64_t>(t.count) + static_cast<uint64_t>(t.comp));
    const uint64_t ticks_to_ovf = 65536ULL - static_cast<uint64_t>(t.count);

    bool fire_irq = false;

    if (zret && t.comp != 0u) {
        if (ticks >= ticks_to_comp) {
            if (ticks_to_ovf < ticks_to_comp) {
                t.mode |= (1u << 11u); // OVFF
                if (ovfe) fire_irq = true;
            }
            t.mode |= (1u << 10u); // EQUF
            if (cmpe) fire_irq = true;
            const uint64_t rem = ticks - ticks_to_comp;
            t.count = static_cast<uint16_t>(rem % static_cast<uint64_t>(t.comp));
        } else {
            if (ticks >= ticks_to_ovf) {
                t.mode |= (1u << 11u); // OVFF
                if (ovfe) fire_irq = true;
            }
            t.count = static_cast<uint16_t>((static_cast<uint64_t>(t.count) + ticks) & 0xFFFFu);
        }
    } else {
        if (ticks >= ticks_to_comp) {
            t.mode |= (1u << 10u); // EQUF
            if (cmpe) fire_irq = true;
        }
        if (ticks >= ticks_to_ovf) {
            t.mode |= (1u << 11u); // OVFF
            if (ovfe) fire_irq = true;
        }
        t.count = static_cast<uint16_t>((static_cast<uint64_t>(t.count) + ticks) & 0xFFFFu);
    }

    if (fire_irq && allow_irq) {
        raise_intc(INTC_TIM0 + static_cast<int32_t>(idx));
    }
}

uint32_t EeKernel::read_timer_reg(uint32_t timer_idx, uint32_t reg_ofs) noexcept {
    if (timer_idx >= kNumHwTimers) return 0u;
    sync_timer(timer_idx, global_cycles_, false);
    const HwTimer& t = timers_[timer_idx];
    switch (reg_ofs & 0x30u) {
        case 0x00u: return t.count;
        case 0x10u: return t.mode;
        case 0x20u: return t.comp;
        case 0x30u: return (timer_idx < 2u) ? t.hold : 0u;
        default:    return 0u;
    }
}

void EeKernel::write_timer_reg(uint32_t timer_idx, uint32_t reg_ofs, uint32_t val) {
    if (timer_idx >= kNumHwTimers) return;
    sync_timer(timer_idx, global_cycles_, true);
    HwTimer& t = timers_[timer_idx];
    switch (reg_ofs & 0x30u) {
        case 0x00u:
            t.count         = static_cast<uint16_t>(val & 0xFFFFu);
            t.sub_cycle_rem = 0u;
            break;
        case 0x10u: {
            // Bits [10] EQUF and [11] OVFF are write-1-to-clear; bits [9:0] are writable config
            const uint32_t clear_flags = val & 0x0C00u;
            const uint32_t kept_flags  = (t.mode & 0x0C00u) & ~clear_flags;
            t.mode = (val & 0x03FFu) | kept_flags;
            t.last_sync_cycle = global_cycles_;
            break;
        }
        case 0x20u:
            t.comp = static_cast<uint16_t>(val & 0xFFFFu);
            break;
        case 0x30u:
            if (timer_idx < 2u) {
                t.hold = static_cast<uint16_t>(val & 0xFFFFu);
            }
            break;
        default:
            break;
    }
    recompute_next_hw_event();
}

void EeKernel::advance_hw_events_to(uint64_t target_cycle) {
    const bool prev_hw_pass = in_hw_event_pass_;
    in_hw_event_pass_       = true;

    // 1. Sync Hardware Timers 0..3
    for (uint32_t i = 0u; i < kNumHwTimers; ++i) {
        sync_timer(i, target_cycle, true);
    }

    // 2. Fire due HSync Alarms (with Sony PS2 self-rescheduling via non-zero $v0 return)
    for (AlarmEntry& a : alarms_) {
        if (a.active && target_cycle >= a.fire_cycle) {
            const AlarmEntry fired = a;
            a = AlarmEntry{}; // Clear before invoking handler so handler may re-arm or self-reschedule
            reset_current_spin_streak();

            const bool prev_in_irq = in_irq_;
            in_irq_ = true;
            if (fired.host_cb != nullptr) {
                fired.host_cb(*this, fired.id, fired.hsync_ticks, fired.common_arg, fired.host_user);
            } else if (fired.handler_pc != 0u && irq_ctx_ != nullptr) {
                if (arena_.is_initialized()) irq_ctx_->bind_fastmem(arena_.base());
                irq_ctx_->set_gpr_s32(2u, 0); // $v0 = 0 (default one-shot unless handler returns next ticks)
                irq_ctx_->set_gpr_s32(4u, fired.id);
                irq_ctx_->set_gpr_u32(5u, fired.hsync_ticks);
                irq_ctx_->set_gpr_u32(6u, fired.common_arg);
                irq_ctx_->set_gpr_u32(28u, fired.gp);
                irq_ctx_->set_gpr_u32(29u, kKernelIrqStackTop);
                irq_ctx_->set_gpr_u32(31u, kThreadExitSentinelPc);
                fn_table_.dispatch(fired.handler_pc, *irq_ctx_, dispatch_opaque());

                const uint16_t next_ticks = static_cast<uint16_t>(irq_ctx_->gpr_u32(2u) & 0xFFFFu);
                if (next_ticks != 0u && !a.active) {
                    a.id          = fired.id;
                    a.hsync_ticks = next_ticks;
                    a.fire_cycle  = target_cycle + static_cast<uint64_t>(next_ticks) * kHsyncEeCycles;
                    a.handler_pc  = fired.handler_pc;
                    a.gp          = fired.gp;
                    a.common_arg  = fired.common_arg;
                    a.host_cb     = nullptr;
                    a.host_user   = nullptr;
                    a.active      = true;
                }
            }
            in_irq_ = prev_in_irq;
            if (!in_irq_) {
                check_pending_interrupts();
            }
        }
    }

    // 3. Fire VBlank Start / End events in strict chronological order
    while (true) {
        if (!in_vblank_ && target_cycle >= next_vblank_start_cycle_) {
            in_vblank_ = true;
            ++vblank_count_;
            next_vblank_end_cycle_   = next_vblank_start_cycle_ + kVblankDurationEeCycles;
            next_vblank_start_cycle_ += kVblankPeriodEeCycles;

            // Update GS Privileged CSR (toggle FIELD bit13, raise VSINT bit3)
            GsPrivRegs& gs = arena_.mmio().gs_priv();
            gs.csr ^= (1ULL << 13u);
            gs.csr |= (1ULL << 3u);

            // Latch T0/T1 HOLD if gate/hold active
            timers_[0].hold = timers_[0].count;
            timers_[1].hold = timers_[1].count;

            // Update PS2SDK SetVSyncFlag guest memory targets
            if (vsync_flag_addr_ != 0u) {
                const int32_t one = 1;
                (void)write_guest_struct(arena_, vsync_flag_addr_, one);
            }
            if (vsync_counter_addr_ != 0u) {
                uint64_t cnt = 0u;
                if (read_guest_struct(arena_, vsync_counter_addr_, cnt)) {
                    ++cnt;
                    (void)write_guest_struct(arena_, vsync_counter_addr_, cnt);
                }
            }

            raise_intc(INTC_VBLANK_S);
            if ((gs.imr & (1ULL << 11u)) == 0u) {
                raise_intc(INTC_GS);
            }
            continue;
        }

        if (in_vblank_ && target_cycle >= next_vblank_end_cycle_) {
            in_vblank_ = false;
            raise_intc(INTC_VBLANK_E);
            continue;
        }
        break;
    }

    recompute_next_hw_event();
    in_hw_event_pass_ = prev_hw_pass;
}

void EeKernel::recompute_next_hw_event() noexcept {
    uint64_t next_ev = in_vblank_ ? next_vblank_end_cycle_ : next_vblank_start_cycle_;

    for (const AlarmEntry& a : alarms_) {
        if (a.active && a.fire_cycle < next_ev) {
            next_ev = a.fire_cycle;
        }
    }

    for (uint32_t i = 0u; i < kNumHwTimers; ++i) {
        const HwTimer& t = timers_[i];
        if ((t.mode & (1u << 7u)) == 0u) continue; // CUE == 0
        const bool cmpe = (t.mode & (1u << 8u)) != 0u;
        const bool ovfe = (t.mode & (1u << 9u)) != 0u;
        if (!cmpe && !ovfe) continue;

        uint64_t min_ticks = std::numeric_limits<uint64_t>::max();
        if (cmpe) {
            const uint64_t to_comp =
                (t.comp > t.count) ? static_cast<uint64_t>(t.comp - t.count)
                                   : (65536ULL - static_cast<uint64_t>(t.count) + static_cast<uint64_t>(t.comp));
            min_ticks = std::min(min_ticks, to_comp);
        }
        if (ovfe) {
            const uint64_t to_ovf = 65536ULL - static_cast<uint64_t>(t.count);
            min_ticks = std::min(min_ticks, to_ovf);
        }

        const uint64_t period = timer_clock_period_ee(t.mode);
        const uint64_t span   = min_ticks * period;
        const uint64_t fire   = (span > t.sub_cycle_rem)
                                    ? (t.last_sync_cycle + (span - t.sub_cycle_rem))
                                    : (t.last_sync_cycle + 1ULL);
        if (fire < next_ev) {
            next_ev = fire;
        }
    }

    next_hw_event_cycle_ = next_ev;
}

// ============================================================================
// MMIO Static Bridges (Timers 0..3, INTC, DMAC, GS Privileged)
// ============================================================================

uint64_t EeKernel::mmio_timers_read(uint32_t phys, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    const uint32_t idx = (phys - 0x10000000u) >> 11u;
    const uint32_t ofs = phys & 0x7FFu;
    return self->read_timer_reg(idx, ofs);
}

void EeKernel::mmio_timers_write(uint32_t phys, uint64_t val, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    self->reset_current_spin_streak();
    const uint32_t idx = (phys - 0x10000000u) >> 11u;
    const uint32_t ofs = phys & 0x7FFu;
    self->write_timer_reg(idx, ofs, static_cast<uint32_t>(val));
}

uint64_t EeKernel::mmio_intc_read(uint32_t phys, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    if ((phys & 0x10u) == 0u) return self->i_stat_;
    return self->i_mask_;
}

void EeKernel::mmio_intc_write(uint32_t phys, uint64_t val, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    self->reset_current_spin_streak();
    const uint32_t v = static_cast<uint32_t>(val);
    if ((phys & 0x10u) == 0u) {
        self->i_stat_ &= ~v; // I_STAT: write-1-to-clear
    } else {
        self->i_mask_ ^= v;  // I_MASK: write-1-to-toggle (PS2 hardware behavior!)
        self->check_pending_interrupts();
    }
}

uint64_t EeKernel::mmio_ipu_gif_vif_read(uint32_t phys, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    // IPU (0x10002000..0x1000203F): IPU_CMD latches 32-bit value (BUSY=0); IPU_CTRL reports idle
    if (phys >= 0x10002000u && phys < 0x10002040u) {
        if (phys == 0x10002000u) return self->ipu_cmd_;
        if (phys == 0x10002010u) return self->ipu_ctrl_ & ~0x80000000u; // IPU_CTRL (not busy)
        return 0u;
    }
    // GIF (0x10003000..0x100030FF): GIF_STAT (0x10003020) returns 0 (FIFO empty, idle)
    if (phys >= 0x10003000u && phys < 0x10003100u) {
        if (phys == 0x10003010u) return self->gif_mode_;
        if (phys == 0x10003020u) return (self->gif_mode_ & 0x5u); // GIF_STAT: idle, reflect IMT/M3R
        return 0u;
    }
    // VIF0 (0x10003800..0x100039FF)
    if (phys >= 0x10003800u && phys < 0x10003A00u) {
        if (phys == 0x10003800u) return 0u; // VIF0_STAT: idle
        if (phys == 0x10003830u) return self->vif0_mark_;
        return 0u;
    }
    // VIF1 (0x10003C00..0x10003DFF)
    if (phys >= 0x10003C00u && phys < 0x10003E00u) {
        if (phys == 0x10003C00u) return 0u; // VIF1_STAT: idle, FIFO empty
        if (phys == 0x10003C30u) return self->vif1_mark_;
        return 0u;
    }
    return 0u;
}

void EeKernel::mmio_ipu_gif_vif_write(uint32_t phys, uint64_t val, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    self->reset_current_spin_streak();
    const uint32_t v = static_cast<uint32_t>(val);
    if (phys == 0x10002000u) {
        self->ipu_cmd_ = v;
    } else if (phys == 0x10002010u) {
        self->ipu_ctrl_ = v & ~0x80000000u;
    } else if (phys == 0x10003000u) {
        // GIF_CTRL: RST/PSE
        if ((v & 1u) != 0u) self->gif_mode_ = 0u;
    } else if (phys == 0x10003010u) {
        self->gif_mode_ = v & 0x5u;
    } else if (phys == 0x10003830u) {
        self->vif0_mark_ = v & 0xFFFFu;
    } else if (phys == 0x10003C30u) {
        self->vif1_mark_ = v & 0xFFFFu;
    }
}

uint64_t EeKernel::mmio_dmac_read(uint32_t phys, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);

    int ch_idx = -1;
    uint32_t reg_ofs = 0u;
    if (phys >= 0x10008000u && phys < 0x10008100u)      { ch_idx = 0; reg_ofs = phys - 0x10008000u; }
    else if (phys >= 0x10009000u && phys < 0x10009100u) { ch_idx = 1; reg_ofs = phys - 0x10009000u; }
    else if (phys >= 0x1000A000u && phys < 0x1000A100u) { ch_idx = 2; reg_ofs = phys - 0x1000A000u; }
    else if (phys >= 0x1000B000u && phys < 0x1000B100u) { ch_idx = 3; reg_ofs = phys - 0x1000B000u; }
    else if (phys >= 0x1000B400u && phys < 0x1000B500u) { ch_idx = 4; reg_ofs = phys - 0x1000B400u; }
    else if (phys >= 0x1000C000u && phys < 0x1000C100u) { ch_idx = 5; reg_ofs = phys - 0x1000C000u; }
    else if (phys >= 0x1000C400u && phys < 0x1000C500u) { ch_idx = 6; reg_ofs = phys - 0x1000C400u; }
    else if (phys >= 0x1000C800u && phys < 0x1000C900u) { ch_idx = 7; reg_ofs = phys - 0x1000C800u; }
    else if (phys >= 0x1000D000u && phys < 0x1000D100u) { ch_idx = 8; reg_ofs = phys - 0x1000D000u; }
    else if (phys >= 0x1000D400u && phys < 0x1000D500u) { ch_idx = 9; reg_ofs = phys - 0x1000D400u; }

    if (ch_idx >= 0) {
        const DmaChannelRegs& regs = self->dmac_channels_[static_cast<std::size_t>(ch_idx)];
        switch (reg_ofs & 0xF0u) {
            case 0x00u: return regs.chcr;
            case 0x10u: return regs.madr;
            case 0x20u: return regs.qwc;
            case 0x30u: return regs.tadr;
            case 0x40u: return regs.asr0;
            case 0x50u: return regs.asr1;
            case 0x80u: return regs.sadr;
            default:    return 0u;
        }
    }

    switch (phys & 0xFFFFFFF0u) {
        case 0x1000E000u: return self->d_ctrl_;
        case 0x1000E010u: return self->d_stat_;
        case 0x1000E020u: return self->d_pcr_;
        case 0x1000E030u: return self->d_sqwc_;
        case 0x1000E040u: return self->d_rbsr_;
        case 0x1000E050u: return self->d_rbor_;
        case 0x1000E060u: return self->d_stadr_;
        default:          return 0u;
    }
}

void EeKernel::mmio_dmac_write(uint32_t phys, uint64_t val, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    self->reset_current_spin_streak();
    const uint32_t v = static_cast<uint32_t>(val);

    int ch_idx = -1;
    uint32_t reg_ofs = 0u;
    if (phys >= 0x10008000u && phys < 0x10008100u)      { ch_idx = 0; reg_ofs = phys - 0x10008000u; }
    else if (phys >= 0x10009000u && phys < 0x10009100u) { ch_idx = 1; reg_ofs = phys - 0x10009000u; }
    else if (phys >= 0x1000A000u && phys < 0x1000A100u) { ch_idx = 2; reg_ofs = phys - 0x1000A000u; }
    else if (phys >= 0x1000B000u && phys < 0x1000B100u) { ch_idx = 3; reg_ofs = phys - 0x1000B000u; }
    else if (phys >= 0x1000B400u && phys < 0x1000B500u) { ch_idx = 4; reg_ofs = phys - 0x1000B400u; }
    else if (phys >= 0x1000C000u && phys < 0x1000C100u) { ch_idx = 5; reg_ofs = phys - 0x1000C000u; }
    else if (phys >= 0x1000C400u && phys < 0x1000C500u) { ch_idx = 6; reg_ofs = phys - 0x1000C400u; }
    else if (phys >= 0x1000C800u && phys < 0x1000C900u) { ch_idx = 7; reg_ofs = phys - 0x1000C800u; }
    else if (phys >= 0x1000D000u && phys < 0x1000D100u) { ch_idx = 8; reg_ofs = phys - 0x1000D000u; }
    else if (phys >= 0x1000D400u && phys < 0x1000D500u) { ch_idx = 9; reg_ofs = phys - 0x1000D400u; }

    if (ch_idx >= 0) {
        DmaChannelRegs& regs = self->dmac_channels_[static_cast<std::size_t>(ch_idx)];
        switch (reg_ofs & 0xF0u) {
            case 0x00u: { // CHCR
                regs.chcr = v;
                if ((v & 0x100u) != 0u) { // STR=1
                    if (EEContext* cur = self->current_context()) {
                        cur->mfifo.d_ctrl  = self->d_ctrl_;
                        cur->mfifo.d_rbsr  = self->d_rbsr_;
                        cur->mfifo.d_rbor  = self->d_rbor_;
                        cur->mfifo.d_stadr = self->d_stadr_;
                    }
                    bool completed = true;
                    if (self->dmac_start_cb_.on_channel_start != nullptr) {
                        completed = self->dmac_start_cb_.on_channel_start(
                            self->dmac_start_cb_.user, *self, static_cast<DmaChannelId>(ch_idx), regs);
                    }
                    if (completed) {
                        regs.clear_str();
                        regs.qwc = 0u;
                        self->raise_dmac_irq(ch_idx);
                    }
                }
                break;
            }
            case 0x10u: regs.madr = v; break;
            case 0x20u: regs.qwc  = v & 0xFFFFu; break;
            case 0x30u: regs.tadr = v; break;
            case 0x40u: regs.asr0 = v; break;
            case 0x50u: regs.asr1 = v; break;
            case 0x80u: regs.sadr = v; break;
            default:    break;
        }
        return;
    }

    switch (phys & 0xFFFFFFF0u) {
        case 0x1000E000u:
            self->d_ctrl_ = v;
            if (EEContext* cur = self->current_context()) cur->mfifo.d_ctrl = v;
            break;
        case 0x1000E010u:
            // D_STAT lower 16 bits = write-1-to-clear CIS; upper 16 bits = write-1-to-toggle CIM
            self->d_stat_ &= ~(v & 0xFFFFu);
            self->d_stat_ ^= (v & 0xFFFF0000u);
            self->check_pending_interrupts();
            break;
        case 0x1000E020u:
            self->d_pcr_ = v;
            break;
        case 0x1000E030u:
            self->d_sqwc_ = v;
            break;
        case 0x1000E040u:
            self->d_rbsr_ = v;
            if (EEContext* cur = self->current_context()) cur->mfifo.d_rbsr = v;
            break;
        case 0x1000E050u:
            self->d_rbor_ = v;
            if (EEContext* cur = self->current_context()) cur->mfifo.d_rbor = v;
            break;
        case 0x1000E060u:
            self->d_stadr_ = v;
            if (EEContext* cur = self->current_context()) cur->mfifo.d_stadr = v;
            break;
        default:
            break;
    }
}

uint64_t EeKernel::mmio_sbus_misc_read(uint32_t phys, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    switch (phys & 0xFFFFFFF0u) {
        case 0x1000F130u: return 0u; // EE stdio
        case 0x1000F200u: // SBUS MSCOM (SIF_REG_MAINADDR, Sony reg 1)
            return (self->sif_bridge_cb_.on_sif_get_reg != nullptr)
                       ? self->sif_bridge_cb_.on_sif_get_reg(self->sif_bridge_cb_.user, 1u)
                       : self->sif_regs_[0];
        case 0x1000F210u: // SBUS SMCOM (SIF_REG_SUBADDR, Sony reg 2)
            return (self->sif_bridge_cb_.on_sif_get_reg != nullptr)
                       ? self->sif_bridge_cb_.on_sif_get_reg(self->sif_bridge_cb_.user, 2u)
                       : self->sif_regs_[1];
        case 0x1000F220u: // SBUS MSFLG (SIF_REG_MSFLAG, Sony reg 3)
            return (self->sif_bridge_cb_.on_sif_get_reg != nullptr)
                       ? self->sif_bridge_cb_.on_sif_get_reg(self->sif_bridge_cb_.user, 3u)
                       : self->sif_regs_[2];
        case 0x1000F230u: // SBUS SMFLG (SIF_REG_SMFLAG, Sony reg 4)
            return (self->sif_bridge_cb_.on_sif_get_reg != nullptr)
                       ? self->sif_bridge_cb_.on_sif_get_reg(self->sif_bridge_cb_.user, 4u)
                       : self->sif_regs_[3];
        case 0x1000F240u: return self->sbus_f240_;
        case 0x1000F260u: return self->sbus_f260_;
        case 0x1000F520u: // D_ENABLER
        case 0x1000F590u: // D_ENABLEW readback
            return self->d_enable_;
        default:
            return 0u;
    }
}

void EeKernel::mmio_sbus_misc_write(uint32_t phys, uint64_t val, uint8_t /*width*/, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    self->reset_current_spin_streak();
    const uint32_t v = static_cast<uint32_t>(val);
    switch (phys & 0xFFFFFFF0u) {
        case 0x1000F130u: break; // EE stdio sink
        case 0x1000F200u:
            if (self->sif_bridge_cb_.on_sif_set_reg != nullptr) {
                (void)self->sif_bridge_cb_.on_sif_set_reg(self->sif_bridge_cb_.user, 1u, v);
            } else {
                self->sif_regs_[0] = v;
            }
            break;
        case 0x1000F210u:
            if (self->sif_bridge_cb_.on_sif_set_reg != nullptr) {
                (void)self->sif_bridge_cb_.on_sif_set_reg(self->sif_bridge_cb_.user, 2u, v);
            } else {
                self->sif_regs_[1] = v;
            }
            break;
        case 0x1000F220u:
            if (self->sif_bridge_cb_.on_sif_set_reg != nullptr) {
                (void)self->sif_bridge_cb_.on_sif_set_reg(self->sif_bridge_cb_.user, 3u, v);
            } else {
                self->sif_regs_[2] = v;
            }
            break;
        case 0x1000F230u:
            if (self->sif_bridge_cb_.on_sif_set_reg != nullptr) {
                (void)self->sif_bridge_cb_.on_sif_set_reg(self->sif_bridge_cb_.user, 4u, v);
            } else {
                self->sif_regs_[3] = v;
            }
            break;
        case 0x1000F240u: self->sbus_f240_ = v; break;
        case 0x1000F260u: self->sbus_f260_ = v; break;
        case 0x1000F520u:
        case 0x1000F590u:
            self->d_enable_ = v;
            break;
        default:
            break;
    }
}

uint64_t EeKernel::mmio_gs_priv_read(uint32_t phys, uint8_t width, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    const GsPrivRegs& gs = self->arena_.mmio().gs_priv();
    const uint32_t ofs   = (phys - kGsPrivPhysBase) & ~0xFu;
    uint64_t v = 0u;
    switch (ofs) {
        case 0x0000u: v = gs.pmode; break;
        case 0x0010u: v = gs.smode1; break;
        case 0x0020u: v = gs.smode2; break;
        case 0x0030u: v = gs.srfsh; break;
        case 0x0040u: v = gs.synch1; break;
        case 0x0050u: v = gs.synch2; break;
        case 0x0060u: v = gs.syncv; break;
        case 0x0070u: v = gs.dispfb1; break;
        case 0x0080u: v = gs.display1; break;
        case 0x0090u: v = gs.dispfb2; break;
        case 0x00A0u: v = gs.display2; break;
        case 0x00B0u: v = gs.extbuf; break;
        case 0x00C0u: v = gs.extdata; break;
        case 0x00D0u: v = gs.extwrite; break;
        case 0x00E0u: v = gs.bgcolor; break;
        case 0x1000u: v = gs.csr; break;
        case 0x1010u: v = gs.imr; break;
        case 0x1040u: v = gs.busdir; break;
        case 0x1080u: v = gs.siglblid; break;
        default:      v = 0u; break;
    }
    v >>= (phys & 7u) * 8u;
    if (width == 1u) return v & 0xFFULL;
    if (width == 2u) return v & 0xFFFFULL;
    if (width == 4u) return v & 0xFFFFFFFFULL;
    return v;
}

void EeKernel::mmio_gs_priv_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept {
    auto* self = static_cast<EeKernel*>(user);
    self->reset_current_spin_streak();
    GsPrivRegs& gs           = self->arena_.mmio().gs_priv();
    const uint32_t ofs       = (phys - kGsPrivPhysBase) & ~0xFu;
    const uint32_t shift     = (phys & 7u) * 8u;
    const uint64_t wmask     = (width >= 8u) ? ~0ULL : ((1ULL << (static_cast<uint32_t>(width) * 8u)) - 1ULL);
    const uint64_t smask     = wmask << shift;
    const uint64_t sval      = (val & wmask) << shift;
    auto wr = [&](uint64_t& r) noexcept { r = (r & ~smask) | sval; };

    switch (ofs) {
        case 0x0000u: wr(gs.pmode); break;
        case 0x0010u: wr(gs.smode1); break;
        case 0x0020u: wr(gs.smode2); break;
        case 0x0030u: wr(gs.srfsh); break;
        case 0x0040u: wr(gs.synch1); break;
        case 0x0050u: wr(gs.synch2); break;
        case 0x0060u: wr(gs.syncv); break;
        case 0x0070u: wr(gs.dispfb1); break;
        case 0x0080u: wr(gs.display1); break;
        case 0x0090u: wr(gs.dispfb2); break;
        case 0x00A0u: wr(gs.display2); break;
        case 0x00B0u: wr(gs.extbuf); break;
        case 0x00C0u: wr(gs.extdata); break;
        case 0x00D0u: wr(gs.extwrite); break;
        case 0x00E0u: wr(gs.bgcolor); break;
        case 0x1000u:
            gs.csr &= ~(sval & 0x1FULL); // Write-1-to-clear interrupt flags
            if ((sval & (1ULL << 9u)) != 0u) {
                gs.csr = (gs.csr & 0xFFFFFFFF00000000ULL) | 0x4000ULL;
            }
            break;
        case 0x1010u:
            gs.imr = (gs.imr & ~smask) | (sval & 0x7F00ULL);
            break;
        case 0x1040u: wr(gs.busdir); break;
        case 0x1080u: wr(gs.siglblid); break;
        default: break;
    }
}

// ============================================================================
// Complete Sony Numeric Syscall Dispatcher (0x01..0x85, 0xFC/0xFD & negative i*)
// ============================================================================

namespace {

[[nodiscard]] constexpr int32_t normalize_ps2_syscall_code(int32_t raw_code) noexcept {
    if (raw_code >= 0xFF00 && raw_code <= 0xFFFF) {
        return static_cast<int32_t>(static_cast<int16_t>(raw_code));
    }
    return raw_code;
}

[[nodiscard]] constexpr int32_t syscall_override_slot(int32_t code) noexcept {
    if (code < -255 || code > 255) return -1;
    return (code < 0) ? (256 + ((-code) & 0xFF)) : (code & 0xFF);
}

} // namespace

int32_t EeKernel::dispatch_syscall(EEContext& ctx) {
    const int32_t num = ctx.gpr_s32(3u); // $v1 holds Sony EE syscall number
    return dispatch_syscall(num, ctx);
}

int32_t EeKernel::dispatch_syscall(int32_t syscall_num, EEContext& ctx) {
    reset_current_spin_streak();
    const int32_t code     = normalize_ps2_syscall_code(syscall_num);
    const bool    from_irq = (code < 0) || in_irq_;

    // Check guest SetSyscall (0x74) override table first (except for SetSyscall itself).
    // Only dispatch lifted/mapped guest handlers; raw KSEG0 BIOS hot-patches copied to
    // 0x8007xxxx by Sony libkernl are unmapped and must fall through to HLE syscalls.
    if (code != 0x74) {
        const int32_t ovr_slot = syscall_override_slot(code);
        if (ovr_slot >= 0) {
            const uint32_t override_pc = syscall_overrides_[static_cast<std::size_t>(ovr_slot)];
            if (override_pc != 0u && fn_table_.is_mapped(override_pc)) {
                fn_table_.dispatch(override_pc, ctx, dispatch_opaque());
                return ctx.gpr_s32(2u);
            }
        }
    }

    const uint32_t a0 = ctx.gpr_u32(4u);
    const uint32_t a1 = ctx.gpr_u32(5u);
    const uint32_t a2 = ctx.gpr_u32(6u);
    const uint32_t a3 = ctx.gpr_u32(7u);
    const uint32_t t0 = ctx.gpr_u32(8u);
    const uint32_t gp = ctx.gpr_u32(28u);

    int32_t result = KE_OK;

    switch (code) {
        case 0x01: // ResetEE(init_bitfield)
            result = KE_OK;
            break;

        case 0x02: // SetGsCrt(interlace, mode, ffmd)
            arena_.mmio().gs_priv().smode2 =
                (static_cast<uint64_t>(a0 & 1u)) |
                (static_cast<uint64_t>(a2 & 1u) << 1u);
            result = KE_OK;
            break;

        case 0x04: // Exit(status)
            halted_      = true;
            exit_status_ = static_cast<int32_t>(a0);
            ctx.set_gpr_s32(2u, KE_OK);
            if (current_tid_ != 0 && !in_irq_) {
                switch_to_next_or_host(YieldReason::Halted);
            }
            return KE_OK;

        case 0x06: // LoadExecPS2
        case 0x07: // ExecPS2
            halted_      = true;
            exit_status_ = 0;
            result       = KE_OK;
            break;

        case 0x10:  // AddIntcHandler(cause, handler, next, arg) / AddIntcHandler2
        case -0x10:
            result = add_intc_handler(static_cast<int32_t>(a0), a1, static_cast<int32_t>(a2), a3, gp);
            break;

        case 0x11:  // RemoveIntcHandler(cause, id)
        case -0x11:
            result = remove_intc_handler(static_cast<int32_t>(a0), static_cast<int32_t>(a1));
            break;

        case 0x12:  // AddDmacHandler(channel, handler, next, arg) / AddDmacHandler2
        case -0x12:
            result = add_dmac_handler(static_cast<int32_t>(a0), a1, static_cast<int32_t>(a2), a3, gp);
            break;

        case 0x13:  // RemoveDmacHandler(channel, id)
        case -0x13:
            result = remove_dmac_handler(static_cast<int32_t>(a0), static_cast<int32_t>(a1));
            break;

        case 0x14:  // _EnableIntc
        case 0x1A:  // _iEnableIntc
        case -0x1A:
            result = enable_intc(static_cast<int32_t>(a0));
            break;

        case 0x15:  // _DisableIntc
        case 0x1B:  // _iDisableIntc
        case -0x1B:
            result = disable_intc(static_cast<int32_t>(a0));
            break;

        case 0x16:  // _EnableDmac
        case 0x1C:  // _iEnableDmac
        case -0x1C:
            result = enable_dmac(static_cast<int32_t>(a0));
            break;

        case 0x17:  // _DisableDmac
        case 0x1D:  // _iDisableDmac
        case -0x1D:
            result = disable_dmac(static_cast<int32_t>(a0));
            break;

        case 0x18:  // SetAlarm
        case 0xFC:  // SetAlarm (Sony alternate syscall id)
        case -0x1E: // iSetAlarm
        case -0xFD: // iSetAlarm (Sony alternate syscall id)
            result = set_alarm(static_cast<uint16_t>(a0 & 0xFFFFu), a1, a2, gp);
            break;

        case 0x19:  // ReleaseAlarm (CancelAlarm)
        case 0xFE:  // ReleaseAlarm (Sony alternate syscall id)
        case -0x1F: // iReleaseAlarm (iCancelAlarm)
        case -0xFF: // iReleaseAlarm (Sony alternate syscall id)
            result = release_alarm(static_cast<int32_t>(a0));
            break;

        case 0x20: { // CreateThread(ee_thread_t* param)
            EeGuestThreadParam param{};
            if (!read_guest_struct(arena_, a0, param)) {
                result = KE_ERROR;
            } else {
                result = create_thread(param);
            }
            break;
        }

        case 0x21: // DeleteThread(tid)
            result = delete_thread(static_cast<int32_t>(a0));
            break;

        case 0x22: // StartThread(tid, arg)
            result = start_thread(static_cast<int32_t>(a0), a1);
            break;

        case 0x23: // ExitThread()
            exit_thread();
            return KE_OK;

        case 0x24: // ExitDeleteThread()
            exit_delete_thread();
            return KE_OK;

        case 0x25: // TerminateThread(tid)
            result = terminate_thread(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x26:  // iTerminateThread(tid)
        case -0x26:
            result = terminate_thread(static_cast<int32_t>(a0), true);
            break;

        case 0x27: // DisableDispatchThread()
            result = disable_dispatch_thread();
            break;

        case 0x28: // EnableDispatchThread()
            result = enable_dispatch_thread();
            break;

        case 0x29: // ChangeThreadPriority(tid, prio)
            result = change_thread_priority(static_cast<int32_t>(a0), static_cast<int32_t>(a1), from_irq);
            break;

        case 0x2A:  // iChangeThreadPriority(tid, prio)
        case -0x2A:
            result = change_thread_priority(static_cast<int32_t>(a0), static_cast<int32_t>(a1), true);
            break;

        case 0x2B: // RotateThreadReadyQueue(prio)
            result = rotate_thread_ready_queue(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x2C:  // iRotateThreadReadyQueue(prio)
        case -0x2C:
            result = rotate_thread_ready_queue(static_cast<int32_t>(a0), true);
            break;

        case 0x2D: // ReleaseWaitThread(tid)
            result = release_wait_thread(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x2E:  // iReleaseWaitThread(tid)
        case -0x2E:
            result = release_wait_thread(static_cast<int32_t>(a0), true);
            break;

        case 0x2F:  // GetThreadId()
        case -0x2F: // iGetThreadId()
            result = get_thread_id();
            break;

        case 0x30:  // ReferThreadStatus(tid, status_ptr)
        case 0x31:  // iReferThreadStatus(tid, status_ptr)
        case -0x31: {
            EeGuestThreadStatus st{};
            result = refer_thread_status(static_cast<int32_t>(a0), st);
            if (result >= 0 && a1 != 0u) {
                if (!write_guest_struct(arena_, a1, st)) {
                    result = KE_ERROR;
                }
            }
            break;
        }

        case 0x32: // SleepThread()
            result = sleep_thread();
            break;

        case 0x33: // WakeupThread(tid)
            result = wakeup_thread(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x34:  // iWakeupThread(tid)
        case -0x34:
            result = wakeup_thread(static_cast<int32_t>(a0), true);
            break;

        case 0x35:  // CancelWakeupThread(tid)
        case 0x36:  // iCancelWakeupThread(tid)
        case -0x36:
            result = cancel_wakeup_thread(static_cast<int32_t>(a0));
            break;

        case 0x37: // SuspendThread(tid)
            result = suspend_thread(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x38:  // iSuspendThread(tid)
        case -0x38:
            result = suspend_thread(static_cast<int32_t>(a0), true);
            break;

        case 0x39: // ResumeThread(tid)
            result = resume_thread(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x3A:  // iResumeThread(tid)
        case -0x3A:
            result = resume_thread(static_cast<int32_t>(a0), true);
            break;

        case 0x3B: // JoinThread()
            result = KE_OK;
            break;

        case 0x3C: { // SetupThread(gp, stack, stack_size, args, root_func)
            const uint32_t sp = setup_thread(a0, a1, static_cast<int32_t>(a2), a3, t0);
            ctx.set_gpr_u32(2u, sp);
            return static_cast<int32_t>(sp);
        }

        case 0x3D: { // SetupHeap(heap_start, heap_size)
            const uint32_t end = setup_heap(a0, static_cast<int32_t>(a1));
            ctx.set_gpr_u32(2u, end);
            return static_cast<int32_t>(end);
        }

        case 0x3E: { // EndOfHeap()
            const uint32_t end = end_of_heap();
            ctx.set_gpr_u32(2u, end);
            return static_cast<int32_t>(end);
        }

        case 0x40: { // CreateSema(ee_sema_t* param)
            EeGuestSemaParam param{};
            if (!read_guest_struct(arena_, a0, param)) {
                result = KE_ERROR;
            } else {
                result = create_sema(param);
            }
            break;
        }

        case 0x41: // DeleteSema(semid)
            result = delete_sema(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x49:
        case -0x49: // iDeleteSema(semid)
            result = delete_sema(static_cast<int32_t>(a0), true);
            break;

        case 0x42: // SignalSema(semid)
            result = signal_sema(static_cast<int32_t>(a0), from_irq);
            break;

        case 0x43:
        case -0x43: // iSignalSema(semid)
            result = signal_sema(static_cast<int32_t>(a0), true);
            break;

        case 0x44: // WaitSema(semid)
            result = wait_sema(static_cast<int32_t>(a0));
            break;

        case 0x45:  // PollSema(semid) -> returns semid on success, <0 when count==0 (Sony EE Kernel ABI)
        case 0x46:
        case -0x46: { // iPollSema(semid)
            const int32_t sid = static_cast<int32_t>(a0);
            result            = poll_sema(sid);
            if (result == KE_OK) result = sid;
            break;
        }

        case 0x47:  // ReferSemaStatus(semid, param_ptr)
        case 0x48:
        case -0x48: { // iReferSemaStatus(semid, param_ptr)
            EeGuestSemaParam st{};
            result = refer_sema_status(static_cast<int32_t>(a0), st);
            if (result > 0 && a1 != 0u) {
                if (!write_guest_struct(arena_, a1, st)) {
                    result = KE_ERROR;
                }
            }
            break;
        }

        case 0x4A: // SetOsdConfigParam(ptr)
        case 0x6E: {
            uint32_t cfg = 0u;
            if (!read_guest_struct(arena_, a0, cfg)) {
                result = KE_ERROR;
            } else {
                osd_config_param_ = cfg;
                result            = KE_OK;
            }
            break;
        }

        case 0x4B: // GetOsdConfigParam(ptr)
        case 0x6F: {
            if (!write_guest_struct(arena_, a0, osd_config_param_)) {
                result = KE_ERROR;
            } else {
                result = KE_OK;
            }
            break;
        }

        case 0x50: { // CreateEventFlag(param_ptr)
            EeGuestEventFlagParam param{};
            if (!read_guest_struct(arena_, a0, param)) {
                result = KE_ERROR;
            } else {
                result = create_event_flag(param);
            }
            break;
        }

        case 0x51: // DeleteEventFlag(evfid)
            result = delete_event_flag(static_cast<int32_t>(a0), from_irq);
            break;

        case -0x51: // iDeleteEventFlag(evfid)
            result = delete_event_flag(static_cast<int32_t>(a0), true);
            break;

        case 0x52: // SetEventFlag(evfid, bits)
            result = set_event_flag(static_cast<int32_t>(a0), a1, from_irq);
            break;

        case -0x53: // iSetEventFlag(evfid, bits)
            result = set_event_flag(static_cast<int32_t>(a0), a1, true);
            break;

        case 0x54:  // ClearEventFlag(evfid, pattern)
        case -0x55: // iClearEventFlag(evfid, pattern)
            result = clear_event_flag(static_cast<int32_t>(a0), a1);
            break;

        case 0x56: { // WaitEventFlag(evfid, pattern, mode, res_bits_addr)
            uint32_t res_bits = 0u;
            result = wait_event_flag(static_cast<int32_t>(a0), a1, a2,
                                     (a3 != 0u) ? &res_bits : nullptr, a3);
            break;
        }

        case 0x57:  // PollEventFlag(evfid, pattern, mode, res_bits_addr)
        case -0x58: { // iPollEventFlag(evfid, pattern, mode, res_bits_addr)
            uint32_t res_bits = 0u;
            result = poll_event_flag(static_cast<int32_t>(a0), a1, a2, &res_bits);
            if (result == KE_OK && a3 != 0u) {
                (void)write_guest_struct(arena_, a3, res_bits);
            }
            break;
        }

        case 0x59:  // ReferEventFlagStatus(evfid, status_ptr)
        case -0x5A: { // iReferEventFlagStatus(evfid, status_ptr)
            EeGuestEventFlagStatus st{};
            result = refer_event_flag_status(static_cast<int32_t>(a0), st);
            if (result == KE_OK && a1 != 0u) {
                if (!write_guest_struct(arena_, a1, st)) {
                    result = KE_ERROR;
                }
            }
            break;
        }

        case 0x5A: // Copy / no-op
            result = KE_OK;
            break;

        case 0x5C:  // EnableIntcHandler(handler_id)
        case -0x5C:
            result = enable_intc_handler(static_cast<int32_t>(a0));
            break;

        case 0x5D:  // DisableIntcHandler(handler_id)
        case -0x5D:
            result = disable_intc_handler(static_cast<int32_t>(a0));
            break;

        case 0x5E:  // EnableDmacHandler(handler_id)
        case -0x5E:
            result = enable_dmac_handler(static_cast<int32_t>(a0));
            break;

        case 0x5F:  // DisableDmacHandler(handler_id)
        case -0x5F:
            result = disable_dmac_handler(static_cast<int32_t>(a0));
            break;

        case 0x61:  // EnableCache
        case 0x62:  // DisableCache
        case 0x64:  // FlushCache(mode) — x86-64 hardware cache coherent
        case -0x68: // iFlushCache(mode)
            result = KE_OK;
            break;

        case 0x70:  // GsGetIMR()
        case -0x70: {
            const uint64_t imr = arena_.mmio().gs_priv().imr;
            ctx.set_gpr_u64(2u, imr);
            return static_cast<int32_t>(imr);
        }

        case 0x71:  // GsPutIMR(imr)
        case -0x71: {
            GsPrivRegs& gs     = arena_.mmio().gs_priv();
            const uint64_t old = gs.imr;
            gs.imr             = static_cast<uint64_t>(a0) & 0x7F00ULL;
            ctx.set_gpr_u64(2u, old);
            return static_cast<int32_t>(old);
        }

        case 0x73:  // SetVSyncFlag(flag_ptr, counter_ptr)
        case -0x73: // iSetVSyncFlag(flag_ptr, counter_ptr)
            vsync_flag_addr_    = a0;
            vsync_counter_addr_ = a1;
            result              = KE_OK;
            break;

        case 0x74: { // SetSyscall(code, fn_pc)
            const int32_t target_code = normalize_ps2_syscall_code(static_cast<int32_t>(a0));
            const int32_t slot        = syscall_override_slot(target_code);
            if (slot >= 0) {
                syscall_overrides_[static_cast<std::size_t>(slot)] = a1;
                result = KE_OK;
            } else {
                result = KE_ERROR;
            }
            break;
        }

        case 0x76:  // SifDmaStat(id)
        case -0x76:
            result = -1; // Immediately completed
            break;

        case 0x77:  // SifSetDma(sdd_addr, len)
        case -0x77: {
            if (sif_bridge_cb_.on_sif_set_dma != nullptr) {
                result = sif_bridge_cb_.on_sif_set_dma(sif_bridge_cb_.user, *this, ctx, a0, a1, from_irq);
                break;
            }
            const uint32_t count = a1;
            for (uint32_t i = 0u; i < count; ++i) {
                EeSifDmaTransfer xfer{};
                if (read_guest_struct(arena_, a0 + i * static_cast<uint32_t>(sizeof(EeSifDmaTransfer)), xfer)) {
                    if (xfer.size > 0u &&
                        is_valid_rdram_guest_range(xfer.src, xfer.size) &&
                        is_valid_rdram_guest_range(xfer.dest, xfer.size)) {
                        std::memmove(arena_.rdram_ptr() + static_cast<std::size_t>(xfer.dest & 0x01FFFFFFu),
                                     arena_.rdram_ptr() + static_cast<std::size_t>(xfer.src & 0x01FFFFFFu),
                                     xfer.size);
                    }
                }
            }
            result = next_sif_dma_id_++;
            break;
        }

        case 0x78:  // SifSetDChain()
        case -0x78: // iSifSetDChain()
            if (sif_set_dchain_cb_ != nullptr) {
                sif_set_dchain_cb_(sif_set_dchain_user_);
            }
            result = KE_OK;
            break;

        case 0x79:  // SifSetReg(reg, val)
        case -0x79: {
            if (sif_bridge_cb_.on_sif_set_reg != nullptr) {
                result = sif_bridge_cb_.on_sif_set_reg(sif_bridge_cb_.user, a0, a1);
                break;
            }
            const uint32_t reg_idx = a0 & 0x7FFFFFFFu;
            if (reg_idx < sif_regs_.size()) {
                sif_regs_[reg_idx] = a1;
                result = 1;
            } else {
                result = 0;
            }
            break;
        }

        case 0x7A:  // SifGetReg(reg)
        case -0x7A: {
            if (sif_bridge_cb_.on_sif_get_reg != nullptr) {
                result = static_cast<int32_t>(sif_bridge_cb_.on_sif_get_reg(sif_bridge_cb_.user, a0));
                break;
            }
            const uint32_t reg_idx = a0 & 0x7FFFFFFFu;
            result = (reg_idx < sif_regs_.size()) ? static_cast<int32_t>(sif_regs_[reg_idx]) : 0;
            break;
        }

        case 0x7B: // ExecOSD
            result = KE_OK;
            break;

        case 0x7C: // Deci2Call (retail PS2 with no DECI2 TOOL host attached returns -1)
            result = KE_ERROR;
            break;

        case 0x7E: // MachineType()
            result = 0x10000;
            break;

        case 0x7F: // GetMemorySize()
            result = static_cast<int32_t>(kFastMemRdramBytes); // 32 MiB
            break;

        case 0x80:  // SifWriteBackDCache
        case -0x80: // iSifWriteBackDCache
        case 0x81:
        case 0x82:
            result = KE_OK;
            break;

        case 0x83: // GetSystemTime / cycle counter low 64-bit
            ctx.set_gpr_u64(2u, global_cycles_);
            return static_cast<int32_t>(global_cycles_ & 0xFFFFFFFFULL);

        case 0x84: // EnableInterrupts (EIntr)
            result = enable_interrupts();
            break;

        case 0x85: // DisableInterrupts (DIntr)
            result = disable_interrupts();
            break;

        default:
            result = KE_ERROR;
            break;
    }

    ctx.set_gpr_s32(2u, result); // $v0 = return value
    return result;
}

} // namespace ps2::ee
