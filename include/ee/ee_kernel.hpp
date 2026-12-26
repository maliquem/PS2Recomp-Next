// include/ee/ee_kernel.hpp
#pragma once

#include "ee/dmac_walker.hpp"
#include "ee/ee_context.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "ee/micro_fiber.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ps2::ee {

// ============================================================================
// Sony PS2 Emotion Engine Clock & Hardware Timing Constants
// ============================================================================
inline constexpr uint64_t kEeClockHz              = 294'912'000ULL;
inline constexpr uint64_t kBusClockHz             = 147'456'000ULL; // 1 bus cycle = 2 EE cycles
inline constexpr uint64_t kHsyncEeCycles          = 18'744ULL;      // ~15.734 kHz NTSC scanline
inline constexpr uint64_t kVblankPeriodEeCycles   = 4'920'115ULL;   // ~59.94 Hz NTSC frame (262.5 HSyncs)
inline constexpr uint64_t kVblankDurationEeCycles = 147'456ULL;     // ~500 us VBlank active window

inline constexpr uint32_t kThreadExitSentinelPc = 0xFFFFFFFCu;
inline constexpr uint32_t kKernelIrqStackTop    = 0x01FFF000u;

// ============================================================================
// Official PS2SDK Thread / Wait / EventFlag / INTC / Error Constants
// ============================================================================
inline constexpr int32_t THS_RUN         = 0x01;
inline constexpr int32_t THS_READY       = 0x02;
inline constexpr int32_t THS_WAIT        = 0x04;
inline constexpr int32_t THS_SUSPEND     = 0x08;
inline constexpr int32_t THS_WAITSUSPEND = 0x0C;
inline constexpr int32_t THS_DORMANT     = 0x10;

inline constexpr uint32_t TSW_NONE      = 0u;
inline constexpr uint32_t TSW_SLEEP     = 1u;
inline constexpr uint32_t TSW_SEMA      = 2u;
inline constexpr uint32_t TSW_EVENTFLAG = 3u;
inline constexpr uint32_t TSW_EVF       = 3u;

inline constexpr uint32_t EA_SINGLE     = 0x00u;
inline constexpr uint32_t EA_MULTI      = 0x02u;

inline constexpr uint32_t WEF_AND       = 0x00u;
inline constexpr uint32_t WEF_OR        = 0x01u;
inline constexpr uint32_t WEF_CLEAR     = 0x10u; // Clear matched pattern bits on wakeup
inline constexpr uint32_t WEF_CLEAR_ALL = 0x20u; // Clear all event flag bits on wakeup

inline constexpr int32_t KE_OK               = 0;
inline constexpr int32_t KE_ERROR            = -1;
inline constexpr int32_t KE_ILLEGAL_PRIORITY = -403;
inline constexpr int32_t KE_ILLEGAL_MODE     = -405;
inline constexpr int32_t KE_ILLEGAL_THID     = -406;
inline constexpr int32_t KE_UNKNOWN_THID     = -407;
inline constexpr int32_t KE_UNKNOWN_SEMID    = -408;
inline constexpr int32_t KE_UNKNOWN_EVFID    = -409;
inline constexpr int32_t KE_DORMANT          = -413;
inline constexpr int32_t KE_NOT_DORMANT      = -414;
inline constexpr int32_t KE_NOT_SUSPEND      = -415;
inline constexpr int32_t KE_NOT_WAIT         = -416;
inline constexpr int32_t KE_RELEASE_WAIT     = -418;
inline constexpr int32_t KE_SEMA_ZERO        = -419;
inline constexpr int32_t KE_SEMA_OVF         = -420;
inline constexpr int32_t KE_EVF_COND         = -421;
inline constexpr int32_t KE_EVF_MULTI        = -422;
inline constexpr int32_t KE_EVF_ILPAT        = -423;
inline constexpr int32_t KE_WAIT_DELETE      = -425;

// INTC Hardware Cause Numbers (0..14)
inline constexpr int32_t INTC_GS       = 0;
inline constexpr int32_t INTC_SBUS     = 1;
inline constexpr int32_t INTC_VBLANK_S = 2;
inline constexpr int32_t INTC_VBLANK_E = 3;
inline constexpr int32_t INTC_VIF0     = 4;
inline constexpr int32_t INTC_VIF1     = 5;
inline constexpr int32_t INTC_VU0      = 6;
inline constexpr int32_t INTC_VU1      = 7;
inline constexpr int32_t INTC_IPU      = 8;
inline constexpr int32_t INTC_TIM0     = 9;
inline constexpr int32_t INTC_TIM1     = 10;
inline constexpr int32_t INTC_TIM2     = 11;
inline constexpr int32_t INTC_TIM3     = 12;
inline constexpr int32_t INTC_SFIFO    = 13;
inline constexpr int32_t INTC_VU0WD    = 14;

// ============================================================================
// Exact PS2SDK Guest RDRAM ABI Descriptors
// ============================================================================
struct EeGuestThreadParam {
    int32_t  status           = 0;
    uint32_t func             = 0;
    uint32_t stack            = 0;
    int32_t  stack_size       = 0;
    uint32_t gp_reg           = 0;
    int32_t  initial_priority = 0;
    int32_t  current_priority = 0;
    uint32_t attr             = 0;
    uint32_t option           = 0;
};
static_assert(sizeof(EeGuestThreadParam) == 0x24u);

struct EeGuestThreadStatus {
    int32_t  status           = 0;
    uint32_t func             = 0;
    uint32_t stack            = 0;
    int32_t  stack_size       = 0;
    uint32_t gp_reg           = 0;
    int32_t  initial_priority = 0;
    int32_t  current_priority = 0;
    uint32_t attr             = 0;
    uint32_t option           = 0;
    uint32_t wait_type        = 0;
    uint32_t wait_id          = 0;
    uint32_t wakeup_count     = 0;
};
static_assert(sizeof(EeGuestThreadStatus) == 0x30u);

struct EeGuestSemaParam {
    int32_t  count        = 0;
    int32_t  max_count    = 0;
    int32_t  init_count   = 0;
    int32_t  wait_threads = 0;
    uint32_t attr         = 0;
    uint32_t option       = 0;
};
static_assert(sizeof(EeGuestSemaParam) == 0x18u);

struct EeGuestEventFlagParam {
    uint32_t attr      = 0;
    uint32_t option    = 0;
    uint32_t init_bits = 0;
};
static_assert(sizeof(EeGuestEventFlagParam) == 0x0Cu);

struct EeGuestEventFlagStatus {
    uint32_t attr         = 0;
    uint32_t option       = 0;
    uint32_t init_bits    = 0;
    uint32_t current_bits = 0;
    int32_t  wait_threads = 0;
    int32_t  reserved1    = 0;
    int32_t  reserved2    = 0;
};
static_assert(sizeof(EeGuestEventFlagStatus) == 0x1Cu);

struct EeSifDmaTransfer {
    uint32_t src  = 0;
    uint32_t dest = 0;
    uint32_t size = 0;
    uint32_t attr = 0;
};
static_assert(sizeof(EeSifDmaTransfer) == 0x10u);

class SaveStateManager;

// ============================================================================
// Complete Deterministic Sony PS2 EE OS Kernel over Stackful x86-64 Micro-Fibers
// ============================================================================
class EeKernel {
public:
    static constexpr std::size_t kMaxThreads      = 256u;
    static constexpr std::size_t kMaxPriorities   = 128u;
    static constexpr std::size_t kMaxSemas        = 256u;
    static constexpr std::size_t kMaxEventFlags   = 256u;
    static constexpr std::size_t kMaxAlarms       = 64u;
    static constexpr std::size_t kNumHwTimers     = 4u;
    static constexpr std::size_t kNumIntcCauses   = 16u;
    static constexpr std::size_t kNumDmacChannels = 16u;
    static constexpr std::size_t kNumEeDmacChannels = 10u;
    static constexpr uint32_t    kMaxGuestHeapEnd   = 0x01FE0000u; // ~31.875 MiB (fits Busin 1 25.5 MiB & Busin 0 26.125 MiB)
    static constexpr uint64_t    kDefaultTimesliceCycles = 4096ULL;

    using HostIrqCallback      = int32_t (*)(EeKernel& kernel, int32_t cause_or_ch, uint32_t arg, void* user);
    using HostAlarmCallback    = void (*)(EeKernel& kernel, int32_t alarm_id, uint16_t time, uint32_t common, void* user);
    using SifSetDChainCallback = void (*)(void* user);

    struct DmacStartCallbacks {
        void* user = nullptr;
        bool (*on_channel_start)(void* user, EeKernel& kernel, DmaChannelId ch, DmaChannelRegs& regs) = nullptr;
    };

    struct SifBridgeCallbacks {
        void*    user = nullptr;
        int32_t  (*on_sif_set_dma)(void* user, EeKernel& kernel, EEContext& ctx, uint32_t sdd_addr, uint32_t count, bool from_irq) = nullptr;
        int32_t  (*on_sif_set_reg)(void* user, uint32_t reg, uint32_t val) = nullptr;
        uint32_t (*on_sif_get_reg)(void* user, uint32_t reg) = nullptr;
    };

    struct HwTimer {
        uint16_t count           = 0;
        uint16_t comp            = 0;
        uint16_t hold            = 0;
        uint32_t mode            = 0;
        uint64_t last_sync_cycle = 0;
        uint64_t sub_cycle_rem   = 0;
    };

    struct IrqHandlerEntry {
        int32_t         id         = 0;
        int32_t         cause      = 0;
        uint32_t        handler_pc = 0;
        uint32_t        gp         = 0;
        uint32_t        arg        = 0;
        HostIrqCallback host_cb    = nullptr;
        void*           host_user  = nullptr;
        bool            active     = false;
        bool            enabled    = true;
    };

    struct AlarmEntry {
        int32_t           id          = 0;
        uint16_t          hsync_ticks = 0;
        uint64_t          fire_cycle  = 0;
        uint32_t          handler_pc  = 0;
        uint32_t          gp          = 0;
        uint32_t          common_arg  = 0;
        HostAlarmCallback host_cb     = nullptr;
        void*             host_user   = nullptr;
        bool              active      = false;
    };

    EeKernel(FastMemArena& arena, FlatFnTable& fn_table);
    ~EeKernel() noexcept;

    EeKernel(const EeKernel&)            = delete;
    EeKernel& operator=(const EeKernel&) = delete;
    EeKernel(EeKernel&&)                 = delete;
    EeKernel& operator=(EeKernel&&)      = delete;

    // Resets kernel objects, timers, INTC/DMAC, and binds MMIO hooks on arena
    void reset() noexcept;

    // Attach / detach kernel MMIO handlers (Timers 0..3, DMAC, INTC, GS CSR/IMR) on FastMemArena
    void attach_mmio_handlers() noexcept;
    void detach_mmio_handlers() noexcept;

    // ========================================================================
    // Execution & Deterministic Cycle Accounting
    // ========================================================================
    void set_default_timeslice(uint64_t cycles) noexcept {
        default_timeslice_cycles_ = (cycles > 0u) ? cycles : 1ULL;
    }
    [[nodiscard]] uint64_t default_timeslice() const noexcept { return default_timeslice_cycles_; }

    // Runs guest threads + hardware timers/alarms/VBlanks for up to max_cycles
    uint64_t run_cycles(uint64_t max_cycles);
    // Runs until at least `vblank_delta` VBlank Start events occur (capped by max_cycles)
    uint64_t run_until_vblank(uint32_t vblank_delta = 1u, uint64_t max_cycles = kVblankPeriodEeCycles * 4u);
    // Runs until all threads are dormant/halted or max_cycles elapsed
    uint64_t run_until_idle(uint64_t max_cycles = kVblankPeriodEeCycles * 16u);

    // Called from recompiled superblocks at back-edges / call boundaries.
    // Returns true if a fiber yield / preemption occurred.
    bool consume_cycles(uint32_t superblock_cycles, uint32_t resume_pc);
    void reset_current_spin_streak() noexcept;

    [[nodiscard]] uint64_t global_cycles() const noexcept { return global_cycles_; }
    [[nodiscard]] uint64_t vblank_count() const noexcept  { return vblank_count_; }
    [[nodiscard]] bool     in_vblank() const noexcept     { return in_vblank_; }
    [[nodiscard]] bool     is_halted() const noexcept     { return halted_; }
    [[nodiscard]] int32_t  exit_status() const noexcept   { return exit_status_; }
    [[nodiscard]] int32_t  current_tid() const noexcept   { return current_tid_; }
    [[nodiscard]] bool     in_irq() const noexcept        { return in_irq_; }
    [[nodiscard]] uint64_t context_switch_count() const noexcept { return context_switch_count_; }

    [[nodiscard]] FastMemArena&       arena() noexcept          { return arena_; }
    [[nodiscard]] const FastMemArena& arena() const noexcept    { return arena_; }
    [[nodiscard]] FlatFnTable&        fn_table() noexcept       { return fn_table_; }
    [[nodiscard]] const FlatFnTable&  fn_table() const noexcept { return fn_table_; }

    // Custom runtime opaque passed to FlatFnTable::dispatch (defaults to `this` when null)
    void set_dispatch_opaque(void* opaque) noexcept { dispatch_opaque_ = opaque; }
    [[nodiscard]] void* dispatch_opaque() noexcept { return (dispatch_opaque_ != nullptr) ? dispatch_opaque_ : this; }

    // External DMAC channel start & SIF EE<->IOP bridge hooks
    void set_dmac_start_callbacks(DmacStartCallbacks cb) noexcept { dmac_start_cb_ = cb; }
    void set_sif_bridge_callbacks(SifBridgeCallbacks cb) noexcept { sif_bridge_cb_ = cb; }
    void set_sif_set_dchain_callback(SifSetDChainCallback fn, void* user) noexcept {
        sif_set_dchain_cb_   = fn;
        sif_set_dchain_user_ = user;
    }

    [[nodiscard]] DmaChannelRegs& dmac_channel(DmaChannelId ch) noexcept {
        return dmac_channels_[static_cast<std::size_t>(ch)];
    }
    [[nodiscard]] const DmaChannelRegs& dmac_channel(DmaChannelId ch) const noexcept {
        return dmac_channels_[static_cast<std::size_t>(ch)];
    }
    [[nodiscard]] uint32_t dmac_ctrl() const noexcept   { return d_ctrl_; }
    [[nodiscard]] uint32_t dmac_pcr() const noexcept    { return d_pcr_; }
    [[nodiscard]] uint32_t dmac_sqwc() const noexcept   { return d_sqwc_; }
    [[nodiscard]] uint32_t dmac_rbsr() const noexcept   { return d_rbsr_; }
    [[nodiscard]] uint32_t dmac_rbor() const noexcept   { return d_rbor_; }
    [[nodiscard]] uint32_t dmac_stadr() const noexcept  { return d_stadr_; }
    [[nodiscard]] uint32_t dmac_enable() const noexcept { return d_enable_; }

    [[nodiscard]] EEContext*       thread_context(int32_t tid) noexcept;
    [[nodiscard]] const EEContext* thread_context(int32_t tid) const noexcept;
    [[nodiscard]] EEContext*       current_context() noexcept { return thread_context(current_tid_); }

    // ========================================================================
    // Sony EE Thread Management API
    // ========================================================================
    uint32_t setup_thread(uint32_t gp, uint32_t stack, int32_t stack_size, uint32_t args, uint32_t root_func);
    uint32_t setup_heap(uint32_t heap_start, int32_t heap_size) noexcept;
    [[nodiscard]] uint32_t end_of_heap() const noexcept { return heap_end_; }
    [[nodiscard]] uint32_t alloc_heap_bytes(uint32_t bytes, uint32_t align = 64u) noexcept;

    int32_t create_thread(const EeGuestThreadParam& param);
    int32_t delete_thread(int32_t tid);
    int32_t start_thread(int32_t tid, uint32_t arg);
    void    exit_thread();
    void    exit_delete_thread();
    int32_t terminate_thread(int32_t tid, bool from_irq = false);
    int32_t disable_dispatch_thread() noexcept;
    int32_t enable_dispatch_thread();
    int32_t change_thread_priority(int32_t tid, int32_t new_priority, bool from_irq = false);
    int32_t rotate_thread_ready_queue(int32_t priority, bool from_irq = false);
    int32_t release_wait_thread(int32_t tid, bool from_irq = false);
    int32_t get_thread_id() const noexcept { return current_tid_; }
    int32_t refer_thread_status(int32_t tid, EeGuestThreadStatus& out) const noexcept;
    int32_t sleep_thread();
    int32_t wakeup_thread(int32_t tid, bool from_irq = false);
    int32_t cancel_wakeup_thread(int32_t tid) noexcept;
    int32_t suspend_thread(int32_t tid, bool from_irq = false);
    int32_t resume_thread(int32_t tid, bool from_irq = false);

    // ========================================================================
    // Sony EE Semaphore API
    // ========================================================================
    int32_t create_sema(const EeGuestSemaParam& param);
    int32_t delete_sema(int32_t semid, bool from_irq = false);
    int32_t signal_sema(int32_t semid, bool from_irq = false);
    int32_t wait_sema(int32_t semid);
    int32_t poll_sema(int32_t semid) noexcept;
    int32_t refer_sema_status(int32_t semid, EeGuestSemaParam& out) const noexcept;

    // ========================================================================
    // Sony EE EventFlag API (EA_SINGLE / EA_MULTI, WEF_AND/OR/CLEAR/CLEAR_ALL)
    // ========================================================================
    int32_t create_event_flag(const EeGuestEventFlagParam& param);
    int32_t delete_event_flag(int32_t evfid, bool from_irq = false);
    int32_t set_event_flag(int32_t evfid, uint32_t bits, bool from_irq = false);
    int32_t clear_event_flag(int32_t evfid, uint32_t bit_pattern) noexcept;
    int32_t wait_event_flag(int32_t evfid, uint32_t pattern, uint32_t mode, uint32_t* res_bits_out,
                            uint32_t guest_res_bits_addr = 0u);
    int32_t poll_event_flag(int32_t evfid, uint32_t pattern, uint32_t mode, uint32_t* res_bits_out) noexcept;
    int32_t refer_event_flag_status(int32_t evfid, EeGuestEventFlagStatus& out) const noexcept;

    // ========================================================================
    // HSync Alarms, INTC, DMAC, Hardware Timers 0..3 & Master Interrupt Control
    // ========================================================================
    int32_t set_alarm(uint16_t hsync_ticks, uint32_t handler_pc, uint32_t common_arg, uint32_t gp = 0u);
    int32_t set_host_alarm(uint16_t hsync_ticks, HostAlarmCallback cb, uint32_t common_arg, void* user = nullptr);
    int32_t release_alarm(int32_t alarm_id) noexcept;

    int32_t add_intc_handler(int32_t cause, uint32_t handler_pc, int32_t next, uint32_t arg, uint32_t gp = 0u);
    int32_t add_intc_host_handler(int32_t cause, HostIrqCallback cb, int32_t next, uint32_t arg, void* user = nullptr);
    int32_t remove_intc_handler(int32_t cause, int32_t handler_id) noexcept;
    int32_t enable_intc_handler(int32_t handler_id) noexcept;
    int32_t disable_intc_handler(int32_t handler_id) noexcept;
    int32_t enable_intc(int32_t cause);
    int32_t disable_intc(int32_t cause) noexcept;
    void    raise_intc(int32_t cause);

    int32_t add_dmac_handler(int32_t channel, uint32_t handler_pc, int32_t next, uint32_t arg, uint32_t gp = 0u);
    int32_t add_dmac_host_handler(int32_t channel, HostIrqCallback cb, int32_t next, uint32_t arg, void* user = nullptr);
    int32_t remove_dmac_handler(int32_t channel, int32_t handler_id) noexcept;
    int32_t enable_dmac_handler(int32_t handler_id) noexcept;
    int32_t disable_dmac_handler(int32_t handler_id) noexcept;
    int32_t enable_dmac(int32_t channel);
    int32_t disable_dmac(int32_t channel) noexcept;
    void    raise_dmac_irq(int32_t channel);
    [[nodiscard]] bool has_dmac_handler(int32_t channel) const noexcept {
        if (channel < 0 || channel >= static_cast<int32_t>(kNumDmacChannels)) return false;
        for (const auto& h : dmac_handlers_[static_cast<std::size_t>(channel)]) {
            if (h.active && h.enabled) return true;
        }
        return false;
    }

    int32_t enable_interrupts();
    int32_t disable_interrupts() noexcept;
    [[nodiscard]] bool interrupts_enabled() const noexcept { return ee_ie_enabled_; }

    // Hardware Timer register accessors (synced to global_cycles_)
    uint32_t read_timer_reg(uint32_t timer_idx, uint32_t reg_ofs) noexcept;
    void     write_timer_reg(uint32_t timer_idx, uint32_t reg_ofs, uint32_t val);

    [[nodiscard]] uint32_t intc_stat() const noexcept { return i_stat_; }
    [[nodiscard]] uint32_t intc_mask() const noexcept { return i_mask_; }
    [[nodiscard]] uint32_t dmac_stat() const noexcept { return d_stat_; }

    // ========================================================================
    // Full Sony Numeric Syscall Dispatcher (0x01..0x85, 0xFC/0xFD & negative i*)
    // ========================================================================
    int32_t dispatch_syscall(EEContext& ctx);
    int32_t dispatch_syscall(int32_t syscall_num, EEContext& ctx);

private:
    friend class SaveStateManager;

    enum class YieldReason : uint8_t {
        None = 0,
        TimeSlice,
        Preempted,
        Rotate,
        Blocked,
        Exited,
        Halted
    };

    struct ThreadTrampolineArg {
        EeKernel* kernel = nullptr;
        int32_t   tid    = 0;
    };

    struct EeThread {
        int32_t             id               = 0;
        bool                used             = false;
        int32_t             status           = THS_DORMANT;
        uint32_t            entry_pc         = 0;
        uint32_t            stack            = 0;
        int32_t             stack_size       = 0;
        uint32_t            gp_reg           = 0;
        int32_t             initial_priority = 64;
        int32_t             current_priority = 64;
        uint32_t            attr             = 0;
        uint32_t            option           = 0;
        uint32_t            wait_type        = TSW_NONE;
        uint32_t            wait_id          = 0;
        int32_t             wait_result      = KE_OK;
        uint32_t            wait_evf_pattern = 0;
        uint32_t            wait_evf_mode    = 0;
        uint32_t            wait_evf_res_addr = 0;
        uint32_t*           wait_evf_res_host = nullptr;
        uint32_t            wakeup_count     = 0;
        uint32_t            suspend_count    = 0;
        bool                pending_syscall_result_apply = false;
        bool                has_saved_budget = false;
        uint32_t            last_consume_pc  = 0u;
        uint32_t            prev_consume_pc  = 0u;
        uint32_t            spin_streak      = 0u;
        uint32_t            spin_checked_pc0 = 0u;
        uint32_t            spin_checked_pc1 = 0u;
        bool                spin_has_store   = false;
        int32_t             next_in_queue    = 0;
        int32_t             prev_in_queue    = 0;
        ThreadTrampolineArg trampoline_arg{};
        EEContext           ctx{};
        MicroFiber          fiber{};
    };

    struct EeSema {
        int32_t  id           = 0;
        bool     used         = false;
        int32_t  count        = 0;
        int32_t  max_count    = 0;
        int32_t  init_count   = 0;
        uint32_t attr         = 0;
        uint32_t option       = 0;
        int32_t  wait_head    = 0;
        int32_t  wait_tail    = 0;
        int32_t  wait_threads = 0;
    };

    struct EeEventFlag {
        int32_t  id           = 0;
        bool     used         = false;
        uint32_t attr         = 0;
        uint32_t option       = 0;
        uint32_t init_bits    = 0;
        uint32_t current_bits = 0;
        int32_t  wait_head    = 0;
        int32_t  wait_tail    = 0;
        int32_t  wait_threads = 0;
    };

    // O(1) Ready queue operations
    void enqueue_ready_back(int32_t tid) noexcept;
    void enqueue_ready_front(int32_t tid) noexcept;
    void remove_from_ready(int32_t tid) noexcept;
    [[nodiscard]] int32_t highest_ready_priority() const noexcept;
    [[nodiscard]] int32_t pop_highest_ready() noexcept;

    // Intrusive FIFO wait queue helpers (shared by Sema and EventFlag)
    void wait_queue_push_back(int32_t& head, int32_t& tail, int32_t& count, int32_t tid) noexcept;
    [[nodiscard]] int32_t wait_queue_pop_front(int32_t& head, int32_t& tail, int32_t& count) noexcept;
    void wait_queue_remove(int32_t& head, int32_t& tail, int32_t& count, int32_t tid) noexcept;

    // EventFlag condition evaluator
    [[nodiscard]] static bool evf_condition_met(uint32_t current_bits, uint32_t pattern, uint32_t mode) noexcept;
    static void evf_apply_clear(uint32_t& current_bits, uint32_t pattern, uint32_t mode) noexcept;

    // Thread lookup / allocation
    [[nodiscard]] EeThread*       get_thread(int32_t tid) noexcept;
    [[nodiscard]] const EeThread* get_thread(int32_t tid) const noexcept;
    [[nodiscard]] int32_t         resolve_tid(int32_t tid) const noexcept { return (tid == 0) ? current_tid_ : tid; }
    EeThread* ensure_thread_slot(int32_t tid);

    // Fiber scheduling & direct fiber-to-fiber switching
    static void fiber_entry_trampoline(void* arg);
    void run_thread_loop(int32_t tid);
    void switch_to_next_or_host(YieldReason reason);
    void maybe_preempt(bool from_irq);
    [[nodiscard]] uint64_t compute_slice_for_current() const noexcept;

    // Hardware timing, timers, alarms & VBlank
    void sync_timer(uint32_t idx, uint64_t now_cycle, bool allow_irq);
    void advance_hw_events_to(uint64_t target_cycle);
    void recompute_next_hw_event() noexcept;
    void dispatch_intc_chain(int32_t cause);
    void dispatch_dmac_chain(int32_t channel);
    void check_pending_interrupts();

    // MMIO static bridge callbacks
    static uint64_t mmio_timers_read(uint32_t phys, uint8_t width, void* user) noexcept;
    static void     mmio_timers_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept;
    static uint64_t mmio_ipu_gif_vif_read(uint32_t phys, uint8_t width, void* user) noexcept;
    static void     mmio_ipu_gif_vif_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept;
    static uint64_t mmio_intc_read(uint32_t phys, uint8_t width, void* user) noexcept;
    static void     mmio_intc_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept;
    static uint64_t mmio_dmac_read(uint32_t phys, uint8_t width, void* user) noexcept;
    static void     mmio_dmac_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept;
    static uint64_t mmio_sbus_misc_read(uint32_t phys, uint8_t width, void* user) noexcept;
    static void     mmio_sbus_misc_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept;
    static uint64_t mmio_gs_priv_read(uint32_t phys, uint8_t width, void* user) noexcept;
    static void     mmio_gs_priv_write(uint32_t phys, uint64_t val, uint8_t width, void* user) noexcept;

    FastMemArena& arena_;
    FlatFnTable&  fn_table_;
    bool          mmio_attached_   = false;
    void*         dispatch_opaque_ = nullptr;
    DmacStartCallbacks   dmac_start_cb_{};
    SifBridgeCallbacks   sif_bridge_cb_{};
    SifSetDChainCallback sif_set_dchain_cb_   = nullptr;
    void*                sif_set_dchain_user_ = nullptr;

    // Scheduler & Fiber Driver
    MicroFiberContext host_ctx_{};
    std::array<std::unique_ptr<EeThread>, kMaxThreads> threads_{};
    std::unique_ptr<EEContext> irq_ctx_{};

    uint64_t ready_mask_lo_ = 0; // priorities 0..63
    uint64_t ready_mask_hi_ = 0; // priorities 64..127
    std::array<int32_t, kMaxPriorities> ready_head_{};
    std::array<int32_t, kMaxPriorities> ready_tail_{};

    int32_t  current_tid_              = 0;
    bool     dispatch_enabled_         = true;
    bool     ee_ie_enabled_            = true;
    bool     in_irq_                   = false;
    bool     in_hw_event_pass_         = false;
    bool     irq_reschedule_pending_   = false;
    bool     halted_                   = false;
    int32_t  exit_status_              = 0;
    uint64_t default_timeslice_cycles_ = kDefaultTimesliceCycles;
    uint64_t run_stop_cycle_           = 0;
    uint64_t context_switch_count_     = 0;

    // Global cycle clock & VBlank scheduler
    uint64_t global_cycles_           = 0;
    uint64_t next_hw_event_cycle_     = kVblankPeriodEeCycles;
    uint64_t next_vblank_start_cycle_ = kVblankPeriodEeCycles;
    uint64_t next_vblank_end_cycle_   = kVblankPeriodEeCycles + kVblankDurationEeCycles;
    bool     in_vblank_               = false;
    uint64_t vblank_count_            = 0;

    // Semaphores & EventFlags
    std::array<EeSema, kMaxSemas>           semas_{};
    std::array<EeEventFlag, kMaxEventFlags> evfs_{};

    // Hardware Timers 0..3
    std::array<HwTimer, kNumHwTimers> timers_{};

    // INTC & DMAC hardware state + handler chains
    uint32_t i_stat_   = 0;
    uint32_t i_mask_   = 0;
    uint32_t d_stat_   = 0;
    uint32_t d_ctrl_   = 0;
    uint32_t d_pcr_    = 0;
    uint32_t d_sqwc_   = 0;
    uint32_t d_rbsr_   = 0;
    uint32_t d_rbor_   = 0;
    uint32_t d_stadr_  = 0;
    uint32_t d_enable_ = 0x1201u;
    std::array<DmaChannelRegs, kNumEeDmacChannels> dmac_channels_{};
    uint32_t gif_mode_  = 0u;
    uint32_t vif0_mark_ = 0u;
    uint32_t vif1_mark_ = 0u;
    uint32_t ipu_cmd_   = 0u;
    uint32_t ipu_ctrl_  = 0u;
    uint32_t sbus_f240_ = 0u;
    uint32_t sbus_f260_ = 0u;
    int32_t  next_irq_handler_id_ = 1;
    std::array<std::vector<IrqHandlerEntry>, kNumIntcCauses>   intc_handlers_{};
    std::array<std::vector<IrqHandlerEntry>, kNumDmacChannels> dmac_handlers_{};

    // HSync Alarms
    std::array<AlarmEntry, kMaxAlarms> alarms_{};
    int32_t next_alarm_id_ = 1;

    // Heap, VSync Flag, OSD Config, Syscall Overrides & SIF registers
    uint32_t heap_base_          = 0x00100000u;
    uint32_t heap_cursor_        = 0x00100000u;
    uint32_t heap_end_           = kMaxGuestHeapEnd;
    uint32_t vsync_counter_addr_ = 0;
    uint32_t vsync_flag_addr_    = 0;
    int32_t  next_sif_dma_id_    = 1;
    std::array<uint32_t, 32>  sif_regs_{};
    uint32_t                  osd_config_param_ = 0u;
    std::array<uint32_t, 512> syscall_overrides_{};
};

} // namespace ps2::ee
