// include/iop_hle/iop_core.hpp
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ps2::iop {

class IopCore;

// ============================================================================
// Architectural R3000A CPU State (32-bit MIPS I IOP Processor)
// ============================================================================
struct alignas(64) R3000aState {
    uint32_t gpr[32]{};           // offset 0   (gpr[0] hardwired 0)
    uint32_t hi              = 0; // offset 128
    uint32_t lo              = 0; // offset 132
    uint32_t pc              = 0; // offset 136
    uint32_t next_pc         = 4; // offset 140
    uint32_t cop0_sr         = 0; // offset 144
    uint32_t cop0_cause      = 0; // offset 148
    uint32_t cop0_epc        = 0; // offset 152
    uint32_t in_branch_delay = 0; // offset 156 (0 or 1)
    uint32_t load_delay_reg  = 0; // offset 160 (0 = none, 1..31 = pending GPR)
    uint32_t load_delay_val  = 0; // offset 164
    uint32_t halted          = 0; // offset 168 (0 = running, 1 = halted/idle)
    uint32_t reserved_pad    = 0; // offset 172
    int64_t  cycle_budget    = 0; // offset 176
    uint64_t total_cycles    = 0; // offset 184

    void reset(uint32_t entry_pc = 0u) noexcept {
        for (uint32_t& r : gpr) r = 0u;
        hi              = 0u;
        lo              = 0u;
        pc              = entry_pc;
        next_pc         = entry_pc + 4u;
        cop0_sr         = 0u;
        cop0_cause      = 0u;
        cop0_epc        = 0u;
        in_branch_delay = 0u;
        load_delay_reg  = 0u;
        load_delay_val  = 0u;
        halted          = 0u;
        reserved_pad    = 0u;
        cycle_budget    = 0;
        total_cycles    = 0u;
    }
};
static_assert(std::is_standard_layout_v<R3000aState>, "R3000aState must be standard-layout for JIT offsets");

// ============================================================================
// Sony IOP HLE Library Ordinals (PS2SDK Canonical)
// ============================================================================
namespace ord {
namespace sysmem {
inline constexpr uint16_t kAllocSysMemory       = 4u;
inline constexpr uint16_t kFreeSysMemory        = 5u;
inline constexpr uint16_t kQueryMemSize         = 6u;
inline constexpr uint16_t kQueryMaxFreeMemSize  = 7u;
inline constexpr uint16_t kQueryTotalFreeMemSize = 8u;
inline constexpr uint16_t kKprintf              = 14u;
} // namespace sysmem

namespace heaplib {
inline constexpr uint16_t kCreateHeap           = 4u;
inline constexpr uint16_t kDeleteHeap           = 5u;
inline constexpr uint16_t kAllocHeapMemory      = 6u;
inline constexpr uint16_t kFreeHeapMemory       = 7u;
inline constexpr uint16_t kHeapTotalFreeSize    = 8u;
} // namespace heaplib

namespace loadcore {
inline constexpr uint16_t kFlushIcache          = 4u;
inline constexpr uint16_t kFlushDcache          = 5u;
inline constexpr uint16_t kRegisterLibraryEntries = 6u;
inline constexpr uint16_t kReleaseLibraryEntries  = 7u;
inline constexpr uint16_t kQueryLibraryEntryTable = 11u;
} // namespace loadcore

namespace intrman {
inline constexpr uint16_t kRegisterIntrHandler  = 4u;
inline constexpr uint16_t kReleaseIntrHandler   = 5u;
inline constexpr uint16_t kEnableIntr           = 6u;
inline constexpr uint16_t kDisableIntr          = 7u;
inline constexpr uint16_t kCpuDisableIntr       = 8u;
inline constexpr uint16_t kCpuEnableIntr        = 9u;
inline constexpr uint16_t kCpuSuspendIntr       = 17u;
inline constexpr uint16_t kCpuResumeIntr        = 18u;
inline constexpr uint16_t kQueryIntrContext     = 23u;
} // namespace intrman

namespace thbase {
inline constexpr uint16_t kCreateThread         = 4u;
inline constexpr uint16_t kDeleteThread         = 5u;
inline constexpr uint16_t kStartThread          = 6u;
inline constexpr uint16_t kStartThreadArgs      = 7u;
inline constexpr uint16_t kExitThread           = 8u;
inline constexpr uint16_t kExitDeleteThread     = 9u;
inline constexpr uint16_t kTerminateThread      = 10u;
inline constexpr uint16_t kChangeThreadPriority = 14u;
inline constexpr uint16_t kRotateThreadReadyQueue = 16u;
inline constexpr uint16_t kGetThreadId          = 20u;
inline constexpr uint16_t kReferThreadStatus    = 22u;
inline constexpr uint16_t kSleepThread          = 24u;
inline constexpr uint16_t kWakeupThread         = 25u;
inline constexpr uint16_t kIWakeupThread        = 26u;
inline constexpr uint16_t kCancelWakeupThread   = 27u;
inline constexpr uint16_t kDelayThread          = 33u;
inline constexpr uint16_t kGetSystemTime        = 34u;
inline constexpr uint16_t kUSec2SysClock        = 39u;
inline constexpr uint16_t kSysClock2USec        = 40u;
} // namespace thbase

namespace thsemap {
inline constexpr uint16_t kCreateSema           = 4u;
inline constexpr uint16_t kDeleteSema           = 5u;
inline constexpr uint16_t kSignalSema           = 6u;
inline constexpr uint16_t kISignalSema          = 7u;
inline constexpr uint16_t kWaitSema             = 8u;
inline constexpr uint16_t kPollSema             = 9u;
inline constexpr uint16_t kReferSemaStatus      = 11u;
} // namespace thsemap

namespace thevent {
inline constexpr uint16_t kCreateEventFlag      = 4u;
inline constexpr uint16_t kDeleteEventFlag      = 5u;
inline constexpr uint16_t kSetEventFlag         = 6u;
inline constexpr uint16_t kISetEventFlag        = 7u;
inline constexpr uint16_t kClearEventFlag       = 8u;
inline constexpr uint16_t kIClearEventFlag      = 9u;
inline constexpr uint16_t kWaitEventFlag        = 10u;
inline constexpr uint16_t kPollEventFlag        = 11u;
inline constexpr uint16_t kReferEventFlagStatus = 13u;
} // namespace thevent

namespace thmsgbx {
inline constexpr uint16_t kCreateMbx            = 4u;
inline constexpr uint16_t kDeleteMbx            = 5u;
inline constexpr uint16_t kSendMbx              = 6u;
inline constexpr uint16_t kISendMbx             = 7u;
inline constexpr uint16_t kReceiveMbx           = 8u;
inline constexpr uint16_t kPollMbx              = 9u;
inline constexpr uint16_t kReferMbxStatus       = 11u;
} // namespace thmsgbx

namespace thfpool {
inline constexpr uint16_t kCreateFpl            = 4u;
inline constexpr uint16_t kDeleteFpl            = 5u;
inline constexpr uint16_t kAllocateFpl          = 6u;
inline constexpr uint16_t kPAllocateFpl         = 7u;
inline constexpr uint16_t kFreeFpl              = 9u;
} // namespace thfpool

namespace thvpool {
inline constexpr uint16_t kCreateVpl            = 4u;
inline constexpr uint16_t kDeleteVpl            = 5u;
inline constexpr uint16_t kAllocateVpl          = 6u;
inline constexpr uint16_t kPAllocateVpl         = 7u;
inline constexpr uint16_t kFreeVpl              = 9u;
} // namespace thvpool

namespace timrman {
inline constexpr uint16_t kAllocHardTimer       = 4u;
inline constexpr uint16_t kFreeHardTimer        = 6u;
inline constexpr uint16_t kSetTimerMode         = 7u;
inline constexpr uint16_t kGetTimerStatus       = 8u;
inline constexpr uint16_t kSetTimerCounter      = 9u;
inline constexpr uint16_t kGetTimerCounter      = 10u;
inline constexpr uint16_t kSetTimerCompare      = 11u;
inline constexpr uint16_t kGetTimerCompare      = 12u;
inline constexpr uint16_t kSetTimerCallback     = 20u;
inline constexpr uint16_t kSetupHardTimer       = 22u;
inline constexpr uint16_t kStartHardTimer       = 23u;
inline constexpr uint16_t kStopHardTimer        = 24u;
} // namespace timrman

namespace vblank {
inline constexpr uint16_t kWaitVblankStart      = 4u;
inline constexpr uint16_t kWaitVblankEnd        = 5u;
inline constexpr uint16_t kRegisterVblankHandler = 8u;
inline constexpr uint16_t kReleaseVblankHandler  = 9u;
} // namespace vblank

namespace sysclib {
inline constexpr uint16_t kToupper              = 6u;
inline constexpr uint16_t kTolower              = 7u;
inline constexpr uint16_t kLookCtypeTable       = 8u;
inline constexpr uint16_t kMemcmp               = 11u;
inline constexpr uint16_t kMemcpy               = 12u;
inline constexpr uint16_t kMemmove              = 13u;
inline constexpr uint16_t kMemset               = 14u;
inline constexpr uint16_t kBcmp                 = 15u;
inline constexpr uint16_t kBcopy                = 16u;
inline constexpr uint16_t kBzero                = 17u;
inline constexpr uint16_t kSprintf              = 19u;
inline constexpr uint16_t kStrcat               = 20u;
inline constexpr uint16_t kStrchr               = 21u;
inline constexpr uint16_t kStrcmp               = 22u;
inline constexpr uint16_t kStrcpy               = 23u;
inline constexpr uint16_t kStrlen               = 27u;
inline constexpr uint16_t kStrncmp              = 29u;
inline constexpr uint16_t kStrncpy              = 30u;
inline constexpr uint16_t kStrrchr              = 32u;
inline constexpr uint16_t kStrstr               = 34u;
inline constexpr uint16_t kStrtol               = 36u;
inline constexpr uint16_t kAtoi                 = 37u;
inline constexpr uint16_t kStrtoul              = 38u;
} // namespace sysclib

namespace stdio {
inline constexpr uint16_t kPrintf               = 4u;
} // namespace stdio

namespace ioman {
inline constexpr uint16_t kOpen                 = 4u;
inline constexpr uint16_t kClose                = 5u;
inline constexpr uint16_t kRead                 = 6u;
inline constexpr uint16_t kWrite                = 7u;
inline constexpr uint16_t kLseek                = 8u;
} // namespace ioman

namespace sifman {
inline constexpr uint16_t kSceSifInit           = 5u;
inline constexpr uint16_t kSceSifSetDma         = 7u;
inline constexpr uint16_t kSceSifDmaStat        = 8u;
inline constexpr uint16_t kSceSifCheckInit      = 29u;
} // namespace sifman

namespace sifcmd {
inline constexpr uint16_t kSceSifInitCmd        = 8u;
inline constexpr uint16_t kSceSifAddCmdHandler  = 10u;
inline constexpr uint16_t kSceSifRemoveCmdHandler = 11u;
inline constexpr uint16_t kSceSifSendCmd        = 12u;
inline constexpr uint16_t kSceSifInitRpc        = 14u;
inline constexpr uint16_t kSceSifBindRpc        = 15u;
inline constexpr uint16_t kSceSifCallRpc        = 16u;
inline constexpr uint16_t kSceSifRegisterRpc    = 17u;
inline constexpr uint16_t kSceSifCheckStatRpc   = 18u;
inline constexpr uint16_t kSceSifSetRpcQueue    = 19u;
inline constexpr uint16_t kSceSifGetNextRequest = 20u;
inline constexpr uint16_t kSceSifExecRequest    = 21u;
inline constexpr uint16_t kSceSifRpcLoop        = 22u;
} // namespace sifcmd
} // namespace ord

// ============================================================================
// Callbacks & Descriptor Types
// ============================================================================
using HleImportFn = void (*)(IopCore& core, R3000aState& state, uint16_t ordinal);

struct Spu2MmioCallbacks {
    void* user = nullptr;
    uint16_t (*read16)(void* user, uint32_t addr) noexcept = nullptr;
    void     (*write16)(void* user, uint32_t addr, uint16_t val) noexcept = nullptr;
};

struct DmacTransferCallbacks {
    void* user = nullptr;
    void (*on_channel_start)(void* user, IopCore& core, uint32_t channel) noexcept = nullptr;
};

struct CdvdHostCallbacks {
    void* user = nullptr;
    bool (*search_file)(void* user, const char* path, uint32_t& out_lba, uint32_t& out_size) = nullptr;
    bool (*read_sectors)(void* user, uint32_t lba, uint32_t count, uint8_t* dst) = nullptr;
};

struct IopDmacChannel {
    uint32_t madr = 0u;
    uint32_t bcr  = 0u;
    uint32_t chcr = 0u;
    uint32_t tadr = 0u;
};

struct IopHardTimer {
    uint32_t count     = 0u;
    uint32_t mode      = 0u;
    uint32_t target    = 0u;
    uint32_t prescale  = 1u;
    uint32_t sub_acc   = 0u;
    uint32_t cb_addr   = 0u;
    uint32_t cb_arg    = 0u;
    bool     allocated = false;
    bool     running   = false;
    bool     is_32bit  = false;
};

struct ImportThunkEntry {
    std::string lib_name{};
    uint16_t    import_version    = 0u;
    uint16_t    ordinal           = 0u;
    uint32_t    stub_phys_addr    = 0u;
    HleImportFn hle_fn            = nullptr;
    uint32_t    guest_export_addr = 0u;
};

struct ExportTableEntry {
    std::string           lib_name{};
    uint16_t              version    = 0u;
    uint32_t              table_phys = 0u;
    std::vector<uint32_t> fptrs{};
};

struct RegisteredSifRpc {
    uint32_t sd_addr    = 0u;
    uint32_t sid        = 0u;
    uint32_t func_addr  = 0u;
    uint32_t buf_addr   = 0u;
    uint32_t cfunc_addr = 0u;
    uint32_t cbuf_addr  = 0u;
    uint32_t qd_addr    = 0u;
    int32_t  thread_id  = 0;
};

struct RegisteredSifCmdHandler {
    uint32_t cid          = 0u;
    uint32_t handler_addr = 0u;
    uint32_t harg         = 0u;
};

enum class IopThreadState : uint8_t {
    Free = 0,
    Dormant,
    Ready,
    Running,
    WaitSleep,
    WaitDelay,
    WaitSema,
    WaitEvent,
    WaitMbx,
    WaitVblank,
    RpcLoop
};

struct IopThread {
    int32_t        id               = 0;
    IopThreadState status           = IopThreadState::Free;
    uint32_t       attr             = 0u;
    uint32_t       option           = 0u;
    uint32_t       entry_pc         = 0u;
    uint32_t       stack_addr       = 0u;
    uint32_t       stack_size       = 0u;
    int32_t        init_priority    = 64;
    int32_t        current_priority = 64;
    int32_t        wakeup_count     = 0;
    int32_t        wait_obj_id      = 0;
    uint32_t       wait_evf_pattern = 0u;
    uint32_t       wait_evf_mode    = 0u;
    uint32_t       wait_res_ptr     = 0u;
    uint64_t       delay_wake_cycle = 0u;
    R3000aState    ctx{};
};

// ============================================================================
// IopCore: 2 MiB RAM, 1 KiB Scratchpad, INTC/DMAC/Timers, Cooperative Kernel
//          & O(1) Pre-Linked Sony 0x41C00000 / 0x41E00000 Import/Export Linker
// ============================================================================
class IopCore {
public:
    static constexpr std::size_t kRamSize            = 2u * 1024u * 1024u; // 2 MiB
    static constexpr uint32_t    kRamMask            = 0x001FFFFFu;
    static constexpr std::size_t kScratchpadSize     = 1024u;              // 1 KiB
    static constexpr uint32_t    kScratchpadBase     = 0x1F800000u;
    static constexpr std::size_t kPageSize           = 4096u;
    static constexpr std::size_t kPageCount          = kRamSize / kPageSize; // 512
    static constexpr std::size_t kStubMapEntries     = kRamSize / 4u;        // 524,288
    static constexpr uint64_t    kClockHz            = 36864000ULL;          // 36.864 MHz
    static constexpr uint32_t    kSysmemBase         = 0x00030000u;
    static constexpr uint32_t    kSysmemEnd          = 0x001F0000u;
    static constexpr uint32_t    kExportMagic        = 0x41C00000u;
    static constexpr uint32_t    kImportMagic        = 0x41E00000u;
    static constexpr uint32_t    kThreadExitSentinel = 0x00000100u;
    static constexpr uint32_t    kGuestCallReturnPc  = 0x00000108u;
    static constexpr std::size_t kDmacChannels       = 14u;
    static constexpr std::size_t kHardTimers         = 6u;
    static constexpr std::size_t kMaxThreads         = 64u;

    IopCore();

    void reset();

    // Contiguous layout: [0..2MiB-1] = IOP RAM; [2MiB..2MiB+2KiB-1] = uint32_t page_generation[512]
    [[nodiscard]] uint8_t*       ram() noexcept { return reinterpret_cast<uint8_t*>(ram_and_gen_.data()); }
    [[nodiscard]] const uint8_t* ram() const noexcept { return reinterpret_cast<const uint8_t*>(ram_and_gen_.data()); }

    [[nodiscard]] uint32_t*       page_generation_data() noexcept { return ram_and_gen_.data() + (kRamSize / 4u); }
    [[nodiscard]] const uint32_t* page_generation_data() const noexcept { return ram_and_gen_.data() + (kRamSize / 4u); }

    [[nodiscard]] uint32_t page_generation(uint32_t page_idx) const noexcept {
        return (page_idx < kPageCount) ? page_generation_data()[page_idx] : 0u;
    }

    void bump_page_generation(uint32_t phys_addr, std::size_t len = 1u) noexcept;
    void bump_all_page_generations() noexcept;

    [[nodiscard]] uint8_t*       scratchpad() noexcept { return scratchpad_.data(); }
    [[nodiscard]] const uint8_t* scratchpad() const noexcept { return scratchpad_.data(); }

    // Memory & Hardware I/O Bus
    [[nodiscard]] uint8_t  read8(uint32_t vaddr) noexcept;
    [[nodiscard]] uint16_t read16(uint32_t vaddr) noexcept;
    [[nodiscard]] uint32_t read32(uint32_t vaddr) noexcept;
    void write8(uint32_t vaddr, uint8_t val) noexcept;
    void write16(uint32_t vaddr, uint16_t val) noexcept;
    void write32(uint32_t vaddr, uint32_t val) noexcept;

    bool read_bytes(uint32_t vaddr, void* dst, std::size_t len) noexcept;
    bool write_bytes(uint32_t vaddr, const void* src, std::size_t len) noexcept;
    [[nodiscard]] std::string read_cstring(uint32_t vaddr, std::size_t max_len = 512u) const;

    // Hardware Hooks & State
    void set_spu2_mmio_callbacks(Spu2MmioCallbacks cb) noexcept { spu2_mmio_cb_ = cb; }
    void set_dmac_callbacks(DmacTransferCallbacks cb) noexcept { dmac_cb_ = cb; }
    void set_cdvd_callbacks(CdvdHostCallbacks cb) noexcept { cdvd_cb_ = cb; }
    void set_libsd_user(void* user) noexcept { libsd_user_ = user; }
    [[nodiscard]] void* libsd_user() const noexcept { return libsd_user_; }

    void step_timers(uint32_t iop_cycles) noexcept;
    void signal_vblank(bool is_end) noexcept;
    void raise_irq(uint32_t irq_bit) noexcept;

    [[nodiscard]] uint32_t i_stat() const noexcept { return i_stat_; }
    [[nodiscard]] uint32_t i_mask() const noexcept { return i_mask_; }
    [[nodiscard]] uint32_t i_ctrl() const noexcept { return i_ctrl_; }
    [[nodiscard]] uint64_t system_cycles() const noexcept { return system_cycles_; }
    [[nodiscard]] const IopDmacChannel& dmac_channel(std::size_t ch) const noexcept { return dmac_channels_[ch]; }
    [[nodiscard]] IopDmacChannel&       dmac_channel(std::size_t ch) noexcept { return dmac_channels_[ch]; }
    [[nodiscard]] const IopHardTimer&   hard_timer(std::size_t idx) const noexcept { return timers_[idx]; }

    // O(1) Pre-Linked Sony Import/Export Registry
    [[nodiscard]] uint16_t lookup_stub_thunk(uint32_t phys_addr) const noexcept {
        if (phys_addr >= kRamSize) return 0u;
        return stub_thunk_map_[phys_addr >> 2u];
    }

    [[nodiscard]] const ImportThunkEntry* get_thunk(uint16_t thunk_id) const noexcept {
        if (thunk_id == 0u || thunk_id >= import_thunks_.size()) return nullptr;
        return &import_thunks_[thunk_id];
    }

    void register_hle_library(std::string_view name, uint16_t version, HleImportFn fn);
    bool register_export_table(uint32_t table_phys);
    bool release_export_table(uint32_t table_phys);
    bool link_import_table(uint32_t table_phys);
    [[nodiscard]] uint32_t query_export_table_phys(std::string_view name, uint16_t major_ver) const noexcept;
    [[nodiscard]] uint32_t resolve_export_function(std::string_view name, uint16_t version, uint16_t ordinal) const noexcept;

    // Dispatches a pre-linked stub thunk in O(1); returns true if caller should keep executing (false if thread halted)
    bool dispatch_stub_thunk(uint16_t thunk_id, R3000aState& state) noexcept;

    [[nodiscard]] uint64_t total_thunk_calls() const noexcept { return total_thunk_calls_; }
    [[nodiscard]] uint64_t unresolved_thunk_calls() const noexcept { return unresolved_thunk_calls_; }
    [[nodiscard]] std::size_t registered_export_count() const noexcept { return export_tables_.size(); }
    [[nodiscard]] std::size_t linked_thunk_count() const noexcept {
        return import_thunks_.size() > 1u ? import_thunks_.size() - 1u : 0u;
    }

    // Sysmem Free-List Allocator
    [[nodiscard]] uint32_t alloc_sys_memory(int32_t mode, uint32_t size, uint32_t addr = 0u);
    int32_t free_sys_memory(uint32_t ptr);
    [[nodiscard]] uint32_t query_mem_size() const noexcept { return static_cast<uint32_t>(kRamSize); }
    [[nodiscard]] uint32_t query_max_free_mem_size() const noexcept;
    [[nodiscard]] uint32_t query_total_free_mem_size() const noexcept;

    // Cooperative Thread Scheduler Helpers
    int32_t create_thread(uint32_t attr, uint32_t option, uint32_t entry_pc, uint32_t stack_size, int32_t priority);
    int32_t start_thread(int32_t thid, uint32_t arg, R3000aState* active_state = nullptr);
    void    exit_current_thread(R3000aState& state, bool delete_self);
    bool    reschedule(R3000aState& state) noexcept;
    [[nodiscard]] int32_t current_thread_id() const noexcept { return current_thread_id_; }
    void    set_current_thread_id(int32_t tid) noexcept { current_thread_id_ = tid; }
    [[nodiscard]] bool has_runnable_threads() const noexcept;
    [[nodiscard]] IopThread* get_thread(int32_t tid) noexcept;

    // PS2S v1.1 Binary State Serialization (zero raw host pointers, staged atomic load)
    void serialize_state(std::vector<uint8_t>& out) const;
    [[nodiscard]] bool deserialize_state(const uint8_t* data, std::size_t size);

    // SIF RPC & Diagnostic Logs
    [[nodiscard]] const RegisteredSifRpc* find_registered_rpc(uint32_t sid) const noexcept;
    [[nodiscard]] std::size_t registered_rpc_count() const noexcept { return rpc_servers_.size(); }
    [[nodiscard]] const std::string& kprintf_log() const noexcept { return kprintf_log_; }
    void clear_kprintf_log() { kprintf_log_.clear(); }
    void append_kprintf_log(std::string_view text) { kprintf_log_.append(text); }
    [[nodiscard]] uint64_t icache_flush_count() const noexcept { return icache_flush_count_; }

    // Internal HLE Library Entry Points (public static for clean registration)
    static void hle_sysmem(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_heaplib(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_loadcore(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_intrman(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_thbase(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_thsemap(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_thevent(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_thmsgbx(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_thfpool(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_thvpool(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_timrman(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_vblank(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_sysclib(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_stdio(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_ioman(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_modload(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_sifman(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_sifcmd(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_cdvdman(IopCore& core, R3000aState& s, uint16_t ord);
    static void hle_libsd(IopCore& core, R3000aState& s, uint16_t ord);

private:
    struct MemBlock {
        uint32_t addr = 0u;
        uint32_t size = 0u;
    };

    struct HleLibraryReg {
        std::string name{};
        uint16_t    version = 0x0101u;
        HleImportFn fn      = nullptr;
    };

    struct IopHeap {
        uint32_t              base_addr = 0u;
        uint32_t              total_size = 0u;
        std::vector<MemBlock> free_list{};
        std::vector<MemBlock> used_list{};
    };

    struct IopSema {
        bool                 in_use  = false;
        uint32_t             attr    = 0u;
        uint32_t             option  = 0u;
        int32_t              count   = 0;
        int32_t              initial = 0;
        int32_t              max     = 1;
        std::vector<int32_t> waiters{};
    };

    struct IopEventFlag {
        bool                 in_use = false;
        uint32_t             attr   = 0u;
        uint32_t             option = 0u;
        uint32_t             bits   = 0u;
        std::vector<int32_t> waiters{};
    };

    struct IopMbx {
        bool                  in_use = false;
        uint32_t              attr   = 0u;
        uint32_t              option = 0u;
        std::vector<uint32_t> msgs{};
        std::vector<int32_t>  waiters{};
    };

    struct IopFpl {
        bool                  in_use     = false;
        uint32_t              base_addr  = 0u;
        uint32_t              block_size = 0u;
        uint32_t              num_blocks = 0u;
        std::vector<uint8_t>  used_mask{};
    };

    struct IopVpl {
        bool                  in_use    = false;
        uint32_t              base_addr = 0u;
        uint32_t              size      = 0u;
        std::vector<MemBlock> free_list{};
        std::vector<MemBlock> used_list{};
    };

    struct IntrHandlerSlot {
        bool     registered   = false;
        bool     enabled      = false;
        uint32_t mode         = 0u;
        uint32_t handler_addr = 0u;
        uint32_t arg          = 0u;
    };

    struct VblankHandlerSlot {
        int32_t  startend     = 0;
        int32_t  priority     = 0;
        uint32_t handler_addr = 0u;
        uint32_t arg          = 0u;
    };

    struct IomanFd {
        bool     in_use = false;
        uint32_t lba    = 0u;
        uint32_t size   = 0u;
        uint32_t pos    = 0u;
    };

    void register_builtin_libraries();
    void relink_existing_thunks(std::string_view lib_name, uint16_t major_ver);
    [[nodiscard]] HleImportFn find_hle_library(std::string_view name, uint16_t major_ver) const noexcept;
    [[nodiscard]] std::string format_guest_printf(const R3000aState& s, uint32_t fmt_vaddr, uint32_t first_arg_gpr) const;
    void wake_ready_thread(int32_t thid) noexcept;
    bool check_event_condition(uint32_t cur_bits, uint32_t pat, uint32_t mode, uint32_t& out_res) noexcept;
    void try_wake_evf_waiters(int32_t ef_id) noexcept;

    // Contiguous RAM (2 MiB) + Page Generation Table (512 * uint32_t = 2 KiB)
    std::vector<uint32_t>                  ram_and_gen_{};
    std::array<uint8_t, kScratchpadSize>   scratchpad_{};
    std::array<uint16_t, 1024u>            spu2_shadow_{};

    // O(1) Stub Thunk Table (524,288 entries = 1 MiB)
    std::vector<uint16_t>                  stub_thunk_map_{};
    std::vector<ImportThunkEntry>          import_thunks_{};
    std::vector<ExportTableEntry>          export_tables_{};
    std::vector<HleLibraryReg>             hle_libraries_{};

    // Hardware State
    uint32_t                               i_stat_  = 0u;
    uint32_t                               i_mask_  = 0u;
    uint32_t                               i_ctrl_  = 1u;
    uint32_t                               dpcr_    = 0x07777777u;
    uint32_t                               dicr_    = 0u;
    uint32_t                               dpcr2_   = 0x07777777u;
    uint32_t                               dicr2_   = 0u;
    uint32_t                               dmacen_  = 1u;
    std::array<IopDmacChannel, kDmacChannels> dmac_channels_{};
    std::array<IopHardTimer, kHardTimers>     timers_{};
    std::array<uint32_t, 8u>               sif_regs_{};
    uint64_t                               system_cycles_      = 0u;
    uint64_t                               icache_flush_count_ = 0u;
    uint64_t                               total_thunk_calls_  = 0u;
    uint64_t                               unresolved_thunk_calls_ = 0u;
    bool                                   in_intr_context_    = false;
    bool                                   sif_initialized_    = false;
    uint32_t                               next_sif_dma_id_    = 1u;
    int32_t                                last_cd_error_      = 0;

    // Callbacks
    Spu2MmioCallbacks                      spu2_mmio_cb_{};
    DmacTransferCallbacks                  dmac_cb_{};
    CdvdHostCallbacks                      cdvd_cb_{};
    void*                                  libsd_user_ = nullptr;

    // Memory & Kernel Objects
    std::vector<MemBlock>                  sysmem_free_{};
    std::vector<MemBlock>                  sysmem_used_{};
    std::unordered_map<uint32_t, IopHeap>  heaps_{};
    std::array<IopThread, kMaxThreads>     threads_{};
    int32_t                                current_thread_id_ = 0;
    std::vector<IopSema>                   semas_{};
    std::vector<IopEventFlag>              evfs_{};
    std::vector<IopMbx>                    mbxs_{};
    std::vector<IopFpl>                    fpls_{};
    std::vector<IopVpl>                    vpls_{};
    std::array<IntrHandlerSlot, 32u>       intr_handlers_{};
    std::vector<VblankHandlerSlot>         vblank_handlers_{};
    std::vector<IomanFd>                   ioman_fds_{};
    std::unordered_map<uint32_t, int32_t>  rpc_queue_threads_{};
    std::unordered_map<uint32_t, RegisteredSifRpc> rpc_servers_{};
    std::unordered_map<uint32_t, RegisteredSifCmdHandler> sif_cmd_handlers_{};
    std::string                            kprintf_log_{};
};

} // namespace ps2::iop
