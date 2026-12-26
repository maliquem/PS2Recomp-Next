// include/ee/fastmem_arena.hpp
#pragma once

#include <immintrin.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace ps2::ee {

// ============================================================================
// PS2 Physical & Virtual FastMem Geometry Constants (4 GiB Contiguous VA)
// ============================================================================
inline constexpr uint64_t kFastMemArenaBytes        = 0x100000000ULL; // 4 GiB
inline constexpr uint32_t kFastMemRdramBytes        = 0x02000000u;    // 32 MiB
inline constexpr uint32_t kFastMemScratchpadActive  = 0x00004000u;    // 16 KiB active RW
inline constexpr uint32_t kFastMemScratchpadView    = 0x00010000u;    // 64 KiB OS view (48 KiB trailing guard)
inline constexpr uint32_t kFastMemVuMemBytes        = 0x00010000u;    // 64 KiB VU0+VU1 memory

inline constexpr uint32_t kVu0CodeOffset = 0x0000u; // 4 KiB
inline constexpr uint32_t kVu0DataOffset = 0x4000u; // 4 KiB
inline constexpr uint32_t kVu1CodeOffset = 0x8000u; // 16 KiB
inline constexpr uint32_t kVu1DataOffset = 0xC000u; // 16 KiB

inline constexpr std::array<uint32_t, 5> kRdramMirrorOffsets = {
    0x00000000u, // KUSEG cached
    0x20000000u, // KUSEG uncached
    0x30000000u, // KUSEG uncached accelerated
    0x80000000u, // KSEG0 cached
    0xA0000000u, // KSEG1 uncached
};

inline constexpr std::array<uint32_t, 2> kScratchpadMirrorOffsets = {
    0x70000000u, // KUSEG SPRAM
    0xF0000000u, // KSEG3 SPRAM alias
};

inline constexpr std::array<uint32_t, 3> kVuMemMirrorOffsets = {
    0x11000000u, // KUSEG VU0/VU1 memory
    0x91000000u, // KSEG0 alias
    0xB1000000u, // KSEG1 alias
};

inline constexpr uint32_t kEeIoPhysBase   = 0x10000000u;
inline constexpr uint32_t kEeIoPhysEnd    = 0x10010000u; // exclusive
inline constexpr uint32_t kGsPrivPhysBase = 0x12000000u;
inline constexpr uint32_t kGsPrivPhysEnd  = 0x12002000u; // exclusive

// ============================================================================
// Zero-Branch FastMem Inline Accessors (Single Native x86-64 Load/Store)
// ============================================================================
template <typename T>
[[gnu::always_inline]] inline T fastmem_read(const uint8_t* base, uint32_t guest_addr) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    T val{};
    std::memcpy(&val, base + static_cast<std::size_t>(guest_addr), sizeof(T));
#if defined(__clang__) || defined(__GNUC__)
    // Materialize the load into a register so -O3/ThinLTO cannot fold FastMem MMIO loads
    // into memory-operand ALU/TEST/CMP/RMW instructions that VEH decode does not emulate.
    if constexpr (sizeof(T) <= 8u && (std::is_integral_v<T> || std::is_pointer_v<T>)) {
        asm("" : "+r"(val));
    } else if constexpr (sizeof(T) <= 8u && std::is_floating_point_v<T>) {
        asm("" : "+x"(val));
    }
#endif
    return val;
}

template <typename T>
[[gnu::always_inline]] inline void fastmem_write(uint8_t* base, uint32_t guest_addr, T val) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    std::memcpy(base + static_cast<std::size_t>(guest_addr), &val, sizeof(T));
}

[[gnu::always_inline]] inline __m128i fastmem_read128_unmasked(const uint8_t* base, uint32_t guest_addr) noexcept {
    __m128i val = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + static_cast<std::size_t>(guest_addr)));
#if defined(__clang__) || defined(__GNUC__)
    asm("" : "+x"(val));
#endif
    return val;
}

[[gnu::always_inline]] inline void fastmem_write128_unmasked(uint8_t* base, uint32_t guest_addr, __m128i val) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(base + static_cast<std::size_t>(guest_addr)), val);
}

// R5900 LQ / SQ hardware alignment semantics (clears bits [3:0])
[[gnu::always_inline]] inline __m128i fastmem_lq(const uint8_t* base, uint32_t guest_addr) noexcept {
    const uint32_t aligned = guest_addr & ~0xFu;
    __m128i val = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + static_cast<std::size_t>(aligned)));
#if defined(__clang__) || defined(__GNUC__)
    asm("" : "+x"(val));
#endif
    return val;
}

[[gnu::always_inline]] inline void fastmem_sq(uint8_t* base, uint32_t guest_addr, __m128i val) noexcept {
    const uint32_t aligned = guest_addr & ~0xFu;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(base + static_cast<std::size_t>(aligned)), val);
}

// ============================================================================
// GS Privileged Register Bank (0x12000000 .. 0x12001FFF)
// ============================================================================
struct GsPrivRegs {
    uint64_t pmode    = 0; // 0x12000000
    uint64_t smode1   = 0; // 0x12000010
    uint64_t smode2   = 0; // 0x12000020
    uint64_t srfsh    = 0; // 0x12000030
    uint64_t synch1   = 0; // 0x12000040
    uint64_t synch2   = 0; // 0x12000050
    uint64_t syncv    = 0; // 0x12000060
    uint64_t dispfb1  = 0; // 0x12000070
    uint64_t display1 = 0; // 0x12000080
    uint64_t dispfb2  = 0; // 0x12000090
    uint64_t display2 = 0; // 0x120000A0
    uint64_t extbuf   = 0; // 0x120000B0
    uint64_t extdata  = 0; // 0x120000C0
    uint64_t extwrite = 0; // 0x120000D0
    uint64_t bgcolor  = 0; // 0x120000E0
    uint64_t csr      = 0x00000000551B4000ULL; // 0x12001000 (GS rev 0x1B, ID 0x55, FIFO empty bit14)
    uint64_t imr      = 0x0000000000007F00ULL; // 0x12001010 (all GS IRQs masked on reset)
    uint64_t busdir   = 0; // 0x12001040
    uint64_t siglblid = 0; // 0x12001080
};

// ============================================================================
// Typed MMIO Bus Router (EE I/O 0x10000000..0x1000FFFF & GS Priv 0x12000000..0x12001FFF)
// ============================================================================
class MmioBus {
public:
    using ReadFn  = uint64_t (*)(uint32_t phys_addr, uint8_t width_bytes, void* user) noexcept;
    using WriteFn = void     (*)(uint32_t phys_addr, uint64_t value, uint8_t width_bytes, void* user) noexcept;

    static constexpr std::size_t kMaxHandlers = 32u;

    struct HandlerEntry {
        uint32_t phys_base = 0;
        uint32_t size      = 0;
        ReadFn   read_fn   = nullptr;
        WriteFn  write_fn  = nullptr;
        void*    user      = nullptr;
        bool     active    = false;
    };

    [[nodiscard]] static constexpr uint32_t canonical_phys(uint32_t guest_addr) noexcept {
        return guest_addr & 0x1FFFFFFFu;
    }

    [[nodiscard]] static constexpr bool is_mmio_guest_addr(uint32_t guest_addr) noexcept {
        const uint32_t seg = guest_addr & 0xE0000000u;
        if (seg != 0x00000000u && seg != 0x80000000u && seg != 0xA0000000u) {
            return false;
        }
        const uint32_t phys = guest_addr & 0x1FFFFFFFu;
        return (phys >= kEeIoPhysBase && phys < kEeIoPhysEnd) ||
               (phys >= kGsPrivPhysBase && phys < kGsPrivPhysEnd);
    }

    bool register_handler(uint32_t phys_base, uint32_t size, ReadFn read_fn, WriteFn write_fn, void* user) noexcept;
    void unregister_handler(uint32_t phys_base, void* user) noexcept;
    void clear_handlers() noexcept;
    void reset_default_regs() noexcept;

    [[nodiscard]] uint64_t read_sized(uint32_t guest_addr, uint8_t width_bytes) noexcept;
    void write_sized(uint32_t guest_addr, uint64_t value, uint8_t width_bytes) noexcept;

    [[nodiscard]] uint8_t  read8(uint32_t guest_addr) noexcept  { return static_cast<uint8_t>(read_sized(guest_addr, 1u)); }
    [[nodiscard]] uint16_t read16(uint32_t guest_addr) noexcept { return static_cast<uint16_t>(read_sized(guest_addr, 2u)); }
    [[nodiscard]] uint32_t read32(uint32_t guest_addr) noexcept { return static_cast<uint32_t>(read_sized(guest_addr, 4u)); }
    [[nodiscard]] uint64_t read64(uint32_t guest_addr) noexcept { return read_sized(guest_addr, 8u); }
    [[nodiscard]] __m128i  read128(uint32_t guest_addr) noexcept;

    void write8(uint32_t guest_addr, uint8_t v) noexcept   { write_sized(guest_addr, v, 1u); }
    void write16(uint32_t guest_addr, uint16_t v) noexcept { write_sized(guest_addr, v, 2u); }
    void write32(uint32_t guest_addr, uint32_t v) noexcept { write_sized(guest_addr, v, 4u); }
    void write64(uint32_t guest_addr, uint64_t v) noexcept { write_sized(guest_addr, v, 8u); }
    void write128(uint32_t guest_addr, __m128i v) noexcept;

    [[nodiscard]] GsPrivRegs&       gs_priv() noexcept       { return gs_priv_; }
    [[nodiscard]] const GsPrivRegs& gs_priv() const noexcept { return gs_priv_; }

    [[nodiscard]] uint64_t total_reads() const noexcept  { return total_reads_.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t total_writes() const noexcept { return total_writes_.load(std::memory_order_relaxed); }

private:
    [[nodiscard]] uint64_t default_read_phys(uint32_t phys, uint8_t width_bytes) const noexcept;
    void default_write_phys(uint32_t phys, uint64_t value, uint8_t width_bytes) noexcept;

    std::array<HandlerEntry, kMaxHandlers> handlers_{};
    GsPrivRegs gs_priv_{};
    std::array<uint32_t, 16384> ee_io_fallback_{}; // 64 KiB backing for unhooked EE I/O addresses
    std::atomic<uint64_t> total_reads_{0};
    std::atomic<uint64_t> total_writes_{0};
};

// ============================================================================
// x86-64 Faulting Memory Instruction Decoder (for VEH / SIGSEGV Dynamic MMIO)
// ============================================================================
struct DecodedX86MemOp {
    uint8_t  insn_len       = 0;
    uint8_t  width_bytes    = 0;     // 1, 2, 4, 8, or 16
    uint8_t  reg_index      = 0;     // 0..15 (GPR or XMM index)
    bool     is_write       = false;
    bool     is_xmm         = false;
    bool     is_imm_store   = false;
    bool     high_byte_reg  = false; // AH/CH/DH/BH when !REX and 8-bit
    bool     sign_extend    = false;
    bool     zero_extend_64 = false; // 32-bit load or MOVZX to 32/64-bit zeros upper 32 bits
    uint8_t  dest_width     = 0;     // 1, 2, 4, 8, or 16
    uint64_t imm_value      = 0;
    bool     valid          = false;
};

[[nodiscard]] bool decode_x86_64_mem_insn(const uint8_t* code, std::size_t max_bytes, DecodedX86MemOp& out) noexcept;

// ============================================================================
// Guard-Page Fault Notification Hook (e.g., Out-of-Bounds Scratchpad / Unmapped VA)
// ============================================================================
struct GuardFaultInfo {
    uint32_t guest_addr       = 0;
    uint64_t fault_va         = 0;
    bool     is_write         = false;
    uint8_t  decoded_insn_len = 0;
};

// Return true to recover by skipping the faulting load/store instruction; false to propagate fault.
using GuardFaultCallback = bool (*)(const GuardFaultInfo& info, void* user) noexcept;

// ============================================================================
// 4 GiB OS MMU FastMem Virtual Arena
// ============================================================================
class FastMemArena {
public:
    struct Span {
        uint64_t offset = 0;
        uint64_t length = 0;
    };

    FastMemArena() = default;
    ~FastMemArena() noexcept;

    FastMemArena(const FastMemArena&)            = delete;
    FastMemArena& operator=(const FastMemArena&) = delete;
    FastMemArena(FastMemArena&&)                 = delete;
    FastMemArena& operator=(FastMemArena&&)      = delete;

    [[nodiscard]] bool init() noexcept;
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return base_ != nullptr; }

    [[nodiscard]] uint8_t*       base() noexcept       { return base_; }
    [[nodiscard]] const uint8_t* base() const noexcept { return base_; }

    [[nodiscard]] uint8_t*       rdram_ptr() noexcept       { return base_; }
    [[nodiscard]] const uint8_t* rdram_ptr() const noexcept { return base_; }

    [[nodiscard]] uint8_t*       scratchpad_ptr() noexcept       { return (base_ != nullptr) ? (base_ + 0x70000000u) : nullptr; }
    [[nodiscard]] const uint8_t* scratchpad_ptr() const noexcept { return (base_ != nullptr) ? (base_ + 0x70000000u) : nullptr; }

    [[nodiscard]] uint8_t*       vu_mem_ptr() noexcept       { return (base_ != nullptr) ? (base_ + 0x11000000u) : nullptr; }
    [[nodiscard]] const uint8_t* vu_mem_ptr() const noexcept { return (base_ != nullptr) ? (base_ + 0x11000000u) : nullptr; }

    [[nodiscard]] uint8_t* vu0_code_ptr() noexcept { return (base_ != nullptr) ? (base_ + 0x11000000u + kVu0CodeOffset) : nullptr; }
    [[nodiscard]] uint8_t* vu0_data_ptr() noexcept { return (base_ != nullptr) ? (base_ + 0x11000000u + kVu0DataOffset) : nullptr; }
    [[nodiscard]] uint8_t* vu1_code_ptr() noexcept { return (base_ != nullptr) ? (base_ + 0x11000000u + kVu1CodeOffset) : nullptr; }
    [[nodiscard]] uint8_t* vu1_data_ptr() noexcept { return (base_ != nullptr) ? (base_ + 0x11000000u + kVu1DataOffset) : nullptr; }

    template <typename T>
    [[gnu::always_inline]] [[nodiscard]] T read(uint32_t guest_addr) const noexcept {
        return fastmem_read<T>(base_, guest_addr);
    }

    template <typename T>
    [[gnu::always_inline]] void write(uint32_t guest_addr, T val) noexcept {
        fastmem_write<T>(base_, guest_addr, val);
    }

    [[gnu::always_inline]] [[nodiscard]] __m128i lq(uint32_t guest_addr) const noexcept {
        return fastmem_lq(base_, guest_addr);
    }

    [[gnu::always_inline]] void sq(uint32_t guest_addr, __m128i val) noexcept {
        fastmem_sq(base_, guest_addr, val);
    }

    [[nodiscard]] MmioBus&       mmio() noexcept       { return mmio_; }
    [[nodiscard]] const MmioBus& mmio() const noexcept { return mmio_; }

    bool register_mmio_handler(uint32_t phys_base, uint32_t size,
                               MmioBus::ReadFn read_fn, MmioBus::WriteFn write_fn, void* user) noexcept {
        return mmio_.register_handler(phys_base, size, read_fn, write_fn, user);
    }

    bool enable_fault_trap(bool enable) noexcept;
    [[nodiscard]] bool is_fault_trap_enabled() const noexcept { return fault_trap_registered_; }

    void set_guard_fault_handler(GuardFaultCallback cb, void* user = nullptr) noexcept {
        guard_fault_user_.store(user, std::memory_order_release);
        guard_fault_cb_.store(cb, std::memory_order_release);
    }

    [[nodiscard]] std::size_t mapped_view_count() const noexcept { return mapped_views_.size(); }
    [[nodiscard]] std::size_t free_placeholder_count() const noexcept { return free_spans_.size(); }
    [[nodiscard]] uint64_t    veh_mmio_trap_count() const noexcept { return veh_mmio_traps_.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t    veh_guard_trap_count() const noexcept { return veh_guard_traps_.load(std::memory_order_relaxed); }

    // Internal dispatch invoked by OS VEH / SIGSEGV handler
    bool handle_access_violation(uint64_t fault_va, bool is_write, void* os_context_opaque) noexcept;

private:
    bool map_section_at_offset(void* section_handle, uint64_t target_ofs, uint64_t target_len) noexcept;

    uint8_t*          base_ = nullptr;
    void*             rdram_section_ = nullptr;
    void*             spram_section_ = nullptr;
    void*             vumem_section_ = nullptr;
#if !defined(_WIN32)
    int               rdram_fd_ = -1;
    int               spram_fd_ = -1;
    int               vumem_fd_ = -1;
#endif
    std::vector<void*> mapped_views_{};
    std::vector<Span>  free_spans_{};
    MmioBus            mmio_{};

    bool fault_trap_registered_ = false;
    std::atomic<GuardFaultCallback> guard_fault_cb_{nullptr};
    std::atomic<void*>              guard_fault_user_{nullptr};
    std::atomic<uint64_t>           veh_mmio_traps_{0};
    std::atomic<uint64_t>           veh_guard_traps_{0};
};

} // namespace ps2::ee
