// src/ee/fastmem_arena.cpp
#include "ee/fastmem_arena.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <csignal>
#include <fcntl.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace ps2::ee {

// ============================================================================
// MmioBus Implementation
// ============================================================================

bool MmioBus::register_handler(uint32_t phys_base, uint32_t size,
                               ReadFn read_fn, WriteFn write_fn, void* user) noexcept {
    if (size == 0u) return false;
    const uint32_t canon_base = canonical_phys(phys_base);
    // Update existing slot with identical (phys_base, user) if present
    for (HandlerEntry& e : handlers_) {
        if (e.active && e.phys_base == canon_base && e.user == user) {
            e.size     = size;
            e.read_fn  = read_fn;
            e.write_fn = write_fn;
            return true;
        }
    }
    for (HandlerEntry& e : handlers_) {
        if (!e.active) {
            e.phys_base = canon_base;
            e.size      = size;
            e.read_fn   = read_fn;
            e.write_fn  = write_fn;
            e.user      = user;
            e.active    = true;
            return true;
        }
    }
    return false;
}

void MmioBus::unregister_handler(uint32_t phys_base, void* user) noexcept {
    const uint32_t canon_base = canonical_phys(phys_base);
    for (HandlerEntry& e : handlers_) {
        if (e.active && e.phys_base == canon_base && e.user == user) {
            e = HandlerEntry{};
        }
    }
}

void MmioBus::clear_handlers() noexcept {
    for (HandlerEntry& e : handlers_) {
        e = HandlerEntry{};
    }
}

void MmioBus::reset_default_regs() noexcept {
    gs_priv_ = GsPrivRegs{};
    ee_io_fallback_.fill(0u);
    total_reads_.store(0u, std::memory_order_relaxed);
    total_writes_.store(0u, std::memory_order_relaxed);
}

uint64_t MmioBus::default_read_phys(uint32_t phys, uint8_t width_bytes) const noexcept {
    uint64_t val = 0u;
    if (phys >= kGsPrivPhysBase && phys < kGsPrivPhysEnd) {
        const uint32_t reg_ofs = (phys - kGsPrivPhysBase) & ~0xFu;
        switch (reg_ofs) {
            case 0x0000u: val = gs_priv_.pmode; break;
            case 0x0010u: val = gs_priv_.smode1; break;
            case 0x0020u: val = gs_priv_.smode2; break;
            case 0x0030u: val = gs_priv_.srfsh; break;
            case 0x0040u: val = gs_priv_.synch1; break;
            case 0x0050u: val = gs_priv_.synch2; break;
            case 0x0060u: val = gs_priv_.syncv; break;
            case 0x0070u: val = gs_priv_.dispfb1; break;
            case 0x0080u: val = gs_priv_.display1; break;
            case 0x0090u: val = gs_priv_.dispfb2; break;
            case 0x00A0u: val = gs_priv_.display2; break;
            case 0x00B0u: val = gs_priv_.extbuf; break;
            case 0x00C0u: val = gs_priv_.extdata; break;
            case 0x00D0u: val = gs_priv_.extwrite; break;
            case 0x00E0u: val = gs_priv_.bgcolor; break;
            case 0x1000u: val = gs_priv_.csr; break;
            case 0x1010u: val = gs_priv_.imr; break;
            case 0x1040u: val = gs_priv_.busdir; break;
            case 0x1080u: val = gs_priv_.siglblid; break;
            default:      val = 0u; break;
        }
        const uint32_t sub_shift = (phys & 0x7u) * 8u;
        val >>= sub_shift;
    } else if (phys >= kEeIoPhysBase && phys < kEeIoPhysEnd) {
        const uint32_t byte_ofs = phys - kEeIoPhysBase;
        const uint32_t word_idx = byte_ofs >> 2u;
        if (width_bytes == 8u && (word_idx + 1u) < ee_io_fallback_.size()) {
            val = static_cast<uint64_t>(ee_io_fallback_[word_idx]) |
                  (static_cast<uint64_t>(ee_io_fallback_[word_idx + 1u]) << 32u);
        } else if (word_idx < ee_io_fallback_.size()) {
            const uint32_t sub_shift = (byte_ofs & 3u) * 8u;
            val = static_cast<uint64_t>(ee_io_fallback_[word_idx]) >> sub_shift;
        }
    }

    switch (width_bytes) {
        case 1u: return val & 0xFFULL;
        case 2u: return val & 0xFFFFULL;
        case 4u: return val & 0xFFFFFFFFULL;
        default: return val;
    }
}

void MmioBus::default_write_phys(uint32_t phys, uint64_t value, uint8_t width_bytes) noexcept {
    if (phys >= kGsPrivPhysBase && phys < kGsPrivPhysEnd) {
        const uint32_t reg_ofs   = (phys - kGsPrivPhysBase) & ~0xFu;
        const uint32_t sub_shift = (phys & 0x7u) * 8u;
        const uint64_t width_mask =
            (width_bytes >= 8u) ? ~0ULL : ((1ULL << (static_cast<uint32_t>(width_bytes) * 8u)) - 1ULL);
        const uint64_t shifted_mask = width_mask << sub_shift;
        const uint64_t shifted_val  = (value & width_mask) << sub_shift;

        auto write_reg = [&](uint64_t& reg) noexcept {
            reg = (reg & ~shifted_mask) | shifted_val;
        };

        switch (reg_ofs) {
            case 0x0000u: write_reg(gs_priv_.pmode); break;
            case 0x0010u: write_reg(gs_priv_.smode1); break;
            case 0x0020u: write_reg(gs_priv_.smode2); break;
            case 0x0030u: write_reg(gs_priv_.srfsh); break;
            case 0x0040u: write_reg(gs_priv_.synch1); break;
            case 0x0050u: write_reg(gs_priv_.synch2); break;
            case 0x0060u: write_reg(gs_priv_.syncv); break;
            case 0x0070u: write_reg(gs_priv_.dispfb1); break;
            case 0x0080u: write_reg(gs_priv_.display1); break;
            case 0x0090u: write_reg(gs_priv_.dispfb2); break;
            case 0x00A0u: write_reg(gs_priv_.display2); break;
            case 0x00B0u: write_reg(gs_priv_.extbuf); break;
            case 0x00C0u: write_reg(gs_priv_.extdata); break;
            case 0x00D0u: write_reg(gs_priv_.extwrite); break;
            case 0x00E0u: write_reg(gs_priv_.bgcolor); break;
            case 0x1000u:
                // CSR bits [4:0] are write-1-to-clear (SIGNAL, FINISH, HSINT, VSINT, EDWINT)
                gs_priv_.csr &= ~(shifted_val & 0x1FULL);
                if ((shifted_val & (1ULL << 9u)) != 0u) {
                    // GS Reset bit: preserve revision/ID, clear interrupt flags
                    gs_priv_.csr = (gs_priv_.csr & 0xFFFFFFFF00000000ULL) | 0x4000ULL;
                }
                break;
            case 0x1010u:
                gs_priv_.imr = (gs_priv_.imr & ~shifted_mask) | (shifted_val & 0x7F00ULL);
                break;
            case 0x1040u: write_reg(gs_priv_.busdir); break;
            case 0x1080u: write_reg(gs_priv_.siglblid); break;
            default: break;
        }
    } else if (phys >= kEeIoPhysBase && phys < kEeIoPhysEnd) {
        const uint32_t byte_ofs = phys - kEeIoPhysBase;
        const uint32_t word_idx = byte_ofs >> 2u;
        if (width_bytes == 8u && (word_idx + 1u) < ee_io_fallback_.size()) {
            ee_io_fallback_[word_idx]      = static_cast<uint32_t>(value & 0xFFFFFFFFULL);
            ee_io_fallback_[word_idx + 1u] = static_cast<uint32_t>(value >> 32u);
        } else if (word_idx < ee_io_fallback_.size()) {
            const uint32_t sub_shift = (byte_ofs & 3u) * 8u;
            const uint32_t mask =
                (width_bytes >= 4u) ? 0xFFFFFFFFu : ((1u << (static_cast<uint32_t>(width_bytes) * 8u)) - 1u);
            ee_io_fallback_[word_idx] =
                (ee_io_fallback_[word_idx] & ~(mask << sub_shift)) |
                ((static_cast<uint32_t>(value) & mask) << sub_shift);
        }
    }
}

uint64_t MmioBus::read_sized(uint32_t guest_addr, uint8_t width_bytes) noexcept {
    total_reads_.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t phys = canonical_phys(guest_addr);
    // Search most-recently-registered handler first so specific ranges override broad ones
    for (std::size_t i = kMaxHandlers; i > 0u; --i) {
        const HandlerEntry& e = handlers_[i - 1u];
        if (e.active && e.read_fn != nullptr && phys >= e.phys_base && (phys - e.phys_base) < e.size) {
            return e.read_fn(phys, width_bytes, e.user);
        }
    }
    return default_read_phys(phys, width_bytes);
}

void MmioBus::write_sized(uint32_t guest_addr, uint64_t value, uint8_t width_bytes) noexcept {
    total_writes_.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t phys = canonical_phys(guest_addr);
    for (std::size_t i = kMaxHandlers; i > 0u; --i) {
        const HandlerEntry& e = handlers_[i - 1u];
        if (e.active && e.write_fn != nullptr && phys >= e.phys_base && (phys - e.phys_base) < e.size) {
            e.write_fn(phys, value, width_bytes, e.user);
            return;
        }
    }
    default_write_phys(phys, value, width_bytes);
}

__m128i MmioBus::read128(uint32_t guest_addr) noexcept {
    const uint32_t aligned = guest_addr & ~0xFu;
    const uint64_t lo = read_sized(aligned, 8u);
    const uint64_t hi = read_sized(aligned + 8u, 8u);
    return _mm_set_epi64x(static_cast<long long>(hi), static_cast<long long>(lo));
}

void MmioBus::write128(uint32_t guest_addr, __m128i v) noexcept {
    const uint32_t aligned = guest_addr & ~0xFu;
    alignas(16) uint64_t lanes[2]{};
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), v);
    write_sized(aligned, lanes[0], 8u);
    write_sized(aligned + 8u, lanes[1], 8u);
}

// ============================================================================
// x86-64 Memory Load/Store Instruction Decoder (Legacy + REX + 0F + VEX)
// ============================================================================

bool decode_x86_64_mem_insn(const uint8_t* code, std::size_t max_bytes, DecodedX86MemOp& out) noexcept {
    out = DecodedX86MemOp{};
    if (code == nullptr || max_bytes < 2u) return false;

    std::size_t pos = 0u;
    bool p66     = false;
    bool pF2     = false;
    bool pF3     = false;
    bool has_rex = false;
    bool rex_w   = false;
    bool rex_r   = false;
    bool is_vex  = false;
    uint8_t vex_map = 0u;
    uint8_t vex_pp  = 0u;
    bool vex_l      = false;

    // 1. Legacy prefixes
    while (pos < max_bytes) {
        const uint8_t b = code[pos];
        if (b == 0x66u) {
            p66 = true;
            ++pos;
        } else if (b == 0xF2u) {
            pF2 = true;
            ++pos;
        } else if (b == 0xF3u) {
            pF3 = true;
            ++pos;
        } else if (b == 0x67u || b == 0xF0u ||
                   b == 0x26u || b == 0x2Eu || b == 0x36u || b == 0x3Eu ||
                   b == 0x64u || b == 0x65u) {
            ++pos;
        } else {
            break;
        }
    }
    if (pos >= max_bytes) return false;

    // 2. VEX or REX prefix
    if (code[pos] == 0xC5u && (pos + 2u) < max_bytes) {
        is_vex = true;
        const uint8_t b1 = code[pos + 1u];
        rex_r   = ((b1 & 0x80u) == 0u);
        vex_l   = ((b1 & 0x04u) != 0u);
        vex_pp  = static_cast<uint8_t>(b1 & 0x03u);
        vex_map = 1u; // 0x0F
        pos += 2u;
    } else if (code[pos] == 0xC4u && (pos + 3u) < max_bytes) {
        is_vex = true;
        const uint8_t b1 = code[pos + 1u];
        const uint8_t b2 = code[pos + 2u];
        rex_r   = ((b1 & 0x80u) == 0u);
        vex_map = static_cast<uint8_t>(b1 & 0x1Fu);
        rex_w   = ((b2 & 0x80u) != 0u);
        vex_l   = ((b2 & 0x04u) != 0u);
        vex_pp  = static_cast<uint8_t>(b2 & 0x03u);
        pos += 3u;
    } else if ((code[pos] & 0xF0u) == 0x40u) {
        has_rex = true;
        const uint8_t rex = code[pos++];
        rex_w = ((rex & 0x08u) != 0u);
        rex_r = ((rex & 0x04u) != 0u);
    }

    if (pos >= max_bytes) return false;

    // 3. Opcode
    bool is_0f = false;
    uint8_t op = code[pos++];
    if (is_vex) {
        if (vex_map != 1u || vex_l) return false; // 128-bit 0F map only
        is_0f = true;
    } else if (op == 0x0Fu) {
        if (pos >= max_bytes) return false;
        is_0f = true;
        op    = code[pos++];
    }

    if (pos >= max_bytes) return false;
    const uint8_t modrm  = code[pos++];
    const uint8_t mod    = static_cast<uint8_t>((modrm >> 6u) & 0x3u);
    const uint8_t raw_rg = static_cast<uint8_t>((modrm >> 3u) & 0x7u);
    const uint8_t rm_low = static_cast<uint8_t>(modrm & 0x7u);

    if (mod == 3u) {
        return false; // register-register cannot fault on memory
    }

    // 4. Advance past SIB + Displacement
    if (rm_low == 4u) {
        if (pos >= max_bytes) return false;
        const uint8_t sib      = code[pos++];
        const uint8_t sib_base = static_cast<uint8_t>(sib & 0x7u);
        if (mod == 0u && sib_base == 5u) {
            if ((pos + 4u) > max_bytes) return false;
            pos += 4u;
        }
    } else if (mod == 0u && rm_low == 5u) {
        if ((pos + 4u) > max_bytes) return false;
        pos += 4u;
    }

    if (mod == 1u) {
        if ((pos + 1u) > max_bytes) return false;
        pos += 1u;
    } else if (mod == 2u) {
        if ((pos + 4u) > max_bytes) return false;
        pos += 4u;
    }

    const uint8_t full_reg = static_cast<uint8_t>(raw_rg | (rex_r ? 8u : 0u));

    // 5. Decode operation semantics + immediate payload
    if (!is_0f) {
        switch (op) {
            case 0x88u: // MOV r/m8, r8
                out.is_write    = true;
                out.width_bytes = 1u;
                out.dest_width  = 1u;
                if (!has_rex && raw_rg >= 4u) {
                    out.reg_index     = static_cast<uint8_t>(raw_rg - 4u);
                    out.high_byte_reg = true;
                } else {
                    out.reg_index = full_reg;
                }
                break;

            case 0x89u: // MOV r/m16/32/64, r16/32/64
                out.is_write    = true;
                out.width_bytes = rex_w ? 8u : (p66 ? 2u : 4u);
                out.dest_width  = out.width_bytes;
                out.reg_index   = full_reg;
                break;

            case 0x8Au: // MOV r8, r/m8
                out.is_write    = false;
                out.width_bytes = 1u;
                out.dest_width  = 1u;
                if (!has_rex && raw_rg >= 4u) {
                    out.reg_index     = static_cast<uint8_t>(raw_rg - 4u);
                    out.high_byte_reg = true;
                } else {
                    out.reg_index = full_reg;
                }
                break;

            case 0x8Bu: // MOV r16/32/64, r/m16/32/64
                out.is_write       = false;
                out.width_bytes    = rex_w ? 8u : (p66 ? 2u : 4u);
                out.dest_width     = out.width_bytes;
                out.reg_index      = full_reg;
                out.zero_extend_64 = (out.width_bytes == 4u);
                break;

            case 0x63u: // MOVSXD r32/64, r/m32
                out.is_write       = false;
                out.width_bytes    = 4u;
                out.dest_width     = rex_w ? 8u : 4u;
                out.reg_index      = full_reg;
                out.sign_extend    = rex_w;
                out.zero_extend_64 = !rex_w;
                break;

            case 0xC6u: { // MOV r/m8, imm8 (/0)
                if (raw_rg != 0u || (pos + 1u) > max_bytes) return false;
                out.is_write     = true;
                out.is_imm_store = true;
                out.width_bytes  = 1u;
                out.dest_width   = 1u;
                out.imm_value    = code[pos++];
                break;
            }

            case 0xC7u: { // MOV r/m16/32/64, imm16/32 (/0)
                if (raw_rg != 0u) return false;
                out.is_write     = true;
                out.is_imm_store = true;
                out.width_bytes  = rex_w ? 8u : (p66 ? 2u : 4u);
                out.dest_width   = out.width_bytes;
                if (p66 && !rex_w) {
                    if ((pos + 2u) > max_bytes) return false;
                    uint16_t imm16 = 0;
                    std::memcpy(&imm16, code + pos, 2u);
                    pos += 2u;
                    out.imm_value = imm16;
                } else {
                    if ((pos + 4u) > max_bytes) return false;
                    int32_t imm32 = 0;
                    std::memcpy(&imm32, code + pos, 4u);
                    pos += 4u;
                    out.imm_value = rex_w ? static_cast<uint64_t>(static_cast<int64_t>(imm32))
                                          : static_cast<uint64_t>(static_cast<uint32_t>(imm32));
                }
                break;
            }

            default:
                return false;
        }
    } else {
        // Two-byte 0x0F or VEX 0x0F map
        switch (op) {
            case 0xB6u: // MOVZX r16/32/64, r/m8
                out.is_write       = false;
                out.width_bytes    = 1u;
                out.dest_width     = rex_w ? 8u : (p66 ? 2u : 4u);
                out.reg_index      = full_reg;
                out.zero_extend_64 = (out.dest_width >= 4u);
                break;

            case 0xB7u: // MOVZX r16/32/64, r/m16
                out.is_write       = false;
                out.width_bytes    = 2u;
                out.dest_width     = rex_w ? 8u : (p66 ? 2u : 4u);
                out.reg_index      = full_reg;
                out.zero_extend_64 = (out.dest_width >= 4u);
                break;

            case 0xBEu: // MOVSX r16/32/64, r/m8
                out.is_write       = false;
                out.width_bytes    = 1u;
                out.dest_width     = rex_w ? 8u : (p66 ? 2u : 4u);
                out.reg_index      = full_reg;
                out.sign_extend    = true;
                out.zero_extend_64 = (out.dest_width == 4u);
                break;

            case 0xBFu: // MOVSX r16/32/64, r/m16
                out.is_write       = false;
                out.width_bytes    = 2u;
                out.dest_width     = rex_w ? 8u : (p66 ? 2u : 4u);
                out.reg_index      = full_reg;
                out.sign_extend    = true;
                out.zero_extend_64 = (out.dest_width == 4u);
                break;

            case 0x10u: // MOVUPS/VMOVUPS xmm, m128 (or MOVSS/MOVSD if F3/F2)
            case 0x28u: // MOVAPS/VMOVAPS xmm, m128
            case 0x6Fu: // MOVDQU/MOVDQA/VMOVDQU/VMOVDQA xmm, m128
            {
                const bool is_ss = is_vex ? (vex_pp == 2u && op == 0x10u) : (pF3 && op == 0x10u);
                const bool is_sd = is_vex ? (vex_pp == 3u && op == 0x10u) : (pF2 && op == 0x10u);
                out.is_write    = false;
                out.is_xmm      = true;
                out.width_bytes = is_ss ? 4u : (is_sd ? 8u : 16u);
                out.dest_width  = out.width_bytes;
                out.reg_index   = full_reg;
                break;
            }

            case 0x11u: // MOVUPS/VMOVUPS m128, xmm
            case 0x29u: // MOVAPS/VMOVAPS m128, xmm
            case 0x7Fu: // MOVDQU/MOVDQA/VMOVDQU/VMOVDQA m128, xmm
            {
                const bool is_ss = is_vex ? (vex_pp == 2u && op == 0x11u) : (pF3 && op == 0x11u);
                const bool is_sd = is_vex ? (vex_pp == 3u && op == 0x11u) : (pF2 && op == 0x11u);
                out.is_write    = true;
                out.is_xmm      = true;
                out.width_bytes = is_ss ? 4u : (is_sd ? 8u : 16u);
                out.dest_width  = out.width_bytes;
                out.reg_index   = full_reg;
                break;
            }

            case 0x7Eu: // MOVQ xmm, m64 (F3 0F 7E or VEX.F3)
                if ((is_vex && vex_pp == 2u) || (!is_vex && pF3)) {
                    out.is_write    = false;
                    out.is_xmm      = true;
                    out.width_bytes = 8u;
                    out.dest_width  = 8u;
                    out.reg_index   = full_reg;
                    break;
                }
                return false;

            case 0xD6u: // MOVQ m64, xmm (66 0F D6 or VEX.66)
                if ((is_vex && vex_pp == 1u) || (!is_vex && p66)) {
                    out.is_write    = true;
                    out.is_xmm      = true;
                    out.width_bytes = 8u;
                    out.dest_width  = 8u;
                    out.reg_index   = full_reg;
                    break;
                }
                return false;

            default:
                return false;
        }
    }

    out.insn_len = static_cast<uint8_t>(pos);
    out.valid    = true;
    return true;
}

// ============================================================================
// Global Lock-Free Active Arena Registry + OS VEH / SIGSEGV Fault Handler
// ============================================================================
namespace {

constexpr std::size_t kMaxActiveArenas = 16u;
std::array<std::atomic<FastMemArena*>, kMaxActiveArenas> g_active_arenas{};
std::atomic<uint32_t> g_fault_trap_refcount{0};

#if defined(_WIN32)
constexpr ULONG kMemReservePlaceholder  = 0x00040000UL;
constexpr ULONG kMemReplacePlaceholder  = 0x00004000UL;
constexpr ULONG kMemPreservePlaceholder = 0x00000002UL;

using VirtualAlloc2Fn = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void*, ULONG);
using MapViewOfFile3Fn = PVOID(WINAPI*)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG, void*, ULONG);

struct Win32PlaceholderApi {
    VirtualAlloc2Fn  virtual_alloc2   = nullptr;
    MapViewOfFile3Fn map_view_of_file3 = nullptr;
};

Win32PlaceholderApi resolve_placeholder_api() noexcept {
    Win32PlaceholderApi api{};
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    if (kb == nullptr) {
        kb = LoadLibraryW(L"kernelbase.dll");
    }
    if (kb != nullptr) {
        api.virtual_alloc2    = reinterpret_cast<VirtualAlloc2Fn>(reinterpret_cast<void*>(GetProcAddress(kb, "VirtualAlloc2")));
        api.map_view_of_file3 = reinterpret_cast<MapViewOfFile3Fn>(reinterpret_cast<void*>(GetProcAddress(kb, "MapViewOfFile3")));
    }
    return api;
}

std::atomic<PVOID> g_veh_handle{nullptr};

DWORD64* win64_gpr_ptr(CONTEXT* ctx, uint8_t idx) noexcept {
    switch (idx) {
        case 0u:  return &ctx->Rax;
        case 1u:  return &ctx->Rcx;
        case 2u:  return &ctx->Rdx;
        case 3u:  return &ctx->Rbx;
        case 4u:  return &ctx->Rsp;
        case 5u:  return &ctx->Rbp;
        case 6u:  return &ctx->Rsi;
        case 7u:  return &ctx->Rdi;
        case 8u:  return &ctx->R8;
        case 9u:  return &ctx->R9;
        case 10u: return &ctx->R10;
        case 11u: return &ctx->R11;
        case 12u: return &ctx->R12;
        case 13u: return &ctx->R13;
        case 14u: return &ctx->R14;
        case 15u: return &ctx->R15;
        default:  return nullptr;
    }
}

void apply_loaded_value_to_gpr(DWORD64& gpr, const DecodedX86MemOp& op, uint64_t raw_val) noexcept {
    if (op.high_byte_reg) {
        gpr = (gpr & ~0xFF00ULL) | ((raw_val & 0xFFULL) << 8u);
        return;
    }

    uint64_t val = raw_val;
    if (op.sign_extend) {
        if (op.width_bytes == 1u) {
            val = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw_val & 0xFFu)));
        } else if (op.width_bytes == 2u) {
            val = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw_val & 0xFFFFu)));
        } else if (op.width_bytes == 4u) {
            val = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw_val & 0xFFFFFFFFu)));
        }
    }

    switch (op.dest_width) {
        case 1u:
            gpr = (gpr & ~0xFFULL) | (val & 0xFFULL);
            break;
        case 2u:
            gpr = (gpr & ~0xFFFFULL) | (val & 0xFFFFULL);
            break;
        case 4u:
            gpr = val & 0xFFFFFFFFULL; // 32-bit write zero-extends upper 32 bits in x86-64
            break;
        default:
            gpr = val;
            break;
    }
}

LONG CALLBACK fastmem_veh_handler(PEXCEPTION_POINTERS ep) noexcept {
    if (ep == nullptr || ep->ExceptionRecord == nullptr || ep->ContextRecord == nullptr) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (ep->ExceptionRecord->NumberParameters < 2u) {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    const ULONG_PTR access_type = ep->ExceptionRecord->ExceptionInformation[0];
    const uint64_t  fault_va    = static_cast<uint64_t>(ep->ExceptionRecord->ExceptionInformation[1]);
    if (access_type == 8u) {
        return EXCEPTION_CONTINUE_SEARCH; // DEP execution violation
    }
    const bool is_write = (access_type == 1u);

    for (std::size_t i = 0u; i < kMaxActiveArenas; ++i) {
        FastMemArena* arena = g_active_arenas[i].load(std::memory_order_acquire);
        if (arena == nullptr || arena->base() == nullptr) continue;
        const uint64_t base_va = reinterpret_cast<uintptr_t>(arena->base());
        if (fault_va >= base_va && (fault_va - base_va) < kFastMemArenaBytes) {
            if (arena->handle_access_violation(fault_va, is_write, ep->ContextRecord)) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            return EXCEPTION_CONTINUE_SEARCH;
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

#else

struct sigaction g_prev_sigsegv{};

void fastmem_sigsegv_handler(int sig, siginfo_t* info, void* uctx) noexcept {
    if (sig == SIGSEGV && info != nullptr && uctx != nullptr) {
        const uint64_t fault_va = reinterpret_cast<uintptr_t>(info->si_addr);
        auto* uc                = static_cast<ucontext_t*>(uctx);
        const bool is_write     = ((uc->uc_mcontext.gregs[REG_ERR] & 2) != 0);
        for (std::size_t i = 0u; i < kMaxActiveArenas; ++i) {
            FastMemArena* arena = g_active_arenas[i].load(std::memory_order_acquire);
            if (arena == nullptr || arena->base() == nullptr) continue;
            const uint64_t base_va = reinterpret_cast<uintptr_t>(arena->base());
            if (fault_va >= base_va && (fault_va - base_va) < kFastMemArenaBytes) {
                if (arena->handle_access_violation(fault_va, is_write, uctx)) {
                    return;
                }
                break;
            }
        }
    }
    // Chain previous handler or default abort
    if ((g_prev_sigsegv.sa_flags & SA_SIGINFO) != 0 && g_prev_sigsegv.sa_sigaction != nullptr) {
        g_prev_sigsegv.sa_sigaction(sig, info, uctx);
    } else if (g_prev_sigsegv.sa_handler != SIG_DFL && g_prev_sigsegv.sa_handler != SIG_IGN &&
               g_prev_sigsegv.sa_handler != nullptr) {
        g_prev_sigsegv.sa_handler(sig);
    } else {
        signal(SIGSEGV, SIG_DFL);
        raise(SIGSEGV);
    }
}

#endif

} // namespace

// ============================================================================
// FastMemArena Implementation
// ============================================================================

FastMemArena::~FastMemArena() noexcept {
    shutdown();
}

bool FastMemArena::map_section_at_offset(void* section_handle, uint64_t target_ofs, uint64_t target_len) noexcept {
#if defined(_WIN32)
    const Win32PlaceholderApi api = resolve_placeholder_api();
    if (api.map_view_of_file3 == nullptr || base_ == nullptr || section_handle == nullptr) {
        return false;
    }

    // Locate containing free placeholder span
    std::size_t found_idx = free_spans_.size();
    for (std::size_t i = 0u; i < free_spans_.size(); ++i) {
        const Span& s = free_spans_[i];
        if (target_ofs >= s.offset && (target_ofs + target_len) <= (s.offset + s.length)) {
            found_idx = i;
            break;
        }
    }
    if (found_idx == free_spans_.size()) {
        return false;
    }

    const Span span          = free_spans_[found_idx];
    const uint64_t span_end  = span.offset + span.length;
    const uint64_t tgt_end   = target_ofs + target_len;
    const bool exact_match   = (target_ofs == span.offset && target_len == span.length);

    if (!exact_match) {
        if (!VirtualFree(base_ + target_ofs, static_cast<SIZE_T>(target_len),
                         MEM_RELEASE | kMemPreservePlaceholder)) {
            return false;
        }
    }

    // Update free placeholder span list before mapping
    free_spans_.erase(free_spans_.begin() + static_cast<std::ptrdiff_t>(found_idx));
    std::size_t insert_pos = found_idx;
    if (target_ofs > span.offset) {
        free_spans_.insert(free_spans_.begin() + static_cast<std::ptrdiff_t>(insert_pos++),
                           Span{span.offset, target_ofs - span.offset});
    }
    if (tgt_end < span_end) {
        free_spans_.insert(free_spans_.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                           Span{tgt_end, span_end - tgt_end});
    }

    PVOID view = api.map_view_of_file3(
        static_cast<HANDLE>(section_handle),
        GetCurrentProcess(),
        base_ + target_ofs,
        0ULL,
        static_cast<SIZE_T>(target_len),
        kMemReplacePlaceholder,
        PAGE_READWRITE,
        nullptr,
        0u);

    if (view == nullptr) {
        // Re-record unmapped placeholder so shutdown() frees it cleanly without leaking
        free_spans_.insert(free_spans_.begin() + static_cast<std::ptrdiff_t>(
                               (target_ofs > span.offset) ? (found_idx + 1u) : found_idx),
                           Span{target_ofs, target_len});
        return false;
    }

    mapped_views_.push_back(view);
    return true;
#else
    const int fd = *static_cast<int*>(section_handle);
    void* view = mmap(base_ + target_ofs, static_cast<std::size_t>(target_len),
                      PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    if (view == MAP_FAILED) {
        return false;
    }
    mapped_views_.push_back(view);
    return true;
#endif
}

bool FastMemArena::init() noexcept {
    if (base_ != nullptr) {
        return true;
    }

    mmio_.reset_default_regs();

#if defined(_WIN32)
    const Win32PlaceholderApi api = resolve_placeholder_api();
    if (api.virtual_alloc2 == nullptr || api.map_view_of_file3 == nullptr) {
        return false;
    }

    PVOID reserved = api.virtual_alloc2(
        GetCurrentProcess(),
        nullptr,
        static_cast<SIZE_T>(kFastMemArenaBytes),
        MEM_RESERVE | kMemReservePlaceholder,
        PAGE_NOACCESS,
        nullptr,
        0u);
    if (reserved == nullptr) {
        return false;
    }

    base_ = static_cast<uint8_t*>(reserved);
    free_spans_.clear();
    mapped_views_.clear();
    free_spans_.push_back(Span{0ULL, kFastMemArenaBytes});

    rdram_section_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0u, kFastMemRdramBytes, nullptr);
    spram_section_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0u, kFastMemScratchpadView, nullptr);
    vumem_section_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0u, kFastMemVuMemBytes, nullptr);
    if (rdram_section_ == nullptr || spram_section_ == nullptr || vumem_section_ == nullptr) {
        shutdown();
        return false;
    }

    // 1. Map 32 MiB RDRAM at 5 guest segments
    for (uint32_t ofs : kRdramMirrorOffsets) {
        if (!map_section_at_offset(rdram_section_, ofs, kFastMemRdramBytes)) {
            shutdown();
            return false;
        }
    }

    // 2. Map 16 KiB Scratchpad (inside 64 KiB section) at 2 guest segments + 48 KiB PAGE_NOACCESS guard
    for (uint32_t ofs : kScratchpadMirrorOffsets) {
        if (!map_section_at_offset(spram_section_, ofs, kFastMemScratchpadView)) {
            shutdown();
            return false;
        }
        DWORD old_prot = 0;
        if (!VirtualProtect(base_ + ofs + kFastMemScratchpadActive,
                            kFastMemScratchpadView - kFastMemScratchpadActive,
                            PAGE_NOACCESS, &old_prot)) {
            shutdown();
            return false;
        }
    }

    // 3. Map 64 KiB VU0+VU1 memory at 3 guest segments
    for (uint32_t ofs : kVuMemMirrorOffsets) {
        if (!map_section_at_offset(vumem_section_, ofs, kFastMemVuMemBytes)) {
            shutdown();
            return false;
        }
    }

    // Zero physical memory backing
    std::memset(rdram_ptr(), 0, kFastMemRdramBytes);
    std::memset(scratchpad_ptr(), 0, kFastMemScratchpadActive);
    std::memset(vu_mem_ptr(), 0, kFastMemVuMemBytes);
    return true;

#else
    void* reserved = mmap(nullptr, static_cast<std::size_t>(kFastMemArenaBytes),
                          PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (reserved == MAP_FAILED) {
        return false;
    }
    base_ = static_cast<uint8_t*>(reserved);
    mapped_views_.clear();

    auto create_memfd = [](const char* name, std::size_t bytes) noexcept -> int {
#if defined(__linux__) && defined(SYS_memfd_create)
        int fd = static_cast<int>(syscall(SYS_memfd_create, name, 0u));
#else
        (void)name;
        int fd = -1;
#endif
        if (fd < 0) return -1;
        if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
            close(fd);
            return -1;
        }
        return fd;
    };

    rdram_fd_ = create_memfd("ps2_rdram", kFastMemRdramBytes);
    spram_fd_ = create_memfd("ps2_spram", kFastMemScratchpadView);
    vumem_fd_ = create_memfd("ps2_vumem", kFastMemVuMemBytes);
    if (rdram_fd_ < 0 || spram_fd_ < 0 || vumem_fd_ < 0) {
        shutdown();
        return false;
    }

    for (uint32_t ofs : kRdramMirrorOffsets) {
        if (!map_section_at_offset(&rdram_fd_, ofs, kFastMemRdramBytes)) {
            shutdown();
            return false;
        }
    }
    for (uint32_t ofs : kScratchpadMirrorOffsets) {
        if (!map_section_at_offset(&spram_fd_, ofs, kFastMemScratchpadView)) {
            shutdown();
            return false;
        }
        if (mprotect(base_ + ofs + kFastMemScratchpadActive,
                     kFastMemScratchpadView - kFastMemScratchpadActive, PROT_NONE) != 0) {
            shutdown();
            return false;
        }
    }
    for (uint32_t ofs : kVuMemMirrorOffsets) {
        if (!map_section_at_offset(&vumem_fd_, ofs, kFastMemVuMemBytes)) {
            shutdown();
            return false;
        }
    }

    std::memset(rdram_ptr(), 0, kFastMemRdramBytes);
    std::memset(scratchpad_ptr(), 0, kFastMemScratchpadActive);
    std::memset(vu_mem_ptr(), 0, kFastMemVuMemBytes);
    return true;
#endif
}

void FastMemArena::shutdown() noexcept {
    (void)enable_fault_trap(false);
    set_guard_fault_handler(nullptr, nullptr);

#if defined(_WIN32)
    for (void* view : mapped_views_) {
        if (view != nullptr) {
            UnmapViewOfFile(view);
        }
    }
    mapped_views_.clear();

    if (base_ != nullptr) {
        for (const Span& s : free_spans_) {
            VirtualFree(base_ + s.offset, 0u, MEM_RELEASE);
        }
    }
    free_spans_.clear();

    if (rdram_section_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(rdram_section_));
        rdram_section_ = nullptr;
    }
    if (spram_section_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(spram_section_));
        spram_section_ = nullptr;
    }
    if (vumem_section_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(vumem_section_));
        vumem_section_ = nullptr;
    }
    base_ = nullptr;
#else
    if (base_ != nullptr) {
        munmap(base_, static_cast<std::size_t>(kFastMemArenaBytes));
        base_ = nullptr;
    }
    mapped_views_.clear();
    free_spans_.clear();
    if (rdram_fd_ >= 0) { close(rdram_fd_); rdram_fd_ = -1; }
    if (spram_fd_ >= 0) { close(spram_fd_); spram_fd_ = -1; }
    if (vumem_fd_ >= 0) { close(vumem_fd_); vumem_fd_ = -1; }
#endif
}

bool FastMemArena::enable_fault_trap(bool enable) noexcept {
    if (enable == fault_trap_registered_) {
        return true;
    }

    if (enable) {
        if (base_ == nullptr) return false;
        bool inserted = false;
        for (std::size_t i = 0u; i < kMaxActiveArenas; ++i) {
            FastMemArena* expected = nullptr;
            if (g_active_arenas[i].compare_exchange_strong(expected, this, std::memory_order_acq_rel)) {
                inserted = true;
                break;
            }
        }
        if (!inserted) return false;

        if (g_fault_trap_refcount.fetch_add(1u, std::memory_order_acq_rel) == 0u) {
#if defined(_WIN32)
            PVOID h = AddVectoredExceptionHandler(1u, &fastmem_veh_handler);
            g_veh_handle.store(h, std::memory_order_release);
            if (h == nullptr) {
                g_fault_trap_refcount.fetch_sub(1u, std::memory_order_acq_rel);
                for (std::size_t i = 0u; i < kMaxActiveArenas; ++i) {
                    FastMemArena* cur = this;
                    g_active_arenas[i].compare_exchange_strong(cur, nullptr, std::memory_order_acq_rel);
                }
                return false;
            }
#else
            struct sigaction sa{};
            sa.sa_sigaction = &fastmem_sigsegv_handler;
            sigemptyset(&sa.sa_mask);
            sa.sa_flags = SA_SIGINFO;
            sigaction(SIGSEGV, &sa, &g_prev_sigsegv);
#endif
        }
        fault_trap_registered_ = true;
        return true;
    }

    // Disable: remove from registry first
    for (std::size_t i = 0u; i < kMaxActiveArenas; ++i) {
        FastMemArena* cur = this;
        g_active_arenas[i].compare_exchange_strong(cur, nullptr, std::memory_order_acq_rel);
    }
    fault_trap_registered_ = false;

    if (g_fault_trap_refcount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
#if defined(_WIN32)
        PVOID h = g_veh_handle.exchange(nullptr, std::memory_order_acq_rel);
        if (h != nullptr) {
            RemoveVectoredExceptionHandler(h);
        }
#else
        sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
#endif
    }
    return true;
}

bool FastMemArena::handle_access_violation(uint64_t fault_va, bool is_write, void* os_context_opaque) noexcept {
    if (base_ == nullptr || os_context_opaque == nullptr) return false;
    const uint64_t base_va = reinterpret_cast<uintptr_t>(base_);
    if (fault_va < base_va || (fault_va - base_va) >= kFastMemArenaBytes) return false;

    const uint32_t guest_addr = static_cast<uint32_t>(fault_va - base_va);

#if defined(_WIN32)
    auto* ctx = static_cast<CONTEXT*>(os_context_opaque);
    const auto* rip_ptr = reinterpret_cast<const uint8_t*>(ctx->Rip);
    DecodedX86MemOp op{};
    const bool decoded = decode_x86_64_mem_insn(rip_ptr, 15u, op);

    if (MmioBus::is_mmio_guest_addr(guest_addr)) {
        if (!decoded) return false;
        veh_mmio_traps_.fetch_add(1u, std::memory_order_relaxed);

        if (op.is_xmm) {
            M128A* xmm_regs = &ctx->Xmm0;
            M128A& xreg     = xmm_regs[op.reg_index];
            if (op.is_write) {
                if (op.width_bytes == 16u) {
                    const __m128i v = _mm_set_epi64x(static_cast<long long>(xreg.High),
                                                     static_cast<long long>(xreg.Low));
                    mmio_.write128(guest_addr, v);
                } else {
                    mmio_.write_sized(guest_addr, xreg.Low, op.width_bytes);
                }
            } else {
                if (op.width_bytes == 16u) {
                    const __m128i v = mmio_.read128(guest_addr);
                    alignas(16) uint64_t lanes[2]{};
                    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), v);
                    xreg.Low  = lanes[0];
                    xreg.High = static_cast<LONGLONG>(lanes[1]);
                } else {
                    xreg.Low  = mmio_.read_sized(guest_addr, op.width_bytes);
                    xreg.High = 0;
                }
            }
        } else {
            if (op.is_write) {
                uint64_t write_val = 0u;
                if (op.is_imm_store) {
                    write_val = op.imm_value;
                } else {
                    DWORD64* gpr = win64_gpr_ptr(ctx, op.reg_index);
                    if (gpr == nullptr) return false;
                    write_val = op.high_byte_reg ? ((*gpr >> 8u) & 0xFFULL) : *gpr;
                }
                mmio_.write_sized(guest_addr, write_val, op.width_bytes);
            } else {
                DWORD64* gpr = win64_gpr_ptr(ctx, op.reg_index);
                if (gpr == nullptr) return false;
                const uint64_t loaded = mmio_.read_sized(guest_addr, op.width_bytes);
                apply_loaded_value_to_gpr(*gpr, op, loaded);
            }
        }

        ctx->Rip += op.insn_len;
        return true;
    }

    // Non-MMIO guard fault (e.g., Scratchpad trailing 48 KiB guard or unmapped VA)
    veh_guard_traps_.fetch_add(1u, std::memory_order_relaxed);
    const GuardFaultCallback cb = guard_fault_cb_.load(std::memory_order_acquire);
    if (cb != nullptr) {
        const GuardFaultInfo info{guest_addr, fault_va, is_write,
                                  decoded ? op.insn_len : static_cast<uint8_t>(0u)};
        if (cb(info, guard_fault_user_.load(std::memory_order_acquire)) && decoded && op.insn_len > 0u) {
            if (!op.is_write && !op.is_xmm) {
                DWORD64* gpr = win64_gpr_ptr(ctx, op.reg_index);
                if (gpr != nullptr) {
                    apply_loaded_value_to_gpr(*gpr, op, 0u);
                }
            }
            ctx->Rip += op.insn_len;
            return true;
        }
    }
    return false;
#else
    auto* uc            = static_cast<ucontext_t*>(os_context_opaque);
    const auto* rip_ptr = reinterpret_cast<const uint8_t*>(uc->uc_mcontext.gregs[REG_RIP]);
    DecodedX86MemOp op{};
    const bool decoded = decode_x86_64_mem_insn(rip_ptr, 15u, op);

    auto posix_gpr_ptr = [&](uint8_t idx) noexcept -> greg_t* {
        switch (idx) {
            case 0u:  return &uc->uc_mcontext.gregs[REG_RAX];
            case 1u:  return &uc->uc_mcontext.gregs[REG_RCX];
            case 2u:  return &uc->uc_mcontext.gregs[REG_RDX];
            case 3u:  return &uc->uc_mcontext.gregs[REG_RBX];
            case 4u:  return &uc->uc_mcontext.gregs[REG_RSP];
            case 5u:  return &uc->uc_mcontext.gregs[REG_RBP];
            case 6u:  return &uc->uc_mcontext.gregs[REG_RSI];
            case 7u:  return &uc->uc_mcontext.gregs[REG_RDI];
            case 8u:  return &uc->uc_mcontext.gregs[REG_R8];
            case 9u:  return &uc->uc_mcontext.gregs[REG_R9];
            case 10u: return &uc->uc_mcontext.gregs[REG_R10];
            case 11u: return &uc->uc_mcontext.gregs[REG_R11];
            case 12u: return &uc->uc_mcontext.gregs[REG_R12];
            case 13u: return &uc->uc_mcontext.gregs[REG_R13];
            case 14u: return &uc->uc_mcontext.gregs[REG_R14];
            case 15u: return &uc->uc_mcontext.gregs[REG_R15];
            default:  return nullptr;
        }
    };

    if (MmioBus::is_mmio_guest_addr(guest_addr)) {
        if (!decoded || op.is_xmm) return false;
        veh_mmio_traps_.fetch_add(1u, std::memory_order_relaxed);
        if (op.is_write) {
            uint64_t val = op.imm_value;
            if (!op.is_imm_store) {
                greg_t* g = posix_gpr_ptr(op.reg_index);
                if (g == nullptr) return false;
                val = op.high_byte_reg ? ((static_cast<uint64_t>(*g) >> 8u) & 0xFFULL)
                                       : static_cast<uint64_t>(*g);
            }
            mmio_.write_sized(guest_addr, val, op.width_bytes);
        } else {
            greg_t* g = posix_gpr_ptr(op.reg_index);
            if (g == nullptr) return false;
            const uint64_t loaded = mmio_.read_sized(guest_addr, op.width_bytes);
            uint64_t cur = static_cast<uint64_t>(*g);
            if (op.high_byte_reg) {
                cur = (cur & ~0xFF00ULL) | ((loaded & 0xFFULL) << 8u);
            } else {
                uint64_t v = loaded;
                if (op.sign_extend) {
                    if (op.width_bytes == 1u) v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(loaded)));
                    else if (op.width_bytes == 2u) v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(loaded)));
                    else if (op.width_bytes == 4u) v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(loaded)));
                }
                if (op.dest_width == 1u) cur = (cur & ~0xFFULL) | (v & 0xFFULL);
                else if (op.dest_width == 2u) cur = (cur & ~0xFFFFULL) | (v & 0xFFFFULL);
                else if (op.dest_width == 4u) cur = v & 0xFFFFFFFFULL;
                else cur = v;
            }
            *g = static_cast<greg_t>(cur);
        }
        uc->uc_mcontext.gregs[REG_RIP] += op.insn_len;
        return true;
    }

    veh_guard_traps_.fetch_add(1u, std::memory_order_relaxed);
    const GuardFaultCallback cb = guard_fault_cb_.load(std::memory_order_acquire);
    if (cb != nullptr) {
        const GuardFaultInfo info{guest_addr, fault_va, is_write,
                                  decoded ? op.insn_len : static_cast<uint8_t>(0u)};
        if (cb(info, guard_fault_user_.load(std::memory_order_acquire)) && decoded && op.insn_len > 0u) {
            uc->uc_mcontext.gregs[REG_RIP] += op.insn_len;
            return true;
        }
    }
    return false;
#endif
}

} // namespace ps2::ee
