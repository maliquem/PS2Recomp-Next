// src/iop_hle/r3000a_mini_jit.cpp
#include "iop_hle/r3000a_mini_jit.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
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

namespace ps2::iop {

namespace {

inline constexpr uint32_t kIopPhysMask = 0x1FFFFFFFu;

[[nodiscard]] inline uint32_t op_of(uint32_t insn) noexcept { return insn >> 26u; }
[[nodiscard]] inline uint32_t rs_of(uint32_t insn) noexcept { return (insn >> 21u) & 31u; }
[[nodiscard]] inline uint32_t rt_of(uint32_t insn) noexcept { return (insn >> 16u) & 31u; }
[[nodiscard]] inline uint32_t rd_of(uint32_t insn) noexcept { return (insn >> 11u) & 31u; }
[[nodiscard]] inline uint32_t sh_of(uint32_t insn) noexcept { return (insn >> 6u) & 31u; }
[[nodiscard]] inline uint32_t fn_of(uint32_t insn) noexcept { return insn & 63u; }
[[nodiscard]] inline uint32_t u16_of(uint32_t insn) noexcept { return insn & 0xFFFFu; }
[[nodiscard]] inline int32_t  s16_of(uint32_t insn) noexcept { return static_cast<int16_t>(insn & 0xFFFFu); }

// Safe MIPS I signed DIV / unsigned DIVU (zero risk of x86 #DE fault)
inline void mips_div(R3000aState& s, uint32_t rs_val, uint32_t rt_val) noexcept {
    const int32_t n = static_cast<int32_t>(rs_val);
    const int32_t d = static_cast<int32_t>(rt_val);
    if (d == 0) {
        s.lo = (n >= 0) ? 0xFFFFFFFFu : 1u;
        s.hi = static_cast<uint32_t>(n);
    } else if (n == std::numeric_limits<int32_t>::min() && d == -1) {
        s.lo = 0x80000000u;
        s.hi = 0u;
    } else {
        s.lo = static_cast<uint32_t>(n / d);
        s.hi = static_cast<uint32_t>(n % d);
    }
}

inline void mips_divu(R3000aState& s, uint32_t rs_val, uint32_t rt_val) noexcept {
    if (rt_val == 0u) {
        s.lo = 0xFFFFFFFFu;
        s.hi = rs_val;
    } else {
        s.lo = rs_val / rt_val;
        s.hi = rs_val % rt_val;
    }
}

// Little-endian MIPS I unaligned load/store helpers
[[nodiscard]] inline uint32_t mips_lwl(IopCore& core, uint32_t addr, uint32_t merge_val) noexcept {
    const uint32_t word = core.read32(addr & ~3u);
    switch (addr & 3u) {
        case 0u: return (merge_val & 0x00FFFFFFu) | (word << 24u);
        case 1u: return (merge_val & 0x0000FFFFu) | (word << 16u);
        case 2u: return (merge_val & 0x000000FFu) | (word << 8u);
        default: return word;
    }
}

[[nodiscard]] inline uint32_t mips_lwr(IopCore& core, uint32_t addr, uint32_t merge_val) noexcept {
    const uint32_t word = core.read32(addr & ~3u);
    switch (addr & 3u) {
        case 0u: return word;
        case 1u: return (merge_val & 0xFF000000u) | (word >> 8u);
        case 2u: return (merge_val & 0xFFFF0000u) | (word >> 16u);
        default: return (merge_val & 0xFFFFFF00u) | (word >> 24u);
    }
}

inline void mips_swl(IopCore& core, uint32_t addr, uint32_t val) noexcept {
    const uint32_t aligned = addr & ~3u;
    const uint32_t word    = core.read32(aligned);
    uint32_t out = val;
    switch (addr & 3u) {
        case 0u: out = (word & 0xFFFFFF00u) | (val >> 24u); break;
        case 1u: out = (word & 0xFFFF0000u) | (val >> 16u); break;
        case 2u: out = (word & 0xFF000000u) | (val >> 8u);  break;
        default: out = val; break;
    }
    core.write32(aligned, out);
}

inline void mips_swr(IopCore& core, uint32_t addr, uint32_t val) noexcept {
    const uint32_t aligned = addr & ~3u;
    const uint32_t word    = core.read32(aligned);
    uint32_t out = val;
    switch (addr & 3u) {
        case 0u: out = val; break;
        case 1u: out = (word & 0x000000FFu) | (val << 8u);  break;
        case 2u: out = (word & 0x0000FFFFu) | (val << 16u); break;
        default: out = (word & 0x00FFFFFFu) | (val << 24u); break;
    }
    core.write32(aligned, out);
}

[[nodiscard]] inline bool is_branch_or_jump(uint32_t insn) noexcept {
    const uint32_t op = op_of(insn);
    if (op == 0x00u) {
        const uint32_t fn = fn_of(insn);
        return fn == 0x08u || fn == 0x09u; // JR / JALR
    }
    return op >= 0x01u && op <= 0x07u; // REGIMM, J, JAL, BEQ, BNE, BLEZ, BGTZ
}

[[nodiscard]] inline bool is_jit_supported_insn(uint32_t insn) noexcept {
    const uint32_t op = op_of(insn);
    switch (op) {
        case 0x00u: {
            switch (fn_of(insn)) {
                case 0x00u: case 0x02u: case 0x03u: case 0x04u: case 0x06u: case 0x07u:
                case 0x08u: case 0x09u:
                case 0x10u: case 0x11u: case 0x12u: case 0x13u:
                case 0x18u: case 0x19u: case 0x1Au: case 0x1Bu:
                case 0x20u: case 0x21u: case 0x22u: case 0x23u:
                case 0x24u: case 0x25u: case 0x26u: case 0x27u:
                case 0x2Au: case 0x2Bu:
                    return true;
                default:
                    return false; // SYSCALL, BREAK, unknown -> interpreter
            }
        }
        case 0x01u: case 0x02u: case 0x03u: case 0x04u: case 0x05u: case 0x06u: case 0x07u:
        case 0x08u: case 0x09u: case 0x0Au: case 0x0Bu: case 0x0Cu: case 0x0Du: case 0x0Eu: case 0x0Fu:
        case 0x20u: case 0x21u: case 0x22u: case 0x23u: case 0x24u: case 0x25u: case 0x26u:
        case 0x28u: case 0x29u: case 0x2Au: case 0x2Bu: case 0x2Eu:
            return true;
        case 0x10u: {
            const uint32_t rs = rs_of(insn);
            return rs == 0x00u || rs == 0x04u; // MFC0 / MTC0 (RFE handled in interpreter)
        }
        default:
            return false;
    }
}

// ============================================================================
// C++ Slow-Path Helpers Invoked by x86-64 JIT (Win64 ABI)
// ============================================================================
uint32_t jit_helper_read8_s(IopCore* core, uint32_t addr) noexcept {
    return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(core->read8(addr))));
}
uint32_t jit_helper_read8_u(IopCore* core, uint32_t addr) noexcept {
    return static_cast<uint32_t>(core->read8(addr));
}
uint32_t jit_helper_read16_s(IopCore* core, uint32_t addr) noexcept {
    return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(core->read16(addr))));
}
uint32_t jit_helper_read16_u(IopCore* core, uint32_t addr) noexcept {
    return static_cast<uint32_t>(core->read16(addr));
}
uint32_t jit_helper_read32(IopCore* core, uint32_t addr) noexcept {
    return core->read32(addr);
}
void jit_helper_write8(IopCore* core, uint32_t addr, uint32_t val) noexcept {
    core->write8(addr, static_cast<uint8_t>(val & 0xFFu));
}
void jit_helper_write16(IopCore* core, uint32_t addr, uint32_t val) noexcept {
    core->write16(addr, static_cast<uint16_t>(val & 0xFFFFu));
}
void jit_helper_write32(IopCore* core, uint32_t addr, uint32_t val) noexcept {
    core->write32(addr, val);
}
uint32_t jit_helper_lwl(IopCore* core, uint32_t addr, uint32_t merge_val) noexcept {
    return mips_lwl(*core, addr, merge_val);
}
uint32_t jit_helper_lwr(IopCore* core, uint32_t addr, uint32_t merge_val) noexcept {
    return mips_lwr(*core, addr, merge_val);
}
void jit_helper_swl(IopCore* core, uint32_t addr, uint32_t val) noexcept {
    mips_swl(*core, addr, val);
}
void jit_helper_swr(IopCore* core, uint32_t addr, uint32_t val) noexcept {
    mips_swr(*core, addr, val);
}
void jit_helper_div(R3000aState* state, uint32_t rs_val, uint32_t rt_val) noexcept {
    mips_div(*state, rs_val, rt_val);
}
void jit_helper_divu(R3000aState* state, uint32_t rs_val, uint32_t rt_val) noexcept {
    mips_divu(*state, rs_val, rt_val);
}

#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
// ============================================================================
// Minimal, Verified Win64 x86-64 Machine-Code Assembler
// ============================================================================
class X64Asm {
public:
    static constexpr uint8_t RAX = 0u, RCX = 1u, RDX = 2u, RBX = 3u, RSP = 4u, RBP = 5u, RSI = 6u, RDI = 7u;
    static constexpr uint8_t R8  = 8u, R9  = 9u, R10 = 10u, R11 = 11u, R12 = 12u, R13 = 13u, R14 = 14u, R15 = 15u;

    static constexpr uint8_t CC_B  = 0x2u; // unsigned <
    static constexpr uint8_t CC_AE = 0x3u; // unsigned >=
    static constexpr uint8_t CC_E  = 0x4u; // ==
    static constexpr uint8_t CC_NE = 0x5u; // !=
    static constexpr uint8_t CC_L  = 0xCu; // signed <
    static constexpr uint8_t CC_GE = 0xDu; // signed >=
    static constexpr uint8_t CC_LE = 0xEu; // signed <=
    static constexpr uint8_t CC_G  = 0xFu; // signed >

    X64Asm(uint8_t* buf, std::size_t cap) noexcept : buf_(buf), cap_(cap) {}

    [[nodiscard]] bool overflowed() const noexcept { return overflow_; }
    [[nodiscard]] std::size_t size() const noexcept { return pos_; }

    inline void u8(uint8_t b) noexcept {
        if (pos_ < cap_) buf_[pos_++] = b;
        else overflow_ = true;
    }

    inline void u32(uint32_t v) noexcept {
        if (pos_ + 4u <= cap_) {
            std::memcpy(buf_ + pos_, &v, 4u);
            pos_ += 4u;
        } else {
            overflow_ = true;
        }
    }

    inline void u64(uint64_t v) noexcept {
        if (pos_ + 8u <= cap_) {
            std::memcpy(buf_ + pos_, &v, 8u);
            pos_ += 8u;
        } else {
            overflow_ = true;
        }
    }

    inline void rex(bool w, uint8_t r, uint8_t x, uint8_t b, bool force = false) noexcept {
        const uint8_t v = static_cast<uint8_t>(
            0x40u | (w ? 8u : 0u) | ((r & 8u) ? 4u : 0u) | ((x & 8u) ? 2u : 0u) | ((b & 8u) ? 1u : 0u));
        if (force || v != 0x40u) u8(v);
    }

    [[nodiscard]] static constexpr uint8_t modrm(uint8_t mod, uint8_t reg, uint8_t rm) noexcept {
        return static_cast<uint8_t>((mod << 6u) | ((reg & 7u) << 3u) | (rm & 7u));
    }

    [[nodiscard]] static constexpr uint8_t sib(uint8_t scale, uint8_t idx, uint8_t base) noexcept {
        return static_cast<uint8_t>((scale << 6u) | ((idx & 7u) << 3u) | (base & 7u));
    }

    inline void mem_disp(uint8_t reg, uint8_t base, int32_t disp) noexcept {
        const uint8_t b3 = base & 7u;
        if (disp == 0 && b3 != 5u) {
            u8(modrm(0u, reg, base));
            if (b3 == 4u) u8(0x24u);
        } else if (disp >= -128 && disp <= 127) {
            u8(modrm(1u, reg, base));
            if (b3 == 4u) u8(0x24u);
            u8(static_cast<uint8_t>(static_cast<int8_t>(disp)));
        } else {
            u8(modrm(2u, reg, base));
            if (b3 == 4u) u8(0x24u);
            u32(static_cast<uint32_t>(disp));
        }
    }

    inline void mem_sib(uint8_t reg, uint8_t base, uint8_t idx, uint8_t scale_log2) noexcept {
        if ((base & 7u) == 5u) {
            u8(modrm(1u, reg, 4u));
            u8(sib(scale_log2, idx, base));
            u8(0x00u);
        } else {
            u8(modrm(0u, reg, 4u));
            u8(sib(scale_log2, idx, base));
        }
    }

    inline void push_r64(uint8_t r) noexcept {
        if (r >= 8u) u8(0x41u);
        u8(static_cast<uint8_t>(0x50u + (r & 7u)));
    }
    inline void pop_r64(uint8_t r) noexcept {
        if (r >= 8u) u8(0x41u);
        u8(static_cast<uint8_t>(0x58u + (r & 7u)));
    }
    inline void sub_rsp_imm8(uint8_t imm) noexcept { u8(0x48u); u8(0x83u); u8(0xECu); u8(imm); }
    inline void add_rsp_imm8(uint8_t imm) noexcept { u8(0x48u); u8(0x83u); u8(0xC4u); u8(imm); }
    inline void ret() noexcept { u8(0xC3u); }

    inline void mov_r64_r64(uint8_t dst, uint8_t src) noexcept {
        rex(true, src, 0u, dst); u8(0x89u); u8(modrm(3u, src, dst));
    }
    inline void mov_r32_r32(uint8_t dst, uint8_t src) noexcept {
        rex(false, src, 0u, dst); u8(0x89u); u8(modrm(3u, src, dst));
    }
    inline void mov_r32_imm32(uint8_t dst, uint32_t imm) noexcept {
        rex(false, 0u, 0u, dst); u8(static_cast<uint8_t>(0xB8u + (dst & 7u))); u32(imm);
    }
    inline void mov_r64_imm64(uint8_t dst, uint64_t imm) noexcept {
        rex(true, 0u, 0u, dst); u8(static_cast<uint8_t>(0xB8u + (dst & 7u))); u64(imm);
    }
    inline void lea_r64_disp(uint8_t dst, uint8_t base, int32_t disp) noexcept {
        rex(true, dst, 0u, base); u8(0x8Du); mem_disp(dst, base, disp);
    }

    inline void mov_r32_mem(uint8_t dst, uint8_t base, int32_t disp) noexcept {
        rex(false, dst, 0u, base); u8(0x8Bu); mem_disp(dst, base, disp);
    }
    inline void mov_r64_mem(uint8_t dst, uint8_t base, int32_t disp) noexcept {
        rex(true, dst, 0u, base); u8(0x8Bu); mem_disp(dst, base, disp);
    }
    inline void mov_mem_r32(uint8_t base, int32_t disp, uint8_t src) noexcept {
        rex(false, src, 0u, base); u8(0x89u); mem_disp(src, base, disp);
    }
    inline void mov_mem_r64(uint8_t base, int32_t disp, uint8_t src) noexcept {
        rex(true, src, 0u, base); u8(0x89u); mem_disp(src, base, disp);
    }
    inline void mov_mem_imm32(uint8_t base, int32_t disp, uint32_t imm) noexcept {
        rex(false, 0u, 0u, base); u8(0xC7u); mem_disp(0u, base, disp); u32(imm);
    }

    // Indexed RAM fast-path loads/stores [base + idx*1]
    inline void mov_r32_sib(uint8_t dst, uint8_t base, uint8_t idx) noexcept {
        rex(false, dst, idx, base); u8(0x8Bu); mem_sib(dst, base, idx, 0u);
    }
    inline void movsx8_r32_sib(uint8_t dst, uint8_t base, uint8_t idx) noexcept {
        rex(false, dst, idx, base); u8(0x0Fu); u8(0xBEu); mem_sib(dst, base, idx, 0u);
    }
    inline void movzx8_r32_sib(uint8_t dst, uint8_t base, uint8_t idx) noexcept {
        rex(false, dst, idx, base); u8(0x0Fu); u8(0xB6u); mem_sib(dst, base, idx, 0u);
    }
    inline void movsx16_r32_sib(uint8_t dst, uint8_t base, uint8_t idx) noexcept {
        rex(false, dst, idx, base); u8(0x0Fu); u8(0xBFu); mem_sib(dst, base, idx, 0u);
    }
    inline void movzx16_r32_sib(uint8_t dst, uint8_t base, uint8_t idx) noexcept {
        rex(false, dst, idx, base); u8(0x0Fu); u8(0xB7u); mem_sib(dst, base, idx, 0u);
    }
    inline void mov_sib_r32(uint8_t base, uint8_t idx, uint8_t src) noexcept {
        rex(false, src, idx, base); u8(0x89u); mem_sib(src, base, idx, 0u);
    }
    inline void mov_sib_r16(uint8_t base, uint8_t idx, uint8_t src) noexcept {
        u8(0x66u); rex(false, src, idx, base); u8(0x89u); mem_sib(src, base, idx, 0u);
    }
    inline void mov_sib_r8(uint8_t base, uint8_t idx, uint8_t src) noexcept {
        rex(false, src, idx, base); u8(0x88u); mem_sib(src, base, idx, 0u);
    }
    inline void inc_mem_sib4(uint8_t base, uint8_t idx) noexcept {
        rex(false, 0u, idx, base); u8(0xFFu); mem_sib(0u, base, idx, 2u);
    }

    // ALU 32-bit
    inline void alu_r32_r32(uint8_t op, uint8_t dst, uint8_t src) noexcept {
        rex(false, src, 0u, dst); u8(op); u8(modrm(3u, src, dst));
    }
    inline void add_r32_r32(uint8_t d, uint8_t s) noexcept { alu_r32_r32(0x01u, d, s); }
    inline void or_r32_r32(uint8_t d, uint8_t s)  noexcept { alu_r32_r32(0x09u, d, s); }
    inline void and_r32_r32(uint8_t d, uint8_t s) noexcept { alu_r32_r32(0x21u, d, s); }
    inline void sub_r32_r32(uint8_t d, uint8_t s) noexcept { alu_r32_r32(0x29u, d, s); }
    inline void xor_r32_r32(uint8_t d, uint8_t s) noexcept { alu_r32_r32(0x31u, d, s); }
    inline void cmp_r32_r32(uint8_t d, uint8_t s) noexcept { alu_r32_r32(0x39u, d, s); }

    inline void alu_r32_imm32(uint8_t ext, uint8_t dst, uint32_t imm) noexcept {
        rex(false, 0u, 0u, dst); u8(0x81u); u8(modrm(3u, ext, dst)); u32(imm);
    }
    inline void add_r32_imm32(uint8_t d, uint32_t imm) noexcept { alu_r32_imm32(0u, d, imm); }
    inline void or_r32_imm32(uint8_t d, uint32_t imm)  noexcept { alu_r32_imm32(1u, d, imm); }
    inline void and_r32_imm32(uint8_t d, uint32_t imm) noexcept { alu_r32_imm32(4u, d, imm); }
    inline void sub_r32_imm32(uint8_t d, uint32_t imm) noexcept { alu_r32_imm32(5u, d, imm); }
    inline void xor_r32_imm32(uint8_t d, uint32_t imm) noexcept { alu_r32_imm32(6u, d, imm); }
    inline void cmp_r32_imm32(uint8_t d, uint32_t imm) noexcept { alu_r32_imm32(7u, d, imm); }

    inline void add_r64_imm32(uint8_t d, int32_t imm) noexcept {
        rex(true, 0u, 0u, d); u8(0x81u); u8(modrm(3u, 0u, d)); u32(static_cast<uint32_t>(imm));
    }
    inline void sub_r64_imm32(uint8_t d, int32_t imm) noexcept {
        rex(true, 0u, 0u, d); u8(0x81u); u8(modrm(3u, 5u, d)); u32(static_cast<uint32_t>(imm));
    }
    inline void sub_r64_r64(uint8_t d, uint8_t s) noexcept {
        rex(true, s, 0u, d); u8(0x29u); u8(modrm(3u, s, d));
    }
    inline void cmp_r64_imm32(uint8_t d, int32_t imm) noexcept {
        rex(true, 0u, 0u, d); u8(0x81u); u8(modrm(3u, 7u, d)); u32(static_cast<uint32_t>(imm));
    }

    inline void not_r32(uint8_t d) noexcept { rex(false, 0u, 0u, d); u8(0xF7u); u8(modrm(3u, 2u, d)); }
    inline void test_r32_r32(uint8_t a, uint8_t b) noexcept { rex(false, b, 0u, a); u8(0x85u); u8(modrm(3u, b, a)); }

    inline void shift_r32_imm8(uint8_t ext, uint8_t d, uint8_t imm) noexcept {
        rex(false, 0u, 0u, d); u8(0xC1u); u8(modrm(3u, ext, d)); u8(imm);
    }
    inline void shl_r32_imm8(uint8_t d, uint8_t imm) noexcept { shift_r32_imm8(4u, d, imm); }
    inline void shr_r32_imm8(uint8_t d, uint8_t imm) noexcept { shift_r32_imm8(5u, d, imm); }
    inline void sar_r32_imm8(uint8_t d, uint8_t imm) noexcept { shift_r32_imm8(7u, d, imm); }

    inline void shift_r32_cl(uint8_t ext, uint8_t d) noexcept {
        rex(false, 0u, 0u, d); u8(0xD3u); u8(modrm(3u, ext, d));
    }
    inline void shl_r32_cl(uint8_t d) noexcept { shift_r32_cl(4u, d); }
    inline void shr_r32_cl(uint8_t d) noexcept { shift_r32_cl(5u, d); }
    inline void sar_r32_cl(uint8_t d) noexcept { shift_r32_cl(7u, d); }

    inline void imul_r32(uint8_t src) noexcept { rex(false, 0u, 0u, src); u8(0xF7u); u8(modrm(3u, 5u, src)); }
    inline void mul_r32(uint8_t src)  noexcept { rex(false, 0u, 0u, src); u8(0xF7u); u8(modrm(3u, 4u, src)); }

    inline void setcc_al_movzx_eax(uint8_t cc) noexcept {
        u8(0x0Fu); u8(static_cast<uint8_t>(0x90u + cc)); u8(0xC0u); // setcc al
        u8(0x0Fu); u8(0xB6u); u8(0xC0u);                            // movzx eax, al
    }
    inline void cmovcc_r32_r32(uint8_t cc, uint8_t dst, uint8_t src) noexcept {
        rex(false, dst, 0u, src); u8(0x0Fu); u8(static_cast<uint8_t>(0x40u + cc)); u8(modrm(3u, dst, src));
    }

    inline std::size_t jcc_rel32_placeholder(uint8_t cc) noexcept {
        u8(0x0Fu); u8(static_cast<uint8_t>(0x80u + cc));
        const std::size_t patch_pos = pos_;
        u32(0u);
        return patch_pos;
    }
    inline std::size_t jmp_rel32_placeholder() noexcept {
        u8(0xE9u);
        const std::size_t patch_pos = pos_;
        u32(0u);
        return patch_pos;
    }
    inline void jcc_rel32_to(uint8_t cc, std::size_t target) noexcept {
        u8(0x0Fu); u8(static_cast<uint8_t>(0x80u + cc));
        const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(target) - static_cast<int64_t>(pos_ + 4u));
        u32(static_cast<uint32_t>(rel));
    }
    inline void patch_rel32(std::size_t patch_pos, std::size_t target) noexcept {
        if (patch_pos + 4u <= cap_) {
            const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(target) - static_cast<int64_t>(patch_pos + 4u));
            const uint32_t u = static_cast<uint32_t>(rel);
            std::memcpy(buf_ + patch_pos, &u, 4u);
        }
    }
    inline void call_rax() noexcept { u8(0xFFu); u8(0xD0u); }

private:
    uint8_t*    buf_      = nullptr;
    std::size_t cap_      = 0u;
    std::size_t pos_      = 0u;
    bool        overflow_ = false;
};
#endif // _WIN32 && x86_64

} // namespace

// ============================================================================
// R3000aMiniJit Lifetime & Cache Management
// ============================================================================
R3000aMiniJit::R3000aMiniJit(JitMode mode) : mode_(mode) {
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
    void* mem = VirtualAlloc(nullptr, kCodeBufferBytes, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    if (mem != nullptr) {
        code_buf_ = static_cast<uint8_t*>(mem);
        code_cap_ = kCodeBufferBytes;
    }
#endif
}

R3000aMiniJit::~R3000aMiniJit() {
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
    if (code_buf_ != nullptr) {
        VirtualFree(code_buf_, 0u, MEM_RELEASE);
        code_buf_ = nullptr;
    }
#endif
}

void R3000aMiniJit::flush_cache() noexcept {
    code_used_ = 0u;
    for (auto& p : pages_) {
        if (p) {
            for (auto& e : p->entries) {
                e = BlockEntry{};
            }
        }
    }
    ++stats_.cache_flushes;
}

void R3000aMiniJit::add_resolved_code_hook(uint32_t phys_pc, ResolvedIopCodeHook hook) {
    const uint32_t aligned = phys_pc & IopCore::kRamMask & ~3u;
    if (aligned >= IopCore::kRamSize || !hook.fn) return;
    hook.phys_pc = aligned;
    code_hooks_[aligned].push_back(std::move(hook));
    hooked_page_mask_[aligned >> 12u] = 1u;
    flush_cache();
}

void R3000aMiniJit::clear_code_hooks() noexcept {
    code_hooks_.clear();
    hooked_page_mask_.fill(0u);
    flush_cache();
}

bool R3000aMiniJit::has_code_hook_at(uint32_t phys_pc) const noexcept {
    const uint32_t aligned = phys_pc & kIopPhysMask;
    if (aligned >= IopCore::kRamSize || (aligned & 3u) != 0u) return false;
    if (hooked_page_mask_[aligned >> 12u] == 0u) return false;
    return code_hooks_.find(aligned) != code_hooks_.end();
}

bool R3000aMiniJit::try_fire_code_hook(R3000aState& s) noexcept {
    if (s.in_branch_delay != 0u) return false;
    const uint32_t phys_pc = s.pc & kIopPhysMask;
    if (phys_pc >= IopCore::kRamSize || (phys_pc & 3u) != 0u) return false;
    if (hooked_page_mask_[phys_pc >> 12u] == 0u) [[likely]] return false;

    const auto it = code_hooks_.find(phys_pc);
    if (it == code_hooks_.end() || it->second.empty()) return false;

    // Materialize pending R3000A load-delay slot so hooks observe exact architectural GPRs
    if (s.load_delay_reg != 0u) {
        s.gpr[s.load_delay_reg] = s.load_delay_val;
        s.load_delay_reg        = 0u;
        s.gpr[0]                = 0u;
    }

    const uint32_t orig_pc = s.pc;
    for (const ResolvedIopCodeHook& h : it->second) {
        if (!h.fn) continue;
        IopCodeHookContext hctx{};
        hctx.iop         = h.iop;
        hctx.gpr         = s.gpr;
        hctx.pc          = s.pc;
        hctx.module_base = h.module_base;
        hctx.module_hash = h.module_hash;
        h.fn(hctx);
        s.gpr[0] = 0u;
        if (hctx.pc != orig_pc) {
            s.pc              = hctx.pc;
            s.next_pc         = hctx.pc + 4u;
            s.in_branch_delay = 0u;
            s.load_delay_reg  = 0u;
            return true; // Hook redirected PC: skip original instruction
        }
    }
    return false;
}

R3000aMiniJit::BlockEntry* R3000aMiniJit::get_or_alloc_entry(uint32_t phys_pc) {
    if (phys_pc >= IopCore::kRamSize) return nullptr;
    const uint32_t page_idx = phys_pc >> 12u;
    const uint32_t slot_idx = (phys_pc & 0xFFFu) >> 2u;
    auto& pg = pages_[page_idx];
    if (!pg) {
        pg = std::make_unique<BlockPage>();
    }
    return &pg->entries[slot_idx];
}

// ============================================================================
// Deterministic Reference MIPS I Interpreter (Exact Load-Delay & Branch-Delay)
// ============================================================================
uint32_t R3000aMiniJit::step_interpreter(IopCore& core, R3000aState& s) noexcept {
    if (s.halted) return 0u;

    const uint32_t cur_pc   = s.pc;
    const uint32_t phys_pc  = cur_pc & kIopPhysMask;

    // O(1) page-masked module code hook check (fires before instruction; honors ctx.pc redirect!)
    if (try_fire_code_hook(s)) {
        ++s.total_cycles;
        ++stats_.interpreter_insns;
        return 1u;
    }

    // O(1) pre-linked Sony import/export thunk intercept before executing jr $ra
    if (s.in_branch_delay == 0u) {
        const uint16_t tid = core.lookup_stub_thunk(phys_pc);
        if (tid != 0u) {
            ++stats_.thunk_calls;
            (void)core.dispatch_stub_thunk(tid, s);
            ++s.total_cycles;
            ++stats_.interpreter_insns;
            return 1u;
        }
    }

    const uint32_t insn = core.read32(cur_pc);

    // Save incoming load-delay slot
    const uint32_t prev_ld_reg = s.load_delay_reg;
    const uint32_t prev_ld_val = s.load_delay_val;
    uint32_t next_ld_reg = 0u;
    uint32_t next_ld_val = 0u;
    uint32_t write_reg   = 0u;
    uint32_t write_val   = 0u;

    // Default PC advance
    uint32_t target_pc        = s.next_pc + 4u;
    uint32_t next_delay_state = 0u;
    bool     is_branch        = false;

    const uint32_t op = op_of(insn);
    const uint32_t rs = rs_of(insn);
    const uint32_t rt = rt_of(insn);
    const uint32_t rd = rd_of(insn);
    const uint32_t sh = sh_of(insn);
    const uint32_t fn = fn_of(insn);

    auto read_gpr = [&](uint32_t r) noexcept -> uint32_t {
        return (r == 0u) ? 0u : s.gpr[r];
    };
    auto read_merge_rt = [&](uint32_t r) noexcept -> uint32_t {
        if (r == 0u) return 0u;
        // R3000A forwarding for LWL/LWR targeting the same register as immediately preceding load
        if (prev_ld_reg == r) return prev_ld_val;
        return s.gpr[r];
    };

    switch (op) {
        case 0x00u: { // SPECIAL
            switch (fn) {
                case 0x00u: write_reg = rd; write_val = read_gpr(rt) << sh; break; // SLL
                case 0x02u: write_reg = rd; write_val = read_gpr(rt) >> sh; break; // SRL
                case 0x03u: write_reg = rd; write_val = static_cast<uint32_t>(static_cast<int32_t>(read_gpr(rt)) >> sh); break; // SRA
                case 0x04u: write_reg = rd; write_val = read_gpr(rt) << (read_gpr(rs) & 31u); break; // SLLV
                case 0x06u: write_reg = rd; write_val = read_gpr(rt) >> (read_gpr(rs) & 31u); break; // SRLV
                case 0x07u: write_reg = rd; write_val = static_cast<uint32_t>(static_cast<int32_t>(read_gpr(rt)) >> (read_gpr(rs) & 31u)); break; // SRAV
                case 0x08u: // JR
                    is_branch = true;
                    target_pc = read_gpr(rs);
                    break;
                case 0x09u: // JALR
                    is_branch = true;
                    target_pc = read_gpr(rs);
                    write_reg = rd;
                    write_val = cur_pc + 8u;
                    break;
                case 0x0Cu: // SYSCALL
                case 0x0Du: // BREAK
                    s.cop0_epc   = s.in_branch_delay ? (cur_pc - 4u) : cur_pc;
                    s.cop0_cause = (fn == 0x0Cu) ? (8u << 2u) : (9u << 2u);
                    if (s.in_branch_delay) s.cop0_cause |= 0x80000000u;
                    s.halted = 1u;
                    break;
                case 0x10u: write_reg = rd; write_val = s.hi; break; // MFHI
                case 0x11u: s.hi = read_gpr(rs); break;              // MTHI
                case 0x12u: write_reg = rd; write_val = s.lo; break; // MFLO
                case 0x13u: s.lo = read_gpr(rs); break;              // MTLO
                case 0x18u: { // MULT
                    const int64_t prod = static_cast<int64_t>(static_cast<int32_t>(read_gpr(rs))) *
                                         static_cast<int64_t>(static_cast<int32_t>(read_gpr(rt)));
                    s.lo = static_cast<uint32_t>(static_cast<uint64_t>(prod) & 0xFFFFFFFFULL);
                    s.hi = static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32u);
                    break;
                }
                case 0x19u: { // MULTU
                    const uint64_t prod = static_cast<uint64_t>(read_gpr(rs)) * static_cast<uint64_t>(read_gpr(rt));
                    s.lo = static_cast<uint32_t>(prod & 0xFFFFFFFFULL);
                    s.hi = static_cast<uint32_t>(prod >> 32u);
                    break;
                }
                case 0x1Au: mips_div(s, read_gpr(rs), read_gpr(rt)); break;  // DIV
                case 0x1Bu: mips_divu(s, read_gpr(rs), read_gpr(rt)); break; // DIVU
                case 0x20u: // ADD
                case 0x21u: write_reg = rd; write_val = read_gpr(rs) + read_gpr(rt); break; // ADDU
                case 0x22u: // SUB
                case 0x23u: write_reg = rd; write_val = read_gpr(rs) - read_gpr(rt); break; // SUBU
                case 0x24u: write_reg = rd; write_val = read_gpr(rs) & read_gpr(rt); break; // AND
                case 0x25u: write_reg = rd; write_val = read_gpr(rs) | read_gpr(rt); break; // OR
                case 0x26u: write_reg = rd; write_val = read_gpr(rs) ^ read_gpr(rt); break; // XOR
                case 0x27u: write_reg = rd; write_val = ~(read_gpr(rs) | read_gpr(rt)); break; // NOR
                case 0x2Au: write_reg = rd; write_val = (static_cast<int32_t>(read_gpr(rs)) < static_cast<int32_t>(read_gpr(rt))) ? 1u : 0u; break; // SLT
                case 0x2Bu: write_reg = rd; write_val = (read_gpr(rs) < read_gpr(rt)) ? 1u : 0u; break; // SLTU
                default: break;
            }
            break;
        }
        case 0x01u: { // REGIMM: BLTZ / BGEZ / BLTZAL / BGEZAL
            const int32_t v = static_cast<int32_t>(read_gpr(rs));
            const bool ge   = (rt & 1u) != 0u;
            const bool link = (rt & 0x1Eu) == 0x10u;
            const bool take = ge ? (v >= 0) : (v < 0);
            if (link) {
                write_reg = 31u;
                write_val = cur_pc + 8u;
            }
            is_branch = true;
            target_pc = take ? (cur_pc + 4u + static_cast<uint32_t>(s16_of(insn) << 2)) : (cur_pc + 8u);
            break;
        }
        case 0x02u: // J
            is_branch = true;
            target_pc = ((cur_pc + 4u) & 0xF0000000u) | ((insn & 0x03FFFFFFu) << 2u);
            break;
        case 0x03u: // JAL
            is_branch = true;
            target_pc = ((cur_pc + 4u) & 0xF0000000u) | ((insn & 0x03FFFFFFu) << 2u);
            write_reg = 31u;
            write_val = cur_pc + 8u;
            break;
        case 0x04u: // BEQ
            is_branch = true;
            target_pc = (read_gpr(rs) == read_gpr(rt)) ? (cur_pc + 4u + static_cast<uint32_t>(s16_of(insn) << 2)) : (cur_pc + 8u);
            break;
        case 0x05u: // BNE
            is_branch = true;
            target_pc = (read_gpr(rs) != read_gpr(rt)) ? (cur_pc + 4u + static_cast<uint32_t>(s16_of(insn) << 2)) : (cur_pc + 8u);
            break;
        case 0x06u: // BLEZ
            is_branch = true;
            target_pc = (static_cast<int32_t>(read_gpr(rs)) <= 0) ? (cur_pc + 4u + static_cast<uint32_t>(s16_of(insn) << 2)) : (cur_pc + 8u);
            break;
        case 0x07u: // BGTZ
            is_branch = true;
            target_pc = (static_cast<int32_t>(read_gpr(rs)) > 0) ? (cur_pc + 4u + static_cast<uint32_t>(s16_of(insn) << 2)) : (cur_pc + 8u);
            break;
        case 0x08u: // ADDI
        case 0x09u: write_reg = rt; write_val = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn)); break; // ADDIU
        case 0x0Au: write_reg = rt; write_val = (static_cast<int32_t>(read_gpr(rs)) < s16_of(insn)) ? 1u : 0u; break; // SLTI
        case 0x0Bu: write_reg = rt; write_val = (read_gpr(rs) < static_cast<uint32_t>(s16_of(insn))) ? 1u : 0u; break; // SLTIU
        case 0x0Cu: write_reg = rt; write_val = read_gpr(rs) & u16_of(insn); break; // ANDI
        case 0x0Du: write_reg = rt; write_val = read_gpr(rs) | u16_of(insn); break; // ORI
        case 0x0Eu: write_reg = rt; write_val = read_gpr(rs) ^ u16_of(insn); break; // XORI
        case 0x0Fu: write_reg = rt; write_val = u16_of(insn) << 16u; break;         // LUI
        case 0x10u: { // COP0
            if (rs == 0x00u) { // MFC0 (load-delay on R3000A)
                uint32_t v = 0u;
                if (rd == 12u) v = s.cop0_sr;
                else if (rd == 13u) v = s.cop0_cause;
                else if (rd == 14u) v = s.cop0_epc;
                else if (rd == 15u) v = 0x0000001Fu; // PRId (PS2 IOP R3000A)
                if (rt != 0u) {
                    next_ld_reg = rt;
                    next_ld_val = v;
                }
            } else if (rs == 0x04u) { // MTC0
                const uint32_t v = read_gpr(rt);
                if (rd == 12u) s.cop0_sr = v;
                else if (rd == 13u) s.cop0_cause = (s.cop0_cause & ~0x0300u) | (v & 0x0300u);
                else if (rd == 14u) s.cop0_epc = v;
            } else if (rs == 0x10u && fn == 0x10u) { // RFE
                s.cop0_sr = (s.cop0_sr & ~0x0Fu) | ((s.cop0_sr >> 2u) & 0x0Fu);
            }
            break;
        }
        case 0x20u: { // LB
            const uint32_t addr = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn));
            const uint32_t val  = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(core.read8(addr))));
            if (rt != 0u) { next_ld_reg = rt; next_ld_val = val; }
            break;
        }
        case 0x21u: { // LH
            const uint32_t addr = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn));
            const uint32_t val  = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(core.read16(addr))));
            if (rt != 0u) { next_ld_reg = rt; next_ld_val = val; }
            break;
        }
        case 0x22u: { // LWL
            const uint32_t addr = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn));
            const uint32_t val  = mips_lwl(core, addr, read_merge_rt(rt));
            if (rt != 0u) { next_ld_reg = rt; next_ld_val = val; }
            break;
        }
        case 0x23u: { // LW
            const uint32_t addr = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn));
            const uint32_t val  = core.read32(addr);
            if (rt != 0u) { next_ld_reg = rt; next_ld_val = val; }
            break;
        }
        case 0x24u: { // LBU
            const uint32_t addr = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn));
            const uint32_t val  = static_cast<uint32_t>(core.read8(addr));
            if (rt != 0u) { next_ld_reg = rt; next_ld_val = val; }
            break;
        }
        case 0x25u: { // LHU
            const uint32_t addr = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn));
            const uint32_t val  = static_cast<uint32_t>(core.read16(addr));
            if (rt != 0u) { next_ld_reg = rt; next_ld_val = val; }
            break;
        }
        case 0x26u: { // LWR
            const uint32_t addr = read_gpr(rs) + static_cast<uint32_t>(s16_of(insn));
            const uint32_t val  = mips_lwr(core, addr, read_merge_rt(rt));
            if (rt != 0u) { next_ld_reg = rt; next_ld_val = val; }
            break;
        }
        case 0x28u: // SB
            core.write8(read_gpr(rs) + static_cast<uint32_t>(s16_of(insn)), static_cast<uint8_t>(read_gpr(rt) & 0xFFu));
            break;
        case 0x29u: // SH
            core.write16(read_gpr(rs) + static_cast<uint32_t>(s16_of(insn)), static_cast<uint16_t>(read_gpr(rt) & 0xFFFFu));
            break;
        case 0x2Au: // SWL
            mips_swl(core, read_gpr(rs) + static_cast<uint32_t>(s16_of(insn)), read_gpr(rt));
            break;
        case 0x2Bu: // SW
            core.write32(read_gpr(rs) + static_cast<uint32_t>(s16_of(insn)), read_gpr(rt));
            break;
        case 0x2Eu: // SWR
            mips_swr(core, read_gpr(rs) + static_cast<uint32_t>(s16_of(insn)), read_gpr(rt));
            break;
        default:
            break;
    }

    // Commit previous load-delay unless cancelled by an explicit write or new load to the same GPR
    if (prev_ld_reg != 0u && prev_ld_reg != write_reg && prev_ld_reg != next_ld_reg) {
        s.gpr[prev_ld_reg] = prev_ld_val;
    }
    if (write_reg != 0u) {
        s.gpr[write_reg] = write_val;
    }
    s.gpr[0]         = 0u;
    s.load_delay_reg = next_ld_reg;
    s.load_delay_val = next_ld_val;

    // Advance PC
    if (!s.halted) {
        if (is_branch) {
            s.pc              = s.next_pc;
            s.next_pc         = target_pc;
            s.in_branch_delay = 1u;
        } else {
            s.pc              = s.next_pc;
            s.next_pc         = s.pc + 4u;
            s.in_branch_delay = next_delay_state;
        }
    }

    ++s.total_cycles;
    ++stats_.interpreter_insns;
    return 1u;
}

// ============================================================================
// Native Win64 x86-64 Basic-Block JIT Compiler
// ============================================================================
bool R3000aMiniJit::compile_block(IopCore& core, uint32_t start_pc, BlockEntry& entry) noexcept {
#if !(defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64)))
    (void)core; (void)start_pc; (void)entry;
    return false;
#else
    if (code_buf_ == nullptr) return false;
    const uint32_t start_phys = start_pc & kIopPhysMask;
    if (start_phys >= IopCore::kRamSize || (start_phys & 3u) != 0u) return false;
    if (core.lookup_stub_thunk(start_phys) != 0u) return false;
    if (has_code_hook_at(start_phys)) return false;

    // Flush buffer if close to full
    if (code_used_ + 32768u > code_cap_) {
        flush_cache();
    }

    // 1. Scan basic block instructions
    struct BlockInsn {
        uint32_t pc   = 0u;
        uint32_t word = 0u;
        bool     is_branch     = false;
        bool     is_delay_slot = false;
    };
    BlockInsn insns[kMaxBlockInsns]{};
    uint32_t count = 0u;
    bool ends_with_branch = false;

    uint32_t cur_pc = start_pc;
    while (count < kMaxBlockInsns) {
        if (cur_pc == IopCore::kGuestCallReturnPc) break;
        const uint32_t p = cur_pc & kIopPhysMask;
        if (p + 4u > IopCore::kRamSize) break;
        if (core.lookup_stub_thunk(p) != 0u) break;
        if (has_code_hook_at(p)) break;

        const uint32_t w = core.read32(cur_pc);
        if (!is_jit_supported_insn(w)) break;

        if (is_branch_or_jump(w)) {
            const uint32_t delay_pc   = cur_pc + 4u;
            const uint32_t delay_phys = delay_pc & kIopPhysMask;
            if (count + 2u > kMaxBlockInsns || delay_phys + 4u > IopCore::kRamSize) break;
            if (core.lookup_stub_thunk(delay_phys) != 0u) break;
            if (has_code_hook_at(delay_phys)) break;
            const uint32_t dw = core.read32(delay_pc);
            if (!is_jit_supported_insn(dw) || is_branch_or_jump(dw)) break;

            insns[count++] = BlockInsn{cur_pc, w, true, false};
            insns[count++] = BlockInsn{delay_pc, dw, false, true};
            ends_with_branch = true;
            cur_pc += 8u;
            break;
        }

        insns[count++] = BlockInsn{cur_pc, w, false, false};
        cur_pc += 4u;
    }

    if (count == 0u) return false;

    const uint32_t start_page = start_phys >> 12u;
    const uint32_t last_phys  = (insns[count - 1u].pc) & kIopPhysMask;
    const uint32_t end_page   = last_phys >> 12u;

    // Align emitted block entry to 16 bytes
    code_used_ = (code_used_ + 15u) & ~static_cast<std::size_t>(15u);
    uint8_t* const block_ptr = code_buf_ + code_used_;
    X64Asm a(block_ptr, code_cap_ - code_used_);

    // Offsets into R3000aState (RBX)
    static constexpr int32_t kOffHi        = static_cast<int32_t>(offsetof(R3000aState, hi));
    static constexpr int32_t kOffLo        = static_cast<int32_t>(offsetof(R3000aState, lo));
    static constexpr int32_t kOffPc        = static_cast<int32_t>(offsetof(R3000aState, pc));
    static constexpr int32_t kOffNextPc    = static_cast<int32_t>(offsetof(R3000aState, next_pc));
    static constexpr int32_t kOffCop0Sr    = static_cast<int32_t>(offsetof(R3000aState, cop0_sr));
    static constexpr int32_t kOffCop0Cause = static_cast<int32_t>(offsetof(R3000aState, cop0_cause));
    static constexpr int32_t kOffCop0Epc   = static_cast<int32_t>(offsetof(R3000aState, cop0_epc));
    static constexpr int32_t kOffDelayFlag = static_cast<int32_t>(offsetof(R3000aState, in_branch_delay));
    static constexpr int32_t kOffLdReg     = static_cast<int32_t>(offsetof(R3000aState, load_delay_reg));
    static constexpr int32_t kOffLdVal     = static_cast<int32_t>(offsetof(R3000aState, load_delay_val));
    static constexpr int32_t kOffBudget    = static_cast<int32_t>(offsetof(R3000aState, cycle_budget));

    // Block-local hot GPR register allocation (up to 6 native x86-64 registers hoisted outside self-loops)
    // Callee-saved RBP/R12 first (zero call spill), then volatile R9/R10/R11/R8 (spilled only on cold slow-paths).
    static constexpr uint8_t kCacheHostRegs[6] = {
        X64Asm::RBP, X64Asm::R12, X64Asm::R9, X64Asm::R10, X64Asm::R11, X64Asm::R8
    };
    std::array<uint32_t, 32> gpr_score{};
    auto add_read  = [&](uint32_t r) noexcept { if (r != 0u && r < 32u) gpr_score[r] += 1u; };
    auto add_write = [&](uint32_t r) noexcept { if (r != 0u && r < 32u) gpr_score[r] += 2u; };
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t w  = insns[i].word;
        const uint32_t op = op_of(w);
        const uint32_t rs = rs_of(w);
        const uint32_t rt = rt_of(w);
        const uint32_t rd = rd_of(w);
        const uint32_t fn = fn_of(w);
        if (op == 0x00u) {
            if (fn == 0x00u || fn == 0x02u || fn == 0x03u) { add_read(rt); add_write(rd); }
            else if (fn == 0x08u) { add_read(rs); }
            else if (fn == 0x09u) { add_read(rs); add_write(rd); }
            else if (fn == 0x10u || fn == 0x12u) { add_write(rd); }
            else if (fn == 0x11u || fn == 0x13u) { add_read(rs); }
            else if (fn == 0x18u || fn == 0x19u || fn == 0x1Au || fn == 0x1Bu) { add_read(rs); add_read(rt); }
            else { add_read(rs); add_read(rt); add_write(rd); }
        } else if (op == 0x01u) {
            add_read(rs);
            if ((rt & 0x1Eu) == 0x10u) add_write(31u);
        } else if (op == 0x03u) {
            add_write(31u);
        } else if (op == 0x04u || op == 0x05u) {
            add_read(rs); add_read(rt);
        } else if (op == 0x06u || op == 0x07u) {
            add_read(rs);
        } else if (op >= 0x08u && op <= 0x0Eu) {
            add_read(rs); add_write(rt);
        } else if (op == 0x0Fu) {
            add_write(rt);
        } else if (op == 0x10u) {
            if (rs == 0x00u) add_write(rt);
            else if (rs == 0x04u) add_read(rt);
        } else if (op >= 0x20u && op <= 0x26u) {
            add_read(rs); add_write(rt);
        } else if (op >= 0x28u && op <= 0x2Eu) {
            add_read(rs); add_read(rt);
        }
    }

    std::array<uint8_t, 32> gpr_to_host{};
    gpr_to_host.fill(0xFFu);
    uint32_t cached_gprs[6]{};
    uint32_t num_cached = 0u;
    const uint32_t min_cache_score = ends_with_branch ? 1u : 2u;
    for (uint32_t slot = 0u; slot < 6u; ++slot) {
        uint32_t best_r = 0u;
        uint32_t best_s = 0u;
        for (uint32_t r = 1u; r < 32u; ++r) {
            if (gpr_to_host[r] == 0xFFu && gpr_score[r] >= min_cache_score && gpr_score[r] > best_s) {
                best_s = gpr_score[r];
                best_r = r;
            }
        }
        if (best_r == 0u) break;
        gpr_to_host[best_r]       = kCacheHostRegs[slot];
        cached_gprs[num_cached++] = best_r;
    }

    auto gpr_off = [](uint32_t r) noexcept -> int32_t {
        return static_cast<int32_t>(r * 4u);
    };
    auto load_gpr = [&](uint8_t dst, uint32_t r) noexcept {
        if (r == 0u) {
            a.xor_r32_r32(dst, dst);
        } else if (gpr_to_host[r] != 0xFFu) {
            if (dst != gpr_to_host[r]) a.mov_r32_r32(dst, gpr_to_host[r]);
        } else {
            a.mov_r32_mem(dst, X64Asm::RBX, gpr_off(r));
        }
    };
    auto store_gpr = [&](uint32_t r, uint8_t src) noexcept {
        if (r == 0u) return;
        if (gpr_to_host[r] != 0xFFu) {
            if (gpr_to_host[r] != src) a.mov_r32_r32(gpr_to_host[r], src);
        } else {
            a.mov_mem_r32(X64Asm::RBX, gpr_off(r), src);
        }
    };
    auto store_gpr_imm32 = [&](uint32_t r, uint32_t imm) noexcept {
        if (r == 0u) return;
        if (gpr_to_host[r] != 0xFFu) {
            a.mov_r32_imm32(gpr_to_host[r], imm);
        } else {
            a.mov_mem_imm32(X64Asm::RBX, gpr_off(r), imm);
        }
    };
    // Spill/reload only Win64 volatile cached regs (slots 2..5: R9, R10, R11, R8) around cold helper calls
    auto flush_volatile_cache = [&]() noexcept {
        for (uint32_t s = 2u; s < num_cached; ++s) {
            a.mov_mem_r32(X64Asm::RBX, gpr_off(cached_gprs[s]), kCacheHostRegs[s]);
        }
    };
    auto reload_volatile_cache = [&]() noexcept {
        for (uint32_t s = 2u; s < num_cached; ++s) {
            a.mov_r32_mem(kCacheHostRegs[s], X64Asm::RBX, gpr_off(cached_gprs[s]));
        }
    };

    // Prologue: Win64 ABI (RCX=state, RDX=core, R8=iop_ram)
    a.push_r64(X64Asm::RBX);
    a.push_r64(X64Asm::RBP);
    a.push_r64(X64Asm::RSI);
    a.push_r64(X64Asm::RDI);
    a.push_r64(X64Asm::R12);
    a.push_r64(X64Asm::R13);
    a.push_r64(X64Asm::R14);
    a.push_r64(X64Asm::R15);
    a.sub_rsp_imm8(40u); // 16-byte stack aligned + 32-byte Win64 shadow space + 8-byte [RSP+32] core* slot

    a.mov_r64_r64(X64Asm::RBX, X64Asm::RCX); // RBX = R3000aState*
    a.mov_mem_r64(X64Asm::RSP, 32, X64Asm::RDX); // [RSP+32] = IopCore* (frees R12 for hot GPR cache!)
    a.mov_r64_r64(X64Asm::R13, X64Asm::R8);  // R13 = iop_ram
    a.lea_r64_disp(X64Asm::R14, X64Asm::R13, static_cast<int32_t>(IopCore::kRamSize)); // R14 = page_generation_[512]
    a.mov_r64_mem(X64Asm::RDI, X64Asm::RBX, kOffBudget); // RDI = remaining cycle budget (initial stays in [RBX+kOffBudget])

    // Load cached hot GPRs once before the self-loop body
    for (uint32_t s = 0u; s < num_cached; ++s) {
        a.mov_r32_mem(kCacheHostRegs[s], X64Asm::RBX, gpr_off(cached_gprs[s]));
    }

    const std::size_t loop_body_pos = a.size();

    // Deferred SMC early-exit stubs (when a non-delay-slot store writes to start_page or end_page)
    struct SmcExitFixup {
        std::size_t patch_pos = 0u;
        uint32_t    next_pc   = 0u;
        uint32_t    cycles    = 0u;
    };
    std::vector<SmcExitFixup> smc_exits{};
    std::vector<std::size_t>  epilogue_jumps{};

    uint32_t cur_ld_reg = 0u; // Static load-delay tracker (guaranteed 0 at block entry)

    auto emit_commit_prev_load = [&](uint32_t cancelling_reg) noexcept {
        if (cur_ld_reg != 0u && cur_ld_reg != cancelling_reg) {
            store_gpr(cur_ld_reg, X64Asm::RSI);
        }
        cur_ld_reg = 0u;
    };

    auto emit_check_smc_if_needed = [&](uint32_t idx, uint32_t insn_pc, uint8_t page_reg) {
        if (insns[idx].is_delay_slot || idx + 1u >= count) return;
        a.cmp_r32_imm32(page_reg, start_page);
        smc_exits.push_back(SmcExitFixup{a.jcc_rel32_placeholder(X64Asm::CC_E), insn_pc + 4u, idx + 1u});
        if (end_page != start_page) {
            a.cmp_r32_imm32(page_reg, end_page);
            smc_exits.push_back(SmcExitFixup{a.jcc_rel32_placeholder(X64Asm::CC_E), insn_pc + 4u, idx + 1u});
        }
    };

    // Emit native x86-64 code for each instruction in basic block
    for (uint32_t idx = 0u; idx < count; ++idx) {
        const uint32_t insn_pc = insns[idx].pc;
        const uint32_t w       = insns[idx].word;
        const uint32_t op      = op_of(w);
        const uint32_t rs      = rs_of(w);
        const uint32_t rt      = rt_of(w);
        const uint32_t rd      = rd_of(w);
        const uint32_t sh      = sh_of(w);
        const uint32_t fn      = fn_of(w);

        switch (op) {
            case 0x00u: { // SPECIAL
                switch (fn) {
                    case 0x00u: // SLL
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rt);
                            if (sh != 0u) a.shl_r32_imm8(X64Asm::RAX, static_cast<uint8_t>(sh));
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x02u: // SRL
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rt);
                            if (sh != 0u) a.shr_r32_imm8(X64Asm::RAX, static_cast<uint8_t>(sh));
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x03u: // SRA
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rt);
                            if (sh != 0u) a.sar_r32_imm8(X64Asm::RAX, static_cast<uint8_t>(sh));
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x04u: // SLLV
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rt);
                            load_gpr(X64Asm::RCX, rs);
                            a.shl_r32_cl(X64Asm::RAX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x06u: // SRLV
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rt);
                            load_gpr(X64Asm::RCX, rs);
                            a.shr_r32_cl(X64Asm::RAX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x07u: // SRAV
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rt);
                            load_gpr(X64Asm::RCX, rs);
                            a.sar_r32_cl(X64Asm::RAX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x08u: // JR
                        load_gpr(X64Asm::R15, rs);
                        emit_commit_prev_load(0u);
                        break;
                    case 0x09u: // JALR
                        load_gpr(X64Asm::R15, rs);
                        if (rd != 0u) {
                            store_gpr_imm32(rd, insn_pc + 8u);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x10u: // MFHI
                        if (rd != 0u) {
                            a.mov_r32_mem(X64Asm::RAX, X64Asm::RBX, kOffHi);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x11u: // MTHI
                        load_gpr(X64Asm::RAX, rs);
                        a.mov_mem_r32(X64Asm::RBX, kOffHi, X64Asm::RAX);
                        emit_commit_prev_load(0u);
                        break;
                    case 0x12u: // MFLO
                        if (rd != 0u) {
                            a.mov_r32_mem(X64Asm::RAX, X64Asm::RBX, kOffLo);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x13u: // MTLO
                        load_gpr(X64Asm::RAX, rs);
                        a.mov_mem_r32(X64Asm::RBX, kOffLo, X64Asm::RAX);
                        emit_commit_prev_load(0u);
                        break;
                    case 0x18u: // MULT
                        load_gpr(X64Asm::RAX, rs);
                        load_gpr(X64Asm::RCX, rt);
                        a.imul_r32(X64Asm::RCX);
                        a.mov_mem_r32(X64Asm::RBX, kOffLo, X64Asm::RAX);
                        a.mov_mem_r32(X64Asm::RBX, kOffHi, X64Asm::RDX);
                        emit_commit_prev_load(0u);
                        break;
                    case 0x19u: // MULTU
                        load_gpr(X64Asm::RAX, rs);
                        load_gpr(X64Asm::RCX, rt);
                        a.mul_r32(X64Asm::RCX);
                        a.mov_mem_r32(X64Asm::RBX, kOffLo, X64Asm::RAX);
                        a.mov_mem_r32(X64Asm::RBX, kOffHi, X64Asm::RDX);
                        emit_commit_prev_load(0u);
                        break;
                    case 0x1Au: // DIV (safe helper — zero risk of #DE)
                    case 0x1Bu: // DIVU
                        load_gpr(X64Asm::RDX, rs);
                        load_gpr(X64Asm::RCX, rt);
                        emit_commit_prev_load(0u);
                        flush_volatile_cache();
                        a.mov_r32_r32(X64Asm::R8, X64Asm::RCX);
                        a.mov_r64_r64(X64Asm::RCX, X64Asm::RBX);
                        a.mov_r64_imm64(X64Asm::RAX, reinterpret_cast<uint64_t>(fn == 0x1Au ? &jit_helper_div : &jit_helper_divu));
                        a.call_rax();
                        reload_volatile_cache();
                        break;
                    case 0x20u: // ADD
                    case 0x21u: // ADDU
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rs);
                            load_gpr(X64Asm::RCX, rt);
                            a.add_r32_r32(X64Asm::RAX, X64Asm::RCX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x22u: // SUB
                    case 0x23u: // SUBU
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rs);
                            load_gpr(X64Asm::RCX, rt);
                            a.sub_r32_r32(X64Asm::RAX, X64Asm::RCX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x24u: // AND
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rs);
                            load_gpr(X64Asm::RCX, rt);
                            a.and_r32_r32(X64Asm::RAX, X64Asm::RCX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x25u: // OR
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rs);
                            load_gpr(X64Asm::RCX, rt);
                            a.or_r32_r32(X64Asm::RAX, X64Asm::RCX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x26u: // XOR
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rs);
                            load_gpr(X64Asm::RCX, rt);
                            a.xor_r32_r32(X64Asm::RAX, X64Asm::RCX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x27u: // NOR
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rs);
                            load_gpr(X64Asm::RCX, rt);
                            a.or_r32_r32(X64Asm::RAX, X64Asm::RCX);
                            a.not_r32(X64Asm::RAX);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    case 0x2Au: // SLT
                    case 0x2Bu: // SLTU
                        if (rd != 0u) {
                            load_gpr(X64Asm::RAX, rs);
                            load_gpr(X64Asm::RCX, rt);
                            a.cmp_r32_r32(X64Asm::RAX, X64Asm::RCX);
                            a.setcc_al_movzx_eax(fn == 0x2Au ? X64Asm::CC_L : X64Asm::CC_B);
                            store_gpr(rd, X64Asm::RAX);
                        }
                        emit_commit_prev_load(rd);
                        break;
                    default:
                        return false;
                }
                break;
            }
            case 0x01u: { // REGIMM: BLTZ / BGEZ / BLTZAL / BGEZAL
                const uint32_t target = insn_pc + 4u + static_cast<uint32_t>(s16_of(w) << 2);
                const bool ge   = (rt & 1u) != 0u;
                const bool link = (rt & 0x1Eu) == 0x10u;
                load_gpr(X64Asm::RAX, rs);
                a.test_r32_r32(X64Asm::RAX, X64Asm::RAX);
                a.mov_r32_imm32(X64Asm::R15, insn_pc + 8u);
                a.mov_r32_imm32(X64Asm::RCX, target);
                a.cmovcc_r32_r32(ge ? X64Asm::CC_GE : X64Asm::CC_L, X64Asm::R15, X64Asm::RCX);
                if (link) {
                    store_gpr_imm32(31u, insn_pc + 8u);
                    emit_commit_prev_load(31u);
                } else {
                    emit_commit_prev_load(0u);
                }
                break;
            }
            case 0x02u: { // J
                const uint32_t target = ((insn_pc + 4u) & 0xF0000000u) | ((w & 0x03FFFFFFu) << 2u);
                a.mov_r32_imm32(X64Asm::R15, target);
                emit_commit_prev_load(0u);
                break;
            }
            case 0x03u: { // JAL
                const uint32_t target = ((insn_pc + 4u) & 0xF0000000u) | ((w & 0x03FFFFFFu) << 2u);
                a.mov_r32_imm32(X64Asm::R15, target);
                store_gpr_imm32(31u, insn_pc + 8u);
                emit_commit_prev_load(31u);
                break;
            }
            case 0x04u: // BEQ
            case 0x05u: { // BNE
                const uint32_t target = insn_pc + 4u + static_cast<uint32_t>(s16_of(w) << 2);
                load_gpr(X64Asm::RAX, rs);
                load_gpr(X64Asm::RCX, rt);
                a.cmp_r32_r32(X64Asm::RAX, X64Asm::RCX);
                a.mov_r32_imm32(X64Asm::R15, insn_pc + 8u);
                a.mov_r32_imm32(X64Asm::RDX, target);
                a.cmovcc_r32_r32(op == 0x04u ? X64Asm::CC_E : X64Asm::CC_NE, X64Asm::R15, X64Asm::RDX);
                emit_commit_prev_load(0u);
                break;
            }
            case 0x06u: // BLEZ
            case 0x07u: { // BGTZ
                const uint32_t target = insn_pc + 4u + static_cast<uint32_t>(s16_of(w) << 2);
                load_gpr(X64Asm::RAX, rs);
                a.test_r32_r32(X64Asm::RAX, X64Asm::RAX);
                a.mov_r32_imm32(X64Asm::R15, insn_pc + 8u);
                a.mov_r32_imm32(X64Asm::RDX, target);
                a.cmovcc_r32_r32(op == 0x06u ? X64Asm::CC_LE : X64Asm::CC_G, X64Asm::R15, X64Asm::RDX);
                emit_commit_prev_load(0u);
                break;
            }
            case 0x08u: // ADDI
            case 0x09u: // ADDIU
                if (rt != 0u) {
                    const uint32_t imm = static_cast<uint32_t>(s16_of(w));
                    if (rs == 0u) {
                        store_gpr_imm32(rt, imm);
                    } else {
                        load_gpr(X64Asm::RAX, rs);
                        if (imm != 0u) a.add_r32_imm32(X64Asm::RAX, imm);
                        store_gpr(rt, X64Asm::RAX);
                    }
                }
                emit_commit_prev_load(rt);
                break;
            case 0x0Au: // SLTI
            case 0x0Bu: // SLTIU
                if (rt != 0u) {
                    load_gpr(X64Asm::RAX, rs);
                    a.cmp_r32_imm32(X64Asm::RAX, static_cast<uint32_t>(s16_of(w)));
                    a.setcc_al_movzx_eax(op == 0x0Au ? X64Asm::CC_L : X64Asm::CC_B);
                    store_gpr(rt, X64Asm::RAX);
                }
                emit_commit_prev_load(rt);
                break;
            case 0x0Cu: // ANDI
                if (rt != 0u) {
                    load_gpr(X64Asm::RAX, rs);
                    a.and_r32_imm32(X64Asm::RAX, u16_of(w));
                    store_gpr(rt, X64Asm::RAX);
                }
                emit_commit_prev_load(rt);
                break;
            case 0x0Du: // ORI
                if (rt != 0u) {
                    if (rs == 0u) {
                        store_gpr_imm32(rt, u16_of(w));
                    } else {
                        load_gpr(X64Asm::RAX, rs);
                        a.or_r32_imm32(X64Asm::RAX, u16_of(w));
                        store_gpr(rt, X64Asm::RAX);
                    }
                }
                emit_commit_prev_load(rt);
                break;
            case 0x0Eu: // XORI
                if (rt != 0u) {
                    load_gpr(X64Asm::RAX, rs);
                    a.xor_r32_imm32(X64Asm::RAX, u16_of(w));
                    store_gpr(rt, X64Asm::RAX);
                }
                emit_commit_prev_load(rt);
                break;
            case 0x0Fu: // LUI
                if (rt != 0u) {
                    store_gpr_imm32(rt, u16_of(w) << 16u);
                }
                emit_commit_prev_load(rt);
                break;
            case 0x10u: { // COP0 MFC0 / MTC0
                if (rs == 0x00u) { // MFC0 (load-delay!)
                    if (rt != 0u) {
                        if (rd == 12u) a.mov_r32_mem(X64Asm::RAX, X64Asm::RBX, kOffCop0Sr);
                        else if (rd == 13u) a.mov_r32_mem(X64Asm::RAX, X64Asm::RBX, kOffCop0Cause);
                        else if (rd == 14u) a.mov_r32_mem(X64Asm::RAX, X64Asm::RBX, kOffCop0Epc);
                        else if (rd == 15u) a.mov_r32_imm32(X64Asm::RAX, 0x0000001Fu);
                        else a.xor_r32_r32(X64Asm::RAX, X64Asm::RAX);
                        emit_commit_prev_load(rt);
                        a.mov_r32_r32(X64Asm::RSI, X64Asm::RAX);
                        cur_ld_reg = rt;
                    } else {
                        emit_commit_prev_load(0u);
                    }
                } else if (rs == 0x04u) { // MTC0
                    load_gpr(X64Asm::RAX, rt);
                    if (rd == 12u) {
                        a.mov_mem_r32(X64Asm::RBX, kOffCop0Sr, X64Asm::RAX);
                    } else if (rd == 13u) {
                        a.and_r32_imm32(X64Asm::RAX, 0x0300u);
                        a.mov_r32_mem(X64Asm::RCX, X64Asm::RBX, kOffCop0Cause);
                        a.and_r32_imm32(X64Asm::RCX, ~0x0300u);
                        a.or_r32_r32(X64Asm::RCX, X64Asm::RAX);
                        a.mov_mem_r32(X64Asm::RBX, kOffCop0Cause, X64Asm::RCX);
                    } else if (rd == 14u) {
                        a.mov_mem_r32(X64Asm::RBX, kOffCop0Epc, X64Asm::RAX);
                    }
                    emit_commit_prev_load(0u);
                }
                break;
            }
            case 0x20u: case 0x21u: case 0x23u: case 0x24u: case 0x25u: { // LB, LH, LW, LBU, LHU (inline RAM fast-path)
                load_gpr(X64Asm::RDX, rs);
                const uint32_t disp = static_cast<uint32_t>(s16_of(w));
                if (disp != 0u) a.add_r32_imm32(X64Asm::RDX, disp); // EDX = vaddr
                a.mov_r32_r32(X64Asm::RAX, X64Asm::RDX);
                uint32_t align_mask = kIopPhysMask;
                uint64_t helper_fn  = 0u;
                if (op == 0x20u) { helper_fn = reinterpret_cast<uint64_t>(&jit_helper_read8_s); }
                else if (op == 0x24u) { helper_fn = reinterpret_cast<uint64_t>(&jit_helper_read8_u); }
                else if (op == 0x21u) { align_mask &= ~1u; helper_fn = reinterpret_cast<uint64_t>(&jit_helper_read16_s); }
                else if (op == 0x25u) { align_mask &= ~1u; helper_fn = reinterpret_cast<uint64_t>(&jit_helper_read16_u); }
                else { align_mask &= ~3u; helper_fn = reinterpret_cast<uint64_t>(&jit_helper_read32); }

                a.and_r32_imm32(X64Asm::RAX, align_mask);
                a.cmp_r32_imm32(X64Asm::RAX, static_cast<uint32_t>(IopCore::kRamSize));
                const std::size_t slow_jmp = a.jcc_rel32_placeholder(X64Asm::CC_AE);

                // Direct RAM fast-path: [R13 + RAX]
                if (op == 0x20u) a.movsx8_r32_sib(X64Asm::RAX, X64Asm::R13, X64Asm::RAX);
                else if (op == 0x24u) a.movzx8_r32_sib(X64Asm::RAX, X64Asm::R13, X64Asm::RAX);
                else if (op == 0x21u) a.movsx16_r32_sib(X64Asm::RAX, X64Asm::R13, X64Asm::RAX);
                else if (op == 0x25u) a.movzx16_r32_sib(X64Asm::RAX, X64Asm::R13, X64Asm::RAX);
                else a.mov_r32_sib(X64Asm::RAX, X64Asm::R13, X64Asm::RAX);
                const std::size_t done_jmp = a.jmp_rel32_placeholder();

                // MMIO / Scratchpad slow-path
                a.patch_rel32(slow_jmp, a.size());
                flush_volatile_cache();
                a.mov_r64_mem(X64Asm::RCX, X64Asm::RSP, 32); // arg0 = core; arg1 = EDX (already vaddr!)
                a.mov_r64_imm64(X64Asm::RAX, helper_fn);
                a.call_rax();
                reload_volatile_cache();

                a.patch_rel32(done_jmp, a.size());
                if (rt != 0u) {
                    emit_commit_prev_load(rt);
                    a.mov_r32_r32(X64Asm::RSI, X64Asm::RAX);
                    cur_ld_reg = rt;
                } else {
                    emit_commit_prev_load(0u);
                }
                break;
            }
            case 0x22u: // LWL
            case 0x26u: { // LWR
                load_gpr(X64Asm::RDX, rs);
                const uint32_t disp = static_cast<uint32_t>(s16_of(w));
                if (disp != 0u) a.add_r32_imm32(X64Asm::RDX, disp); // arg1 = addr
                if (rt != 0u && cur_ld_reg == rt) {
                    a.mov_r32_r32(X64Asm::RCX, X64Asm::RSI); // Forward pending load-delay value!
                } else {
                    load_gpr(X64Asm::RCX, rt);
                }
                flush_volatile_cache();
                a.mov_r32_r32(X64Asm::R8, X64Asm::RCX);      // arg2 = merge_val
                a.mov_r64_mem(X64Asm::RCX, X64Asm::RSP, 32); // arg0 = core
                a.mov_r64_imm64(X64Asm::RAX, reinterpret_cast<uint64_t>(op == 0x22u ? &jit_helper_lwl : &jit_helper_lwr));
                a.call_rax();
                reload_volatile_cache();
                if (rt != 0u) {
                    emit_commit_prev_load(rt);
                    a.mov_r32_r32(X64Asm::RSI, X64Asm::RAX);
                    cur_ld_reg = rt;
                } else {
                    emit_commit_prev_load(0u);
                }
                break;
            }
            case 0x28u: case 0x29u: case 0x2Bu: { // SB, SH, SW (inline RAM fast-path + page_gen bump + SMC exit)
                load_gpr(X64Asm::RCX, rs);
                const uint32_t disp = static_cast<uint32_t>(s16_of(w));
                if (disp != 0u) a.add_r32_imm32(X64Asm::RCX, disp); // ECX = vaddr
                load_gpr(X64Asm::RDX, rt);                          // EDX = val (read before load-delay commit!)
                emit_commit_prev_load(0u);                          // Commit prior load before potential SMC exit

                a.mov_r32_r32(X64Asm::RAX, X64Asm::RCX);
                uint32_t align_mask = kIopPhysMask;
                uint64_t helper_fn  = 0u;
                if (op == 0x28u) { helper_fn = reinterpret_cast<uint64_t>(&jit_helper_write8); }
                else if (op == 0x29u) { align_mask &= ~1u; helper_fn = reinterpret_cast<uint64_t>(&jit_helper_write16); }
                else { align_mask &= ~3u; helper_fn = reinterpret_cast<uint64_t>(&jit_helper_write32); }

                a.and_r32_imm32(X64Asm::RAX, align_mask);
                a.cmp_r32_imm32(X64Asm::RAX, static_cast<uint32_t>(IopCore::kRamSize));
                const std::size_t slow_jmp = a.jcc_rel32_placeholder(X64Asm::CC_AE);

                // Direct RAM store + O(1) page_generation bump
                if (op == 0x28u) a.mov_sib_r8(X64Asm::R13, X64Asm::RAX, X64Asm::RDX);
                else if (op == 0x29u) a.mov_sib_r16(X64Asm::R13, X64Asm::RAX, X64Asm::RDX);
                else a.mov_sib_r32(X64Asm::R13, X64Asm::RAX, X64Asm::RDX);

                a.shr_r32_imm8(X64Asm::RAX, 12u);
                a.inc_mem_sib4(X64Asm::R14, X64Asm::RAX);
                emit_check_smc_if_needed(idx, insn_pc, X64Asm::RAX);
                const std::size_t done_jmp = a.jmp_rel32_placeholder();

                // Slow-path MMIO / Scratchpad store
                a.patch_rel32(slow_jmp, a.size());
                flush_volatile_cache();
                a.mov_r32_r32(X64Asm::R8, X64Asm::RDX);      // arg2 = val
                a.mov_r32_r32(X64Asm::RDX, X64Asm::RCX);     // arg1 = vaddr
                a.mov_r64_mem(X64Asm::RCX, X64Asm::RSP, 32); // arg0 = core
                a.mov_r64_imm64(X64Asm::RAX, helper_fn);
                a.call_rax();
                reload_volatile_cache();

                a.patch_rel32(done_jmp, a.size());
                break;
            }
            case 0x2Au: // SWL
            case 0x2Eu: { // SWR
                load_gpr(X64Asm::RDX, rs);
                const uint32_t disp = static_cast<uint32_t>(s16_of(w));
                if (disp != 0u) a.add_r32_imm32(X64Asm::RDX, disp); // arg1 = vaddr
                load_gpr(X64Asm::RCX, rt);                          // val (read before load-delay commit!)
                emit_commit_prev_load(0u);
                flush_volatile_cache();
                a.mov_r32_r32(X64Asm::R8, X64Asm::RCX);             // arg2 = val
                a.mov_r64_mem(X64Asm::RCX, X64Asm::RSP, 32);        // arg0 = core
                a.mov_r64_imm64(X64Asm::RAX, reinterpret_cast<uint64_t>(op == 0x2Au ? &jit_helper_swl : &jit_helper_swr));
                a.call_rax();
                reload_volatile_cache();
                if (!insns[idx].is_delay_slot && idx + 1u < count) {
                    const uint32_t start_gen = core.page_generation(start_page);
                    a.mov_r32_mem(X64Asm::RAX, X64Asm::R14, static_cast<int32_t>(start_page * 4u));
                    a.cmp_r32_imm32(X64Asm::RAX, start_gen);
                    smc_exits.push_back(SmcExitFixup{a.jcc_rel32_placeholder(X64Asm::CC_NE), insn_pc + 4u, idx + 1u});
                    if (end_page != start_page) {
                        const uint32_t end_gen = core.page_generation(end_page);
                        a.mov_r32_mem(X64Asm::RAX, X64Asm::R14, static_cast<int32_t>(end_page * 4u));
                        a.cmp_r32_imm32(X64Asm::RAX, end_gen);
                        smc_exits.push_back(SmcExitFixup{a.jcc_rel32_placeholder(X64Asm::CC_NE), insn_pc + 4u, idx + 1u});
                    }
                }
                break;
            }
            default:
                return false;
        }
    }

    // End of basic block iteration
    a.sub_r64_imm32(X64Asm::RDI, static_cast<int32_t>(count));

    // Tight intra-JIT self-loop fast-path when block loops back to start_pc with no outgoing load delay
    if (ends_with_branch && cur_ld_reg == 0u) {
        a.cmp_r32_imm32(X64Asm::R15, start_pc);
        const std::size_t not_self = a.jcc_rel32_placeholder(X64Asm::CC_NE);
        a.cmp_r64_imm32(X64Asm::RDI, static_cast<int32_t>(count));
        a.jcc_rel32_to(X64Asm::CC_GE, loop_body_pos);
        a.patch_rel32(not_self, a.size());
    }

    // Normal block exit: write back PC, next_pc, in_branch_delay=0, outgoing load-delay (if any)
    if (ends_with_branch) {
        a.mov_mem_r32(X64Asm::RBX, kOffPc, X64Asm::R15);
        a.add_r32_imm32(X64Asm::R15, 4u);
        a.mov_mem_r32(X64Asm::RBX, kOffNextPc, X64Asm::R15);
    } else {
        a.mov_mem_imm32(X64Asm::RBX, kOffPc, cur_pc);
        a.mov_mem_imm32(X64Asm::RBX, kOffNextPc, cur_pc + 4u);
    }
    a.mov_mem_imm32(X64Asm::RBX, kOffDelayFlag, 0u);
    if (cur_ld_reg != 0u) {
        a.mov_mem_imm32(X64Asm::RBX, kOffLdReg, cur_ld_reg);
        a.mov_mem_r32(X64Asm::RBX, kOffLdVal, X64Asm::RSI);
    }
    epilogue_jumps.push_back(a.jmp_rel32_placeholder());

    // Emit SMC early-exit landing pads
    for (const auto& smc : smc_exits) {
        a.patch_rel32(smc.patch_pos, a.size());
        a.sub_r64_imm32(X64Asm::RDI, static_cast<int32_t>(smc.cycles));
        a.mov_mem_imm32(X64Asm::RBX, kOffPc, smc.next_pc);
        a.mov_mem_imm32(X64Asm::RBX, kOffNextPc, smc.next_pc + 4u);
        a.mov_mem_imm32(X64Asm::RBX, kOffDelayFlag, 0u);
        epilogue_jumps.push_back(a.jmp_rel32_placeholder());
    }

    // Common Epilogue: flush all cached hot GPRs & return (initial_budget - remaining_budget)
    const std::size_t epilogue_pos = a.size();
    for (std::size_t jp : epilogue_jumps) {
        a.patch_rel32(jp, epilogue_pos);
    }
    for (uint32_t s = 0u; s < num_cached; ++s) {
        a.mov_mem_r32(X64Asm::RBX, gpr_off(cached_gprs[s]), kCacheHostRegs[s]);
    }
    a.mov_r64_mem(X64Asm::RAX, X64Asm::RBX, kOffBudget);
    a.sub_r64_r64(X64Asm::RAX, X64Asm::RDI); // return total cycles executed in EAX/RAX
    a.add_rsp_imm8(40u);
    a.pop_r64(X64Asm::R15);
    a.pop_r64(X64Asm::R14);
    a.pop_r64(X64Asm::R13);
    a.pop_r64(X64Asm::R12);
    a.pop_r64(X64Asm::RDI);
    a.pop_r64(X64Asm::RSI);
    a.pop_r64(X64Asm::RBP);
    a.pop_r64(X64Asm::RBX);
    a.ret();

    if (a.overflowed()) return false;

    const std::size_t emitted_bytes = a.size();
    code_used_ += emitted_bytes;
    FlushInstructionCache(GetCurrentProcess(), block_ptr, emitted_bytes);

    entry.fn                    = reinterpret_cast<JitBlockFn>(block_ptr);
    entry.expected_pc           = start_pc;
    entry.expected_page_gen     = core.page_generation(start_page);
    entry.end_page_idx          = end_page;
    entry.expected_end_page_gen = core.page_generation(end_page);
    entry.insn_count            = static_cast<uint16_t>(count);
    ++stats_.blocks_compiled;
    return true;
#endif
}

// ============================================================================
// Tiered Execution Loop & Guest Function Callout
// ============================================================================
uint32_t R3000aMiniJit::run_cycles(
    IopCore&     core,
    R3000aState& state,
    uint32_t     max_cycles,
    uint32_t     stop_pc) noexcept
{
    uint32_t executed = 0u;
    uint8_t* const ram_ptr = core.ram();
    const uint32_t* const page_gens = core.page_generation_data();

    while (executed < max_cycles && !state.halted) {
        if (state.pc == stop_pc && state.in_branch_delay == 0u) {
            break;
        }

        const uint32_t phys_pc = state.pc & kIopPhysMask;

        // O(1) page-masked code hook intercept (zero cost on unhooked pages!)
        if (state.in_branch_delay == 0u && phys_pc < IopCore::kRamSize &&
            hooked_page_mask_[phys_pc >> 12u] != 0u && has_code_hook_at(phys_pc)) {
            const uint32_t step = step_interpreter(core, state);
            if (step == 0u) break;
            executed += step;
            continue;
        }

        // O(1) Sony import/export thunk check at block entry
        if (state.in_branch_delay == 0u) {
            const uint16_t tid = core.lookup_stub_thunk(phys_pc);
            if (tid != 0u) {
                ++stats_.thunk_calls;
                (void)core.dispatch_stub_thunk(tid, state);
                ++state.total_cycles;
                ++executed;
                continue;
            }
        }

        if (mode_ == JitMode::TieredX64 && code_buf_ != nullptr &&
            state.in_branch_delay == 0u && state.load_delay_reg == 0u &&
            phys_pc < IopCore::kRamSize && (phys_pc & 3u) == 0u)
        {
            BlockEntry* entry = get_or_alloc_entry(phys_pc);
            if (entry != nullptr) {
                const uint32_t start_page = phys_pc >> 12u;
                if (entry->fn != nullptr) {
                    if (entry->expected_pc != state.pc ||
                        entry->expected_page_gen != page_gens[start_page] ||
                        entry->expected_end_page_gen != page_gens[entry->end_page_idx]) {
                        // O(1) SMC or virtual-alias invalidation
                        entry->fn         = nullptr;
                        entry->exec_count = 0u;
                        ++stats_.invalidations;
                    }
                }

                if (entry->fn == nullptr) {
                    if (entry->exec_count < kHotThreshold) {
                        ++entry->exec_count;
                    } else {
                        (void)compile_block(core, state.pc, *entry);
                    }
                }

                const uint32_t remaining = max_cycles - executed;
                if (entry->fn != nullptr && remaining >= entry->insn_count) {
                    state.cycle_budget = static_cast<int64_t>(remaining);
                    const uint32_t ran = entry->fn(&state, &core, ram_ptr);
                    state.total_cycles += ran;
                    stats_.jit_insns   += ran;
                    executed           += ran;
                    continue;
                }
            }
        }

        const uint32_t step = step_interpreter(core, state);
        if (step == 0u) break;
        executed += step;
    }

    return executed;
}

uint32_t R3000aMiniJit::call_guest_function(
    IopCore&     core,
    R3000aState& state,
    uint32_t     entry_pc,
    uint32_t     stack_top,
    uint32_t     gp_val,
    uint32_t     a0,
    uint32_t     a1,
    uint32_t     a2,
    uint32_t     a3,
    uint32_t     max_cycles) noexcept
{
    state.reset(entry_pc);
    state.gpr[4]  = a0;
    state.gpr[5]  = a1;
    state.gpr[6]  = a2;
    state.gpr[7]  = a3;
    state.gpr[28] = gp_val;
    state.gpr[29] = stack_top;
    state.gpr[31] = IopCore::kGuestCallReturnPc;

    (void)run_cycles(core, state, max_cycles, IopCore::kGuestCallReturnPc);
    return state.gpr[2];
}

} // namespace ps2::iop
