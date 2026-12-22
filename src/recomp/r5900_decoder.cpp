// src/recomp/r5900_decoder.cpp
#include "recomp/r5900_decoder.hpp"

#include "common/simd_ps2_math.hpp"
#include "ee/ee_kernel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace ps2::recomp {

namespace {

[[nodiscard]] constexpr uint32_t gpr_bit(uint8_t r) noexcept {
    return (r != 0u && r < 32u) ? (1u << r) : 0u;
}

[[nodiscard]] constexpr int64_t sext32(uint32_t v) noexcept {
    return static_cast<int64_t>(static_cast<int32_t>(v));
}

[[nodiscard]] constexpr uint64_t sext32_u64(uint32_t v) noexcept {
    return static_cast<uint64_t>(sext32(v));
}

[[nodiscard]] inline __m128i load_gpr128(const ps2::ee::EEContext& ctx, uint8_t reg) noexcept {
    if (reg == 0u || reg >= 32u) return _mm_setzero_si128();
    return ctx.gpr[reg];
}

inline void store_gpr128(ps2::ee::EEContext& ctx, uint8_t reg, __m128i v) noexcept {
    if (reg == 0u || reg >= 32u) return;
    ctx.gpr[reg] = v;
}

inline void gpr_to_u32x4(const ps2::ee::EEContext& ctx, uint8_t reg, uint32_t (&out)[4]) noexcept {
    const __m128i v = load_gpr128(ctx, reg);
    std::memcpy(out, &v, 16u);
}

inline void gpr_to_u64x2(const ps2::ee::EEContext& ctx, uint8_t reg, uint64_t (&out)[2]) noexcept {
    const __m128i v = load_gpr128(ctx, reg);
    std::memcpy(out, &v, 16u);
}

inline void gpr_to_u16x8(const ps2::ee::EEContext& ctx, uint8_t reg, uint16_t (&out)[8]) noexcept {
    const __m128i v = load_gpr128(ctx, reg);
    std::memcpy(out, &v, 16u);
}

inline void gpr_to_u8x16(const ps2::ee::EEContext& ctx, uint8_t reg, uint8_t (&out)[16]) noexcept {
    const __m128i v = load_gpr128(ctx, reg);
    std::memcpy(out, &v, 16u);
}

inline void store_u32x4(ps2::ee::EEContext& ctx, uint8_t reg, const uint32_t (&in)[4]) noexcept {
    if (reg == 0u || reg >= 32u) return;
    __m128i v;
    std::memcpy(&v, in, 16u);
    ctx.gpr[reg] = v;
}

inline void store_u64x2(ps2::ee::EEContext& ctx, uint8_t reg, const uint64_t (&in)[2]) noexcept {
    if (reg == 0u || reg >= 32u) return;
    __m128i v;
    std::memcpy(&v, in, 16u);
    ctx.gpr[reg] = v;
}

inline void store_u16x8(ps2::ee::EEContext& ctx, uint8_t reg, const uint16_t (&in)[8]) noexcept {
    if (reg == 0u || reg >= 32u) return;
    __m128i v;
    std::memcpy(&v, in, 16u);
    ctx.gpr[reg] = v;
}

inline void store_u8x16(ps2::ee::EEContext& ctx, uint8_t reg, const uint8_t (&in)[16]) noexcept {
    if (reg == 0u || reg >= 32u) return;
    __m128i v;
    std::memcpy(&v, in, 16u);
    ctx.gpr[reg] = v;
}

template <typename T>
[[nodiscard]] T mem_read(ps2::ee::FastMemArena& arena, uint32_t addr) noexcept {
    if (ps2::ee::MmioBus::is_mmio_guest_addr(addr)) {
        return static_cast<T>(arena.mmio().read_sized(addr, static_cast<uint8_t>(sizeof(T))));
    }
    return arena.read<T>(addr);
}

template <typename T>
void mem_write(ps2::ee::FastMemArena& arena, uint32_t addr, T val) noexcept {
    if (ps2::ee::MmioBus::is_mmio_guest_addr(addr)) {
        arena.mmio().write_sized(addr, static_cast<uint64_t>(val), static_cast<uint8_t>(sizeof(T)));
        return;
    }
    arena.write<T>(addr, val);
}

[[nodiscard]] __m128i mem_read128(ps2::ee::FastMemArena& arena, uint32_t addr) noexcept {
    const uint32_t aligned = addr & ~0xFu;
    if (ps2::ee::MmioBus::is_mmio_guest_addr(aligned)) {
        return arena.mmio().read128(aligned);
    }
    return arena.lq(aligned);
}

void mem_write128(ps2::ee::FastMemArena& arena, uint32_t addr, __m128i val) noexcept {
    const uint32_t aligned = addr & ~0xFu;
    if (ps2::ee::MmioBus::is_mmio_guest_addr(aligned)) {
        arena.mmio().write128(aligned, val);
        return;
    }
    arena.sq(aligned, val);
}

// Convert PS2 VU dest mask (bit3=X, bit2=Y, bit1=Z, bit0=W) to x86 lane mask (bit0=X..bit3=W)
[[nodiscard]] constexpr uint8_t vu_dest_to_x86_mask(uint8_t ps2_dest) noexcept {
    return static_cast<uint8_t>(
        ((ps2_dest & 0x8u) >> 3u) |
        ((ps2_dest & 0x4u) >> 1u) |
        ((ps2_dest & 0x2u) << 1u) |
        ((ps2_dest & 0x1u) << 3u)
    );
}

[[nodiscard]] inline __m128 vu_blend_runtime(__m128 dst, __m128 src, uint8_t ps2_dest) noexcept {
    const uint8_t m = vu_dest_to_x86_mask(ps2_dest);
    alignas(16) float d[4], s[4];
    _mm_store_ps(d, dst);
    _mm_store_ps(s, src);
    for (int i = 0; i < 4; ++i) {
        if ((m & (1u << i)) != 0u) {
            d[i] = s[i];
        }
    }
    return _mm_load_ps(d);
}

[[nodiscard]] inline __m128 vu_broadcast_lane(__m128 v, uint8_t lane) noexcept {
    alignas(16) float f[4];
    _mm_store_ps(f, v);
    return _mm_set1_ps(f[lane & 3u]);
}

[[nodiscard]] inline float vu_extract_lane(__m128 v, uint8_t lane) noexcept {
    alignas(16) float f[4];
    _mm_store_ps(f, v);
    return f[lane & 3u];
}

inline void enforce_vu0_invariants(ps2::ee::EEContext& ctx) noexcept {
    ctx.vu0_vf[0] = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    ctx.vu0_vi[0] = 0u;
}

// PS2 non-IEEE 754 COP1 saturating CVT.W.S (overflow clamps to 0x7FFFFFFF, never x86 0x80000000)
[[nodiscard]] inline int32_t ps2_fpu_cvt_w_s(float v) noexcept {
    const float nv = ps2::vu1::vu_clamp_finite_scalar(v);
    if (nv >= 2147483648.0f) {
        return std::numeric_limits<int32_t>::max(); // 0x7FFFFFFF
    }
    if (nv < -2147483648.0f) {
        return std::numeric_limits<int32_t>::min(); // 0x80000000
    }
    return static_cast<int32_t>(std::trunc(nv));
}

[[nodiscard]] inline float ps2_fpu_add(float a, float b) noexcept {
    return ps2::vu1::vu_clamp_finite_scalar(
        ps2::vu1::vu_clamp_finite_scalar(a) + ps2::vu1::vu_clamp_finite_scalar(b));
}

[[nodiscard]] inline float ps2_fpu_sub(float a, float b) noexcept {
    return ps2::vu1::vu_clamp_finite_scalar(
        ps2::vu1::vu_clamp_finite_scalar(a) - ps2::vu1::vu_clamp_finite_scalar(b));
}

[[nodiscard]] inline float ps2_fpu_mul(float a, float b) noexcept {
    return ps2::vu1::vu_clamp_finite_scalar(
        ps2::vu1::vu_clamp_finite_scalar(a) * ps2::vu1::vu_clamp_finite_scalar(b));
}

[[nodiscard]] inline int32_t clamp_s32(int64_t v) noexcept {
    if (v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::max();
    }
    if (v < static_cast<int64_t>(std::numeric_limits<int32_t>::min())) {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(v);
}

[[nodiscard]] inline int16_t clamp_s16(int32_t v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

[[nodiscard]] inline uint32_t count_leading_sign_bits32(int32_t v) noexcept {
    const uint32_t u = static_cast<uint32_t>(v);
    const uint32_t norm = ((u & 0x80000000u) != 0u) ? ~u : u;
    if (norm == 0u) return 31u;
    return static_cast<uint32_t>(std::countl_zero(norm) - 1);
}

} // namespace

// ============================================================================
// R5900Decoder::decode
// ============================================================================
R5900DecodedInsn R5900Decoder::decode(uint32_t word, uint32_t pc) noexcept {
    R5900DecodedInsn d{};
    d.pc       = pc;
    d.raw      = word;
    d.rs       = static_cast<uint8_t>((word >> 21u) & 0x1Fu);
    d.rt       = static_cast<uint8_t>((word >> 16u) & 0x1Fu);
    d.rd       = static_cast<uint8_t>((word >> 11u) & 0x1Fu);
    d.sa       = static_cast<uint8_t>((word >> 6u) & 0x1Fu);
    d.imm_u16  = static_cast<uint16_t>(word & 0xFFFFu);
    d.imm_s16  = static_cast<int16_t>(d.imm_u16);
    d.target26 = word & 0x03FFFFFFu;

    if (word == 0u) {
        d.op         = R5900Op::Nop;
        d.cycle_cost = 1u;
        return d;
    }

    const uint32_t opcode = (word >> 26u) & 0x3Fu;
    const uint32_t funct  = word & 0x3Fu;

    auto set_r_alu = [&](R5900Op op, uint8_t cost = 1u) noexcept {
        d.op             = op;
        d.cycle_cost     = cost;
        d.gpr_read_mask  = gpr_bit(d.rs) | gpr_bit(d.rt);
        d.gpr_write_mask = gpr_bit(d.rd);
    };

    auto set_r_shift = [&](R5900Op op) noexcept {
        d.op             = op;
        d.cycle_cost     = 1u;
        d.gpr_read_mask  = gpr_bit(d.rt);
        d.gpr_write_mask = gpr_bit(d.rd);
    };

    auto set_i_alu = [&](R5900Op op) noexcept {
        d.op             = op;
        d.cycle_cost     = 1u;
        d.gpr_read_mask  = gpr_bit(d.rs);
        d.gpr_write_mask = gpr_bit(d.rt);
    };

    auto set_mmi_rw128 = [&](R5900Op op, bool reads_rs, bool reads_rt, uint8_t cost = 1u) noexcept {
        d.op              = op;
        d.cycle_cost      = cost;
        const uint32_t rm = (reads_rs ? gpr_bit(d.rs) : 0u) | (reads_rt ? gpr_bit(d.rt) : 0u);
        d.gpr_read_mask   = rm;
        d.gpr_write_mask  = gpr_bit(d.rd);
        d.reads_128_mask  = rm;
        d.writes_128_mask = gpr_bit(d.rd);
    };

    switch (opcode) {
        case 0x00u: { // SPECIAL
            switch (funct) {
                case 0x00u: set_r_shift(R5900Op::SLL); break;
                case 0x02u: set_r_shift(R5900Op::SRL); break;
                case 0x03u: set_r_shift(R5900Op::SRA); break;
                case 0x04u: set_r_alu(R5900Op::SLLV); break;
                case 0x06u: set_r_alu(R5900Op::SRLV); break;
                case 0x07u: set_r_alu(R5900Op::SRAV); break;
                case 0x08u: // JR
                    d.op               = R5900Op::JR;
                    d.cycle_cost       = 2u;
                    d.is_jump          = true;
                    d.is_indirect_jump = true;
                    d.is_return        = (d.rs == 31u);
                    d.gpr_read_mask    = gpr_bit(d.rs);
                    break;
                case 0x09u: // JALR
                    d.op               = R5900Op::JALR;
                    d.cycle_cost       = 2u;
                    d.is_jump          = true;
                    d.is_call          = true;
                    d.is_indirect_jump = true;
                    d.gpr_read_mask    = gpr_bit(d.rs);
                    d.gpr_write_mask   = gpr_bit(d.rd);
                    break;
                case 0x0Au: set_r_alu(R5900Op::MOVZ); d.gpr_read_mask |= gpr_bit(d.rd); break;
                case 0x0Bu: set_r_alu(R5900Op::MOVN); d.gpr_read_mask |= gpr_bit(d.rd); break;
                case 0x0Cu:
                    d.op         = R5900Op::SYSCALL;
                    d.cycle_cost = 4u;
                    d.is_syscall = true;
                    break;
                case 0x0Du:
                    d.op               = R5900Op::BREAK;
                    d.cycle_cost       = 4u;
                    d.is_trap_or_break = true;
                    break;
                case 0x0Fu:
                    d.op         = R5900Op::SYNC;
                    d.cycle_cost = 1u;
                    break;
                case 0x10u: d.op = R5900Op::MFHI; d.gpr_write_mask = gpr_bit(d.rd); break;
                case 0x11u: d.op = R5900Op::MTHI; d.gpr_read_mask  = gpr_bit(d.rs); break;
                case 0x12u: d.op = R5900Op::MFLO; d.gpr_write_mask = gpr_bit(d.rd); break;
                case 0x13u: d.op = R5900Op::MTLO; d.gpr_read_mask  = gpr_bit(d.rs); break;
                case 0x14u: set_r_alu(R5900Op::DSLLV); break;
                case 0x16u: set_r_alu(R5900Op::DSRLV); break;
                case 0x17u: set_r_alu(R5900Op::DSRAV); break;
                case 0x18u: set_r_alu(R5900Op::MULT, 2u); break;  // R5900 writes LO & rd
                case 0x19u: set_r_alu(R5900Op::MULTU, 2u); break; // R5900 writes LO & rd
                case 0x1Au:
                    d.op            = R5900Op::DIV;
                    d.cycle_cost    = 12u;
                    d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                    break;
                case 0x1Bu:
                    d.op            = R5900Op::DIVU;
                    d.cycle_cost    = 12u;
                    d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                    break;
                case 0x20u: set_r_alu(R5900Op::ADD); break;
                case 0x21u: set_r_alu(R5900Op::ADDU); break;
                case 0x22u: set_r_alu(R5900Op::SUB); break;
                case 0x23u: set_r_alu(R5900Op::SUBU); break;
                case 0x24u: set_r_alu(R5900Op::AND); break;
                case 0x25u: set_r_alu(R5900Op::OR); break;
                case 0x26u: set_r_alu(R5900Op::XOR); break;
                case 0x27u: set_r_alu(R5900Op::NOR); break;
                case 0x28u: d.op = R5900Op::MFSA; d.gpr_write_mask = gpr_bit(d.rd); break;
                case 0x29u: d.op = R5900Op::MTSA; d.gpr_read_mask  = gpr_bit(d.rs); break;
                case 0x2Au: set_r_alu(R5900Op::SLT); break;
                case 0x2Bu: set_r_alu(R5900Op::SLTU); break;
                case 0x2Cu: set_r_alu(R5900Op::DADD); break;
                case 0x2Du: set_r_alu(R5900Op::DADDU); break;
                case 0x2Eu: set_r_alu(R5900Op::DSUB); break;
                case 0x2Fu: set_r_alu(R5900Op::DSUBU); break;
                case 0x30u: d.op = R5900Op::TGE;  d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x31u: d.op = R5900Op::TGEU; d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x32u: d.op = R5900Op::TLT;  d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x33u: d.op = R5900Op::TLTU; d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x34u: d.op = R5900Op::TEQ;  d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x36u: d.op = R5900Op::TNE;  d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x38u: set_r_shift(R5900Op::DSLL); break;
                case 0x3Au: set_r_shift(R5900Op::DSRL); break;
                case 0x3Bu: set_r_shift(R5900Op::DSRA); break;
                case 0x3Cu: set_r_shift(R5900Op::DSLL32); break;
                case 0x3Eu: set_r_shift(R5900Op::DSRL32); break;
                case 0x3Fu: set_r_shift(R5900Op::DSRA32); break;
                default: break;
            }
            break;
        }

        case 0x01u: { // REGIMM
            switch (d.rt) {
                case 0x00u: d.op = R5900Op::BLTZ;    d.is_branch = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x01u: d.op = R5900Op::BGEZ;    d.is_branch = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x02u: d.op = R5900Op::BLTZL;   d.is_branch = true; d.is_branch_likely = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x03u: d.op = R5900Op::BGEZL;   d.is_branch = true; d.is_branch_likely = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x08u: d.op = R5900Op::TGEI;    d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x09u: d.op = R5900Op::TGEIU;   d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x0Au: d.op = R5900Op::TLTI;    d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x0Bu: d.op = R5900Op::TLTIU;   d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x0Cu: d.op = R5900Op::TEQI;    d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x0Eu: d.op = R5900Op::TNEI;    d.is_trap_or_break = true; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x10u: d.op = R5900Op::BLTZAL;  d.is_branch = true; d.is_call = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(31u); break;
                case 0x11u: d.op = R5900Op::BGEZAL;  d.is_branch = true; d.is_call = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(31u); break;
                case 0x12u: d.op = R5900Op::BLTZALL; d.is_branch = true; d.is_branch_likely = true; d.is_call = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(31u); break;
                case 0x13u: d.op = R5900Op::BGEZALL; d.is_branch = true; d.is_branch_likely = true; d.is_call = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(31u); break;
                case 0x18u: d.op = R5900Op::MTSAB;   d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs); break;
                case 0x19u: d.op = R5900Op::MTSAH;   d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs); break;
                default: break;
            }
            break;
        }

        case 0x02u: d.op = R5900Op::J;    d.is_jump = true; d.cycle_cost = 2u; break;
        case 0x03u: d.op = R5900Op::JAL;  d.is_jump = true; d.is_call = true; d.cycle_cost = 2u; d.gpr_write_mask = gpr_bit(31u); break;
        case 0x04u: d.op = R5900Op::BEQ;  d.is_branch = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x05u: d.op = R5900Op::BNE;  d.is_branch = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x06u: d.op = R5900Op::BLEZ; d.is_branch = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
        case 0x07u: d.op = R5900Op::BGTZ; d.is_branch = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;

        case 0x08u: set_i_alu(R5900Op::ADDI); break;
        case 0x09u: set_i_alu(R5900Op::ADDIU); break;
        case 0x0Au: set_i_alu(R5900Op::SLTI); break;
        case 0x0Bu: set_i_alu(R5900Op::SLTIU); break;
        case 0x0Cu: set_i_alu(R5900Op::ANDI); break;
        case 0x0Du: set_i_alu(R5900Op::ORI); break;
        case 0x0Eu: set_i_alu(R5900Op::XORI); break;
        case 0x0Fu: d.op = R5900Op::LUI; d.cycle_cost = 1u; d.gpr_write_mask = gpr_bit(d.rt); break;

        case 0x10u: { // COP0
            d.cop_fmt = d.rs;
            switch (d.rs) {
                case 0x00u: d.op = R5900Op::MFC0; d.gpr_write_mask = gpr_bit(d.rt); break;
                case 0x04u: d.op = R5900Op::MTC0; d.gpr_read_mask  = gpr_bit(d.rt); break;
                case 0x08u:
                    d.is_branch  = true;
                    d.cycle_cost = 2u;
                    if (d.rt == 0u)      d.op = R5900Op::BC0F;
                    else if (d.rt == 1u) d.op = R5900Op::BC0T;
                    else if (d.rt == 2u) { d.op = R5900Op::BC0FL; d.is_branch_likely = true; }
                    else if (d.rt == 3u) { d.op = R5900Op::BC0TL; d.is_branch_likely = true; }
                    else                 d.is_branch = false;
                    break;
                case 0x10u:
                    switch (funct) {
                        case 0x01u: d.op = R5900Op::TLBR; break;
                        case 0x02u: d.op = R5900Op::TLBWI; break;
                        case 0x06u: d.op = R5900Op::TLBWR; break;
                        case 0x08u: d.op = R5900Op::TLBP; break;
                        case 0x18u: d.op = R5900Op::ERET; d.is_return = true; d.cycle_cost = 4u; break;
                        case 0x38u: d.op = R5900Op::EI; break;
                        case 0x39u: d.op = R5900Op::DI; break;
                        default: break;
                    }
                    break;
                default: break;
            }
            break;
        }

        case 0x11u: { // COP1 (PS2 Non-IEEE 754 FPU)
            d.cop_fmt = d.rs;
            switch (d.rs) {
                case 0x00u: d.op = R5900Op::MFC1; d.gpr_write_mask = gpr_bit(d.rt); break;
                case 0x02u: d.op = R5900Op::CFC1; d.gpr_write_mask = gpr_bit(d.rt); break;
                case 0x04u: d.op = R5900Op::MTC1; d.gpr_read_mask  = gpr_bit(d.rt); break;
                case 0x06u: d.op = R5900Op::CTC1; d.gpr_read_mask  = gpr_bit(d.rt); break;
                case 0x08u:
                    d.is_branch  = true;
                    d.cycle_cost = 2u;
                    if (d.rt == 0u)      d.op = R5900Op::BC1F;
                    else if (d.rt == 1u) d.op = R5900Op::BC1T;
                    else if (d.rt == 2u) { d.op = R5900Op::BC1FL; d.is_branch_likely = true; }
                    else if (d.rt == 3u) { d.op = R5900Op::BC1TL; d.is_branch_likely = true; }
                    else                 d.is_branch = false;
                    break;
                case 0x10u: { // FMT_S
                    switch (funct) {
                        case 0x00u: d.op = R5900Op::ADD_S;   d.cycle_cost = 1u; break;
                        case 0x01u: d.op = R5900Op::SUB_S;   d.cycle_cost = 1u; break;
                        case 0x02u: d.op = R5900Op::MUL_S;   d.cycle_cost = 2u; break;
                        case 0x03u: d.op = R5900Op::DIV_S;   d.cycle_cost = 4u; break;
                        case 0x04u: d.op = R5900Op::SQRT_S;  d.cycle_cost = 4u; break;
                        case 0x05u: d.op = R5900Op::ABS_S;   d.cycle_cost = 1u; break;
                        case 0x06u: d.op = R5900Op::MOV_S;   d.cycle_cost = 1u; break;
                        case 0x07u: d.op = R5900Op::NEG_S;   d.cycle_cost = 1u; break;
                        case 0x16u: d.op = R5900Op::RSQRT_S; d.cycle_cost = 4u; break;
                        case 0x18u: d.op = R5900Op::ADDA_S;  d.cycle_cost = 1u; break;
                        case 0x19u: d.op = R5900Op::SUBA_S;  d.cycle_cost = 1u; break;
                        case 0x1Au: d.op = R5900Op::MULA_S;  d.cycle_cost = 2u; break;
                        case 0x1Cu: d.op = R5900Op::MADD_S;  d.cycle_cost = 2u; break;
                        case 0x1Du: d.op = R5900Op::MSUB_S;  d.cycle_cost = 2u; break;
                        case 0x1Eu: d.op = R5900Op::MADDA_S; d.cycle_cost = 2u; break;
                        case 0x1Fu: d.op = R5900Op::MSUBA_S; d.cycle_cost = 2u; break;
                        case 0x24u: d.op = R5900Op::CVT_W_S; d.cycle_cost = 1u; break;
                        case 0x28u: d.op = R5900Op::MAX_S;   d.cycle_cost = 1u; break;
                        case 0x29u: d.op = R5900Op::MIN_S;   d.cycle_cost = 1u; break;
                        case 0x30u: d.op = R5900Op::C_F_S;   d.cycle_cost = 1u; break;
                        case 0x32u: d.op = R5900Op::C_EQ_S;  d.cycle_cost = 1u; break;
                        case 0x34u: d.op = R5900Op::C_LT_S;  d.cycle_cost = 1u; break;
                        case 0x36u: d.op = R5900Op::C_LE_S;  d.cycle_cost = 1u; break;
                        default: break;
                    }
                    break;
                }
                case 0x14u: // FMT_W
                    if (funct == 0x20u) {
                        d.op         = R5900Op::CVT_S_W;
                        d.cycle_cost = 1u;
                    }
                    break;
                default: break;
            }
            break;
        }

        case 0x12u: { // COP2 (VU0 Macro Mode)
            d.cop_fmt = d.rs;
            if ((d.rs & 0x10u) == 0u) {
                switch (d.rs) {
                    case 0x01u:
                        d.op              = R5900Op::QMFC2;
                        d.cycle_cost      = 2u;
                        d.gpr_write_mask  = gpr_bit(d.rt);
                        d.writes_128_mask = gpr_bit(d.rt);
                        break;
                    case 0x02u:
                        d.op             = R5900Op::CFC2;
                        d.cycle_cost     = 1u;
                        d.gpr_write_mask = gpr_bit(d.rt);
                        break;
                    case 0x05u:
                        d.op             = R5900Op::QMTC2;
                        d.cycle_cost     = 2u;
                        d.gpr_read_mask  = gpr_bit(d.rt);
                        d.reads_128_mask = gpr_bit(d.rt);
                        break;
                    case 0x06u:
                        d.op            = R5900Op::CTC2;
                        d.cycle_cost    = 1u;
                        d.gpr_read_mask = gpr_bit(d.rt);
                        break;
                    case 0x08u:
                        d.is_branch  = true;
                        d.cycle_cost = 2u;
                        if (d.rt == 0u)      d.op = R5900Op::BC2F;
                        else if (d.rt == 1u) d.op = R5900Op::BC2T;
                        else if (d.rt == 2u) { d.op = R5900Op::BC2FL; d.is_branch_likely = true; }
                        else if (d.rt == 3u) { d.op = R5900Op::BC2TL; d.is_branch_likely = true; }
                        else                 d.is_branch = false;
                        break;
                    default: break;
                }
            } else {
                d.vu_dest_mask = static_cast<uint8_t>((word >> 21u) & 0xFu);
                d.bc           = static_cast<uint8_t>(funct & 0x3u);
                d.cycle_cost   = 2u;
                if (funct <= 0x03u)      d.op = R5900Op::VADD_BC;
                else if (funct <= 0x07u) d.op = R5900Op::VSUB_BC;
                else if (funct <= 0x0Bu) d.op = R5900Op::VMADD_BC;
                else if (funct <= 0x0Fu) d.op = R5900Op::VMSUB_BC;
                else if (funct <= 0x13u) d.op = R5900Op::VMAX_BC;
                else if (funct <= 0x17u) d.op = R5900Op::VMINI_BC;
                else if (funct <= 0x1Bu) d.op = R5900Op::VMUL_BC;
                else if (funct == 0x1Cu) d.op = R5900Op::VMULq;
                else if (funct == 0x1Du) d.op = R5900Op::VMAXi;
                else if (funct == 0x1Eu) d.op = R5900Op::VMULi;
                else if (funct == 0x1Fu) d.op = R5900Op::VMINIi;
                else if (funct == 0x20u) d.op = R5900Op::VADDq;
                else if (funct == 0x21u) d.op = R5900Op::VMADDq;
                else if (funct == 0x22u) d.op = R5900Op::VADDi;
                else if (funct == 0x23u) d.op = R5900Op::VMADDi;
                else if (funct == 0x24u) d.op = R5900Op::VSUBq;
                else if (funct == 0x25u) d.op = R5900Op::VMSUBq;
                else if (funct == 0x26u) d.op = R5900Op::VSUBi;
                else if (funct == 0x27u) d.op = R5900Op::VMSUBi;
                else if (funct == 0x28u) d.op = R5900Op::VADD;
                else if (funct == 0x29u) d.op = R5900Op::VMADD;
                else if (funct == 0x2Au) d.op = R5900Op::VMUL;
                else if (funct == 0x2Bu) d.op = R5900Op::VMAX;
                else if (funct == 0x2Cu) d.op = R5900Op::VSUB;
                else if (funct == 0x2Du) d.op = R5900Op::VMSUB;
                else if (funct == 0x2Eu) d.op = R5900Op::VOPMSUB;
                else if (funct == 0x2Fu) d.op = R5900Op::VMINI;
                else if (funct == 0x30u) d.op = R5900Op::VIADD;
                else if (funct == 0x31u) d.op = R5900Op::VISUB;
                else if (funct == 0x32u) d.op = R5900Op::VIADDI;
                else if (funct == 0x34u) d.op = R5900Op::VIAND;
                else if (funct == 0x35u) d.op = R5900Op::VIOR;
                else if (funct == 0x38u) { d.op = R5900Op::VCALLMS;  d.cycle_cost = 4u; }
                else if (funct == 0x39u) { d.op = R5900Op::VCALLMSR; d.cycle_cost = 4u; }
                else if (funct >= 0x3Cu) { // COP2 SPECIAL2
                    const uint32_t sp2 = (static_cast<uint32_t>(d.sa) << 2u) | (funct & 0x3u);
                    switch (sp2) {
                        case 0x00u: case 0x01u: case 0x02u: case 0x03u: d.op = R5900Op::VADDA_BC; break;
                        case 0x04u: case 0x05u: case 0x06u: case 0x07u: d.op = R5900Op::VSUBA_BC; break;
                        case 0x08u: case 0x09u: case 0x0Au: case 0x0Bu: d.op = R5900Op::VMADDA_BC; break;
                        case 0x0Cu: case 0x0Du: case 0x0Eu: case 0x0Fu: d.op = R5900Op::VMSUBA_BC; break;
                        case 0x10u: d.op = R5900Op::VITOF0; break;
                        case 0x11u: d.op = R5900Op::VITOF4; break;
                        case 0x12u: d.op = R5900Op::VITOF12; break;
                        case 0x13u: d.op = R5900Op::VITOF15; break;
                        case 0x14u: d.op = R5900Op::VFTOI0; break;
                        case 0x15u: d.op = R5900Op::VFTOI4; break;
                        case 0x16u: d.op = R5900Op::VFTOI12; break;
                        case 0x17u: d.op = R5900Op::VFTOI15; break;
                        case 0x18u: case 0x19u: case 0x1Au: case 0x1Bu: d.op = R5900Op::VMULA_BC; break;
                        case 0x1Cu: d.op = R5900Op::VMULAq; break;
                        case 0x1Du: d.op = R5900Op::VABS; break;
                        case 0x1Eu: d.op = R5900Op::VMULAi; break;
                        case 0x1Fu: d.op = R5900Op::VCLIPw; break;
                        case 0x20u: d.op = R5900Op::VADDAq; break;
                        case 0x21u: d.op = R5900Op::VMADDAq; break;
                        case 0x22u: d.op = R5900Op::VADDAi; break;
                        case 0x23u: d.op = R5900Op::VMADDAi; break;
                        case 0x24u: d.op = R5900Op::VSUBAq; break;
                        case 0x25u: d.op = R5900Op::VMSUBAq; break;
                        case 0x26u: d.op = R5900Op::VSUBAi; break;
                        case 0x27u: d.op = R5900Op::VMSUBAi; break;
                        case 0x28u: d.op = R5900Op::VADDA; break;
                        case 0x29u: d.op = R5900Op::VMADDA; break;
                        case 0x2Au: d.op = R5900Op::VMULA; break;
                        case 0x2Cu: d.op = R5900Op::VSUBA; break;
                        case 0x2Du: d.op = R5900Op::VMSUBA; break;
                        case 0x2Eu: d.op = R5900Op::VOPMULA; break;
                        case 0x2Fu: d.op = R5900Op::VNOP; d.cycle_cost = 1u; break;
                        case 0x30u: d.op = R5900Op::VMOVE; d.cycle_cost = 1u; break;
                        case 0x31u: d.op = R5900Op::VMR32; d.cycle_cost = 1u; break;
                        case 0x34u: d.op = R5900Op::VLQI; break;
                        case 0x35u: d.op = R5900Op::VSQI; break;
                        case 0x36u: d.op = R5900Op::VLQD; break;
                        case 0x37u: d.op = R5900Op::VSQD; break;
                        case 0x38u: d.op = R5900Op::VDIV;   d.cycle_cost = 4u; break;
                        case 0x39u: d.op = R5900Op::VSQRT;  d.cycle_cost = 4u; break;
                        case 0x3Au: d.op = R5900Op::VRSQRT; d.cycle_cost = 4u; break;
                        case 0x3Bu: d.op = R5900Op::VWAITQ; d.cycle_cost = 1u; break;
                        case 0x3Cu: d.op = R5900Op::VMTIR;  d.cycle_cost = 1u; break;
                        case 0x3Du: d.op = R5900Op::VMFIR;  d.cycle_cost = 1u; break;
                        case 0x3Eu: d.op = R5900Op::VILWR; break;
                        case 0x3Fu: d.op = R5900Op::VISWR; break;
                        case 0x40u: d.op = R5900Op::VRNEXT; break;
                        case 0x41u: d.op = R5900Op::VRGET; break;
                        case 0x42u: d.op = R5900Op::VRINIT; break;
                        case 0x43u: d.op = R5900Op::VRXOR; break;
                        default: break;
                    }
                }
            }
            break;
        }

        case 0x14u: d.op = R5900Op::BEQL;  d.is_branch = true; d.is_branch_likely = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x15u: d.op = R5900Op::BNEL;  d.is_branch = true; d.is_branch_likely = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x16u: d.op = R5900Op::BLEZL; d.is_branch = true; d.is_branch_likely = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
        case 0x17u: d.op = R5900Op::BGTZL; d.is_branch = true; d.is_branch_likely = true; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;

        case 0x18u: set_i_alu(R5900Op::DADDI); break;
        case 0x19u: set_i_alu(R5900Op::DADDIU); break;
        case 0x1Au: d.op = R5900Op::LDL; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x1Bu: d.op = R5900Op::LDR; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); d.gpr_write_mask = gpr_bit(d.rt); break;

        case 0x1Cu: { // MMI root (Opcode 0x1C)
            switch (funct) {
                case 0x00u: set_r_alu(R5900Op::MADD, 2u); break;
                case 0x01u: set_r_alu(R5900Op::MADDU, 2u); break;
                case 0x04u: d.op = R5900Op::PLZCW; d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rd); break;
                case 0x08u: { // MMI0
                    switch (d.sa) {
                        case 0x00u: set_mmi_rw128(R5900Op::PADDW,  true, true); break;
                        case 0x01u: set_mmi_rw128(R5900Op::PSUBW,  true, true); break;
                        case 0x02u: set_mmi_rw128(R5900Op::PCGTW,  true, true); break;
                        case 0x03u: set_mmi_rw128(R5900Op::PMAXW,  true, true); break;
                        case 0x04u: set_mmi_rw128(R5900Op::PADDH,  true, true); break;
                        case 0x05u: set_mmi_rw128(R5900Op::PSUBH,  true, true); break;
                        case 0x06u: set_mmi_rw128(R5900Op::PCGTH,  true, true); break;
                        case 0x07u: set_mmi_rw128(R5900Op::PMAXH,  true, true); break;
                        case 0x08u: set_mmi_rw128(R5900Op::PADDB,  true, true); break;
                        case 0x09u: set_mmi_rw128(R5900Op::PSUBB,  true, true); break;
                        case 0x0Au: set_mmi_rw128(R5900Op::PCGTB,  true, true); break;
                        case 0x10u: set_mmi_rw128(R5900Op::PADDSW, true, true); break;
                        case 0x11u: set_mmi_rw128(R5900Op::PSUBSW, true, true); break;
                        case 0x12u:
                            d.op = R5900Op::PEXTLW; d.cycle_cost = 1u;
                            d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                            d.gpr_write_mask = gpr_bit(d.rd);
                            d.writes_128_mask = gpr_bit(d.rd);
                            break;
                        case 0x13u: set_mmi_rw128(R5900Op::PPACW,  true, true); break;
                        case 0x14u: set_mmi_rw128(R5900Op::PADDSH, true, true); break;
                        case 0x15u: set_mmi_rw128(R5900Op::PSUBSH, true, true); break;
                        case 0x16u:
                            d.op = R5900Op::PEXTLH; d.cycle_cost = 1u;
                            d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                            d.gpr_write_mask = gpr_bit(d.rd);
                            d.writes_128_mask = gpr_bit(d.rd);
                            break;
                        case 0x17u: set_mmi_rw128(R5900Op::PPACH,  true, true); break;
                        case 0x18u: set_mmi_rw128(R5900Op::PADDSB, true, true); break;
                        case 0x19u: set_mmi_rw128(R5900Op::PSUBSB, true, true); break;
                        case 0x1Au:
                            d.op = R5900Op::PEXTLB; d.cycle_cost = 1u;
                            d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                            d.gpr_write_mask = gpr_bit(d.rd);
                            d.writes_128_mask = gpr_bit(d.rd);
                            break;
                        case 0x1Bu: set_mmi_rw128(R5900Op::PPACB,  true, true); break;
                        case 0x1Eu: set_mmi_rw128(R5900Op::PEXT5,  false, true); break;
                        case 0x1Fu: set_mmi_rw128(R5900Op::PPAC5,  false, true); break;
                        default: break;
                    }
                    break;
                }
                case 0x09u: { // MMI2
                    switch (d.sa) {
                        case 0x00u: set_mmi_rw128(R5900Op::PMADDW, true, true, 2u); break;
                        case 0x02u: set_mmi_rw128(R5900Op::PSLLVW, true, true, 2u); break;
                        case 0x03u: set_mmi_rw128(R5900Op::PSRLVW, true, true, 2u); break;
                        case 0x04u: set_mmi_rw128(R5900Op::PMSUBW, true, true, 2u); break;
                        case 0x08u: set_mmi_rw128(R5900Op::PMFHI,  false, false, 1u); break;
                        case 0x09u: set_mmi_rw128(R5900Op::PMFLO,  false, false, 1u); break;
                        case 0x0Au: set_mmi_rw128(R5900Op::PINTH,  true, true, 1u); break;
                        case 0x0Cu: set_mmi_rw128(R5900Op::PMULTW, true, true, 2u); break;
                        case 0x0Du:
                            d.op = R5900Op::PDIVW; d.cycle_cost = 12u;
                            d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                            d.reads_128_mask = d.gpr_read_mask;
                            break;
                        case 0x0Eu:
                            d.op = R5900Op::PCPYLD; d.cycle_cost = 1u;
                            d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                            d.gpr_write_mask = gpr_bit(d.rd);
                            d.writes_128_mask = gpr_bit(d.rd);
                            break;
                        case 0x10u: set_mmi_rw128(R5900Op::PMADDH, true, true, 2u); break;
                        case 0x11u: set_mmi_rw128(R5900Op::PHMADH, true, true, 2u); break;
                        case 0x12u: set_mmi_rw128(R5900Op::PAND,   true, true, 1u); break;
                        case 0x13u: set_mmi_rw128(R5900Op::PXOR,   true, true, 1u); break;
                        case 0x14u: set_mmi_rw128(R5900Op::PMSUBH, true, true, 2u); break;
                        case 0x15u: set_mmi_rw128(R5900Op::PHMSBH, true, true, 2u); break;
                        case 0x1Au: set_mmi_rw128(R5900Op::PEXEH,  false, true, 1u); break;
                        case 0x1Bu: set_mmi_rw128(R5900Op::PREVH,  false, true, 1u); break;
                        case 0x1Cu: set_mmi_rw128(R5900Op::PMULTH, true, true, 2u); break;
                        case 0x1Du:
                            d.op = R5900Op::PDIVBW; d.cycle_cost = 12u;
                            d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                            d.reads_128_mask = gpr_bit(d.rs);
                            break;
                        case 0x1Eu: set_mmi_rw128(R5900Op::PEXEW,  false, true, 1u); break;
                        case 0x1Fu: set_mmi_rw128(R5900Op::PROT3W, false, true, 1u); break;
                        default: break;
                    }
                    break;
                }
                case 0x10u: d.op = R5900Op::MFHI1; d.gpr_write_mask = gpr_bit(d.rd); break;
                case 0x11u: d.op = R5900Op::MTHI1; d.gpr_read_mask  = gpr_bit(d.rs); break;
                case 0x12u: d.op = R5900Op::MFLO1; d.gpr_write_mask = gpr_bit(d.rd); break;
                case 0x13u: d.op = R5900Op::MTLO1; d.gpr_read_mask  = gpr_bit(d.rs); break;
                case 0x18u: set_r_alu(R5900Op::MULT1, 2u); break;
                case 0x19u: set_r_alu(R5900Op::MULTU1, 2u); break;
                case 0x1Au: d.op = R5900Op::DIV1;  d.cycle_cost = 12u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x1Bu: d.op = R5900Op::DIVU1; d.cycle_cost = 12u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
                case 0x20u: set_r_alu(R5900Op::MADD1, 2u); break;
                case 0x21u: set_r_alu(R5900Op::MADDU1, 2u); break;
                case 0x28u: { // MMI1
                    switch (d.sa) {
                        case 0x01u: set_mmi_rw128(R5900Op::PABSW,  false, true); break;
                        case 0x02u: set_mmi_rw128(R5900Op::PCEQW,  true, true); break;
                        case 0x03u: set_mmi_rw128(R5900Op::PMINW,  true, true); break;
                        case 0x04u: set_mmi_rw128(R5900Op::PADSBH, true, true); break;
                        case 0x05u: set_mmi_rw128(R5900Op::PABSH,  false, true); break;
                        case 0x06u: set_mmi_rw128(R5900Op::PCEQH,  true, true); break;
                        case 0x07u: set_mmi_rw128(R5900Op::PMINH,  true, true); break;
                        case 0x0Au: set_mmi_rw128(R5900Op::PCEQB,  true, true); break;
                        case 0x10u: set_mmi_rw128(R5900Op::PADDUW, true, true); break;
                        case 0x11u: set_mmi_rw128(R5900Op::PSUBUW, true, true); break;
                        case 0x12u: set_mmi_rw128(R5900Op::PEXTUW, true, true); break;
                        case 0x14u: set_mmi_rw128(R5900Op::PADDUH, true, true); break;
                        case 0x15u: set_mmi_rw128(R5900Op::PSUBUH, true, true); break;
                        case 0x16u: set_mmi_rw128(R5900Op::PEXTUH, true, true); break;
                        case 0x18u: set_mmi_rw128(R5900Op::PADDUB, true, true); break;
                        case 0x19u: set_mmi_rw128(R5900Op::PSUBUB, true, true); break;
                        case 0x1Au: set_mmi_rw128(R5900Op::PEXTUB, true, true); break;
                        case 0x1Bu: set_mmi_rw128(R5900Op::QFSRV,  true, true, 2u); break;
                        default: break;
                    }
                    break;
                }
                case 0x29u: { // MMI3
                    switch (d.sa) {
                        case 0x00u: set_mmi_rw128(R5900Op::PMADDUW, true, true, 2u); break;
                        case 0x03u: set_mmi_rw128(R5900Op::PSRAVW,  true, true, 2u); break;
                        case 0x08u:
                            d.op = R5900Op::PMTHI; d.cycle_cost = 1u;
                            d.gpr_read_mask = gpr_bit(d.rs); d.reads_128_mask = gpr_bit(d.rs);
                            break;
                        case 0x09u:
                            d.op = R5900Op::PMTLO; d.cycle_cost = 1u;
                            d.gpr_read_mask = gpr_bit(d.rs); d.reads_128_mask = gpr_bit(d.rs);
                            break;
                        case 0x0Au: set_mmi_rw128(R5900Op::PINTEH,  true, true); break;
                        case 0x0Cu: set_mmi_rw128(R5900Op::PMULTUW, true, true, 2u); break;
                        case 0x0Du:
                            d.op = R5900Op::PDIVUW; d.cycle_cost = 12u;
                            d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt);
                            d.reads_128_mask = d.gpr_read_mask;
                            break;
                        case 0x0Eu: set_mmi_rw128(R5900Op::PCPYUD,  true, true); break;
                        case 0x12u: set_mmi_rw128(R5900Op::POR,     true, true); break;
                        case 0x13u: set_mmi_rw128(R5900Op::PNOR,    true, true); break;
                        case 0x1Au: set_mmi_rw128(R5900Op::PEXCH,   false, true); break;
                        case 0x1Bu: set_mmi_rw128(R5900Op::PCPYH,   false, true); break;
                        case 0x1Eu: set_mmi_rw128(R5900Op::PEXCW,   false, true); break;
                        default: break;
                    }
                    break;
                }
                case 0x30u: set_mmi_rw128(R5900Op::PMFHL, false, false, 1u); break;
                case 0x31u:
                    d.op = R5900Op::PMTHL; d.cycle_cost = 1u;
                    d.gpr_read_mask = gpr_bit(d.rs); d.reads_128_mask = gpr_bit(d.rs);
                    break;
                case 0x34u: set_mmi_rw128(R5900Op::PSLLH, false, true); break;
                case 0x36u: set_mmi_rw128(R5900Op::PSRLH, false, true); break;
                case 0x37u: set_mmi_rw128(R5900Op::PSRAH, false, true); break;
                case 0x3Cu: set_mmi_rw128(R5900Op::PSLLW, false, true); break;
                case 0x3Eu: set_mmi_rw128(R5900Op::PSRLW, false, true); break;
                case 0x3Fu: set_mmi_rw128(R5900Op::PSRAW, false, true); break;
                default: break;
            }
            break;
        }

        case 0x1Eu: // LQ (128-bit load)
            d.op              = R5900Op::LQ;
            d.cycle_cost      = 2u;
            d.gpr_read_mask   = gpr_bit(d.rs);
            d.gpr_write_mask  = gpr_bit(d.rt);
            d.writes_128_mask = gpr_bit(d.rt);
            break;
        case 0x1Fu: // SQ (128-bit store)
            d.op             = R5900Op::SQ;
            d.cycle_cost     = 2u;
            d.gpr_read_mask  = gpr_bit(d.rs) | gpr_bit(d.rt);
            d.reads_128_mask = gpr_bit(d.rt);
            break;

        case 0x20u: d.op = R5900Op::LB;  d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x21u: d.op = R5900Op::LH;  d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x22u: d.op = R5900Op::LWL; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x23u: d.op = R5900Op::LW;  d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x24u: d.op = R5900Op::LBU; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x25u: d.op = R5900Op::LHU; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x26u: d.op = R5900Op::LWR; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x27u: d.op = R5900Op::LWU; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rt); break;

        case 0x28u: d.op = R5900Op::SB;  d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x29u: d.op = R5900Op::SH;  d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x2Au: d.op = R5900Op::SWL; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x2Bu: d.op = R5900Op::SW;  d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x2Cu: d.op = R5900Op::SDL; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x2Du: d.op = R5900Op::SDR; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x2Eu: d.op = R5900Op::SWR; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        case 0x2Fu: d.op = R5900Op::CACHE; d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs); break;

        case 0x31u: d.op = R5900Op::LWC1; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
        case 0x33u: d.op = R5900Op::PREF; d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs); break;
        case 0x36u: d.op = R5900Op::LQC2; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
        case 0x37u: d.op = R5900Op::LD;   d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); d.gpr_write_mask = gpr_bit(d.rt); break;
        case 0x39u: d.op = R5900Op::SWC1; d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs); break;
        case 0x3Eu: d.op = R5900Op::SQC2; d.cycle_cost = 2u; d.gpr_read_mask = gpr_bit(d.rs); break;
        case 0x3Fu: d.op = R5900Op::SD;   d.cycle_cost = 1u; d.gpr_read_mask = gpr_bit(d.rs) | gpr_bit(d.rt); break;
        default: break;
    }

    return d;
}

const char* R5900Decoder::op_name(R5900Op op) noexcept {
    switch (op) {
        case R5900Op::Invalid: return "INVALID";
        case R5900Op::Nop:     return "NOP";
        case R5900Op::SLL:     return "SLL";
        case R5900Op::SRL:     return "SRL";
        case R5900Op::SRA:     return "SRA";
        case R5900Op::SLLV:    return "SLLV";
        case R5900Op::SRLV:    return "SRLV";
        case R5900Op::SRAV:    return "SRAV";
        case R5900Op::DSLL:    return "DSLL";
        case R5900Op::DSRL:    return "DSRL";
        case R5900Op::DSRA:    return "DSRA";
        case R5900Op::DSLL32:  return "DSLL32";
        case R5900Op::DSRL32:  return "DSRL32";
        case R5900Op::DSRA32:  return "DSRA32";
        case R5900Op::DSLLV:   return "DSLLV";
        case R5900Op::DSRLV:   return "DSRLV";
        case R5900Op::DSRAV:   return "DSRAV";
        case R5900Op::ADD:     return "ADD";
        case R5900Op::ADDU:    return "ADDU";
        case R5900Op::SUB:     return "SUB";
        case R5900Op::SUBU:    return "SUBU";
        case R5900Op::DADD:    return "DADD";
        case R5900Op::DADDU:   return "DADDU";
        case R5900Op::DSUB:    return "DSUB";
        case R5900Op::DSUBU:   return "DSUBU";
        case R5900Op::ADDI:    return "ADDI";
        case R5900Op::ADDIU:   return "ADDIU";
        case R5900Op::DADDI:   return "DADDI";
        case R5900Op::DADDIU:  return "DADDIU";
        case R5900Op::AND:     return "AND";
        case R5900Op::OR:      return "OR";
        case R5900Op::XOR:     return "XOR";
        case R5900Op::NOR:     return "NOR";
        case R5900Op::ANDI:    return "ANDI";
        case R5900Op::ORI:     return "ORI";
        case R5900Op::XORI:    return "XORI";
        case R5900Op::LUI:     return "LUI";
        case R5900Op::SLT:     return "SLT";
        case R5900Op::SLTU:    return "SLTU";
        case R5900Op::SLTI:    return "SLTI";
        case R5900Op::SLTIU:   return "SLTIU";
        case R5900Op::MOVZ:    return "MOVZ";
        case R5900Op::MOVN:    return "MOVN";
        case R5900Op::LB:      return "LB";
        case R5900Op::LBU:     return "LBU";
        case R5900Op::LH:      return "LH";
        case R5900Op::LHU:     return "LHU";
        case R5900Op::LW:      return "LW";
        case R5900Op::LWU:     return "LWU";
        case R5900Op::LD:      return "LD";
        case R5900Op::LQ:      return "LQ";
        case R5900Op::SB:      return "SB";
        case R5900Op::SH:      return "SH";
        case R5900Op::SW:      return "SW";
        case R5900Op::SD:      return "SD";
        case R5900Op::SQ:      return "SQ";
        case R5900Op::J:       return "J";
        case R5900Op::JAL:     return "JAL";
        case R5900Op::JR:      return "JR";
        case R5900Op::JALR:    return "JALR";
        case R5900Op::BEQ:     return "BEQ";
        case R5900Op::BNE:     return "BNE";
        case R5900Op::BEQL:    return "BEQL";
        case R5900Op::BNEL:    return "BNEL";
        case R5900Op::SYSCALL: return "SYSCALL";
        case R5900Op::MULT:    return "MULT";
        case R5900Op::MULTU:   return "MULTU";
        case R5900Op::MADD1:   return "MADD1";
        case R5900Op::PADDW:   return "PADDW";
        case R5900Op::PEXTLW:  return "PEXTLW";
        case R5900Op::PPACH:   return "PPACH";
        case R5900Op::PMAXH:   return "PMAXH";
        case R5900Op::PCPYLD:  return "PCPYLD";
        case R5900Op::PMADDUW: return "PMADDUW";
        case R5900Op::QFSRV:   return "QFSRV";
        case R5900Op::ADDA_S:  return "ADDA.S";
        case R5900Op::MADDA_S: return "MADDA.S";
        case R5900Op::MSUB_S:  return "MSUB.S";
        case R5900Op::RSQRT_S: return "RSQRT.S";
        case R5900Op::CVT_W_S: return "CVT.W.S";
        case R5900Op::LQC2:    return "LQC2";
        case R5900Op::SQC2:    return "SQC2";
        case R5900Op::VCLIPw:  return "VCLIPw";
        default:               return "R5900_OP";
    }
}

// ============================================================================
// R5900RefInterpreter::step_single
// ============================================================================
bool R5900RefInterpreter::step_single(const R5900DecodedInsn& insn,
                                      ps2::ee::EEContext& ctx,
                                      ps2::ee::FastMemArena& arena,
                                      ps2::ee::EeKernel* kernel,
                                      bool& out_branch_taken,
                                      uint32_t& out_target_pc) {
    out_branch_taken = false;
    out_target_pc    = insn.pc + 4u;

    const uint64_t rs64 = ctx.gpr_u64(insn.rs);
    const uint64_t rt64 = ctx.gpr_u64(insn.rt);
    const uint32_t rs32 = static_cast<uint32_t>(rs64);
    const uint32_t rt32 = static_cast<uint32_t>(rt64);
    const int64_t  rs_s64 = static_cast<int64_t>(rs64);
    const int64_t  rt_s64 = static_cast<int64_t>(rt64);
    const int32_t  rs_s32 = static_cast<int32_t>(rs32);
    const int32_t  rt_s32 = static_cast<int32_t>(rt32);
    const uint32_t ea = rs32 + static_cast<uint32_t>(static_cast<int32_t>(insn.imm_s16));

    switch (insn.op) {
        case R5900Op::Nop:
        case R5900Op::SYNC:
        case R5900Op::PREF:
        case R5900Op::CACHE:
        case R5900Op::VNOP:
        case R5900Op::VWAITQ:
            break;

        // ---- 32/64-bit Shifts ----
        case R5900Op::SLL:    ctx.set_gpr_u32(insn.rd, rt32 << insn.sa); break;
        case R5900Op::SRL:    ctx.set_gpr_u32(insn.rd, rt32 >> insn.sa); break;
        case R5900Op::SRA:    ctx.set_gpr_s32(insn.rd, rt_s32 >> insn.sa); break;
        case R5900Op::SLLV:   ctx.set_gpr_u32(insn.rd, rt32 << (rs32 & 31u)); break;
        case R5900Op::SRLV:   ctx.set_gpr_u32(insn.rd, rt32 >> (rs32 & 31u)); break;
        case R5900Op::SRAV:   ctx.set_gpr_s32(insn.rd, rt_s32 >> (rs32 & 31u)); break;
        case R5900Op::DSLL:   ctx.set_gpr_u64(insn.rd, rt64 << insn.sa); break;
        case R5900Op::DSRL:   ctx.set_gpr_u64(insn.rd, rt64 >> insn.sa); break;
        case R5900Op::DSRA:   ctx.set_gpr_u64(insn.rd, static_cast<uint64_t>(rt_s64 >> insn.sa)); break;
        case R5900Op::DSLL32: ctx.set_gpr_u64(insn.rd, rt64 << (insn.sa + 32u)); break;
        case R5900Op::DSRL32: ctx.set_gpr_u64(insn.rd, rt64 >> (insn.sa + 32u)); break;
        case R5900Op::DSRA32: ctx.set_gpr_u64(insn.rd, static_cast<uint64_t>(rt_s64 >> (insn.sa + 32u))); break;
        case R5900Op::DSLLV:  ctx.set_gpr_u64(insn.rd, rt64 << (rs32 & 63u)); break;
        case R5900Op::DSRLV:  ctx.set_gpr_u64(insn.rd, rt64 >> (rs32 & 63u)); break;
        case R5900Op::DSRAV:  ctx.set_gpr_u64(insn.rd, static_cast<uint64_t>(rt_s64 >> (rs32 & 63u))); break;

        // ---- Integer Arithmetic & Logic ----
        case R5900Op::ADD:
        case R5900Op::ADDU:   ctx.set_gpr_u32(insn.rd, rs32 + rt32); break;
        case R5900Op::SUB:
        case R5900Op::SUBU:   ctx.set_gpr_u32(insn.rd, rs32 - rt32); break;
        case R5900Op::DADD:
        case R5900Op::DADDU:  ctx.set_gpr_u64(insn.rd, rs64 + rt64); break;
        case R5900Op::DSUB:
        case R5900Op::DSUBU:  ctx.set_gpr_u64(insn.rd, rs64 - rt64); break;
        case R5900Op::ADDI:
        case R5900Op::ADDIU:  ctx.set_gpr_u32(insn.rt, rs32 + static_cast<uint32_t>(static_cast<int32_t>(insn.imm_s16))); break;
        case R5900Op::DADDI:
        case R5900Op::DADDIU: ctx.set_gpr_u64(insn.rt, rs64 + static_cast<uint64_t>(static_cast<int64_t>(insn.imm_s16))); break;
        case R5900Op::AND:    ctx.set_gpr_u64(insn.rd, rs64 & rt64); break;
        case R5900Op::OR:     ctx.set_gpr_u64(insn.rd, rs64 | rt64); break;
        case R5900Op::XOR:    ctx.set_gpr_u64(insn.rd, rs64 ^ rt64); break;
        case R5900Op::NOR:    ctx.set_gpr_u64(insn.rd, ~(rs64 | rt64)); break;
        case R5900Op::ANDI:   ctx.set_gpr_u64(insn.rt, rs64 & static_cast<uint64_t>(insn.imm_u16)); break;
        case R5900Op::ORI:    ctx.set_gpr_u64(insn.rt, rs64 | static_cast<uint64_t>(insn.imm_u16)); break;
        case R5900Op::XORI:   ctx.set_gpr_u64(insn.rt, rs64 ^ static_cast<uint64_t>(insn.imm_u16)); break;
        case R5900Op::LUI:    ctx.set_gpr_u32(insn.rt, static_cast<uint32_t>(insn.imm_u16) << 16u); break;
        case R5900Op::SLT:    ctx.set_gpr_u64(insn.rd, (rs_s64 < rt_s64) ? 1u : 0u); break;
        case R5900Op::SLTU:   ctx.set_gpr_u64(insn.rd, (rs64 < rt64) ? 1u : 0u); break;
        case R5900Op::SLTI:   ctx.set_gpr_u64(insn.rt, (rs_s64 < static_cast<int64_t>(insn.imm_s16)) ? 1u : 0u); break;
        case R5900Op::SLTIU:  ctx.set_gpr_u64(insn.rt, (rs64 < static_cast<uint64_t>(static_cast<int64_t>(insn.imm_s16))) ? 1u : 0u); break;
        case R5900Op::MOVZ:   if (rt64 == 0u) ctx.set_gpr_u64(insn.rd, rs64); break;
        case R5900Op::MOVN:   if (rt64 != 0u) ctx.set_gpr_u64(insn.rd, rs64); break;

        // ---- Loads & Stores ----
        case R5900Op::LB:  ctx.set_gpr_s32(insn.rt, static_cast<int8_t>(mem_read<uint8_t>(arena, ea))); break;
        case R5900Op::LBU: ctx.set_gpr_u64(insn.rt, mem_read<uint8_t>(arena, ea)); break;
        case R5900Op::LH:  ctx.set_gpr_s32(insn.rt, static_cast<int16_t>(mem_read<uint16_t>(arena, ea & ~1u))); break;
        case R5900Op::LHU: ctx.set_gpr_u64(insn.rt, mem_read<uint16_t>(arena, ea & ~1u)); break;
        case R5900Op::LW:  ctx.set_gpr_u32(insn.rt, mem_read<uint32_t>(arena, ea & ~3u)); break;
        case R5900Op::LWU: ctx.set_gpr_u64(insn.rt, mem_read<uint32_t>(arena, ea & ~3u)); break;
        case R5900Op::LD:  ctx.set_gpr_u64(insn.rt, mem_read<uint64_t>(arena, ea & ~7u)); break;
        case R5900Op::LQ:  store_gpr128(ctx, insn.rt, mem_read128(arena, ea)); break;
        case R5900Op::LWL: {
            const uint32_t shift = (ea & 3u) * 8u;
            const uint32_t memw  = mem_read<uint32_t>(arena, ea & ~3u);
            const uint32_t mask  = (shift == 24u) ? 0u : (0x00FFFFFFu >> shift);
            ctx.set_gpr_u32(insn.rt, (rt32 & mask) | (memw << (24u - shift)));
            break;
        }
        case R5900Op::LWR: {
            const uint32_t shift = (ea & 3u) * 8u;
            const uint32_t memw  = mem_read<uint32_t>(arena, ea & ~3u);
            const uint32_t mask  = (shift == 0u) ? 0u : (0xFFFFFFFFu << (32u - shift));
            ctx.set_gpr_u32(insn.rt, (rt32 & mask) | (memw >> shift));
            break;
        }
        case R5900Op::LDL: {
            const uint32_t shift = (ea & 7u) * 8u;
            const uint64_t memd  = mem_read<uint64_t>(arena, ea & ~7u);
            const uint64_t mask  = (shift == 56u) ? 0ULL : (0x00FFFFFFFFFFFFFFULL >> shift);
            ctx.set_gpr_u64(insn.rt, (rt64 & mask) | (memd << (56u - shift)));
            break;
        }
        case R5900Op::LDR: {
            const uint32_t shift = (ea & 7u) * 8u;
            const uint64_t memd  = mem_read<uint64_t>(arena, ea & ~7u);
            const uint64_t mask  = (shift == 0u) ? 0ULL : (0xFFFFFFFFFFFFFFFFULL << (64u - shift));
            ctx.set_gpr_u64(insn.rt, (rt64 & mask) | (memd >> shift));
            break;
        }
        case R5900Op::SB:  mem_write<uint8_t>(arena, ea, static_cast<uint8_t>(rt32)); break;
        case R5900Op::SH:  mem_write<uint16_t>(arena, ea & ~1u, static_cast<uint16_t>(rt32)); break;
        case R5900Op::SW:  mem_write<uint32_t>(arena, ea & ~3u, rt32); break;
        case R5900Op::SD:  mem_write<uint64_t>(arena, ea & ~7u, rt64); break;
        case R5900Op::SQ:  mem_write128(arena, ea, load_gpr128(ctx, insn.rt)); break;
        case R5900Op::SWL: {
            const uint32_t shift = (ea & 3u) * 8u;
            const uint32_t cur   = mem_read<uint32_t>(arena, ea & ~3u);
            const uint32_t mask  = (shift == 24u) ? 0u : (0xFFFFFF00u << shift);
            mem_write<uint32_t>(arena, ea & ~3u, (cur & mask) | (rt32 >> (24u - shift)));
            break;
        }
        case R5900Op::SWR: {
            const uint32_t shift = (ea & 3u) * 8u;
            const uint32_t cur   = mem_read<uint32_t>(arena, ea & ~3u);
            const uint32_t mask  = (shift == 0u) ? 0u : (0xFFFFFFFFu >> (32u - shift));
            mem_write<uint32_t>(arena, ea & ~3u, (cur & mask) | (rt32 << shift));
            break;
        }
        case R5900Op::SDL: {
            const uint32_t shift = (ea & 7u) * 8u;
            const uint64_t cur   = mem_read<uint64_t>(arena, ea & ~7u);
            const uint64_t mask  = (shift == 56u) ? 0ULL : (0xFFFFFFFFFFFFFF00ULL << shift);
            mem_write<uint64_t>(arena, ea & ~7u, (cur & mask) | (rt64 >> (56u - shift)));
            break;
        }
        case R5900Op::SDR: {
            const uint32_t shift = (ea & 7u) * 8u;
            const uint64_t cur   = mem_read<uint64_t>(arena, ea & ~7u);
            const uint64_t mask  = (shift == 0u) ? 0ULL : (0xFFFFFFFFFFFFFFFFULL >> (64u - shift));
            mem_write<uint64_t>(arena, ea & ~7u, (cur & mask) | (rt64 << shift));
            break;
        }

        // ---- Control Flow ----
        case R5900Op::J:
            out_branch_taken = true;
            out_target_pc    = insn.jump_target();
            break;
        case R5900Op::JAL:
            ctx.set_gpr_u32(31u, insn.pc + 8u);
            out_branch_taken = true;
            out_target_pc    = insn.jump_target();
            break;
        case R5900Op::JR:
            out_branch_taken = true;
            out_target_pc    = rs32;
            break;
        case R5900Op::JALR:
            out_branch_taken = true;
            out_target_pc    = rs32;
            ctx.set_gpr_u32(insn.rd, insn.pc + 8u);
            break;
        case R5900Op::BEQ:
        case R5900Op::BEQL:
            out_branch_taken = (rs64 == rt64);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BNE:
        case R5900Op::BNEL:
            out_branch_taken = (rs64 != rt64);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BLEZ:
        case R5900Op::BLEZL:
            out_branch_taken = (rs_s64 <= 0);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BGTZ:
        case R5900Op::BGTZL:
            out_branch_taken = (rs_s64 > 0);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BLTZ:
        case R5900Op::BLTZL:
            out_branch_taken = (rs_s64 < 0);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BGEZ:
        case R5900Op::BGEZL:
            out_branch_taken = (rs_s64 >= 0);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BLTZAL:
        case R5900Op::BLTZALL:
            ctx.set_gpr_u32(31u, insn.pc + 8u);
            out_branch_taken = (rs_s64 < 0);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BGEZAL:
        case R5900Op::BGEZALL:
            ctx.set_gpr_u32(31u, insn.pc + 8u);
            out_branch_taken = (rs_s64 >= 0);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::SYSCALL:
            if (kernel != nullptr) {
                (void)kernel->dispatch_syscall(ctx);
            }
            break;
        case R5900Op::BREAK:
        case R5900Op::TGE: case R5900Op::TGEU: case R5900Op::TLT: case R5900Op::TLTU:
        case R5900Op::TEQ: case R5900Op::TNE:
        case R5900Op::TGEI: case R5900Op::TGEIU: case R5900Op::TLTI: case R5900Op::TLTIU:
        case R5900Op::TEQI: case R5900Op::TNEI:
            break;

        // ---- R5900 Dual-Pipeline Multiply/Divide & SA ----
        case R5900Op::MULT: {
            const int64_t prod = static_cast<int64_t>(rs_s32) * static_cast<int64_t>(rt_s32);
            ctx.lo[0] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[0] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[0]);
            break;
        }
        case R5900Op::MULTU: {
            const uint64_t prod = static_cast<uint64_t>(rs32) * static_cast<uint64_t>(rt32);
            ctx.lo[0] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[0] = sext32_u64(static_cast<uint32_t>(prod >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[0]);
            break;
        }
        case R5900Op::MULT1: {
            const int64_t prod = static_cast<int64_t>(rs_s32) * static_cast<int64_t>(rt_s32);
            ctx.lo[1] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[1] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[1]);
            break;
        }
        case R5900Op::MULTU1: {
            const uint64_t prod = static_cast<uint64_t>(rs32) * static_cast<uint64_t>(rt32);
            ctx.lo[1] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[1] = sext32_u64(static_cast<uint32_t>(prod >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[1]);
            break;
        }
        case R5900Op::MADD: {
            const int64_t acc  = (static_cast<int64_t>(static_cast<int32_t>(ctx.hi[0])) << 32) |
                                 static_cast<uint32_t>(ctx.lo[0]);
            const int64_t prod = acc + static_cast<int64_t>(rs_s32) * static_cast<int64_t>(rt_s32);
            ctx.lo[0] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[0] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[0]);
            break;
        }
        case R5900Op::MADDU: {
            const uint64_t acc  = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[0])) << 32u) |
                                  static_cast<uint32_t>(ctx.lo[0]);
            const uint64_t prod = acc + static_cast<uint64_t>(rs32) * static_cast<uint64_t>(rt32);
            ctx.lo[0] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[0] = sext32_u64(static_cast<uint32_t>(prod >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[0]);
            break;
        }
        case R5900Op::MADD1: {
            const int64_t acc  = (static_cast<int64_t>(static_cast<int32_t>(ctx.hi[1])) << 32) |
                                 static_cast<uint32_t>(ctx.lo[1]);
            const int64_t prod = acc + static_cast<int64_t>(rs_s32) * static_cast<int64_t>(rt_s32);
            ctx.lo[1] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[1] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(prod) >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[1]);
            break;
        }
        case R5900Op::MADDU1: {
            const uint64_t acc  = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[1])) << 32u) |
                                  static_cast<uint32_t>(ctx.lo[1]);
            const uint64_t prod = acc + static_cast<uint64_t>(rs32) * static_cast<uint64_t>(rt32);
            ctx.lo[1] = sext32_u64(static_cast<uint32_t>(prod));
            ctx.hi[1] = sext32_u64(static_cast<uint32_t>(prod >> 32u));
            if (insn.rd != 0u) ctx.set_gpr_u64(insn.rd, ctx.lo[1]);
            break;
        }
        case R5900Op::DIV:
        case R5900Op::DIV1: {
            const std::size_t idx = (insn.op == R5900Op::DIV1) ? 1u : 0u;
            if (rt_s32 == 0) {
                ctx.lo[idx] = sext32_u64((rs_s32 < 0) ? 1u : 0xFFFFFFFFu);
                ctx.hi[idx] = sext32_u64(rs32);
            } else if (rs_s32 == std::numeric_limits<int32_t>::min() && rt_s32 == -1) {
                ctx.lo[idx] = sext32_u64(0x80000000u);
                ctx.hi[idx] = 0u;
            } else {
                ctx.lo[idx] = sext32_u64(static_cast<uint32_t>(rs_s32 / rt_s32));
                ctx.hi[idx] = sext32_u64(static_cast<uint32_t>(rs_s32 % rt_s32));
            }
            break;
        }
        case R5900Op::DIVU:
        case R5900Op::DIVU1: {
            const std::size_t idx = (insn.op == R5900Op::DIVU1) ? 1u : 0u;
            if (rt32 == 0u) {
                ctx.lo[idx] = sext32_u64(0xFFFFFFFFu);
                ctx.hi[idx] = sext32_u64(rs32);
            } else {
                ctx.lo[idx] = sext32_u64(rs32 / rt32);
                ctx.hi[idx] = sext32_u64(rs32 % rt32);
            }
            break;
        }
        case R5900Op::MFHI:  ctx.set_gpr_u64(insn.rd, ctx.hi[0]); break;
        case R5900Op::MTHI:  ctx.hi[0] = rs64; break;
        case R5900Op::MFLO:  ctx.set_gpr_u64(insn.rd, ctx.lo[0]); break;
        case R5900Op::MTLO:  ctx.lo[0] = rs64; break;
        case R5900Op::MFHI1: ctx.set_gpr_u64(insn.rd, ctx.hi[1]); break;
        case R5900Op::MTHI1: ctx.hi[1] = rs64; break;
        case R5900Op::MFLO1: ctx.set_gpr_u64(insn.rd, ctx.lo[1]); break;
        case R5900Op::MTLO1: ctx.lo[1] = rs64; break;
        case R5900Op::MFSA:  ctx.set_gpr_u64(insn.rd, ctx.sa); break;
        case R5900Op::MTSA:  ctx.sa = rs32 & 0x7Fu; break;
        case R5900Op::MTSAB: ctx.sa = ((rs32 & 0xFu) ^ (static_cast<uint32_t>(insn.imm_u16) & 0xFu)) << 3u; break;
        case R5900Op::MTSAH: ctx.sa = ((rs32 & 0x7u) ^ (static_cast<uint32_t>(insn.imm_u16) & 0x7u)) << 4u; break;
        case R5900Op::PLZCW: {
            const uint32_t lo_cnt = count_leading_sign_bits32(static_cast<int32_t>(rs64 & 0xFFFFFFFFULL));
            const uint32_t hi_cnt = count_leading_sign_bits32(static_cast<int32_t>(rs64 >> 32u));
            ctx.set_gpr_u64(insn.rd, static_cast<uint64_t>(lo_cnt) | (static_cast<uint64_t>(hi_cnt) << 32u));
            break;
        }

        // ---- R5900 128-bit MMI SIMD ----
        case R5900Op::PADDB:  store_gpr128(ctx, insn.rd, _mm_add_epi8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADDH:  store_gpr128(ctx, insn.rd, _mm_add_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADDW:  store_gpr128(ctx, insn.rd, _mm_add_epi32(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PSUBB:  store_gpr128(ctx, insn.rd, _mm_sub_epi8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PSUBH:  store_gpr128(ctx, insn.rd, _mm_sub_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PSUBW:  store_gpr128(ctx, insn.rd, _mm_sub_epi32(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADDSB: store_gpr128(ctx, insn.rd, _mm_adds_epi8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADDSH: store_gpr128(ctx, insn.rd, _mm_adds_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PSUBSB: store_gpr128(ctx, insn.rd, _mm_subs_epi8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PSUBSH: store_gpr128(ctx, insn.rd, _mm_subs_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADDUB: store_gpr128(ctx, insn.rd, _mm_adds_epu8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADDUH: store_gpr128(ctx, insn.rd, _mm_adds_epu16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PSUBUB: store_gpr128(ctx, insn.rd, _mm_subs_epu8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PSUBUH: store_gpr128(ctx, insn.rd, _mm_subs_epu16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADDSW:
        case R5900Op::PSUBSW: {
            uint32_t a[4], b[4], r[4];
            gpr_to_u32x4(ctx, insn.rs, a);
            gpr_to_u32x4(ctx, insn.rt, b);
            for (int i = 0; i < 4; ++i) {
                const int64_t va = static_cast<int32_t>(a[i]);
                const int64_t vb = static_cast<int32_t>(b[i]);
                r[i] = static_cast<uint32_t>(clamp_s32((insn.op == R5900Op::PADDSW) ? (va + vb) : (va - vb)));
            }
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PADDUW:
        case R5900Op::PSUBUW: {
            uint32_t a[4], b[4], r[4];
            gpr_to_u32x4(ctx, insn.rs, a);
            gpr_to_u32x4(ctx, insn.rt, b);
            for (int i = 0; i < 4; ++i) {
                if (insn.op == R5900Op::PADDUW) {
                    const uint64_t s = static_cast<uint64_t>(a[i]) + static_cast<uint64_t>(b[i]);
                    r[i] = (s > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(s);
                } else {
                    r[i] = (a[i] >= b[i]) ? (a[i] - b[i]) : 0u;
                }
            }
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PMAXH:  store_gpr128(ctx, insn.rd, _mm_max_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PMINH:  store_gpr128(ctx, insn.rd, _mm_min_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PMAXW:  store_gpr128(ctx, insn.rd, _mm_max_epi32(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PMINW:  store_gpr128(ctx, insn.rd, _mm_min_epi32(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PABSH:  store_gpr128(ctx, insn.rd, _mm_abs_epi16(load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PABSW:  store_gpr128(ctx, insn.rd, _mm_abs_epi32(load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PADSBH: {
            uint16_t a[8], b[8], r[8];
            gpr_to_u16x8(ctx, insn.rs, a);
            gpr_to_u16x8(ctx, insn.rt, b);
            for (int i = 0; i < 4; ++i) r[i] = static_cast<uint16_t>(a[i] - b[i]);
            for (int i = 4; i < 8; ++i) r[i] = static_cast<uint16_t>(a[i] + b[i]);
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PCEQB:  store_gpr128(ctx, insn.rd, _mm_cmpeq_epi8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PCEQH:  store_gpr128(ctx, insn.rd, _mm_cmpeq_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PCEQW:  store_gpr128(ctx, insn.rd, _mm_cmpeq_epi32(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PCGTB:  store_gpr128(ctx, insn.rd, _mm_cmpgt_epi8(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PCGTH:  store_gpr128(ctx, insn.rd, _mm_cmpgt_epi16(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PCGTW:  store_gpr128(ctx, insn.rd, _mm_cmpgt_epi32(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;

        // Note R5900 order: rt fills even lanes [0,2,...], rs fills odd lanes [1,3,...]
        case R5900Op::PEXTLB: store_gpr128(ctx, insn.rd, _mm_unpacklo_epi8(load_gpr128(ctx, insn.rt), load_gpr128(ctx, insn.rs))); break;
        case R5900Op::PEXTLH: store_gpr128(ctx, insn.rd, _mm_unpacklo_epi16(load_gpr128(ctx, insn.rt), load_gpr128(ctx, insn.rs))); break;
        case R5900Op::PEXTLW: store_gpr128(ctx, insn.rd, _mm_unpacklo_epi32(load_gpr128(ctx, insn.rt), load_gpr128(ctx, insn.rs))); break;
        case R5900Op::PEXTUB: store_gpr128(ctx, insn.rd, _mm_unpackhi_epi8(load_gpr128(ctx, insn.rt), load_gpr128(ctx, insn.rs))); break;
        case R5900Op::PEXTUH: store_gpr128(ctx, insn.rd, _mm_unpackhi_epi16(load_gpr128(ctx, insn.rt), load_gpr128(ctx, insn.rs))); break;
        case R5900Op::PEXTUW: store_gpr128(ctx, insn.rd, _mm_unpackhi_epi32(load_gpr128(ctx, insn.rt), load_gpr128(ctx, insn.rs))); break;

        case R5900Op::PPACB: {
            uint8_t s[16], t[16], r[16];
            gpr_to_u8x16(ctx, insn.rs, s);
            gpr_to_u8x16(ctx, insn.rt, t);
            for (int i = 0; i < 8; ++i) {
                r[i]     = t[i * 2];
                r[i + 8] = s[i * 2];
            }
            store_u8x16(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PPACH: {
            uint16_t s[8], t[8], r[8];
            gpr_to_u16x8(ctx, insn.rs, s);
            gpr_to_u16x8(ctx, insn.rt, t);
            for (int i = 0; i < 4; ++i) {
                r[i]     = t[i * 2];
                r[i + 4] = s[i * 2];
            }
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PPACW: {
            uint32_t s[4], t[4], r[4];
            gpr_to_u32x4(ctx, insn.rs, s);
            gpr_to_u32x4(ctx, insn.rt, t);
            r[0] = t[0]; r[1] = t[2]; r[2] = s[0]; r[3] = s[2];
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PPAC5: {
            uint32_t t[4], r[4];
            gpr_to_u32x4(ctx, insn.rt, t);
            for (int i = 0; i < 4; ++i) {
                const uint32_t rv = (t[i] >> 3u) & 0x1Fu;
                const uint32_t gv = (t[i] >> 11u) & 0x1Fu;
                const uint32_t bv = (t[i] >> 19u) & 0x1Fu;
                const uint32_t av = (t[i] >> 31u) & 0x1u;
                r[i] = rv | (gv << 5u) | (bv << 10u) | (av << 15u);
            }
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PEXT5: {
            uint32_t t[4], r[4];
            gpr_to_u32x4(ctx, insn.rt, t);
            for (int i = 0; i < 4; ++i) {
                const uint32_t rv = (t[i] & 0x1Fu) << 3u;
                const uint32_t gv = ((t[i] >> 5u) & 0x1Fu) << 11u;
                const uint32_t bv = ((t[i] >> 10u) & 0x1Fu) << 19u;
                const uint32_t av = ((t[i] >> 15u) & 0x1u) << 31u;
                r[i] = rv | gv | bv | av;
            }
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PINTH: {
            uint16_t s[8], t[8], r[8];
            gpr_to_u16x8(ctx, insn.rs, s);
            gpr_to_u16x8(ctx, insn.rt, t);
            for (int i = 0; i < 4; ++i) {
                r[i * 2]     = t[i];
                r[i * 2 + 1] = s[i + 4];
            }
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PINTEH: {
            uint16_t s[8], t[8], r[8];
            gpr_to_u16x8(ctx, insn.rs, s);
            gpr_to_u16x8(ctx, insn.rt, t);
            for (int i = 0; i < 4; ++i) {
                r[i * 2]     = t[i * 2];
                r[i * 2 + 1] = s[i * 2];
            }
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PEXEH: {
            uint16_t t[8], r[8];
            gpr_to_u16x8(ctx, insn.rt, t);
            r[0] = t[2]; r[1] = t[1]; r[2] = t[0]; r[3] = t[3];
            r[4] = t[6]; r[5] = t[5]; r[6] = t[4]; r[7] = t[7];
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PEXCH: {
            uint16_t t[8], r[8];
            gpr_to_u16x8(ctx, insn.rt, t);
            r[0] = t[0]; r[1] = t[2]; r[2] = t[1]; r[3] = t[3];
            r[4] = t[4]; r[5] = t[6]; r[6] = t[5]; r[7] = t[7];
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PREVH: {
            uint16_t t[8], r[8];
            gpr_to_u16x8(ctx, insn.rt, t);
            r[0] = t[3]; r[1] = t[2]; r[2] = t[1]; r[3] = t[0];
            r[4] = t[7]; r[5] = t[6]; r[6] = t[5]; r[7] = t[4];
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PEXEW: {
            uint32_t t[4], r[4];
            gpr_to_u32x4(ctx, insn.rt, t);
            r[0] = t[2]; r[1] = t[1]; r[2] = t[0]; r[3] = t[3];
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PEXCW: {
            uint32_t t[4], r[4];
            gpr_to_u32x4(ctx, insn.rt, t);
            r[0] = t[0]; r[1] = t[2]; r[2] = t[1]; r[3] = t[3];
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PROT3W: {
            uint32_t t[4], r[4];
            gpr_to_u32x4(ctx, insn.rt, t);
            r[0] = t[1]; r[1] = t[2]; r[2] = t[0]; r[3] = t[3];
            store_u32x4(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PCPYLD:
            store_gpr128(ctx, insn.rd, _mm_unpacklo_epi64(load_gpr128(ctx, insn.rt), load_gpr128(ctx, insn.rs)));
            break;
        case R5900Op::PCPYUD:
            store_gpr128(ctx, insn.rd, _mm_unpackhi_epi64(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt)));
            break;
        case R5900Op::PCPYH: {
            uint16_t t[8], r[8];
            gpr_to_u16x8(ctx, insn.rt, t);
            for (int i = 0; i < 4; ++i) r[i]     = t[0];
            for (int i = 4; i < 8; ++i) r[i]     = t[4];
            store_u16x8(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PAND: store_gpr128(ctx, insn.rd, _mm_and_si128(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::POR:  store_gpr128(ctx, insn.rd, _mm_or_si128(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PXOR: store_gpr128(ctx, insn.rd, _mm_xor_si128(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt))); break;
        case R5900Op::PNOR: {
            const __m128i v = _mm_or_si128(load_gpr128(ctx, insn.rs), load_gpr128(ctx, insn.rt));
            store_gpr128(ctx, insn.rd, _mm_xor_si128(v, _mm_set1_epi32(-1)));
            break;
        }
        case R5900Op::PSLLH: store_gpr128(ctx, insn.rd, _mm_slli_epi16(load_gpr128(ctx, insn.rt), static_cast<int>(insn.sa & 0xFu))); break;
        case R5900Op::PSRLH: store_gpr128(ctx, insn.rd, _mm_srli_epi16(load_gpr128(ctx, insn.rt), static_cast<int>(insn.sa & 0xFu))); break;
        case R5900Op::PSRAH: store_gpr128(ctx, insn.rd, _mm_srai_epi16(load_gpr128(ctx, insn.rt), static_cast<int>(insn.sa & 0xFu))); break;
        case R5900Op::PSLLW: store_gpr128(ctx, insn.rd, _mm_slli_epi32(load_gpr128(ctx, insn.rt), static_cast<int>(insn.sa & 0x1Fu))); break;
        case R5900Op::PSRLW: store_gpr128(ctx, insn.rd, _mm_srli_epi32(load_gpr128(ctx, insn.rt), static_cast<int>(insn.sa & 0x1Fu))); break;
        case R5900Op::PSRAW: store_gpr128(ctx, insn.rd, _mm_srai_epi32(load_gpr128(ctx, insn.rt), static_cast<int>(insn.sa & 0x1Fu))); break;
        case R5900Op::PSLLVW:
        case R5900Op::PSRLVW:
        case R5900Op::PSRAVW: {
            uint64_t s[2], t[2], r[2];
            gpr_to_u64x2(ctx, insn.rs, s);
            gpr_to_u64x2(ctx, insn.rt, t);
            for (int i = 0; i < 2; ++i) {
                const uint32_t sh = static_cast<uint32_t>(s[i]) & 31u;
                const uint32_t tw = static_cast<uint32_t>(t[i]);
                if (insn.op == R5900Op::PSLLVW)      r[i] = sext32_u64(tw << sh);
                else if (insn.op == R5900Op::PSRLVW) r[i] = sext32_u64(tw >> sh);
                else                                 r[i] = sext32_u64(static_cast<uint32_t>(static_cast<int32_t>(tw) >> sh));
            }
            store_u64x2(ctx, insn.rd, r);
            break;
        }
        case R5900Op::PMULTW:
        case R5900Op::PMADDW:
        case R5900Op::PMSUBW: {
            uint32_t s[4], t[4];
            uint64_t out64[2];
            gpr_to_u32x4(ctx, insn.rs, s);
            gpr_to_u32x4(ctx, insn.rt, t);
            for (int i = 0; i < 2; ++i) {
                const int64_t prod = static_cast<int64_t>(static_cast<int32_t>(s[i * 2])) *
                                     static_cast<int64_t>(static_cast<int32_t>(t[i * 2]));
                int64_t val = prod;
                if (insn.op != R5900Op::PMULTW) {
                    const int64_t acc = (static_cast<int64_t>(static_cast<int32_t>(ctx.hi[i])) << 32) |
                                        static_cast<uint32_t>(ctx.lo[i]);
                    val = (insn.op == R5900Op::PMADDW) ? (acc + prod) : (acc - prod);
                }
                ctx.lo[i] = sext32_u64(static_cast<uint32_t>(val));
                ctx.hi[i] = sext32_u64(static_cast<uint32_t>(static_cast<uint64_t>(val) >> 32u));
                out64[i]  = static_cast<uint64_t>(val);
            }
            store_u64x2(ctx, insn.rd, out64);
            break;
        }
        case R5900Op::PMULTUW:
        case R5900Op::PMADDUW: {
            uint32_t s[4], t[4];
            uint64_t out64[2];
            gpr_to_u32x4(ctx, insn.rs, s);
            gpr_to_u32x4(ctx, insn.rt, t);
            for (int i = 0; i < 2; ++i) {
                const uint64_t prod = static_cast<uint64_t>(s[i * 2]) * static_cast<uint64_t>(t[i * 2]);
                uint64_t val = prod;
                if (insn.op == R5900Op::PMADDUW) {
                    const uint64_t acc = (static_cast<uint64_t>(static_cast<uint32_t>(ctx.hi[i])) << 32u) |
                                         static_cast<uint32_t>(ctx.lo[i]);
                    val = acc + prod;
                }
                ctx.lo[i] = sext32_u64(static_cast<uint32_t>(val));
                ctx.hi[i] = sext32_u64(static_cast<uint32_t>(val >> 32u));
                out64[i]  = val;
            }
            store_u64x2(ctx, insn.rd, out64);
            break;
        }
        case R5900Op::PMULTH:
        case R5900Op::PMADDH:
        case R5900Op::PMSUBH:
        case R5900Op::PHMADH:
        case R5900Op::PHMSBH: {
            uint16_t s[8], t[8];
            gpr_to_u16x8(ctx, insn.rs, s);
            gpr_to_u16x8(ctx, insn.rt, t);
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
            if (insn.op == R5900Op::PMULTH) {
                lo_w[0] = p[0]; lo_w[1] = p[1]; hi_w[0] = p[2]; hi_w[1] = p[3];
                lo_w[2] = p[4]; lo_w[3] = p[5]; hi_w[2] = p[6]; hi_w[3] = p[7];
                out_w[0] = static_cast<uint32_t>(p[0]); out_w[1] = static_cast<uint32_t>(p[2]);
                out_w[2] = static_cast<uint32_t>(p[4]); out_w[3] = static_cast<uint32_t>(p[6]);
            } else if (insn.op == R5900Op::PMADDH || insn.op == R5900Op::PMSUBH) {
                const int sign = (insn.op == R5900Op::PMADDH) ? 1 : -1;
                lo_w[0] += sign * p[0]; lo_w[1] += sign * p[1]; hi_w[0] += sign * p[2]; hi_w[1] += sign * p[3];
                lo_w[2] += sign * p[4]; lo_w[3] += sign * p[5]; hi_w[2] += sign * p[6]; hi_w[3] += sign * p[7];
                out_w[0] = static_cast<uint32_t>(lo_w[0]); out_w[1] = static_cast<uint32_t>(hi_w[0]);
                out_w[2] = static_cast<uint32_t>(lo_w[2]); out_w[3] = static_cast<uint32_t>(hi_w[2]);
            } else {
                const int sign = (insn.op == R5900Op::PHMADH) ? 1 : -1;
                lo_w[0] = p[1] + sign * p[0]; hi_w[0] = p[3] + sign * p[2];
                lo_w[2] = p[5] + sign * p[4]; hi_w[2] = p[7] + sign * p[6];
                out_w[0] = static_cast<uint32_t>(lo_w[0]); out_w[1] = static_cast<uint32_t>(hi_w[0]);
                out_w[2] = static_cast<uint32_t>(lo_w[2]); out_w[3] = static_cast<uint32_t>(hi_w[2]);
            }
            ctx.lo[0] = static_cast<uint64_t>(static_cast<uint32_t>(lo_w[0])) | (static_cast<uint64_t>(static_cast<uint32_t>(lo_w[1])) << 32u);
            ctx.lo[1] = static_cast<uint64_t>(static_cast<uint32_t>(lo_w[2])) | (static_cast<uint64_t>(static_cast<uint32_t>(lo_w[3])) << 32u);
            ctx.hi[0] = static_cast<uint64_t>(static_cast<uint32_t>(hi_w[0])) | (static_cast<uint64_t>(static_cast<uint32_t>(hi_w[1])) << 32u);
            ctx.hi[1] = static_cast<uint64_t>(static_cast<uint32_t>(hi_w[2])) | (static_cast<uint64_t>(static_cast<uint32_t>(hi_w[3])) << 32u);
            store_u32x4(ctx, insn.rd, out_w);
            break;
        }
        case R5900Op::PDIVW:
        case R5900Op::PDIVUW: {
            uint32_t s[4], t[4];
            gpr_to_u32x4(ctx, insn.rs, s);
            gpr_to_u32x4(ctx, insn.rt, t);
            for (int i = 0; i < 2; ++i) {
                const uint32_t a = s[i * 2];
                const uint32_t b = t[i * 2];
                if (insn.op == R5900Op::PDIVW) {
                    const int32_t sa = static_cast<int32_t>(a);
                    const int32_t sb = static_cast<int32_t>(b);
                    if (sb == 0) {
                        ctx.lo[i] = sext32_u64((sa < 0) ? 1u : 0xFFFFFFFFu);
                        ctx.hi[i] = sext32_u64(a);
                    } else if (sa == std::numeric_limits<int32_t>::min() && sb == -1) {
                        ctx.lo[i] = sext32_u64(0x80000000u);
                        ctx.hi[i] = 0u;
                    } else {
                        ctx.lo[i] = sext32_u64(static_cast<uint32_t>(sa / sb));
                        ctx.hi[i] = sext32_u64(static_cast<uint32_t>(sa % sb));
                    }
                } else {
                    if (b == 0u) {
                        ctx.lo[i] = sext32_u64(0xFFFFFFFFu);
                        ctx.hi[i] = sext32_u64(a);
                    } else {
                        ctx.lo[i] = sext32_u64(a / b);
                        ctx.hi[i] = sext32_u64(a % b);
                    }
                }
            }
            break;
        }
        case R5900Op::PDIVBW: {
            uint32_t s[4];
            gpr_to_u32x4(ctx, insn.rs, s);
            const int32_t div16 = static_cast<int16_t>(rt32 & 0xFFFFu);
            uint32_t q[4], rem[4];
            for (int i = 0; i < 4; ++i) {
                const int32_t a = static_cast<int32_t>(s[i]);
                if (div16 == 0) {
                    q[i]   = (a < 0) ? 1u : 0xFFFFFFFFu;
                    rem[i] = s[i];
                } else if (a == std::numeric_limits<int32_t>::min() && div16 == -1) {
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
            break;
        }
        case R5900Op::PMFHI: {
            const uint64_t out64[2] = { ctx.hi[0], ctx.hi[1] };
            store_u64x2(ctx, insn.rd, out64);
            break;
        }
        case R5900Op::PMFLO: {
            const uint64_t out64[2] = { ctx.lo[0], ctx.lo[1] };
            store_u64x2(ctx, insn.rd, out64);
            break;
        }
        case R5900Op::PMTHI: {
            uint64_t in64[2];
            gpr_to_u64x2(ctx, insn.rs, in64);
            ctx.hi[0] = in64[0];
            ctx.hi[1] = in64[1];
            break;
        }
        case R5900Op::PMTLO: {
            uint64_t in64[2];
            gpr_to_u64x2(ctx, insn.rs, in64);
            ctx.lo[0] = in64[0];
            ctx.lo[1] = in64[1];
            break;
        }
        case R5900Op::PMFHL: {
            uint32_t out_w[4]{};
            switch (insn.sa) {
                case 0x00u: // LW
                    out_w[0] = static_cast<uint32_t>(ctx.lo[0]);
                    out_w[1] = static_cast<uint32_t>(ctx.hi[0]);
                    out_w[2] = static_cast<uint32_t>(ctx.lo[1]);
                    out_w[3] = static_cast<uint32_t>(ctx.hi[1]);
                    store_u32x4(ctx, insn.rd, out_w);
                    break;
                case 0x01u: // UW
                    out_w[0] = static_cast<uint32_t>(ctx.lo[0] >> 32u);
                    out_w[1] = static_cast<uint32_t>(ctx.hi[0] >> 32u);
                    out_w[2] = static_cast<uint32_t>(ctx.lo[1] >> 32u);
                    out_w[3] = static_cast<uint32_t>(ctx.hi[1] >> 32u);
                    store_u32x4(ctx, insn.rd, out_w);
                    break;
                case 0x02u: { // SLW
                    const int64_t v0 = (static_cast<int64_t>(static_cast<int32_t>(ctx.hi[0])) << 32) | static_cast<uint32_t>(ctx.lo[0]);
                    const int64_t v1 = (static_cast<int64_t>(static_cast<int32_t>(ctx.hi[1])) << 32) | static_cast<uint32_t>(ctx.lo[1]);
                    const uint64_t out64[2] = { sext32_u64(static_cast<uint32_t>(clamp_s32(v0))),
                                                sext32_u64(static_cast<uint32_t>(clamp_s32(v1))) };
                    store_u64x2(ctx, insn.rd, out64);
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
                        out_h[i] = (insn.sa == 0x04u)
                            ? static_cast<uint16_t>(clamp_s16(src[i]))
                            : static_cast<uint16_t>(src[i] & 0xFFFF);
                    }
                    store_u16x8(ctx, insn.rd, out_h);
                    break;
                }
                default: break;
            }
            break;
        }
        case R5900Op::PMTHL: {
            uint32_t in_w[4];
            gpr_to_u32x4(ctx, insn.rs, in_w);
            ctx.lo[0] = (ctx.lo[0] & 0xFFFFFFFF00000000ULL) | in_w[0];
            ctx.hi[0] = (ctx.hi[0] & 0xFFFFFFFF00000000ULL) | in_w[1];
            ctx.lo[1] = (ctx.lo[1] & 0xFFFFFFFF00000000ULL) | in_w[2];
            ctx.hi[1] = (ctx.hi[1] & 0xFFFFFFFF00000000ULL) | in_w[3];
            break;
        }
        case R5900Op::QFSRV: {
            // 256-bit right shift of (rs || rt) by ctx.sa bits (0..127), returning low 128 bits
            uint64_t s[2], t[2], r[2];
            gpr_to_u64x2(ctx, insn.rs, s);
            gpr_to_u64x2(ctx, insn.rt, t);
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
            store_u64x2(ctx, insn.rd, r);
            break;
        }

        // ---- COP0 ----
        case R5900Op::MFC0: {
            uint32_t v = 0u;
            if (insn.rd == 9u)       v = ctx.cop0_count;
            else if (insn.rd == 11u) v = ctx.cop0_compare;
            else if (insn.rd == 12u) v = ctx.cop0_status;
            else if (insn.rd == 13u) v = ctx.cop0_cause;
            else if (insn.rd == 14u) v = ctx.cop0_epc;
            ctx.set_gpr_u32(insn.rt, v);
            break;
        }
        case R5900Op::MTC0:
            if (insn.rd == 9u)       ctx.cop0_count   = rt32;
            else if (insn.rd == 11u) ctx.cop0_compare = rt32;
            else if (insn.rd == 12u) ctx.cop0_status  = rt32;
            else if (insn.rd == 13u) ctx.cop0_cause   = rt32;
            else if (insn.rd == 14u) ctx.cop0_epc     = rt32;
            break;
        case R5900Op::EI:
            ctx.cop0_status |= 0x00010000u;
            if (kernel != nullptr) (void)kernel->enable_interrupts();
            break;
        case R5900Op::DI:
            ctx.cop0_status &= ~0x00010000u;
            if (kernel != nullptr) (void)kernel->disable_interrupts();
            break;
        case R5900Op::ERET:
            out_branch_taken = true;
            out_target_pc    = ctx.cop0_epc;
            break;
        case R5900Op::BC0F:
        case R5900Op::BC0FL:
            out_branch_taken = true;
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BC0T:
        case R5900Op::BC0TL:
            out_branch_taken = false;
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::TLBR: case R5900Op::TLBWI: case R5900Op::TLBWR: case R5900Op::TLBP:
            break;

        // ---- COP1 (Non-IEEE 754 PS2 FPU) ----
        case R5900Op::LWC1:
            ctx.fpr[insn.rt] = std::bit_cast<float>(mem_read<uint32_t>(arena, ea & ~3u));
            break;
        case R5900Op::SWC1:
            mem_write<uint32_t>(arena, ea & ~3u, std::bit_cast<uint32_t>(ctx.fpr[insn.rt]));
            break;
        case R5900Op::MFC1:
            ctx.set_gpr_u32(insn.rt, std::bit_cast<uint32_t>(ctx.fpr[insn.rd]));
            break;
        case R5900Op::MTC1:
            ctx.fpr[insn.rd] = std::bit_cast<float>(rt32);
            break;
        case R5900Op::CFC1:
            ctx.set_gpr_u32(insn.rt, (insn.rd == 0u) ? ctx.fcr0 : ctx.fcr31);
            break;
        case R5900Op::CTC1:
            if (insn.rd == 31u) ctx.fcr31 = rt32;
            break;
        case R5900Op::BC1F:
        case R5900Op::BC1FL:
            out_branch_taken = ((ctx.fcr31 & 0x00800000u) == 0u);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BC1T:
        case R5900Op::BC1TL:
            out_branch_taken = ((ctx.fcr31 & 0x00800000u) != 0u);
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::ADD_S:   ctx.fpr[insn.sa] = ps2_fpu_add(ctx.fpr[insn.rd], ctx.fpr[insn.rt]); break;
        case R5900Op::SUB_S:   ctx.fpr[insn.sa] = ps2_fpu_sub(ctx.fpr[insn.rd], ctx.fpr[insn.rt]); break;
        case R5900Op::MUL_S:   ctx.fpr[insn.sa] = ps2_fpu_mul(ctx.fpr[insn.rd], ctx.fpr[insn.rt]); break;
        case R5900Op::DIV_S:   ctx.fpr[insn.sa] = ps2::vu1::vu_div(ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rd]),
                                                                   ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rt])); break;
        case R5900Op::SQRT_S:  ctx.fpr[insn.sa] = ps2::vu1::vu_sqrt(ctx.fpr[insn.rt]); break;
        case R5900Op::RSQRT_S: ctx.fpr[insn.sa] = ps2::vu1::vu_rsqrt(ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rd]),
                                                                     ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rt])); break;
        case R5900Op::ABS_S:   ctx.fpr[insn.sa] = std::bit_cast<float>(std::bit_cast<uint32_t>(ctx.fpr[insn.rd]) & 0x7FFFFFFFu); break;
        case R5900Op::MOV_S:   ctx.fpr[insn.sa] = ctx.fpr[insn.rd]; break;
        case R5900Op::NEG_S:   ctx.fpr[insn.sa] = std::bit_cast<float>(std::bit_cast<uint32_t>(ctx.fpr[insn.rd]) ^ 0x80000000u); break;
        case R5900Op::ADDA_S:  ctx.fpu_acc = ps2_fpu_add(ctx.fpr[insn.rd], ctx.fpr[insn.rt]); break;
        case R5900Op::SUBA_S:  ctx.fpu_acc = ps2_fpu_sub(ctx.fpr[insn.rd], ctx.fpr[insn.rt]); break;
        case R5900Op::MULA_S:  ctx.fpu_acc = ps2_fpu_mul(ctx.fpr[insn.rd], ctx.fpr[insn.rt]); break;
        case R5900Op::MADD_S:  ctx.fpr[insn.sa] = ps2_fpu_add(ctx.fpu_acc, ps2_fpu_mul(ctx.fpr[insn.rd], ctx.fpr[insn.rt])); break;
        case R5900Op::MSUB_S:  ctx.fpr[insn.sa] = ps2_fpu_sub(ctx.fpu_acc, ps2_fpu_mul(ctx.fpr[insn.rd], ctx.fpr[insn.rt])); break;
        case R5900Op::MADDA_S: ctx.fpu_acc = ps2_fpu_add(ctx.fpu_acc, ps2_fpu_mul(ctx.fpr[insn.rd], ctx.fpr[insn.rt])); break;
        case R5900Op::MSUBA_S: ctx.fpu_acc = ps2_fpu_sub(ctx.fpu_acc, ps2_fpu_mul(ctx.fpr[insn.rd], ctx.fpr[insn.rt])); break;
        case R5900Op::MAX_S: {
            const float a = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rd]);
            const float b = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rt]);
            ctx.fpr[insn.sa] = (a >= b) ? a : b;
            break;
        }
        case R5900Op::MIN_S: {
            const float a = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rd]);
            const float b = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rt]);
            ctx.fpr[insn.sa] = (a <= b) ? a : b;
            break;
        }
        case R5900Op::CVT_S_W: {
            const int32_t iv = std::bit_cast<int32_t>(ctx.fpr[insn.rd]);
            ctx.fpr[insn.sa] = static_cast<float>(iv);
            break;
        }
        case R5900Op::CVT_W_S: {
            const int32_t iv = ps2_fpu_cvt_w_s(ctx.fpr[insn.rd]);
            ctx.fpr[insn.sa] = std::bit_cast<float>(iv);
            break;
        }
        case R5900Op::C_F_S:
            ctx.fcr31 &= ~0x00800000u;
            break;
        case R5900Op::C_EQ_S: {
            const float a = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rd]);
            const float b = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rt]);
            if (a == b) ctx.fcr31 |= 0x00800000u; else ctx.fcr31 &= ~0x00800000u;
            break;
        }
        case R5900Op::C_LT_S: {
            const float a = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rd]);
            const float b = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rt]);
            if (a < b) ctx.fcr31 |= 0x00800000u; else ctx.fcr31 &= ~0x00800000u;
            break;
        }
        case R5900Op::C_LE_S: {
            const float a = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rd]);
            const float b = ps2::vu1::vu_clamp_finite_scalar(ctx.fpr[insn.rt]);
            if (a <= b) ctx.fcr31 |= 0x00800000u; else ctx.fcr31 &= ~0x00800000u;
            break;
        }

        // ---- COP2 (VU0 Macro Mode) ----
        case R5900Op::LQC2:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = _mm_castsi128_ps(mem_read128(arena, ea));
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::SQC2:
            mem_write128(arena, ea, _mm_castps_si128(ctx.vu0_vf[insn.rt]));
            break;
        case R5900Op::QMFC2:
            store_gpr128(ctx, insn.rt, _mm_castps_si128(ctx.vu0_vf[insn.rd]));
            break;
        case R5900Op::QMTC2:
            if (insn.rd != 0u) ctx.vu0_vf[insn.rd] = _mm_castsi128_ps(load_gpr128(ctx, insn.rt));
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::CFC2: {
            uint32_t v = 0u;
            if (insn.rd < 16u)       v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(ctx.vu0_vi[insn.rd])));
            else if (insn.rd == 16u) v = ctx.vu0_status;
            else if (insn.rd == 17u) v = ctx.vu0_mac;
            else if (insn.rd == 18u) v = ctx.vu0_clip;
            else if (insn.rd == 20u) v = std::bit_cast<uint32_t>(ctx.vu0_p); // R slot alias
            else if (insn.rd == 21u) v = std::bit_cast<uint32_t>(ctx.vu0_i);
            else if (insn.rd == 22u) v = std::bit_cast<uint32_t>(ctx.vu0_q);
            ctx.set_gpr_u32(insn.rt, v);
            break;
        }
        case R5900Op::CTC2:
            if (insn.rd >= 1u && insn.rd < 16u) ctx.vu0_vi[insn.rd] = static_cast<uint16_t>(rt32);
            else if (insn.rd == 16u)            ctx.vu0_status = rt32;
            else if (insn.rd == 17u)            ctx.vu0_mac    = rt32;
            else if (insn.rd == 18u)            ctx.vu0_clip   = rt32 & 0x00FFFFFFu;
            else if (insn.rd == 20u)            ctx.vu0_p      = std::bit_cast<float>(rt32);
            else if (insn.rd == 21u)            ctx.vu0_i      = std::bit_cast<float>(rt32);
            else if (insn.rd == 22u)            ctx.vu0_q      = std::bit_cast<float>(rt32);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::BC2F:
        case R5900Op::BC2FL:
            out_branch_taken = true;
            out_target_pc    = insn.branch_target();
            break;
        case R5900Op::BC2T:
        case R5900Op::BC2TL:
            out_branch_taken = false;
            out_target_pc    = insn.branch_target();
            break;

        // VU0 Macro Vector Arithmetic (fd = insn.sa, fs = insn.rd, ft = insn.rt)
        case R5900Op::VADD:
        case R5900Op::VADD_BC:
        case R5900Op::VADDq:
        case R5900Op::VADDi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VADD)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VADD_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VADDq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                 _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_add(fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VSUB:
        case R5900Op::VSUB_BC:
        case R5900Op::VSUBq:
        case R5900Op::VSUBi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VSUB)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VSUB_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VSUBq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                 _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_sub(fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VMUL:
        case R5900Op::VMUL_BC:
        case R5900Op::VMULq:
        case R5900Op::VMULi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMUL)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMUL_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VMULq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                 _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_mul(fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VMADD:
        case R5900Op::VMADD_BC:
        case R5900Op::VMADDq:
        case R5900Op::VMADDi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMADD)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMADD_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VMADDq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                  _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_madd(ctx.vu0_acc, fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VMSUB:
        case R5900Op::VMSUB_BC:
        case R5900Op::VMSUBq:
        case R5900Op::VMSUBi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMSUB)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMSUB_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VMSUBq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                  _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_msub(ctx.vu0_acc, fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VMAX:
        case R5900Op::VMAX_BC:
        case R5900Op::VMAXi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMAX)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMAX_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            :                                 _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_max(fs, ft);
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VMINI:
        case R5900Op::VMINI_BC:
        case R5900Op::VMINIi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMINI)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMINI_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            :                                  _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_min(fs, ft);
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VADDA:
        case R5900Op::VADDA_BC:
        case R5900Op::VADDAq:
        case R5900Op::VADDAi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VADDA)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VADDA_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VADDAq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                  _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_add(fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            ctx.vu0_acc = vu_blend_runtime(ctx.vu0_acc, res, insn.vu_dest_mask);
            break;
        }
        case R5900Op::VSUBA:
        case R5900Op::VSUBA_BC:
        case R5900Op::VSUBAq:
        case R5900Op::VSUBAi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VSUBA)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VSUBA_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VSUBAq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                  _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_sub(fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            ctx.vu0_acc = vu_blend_runtime(ctx.vu0_acc, res, insn.vu_dest_mask);
            break;
        }
        case R5900Op::VMULA:
        case R5900Op::VMULA_BC:
        case R5900Op::VMULAq:
        case R5900Op::VMULAi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMULA)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMULA_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VMULAq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                  _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_mul(fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            ctx.vu0_acc = vu_blend_runtime(ctx.vu0_acc, res, insn.vu_dest_mask);
            break;
        }
        case R5900Op::VMADDA:
        case R5900Op::VMADDA_BC:
        case R5900Op::VMADDAq:
        case R5900Op::VMADDAi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMADDA)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMADDA_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VMADDAq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                   _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_madd(ctx.vu0_acc, fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            ctx.vu0_acc = vu_blend_runtime(ctx.vu0_acc, res, insn.vu_dest_mask);
            break;
        }
        case R5900Op::VMSUBA:
        case R5900Op::VMSUBA_BC:
        case R5900Op::VMSUBAq:
        case R5900Op::VMSUBAi: {
            const __m128 fs = ctx.vu0_vf[insn.rd];
            const __m128 ft = (insn.op == R5900Op::VMSUBA)    ? ctx.vu0_vf[insn.rt]
                            : (insn.op == R5900Op::VMSUBA_BC) ? vu_broadcast_lane(ctx.vu0_vf[insn.rt], insn.bc)
                            : (insn.op == R5900Op::VMSUBAq)   ? _mm_set1_ps(ctx.vu0_q)
                            :                                   _mm_set1_ps(ctx.vu0_i);
            const __m128 res = ps2::vu1::vu_msub(ctx.vu0_acc, fs, ft);
            ctx.vu0_mac = ps2::vu1::vu_compute_mac_flags(res, vu_dest_to_x86_mask(insn.vu_dest_mask));
            ctx.vu0_acc = vu_blend_runtime(ctx.vu0_acc, res, insn.vu_dest_mask);
            break;
        }
        case R5900Op::VOPMULA: {
            const __m128 res = ps2::vu1::vu_opmula(ctx.vu0_vf[insn.rd], ctx.vu0_vf[insn.rt]);
            ctx.vu0_acc = vu_blend_runtime(ctx.vu0_acc, res, 0xEu); // X,Y,Z only
            break;
        }
        case R5900Op::VOPMSUB: {
            const __m128 res = ps2::vu1::vu_opmsub(ctx.vu0_acc, ctx.vu0_vf[insn.rd], ctx.vu0_vf[insn.rt]);
            if (insn.sa != 0u) ctx.vu0_vf[insn.sa] = vu_blend_runtime(ctx.vu0_vf[insn.sa], res, 0xEu);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VABS:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_abs(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VFTOI0:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_ftoi0(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VFTOI4:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_ftoi4(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VFTOI12:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_ftoi12(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VFTOI15:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_ftoi15(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VITOF0:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_itof0(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VITOF4:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_itof4(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VITOF12:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_itof12(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VITOF15:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_itof15(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VCLIPw: {
            const uint32_t flags = ps2::vu1::vu_aot_clip_xyz_w(ctx.vu0_vf[insn.rd], ctx.vu0_vf[insn.rt]);
            ctx.vu0_clip = ((ctx.vu0_clip << 6u) | (flags & 0x3Fu)) & 0x00FFFFFFu;
            break;
        }
        case R5900Op::VDIV: {
            const uint8_t fsf = static_cast<uint8_t>((insn.raw >> 21u) & 3u);
            const uint8_t ftf = static_cast<uint8_t>((insn.raw >> 23u) & 3u);
            ctx.vu0_q = ps2::vu1::vu_div(vu_extract_lane(ctx.vu0_vf[insn.rd], fsf),
                                         vu_extract_lane(ctx.vu0_vf[insn.rt], ftf));
            break;
        }
        case R5900Op::VSQRT: {
            const uint8_t ftf = static_cast<uint8_t>((insn.raw >> 23u) & 3u);
            ctx.vu0_q = ps2::vu1::vu_sqrt(vu_extract_lane(ctx.vu0_vf[insn.rt], ftf));
            break;
        }
        case R5900Op::VRSQRT: {
            const uint8_t fsf = static_cast<uint8_t>((insn.raw >> 21u) & 3u);
            const uint8_t ftf = static_cast<uint8_t>((insn.raw >> 23u) & 3u);
            ctx.vu0_q = ps2::vu1::vu_rsqrt(vu_extract_lane(ctx.vu0_vf[insn.rd], fsf),
                                           vu_extract_lane(ctx.vu0_vf[insn.rt], ftf));
            break;
        }
        case R5900Op::VIADD:
            if ((insn.sa & 0xFu) != 0u) ctx.vu0_vi[insn.sa & 0xFu] = static_cast<uint16_t>(ctx.vu0_vi[insn.rd & 0xFu] + ctx.vu0_vi[insn.rt & 0xFu]);
            break;
        case R5900Op::VISUB:
            if ((insn.sa & 0xFu) != 0u) ctx.vu0_vi[insn.sa & 0xFu] = static_cast<uint16_t>(ctx.vu0_vi[insn.rd & 0xFu] - ctx.vu0_vi[insn.rt & 0xFu]);
            break;
        case R5900Op::VIADDI: {
            int16_t imm5 = static_cast<int16_t>(insn.sa & 0x1Fu);
            if ((imm5 & 0x10) != 0) imm5 = static_cast<int16_t>(imm5 | ~0x1F);
            if ((insn.rt & 0xFu) != 0u) ctx.vu0_vi[insn.rt & 0xFu] = static_cast<uint16_t>(static_cast<int16_t>(ctx.vu0_vi[insn.rd & 0xFu]) + imm5);
            break;
        }
        case R5900Op::VIAND:
            if ((insn.sa & 0xFu) != 0u) ctx.vu0_vi[insn.sa & 0xFu] = static_cast<uint16_t>(ctx.vu0_vi[insn.rd & 0xFu] & ctx.vu0_vi[insn.rt & 0xFu]);
            break;
        case R5900Op::VIOR:
            if ((insn.sa & 0xFu) != 0u) ctx.vu0_vi[insn.sa & 0xFu] = static_cast<uint16_t>(ctx.vu0_vi[insn.rd & 0xFu] | ctx.vu0_vi[insn.rt & 0xFu]);
            break;
        case R5900Op::VMOVE:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ctx.vu0_vf[insn.rd], insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VMR32:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], ps2::vu1::vu_mr32(ctx.vu0_vf[insn.rd]), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VLQI: {
            const uint8_t is = insn.rd & 0xFu;
            const uint32_t addr = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[is] & 0xFFu) << 4u);
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], _mm_castsi128_ps(arena.lq(addr)), insn.vu_dest_mask);
            if (is != 0u) ctx.vu0_vi[is] = static_cast<uint16_t>(ctx.vu0_vi[is] + 1u);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VSQI: {
            const uint8_t it = insn.rt & 0xFu;
            const uint32_t addr = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[it] & 0xFFu) << 4u);
            const __m128 cur = _mm_castsi128_ps(arena.lq(addr));
            arena.sq(addr, _mm_castps_si128(vu_blend_runtime(cur, ctx.vu0_vf[insn.rd], insn.vu_dest_mask)));
            if (it != 0u) ctx.vu0_vi[it] = static_cast<uint16_t>(ctx.vu0_vi[it] + 1u);
            break;
        }
        case R5900Op::VLQD: {
            const uint8_t is = insn.rd & 0xFu;
            if (is != 0u) ctx.vu0_vi[is] = static_cast<uint16_t>(ctx.vu0_vi[is] - 1u);
            const uint32_t addr = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[is] & 0xFFu) << 4u);
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], _mm_castsi128_ps(arena.lq(addr)), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VSQD: {
            const uint8_t it = insn.rt & 0xFu;
            if (it != 0u) ctx.vu0_vi[it] = static_cast<uint16_t>(ctx.vu0_vi[it] - 1u);
            const uint32_t addr = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[it] & 0xFFu) << 4u);
            const __m128 cur = _mm_castsi128_ps(arena.lq(addr));
            arena.sq(addr, _mm_castps_si128(vu_blend_runtime(cur, ctx.vu0_vf[insn.rd], insn.vu_dest_mask)));
            break;
        }
        case R5900Op::VMTIR: {
            const uint8_t fsf = static_cast<uint8_t>((insn.raw >> 21u) & 3u);
            const uint32_t bits = std::bit_cast<uint32_t>(vu_extract_lane(ctx.vu0_vf[insn.rd], fsf));
            if ((insn.rt & 0xFu) != 0u) ctx.vu0_vi[insn.rt & 0xFu] = static_cast<uint16_t>(bits & 0xFFFFu);
            break;
        }
        case R5900Op::VMFIR: {
            const int32_t sv = static_cast<int16_t>(ctx.vu0_vi[insn.rd & 0xFu]);
            const __m128 bcast = _mm_castsi128_ps(_mm_set1_epi32(sv));
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], bcast, insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VILWR: {
            const uint32_t addr = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[insn.rd & 0xFu] & 0xFFu) << 4u);
            const uint8_t lane = (insn.vu_dest_mask & 8u) ? 0u : (insn.vu_dest_mask & 4u) ? 1u : (insn.vu_dest_mask & 2u) ? 2u : 3u;
            if ((insn.rt & 0xFu) != 0u) ctx.vu0_vi[insn.rt & 0xFu] = static_cast<uint16_t>(arena.read<uint32_t>(addr + lane * 4u) & 0xFFFFu);
            break;
        }
        case R5900Op::VISWR: {
            const uint32_t addr = 0x11004000u + (static_cast<uint32_t>(ctx.vu0_vi[insn.rd & 0xFu] & 0xFFu) << 4u);
            const uint8_t lane = (insn.vu_dest_mask & 8u) ? 0u : (insn.vu_dest_mask & 4u) ? 1u : (insn.vu_dest_mask & 2u) ? 2u : 3u;
            arena.write<uint32_t>(addr + lane * 4u, static_cast<uint32_t>(ctx.vu0_vi[insn.rt & 0xFu]));
            break;
        }
        case R5900Op::VRINIT: {
            const uint8_t fsf = static_cast<uint8_t>((insn.raw >> 21u) & 3u);
            const uint32_t bits = std::bit_cast<uint32_t>(vu_extract_lane(ctx.vu0_vf[insn.rd], fsf));
            ctx.vu0_p = std::bit_cast<float>(0x3F800000u | (bits & 0x007FFFFFu));
            break;
        }
        case R5900Op::VRGET:
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], _mm_set1_ps(ctx.vu0_p), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        case R5900Op::VRNEXT: {
            uint32_t r = std::bit_cast<uint32_t>(ctx.vu0_p) & 0x007FFFFFu;
            const uint32_t x = ((r >> 4u) ^ (r >> 22u)) & 1u;
            r = ((r << 1u) | x) & 0x007FFFFFu;
            ctx.vu0_p = std::bit_cast<float>(0x3F800000u | r);
            if (insn.rt != 0u) ctx.vu0_vf[insn.rt] = vu_blend_runtime(ctx.vu0_vf[insn.rt], _mm_set1_ps(ctx.vu0_p), insn.vu_dest_mask);
            enforce_vu0_invariants(ctx);
            break;
        }
        case R5900Op::VRXOR: {
            const uint8_t fsf = static_cast<uint8_t>((insn.raw >> 21u) & 3u);
            const uint32_t bits = std::bit_cast<uint32_t>(vu_extract_lane(ctx.vu0_vf[insn.rd], fsf));
            const uint32_t r = (std::bit_cast<uint32_t>(ctx.vu0_p) ^ bits) & 0x007FFFFFu;
            ctx.vu0_p = std::bit_cast<float>(0x3F800000u | r);
            break;
        }
        case R5900Op::VCALLMS:
        case R5900Op::VCALLMSR:
            break;

        case R5900Op::Invalid:
            return false;
    }

    ctx.gpr[0] = _mm_setzero_si128();
    ctx.total_cycles += insn.cycle_cost;
    return true;
}

// ============================================================================
// R5900RefInterpreter::run
// ============================================================================
uint64_t R5900RefInterpreter::run(ps2::ee::EEContext& ctx,
                                  ps2::ee::FastMemArena& arena,
                                  ps2::ee::EeKernel* kernel,
                                  uint64_t max_steps,
                                  uint32_t stop_pc) {
    ps2::vu1::ScopedPs2Mxcsr mxcsr_guard{};
    enforce_vu0_invariants(ctx);

    uint64_t retired = 0u;
    while (retired < max_steps && ctx.pc != stop_pc) {
        if (kernel != nullptr && kernel->is_halted()) {
            break;
        }

        const uint32_t pc   = ctx.pc;
        const uint32_t word = arena.read<uint32_t>(pc);
        const R5900DecodedInsn insn = R5900Decoder::decode(word, pc);

        bool branch_taken = false;
        uint32_t target_pc = pc + 4u;
        if (!step_single(insn, ctx, arena, kernel, branch_taken, target_pc)) {
            break;
        }
        ++retired;

        if (insn.op == R5900Op::ERET) {
            ctx.pc = target_pc;
            continue;
        }

        if (insn.has_delay_slot()) {
            if (insn.is_branch_likely && !branch_taken) {
                // Branch-likely NOT taken: nullify delay slot at pc + 4
                ctx.pc = pc + 8u;
                continue;
            }
            // Execute delay slot at pc + 4
            if (retired < max_steps) {
                const uint32_t ds_pc   = pc + 4u;
                const uint32_t ds_word = arena.read<uint32_t>(ds_pc);
                const R5900DecodedInsn ds_insn = R5900Decoder::decode(ds_word, ds_pc);
                bool ds_taken = false;
                uint32_t ds_target = ds_pc + 4u;
                if (!step_single(ds_insn, ctx, arena, kernel, ds_taken, ds_target)) {
                    break;
                }
                ++retired;
            }
            ctx.pc = branch_taken ? target_pc : (pc + 8u);
        } else {
            ctx.pc = pc + 4u;
        }
    }

    return retired;
}

} // namespace ps2::recomp
