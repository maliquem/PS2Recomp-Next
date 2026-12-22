// include/recomp/r5900_decoder.hpp
#pragma once

#include "ee/ee_context.hpp"
#include "ee/fastmem_arena.hpp"

#include <cstdint>

namespace ps2::ee {
class EeKernel;
}

namespace ps2::recomp {

// ============================================================================
// Sony Emotion Engine R5900 + MMI0..3 + COP0/COP1/COP2 (VU0 Macro) Opcode Enum
// ============================================================================
enum class R5900Op : uint16_t {
    Invalid = 0,
    Nop,

    // Shifts (32-bit & 64-bit)
    SLL, SRL, SRA, SLLV, SRLV, SRAV,
    DSLL, DSRL, DSRA, DSLL32, DSRL32, DSRA32, DSLLV, DSRLV, DSRAV,

    // Integer Arithmetic & Logic (32-bit & 64-bit)
    ADD, ADDU, SUB, SUBU, DADD, DADDU, DSUB, DSUBU,
    ADDI, ADDIU, DADDI, DADDIU,
    AND, OR, XOR, NOR, ANDI, ORI, XORI, LUI,
    SLT, SLTU, SLTI, SLTIU,
    MOVZ, MOVN,

    // Loads & Stores (8..128-bit + unaligned)
    LB, LBU, LH, LHU, LW, LWU, LD, LWL, LWR, LDL, LDR, LQ,
    SB, SH, SW, SD, SWL, SWR, SDL, SDR, SQ,
    PREF,

    // Control Flow (Branches, Branch-Likely, Jumps, Traps)
    J, JAL, JR, JALR,
    BEQ, BNE, BLEZ, BGTZ, BLTZ, BGEZ,
    BEQL, BNEL, BLEZL, BGTZL, BLTZL, BGEZL,
    BLTZAL, BGEZAL, BLTZALL, BGEZALL,
    SYSCALL, BREAK, SYNC,
    TGE, TGEU, TLT, TLTU, TEQ, TNE,
    TGEI, TGEIU, TLTI, TLTIU, TEQI, TNEI,

    // R5900 Dual-Pipeline Multiply/Divide & Shift Amount (SA)
    MULT, MULTU, DIV, DIVU, MFHI, MTHI, MFLO, MTLO,
    MADD, MADDU,
    MULT1, MULTU1, DIV1, DIVU1, MFHI1, MTHI1, MFLO1, MTLO1,
    MADD1, MADDU1,
    MFSA, MTSA, MTSAB, MTSAH,
    PLZCW,

    // R5900 128-bit Multimedia Instructions (MMI / MMI0 / MMI1 / MMI2 / MMI3)
    PADDB, PADDH, PADDW, PSUBB, PSUBH, PSUBW,
    PADDSB, PADDSH, PADDSW, PSUBSB, PSUBSH, PSUBSW,
    PADDUB, PADDUH, PADDUW, PSUBUB, PSUBUH, PSUBUW,
    PMAXH, PMAXW, PMINH, PMINW,
    PABSH, PABSW, PADSBH,
    PCEQB, PCEQH, PCEQW, PCGTB, PCGTH, PCGTW,
    PEXTLB, PEXTLH, PEXTLW, PEXTUB, PEXTUH, PEXTUW,
    PPACB, PPACH, PPACW, PPAC5, PEXT5,
    PINTH, PINTEH, PEXEH, PEXEW, PEXCH, PEXCW, PREVH, PROT3W,
    PCPYLD, PCPYUD, PCPYH,
    PAND, POR, PXOR, PNOR,
    PSLLH, PSRLH, PSRAH, PSLLW, PSRLW, PSRAW, PSLLVW, PSRLVW, PSRAVW,
    PMULTW, PMULTUW, PMULTH, PDIVW, PDIVUW, PDIVBW,
    PMADDW, PMADDUW, PMSUBW, PMADDH, PMSUBH, PHMADH, PHMSBH,
    PMFHI, PMFLO, PMTHI, PMTLO, PMFHL, PMTHL,
    QFSRV,

    // COP0 System Control
    MFC0, MTC0, BC0F, BC0T, BC0FL, BC0TL,
    TLBR, TLBWI, TLBWR, TLBP, ERET, EI, DI, CACHE,

    // COP1 Non-IEEE 754 Single-Precision FPU
    LWC1, SWC1, MFC1, CFC1, MTC1, CTC1,
    BC1F, BC1T, BC1FL, BC1TL,
    ADD_S, SUB_S, MUL_S, DIV_S, SQRT_S, ABS_S, MOV_S, NEG_S, RSQRT_S,
    ADDA_S, SUBA_S, MULA_S, MADD_S, MSUB_S, MADDA_S, MSUBA_S,
    MAX_S, MIN_S, CVT_S_W, CVT_W_S,
    C_F_S, C_EQ_S, C_LT_S, C_LE_S,

    // COP2 VU0 Macro Mode
    LQC2, SQC2, QMFC2, QMTC2, CFC2, CTC2,
    BC2F, BC2T, BC2FL, BC2TL,
    VADD, VADD_BC, VADDq, VADDi,
    VSUB, VSUB_BC, VSUBq, VSUBi,
    VMUL, VMUL_BC, VMULq, VMULi,
    VMADD, VMADD_BC, VMADDq, VMADDi,
    VMSUB, VMSUB_BC, VMSUBq, VMSUBi,
    VMAX, VMAX_BC, VMAXi,
    VMINI, VMINI_BC, VMINIi,
    VOPMSUB,
    VADDA, VADDA_BC, VADDAq, VADDAi,
    VSUBA, VSUBA_BC, VSUBAq, VSUBAi,
    VMULA, VMULA_BC, VMULAq, VMULAi,
    VMADDA, VMADDA_BC, VMADDAq, VMADDAi,
    VMSUBA, VMSUBA_BC, VMSUBAq, VMSUBAi,
    VOPMULA,
    VABS, VCLIPw,
    VFTOI0, VFTOI4, VFTOI12, VFTOI15,
    VITOF0, VITOF4, VITOF12, VITOF15,
    VDIV, VSQRT, VRSQRT, VWAITQ,
    VIADD, VISUB, VIADDI, VIAND, VIOR,
    VMOVE, VMR32, VLQI, VSQI, VLQD, VSQD,
    VMTIR, VMFIR, VILWR, VISWR,
    VRNEXT, VRGET, VRINIT, VRXOR,
    VCALLMS, VCALLMSR, VNOP
};

// ============================================================================
// Decoded R5900 Instruction + Static CFG & 128-bit Register Promotion Metadata
// ============================================================================
struct R5900DecodedInsn {
    uint32_t pc              = 0;
    uint32_t raw             = 0;
    R5900Op  op              = R5900Op::Invalid;
    uint8_t  rs              = 0;
    uint8_t  rt              = 0;
    uint8_t  rd              = 0;
    uint8_t  sa              = 0;
    int16_t  imm_s16         = 0;
    uint16_t imm_u16         = 0;
    uint32_t target26        = 0;
    uint8_t  cop_fmt         = 0;
    uint8_t  vu_dest_mask    = 0; // PS2 bit24..21: bit3=X, bit2=Y, bit1=Z, bit0=W
    uint8_t  bc              = 0; // broadcast lane 0=x, 1=y, 2=z, 3=w
    uint8_t  cycle_cost      = 1;

    bool     is_branch        = false;
    bool     is_branch_likely = false; // nullifies delay slot when not taken
    bool     is_jump          = false;
    bool     is_call          = false; // JAL, JALR, BLTZAL, BGEZAL, BLTZALL, BGEZALL
    bool     is_indirect_jump = false; // JR, JALR
    bool     is_return        = false; // JR $ra
    bool     is_syscall       = false;
    bool     is_trap_or_break = false;

    uint32_t gpr_read_mask   = 0; // bit i = GPR[i] read (bit 0 always 0)
    uint32_t gpr_write_mask  = 0; // bit i = GPR[i] written (bit 0 always 0)
    uint32_t reads_128_mask  = 0; // bit i = GPR[i] consumes upper bits [127:64]
    uint32_t writes_128_mask = 0; // bit i = GPR[i] produces upper bits [127:64]

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return op != R5900Op::Invalid;
    }

    [[nodiscard]] constexpr bool has_delay_slot() const noexcept {
        return is_branch || is_jump;
    }

    [[nodiscard]] constexpr uint32_t branch_target() const noexcept {
        return pc + 4u + static_cast<uint32_t>(static_cast<int32_t>(imm_s16) << 2);
    }

    [[nodiscard]] constexpr uint32_t jump_target() const noexcept {
        return ((pc + 4u) & 0xF0000000u) | (target26 << 2u);
    }
};

class R5900Decoder {
public:
    [[nodiscard]] static R5900DecodedInsn decode(uint32_t word, uint32_t pc = 0u) noexcept;
    [[nodiscard]] static const char* op_name(R5900Op op) noexcept;
};

// ============================================================================
// Deterministic Ground-Truth R5900 + MMI + COP1 + VU0 Macro Reference Interpreter
// ============================================================================
class R5900RefInterpreter {
public:
    // Executes up to max_steps instructions starting from ctx.pc until ctx.pc == stop_pc
    // (or kernel halts or max_steps reached). Returns total instructions retired.
    static uint64_t run(ps2::ee::EEContext& ctx,
                        ps2::ee::FastMemArena& arena,
                        ps2::ee::EeKernel* kernel,
                        uint64_t max_steps,
                        uint32_t stop_pc = 0xFFFFFFFCu);

    // Executes a single decoded instruction (no branch-slot orchestration; used internally
    // and available for unit tests). Updates branch_taken / branch_target_out when relevant.
    static bool step_single(const R5900DecodedInsn& insn,
                            ps2::ee::EEContext& ctx,
                            ps2::ee::FastMemArena& arena,
                            ps2::ee::EeKernel* kernel,
                            bool& out_branch_taken,
                            uint32_t& out_target_pc);
};

} // namespace ps2::recomp
