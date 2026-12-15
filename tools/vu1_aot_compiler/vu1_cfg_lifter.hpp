// tools/vu1_aot_compiler/vu1_cfg_lifter.hpp
#pragma once

#include "vu1_cycle_sim.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace ps2::vu1_aot {

struct Vu1BasicBlock {
    uint16_t                start_pc        = 0;
    uint16_t                fallthrough_pc  = 0;
    bool                    has_fallthrough = false;
    bool                    ends_with_e_bit = false;
    std::vector<IrVliwPair> instructions{};
};

struct Vu1ProgramCfg {
    uint16_t                            entry_pc              = 0;
    bool                                is_stateless_parallel = false;
    bool                                uses_xgkick           = false;
    bool                                uses_efu              = false;
    bool                                reads_clip_any        = false;
    bool                                reads_mac_any         = false;
    bool                                reads_status_any      = false;
    std::set<uint16_t>                  indirect_targets{};
    std::map<uint16_t, Vu1BasicBlock>   blocks{};
};

// Decodifica um par VLIW de 64 bits da VU1 em IrVliwPair (ISA PS2 EE/VU1 exato)
[[nodiscard]] inline IrVliwPair decode_vliw_pair(uint16_t pc, uint64_t raw64) noexcept {
    IrVliwPair ir{};
    ir.pc    = pc & 0x7FFu;
    ir.raw64 = raw64;

    const uint32_t upper = static_cast<uint32_t>(raw64 >> 32);
    const uint32_t lower = static_cast<uint32_t>(raw64 & 0xFFFFFFFFULL);

    ir.i_bit = ((upper >> 31) & 1u) != 0u;
    ir.e_bit = ((upper >> 30) & 1u) != 0u;
    ir.m_bit = ((upper >> 29) & 1u) != 0u;

    // No ISA VU1, bit 24=X, bit 23=Y, bit 22=Z, bit 21=W -> convertemos para bit0=X..bit3=W
    const auto map_dest_mask = [](uint8_t d) noexcept -> uint8_t {
        return static_cast<uint8_t>(
            (((d >> 3) & 1u) << 0) |
            (((d >> 2) & 1u) << 1) |
            (((d >> 1) & 1u) << 2) |
            (((d >> 0) & 1u) << 3)
        );
    };

    const uint8_t raw_dest = static_cast<uint8_t>((upper >> 21) & 0xFu);
    const uint8_t ft       = static_cast<uint8_t>((upper >> 16) & 0x1Fu);
    const uint8_t fs       = static_cast<uint8_t>((upper >> 11) & 0x1Fu);
    const uint8_t fd       = static_cast<uint8_t>((upper >> 6) & 0x1Fu);
    const uint8_t op6      = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t mask     = map_dest_mask(raw_dest);

    ir.u_subop = op6;

    if (op6 >= 0x3Cu) {
        // Tabela especial2 (11-bit opcode: (upper[10:6] << 2) | upper[1:0])
        const uint16_t sp2 = static_cast<uint16_t>(((upper >> 4) & 0x7Cu) | (upper & 0x3u));
        ir.u_sp2 = sp2;
        switch (sp2) {
            case 0x2Fu: // NOP
                ir.upper_op = UpperOp::Nop;
                break;
            case 0x1Fu: // CLIPw.xyz
                ir.upper_op     = UpperOp::Clip;
                ir.u_src0       = fs;
                ir.u_src1       = ft;
                ir.u_read0_mask = 0x7u;
                ir.u_read1_mask = 0x8u;
                break;
            case 0x15u: // FTOI4
                ir.upper_op     = UpperOp::Ftoi4;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x14u: // FTOI0
                ir.upper_op     = UpperOp::Ftoi0;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x16u: // FTOI12
                ir.upper_op     = UpperOp::Ftoi12;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x17u: // FTOI15
                ir.upper_op     = UpperOp::Ftoi15;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x10u: // ITOF0
                ir.upper_op     = UpperOp::Itof0;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x11u: // ITOF4
                ir.upper_op     = UpperOp::Itof4;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x12u: // ITOF12
                ir.upper_op     = UpperOp::Itof12;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x13u: // ITOF15
                ir.upper_op     = UpperOp::Itof15;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x1Du: // ABS
                ir.upper_op     = UpperOp::Abs;
                ir.u_dst        = ft;
                ir.u_src0       = fs;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                break;
            case 0x2Eu: // OPMULA (grava ACC.xyz)
                ir.upper_op     = UpperOp::Opmula;
                ir.u_writes_acc = true;
                ir.u_write_mask = 0x7u;
                ir.u_src0       = fs;
                ir.u_src1       = ft;
                ir.u_read0_mask = 0x7u;
                ir.u_read1_mask = 0x7u;
                break;
            default:
                // Acumulador: ADDA*, SUBA*, MADDA*, MSUBA*, MULA* (sp2 0x00..0x2D)
                ir.upper_op     = UpperOp::Fmac;
                ir.u_writes_acc = true;
                ir.u_src0       = fs;
                ir.u_src1       = ft;
                ir.u_write_mask = mask;
                ir.u_read0_mask = mask;
                ir.u_bc         = static_cast<uint8_t>(sp2 & 3u);
                if (sp2 == 0x1Cu || sp2 == 0x20u || sp2 == 0x21u || sp2 == 0x24u || sp2 == 0x25u) {
                    ir.u_reads_q    = true;
                    ir.u_read1_mask = 0u;
                } else if (sp2 == 0x1Eu || sp2 == 0x22u || sp2 == 0x23u || sp2 == 0x26u || sp2 == 0x27u) {
                    ir.u_reads_i    = true;
                    ir.u_read1_mask = 0u;
                } else if (sp2 <= 0x1Bu) {
                    ir.u_read1_mask = static_cast<uint8_t>(1u << ir.u_bc);
                } else {
                    ir.u_read1_mask = mask;
                }
                break;
        }
    } else if (op6 == 0x2Eu) { // OPMSUB (fd.xyz = ACC.xyz - cross(fs, ft))
        ir.upper_op     = UpperOp::Opmsub;
        ir.u_dst        = fd;
        ir.u_src0       = fs;
        ir.u_src1       = ft;
        ir.u_write_mask = 0x7u;
        ir.u_read0_mask = 0x7u;
        ir.u_read1_mask = 0x7u;
    } else {
        // Tabela principal FMAC (0x00..0x3B)
        ir.upper_op     = (op6 == 0x10u || op6 == 0x11u || op6 == 0x12u || op6 == 0x13u ||
                           op6 == 0x14u || op6 == 0x15u || op6 == 0x16u || op6 == 0x17u ||
                           op6 == 0x1Du || op6 == 0x1Fu || op6 == 0x2Bu || op6 == 0x2Fu)
                              ? UpperOp::MaxMin
                              : UpperOp::Fmac;
        ir.u_dst        = fd;
        ir.u_src0       = fs;
        ir.u_src1       = ft;
        ir.u_write_mask = mask;
        ir.u_read0_mask = mask;
        ir.u_bc         = op6 & 3u;

        if (op6 == 0x1Cu || op6 == 0x20u || op6 == 0x21u || op6 == 0x24u || op6 == 0x25u) {
            ir.u_reads_q    = true;
            ir.u_read1_mask = 0u;
        } else if (op6 == 0x1Du || op6 == 0x1Eu || op6 == 0x1Fu ||
                   op6 == 0x22u || op6 == 0x23u || op6 == 0x26u || op6 == 0x27u) {
            ir.u_reads_i    = true;
            ir.u_read1_mask = 0u;
        } else if (op6 <= 0x1Bu) {
            ir.u_read1_mask = static_cast<uint8_t>(1u << ir.u_bc);
        } else {
            ir.u_read1_mask = mask;
        }
    }

    // Decodificação Lower (ou LOI imediato se I-bit == 1)
    if (ir.i_bit) {
        ir.lower_imm_f32 = std::bit_cast<float>(lower);
        ir.lower_op      = LowerOp::Nop;
        return ir;
    }
    if (lower == 0x00000000u || lower == 0x8000033Cu) {
        ir.lower_op = LowerOp::Nop;
        return ir;
    }

    const uint8_t  top7   = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t  l_dest = map_dest_mask(static_cast<uint8_t>((lower >> 21) & 0xFu));
    const uint8_t  l_ft   = static_cast<uint8_t>((lower >> 16) & 0x1Fu);
    const uint8_t  l_fs   = static_cast<uint8_t>((lower >> 11) & 0x1Fu);
    const uint8_t  l_fd   = static_cast<uint8_t>((lower >> 6) & 0x1Fu);
    const uint8_t  l_op6  = static_cast<uint8_t>(lower & 0x3Fu);
    const int16_t  imm11  = static_cast<int16_t>(static_cast<int16_t>((lower & 0x7FFu) << 5) >> 5);

    ir.l_imm11 = imm11;
    ir.l_imm24 = lower & 0xFFFFFFu;
    ir.l_fsf   = static_cast<uint8_t>((lower >> 21) & 0x3u);
    ir.l_ftf   = static_cast<uint8_t>((lower >> 23) & 0x3u);

    if (top7 == 0x40u) {
        if (l_op6 >= 0x3Cu) {
            const uint16_t lsp2 = static_cast<uint16_t>(((lower >> 4) & 0x7Cu) | (lower & 0x3u));
            ir.l_subop = static_cast<uint8_t>(lsp2 & 0xFFu);
            ir.l_imm11 = 0; // LQI/SQI/LQD/SQD/ILWR/ISWR não têm deslocamento imm11
            switch (lsp2) {
                case 0x30u: // MOVE
                    ir.lower_op       = LowerOp::Move;
                    ir.l_vf_dst       = l_ft;
                    ir.l_vf_src       = l_fs;
                    ir.l_vf_write_msk = l_dest;
                    ir.l_vf_read_msk  = l_dest;
                    break;
                case 0x31u: // MR32
                    ir.lower_op       = LowerOp::Mr32;
                    ir.l_vf_dst       = l_ft;
                    ir.l_vf_src       = l_fs;
                    ir.l_vf_write_msk = l_dest;
                    ir.l_vf_read_msk  = 0xFu;
                    break;
                case 0x34u: // LQI
                    ir.lower_op       = LowerOp::Lqi;
                    ir.l_vf_dst       = l_ft;
                    ir.l_vf_write_msk = l_dest;
                    ir.l_vi_src0      = l_fs & 0xFu;
                    ir.l_vi_dst       = l_fs & 0xFu;
                    break;
                case 0x35u: // SQI
                    ir.lower_op      = LowerOp::Sqi;
                    ir.l_vf_src      = l_fs;
                    ir.l_vf_read_msk = l_dest;
                    ir.l_vi_src0     = l_ft & 0xFu;
                    ir.l_vi_dst      = l_ft & 0xFu;
                    break;
                case 0x36u: // LQD
                    ir.lower_op       = LowerOp::Lqd;
                    ir.l_vf_dst       = l_ft;
                    ir.l_vf_write_msk = l_dest;
                    ir.l_vi_src0      = l_fs & 0xFu;
                    ir.l_vi_dst       = l_fs & 0xFu;
                    break;
                case 0x37u: // SQD
                    ir.lower_op      = LowerOp::Sqd;
                    ir.l_vf_src      = l_fs;
                    ir.l_vf_read_msk = l_dest;
                    ir.l_vi_src0     = l_ft & 0xFu;
                    ir.l_vi_dst      = l_ft & 0xFu;
                    break;
                case 0x38u: // DIV
                    ir.lower_op      = LowerOp::Div;
                    ir.l_vf_src      = l_fs;
                    ir.l_vf_dst      = l_ft;
                    ir.l_vf_read_msk = static_cast<uint8_t>(1u << ir.l_fsf);
                    break;
                case 0x39u: // SQRT
                    ir.lower_op = LowerOp::Sqrt;
                    ir.l_vf_dst = l_ft;
                    break;
                case 0x3Au: // RSQRT
                    ir.lower_op      = LowerOp::Rsqrt;
                    ir.l_vf_src      = l_fs;
                    ir.l_vf_dst      = l_ft;
                    ir.l_vf_read_msk = static_cast<uint8_t>(1u << ir.l_fsf);
                    break;
                case 0x3Bu: // WAITQ
                    ir.lower_op = LowerOp::WaitQ;
                    break;
                case 0x3Cu: // MTIR
                    ir.lower_op      = LowerOp::Mtir;
                    ir.l_vi_dst      = l_ft & 0xFu;
                    ir.l_vf_src      = l_fs;
                    ir.l_vf_read_msk = static_cast<uint8_t>(1u << ir.l_fsf);
                    break;
                case 0x3Du: // MFIR
                    ir.lower_op       = LowerOp::Mfir;
                    ir.l_vf_dst       = l_ft;
                    ir.l_vf_write_msk = l_dest;
                    ir.l_vi_src0      = l_fs & 0xFu;
                    break;
                case 0x3Eu: // ILWR
                    ir.lower_op       = LowerOp::Ilw;
                    ir.l_vi_dst       = l_ft & 0xFu;
                    ir.l_vi_src0      = l_fs & 0xFu;
                    ir.l_vf_read_msk  = l_dest;
                    break;
                case 0x3Fu: // ISWR
                    ir.lower_op       = LowerOp::Isw;
                    ir.l_vi_src0      = l_fs & 0xFu;
                    ir.l_vi_src1      = l_ft & 0xFu;
                    ir.l_vf_read_msk  = l_dest;
                    break;
                case 0x64u: // MFP (PS2 hardware encoding: 0x64)
                    ir.lower_op       = LowerOp::Mfp;
                    ir.l_vf_dst       = l_ft;
                    ir.l_vf_write_msk = l_dest;
                    break;
                case 0x68u: // XTOP (PS2 hardware encoding: 0x68)
                    ir.lower_op = LowerOp::Xtop;
                    ir.l_vi_dst = l_ft & 0xFu;
                    break;
                case 0x69u: // XITOP (PS2 hardware encoding: 0x69)
                    ir.lower_op = LowerOp::Xitop;
                    ir.l_vi_dst = l_ft & 0xFu;
                    break;
                case 0x6Cu: // XGKICK (PS2 hardware encoding: 0x6C)
                    ir.lower_op  = LowerOp::Xgkick;
                    ir.l_vi_src0 = l_fs & 0xFu;
                    break;
                case 0x70u: // ESADD
                case 0x71u: // ERSADD
                case 0x72u: // ELENG
                case 0x73u: // ERLENG
                case 0x74u: // EATANxy
                case 0x75u: // EATANxz
                case 0x76u: // ESUM
                case 0x77u: // ERSQRT
                case 0x78u: // ESQRT
                case 0x79u: // ESIN
                case 0x7Au: // ERCPR
                case 0x7Cu: // EATAN
                case 0x7Du: // EEXP
                    ir.lower_op      = LowerOp::EfuOp;
                    ir.l_vf_src      = l_fs;
                    ir.l_vf_read_msk = (lsp2 <= 0x76u) ? 0xFu : static_cast<uint8_t>(1u << ir.l_fsf);
                    break;
                case 0x7Bu: // WAITP
                    ir.lower_op = LowerOp::WaitP;
                    break;
                default:
                    ir.lower_op = LowerOp::Nop;
                    break;
            }
        } else {
            // IADD (0x30), ISUB (0x31), IADDI (0x32), IAND (0x34), IOR (0x35)
            ir.l_subop = l_op6;
            if (l_op6 == 0x30u || l_op6 == 0x31u || l_op6 == 0x34u || l_op6 == 0x35u) {
                ir.lower_op  = LowerOp::IAlu;
                ir.l_vi_dst  = l_fd & 0xFu;
                ir.l_vi_src0 = l_fs & 0xFu;
                ir.l_vi_src1 = l_ft & 0xFu;
            } else if (l_op6 == 0x32u) { // IADDI (imm5 assinado em bits [10:6])
                ir.lower_op  = LowerOp::IAlu;
                ir.l_vi_dst  = l_ft & 0xFu;
                ir.l_vi_src0 = l_fs & 0xFu;
                const int16_t imm5 = static_cast<int16_t>(static_cast<int16_t>((l_fd & 0x1Fu) << 11) >> 11);
                ir.l_imm11   = imm5;
            }
        }
    } else {
        ir.l_subop = top7;
        switch (top7) {
            case 0x00u: // LQ
                ir.lower_op       = LowerOp::Lq;
                ir.l_vf_dst       = l_ft;
                ir.l_vf_write_msk = l_dest;
                ir.l_vi_src0      = l_fs & 0xFu;
                break;
            case 0x01u: // SQ
                ir.lower_op      = LowerOp::Sq;
                ir.l_vf_src      = l_fs;
                ir.l_vf_read_msk = l_dest;
                ir.l_vi_src0     = l_ft & 0xFu;
                break;
            case 0x04u: // ILW
                ir.lower_op       = LowerOp::Ilw;
                ir.l_vi_dst       = l_ft & 0xFu;
                ir.l_vi_src0      = l_fs & 0xFu;
                ir.l_vf_read_msk  = l_dest;
                break;
            case 0x05u: // ISW
                ir.lower_op       = LowerOp::Isw;
                ir.l_vi_src0      = l_fs & 0xFu;
                ir.l_vi_src1      = l_ft & 0xFu;
                ir.l_vf_read_msk  = l_dest;
                break;
            case 0x08u: // IADDIU
            case 0x09u: // ISUBIU
                ir.lower_op  = LowerOp::IAlu;
                ir.l_subop   = 0x32u;
                ir.l_vi_dst  = l_ft & 0xFu;
                ir.l_vi_src0 = l_fs & 0xFu;
                {
                    const uint16_t imm15 = static_cast<uint16_t>((lower & 0x7FFu) | (((lower >> 21) & 0xFu) << 11));
                    ir.l_imm11 = (top7 == 0x08u) ? static_cast<int16_t>(imm15) : static_cast<int16_t>(-static_cast<int32_t>(imm15));
                }
                break;
            case 0x10u: ir.lower_op = LowerOp::Fceq;  ir.l_vi_dst = 1; break;
            case 0x11u: ir.lower_op = LowerOp::Fcset; break;
            case 0x12u: ir.lower_op = LowerOp::Fcand; ir.l_vi_dst = 1; break;
            case 0x13u: ir.lower_op = LowerOp::Fcor;  ir.l_vi_dst = 1; break;
            case 0x14u: // FSEQ (imm12: bit 21 -> bit 11, bits 10..0 -> bits 10..0)
                ir.lower_op = LowerOp::Fseq;
                ir.l_vi_dst = l_ft & 0xFu;
                ir.l_imm24  = (((lower >> 21) & 1u) << 11) | (lower & 0x7FFu);
                break;
            case 0x15u: // FSSET
                ir.lower_op = LowerOp::Fsset;
                ir.l_imm24  = (((lower >> 21) & 1u) << 11) | (lower & 0x7FFu);
                break;
            case 0x16u: // FSAND
                ir.lower_op = LowerOp::Fsand;
                ir.l_vi_dst = l_ft & 0xFu;
                ir.l_imm24  = (((lower >> 21) & 1u) << 11) | (lower & 0x7FFu);
                break;
            case 0x17u: // FSOR
                ir.lower_op = LowerOp::Fsor;
                ir.l_vi_dst = l_ft & 0xFu;
                ir.l_imm24  = (((lower >> 21) & 1u) << 11) | (lower & 0x7FFu);
                break;
            case 0x18u: ir.lower_op = LowerOp::Fmeq;  ir.l_vi_dst = l_ft & 0xFu; ir.l_vi_src0 = l_fs & 0xFu; break;
            case 0x1Au: ir.lower_op = LowerOp::Fmand; ir.l_vi_dst = l_ft & 0xFu; ir.l_vi_src0 = l_fs & 0xFu; break;
            case 0x1Bu: ir.lower_op = LowerOp::Fmor;  ir.l_vi_dst = l_ft & 0xFu; ir.l_vi_src0 = l_fs & 0xFu; break;
            case 0x1Cu: ir.lower_op = LowerOp::Fcget; ir.l_vi_dst = l_ft & 0xFu; break;
            case 0x20u: // B
            case 0x21u: // BAL
                ir.lower_op      = LowerOp::BranchUncond;
                ir.branch_target = static_cast<uint16_t>((pc + 1 + imm11) & 0x7FFu);
                if (top7 == 0x21u) ir.l_vi_dst = l_ft & 0xFu;
                break;
            case 0x24u: // JR
                ir.lower_op  = LowerOp::Jr;
                ir.l_vi_src0 = l_fs & 0xFu;
                break;
            case 0x25u: // JALR
                ir.lower_op  = LowerOp::Jal;
                ir.l_vi_src0 = l_fs & 0xFu;
                ir.l_vi_dst  = l_ft & 0xFu;
                break;
            case 0x28u: // IBEQ
            case 0x29u: // IBNE
            case 0x2Cu: // IBLTZ
            case 0x2Du: // IBGTZ
            case 0x2Eu: // IBLEZ
            case 0x2Fu: // IBGEZ
                ir.lower_op      = LowerOp::BranchCond;
                ir.l_vi_src0     = l_fs & 0xFu;
                ir.l_vi_src1     = l_ft & 0xFu;
                ir.branch_target = static_cast<uint16_t>((pc + 1 + imm11) & 0x7FFu);
                break;
            default:
                ir.lower_op = LowerOp::Nop;
                break;
        }
    }
    return ir;
}

namespace detail {

struct ConstViState {
    uint16_t                  known_mask = 1u; // VI00 sempre conhecido (= 0)
    std::array<uint16_t, 16>  val{};

    bool operator==(const ConstViState& o) const noexcept {
        if (known_mask != o.known_mask) return false;
        for (int i = 1; i < 16; ++i) {
            if (((known_mask >> i) & 1u) != 0u && val[static_cast<std::size_t>(i)] != o.val[static_cast<std::size_t>(i)]) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool is_known(uint8_t r) const noexcept {
        return ((known_mask >> (r & 0xFu)) & 1u) != 0u;
    }

    void set_const(uint8_t r, uint16_t v) noexcept {
        r &= 0xFu;
        if (r == 0u) return;
        known_mask |= static_cast<uint16_t>(1u << r);
        val[r] = v;
    }

    void set_unknown(uint8_t r) noexcept {
        r &= 0xFu;
        if (r == 0u) return;
        known_mask &= static_cast<uint16_t>(~(1u << r));
    }

    [[nodiscard]] static ConstViState join(const ConstViState& a, const ConstViState& b) noexcept {
        ConstViState out{};
        out.known_mask = 1u;
        for (int i = 1; i < 16; ++i) {
            if (a.is_known(static_cast<uint8_t>(i)) && b.is_known(static_cast<uint8_t>(i)) &&
                a.val[static_cast<std::size_t>(i)] == b.val[static_cast<std::size_t>(i)]) {
                out.set_const(static_cast<uint8_t>(i), a.val[static_cast<std::size_t>(i)]);
            }
        }
        return out;
    }
};

inline void step_const_vi(ConstViState& st, const IrVliwPair& ir) noexcept {
    if (ir.i_bit) return;
    switch (ir.lower_op) {
        case LowerOp::IAlu:
            if (ir.l_vi_dst == 0u) break;
            if (ir.l_subop == 0x32u) { // IADDI / IADDIU / ISUBIU
                if (st.is_known(ir.l_vi_src0)) {
                    st.set_const(ir.l_vi_dst, static_cast<uint16_t>(st.val[ir.l_vi_src0] + ir.l_imm11));
                } else {
                    st.set_unknown(ir.l_vi_dst);
                }
            } else if (st.is_known(ir.l_vi_src0) && st.is_known(ir.l_vi_src1)) {
                const uint16_t a = st.val[ir.l_vi_src0];
                const uint16_t b = st.val[ir.l_vi_src1];
                if (ir.l_subop == 0x30u) st.set_const(ir.l_vi_dst, static_cast<uint16_t>(a + b));
                else if (ir.l_subop == 0x31u) st.set_const(ir.l_vi_dst, static_cast<uint16_t>(a - b));
                else if (ir.l_subop == 0x34u) st.set_const(ir.l_vi_dst, static_cast<uint16_t>(a & b));
                else if (ir.l_subop == 0x35u) st.set_const(ir.l_vi_dst, static_cast<uint16_t>(a | b));
                else st.set_unknown(ir.l_vi_dst);
            } else {
                st.set_unknown(ir.l_vi_dst);
            }
            break;
        case LowerOp::Lqi:
        case LowerOp::Sqi:
            if (ir.l_vi_dst != 0u) {
                if (st.is_known(ir.l_vi_dst)) st.set_const(ir.l_vi_dst, static_cast<uint16_t>(st.val[ir.l_vi_dst] + 1u));
                else st.set_unknown(ir.l_vi_dst);
            }
            break;
        case LowerOp::Lqd:
        case LowerOp::Sqd:
            if (ir.l_vi_dst != 0u) {
                if (st.is_known(ir.l_vi_dst)) st.set_const(ir.l_vi_dst, static_cast<uint16_t>(st.val[ir.l_vi_dst] - 1u));
                else st.set_unknown(ir.l_vi_dst);
            }
            break;
        case LowerOp::BranchUncond:
        case LowerOp::Jal:
            if (ir.l_vi_dst != 0u) {
                st.set_const(ir.l_vi_dst, static_cast<uint16_t>((ir.pc + 2u) & 0x7FFu));
            }
            break;
        default:
            if (ir.l_vi_dst != 0u) {
                st.set_unknown(ir.l_vi_dst);
            }
            break;
    }
}

inline bool is_branch_op(LowerOp op) noexcept {
    return op == LowerOp::BranchCond || op == LowerOp::BranchUncond ||
           op == LowerOp::Jr || op == LowerOp::Jal;
}

} // namespace detail

// Reconstrói o CFG completo com delay slots + propagação ConstViState para JR/JALR
// e determina automaticamente se o kernel é StatelessParallel (Worker Pool multi-core).
[[nodiscard]] inline Vu1ProgramCfg build_vu1_cfg(const uint64_t* micro_mem, uint16_t entry_pc) {
    Vu1ProgramCfg cfg{};
    cfg.entry_pc = entry_pc & 0x7FFu;

    std::set<uint16_t> visited;
    std::set<uint16_t> leaders;
    std::array<std::vector<detail::ConstViState>, 2048> seen_states{};
    std::vector<std::pair<uint16_t, detail::ConstViState>> worklist;

    auto enqueue = [&](uint16_t target_pc, const detail::ConstViState& st) {
        const uint16_t t = target_pc & 0x7FFu;
        auto& bucket = seen_states[t];
        for (const auto& prev : bucket) {
            if (prev == st) return;
        }
        if (bucket.size() >= 8u) {
            const detail::ConstViState merged = detail::ConstViState::join(bucket.back(), st);
            for (const auto& prev : bucket) {
                if (prev == merged) return;
            }
            bucket.back() = merged;
            worklist.emplace_back(t, merged);
            return;
        }
        bucket.push_back(st);
        worklist.emplace_back(t, st);
    };

    leaders.insert(cfg.entry_pc);
    enqueue(cfg.entry_pc, detail::ConstViState{});

    // Passo 1: descobre todos os PCs alcançáveis, líderes e alvos indiretos (JR/JALR)
    while (!worklist.empty()) {
        auto [pc, vi_st] = worklist.back();
        worklist.pop_back();
        while (true) {
            visited.insert(pc);
            const IrVliwPair ir = decode_vliw_pair(pc, micro_mem[pc]);
            const uint16_t delay_pc = static_cast<uint16_t>((pc + 1u) & 0x7FFu);

            if (ir.e_bit) {
                visited.insert(delay_pc);
                break;
            }
            if (detail::is_branch_op(ir.lower_op)) {
                visited.insert(delay_pc);
                const bool is_indirect = (ir.lower_op == LowerOp::Jr || ir.lower_op == LowerOp::Jal);
                const bool jr_known = is_indirect && vi_st.is_known(ir.l_vi_src0);
                const uint16_t jr_tgt = jr_known ? static_cast<uint16_t>(vi_st.val[ir.l_vi_src0] & 0x7FFu) : 0u;

                detail::ConstViState after_br = vi_st;
                detail::step_const_vi(after_br, ir);
                detail::step_const_vi(after_br, decode_vliw_pair(delay_pc, micro_mem[delay_pc]));

                const uint16_t fall_pc = static_cast<uint16_t>((pc + 2u) & 0x7FFu);
                if (!is_indirect) {
                    leaders.insert(ir.branch_target);
                    enqueue(ir.branch_target, after_br);
                } else if (jr_known) {
                    cfg.indirect_targets.insert(jr_tgt);
                    leaders.insert(jr_tgt);
                    enqueue(jr_tgt, after_br);
                }
                if (ir.lower_op == LowerOp::BranchCond || ir.lower_op == LowerOp::Jal ||
                    (ir.lower_op == LowerOp::BranchUncond && ir.l_vi_dst != 0u)) {
                    leaders.insert(fall_pc);
                    if (ir.lower_op == LowerOp::Jal || (ir.lower_op == LowerOp::BranchUncond && ir.l_vi_dst != 0u)) {
                        cfg.indirect_targets.insert(fall_pc);
                    }
                    enqueue(fall_pc, after_br);
                }
                break;
            }

            detail::step_const_vi(vi_st, ir);
            auto& bucket = seen_states[delay_pc];
            bool already = false;
            for (const auto& prev : bucket) {
                if (prev == vi_st) { already = true; break; }
            }
            if (already) break;
            if (bucket.size() < 8u) {
                bucket.push_back(vi_st);
            } else {
                const detail::ConstViState merged = detail::ConstViState::join(bucket.back(), vi_st);
                bool merged_seen = false;
                for (const auto& prev : bucket) {
                    if (prev == merged) { merged_seen = true; break; }
                }
                if (merged_seen) break;
                bucket.back() = merged;
                vi_st = merged;
            }
            pc = delay_pc;
        }
    }

    // Passo 2: materializa cada BasicBlock e executa o simulador estático de ciclos/hazards
    uint32_t vf_defined_entry = 1u; // VF00 sempre definido
    uint32_t vi_defined_entry = 1u; // VI00 sempre definido
    bool reads_uninitialized_state = false;

    for (uint16_t leader : leaders) {
        if (visited.count(leader) == 0u) continue;
        Vu1BasicBlock bb{};
        bb.start_pc = leader;

        uint16_t pc = leader;
        while (true) {
            IrVliwPair ir = decode_vliw_pair(pc, micro_mem[pc]);
            auto record_uses = [&](const IrVliwPair& x) {
                if (x.lower_op == LowerOp::Xgkick) cfg.uses_xgkick = true;
                if (x.lower_op == LowerOp::EfuOp || x.lower_op == LowerOp::WaitP || x.lower_op == LowerOp::Mfp) cfg.uses_efu = true;
                if (x.lower_op == LowerOp::Fceq || x.lower_op == LowerOp::Fcand ||
                    x.lower_op == LowerOp::Fcor || x.lower_op == LowerOp::Fcget) cfg.reads_clip_any = true;
                if (is_mac_reader(x.lower_op)) cfg.reads_mac_any = true;
                if (is_status_reader(x.lower_op)) cfg.reads_status_any = true;
            };
            record_uses(ir);
            bb.instructions.push_back(ir);

            const uint16_t next_pc = static_cast<uint16_t>((pc + 1u) & 0x7FFu);
            if (ir.e_bit) {
                IrVliwPair delay_ir = decode_vliw_pair(next_pc, micro_mem[next_pc]);
                record_uses(delay_ir);
                bb.instructions.push_back(delay_ir);
                bb.ends_with_e_bit = true;
                break;
            }
            if (detail::is_branch_op(ir.lower_op)) {
                IrVliwPair delay_ir = decode_vliw_pair(next_pc, micro_mem[next_pc]);
                record_uses(delay_ir);
                bb.instructions.push_back(delay_ir);
                if (ir.lower_op == LowerOp::BranchCond) {
                    bb.has_fallthrough = true;
                    bb.fallthrough_pc  = static_cast<uint16_t>((pc + 2u) & 0x7FFu);
                }
                break;
            }
            if (leaders.count(next_pc) != 0u && next_pc != leader) {
                bb.has_fallthrough = true;
                bb.fallthrough_pc  = next_pc;
                break;
            }
            if (visited.count(next_pc) == 0u || bb.instructions.size() >= 2048u) {
                break;
            }
            pc = next_pc;
        }

        analyze_basic_block_pipelines(bb.instructions);

        // Verifica liveness na entrada do bloco inicial para StatelessParallel (Spec §3.2 item 6)
        if (leader == cfg.entry_pc) {
            for (const auto& inst : bb.instructions) {
                if (inst.u_src0 != 0u && inst.u_read0_mask != 0u && ((vf_defined_entry & (1u << inst.u_src0)) == 0u)) {
                    reads_uninitialized_state = true;
                }
                if (inst.u_src1 != 0u && inst.u_read1_mask != 0u && ((vf_defined_entry & (1u << inst.u_src1)) == 0u)) {
                    reads_uninitialized_state = true;
                }
                if (!inst.i_bit) {
                    if (inst.l_vf_src != 0u && inst.l_vf_read_msk != 0u && ((vf_defined_entry & (1u << inst.l_vf_src)) == 0u)) {
                        reads_uninitialized_state = true;
                    }
                    if (inst.l_vi_src0 != 0u && ((vi_defined_entry & (1u << inst.l_vi_src0)) == 0u)) {
                        reads_uninitialized_state = true;
                    }
                    if (inst.l_vi_src1 != 0u && ((vi_defined_entry & (1u << inst.l_vi_src1)) == 0u)) {
                        reads_uninitialized_state = true;
                    }
                    if (inst.l_vf_dst != 0u && inst.l_vf_write_msk == 0xFu) {
                        vf_defined_entry |= (1u << inst.l_vf_dst);
                    }
                    if (inst.l_vi_dst != 0u) {
                        vi_defined_entry |= (1u << inst.l_vi_dst);
                    }
                }
                if (inst.u_dst != 0u && inst.u_write_mask == 0xFu) {
                    vf_defined_entry |= (1u << inst.u_dst);
                }
            }
        }

        cfg.blocks.emplace(leader, std::move(bb));
    }

    cfg.is_stateless_parallel = !reads_uninitialized_state;
    return cfg;
}

} // namespace ps2::vu1_aot
