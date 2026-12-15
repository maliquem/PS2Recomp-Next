// tools/vu1_aot_compiler/vu1_cycle_sim.hpp
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace ps2::vu1_aot {

enum class UpperOp : uint8_t {
    Nop = 0,
    Fmac,
    Clip,
    Ftoi4,
    Ftoi0,
    Ftoi12,
    Ftoi15,
    Itof0,
    Itof4,
    Itof12,
    Itof15,
    Abs,
    MaxMin,
    Opmula,
    Opmsub
};

enum class LowerOp : uint8_t {
    Nop = 0,
    Div,
    Rsqrt,
    WaitQ,
    Lq,
    Sq,
    IAlu,
    Ilw,
    Fcand,
    Fmand,
    BranchCond,
    Sqrt,
    Lqi,
    Lqd,
    Sqi,
    Sqd,
    Isw,
    Move,
    Mr32,
    Mfir,
    Mtir,
    Xtop,
    Xitop,
    Xgkick,
    BranchUncond,
    Jal,
    Jr,
    Fcget,
    Fcset,
    Fceq,
    Fcor,
    Fmeq,
    Fmor,
    Fsq,
    Fsand,
    Fseq,
    Fsor,
    Fsset,
    WaitP,
    EfuOp,
    Mfp
};

struct IrVliwPair {
    // Contrato da Fase 3 verificado por ps2_phase3_phase4_tests.cpp
    UpperOp  upper_op       = UpperOp::Nop;
    uint8_t  u_dst          = 0;
    uint8_t  u_src0         = 0;
    uint8_t  u_src1         = 0;
    uint8_t  u_write_mask   = 0;
    uint8_t  u_read0_mask   = 0;
    uint8_t  u_read1_mask   = 0;
    bool     u_reads_q      = false;
    bool     u_reads_i      = false;

    bool     i_bit          = false;
    float    lower_imm_f32  = 0.0f;
    LowerOp  lower_op       = LowerOp::Nop;
    uint8_t  l_vf_dst       = 0;
    uint8_t  l_vf_write_msk = 0;
    uint8_t  l_vf_src       = 0;
    uint8_t  l_vf_read_msk  = 0;
    uint8_t  l_vi_dst       = 0;
    uint8_t  l_vi_src0      = 0;
    uint8_t  l_vi_src1      = 0;

    uint32_t resolved_cycle      = 0;
    int      resolved_q_ssa_id   = 0;
    int      resolved_mac_src_ir = -1;
    int      resolved_clip_count = 0;
    bool     needs_mac_flag      = false;
    bool     needs_clip_flag     = false;
    bool     branch_reads_old_vi = false;

    // Metadados adicionais para o emitter C++20/AVX2
    uint16_t pc                = 0;
    uint64_t raw64             = 0;
    bool     e_bit             = false;
    bool     m_bit             = false;
    bool     needs_status_flag = false;
    uint8_t  u_subop           = 0;
    uint8_t  l_subop           = 0;
    uint8_t  u_bc              = 0;
    uint8_t  l_fsf             = 0;
    uint8_t  l_ftf             = 0;
    int16_t  l_imm11           = 0;
    uint32_t l_imm24           = 0;
    uint16_t branch_target     = 0;
    bool     u_writes_acc      = false;
    uint16_t u_sp2             = 0;
    uint8_t  branch_old_vi_reg = 0;
    uint32_t cycle_delta       = 1;
};

[[nodiscard]] inline bool is_fmac_writing_op(UpperOp op) noexcept {
    return op != UpperOp::Nop && op != UpperOp::Clip;
}

[[nodiscard]] inline bool is_mac_flag_writing_op(UpperOp op) noexcept {
    return op == UpperOp::Fmac || op == UpperOp::Opmula || op == UpperOp::Opmsub;
}

[[nodiscard]] inline bool is_lower_vf_load(LowerOp op) noexcept {
    return op == LowerOp::Lq || op == LowerOp::Lqi || op == LowerOp::Lqd ||
           op == LowerOp::Move || op == LowerOp::Mr32 || op == LowerOp::Mfir ||
           op == LowerOp::Mfp;
}

[[nodiscard]] inline bool is_mac_reader(LowerOp op) noexcept {
    return op == LowerOp::Fmand || op == LowerOp::Fmeq || op == LowerOp::Fmor;
}

[[nodiscard]] inline bool is_status_reader(LowerOp op) noexcept {
    return op == LowerOp::Fsand || op == LowerOp::Fseq || op == LowerOp::Fsor || op == LowerOp::Fsq;
}

inline void analyze_basic_block_pipelines(std::vector<IrVliwPair>& bb) noexcept {
    uint32_t cycle = 0;
    uint32_t vf_ready[32][4]{};

    int      q_active_ssa  = 0;
    int      q_pending_ssa = -1;
    int      next_q_ssa    = 1;
    uint32_t q_ready_cycle = 0;

    struct FlagEvent {
        int      ir_idx;
        uint32_t ready_cycle;
    };
    std::deque<FlagEvent> mac_events;
    std::deque<FlagEvent> clip_events;
    int matured_clips    = 0;
    int prev_ialu_vi_dst = -1;

    for (std::size_t idx = 0; idx < bb.size(); ++idx) {
        auto& inst = bb[idx];
        uint32_t required_cycle = cycle;

        auto check_vf_read = [&](uint8_t reg, uint8_t mask) noexcept {
            if (reg == 0u || mask == 0u) return;
            for (int c = 0; c < 4; ++c) {
                if ((mask & (1u << c)) != 0u) {
                    required_cycle = std::max(required_cycle, vf_ready[reg][c]);
                }
            }
        };

        check_vf_read(inst.u_src0, inst.u_read0_mask);
        check_vf_read(inst.u_src1, inst.u_read1_mask);
        if (!inst.i_bit) {
            check_vf_read(inst.l_vf_src, inst.l_vf_read_msk);
        }

        if (!inst.i_bit &&
            (inst.lower_op == LowerOp::WaitQ ||
             ((inst.lower_op == LowerOp::Div || inst.lower_op == LowerOp::Sqrt || inst.lower_op == LowerOp::Rsqrt) &&
              q_pending_ssa != -1))) {
            required_cycle = std::max(required_cycle, q_ready_cycle);
        }

        const bool stalled = (required_cycle > cycle);
        const uint32_t prev_cycle = cycle;
        cycle = required_cycle;
        inst.resolved_cycle = cycle;
        inst.cycle_delta = (idx == 0u) ? 1u : (1u + (cycle - prev_cycle));

        if (stalled) {
            prev_ialu_vi_dst = -1;
        }

        if (q_pending_ssa != -1 && cycle >= q_ready_cycle) {
            q_active_ssa  = q_pending_ssa;
            q_pending_ssa = -1;
        }
        if (inst.u_reads_q) {
            inst.resolved_q_ssa_id = q_active_ssa;
        }

        int latest_mac_ir = -1;
        for (const auto& ev : mac_events) {
            if (ev.ready_cycle <= cycle) {
                latest_mac_ir = ev.ir_idx;
            }
        }
        while (!clip_events.empty() && clip_events.front().ready_cycle <= cycle) {
            bb[static_cast<std::size_t>(clip_events.front().ir_idx)].needs_clip_flag = true;
            ++matured_clips;
            clip_events.pop_front();
        }
        inst.resolved_mac_src_ir = latest_mac_ir;
        inst.resolved_clip_count = matured_clips;

        if (!inst.i_bit) {
            if (is_mac_reader(inst.lower_op) && latest_mac_ir >= 0) {
                bb[static_cast<std::size_t>(latest_mac_ir)].needs_mac_flag = true;
            }
            if (is_status_reader(inst.lower_op) && latest_mac_ir >= 0) {
                bb[static_cast<std::size_t>(latest_mac_ir)].needs_status_flag = true;
            }
            if (inst.lower_op == LowerOp::BranchCond && prev_ialu_vi_dst > 0) {
                if (inst.l_vi_src0 == static_cast<uint8_t>(prev_ialu_vi_dst) ||
                    inst.l_vi_src1 == static_cast<uint8_t>(prev_ialu_vi_dst)) {
                    inst.branch_reads_old_vi = true;
                    inst.branch_old_vi_reg   = static_cast<uint8_t>(prev_ialu_vi_dst);
                }
            }
        }

        if (is_fmac_writing_op(inst.upper_op)) {
            if (inst.u_dst != 0u) {
                for (int c = 0; c < 4; ++c) {
                    if ((inst.u_write_mask & (1u << c)) != 0u) {
                        vf_ready[inst.u_dst][c] = cycle + 4u;
                    }
                }
            }
            if (is_mac_flag_writing_op(inst.upper_op)) {
                mac_events.push_back(FlagEvent{static_cast<int>(idx), cycle + 4u});
            }
        } else if (inst.upper_op == UpperOp::Clip) {
            clip_events.push_back(FlagEvent{static_cast<int>(idx), cycle + 4u});
        }

        prev_ialu_vi_dst = -1;
        if (!inst.i_bit) {
            if (is_lower_vf_load(inst.lower_op) && inst.l_vf_dst != 0u) {
                for (int c = 0; c < 4; ++c) {
                    if ((inst.l_vf_write_msk & (1u << c)) != 0u) {
                        if (!(inst.u_dst == inst.l_vf_dst && ((inst.u_write_mask & (1u << c)) != 0u))) {
                            vf_ready[inst.l_vf_dst][c] = cycle + 4u;
                        }
                    }
                }
            }
            if (inst.lower_op == LowerOp::Div || inst.lower_op == LowerOp::Sqrt) {
                q_pending_ssa = next_q_ssa++;
                q_ready_cycle = cycle + 7u;
            } else if (inst.lower_op == LowerOp::Rsqrt) {
                q_pending_ssa = next_q_ssa++;
                q_ready_cycle = cycle + 13u;
            } else if ((inst.lower_op == LowerOp::IAlu || inst.lower_op == LowerOp::Mtir) && inst.l_vi_dst != 0u) {
                prev_ialu_vi_dst = inst.l_vi_dst;
            } else if ((inst.lower_op == LowerOp::Lqi || inst.lower_op == LowerOp::Lqd ||
                        inst.lower_op == LowerOp::Sqi || inst.lower_op == LowerOp::Sqd) &&
                       inst.l_vi_src0 != 0u) {
                prev_ialu_vi_dst = inst.l_vi_src0;
            }
        }

        cycle += 1u;
    }
}

inline void execute_vliw_dual_write_step(
    __m128& vf_target,
    float&  reg_i,
    __m128  upper_val,
    uint8_t upper_mask,
    bool    i_bit,
    float   loi_imm,
    __m128  lower_val,
    uint8_t lower_mask) noexcept
{
    alignas(16) float dst[4];
    alignas(16) float up[4];
    alignas(16) float lo[4];
    _mm_store_ps(dst, vf_target);
    _mm_store_ps(up, upper_val);
    _mm_store_ps(lo, lower_val);

    if (!i_bit && lower_mask != 0u) {
        for (int c = 0; c < 4; ++c) {
            if ((lower_mask & (1u << c)) != 0u) {
                dst[c] = lo[c];
            }
        }
    }
    if (upper_mask != 0u) {
        for (int c = 0; c < 4; ++c) {
            if ((upper_mask & (1u << c)) != 0u) {
                dst[c] = up[c];
            }
        }
    }
    vf_target = _mm_load_ps(dst);

    if (i_bit) {
        reg_i = loi_imm;
    }
}

} // namespace ps2::vu1_aot
