// src/vif_vu1/vu1_micro_jit.cpp
#if defined(__clang__) || defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "vif_vu1/vu1_micro_jit.hpp"

#include "common/simd_ps2_math.hpp"
#include "common/xxhash64.hpp"
#include "vu1_cfg_lifter.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace ps2::vu1 {

namespace {

using namespace ps2::vu1_aot;

struct CacheKey {
    uint64_t hash     = 0u;
    uint16_t entry_pc = 0u;

    bool operator==(const CacheKey& o) const noexcept {
        return hash == o.hash && entry_pc == o.entry_pc;
    }
};

struct CacheKeyHash {
    std::size_t operator()(const CacheKey& k) const noexcept {
        const uint64_t mixed = k.hash ^ (static_cast<uint64_t>(k.entry_pc) * 0x9E3779B97F4A7C15ULL);
        return static_cast<std::size_t>(mixed ^ (mixed >> 32u));
    }
};

struct CompiledInsn {
    IrVliwPair ir{};
    int32_t    branch_target_block = -1;
    bool       next_has_vi_hazard  = false;
    uint8_t    hazard_vi_reg       = 0u;
    bool       upper_writes_vf     = false;
    bool       upper_writes_acc    = false;
    bool       upper_mac_live      = false;
    bool       eval_upper          = false;
    bool       eval_clip           = false;
    bool       writes_status       = true;
    uint8_t    eff_op              = 0u;
};

struct CompiledBlock {
    uint16_t start_pc          = 0u;
    uint16_t fallthrough_pc    = 0u;
    uint16_t end_next_pc       = 0u;
    int32_t  fallthrough_block = -1;
    bool     has_fallthrough   = false;
    bool     ends_with_e_bit   = false;
    uint32_t insn_offset       = 0u;
    uint32_t insn_count        = 0u;
};

struct CompiledProgram {
    uint64_t                   hash            = 0u;
    uint16_t                   entry_pc        = 0u;
    bool                       track_flags     = false;
    bool                       has_fdiv        = false;
    int32_t                    entry_block_idx = -1;
    std::vector<CompiledBlock> blocks{};
    std::vector<CompiledInsn>  insns{};
    std::array<int32_t, 2048>  pc_to_block{};
};

[[gnu::always_inline]] inline __m128 vu_blend_dyn(__m128 dst, __m128 src, uint8_t mask) noexcept {
    switch (mask & 0xFu) {
        case 0x0u: return dst;
        case 0x1u: return _mm_blend_ps(dst, src, 0x1);
        case 0x2u: return _mm_blend_ps(dst, src, 0x2);
        case 0x3u: return _mm_blend_ps(dst, src, 0x3);
        case 0x4u: return _mm_blend_ps(dst, src, 0x4);
        case 0x5u: return _mm_blend_ps(dst, src, 0x5);
        case 0x6u: return _mm_blend_ps(dst, src, 0x6);
        case 0x7u: return _mm_blend_ps(dst, src, 0x7);
        case 0x8u: return _mm_blend_ps(dst, src, 0x8);
        case 0x9u: return _mm_blend_ps(dst, src, 0x9);
        case 0xAu: return _mm_blend_ps(dst, src, 0xA);
        case 0xBu: return _mm_blend_ps(dst, src, 0xB);
        case 0xCu: return _mm_blend_ps(dst, src, 0xC);
        case 0xDu: return _mm_blend_ps(dst, src, 0xD);
        case 0xEu: return _mm_blend_ps(dst, src, 0xE);
        default:   return src;
    }
}

[[gnu::always_inline]] inline __m128 vu_bcast_dyn(__m128 v, uint8_t bc) noexcept {
    switch (bc & 3u) {
        case 0u: return _mm_shuffle_ps(v, v, _MM_SHUFFLE(0, 0, 0, 0));
        case 1u: return _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 1, 1, 1));
        case 2u: return _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 2, 2, 2));
        default: return _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 3, 3, 3));
    }
}

[[gnu::always_inline]] inline void store_plain_masked_dyn(VU1Context& ctx, uint16_t addr, __m128 val, uint8_t mask) noexcept {
    switch (mask & 0xFu) {
        case 0x0u: break;
        case 0x1u: vu_store_plain_masked<0x1u>(ctx, addr, val); break;
        case 0x2u: vu_store_plain_masked<0x2u>(ctx, addr, val); break;
        case 0x3u: vu_store_plain_masked<0x3u>(ctx, addr, val); break;
        case 0x4u: vu_store_plain_masked<0x4u>(ctx, addr, val); break;
        case 0x5u: vu_store_plain_masked<0x5u>(ctx, addr, val); break;
        case 0x6u: vu_store_plain_masked<0x6u>(ctx, addr, val); break;
        case 0x7u: vu_store_plain_masked<0x7u>(ctx, addr, val); break;
        case 0x8u: vu_store_plain_masked<0x8u>(ctx, addr, val); break;
        case 0x9u: vu_store_plain_masked<0x9u>(ctx, addr, val); break;
        case 0xAu: vu_store_plain_masked<0xAu>(ctx, addr, val); break;
        case 0xBu: vu_store_plain_masked<0xBu>(ctx, addr, val); break;
        case 0xCu: vu_store_plain_masked<0xCu>(ctx, addr, val); break;
        case 0xDu: vu_store_plain_masked<0xDu>(ctx, addr, val); break;
        case 0xEu: vu_store_plain_masked<0xEu>(ctx, addr, val); break;
        default:   vu_store_plain_masked<0xFu>(ctx, addr, val); break;
    }
}

[[gnu::always_inline]] inline void store_shadow_masked_dyn(
    VU1Context& ctx, uint16_t addr, __m128 raw_int_qword, __m128 pre_ftoi4_xyz, uint8_t mask) noexcept
{
    switch (mask & 0xFu) {
        case 0x0u: break;
        case 0x1u: vu_store_shadow_ftoi4_masked<0x1u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x2u: vu_store_shadow_ftoi4_masked<0x2u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x3u: vu_store_shadow_ftoi4_masked<0x3u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x4u: vu_store_shadow_ftoi4_masked<0x4u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x5u: vu_store_shadow_ftoi4_masked<0x5u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x6u: vu_store_shadow_ftoi4_masked<0x6u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x7u: vu_store_shadow_ftoi4_masked<0x7u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x8u: vu_store_shadow_ftoi4_masked<0x8u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0x9u: vu_store_shadow_ftoi4_masked<0x9u>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0xAu: vu_store_shadow_ftoi4_masked<0xAu>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0xBu: vu_store_shadow_ftoi4_masked<0xBu>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0xCu: vu_store_shadow_ftoi4_masked<0xCu>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0xDu: vu_store_shadow_ftoi4_masked<0xDu>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        case 0xEu: vu_store_shadow_ftoi4_masked<0xEu>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
        default:   vu_store_shadow_ftoi4_masked<0xFu>(ctx, addr, raw_int_qword, pre_ftoi4_xyz); break;
    }
}

[[gnu::always_inline]] inline void store_isw_dyn(VU1Context& ctx, uint16_t addr, uint16_t val16, uint8_t mask) noexcept {
    switch (mask & 0xFu) {
        case 0x0u: break;
        case 0x1u: vu_store_isw<0x1u>(ctx, addr, val16); break;
        case 0x2u: vu_store_isw<0x2u>(ctx, addr, val16); break;
        case 0x3u: vu_store_isw<0x3u>(ctx, addr, val16); break;
        case 0x4u: vu_store_isw<0x4u>(ctx, addr, val16); break;
        case 0x5u: vu_store_isw<0x5u>(ctx, addr, val16); break;
        case 0x6u: vu_store_isw<0x6u>(ctx, addr, val16); break;
        case 0x7u: vu_store_isw<0x7u>(ctx, addr, val16); break;
        case 0x8u: vu_store_isw<0x8u>(ctx, addr, val16); break;
        case 0x9u: vu_store_isw<0x9u>(ctx, addr, val16); break;
        case 0xAu: vu_store_isw<0xAu>(ctx, addr, val16); break;
        case 0xBu: vu_store_isw<0xBu>(ctx, addr, val16); break;
        case 0xCu: vu_store_isw<0xCu>(ctx, addr, val16); break;
        case 0xDu: vu_store_isw<0xDu>(ctx, addr, val16); break;
        case 0xEu: vu_store_isw<0xEu>(ctx, addr, val16); break;
        default:   vu_store_isw<0xFu>(ctx, addr, val16); break;
    }
}

[[gnu::always_inline]] inline __m128 eval_upper_op(
    const CompiledInsn& ci,
    const __m128 (&vf)[32],
    __m128 acc,
    float reg_q,
    float reg_i) noexcept
{
    const IrVliwPair& ir = ci.ir;
    const __m128 fs      = vf[ir.u_src0];
    const __m128 ft      = vf[ir.u_src1];
    const uint8_t eff_op = ci.eff_op;

    switch (ir.upper_op) {
        case UpperOp::Nop:
        case UpperOp::Clip:
            return _mm_setzero_ps();
        case UpperOp::Ftoi4:  return vu_aot_ftoi4(fs);
        case UpperOp::Ftoi0:  return vu_aot_ftoi0(fs);
        case UpperOp::Ftoi12: return vu_aot_ftoi12(fs);
        case UpperOp::Ftoi15: return vu_aot_ftoi15(fs);
        case UpperOp::Itof0:  return vu_itof0(fs);
        case UpperOp::Itof4:  return vu_itof4(fs);
        case UpperOp::Itof12: return vu_itof12(fs);
        case UpperOp::Itof15: return vu_itof15(fs);
        case UpperOp::Abs:    return vu_aot_abs(fs);
        case UpperOp::Opmula: return vu_aot_opmula(fs, ft);
        case UpperOp::Opmsub: return vu_aot_opmsub(acc, fs, ft);
        case UpperOp::MaxMin:
            if (eff_op == 0x1Du) return vu_aot_max(fs, _mm_set1_ps(reg_i));
            if (eff_op == 0x1Fu) return vu_aot_min(fs, _mm_set1_ps(reg_i));
            if (eff_op >= 0x10u && eff_op <= 0x13u) return vu_aot_max(fs, vu_bcast_dyn(ft, ir.u_bc));
            if (eff_op >= 0x14u && eff_op <= 0x17u) return vu_aot_min(fs, vu_bcast_dyn(ft, ir.u_bc));
            if (eff_op == 0x2Bu) return vu_aot_max(fs, ft);
            return vu_aot_min(fs, ft);
        default: {
            if (eff_op <= 0x03u) return vu_aot_add(fs, vu_bcast_dyn(ft, ir.u_bc));
            if (eff_op <= 0x07u) return vu_aot_sub(fs, vu_bcast_dyn(ft, ir.u_bc));
            if (eff_op <= 0x0Bu) return vu_aot_madd(acc, fs, vu_bcast_dyn(ft, ir.u_bc));
            if (eff_op <= 0x0Fu) return vu_aot_msub(acc, fs, vu_bcast_dyn(ft, ir.u_bc));
            if (eff_op >= 0x18u && eff_op <= 0x1Bu) return vu_aot_mul(fs, vu_bcast_dyn(ft, ir.u_bc));
            if (eff_op == 0x1Cu) return vu_aot_mul(fs, _mm_set1_ps(reg_q));
            if (eff_op == 0x1Eu) return vu_aot_mul(fs, _mm_set1_ps(reg_i));
            if (eff_op == 0x20u) return vu_aot_add(fs, _mm_set1_ps(reg_q));
            if (eff_op == 0x21u) return vu_aot_madd(acc, fs, _mm_set1_ps(reg_q));
            if (eff_op == 0x22u) return vu_aot_add(fs, _mm_set1_ps(reg_i));
            if (eff_op == 0x23u) return vu_aot_madd(acc, fs, _mm_set1_ps(reg_i));
            if (eff_op == 0x24u) return vu_aot_sub(fs, _mm_set1_ps(reg_q));
            if (eff_op == 0x25u) return vu_aot_msub(acc, fs, _mm_set1_ps(reg_q));
            if (eff_op == 0x26u) return vu_aot_sub(fs, _mm_set1_ps(reg_i));
            if (eff_op == 0x27u) return vu_aot_msub(acc, fs, _mm_set1_ps(reg_i));
            if (eff_op == 0x28u) return vu_aot_add(fs, ft);
            if (eff_op == 0x29u) return vu_aot_madd(acc, fs, ft);
            if (eff_op == 0x2Au) return vu_aot_mul(fs, ft);
            if (eff_op == 0x2Cu) return vu_aot_sub(fs, ft);
            if (eff_op == 0x2Du) return vu_aot_msub(acc, fs, ft);
            return vu_aot_add(fs, ft);
        }
    }
}

CompiledProgram compile_vu1_program(const uint64_t* micro_mem, uint16_t entry_pc, uint64_t hash) {
    Vu1ProgramCfg cfg = build_vu1_cfg(micro_mem, entry_pc);

    CompiledProgram prog{};
    prog.hash        = hash;
    prog.entry_pc    = cfg.entry_pc;
    prog.track_flags = cfg.reads_mac_any || cfg.reads_status_any || cfg.reads_clip_any;
    prog.pc_to_block.fill(-1);

    std::size_t total_insns = 0u;
    for (const auto& [pc, bb] : cfg.blocks) {
        (void)pc;
        total_insns += bb.instructions.size();
        for (const auto& inst : bb.instructions) {
            if (!inst.i_bit && (inst.lower_op == LowerOp::Div || inst.lower_op == LowerOp::Sqrt ||
                                inst.lower_op == LowerOp::Rsqrt || inst.lower_op == LowerOp::WaitQ))
            {
                prog.has_fdiv = true;
            }
        }
    }

    prog.blocks.reserve(cfg.blocks.size());
    prog.insns.reserve(total_insns);

    // Pass 1: assign block indices
    for (const auto& [bb_pc, bb] : cfg.blocks) {
        const int32_t blk_idx = static_cast<int32_t>(prog.blocks.size());
        prog.pc_to_block[bb_pc & 0x7FFu] = blk_idx;

        CompiledBlock cb{};
        cb.start_pc        = bb.start_pc;
        cb.fallthrough_pc  = bb.fallthrough_pc;
        cb.has_fallthrough = bb.has_fallthrough;
        cb.ends_with_e_bit = bb.ends_with_e_bit;
        cb.end_next_pc     = bb.instructions.empty()
                                 ? static_cast<uint16_t>((bb.start_pc + 1u) & 0x7FFu)
                                 : static_cast<uint16_t>((bb.instructions.back().pc + 1u) & 0x7FFu);
        cb.insn_offset     = static_cast<uint32_t>(prog.insns.size());
        cb.insn_count      = static_cast<uint32_t>(bb.instructions.size());

        for (std::size_t idx = 0u; idx < bb.instructions.size(); ++idx) {
            const IrVliwPair& ir = bb.instructions[idx];
            CompiledInsn ci{};
            ci.ir = ir;

            const uint32_t upper = static_cast<uint32_t>(ir.raw64 >> 32u);
            ci.eff_op = ir.u_writes_acc ? static_cast<uint8_t>(ir.u_sp2) : static_cast<uint8_t>(upper & 0x3Fu);

            ci.next_has_vi_hazard = (idx + 1u < bb.instructions.size()) && bb.instructions[idx + 1u].branch_reads_old_vi;
            if (ci.next_has_vi_hazard) {
                ci.hazard_vi_reg = (ir.lower_op == LowerOp::Lqi || ir.lower_op == LowerOp::Lqd ||
                                    ir.lower_op == LowerOp::Sqi || ir.lower_op == LowerOp::Sqd)
                    ? ir.l_vi_src0
                    : ir.l_vi_dst;
            }

            ci.upper_writes_vf  = !ir.u_writes_acc && is_fmac_writing_op(ir.upper_op) &&
                                  ir.u_dst != 0u && ir.u_write_mask != 0u;
            ci.upper_writes_acc = ir.u_writes_acc && ir.u_write_mask != 0u;
            ci.upper_mac_live   = is_fmac_writing_op(ir.upper_op) &&
                                  (ir.needs_mac_flag || cfg.reads_mac_any || cfg.reads_status_any) &&
                                  ir.u_write_mask != 0u &&
                                  (ir.upper_op == UpperOp::Fmac || ir.upper_op == UpperOp::Opmula ||
                                   ir.upper_op == UpperOp::Opmsub);
            ci.eval_upper       = ci.upper_writes_vf || ci.upper_writes_acc || ci.upper_mac_live;
            ci.eval_clip        = !ci.eval_upper &&
                                  ir.upper_op == UpperOp::Clip &&
                                  (ir.needs_clip_flag || cfg.reads_clip_any) &&
                                  !(!ir.i_bit && ir.lower_op == LowerOp::Fcset);
            ci.writes_status    = !(!ir.i_bit && ir.lower_op == LowerOp::Fsset);

            prog.insns.push_back(ci);
        }

        prog.blocks.push_back(cb);
    }

    // Pass 2: pre-resolve direct block indices
    prog.entry_block_idx = prog.pc_to_block[cfg.entry_pc & 0x7FFu];
    for (CompiledBlock& cb : prog.blocks) {
        if (cb.has_fallthrough) {
            cb.fallthrough_block = prog.pc_to_block[cb.fallthrough_pc & 0x7FFu];
        }
        for (uint32_t i = 0u; i < cb.insn_count; ++i) {
            CompiledInsn& ci = prog.insns[cb.insn_offset + i];
            if (!ci.ir.i_bit &&
                (ci.ir.lower_op == LowerOp::BranchCond || ci.ir.lower_op == LowerOp::BranchUncond))
            {
                ci.branch_target_block = prog.pc_to_block[ci.ir.branch_target & 0x7FFu];
            }
        }
    }

    return prog;
}

bool execute_compiled_program(const CompiledProgram& prog, VU1Context& ctx, uint32_t max_steps) noexcept {
    if (prog.entry_block_idx < 0) {
        ctx.abnormal_exit = true;
        ctx.exit_pc       = prog.entry_pc;
        return false;
    }

    const ScopedPs2Mxcsr mxcsr_guard{};

    auto& vf        = ctx.vf;
    auto& vf_shadow = ctx.vf_shadow;
    auto& vi        = ctx.vi;
    __m128 acc      = ctx.acc;
    float reg_q     = ctx.reg_q;
    float reg_p     = ctx.reg_p;
    float reg_i     = ctx.reg_i;
    uint32_t vf_sh_mask    = ctx.vf_has_shadow_mask;
    uint16_t vi_pre_hazard = 0u;
    uint16_t jr_target     = 0u;
    bool branch_taken      = false;

    const bool track_flags  = prog.track_flags;
    const bool has_fdiv     = prog.has_fdiv;
    const bool track_cycles = track_flags || has_fdiv;

    uint32_t vu_cyc      = 0u;
    uint32_t q_ready_cyc = 0u;
    float    q_pending   = reg_q;
    bool     q_busy      = false;

    if (track_flags) {
        ctx.flag_pipe.reset(ctx.clip_flags);
    }

    ctx.abnormal_exit = false;
    vf[0] = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    vi[0] = 0u;

    enum class PendingBranchKind : uint8_t { None = 0, Uncond, Cond, Indirect };

    int32_t  cur_blk = prog.entry_block_idx;
    uint32_t steps   = 0u;

    while (cur_blk >= 0) {
        const CompiledBlock& bb = prog.blocks[static_cast<std::size_t>(cur_blk)];
        PendingBranchKind pending_kind       = PendingBranchKind::None;
        int32_t           pending_tgt_block  = -1;
        uint16_t          pending_tgt_pc     = 0u;

        for (uint32_t idx = 0u; idx < bb.insn_count; ++idx) {
            if (steps >= max_steps) [[unlikely]] {
                ctx.exit_pc       = prog.insns[bb.insn_offset + idx].ir.pc;
                ctx.abnormal_exit = true;
                cur_blk           = -1;
                goto vu1_exit;
            }
            ++steps;

            const CompiledInsn& ci = prog.insns[bb.insn_offset + idx];
            const IrVliwPair&   ir = ci.ir;

            if (track_cycles) {
                vu_cyc += ir.cycle_delta;
            }

            // 1) Save VI prior to IALU/LQI/SQI when next cycle has IALU -> BranchCond hazard
            if (ci.next_has_vi_hazard && ci.hazard_vi_reg != 0u) {
                vi_pre_hazard = vi[ci.hazard_vi_reg];
            }

            // 2) FDIV stall BEFORE evaluating Upper
            if (has_fdiv && !ir.i_bit &&
                (ir.lower_op == LowerOp::WaitQ || ir.lower_op == LowerOp::Div ||
                 ir.lower_op == LowerOp::Sqrt || ir.lower_op == LowerOp::Rsqrt))
            {
                if (q_busy) {
                    if (vu_cyc < q_ready_cyc) vu_cyc = q_ready_cyc;
                    reg_q  = q_pending;
                    q_busy = false;
                }
            }
            if (has_fdiv && ir.u_reads_q) {
                if (q_busy && vu_cyc >= q_ready_cyc) {
                    reg_q  = q_pending;
                    q_busy = false;
                }
            }

            // 3) Evaluate Upper with start-of-cycle inputs (reg_i BEFORE LOI!)
            __m128   u_res       = _mm_setzero_ps();
            __m128   u_pre_ftoi4 = _mm_setzero_ps();
            uint32_t u_clip6     = 0u;

            if (ci.eval_upper) {
                u_res = eval_upper_op(ci, vf, acc, reg_q, reg_i);
                if (ci.upper_writes_vf && ir.upper_op == UpperOp::Ftoi4 && ((ir.u_write_mask & 0x7u) == 0x7u)) {
                    u_pre_ftoi4 = vf[ir.u_src0];
                }
            } else if (ci.eval_clip) {
                u_clip6 = vu_aot_clip_xyz_w(vf[ir.u_src0], vf[ir.u_src1]);
            }

            // 4) Evaluate and apply Lower (before Upper writeback so Upper wins WAW!)
            PendingBranchKind this_branch = PendingBranchKind::None;
            if (ir.i_bit) {
                reg_i = ir.lower_imm_f32;
            } else {
                switch (ir.lower_op) {
                    case LowerOp::Div: {
                        alignas(16) float s[4], t[4];
                        _mm_store_ps(s, vf[ir.l_vf_src]);
                        _mm_store_ps(t, vf[ir.l_vf_dst]);
                        q_pending   = vu_aot_div(s[ir.l_fsf], t[ir.l_ftf]);
                        q_ready_cyc = vu_cyc + 7u;
                        q_busy      = true;
                        break;
                    }
                    case LowerOp::Sqrt: {
                        alignas(16) float t[4];
                        _mm_store_ps(t, vf[ir.l_vf_dst]);
                        q_pending   = vu_aot_sqrt(t[ir.l_ftf]);
                        q_ready_cyc = vu_cyc + 7u;
                        q_busy      = true;
                        break;
                    }
                    case LowerOp::Rsqrt: {
                        alignas(16) float s[4], t[4];
                        _mm_store_ps(s, vf[ir.l_vf_src]);
                        _mm_store_ps(t, vf[ir.l_vf_dst]);
                        q_pending   = vu_aot_rsqrt(s[ir.l_fsf], t[ir.l_ftf]);
                        q_ready_cyc = vu_cyc + 13u;
                        q_busy      = true;
                        break;
                    }
                    case LowerOp::Move:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            vf[ir.l_vf_dst] = vu_blend_dyn(vf[ir.l_vf_dst], vf[ir.l_vf_src], ir.l_vf_write_msk);
                            if ((ir.l_vf_write_msk & 0x7u) == 0x7u) {
                                if ((vf_sh_mask & (1u << ir.l_vf_src)) != 0u) {
                                    vf_shadow[ir.l_vf_dst] = vf_shadow[ir.l_vf_src];
                                    vf_sh_mask |= (1u << ir.l_vf_dst);
                                } else {
                                    vf_sh_mask &= ~(1u << ir.l_vf_dst);
                                }
                            } else if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                vf_sh_mask &= ~(1u << ir.l_vf_dst);
                            }
                        }
                        break;
                    case LowerOp::Mr32:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            vf[ir.l_vf_dst] = vu_blend_dyn(vf[ir.l_vf_dst], vu_mr32(vf[ir.l_vf_src]), ir.l_vf_write_msk);
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                vf_sh_mask &= ~(1u << ir.l_vf_dst);
                            }
                        }
                        break;
                    case LowerOp::Lq:
                    case LowerOp::Lqi:
                    case LowerOp::Lqd: {
                        if (ir.lower_op == LowerOp::Lqd && ir.l_vi_src0 != 0u) {
                            vi[ir.l_vi_src0] = static_cast<uint16_t>(vi[ir.l_vi_src0] - 1u);
                        }
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            const int32_t ofs = (ir.lower_op == LowerOp::Lq) ? static_cast<int32_t>(ir.l_imm11) : 0;
                            const uint16_t addr = static_cast<uint16_t>((static_cast<int32_t>(vi[ir.l_vi_src0]) + ofs) & 0x3FF);
                            const __m128 l_val = ctx.load_qword(addr);
                            vf[ir.l_vf_dst] = vu_blend_dyn(vf[ir.l_vf_dst], l_val, ir.l_vf_write_msk);
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                vf_sh_mask &= ~(1u << ir.l_vf_dst);
                            }
                        }
                        if (ir.lower_op == LowerOp::Lqi && ir.l_vi_src0 != 0u) {
                            vi[ir.l_vi_src0] = static_cast<uint16_t>(vi[ir.l_vi_src0] + 1u);
                        }
                        break;
                    }
                    case LowerOp::Sq:
                    case LowerOp::Sqi:
                    case LowerOp::Sqd: {
                        if (ir.lower_op == LowerOp::Sqd && ir.l_vi_src0 != 0u) {
                            vi[ir.l_vi_src0] = static_cast<uint16_t>(vi[ir.l_vi_src0] - 1u);
                        }
                        {
                            const int32_t ofs = (ir.lower_op == LowerOp::Sq) ? static_cast<int32_t>(ir.l_imm11) : 0;
                            const uint16_t addr = static_cast<uint16_t>((static_cast<int32_t>(vi[ir.l_vi_src0]) + ofs) & 0x3FF);
                            const uint8_t msk = static_cast<uint8_t>(ir.l_vf_read_msk & 0xFu);
                            if ((vf_sh_mask & (1u << ir.l_vf_src)) != 0u) {
                                store_shadow_masked_dyn(ctx, addr, vf[ir.l_vf_src], vf_shadow[ir.l_vf_src], msk);
                            } else {
                                store_plain_masked_dyn(ctx, addr, vf[ir.l_vf_src], msk);
                            }
                        }
                        if (ir.lower_op == LowerOp::Sqi && ir.l_vi_src0 != 0u) {
                            vi[ir.l_vi_src0] = static_cast<uint16_t>(vi[ir.l_vi_src0] + 1u);
                        }
                        break;
                    }
                    case LowerOp::Ilw:
                        if (ir.l_vi_dst != 0u) {
                            const uint16_t addr = static_cast<uint16_t>(static_cast<int32_t>(vi[ir.l_vi_src0]) + static_cast<int32_t>(ir.l_imm11));
                            vi[ir.l_vi_dst] = vu_load_ilw(ctx, addr, static_cast<uint8_t>(ir.l_vf_read_msk & 0xFu));
                        }
                        break;
                    case LowerOp::Isw: {
                        const uint16_t addr = static_cast<uint16_t>(static_cast<int32_t>(vi[ir.l_vi_src0]) + static_cast<int32_t>(ir.l_imm11));
                        store_isw_dyn(ctx, addr, vi[ir.l_vi_src1], static_cast<uint8_t>(ir.l_vf_read_msk & 0xFu));
                        break;
                    }
                    case LowerOp::Mtir:
                        if (ir.l_vi_dst != 0u) {
                            alignas(16) uint32_t w[4];
                            _mm_store_ps(reinterpret_cast<float*>(w), vf[ir.l_vf_src]);
                            vi[ir.l_vi_dst] = static_cast<uint16_t>(w[ir.l_fsf] & 0xFFFFu);
                        }
                        break;
                    case LowerOp::Mfir:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            const int32_t sext = static_cast<int32_t>(static_cast<int16_t>(vi[ir.l_vi_src0]));
                            const __m128 mfir_v = _mm_castsi128_ps(_mm_set1_epi32(sext));
                            vf[ir.l_vf_dst] = vu_blend_dyn(vf[ir.l_vf_dst], mfir_v, ir.l_vf_write_msk);
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                vf_sh_mask &= ~(1u << ir.l_vf_dst);
                            }
                        }
                        break;
                    case LowerOp::Mfp:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            vf[ir.l_vf_dst] = vu_blend_dyn(vf[ir.l_vf_dst], _mm_set1_ps(reg_p), ir.l_vf_write_msk);
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                vf_sh_mask &= ~(1u << ir.l_vf_dst);
                            }
                        }
                        break;
                    case LowerOp::EfuOp: {
                        alignas(16) float s[4];
                        _mm_store_ps(s, vu_aot_normalize(vf[ir.l_vf_src]));
                        switch (ir.l_subop) {
                            case 0x70u: reg_p = vu_aot_normalize_scalar(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]); break;
                            case 0x71u: {
                                const float sm = vu_aot_normalize_scalar(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
                                reg_p = vu_aot_div(1.0f, sm);
                                break;
                            }
                            case 0x72u: reg_p = vu_aot_sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]); break;
                            case 0x73u: {
                                const float sm = vu_aot_normalize_scalar(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
                                reg_p = vu_aot_rsqrt(1.0f, sm);
                                break;
                            }
                            case 0x74u: reg_p = vu_aot_normalize_scalar(std::atan2(s[1], s[0])); break;
                            case 0x75u: reg_p = vu_aot_normalize_scalar(std::atan2(s[2], s[0])); break;
                            case 0x76u: reg_p = vu_aot_normalize_scalar(s[0] + s[1] + s[2] + s[3]); break;
                            case 0x77u: reg_p = vu_aot_rsqrt(1.0f, s[ir.l_fsf]); break;
                            case 0x78u: reg_p = vu_aot_sqrt(s[ir.l_fsf]); break;
                            case 0x79u: reg_p = vu_aot_normalize_scalar(std::sin(s[ir.l_fsf])); break;
                            case 0x7Au: reg_p = vu_aot_div(1.0f, s[ir.l_fsf]); break;
                            case 0x7Cu: reg_p = vu_aot_normalize_scalar(std::atan(s[ir.l_fsf])); break;
                            case 0x7Du: reg_p = vu_aot_normalize_scalar(std::exp(-s[ir.l_fsf])); break;
                            default: break;
                        }
                        break;
                    }
                    case LowerOp::Xtop:
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = ctx.top;
                        break;
                    case LowerOp::Xitop:
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = ctx.itop;
                        break;
                    case LowerOp::Xgkick:
                        mxcsr_guard.suspend_for_host();
                        ctx.trigger_xgkick(vi[ir.l_vi_src0]);
                        mxcsr_guard.resume_ps2();
                        break;
                    case LowerOp::Fcset:
                        if (track_flags) {
                            ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                            ctx.flag_pipe.push_fcset(vu_cyc, ir.l_imm24 & 0xFFFFFFu, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        } else {
                            ctx.clip_flags = ir.l_imm24 & 0xFFFFFFu;
                        }
                        break;
                    case LowerOp::Fcget:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = static_cast<uint16_t>(ctx.clip_flags & 0xFFFu);
                        break;
                    case LowerOp::Fceq:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        vi[1] = ((ctx.clip_flags & 0xFFFFFFu) == (ir.l_imm24 & 0xFFFFFFu)) ? 1u : 0u;
                        break;
                    case LowerOp::Fcand:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        vi[1] = ((ctx.clip_flags & (ir.l_imm24 & 0xFFFFFFu)) != 0u) ? 1u : 0u;
                        break;
                    case LowerOp::Fcor:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        vi[1] = ((ctx.clip_flags | (ir.l_imm24 & 0xFFFFFFu)) == 0xFFFFFFu) ? 1u : 0u;
                        break;
                    case LowerOp::Fmand:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = static_cast<uint16_t>(ctx.mac_flags & vi[ir.l_vi_src0]);
                        break;
                    case LowerOp::Fmeq:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = (ctx.mac_flags == vi[ir.l_vi_src0]) ? 1u : 0u;
                        break;
                    case LowerOp::Fmor:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = static_cast<uint16_t>(ctx.mac_flags | vi[ir.l_vi_src0]);
                        break;
                    case LowerOp::Fsset:
                        if (track_flags) {
                            ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                            ctx.flag_pipe.push_fsset(vu_cyc, static_cast<uint16_t>(ir.l_imm24 & 0xFC0u),
                                                     ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        } else {
                            ctx.status_flags = static_cast<uint16_t>((ctx.status_flags & 0x3Fu) | (ir.l_imm24 & 0xFC0u));
                        }
                        break;
                    case LowerOp::Fsand:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = static_cast<uint16_t>(ctx.status_flags & (ir.l_imm24 & 0xFFFu));
                        break;
                    case LowerOp::Fseq:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = ((ctx.status_flags & 0xFFFu) == (ir.l_imm24 & 0xFFFu)) ? 1u : 0u;
                        break;
                    case LowerOp::Fsor:
                        if (track_flags) ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                        if (ir.l_vi_dst != 0u) vi[ir.l_vi_dst] = static_cast<uint16_t>((ctx.status_flags | (ir.l_imm24 & 0xFFFu)) & 0xFFFu);
                        break;
                    case LowerOp::IAlu:
                        if (ir.l_vi_dst != 0u) {
                            if (ir.l_subop == 0x30u) {
                                vi[ir.l_vi_dst] = static_cast<uint16_t>(vi[ir.l_vi_src0] + vi[ir.l_vi_src1]);
                            } else if (ir.l_subop == 0x31u) {
                                vi[ir.l_vi_dst] = static_cast<uint16_t>(vi[ir.l_vi_src0] - vi[ir.l_vi_src1]);
                            } else if (ir.l_subop == 0x32u) {
                                vi[ir.l_vi_dst] = static_cast<uint16_t>(static_cast<int32_t>(vi[ir.l_vi_src0]) + static_cast<int32_t>(ir.l_imm11));
                            } else if (ir.l_subop == 0x34u) {
                                vi[ir.l_vi_dst] = static_cast<uint16_t>(vi[ir.l_vi_src0] & vi[ir.l_vi_src1]);
                            } else if (ir.l_subop == 0x35u) {
                                vi[ir.l_vi_dst] = static_cast<uint16_t>(vi[ir.l_vi_src0] | vi[ir.l_vi_src1]);
                            }
                        }
                        break;
                    case LowerOp::BranchCond:
                        this_branch = PendingBranchKind::Cond;
                        break;
                    case LowerOp::BranchUncond:
                        if (ir.l_vi_dst != 0u) {
                            vi[ir.l_vi_dst] = static_cast<uint16_t>((ir.pc + 2u) & 0x7FFu);
                        }
                        this_branch = PendingBranchKind::Uncond;
                        break;
                    case LowerOp::Jr:
                    case LowerOp::Jal:
                        jr_target = static_cast<uint16_t>(vi[ir.l_vi_src0] & 0x7FFu);
                        if (ir.lower_op == LowerOp::Jal && ir.l_vi_dst != 0u) {
                            vi[ir.l_vi_dst] = static_cast<uint16_t>((ir.pc + 2u) & 0x7FFu);
                        }
                        this_branch = PendingBranchKind::Indirect;
                        break;
                    default:
                        break;
                }
            }

            // 5) Upper writeback (wins WAW over Lower) + ACC + FTOI4 Shadow + MAC/CLIP flags
            if (ci.upper_writes_vf) {
                vf[ir.u_dst] = vu_blend_dyn(vf[ir.u_dst], u_res, ir.u_write_mask);
                if (ir.upper_op == UpperOp::Ftoi4 && ((ir.u_write_mask & 0x7u) == 0x7u)) {
                    vf_shadow[ir.u_dst] = vu_blend_dyn(vf_shadow[ir.u_dst], u_pre_ftoi4, ir.u_write_mask);
                    vf_sh_mask |= (1u << ir.u_dst);
                } else if ((ir.u_write_mask & 0x7u) != 0u) {
                    vf_sh_mask &= ~(1u << ir.u_dst);
                }
            } else if (ci.upper_writes_acc) {
                acc = vu_blend_dyn(acc, u_res, ir.u_write_mask);
            }

            if (ci.upper_mac_live) {
                if (track_flags) {
                    uint16_t st6 = 0u;
                    const uint16_t mv = vu_aot_compute_mac_flags(u_res, ir.u_write_mask, st6);
                    ctx.flag_pipe.push_mac(vu_cyc, mv, st6, ci.writes_status,
                                           ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                } else {
                    ctx.mac_flags = vu_compute_mac_flags(u_res, ir.u_write_mask);
                }
            } else if (ci.eval_clip) {
                if (track_flags) {
                    ctx.flag_pipe.push_clip(vu_cyc, u_clip6, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
                } else {
                    ctx.clip_flags = ((ctx.clip_flags << 6u) | u_clip6) & 0xFFFFFFu;
                }
            }

            // 6) Latch branch condition / target (jump occurs AFTER delay slot!)
            if (this_branch != PendingBranchKind::None) {
                pending_kind      = this_branch;
                pending_tgt_block = ci.branch_target_block;
                pending_tgt_pc    = ir.branch_target;
                if (this_branch == PendingBranchKind::Cond) {
                    const uint16_t lhs = (ir.branch_reads_old_vi && ir.branch_old_vi_reg == ir.l_vi_src0)
                                             ? vi_pre_hazard
                                             : vi[ir.l_vi_src0];
                    const uint16_t rhs = (ir.branch_reads_old_vi && ir.branch_old_vi_reg == ir.l_vi_src1)
                                             ? vi_pre_hazard
                                             : vi[ir.l_vi_src1];
                    switch (ir.l_subop) {
                        case 0x28u: branch_taken = (lhs == rhs); break;
                        case 0x29u: branch_taken = (lhs != rhs); break;
                        case 0x2Cu: branch_taken = (static_cast<int16_t>(lhs) < 0); break;
                        case 0x2Du: branch_taken = (static_cast<int16_t>(lhs) > 0); break;
                        case 0x2Eu: branch_taken = (static_cast<int16_t>(lhs) <= 0); break;
                        case 0x2Fu: branch_taken = (static_cast<int16_t>(lhs) >= 0); break;
                        default:    branch_taken = (lhs != rhs); break;
                    }
                }
            }

            // Enforce hardware constants VF00=(0,0,0,1), VI00=0
            vi[0] = 0u;
        }

        // Block terminator transition
        if (pending_kind == PendingBranchKind::Uncond) {
            if (pending_tgt_block >= 0) {
                cur_blk = pending_tgt_block;
            } else {
                ctx.exit_pc       = pending_tgt_pc;
                ctx.abnormal_exit = true;
                cur_blk           = -1;
            }
        } else if (pending_kind == PendingBranchKind::Indirect) {
            const int32_t tgt_blk = prog.pc_to_block[jr_target & 0x7FFu];
            if (tgt_blk >= 0) {
                cur_blk = tgt_blk;
            } else {
                ctx.exit_pc       = jr_target;
                ctx.abnormal_exit = true;
                cur_blk           = -1;
            }
        } else {
            if (pending_kind == PendingBranchKind::Cond && branch_taken) {
                if (pending_tgt_block >= 0) {
                    cur_blk = pending_tgt_block;
                } else {
                    ctx.exit_pc       = pending_tgt_pc;
                    ctx.abnormal_exit = true;
                    cur_blk           = -1;
                }
            } else if (bb.ends_with_e_bit) {
                ctx.exit_pc = bb.end_next_pc;
                cur_blk     = -1;
            } else if (bb.has_fallthrough && bb.fallthrough_block >= 0) {
                cur_blk = bb.fallthrough_block;
            } else {
                ctx.exit_pc       = bb.end_next_pc;
                ctx.abnormal_exit = true;
                cur_blk           = -1;
            }
        }
    }

vu1_exit:
    if (has_fdiv && q_busy) {
        reg_q  = q_pending;
        q_busy = false;
    }
    if (track_flags) {
        ctx.flag_pipe.flush_all(ctx.mac_flags, ctx.status_flags, ctx.clip_flags);
    }
    ctx.acc                = acc;
    ctx.reg_q              = reg_q;
    ctx.reg_p              = reg_p;
    ctx.reg_i              = reg_i;
    ctx.vf_has_shadow_mask = vf_sh_mask;
    return !ctx.abnormal_exit;
}

} // namespace

struct Vu1MicroJit::Impl {
    static constexpr std::size_t kMaxCachedPrograms = 256u;
    static constexpr std::size_t kGenSlotCount      = 32u;

    struct GenMemoSlot {
        uint64_t               gen         = 0u;
        uint16_t               entry       = 0u;
        std::size_t            window      = 0u;
        const Vu1KernelEntry*  aot         = nullptr;
        const CompiledProgram* jit_program = nullptr;
    };

    std::unordered_map<CacheKey, CompiledProgram, CacheKeyHash> cache{};
    std::array<GenMemoSlot, kGenSlotCount>                      gen_slots_{};
    std::unique_ptr<VU1Context>                                 vu0_scratch{};

    void clear_gen_slots() noexcept {
        gen_slots_.fill(GenMemoSlot{});
    }
};

Vu1MicroJit::Vu1MicroJit() : impl_(std::make_unique<Impl>()) {}
Vu1MicroJit::~Vu1MicroJit() noexcept = default;
Vu1MicroJit::Vu1MicroJit(Vu1MicroJit&&) noexcept = default;
Vu1MicroJit& Vu1MicroJit::operator=(Vu1MicroJit&&) noexcept = default;

void Vu1MicroJit::clear_cache() noexcept {
    if (impl_) {
        impl_->cache.clear();
        impl_->clear_gen_slots();
    }
}

std::size_t Vu1MicroJit::cached_programs() const noexcept {
    return impl_ ? impl_->cache.size() : 0u;
}

bool Vu1MicroJit::execute_or_compile(VU1Context& ctx,
                                     const uint64_t* micro_mem,
                                     uint16_t entry_pc_qword,
                                     std::size_t code_qwords,
                                     uint32_t max_steps) noexcept
{
    if (micro_mem == nullptr || !impl_) {
        ctx.abnormal_exit = true;
        return false;
    }

    const uint16_t entry = static_cast<uint16_t>(entry_pc_qword & 0x7FFu);
    const std::size_t window = (code_qwords == 0u || code_qwords > 2048u) ? 2048u : code_qwords;

    // Hash full code window so any in-place self-modifying write immediately changes the hash
    const uint64_t hash = Vu1AotRegistry::hash_micro_program(micro_mem, entry, window);

    // 1. Check static AOT registry first (zero overhead if precompiled!)
    if (const Vu1KernelEntry* aot = Vu1AotRegistry::instance().find(hash, entry);
        aot != nullptr && aot->fn != nullptr)
    {
        ++aot_hits_;
        aot->fn(ctx);
        return !ctx.abnormal_exit;
    }

    // 2. Check dynamic JIT lifted-CFG cache
    const CacheKey key{hash, entry};
    auto it = impl_->cache.find(key);
    if (it != impl_->cache.end()) {
        ++jit_cache_hits_;
        return execute_compiled_program(it->second, ctx, max_steps);
    }

    // 3. Cache miss: lift VLIW CFG via ps2::vu1_aot::build_vu1_cfg and cache flat blocks
    try {
        if (impl_->cache.size() >= Impl::kMaxCachedPrograms) {
            impl_->cache.clear();
            impl_->clear_gen_slots();
        }
        CompiledProgram compiled = compile_vu1_program(micro_mem, entry, hash);
        ++jit_compiles_;
        auto [inserted_it, ok] = impl_->cache.emplace(key, std::move(compiled));
        (void)ok;
        return execute_compiled_program(inserted_it->second, ctx, max_steps);
    } catch (...) {
        ctx.abnormal_exit = true;
        return false;
    }
}

bool Vu1MicroJit::execute_or_compile_with_generation(VU1Context& ctx,
                                                     const uint64_t* micro_mem,
                                                     uint16_t entry_pc_qword,
                                                     uint64_t micro_mem_gen,
                                                     std::size_t code_qwords,
                                                     uint32_t max_steps) noexcept
{
    if (micro_mem == nullptr || !impl_) {
        ctx.abnormal_exit = true;
        return false;
    }
    if (micro_mem_gen == 0u) {
        return execute_or_compile(ctx, micro_mem, entry_pc_qword, code_qwords, max_steps);
    }

    const uint16_t    entry  = static_cast<uint16_t>(entry_pc_qword & 0x7FFu);
    const std::size_t window = (code_qwords == 0u || code_qwords > 2048u) ? 2048u : code_qwords;
    Impl::GenMemoSlot& slot  = impl_->gen_slots_[entry & (Impl::kGenSlotCount - 1u)];

    // O(1) 1-cycle generation hit: skips 16 KiB micro_mem hashing completely!
    if (slot.gen == micro_mem_gen && slot.entry == entry && slot.window == window) {
        if (slot.aot != nullptr && slot.aot->fn != nullptr) {
            ++aot_hits_;
            slot.aot->fn(ctx);
            return !ctx.abnormal_exit;
        }
        if (slot.jit_program != nullptr) {
            ++jit_cache_hits_;
            return execute_compiled_program(*slot.jit_program, ctx, max_steps);
        }
    }

    const uint64_t hash = Vu1AotRegistry::hash_micro_program(micro_mem, entry, window);

    if (const Vu1KernelEntry* aot = Vu1AotRegistry::instance().find(hash, entry);
        aot != nullptr && aot->fn != nullptr)
    {
        slot = Impl::GenMemoSlot{micro_mem_gen, entry, window, aot, nullptr};
        ++aot_hits_;
        aot->fn(ctx);
        return !ctx.abnormal_exit;
    }

    const CacheKey key{hash, entry};
    if (auto it = impl_->cache.find(key); it != impl_->cache.end()) {
        slot = Impl::GenMemoSlot{micro_mem_gen, entry, window, nullptr, &it->second};
        ++jit_cache_hits_;
        return execute_compiled_program(it->second, ctx, max_steps);
    }

    try {
        if (impl_->cache.size() >= Impl::kMaxCachedPrograms) {
            impl_->cache.clear();
            impl_->clear_gen_slots();
        }
        CompiledProgram compiled = compile_vu1_program(micro_mem, entry, hash);
        ++jit_compiles_;
        auto [inserted_it, ok] = impl_->cache.emplace(key, std::move(compiled));
        (void)ok;
        slot = Impl::GenMemoSlot{micro_mem_gen, entry, window, nullptr, &inserted_it->second};
        return execute_compiled_program(inserted_it->second, ctx, max_steps);
    } catch (...) {
        ctx.abnormal_exit = true;
        return false;
    }
}

bool Vu1MicroJit::execute_dynamic(VU1Context& ctx,
                                  const uint8_t* vu_code_mem,
                                  uint32_t start_pc_bytes,
                                  uint32_t max_steps) noexcept
{
    if (vu_code_mem == nullptr) {
        ctx.abnormal_exit = true;
        return false;
    }

    const uint16_t entry_qword = static_cast<uint16_t>((start_pc_bytes >> 3u) & 0x7FFu);

    // Zero-copy fast path when caller passes ctx.micro_mem
    if (vu_code_mem == reinterpret_cast<const uint8_t*>(ctx.micro_mem.data())) {
        return execute_or_compile(ctx, ctx.micro_mem.data(), entry_qword, 2048u, max_steps);
    }

    // Safe aligned copy for arbitrary byte buffers (avoids strict-aliasing/alignment UB)
    alignas(64) std::array<uint64_t, 2048> aligned_code{};
    std::memcpy(aligned_code.data(), vu_code_mem, aligned_code.size() * sizeof(uint64_t));
    return execute_or_compile(ctx, aligned_code.data(), entry_qword, 2048u, max_steps);
}

bool Vu1MicroJit::execute_vu0_micro(ps2::ee::EEContext& ee_ctx,
                                    ps2::ee::FastMemArena& arena,
                                    uint32_t start_pc_bytes,
                                    uint32_t max_steps) noexcept
{
    if (!impl_ || !arena.is_initialized()) {
        return false;
    }
    const uint8_t* vu0_code_src = arena.vu0_code_ptr();
    uint8_t*       vu0_data_mem = arena.vu0_data_ptr();
    if (vu0_code_src == nullptr || vu0_data_mem == nullptr) {
        return false;
    }

    if (!impl_->vu0_scratch) {
        try {
            impl_->vu0_scratch = std::make_unique<VU1Context>();
        } catch (...) {
            return false;
        }
    }

    VU1Context& vctx = *impl_->vu0_scratch;
    vctx.reset();

    // Sync EEContext VU0 registers -> VU1Context
    for (std::size_t i = 0u; i < 32u; ++i) {
        vctx.vf[i] = ee_ctx.vu0_vf[i];
    }
    vctx.vf[0] = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    for (std::size_t i = 0u; i < 16u; ++i) {
        vctx.vi[i] = ee_ctx.vu0_vi[i];
    }
    vctx.vi[0]        = 0u;
    vctx.acc          = ee_ctx.vu0_acc;
    vctx.reg_q        = ee_ctx.vu0_q;
    vctx.reg_p        = ee_ctx.vu0_p;
    vctx.reg_i        = ee_ctx.vu0_i;
    vctx.clip_flags   = ee_ctx.vu0_clip;
    vctx.mac_flags    = static_cast<uint16_t>(ee_ctx.vu0_mac & 0xFFFFu);
    vctx.status_flags = static_cast<uint16_t>(ee_ctx.vu0_status & 0xFFFFu);

    // Copy 4 KiB VU0 data mem (256 qwords) and 4 KiB VU0 code mem (512 VLIW instructions)
    std::memcpy(vctx.vu_mem, vu0_data_mem, 256u * sizeof(__m128));
    std::array<uint64_t, 2048> vu0_code{};
    std::memcpy(vu0_code.data(), vu0_code_src, 512u * sizeof(uint64_t));

    const uint16_t entry_qword = static_cast<uint16_t>((start_pc_bytes >> 3u) & 0x1FFu);
    const bool ok = execute_or_compile(vctx, vu0_code.data(), entry_qword, 512u, max_steps);

    // Commit VU0 registers & 4 KiB data mem back to EEContext + FastMemArena
    for (std::size_t i = 1u; i < 32u; ++i) {
        ee_ctx.vu0_vf[i] = vctx.vf[i];
    }
    ee_ctx.vu0_vf[0] = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
    for (std::size_t i = 1u; i < 16u; ++i) {
        ee_ctx.vu0_vi[i] = vctx.vi[i];
    }
    ee_ctx.vu0_vi[0]  = 0u;
    ee_ctx.vu0_acc    = vctx.acc;
    ee_ctx.vu0_q      = vctx.reg_q;
    ee_ctx.vu0_p      = vctx.reg_p;
    ee_ctx.vu0_i      = vctx.reg_i;
    ee_ctx.vu0_clip   = vctx.clip_flags;
    ee_ctx.vu0_mac    = vctx.mac_flags;
    ee_ctx.vu0_status = vctx.status_flags;
    std::memcpy(vu0_data_mem, vctx.vu_mem, 256u * sizeof(__m128));

    return ok;
}

} // namespace ps2::vu1
