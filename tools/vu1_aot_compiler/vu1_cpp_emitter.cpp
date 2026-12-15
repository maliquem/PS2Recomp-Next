// tools/vu1_aot_compiler/vu1_cpp_emitter.cpp
// Recompilador Estático AOT da VU1: lê manifesto JSON (de mpg_extractor.py)
// e emite funções C++20/AVX2 completas com:
//   1. Resolução intra-ciclo Upper vs Lower (WAW Upper > Lower) e LOI (I-bit após Upper)
//   2. Detecção e compensação do hazard IALU -> BranchCond (lhs e rhs via vi_pre_hazard)
//   3. Suporte completo a ACC (MULAx/MADDA*/ADDA*/SUBA*/OPMULA), OPMSUB, flags (CLIP/MAC/STATUS),
//      ILW/ISW/MOVE/MR32/MTIR/MFIR, SQ/SQI/SQD mascarados, EFU (ERSQRT/ERCPR/etc.) e JR/JALR/BAL
//   4. Propagação de Shadow Float pré-FTOI4 (preservada após MFIR.w / ADC)
//   5. Detecção de kernels StatelessParallel para o Worker Pool multi-core

#include "vu1_cfg_lifter.hpp"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ps2::vu1_aot {

namespace {

struct ManifestProgram {
    std::string hash_hex;
    uint64_t    hash_u64 = 0;
    uint16_t    entry_pc = 0;
    std::vector<std::pair<uint16_t, uint64_t>> instructions;
};

// Parser leve de manifesto JSON gerado por mpg_extractor.py (zero dependências externas)
std::vector<ManifestProgram> parse_manifest_json(const std::string& text) {
    std::vector<ManifestProgram> progs;
    std::size_t pos = 0;

    auto find_after = [&](const std::string& key, std::size_t start) -> std::size_t {
        const std::size_t k = text.find(key, start);
        if (k == std::string::npos) return std::string::npos;
        return k + key.size();
    };

    while (true) {
        const std::size_t h_pos = find_after("\"hash\":", pos);
        if (h_pos == std::string::npos) break;

        const std::size_t q1 = text.find('"', h_pos);
        const std::size_t q2 = text.find('"', q1 + 1);
        if (q1 == std::string::npos || q2 == std::string::npos) break;

        ManifestProgram p{};
        p.hash_hex = text.substr(q1 + 1, q2 - q1 - 1);
        p.hash_u64 = std::strtoull(p.hash_hex.c_str(), nullptr, 16);

        const std::size_t e_pos = find_after("\"entry_pc\":", q2);
        if (e_pos == std::string::npos) break;
        p.entry_pc = static_cast<uint16_t>(std::strtoul(text.c_str() + e_pos, nullptr, 10));

        const std::size_t i_pos = find_after("\"instructions\":", e_pos);
        if (i_pos == std::string::npos) break;
        const std::size_t arr_start = text.find('[', i_pos);
        if (arr_start == std::string::npos) break;

        std::size_t cur = arr_start + 1;
        int depth = 1;
        while (cur < text.size() && depth > 0) {
            if (text[cur] == '[') {
                ++depth;
                if (depth == 2) {
                    const std::size_t comma = text.find(',', cur + 1);
                    const std::size_t sq1   = text.find('"', comma + 1);
                    const std::size_t sq2   = text.find('"', sq1 + 1);
                    if (comma != std::string::npos && sq1 != std::string::npos && sq2 != std::string::npos) {
                        const uint16_t pc   = static_cast<uint16_t>(std::strtoul(text.c_str() + cur + 1, nullptr, 10));
                        const uint64_t code = std::strtoull(text.substr(sq1 + 1, sq2 - sq1 - 1).c_str(), nullptr, 16);
                        p.instructions.emplace_back(pc, code);
                        cur = sq2;
                    }
                }
            } else if (text[cur] == ']') {
                --depth;
            }
            ++cur;
        }
        pos = cur;
        progs.push_back(std::move(p));
    }
    return progs;
}

std::string emit_upper_expr(const IrVliwPair& ir, const std::string& q_var, const std::string& i_var) {
    const uint32_t upper  = static_cast<uint32_t>(ir.raw64 >> 32);
    const uint8_t  eff_op = ir.u_writes_acc ? static_cast<uint8_t>(ir.u_sp2) : static_cast<uint8_t>(upper & 0x3Fu);
    const std::string fs  = "vf[" + std::to_string(ir.u_src0) + "]";
    const std::string ft  = "vf[" + std::to_string(ir.u_src1) + "]";

    auto bc_vec = [](const std::string& reg, uint8_t ch) {
        const int c = ch & 3;
        return "_mm_shuffle_ps(" + reg + ", " + reg + ", _MM_SHUFFLE(" +
               std::to_string(c) + "," + std::to_string(c) + "," +
               std::to_string(c) + "," + std::to_string(c) + "))";
    };

    switch (ir.upper_op) {
        case UpperOp::Nop:
        case UpperOp::Clip:
            return "_mm_setzero_ps()";
        case UpperOp::Ftoi4:  return "ps2::vu1::vu_aot_ftoi4(" + fs + ")";
        case UpperOp::Ftoi0:  return "ps2::vu1::vu_aot_ftoi0(" + fs + ")";
        case UpperOp::Ftoi12: return "ps2::vu1::vu_aot_ftoi12(" + fs + ")";
        case UpperOp::Ftoi15: return "ps2::vu1::vu_aot_ftoi15(" + fs + ")";
        case UpperOp::Itof0:  return "ps2::vu1::vu_itof0(" + fs + ")";
        case UpperOp::Itof4:  return "ps2::vu1::vu_itof4(" + fs + ")";
        case UpperOp::Itof12: return "ps2::vu1::vu_itof12(" + fs + ")";
        case UpperOp::Itof15: return "ps2::vu1::vu_itof15(" + fs + ")";
        case UpperOp::Abs:    return "ps2::vu1::vu_aot_abs(" + fs + ")";
        case UpperOp::Opmula: return "ps2::vu1::vu_aot_opmula(" + fs + ", " + ft + ")";
        case UpperOp::Opmsub: return "ps2::vu1::vu_aot_opmsub(acc, " + fs + ", " + ft + ")";
        case UpperOp::MaxMin:
            if (eff_op == 0x1Du) return "ps2::vu1::vu_aot_max(" + fs + ", _mm_set1_ps(" + i_var + "))";
            if (eff_op == 0x1Fu) return "ps2::vu1::vu_aot_min(" + fs + ", _mm_set1_ps(" + i_var + "))";
            if (eff_op >= 0x10u && eff_op <= 0x13u) return "ps2::vu1::vu_aot_max(" + fs + ", " + bc_vec(ft, ir.u_bc) + ")";
            if (eff_op >= 0x14u && eff_op <= 0x17u) return "ps2::vu1::vu_aot_min(" + fs + ", " + bc_vec(ft, ir.u_bc) + ")";
            if (eff_op == 0x2Bu) return "ps2::vu1::vu_aot_max(" + fs + ", " + ft + ")";
            return "ps2::vu1::vu_aot_min(" + fs + ", " + ft + ")";
        default: {
            if (eff_op <= 0x03u) return "ps2::vu1::vu_aot_add(" + fs + ", " + bc_vec(ft, ir.u_bc) + ")";
            if (eff_op <= 0x07u) return "ps2::vu1::vu_aot_sub(" + fs + ", " + bc_vec(ft, ir.u_bc) + ")";
            if (eff_op <= 0x0Bu) return "ps2::vu1::vu_aot_madd(acc, " + fs + ", " + bc_vec(ft, ir.u_bc) + ")";
            if (eff_op <= 0x0Fu) return "ps2::vu1::vu_aot_msub(acc, " + fs + ", " + bc_vec(ft, ir.u_bc) + ")";
            if (eff_op >= 0x18u && eff_op <= 0x1Bu) return "ps2::vu1::vu_aot_mul(" + fs + ", " + bc_vec(ft, ir.u_bc) + ")";
            if (eff_op == 0x1Cu) return "ps2::vu1::vu_aot_mul(" + fs + ", _mm_set1_ps(" + q_var + "))";
            if (eff_op == 0x1Eu) return "ps2::vu1::vu_aot_mul(" + fs + ", _mm_set1_ps(" + i_var + "))";
            if (eff_op == 0x20u) return "ps2::vu1::vu_aot_add(" + fs + ", _mm_set1_ps(" + q_var + "))";
            if (eff_op == 0x21u) return "ps2::vu1::vu_aot_madd(acc, " + fs + ", _mm_set1_ps(" + q_var + "))";
            if (eff_op == 0x22u) return "ps2::vu1::vu_aot_add(" + fs + ", _mm_set1_ps(" + i_var + "))";
            if (eff_op == 0x23u) return "ps2::vu1::vu_aot_madd(acc, " + fs + ", _mm_set1_ps(" + i_var + "))";
            if (eff_op == 0x24u) return "ps2::vu1::vu_aot_sub(" + fs + ", _mm_set1_ps(" + q_var + "))";
            if (eff_op == 0x25u) return "ps2::vu1::vu_aot_msub(acc, " + fs + ", _mm_set1_ps(" + q_var + "))";
            if (eff_op == 0x26u) return "ps2::vu1::vu_aot_sub(" + fs + ", _mm_set1_ps(" + i_var + "))";
            if (eff_op == 0x27u) return "ps2::vu1::vu_aot_msub(acc, " + fs + ", _mm_set1_ps(" + i_var + "))";
            if (eff_op == 0x28u) return "ps2::vu1::vu_aot_add(" + fs + ", " + ft + ")";
            if (eff_op == 0x29u) return "ps2::vu1::vu_aot_madd(acc, " + fs + ", " + ft + ")";
            if (eff_op == 0x2Au) return "ps2::vu1::vu_aot_mul(" + fs + ", " + ft + ")";
            if (eff_op == 0x2Cu) return "ps2::vu1::vu_aot_sub(" + fs + ", " + ft + ")";
            if (eff_op == 0x2Du) return "ps2::vu1::vu_aot_msub(acc, " + fs + ", " + ft + ")";
            return "ps2::vu1::vu_aot_add(" + fs + ", " + ft + ")";
        }
    }
}

std::string emit_kernel_cpp(const ManifestProgram& prog) {
    std::array<uint64_t, 2048> micro_mem{};
    for (const auto& [pc, code] : prog.instructions) {
        micro_mem[pc & 0x7FFu] = code;
    }

    Vu1ProgramCfg cfg = build_vu1_cfg(micro_mem.data(), prog.entry_pc);

    std::string clean_hash = prog.hash_hex;
    if (clean_hash.rfind("0x", 0) == 0 || clean_hash.rfind("0X", 0) == 0) {
        clean_hash = clean_hash.substr(2);
    }
    const std::string fn_name = "vu1_prog_" + clean_hash + "_pc" + std::to_string(prog.entry_pc);

    std::ostringstream os;
    os << "// Auto-generated by vu1_aot_compiler (C++20 / AVX2 + Shadow Float pre-FTOI4)\n";
    os << "#if defined(__clang__) || defined(__GNUC__)\n";
    os << "#pragma STDC FP_CONTRACT OFF\n";
    os << "#endif\n";
    os << "#include \"common/simd_ps2_math.hpp\"\n";
    os << "#include \"vif_vu1/vu1_context.hpp\"\n";
    os << "#include \"vif_vu1/vu1_aot_registry.hpp\"\n";
    os << "#include <bit>\n";
    os << "#include <cmath>\n\n";
    os << "namespace ps2::vu1::generated {\n\n";
    const bool track_flags = cfg.reads_mac_any || cfg.reads_status_any || cfg.reads_clip_any;
    bool has_fdiv = false;
    for (const auto& [bb_k, bb_v] : cfg.blocks) {
        (void)bb_k;
        for (const auto& inst : bb_v.instructions) {
            if (!inst.i_bit && (inst.lower_op == LowerOp::Div || inst.lower_op == LowerOp::Sqrt ||
                                inst.lower_op == LowerOp::Rsqrt || inst.lower_op == LowerOp::WaitQ)) {
                has_fdiv = true;
                break;
            }
        }
        if (has_fdiv) break;
    }
    const bool track_cycles = track_flags || has_fdiv;
    os << "void " << fn_name << "(ps2::vu1::VU1Context& ctx) noexcept {\n";
    os << "    const ps2::vu1::ScopedPs2Mxcsr _ps2_mxcsr_guard;\n";
    os << "    auto& vf        = ctx.vf;\n";
    os << "    auto& vf_shadow = ctx.vf_shadow;\n";
    os << "    auto& vi        = ctx.vi;\n";
    os << "    __m128 acc      = ctx.acc;\n";
    os << "    float reg_q     = ctx.reg_q;\n";
    os << "    float reg_p     = ctx.reg_p;\n";
    os << "    float reg_i     = ctx.reg_i;\n";
    os << "    uint32_t vf_sh_mask = ctx.vf_has_shadow_mask;\n";
    os << "    uint16_t vi_pre_hazard = 0;\n";
    os << "    uint16_t jr_target     = 0;\n";
    os << "    bool branch_taken      = false;\n";
    if (track_cycles) {
        os << "    uint32_t vu_cyc = 0;\n";
    }
    if (has_fdiv) {
        os << "    uint32_t q_ready_cyc = 0;\n";
        os << "    float q_pending = reg_q;\n";
        os << "    bool q_busy = false;\n";
        os << "    (void)q_ready_cyc; (void)q_pending; (void)q_busy;\n";
    }
    if (track_flags) {
        os << "    ctx.flag_pipe.reset(ctx.clip_flags);\n";
    }
    os << "    (void)vf; (void)vf_shadow; (void)vi; (void)acc; (void)reg_q; (void)reg_p; (void)reg_i;\n";
    os << "    (void)vf_sh_mask; (void)vi_pre_hazard; (void)jr_target; (void)branch_taken;\n";
    os << "    ctx.abnormal_exit = false;\n";
    os << "    vf[0] = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);\n";
    os << "    vi[0] = 0;\n";
    os << "    goto bb_" << cfg.entry_pc << ";\n\n";

    for (const auto& [bb_pc, bb] : cfg.blocks) {
        os << "bb_" << bb_pc << ":\n";
        enum class PendingBranchKind : uint8_t { None = 0, Uncond, Cond, Indirect };
        PendingBranchKind pending_kind   = PendingBranchKind::None;
        uint16_t          pending_target = 0;

        for (std::size_t idx = 0; idx < bb.instructions.size(); ++idx) {
            const auto& ir = bb.instructions[idx];
            const bool next_has_vi_hazard =
                (idx + 1 < bb.instructions.size()) && bb.instructions[idx + 1].branch_reads_old_vi;

            os << "    { // PC=0x" << std::hex << ir.pc << std::dec
               << " cyc=" << ir.resolved_cycle << "\n";
            if (track_cycles) {
                os << "        vu_cyc += " << ir.cycle_delta << "u;\n";
            }

            // 1) Se próximo ciclo tem hazard IALU -> BranchCond, salva VI antigo antes da IALU
            if (next_has_vi_hazard) {
                const uint8_t hreg = (ir.lower_op == LowerOp::Lqi || ir.lower_op == LowerOp::Lqd ||
                                      ir.lower_op == LowerOp::Sqi || ir.lower_op == LowerOp::Sqd)
                    ? ir.l_vi_src0
                    : ir.l_vi_dst;
                if (hreg != 0u) {
                    os << "        vi_pre_hazard = vi[" << int(hreg) << "];\n";
                }
            }

            // 2) Avalia Upper com entradas do início do ciclo (reg_i ANTES de LOI!)
            const bool upper_writes_vf  = !ir.u_writes_acc && is_fmac_writing_op(ir.upper_op) &&
                                          ir.u_dst != 0u && ir.u_write_mask != 0u;
            const bool upper_writes_acc = ir.u_writes_acc && ir.u_write_mask != 0u;
            const bool upper_mac_live   = is_fmac_writing_op(ir.upper_op) &&
                                          (ir.needs_mac_flag || cfg.reads_mac_any || cfg.reads_status_any) &&
                                          ir.u_write_mask != 0u &&
                                          (ir.upper_op == UpperOp::Fmac || ir.upper_op == UpperOp::Opmula || ir.upper_op == UpperOp::Opmsub);
            const bool eval_upper       = upper_writes_vf || upper_writes_acc || upper_mac_live;

            // Stall FDIV (WAITQ ou novo DIV/SQRT/RSQRT com Q ocupado) ANTES de avaliar Upper (ps2_vu1_core.cpp:984)
            if (has_fdiv && !ir.i_bit &&
                (ir.lower_op == LowerOp::WaitQ || ir.lower_op == LowerOp::Div ||
                 ir.lower_op == LowerOp::Sqrt || ir.lower_op == LowerOp::Rsqrt)) {
                os << "        if (q_busy) { if (vu_cyc < q_ready_cyc) vu_cyc = q_ready_cyc; reg_q = q_pending; q_busy = false; }\n";
            }
            if (has_fdiv && ir.u_reads_q) {
                os << "        if (q_busy && vu_cyc >= q_ready_cyc) { reg_q = q_pending; q_busy = false; }\n";
            }

            if (eval_upper) {
                os << "        const __m128 u_res = " << emit_upper_expr(ir, "reg_q", "reg_i") << ";\n";
                if (upper_writes_vf && ir.upper_op == UpperOp::Ftoi4 && ((ir.u_write_mask & 0x7u) == 0x7u)) {
                    os << "        const __m128 u_pre_ftoi4 = vf[" << int(ir.u_src0) << "];\n";
                }
            } else if (ir.upper_op == UpperOp::Clip && (ir.needs_clip_flag || cfg.reads_clip_any) &&
                       !(!ir.i_bit && ir.lower_op == LowerOp::Fcset)) {
                os << "        const uint32_t u_clip6 = ps2::vu1::vu_aot_clip_xyz_w(vf["
                   << int(ir.u_src0) << "], vf[" << int(ir.u_src1) << "]);\n";
            }

            // 3) Avalia e aplica Lower (antes do writeback Upper para garantir WAW Upper > Lower!)
            PendingBranchKind this_branch = PendingBranchKind::None;
            if (ir.i_bit) {
                os << "        reg_i = std::bit_cast<float>(0x" << std::hex
                   << static_cast<uint32_t>(ir.raw64 & 0xFFFFFFFFULL) << std::dec << "u);\n";
            } else {
                switch (ir.lower_op) {
                    case LowerOp::Div:
                        os << "        {\n"
                           << "            alignas(16) float s[4], t[4];\n"
                           << "            _mm_store_ps(s, vf[" << int(ir.l_vf_src) << "]);\n"
                           << "            _mm_store_ps(t, vf[" << int(ir.l_vf_dst) << "]);\n"
                           << "            q_pending = ps2::vu1::vu_aot_div(s[" << int(ir.l_fsf) << "], t[" << int(ir.l_ftf) << "]);\n"
                           << "            q_ready_cyc = vu_cyc + 7u; q_busy = true;\n"
                           << "        }\n";
                        break;
                    case LowerOp::Sqrt:
                        os << "        {\n"
                           << "            alignas(16) float t[4];\n"
                           << "            _mm_store_ps(t, vf[" << int(ir.l_vf_dst) << "]);\n"
                           << "            q_pending = ps2::vu1::vu_aot_sqrt(t[" << int(ir.l_ftf) << "]);\n"
                           << "            q_ready_cyc = vu_cyc + 7u; q_busy = true;\n"
                           << "        }\n";
                        break;
                    case LowerOp::Rsqrt:
                        os << "        {\n"
                           << "            alignas(16) float s[4], t[4];\n"
                           << "            _mm_store_ps(s, vf[" << int(ir.l_vf_src) << "]);\n"
                           << "            _mm_store_ps(t, vf[" << int(ir.l_vf_dst) << "]);\n"
                           << "            q_pending = ps2::vu1::vu_aot_rsqrt(s[" << int(ir.l_fsf) << "], t[" << int(ir.l_ftf) << "]);\n"
                           << "            q_ready_cyc = vu_cyc + 13u; q_busy = true;\n"
                           << "        }\n";
                        break;
                    case LowerOp::Move:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            os << "        vf[" << int(ir.l_vf_dst) << "] = ps2::vu1::vu_blend_mask<"
                               << int(ir.l_vf_write_msk) << ">(vf[" << int(ir.l_vf_dst) << "], vf[" << int(ir.l_vf_src) << "]);\n";
                            if ((ir.l_vf_write_msk & 0x7u) == 0x7u) {
                                os << "        if ((vf_sh_mask & (1u << " << int(ir.l_vf_src) << ")) != 0u) {\n"
                                   << "            vf_shadow[" << int(ir.l_vf_dst) << "] = vf_shadow[" << int(ir.l_vf_src) << "];\n"
                                   << "            vf_sh_mask |= (1u << " << int(ir.l_vf_dst) << ");\n"
                                   << "        } else {\n"
                                   << "            vf_sh_mask &= ~(1u << " << int(ir.l_vf_dst) << ");\n"
                                   << "        }\n";
                            } else if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                os << "        vf_sh_mask &= ~(1u << " << int(ir.l_vf_dst) << ");\n";
                            }
                        }
                        break;
                    case LowerOp::Mr32:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            os << "        vf[" << int(ir.l_vf_dst) << "] = ps2::vu1::vu_blend_mask<"
                               << int(ir.l_vf_write_msk) << ">(vf[" << int(ir.l_vf_dst)
                               << "], ps2::vu1::vu_mr32(vf[" << int(ir.l_vf_src) << "]));\n";
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                os << "        vf_sh_mask &= ~(1u << " << int(ir.l_vf_dst) << ");\n";
                            }
                        }
                        break;
                    case LowerOp::Lq:
                    case LowerOp::Lqi:
                    case LowerOp::Lqd:
                        if (ir.lower_op == LowerOp::Lqd && ir.l_vi_src0 != 0u) {
                            os << "        vi[" << int(ir.l_vi_src0) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] - 1u);\n";
                        }
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            const int ofs = (ir.lower_op == LowerOp::Lq) ? int(ir.l_imm11) : 0;
                            os << "        {\n"
                               << "            const uint16_t addr = static_cast<uint16_t>((vi[" << int(ir.l_vi_src0)
                               << "] + (" << ofs << ")) & 0x3FFu);\n"
                               << "            const __m128 l_val = ctx.load_qword(addr);\n"
                               << "            vf[" << int(ir.l_vf_dst) << "] = ps2::vu1::vu_blend_mask<"
                               << int(ir.l_vf_write_msk) << ">(vf[" << int(ir.l_vf_dst) << "], l_val);\n";
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                os << "            vf_sh_mask &= ~(1u << " << int(ir.l_vf_dst) << ");\n";
                            }
                            os << "        }\n";
                        }
                        if (ir.lower_op == LowerOp::Lqi && ir.l_vi_src0 != 0u) {
                            os << "        vi[" << int(ir.l_vi_src0) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] + 1u);\n";
                        }
                        break;
                    case LowerOp::Sq:
                    case LowerOp::Sqi:
                    case LowerOp::Sqd:
                        if (ir.lower_op == LowerOp::Sqd && ir.l_vi_src0 != 0u) {
                            os << "        vi[" << int(ir.l_vi_src0) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] - 1u);\n";
                        }
                        {
                            const int ofs = (ir.lower_op == LowerOp::Sq) ? int(ir.l_imm11) : 0;
                            const int msk = int(ir.l_vf_read_msk & 0xFu);
                            os << "        {\n"
                               << "            const uint16_t addr = static_cast<uint16_t>((vi[" << int(ir.l_vi_src0)
                               << "] + (" << ofs << ")) & 0x3FFu);\n"
                               << "            if ((vf_sh_mask & (1u << " << int(ir.l_vf_src) << ")) != 0u) {\n"
                               << "                ps2::vu1::vu_store_shadow_ftoi4_masked<" << msk
                               << ">(ctx, addr, vf[" << int(ir.l_vf_src) << "], vf_shadow[" << int(ir.l_vf_src) << "]);\n"
                               << "            } else {\n"
                               << "                ps2::vu1::vu_store_plain_masked<" << msk
                               << ">(ctx, addr, vf[" << int(ir.l_vf_src) << "]);\n"
                               << "            }\n"
                               << "        }\n";
                        }
                        if (ir.lower_op == LowerOp::Sqi && ir.l_vi_src0 != 0u) {
                            os << "        vi[" << int(ir.l_vi_src0) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] + 1u);\n";
                        }
                        break;
                    case LowerOp::Ilw:
                        if (ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = ps2::vu1::vu_load_ilw(ctx, static_cast<uint16_t>(vi["
                               << int(ir.l_vi_src0) << "] + (" << int(ir.l_imm11) << ")), " << int(ir.l_vf_read_msk & 0xFu) << "u);\n";
                        }
                        break;
                    case LowerOp::Isw:
                        os << "        ps2::vu1::vu_store_isw<" << int(ir.l_vf_read_msk & 0xFu)
                           << ">(ctx, static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] + (" << int(ir.l_imm11)
                           << ")), vi[" << int(ir.l_vi_src1) << "]);\n";
                        break;
                    case LowerOp::Mtir:
                        if (ir.l_vi_dst != 0u) {
                            os << "        {\n"
                               << "            alignas(16) uint32_t w[4];\n"
                               << "            _mm_store_ps(reinterpret_cast<float*>(w), vf[" << int(ir.l_vf_src) << "]);\n"
                               << "            vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(w[" << int(ir.l_fsf) << "] & 0xFFFFu);\n"
                               << "        }\n";
                        }
                        break;
                    case LowerOp::Mfir:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            os << "        {\n"
                               << "            const int32_t sext = static_cast<int32_t>(static_cast<int16_t>(vi[" << int(ir.l_vi_src0) << "]));\n"
                               << "            const __m128 mfir_v = _mm_castsi128_ps(_mm_set1_epi32(sext));\n"
                               << "            vf[" << int(ir.l_vf_dst) << "] = ps2::vu1::vu_blend_mask<"
                               << int(ir.l_vf_write_msk) << ">(vf[" << int(ir.l_vf_dst) << "], mfir_v);\n";
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                os << "            vf_sh_mask &= ~(1u << " << int(ir.l_vf_dst) << ");\n";
                            }
                            os << "        }\n";
                        }
                        break;
                    case LowerOp::Mfp:
                        if (ir.l_vf_dst != 0u && ir.l_vf_write_msk != 0u) {
                            os << "        vf[" << int(ir.l_vf_dst) << "] = ps2::vu1::vu_blend_mask<"
                               << int(ir.l_vf_write_msk) << ">(vf[" << int(ir.l_vf_dst) << "], _mm_set1_ps(reg_p));\n";
                            if ((ir.l_vf_write_msk & 0x7u) != 0u) {
                                os << "        vf_sh_mask &= ~(1u << " << int(ir.l_vf_dst) << ");\n";
                            }
                        }
                        break;
                    case LowerOp::EfuOp:
                        os << "        {\n"
                           << "            alignas(16) float s[4];\n"
                           << "            _mm_store_ps(s, ps2::vu1::vu_aot_normalize(vf[" << int(ir.l_vf_src) << "]));\n";
                        if (ir.l_subop == 0x70u)      os << "            reg_p = ps2::vu1::vu_aot_normalize_scalar(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);\n";
                        else if (ir.l_subop == 0x71u) os << "            { const float sm = ps2::vu1::vu_aot_normalize_scalar(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]); reg_p = ps2::vu1::vu_aot_div(1.0f, sm); }\n";
                        else if (ir.l_subop == 0x72u) os << "            reg_p = ps2::vu1::vu_aot_sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);\n";
                        else if (ir.l_subop == 0x73u) os << "            { const float sm = ps2::vu1::vu_aot_normalize_scalar(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]); reg_p = ps2::vu1::vu_aot_rsqrt(1.0f, sm); }\n";
                        else if (ir.l_subop == 0x76u) os << "            reg_p = ps2::vu1::vu_aot_normalize_scalar(s[0] + s[1] + s[2] + s[3]);\n";
                        else if (ir.l_subop == 0x77u) os << "            reg_p = ps2::vu1::vu_aot_rsqrt(1.0f, s[" << int(ir.l_fsf) << "]);\n";
                        else if (ir.l_subop == 0x78u) os << "            reg_p = ps2::vu1::vu_aot_sqrt(s[" << int(ir.l_fsf) << "]);\n";
                        else if (ir.l_subop == 0x79u) os << "            reg_p = ps2::vu1::vu_aot_normalize_scalar(std::sin(s[" << int(ir.l_fsf) << "]));\n";
                        else if (ir.l_subop == 0x7Au) os << "            reg_p = ps2::vu1::vu_aot_div(1.0f, s[" << int(ir.l_fsf) << "]);\n";
                        else if (ir.l_subop == 0x7Cu) os << "            reg_p = ps2::vu1::vu_aot_normalize_scalar(std::atan(s[" << int(ir.l_fsf) << "]));\n";
                        else if (ir.l_subop == 0x7Du) os << "            reg_p = ps2::vu1::vu_aot_normalize_scalar(std::exp(-s[" << int(ir.l_fsf) << "]));\n";
                        os << "        }\n";
                        break;
                    case LowerOp::Xtop:
                        if (ir.l_vi_dst != 0u) os << "        vi[" << int(ir.l_vi_dst) << "] = ctx.top;\n";
                        break;
                    case LowerOp::Xitop:
                        if (ir.l_vi_dst != 0u) os << "        vi[" << int(ir.l_vi_dst) << "] = ctx.itop;\n";
                        break;
                    case LowerOp::Xgkick:
                        os << "        _ps2_mxcsr_guard.suspend_for_host();\n"
                           << "        ctx.trigger_xgkick(vi[" << int(ir.l_vi_src0) << "]);\n"
                           << "        _ps2_mxcsr_guard.resume_ps2();\n";
                        break;
                    case LowerOp::Fcset:
                        if (track_flags) {
                            os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                            os << "        ctx.flag_pipe.push_fcset(vu_cyc, 0x" << std::hex << (ir.l_imm24 & 0xFFFFFFu) << std::dec
                               << "u, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        } else {
                            os << "        ctx.clip_flags = 0x" << std::hex << (ir.l_imm24 & 0xFFFFFFu) << std::dec << "u;\n";
                        }
                        break;
                    case LowerOp::Fcget:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        if (ir.l_vi_dst != 0u) os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(ctx.clip_flags & 0xFFFu);\n";
                        break;
                    case LowerOp::Fceq:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        os << "        vi[1] = ((ctx.clip_flags & 0xFFFFFFu) == 0x" << std::hex << (ir.l_imm24 & 0xFFFFFFu) << std::dec << "u) ? 1u : 0u;\n";
                        break;
                    case LowerOp::Fcand:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        os << "        vi[1] = (((ctx.clip_flags & 0x" << std::hex << (ir.l_imm24 & 0xFFFFFFu) << std::dec << "u) != 0u) ? 1u : 0u);\n";
                        break;
                    case LowerOp::Fcor:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        os << "        vi[1] = (((ctx.clip_flags | 0x" << std::hex << (ir.l_imm24 & 0xFFFFFFu) << std::dec << "u) == 0xFFFFFFu) ? 1u : 0u);\n";
                        break;
                    case LowerOp::Fmand:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        if (ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(ctx.mac_flags & vi[" << int(ir.l_vi_src0) << "]);\n";
                        }
                        break;
                    case LowerOp::Fmeq:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        if (ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = ((ctx.mac_flags == vi[" << int(ir.l_vi_src0) << "]) ? 1u : 0u);\n";
                        }
                        break;
                    case LowerOp::Fmor:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        if (ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(ctx.mac_flags | vi[" << int(ir.l_vi_src0) << "]);\n";
                        }
                        break;
                    case LowerOp::Fsset:
                        if (track_flags) {
                            os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                            os << "        ctx.flag_pipe.push_fsset(vu_cyc, 0x" << std::hex << (ir.l_imm24 & 0xFC0u) << std::dec
                               << "u, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        } else {
                            os << "        ctx.status_flags = static_cast<uint16_t>((ctx.status_flags & 0x3Fu) | (0x" << std::hex << (ir.l_imm24 & 0xFC0u) << std::dec << "u));\n";
                        }
                        break;
                    case LowerOp::Fsand:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        if (ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(ctx.status_flags & 0x" << std::hex << (ir.l_imm24 & 0xFFFu) << std::dec << "u);\n";
                        }
                        break;
                    case LowerOp::Fseq:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        if (ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = (((ctx.status_flags & 0xFFFu) == 0x" << std::hex << (ir.l_imm24 & 0xFFFu) << std::dec << "u) ? 1u : 0u);\n";
                        }
                        break;
                    case LowerOp::Fsor:
                        if (track_flags) os << "        ctx.flag_pipe.retire(vu_cyc, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                        if (ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>((ctx.status_flags | 0x" << std::hex << (ir.l_imm24 & 0xFFFu) << std::dec << "u) & 0xFFFu);\n";
                        }
                        break;
                    case LowerOp::IAlu:
                        if (ir.l_vi_dst != 0u) {
                            if (ir.l_subop == 0x30u) {
                                os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] + vi[" << int(ir.l_vi_src1) << "]);\n";
                            } else if (ir.l_subop == 0x31u) {
                                os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] - vi[" << int(ir.l_vi_src1) << "]);\n";
                            } else if (ir.l_subop == 0x32u) {
                                os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] + (" << ir.l_imm11 << "));\n";
                            } else if (ir.l_subop == 0x34u) {
                                os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] & vi[" << int(ir.l_vi_src1) << "]);\n";
                            } else if (ir.l_subop == 0x35u) {
                                os << "        vi[" << int(ir.l_vi_dst) << "] = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] | vi[" << int(ir.l_vi_src1) << "]);\n";
                            }
                        }
                        break;
                    case LowerOp::BranchCond:
                        this_branch = PendingBranchKind::Cond;
                        break;
                    case LowerOp::BranchUncond:
                        if (ir.l_vi_dst != 0u) { // BAL grava PC+2
                            os << "        vi[" << int(ir.l_vi_dst) << "] = " << ((ir.pc + 2u) & 0x7FFu) << "u;\n";
                        }
                        this_branch = PendingBranchKind::Uncond;
                        break;
                    case LowerOp::Jr:
                    case LowerOp::Jal:
                        os << "        jr_target = static_cast<uint16_t>(vi[" << int(ir.l_vi_src0) << "] & 0x7FFu);\n";
                        if (ir.lower_op == LowerOp::Jal && ir.l_vi_dst != 0u) {
                            os << "        vi[" << int(ir.l_vi_dst) << "] = " << ((ir.pc + 2u) & 0x7FFu) << "u;\n";
                        }
                        this_branch = PendingBranchKind::Indirect;
                        break;
                    default:
                        break;
                }
            }

            // 4) Writeback Upper (vence WAW sobre Lower) + ACC + Shadow Float pré-FTOI4 + MAC/STATUS flags
            if (upper_writes_vf) {
                os << "        vf[" << int(ir.u_dst) << "] = ps2::vu1::vu_blend_mask<"
                   << int(ir.u_write_mask) << ">(vf[" << int(ir.u_dst) << "], u_res);\n";
                if (ir.upper_op == UpperOp::Ftoi4 && ((ir.u_write_mask & 0x7u) == 0x7u)) {
                    os << "        vf_shadow[" << int(ir.u_dst) << "] = ps2::vu1::vu_blend_mask<"
                       << int(ir.u_write_mask) << ">(vf_shadow[" << int(ir.u_dst) << "], u_pre_ftoi4);\n";
                    os << "        vf_sh_mask |= (1u << " << int(ir.u_dst) << ");\n";
                } else if ((ir.u_write_mask & 0x7u) != 0u) {
                    os << "        vf_sh_mask &= ~(1u << " << int(ir.u_dst) << ");\n";
                }
            } else if (upper_writes_acc) {
                os << "        acc = ps2::vu1::vu_blend_mask<" << int(ir.u_write_mask) << ">(acc, u_res);\n";
            }
            if (upper_mac_live) {
                if (track_flags) {
                    const bool writes_status = !(!ir.i_bit && ir.lower_op == LowerOp::Fsset);
                    os << "        { uint16_t _st6 = 0u; const uint16_t _mv = ps2::vu1::vu_aot_compute_mac_flags(u_res, "
                       << int(ir.u_write_mask) << "u, _st6); ctx.flag_pipe.push_mac(vu_cyc, _mv, _st6, "
                       << (writes_status ? "true" : "false")
                       << ", ctx.mac_flags, ctx.status_flags, ctx.clip_flags); }\n";
                } else {
                    os << "        ctx.mac_flags = ps2::vu1::vu_compute_mac_flags(u_res, " << int(ir.u_write_mask) << "u);\n";
                }
            } else if (ir.upper_op == UpperOp::Clip && (ir.needs_clip_flag || cfg.reads_clip_any) &&
                       !(!ir.i_bit && ir.lower_op == LowerOp::Fcset)) {
                if (track_flags) {
                    os << "        ctx.flag_pipe.push_clip(vu_cyc, u_clip6, ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
                } else {
                    os << "        ctx.clip_flags = ((ctx.clip_flags << 6) | u_clip6) & 0xFFFFFFu;\n";
                }
            }

            // Avalia condição do branch aqui; o salto ocorre APÓS o delay slot!
            if (this_branch != PendingBranchKind::None) {
                pending_kind   = this_branch;
                pending_target = ir.branch_target;
                if (this_branch == PendingBranchKind::Cond) {
                    const std::string lhs = (ir.branch_reads_old_vi && ir.branch_old_vi_reg == ir.l_vi_src0)
                        ? "vi_pre_hazard"
                        : ("vi[" + std::to_string(ir.l_vi_src0) + "]");
                    const std::string rhs = (ir.branch_reads_old_vi && ir.branch_old_vi_reg == ir.l_vi_src1)
                        ? "vi_pre_hazard"
                        : ("vi[" + std::to_string(ir.l_vi_src1) + "]");
                    std::string cond = "(" + lhs + " != " + rhs + ")";
                    if (ir.l_subop == 0x28u) cond = "(" + lhs + " == " + rhs + ")";
                    else if (ir.l_subop == 0x29u) cond = "(" + lhs + " != " + rhs + ")";
                    else if (ir.l_subop == 0x2Cu) cond = "(static_cast<int16_t>(" + lhs + ") < 0)";
                    else if (ir.l_subop == 0x2Du) cond = "(static_cast<int16_t>(" + lhs + ") > 0)";
                    else if (ir.l_subop == 0x2Eu) cond = "(static_cast<int16_t>(" + lhs + ") <= 0)";
                    else if (ir.l_subop == 0x2Fu) cond = "(static_cast<int16_t>(" + lhs + ") >= 0)";
                    os << "        branch_taken = " << cond << ";\n";
                }
            }

            os << "    }\n";
        }

        if (pending_kind == PendingBranchKind::Uncond) {
            os << "    goto bb_" << pending_target << ";\n\n";
        } else if (pending_kind == PendingBranchKind::Indirect) {
            os << "    switch (jr_target) {\n";
            for (uint16_t tgt : cfg.indirect_targets) {
                if (cfg.blocks.count(tgt) != 0u) {
                    os << "        case " << tgt << "u: goto bb_" << tgt << ";\n";
                }
            }
            os << "        default: ctx.exit_pc = jr_target; ctx.abnormal_exit = true; goto vu1_exit;\n";
            os << "    }\n\n";
        } else {
            if (pending_kind == PendingBranchKind::Cond) {
                os << "    if (branch_taken) goto bb_" << pending_target << ";\n";
            }
            if (bb.ends_with_e_bit) {
                if (!bb.instructions.empty()) {
                    const uint16_t next_pc = static_cast<uint16_t>((bb.instructions.back().pc + 1u) & 0x7FFu);
                    os << "    ctx.exit_pc = " << next_pc << "u;\n";
                }
                os << "    goto vu1_exit;\n\n";
            } else if (bb.has_fallthrough && cfg.blocks.count(bb.fallthrough_pc) != 0u) {
                os << "    goto bb_" << bb.fallthrough_pc << ";\n\n";
            } else {
                if (!bb.instructions.empty()) {
                    const uint16_t next_pc = static_cast<uint16_t>((bb.instructions.back().pc + 1u) & 0x7FFu);
                    os << "    ctx.exit_pc = " << next_pc << "u;\n";
                }
                os << "    ctx.abnormal_exit = true;\n";
                os << "    goto vu1_exit;\n\n";
            }
        }
    }

    os << "vu1_exit:\n";
    if (has_fdiv) {
        os << "    if (q_busy) { reg_q = q_pending; q_busy = false; }\n";
    }
    if (track_flags) {
        os << "    ctx.flag_pipe.flush_all(ctx.mac_flags, ctx.status_flags, ctx.clip_flags);\n";
    }
    os << "    ctx.acc = acc;\n";
    os << "    ctx.reg_q = reg_q;\n";
    os << "    ctx.reg_p = reg_p;\n";
    os << "    ctx.reg_i = reg_i;\n";
    os << "    ctx.vf_has_shadow_mask = vf_sh_mask;\n";
    os << "}\n\n";

    uint32_t flags = 0u;
    if (cfg.is_stateless_parallel) flags |= 1u;
    if (cfg.uses_xgkick)           flags |= 2u;

    os << "PS2_REGISTER_VU1_KERNEL(0x" << std::hex << prog.hash_u64 << "ULL, "
       << std::dec << prog.entry_pc << "u, " << flags << "u, " << fn_name << ");\n\n";
    os << "} // namespace ps2::vu1::generated\n";
    return os.str();
}

int run_self_test() {
    // Monta microprograma com XTOP(0x68), FTOI4, MFIR.w(ADC), SQI, IADDI->IBNE, XGKICK(0x6C) e E-bit
    ManifestProgram prog{};
    prog.hash_hex = "0xdeadbeefcafebabe";
    prog.hash_u64 = 0xdeadbeefcafebabeULL;
    prog.entry_pc = 0;

    auto pack64 = [](uint32_t up, uint32_t lo) -> uint64_t {
        return (static_cast<uint64_t>(up) << 32) | static_cast<uint64_t>(lo);
    };

    // PC 0: NOP | XTOP vi01           (top7=0x40, ft=1, sp2=0x68 -> (0x1A<<6)|0x3C)
    // PC 1: FTOI4.xyz vf02, vf01 | MFIR.w vf02, vi01
    // PC 2: NOP | SQI.xyzw vf02, (vi01++)
    // PC 3: NOP | IADDI vi02, vi02, -1
    // PC 4: NOP | IBNE vi02, vi00, -4
    // PC 5: NOP | NOP (delay slot do IBNE)
    // PC 6: NOP [E] | XGKICK vi01     (top7=0x40, fs=1, sp2=0x6C -> (0x1B<<6)|0x3C)
    // PC 7: NOP | NOP (delay slot do E-bit)
    prog.instructions = {
        {0, pack64(0x000002FFu, (0x40u << 25) | (1u << 16) | (0x1Au << 6) | 0x3Cu)},
        {1, pack64((0xEu << 21) | (1u << 11) | (2u << 16) | (0x05u << 6) | 0x3Du, (0x40u << 25) | (1u << 11) | (2u << 16) | (0x1u << 21) | (0x0Fu << 6) | 0x3Du)},
        {2, pack64(0x000002FFu, (0x40u << 25) | (2u << 11) | (1u << 16) | (0xFu << 21) | (0x0Du << 6) | 0x3Du)},
        {3, pack64(0x000002FFu, (0x40u << 25) | (2u << 11) | (2u << 16) | (0x1Fu << 6) | 0x32u)},
        {4, pack64(0x000002FFu, (0x29u << 25) | (2u << 11) | (0u << 16) | 0x7FCu)},
        {5, pack64(0x000002FFu, 0x8000033Cu)},
        {6, pack64(0x400002FFu, (0x40u << 25) | (1u << 11) | (0x1Bu << 6) | 0x3Cu)},
        {7, pack64(0x000002FFu, 0x8000033Cu)},
    };

    const std::string cpp = emit_kernel_cpp(prog);
    if (cpp.find("vu1_prog_deadbeefcafebabe_pc0") == std::string::npos ||
        cpp.find("ctx.top") == std::string::npos ||
        cpp.find("ctx.trigger_xgkick") == std::string::npos ||
        cpp.find("PS2_REGISTER_VU1_KERNEL") == std::string::npos) {
        std::cerr << "[vu1_aot_compiler] Self-test failed.\n";
        return 1;
    }
    std::cout << "[vu1_aot_compiler] Self-test OK (" << cpp.size() << " bytes emitted).\n";
    return 0;
}

} // namespace

} // namespace ps2::vu1_aot

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return ps2::vu1_aot::run_self_test();
    }
    if (argc < 3) {
        std::cerr << "Usage: vu1_aot_compiler <vu1_manifest.json> <output_dir> | --self-test\n";
        return 1;
    }

    std::ifstream ifs(argv[1]);
    if (!ifs) {
        std::cerr << "Failed to open manifest: " << argv[1] << "\n";
        return 1;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();

    const auto progs = ps2::vu1_aot::parse_manifest_json(ss.str());
    const std::string out_dir = argv[2];

    for (const auto& p : progs) {
        std::string clean_hash = p.hash_hex;
        if (clean_hash.rfind("0x", 0) == 0 || clean_hash.rfind("0X", 0) == 0) {
            clean_hash = clean_hash.substr(2);
        }
        const std::string out_path = out_dir + "/vu1_prog_" + clean_hash + "_pc" + std::to_string(p.entry_pc) + ".cpp";
        std::ofstream ofs(out_path);
        if (!ofs) {
            std::cerr << "Failed to write: " << out_path << "\n";
            return 1;
        }
        ofs << ps2::vu1_aot::emit_kernel_cpp(p);
    }

    std::cout << "[vu1_aot_compiler] Emitted " << progs.size() << " kernel(s) into " << out_dir << "\n";
    return 0;
}
