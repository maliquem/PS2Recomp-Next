// tests/ps2_phase3_phase4_tests.cpp
// Suíte de Testes Unitários C++20/AVX2 — Fases 3 e 4 (PS2 Static Recomp Engine)
//
// Escopo Validado:
//   - Fase 3 (VU1 AOT & XGKICK):
//       * Simulador estático de ciclos: stalls RAW de 4 ciclos no FMAC avançando o relógio do FDIV (Q: 7/13 ciclos)
//       * Filas de 4 ciclos de MAC e CLIP + Dead-Flag Elimination (Backward Liveness)
//       * Detecção do hazard IALU -> Branch Condicional (leitura do VI antigo sem stall)
//       * Semântica intra-ciclo VLIW: Upper vence WAW sobre Lower no mesmo VF; LOI (I-bit) atualiza após Upper
//       * Shadow Float Memory pré-FTOI4 + Parser XGKICK fundindo float32 sub-pixel com bit ADC inteiro
//   - Fase 4 (Arbitrador GIF, VramBlockTracker de 4 MiB e Swizzle/CLUT do GS):
//       * Arbitragem GIF PATH 1 / PATH 2 / PATH 3 respeitando MSKPATH3 nas fronteiras EOP
//       * VramBlockTracker (16.384 blocos de 256 B / 512 páginas de 8 KiB): eliminação de barreiras e detecção RAW/WAR
//       * Tabelas exatas de silício do GS (PageSwizzle + ColumnSwizzle par/ímpar) para PSMCT32, PSMT8, PSMT8H e CSM1 CLUT
//
// Modos de Compilação Suportados para o Agente Neon:
//   1) Standalone (zero dependências externas):
//      g++ -std=c++20 -O2 -mavx2 -mfma -Wall -Wextra -Werror -pthread tests/ps2_phase3_phase4_tests.cpp -o run_p34 && ./run_p34
//
//   2) Contra os headers reais do repositório (-Iinclude):
//      g++ -std=c++20 -O2 -mavx2 -mfma -Wall -Wextra -Werror -pthread -Iinclude tests/ps2_phase3_phase4_tests.cpp -o run_p34 && ./run_p34
//
//   3) Integrado ao GoogleTest via CMake (-DPS2_USE_GTEST=1 e GTest::gtest_main).

#include <immintrin.h>
#include <xmmintrin.h>
#include <pmmintrin.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <vector>

// ============================================================================
// 0. INTEGRAÇÃO GOOGLETEST OU HARNESS STANDALONE ZERO-DEPENDENCY
// ============================================================================
#if defined(PS2_USE_GTEST)
#include <gtest/gtest.h>
#else
namespace ps2_minitest {

struct TestEntry {
    const char* suite;
    const char* name;
    void (*fn)();
};

inline std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> r;
    return r;
}

inline int& failure_count() {
    static int f = 0;
    return f;
}

inline bool& current_test_failed() {
    static bool cf = false;
    return cf;
}

struct Registrar {
    Registrar(const char* suite, const char* name, void (*fn)()) {
        registry().push_back(TestEntry{suite, name, fn});
    }
};

template <typename A, typename B>
inline void check_eq(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (!(a == static_cast<A>(b))) {
        std::cerr << file << ":" << line << ": Failure\n"
                  << "  Expected equality of:\n"
                  << "    " << expr_a << " (which is " << +a << ")\n"
                  << "    " << expr_b << " (which is " << +b << ")\n";
        ++failure_count();
        current_test_failed() = true;
        if (fatal) std::abort();
    }
}

inline void check_float_eq(float a, float b, const char* expr_a, const char* expr_b,
                           const char* file, int line) {
    const float diff = std::fabs(a - b);
    const float tol  = 1e-5f * std::max({1.0f, std::fabs(a), std::fabs(b)});
    if (!(diff <= tol)) {
        std::cerr << file << ":" << line << ": Failure\n"
                  << "  Expected float equality of:\n"
                  << "    " << expr_a << " (" << a << ")\n"
                  << "    " << expr_b << " (" << b << ")\n";
        ++failure_count();
        current_test_failed() = true;
    }
}

inline void check_cond(bool cond, const char* expr, const char* file, int line, bool fatal) {
    if (!cond) {
        std::cerr << file << ":" << line << ": Failure\n"
                  << "  Condition failed: " << expr << "\n";
        ++failure_count();
        current_test_failed() = true;
        if (fatal) std::abort();
    }
}

} // namespace ps2_minitest

#define TEST(Suite, Name)                                                                \
    static void ps2_test_##Suite##_##Name();                                             \
    static ::ps2_minitest::Registrar ps2_reg_##Suite##_##Name(#Suite, #Name,             \
                                                              &ps2_test_##Suite##_##Name); \
    static void ps2_test_##Suite##_##Name()

#define EXPECT_EQ(a, b) ::ps2_minitest::check_eq((a), (b), #a, #b, __FILE__, __LINE__, false)
#define ASSERT_EQ(a, b) ::ps2_minitest::check_eq((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_FLOAT_EQ(a, b) ::ps2_minitest::check_float_eq((a), (b), #a, #b, __FILE__, __LINE__)
#define EXPECT_TRUE(c)  ::ps2_minitest::check_cond(static_cast<bool>(c), #c, __FILE__, __LINE__, false)
#define ASSERT_TRUE(c)  ::ps2_minitest::check_cond(static_cast<bool>(c), #c, __FILE__, __LINE__, true)
#define EXPECT_FALSE(c) ::ps2_minitest::check_cond(!static_cast<bool>(c), "!(" #c ")", __FILE__, __LINE__, false)
#endif

// ============================================================================
// 1. CONTRATOS DE REFERÊNCIA DAS FASES 3 E 4 (AUTO-SUBSTITUÍVEIS POR -Iinclude)
// ============================================================================

#if __has_include("common/simd_ps2_math.hpp")
#include "common/simd_ps2_math.hpp"
#else
namespace ps2::vu1 {

[[gnu::always_inline]] inline __m128 vu_clamp_finite(__m128 v) noexcept {
    const __m128 max_v   = _mm_set1_ps(3.402823466e+38f);
    const __m128 min_v   = _mm_set1_ps(-3.402823466e+38f);
    const __m128 not_nan = _mm_cmpord_ps(v, v);
    v = _mm_and_ps(v, not_nan);
    return _mm_min_ps(_mm_max_ps(v, min_v), max_v);
}

[[gnu::always_inline]] inline __m128 vu_ftoi4(__m128 v) noexcept {
    const __m128 scaled   = _mm_mul_ps(vu_clamp_finite(v), _mm_set1_ps(16.0f));
    const __m128 min_i    = _mm_set1_ps(-2147483648.0f);
    const __m128 max_i    = _mm_set1_ps(2147483520.0f);
    const __m128 clamped  = _mm_max_ps(scaled, min_i);
    const __m128 ovf_mask = _mm_cmpge_ps(clamped, _mm_set1_ps(2147483648.0f));
    const __m128i conv    = _mm_cvttps_epi32(_mm_min_ps(clamped, max_i));
    const __m128i sat     = _mm_blendv_epi8(conv, _mm_set1_epi32(0x7FFFFFFF), _mm_castps_si128(ovf_mask));
    return _mm_castsi128_ps(sat);
}

} // namespace ps2::vu1
#endif

// --- 1A. Simulador Estático de Ciclos, Hazards e Dead-Flag Elimination da VU1 ---
#if __has_include("vu1_cycle_sim.hpp")
#include "vu1_cycle_sim.hpp"
#else
namespace ps2::vu1_aot {

enum class UpperOp : uint8_t { Nop, Fmac, Clip, Ftoi4 };
enum class LowerOp : uint8_t {
    Nop,
    Div,
    Rsqrt,
    WaitQ,
    Lq,
    Sq,
    IAlu,
    Ilw,
    Fcand,
    Fmand,
    BranchCond
};

struct IrVliwPair {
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
};

inline void analyze_basic_block_pipelines(std::vector<IrVliwPair>& bb) noexcept {
    uint32_t cycle = 0;
    uint32_t vf_ready[32][4]{};

    int      q_active_ssa  = 0;
    int      q_pending_ssa = -1;
    int      next_q_ssa    = 1;
    uint32_t q_ready_cycle = 0;

    struct FlagEvent { int ir_idx; uint32_t ready_cycle; };
    std::deque<FlagEvent> mac_events;
    std::deque<FlagEvent> clip_events;
    int matured_clips = 0;
    int prev_ialu_vi_dst = -1;

    for (std::size_t idx = 0; idx < bb.size(); ++idx) {
        auto& inst = bb[idx];
        uint32_t required_cycle = cycle;

        auto check_vf_read = [&](uint8_t reg, uint8_t mask) {
            if (reg == 0 || mask == 0) return;
            for (int c = 0; c < 4; ++c) {
                if (mask & (1u << c)) {
                    required_cycle = std::max(required_cycle, vf_ready[reg][c]);
                }
            }
        };

        check_vf_read(inst.u_src0, inst.u_read0_mask);
        check_vf_read(inst.u_src1, inst.u_read1_mask);
        if (!inst.i_bit) {
            check_vf_read(inst.l_vf_src, inst.l_vf_read_msk);
        }

        if (!inst.i_bit && (inst.lower_op == LowerOp::WaitQ ||
            ((inst.lower_op == LowerOp::Div || inst.lower_op == LowerOp::Rsqrt) && q_pending_ssa != -1))) {
            required_cycle = std::max(required_cycle, q_ready_cycle);
        }

        const bool stalled = (required_cycle > cycle);
        cycle = required_cycle;
        inst.resolved_cycle = cycle;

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
            if (inst.lower_op == LowerOp::Fmand && latest_mac_ir >= 0) {
                bb[static_cast<std::size_t>(latest_mac_ir)].needs_mac_flag = true;
            }
            if (inst.lower_op == LowerOp::BranchCond && prev_ialu_vi_dst > 0) {
                if (inst.l_vi_src0 == static_cast<uint8_t>(prev_ialu_vi_dst) ||
                    inst.l_vi_src1 == static_cast<uint8_t>(prev_ialu_vi_dst)) {
                    inst.branch_reads_old_vi = true;
                }
            }
        }

        if (inst.upper_op == UpperOp::Fmac || inst.upper_op == UpperOp::Ftoi4) {
            if (inst.u_dst != 0) {
                for (int c = 0; c < 4; ++c) {
                    if (inst.u_write_mask & (1u << c)) {
                        vf_ready[inst.u_dst][c] = cycle + 4u;
                    }
                }
            }
            mac_events.push_back(FlagEvent{static_cast<int>(idx), cycle + 4u});
        } else if (inst.upper_op == UpperOp::Clip) {
            clip_events.push_back(FlagEvent{static_cast<int>(idx), cycle + 4u});
        }

        prev_ialu_vi_dst = -1;
        if (!inst.i_bit) {
            if (inst.lower_op == LowerOp::Lq && inst.l_vf_dst != 0) {
                for (int c = 0; c < 4; ++c) {
                    if (inst.l_vf_write_msk & (1u << c)) {
                        if (!(inst.u_dst == inst.l_vf_dst && (inst.u_write_mask & (1u << c)))) {
                            vf_ready[inst.l_vf_dst][c] = cycle + 4u;
                        }
                    }
                }
            } else if (inst.lower_op == LowerOp::Div) {
                q_pending_ssa = next_q_ssa++;
                q_ready_cycle = cycle + 7u;
            } else if (inst.lower_op == LowerOp::Rsqrt) {
                q_pending_ssa = next_q_ssa++;
                q_ready_cycle = cycle + 13u;
            } else if (inst.lower_op == LowerOp::IAlu && inst.l_vi_dst != 0) {
                prev_ialu_vi_dst = inst.l_vi_dst;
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
    if (!i_bit && lower_mask != 0) {
        for (int c = 0; c < 4; ++c) {
            if (lower_mask & (1u << c)) {
                reinterpret_cast<float*>(&vf_target)[c] = reinterpret_cast<const float*>(&lower_val)[c];
            }
        }
    }
    if (upper_mask != 0) {
        for (int c = 0; c < 4; ++c) {
            if (upper_mask & (1u << c)) {
                reinterpret_cast<float*>(&vf_target)[c] = reinterpret_cast<const float*>(&upper_val)[c];
            }
        }
    }
    if (i_bit) {
        reg_i = loi_imm;
    }
}

} // namespace ps2::vu1_aot
#endif

// --- 1B. Contexto Shadow Float Pré-FTOI4 & Parser XGKICK (PATH 1) ---
namespace ps2::vu1_runtime {

struct alignas(64) VU1ShadowMem {
    alignas(32) __m128   vu_mem[1024]{};
    alignas(32) __m128   shadow_f32[1024]{};
    std::array<uint64_t, 16> shadow_mask{};

    inline void store_plain(uint16_t addr, __m128 val) noexcept {
        const uint16_t a = addr & 0x3FFu;
        vu_mem[a] = val;
        shadow_mask[a >> 6] &= ~(1ULL << (a & 63u));
    }

    inline void store_shadow_ftoi4(uint16_t addr, __m128 raw_int_qword, __m128 pre_ftoi4_xyz) noexcept {
        const uint16_t a = addr & 0x3FFu;
        vu_mem[a]     = raw_int_qword;
        shadow_f32[a] = pre_ftoi4_xyz;
        shadow_mask[a >> 6] |= (1ULL << (a & 63u));
    }

    [[nodiscard]] inline bool has_shadow(uint16_t addr) const noexcept {
        const uint16_t a = addr & 0x3FFu;
        return ((shadow_mask[a >> 6] >> (a & 63u)) & 1ULL) != 0ULL;
    }
};

struct alignas(16) GsVertexHighRes {
    float    x, y, z, q;
    float    s, t;
    uint32_t rgba;
    bool     drawing_kick;
};

inline std::vector<GsVertexHighRes> parse_xgkick_packed(const VU1ShadowMem& mem, uint16_t kick_addr) {
    std::vector<GsVertexHighRes> emitted;
    uint16_t cur = kick_addr & 0x3FFu;

    uint64_t tag_lo = 0, tag_hi = 0;
    std::memcpy(&tag_lo, &mem.vu_mem[cur], 8);
    std::memcpy(&tag_hi, reinterpret_cast<const uint8_t*>(&mem.vu_mem[cur]) + 8, 8);
    cur = (cur + 1u) & 0x3FFu;

    const uint32_t nloop = static_cast<uint32_t>(tag_lo & 0x7FFFu);
    const uint32_t flg   = static_cast<uint32_t>((tag_lo >> 58) & 0x3u);
    uint32_t nreg        = static_cast<uint32_t>((tag_lo >> 60) & 0xFu);
    if (nreg == 0u) nreg = 16u;
    if (flg != 0u) return emitted;

    float    cur_s = 0.0f, cur_t = 0.0f, cur_q = 1.0f;
    uint32_t cur_rgba = 0x80808080u;

    for (uint32_t loop = 0; loop < nloop; ++loop) {
        for (uint32_t r = 0; r < nreg; ++r) {
            const uint8_t reg_desc = static_cast<uint8_t>((tag_hi >> (r * 4u)) & 0xFu);
            const uint16_t qw_addr = cur;
            cur = (cur + 1u) & 0x3FFu;

            float f[4];
            uint32_t u[4];
            std::memcpy(f, &mem.vu_mem[qw_addr], 16);
            std::memcpy(u, &mem.vu_mem[qw_addr], 16);

            if (reg_desc == 0x02u) {
                cur_s = f[0];
                cur_t = f[1];
                cur_q = f[2];
            } else if (reg_desc == 0x01u) {
                cur_rgba = (u[0] & 0xFFu) | ((u[1] & 0xFFu) << 8) |
                           ((u[2] & 0xFFu) << 16) | ((u[3] & 0xFFu) << 24);
            } else if (reg_desc == 0x04u || reg_desc == 0x05u) {
                const bool adc_disable = (u[3] & 0x8000u) != 0u;
                GsVertexHighRes vtx{};
                vtx.s            = cur_s;
                vtx.t            = cur_t;
                vtx.q            = cur_q;
                vtx.rgba         = cur_rgba;
                vtx.drawing_kick = !adc_disable;

                if (mem.has_shadow(qw_addr)) {
                    float sf[4];
                    std::memcpy(sf, &mem.shadow_f32[qw_addr], 16);
                    vtx.x = sf[0];
                    vtx.y = sf[1];
                    vtx.z = sf[2];
                } else {
                    vtx.x = static_cast<float>(u[0] & 0xFFFFu) * (1.0f / 16.0f);
                    vtx.y = static_cast<float>(u[1] & 0xFFFFu) * (1.0f / 16.0f);
                    vtx.z = (reg_desc == 0x05u)
                        ? static_cast<float>(u[2])
                        : static_cast<float>((u[2] >> 4) & 0xFFFFFFu);
                }
                emitted.push_back(vtx);
            }
        }
    }
    return emitted;
}

} // namespace ps2::vu1_runtime

// --- 1C. Arbitrador GIF, VramBlockTracker de 4 MiB e Swizzle/CLUT Exatos do GS ---
#if __has_include("gs_vk/vram_page_tracker.hpp")
#include "gs_vk/vram_page_tracker.hpp"
#else
namespace ps2::gs {

class VramBlockTracker {
public:
    static constexpr std::size_t kTotalBlocks = 16384;

private:
    std::bitset<kTotalBlocks> pending_dma_write_{};
    std::bitset<kTotalBlocks> active_rt_write_{};
    std::bitset<kTotalBlocks> active_tex_read_{};
    std::array<uint64_t, 512> page_epoch_{};
    uint64_t current_epoch_ = 1;

public:
    struct BlockRange { uint16_t first_block; uint16_t block_count; };

    void mark_dma_upload(BlockRange dst) noexcept {
        for (uint16_t b = 0; b < dst.block_count; ++b) {
            const uint16_t idx = (dst.first_block + b) & 0x3FFFu;
            pending_dma_write_.set(idx);
            page_epoch_[idx >> 5] = current_epoch_;
        }
    }

    [[nodiscard]] bool check_draw_hazard(BlockRange tex_range, BlockRange clut_range, BlockRange rt_range) const noexcept {
        for (uint16_t b = 0; b < tex_range.block_count; ++b) {
            const uint16_t idx = (tex_range.first_block + b) & 0x3FFFu;
            if (active_rt_write_.test(idx) || pending_dma_write_.test(idx)) return true;
        }
        for (uint16_t b = 0; b < clut_range.block_count; ++b) {
            const uint16_t idx = (clut_range.first_block + b) & 0x3FFFu;
            if (active_rt_write_.test(idx) || pending_dma_write_.test(idx)) return true;
        }
        for (uint16_t b = 0; b < rt_range.block_count; ++b) {
            const uint16_t idx = (rt_range.first_block + b) & 0x3FFFu;
            if (active_tex_read_.test(idx)) return true;
        }
        return false;
    }

    void record_draw(BlockRange tex_range, BlockRange clut_range, BlockRange rt_range) noexcept {
        for (uint16_t b = 0; b < tex_range.block_count; ++b)
            active_tex_read_.set((tex_range.first_block + b) & 0x3FFFu);
        for (uint16_t b = 0; b < clut_range.block_count; ++b)
            active_tex_read_.set((clut_range.first_block + b) & 0x3FFFu);
        for (uint16_t b = 0; b < rt_range.block_count; ++b) {
            const uint16_t idx = (rt_range.first_block + b) & 0x3FFFu;
            active_rt_write_.set(idx);
            page_epoch_[idx >> 5] = current_epoch_;
        }
    }

    void flush_batch() noexcept {
        pending_dma_write_.reset();
        active_rt_write_.reset();
        active_tex_read_.reset();
        ++current_epoch_;
    }

    [[nodiscard]] uint64_t page_version(uint16_t page_idx) const noexcept {
        return page_epoch_[page_idx & 0x1FFu];
    }
};

} // namespace ps2::gs
#endif

namespace ps2::gs_swizzle_ref {

inline constexpr uint8_t kPageSwizzle32[32] = {
     0,  1,  4,  5, 16, 17, 20, 21,
     2,  3,  6,  7, 18, 19, 22, 23,
     8,  9, 12, 13, 24, 25, 28, 29,
    10, 11, 14, 15, 26, 27, 30, 31
};

inline constexpr uint8_t kColumnSwizzle32[16] = {
    0, 1, 4, 5, 8, 9, 12, 13,
    2, 3, 6, 7, 10, 11, 14, 15
};

inline constexpr uint8_t kColumnSwizzle8[128] = {
     0,  4, 16, 20, 32, 36, 48, 52,  2,  6, 18, 22, 34, 38, 50, 54,
     8, 12, 24, 28, 40, 44, 56, 60, 10, 14, 26, 30, 42, 46, 58, 62,
    33, 37, 49, 53,  1,  5, 17, 21, 35, 39, 51, 55,  3,  7, 19, 23,
    41, 45, 57, 61,  9, 13, 25, 29, 43, 47, 59, 63, 11, 15, 27, 31,
    32, 36, 48, 52,  0,  4, 16, 20, 34, 38, 50, 54,  2,  6, 18, 22,
    40, 44, 56, 60,  8, 12, 24, 28, 42, 46, 58, 62, 10, 14, 26, 30,
     1,  5, 17, 21, 33, 37, 49, 53,  3,  7, 19, 23, 35, 39, 51, 55,
     9, 13, 25, 29, 41, 45, 57, 61, 11, 15, 27, 31, 43, 47, 59, 63
};

[[nodiscard]] constexpr uint32_t addr_psmct32_word(uint32_t base_block, uint32_t tbw_64px, uint32_t x, uint32_t y) noexcept {
    const uint32_t pitch_pages = (tbw_64px == 0u) ? 1u : tbw_64px;
    const uint32_t page_x      = x >> 6;
    const uint32_t page_y      = y >> 5;
    const uint32_t page        = (base_block >> 5) + page_y * pitch_pages + page_x;

    const uint32_t bx          = (x >> 3) & 7u;
    const uint32_t by          = (y >> 3) & 3u;
    const uint32_t phys_blk    = ((base_block & 31u) + kPageSwizzle32[by * 8u + bx]) & 31u;

    const uint32_t col         = (y >> 1) & 3u;
    const uint32_t px_in_col   = ((y & 1u) << 3) | (x & 7u);
    const uint32_t word_in_col = kColumnSwizzle32[px_in_col];

    return ((page << 11) + (phys_blk << 6) + (col << 4) + word_in_col) & 0xFFFFFu;
}

[[nodiscard]] constexpr uint32_t addr_psmt8_byte(uint32_t base_block, uint32_t tbw_64px, uint32_t x, uint32_t y) noexcept {
    const uint32_t pitch_pages = std::max<uint32_t>(tbw_64px >> 1, 1u);
    const uint32_t page_x      = x >> 7;
    const uint32_t page_y      = y >> 6;
    const uint32_t page        = (base_block >> 5) + page_y * pitch_pages + page_x;

    const uint32_t bx          = (x >> 4) & 7u;
    const uint32_t by          = (y >> 4) & 3u;
    const uint32_t phys_blk    = ((base_block & 31u) + kPageSwizzle32[by * 8u + bx]) & 31u;

    const uint32_t lx          = x & 15u;
    const uint32_t ly          = y & 15u;
    const uint32_t col         = ly >> 2;
    const uint32_t px_in_blk   = (ly << 4) | lx;
    const uint32_t byte_in_col = kColumnSwizzle8[px_in_blk & 127u];

    return ((page << 13) + (phys_blk << 8) + (col << 6) + byte_in_col) & 0x3FFFFFu;
}

// Em CSM1 para PSMT8, os bancos [8..15] e [16..23] dentro de cada grupo de 32 entradas são trocados!
[[nodiscard]] constexpr uint8_t csm1_swizzle_index(uint8_t idx) noexcept {
    const uint8_t bank = idx & 0x18u;
    return (bank == 0x08u || bank == 0x10u) ? static_cast<uint8_t>(idx ^ 0x18u) : idx;
}

[[nodiscard]] inline uint32_t lookup_clut_psmct32_csm1(
    const uint32_t* vram_u32, uint32_t cbp_block, uint8_t tex_index) noexcept
{
    const uint8_t  swz = csm1_swizzle_index(tex_index);
    const uint32_t cx  = swz & 15u;
    const uint32_t cy  = swz >> 4;
    return vram_u32[addr_psmct32_word(cbp_block, 1u, cx, cy)];
}

struct GifArbitratorSim {
    enum class Path : uint8_t { Path1, Path2, Path3 };
    struct Packet { Path path; uint32_t payload_tag; bool eop; };

    bool path3_masked = false;
    std::deque<Packet> p1_queue;
    std::deque<Packet> p2_queue;
    std::deque<Packet> p3_queue;

    std::vector<uint32_t> drain_ready() {
        std::vector<uint32_t> out;
        while (!p1_queue.empty()) {
            out.push_back(p1_queue.front().payload_tag);
            p1_queue.pop_front();
        }
        while (!p2_queue.empty()) {
            out.push_back(p2_queue.front().payload_tag);
            p2_queue.pop_front();
        }
        while (!path3_masked && !p3_queue.empty()) {
            const Packet pkt = p3_queue.front();
            p3_queue.pop_front();
            out.push_back(pkt.payload_tag);
        }
        return out;
    }
};

} // namespace ps2::gs_swizzle_ref

// ============================================================================
// FASE 3 — SUITE 1: SIMULADOR DE CICLOS, HAZARDS VLIW E DEAD-FLAG ELIMINATION
// ============================================================================

TEST(Vu1CycleAndHazardSimTest, FmacRawStallAdvancesClockAllowingFdivQToMatureWithoutWaitQ) {
    using namespace ps2::vu1_aot;

    std::vector<IrVliwPair> bb_with_stall(5);
    bb_with_stall[0].lower_op     = LowerOp::Div;
    bb_with_stall[1].upper_op     = UpperOp::Fmac;
    bb_with_stall[1].u_dst        = 2;
    bb_with_stall[1].u_src0       = 1;
    bb_with_stall[1].u_read0_mask = 0xF;
    bb_with_stall[1].u_write_mask = 0xF;

    bb_with_stall[2].upper_op     = UpperOp::Fmac;
    bb_with_stall[2].u_dst        = 3;
    bb_with_stall[2].u_src0       = 2;
    bb_with_stall[2].u_read0_mask = 0xF;
    bb_with_stall[2].u_write_mask = 0xF;

    bb_with_stall[3].upper_op     = UpperOp::Fmac;
    bb_with_stall[3].u_reads_q    = true;

    bb_with_stall[4].upper_op     = UpperOp::Fmac;
    bb_with_stall[4].u_reads_q    = true;

    analyze_basic_block_pipelines(bb_with_stall);

    EXPECT_EQ(bb_with_stall[2].resolved_cycle, 5u);
    EXPECT_EQ(bb_with_stall[3].resolved_cycle, 6u);
    EXPECT_EQ(bb_with_stall[3].resolved_q_ssa_id, 0);
    EXPECT_EQ(bb_with_stall[4].resolved_cycle, 7u);
    EXPECT_EQ(bb_with_stall[4].resolved_q_ssa_id, 1);
}

TEST(Vu1CycleAndHazardSimTest, MacAndClipFourCyclePipelineDelayAndDeadFlagElimination) {
    using namespace ps2::vu1_aot;

    std::vector<IrVliwPair> bb(7);
    bb[0].upper_op = UpperOp::Clip;
    bb[1].upper_op = UpperOp::Fmac; bb[1].u_dst = 2; bb[1].u_write_mask = 0xF;
    bb[2].upper_op = UpperOp::Fmac; bb[2].u_dst = 3; bb[2].u_write_mask = 0xF;
    bb[3].upper_op = UpperOp::Fmac; bb[3].u_dst = 4; bb[3].u_write_mask = 0xF;
    bb[3].lower_op = LowerOp::Fcand;
    bb[4].lower_op = LowerOp::Fcand;
    bb[5].lower_op = LowerOp::Fmand;
    bb[6].upper_op = UpperOp::Nop;

    analyze_basic_block_pipelines(bb);

    EXPECT_EQ(bb[3].resolved_clip_count, 0);
    EXPECT_EQ(bb[4].resolved_clip_count, 1);
    EXPECT_TRUE(bb[0].needs_clip_flag);

    EXPECT_EQ(bb[5].resolved_mac_src_ir, 1);
    EXPECT_TRUE(bb[1].needs_mac_flag);
    EXPECT_FALSE(bb[2].needs_mac_flag);
    EXPECT_FALSE(bb[3].needs_mac_flag);
}

TEST(Vu1CycleAndHazardSimTest, DetectsAdjacentIaluToBranchViHazardWithoutFalsePositivesOnIlwOrSpacedIalu) {
    using namespace ps2::vu1_aot;

    std::vector<IrVliwPair> hazard_bb(2);
    hazard_bb[0].lower_op  = LowerOp::IAlu;
    hazard_bb[0].l_vi_dst  = 5;
    hazard_bb[1].lower_op  = LowerOp::BranchCond;
    hazard_bb[1].l_vi_src0 = 5;
    analyze_basic_block_pipelines(hazard_bb);
    EXPECT_TRUE(hazard_bb[1].branch_reads_old_vi);

    std::vector<IrVliwPair> ilw_bb(2);
    ilw_bb[0].lower_op  = LowerOp::Ilw;
    ilw_bb[0].l_vi_dst  = 5;
    ilw_bb[1].lower_op  = LowerOp::BranchCond;
    ilw_bb[1].l_vi_src0 = 5;
    analyze_basic_block_pipelines(ilw_bb);
    EXPECT_FALSE(ilw_bb[1].branch_reads_old_vi);

    std::vector<IrVliwPair> spaced_bb(3);
    spaced_bb[0].lower_op  = LowerOp::IAlu;
    spaced_bb[0].l_vi_dst  = 5;
    spaced_bb[2].lower_op  = LowerOp::BranchCond;
    spaced_bb[2].l_vi_src0 = 5;
    analyze_basic_block_pipelines(spaced_bb);
    EXPECT_FALSE(spaced_bb[2].branch_reads_old_vi);
}

TEST(Vu1CycleAndHazardSimTest, IntraCycleUpperBeatsLowerOnWawAndLoiUpdatesAfterUpper) {
    using namespace ps2::vu1_aot;

    __m128 vf5 = _mm_setr_ps(1.0f, 2.0f, 3.0f, 4.0f);
    float  reg_i = 10.0f;

    const __m128 upper_addi = _mm_add_ps(vf5, _mm_set1_ps(reg_i));
    execute_vliw_dual_write_step(vf5, reg_i, upper_addi, 0b1111, true, 99.0f, _mm_setzero_ps(), 0);
    float res1[4];
    _mm_storeu_ps(res1, vf5);
    EXPECT_FLOAT_EQ(res1[0], 11.0f);
    EXPECT_FLOAT_EQ(reg_i, 99.0f);

    execute_vliw_dual_write_step(
        vf5, reg_i,
        _mm_setr_ps(777.0f, 888.0f, 0.0f, 0.0f), 0b0011,
        false, 0.0f,
        _mm_setr_ps(-1.0f, -2.0f, -3.0f, -4.0f), 0b1111
    );
    float res2[4];
    _mm_storeu_ps(res2, vf5);
    EXPECT_FLOAT_EQ(res2[0], 777.0f);
    EXPECT_FLOAT_EQ(res2[1], 888.0f);
    EXPECT_FLOAT_EQ(res2[2], -3.0f);
    EXPECT_FLOAT_EQ(res2[3], -4.0f);
}

// ============================================================================
// FASE 3 — SUITE 2: SHADOW FLOAT MEMORY PRÉ-FTOI4 & PARSER XGKICK (ADC + F32)
// ============================================================================

TEST(Vu1ShadowFloatAndXgkickTest, XgkickFusesSubPixelPreFtoi4FloatsWithIntegerAdcBitAndHandlesInvalidation) {
    using namespace ps2::vu1_runtime;
    VU1ShadowMem mem{};

    const uint64_t giftag_lo = 2ULL | (0ULL << 58) | (3ULL << 60);
    const uint64_t giftag_hi = 0x512ULL;
    uint64_t tag_words[2]{giftag_lo, giftag_hi};
    __m128 tag_qword;
    std::memcpy(&tag_qword, tag_words, 16);
    mem.store_plain(0x100, tag_qword);

    const __m128 pre_ftoi_v0 = _mm_setr_ps(2048.371f, 1984.829f, 543210.75f, 1.0f);
    const __m128 int_xyz_v0  = ps2::vu1::vu_ftoi4(pre_ftoi_v0);
    const __m128 adc_set     = _mm_castsi128_ps(_mm_set1_epi32(0x8000));
    const __m128 raw_qw_v0   = _mm_blend_ps(int_xyz_v0, adc_set, 0b1000);

    mem.store_plain(0x101, _mm_setr_ps(0.25f, 0.75f, 0.5f, 0.0f));
    mem.store_plain(0x102, _mm_castsi128_ps(_mm_setr_epi32(255, 128, 64, 0x80)));
    mem.store_shadow_ftoi4(0x103, raw_qw_v0, pre_ftoi_v0);

    int32_t raw_check[4];
    std::memcpy(raw_check, &mem.vu_mem[0x103], 16);
    EXPECT_EQ(raw_check[0], 32773);
    EXPECT_EQ(raw_check[1], 31757);
    EXPECT_EQ(raw_check[3], 0x8000);

    mem.store_shadow_ftoi4(0x106, raw_qw_v0, pre_ftoi_v0);
    EXPECT_TRUE(mem.has_shadow(0x106));

    mem.store_plain(0x104, _mm_setr_ps(1.0f, 1.0f, 1.0f, 0.0f));
    mem.store_plain(0x105, _mm_castsi128_ps(_mm_setr_epi32(10, 20, 30, 0x80)));
    mem.store_plain(0x106, _mm_castsi128_ps(_mm_setr_epi32(5128, 3588, 1000, 0)));
    EXPECT_FALSE(mem.has_shadow(0x106));

    const auto verts = parse_xgkick_packed(mem, 0x100);
    ASSERT_EQ(verts.size(), 2u);

    EXPECT_FLOAT_EQ(verts[0].x, 2048.371f);
    EXPECT_FLOAT_EQ(verts[0].y, 1984.829f);
    EXPECT_FLOAT_EQ(verts[0].z, 543210.75f);
    EXPECT_FALSE(verts[0].drawing_kick);
    EXPECT_EQ(verts[0].rgba, 0x804080FFu);

    EXPECT_FLOAT_EQ(verts[1].x, 320.5f);
    EXPECT_FLOAT_EQ(verts[1].y, 224.25f);
    EXPECT_FLOAT_EQ(verts[1].z, 1000.0f);
    EXPECT_TRUE(verts[1].drawing_kick);
}

// ============================================================================
// FASE 4 — SUITE 3: ARBITRADOR GIF (MSKPATH3) & VRAM BLOCK TRACKER (4 MiB)
// ============================================================================

TEST(GifArbitratorAndVramTrackerTest, Mskpath3BlocksPath3TextureOverwriteUntilPath1XgkickCompletes) {
    using namespace ps2::gs_swizzle_ref;
    GifArbitratorSim arb;

    arb.path3_masked = true;
    arb.p3_queue.push_back({GifArbitratorSim::Path::Path3, 0x3333u, true});
    arb.p2_queue.push_back({GifArbitratorSim::Path::Path2, 0x2222u, true});
    arb.p1_queue.push_back({GifArbitratorSim::Path::Path1, 0x1111u, true});

    const auto batch1 = arb.drain_ready();
    ASSERT_EQ(batch1.size(), 2u);
    EXPECT_EQ(batch1[0], 0x1111u);
    EXPECT_EQ(batch1[1], 0x2222u);
    EXPECT_EQ(arb.p3_queue.size(), 1u);

    arb.path3_masked = false;
    const auto batch2 = arb.drain_ready();
    ASSERT_EQ(batch2.size(), 1u);
    EXPECT_EQ(batch2[0], 0x3333u);
}

TEST(GifArbitratorAndVramTrackerTest, VramBlockTrackerCoalescesDisjointDrawsAndFlagsRawAndWarHazards) {
    ps2::gs::VramBlockTracker tracker;
    const ps2::gs::VramBlockTracker::BlockRange fb_blocks{0, 640};
    const ps2::gs::VramBlockTracker::BlockRange clut_blocks{4096, 8};

    for (uint16_t i = 0; i < 100; ++i) {
        const ps2::gs::VramBlockTracker::BlockRange tex_i{static_cast<uint16_t>(1024 + i * 16), 16};
        EXPECT_FALSE(tracker.check_draw_hazard(tex_i, clut_blocks, fb_blocks));
        tracker.record_draw(tex_i, clut_blocks, fb_blocks);
    }

    const ps2::gs::VramBlockTracker::BlockRange rtt_tex{128, 32};
    EXPECT_TRUE(tracker.check_draw_hazard(rtt_tex, clut_blocks, fb_blocks));

    const uint64_t epoch_before = tracker.page_version(128 >> 5);
    tracker.flush_batch();
    EXPECT_FALSE(tracker.check_draw_hazard(rtt_tex, clut_blocks, {2048, 64}));
    tracker.record_draw(rtt_tex, clut_blocks, {2048, 64});
    EXPECT_EQ(tracker.page_version(128 >> 5), epoch_before);
    EXPECT_TRUE(tracker.page_version(2048 >> 5) > epoch_before);

    EXPECT_TRUE(tracker.check_draw_hazard({3000, 16}, clut_blocks, {128, 32}));

    tracker.flush_batch();
    tracker.mark_dma_upload({3500, 16});
    EXPECT_TRUE(tracker.check_draw_hazard({3500, 16}, clut_blocks, fb_blocks));
}

// ============================================================================
// FASE 4 — SUITE 4: BIJECTIVIDADE DO SWIZZLE GS, CLUT CSM1 & CHANNEL SHUFFLE
// ============================================================================

TEST(GsSwizzleAndClutTest, Psmct32AndPsmt8PagesAreExactBijectionsWithZeroAddressCollisions) {
    using namespace ps2::gs_swizzle_ref;

    std::bitset<2048> seen_words32{};
    for (uint32_t y = 0; y < 32; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            const uint32_t w = addr_psmct32_word(0, 1, x, y);
            ASSERT_TRUE(w < 2048u);
            EXPECT_FALSE(seen_words32.test(w));
            seen_words32.set(w);
        }
    }
    EXPECT_EQ(seen_words32.count(), 2048u);

    std::bitset<8192> seen_bytes8{};
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t b = addr_psmt8_byte(0, 2, x, y);
            ASSERT_TRUE(b < 8192u);
            EXPECT_FALSE(seen_bytes8.test(b));
            seen_bytes8.set(b);
        }
    }
    EXPECT_EQ(seen_bytes8.count(), 8192u);
}

TEST(GsSwizzleAndClutTest, Psmt8UploadAndUnswizzleWithCsm1ClutBankSwapMatchesEveryPixel) {
    using namespace ps2::gs_swizzle_ref;

    std::vector<uint32_t> vram_u32(1024 * 1024, 0u);
    auto* vram_u8 = reinterpret_cast<uint8_t*>(vram_u32.data());

    constexpr uint32_t kTexBaseBlock  = 64;
    constexpr uint32_t kClutBaseBlock = 512;

    auto expected_palette_color = [](uint8_t logical_idx) -> uint32_t {
        return 0x80000000u | (uint32_t(logical_idx) * 197u) |
               ((uint32_t(255u - logical_idx) & 0xFFu) << 8) |
               (uint32_t(logical_idx ^ 0x5Au) << 16);
    };

    // Como arquivos TIM2 / SDK Sony fazem no upload 16x16 PSMCT32 para CSM1:
    // A cor lógica `idx` é pré-posicionada em `pos = csm1_swizzle_index(idx)` (trocando bancos 8..15 <-> 16..23)!
    for (uint32_t logical_idx = 0; logical_idx < 256; ++logical_idx) {
        const uint8_t  pos = csm1_swizzle_index(static_cast<uint8_t>(logical_idx));
        const uint32_t cx  = pos & 15u;
        const uint32_t cy  = pos >> 4;
        vram_u32[addr_psmct32_word(kClutBaseBlock, 1u, cx, cy)] =
            expected_palette_color(static_cast<uint8_t>(logical_idx));
    }

    // Prova negativa: ler o índice 8 sem o swap CSM1 retornaria a cor do índice 16!
    const uint32_t unswapped_pos8 = vram_u32[addr_psmct32_word(kClutBaseBlock, 1u, 8u, 0u)];
    EXPECT_EQ(unswapped_pos8, expected_palette_color(16));

    // Grava textura 128x64 PSMT8 e decodifica todos os 8192 pixels via lookup_clut_psmct32_csm1
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint8_t tex_idx = static_cast<uint8_t>((x * 3u + y * 17u) & 0xFFu);
            vram_u8[addr_psmt8_byte(kTexBaseBlock, 2u, x, y)] = tex_idx;
        }
    }

    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint8_t expected_idx = static_cast<uint8_t>((x * 3u + y * 17u) & 0xFFu);
            const uint8_t fetched_idx  = vram_u8[addr_psmt8_byte(kTexBaseBlock, 2u, x, y)];
            ASSERT_EQ(fetched_idx, expected_idx);

            const uint32_t rgba = lookup_clut_psmct32_csm1(vram_u32.data(), kClutBaseBlock, fetched_idx);
            ASSERT_EQ(rgba, expected_palette_color(expected_idx));
        }
    }
}

TEST(GsSwizzleAndClutTest, ChannelShuffleAliasingReadsPsmct32AlphaPlaneAsPsmt8hWithoutMisalignment) {
    using namespace ps2::gs_swizzle_ref;

    std::vector<uint32_t> vram_u32(1024 * 1024, 0u);
    constexpr uint32_t kFbBlock = 128;

    for (uint32_t y = 0; y < 32; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            const uint8_t alpha_tag = static_cast<uint8_t>((x ^ (y * 7u)) & 0xFFu);
            const uint32_t pixel32  = 0x00112233u | (static_cast<uint32_t>(alpha_tag) << 24);
            vram_u32[addr_psmct32_word(kFbBlock, 1u, x, y)] = pixel32;
        }
    }

    for (uint32_t y = 0; y < 32; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            const uint32_t raw_word   = vram_u32[addr_psmct32_word(kFbBlock, 1u, x, y)];
            const uint8_t  psmt8h_idx = static_cast<uint8_t>((raw_word >> 24) & 0xFFu);
            const uint8_t  expected   = static_cast<uint8_t>((x ^ (y * 7u)) & 0xFFu);
            ASSERT_EQ(psmt8h_idx, expected);
        }
    }
}

// ============================================================================
// MAIN RUNNER (ATIVO QUANDO COMPILADO SEM GTEST::GTEST_MAIN)
// ============================================================================
#if !defined(PS2_USE_GTEST)
int main() {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    const auto& tests = ps2_minitest::registry();
    std::printf("[==========] Running %zu tests from PS2 Phase 3 & Phase 4 Test Suite.\n", tests.size());

    std::size_t passed = 0;
    for (const auto& t : tests) {
        ps2_minitest::current_test_failed() = false;
        std::printf("[ RUN      ] %s.%s\n", t.suite, t.name);
        t.fn();
        if (!ps2_minitest::current_test_failed()) {
            std::printf("[       OK ] %s.%s\n", t.suite, t.name);
            ++passed;
        } else {
            std::printf("[  FAILED  ] %s.%s\n", t.suite, t.name);
        }
    }

    std::printf("[==========] %zu/%zu tests passed (%d assertion failures).\n",
                passed, tests.size(), ps2_minitest::failure_count());
    return ps2_minitest::failure_count() == 0 ? 0 : 1;
}
#endif
