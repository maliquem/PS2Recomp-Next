// tests/ps2_vu1_aot_strict_tests.cpp
// Testes de regressão da Etapa 1: FlagPipe4, ScopedPs2Mxcsr, clamp ±FLT_MAX,
// OPMSUB (cancelamento exato e overflow), isolamento por lane em MADD/MSUB e CLIP inteiro PS2.

#if defined(__clang__) || defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "common/simd_ps2_math.hpp"
#include "vif_vu1/vu1_context.hpp"
#include "vu1_cycle_sim.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK_TRUE(cond)                                                                      \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
            ++g_fails;                                                                        \
        }                                                                                     \
    } while (0)

#define CHECK_EQ(a, b)                                                                        \
    do {                                                                                      \
        const auto _va = (a);                                                                 \
        const auto _vb = (b);                                                                 \
        if (_va != _vb) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (0x%llx) != %s (0x%llx)\n",                \
                         __FILE__, __LINE__, #a, static_cast<unsigned long long>(_va),        \
                         #b, static_cast<unsigned long long>(_vb));                           \
            ++g_fails;                                                                        \
        }                                                                                     \
    } while (0)

void test_scoped_mxcsr() {
    const unsigned int orig = _mm_getcsr();
    {
        ps2::vu1::ScopedPs2Mxcsr guard;
        const unsigned int active = _mm_getcsr();
        CHECK_EQ(active & _MM_ROUND_MASK, static_cast<unsigned int>(_MM_ROUND_TOWARD_ZERO));
        CHECK_TRUE((active & _MM_FLUSH_ZERO_ON) != 0u);
        CHECK_TRUE((active & _MM_DENORMALS_ZERO_ON) != 0u);

        guard.suspend_for_host();
        CHECK_EQ(_mm_getcsr(), orig);
        guard.resume_ps2();
        CHECK_EQ(_mm_getcsr() & _MM_ROUND_MASK, static_cast<unsigned int>(_MM_ROUND_TOWARD_ZERO));
    }
    CHECK_EQ(_mm_getcsr(), orig);
}

void test_aot_normalize_and_ftoi() {
    const float pos_inf  = std::numeric_limits<float>::infinity();
    const float neg_inf  = -std::numeric_limits<float>::infinity();
    const float pos_qnan = std::bit_cast<float>(0x7FC01234u);
    const float neg_qnan = std::bit_cast<float>(0xFFC01234u);
    const __m128 v = _mm_setr_ps(pos_inf, neg_inf, pos_qnan, neg_qnan);
    alignas(16) uint32_t out[4];
    _mm_store_ps(reinterpret_cast<float*>(out), ps2::vu1::vu_aot_normalize(v));
    CHECK_EQ(out[0], 0x7F7FFFFFu);
    CHECK_EQ(out[1], 0xFF7FFFFFu);
    CHECK_EQ(out[2], 0x7F7FFFFFu);
    CHECK_EQ(out[3], 0xFF7FFFFFu);

    // Denormal -> +-0.0f preservando sinal
    const __m128 den = _mm_setr_ps(std::bit_cast<float>(0x00000010u),
                                   std::bit_cast<float>(0x80000010u), 1.5f, -2.5f);
    _mm_store_ps(reinterpret_cast<float*>(out), ps2::vu1::vu_aot_normalize(den));
    CHECK_EQ(out[0], 0x00000000u);
    CHECK_EQ(out[1], 0x80000000u);
    CHECK_EQ(out[2], std::bit_cast<uint32_t>(1.5f));
    CHECK_EQ(out[3], std::bit_cast<uint32_t>(-2.5f));

    // vu_aot_ftoi0 em NaN positivo (exp=0xFF -> +FLT_MAX -> 0x7FFFFFFF)
    const __m128i fi = _mm_castps_si128(ps2::vu1::vu_aot_ftoi0(_mm_set1_ps(pos_qnan)));
    CHECK_EQ(static_cast<uint32_t>(_mm_cvtsi128_si32(fi)), 0x7FFFFFFFu);
}

void test_opmsub_cancellation_and_overflow() {
    ps2::vu1::ScopedPs2Mxcsr guard;

    // 1) Cancelamento exato representável: vf1 == vf2 == (1.5, 2.5, 0, 1) -> Z = +0.0f (S_z=0, Z_z=1)
    const __m128 ve1 = _mm_setr_ps(1.5f, 2.5f, 0.0f, 1.0f);
    const __m128 ve2 = _mm_setr_ps(1.5f, 2.5f, 0.0f, 1.0f);
    const __m128 acc_e = ps2::vu1::vu_aot_opmula(ve1, ve2);
    const __m128 res_e = ps2::vu1::vu_aot_opmsub(acc_e, ve2, ve1);
    uint16_t st6 = 0u;
    const uint16_t mac_e = ps2::vu1::vu_aot_compute_mac_flags(res_e, 7u, st6);
    alignas(16) uint32_t bits[4];
    _mm_store_ps(reinterpret_cast<float*>(bits), res_e);
    CHECK_EQ(bits[2], 0x00000000u);     // +0.0f
    CHECK_EQ(mac_e & 0x0020u, 0u);      // S_z == 0
    CHECK_EQ(mac_e & 0x0002u, 0x0002u); // Z_z == 1

    // 2) Produto estendido em binary64 (compatível com VU1Interpreter/VU1Jit do PS2Recomp):
    //    vf1 == vf2 == (1 + 2^-23) -> acc truncado RZ - produto exato = -2^-46 (S_z=1)
    const float u = std::bit_cast<float>(0x3F800001u); // 1 + 2^-23
    const __m128 vf1 = _mm_setr_ps(u, u, 0.0f, 1.0f);
    const __m128 vf2 = _mm_setr_ps(u, u, 0.0f, 1.0f);
    const __m128 acc = ps2::vu1::vu_aot_opmula(vf1, vf2);
    const __m128 res = ps2::vu1::vu_aot_opmsub(acc, vf2, vf1);
    const uint16_t mac = ps2::vu1::vu_aot_compute_mac_flags(res, 7u, st6);
    _mm_store_ps(reinterpret_cast<float*>(bits), res);
    CHECK_TRUE((bits[2] & 0x80000000u) != 0u); // -2^-46 (sinal negativo)
    CHECK_EQ(mac & 0x0020u, 0x0020u);          // S_z == 1

    // 3) Overflow no produto: acc.z = +FLT_MAX, vf2.x*vf1.y = 1e25*1e25 -> -FLT_MAX (S_z=1, Z_z=0)
    const __m128 big_acc = _mm_setr_ps(0.0f, 0.0f, 3.402823466e+38f, 0.0f);
    const __m128 a_ovf   = _mm_setr_ps(1.0e25f, 0.0f, 0.0f, 0.0f);
    const __m128 b_ovf   = _mm_setr_ps(0.0f, 1.0e25f, 0.0f, 0.0f);
    const __m128 ovf_res = ps2::vu1::vu_aot_opmsub(big_acc, a_ovf, b_ovf);
    const uint16_t mac_ovf = ps2::vu1::vu_aot_compute_mac_flags(ovf_res, 7u, st6);
    _mm_store_ps(reinterpret_cast<float*>(bits), ovf_res);
    CHECK_EQ(bits[2], 0xFF7FFFFFu);       // -FLT_MAX
    CHECK_EQ(mac_ovf & 0x0020u, 0x0020u); // S_z == 1
    CHECK_EQ(mac_ovf & 0x0002u, 0u);      // Z_z == 0
    CHECK_TRUE((st6 & 0x8u) != 0u);       // O flag ativo
}

void test_madd_per_lane_isolation() {
    ps2::vu1::ScopedPs2Mxcsr guard;
    // Lane 0 estoura produto (1e25*1e25), lanes 1..3 são normais: não podem sofrer drift de FMA/double!
    const float u = std::bit_cast<float>(0x3F800001u);
    const __m128 acc = _mm_setr_ps(-3.402823466e+38f, -1.0f, 10.0f, 2.0f);
    const __m128 a   = _mm_setr_ps(1.0e25f, u, 3.0f, 4.0f);
    const __m128 b   = _mm_setr_ps(1.0e25f, u, 5.0f, 6.0f);
    const __m128 mixed = ps2::vu1::vu_aot_madd(acc, a, b);
    const __m128 ref   = ps2::vu1::vu_aot_add(acc, ps2::vu1::vu_aot_mul(a, b));
    alignas(16) uint32_t mb[4], rb[4];
    _mm_store_ps(reinterpret_cast<float*>(mb), mixed);
    _mm_store_ps(reinterpret_cast<float*>(rb), ref);
    CHECK_EQ(mb[0], 0x7F7FFFFFu); // lane 0 overflow -> +FLT_MAX
    CHECK_EQ(mb[1], rb[1]);       // lane 1..3 idênticas ao float32 RZ puro
    CHECK_EQ(mb[2], rb[2]);
    CHECK_EQ(mb[3], rb[3]);
}

void test_integer_clip() {
    // w == 0.0 -> limit = 0x007FFFFF; x = +1.0 -> +X fora; y = -1.0 -> -Y fora; z = 0.0 -> dentro
    const __m128 xyz = _mm_setr_ps(1.0f, -1.0f, 0.0f, 0.0f);
    const __m128 w0  = _mm_setr_ps(0.0f, 0.0f, 0.0f, 0.0f);
    CHECK_EQ(ps2::vu1::vu_aot_clip_xyz_w(xyz, w0), 0x01u | 0x08u);

    // NaN positivo em X (0x7FC00000 > limit 1.0f) -> +X fora
    const __m128 nan_x = _mm_setr_ps(std::bit_cast<float>(0x7FC00000u), 0.5f, -0.5f, 1.0f);
    CHECK_EQ(ps2::vu1::vu_aot_clip_xyz_w(nan_x, nan_x), 0x01u);
}

void test_flag_pipe4_latency_and_status_bits() {
    ps2::vu1::FlagPipe4 pipe{};
    uint16_t mac = 0u;
    uint16_t status = 0x0030u; // I=1, D=1 pré-existentes devem ser preservados!
    uint32_t clip = 0x000001u;
    pipe.reset(clip);

    // Ciclo 1: FMAC escreve mac=0x0020, status live=0x2 (S), pronto no ciclo 5
    pipe.push_mac(1u, 0x0020u, 0x2u, true, mac, status, clip);
    // Ciclo 2: FMAC escreve mac=0x0002, status live=0x1 (Z), pronto no ciclo 6
    pipe.push_mac(2u, 0x0002u, 0x1u, true, mac, status, clip);
    // Ciclo 2: CLIP escreve 0x15, pronto no ciclo 6
    pipe.push_clip(2u, 0x15u, mac, status, clip);

    // Ciclo 4: nada maduro ainda
    pipe.retire(4u, mac, status, clip);
    CHECK_EQ(mac, 0u);
    CHECK_EQ(status, 0x0030u);
    CHECK_EQ(clip, 0x000001u);

    // Ciclo 5: somente o FMAC do ciclo 1 matura; I/D (0x30) preservados!
    pipe.retire(5u, mac, status, clip);
    CHECK_EQ(mac, 0x0020u);
    CHECK_EQ(status, 0x00B2u); // 0x30 (I/D) | 0x02 (live S) | 0x80 (sticky S)
    CHECK_EQ(clip, 0x000001u);

    // Ciclo 6: FMAC ciclo 2 + CLIP ciclo 2 maturam
    pipe.retire(6u, mac, status, clip);
    CHECK_EQ(mac, 0x0002u);
    CHECK_EQ(status, 0x00F1u); // 0x30 (I/D) | 0x01 (live Z) | 0xC0 (sticky S|Z)
    CHECK_EQ(clip, 0x000055u); // (0x1 << 6) | 0x15

    // Ciclo 7: FMAC | FSSET no mesmo ciclo: writes_status=false preserva STATUS[3:0]
    pipe.push_mac(7u, 0x0080u, 0x2u, false, mac, status, clip);
    pipe.push_fsset(7u, 0x0000u, mac, status, clip);
    pipe.retire(11u, mac, status, clip);
    CHECK_EQ(mac, 0x0080u);
    CHECK_EQ(status, 0x0031u); // sticky zerado por FSSET, live [5:0] (0x31) preservado!
}

void test_cycle_sim_excludes_non_mac_upper_ops() {
    using namespace ps2::vu1_aot;
    std::vector<IrVliwPair> bb(6);
    bb[0].upper_op = UpperOp::Fmac;   bb[0].u_dst = 1; bb[0].u_write_mask = 0xFu; // cyc 0 -> ready 4
    bb[1].upper_op = UpperOp::Ftoi4;  bb[1].u_dst = 2; bb[1].u_write_mask = 0xFu; // NÃO escreve MAC!
    bb[5].lower_op = LowerOp::Fmand;  bb[5].l_vi_dst = 3; bb[5].l_vi_src0 = 4;    // cyc 5 -> lê bb[0], não bb[1]
    analyze_basic_block_pipelines(bb);
    CHECK_EQ(bb[5].resolved_mac_src_ir, 0);
    CHECK_TRUE(bb[0].needs_mac_flag);
    CHECK_TRUE(!bb[1].needs_mac_flag);
}

} // namespace

int main() {
    test_scoped_mxcsr();
    test_aot_normalize_and_ftoi();
    test_opmsub_cancellation_and_overflow();
    test_madd_per_lane_isolation();
    test_integer_clip();
    test_flag_pipe4_latency_and_status_bits();
    test_cycle_sim_excludes_non_mac_upper_ops();

    if (g_fails != 0) {
        std::fprintf(stderr, "ps2_vu1_aot_strict_tests FAILED (%d errors)\n", g_fails);
        return 1;
    }
    std::printf("ps2_vu1_aot_strict_tests PASSED (7/7)\n");
    return 0;
}
