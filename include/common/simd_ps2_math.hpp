// include/common/simd_ps2_math.hpp
#pragma once

#include <immintrin.h>
#include <pmmintrin.h>
#include <xmmintrin.h>

#include <bit>
#include <cmath>
#include <cstdint>

namespace ps2::vu1 {

// Hard Invariant #2: ativa FTZ/DAZ (Flush-To-Zero / Denormals-Are-Zero) no MXCSR da thread
inline void init_thread_fp_mode() noexcept {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
}

// Sanitiza Inf -> +-FLT_MAX e NaN -> 0.0f preservando lanes finitos válidos
[[gnu::always_inline]] inline __m128 vu_clamp_finite(__m128 v) noexcept {
    const __m128 max_v   = _mm_set1_ps(3.402823466e+38f);
    const __m128 min_v   = _mm_set1_ps(-3.402823466e+38f);
    const __m128 not_nan = _mm_cmpord_ps(v, v);
    v = _mm_and_ps(v, not_nan);
    return _mm_min_ps(_mm_max_ps(v, min_v), max_v);
}

[[gnu::always_inline]] inline float vu_clamp_finite_scalar(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint32_t exp  = bits & 0x7F800000u;
    if (exp == 0x7F800000u) [[unlikely]] {
        if ((bits & 0x007FFFFFu) != 0u) {
            return 0.0f; // NaN -> 0.0f
        }
        return std::bit_cast<float>((bits & 0x80000000u) | 0x7F7FFFFFu); // +-Inf -> +-FLT_MAX
    }
    if (exp == 0u) [[unlikely]] {
        return std::bit_cast<float>(bits & 0x80000000u); // Denormal -> +-0.0f
    }
    return v;
}

// Operações FMAC sanitizadas com semântica não-IEEE 754 do PS2
[[gnu::always_inline]] inline __m128 vu_add(__m128 a, __m128 b) noexcept {
    return vu_clamp_finite(_mm_add_ps(vu_clamp_finite(a), vu_clamp_finite(b)));
}

[[gnu::always_inline]] inline __m128 vu_sub(__m128 a, __m128 b) noexcept {
    return vu_clamp_finite(_mm_sub_ps(vu_clamp_finite(a), vu_clamp_finite(b)));
}

[[gnu::always_inline]] inline __m128 vu_mul(__m128 a, __m128 b) noexcept {
    return vu_clamp_finite(_mm_mul_ps(vu_clamp_finite(a), vu_clamp_finite(b)));
}

[[gnu::always_inline]] inline __m128 vu_madd(__m128 acc, __m128 a, __m128 b) noexcept {
    return vu_clamp_finite(_mm_fmadd_ps(vu_clamp_finite(a), vu_clamp_finite(b), vu_clamp_finite(acc)));
}

[[gnu::always_inline]] inline __m128 vu_msub(__m128 acc, __m128 a, __m128 b) noexcept {
    return vu_clamp_finite(_mm_fnmadd_ps(vu_clamp_finite(a), vu_clamp_finite(b), vu_clamp_finite(acc)));
}

[[gnu::always_inline]] inline __m128 vu_abs(__m128 v) noexcept {
    const __m128 mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    return _mm_and_ps(v, mask);
}

// MAX/MIN no PS2 comparam por magnitude/sinal inteiro (sign-magnitude), nunca propagando NaN
[[gnu::always_inline]] inline __m128 vu_max(__m128 a, __m128 b) noexcept {
    return _mm_max_ps(vu_clamp_finite(a), vu_clamp_finite(b));
}

[[gnu::always_inline]] inline __m128 vu_min(__m128 a, __m128 b) noexcept {
    return _mm_min_ps(vu_clamp_finite(a), vu_clamp_finite(b));
}

// Divisão FDIV da VU1: zero/denormal no denominador ou overflow -> +-FLT_MAX com sinal XOR
[[gnu::always_inline]] inline float vu_div(float num, float den) noexcept {
    const uint32_t n_bits = std::bit_cast<uint32_t>(num);
    const uint32_t d_bits = std::bit_cast<uint32_t>(den);
    const uint32_t sign   = (n_bits ^ d_bits) & 0x80000000u;

    if ((d_bits & 0x7F800000u) == 0u) [[unlikely]] {
        return std::bit_cast<float>(sign | 0x7F7FFFFFu);
    }

    const float res       = num / den;
    const uint32_t r_bits = std::bit_cast<uint32_t>(res);
    if ((r_bits & 0x7F800000u) == 0x7F800000u) [[unlikely]] {
        return std::bit_cast<float>(sign | 0x7F7FFFFFu);
    }
    if ((r_bits & 0x7F800000u) == 0u) [[unlikely]] {
        return std::bit_cast<float>(sign);
    }
    return res;
}

// Raiz quadrada da VU1: usa |x| no hardware (sinal ignorado; negativo levanta flag I mas calcula sqrt(|x|))
[[gnu::always_inline]] inline float vu_sqrt(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x) & 0x7FFFFFFFu;
    if ((bits & 0x7F800000u) == 0u) [[unlikely]] {
        return 0.0f;
    }
    const float abs_x = std::bit_cast<float>(bits);
    return vu_clamp_finite_scalar(_mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(abs_x))));
}

// Recíproco da raiz quadrada da VU1: num / sqrt(|den|)
[[gnu::always_inline]] inline float vu_rsqrt(float num, float den) noexcept {
    const uint32_t n_bits = std::bit_cast<uint32_t>(num);
    const uint32_t d_bits = std::bit_cast<uint32_t>(den) & 0x7FFFFFFFu;
    const uint32_t sign   = n_bits & 0x80000000u;
    if ((d_bits & 0x7F800000u) == 0u) [[unlikely]] {
        return std::bit_cast<float>(sign | 0x7F7FFFFFu);
    }
    const float sq = vu_sqrt(std::bit_cast<float>(d_bits));
    return vu_div(num, sq);
}

// Hard Invariant #3: FTOI0/4/12/15 protegidos contra o bug 0x80000000 (Integer Indefinite) do x86
template <int ScaleBits>
[[gnu::always_inline]] inline __m128 vu_ftoi_scaled(__m128 v) noexcept {
    constexpr float kScale = static_cast<float>(1u << ScaleBits);
    const __m128 scaled = (ScaleBits == 0)
        ? vu_clamp_finite(v)
        : _mm_mul_ps(vu_clamp_finite(v), _mm_set1_ps(kScale));
    const __m128 min_i    = _mm_set1_ps(-2147483648.0f);
    const __m128 max_i    = _mm_set1_ps(2147483520.0f);
    const __m128 clamped  = _mm_max_ps(scaled, min_i);
    const __m128 ovf_mask = _mm_cmpge_ps(clamped, _mm_set1_ps(2147483648.0f));
    const __m128i conv    = _mm_cvttps_epi32(_mm_min_ps(clamped, max_i));
    const __m128i sat     = _mm_blendv_epi8(conv, _mm_set1_epi32(0x7FFFFFFF), _mm_castps_si128(ovf_mask));
    return _mm_castsi128_ps(sat);
}

[[gnu::always_inline]] inline __m128 vu_ftoi0(__m128 v)  noexcept { return vu_ftoi_scaled<0>(v); }
[[gnu::always_inline]] inline __m128 vu_ftoi4(__m128 v)  noexcept { return vu_ftoi_scaled<4>(v); }
[[gnu::always_inline]] inline __m128 vu_ftoi12(__m128 v) noexcept { return vu_ftoi_scaled<12>(v); }
[[gnu::always_inline]] inline __m128 vu_ftoi15(__m128 v) noexcept { return vu_ftoi_scaled<15>(v); }

template <int ScaleBits>
[[gnu::always_inline]] inline __m128 vu_itof_scaled(__m128 v) noexcept {
    constexpr float kInvScale = 1.0f / static_cast<float>(1u << ScaleBits);
    const __m128 flt = _mm_cvtepi32_ps(_mm_castps_si128(v));
    if constexpr (ScaleBits == 0) {
        return flt;
    } else {
        return _mm_mul_ps(flt, _mm_set1_ps(kInvScale));
    }
}

[[gnu::always_inline]] inline __m128 vu_itof0(__m128 v)  noexcept { return vu_itof_scaled<0>(v); }
[[gnu::always_inline]] inline __m128 vu_itof4(__m128 v)  noexcept { return vu_itof_scaled<4>(v); }
[[gnu::always_inline]] inline __m128 vu_itof12(__m128 v) noexcept { return vu_itof_scaled<12>(v); }
[[gnu::always_inline]] inline __m128 vu_itof15(__m128 v) noexcept { return vu_itof_scaled<15>(v); }

// CLIPw.xyz: compara X, Y, Z contra +-|W|, retornando 6 bits: [+X, -X, +Y, -Y, +Z, -Z]
[[gnu::always_inline]] inline uint32_t vu_clip_xyz_w(__m128 xyz_v, __m128 w_src) noexcept {
    const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 w_abs    = _mm_and_ps(_mm_shuffle_ps(w_src, w_src, _MM_SHUFFLE(3, 3, 3, 3)), abs_mask);
    const __m128 neg_w    = _mm_xor_ps(w_abs, _mm_set1_ps(-0.0f));

    const int pos_mask = _mm_movemask_ps(_mm_cmpgt_ps(xyz_v, w_abs));
    const int neg_mask = _mm_movemask_ps(_mm_cmplt_ps(xyz_v, neg_w));

    return static_cast<uint32_t>(
        ((pos_mask & 1) << 0) | ((neg_mask & 1) << 1) |
        ((pos_mask & 2) << 1) | ((neg_mask & 2) << 2) |
        ((pos_mask & 4) << 2) | ((neg_mask & 4) << 3)
    );
}

// Blend com máscara de escrita VU1 (bit0=X, bit1=Y, bit2=Z, bit3=W)
template <uint8_t Mask>
[[gnu::always_inline]] inline __m128 vu_blend_mask(__m128 dst, __m128 src) noexcept {
    static_assert(Mask <= 0xFu);
    if constexpr (Mask == 0u) {
        return dst;
    } else if constexpr (Mask == 0xFu) {
        return src;
    } else {
        return _mm_blend_ps(dst, src, Mask);
    }
}

// OPMULA: ACC.xyz = (fs.yzx * ft.zxy)
[[gnu::always_inline]] inline __m128 vu_opmula(__m128 fs, __m128 ft) noexcept {
    const __m128 a = _mm_shuffle_ps(fs, fs, _MM_SHUFFLE(3, 0, 2, 1)); // y, z, x, w
    const __m128 b = _mm_shuffle_ps(ft, ft, _MM_SHUFFLE(3, 1, 0, 2)); // z, x, y, w
    return vu_mul(a, b);
}

// OPMSUB: fd.xyz = ACC.xyz - (fs.yzx * ft.zxy) com proteção de cancelamento exato para FMAND
[[gnu::always_inline]] inline __m128 vu_opmsub(__m128 acc, __m128 fs, __m128 ft) noexcept {
    const __m128 a    = _mm_shuffle_ps(fs, fs, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 b    = _mm_shuffle_ps(ft, ft, _MM_SHUFFLE(3, 1, 0, 2));
    const __m128 prod = vu_mul(a, b);
    return vu_sub(acc, prod);
}

// MR32: rotaciona componentes para direita (X<=Y, Y<=Z, Z<=W, W<=X)
[[gnu::always_inline]] inline __m128 vu_mr32(__m128 fs) noexcept {
    return _mm_shuffle_ps(fs, fs, _MM_SHUFFLE(0, 3, 2, 1));
}

// Calcula flags MAC de 16 bits do hardware VU1:
// bits [3:0] = Z (w,z,y,x), [7:4] = S (w,z,y,x), [11:8] = U, [15:12] = O
[[gnu::always_inline]] inline uint16_t vu_compute_mac_flags(__m128 res, uint8_t write_mask) noexcept {
    const __m128i bits    = _mm_castps_si128(res);
    const __m128i abs_b   = _mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF));
    const __m128i is_zero = _mm_cmpeq_epi32(abs_b, _mm_setzero_si128());
    const int z_mask = _mm_movemask_ps(_mm_castsi128_ps(is_zero)) & write_mask;
    const int s_mask = _mm_movemask_ps(res) & write_mask;

    // No formato PS2 MAC, bit 0 = W, bit 1 = Z, bit 2 = Y, bit 3 = X (ordem reversa de lane x86)
    auto reverse4 = [](int m) noexcept -> uint16_t {
        return static_cast<uint16_t>(
            ((m & 1) << 3) | ((m & 2) << 1) | ((m & 4) >> 1) | ((m & 8) >> 3)
        );
    };
    return static_cast<uint16_t>(reverse4(z_mask) | (reverse4(s_mask) << 4));
}

// ============================================================================
// Caminho estrito PS2 VU1 usado exclusivamente pelos kernels AOT emitidos:
// - ScopedPs2Mxcsr: ativa FTZ + DAZ + ROUND_TOWARD_ZERO na entrada e restaura na saída
// - vu_aot_normalize: exp==0 -> +-0.0f, exp==0xFF (Inf/NaN) -> +-FLT_MAX (silício PS2)
// - mul + add separados (sem FMA fundido) para eliminar desvio de 1-2 ULP
// ============================================================================
struct ScopedPs2Mxcsr {
    unsigned int saved_csr = 0;
    unsigned int ps2_csr   = 0;

    ScopedPs2Mxcsr() noexcept : saved_csr(_mm_getcsr()) {
        ps2_csr = saved_csr | _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON;
        ps2_csr = (ps2_csr & ~_MM_ROUND_MASK) | _MM_ROUND_TOWARD_ZERO;
        _mm_setcsr(ps2_csr);
    }

    inline void suspend_for_host() const noexcept { _mm_setcsr(saved_csr); }
    inline void resume_ps2() const noexcept       { _mm_setcsr(ps2_csr); }

    ~ScopedPs2Mxcsr() noexcept {
        _mm_setcsr(saved_csr);
    }

    ScopedPs2Mxcsr(const ScopedPs2Mxcsr&) = delete;
    ScopedPs2Mxcsr& operator=(const ScopedPs2Mxcsr&) = delete;
};

[[gnu::always_inline]] inline __m128 vu_aot_normalize(__m128 v) noexcept {
    const __m128i bits    = _mm_castps_si128(v);
    const __m128i sign    = _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
    const __m128i exp     = _mm_and_si128(bits, _mm_set1_epi32(0x7F800000));
    const __m128i is_zero = _mm_cmpeq_epi32(exp, _mm_setzero_si128());
    const __m128i is_max  = _mm_cmpeq_epi32(exp, _mm_set1_epi32(0x7F800000));
    const __m128i max_val = _mm_or_si128(sign, _mm_set1_epi32(0x7F7FFFFF));
    __m128i res = _mm_blendv_epi8(bits, sign, is_zero);
    res         = _mm_blendv_epi8(res, max_val, is_max);
    return _mm_castsi128_ps(res);
}

[[gnu::always_inline]] inline float vu_aot_normalize_scalar(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint32_t exp  = bits & 0x7F800000u;
    if (exp == 0u) [[unlikely]] {
        return std::bit_cast<float>(bits & 0x80000000u);
    }
    if (exp == 0x7F800000u) [[unlikely]] {
        return std::bit_cast<float>((bits & 0x80000000u) | 0x7F7FFFFFu);
    }
    return v;
}

[[gnu::always_inline]] inline __m128 vu_aot_add(__m128 a, __m128 b) noexcept {
    return vu_aot_normalize(_mm_add_ps(vu_aot_normalize(a), vu_aot_normalize(b)));
}

[[gnu::always_inline]] inline __m128 vu_aot_sub(__m128 a, __m128 b) noexcept {
    return vu_aot_normalize(_mm_sub_ps(vu_aot_normalize(a), vu_aot_normalize(b)));
}

[[gnu::always_inline]] inline __m128 vu_aot_mul(__m128 a, __m128 b) noexcept {
    return vu_aot_normalize(_mm_mul_ps(vu_aot_normalize(a), vu_aot_normalize(b)));
}

[[gnu::always_inline]] inline __m128 vu_aot_abs(__m128 v) noexcept {
    return vu_abs(vu_aot_normalize(v));
}

template <int ScaleBits>
[[gnu::always_inline]] inline __m128 vu_aot_ftoi_scaled(__m128 v) noexcept {
    constexpr float kScale = static_cast<float>(1u << ScaleBits);
    const __m128 nv = vu_aot_normalize(v);
    const __m128 scaled = (ScaleBits == 0) ? nv : _mm_mul_ps(nv, _mm_set1_ps(kScale));
    const __m128 min_i    = _mm_set1_ps(-2147483648.0f);
    const __m128 max_i    = _mm_set1_ps(2147483520.0f);
    const __m128 clamped  = _mm_max_ps(scaled, min_i);
    const __m128 ovf_mask = _mm_cmpge_ps(clamped, _mm_set1_ps(2147483648.0f));
    const __m128i conv    = _mm_cvttps_epi32(_mm_min_ps(clamped, max_i));
    const __m128i sat     = _mm_blendv_epi8(conv, _mm_set1_epi32(0x7FFFFFFF), _mm_castps_si128(ovf_mask));
    return _mm_castsi128_ps(sat);
}

[[gnu::always_inline]] inline __m128 vu_aot_ftoi0(__m128 v)  noexcept { return vu_aot_ftoi_scaled<0>(v); }
[[gnu::always_inline]] inline __m128 vu_aot_ftoi4(__m128 v)  noexcept { return vu_aot_ftoi_scaled<4>(v); }
[[gnu::always_inline]] inline __m128 vu_aot_ftoi12(__m128 v) noexcept { return vu_aot_ftoi_scaled<12>(v); }
[[gnu::always_inline]] inline __m128 vu_aot_ftoi15(__m128 v) noexcept { return vu_aot_ftoi_scaled<15>(v); }

[[gnu::always_inline]] inline __m128 vu_aot_madd(__m128 acc, __m128 a, __m128 b) noexcept {
    const __m128 nacc  = vu_aot_normalize(acc);
    const __m128 na    = vu_aot_normalize(a);
    const __m128 nb    = vu_aot_normalize(b);
    const __m128 prod  = _mm_mul_ps(na, nb);
    const __m128 f_res = vu_aot_normalize(_mm_add_ps(nacc, prod));
    const __m128i pabs = _mm_and_si128(_mm_castps_si128(prod), _mm_set1_epi32(0x7FFFFFFF));
    const __m128i sat  = _mm_cmpeq_epi32(pabs, _mm_set1_epi32(0x7F7FFFFF));
    if (_mm_movemask_epi8(sat) != 0) [[unlikely]] {
#if defined(__AVX__)
        const __m256d d_prod = _mm256_mul_pd(_mm256_cvtps_pd(na), _mm256_cvtps_pd(nb));
        const __m128 d_res   = vu_aot_normalize(_mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(nacc), d_prod)));
#else
        alignas(16) float fa[4], fb[4], fc[4], fd[4];
        _mm_store_ps(fc, nacc); _mm_store_ps(fa, na); _mm_store_ps(fb, nb);
        for (int i = 0; i < 4; ++i) fd[i] = static_cast<float>(static_cast<double>(fc[i]) + static_cast<double>(fa[i]) * static_cast<double>(fb[i]));
        const __m128 d_res = vu_aot_normalize(_mm_load_ps(fd));
#endif
        return _mm_blendv_ps(f_res, d_res, _mm_castsi128_ps(sat));
    }
    return f_res;
}

[[gnu::always_inline]] inline __m128 vu_aot_msub(__m128 acc, __m128 a, __m128 b) noexcept {
    const __m128 nacc  = vu_aot_normalize(acc);
    const __m128 na    = vu_aot_normalize(a);
    const __m128 nb    = vu_aot_normalize(b);
    const __m128 prod  = _mm_mul_ps(na, nb);
    const __m128 f_res = vu_aot_normalize(_mm_sub_ps(nacc, prod));
    const __m128i pabs = _mm_and_si128(_mm_castps_si128(prod), _mm_set1_epi32(0x7FFFFFFF));
    const __m128i sat  = _mm_cmpeq_epi32(pabs, _mm_set1_epi32(0x7F7FFFFF));
    if (_mm_movemask_epi8(sat) != 0) [[unlikely]] {
#if defined(__AVX__)
        const __m256d d_prod = _mm256_mul_pd(_mm256_cvtps_pd(na), _mm256_cvtps_pd(nb));
        const __m128 d_res   = vu_aot_normalize(_mm256_cvtpd_ps(_mm256_sub_pd(_mm256_cvtps_pd(nacc), d_prod)));
#else
        alignas(16) float fa[4], fb[4], fc[4], fd[4];
        _mm_store_ps(fc, nacc); _mm_store_ps(fa, na); _mm_store_ps(fb, nb);
        for (int i = 0; i < 4; ++i) fd[i] = static_cast<float>(static_cast<double>(fc[i]) - static_cast<double>(fa[i]) * static_cast<double>(fb[i]));
        const __m128 d_res = vu_aot_normalize(_mm_load_ps(fd));
#endif
        return _mm_blendv_ps(f_res, d_res, _mm_castsi128_ps(sat));
    }
    return f_res;
}

[[gnu::always_inline]] inline __m128 vu_aot_max(__m128 a, __m128 b) noexcept {
    return _mm_max_ps(vu_aot_normalize(a), vu_aot_normalize(b));
}

[[gnu::always_inline]] inline __m128 vu_aot_min(__m128 a, __m128 b) noexcept {
    return _mm_min_ps(vu_aot_normalize(a), vu_aot_normalize(b));
}

[[gnu::always_inline]] inline __m128 vu_aot_opmula(__m128 fs, __m128 ft) noexcept {
    const __m128 a = _mm_shuffle_ps(fs, fs, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 b = _mm_shuffle_ps(ft, ft, _MM_SHUFFLE(3, 1, 0, 2));
    return vu_aot_mul(a, b);
}

[[gnu::always_inline]] inline __m128 vu_aot_opmsub(__m128 acc, __m128 fs, __m128 ft) noexcept {
    // Matches VU1Interpreter (ps2_vu1_core.cpp:399) and VU1Jit (ps2_vu1_jit.cpp:730):
    // binary64 exact product subtraction under RZ so backface-cull MAC flags match bit-for-bit.
    const __m128 a = _mm_shuffle_ps(fs, fs, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 b = _mm_shuffle_ps(ft, ft, _MM_SHUFFLE(3, 1, 0, 2));
#if defined(__AVX__)
    const __m256d d_acc = _mm256_cvtps_pd(vu_aot_normalize(acc));
    const __m256d d_a   = _mm256_cvtps_pd(vu_aot_normalize(a));
    const __m256d d_b   = _mm256_cvtps_pd(vu_aot_normalize(b));
    return vu_aot_normalize(_mm256_cvtpd_ps(_mm256_sub_pd(d_acc, _mm256_mul_pd(d_a, d_b))));
#else
    alignas(16) float fa[4], fb[4], fc[4], fd[4];
    _mm_store_ps(fc, vu_aot_normalize(acc));
    _mm_store_ps(fa, vu_aot_normalize(a));
    _mm_store_ps(fb, vu_aot_normalize(b));
    for (int i = 0; i < 4; ++i) fd[i] = static_cast<float>(static_cast<double>(fc[i]) - static_cast<double>(fa[i]) * static_cast<double>(fb[i]));
    return vu_aot_normalize(_mm_load_ps(fd));
#endif
}

[[gnu::always_inline]] inline float vu_aot_div(float num, float den) noexcept {
    return vu_div(vu_aot_normalize_scalar(num), vu_aot_normalize_scalar(den));
}

[[gnu::always_inline]] inline float vu_aot_sqrt(float x) noexcept {
    return vu_sqrt(vu_aot_normalize_scalar(x));
}

[[gnu::always_inline]] inline float vu_aot_rsqrt(float num, float den) noexcept {
    return vu_rsqrt(vu_aot_normalize_scalar(num), vu_aot_normalize_scalar(den));
}

[[gnu::always_inline]] inline uint16_t vu_aot_compute_mac_flags(
    __m128 res, uint8_t write_mask, uint16_t& out_status6) noexcept
{
    const __m128i bits    = _mm_castps_si128(res);
    const __m128i abs_b   = _mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF));
    const __m128i is_zero = _mm_cmpeq_epi32(abs_b, _mm_setzero_si128());
    const __m128i is_ovf  = _mm_cmpeq_epi32(abs_b, _mm_set1_epi32(0x7F7FFFFF));
    const int z_mask = _mm_movemask_ps(_mm_castsi128_ps(is_zero)) & write_mask;
    const int s_mask = _mm_movemask_ps(res) & write_mask;
    const int o_mask = _mm_movemask_ps(_mm_castsi128_ps(is_ovf)) & write_mask;

    auto reverse4 = [](int m) noexcept -> uint16_t {
        return static_cast<uint16_t>(
            ((m & 1) << 3) | ((m & 2) << 1) | ((m & 4) >> 1) | ((m & 8) >> 3)
        );
    };
    const uint16_t mac = static_cast<uint16_t>(
        reverse4(z_mask) | (reverse4(s_mask) << 4) | (reverse4(o_mask) << 12)
    );
    uint16_t st = 0u;
    if (z_mask != 0) st |= 0x1u; // Z
    if (s_mask != 0) st |= 0x2u; // S
    if (o_mask != 0) st |= 0x8u; // O
    out_status6 = st;
    return mac;
}

// CLIPw.xyz exato de silício PS2 (comparação sign-magnitude inteira, w==0 -> limit=0x007FFFFF)
[[gnu::always_inline]] inline uint32_t vu_aot_clip_xyz_w(__m128 xyz_v, __m128 w_src) noexcept {
    alignas(16) uint32_t v[4], w[4];
    _mm_store_ps(reinterpret_cast<float*>(v), xyz_v);
    _mm_store_ps(reinterpret_cast<float*>(w), w_src);
    const uint32_t wb = w[3];
    const int32_t limit = ((wb & 0x7F800000u) != 0u)
        ? static_cast<int32_t>(wb & 0x7FFFFFFFu)
        : 0x007FFFFF;
    auto exceeds = [limit](uint32_t bits, uint32_t sign_mask) noexcept -> bool {
        return static_cast<int32_t>(bits ^ sign_mask) > limit;
    };
    uint32_t flags = 0u;
    if (exceeds(v[0], 0x00000000u)) flags |= 0x01u;
    if (exceeds(v[0], 0x80000000u)) flags |= 0x02u;
    if (exceeds(v[1], 0x00000000u)) flags |= 0x04u;
    if (exceeds(v[1], 0x80000000u)) flags |= 0x08u;
    if (exceeds(v[2], 0x00000000u)) flags |= 0x10u;
    if (exceeds(v[2], 0x80000000u)) flags |= 0x20u;
    return flags;
}

} // namespace ps2::vu1
