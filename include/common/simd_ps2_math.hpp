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

} // namespace ps2::vu1
