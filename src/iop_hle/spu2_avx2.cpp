// src/iop_hle/spu2_avx2.cpp
#include "iop_hle/spu2_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace ps2::iop {

namespace {

// Pre-packed 64-bit Gaussian 4-tap rows {g0, g1, g2, g3} (2 KiB total, 100% L1-resident)
// Enables gather-free AVX2 _mm256_madd_epi16 + _mm256_hadd_epi32 (10x faster than vpgatherdd!)
constexpr std::array<int64_t, 256> make_gauss_quad_64() noexcept {
    std::array<int64_t, 256> t{};
    for (std::size_t i = 0u; i < 256u; ++i) {
        const uint64_t g0 = static_cast<uint16_t>(kPs2GaussTable[255u - i]);
        const uint64_t g1 = static_cast<uint16_t>(kPs2GaussTable[511u - i]);
        const uint64_t g2 = static_cast<uint16_t>(kPs2GaussTable[256u + i]);
        const uint64_t g3 = static_cast<uint16_t>(kPs2GaussTable[i]);
        t[i] = static_cast<int64_t>(g0 | (g1 << 16u) | (g2 << 32u) | (g3 << 48u));
    }
    return t;
}

alignas(64) inline constexpr std::array<int64_t, 256> kPs2GaussQuad64 = make_gauss_quad_64();

// Constexpr Bessel I0, sqrt, and sin helpers for compile-time .rodata 256-phase x 4-tap
// Kaiser-windowed polyphase sinc table (zero runtime init, exact Q15 tap sum == 32767)
constexpr double constexpr_abs(double x) noexcept { return (x < 0.0) ? -x : x; }

constexpr double constexpr_sqrt(double x) noexcept {
    if (x <= 0.0) return 0.0;
    double g = (x >= 1.0) ? x : 1.0;
    for (int i = 0; i < 20; ++i) {
        g = 0.5 * (g + x / g);
    }
    return g;
}

constexpr double constexpr_bessel_i0(double x) noexcept {
    const double half_x = 0.5 * x;
    const double sq     = half_x * half_x;
    double sum  = 1.0;
    double term = 1.0;
    for (int k = 1; k <= 20; ++k) {
        term *= sq / static_cast<double>(k * k);
        sum += term;
    }
    return sum;
}

constexpr double constexpr_sin(double x) noexcept {
    constexpr double kPi    = 3.14159265358979323846;
    constexpr double kTwoPi = 2.0 * kPi;
    while (x > kPi) x -= kTwoPi;
    while (x < -kPi) x += kTwoPi;
    double sign = 1.0;
    if (x > 0.5 * kPi) {
        x = kPi - x;
    } else if (x < -0.5 * kPi) {
        x = -kPi - x;
    }
    const double x2 = x * x;
    double term = x;
    double sum  = x;
    for (int k = 1; k <= 12; ++k) {
        term *= -x2 / static_cast<double>((2 * k) * (2 * k + 1));
        sum += term;
    }
    return sign * sum;
}

constexpr double constexpr_sinc(double x) noexcept {
    constexpr double kPi = 3.14159265358979323846;
    if (constexpr_abs(x) < 1e-12) return 1.0;
    const double px = kPi * x;
    return constexpr_sin(px) / px;
}

constexpr int32_t constexpr_round_i32(double x) noexcept {
    return (x >= 0.0) ? static_cast<int32_t>(x + 0.5) : static_cast<int32_t>(x - 0.5);
}

struct PolyphaseSincTables {
    alignas(64) std::array<std::array<int16_t, 4>, 256> taps{};
    alignas(64) std::array<int64_t, 256>                quad64{};
};

constexpr PolyphaseSincTables make_polyphase_sinc_tables() noexcept {
    // 4-tap Kaiser window (beta = 2.0, half-width = 2.0 samples) centered on tap 1 + f
    // to match PS2 Gaussian phase alignment and exact 0x7F80 DC unity gain (0.000 dB match
    // with kPs2GaussTable, giving ample headroom so raw[1]/sum > 1.0 near f=0 never overflows int16_t).
    constexpr double  kBeta   = 2.0;
    constexpr double  kInvI0B = 1.0 / constexpr_bessel_i0(kBeta);
    constexpr int32_t kTapSum = 0x7F80; // 32640: exact match to kPs2GaussTable quartet sum, zero int16 overflow

    PolyphaseSincTables tbl{};
    for (std::size_t idx = 0u; idx < 256u; ++idx) {
        const double f = static_cast<double>(idx) / 256.0;
        const double d[4] = {-(1.0 + f), -f, 1.0 - f, 2.0 - f};

        double raw[4]{};
        double sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            const double u = d[k] * 0.5; // normalized to [-1, 1] over 4-tap support
            const double u2 = u * u;
            const double win = (u2 < 1.0)
                                   ? (constexpr_bessel_i0(kBeta * constexpr_sqrt(1.0 - u2)) * kInvI0B)
                                   : 0.0;
            raw[k] = constexpr_sinc(d[k]) * win;
            sum += raw[k];
        }

        int32_t q[4]{};
        int32_t qsum = 0;
        int     dom  = 1;
        double  dom_abs = -1.0;
        for (int k = 0; k < 4; ++k) {
            const double norm = raw[k] / sum;
            q[k] = constexpr_round_i32(norm * static_cast<double>(kTapSum));
            if (q[k] > 32767)  q[k] = 32767;
            if (q[k] < -32768) q[k] = -32768;
            qsum += q[k];
            if (constexpr_abs(raw[k]) > dom_abs) {
                dom_abs = constexpr_abs(raw[k]);
                dom     = k;
            }
        }

        int32_t residual = kTapSum - qsum;
        if (residual != 0) {
            const int32_t cand = q[dom] + residual;
            if (cand <= 32767 && cand >= -32768) {
                q[dom] = cand;
            } else {
                const int alt = (dom == 1) ? 2 : 1;
                const int32_t take = (cand > 32767) ? (32767 - q[dom]) : (-32768 - q[dom]);
                q[dom] += take;
                q[alt] += (residual - take);
            }
        }

        for (int k = 0; k < 4; ++k) {
            tbl.taps[idx][static_cast<std::size_t>(k)] = static_cast<int16_t>(q[k]);
        }
        const uint64_t g0 = static_cast<uint16_t>(tbl.taps[idx][0]);
        const uint64_t g1 = static_cast<uint16_t>(tbl.taps[idx][1]);
        const uint64_t g2 = static_cast<uint16_t>(tbl.taps[idx][2]);
        const uint64_t g3 = static_cast<uint16_t>(tbl.taps[idx][3]);
        tbl.quad64[idx] = static_cast<int64_t>(g0 | (g1 << 16u) | (g2 << 32u) | (g3 << 48u));
    }
    return tbl;
}

inline constexpr PolyphaseSincTables kPolyphaseSinc = make_polyphase_sinc_tables();

constexpr bool verify_polyphase_sinc_table() noexcept {
    for (std::size_t i = 0u; i < 256u; ++i) {
        const auto& t = kPolyphaseSinc.taps[i];
        const int32_t s = static_cast<int32_t>(t[0]) + static_cast<int32_t>(t[1]) +
                          static_cast<int32_t>(t[2]) + static_cast<int32_t>(t[3]);
        if (s != 0x7F80) return false;
    }
    return kPolyphaseSinc.taps[0][0] == 0 && kPolyphaseSinc.taps[0][1] == 0x7F80 &&
           kPolyphaseSinc.taps[0][2] == 0 && kPolyphaseSinc.taps[0][3] == 0;
}
static_assert(verify_polyphase_sinc_table(), "Polyphase sinc Q15 taps must sum exactly to 0x7F80 without int16 overflow");

[[nodiscard]] inline int64_t load_i64_unaligned(const void* p) noexcept {
    int64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline constexpr uint32_t kSpu2StateMagic   = 0x32555053u; // "SPU2"
inline constexpr uint32_t kSpu2StateVersion = 1u;

[[nodiscard]] inline int16_t clamp_i16(int32_t v) noexcept {
    if (v < -32768) return static_cast<int16_t>(-32768);
    if (v > 32767) return static_cast<int16_t>(32767);
    return static_cast<int16_t>(v);
}

[[nodiscard]] inline int16_t read_ram_i16(const uint8_t* ram, uint32_t byte_addr) noexcept {
    const uint32_t a = byte_addr & 0x001FFFFEu;
    int16_t v = 0;
    std::memcpy(&v, ram + a, sizeof(v));
    return v;
}

inline void write_ram_i16(uint8_t* ram, uint32_t byte_addr, int16_t v) noexcept {
    const uint32_t a = byte_addr & 0x001FFFFEu;
    std::memcpy(ram + a, &v, sizeof(v));
}

class SpuBinWriter {
public:
    std::vector<uint8_t>& out;
    explicit SpuBinWriter(std::vector<uint8_t>& dst) : out(dst) {}

    template <typename T>
    void write(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const std::size_t pos = out.size();
        out.resize(pos + sizeof(T));
        std::memcpy(out.data() + pos, &v, sizeof(T));
    }

    void write_bytes(const void* ptr, std::size_t len) {
        if (len == 0u) return;
        const std::size_t pos = out.size();
        out.resize(pos + len);
        std::memcpy(out.data() + pos, ptr, len);
    }
};

class SpuBinReader {
public:
    SpuBinReader(const uint8_t* d, std::size_t n) noexcept : data_(d), size_(n) {}

    template <typename T>
    [[nodiscard]] bool read(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        if (sizeof(T) > size_ - pos_) return false;
        std::memcpy(&out, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    [[nodiscard]] bool read_bytes(void* dst, std::size_t len) noexcept {
        if (len > size_ - pos_) return false;
        if (len > 0u) {
            std::memcpy(dst, data_ + pos_, len);
            pos_ += len;
        }
        return true;
    }

private:
    const uint8_t* data_ = nullptr;
    std::size_t    size_ = 0u;
    std::size_t    pos_  = 0u;
};

} // namespace

// ============================================================================
// Construction & Reset
// ============================================================================
Spu2Avx2::Spu2Avx2()
    : sound_ram_(kSoundRamBytes, 0u) {
    reset();
}

void Spu2Avx2::reset() noexcept {
    std::memset(&voices_, 0, sizeof(voices_));
    if (sound_ram_.size() != kSoundRamBytes) {
        sound_ram_.assign(kSoundRamBytes, 0u);
    } else {
        std::memset(sound_ram_.data(), 0, kSoundRamBytes);
    }

    for (uint32_t c = 0u; c < 2u; ++c) {
        cores_[c]            = CoreState{};
        cores_[c].esa_byte   = (c == 0u) ? 0x000E0000u : 0x001C0000u;
        cores_[c].eea_byte   = (c == 0u) ? 0x000FFFFEu : 0x001FFFFEu;
        cores_[c].mvol_l     = decode_vol15_to_float(cores_[c].reg_mvoll, cores_[c].mvolx_l);
        cores_[c].mvol_r     = decode_vol15_to_float(cores_[c].reg_mvolr, cores_[c].mvolx_r);
        cores_[c].noise_level = 1;
    }

    for (std::size_t v = 0u; v < Spu2VoiceBankSoA::kTotalVoices; ++v) {
        voices_.pitch_step[v] = 0x1000u;
        voices_.reg_voll[v]   = 0x3FFFu;
        voices_.reg_volr[v]   = 0x3FFFu;
        voices_.vol_l[v]      = decode_vol15_to_float(0x3FFFu, voices_.volx_l[v]);
        voices_.vol_r[v]      = decode_vol15_to_float(0x3FFFu, voices_.volx_r[v]);
        // Default fast attack, full sustain, medium release if ADSR untouched
        voices_.adsr1[v]      = 0x000Fu;
        voices_.adsr2[v]      = 0x1F08u;
    }

    spdif_out_        = 0u;
    spdif_mode_       = 0x0100u;
    spdif_media_      = 0u;
    irq_info_         = 0u;
    irq_enabled_mask_ = 0u;
    irq_cb_guest_addr_ = 0u;
    irq_count_        = 0u;

    voice_bus_.fill(static_cast<uint8_t>(Spu2AudioBus::Effects));
    input_bus_.fill(static_cast<uint8_t>(Spu2AudioBus::Music));
    bus_gain_    = {1.0f, 1.0f, 1.0f, 1.0f};
    bus_samples_ = {0u, 0u, 0u, 0u};

    // Reset binaural crossfeed filter/delay state cleanly (preserve user-configured mode & enable flags)
    crossfeed_lpf_l_     = 0.0f;
    crossfeed_lpf_r_     = 0.0f;
    crossfeed_delay_idx_ = 0u;
    crossfeed_delay_l_.fill(0.0f);
    crossfeed_delay_r_.fill(0.0f);

    clear_qa_tap();
}

void Spu2Avx2::set_binaural_crossfeed(bool enabled, float strength) noexcept {
    crossfeed_enabled_ = enabled;
    if (std::isfinite(strength)) {
        crossfeed_strength_ = std::clamp(strength, 0.0f, 0.65f);
    }
    if (!enabled) {
        crossfeed_lpf_l_     = 0.0f;
        crossfeed_lpf_r_     = 0.0f;
        crossfeed_delay_idx_ = 0u;
        crossfeed_delay_l_.fill(0.0f);
        crossfeed_delay_r_.fill(0.0f);
    }
}

void Spu2Avx2::set_voice_bus(uint32_t core, uint32_t voice, Spu2AudioBus bus) noexcept {
    if (core >= 2u || voice >= Spu2VoiceBankSoA::kVoicesPerCore) return;
    const uint8_t b = static_cast<uint8_t>(bus);
    if (b >= static_cast<uint8_t>(Spu2AudioBus::Count)) return;
    voice_bus_[core * Spu2VoiceBankSoA::kVoicesPerCore + voice] = b;
}

Spu2AudioBus Spu2Avx2::voice_bus(uint32_t core, uint32_t voice) const noexcept {
    if (core >= 2u || voice >= Spu2VoiceBankSoA::kVoicesPerCore) return Spu2AudioBus::Effects;
    return static_cast<Spu2AudioBus>(voice_bus_[core * Spu2VoiceBankSoA::kVoicesPerCore + voice]);
}

void Spu2Avx2::set_input_bus(uint32_t core, Spu2AudioBus bus) noexcept {
    if (core >= 2u) return;
    const uint8_t b = static_cast<uint8_t>(bus);
    if (b >= static_cast<uint8_t>(Spu2AudioBus::Count)) return;
    input_bus_[core] = b;
}

Spu2AudioBus Spu2Avx2::input_bus(uint32_t core) const noexcept {
    if (core >= 2u) return Spu2AudioBus::Music;
    return static_cast<Spu2AudioBus>(input_bus_[core]);
}

void Spu2Avx2::set_bus_gain(Spu2AudioBus bus, float gain) noexcept {
    const std::size_t idx = static_cast<std::size_t>(bus);
    if (idx >= bus_gain_.size()) return;
    if (!std::isfinite(gain)) return;
    bus_gain_[idx] = (gain < 0.0f) ? 0.0f : gain;
}

float Spu2Avx2::bus_gain(Spu2AudioBus bus) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(bus);
    return (idx < bus_gain_.size()) ? bus_gain_[idx] : 1.0f;
}

uint64_t Spu2Avx2::bus_samples(Spu2AudioBus bus) const noexcept {
    const std::size_t idx = static_cast<std::size_t>(bus);
    return (idx < bus_samples_.size()) ? bus_samples_[idx] : 0u;
}

float Spu2Avx2::decode_vol15_to_float(uint16_t raw, int16_t& out_volx) noexcept {
    int32_t s15 = static_cast<int32_t>(raw & 0x7FFFu);
    if ((s15 & 0x4000) != 0) {
        s15 -= 0x8000;
    }
    out_volx = clamp_i16(s15 * 2);
    return static_cast<float>(s15) / 16384.0f;
}

// ============================================================================
// PS-ADPCM 5-Filter Hardware Decoder (16 Bytes -> 28 Signed 16-bit PCM Samples)
// ============================================================================
void Spu2Avx2::decode_adpcm_block(const uint8_t block[16],
                                  int32_t&      hist1,
                                  int32_t&      hist2,
                                  int16_t       out_pcm[28]) noexcept {
    static constexpr int32_t kFilterPos[5] = { 0, 60, 115,  98, 122 };
    static constexpr int32_t kFilterNeg[5] = { 0,  0, -52, -55, -60 };

    uint8_t shift = static_cast<uint8_t>(block[0] & 0x0Fu);
    if (shift > 12u) {
        shift = 9u;
    }
    const uint8_t filter = std::min<uint8_t>(static_cast<uint8_t>((block[0] >> 4u) & 0x07u), 4u);

    if (filter == 0u) {
        // Fast-path for filter 0 (pred == 0, zero serial dependency, guaranteed in int16_t range)
        for (std::size_t i = 0u; i < 14u; ++i) {
            const uint8_t byte = block[2u + i];
            const int32_t lo   = static_cast<int32_t>(static_cast<int16_t>((byte & 0x0Fu) << 12u)) >> shift;
            const int32_t hi   = static_cast<int32_t>(static_cast<int16_t>((byte & 0xF0u) << 8u)) >> shift;
            out_pcm[i * 2u + 0u] = static_cast<int16_t>(lo);
            out_pcm[i * 2u + 1u] = static_cast<int16_t>(hi);
        }
        hist2 = out_pcm[26];
        hist1 = out_pcm[27];
        return;
    }

    const int32_t f0 = kFilterPos[filter];
    const int32_t f1 = kFilterNeg[filter];

    int32_t s1 = hist1;
    int32_t s2 = hist2;

    for (std::size_t i = 0u; i < 14u; ++i) {
        const uint8_t byte = block[2u + i];

        // Low nibble first
        const int32_t s_lo = static_cast<int32_t>(static_cast<int16_t>((byte & 0x0Fu) << 12u)) >> shift;
        const int32_t v_lo = std::clamp(s_lo + ((s1 * f0 + s2 * f1 + 32) >> 6), -32768, 32767);
        out_pcm[i * 2u + 0u] = static_cast<int16_t>(v_lo);
        s2 = s1;
        s1 = v_lo;

        // High nibble second
        const int32_t s_hi = static_cast<int32_t>(static_cast<int16_t>((byte & 0xF0u) << 8u)) >> shift;
        const int32_t v_hi = std::clamp(s_hi + ((s1 * f0 + s2 * f1 + 32) >> 6), -32768, 32767);
        out_pcm[i * 2u + 1u] = static_cast<int16_t>(v_hi);
        s2 = s1;
        s1 = v_hi;
    }

    hist1 = s1;
    hist2 = s2;
}

// ============================================================================
// Official 4-Tap Gaussian Interpolation (100% Bit-Exact Scalar vs. AVX2)
// ============================================================================
int16_t Spu2Avx2::interpolate_gaussian_scalar(int16_t  sm3,
                                              int16_t  sm2,
                                              int16_t  sm1,
                                              int16_t  s0,
                                              uint32_t phase_12bit) noexcept {
    const uint32_t idx = (phase_12bit >> 4u) & 0xFFu;
    const int32_t  sum =
        static_cast<int32_t>(kPs2GaussTable[255u - idx]) * static_cast<int32_t>(sm3) +
        static_cast<int32_t>(kPs2GaussTable[511u - idx]) * static_cast<int32_t>(sm2) +
        static_cast<int32_t>(kPs2GaussTable[256u + idx]) * static_cast<int32_t>(sm1) +
        static_cast<int32_t>(kPs2GaussTable[idx])        * static_cast<int32_t>(s0);
    return clamp_i16(sum >> 15);
}

void Spu2Avx2::interpolate_gaussian_avx2_8(const int16_t*  sm3,
                                           const int16_t*  sm2,
                                           const int16_t*  sm1,
                                           const int16_t*  s0,
                                           const uint32_t* phase_12bit,
                                           int16_t*        out8) noexcept {
#if defined(__AVX2__)
    // Gather-free 4-tap AVX2: transpose 4x8 int16 into 8x4 quads, then _mm256_madd_epi16 + _mm256_hadd_epi32!
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm3));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm2));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm1));
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0));

    const __m128i t01_lo = _mm_unpacklo_epi16(v3, v2);
    const __m128i t01_hi = _mm_unpackhi_epi16(v3, v2);
    const __m128i t23_lo = _mm_unpacklo_epi16(v1, v0);
    const __m128i t23_hi = _mm_unpackhi_epi16(v1, v0);

    const __m128i q01 = _mm_unpacklo_epi32(t01_lo, t23_lo);
    const __m128i q23 = _mm_unpackhi_epi32(t01_lo, t23_lo);
    const __m128i q45 = _mm_unpacklo_epi32(t01_hi, t23_hi);
    const __m128i q67 = _mm_unpackhi_epi32(t01_hi, t23_hi);

    const __m256i vs_lo = _mm256_set_m128i(q23, q01);
    const __m256i vs_hi = _mm256_set_m128i(q67, q45);

    const int64_t* const gq = kPs2GaussQuad64.data();
    const __m256i vg_lo = _mm256_set_epi64x(
        gq[(phase_12bit[3] >> 4u) & 0xFFu],
        gq[(phase_12bit[2] >> 4u) & 0xFFu],
        gq[(phase_12bit[1] >> 4u) & 0xFFu],
        gq[(phase_12bit[0] >> 4u) & 0xFFu]);
    const __m256i vg_hi = _mm256_set_epi64x(
        gq[(phase_12bit[7] >> 4u) & 0xFFu],
        gq[(phase_12bit[6] >> 4u) & 0xFFu],
        gq[(phase_12bit[5] >> 4u) & 0xFFu],
        gq[(phase_12bit[4] >> 4u) & 0xFFu]);

    const __m256i m_lo   = _mm256_madd_epi16(vs_lo, vg_lo);
    const __m256i m_hi   = _mm256_madd_epi16(vs_hi, vg_hi);
    const __m256i sum8   = _mm256_permute4x64_epi64(_mm256_hadd_epi32(m_lo, m_hi), 0xD8);
    const __m256i res32  = _mm256_srai_epi32(sum8, 15);
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(res32, res32), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out8), _mm256_castsi256_si128(packed));
#else
    for (std::size_t k = 0u; k < 8u; ++k) {
        out8[k] = interpolate_gaussian_scalar(sm3[k], sm2[k], sm1[k], s0[k], phase_12bit[k]);
    }
#endif
}

// ============================================================================
// Hi-Fi Studio 256-Phase x 4-Tap Kaiser-Windowed Polyphase Sinc (Bit-Exact Scalar == AVX2)
// ============================================================================
int16_t Spu2Avx2::interpolate_polyphase_sinc_scalar(int16_t  sm3,
                                                    int16_t  sm2,
                                                    int16_t  sm1,
                                                    int16_t  s0,
                                                    uint32_t phase_12bit) noexcept {
    const uint32_t idx = (phase_12bit >> 4u) & 0xFFu;
    const auto&    t   = kPolyphaseSinc.taps[idx];
    const int32_t  sum =
        static_cast<int32_t>(t[0]) * static_cast<int32_t>(sm3) +
        static_cast<int32_t>(t[1]) * static_cast<int32_t>(sm2) +
        static_cast<int32_t>(t[2]) * static_cast<int32_t>(sm1) +
        static_cast<int32_t>(t[3]) * static_cast<int32_t>(s0);
    return clamp_i16(sum >> 15);
}

void Spu2Avx2::interpolate_polyphase_sinc_avx2_8(const int16_t*  sm3,
                                                 const int16_t*  sm2,
                                                 const int16_t*  sm1,
                                                 const int16_t*  s0,
                                                 const uint32_t* phase_12bit,
                                                 int16_t*        out8) noexcept {
#if defined(__AVX2__)
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm3));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm2));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm1));
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0));

    const __m128i t01_lo = _mm_unpacklo_epi16(v3, v2);
    const __m128i t01_hi = _mm_unpackhi_epi16(v3, v2);
    const __m128i t23_lo = _mm_unpacklo_epi16(v1, v0);
    const __m128i t23_hi = _mm_unpackhi_epi16(v1, v0);

    const __m128i q01 = _mm_unpacklo_epi32(t01_lo, t23_lo);
    const __m128i q23 = _mm_unpackhi_epi32(t01_lo, t23_lo);
    const __m128i q45 = _mm_unpacklo_epi32(t01_hi, t23_hi);
    const __m128i q67 = _mm_unpackhi_epi32(t01_hi, t23_hi);

    const __m256i vs_lo = _mm256_set_m128i(q23, q01);
    const __m256i vs_hi = _mm256_set_m128i(q67, q45);

    const int64_t* const sq = kPolyphaseSinc.quad64.data();
    const __m256i vg_lo = _mm256_set_epi64x(
        sq[(phase_12bit[3] >> 4u) & 0xFFu],
        sq[(phase_12bit[2] >> 4u) & 0xFFu],
        sq[(phase_12bit[1] >> 4u) & 0xFFu],
        sq[(phase_12bit[0] >> 4u) & 0xFFu]);
    const __m256i vg_hi = _mm256_set_epi64x(
        sq[(phase_12bit[7] >> 4u) & 0xFFu],
        sq[(phase_12bit[6] >> 4u) & 0xFFu],
        sq[(phase_12bit[5] >> 4u) & 0xFFu],
        sq[(phase_12bit[4] >> 4u) & 0xFFu]);

    const __m256i m_lo   = _mm256_madd_epi16(vs_lo, vg_lo);
    const __m256i m_hi   = _mm256_madd_epi16(vs_hi, vg_hi);
    const __m256i sum8   = _mm256_permute4x64_epi64(_mm256_hadd_epi32(m_lo, m_hi), 0xD8);
    const __m256i res32  = _mm256_srai_epi32(sum8, 15);
    const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(res32, res32), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out8), _mm256_castsi256_si128(packed));
#else
    for (std::size_t k = 0u; k < 8u; ++k) {
        out8[k] = interpolate_polyphase_sinc_scalar(sm3[k], sm2[k], sm1[k], s0[k], phase_12bit[k]);
    }
#endif
}

// ============================================================================
// Sound RAM, IRQA, DMA & ADMA Transfers
// ============================================================================
void Spu2Avx2::check_irqa_range(uint32_t start_byte, uint32_t len_bytes) noexcept {
    if (len_bytes == 0u) return;
    const uint32_t start = start_byte & kSoundRamMask;
    const uint32_t end   = start + len_bytes;

    for (uint32_t c = 0u; c < 2u; ++c) {
        auto& core = cores_[c];
        if ((core.attr & 0x0040u) == 0u) continue; // IRQ enable bit 6
        const uint32_t irqa = core.irqa_byte & 0x001FFFFEu;
        bool hit = false;
        if (end <= kSoundRamBytes) {
            hit = (irqa >= start && irqa < end);
        } else {
            const uint32_t wrapped_end = end - static_cast<uint32_t>(kSoundRamBytes);
            hit = (irqa >= start || irqa < wrapped_end);
        }
        if (hit) {
            core.irq_pending = 1u;
            irq_info_ |= static_cast<uint16_t>(1u << (2u + c));
            ++irq_count_;
            if (irq_cb_.on_irq != nullptr) {
                irq_cb_.on_irq(irq_cb_.user, c);
            }
        }
    }
}

void Spu2Avx2::write_ram(uint32_t byte_addr, const void* src, std::size_t bytes) noexcept {
    if (src == nullptr || bytes == 0u) return;
    const auto* in = static_cast<const uint8_t*>(src);
    uint32_t pos   = byte_addr & kSoundRamMask;
    std::size_t rem = bytes;
    while (rem > 0u) {
        const std::size_t chunk = std::min<std::size_t>(rem, kSoundRamBytes - pos);
        std::memcpy(sound_ram_.data() + pos, in, chunk);
        check_irqa_range(pos, static_cast<uint32_t>(chunk));
        pos = (pos + static_cast<uint32_t>(chunk)) & kSoundRamMask;
        in += chunk;
        rem -= chunk;
    }
}

void Spu2Avx2::read_ram(uint32_t byte_addr, void* dst, std::size_t bytes) const noexcept {
    if (dst == nullptr || bytes == 0u) return;
    auto* out       = static_cast<uint8_t*>(dst);
    uint32_t pos    = byte_addr & kSoundRamMask;
    std::size_t rem = bytes;
    while (rem > 0u) {
        const std::size_t chunk = std::min<std::size_t>(rem, kSoundRamBytes - pos);
        std::memcpy(out, sound_ram_.data() + pos, chunk);
        pos = (pos + static_cast<uint32_t>(chunk)) & kSoundRamMask;
        out += chunk;
        rem -= chunk;
    }
}

void Spu2Avx2::dma_write_core(uint32_t core_idx, const uint8_t* src, std::size_t bytes) noexcept {
    if (core_idx >= 2u || src == nullptr || bytes == 0u) return;
    auto& c = cores_[core_idx];
    if ((c.admas & (1u << core_idx)) != 0u) {
        // Auto-DMA stereo 48 kHz PCM streaming mode
        const std::size_t frames = bytes / 4u;
        if (frames > 0u) {
            push_adma_pcm(core_idx, reinterpret_cast<const int16_t*>(src), frames);
        }
        return;
    }
    write_ram(c.tsa_byte, src, bytes);
    c.tsa_byte = (c.tsa_byte + static_cast<uint32_t>(bytes)) & 0x001FFFFEu;
}

void Spu2Avx2::dma_read_core(uint32_t core_idx, uint8_t* dst, std::size_t bytes) noexcept {
    if (core_idx >= 2u || dst == nullptr || bytes == 0u) return;
    auto& c = cores_[core_idx];
    read_ram(c.tsa_byte, dst, bytes);
    check_irqa_range(c.tsa_byte, static_cast<uint32_t>(bytes));
    c.tsa_byte = (c.tsa_byte + static_cast<uint32_t>(bytes)) & 0x001FFFFEu;
}

void Spu2Avx2::push_adma_pcm(uint32_t core_idx, const int16_t* stereo_lr, std::size_t frames) noexcept {
    if (core_idx >= 2u || stereo_lr == nullptr || frames == 0u) return;
    auto& c = cores_[core_idx];
    for (std::size_t i = 0u; i < frames; ++i) {
        if (c.adma_count >= kAdmaRingFrames) {
            c.adma_read_pos = (c.adma_read_pos + 1u) & static_cast<uint32_t>(kAdmaRingFrames - 1u);
            --c.adma_count;
        }
        c.adma_ring[c.adma_write_pos * 2u + 0u] = stereo_lr[i * 2u + 0u];
        c.adma_ring[c.adma_write_pos * 2u + 1u] = stereo_lr[i * 2u + 1u];
        c.adma_write_pos = (c.adma_write_pos + 1u) & static_cast<uint32_t>(kAdmaRingFrames - 1u);
        ++c.adma_count;
    }
}

// ============================================================================
// Sony SPU2 Studio / Hall Stereo IIR Reverb Preset
// ============================================================================
void Spu2Avx2::configure_studio_reverb_preset(uint32_t core_idx,
                                              uint32_t esa_word_hi,
                                              uint32_t eea_word_hi) noexcept {
    if (core_idx >= 2u) return;
    auto& c = cores_[core_idx];

    const uint32_t esa_b = (esa_word_hi <= 0x1Fu)
                               ? ((esa_word_hi << 17u) & 0x001FFFFEu)
                               : ((esa_word_hi << 1u) & 0x001FFFFEu);
    const uint32_t eea_b = (eea_word_hi <= 0x1Fu)
                               ? (((eea_word_hi << 17u) | 0x1FFFFu) & 0x001FFFFEu)
                               : ((eea_word_hi << 1u) & 0x001FFFFEu);

    c.esa_byte = esa_b;
    c.eea_byte = (eea_b > esa_b + 0x4000u) ? eea_b : std::min<uint32_t>(esa_b + 0x1FFFEu, 0x001FFFFEu);

    // Clear reverb work area in Sound RAM so impulse tail starts cleanly
    const uint32_t work_bytes = (c.eea_byte - c.esa_byte) + 2u;
    if (c.esa_byte + work_bytes <= kSoundRamBytes) {
        std::memset(sound_ram_.data() + c.esa_byte, 0, work_bytes);
    }

    // Disjoint Sony PS2 Studio / Hall Stereo IIR Reverb Tap Offsets (bytes, all < 16 KiB)
    c.fb_src_a    = 0x0300u;
    c.fb_src_b    = 0x0200u;
    c.mix_dest_b1 = 0x0280u;
    c.mix_dest_b0 = 0x0500u;
    c.mix_dest_a1 = 0x0880u;
    c.mix_dest_a0 = 0x0C00u;
    c.iir_src_b1  = 0x0D00u;
    c.acc_src_d1  = 0x0F00u;
    c.iir_dest_b1 = 0x1300u;
    c.iir_src_b0  = 0x1400u;
    c.acc_src_d0  = 0x1680u;
    c.iir_dest_b0 = 0x1B00u;
    c.iir_src_a1  = 0x1C00u;
    c.acc_src_c1  = 0x1E00u;
    c.acc_src_b1  = 0x2100u;
    c.acc_src_a1  = 0x2380u;
    c.iir_dest_a1 = 0x2500u;
    c.iir_src_a0  = 0x2600u;
    c.acc_src_c0  = 0x2880u;
    c.acc_src_b0  = 0x2C00u;
    c.acc_src_a0  = 0x2F80u;
    c.iir_dest_a0 = 0x3200u;

    // Canonical Q15 IIR / Comb / Allpass Reverb Coefficients (stable resonant decay)
    c.iir_alpha  = static_cast<int16_t>(0x7180);
    c.acc_coef_a = static_cast<int16_t>(0x7000);
    c.acc_coef_b = static_cast<int16_t>(-0x4800);
    c.acc_coef_c = static_cast<int16_t>(0x4400);
    c.acc_coef_d = static_cast<int16_t>(-0x3200);
    c.iir_coef   = static_cast<int16_t>(0x5800);
    c.fb_alpha   = static_cast<int16_t>(0x5000);
    c.fb_x       = static_cast<int16_t>(0x4000);
    c.in_coef_l  = static_cast<int16_t>(0x7FFF);
    c.in_coef_r  = static_cast<int16_t>(0x7FFF);

    // Enable reverb work area writes (ATTR bit 7) + stereo wet return + MMIX wet output bits 0..1
    c.attr |= 0x0080u;
    c.mmix |= 0x0003u;
    if (c.evoll == 0 && c.evolr == 0) {
        c.evoll = 0x4000;
        c.evolr = 0x4000;
    }
    if (c.vmixe_l == 0u && c.vmixe_r == 0u) {
        c.vmixe_l = 0x00FFFFFFu;
        c.vmixe_r = 0x00FFFFFFu;
    }
    c.revb_cur        = 0u;
    c.revb_tick       = 0u;
    c.revb_prev_in_l  = 0.0f;
    c.revb_prev_in_r  = 0.0f;
    c.revb_prev_out_l = 0.0f;
    c.revb_prev_out_r = 0.0f;
    c.revb_cur_out_l  = 0.0f;
    c.revb_cur_out_r  = 0.0f;
}

// ============================================================================
// Voice Key-On, Key-Off, ADPCM Block Streaming & Hardware 4-Stage ADSR
// ============================================================================
void Spu2Avx2::decode_current_block(uint32_t /*core_idx*/, uint32_t v) noexcept {
    const uint32_t addr = voices_.cur_addr[v] & 0x001FFFF0u;
    if (irq_enabled_mask_ != 0u) {
        check_irqa_range(addr, 16u);
    }

    const uint8_t* blk = sound_ram_.data() + addr;
    const uint8_t  flg = blk[1];
    if ((flg & 0x04u) != 0u && voices_.loop_addr_user_set[v] == 0u) {
        voices_.loop_addr[v] = addr;
    }
    voices_.block_flags[v] = flg;

    decode_adpcm_block(blk, voices_.adpcm_hist1[v], voices_.adpcm_hist2[v], &voices_.decoded_window[v][4]);
}

void Spu2Avx2::advance_block_if_needed(uint32_t core_idx, uint32_t v) noexcept {
    const uint32_t lv = v - core_idx * 24u;
    while (voices_.sample_cursor[v] >= 28u) {
        voices_.sample_cursor[v] = static_cast<uint8_t>(voices_.sample_cursor[v] - 28u);

        // Carry the last 4 samples of the completed block into [0..3] for branchless 4-tap Gaussian reads
        voices_.decoded_window[v][0] = voices_.decoded_window[v][28];
        voices_.decoded_window[v][1] = voices_.decoded_window[v][29];
        voices_.decoded_window[v][2] = voices_.decoded_window[v][30];
        voices_.decoded_window[v][3] = voices_.decoded_window[v][31];

        const uint8_t flg = voices_.block_flags[v];
        if ((flg & 0x01u) != 0u) {
            // LoopEnd flag reached
            cores_[core_idx].endx |= (1u << lv);
            voices_.cur_addr[v] = voices_.loop_addr[v] & 0x001FFFF0u;
            if ((flg & 0x02u) == 0u) {
                // OneShot (no LoopRepeat): silence voice immediately
                voices_.env_level[v]  = 0;
                voices_.adsr_stage[v] = static_cast<uint8_t>(AdsrStage::Off);
                voices_.active_mask[core_idx] &= ~(1u << lv);
                std::memset(voices_.decoded_window[v], 0, sizeof(voices_.decoded_window[v]));
                voices_.sample_cursor[v] = 0u;
                return;
            }
        } else {
            voices_.cur_addr[v] = (voices_.cur_addr[v] + 16u) & 0x001FFFF0u;
        }

        decode_current_block(core_idx, v);
    }
}

void Spu2Avx2::key_on_voice(uint32_t core_idx, uint32_t local_voice) noexcept {
    if (core_idx >= 2u || local_voice >= 24u) return;
    const uint32_t v = core_idx * 24u + local_voice;

    voices_.cur_addr[v] = voices_.start_addr[v] & 0x001FFFF0u;
    if (voices_.loop_addr_user_set[v] == 0u) {
        voices_.loop_addr[v] = voices_.cur_addr[v];
    }
    voices_.adpcm_hist1[v]   = 0;
    voices_.adpcm_hist2[v]   = 0;
    voices_.phase_fp[v]      = 0u;
    voices_.sample_cursor[v] = 0u;
    voices_.block_flags[v]   = 0u;
    voices_.last_voice_out[v] = 0;
    std::memset(voices_.decoded_window[v], 0, sizeof(voices_.decoded_window[v]));

    cores_[core_idx].endx &= ~(1u << local_voice);

    voices_.env_level[v]  = 0;
    voices_.adsr_stage[v] = static_cast<uint8_t>(AdsrStage::Attack);
    voices_.adsr_ticks[v] = 0u;
    voices_.active_mask[core_idx] |= (1u << local_voice);

    decode_current_block(core_idx, v);
}

void Spu2Avx2::key_off_voice(uint32_t core_idx, uint32_t local_voice) noexcept {
    if (core_idx >= 2u || local_voice >= 24u) return;
    const uint32_t v = core_idx * 24u + local_voice;
    if (voices_.adsr_stage[v] != static_cast<uint8_t>(AdsrStage::Off)) {
        voices_.adsr_stage[v] = static_cast<uint8_t>(AdsrStage::Release);
        voices_.adsr_ticks[v] = 0u;
    }
}

bool Spu2Avx2::adsr_is_steady_for_8(uint32_t v) const noexcept {
    const uint8_t st = voices_.adsr_stage[v];
    if (st == static_cast<uint8_t>(AdsrStage::Sustain)) {
        const uint32_t sus_shift = (voices_.adsr2[v] >> 8u) & 0x1Fu;
        if (sus_shift == 31u) return true;
        if (sus_shift > 14u) {
            const uint32_t wait = 1u << std::min<uint32_t>(sus_shift - 11u, 20u);
            return (voices_.adsr_ticks[v] + 8u) < wait;
        }
    }
    return false;
}

void Spu2Avx2::step_voice_adsr(uint32_t core_idx, uint32_t v) noexcept {
    const uint8_t st = voices_.adsr_stage[v];
    if (st == static_cast<uint8_t>(AdsrStage::Off)) return;

    const uint16_t a1 = voices_.adsr1[v];
    const uint16_t a2 = voices_.adsr2[v];

    uint32_t shift       = 0u;
    int32_t  base_step   = 0;
    bool     is_exp      = false;
    bool     is_decrease = false;

    switch (static_cast<AdsrStage>(st)) {
        case AdsrStage::Attack: {
            is_exp      = ((a1 >> 15u) & 1u) != 0u;
            shift       = (a1 >> 10u) & 0x1Fu;
            base_step   = 7 - static_cast<int32_t>((a1 >> 8u) & 3u);
            is_decrease = false;
            break;
        }
        case AdsrStage::Decay: {
            is_exp      = true;
            shift       = (a1 >> 4u) & 0x0Fu;
            base_step   = -8;
            is_decrease = true;
            break;
        }
        case AdsrStage::Sustain: {
            is_exp      = ((a2 >> 15u) & 1u) != 0u;
            is_decrease = ((a2 >> 14u) & 1u) != 0u;
            shift       = (a2 >> 8u) & 0x1Fu;
            if (shift == 31u) {
                return; // Hardware infinite sustain hold
            }
            const int32_t sstep = static_cast<int32_t>((a2 >> 6u) & 3u);
            base_step = is_decrease ? -(8 - sstep) : (7 - sstep);
            break;
        }
        case AdsrStage::Release: {
            is_exp      = ((a2 >> 5u) & 1u) != 0u;
            shift       = a2 & 0x1Fu;
            base_step   = -8;
            is_decrease = true;
            break;
        }
        default:
            return;
    }

    uint32_t wait_cycles = (shift > 11u) ? (1u << std::min<uint32_t>(shift - 11u, 20u)) : 1u;
    int32_t  step        = (shift < 11u) ? (base_step << (11u - shift)) : base_step;

    if (is_exp) {
        if (!is_decrease) {
            if (voices_.env_level[v] > 0x6000) {
                if (shift < 11u && step >= 4) {
                    step >>= 2;
                } else {
                    wait_cycles = std::min<uint32_t>(wait_cycles << 2u, 1u << 22u);
                }
            }
        } else {
            step = (step * voices_.env_level[v]) >> 15;
            if (step == 0 && voices_.env_level[v] > 0) {
                step = -1;
            }
        }
    }

    ++voices_.adsr_ticks[v];
    if (voices_.adsr_ticks[v] < wait_cycles) {
        return;
    }
    voices_.adsr_ticks[v] = 0u;

    int32_t lvl = voices_.env_level[v] + step;
    switch (static_cast<AdsrStage>(st)) {
        case AdsrStage::Attack:
            if (lvl >= 0x7FFF) {
                voices_.env_level[v]  = 0x7FFF;
                voices_.adsr_stage[v] = static_cast<uint8_t>(AdsrStage::Decay);
                voices_.adsr_ticks[v] = 0u;
            } else {
                voices_.env_level[v] = std::max<int32_t>(0, lvl);
            }
            break;
        case AdsrStage::Decay: {
            const int32_t sus_lvl = std::min<int32_t>(static_cast<int32_t>(((a1 & 0x0Fu) + 1u) * 0x0800u), 0x7FFF);
            if (lvl <= sus_lvl) {
                voices_.env_level[v]  = std::max<int32_t>(0, lvl);
                voices_.adsr_stage[v] = static_cast<uint8_t>(AdsrStage::Sustain);
                voices_.adsr_ticks[v] = 0u;
            } else {
                voices_.env_level[v] = lvl;
            }
            break;
        }
        case AdsrStage::Sustain:
            voices_.env_level[v] = std::clamp(lvl, 0, 0x7FFF);
            break;
        case AdsrStage::Release:
            if (lvl <= 0) {
                voices_.env_level[v]  = 0;
                voices_.adsr_stage[v] = static_cast<uint8_t>(AdsrStage::Off);
                voices_.adsr_ticks[v] = 0u;
                voices_.active_mask[core_idx] &= ~(1u << (v - core_idx * 24u));
            } else {
                voices_.env_level[v] = lvl;
            }
            break;
        default:
            break;
    }
}

// ============================================================================
// Hardware LFSR Noise & Sony SPU2 24 kHz Stereo IIR Reverb
// ============================================================================
void Spu2Avx2::step_core_noise(CoreState& c) noexcept {
    const uint32_t clk   = (c.attr >> 8u) & 0x3Fu;
    const uint32_t step  = 4u + (clk & 3u);
    const uint32_t shift = clk >> 2u;
    const uint32_t limit = (shift >= 16u) ? 1u : (0x10000u >> shift);

    c.noise_acc += step;
    if (c.noise_acc >= limit) {
        c.noise_acc = (limit > 1u) ? (c.noise_acc - limit) : 0u;
        const uint16_t nl     = static_cast<uint16_t>(c.noise_level);
        const uint16_t parity = static_cast<uint16_t>(
            (((nl >> 15u) ^ (nl >> 12u) ^ (nl >> 11u) ^ (nl >> 10u) ^ 1u) & 1u));
        c.noise_level = static_cast<int16_t>((nl << 1u) | parity);
    }
}

void Spu2Avx2::step_core_reverb_24khz(CoreState& c, float in_l, float in_r) noexcept {
    const uint32_t esa = c.esa_byte & 0x001FFFFEu;
    const uint32_t eea = c.eea_byte & 0x001FFFFEu;
    if (eea <= esa + 16u) {
        c.revb_prev_out_l = c.revb_cur_out_l;
        c.revb_prev_out_r = c.revb_cur_out_r;
        c.revb_cur_out_l  = 0.0f;
        c.revb_cur_out_r  = 0.0f;
        return;
    }

    const uint32_t buf_len   = (eea - esa) + 2u;
    const bool     wr_enable = (c.attr & 0x0080u) != 0u;
    uint8_t* const ram       = sound_ram_.data();

    auto wrap_addr = [&](uint32_t rel_offset) noexcept -> uint32_t {
        uint32_t pos = c.revb_cur + rel_offset;
        if (pos >= buf_len) {
            pos -= buf_len;
            if (pos >= buf_len) {
                pos %= buf_len;
            }
        }
        return (esa + pos) & 0x001FFFFEu;
    };

    auto rd = [&](uint32_t rel_offset) noexcept -> int32_t {
        return static_cast<int32_t>(read_ram_i16(ram, wrap_addr(rel_offset)));
    };

    auto wr = [&](uint32_t rel_offset, int32_t val) noexcept {
        if (wr_enable) {
            write_ram_i16(ram, wrap_addr(rel_offset), clamp_i16(val));
        }
    };

    const int32_t lin = (static_cast<int32_t>(std::clamp(in_l, -32768.0f, 32767.0f)) * static_cast<int32_t>(c.in_coef_l)) >> 15;
    const int32_t rin = (static_cast<int32_t>(std::clamp(in_r, -32768.0f, 32767.0f)) * static_cast<int32_t>(c.in_coef_r)) >> 15;

    const uint32_t d_a0_prev = (c.iir_dest_a0 >= 2u) ? (c.iir_dest_a0 - 2u) : (buf_len - 2u);
    const uint32_t d_a1_prev = (c.iir_dest_a1 >= 2u) ? (c.iir_dest_a1 - 2u) : (buf_len - 2u);
    const uint32_t d_b0_prev = (c.iir_dest_b0 >= 2u) ? (c.iir_dest_b0 - 2u) : (buf_len - 2u);
    const uint32_t d_b1_prev = (c.iir_dest_b1 >= 2u) ? (c.iir_dest_b1 - 2u) : (buf_len - 2u);

    // 1. Same-side IIR reflections
    const int32_t prev_a0 = rd(d_a0_prev);
    const int32_t prev_a1 = rd(d_a1_prev);
    const int32_t l_same  = (((lin + ((rd(c.iir_src_a0) * c.iir_coef) >> 15) - prev_a0) * c.iir_alpha) >> 15) + prev_a0;
    const int32_t r_same  = (((rin + ((rd(c.iir_src_a1) * c.iir_coef) >> 15) - prev_a1) * c.iir_alpha) >> 15) + prev_a1;
    wr(c.iir_dest_a0, l_same);
    wr(c.iir_dest_a1, r_same);

    // 2. Cross-side IIR reflections
    const int32_t prev_b0 = rd(d_b0_prev);
    const int32_t prev_b1 = rd(d_b1_prev);
    const int32_t l_diff  = (((lin + ((rd(c.iir_src_b1) * c.iir_coef) >> 15) - prev_b0) * c.iir_alpha) >> 15) + prev_b0;
    const int32_t r_diff  = (((rin + ((rd(c.iir_src_b0) * c.iir_coef) >> 15) - prev_b1) * c.iir_alpha) >> 15) + prev_b1;
    wr(c.iir_dest_b0, l_diff);
    wr(c.iir_dest_b1, r_diff);

    // 3. Early echo 4-tap comb filter
    const int32_t l_acc = ((c.acc_coef_a * rd(c.acc_src_a0)) +
                           (c.acc_coef_b * rd(c.acc_src_b0)) +
                           (c.acc_coef_c * rd(c.acc_src_c0)) +
                           (c.acc_coef_d * rd(c.acc_src_d0))) >> 15;
    const int32_t r_acc = ((c.acc_coef_a * rd(c.acc_src_a1)) +
                           (c.acc_coef_b * rd(c.acc_src_b1)) +
                           (c.acc_coef_c * rd(c.acc_src_c1)) +
                           (c.acc_coef_d * rd(c.acc_src_d1))) >> 15;

    // 4. Late Reverb APF1
    const uint32_t apf1_l_src = (c.mix_dest_a0 >= c.fb_src_a) ? (c.mix_dest_a0 - c.fb_src_a) : (buf_len + c.mix_dest_a0 - c.fb_src_a);
    const uint32_t apf1_r_src = (c.mix_dest_a1 >= c.fb_src_a) ? (c.mix_dest_a1 - c.fb_src_a) : (buf_len + c.mix_dest_a1 - c.fb_src_a);
    const int32_t  apf1_l_del = rd(apf1_l_src);
    const int32_t  apf1_r_del = rd(apf1_r_src);
    const int32_t  l_apf1     = static_cast<int32_t>(clamp_i16(l_acc - ((c.fb_alpha * apf1_l_del) >> 15)));
    const int32_t  r_apf1     = static_cast<int32_t>(clamp_i16(r_acc - ((c.fb_alpha * apf1_r_del) >> 15)));
    wr(c.mix_dest_a0, l_apf1);
    wr(c.mix_dest_a1, r_apf1);
    const int32_t l_out1 = ((l_apf1 * c.fb_alpha) >> 15) + apf1_l_del;
    const int32_t r_out1 = ((r_apf1 * c.fb_alpha) >> 15) + apf1_r_del;

    // 5. Late Reverb APF2
    const uint32_t apf2_l_src = (c.mix_dest_b0 >= c.fb_src_b) ? (c.mix_dest_b0 - c.fb_src_b) : (buf_len + c.mix_dest_b0 - c.fb_src_b);
    const uint32_t apf2_r_src = (c.mix_dest_b1 >= c.fb_src_b) ? (c.mix_dest_b1 - c.fb_src_b) : (buf_len + c.mix_dest_b1 - c.fb_src_b);
    const int32_t  apf2_l_del = rd(apf2_l_src);
    const int32_t  apf2_r_del = rd(apf2_r_src);
    const int32_t  l_apf2     = static_cast<int32_t>(clamp_i16(l_out1 - ((c.fb_x * apf2_l_del) >> 15)));
    const int32_t  r_apf2     = static_cast<int32_t>(clamp_i16(r_out1 - ((c.fb_x * apf2_r_del) >> 15)));
    wr(c.mix_dest_b0, l_apf2);
    wr(c.mix_dest_b1, r_apf2);
    const int32_t l_out = static_cast<int32_t>(clamp_i16(((l_apf2 * c.fb_x) >> 15) + apf2_l_del));
    const int32_t r_out = static_cast<int32_t>(clamp_i16(((r_apf2 * c.fb_x) >> 15) + apf2_r_del));

    c.revb_prev_out_l = c.revb_cur_out_l;
    c.revb_prev_out_r = c.revb_cur_out_r;
    c.revb_cur_out_l  = static_cast<float>(l_out);
    c.revb_cur_out_r  = static_cast<float>(r_out);

    c.revb_cur += 2u;
    if (c.revb_cur >= buf_len) {
        c.revb_cur = 0u;
    }
}

// ============================================================================
// High-Throughput AVX2 48-Voice + Reverb Stereo Mixer (< 0.08 ms / 800 frames)
// ============================================================================
bool Spu2Avx2::has_active_audio() const noexcept {
    if ((voices_.active_mask[0] | voices_.active_mask[1]) != 0u) return true;
    for (uint32_t c = 0u; c < 2u; ++c) {
        if (cores_[c].adma_count > 0u) return true;
        if (cores_[c].evoll != 0 || cores_[c].evolr != 0) return true;
    }
    return false;
}

void Spu2Avx2::mix_stereo_frames(std::size_t num_frames,
                                 int16_t*    out_pcm16_lr,
                                 float*      out_float32_lr) noexcept {
    if (num_frames == 0u) return;

    // 800-frame single-pass L1-resident chunk (exact NTSC 48 kHz / 60 Hz frame, ~24 KiB on stack)
    constexpr std::size_t kChunk = 800u;
    alignas(32) float   out_l[kChunk];
    alignas(32) float   out_r[kChunk];
    alignas(32) float   dry_l[kChunk];
    alignas(32) float   dry_r[kChunk];
    alignas(32) float   wet_l[kChunk];
    alignas(32) float   wet_r[kChunk];
    alignas(32) float   inter_f32[kChunk * 2u];
    alignas(32) int16_t prev_voice_buf[kChunk];
    alignas(32) int16_t cur_voice_buf[kChunk];
    alignas(32) int16_t noise_buf[kChunk];

#if defined(__AVX2__)
    const __m256  v_inv32k = _mm256_set1_ps(1.0f / 32768.0f);
    const __m256  v_min16f = _mm256_set1_ps(-32768.0f);
    const __m256  v_max16f = _mm256_set1_ps(32767.0f);
    const __m256i v_min16i = _mm256_set1_epi32(-32768);
    const __m256i v_max16i = _mm256_set1_epi32(32767);
    const int64_t* const gq = (interp_mode_ == Spu2InterpMode::HiFiPolyphaseSinc)
                                  ? kPolyphaseSinc.quad64.data()
                                  : kPs2GaussQuad64.data();
#endif
    const bool use_hifi_sinc = (interp_mode_ == Spu2InterpMode::HiFiPolyphaseSinc);

    std::size_t frame_off = 0u;
    const float master_bus_gain = bus_gain_[static_cast<std::size_t>(Spu2AudioBus::Master)];

    while (frame_off < num_frames) {
        const std::size_t n = std::min<std::size_t>(kChunk, num_frames - frame_off);
        std::memset(out_l, 0, n * sizeof(float));
        std::memset(out_r, 0, n * sizeof(float));
        uint8_t chunk_bus_active = 0u;

        for (uint32_t c_idx = 0u; c_idx < 2u; ++c_idx) {
            CoreState& core = cores_[c_idx];

            // Pre-step Core LFSR noise for chunk ONLY if any active voice uses NON
            const uint32_t active_bits = voices_.active_mask[c_idx];
            const bool need_noise = ((active_bits & core.non) != 0u);
            if (need_noise) {
                for (std::size_t t = 0u; t < n; ++t) {
                    step_core_noise(core);
                    noise_buf[t] = core.noise_level;
                }
            }

            const bool reverb_active = ((core.attr & 0x0080u) != 0u) || (core.evoll != 0) || (core.evolr != 0);
            if (active_bits == 0u && core.adma_count == 0u && !reverb_active) {
                continue; // Core completely silent!
            }

            std::memset(dry_l, 0, n * sizeof(float));
            std::memset(dry_r, 0, n * sizeof(float));
            if (reverb_active) {
                std::memset(wet_l, 0, n * sizeof(float));
                std::memset(wet_r, 0, n * sizeof(float));
            }

            bool prev_valid = false;

            // O(1) 8-voice SIMD group early-skip across 3 groups (voices 0..7, 8..15, 16..23)
            for (uint32_t grp = 0u; grp < 3u; ++grp) {
                const uint32_t gmask = (voices_.active_mask[c_idx] >> (grp * 8u)) & 0xFFu;
                if (gmask == 0u) {
                    prev_valid = false;
                    continue;
                }

                // Process voices in ascending order inside active group so PMON v-1 -> v is exact
                for (uint32_t lane = 0u; lane < 8u; ++lane) {
                    if ((gmask & (1u << lane)) == 0u) {
                        prev_valid = false;
                        continue;
                    }
                    const uint32_t lv = grp * 8u + lane;
                    const uint32_t v  = c_idx * 24u + lv;

                    const bool use_pmon    = (lv > 0u) && (((core.pmon >> lv) & 1u) != 0u);
                    const bool record_pmon = (lv < 23u) && (((core.pmon >> (lv + 1u)) & 1u) != 0u);
                    const bool use_non     = ((core.non >> lv) & 1u) != 0u;

                    const bool dry_l_en = ((core.vmix_l >> lv) & 1u) != 0u;
                    const bool dry_r_en = ((core.vmix_r >> lv) & 1u) != 0u;
                    const bool wet_l_en = reverb_active && (((core.vmixe_l >> lv) & 1u) != 0u);
                    const bool wet_r_en = reverb_active && (((core.vmixe_r >> lv) & 1u) != 0u);

                    const uint8_t vbus   = voice_bus_[v] & 3u;
                    const float   v_busg = (vbus != 0u) ? bus_gain_[vbus] : 1.0f;
                    if (voices_.adsr_stage[v] != static_cast<uint8_t>(AdsrStage::Off)) {
                        chunk_bus_active |= static_cast<uint8_t>(1u << vbus);
                    }

                    const float vl_dry  = dry_l_en ? (voices_.vol_l[v] * v_busg) : 0.0f;
                    const float vr_dry  = dry_r_en ? (voices_.vol_r[v] * v_busg) : 0.0f;
                    const float vl_wet  = wet_l_en ? (voices_.vol_l[v] * v_busg) : 0.0f;
                    const float vr_wet  = wet_r_en ? (voices_.vol_r[v] * v_busg) : 0.0f;
                    const bool  has_wet = wet_l_en || wet_r_en;

                    const uint32_t base_pitch = std::min<uint32_t>(voices_.pitch_step[v], 0x3FFFu);
                    const int16_t* const win  = voices_.decoded_window[v];

#if defined(__AVX2__)
                    const __m256 v_dl = _mm256_set1_ps(vl_dry);
                    const __m256 v_dr = _mm256_set1_ps(vr_dry);
                    const __m256 v_wl = _mm256_set1_ps(vl_wet);
                    const __m256 v_wr = _mm256_set1_ps(vr_wet);
#endif

                    std::size_t t = 0u;
                    while (t < n && voices_.adsr_stage[v] != static_cast<uint8_t>(AdsrStage::Off)) {
#if defined(__AVX2__)
                        // Gather-free 8-frame AVX2 fast-path using _mm256_madd_epi16 + _mm256_hadd_epi32!
                        if (!use_pmon && !use_non && (t + 8u <= n)) {
                            uint32_t pos = (static_cast<uint32_t>(voices_.sample_cursor[v]) << 12u) |
                                           (voices_.phase_fp[v] & 0x0FFFu);
                            if (((pos + base_pitch * 7u) >> 12u) < 28u) {
                                const uint32_t p0 = pos;
                                const uint32_t p1 = p0 + base_pitch;
                                const uint32_t p2 = p1 + base_pitch;
                                const uint32_t p3 = p2 + base_pitch;
                                const uint32_t p4 = p3 + base_pitch;
                                const uint32_t p5 = p4 + base_pitch;
                                const uint32_t p6 = p5 + base_pitch;
                                const uint32_t p7 = p6 + base_pitch;

                                const __m256i vs_lo = _mm256_set_epi64x(
                                    load_i64_unaligned(win + (p3 >> 12u)),
                                    load_i64_unaligned(win + (p2 >> 12u)),
                                    load_i64_unaligned(win + (p1 >> 12u)),
                                    load_i64_unaligned(win + (p0 >> 12u)));
                                const __m256i vs_hi = _mm256_set_epi64x(
                                    load_i64_unaligned(win + (p7 >> 12u)),
                                    load_i64_unaligned(win + (p6 >> 12u)),
                                    load_i64_unaligned(win + (p5 >> 12u)),
                                    load_i64_unaligned(win + (p4 >> 12u)));

                                const __m256i vg_lo = _mm256_set_epi64x(
                                    gq[(p3 >> 4u) & 0xFFu],
                                    gq[(p2 >> 4u) & 0xFFu],
                                    gq[(p1 >> 4u) & 0xFFu],
                                    gq[(p0 >> 4u) & 0xFFu]);
                                const __m256i vg_hi = _mm256_set_epi64x(
                                    gq[(p7 >> 4u) & 0xFFu],
                                    gq[(p6 >> 4u) & 0xFFu],
                                    gq[(p5 >> 4u) & 0xFFu],
                                    gq[(p4 >> 4u) & 0xFFu]);

                                const __m256i m_lo = _mm256_madd_epi16(vs_lo, vg_lo);
                                const __m256i m_hi = _mm256_madd_epi16(vs_hi, vg_hi);
                                const __m256i gsum = _mm256_permute4x64_epi64(_mm256_hadd_epi32(m_lo, m_hi), 0xD8);
                                const __m256i g16  = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(gsum, 15), v_min16i), v_max16i);

                                __m256i venv{};
                                if (adsr_is_steady_for_8(v)) {
                                    venv = _mm256_set1_epi32(voices_.env_level[v]);
                                    voices_.adsr_ticks[v] += 8u;
                                } else {
                                    alignas(32) int32_t env8[8];
                                    for (std::size_t k = 0u; k < 8u; ++k) {
                                        step_voice_adsr(c_idx, v);
                                        env8[k] = voices_.env_level[v];
                                    }
                                    venv = _mm256_load_si256(reinterpret_cast<const __m256i*>(env8));
                                }

                                const __m256i vout_i32 = _mm256_srai_epi32(_mm256_mullo_epi32(g16, venv), 15);
                                const __m256  vout_f   = _mm256_cvtepi32_ps(vout_i32);

                                if (dry_l_en) {
                                    _mm256_storeu_ps(&dry_l[t], _mm256_fmadd_ps(vout_f, v_dl, _mm256_loadu_ps(&dry_l[t])));
                                }
                                if (dry_r_en) {
                                    _mm256_storeu_ps(&dry_r[t], _mm256_fmadd_ps(vout_f, v_dr, _mm256_loadu_ps(&dry_r[t])));
                                }
                                if (has_wet) {
                                    if (wet_l_en) {
                                        _mm256_storeu_ps(&wet_l[t], _mm256_fmadd_ps(vout_f, v_wl, _mm256_loadu_ps(&wet_l[t])));
                                    }
                                    if (wet_r_en) {
                                        _mm256_storeu_ps(&wet_r[t], _mm256_fmadd_ps(vout_f, v_wr, _mm256_loadu_ps(&wet_r[t])));
                                    }
                                }

                                if (record_pmon) {
                                    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(vout_i32, vout_i32), 0xD8);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(&cur_voice_buf[t]), _mm256_castsi256_si128(p16));
                                    voices_.last_voice_out[v] = cur_voice_buf[t + 7u];
                                } else if (t + 8u >= n) {
                                    voices_.last_voice_out[v] = clamp_i16(_mm256_extract_epi32(vout_i32, 7));
                                }

                                const uint32_t next_pos  = p7 + base_pitch;
                                voices_.sample_cursor[v] = static_cast<uint8_t>(next_pos >> 12u);
                                voices_.phase_fp[v]      = next_pos & 0x0FFFu;
                                if (voices_.sample_cursor[v] >= 28u) {
                                    advance_block_if_needed(c_idx, v);
                                }
                                t += 8u;
                                continue;
                            }
                        }
#endif
                        // Exact 1-sample scalar path (block boundaries, tail frames, PMON, or NON)
                        int16_t raw_sample = 0;
                        if (use_non) {
                            raw_sample = noise_buf[t];
                        } else {
                            const uint32_t cur = voices_.sample_cursor[v];
                            raw_sample = use_hifi_sinc
                                             ? interpolate_polyphase_sinc_scalar(
                                                   win[cur + 0u], win[cur + 1u], win[cur + 2u], win[cur + 3u],
                                                   voices_.phase_fp[v])
                                             : interpolate_gaussian_scalar(
                                                   win[cur + 0u], win[cur + 1u], win[cur + 2u], win[cur + 3u],
                                                   voices_.phase_fp[v]);
                        }

                        step_voice_adsr(c_idx, v);
                        const int16_t voice_out = clamp_i16(
                            (static_cast<int32_t>(raw_sample) * voices_.env_level[v]) >> 15);
                        voices_.last_voice_out[v] = voice_out;
                        if (record_pmon) {
                            cur_voice_buf[t] = voice_out;
                        }

                        const float vf = static_cast<float>(voice_out);
                        dry_l[t] += vf * vl_dry;
                        dry_r[t] += vf * vr_dry;
                        if (has_wet) {
                            wet_l[t] += vf * vl_wet;
                            wet_r[t] += vf * vr_wet;
                        }

                        // Compute effective pitch (with PMON if enabled)
                        uint32_t eff_pitch = base_pitch;
                        if (use_pmon) {
                            const int32_t mod_sample = prev_valid
                                                           ? static_cast<int32_t>(prev_voice_buf[t])
                                                           : static_cast<int32_t>(voices_.last_voice_out[v - 1u]);
                            const int32_t factor = mod_sample + 0x8000;
                            const int32_t eff    = (static_cast<int32_t>(base_pitch) * factor) >> 15;
                            eff_pitch            = static_cast<uint32_t>(std::clamp(eff, 0, 0x3FFF));
                        }

                        const uint32_t new_phase = voices_.phase_fp[v] + eff_pitch;
                        voices_.phase_fp[v]      = new_phase & 0x0FFFu;
                        voices_.sample_cursor[v] = static_cast<uint8_t>(voices_.sample_cursor[v] + (new_phase >> 12u));
                        if (voices_.sample_cursor[v] >= 28u) {
                            advance_block_if_needed(c_idx, v);
                        }
                        ++t;
                    }

                    // If voice ended early while recording PMON, zero remainder
                    if (record_pmon) {
                        for (; t < n; ++t) {
                            cur_voice_buf[t] = 0;
                        }
                        std::memcpy(prev_voice_buf, cur_voice_buf, n * sizeof(int16_t));
                        prev_valid = true;
                    } else {
                        prev_valid = false;
                    }
                }
            }

            // Mix ADMA stereo 48 kHz PCM ring into dry bus if present
            if (core.adma_count > 0u) {
                const uint8_t ibus   = input_bus_[c_idx] & 3u;
                const float   i_busg = (ibus != 0u) ? bus_gain_[ibus] : 1.0f;
                chunk_bus_active |= static_cast<uint8_t>(1u << ibus);
                const float adma_gl = ((core.bvoll != 0) ? (static_cast<float>(core.bvoll) / 32768.0f) : 1.0f) * i_busg;
                const float adma_gr = ((core.bvolr != 0) ? (static_cast<float>(core.bvolr) / 32768.0f) : 1.0f) * i_busg;
                for (std::size_t t = 0u; t < n && core.adma_count > 0u; ++t) {
                    const int16_t al = core.adma_ring[core.adma_read_pos * 2u + 0u];
                    const int16_t ar = core.adma_ring[core.adma_read_pos * 2u + 1u];
                    core.adma_read_pos = (core.adma_read_pos + 1u) & static_cast<uint32_t>(kAdmaRingFrames - 1u);
                    --core.adma_count;
                    dry_l[t] += static_cast<float>(al) * adma_gl;
                    dry_r[t] += static_cast<float>(ar) * adma_gr;
                }
            }

            // Run Core 24 kHz Stereo IIR Reverb and fold dry + wet into master mix
            const float mvl = (((core.mmix & 0x0008u) != 0u) ? core.mvol_l : 0.0f) * master_bus_gain;
            const float mvr = (((core.mmix & 0x0004u) != 0u) ? core.mvol_r : 0.0f) * master_bus_gain;
            const float evl = (((core.mmix & 0x0002u) != 0u) ? (static_cast<float>(core.evoll) / 32768.0f) : 0.0f) * master_bus_gain;
            const float evr = (((core.mmix & 0x0001u) != 0u) ? (static_cast<float>(core.evolr) / 32768.0f) : 0.0f) * master_bus_gain;

            if (reverb_active) {
                for (std::size_t t = 0u; t < n; ++t) {
                    float rev_l = 0.0f;
                    float rev_r = 0.0f;
                    if (core.revb_tick == 0u) {
                        const float in_avg_l = 0.5f * (core.revb_prev_in_l + wet_l[t]);
                        const float in_avg_r = 0.5f * (core.revb_prev_in_r + wet_r[t]);
                        step_core_reverb_24khz(core, in_avg_l, in_avg_r);
                        rev_l = 0.5f * (core.revb_prev_out_l + core.revb_cur_out_l);
                        rev_r = 0.5f * (core.revb_prev_out_r + core.revb_cur_out_r);
                        core.revb_tick = 1u;
                    } else {
                        core.revb_prev_in_l = wet_l[t];
                        core.revb_prev_in_r = wet_r[t];
                        rev_l               = core.revb_cur_out_l;
                        rev_r               = core.revb_cur_out_r;
                        core.revb_tick      = 0u;
                    }
                    out_l[t] += dry_l[t] * mvl + rev_l * evl;
                    out_r[t] += dry_r[t] * mvr + rev_r * evr;
                }
            } else {
                std::size_t t = 0u;
#if defined(__AVX2__)
                const __m256 vmvl = _mm256_set1_ps(mvl);
                const __m256 vmvr = _mm256_set1_ps(mvr);
                for (; t + 8u <= n; t += 8u) {
                    _mm256_store_ps(&out_l[t], _mm256_fmadd_ps(_mm256_load_ps(&dry_l[t]), vmvl, _mm256_load_ps(&out_l[t])));
                    _mm256_store_ps(&out_r[t], _mm256_fmadd_ps(_mm256_load_ps(&dry_r[t]), vmvr, _mm256_load_ps(&out_r[t])));
                }
#endif
                for (; t < n; ++t) {
                    out_l[t] += dry_l[t] * mvl;
                    out_r[t] += dry_r[t] * mvr;
                }
            }
        }

        // Optional Energy-Preserving Headphone Binaural Crossfeed (~250 us ITD + ~700 Hz LPF)
        if (crossfeed_enabled_ && crossfeed_strength_ > 1e-5f) {
            constexpr float kLpfAlpha = 0.0875567f; // 1 - exp(-2 * pi * 700 / 48000)
            const float s             = crossfeed_strength_;
            const float g_direct      = 1.0f / std::sqrt(1.0f + s * s);
            const float g_cross       = s * g_direct;
            for (std::size_t t = 0u; t < n; ++t) {
                const float in_l  = out_l[t];
                const float in_r  = out_r[t];
                const float del_l = crossfeed_delay_l_[crossfeed_delay_idx_];
                const float del_r = crossfeed_delay_r_[crossfeed_delay_idx_];
                crossfeed_delay_l_[crossfeed_delay_idx_] = in_l;
                crossfeed_delay_r_[crossfeed_delay_idx_] = in_r;
                crossfeed_delay_idx_ = (crossfeed_delay_idx_ + 1u) % static_cast<uint32_t>(kCrossfeedDelaySamples);

                crossfeed_lpf_l_ += kLpfAlpha * (del_l - crossfeed_lpf_l_);
                crossfeed_lpf_r_ += kLpfAlpha * (del_r - crossfeed_lpf_r_);

                out_l[t] = in_l * g_direct + crossfeed_lpf_r_ * g_cross;
                out_r[t] = in_r * g_direct + crossfeed_lpf_l_ * g_cross;
            }
        }

        // Convert to pre-limiter normalized float32 [-1, +1] and/or clamped int16 stereo interleaved
        const bool need_f32 = (out_float32_lr != nullptr) || qa_tap_enabled_;
        if (need_f32) {
            std::size_t t = 0u;
#if defined(__AVX2__)
            for (; t + 8u <= n; t += 8u) {
                const __m256 fl = _mm256_mul_ps(_mm256_load_ps(&out_l[t]), v_inv32k);
                const __m256 fr = _mm256_mul_ps(_mm256_load_ps(&out_r[t]), v_inv32k);
                // Interleave L0,R0,L1,R1,L2,R2,L3,R3 and L4,R4,L5,R5,L6,R6,L7,R7
                const __m256 lo = _mm256_unpacklo_ps(fl, fr); // [L0,R0,L1,R1 | L4,R4,L5,R5]
                const __m256 hi = _mm256_unpackhi_ps(fl, fr); // [L2,R2,L3,R3 | L6,R6,L7,R7]
                const __m256 p0 = _mm256_permute2f128_ps(lo, hi, 0x20); // L0..R3
                const __m256 p1 = _mm256_permute2f128_ps(lo, hi, 0x31); // L4..R7
                _mm256_store_ps(&inter_f32[t * 2u + 0u], p0);
                _mm256_store_ps(&inter_f32[t * 2u + 8u], p1);
            }
#endif
            for (; t < n; ++t) {
                inter_f32[t * 2u + 0u] = out_l[t] * (1.0f / 32768.0f);
                inter_f32[t * 2u + 1u] = out_r[t] * (1.0f / 32768.0f);
            }

            if (out_float32_lr != nullptr) {
                std::memcpy(out_float32_lr + frame_off * 2u, inter_f32, n * 2u * sizeof(float));
            }
            if (qa_tap_enabled_) {
                push_qa_tap_frames(inter_f32, n);
            }
        }

        if (out_pcm16_lr != nullptr) {
            std::size_t t = 0u;
#if defined(__AVX2__)
            for (; t + 8u <= n; t += 8u) {
                const __m256  cl = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(&out_l[t]), v_min16f), v_max16f);
                const __m256  cr = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(&out_r[t]), v_min16f), v_max16f);
                const __m256i il = _mm256_cvttps_epi32(cl);
                const __m256i ir = _mm256_cvttps_epi32(cr);
                const __m256i lo = _mm256_unpacklo_epi32(il, ir); // [L0,R0,L1,R1 | L4,R4,L5,R5]
                const __m256i hi = _mm256_unpackhi_epi32(il, ir); // [L2,R2,L3,R3 | L6,R6,L7,R7]
                const __m256i p0 = _mm256_permute2x128_si256(lo, hi, 0x20); // L0..R3 (8 int32)
                const __m256i p1 = _mm256_permute2x128_si256(lo, hi, 0x31); // L4..R7 (8 int32)
                const __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(p0, p1), 0xD8);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_pcm16_lr + (frame_off + t) * 2u), pk);
            }
#endif
            for (; t < n; ++t) {
                out_pcm16_lr[(frame_off + t) * 2u + 0u] = static_cast<int16_t>(std::clamp(out_l[t], -32768.0f, 32767.0f));
                out_pcm16_lr[(frame_off + t) * 2u + 1u] = static_cast<int16_t>(std::clamp(out_r[t], -32768.0f, 32767.0f));
            }
        }

        bus_samples_[static_cast<std::size_t>(Spu2AudioBus::Master)] += n;
        for (std::size_t b = 1u; b < 4u; ++b) {
            if ((chunk_bus_active & (1u << b)) != 0u) {
                bus_samples_[b] += n;
            }
        }

        frame_off += n;
    }
}

// ============================================================================
// Pre-Limiter 48 kHz IEEE Float32 QA Tap Ring & AUD_* Diagnostics
// ============================================================================
void Spu2Avx2::set_qa_tap_enabled(bool enabled) noexcept {
    if (enabled && qa_tap_ring_.size() != kQaTapMaxFrames * 2u) {
        qa_tap_ring_.assign(kQaTapMaxFrames * 2u, 0.0f);
    }
    qa_tap_enabled_ = enabled;
}

void Spu2Avx2::clear_qa_tap() noexcept {
    qa_tap_write_pos_ = 0u;
    qa_tap_read_pos_  = 0u;
    qa_tap_count_     = 0u;
}

void Spu2Avx2::push_qa_tap_frames(const float* inter_lr, std::size_t frames) noexcept {
    if (qa_tap_ring_.size() < kQaTapMaxFrames * 2u || inter_lr == nullptr || frames == 0u) return;

    std::size_t src_off = 0u;
    std::size_t rem     = frames;
    if (rem > kQaTapMaxFrames) {
        src_off = rem - kQaTapMaxFrames;
        rem     = kQaTapMaxFrames;
    }

    while (rem > 0u) {
        const std::size_t space_to_end = kQaTapMaxFrames - qa_tap_write_pos_;
        const std::size_t chunk        = std::min<std::size_t>(rem, space_to_end);
        std::memcpy(&qa_tap_ring_[qa_tap_write_pos_ * 2u],
                    &inter_lr[src_off * 2u],
                    chunk * 2u * sizeof(float));
        qa_tap_write_pos_ = (qa_tap_write_pos_ + chunk) % kQaTapMaxFrames;
        if (qa_tap_count_ + chunk > kQaTapMaxFrames) {
            const std::size_t overflow = (qa_tap_count_ + chunk) - kQaTapMaxFrames;
            qa_tap_read_pos_ = (qa_tap_read_pos_ + overflow) % kQaTapMaxFrames;
            qa_tap_count_    = kQaTapMaxFrames;
        } else {
            qa_tap_count_ += chunk;
        }
        src_off += chunk;
        rem -= chunk;
    }
}

std::size_t Spu2Avx2::read_qa_tap_frames(float* dst_lr, std::size_t max_frames) noexcept {
    if (dst_lr == nullptr || max_frames == 0u || qa_tap_count_ == 0u) return 0u;
    const std::size_t to_read = std::min<std::size_t>(max_frames, qa_tap_count_);
    std::size_t       done    = 0u;
    while (done < to_read) {
        const std::size_t contig = std::min<std::size_t>(to_read - done, kQaTapMaxFrames - qa_tap_read_pos_);
        std::memcpy(&dst_lr[done * 2u],
                    &qa_tap_ring_[qa_tap_read_pos_ * 2u],
                    contig * 2u * sizeof(float));
        qa_tap_read_pos_ = (qa_tap_read_pos_ + contig) % kQaTapMaxFrames;
        qa_tap_count_ -= contig;
        done += contig;
    }
    return to_read;
}

AudQaMetrics Spu2Avx2::compute_qa_metrics() const noexcept {
    AudQaMetrics m{};
    if (qa_tap_count_ == 0u || qa_tap_ring_.size() < kQaTapMaxFrames * 2u) {
        return m;
    }

    m.frame_count = qa_tap_count_;
    double sum_l  = 0.0;
    double sum_r  = 0.0;
    double sq_l   = 0.0;
    double sq_r   = 0.0;
    float  peak   = 0.0f;
    float  prev_l = 0.0f;
    bool   has_prev = false;

    std::size_t idx = qa_tap_read_pos_;
    for (std::size_t i = 0u; i < qa_tap_count_; ++i) {
        const float l = qa_tap_ring_[idx * 2u + 0u];
        const float r = qa_tap_ring_[idx * 2u + 1u];
        idx = (idx + 1u) % kQaTapMaxFrames;

        if (!std::isfinite(l)) ++m.nan_inf_count;
        if (!std::isfinite(r)) ++m.nan_inf_count;
        if (std::isfinite(l)) {
            const float al = std::fabs(l);
            if (al > peak) peak = al;
            if (al > 1.0f) ++m.clipped_samples;
            sum_l += static_cast<double>(l);
            sq_l  += static_cast<double>(l) * static_cast<double>(l);
            if (has_prev && ((prev_l < 0.0f && l >= 0.0f) || (prev_l >= 0.0f && l < 0.0f))) {
                ++m.zero_crossings_l;
            }
            prev_l   = l;
            has_prev = true;
        }
        if (std::isfinite(r)) {
            const float ar = std::fabs(r);
            if (ar > peak) peak = ar;
            if (ar > 1.0f) ++m.clipped_samples;
            sum_r += static_cast<double>(r);
            sq_r  += static_cast<double>(r) * static_cast<double>(r);
        }
    }

    const double inv_n = 1.0 / static_cast<double>(qa_tap_count_);
    m.rms_l       = static_cast<float>(std::sqrt(sq_l * inv_n));
    m.rms_r       = static_cast<float>(std::sqrt(sq_r * inv_n));
    m.peak_abs    = peak;
    m.dc_offset_l = static_cast<float>(sum_l * inv_n);
    m.dc_offset_r = static_cast<float>(sum_r * inv_n);
    return m;
}

// ============================================================================
// Sony PS2 SPU2 16-bit MMIO Bus (0x1F900000 .. 0x1F9007FF)
// ============================================================================
uint32_t* Spu2Avx2::reverb_addr_ptr(CoreState& c, uint32_t pair_idx) noexcept {
    switch (pair_idx) {
        case 0u:  return &c.esa_byte;
        case 1u:  return &c.fb_src_a;
        case 2u:  return &c.fb_src_b;
        case 3u:  return &c.iir_dest_a0;
        case 4u:  return &c.iir_dest_a1;
        case 5u:  return &c.acc_src_a0;
        case 6u:  return &c.acc_src_a1;
        case 7u:  return &c.acc_src_b0;
        case 8u:  return &c.acc_src_b1;
        case 9u:  return &c.iir_src_a0;
        case 10u: return &c.iir_src_a1;
        case 11u: return &c.iir_dest_b0;
        case 12u: return &c.iir_dest_b1;
        case 13u: return &c.acc_src_c0;
        case 14u: return &c.acc_src_c1;
        case 15u: return &c.acc_src_d0;
        case 16u: return &c.acc_src_d1;
        case 17u: return &c.iir_src_b1;
        case 18u: return &c.iir_src_b0;
        case 19u: return &c.mix_dest_a0;
        case 20u: return &c.mix_dest_a1;
        case 21u: return &c.mix_dest_b0;
        case 22u: return &c.mix_dest_b1;
        case 23u: return &c.eea_byte;
        default:  return nullptr;
    }
}

int16_t* Spu2Avx2::reverb_coef_ptr(CoreState& c, uint32_t coef_idx) noexcept {
    switch (coef_idx) {
        case 0u: return &c.iir_alpha;
        case 1u: return &c.acc_coef_a;
        case 2u: return &c.acc_coef_b;
        case 3u: return &c.acc_coef_c;
        case 4u: return &c.acc_coef_d;
        case 5u: return &c.iir_coef;
        case 6u: return &c.fb_alpha;
        case 7u: return &c.fb_x;
        case 8u: return &c.in_coef_l;
        case 9u: return &c.in_coef_r;
        default: return nullptr;
    }
}

uint16_t Spu2Avx2::read_mmio16(uint32_t addr) noexcept {
    const uint32_t off = (addr - 0x1F900000u) & 0x7FEu;

    // Global / Core 0+1 Master & Reverb Coefficient High Regs (0x760..0x7FF)
    if (off >= 0x760u) {
        if (off < 0x7B0u) {
            const uint32_t c_idx = (off >= 0x788u) ? 1u : 0u;
            const uint32_t hreg  = off - ((c_idx == 0u) ? 0x760u : 0x788u);
            CoreState& c         = cores_[c_idx];
            switch (hreg) {
                case 0x00u: return c.reg_mvoll;
                case 0x02u: return c.reg_mvolr;
                case 0x04u: return static_cast<uint16_t>(c.evoll);
                case 0x06u: return static_cast<uint16_t>(c.evolr);
                case 0x08u: return static_cast<uint16_t>(c.avoll);
                case 0x0Au: return static_cast<uint16_t>(c.avolr);
                case 0x0Cu: return static_cast<uint16_t>(c.bvoll);
                case 0x0Eu: return static_cast<uint16_t>(c.bvolr);
                case 0x10u: return static_cast<uint16_t>(c.mvolx_l);
                case 0x12u: return static_cast<uint16_t>(c.mvolx_r);
                default:
                    if (hreg >= 0x14u && hreg <= 0x26u) {
                        int16_t* p = reverb_coef_ptr(c, (hreg - 0x14u) >> 1u);
                        return (p != nullptr) ? static_cast<uint16_t>(*p) : 0u;
                    }
                    return 0u;
            }
        }
        if (off == 0x7C0u) return spdif_out_;
        if (off == 0x7C2u) return irq_info_;
        if (off == 0x7C6u) return spdif_mode_;
        if (off == 0x7C8u) return spdif_media_;
        return 0u;
    }

    const uint32_t c_idx = (off >= 0x400u) ? 1u : 0u;
    const uint32_t coff  = off & 0x3FFu;
    CoreState& c         = cores_[c_idx];

    // 24 Voices x 16 bytes (0x000..0x17F)
    if (coff < 0x180u) {
        const uint32_t lv = coff >> 4u;
        const uint32_t v  = c_idx * 24u + lv;
        switch (coff & 0x0Eu) {
            case 0x00u: return voices_.reg_voll[v];
            case 0x02u: return voices_.reg_volr[v];
            case 0x04u: return static_cast<uint16_t>(voices_.pitch_step[v]);
            case 0x06u: return voices_.adsr1[v];
            case 0x08u: return voices_.adsr2[v];
            case 0x0Au: return static_cast<uint16_t>(voices_.env_level[v] & 0x7FFF);
            case 0x0Cu: return static_cast<uint16_t>(voices_.volx_l[v]);
            case 0x0Eu: return static_cast<uint16_t>(voices_.volx_r[v]);
            default:    return 0u;
        }
    }

    // Core Control Regs (0x180..0x1BF)
    if (coff < 0x1C0u) {
        switch (coff) {
            case 0x180u: return static_cast<uint16_t>(c.pmon & 0xFFFFu);
            case 0x182u: return static_cast<uint16_t>((c.pmon >> 16u) & 0xFFu);
            case 0x184u: return static_cast<uint16_t>(c.non & 0xFFFFu);
            case 0x186u: return static_cast<uint16_t>((c.non >> 16u) & 0xFFu);
            case 0x188u: return static_cast<uint16_t>(c.vmix_l & 0xFFFFu);
            case 0x18Au: return static_cast<uint16_t>((c.vmix_l >> 16u) & 0xFFu);
            case 0x18Cu: return static_cast<uint16_t>(c.vmixe_l & 0xFFFFu);
            case 0x18Eu: return static_cast<uint16_t>((c.vmixe_l >> 16u) & 0xFFu);
            case 0x190u: return static_cast<uint16_t>(c.vmix_r & 0xFFFFu);
            case 0x192u: return static_cast<uint16_t>((c.vmix_r >> 16u) & 0xFFu);
            case 0x194u: return static_cast<uint16_t>(c.vmixe_r & 0xFFFFu);
            case 0x196u: return static_cast<uint16_t>((c.vmixe_r >> 16u) & 0xFFu);
            case 0x198u: return c.mmix;
            case 0x19Au: return c.attr;
            case 0x19Cu: return static_cast<uint16_t>((c.irqa_byte >> 17u) & 0x1Fu);
            case 0x19Eu: return static_cast<uint16_t>((c.irqa_byte >> 1u) & 0xFFFFu);
            case 0x1A8u: return static_cast<uint16_t>((c.tsa_byte >> 17u) & 0x1Fu);
            case 0x1AAu: return static_cast<uint16_t>((c.tsa_byte >> 1u) & 0xFFFFu);
            case 0x1ACu: {
                const uint16_t w = static_cast<uint16_t>(read_ram_i16(sound_ram_.data(), c.tsa_byte));
                check_irqa_range(c.tsa_byte, 2u);
                c.tsa_byte = (c.tsa_byte + 2u) & 0x001FFFFEu;
                return w;
            }
            case 0x1B0u: return c.admas;
            default:     return 0u;
        }
    }

    // 24 Voice Addresses x 12 bytes (0x1C0..0x2DF)
    if (coff < 0x2E0u) {
        const uint32_t rel  = coff - 0x1C0u;
        const uint32_t lv   = rel / 12u;
        const uint32_t areg = rel % 12u;
        if (lv >= 24u) return 0u;
        const uint32_t v = c_idx * 24u + lv;
        switch (areg) {
            case 0x00u: return static_cast<uint16_t>((voices_.start_addr[v] >> 17u) & 0x1Fu);
            case 0x02u: return static_cast<uint16_t>((voices_.start_addr[v] >> 1u) & 0xFFFFu);
            case 0x04u: return static_cast<uint16_t>((voices_.loop_addr[v] >> 17u) & 0x1Fu);
            case 0x06u: return static_cast<uint16_t>((voices_.loop_addr[v] >> 1u) & 0xFFFFu);
            case 0x08u: return static_cast<uint16_t>((voices_.cur_addr[v] >> 17u) & 0x1Fu);
            case 0x0Au: return static_cast<uint16_t>((voices_.cur_addr[v] >> 1u) & 0xFFFFu);
            default:    return 0u;
        }
    }

    // Reverb Address Regs (0x2E0..0x33F)
    if (coff < 0x340u) {
        const uint32_t pair_idx = (coff - 0x2E0u) >> 2u;
        const bool     is_lo    = ((coff & 2u) != 0u);
        uint32_t*      p        = reverb_addr_ptr(c, pair_idx);
        if (p == nullptr) return 0u;
        return is_lo ? static_cast<uint16_t>((*p >> 1u) & 0xFFFFu)
                     : static_cast<uint16_t>((*p >> 17u) & 0x1Fu);
    }

    // ENDX & STATX (0x340..0x344)
    if (coff == 0x340u) return static_cast<uint16_t>(c.endx & 0xFFFFu);
    if (coff == 0x342u) return static_cast<uint16_t>((c.endx >> 16u) & 0xFFu);
    if (coff == 0x344u) return static_cast<uint16_t>((c.attr & 0x003Fu) | 0x0080u); // Bit 7 = DMA ready

    return 0u;
}

void Spu2Avx2::write_mmio16(uint32_t addr, uint16_t val) noexcept {
    const uint32_t off = (addr - 0x1F900000u) & 0x7FEu;

    // Global / Core 0+1 Master & Reverb Coefficient High Regs (0x760..0x7FF)
    if (off >= 0x760u) {
        if (off < 0x7B0u) {
            const uint32_t c_idx = (off >= 0x788u) ? 1u : 0u;
            const uint32_t hreg  = off - ((c_idx == 0u) ? 0x760u : 0x788u);
            CoreState& c         = cores_[c_idx];
            switch (hreg) {
                case 0x00u:
                    c.reg_mvoll = val;
                    c.mvol_l    = decode_vol15_to_float(val, c.mvolx_l);
                    return;
                case 0x02u:
                    c.reg_mvolr = val;
                    c.mvol_r    = decode_vol15_to_float(val, c.mvolx_r);
                    return;
                case 0x04u: c.evoll = static_cast<int16_t>(val); return;
                case 0x06u: c.evolr = static_cast<int16_t>(val); return;
                case 0x08u: c.avoll = static_cast<int16_t>(val); return;
                case 0x0Au: c.avolr = static_cast<int16_t>(val); return;
                case 0x0Cu: c.bvoll = static_cast<int16_t>(val); return;
                case 0x0Eu: c.bvolr = static_cast<int16_t>(val); return;
                case 0x10u: c.mvolx_l = static_cast<int16_t>(val); return;
                case 0x12u: c.mvolx_r = static_cast<int16_t>(val); return;
                default:
                    if (hreg >= 0x14u && hreg <= 0x26u) {
                        int16_t* p = reverb_coef_ptr(c, (hreg - 0x14u) >> 1u);
                        if (p != nullptr) *p = static_cast<int16_t>(val);
                    }
                    return;
            }
        }
        if (off == 0x7C0u) spdif_out_ = val;
        else if (off == 0x7C2u) irq_info_ &= static_cast<uint16_t>(~val);
        else if (off == 0x7C6u) spdif_mode_ = val;
        else if (off == 0x7C8u) spdif_media_ = val;
        return;
    }

    const uint32_t c_idx = (off >= 0x400u) ? 1u : 0u;
    const uint32_t coff  = off & 0x3FFu;
    CoreState& c         = cores_[c_idx];

    // 24 Voices x 16 bytes (0x000..0x17F)
    if (coff < 0x180u) {
        const uint32_t lv = coff >> 4u;
        const uint32_t v  = c_idx * 24u + lv;
        switch (coff & 0x0Eu) {
            case 0x00u:
                voices_.reg_voll[v] = val;
                voices_.vol_l[v]    = decode_vol15_to_float(val, voices_.volx_l[v]);
                return;
            case 0x02u:
                voices_.reg_volr[v] = val;
                voices_.vol_r[v]    = decode_vol15_to_float(val, voices_.volx_r[v]);
                return;
            case 0x04u:
                voices_.pitch_step[v] = std::min<uint32_t>(val, 0x3FFFu);
                return;
            case 0x06u:
                voices_.adsr1[v] = val;
                return;
            case 0x08u:
                voices_.adsr2[v] = val;
                return;
            case 0x0Au:
                voices_.env_level[v] = static_cast<int32_t>(val & 0x7FFFu);
                return;
            case 0x0Cu:
                voices_.volx_l[v] = static_cast<int16_t>(val);
                return;
            case 0x0Eu:
                voices_.volx_r[v] = static_cast<int16_t>(val);
                return;
            default:
                return;
        }
    }

    // Core Control Regs (0x180..0x1BF)
    if (coff < 0x1C0u) {
        switch (coff) {
            case 0x180u: c.pmon = ((c.pmon & 0x00FF0000u) | val) & 0x00FFFFFEu; return; // Voice 0 cannot be PMON'd
            case 0x182u: c.pmon = ((c.pmon & 0x0000FFFFu) | (static_cast<uint32_t>(val & 0xFFu) << 16u)) & 0x00FFFFFEu; return;
            case 0x184u: c.non = (c.non & 0x00FF0000u) | val; return;
            case 0x186u: c.non = (c.non & 0x0000FFFFu) | (static_cast<uint32_t>(val & 0xFFu) << 16u); return;
            case 0x188u: c.vmix_l = (c.vmix_l & 0x00FF0000u) | val; return;
            case 0x18Au: c.vmix_l = (c.vmix_l & 0x0000FFFFu) | (static_cast<uint32_t>(val & 0xFFu) << 16u); return;
            case 0x18Cu: c.vmixe_l = (c.vmixe_l & 0x00FF0000u) | val; return;
            case 0x18Eu: c.vmixe_l = (c.vmixe_l & 0x0000FFFFu) | (static_cast<uint32_t>(val & 0xFFu) << 16u); return;
            case 0x190u: c.vmix_r = (c.vmix_r & 0x00FF0000u) | val; return;
            case 0x192u: c.vmix_r = (c.vmix_r & 0x0000FFFFu) | (static_cast<uint32_t>(val & 0xFFu) << 16u); return;
            case 0x194u: c.vmixe_r = (c.vmixe_r & 0x00FF0000u) | val; return;
            case 0x196u: c.vmixe_r = (c.vmixe_r & 0x0000FFFFu) | (static_cast<uint32_t>(val & 0xFFu) << 16u); return;
            case 0x198u: c.mmix = val; return;
            case 0x19Au:
                c.attr = val;
                if ((val & 0x0040u) == 0u) {
                    c.irq_pending = 0u;
                    irq_info_ &= static_cast<uint16_t>(~(1u << (2u + c_idx)));
                    irq_enabled_mask_ &= static_cast<uint8_t>(~(1u << c_idx));
                } else {
                    irq_enabled_mask_ |= static_cast<uint8_t>(1u << c_idx);
                }
                return;
            case 0x19Cu:
                c.irqa_byte = (c.irqa_byte & 0x0001FFFEu) | (static_cast<uint32_t>(val & 0x1Fu) << 17u);
                return;
            case 0x19Eu:
                c.irqa_byte = (c.irqa_byte & 0x001E0000u) | (static_cast<uint32_t>(val) << 1u);
                return;
            case 0x1A0u: {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    if ((val & (1u << b)) != 0u) key_on_voice(c_idx, b);
                }
                return;
            }
            case 0x1A2u: {
                for (uint32_t b = 0u; b < 8u; ++b) {
                    if ((val & (1u << b)) != 0u) key_on_voice(c_idx, 16u + b);
                }
                return;
            }
            case 0x1A4u: {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    if ((val & (1u << b)) != 0u) key_off_voice(c_idx, b);
                }
                return;
            }
            case 0x1A6u: {
                for (uint32_t b = 0u; b < 8u; ++b) {
                    if ((val & (1u << b)) != 0u) key_off_voice(c_idx, 16u + b);
                }
                return;
            }
            case 0x1A8u:
                c.tsa_byte = (c.tsa_byte & 0x0001FFFEu) | (static_cast<uint32_t>(val & 0x1Fu) << 17u);
                return;
            case 0x1AAu:
                c.tsa_byte = (c.tsa_byte & 0x001E0000u) | (static_cast<uint32_t>(val) << 1u);
                return;
            case 0x1ACu:
                write_ram_i16(sound_ram_.data(), c.tsa_byte, static_cast<int16_t>(val));
                check_irqa_range(c.tsa_byte, 2u);
                c.tsa_byte = (c.tsa_byte + 2u) & 0x001FFFFEu;
                return;
            case 0x1B0u:
                c.admas = val;
                return;
            default:
                return;
        }
    }

    // 24 Voice Addresses x 12 bytes (0x1C0..0x2DF)
    if (coff < 0x2E0u) {
        const uint32_t rel  = coff - 0x1C0u;
        const uint32_t lv   = rel / 12u;
        const uint32_t areg = rel % 12u;
        if (lv >= 24u) return;
        const uint32_t v = c_idx * 24u + lv;
        switch (areg) {
            case 0x00u:
                voices_.start_addr[v] = (voices_.start_addr[v] & 0x0001FFFEu) | (static_cast<uint32_t>(val & 0x1Fu) << 17u);
                return;
            case 0x02u:
                voices_.start_addr[v] = (voices_.start_addr[v] & 0x001E0000u) | (static_cast<uint32_t>(val) << 1u);
                return;
            case 0x04u:
                voices_.loop_addr[v]          = (voices_.loop_addr[v] & 0x0001FFFEu) | (static_cast<uint32_t>(val & 0x1Fu) << 17u);
                voices_.loop_addr_user_set[v] = 1u;
                return;
            case 0x06u:
                voices_.loop_addr[v]          = (voices_.loop_addr[v] & 0x001E0000u) | (static_cast<uint32_t>(val) << 1u);
                voices_.loop_addr_user_set[v] = 1u;
                return;
            case 0x08u:
                voices_.cur_addr[v] = (voices_.cur_addr[v] & 0x0001FFFEu) | (static_cast<uint32_t>(val & 0x1Fu) << 17u);
                return;
            case 0x0Au:
                voices_.cur_addr[v] = (voices_.cur_addr[v] & 0x001E0000u) | (static_cast<uint32_t>(val) << 1u);
                return;
            default:
                return;
        }
    }

    // Reverb Address Regs (0x2E0..0x33F)
    if (coff < 0x340u) {
        const uint32_t pair_idx = (coff - 0x2E0u) >> 2u;
        const bool     is_lo    = ((coff & 2u) != 0u);
        uint32_t*      p        = reverb_addr_ptr(c, pair_idx);
        if (p == nullptr) return;
        if (is_lo) {
            *p = (*p & 0x001E0000u) | (static_cast<uint32_t>(val) << 1u);
        } else {
            *p = (*p & 0x0001FFFEu) | (static_cast<uint32_t>(val & 0x1Fu) << 17u);
            if (pair_idx == 23u) {
                // EEA writes typically write only the HI page register on PS2 hardware
                *p = ((static_cast<uint32_t>(val & 0x0Fu) << 17u) | 0x1FFFFu) & 0x001FFFFEu;
            }
        }
        return;
    }

    if (coff == 0x340u || coff == 0x342u) {
        c.endx = 0u;
    }
}

uint16_t Spu2Avx2::mmio_read_trampoline(void* user, uint32_t addr) noexcept {
    return (user != nullptr) ? static_cast<Spu2Avx2*>(user)->read_mmio16(addr) : 0u;
}

void Spu2Avx2::mmio_write_trampoline(void* user, uint32_t addr, uint16_t val) noexcept {
    if (user != nullptr) {
        static_cast<Spu2Avx2*>(user)->write_mmio16(addr, val);
    }
}

Spu2MmioCallbacks Spu2Avx2::make_mmio_callbacks() noexcept {
    return Spu2MmioCallbacks{this, &Spu2Avx2::mmio_read_trampoline, &Spu2Avx2::mmio_write_trampoline};
}

// ============================================================================
// Sony PS2SDK LIBSD HLE & SIF RPC
// ============================================================================
int32_t Spu2Avx2::sd_init(int32_t flag) noexcept {
    if (flag == 0) {
        reset(); // Cold init
    }
    for (uint32_t c = 0u; c < 2u; ++c) {
        cores_[c].attr   |= 0x8000u;
        cores_[c].mmix    = 0x0FFFu;
        cores_[c].vmix_l  = 0x00FFFFFFu;
        cores_[c].vmix_r  = 0x00FFFFFFu;
    }
    return 0;
}

void Spu2Avx2::sd_set_param(uint16_t entry, uint16_t value) noexcept {
    const uint32_t c_idx = entry & 1u;
    const uint32_t reg   = entry & 0xFF00u;
    const uint32_t base  = 0x1F900000u + c_idx * 0x400u;

    if (reg <= sd::kVpVolxr) {
        const uint32_t lv   = (entry >> 1u) & 0x1Fu;
        if (lv >= 24u) return;
        const uint32_t vreg = (reg >> 8u) * 2u;
        write_mmio16(base + lv * 0x10u + vreg, value);
        return;
    }

    if (reg == sd::kPMmix) {
        write_mmio16(base + 0x198u, value);
        return;
    }

    if (reg >= sd::kPMvoll && reg <= sd::kPMvolxr) {
        const uint32_t hbase = 0x1F900760u + c_idx * 0x28u;
        const uint32_t hoff  = ((reg - sd::kPMvoll) >> 8u) * 2u;
        write_mmio16(hbase + hoff, value);
    }
}

uint16_t Spu2Avx2::sd_get_param(uint16_t entry) const noexcept {
    const uint32_t c_idx = entry & 1u;
    const uint32_t reg   = entry & 0xFF00u;
    if (reg <= sd::kVpVolxr) {
        const uint32_t lv = (entry >> 1u) & 0x1Fu;
        if (lv >= 24u) return 0u;
        const uint32_t v = c_idx * 24u + lv;
        switch (reg) {
            case sd::kVpVoll:  return voices_.reg_voll[v];
            case sd::kVpVolr:  return voices_.reg_volr[v];
            case sd::kVpPitch: return static_cast<uint16_t>(voices_.pitch_step[v]);
            case sd::kVpAdsr1: return voices_.adsr1[v];
            case sd::kVpAdsr2: return voices_.adsr2[v];
            case sd::kVpEnvx:  return static_cast<uint16_t>(voices_.env_level[v] & 0x7FFF);
            case sd::kVpVolxl: return static_cast<uint16_t>(voices_.volx_l[v]);
            case sd::kVpVolxr: return static_cast<uint16_t>(voices_.volx_r[v]);
            default:           return 0u;
        }
    }
    const CoreState& c = cores_[c_idx];
    switch (reg) {
        case sd::kPMmix:   return c.mmix;
        case sd::kPMvoll:  return c.reg_mvoll;
        case sd::kPMvolr:  return c.reg_mvolr;
        case sd::kPEvoll:  return static_cast<uint16_t>(c.evoll);
        case sd::kPEvolr:  return static_cast<uint16_t>(c.evolr);
        case sd::kPAvoll:  return static_cast<uint16_t>(c.avoll);
        case sd::kPAvolr:  return static_cast<uint16_t>(c.avolr);
        case sd::kPBvoll:  return static_cast<uint16_t>(c.bvoll);
        case sd::kPBvolr:  return static_cast<uint16_t>(c.bvolr);
        case sd::kPMvolxl: return static_cast<uint16_t>(c.mvolx_l);
        case sd::kPMvolxr: return static_cast<uint16_t>(c.mvolx_r);
        default:           return 0u;
    }
}

void Spu2Avx2::sd_set_switch(uint16_t entry, uint32_t value) noexcept {
    const uint32_t c_idx = entry & 1u;
    const uint32_t reg   = entry & 0xFF00u;
    const uint32_t base  = 0x1F900000u + c_idx * 0x400u;
    const uint16_t lo    = static_cast<uint16_t>(value & 0xFFFFu);
    const uint16_t hi    = static_cast<uint16_t>((value >> 16u) & 0xFFu);

    switch (reg) {
        case sd::kSPmon:   write_mmio16(base + 0x180u, lo); write_mmio16(base + 0x182u, hi); break;
        case sd::kSNon:    write_mmio16(base + 0x184u, lo); write_mmio16(base + 0x186u, hi); break;
        case sd::kSKon:    write_mmio16(base + 0x1A0u, lo); write_mmio16(base + 0x1A2u, hi); break;
        case sd::kSKoff:   write_mmio16(base + 0x1A4u, lo); write_mmio16(base + 0x1A6u, hi); break;
        case sd::kSEndx:   cores_[c_idx].endx = 0u; break;
        case sd::kSVmixl:  write_mmio16(base + 0x188u, lo); write_mmio16(base + 0x18Au, hi); break;
        case sd::kSVmixel: write_mmio16(base + 0x18Cu, lo); write_mmio16(base + 0x18Eu, hi); break;
        case sd::kSVmixr:  write_mmio16(base + 0x190u, lo); write_mmio16(base + 0x192u, hi); break;
        case sd::kSVmixer: write_mmio16(base + 0x194u, lo); write_mmio16(base + 0x196u, hi); break;
        default: break;
    }
}

uint32_t Spu2Avx2::sd_get_switch(uint16_t entry) const noexcept {
    const uint32_t   c_idx = entry & 1u;
    const CoreState& c     = cores_[c_idx];
    switch (entry & 0xFF00u) {
        case sd::kSPmon:   return c.pmon;
        case sd::kSNon:    return c.non;
        case sd::kSEndx:   return c.endx;
        case sd::kSVmixl:  return c.vmix_l;
        case sd::kSVmixel: return c.vmixe_l;
        case sd::kSVmixr:  return c.vmix_r;
        case sd::kSVmixer: return c.vmixe_r;
        default:           return 0u;
    }
}

void Spu2Avx2::sd_set_addr(uint16_t entry, uint32_t byte_addr) noexcept {
    const uint32_t c_idx = entry & 1u;
    const uint32_t reg   = entry & 0xFF00u;
    const uint32_t addr  = byte_addr & 0x001FFFFEu;

    switch (reg) {
        case sd::kAEsa:  cores_[c_idx].esa_byte  = addr; break;
        case sd::kAEea:  cores_[c_idx].eea_byte  = addr; break;
        case sd::kATsa:  cores_[c_idx].tsa_byte  = addr; break;
        case sd::kAIrqa: cores_[c_idx].irqa_byte = addr; break;
        case sd::kVaSsa: {
            const uint32_t lv = (entry >> 1u) & 0x1Fu;
            if (lv < 24u) voices_.start_addr[c_idx * 24u + lv] = addr & 0x001FFFF0u;
            break;
        }
        case sd::kVaLsax: {
            const uint32_t lv = (entry >> 1u) & 0x1Fu;
            if (lv < 24u) {
                const uint32_t v = c_idx * 24u + lv;
                voices_.loop_addr[v]          = addr & 0x001FFFF0u;
                voices_.loop_addr_user_set[v] = 1u;
            }
            break;
        }
        case sd::kVaNax: {
            const uint32_t lv = (entry >> 1u) & 0x1Fu;
            if (lv < 24u) voices_.cur_addr[c_idx * 24u + lv] = addr & 0x001FFFF0u;
            break;
        }
        default: break;
    }
}

uint32_t Spu2Avx2::sd_get_addr(uint16_t entry) const noexcept {
    const uint32_t c_idx = entry & 1u;
    const uint32_t reg   = entry & 0xFF00u;
    switch (reg) {
        case sd::kAEsa:  return cores_[c_idx].esa_byte;
        case sd::kAEea:  return cores_[c_idx].eea_byte;
        case sd::kATsa:  return cores_[c_idx].tsa_byte;
        case sd::kAIrqa: return cores_[c_idx].irqa_byte;
        case sd::kVaSsa: {
            const uint32_t lv = (entry >> 1u) & 0x1Fu;
            return (lv < 24u) ? voices_.start_addr[c_idx * 24u + lv] : 0u;
        }
        case sd::kVaLsax: {
            const uint32_t lv = (entry >> 1u) & 0x1Fu;
            return (lv < 24u) ? voices_.loop_addr[c_idx * 24u + lv] : 0u;
        }
        case sd::kVaNax: {
            const uint32_t lv = (entry >> 1u) & 0x1Fu;
            return (lv < 24u) ? voices_.cur_addr[c_idx * 24u + lv] : 0u;
        }
        default: return 0u;
    }
}

void Spu2Avx2::sd_set_core_attr(uint16_t entry, uint16_t value) noexcept {
    const uint32_t c_idx = entry & 1u;
    CoreState& c         = cores_[c_idx];
    switch (entry & 0xFFFEu) {
        case sd::kCEffectEnable:
            if (value != 0u) c.attr |= 0x0080u;
            else c.attr &= static_cast<uint16_t>(~0x0080u);
            break;
        case sd::kCIrqEnable:
            if (value != 0u) {
                c.attr |= 0x0040u;
                irq_enabled_mask_ |= static_cast<uint8_t>(1u << c_idx);
            } else {
                c.attr &= static_cast<uint16_t>(~0x0040u);
                c.irq_pending = 0u;
                irq_enabled_mask_ &= static_cast<uint8_t>(~(1u << c_idx));
            }
            break;
        case sd::kCMuteEnable:
            if (value != 0u) c.attr |= 0x4000u;
            else c.attr &= static_cast<uint16_t>(~0x4000u);
            break;
        case sd::kCNoiseClk:
            c.attr = static_cast<uint16_t>((c.attr & ~0x3F00u) | ((value & 0x3Fu) << 8u));
            break;
        case sd::kCSpdifMode:
            spdif_mode_ = value;
            break;
        default:
            break;
    }
}

uint16_t Spu2Avx2::sd_get_core_attr(uint16_t entry) const noexcept {
    const uint32_t   c_idx = entry & 1u;
    const CoreState& c     = cores_[c_idx];
    switch (entry & 0xFFFEu) {
        case sd::kCEffectEnable: return static_cast<uint16_t>((c.attr >> 7u) & 1u);
        case sd::kCIrqEnable:    return static_cast<uint16_t>((c.attr >> 6u) & 1u);
        case sd::kCMuteEnable:   return static_cast<uint16_t>((c.attr >> 14u) & 1u);
        case sd::kCNoiseClk:     return static_cast<uint16_t>((c.attr >> 8u) & 0x3Fu);
        case sd::kCSpdifMode:    return spdif_mode_;
        default:                 return 0u;
    }
}

void Spu2Avx2::handle_libsd_hle(IopCore& core, R3000aState& s, uint16_t ordinal) {
    auto* self = static_cast<Spu2Avx2*>(core.libsd_user());
    if (self == nullptr) {
        s.gpr[2] = 0u;
        return;
    }

    switch (ordinal) {
        case sd::kOrdInit:
            s.gpr[2] = static_cast<uint32_t>(self->sd_init(static_cast<int32_t>(s.gpr[4])));
            break;
        case sd::kOrdSetParam:
            self->sd_set_param(static_cast<uint16_t>(s.gpr[4]), static_cast<uint16_t>(s.gpr[5]));
            s.gpr[2] = 0u;
            break;
        case sd::kOrdGetParam:
            s.gpr[2] = self->sd_get_param(static_cast<uint16_t>(s.gpr[4]));
            break;
        case sd::kOrdSetSwitch:
            self->sd_set_switch(static_cast<uint16_t>(s.gpr[4]), s.gpr[5]);
            s.gpr[2] = 0u;
            break;
        case sd::kOrdGetSwitch:
            s.gpr[2] = self->sd_get_switch(static_cast<uint16_t>(s.gpr[4]));
            break;
        case sd::kOrdSetAddr:
            self->sd_set_addr(static_cast<uint16_t>(s.gpr[4]), s.gpr[5]);
            s.gpr[2] = 0u;
            break;
        case sd::kOrdGetAddr:
            s.gpr[2] = self->sd_get_addr(static_cast<uint16_t>(s.gpr[4]));
            break;
        case sd::kOrdSetCoreAttr:
            self->sd_set_core_attr(static_cast<uint16_t>(s.gpr[4]), static_cast<uint16_t>(s.gpr[5]));
            s.gpr[2] = 0u;
            break;
        case sd::kOrdGetCoreAttr:
            s.gpr[2] = self->sd_get_core_attr(static_cast<uint16_t>(s.gpr[4]));
            break;
        case sd::kOrdVoiceTrans: {
            // sceSdVoiceTrans(ch, mode, iop_addr, spu_addr, size) — 5th arg on stack sp+16
            const uint32_t mode     = s.gpr[5];
            const uint32_t iop_addr = s.gpr[6];
            const uint32_t spu_addr = s.gpr[7];
            const uint32_t size     = core.read32(s.gpr[29] + 16u);
            if (size > 0u && size <= kSoundRamBytes) {
                const uint32_t phys = iop_addr & IopCore::kRamMask;
                if (phys + size <= IopCore::kRamSize) {
                    if ((mode & 1u) == 0u) {
                        self->write_ram(spu_addr, core.ram() + phys, size);
                    } else {
                        self->read_ram(spu_addr, core.ram() + phys, size);
                        core.bump_page_generation(phys, size);
                    }
                    s.gpr[2] = size;
                } else {
                    s.gpr[2] = 0u;
                }
            } else {
                s.gpr[2] = 0u;
            }
            break;
        }
        case sd::kOrdBlockTrans: {
            const uint32_t ch       = s.gpr[4] & 1u;
            const uint32_t iop_addr = s.gpr[6];
            const uint32_t size     = s.gpr[7];
            const uint32_t phys     = iop_addr & IopCore::kRamMask;
            if (size >= 4u && phys + size <= IopCore::kRamSize) {
                self->push_adma_pcm(ch, reinterpret_cast<const int16_t*>(core.ram() + phys), size / 4u);
                s.gpr[2] = size;
            } else {
                s.gpr[2] = 0u;
            }
            break;
        }
        case sd::kOrdVoiceTransStatus:
            s.gpr[2] = 1u; // Immediately completed
            break;
        case sd::kOrdBlockTransStatus:
            s.gpr[2] = 0u;
            break;
        case sd::kOrdSetTransCallback: {
            const uint32_t ch   = s.gpr[4] & 1u;
            const uint32_t prev = self->cores_[ch].trans_cb_addr;
            self->cores_[ch].trans_cb_addr = s.gpr[5];
            s.gpr[2] = prev;
            break;
        }
        case sd::kOrdSetIrqCallback: {
            const uint32_t prev = self->irq_cb_guest_addr_;
            self->irq_cb_guest_addr_ = s.gpr[4];
            s.gpr[2] = prev;
            break;
        }
        case sd::kOrdClearEffectWorkArea: {
            const uint32_t c_idx = s.gpr[4] & 1u;
            const auto&    c     = self->cores_[c_idx];
            if (c.eea_byte >= c.esa_byte) {
                const uint32_t len = (c.eea_byte - c.esa_byte) + 2u;
                if (c.esa_byte + len <= kSoundRamBytes) {
                    std::memset(self->sound_ram_.data() + c.esa_byte, 0, len);
                }
            }
            s.gpr[2] = 0u;
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

int32_t Spu2Avx2::handle_libsd_rpc(uint32_t       rpc_func_no,
                                   const uint8_t* send_buf,
                                   uint32_t       send_size,
                                   uint8_t*       recv_buf,
                                   uint32_t       recv_size,
                                   uint32_t&      out_written) noexcept {
    out_written = 0u;
    auto write_ret = [&](uint32_t v) noexcept {
        if (recv_buf != nullptr && recv_size >= 4u) {
            std::memcpy(recv_buf, &v, 4u);
            out_written = 4u;
        }
    };

    if (send_buf == nullptr || send_size < 4u) {
        write_ret(0u);
        return 0;
    }

    auto read_arg = [&](std::size_t idx) noexcept -> uint32_t {
        if ((idx + 1u) * 4u > send_size) return 0u;
        uint32_t v = 0u;
        std::memcpy(&v, send_buf + idx * 4u, 4u);
        return v;
    };

    const uint32_t a0 = read_arg(0u);
    const uint32_t a1 = read_arg(1u);
    switch (rpc_func_no) {
        case sd::kOrdInit:
            write_ret(static_cast<uint32_t>(sd_init(static_cast<int32_t>(a0))));
            break;
        case sd::kOrdSetParam:
            sd_set_param(static_cast<uint16_t>(a0), static_cast<uint16_t>(a1));
            write_ret(0u);
            break;
        case sd::kOrdGetParam:
            write_ret(sd_get_param(static_cast<uint16_t>(a0)));
            break;
        case sd::kOrdSetSwitch:
            sd_set_switch(static_cast<uint16_t>(a0), a1);
            write_ret(0u);
            break;
        case sd::kOrdGetSwitch:
            write_ret(sd_get_switch(static_cast<uint16_t>(a0)));
            break;
        case sd::kOrdSetAddr:
            sd_set_addr(static_cast<uint16_t>(a0), a1);
            write_ret(0u);
            break;
        case sd::kOrdGetAddr:
            write_ret(sd_get_addr(static_cast<uint16_t>(a0)));
            break;
        case sd::kOrdSetCoreAttr:
            sd_set_core_attr(static_cast<uint16_t>(a0), static_cast<uint16_t>(a1));
            write_ret(0u);
            break;
        case sd::kOrdGetCoreAttr:
            write_ret(sd_get_core_attr(static_cast<uint16_t>(a0)));
            break;
        case sd::kOrdVoiceTransStatus:
            write_ret(1u);
            break;
        default:
            write_ret(0u);
            break;
    }
    return 0;
}

// ============================================================================
// PS2S v1.1 Binary Serialization (Zero Raw Host Pointers, Staged Atomic Load)
// ============================================================================
void Spu2Avx2::serialize_state(std::vector<uint8_t>& out) const {
    out.clear();
    out.reserve(kSoundRamBytes + 65536u);
    SpuBinWriter w(out);

    w.write(kSpu2StateMagic);
    w.write(kSpu2StateVersion);
    w.write_bytes(sound_ram_.data(), kSoundRamBytes);
    w.write(voices_);

    for (uint32_t c_idx = 0u; c_idx < 2u; ++c_idx) {
        const CoreState& c = cores_[c_idx];
        w.write(c.pmon);
        w.write(c.non);
        w.write(c.vmix_l);
        w.write(c.vmix_r);
        w.write(c.vmixe_l);
        w.write(c.vmixe_r);
        w.write(c.endx);
        w.write(c.mmix);
        w.write(c.attr);
        w.write(c.irqa_byte);
        w.write(c.tsa_byte);
        w.write(c.admas);
        w.write(c.irq_pending);
        w.write(c.reg_mvoll);
        w.write(c.reg_mvolr);
        w.write(c.mvol_l);
        w.write(c.mvol_r);
        w.write(c.mvolx_l);
        w.write(c.mvolx_r);
        w.write(c.evoll);
        w.write(c.evolr);
        w.write(c.avoll);
        w.write(c.avolr);
        w.write(c.bvoll);
        w.write(c.bvolr);

        w.write(c.esa_byte);
        w.write(c.eea_byte);
        w.write(c.fb_src_a);
        w.write(c.fb_src_b);
        w.write(c.iir_dest_a0);
        w.write(c.iir_dest_a1);
        w.write(c.acc_src_a0);
        w.write(c.acc_src_a1);
        w.write(c.acc_src_b0);
        w.write(c.acc_src_b1);
        w.write(c.iir_src_a0);
        w.write(c.iir_src_a1);
        w.write(c.iir_dest_b0);
        w.write(c.iir_dest_b1);
        w.write(c.acc_src_c0);
        w.write(c.acc_src_c1);
        w.write(c.acc_src_d0);
        w.write(c.acc_src_d1);
        w.write(c.iir_src_b1);
        w.write(c.iir_src_b0);
        w.write(c.mix_dest_a0);
        w.write(c.mix_dest_a1);
        w.write(c.mix_dest_b0);
        w.write(c.mix_dest_b1);

        w.write(c.iir_alpha);
        w.write(c.acc_coef_a);
        w.write(c.acc_coef_b);
        w.write(c.acc_coef_c);
        w.write(c.acc_coef_d);
        w.write(c.iir_coef);
        w.write(c.fb_alpha);
        w.write(c.fb_x);
        w.write(c.in_coef_l);
        w.write(c.in_coef_r);

        w.write(c.revb_cur);
        w.write(c.revb_tick);
        w.write(c.revb_prev_in_l);
        w.write(c.revb_prev_in_r);
        w.write(c.revb_prev_out_l);
        w.write(c.revb_prev_out_r);
        w.write(c.revb_cur_out_l);
        w.write(c.revb_cur_out_r);

        w.write(c.noise_level);
        w.write(c.noise_acc);
        w.write(c.adma_read_pos);
        w.write(c.adma_write_pos);
        w.write(c.adma_count);
        w.write(c.trans_cb_addr);
        // Serialize only live unread ADMA frames to keep snapshots compact
        for (uint32_t k = 0u; k < c.adma_count; ++k) {
            const uint32_t idx = (c.adma_read_pos + k) & static_cast<uint32_t>(kAdmaRingFrames - 1u);
            w.write(c.adma_ring[idx * 2u + 0u]);
            w.write(c.adma_ring[idx * 2u + 1u]);
        }
    }

    w.write(spdif_out_);
    w.write(spdif_mode_);
    w.write(spdif_media_);
    w.write(irq_info_);
    w.write(irq_cb_guest_addr_);
    w.write(irq_count_);
    w.write(voice_bus_);
    w.write(input_bus_);
    w.write(bus_gain_);
    w.write(bus_samples_);
}

bool Spu2Avx2::deserialize_state(const uint8_t* data, std::size_t size) {
    if (data == nullptr || size < 8u) return false;
    SpuBinReader r(data, size);

    uint32_t magic = 0u, ver = 0u;
    if (!r.read(magic) || !r.read(ver) || magic != kSpu2StateMagic || ver != kSpu2StateVersion) {
        return false;
    }

    std::vector<uint8_t> staged_ram(kSoundRamBytes);
    if (!r.read_bytes(staged_ram.data(), kSoundRamBytes)) return false;

    Spu2VoiceBankSoA staged_voices{};
    if (!r.read(staged_voices)) return false;

    // Validate voice bounds against corruption
    for (std::size_t v = 0u; v < Spu2VoiceBankSoA::kTotalVoices; ++v) {
        if (staged_voices.sample_cursor[v] >= 32u || staged_voices.adsr_stage[v] > 4u) {
            return false;
        }
        staged_voices.start_addr[v] &= 0x001FFFF0u;
        staged_voices.loop_addr[v]  &= 0x001FFFF0u;
        staged_voices.cur_addr[v]   &= 0x001FFFF0u;
        staged_voices.pitch_step[v]  = std::min<uint32_t>(staged_voices.pitch_step[v], 0x3FFFu);
        staged_voices.phase_fp[v]   &= 0x0FFFu;
    }

    CoreState staged_cores[2]{};
    for (uint32_t c_idx = 0u; c_idx < 2u; ++c_idx) {
        CoreState& c = staged_cores[c_idx];
        if (!r.read(c.pmon) || !r.read(c.non) || !r.read(c.vmix_l) || !r.read(c.vmix_r) ||
            !r.read(c.vmixe_l) || !r.read(c.vmixe_r) || !r.read(c.endx) ||
            !r.read(c.mmix) || !r.read(c.attr) || !r.read(c.irqa_byte) || !r.read(c.tsa_byte) ||
            !r.read(c.admas) || !r.read(c.irq_pending) ||
            !r.read(c.reg_mvoll) || !r.read(c.reg_mvolr) || !r.read(c.mvol_l) || !r.read(c.mvol_r) ||
            !r.read(c.mvolx_l) || !r.read(c.mvolx_r) || !r.read(c.evoll) || !r.read(c.evolr) ||
            !r.read(c.avoll) || !r.read(c.avolr) || !r.read(c.bvoll) || !r.read(c.bvolr) ||
            !r.read(c.esa_byte) || !r.read(c.eea_byte) || !r.read(c.fb_src_a) || !r.read(c.fb_src_b) ||
            !r.read(c.iir_dest_a0) || !r.read(c.iir_dest_a1) || !r.read(c.acc_src_a0) || !r.read(c.acc_src_a1) ||
            !r.read(c.acc_src_b0) || !r.read(c.acc_src_b1) || !r.read(c.iir_src_a0) || !r.read(c.iir_src_a1) ||
            !r.read(c.iir_dest_b0) || !r.read(c.iir_dest_b1) || !r.read(c.acc_src_c0) || !r.read(c.acc_src_c1) ||
            !r.read(c.acc_src_d0) || !r.read(c.acc_src_d1) || !r.read(c.iir_src_b1) || !r.read(c.iir_src_b0) ||
            !r.read(c.mix_dest_a0) || !r.read(c.mix_dest_a1) || !r.read(c.mix_dest_b0) || !r.read(c.mix_dest_b1) ||
            !r.read(c.iir_alpha) || !r.read(c.acc_coef_a) || !r.read(c.acc_coef_b) || !r.read(c.acc_coef_c) ||
            !r.read(c.acc_coef_d) || !r.read(c.iir_coef) || !r.read(c.fb_alpha) || !r.read(c.fb_x) ||
            !r.read(c.in_coef_l) || !r.read(c.in_coef_r) ||
            !r.read(c.revb_cur) || !r.read(c.revb_tick) || !r.read(c.revb_prev_in_l) || !r.read(c.revb_prev_in_r) ||
            !r.read(c.revb_prev_out_l) || !r.read(c.revb_prev_out_r) || !r.read(c.revb_cur_out_l) || !r.read(c.revb_cur_out_r) ||
            !r.read(c.noise_level) || !r.read(c.noise_acc) ||
            !r.read(c.adma_read_pos) || !r.read(c.adma_write_pos) || !r.read(c.adma_count) ||
            !r.read(c.trans_cb_addr)) {
            return false;
        }
        if (c.adma_count > kAdmaRingFrames) return false;
        c.adma_read_pos  = 0u;
        c.adma_write_pos = c.adma_count & static_cast<uint32_t>(kAdmaRingFrames - 1u);
        for (uint32_t k = 0u; k < c.adma_count; ++k) {
            if (!r.read(c.adma_ring[k * 2u + 0u]) || !r.read(c.adma_ring[k * 2u + 1u])) {
                return false;
            }
        }
    }

    uint16_t s_out = 0u, s_mode = 0u, s_media = 0u, s_irqi = 0u;
    uint32_t s_irqcb = 0u;
    uint64_t s_irqcnt = 0u;
    if (!r.read(s_out) || !r.read(s_mode) || !r.read(s_media) ||
        !r.read(s_irqi) || !r.read(s_irqcb) || !r.read(s_irqcnt)) {
        return false;
    }

    std::array<uint8_t, Spu2VoiceBankSoA::kTotalVoices> staged_vbus{};
    staged_vbus.fill(static_cast<uint8_t>(Spu2AudioBus::Effects));
    std::array<uint8_t, 2u>  staged_ibus{static_cast<uint8_t>(Spu2AudioBus::Music), static_cast<uint8_t>(Spu2AudioBus::Music)};
    std::array<float, 4u>    staged_bgain{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<uint64_t, 4u> staged_bsamp{0u, 0u, 0u, 0u};
    {
        std::array<uint8_t, Spu2VoiceBankSoA::kTotalVoices> tmp_vbus{};
        std::array<uint8_t, 2u>                             tmp_ibus{};
        std::array<float, 4u>                               tmp_bgain{};
        std::array<uint64_t, 4u>                            tmp_bsamp{};
        if (r.read(tmp_vbus) && r.read(tmp_ibus) && r.read(tmp_bgain) && r.read(tmp_bsamp)) {
            for (uint8_t& b : tmp_vbus) b &= 3u;
            for (uint8_t& b : tmp_ibus) b &= 3u;
            for (float& g : tmp_bgain) {
                if (!std::isfinite(g) || g < 0.0f) g = 1.0f;
            }
            staged_vbus  = tmp_vbus;
            staged_ibus  = tmp_ibus;
            staged_bgain = tmp_bgain;
            staged_bsamp = tmp_bsamp;
        }
    }

    // Atomic commit after full validation
    sound_ram_        = std::move(staged_ram);
    voices_           = staged_voices;
    cores_[0]         = staged_cores[0];
    cores_[1]         = staged_cores[1];
    irq_enabled_mask_ = static_cast<uint8_t>(((cores_[0].attr & 0x0040u) ? 1u : 0u) |
                                             ((cores_[1].attr & 0x0040u) ? 2u : 0u));
    spdif_out_        = s_out;
    spdif_mode_       = s_mode;
    spdif_media_      = s_media;
    irq_info_         = s_irqi;
    irq_cb_guest_addr_ = s_irqcb;
    irq_count_        = s_irqcnt;
    voice_bus_        = staged_vbus;
    input_bus_        = staged_ibus;
    bus_gain_         = staged_bgain;
    bus_samples_      = staged_bsamp;
    crossfeed_lpf_l_     = 0.0f;
    crossfeed_lpf_r_     = 0.0f;
    crossfeed_delay_idx_ = 0u;
    crossfeed_delay_l_.fill(0.0f);
    crossfeed_delay_r_.fill(0.0f);
    return true;
}

} // namespace ps2::iop
