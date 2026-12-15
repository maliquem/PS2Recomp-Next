// tests/ps2_phase1_phase2_tests.cpp
// Suíte de Testes Unitários C++20/AVX2 — Fases 1 e 2 (PS2 Static Recomp Engine)
//
// Modos de Compilação Suportados para o Agente Neon:
//   1) Standalone (zero dependências externas, roda antes mesmo do CMake/GTest existir):
//      g++ -std=c++20 -O2 -mavx2 -mfma -Wall -Wextra -Werror -pthread tests/ps2_phase1_phase2_tests.cpp -o run_tests && ./run_tests
//
//   2) Contra os headers reais do repositório (assim que include/ estiver implementado):
//      g++ -std=c++20 -O2 -mavx2 -mfma -Wall -Wextra -Werror -pthread -Iinclude tests/ps2_phase1_phase2_tests.cpp src/vif_vu1/vif1_unpack_avx2.cpp -o run_tests && ./run_tests
//
//   3) Integrado ao GoogleTest via CMake (defina -DPS2_USE_GTEST=1 e linke GTest::gtest_main):
//      Usa nativamente as macros TEST / EXPECT_* / ASSERT_* do GoogleTest.

#include <immintrin.h>
#include <xmmintrin.h>
#include <pmmintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <thread>
#include <type_traits>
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
// 1. INCLUSÃO AUTOMÁTICA DOS HEADERS DO REPOSITÓRIO OU CONTRATO EMBUTIDO
// ============================================================================
#if __has_include("common/simd_ps2_math.hpp")
#include "common/simd_ps2_math.hpp"
#else
namespace ps2::vu1 {

inline void init_thread_fp_mode() noexcept {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
}

[[gnu::always_inline]] inline __m128 vu_clamp_finite(__m128 v) noexcept {
    const __m128 max_v   = _mm_set1_ps(3.402823466e+38f);
    const __m128 min_v   = _mm_set1_ps(-3.402823466e+38f);
    const __m128 not_nan = _mm_cmpord_ps(v, v);
    v = _mm_and_ps(v, not_nan);
    return _mm_min_ps(_mm_max_ps(v, min_v), max_v);
}

[[gnu::always_inline]] inline float vu_div(float num, float den) noexcept {
    const uint32_t n_bits = std::bit_cast<uint32_t>(num);
    const uint32_t d_bits = std::bit_cast<uint32_t>(den);
    const uint32_t sign   = (n_bits ^ d_bits) & 0x80000000u;
    if ((d_bits & 0x7F800000u) == 0u) [[unlikely]] {
        return std::bit_cast<float>(sign | 0x7F7FFFFFu);
    }
    const float res = num / den;
    const uint32_t r_bits = std::bit_cast<uint32_t>(res);
    if ((r_bits & 0x7F800000u) == 0x7F800000u) [[unlikely]] {
        return std::bit_cast<float>(sign | 0x7F7FFFFFu);
    }
    return res;
}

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

} // namespace ps2::vu1
#endif

#if __has_include("common/spsc_queue.hpp")
#include "common/spsc_queue.hpp"
#else
namespace ps2::runtime {

template <typename T, std::size_t CapacityPow2>
requires ((CapacityPow2 & (CapacityPow2 - 1)) == 0) && std::is_trivially_copyable_v<T>
class SpscRingQueue {
    static constexpr std::size_t kMask = CapacityPow2 - 1;

    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::size_t cached_tail_{0};

    alignas(64) std::atomic<std::size_t> tail_{0};
    alignas(64) std::size_t cached_head_{0};

    alignas(64) T slots_[CapacityPow2]{};

public:
    [[nodiscard]] bool try_push(const T& item) noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h - cached_tail_ == CapacityPow2) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (h - cached_tail_ == CapacityPow2) {
                return false;
            }
        }
        slots_[h & kMask] = item;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool try_pop(T& out) noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (cached_head_ == t) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (cached_head_ == t) {
                return false;
            }
        }
        out = slots_[t & kMask];
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }
};

class FrameLinearArena {
    uint8_t*    base_     = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_   = 0;

public:
    void init(uint8_t* backing_mem, std::size_t cap_bytes) noexcept {
        base_     = backing_mem;
        capacity_ = cap_bytes;
        offset_   = 0;
    }

    void reset() noexcept { offset_ = 0; }

    [[nodiscard]] uint8_t* alloc_aligned(std::size_t bytes, std::size_t align = 16) noexcept {
        const std::size_t aligned = (offset_ + (align - 1)) & ~(align - 1);
        if (aligned + bytes > capacity_) [[unlikely]] return nullptr;
        offset_ = aligned + bytes;
        return base_ + aligned;
    }
};

} // namespace ps2::runtime
#endif

#if __has_include("vif_vu1/vif1_unpack.hpp")
#include "vif_vu1/vif1_unpack.hpp"
#else
namespace ps2::vif1 {

struct VIF1State {
    uint8_t  cl   = 1;
    uint8_t  wl   = 1;
    uint8_t  mode = 0;
    uint32_t mask = 0;
    alignas(16) int32_t row[4]{0, 0, 0, 0};
    alignas(16) int32_t col[4]{0, 0, 0, 0};

    uint16_t base   = 0;
    uint16_t offset = 0;
    uint16_t tops   = 0;
    uint16_t top    = 0;
    uint16_t itop   = 0;
    bool     dbf    = false;

    inline void latch_on_mscal(uint16_t& out_vu_top, uint16_t& out_vu_itop) noexcept {
        top         = tops & 0x3FFu;
        out_vu_top  = top;
        out_vu_itop = itop & 0x3FFu;
        if (dbf) {
            dbf  = false;
            tops = base & 0x3FFu;
        } else {
            dbf  = true;
            tops = (base + offset) & 0x3FFu;
        }
    }
};

[[gnu::always_inline]] inline void apply_mode_and_mask_qword(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint16_t dst_qw,
    uint32_t write_cycle_idx,
    __m128i unpacked_data,
    bool use_mask) noexcept
{
    dst_qw &= 0x3FFu;
    const uint32_t cyc = std::min<uint32_t>(write_cycle_idx, 3u);
    const uint8_t cyc_mask = use_mask ? static_cast<uint8_t>((st.mask >> (cyc * 8u)) & 0xFFu) : 0u;

    __m128i r_vec       = _mm_load_si128(reinterpret_cast<const __m128i*>(st.row));
    const __m128i old_m = _mm_load_si128(&vu_mem_qwords[dst_qw]);

    __m128i data_after_mod = unpacked_data;
    if (st.mode == 1u || st.mode == 2u) {
        data_after_mod = _mm_add_epi32(unpacked_data, r_vec);
    }

    if (cyc_mask == 0u) [[likely]] {
        _mm_store_si128(&vu_mem_qwords[dst_qw], data_after_mod);
        if (st.mode == 2u) {
            _mm_store_si128(reinterpret_cast<__m128i*>(st.row), data_after_mod);
        } else if (st.mode == 3u) {
            _mm_store_si128(reinterpret_cast<__m128i*>(st.row), unpacked_data);
        }
        return;
    }

    alignas(16) int32_t d_arr[4], r_arr[4], old_arr[4], raw_arr[4], out_arr[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(d_arr), data_after_mod);
    _mm_store_si128(reinterpret_cast<__m128i*>(r_arr), r_vec);
    _mm_store_si128(reinterpret_cast<__m128i*>(old_arr), old_m);
    _mm_store_si128(reinterpret_cast<__m128i*>(raw_arr), unpacked_data);

    for (int ch = 0; ch < 4; ++ch) {
        const uint8_t m = (cyc_mask >> (ch * 2)) & 0x3u;
        switch (m) {
            case 0:
                out_arr[ch] = d_arr[ch];
                if (st.mode == 2u) st.row[ch] = d_arr[ch];
                else if (st.mode == 3u) st.row[ch] = raw_arr[ch];
                break;
            case 1: out_arr[ch] = r_arr[ch]; break;
            case 2: out_arr[ch] = st.col[cyc]; break;
            case 3: out_arr[ch] = old_arr[ch]; break;
        }
    }
    _mm_store_si128(&vu_mem_qwords[dst_qw], _mm_load_si128(reinterpret_cast<const __m128i*>(out_arr)));
}

[[gnu::always_inline]] inline const uint8_t* decode_one_vector(
    const uint8_t* src, uint8_t vn, uint8_t vl, bool usn, __m128i& out) noexcept
{
    const uint32_t fmt = (static_cast<uint32_t>(vn) << 2) | vl;
    switch (fmt) {
        case 0x0: {
            int32_t v; std::memcpy(&v, src, 4);
            out = _mm_set1_epi32(v);
            return src + 4;
        }
        case 0x1: {
            uint16_t u; std::memcpy(&u, src, 2);
            const int32_t v = usn ? static_cast<int32_t>(u) : static_cast<int32_t>(static_cast<int16_t>(u));
            out = _mm_set1_epi32(v);
            return src + 2;
        }
        case 0x2: {
            const uint8_t u = *src;
            const int32_t v = usn ? static_cast<int32_t>(u) : static_cast<int32_t>(static_cast<int8_t>(u));
            out = _mm_set1_epi32(v);
            return src + 1;
        }
        case 0x4: {
            uint64_t u; std::memcpy(&u, src, 8);
            out = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            return src + 8;
        }
        case 0x5: {
            uint32_t u; std::memcpy(&u, src, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 4;
        }
        case 0x6: {
            uint16_t u; std::memcpy(&u, src, 2);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 2;
        }
        case 0x8: {
            int32_t tmp[4]{0, 0, 0, 0};
            std::memcpy(tmp, src, 12);
            out = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
            return src + 12;
        }
        case 0x9: {
            uint8_t tmp[8]{};
            std::memcpy(tmp, src, 6);
            uint64_t u; std::memcpy(&u, tmp, 8);
            const __m128i raw = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 6;
        }
        case 0xA: {
            uint8_t tmp[4]{src[0], src[1], src[2], 0};
            uint32_t u; std::memcpy(&u, tmp, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 3;
        }
        case 0xC: {
            out = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            return src + 16;
        }
        case 0xD: {
            uint64_t u; std::memcpy(&u, src, 8);
            const __m128i raw = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 8;
        }
        case 0xE: {
            uint32_t u; std::memcpy(&u, src, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 4;
        }
        case 0xF: {
            uint16_t w; std::memcpy(&w, src, 2);
            out = _mm_setr_epi32(w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F, (w >> 15) & 0x1);
            return src + 2;
        }
        default:
            out = _mm_setzero_si128();
            return src;
    }
}

inline const uint8_t* execute_vif1_unpack(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint64_t* shadow_valid_mask,
    uint32_t vifcode,
    const uint8_t* payload_start) noexcept
{
    const uint8_t  cmd      = static_cast<uint8_t>((vifcode >> 24) & 0x7Fu);
    const bool     use_mask = (cmd & 0x10u) != 0u;
    const uint8_t  vn       = (cmd >> 2) & 0x3u;
    const uint8_t  vl       = cmd & 0x3u;
    const uint32_t num_qw   = ((vifcode >> 16) & 0xFFu) == 0u ? 256u : ((vifcode >> 16) & 0xFFu);
    const uint16_t imm      = static_cast<uint16_t>(vifcode & 0xFFFFu);
    const bool     flg_tops = (imm & 0x8000u) != 0u;
    const bool     usn      = (imm & 0x4000u) != 0u;

    uint16_t dst_addr = ((imm & 0x3FFu) + (flg_tops ? st.tops : 0u)) & 0x3FFu;
    const uint8_t cl = st.cl == 0 ? 1 : st.cl;
    const uint8_t wl = st.wl == 0 ? 1 : st.wl;

    const uint8_t* cur = payload_start;
    __m128i last_vec = _mm_setzero_si128();

    if (cl >= wl) {
        uint32_t written = 0;
        while (written < num_qw) {
            for (uint8_t w = 0; w < wl && written < num_qw; ++w, ++written) {
                cur = decode_one_vector(cur, vn, vl, usn, last_vec);
                const uint16_t a = dst_addr & 0x3FFu;
                shadow_valid_mask[a >> 6] &= ~(1ULL << (a & 63u));
                apply_mode_and_mask_qword(st, vu_mem_qwords, a, w, last_vec, use_mask);
                dst_addr = (dst_addr + 1u) & 0x3FFu;
            }
            if (written < num_qw) {
                dst_addr = (dst_addr + (cl - wl)) & 0x3FFu;
            }
        }
    } else {
        uint32_t written = 0;
        while (written < num_qw) {
            for (uint8_t w = 0; w < wl && written < num_qw; ++w, ++written) {
                if (w < cl) {
                    cur = decode_one_vector(cur, vn, vl, usn, last_vec);
                }
                const uint16_t a = dst_addr & 0x3FFu;
                shadow_valid_mask[a >> 6] &= ~(1ULL << (a & 63u));
                apply_mode_and_mask_qword(st, vu_mem_qwords, a, w, last_vec, use_mask);
                dst_addr = (dst_addr + 1u) & 0x3FFu;
            }
        }
    }

    const std::uintptr_t consumed = static_cast<std::uintptr_t>(cur - payload_start);
    const std::uintptr_t aligned  = (consumed + 3u) & ~std::uintptr_t(3u);
    return payload_start + aligned;
}

} // namespace ps2::vif1
#endif

// ============================================================================
// HELPERS DE INSPEÇÃO VETORIAL PARA OS TESTES
// ============================================================================
namespace {

struct alignas(16) Vec4i {
    int32_t x, y, z, w;
};

struct alignas(16) Vec4f {
    float x, y, z, w;
};

inline Vec4i unpack_i32(__m128i v) noexcept {
    Vec4i out{};
    _mm_store_si128(reinterpret_cast<__m128i*>(&out), v);
    return out;
}

inline Vec4i unpack_ps_as_i32(__m128 v) noexcept {
    return unpack_i32(_mm_castps_si128(v));
}

inline Vec4f unpack_f32(__m128 v) noexcept {
    Vec4f out{};
    _mm_store_ps(&out.x, v);
    return out;
}

constexpr uint32_t make_unpack_code(
    uint8_t vn, uint8_t vl, bool use_mask, uint8_t num, uint16_t addr, bool usn = false, bool flg_tops = false) noexcept
{
    const uint32_t cmd = 0x60u | (use_mask ? 0x10u : 0x00u) | ((vn & 3u) << 2) | (vl & 3u);
    const uint32_t imm = (addr & 0x3FFu) | (usn ? 0x4000u : 0u) | (flg_tops ? 0x8000u : 0u);
    return (cmd << 24) | (static_cast<uint32_t>(num) << 16) | imm;
}

constexpr uint64_t fnv1a_step(uint64_t h, uint64_t val) noexcept {
    h ^= val;
    h *= 1099511628211ULL;
    return h;
}

} // namespace

// ============================================================================
// FASE 1 — SUITE 1: MATEMÁTICA SIMD NÃO-IEEE 754 (FTZ/DAZ, DIV, FTOI4, CLIP)
// ============================================================================

TEST(SimdPs2MathTest, FlushToZeroAndDenormalsAreZeroedOnHardware) {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    // Usa volatile para impedir constant-folding IEEE-754 em tempo de compilação pelo GCC/Clang -O2
    volatile uint32_t raw_denorm = 0x00000001u;
    volatile float zero_f = 0.0f;
    const float denorm = std::bit_cast<float>(raw_denorm);
    const __m128 v_den = _mm_set1_ps(denorm);
    const __m128 sum   = _mm_add_ps(v_den, _mm_set1_ps(zero_f));
    const Vec4i bits   = unpack_ps_as_i32(sum);
    EXPECT_EQ(static_cast<uint32_t>(bits.x) & 0x7FFFFFFFu, 0u);

    volatile float tiny_f = 1.0e-25f;
    const __m128 tiny = _mm_set1_ps(tiny_f);
    const __m128 prod = _mm_mul_ps(tiny, tiny);
    const Vec4i pbits = unpack_ps_as_i32(prod);
    EXPECT_EQ(static_cast<uint32_t>(pbits.x) & 0x7FFFFFFFu, 0u);
}

TEST(SimdPs2MathTest, ClampFiniteSanitizesInfAndNaNWithoutCorruptingValidLanes) {
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan    = std::numeric_limits<float>::quiet_NaN();

    const __m128 dirty  = _mm_setr_ps(pos_inf, neg_inf, qnan, -42.5f);
    const __m128 clean  = ps2::vu1::vu_clamp_finite(dirty);
    const Vec4f  vals   = unpack_f32(clean);
    const Vec4i  raw    = unpack_ps_as_i32(clean);

    EXPECT_EQ(static_cast<uint32_t>(raw.x), 0x7F7FFFFFu);
    EXPECT_EQ(static_cast<uint32_t>(raw.y), 0xFF7FFFFFu);
    EXPECT_FLOAT_EQ(vals.z, 0.0f);
    EXPECT_FLOAT_EQ(vals.w, -42.5f);
}

TEST(SimdPs2MathTest, VuDivZeroAndOverflowFollowXorSignSaturation) {
    EXPECT_EQ(std::bit_cast<uint32_t>(ps2::vu1::vu_div(1.0f, +0.0f)), 0x7F7FFFFFu);
    EXPECT_EQ(std::bit_cast<uint32_t>(ps2::vu1::vu_div(1.0f, -0.0f)), 0xFF7FFFFFu);
    EXPECT_EQ(std::bit_cast<uint32_t>(ps2::vu1::vu_div(-1.0f, -0.0f)), 0x7F7FFFFFu);
    EXPECT_EQ(std::bit_cast<uint32_t>(ps2::vu1::vu_div(-0.0f, +0.0f)), 0xFF7FFFFFu);

    const float pos_denorm = std::bit_cast<float>(0x00000010u);
    EXPECT_EQ(std::bit_cast<uint32_t>(ps2::vu1::vu_div(-5.0f, pos_denorm)), 0xFF7FFFFFu);
    EXPECT_EQ(std::bit_cast<uint32_t>(ps2::vu1::vu_div(1.0e30f, 1.0e-30f)), 0x7F7FFFFFu);
    EXPECT_FLOAT_EQ(ps2::vu1::vu_div(15.0f, 3.0f), 5.0f);
}

TEST(SimdPs2MathTest, VuFtoi4PreventsX86IntegerIndefiniteBugAndTruncatesTowardZero) {
    const __m128 extreme = _mm_setr_ps(134217728.0f, 1.0e30f, -134217728.0f, -1.0e30f);
    const Vec4i  sat     = unpack_ps_as_i32(ps2::vu1::vu_ftoi4(extreme));

    EXPECT_EQ(sat.x, 0x7FFFFFFF);
    EXPECT_EQ(sat.y, 0x7FFFFFFF);
    EXPECT_EQ(sat.z, static_cast<int32_t>(0x80000000u));
    EXPECT_EQ(sat.w, static_cast<int32_t>(0x80000000u));

    const __m128 coords = _mm_setr_ps(2048.0625f, 2048.9375f, 0.124f, -0.124f);
    const Vec4i  fixed  = unpack_ps_as_i32(ps2::vu1::vu_ftoi4(coords));
    EXPECT_EQ(fixed.x, 2048 * 16 + 1);
    EXPECT_EQ(fixed.y, 2048 * 16 + 15);
    EXPECT_EQ(fixed.z, 1);
    EXPECT_EQ(fixed.w, -1);
}

TEST(SimdPs2MathTest, VuClipXyzWSixPlanesAndNegativeWAbsComparison) {
    const __m128 w_neg = _mm_setr_ps(0.0f, 0.0f, 0.0f, -10.0f);

    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps(10.0f, -10.0f, 10.0f, 1.0f), w_neg), 0x00u);

    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps( 10.1f,   0.0f,   0.0f, 1.0f), w_neg), 0x01u);
    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps(-10.1f,   0.0f,   0.0f, 1.0f), w_neg), 0x02u);
    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps(  0.0f,  10.1f,   0.0f, 1.0f), w_neg), 0x04u);
    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps(  0.0f, -10.1f,   0.0f, 1.0f), w_neg), 0x08u);
    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps(  0.0f,   0.0f,  10.1f, 1.0f), w_neg), 0x10u);
    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps(  0.0f,   0.0f, -10.1f, 1.0f), w_neg), 0x20u);

    EXPECT_EQ(ps2::vu1::vu_clip_xyz_w(_mm_setr_ps(-25.0f, 12.0f, -99.0f, 1.0f), w_neg), 0x26u);
}

// ============================================================================
// FASE 1 — SUITE 2: FILA SPSC LOCK-FREE MULTI-CORE & ARENA LINEAR DE DMA
// ============================================================================

struct DmaPacketDesc {
    uint64_t seq_id;
    uint32_t addr;
    uint32_t qwc;
};

TEST(LockFreeRuntimeTest, SpscCapacityBoundaryAndWrapAround) {
    ps2::runtime::SpscRingQueue<uint32_t, 8> q;
    for (uint32_t i = 0; i < 8; ++i) {
        EXPECT_TRUE(q.try_push(i + 100u));
    }
    EXPECT_FALSE(q.try_push(999u));

    for (uint32_t i = 0; i < 5; ++i) {
        uint32_t out = 0;
        ASSERT_TRUE(q.try_pop(out));
        EXPECT_EQ(out, i + 100u);
    }
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_TRUE(q.try_push(i + 200u));
    }
    EXPECT_FALSE(q.try_push(888u));

    const std::array<uint32_t, 8> expected{105, 106, 107, 200, 201, 202, 203, 204};
    for (uint32_t exp : expected) {
        uint32_t out = 0;
        ASSERT_TRUE(q.try_pop(out));
        EXPECT_EQ(out, exp);
    }
    uint32_t dummy = 0;
    EXPECT_FALSE(q.try_pop(dummy));
}

TEST(LockFreeRuntimeTest, SpscMultiThreadTwoMillionPacketsStrictOrderAndHashMatch) {
    constexpr uint64_t kTotalPackets = 2'000'000ULL;
    auto queue_ptr = std::make_unique<ps2::runtime::SpscRingQueue<DmaPacketDesc, 4096>>();

    uint64_t producer_hash = 14695981039346656037ULL;
    uint64_t consumer_hash = 14695981039346656037ULL;
    std::atomic<bool> order_ok{true};

    std::thread producer([&]() {
        for (uint64_t i = 1; i <= kTotalPackets; ++i) {
            DmaPacketDesc pkt{
                .seq_id = i,
                .addr   = static_cast<uint32_t>((i * 2654435761ULL) & 0x01FFFFF0ULL),
                .qwc    = static_cast<uint32_t>((i & 0xFFULL) + 1ULL),
            };
            producer_hash = fnv1a_step(producer_hash, pkt.seq_id ^ (uint64_t(pkt.addr) << 16) ^ pkt.qwc);
            while (!queue_ptr->try_push(pkt)) {
                _mm_pause();
            }
        }
    });

    std::thread consumer([&]() {
        uint64_t expected_seq = 1;
        while (expected_seq <= kTotalPackets) {
            DmaPacketDesc pkt{};
            if (queue_ptr->try_pop(pkt)) {
                if (pkt.seq_id != expected_seq) {
                    order_ok.store(false, std::memory_order_relaxed);
                }
                consumer_hash = fnv1a_step(consumer_hash, pkt.seq_id ^ (uint64_t(pkt.addr) << 16) ^ pkt.qwc);
                ++expected_seq;
            } else {
                _mm_pause();
            }
        }
    });

    producer.join();
    consumer.join();

    EXPECT_TRUE(order_ok.load());
    EXPECT_EQ(producer_hash, consumer_hash);
}

TEST(LockFreeRuntimeTest, FrameLinearArenaAlignmentAndReset) {
    alignas(64) std::array<uint8_t, 256> backing{};
    ps2::runtime::FrameLinearArena arena;
    arena.init(backing.data(), backing.size());

    uint8_t* p1 = arena.alloc_aligned(13, 16);
    ASSERT_TRUE(p1 != nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p1) % 16u, 0u);

    uint8_t* p2 = arena.alloc_aligned(64, 64);
    ASSERT_TRUE(p2 != nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p2) % 64u, 0u);

    EXPECT_TRUE(arena.alloc_aligned(200, 16) == nullptr);

    arena.reset();
    uint8_t* p3 = arena.alloc_aligned(200, 16);
    ASSERT_TRUE(p3 != nullptr);
    EXPECT_EQ(p3, backing.data());
}

// ============================================================================
// FASE 2 — SUITE 3: MOTOR VIF1 UNPACK AVX2 (TODOS OS FORMATOS, CL/WL, MASK, MODE)
// ============================================================================

class Vif1TestFixture {
public:
    ps2::vif1::VIF1State state{};
    alignas(32) __m128i vu_mem[1024]{};
    std::array<uint64_t, 16> shadow_mask{};

    Vif1TestFixture() {
        for (auto& qw : vu_mem) {
            qw = _mm_set1_epi32(0x11223344);
        }
        shadow_mask.fill(~0ULL);
    }

    [[nodiscard]] bool is_shadow_valid(uint16_t addr) const noexcept {
        return ((shadow_mask[(addr & 0x3FFu) >> 6] >> (addr & 63u)) & 1ULL) != 0ULL;
    }
};

TEST(Vif1UnpackAvx2Test, BroadcastFormatsS32S16S8SignedAndUnsigned) {
    Vif1TestFixture fx;

    const int32_t s32_val = -0x12345678;
    const uint8_t* end1 = ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(0, 0, false, 1, 10),
        reinterpret_cast<const uint8_t*>(&s32_val));
    EXPECT_EQ(end1 - reinterpret_cast<const uint8_t*>(&s32_val), 4);
    const Vec4i r32 = unpack_i32(fx.vu_mem[10]);
    EXPECT_EQ(r32.x, s32_val);
    EXPECT_EQ(r32.y, s32_val);
    EXPECT_EQ(r32.z, s32_val);
    EXPECT_EQ(r32.w, s32_val);
    EXPECT_FALSE(fx.is_shadow_valid(10));
    EXPECT_TRUE(fx.is_shadow_valid(11));

    const int16_t s16_stream[2]{-5, -1};
    const uint8_t* end2 = ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(0, 1, false, 2, 20, false),
        reinterpret_cast<const uint8_t*>(s16_stream));
    EXPECT_EQ(end2 - reinterpret_cast<const uint8_t*>(s16_stream), 4);
    EXPECT_EQ(unpack_i32(fx.vu_mem[20]).x, -5);
    EXPECT_EQ(unpack_i32(fx.vu_mem[21]).w, -1);

    ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(0, 1, false, 2, 22, true),
        reinterpret_cast<const uint8_t*>(s16_stream));
    EXPECT_EQ(unpack_i32(fx.vu_mem[22]).y, 65531);
    EXPECT_EQ(unpack_i32(fx.vu_mem[23]).z, 65535);

    const uint8_t s8_stream[4]{0x80, 0xAA, 0xBB, 0xCC};
    const uint8_t* end3 = ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(0, 2, false, 1, 30, false),
        s8_stream);
    EXPECT_EQ(end3 - s8_stream, 4);
    EXPECT_EQ(unpack_i32(fx.vu_mem[30]).x, -128);
}

TEST(Vif1UnpackAvx2Test, VectorFormatsV2V3V4AndV4_5BitExactWithPadding) {
    Vif1TestFixture fx;

    const int16_t v2_16[2]{-300, 450};
    ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(1, 1, false, 1, 40, false),
        reinterpret_cast<const uint8_t*>(v2_16));
    EXPECT_EQ(unpack_i32(fx.vu_mem[40]).x, -300);
    EXPECT_EQ(unpack_i32(fx.vu_mem[40]).y, 450);

    const uint16_t v3_16[10]{10, 20, 30, 40, 50, 60, 0xFFFF, 0x8000, 7, 0xDEAD};
    const uint8_t* end_v3_16 = ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(2, 1, false, 3, 50, true),
        reinterpret_cast<const uint8_t*>(v3_16));
    EXPECT_EQ(end_v3_16 - reinterpret_cast<const uint8_t*>(v3_16), 20);
    EXPECT_EQ(unpack_i32(fx.vu_mem[50]).z, 30);
    EXPECT_EQ(unpack_i32(fx.vu_mem[52]).x, 65535);
    EXPECT_EQ(unpack_i32(fx.vu_mem[52]).y, 32768);
    EXPECT_EQ(unpack_i32(fx.vu_mem[52]).z, 7);

    const int8_t v3_8[12]{-1, -2, -3, 10, 20, 30, -128, 127, 0, 0, 0, 0};
    const uint8_t* end_v3_8 = ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(2, 2, false, 3, 60, false),
        reinterpret_cast<const uint8_t*>(v3_8));
    EXPECT_EQ(end_v3_8 - reinterpret_cast<const uint8_t*>(v3_8), 12);
    EXPECT_EQ(unpack_i32(fx.vu_mem[62]).x, -128);
    EXPECT_EQ(unpack_i32(fx.vu_mem[62]).y, 127);

    const uint8_t v4_8[4]{128, 255, 64, 0x80};
    ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(3, 2, false, 1, 70, true),
        v4_8);
    const Vec4i c8 = unpack_i32(fx.vu_mem[70]);
    EXPECT_EQ(c8.x, 128);
    EXPECT_EQ(c8.y, 255);
    EXPECT_EQ(c8.z, 64);
    EXPECT_EQ(c8.w, 128);

    const uint16_t packed_5551[2]{
        static_cast<uint16_t>(31u | (17u << 5) | (9u << 10) | (1u << 15)),
        0u
    };
    const uint8_t* end_v45 = ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(3, 3, false, 1, 80, false),
        reinterpret_cast<const uint8_t*>(packed_5551));
    EXPECT_EQ(end_v45 - reinterpret_cast<const uint8_t*>(packed_5551), 4);
    const Vec4i c5 = unpack_i32(fx.vu_mem[80]);
    EXPECT_EQ(c5.x, 31);
    EXPECT_EQ(c5.y, 17);
    EXPECT_EQ(c5.z, 9);
    EXPECT_EQ(c5.w, 1);
}

TEST(Vif1UnpackAvx2Test, SkippingWriteInterleavesVerticesLeavingTemplateSlotsIntact) {
    Vif1TestFixture fx;
    fx.state.cl = 3;
    fx.state.wl = 1;

    const int32_t v4_stream[12]{
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12
    };

    ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(3, 0, false, 3, 100),
        reinterpret_cast<const uint8_t*>(v4_stream));

    EXPECT_EQ(unpack_i32(fx.vu_mem[100]).x, 1);
    EXPECT_EQ(unpack_i32(fx.vu_mem[101]).x, 0x11223344);
    EXPECT_EQ(unpack_i32(fx.vu_mem[102]).x, 0x11223344);
    EXPECT_EQ(unpack_i32(fx.vu_mem[103]).y, 6);
    EXPECT_EQ(unpack_i32(fx.vu_mem[104]).x, 0x11223344);
    EXPECT_EQ(unpack_i32(fx.vu_mem[106]).w, 12);
    EXPECT_TRUE(fx.is_shadow_valid(101));
    EXPECT_FALSE(fx.is_shadow_valid(103));
}

TEST(Vif1UnpackAvx2Test, FillingWriteWithMaskRowMaskColAndWriteProtect) {
    Vif1TestFixture fx;
    fx.state.cl = 1;
    fx.state.wl = 3;
    fx.state.row[0] = 1000; fx.state.row[1] = 2000; fx.state.row[2] = 3000; fx.state.row[3] = 4000;
    fx.state.col[0] = 77;   fx.state.col[1] = 88;   fx.state.col[2] = 99;   fx.state.col[3] = 111;

    fx.state.mask = 0x00AAF640u;

    const int32_t single_v3[3]{10, 20, 30};
    const uint8_t* end_ptr = ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(2, 0, true, 3, 200),
        reinterpret_cast<const uint8_t*>(single_v3));

    EXPECT_EQ(end_ptr - reinterpret_cast<const uint8_t*>(single_v3), 12);

    const Vec4i qw0 = unpack_i32(fx.vu_mem[200]);
    EXPECT_EQ(qw0.x, 10);
    EXPECT_EQ(qw0.y, 20);
    EXPECT_EQ(qw0.z, 30);
    EXPECT_EQ(qw0.w, 4000);

    const Vec4i qw1 = unpack_i32(fx.vu_mem[201]);
    EXPECT_EQ(qw1.x, 88);
    EXPECT_EQ(qw1.y, 2000);
    EXPECT_EQ(qw1.z, 0x11223344);
    EXPECT_EQ(qw1.w, 0x11223344);

    const Vec4i qw2 = unpack_i32(fx.vu_mem[202]);
    EXPECT_EQ(qw2.x, 99);
    EXPECT_EQ(qw2.w, 99);
}

TEST(Vif1UnpackAvx2Test, StmodOffsetAndDifferenceAccumulationAndDoubleBufferLatch) {
    Vif1TestFixture fx;
    fx.state.row[0] = 100; fx.state.row[1] = 200; fx.state.row[2] = 300; fx.state.row[3] = 0;

    fx.state.mode = 2;
    const int32_t deltas[8]{
        5, 10, 15, 1,
        -2, 20, -5, 1
    };
    ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(3, 0, false, 2, 300),
        reinterpret_cast<const uint8_t*>(deltas));

    const Vec4i v0 = unpack_i32(fx.vu_mem[300]);
    const Vec4i v1 = unpack_i32(fx.vu_mem[301]);
    EXPECT_EQ(v0.x, 105); EXPECT_EQ(v0.y, 210); EXPECT_EQ(v0.z, 315);
    EXPECT_EQ(v1.x, 103); EXPECT_EQ(v1.y, 230); EXPECT_EQ(v1.z, 310);
    EXPECT_EQ(fx.state.row[0], 103);
    EXPECT_EQ(fx.state.row[1], 230);

    fx.state.mode   = 0;
    fx.state.base   = 0x040;
    fx.state.offset = 0x200;
    fx.state.tops   = 0x040;
    fx.state.itop   = 48;
    fx.state.dbf    = false;

    uint16_t vu_top = 0, vu_itop = 0;
    const int32_t marker_a = 0xAAAA;
    ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(0, 0, false, 1, 2, false, true),
        reinterpret_cast<const uint8_t*>(&marker_a));
    EXPECT_EQ(unpack_i32(fx.vu_mem[0x042]).x, 0xAAAA);

    fx.state.latch_on_mscal(vu_top, vu_itop);
    EXPECT_EQ(vu_top, 0x040u);
    EXPECT_EQ(vu_itop, 48u);
    EXPECT_EQ(fx.state.tops, 0x240u);
    EXPECT_TRUE(fx.state.dbf);

    const int32_t marker_b = 0xBBBB;
    ps2::vif1::execute_vif1_unpack(
        fx.state, fx.vu_mem, fx.shadow_mask.data(),
        make_unpack_code(0, 0, false, 1, 2, false, true),
        reinterpret_cast<const uint8_t*>(&marker_b));
    EXPECT_EQ(unpack_i32(fx.vu_mem[0x242]).x, 0xBBBB);

    fx.state.latch_on_mscal(vu_top, vu_itop);
    EXPECT_EQ(vu_top, 0x240u);
    EXPECT_EQ(fx.state.tops, 0x040u);
    EXPECT_FALSE(fx.state.dbf);
}

// ============================================================================
// MAIN RUNNER (ATIVO QUANDO COMPILADO SEM GTEST::GTEST_MAIN)
// ============================================================================
#if !defined(PS2_USE_GTEST)
int main() {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

    const auto& tests = ps2_minitest::registry();
    std::printf("[==========] Running %zu tests from PS2 Phase 1 & Phase 2 Test Suite.\n", tests.size());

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
