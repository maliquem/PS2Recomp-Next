// include/common/xxh3_64.hpp
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_MSC_VER) && !defined(__SIZEOF_INT128__)
#include <intrin.h>
#endif

namespace ps2::common {

namespace xxh3_detail {

inline constexpr uint32_t kPrime32_1 = 0x9E3779B1u;
inline constexpr uint32_t kPrime32_2 = 0x85EBCA77u;
inline constexpr uint32_t kPrime32_3 = 0xC2B2AE3Du;

inline constexpr uint64_t kPrime64_1 = 0x9E3779B185EBCA87ULL;
inline constexpr uint64_t kPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
inline constexpr uint64_t kPrime64_3 = 0x165667B19E3779F9ULL;
inline constexpr uint64_t kPrime64_4 = 0x85EBCA77C2B2AE63ULL;
inline constexpr uint64_t kPrime64_5 = 0x27D4EB2F165667C5ULL;

inline constexpr uint64_t kPrimeMx1  = 0x165667919E3779F9ULL;
inline constexpr uint64_t kPrimeMx2  = 0x9FB21C651E98DF25ULL;

inline constexpr std::size_t kSecretDefaultSize  = 192u;
inline constexpr std::size_t kStripeLen          = 64u;
inline constexpr std::size_t kSecretConsumeRate  = 8u;
inline constexpr std::size_t kNbStripesPerBlock  = (kSecretDefaultSize - kStripeLen) / kSecretConsumeRate; // 16
inline constexpr std::size_t kBlockLen           = kStripeLen * kNbStripesPerBlock; // 1024
inline constexpr std::size_t kSecretLastAccStart = 7u;
inline constexpr std::size_t kSecretMergeStart   = 11u;
inline constexpr std::size_t kMidsizeMax         = 240u;
inline constexpr std::size_t kMidsizeStartOffset = 3u;
inline constexpr std::size_t kMidsizeLastOffset  = 17u;
inline constexpr std::size_t kSecretSizeMin      = 136u;
inline constexpr std::size_t kInternalBufferSize = 256u;

// Official 192-byte XXH3 default secret (Cyan4973/xxHash v0.8.x)
alignas(64) inline constexpr std::array<uint8_t, kSecretDefaultSize> kDefaultSecret = {
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
};

inline constexpr std::array<uint64_t, 8> kInitAcc = {
    static_cast<uint64_t>(kPrime32_3),
    kPrime64_1,
    kPrime64_2,
    kPrime64_3,
    kPrime64_4,
    static_cast<uint64_t>(kPrime32_2),
    kPrime64_5,
    static_cast<uint64_t>(kPrime32_1),
};

[[gnu::always_inline]] inline uint32_t read_le32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    if constexpr (std::endian::native == std::endian::big) {
        v = ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
            ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
    }
    return v;
}

[[gnu::always_inline]] inline uint64_t read_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    if constexpr (std::endian::native == std::endian::big) {
        v = ((v & 0x00000000000000FFULL) << 56) | ((v & 0x000000000000FF00ULL) << 40) |
            ((v & 0x0000000000FF0000ULL) << 24) | ((v & 0x00000000FF000000ULL) << 8)  |
            ((v & 0x000000FF00000000ULL) >> 8)  | ((v & 0x0000FF0000000000ULL) >> 24) |
            ((v & 0x00FF000000000000ULL) >> 40) | ((v & 0xFF00000000000000ULL) >> 56);
    }
    return v;
}

[[gnu::always_inline]] inline uint64_t swap64(uint64_t v) noexcept {
    return ((v & 0x00000000000000FFULL) << 56) | ((v & 0x000000000000FF00ULL) << 40) |
           ((v & 0x0000000000FF0000ULL) << 24) | ((v & 0x00000000FF000000ULL) << 8)  |
           ((v & 0x000000FF00000000ULL) >> 8)  | ((v & 0x0000FF0000000000ULL) >> 24) |
           ((v & 0x00FF000000000000ULL) >> 40) | ((v & 0xFF00000000000000ULL) >> 56);
}

[[gnu::always_inline]] inline uint64_t mul128_fold64(uint64_t lhs, uint64_t rhs) noexcept {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 prod = static_cast<unsigned __int128>(lhs) * static_cast<unsigned __int128>(rhs);
    return static_cast<uint64_t>(prod) ^ static_cast<uint64_t>(prod >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    const uint64_t lo = _umul128(lhs, rhs, &hi);
    return lo ^ hi;
#else
    const uint64_t lhs_lo = static_cast<uint32_t>(lhs);
    const uint64_t lhs_hi = lhs >> 32;
    const uint64_t rhs_lo = static_cast<uint32_t>(rhs);
    const uint64_t rhs_hi = rhs >> 32;
    const uint64_t lo_lo  = lhs_lo * rhs_lo;
    const uint64_t hi_lo  = lhs_hi * rhs_lo;
    const uint64_t lo_hi  = lhs_lo * rhs_hi;
    const uint64_t hi_hi  = lhs_hi * rhs_hi;
    const uint64_t cross  = (lo_lo >> 32) + static_cast<uint32_t>(hi_lo) + lo_hi;
    const uint64_t upper  = (hi_lo >> 32) + (cross >> 32) + hi_hi;
    const uint64_t lower  = (cross << 32) | static_cast<uint32_t>(lo_lo);
    return lower ^ upper;
#endif
}

[[gnu::always_inline]] inline uint64_t xxh64_avalanche(uint64_t h) noexcept {
    h ^= h >> 33;
    h *= kPrime64_2;
    h ^= h >> 29;
    h *= kPrime64_3;
    h ^= h >> 32;
    return h;
}

[[gnu::always_inline]] inline uint64_t xxh3_avalanche(uint64_t h) noexcept {
    h ^= h >> 37;
    h *= kPrimeMx1;
    h ^= h >> 32;
    return h;
}

[[gnu::always_inline]] inline uint64_t rrmxmx(uint64_t h, uint64_t len) noexcept {
    h ^= std::rotl(h, 49) ^ std::rotl(h, 24);
    h *= kPrimeMx2;
    h ^= (h >> 35) + len;
    h *= kPrimeMx2;
    return h ^ (h >> 28);
}

[[gnu::always_inline]] inline uint64_t mix16b(const uint8_t* input, const uint8_t* secret) noexcept {
    const uint64_t lo = read_le64(input) ^ read_le64(secret);
    const uint64_t hi = read_le64(input + 8u) ^ read_le64(secret + 8u);
    return mul128_fold64(lo, hi);
}

[[gnu::always_inline]] inline void accumulate_512_scalar(
    uint64_t* acc, const uint8_t* stripe, const uint8_t* secret) noexcept
{
    for (std::size_t i = 0u; i < 8u; ++i) {
        const uint64_t data_val = read_le64(stripe + i * 8u);
        const uint64_t data_key = data_val ^ read_le64(secret + i * 8u);
        acc[i ^ 1u] += data_val;
        acc[i] += static_cast<uint64_t>(static_cast<uint32_t>(data_key)) *
                  static_cast<uint64_t>(data_key >> 32);
    }
}

[[gnu::always_inline]] inline void scramble_acc_scalar(uint64_t* acc, const uint8_t* secret) noexcept {
    for (std::size_t i = 0u; i < 8u; ++i) {
        uint64_t a = acc[i];
        a ^= a >> 47;
        a ^= read_le64(secret + i * 8u);
        a *= static_cast<uint64_t>(kPrime32_1);
        acc[i] = a;
    }
}

#if defined(__AVX2__)
[[gnu::always_inline]] inline void accumulate_512_avx2(
    uint64_t* acc, const uint8_t* stripe, const uint8_t* secret) noexcept
{
    auto* xacc = reinterpret_cast<__m256i*>(acc);
    for (std::size_t i = 0u; i < 2u; ++i) {
        const __m256i data_vec    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stripe + i * 32u));
        const __m256i key_vec     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(secret + i * 32u));
        const __m256i data_key    = _mm256_xor_si256(data_vec, key_vec);
        const __m256i data_key_lo = _mm256_shuffle_epi32(data_key, _MM_SHUFFLE(0, 3, 0, 1));
        const __m256i product     = _mm256_mul_epu32(data_key, data_key_lo);
        const __m256i data_swap   = _mm256_shuffle_epi32(data_vec, _MM_SHUFFLE(1, 0, 3, 2));
        const __m256i acc_vec     = _mm256_loadu_si256(&xacc[i]);
        const __m256i sum         = _mm256_add_epi64(acc_vec, data_swap);
        _mm256_storeu_si256(&xacc[i], _mm256_add_epi64(product, sum));
    }
}

[[gnu::always_inline]] inline void scramble_acc_avx2(uint64_t* acc, const uint8_t* secret) noexcept {
    auto* xacc = reinterpret_cast<__m256i*>(acc);
    const __m256i prime32 = _mm256_set1_epi32(static_cast<int>(kPrime32_1));
    for (std::size_t i = 0u; i < 2u; ++i) {
        const __m256i acc_vec     = _mm256_loadu_si256(&xacc[i]);
        const __m256i shifted     = _mm256_srli_epi64(acc_vec, 47);
        const __m256i data_vec    = _mm256_xor_si256(acc_vec, shifted);
        const __m256i key_vec     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(secret + i * 32u));
        const __m256i data_key    = _mm256_xor_si256(data_vec, key_vec);
        const __m256i data_key_hi = _mm256_shuffle_epi32(data_key, _MM_SHUFFLE(0, 3, 0, 1));
        const __m256i prod_lo     = _mm256_mul_epu32(data_key, prime32);
        const __m256i prod_hi     = _mm256_mul_epu32(data_key_hi, prime32);
        _mm256_storeu_si256(&xacc[i], _mm256_add_epi64(prod_lo, _mm256_slli_epi64(prod_hi, 32)));
    }
}
#endif

[[gnu::always_inline]] inline void accumulate_512(
    uint64_t* acc, const uint8_t* stripe, const uint8_t* secret) noexcept
{
#if defined(__AVX2__)
    accumulate_512_avx2(acc, stripe, secret);
#else
    accumulate_512_scalar(acc, stripe, secret);
#endif
}

[[gnu::always_inline]] inline void scramble_acc(uint64_t* acc, const uint8_t* secret) noexcept {
#if defined(__AVX2__)
    scramble_acc_avx2(acc, secret);
#else
    scramble_acc_scalar(acc, secret);
#endif
}

[[gnu::always_inline]] inline void consume_stripes(
    uint64_t* acc, std::size_t& nb_stripes_so_far, std::size_t nb_stripes, const uint8_t* input) noexcept
{
    const uint8_t* const secret = kDefaultSecret.data();
    std::size_t rem = nb_stripes;
    while (rem > 0u) {
        const std::size_t stripes_to_end = kNbStripesPerBlock - nb_stripes_so_far;
        if (rem >= stripes_to_end) {
            for (std::size_t s = 0u; s < stripes_to_end; ++s) {
                accumulate_512(acc, input + s * kStripeLen, secret + (nb_stripes_so_far + s) * kSecretConsumeRate);
            }
            scramble_acc(acc, secret + (kSecretDefaultSize - kStripeLen));
            input += stripes_to_end * kStripeLen;
            rem -= stripes_to_end;
            nb_stripes_so_far = 0u;
        } else {
            for (std::size_t s = 0u; s < rem; ++s) {
                accumulate_512(acc, input + s * kStripeLen, secret + (nb_stripes_so_far + s) * kSecretConsumeRate);
            }
            nb_stripes_so_far += rem;
            rem = 0u;
        }
    }
}

[[gnu::always_inline]] inline uint64_t merge_accs(const uint64_t* acc, uint64_t start) noexcept {
    const uint8_t* const sec = kDefaultSecret.data() + kSecretMergeStart;
    uint64_t res = start;
    for (std::size_t i = 0u; i < 4u; ++i) {
        res += mul128_fold64(
            acc[2u * i]      ^ read_le64(sec + 16u * i),
            acc[2u * i + 1u] ^ read_le64(sec + 16u * i + 8u)
        );
    }
    return xxh3_avalanche(res);
}

[[nodiscard]] inline uint64_t hash_0to16(const uint8_t* input, std::size_t len) noexcept {
    const uint8_t* const secret = kDefaultSecret.data();
    if (len > 8u) {
        const uint64_t bitflip1 = read_le64(secret + 24u) ^ read_le64(secret + 32u);
        const uint64_t bitflip2 = read_le64(secret + 40u) ^ read_le64(secret + 48u);
        const uint64_t input_lo = read_le64(input) ^ bitflip1;
        const uint64_t input_hi = read_le64(input + len - 8u) ^ bitflip2;
        const uint64_t acc = static_cast<uint64_t>(len) + swap64(input_lo) + input_hi +
                             mul128_fold64(input_lo, input_hi);
        return xxh3_avalanche(acc);
    }
    if (len >= 4u) {
        const uint32_t input1   = read_le32(input);
        const uint32_t input2   = read_le32(input + len - 4u);
        const uint64_t bitflip  = read_le64(secret + 8u) ^ read_le64(secret + 16u);
        const uint64_t input64  = static_cast<uint64_t>(input2) + (static_cast<uint64_t>(input1) << 32);
        return rrmxmx(input64 ^ bitflip, static_cast<uint64_t>(len));
    }
    if (len > 0u) {
        const uint32_t c1       = input[0];
        const uint32_t c2       = input[len >> 1];
        const uint32_t c3       = input[len - 1u];
        const uint32_t combined = (c1 << 16) | (c2 << 24) | c3 | (static_cast<uint32_t>(len) << 8);
        const uint64_t bitflip  = static_cast<uint64_t>(read_le32(secret) ^ read_le32(secret + 4u));
        return xxh64_avalanche(static_cast<uint64_t>(combined) ^ bitflip);
    }
    return xxh64_avalanche(read_le64(secret + 56u) ^ read_le64(secret + 64u));
}

[[nodiscard]] inline uint64_t hash_17to128(const uint8_t* input, std::size_t len) noexcept {
    const uint8_t* const secret = kDefaultSecret.data();
    uint64_t acc = static_cast<uint64_t>(len) * kPrime64_1;
    if (len > 32u) {
        if (len > 64u) {
            if (len > 96u) {
                acc += mix16b(input + 48u, secret + 96u);
                acc += mix16b(input + len - 64u, secret + 112u);
            }
            acc += mix16b(input + 32u, secret + 64u);
            acc += mix16b(input + len - 48u, secret + 80u);
        }
        acc += mix16b(input + 16u, secret + 32u);
        acc += mix16b(input + len - 32u, secret + 48u);
    }
    acc += mix16b(input, secret);
    acc += mix16b(input + len - 16u, secret + 16u);
    return xxh3_avalanche(acc);
}

[[nodiscard]] inline uint64_t hash_129to240(const uint8_t* input, std::size_t len) noexcept {
    const uint8_t* const secret = kDefaultSecret.data();
    uint64_t acc = static_cast<uint64_t>(len) * kPrime64_1;
    const std::size_t nb_rounds = len / 16u;
    for (std::size_t i = 0u; i < 8u; ++i) {
        acc += mix16b(input + i * 16u, secret + i * 16u);
    }
    acc = xxh3_avalanche(acc);
    for (std::size_t i = 8u; i < nb_rounds; ++i) {
        acc += mix16b(input + i * 16u, secret + (i - 8u) * 16u + kMidsizeStartOffset);
    }
    acc += mix16b(input + len - 16u, secret + (kSecretSizeMin - kMidsizeLastOffset));
    return xxh3_avalanche(acc);
}

[[nodiscard]] inline uint64_t hash_long(const uint8_t* input, std::size_t len) noexcept {
    const uint8_t* const secret = kDefaultSecret.data();
    alignas(64) uint64_t acc[8];
    std::memcpy(acc, kInitAcc.data(), sizeof(acc));

    const std::size_t nb_blocks = (len - 1u) / kBlockLen;
    for (std::size_t b = 0u; b < nb_blocks; ++b) {
        const uint8_t* const block = input + b * kBlockLen;
        for (std::size_t s = 0u; s < kNbStripesPerBlock; ++s) {
            accumulate_512(acc, block + s * kStripeLen, secret + s * kSecretConsumeRate);
        }
        scramble_acc(acc, secret + (kSecretDefaultSize - kStripeLen));
    }

    const std::size_t nb_stripes = ((len - 1u) - (kBlockLen * nb_blocks)) / kStripeLen;
    const uint8_t* const tail = input + nb_blocks * kBlockLen;
    for (std::size_t s = 0u; s < nb_stripes; ++s) {
        accumulate_512(acc, tail + s * kStripeLen, secret + s * kSecretConsumeRate);
    }

    accumulate_512(acc, input + len - kStripeLen, secret + (kSecretDefaultSize - kStripeLen - kSecretLastAccStart));
    return merge_accs(acc, static_cast<uint64_t>(len) * kPrime64_1);
}

} // namespace xxh3_detail

// Official reference-exact XXH3-64 (seed = 0) one-shot hash
[[nodiscard]] inline uint64_t xxh3_64(const void* data, std::size_t len) noexcept {
    const auto* input = static_cast<const uint8_t*>(data);
    if (len <= 16u) {
        return xxh3_detail::hash_0to16(input, len);
    }
    if (len <= 128u) {
        return xxh3_detail::hash_17to128(input, len);
    }
    if (len <= xxh3_detail::kMidsizeMax) {
        return xxh3_detail::hash_129to240(input, len);
    }
    return xxh3_detail::hash_long(input, len);
}

// Official reference-exact XXH3-64 (seed = 0) streaming state
class Xxh3State {
    alignas(64) uint64_t acc_[8]{};
    alignas(64) uint8_t  buf_[xxh3_detail::kInternalBufferSize]{};
    alignas(64) uint8_t  prev_stripe_[xxh3_detail::kStripeLen]{};
    std::size_t          buf_size_          = 0u;
    std::size_t          nb_stripes_so_far_ = 0u;
    uint64_t             total_len_         = 0u;

public:
    Xxh3State() noexcept { reset(); }

    void reset() noexcept {
        std::memcpy(acc_, xxh3_detail::kInitAcc.data(), sizeof(acc_));
        buf_size_          = 0u;
        nb_stripes_so_far_ = 0u;
        total_len_         = 0u;
    }

    void update(const void* data, std::size_t len) noexcept {
        if (len == 0u || data == nullptr) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_len_ += static_cast<uint64_t>(len);

        if (buf_size_ + len <= xxh3_detail::kInternalBufferSize) {
            std::memcpy(buf_ + buf_size_, p, len);
            buf_size_ += len;
            return;
        }

        if (buf_size_ > 0u) {
            const std::size_t fill = xxh3_detail::kInternalBufferSize - buf_size_;
            std::memcpy(buf_ + buf_size_, p, fill);
            p += fill;
            len -= fill;
            constexpr std::size_t kBufStripes = xxh3_detail::kInternalBufferSize / xxh3_detail::kStripeLen;
            xxh3_detail::consume_stripes(acc_, nb_stripes_so_far_, kBufStripes, buf_);
            std::memcpy(prev_stripe_, buf_ + (xxh3_detail::kInternalBufferSize - xxh3_detail::kStripeLen),
                        xxh3_detail::kStripeLen);
            buf_size_ = 0u;
        }

        if (len > xxh3_detail::kInternalBufferSize) {
            const std::size_t nb_stripes = (len - 1u) / xxh3_detail::kStripeLen;
            const std::size_t consumed   = nb_stripes * xxh3_detail::kStripeLen;
            xxh3_detail::consume_stripes(acc_, nb_stripes_so_far_, nb_stripes, p);
            std::memcpy(prev_stripe_, p + consumed - xxh3_detail::kStripeLen, xxh3_detail::kStripeLen);
            p += consumed;
            len -= consumed;
        }

        std::memcpy(buf_, p, len);
        buf_size_ = len;
    }

    [[nodiscard]] uint64_t digest() const noexcept {
        if (total_len_ <= xxh3_detail::kMidsizeMax) {
            return xxh3_64(buf_, static_cast<std::size_t>(total_len_));
        }

        alignas(64) uint64_t local_acc[8];
        std::memcpy(local_acc, acc_, sizeof(local_acc));
        std::size_t local_stripes = nb_stripes_so_far_;

        if (buf_size_ > 0u) {
            const std::size_t full_stripes = (buf_size_ - 1u) / xxh3_detail::kStripeLen;
            if (full_stripes > 0u) {
                xxh3_detail::consume_stripes(local_acc, local_stripes, full_stripes, buf_);
            }
            const uint8_t* const last_sec =
                xxh3_detail::kDefaultSecret.data() +
                (xxh3_detail::kSecretDefaultSize - xxh3_detail::kStripeLen - xxh3_detail::kSecretLastAccStart);
            if (buf_size_ >= xxh3_detail::kStripeLen) {
                xxh3_detail::accumulate_512(local_acc, buf_ + (buf_size_ - xxh3_detail::kStripeLen), last_sec);
            } else {
                alignas(64) uint8_t last_stripe[xxh3_detail::kStripeLen];
                const std::size_t from_prev = xxh3_detail::kStripeLen - buf_size_;
                std::memcpy(last_stripe, prev_stripe_ + buf_size_, from_prev);
                std::memcpy(last_stripe + from_prev, buf_, buf_size_);
                xxh3_detail::accumulate_512(local_acc, last_stripe, last_sec);
            }
        }

        return xxh3_detail::merge_accs(local_acc, total_len_ * xxh3_detail::kPrime64_1);
    }
};

} // namespace ps2::common
