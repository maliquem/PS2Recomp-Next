// include/common/xxhash64.hpp
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ps2::common {

namespace detail {

inline constexpr uint64_t kPrime1 = 11400714785074694791ULL;
inline constexpr uint64_t kPrime2 = 14029467366897019727ULL;
inline constexpr uint64_t kPrime3 = 1609587929392839161ULL;
inline constexpr uint64_t kPrime4 = 9650029242287828579ULL;
inline constexpr uint64_t kPrime5 = 2870177450012600261ULL;

[[gnu::always_inline]] inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[gnu::always_inline]] inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[gnu::always_inline]] inline uint64_t xxh64_round(uint64_t acc, uint64_t input) noexcept {
    acc += input * kPrime2;
    acc = std::rotl(acc, 31);
    acc *= kPrime1;
    return acc;
}

[[gnu::always_inline]] inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) noexcept {
    val = xxh64_round(0, val);
    acc ^= val;
    acc = acc * kPrime1 + kPrime4;
    return acc;
}

[[gnu::always_inline]] inline uint64_t xxh64_avalanche(uint64_t h) noexcept {
    h ^= h >> 33;
    h *= kPrime2;
    h ^= h >> 29;
    h *= kPrime3;
    h ^= h >> 32;
    return h;
}

} // namespace detail

// Implementação completa e determinística do XXHash64 para microprogramas VU1, CLUTs e chaves de textura
[[nodiscard]] inline uint64_t xxhash64(const void* data, std::size_t len, uint64_t seed = 0) noexcept {
    const auto* p   = static_cast<const uint8_t*>(data);
    const auto* end = p + len;
    uint64_t h64    = 0;

    if (len >= 32) {
        const auto* limit = end - 32;
        uint64_t v1 = seed + detail::kPrime1 + detail::kPrime2;
        uint64_t v2 = seed + detail::kPrime2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - detail::kPrime1;

        do {
            v1 = detail::xxh64_round(v1, detail::read_u64_le(p));      p += 8;
            v2 = detail::xxh64_round(v2, detail::read_u64_le(p));      p += 8;
            v3 = detail::xxh64_round(v3, detail::read_u64_le(p));      p += 8;
            v4 = detail::xxh64_round(v4, detail::read_u64_le(p));      p += 8;
        } while (p <= limit);

        h64 = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
        h64 = detail::xxh64_merge_round(h64, v1);
        h64 = detail::xxh64_merge_round(h64, v2);
        h64 = detail::xxh64_merge_round(h64, v3);
        h64 = detail::xxh64_merge_round(h64, v4);
    } else {
        h64 = seed + detail::kPrime5;
    }

    h64 += static_cast<uint64_t>(len);

    while (p + 8 <= end) {
        const uint64_t k1 = detail::xxh64_round(0, detail::read_u64_le(p));
        h64 ^= k1;
        h64 = std::rotl(h64, 27) * detail::kPrime1 + detail::kPrime4;
        p += 8;
    }

    if (p + 4 <= end) {
        h64 ^= static_cast<uint64_t>(detail::read_u32_le(p)) * detail::kPrime1;
        h64 = std::rotl(h64, 23) * detail::kPrime2 + detail::kPrime3;
        p += 4;
    }

    while (p < end) {
        h64 ^= static_cast<uint64_t>(*p) * detail::kPrime5;
        h64 = std::rotl(h64, 11) * detail::kPrime1;
        ++p;
    }

    return detail::xxh64_avalanche(h64);
}

class XxHash64Stream {
    uint64_t state_ = detail::kPrime5;
    uint64_t count_ = 0;

public:
    explicit XxHash64Stream(uint64_t seed = 0) noexcept : state_(seed + detail::kPrime5) {}

    void update_u64(uint64_t v) noexcept {
        state_ ^= detail::xxh64_round(0, v);
        state_ = std::rotl(state_, 27) * detail::kPrime1 + detail::kPrime4;
        count_ += 8;
    }

    void update_bytes(const void* data, std::size_t len) noexcept {
        const uint64_t chunk = xxhash64(data, len, state_);
        update_u64(chunk);
    }

    [[nodiscard]] uint64_t finalize() const noexcept {
        return detail::xxh64_avalanche(state_ + count_);
    }
};

} // namespace ps2::common
