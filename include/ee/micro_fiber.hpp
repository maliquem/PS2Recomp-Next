// include/ee/micro_fiber.hpp
#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace ps2::ee {

// MXCSR with FTZ (bit 15) | DAZ (bit 6) | all 6 SIMD FP exceptions masked (bits 7..12)
inline constexpr uint32_t kDefaultGuestMxcsr = 0x9FC0u;

// ============================================================================
// Pure User-Space x86-64 Callee-Saved Context + Win64 TEB Stack Bounds
// ============================================================================
struct alignas(64) MicroFiberContext {
    uint64_t rsp           = 0; // +0x00
    uint64_t rip           = 0; // +0x08
    uint64_t rbx           = 0; // +0x10
    uint64_t rbp           = 0; // +0x18
    uint64_t rdi           = 0; // +0x20
    uint64_t rsi           = 0; // +0x28
    uint64_t r12           = 0; // +0x30
    uint64_t r13           = 0; // +0x38
    uint64_t r14           = 0; // +0x40
    uint64_t r15           = 0; // +0x48
    uint64_t stack_base    = 0; // +0x50 (Win64 TEB gs:[0x08])
    uint64_t stack_limit   = 0; // +0x58 (Win64 TEB gs:[0x10])
    uint64_t dealloc_stack = 0; // +0x60 (Win64 TEB gs:[0x1478])
    uint32_t mxcsr         = kDefaultGuestMxcsr; // +0x68
    uint32_t pad_          = 0; // +0x6C
    alignas(16) __m128 xmm6{};  // +0x70
    alignas(16) __m128 xmm7{};  // +0x80
    alignas(16) __m128 xmm8{};  // +0x90
    alignas(16) __m128 xmm9{};  // +0xA0
    alignas(16) __m128 xmm10{}; // +0xB0
    alignas(16) __m128 xmm11{}; // +0xC0
    alignas(16) __m128 xmm12{}; // +0xD0
    alignas(16) __m128 xmm13{}; // +0xE0
    alignas(16) __m128 xmm14{}; // +0xF0
    alignas(16) __m128 xmm15{}; // +0x100
};

static_assert(offsetof(MicroFiberContext, rsp)           == 0x00u);
static_assert(offsetof(MicroFiberContext, rip)           == 0x08u);
static_assert(offsetof(MicroFiberContext, rbx)           == 0x10u);
static_assert(offsetof(MicroFiberContext, rbp)           == 0x18u);
static_assert(offsetof(MicroFiberContext, rdi)           == 0x20u);
static_assert(offsetof(MicroFiberContext, rsi)           == 0x28u);
static_assert(offsetof(MicroFiberContext, r12)           == 0x30u);
static_assert(offsetof(MicroFiberContext, r13)           == 0x38u);
static_assert(offsetof(MicroFiberContext, r14)           == 0x40u);
static_assert(offsetof(MicroFiberContext, r15)           == 0x48u);
static_assert(offsetof(MicroFiberContext, stack_base)    == 0x50u);
static_assert(offsetof(MicroFiberContext, stack_limit)   == 0x58u);
static_assert(offsetof(MicroFiberContext, dealloc_stack) == 0x60u);
static_assert(offsetof(MicroFiberContext, mxcsr)         == 0x68u);
static_assert(offsetof(MicroFiberContext, xmm6)          == 0x70u);
static_assert(offsetof(MicroFiberContext, xmm7)          == 0x80u);
static_assert(offsetof(MicroFiberContext, xmm8)          == 0x90u);
static_assert(offsetof(MicroFiberContext, xmm9)          == 0xA0u);
static_assert(offsetof(MicroFiberContext, xmm10)         == 0xB0u);
static_assert(offsetof(MicroFiberContext, xmm11)         == 0xC0u);
static_assert(offsetof(MicroFiberContext, xmm12)         == 0xD0u);
static_assert(offsetof(MicroFiberContext, xmm13)         == 0xE0u);
static_assert(offsetof(MicroFiberContext, xmm14)         == 0xF0u);
static_assert(offsetof(MicroFiberContext, xmm15)         == 0x100u);

} // namespace ps2::ee

extern "C" void ps2_micro_fiber_switch(ps2::ee::MicroFiberContext* from,
                                       ps2::ee::MicroFiberContext* to) noexcept;

namespace ps2::ee {

class MicroFiber {
public:
    using EntryFn = void (*)(void* user);

    static constexpr std::size_t kDefaultStackBytes = 128u * 1024u;
    static constexpr std::size_t kMinStackBytes     = 16u * 1024u;
    static constexpr std::size_t kGuardPageBytes    = 4096u;

    MicroFiber() = default;
    ~MicroFiber() noexcept { destroy(); }

    MicroFiber(const MicroFiber&)            = delete;
    MicroFiber& operator=(const MicroFiber&) = delete;

    MicroFiber(MicroFiber&& other) noexcept;
    MicroFiber& operator=(MicroFiber&& other) noexcept;

    [[nodiscard]] bool create(std::size_t usable_stack_bytes = kDefaultStackBytes) noexcept;
    void destroy() noexcept;

    // O(1) stack re-arm with zero OS allocation (~5 ns)
    void reset(EntryFn entry_fn, void* user, uint32_t mxcsr = kDefaultGuestMxcsr) noexcept;

    [[nodiscard]] bool is_valid() const noexcept { return alloc_base_ != nullptr; }

    [[nodiscard]] MicroFiberContext&       context() noexcept       { return ctx_; }
    [[nodiscard]] const MicroFiberContext& context() const noexcept { return ctx_; }

    [[nodiscard]] std::size_t usable_stack_bytes() const noexcept { return usable_stack_bytes_; }
    [[nodiscard]] std::size_t total_alloc_bytes() const noexcept  { return total_alloc_bytes_; }
    [[nodiscard]] uint64_t    stack_base() const noexcept         { return ctx_.stack_base; }
    [[nodiscard]] uint64_t    stack_limit() const noexcept        { return ctx_.stack_limit; }
    [[nodiscard]] uint64_t    dealloc_stack() const noexcept      { return ctx_.dealloc_stack; }

    // Captures current thread registers/TEB automatically on first switch_to
    static void init_from_current_thread(MicroFiberContext& host_ctx) noexcept {
        host_ctx = MicroFiberContext{};
    }

    [[gnu::always_inline]] static void switch_to(MicroFiberContext& from, MicroFiberContext& to) noexcept {
        if (&from == &to) [[unlikely]] {
            return;
        }
        ps2_micro_fiber_switch(&from, &to);
    }

private:
    MicroFiberContext ctx_{};
    uint8_t*          alloc_base_         = nullptr;
    std::size_t       total_alloc_bytes_  = 0;
    std::size_t       usable_stack_bytes_ = 0;
};

} // namespace ps2::ee
