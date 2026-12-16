// include/common/spsc_queue.hpp
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>

namespace ps2::runtime {

// Fila SPSC lock-free alinhada em linhas de cache de 64 bytes (zero false sharing, zero mutex)
template <typename T, std::size_t CapacityPow2>
requires ((CapacityPow2 & (CapacityPow2 - 1)) == 0) && (CapacityPow2 > 0) && std::is_trivially_copyable_v<T>
class SpscRingQueue {
    static constexpr std::size_t kMask = CapacityPow2 - 1;

    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::size_t cached_tail_{0};
    std::size_t staged_head_{0};

    alignas(64) std::atomic<std::size_t> tail_{0};
    alignas(64) std::size_t cached_head_{0};

    alignas(64) std::atomic<bool> consumer_sleeping_{false};

    alignas(64) T slots_[CapacityPow2]{};

public:
    static constexpr std::size_t capacity() noexcept { return CapacityPow2; }

    [[nodiscard]] bool try_push_staged(const T& item) noexcept {
        const std::size_t h = staged_head_;
        if (h - cached_tail_ == CapacityPow2) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (h - cached_tail_ == CapacityPow2) {
                return false;
            }
        }
        slots_[h & kMask] = item;
        staged_head_ = h + 1;
        return true;
    }

    std::size_t publish() noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        const std::size_t n = staged_head_ - h;
        if (n > 0u) {
            head_.store(staged_head_, std::memory_order_release);
        }
        return n;
    }

    [[nodiscard]] std::size_t pending_staged() const noexcept {
        return staged_head_ - head_.load(std::memory_order_relaxed);
    }

    void set_consumer_sleeping(bool sleeping) noexcept {
        consumer_sleeping_.store(sleeping, std::memory_order_seq_cst);
    }

    [[nodiscard]] bool consumer_sleeping() const noexcept {
        return consumer_sleeping_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool try_push(const T& item) noexcept {
        if (!try_push_staged(item)) {
            return false;
        }
        head_.store(staged_head_, std::memory_order_release);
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

    [[nodiscard]] bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::size_t size_approx() const noexcept {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        return h - t;
    }
};

// Arena linear de alocação em O(1) para snapshots zero-lock de Scratchpad/DMA por epoch de frame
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
        if (align == 0 || (align & (align - 1)) != 0) [[unlikely]] {
            return nullptr;
        }
        const std::size_t aligned = (offset_ + (align - 1)) & ~(align - 1);
        if (aligned < offset_ || aligned + bytes > capacity_) [[unlikely]] {
            return nullptr;
        }
        offset_ = aligned + bytes;
        return base_ + aligned;
    }

    [[nodiscard]] std::size_t used() const noexcept { return offset_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return capacity_ - offset_; }
};

// Conjunto triple-buffered de arenas lineares (1 por frame em voo)
class TripleBufferedFrameArena {
    static constexpr std::size_t kFramesInFlight = 3;
    std::array<std::unique_ptr<uint8_t[]>, kFramesInFlight> backing_{};
    std::array<FrameLinearArena, kFramesInFlight> arenas_{};
    std::size_t current_idx_ = 0;

public:
    explicit TripleBufferedFrameArena(std::size_t bytes_per_frame = 4u * 1024u * 1024u) {
        for (std::size_t i = 0; i < kFramesInFlight; ++i) {
            backing_[i] = std::make_unique<uint8_t[]>(bytes_per_frame);
            arenas_[i].init(backing_[i].get(), bytes_per_frame);
        }
    }

    [[nodiscard]] FrameLinearArena& current() noexcept { return arenas_[current_idx_]; }

    void advance_frame() noexcept {
        current_idx_ = (current_idx_ + 1u) % kFramesInFlight;
        arenas_[current_idx_].reset();
    }
};

} // namespace ps2::runtime
