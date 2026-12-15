// include/vif_vu1/vu1_aot_registry.hpp
#pragma once

#include "common/simd_ps2_math.hpp"
#include "common/spsc_queue.hpp"
#include "common/xxhash64.hpp"
#include "vif_vu1/vu1_context.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace ps2::vu1 {

enum KernelFlags : uint32_t {
    kKernelNone              = 0u,
    kKernelStatelessParallel = 1u << 0, // Pode ser despachado em paralelo no Worker Pool AVX2
    kKernelUsesXgkick        = 1u << 1,
    kKernelUsesEfu           = 1u << 2
};

using Vu1KernelFn = void (*)(VU1Context&) noexcept;

struct Vu1KernelEntry {
    uint64_t    hash     = 0;
    uint16_t    entry_pc = 0;
    uint32_t    flags    = kKernelNone;
    Vu1KernelFn fn       = nullptr;
    const char* name     = nullptr;
};

// Tabela hash aberta O(1) para despacho lock-free de kernels VU1 AOT
class Vu1AotRegistry {
    static constexpr std::size_t kTableSize = 4096;
    static constexpr std::size_t kMask      = kTableSize - 1;

    std::array<Vu1KernelEntry, kTableSize> table_{};
    std::size_t count_ = 0;

    [[nodiscard]] static constexpr std::size_t slot_for(uint64_t hash, uint16_t entry_pc) noexcept {
        const uint64_t mixed = hash ^ (static_cast<uint64_t>(entry_pc) * 0x9E3779B97F4A7C15ULL);
        return static_cast<std::size_t>((mixed ^ (mixed >> 32)) & kMask);
    }

public:
    static Vu1AotRegistry& instance() noexcept {
        static Vu1AotRegistry reg;
        return reg;
    }

    bool register_kernel(uint64_t hash, uint16_t entry_pc, uint32_t flags, Vu1KernelFn fn, const char* name) noexcept {
        if (fn == nullptr || count_ >= (kTableSize / 2)) return false;
        std::size_t idx = slot_for(hash, entry_pc);
        for (std::size_t probe = 0; probe < kTableSize; ++probe) {
            auto& slot = table_[idx];
            if (slot.fn == nullptr || (slot.hash == hash && slot.entry_pc == entry_pc)) {
                if (slot.fn == nullptr) ++count_;
                slot = Vu1KernelEntry{hash, entry_pc, flags, fn, name};
                return true;
            }
            idx = (idx + 1u) & kMask;
        }
        return false;
    }

    [[nodiscard]] const Vu1KernelEntry* find(uint64_t hash, uint16_t entry_pc) const noexcept {
        std::size_t idx = slot_for(hash, entry_pc);
        for (std::size_t probe = 0; probe < kTableSize; ++probe) {
            const auto& slot = table_[idx];
            if (slot.fn == nullptr) return nullptr;
            if (slot.hash == hash && slot.entry_pc == entry_pc) return &slot;
            idx = (idx + 1u) & kMask;
        }
        return nullptr;
    }

    [[nodiscard]] static uint64_t hash_micro_program(const uint64_t* micro_mem, uint16_t entry_pc, std::size_t qword_count) noexcept {
        ps2::common::XxHash64Stream h(entry_pc);
        for (std::size_t i = 0; i < qword_count; ++i) {
            h.update_u64(micro_mem[(entry_pc + i) & 0x7FFu]);
        }
        return h.finalize();
    }

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
};

struct Vu1KernelAutoRegistrar {
    Vu1KernelAutoRegistrar(uint64_t hash, uint16_t entry_pc, uint32_t flags, Vu1KernelFn fn, const char* name) noexcept {
        Vu1AotRegistry::instance().register_kernel(hash, entry_pc, flags, fn, name);
    }
};

#define PS2_REGISTER_VU1_KERNEL(hash_val, entry_pc_val, flags_val, fn_sym)                         \
    static ::ps2::vu1::Vu1KernelAutoRegistrar _ps2_vu1_reg_##fn_sym(                               \
        (hash_val), (entry_pc_val), (flags_val), &(fn_sym), #fn_sym)

// Job lock-free submetido pelo VIF1 para execução de kernels VU1 AOT StatelessParallel em múltiplos cores
struct alignas(64) Vu1BatchJob {
    uint64_t    causal_seq_id = 0;
    Vu1KernelFn kernel_fn     = nullptr;
    VU1Context* ctx_snapshot  = nullptr;
    std::atomic<bool>* done_flag = nullptr;
};

// Pool multi-core lock-free de workers VU1 AVX2 (1 SPSC dedicado por worker, zero mutex no caminho crítico)
class Vu1WorkerPool {
    struct WorkerSlot {
        ps2::runtime::SpscRingQueue<Vu1BatchJob, 256> queue{};
        std::thread thread{};
    };

    std::vector<std::unique_ptr<WorkerSlot>> workers_{};
    std::atomic<bool> running_{false};
    std::size_t next_rr_ = 0;

public:
    explicit Vu1WorkerPool(std::size_t num_workers = 0) {
        if (num_workers == 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            num_workers = (hc > 2u) ? static_cast<std::size_t>(hc - 2u) : 1u;
            if (num_workers > 8u) num_workers = 8u;
        }
        start(num_workers);
    }

    ~Vu1WorkerPool() { stop(); }

    Vu1WorkerPool(const Vu1WorkerPool&) = delete;
    Vu1WorkerPool& operator=(const Vu1WorkerPool&) = delete;

    void start(std::size_t num_workers) {
        if (running_.exchange(true, std::memory_order_acq_rel)) return;
        workers_.clear();
        workers_.reserve(num_workers);
        for (std::size_t i = 0; i < num_workers; ++i) {
            auto slot = std::make_unique<WorkerSlot>();
            WorkerSlot* raw = slot.get();
            slot->thread = std::thread([this, raw]() {
                // Hard Invariant #2: FTZ/DAZ obrigatório em toda worker thread
                init_thread_fp_mode();
                while (running_.load(std::memory_order_acquire) || !raw->queue.empty()) {
                    Vu1BatchJob job{};
                    if (raw->queue.try_pop(job)) {
                        if (job.kernel_fn != nullptr && job.ctx_snapshot != nullptr) {
                            job.kernel_fn(*job.ctx_snapshot);
                        }
                        if (job.done_flag != nullptr) {
                            job.done_flag->store(true, std::memory_order_release);
                        }
                    } else {
                        _mm_pause();
                    }
                }
            });
            workers_.push_back(std::move(slot));
        }
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        for (auto& w : workers_) {
            if (w && w->thread.joinable()) {
                w->thread.join();
            }
        }
        workers_.clear();
    }

    [[nodiscard]] bool try_dispatch(const Vu1BatchJob& job) noexcept {
        if (workers_.empty()) return false;
        const std::size_t n = workers_.size();
        for (std::size_t attempt = 0; attempt < n; ++attempt) {
            const std::size_t idx = (next_rr_++) % n;
            if (workers_[idx]->queue.try_push(job)) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::size_t worker_count() const noexcept { return workers_.size(); }
};

} // namespace ps2::vu1
