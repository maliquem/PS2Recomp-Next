// include/iop_hle/iop_async_service.hpp
#pragma once

#include "common/spsc_queue.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>

namespace ps2::iop {

class IopSubsystem;

// IDs de serviços SIF RPC padrão do PS2 (SDK Sony)
enum class SifServiceId : uint32_t {
    CdvdInit   = 0x80000592u,
    CdvdRead   = 0x80000593u,
    CdvdNCmd   = 0x80000595u,
    CdvdSearch = 0x80000597u,
    PadMan     = 0x80000100u,
    McServ     = 0x80000400u,
    LibSd      = 0x80000701u
};

struct alignas(64) SifRpcRequest {
    uint64_t request_id    = 0;
    uint32_t service_id    = 0;
    uint32_t rpc_func_no   = 0;
    uint32_t ee_send_addr  = 0;
    uint32_t send_size     = 0;
    uint32_t ee_recv_addr  = 0;
    uint32_t recv_size     = 0;
};

struct alignas(64) SifRpcCompletion {
    uint64_t request_id    = 0;
    uint32_t service_id    = 0;
    int32_t  status_code   = 0; // 0 = OK
    uint32_t bytes_written = 0;
};

struct alignas(16) Spu2Voice {
    bool     active    = false;
    float    phase     = 0.0f;
    float    pitch_inc = 1.0f; // 1.0 == 48 kHz
    float    vol_l     = 0.0f;
    float    vol_r     = 0.0f;
    float    env_gain  = 1.0f;
    const int16_t* pcm_samples = nullptr;
    uint32_t sample_count      = 0;
    bool     loop              = false;
};

// Thread 3 dedicada: IOP HLE assíncrono via SIF RPC SPSC + IopSubsystem unificado + SPU2 48 vozes AVX2
class IopAsyncService {
    static constexpr std::size_t kSpu2Voices = 48;

    ps2::runtime::SpscRingQueue<SifRpcRequest, 256>    req_queue_{};
    ps2::runtime::SpscRingQueue<SifRpcCompletion, 256> done_queue_{};

    std::unique_ptr<IopSubsystem>      subsystem_{};
    std::array<Spu2Voice, kSpu2Voices> voices_{};
    uint8_t*    ee_rdram_      = nullptr;
    std::size_t ee_rdram_size_ = 0;

    std::atomic<bool>     running_{false};
    std::atomic<uint64_t> processed_rpcs_{0};
    std::thread           worker_{};

    void thread_loop() noexcept;
    SifRpcCompletion handle_rpc(const SifRpcRequest& req) noexcept;

public:
    IopAsyncService();
    ~IopAsyncService();

    IopAsyncService(const IopAsyncService&) = delete;
    IopAsyncService& operator=(const IopAsyncService&) = delete;

    void start(uint8_t* ee_rdram, std::size_t ee_rdram_size);
    void stop();

    [[nodiscard]] IopSubsystem&       subsystem() noexcept { return *subsystem_; }
    [[nodiscard]] const IopSubsystem& subsystem() const noexcept { return *subsystem_; }

    [[nodiscard]] bool submit_rpc(const SifRpcRequest& req) noexcept {
        return req_queue_.try_push(req);
    }

    [[nodiscard]] bool poll_completion(SifRpcCompletion& out) noexcept {
        return done_queue_.try_pop(out);
    }

    void set_voice(std::size_t voice_idx, const Spu2Voice& voice) noexcept;

    // Mixa N frames estéreo (interleaved L, R em int16) das 48 vozes SPU2 (hardware + legado host-pointer)
    void mix_spu2_stereo_frame(int16_t* out_interleaved_lr, std::size_t num_frames) noexcept;

    [[nodiscard]] uint64_t processed_rpc_count() const noexcept {
        return processed_rpcs_.load(std::memory_order_acquire);
    }
};

} // namespace ps2::iop
