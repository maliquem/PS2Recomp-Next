// src/iop_hle/iop_async_service.cpp
#include "iop_hle/iop_async_service.hpp"
#include "common/simd_ps2_math.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstring>

namespace ps2::iop {

IopAsyncService::~IopAsyncService() {
    stop();
}

void IopAsyncService::start(uint8_t* ee_rdram, std::size_t ee_rdram_size) {
    if (running_.exchange(true, std::memory_order_acq_rel)) return;
    ee_rdram_      = ee_rdram;
    ee_rdram_size_ = ee_rdram_size;
    worker_        = std::thread([this]() { thread_loop(); });
}

void IopAsyncService::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
    if (worker_.joinable()) {
        worker_.join();
    }
}

void IopAsyncService::thread_loop() noexcept {
    ps2::vu1::init_thread_fp_mode();
    uint32_t idle_spins = 0;
    while (running_.load(std::memory_order_acquire) || !req_queue_.empty()) {
        SifRpcRequest req{};
        if (req_queue_.try_pop(req)) {
            idle_spins = 0;
            const SifRpcCompletion comp = handle_rpc(req);
            processed_rpcs_.fetch_add(1u, std::memory_order_release);
            while (!done_queue_.try_push(comp) && running_.load(std::memory_order_acquire)) {
                _mm_pause();
            }
        } else if (idle_spins < 64u) {
            ++idle_spins;
            _mm_pause();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
}

SifRpcCompletion IopAsyncService::handle_rpc(const SifRpcRequest& req) noexcept {
    SifRpcCompletion comp{};
    comp.request_id  = req.request_id;
    comp.service_id  = req.service_id;
    comp.status_code = 0;

    // Respostas HLE determinísticas para os serviços padrão do IOP sem travar a thread EE
    auto write_recv_u32 = [&](uint32_t val) noexcept {
        if (ee_rdram_ != nullptr && req.recv_size >= 4u) {
            const uint32_t phys = req.ee_recv_addr & 0x01FFFFFCu;
            if (static_cast<std::size_t>(phys) + 4u <= ee_rdram_size_) {
                std::memcpy(ee_rdram_ + phys, &val, 4u);
                comp.bytes_written = 4u;
            }
        }
    };

    switch (static_cast<SifServiceId>(req.service_id)) {
        case SifServiceId::CdvdInit:
        case SifServiceId::CdvdSearch:
        case SifServiceId::CdvdRead:
            write_recv_u32(1u); // Ready / Success
            break;
        case SifServiceId::PadMan:
            write_recv_u32(1u); // Pad connected & stable
            break;
        case SifServiceId::McServ:
            write_recv_u32(0u); // sceMcResSucceed
            break;
        case SifServiceId::LibSd:
            write_recv_u32(0u);
            break;
        default:
            comp.status_code = -1;
            break;
    }

    return comp;
}

void IopAsyncService::set_voice(std::size_t voice_idx, const Spu2Voice& voice) noexcept {
    if (voice_idx < kSpu2Voices) {
        voices_[voice_idx] = voice;
    }
}

void IopAsyncService::mix_spu2_stereo_frame(int16_t* out_interleaved_lr, std::size_t num_frames) noexcept {
    if (out_interleaved_lr == nullptr || num_frames == 0u) return;

    constexpr std::size_t kChunk = 64;
    alignas(32) float acc_l[kChunk];
    alignas(32) float acc_r[kChunk];

    const __m256 v_min = _mm256_set1_ps(-32768.0f);
    const __m256 v_max = _mm256_set1_ps(32767.0f);

    std::size_t offset = 0;
    while (offset < num_frames) {
        const std::size_t n = std::min(kChunk, num_frames - offset);
        std::memset(acc_l, 0, n * sizeof(float));
        std::memset(acc_r, 0, n * sizeof(float));

        for (auto& v : voices_) {
            if (!v.active || v.pcm_samples == nullptr || v.sample_count == 0u) continue;
            const float gain_l = v.vol_l * v.env_gain;
            const float gain_r = v.vol_r * v.env_gain;

            for (std::size_t i = 0; i < n; ++i) {
                const uint32_t idx0 = static_cast<uint32_t>(v.phase);
                if (idx0 >= v.sample_count) {
                    if (v.loop) {
                        v.phase -= static_cast<float>(v.sample_count);
                    } else {
                        v.active = false;
                        break;
                    }
                }
                const uint32_t s0_idx = static_cast<uint32_t>(v.phase) % v.sample_count;
                const uint32_t s1_idx = (s0_idx + 1u < v.sample_count) ? (s0_idx + 1u) : (v.loop ? 0u : s0_idx);
                const float frac = v.phase - static_cast<float>(static_cast<uint32_t>(v.phase));
                const float sample = static_cast<float>(v.pcm_samples[s0_idx]) * (1.0f - frac) +
                                     static_cast<float>(v.pcm_samples[s1_idx]) * frac;
                acc_l[i] += sample * gain_l;
                acc_r[i] += sample * gain_r;
                v.phase  += v.pitch_inc;
            }
        }

        // Clamping e conversão vetorizada AVX2 em grupos de 8 frames
        std::size_t i = 0;
        for (; i + 8u <= n; i += 8u) {
            const __m256 vl = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(&acc_l[i]), v_min), v_max);
            const __m256 vr = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(&acc_r[i]), v_min), v_max);
            alignas(32) int32_t il[8], ir[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(il), _mm256_cvttps_epi32(vl));
            _mm256_store_si256(reinterpret_cast<__m256i*>(ir), _mm256_cvttps_epi32(vr));
            for (std::size_t k = 0; k < 8u; ++k) {
                out_interleaved_lr[(offset + i + k) * 2u + 0u] = static_cast<int16_t>(il[k]);
                out_interleaved_lr[(offset + i + k) * 2u + 1u] = static_cast<int16_t>(ir[k]);
            }
        }
        for (; i < n; ++i) {
            out_interleaved_lr[(offset + i) * 2u + 0u] = static_cast<int16_t>(std::clamp(acc_l[i], -32768.0f, 32767.0f));
            out_interleaved_lr[(offset + i) * 2u + 1u] = static_cast<int16_t>(std::clamp(acc_r[i], -32768.0f, 32767.0f));
        }

        offset += n;
    }
}

} // namespace ps2::iop
