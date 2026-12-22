// include/host/audio_sink.hpp
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ps2::host {

enum class AudioBackendKind : uint8_t {
    Auto             = 0,
    Sdl3Dynamic      = 1,
    WasapiLowLatency = 2,
    Null             = 3,
};

struct AudioSinkConfig {
    uint32_t         sample_rate       = 48000u;
    uint32_t         ring_frames       = 16384u;
    AudioBackendKind preferred_backend = AudioBackendKind::Auto;
    bool             enable_qa_tap     = false;
    uint32_t         qa_tap_max_frames = 48000u * 10u;
};

// Lock-free 48 kHz stereo IEEE Float32 audio sink with:
// - Power-of-two cache-line-isolated SPSC ring buffer
// - Lock-free pre-limiter QA tap capture
// - 64-frame raised-cosine start/stop/underrun-recovery envelope (click-free)
// - C1-continuous soft-knee true-peak safety limiter (>0.85f knee, <0.96f ceiling)
// - Dynamic SDL3.dll probing, Win32 event-driven WASAPI + avrt.dll, and Null fallback
class AudioSink {
public:
    static constexpr uint32_t kFadeFrames       = 64u;
    static constexpr float    kLimiterKnee      = 0.85f;
    static constexpr float    kLimiterCeiling   = 0.96f;

    AudioSink() noexcept;
    ~AudioSink();

    AudioSink(const AudioSink&)            = delete;
    AudioSink& operator=(const AudioSink&) = delete;

    bool initialize(const AudioSinkConfig& cfg);
    void shutdown() noexcept;

    // Producer API (game/SPU2 thread, lock-free, wait-free)
    std::size_t push_stereo_f32(const float* interleaved_lr, std::size_t frames) noexcept;
    std::size_t push_stereo_s16(const int16_t* interleaved_lr, std::size_t frames) noexcept;

    // Consumer API (audio render callback/thread or deterministic test pull)
    std::size_t pull_render_frames(float* out_lr, std::size_t frames) noexcept;

    // Request smooth 64-frame raised-cosine fade-out on upcoming rendered frames
    void request_fade_out() noexcept;

    // Pre-limiter QA tap retrieval (drains recorded stereo 48 kHz Float32 frames)
    void drain_qa_tap(std::vector<float>& out_interleaved_lr);
    void clear_qa_tap() noexcept;

    [[nodiscard]] bool             is_initialized() const noexcept;
    [[nodiscard]] AudioBackendKind active_backend() const noexcept;
    [[nodiscard]] uint32_t         sample_rate() const noexcept;
    [[nodiscard]] uint32_t         ring_capacity_frames() const noexcept;
    [[nodiscard]] uint64_t         underrun_count() const noexcept;
    [[nodiscard]] std::size_t      available_read_frames() const noexcept;
    [[nodiscard]] std::size_t      available_write_frames() const noexcept;

    // Exposed deterministic DSP helper for unit verification / offline limiting
    [[nodiscard]] static float sanitize_and_soft_limit(float sample) noexcept;

private:
    void record_qa_tap_f32(const float* interleaved_lr, std::size_t frames) noexcept;
    bool start_backend_thread(AudioBackendKind target);
    void stop_backend_thread() noexcept;

    struct Impl;
    std::unique_ptr<Impl> impl_{};

    AudioSinkConfig  config_{};
    AudioBackendKind active_backend_ = AudioBackendKind::Null;
    bool             initialized_    = false;

    std::vector<float> ring_{};
    std::size_t        ring_mask_ = 0u;

    alignas(64) std::atomic<std::size_t> write_pos_{0u};
    alignas(64) std::size_t cached_read_{0u};

    alignas(64) std::atomic<std::size_t> read_pos_{0u};
    alignas(64) std::size_t cached_write_{0u};

    // Pre-limiter QA tap lock-free SPSC ring
    std::vector<float> qa_tap_ring_{};
    std::size_t        qa_tap_mask_ = 0u;
    alignas(64) std::atomic<std::size_t> qa_tap_write_{0u};
    alignas(64) std::atomic<std::size_t> qa_tap_read_{0u};

    alignas(64) std::atomic<bool>     stream_primed_{false};
    alignas(64) std::atomic<bool>     fade_out_requested_{false};
    alignas(64) std::atomic<uint64_t> underrun_count_{0u};

    // Consumer-only envelope state (never touched by producer during playback)
    uint32_t fade_in_pos_     = 0u;
    uint32_t fade_out_pos_    = 0u;
    bool     in_underrun_     = false;
    bool     fade_out_done_   = false;
    float    last_out_l_      = 0.0f;
    float    last_out_r_      = 0.0f;
};

} // namespace ps2::host
