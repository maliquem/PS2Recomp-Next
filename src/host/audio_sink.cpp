// src/host/audio_sink.cpp
#include "host/audio_sink.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#endif

namespace ps2::host {

namespace {

constexpr float kPi = 3.14159265358979323846f;

[[nodiscard]] inline float sanitize_sample(float x) noexcept {
    return std::isfinite(x) ? x : 0.0f;
}

[[nodiscard]] inline float raised_cosine_in(uint32_t step, uint32_t total) noexcept {
    const float t = static_cast<float>(step + 1u) / static_cast<float>(total);
    return 0.5f * (1.0f - std::cos(kPi * t));
}

[[nodiscard]] inline float raised_cosine_out(uint32_t step, uint32_t total) noexcept {
    const float t = static_cast<float>(step + 1u) / static_cast<float>(total);
    return 0.5f * (1.0f + std::cos(kPi * t));
}

#ifdef _WIN32
// Portable GUID definitions avoiding -luuid / __uuidof toolchain differences
constexpr GUID kClsidMMDeviceEnumerator = {
    0xBCDE0395u, 0xE52Fu, 0x467Cu, {0x8Eu, 0x3Du, 0xC4u, 0x57u, 0x92u, 0x91u, 0x69u, 0x2Eu}
};
constexpr GUID kIidIMMDeviceEnumerator = {
    0xA95664D2u, 0x9614u, 0x4F35u, {0xA7u, 0x46u, 0xDEu, 0x8Du, 0xB6u, 0x36u, 0x17u, 0xE6u}
};
constexpr GUID kIidIAudioClient = {
    0x1CB9AD4Cu, 0xDBFAu, 0x4C32u, {0xB1u, 0x78u, 0xC2u, 0xF5u, 0x68u, 0xA7u, 0x03u, 0xB2u}
};
constexpr GUID kIidIAudioRenderClient = {
    0xF294ACFCu, 0x3146u, 0x4483u, {0xA7u, 0xBFu, 0xADu, 0xDCu, 0xA7u, 0xC2u, 0x60u, 0xE2u}
};

constexpr DWORD kAudclntStreamFlagsEventCallback      = 0x00040000u;
constexpr DWORD kAudclntStreamFlagsAutoConvertPcm    = 0x80000000u;
constexpr DWORD kAudclntStreamFlagsSrcDefaultQuality = 0x08000000u;
constexpr WORD  kWaveFormatIeeeFloat                 = 0x0003u;

// Minimal SDL3 ABI types for dynamic GetProcAddress probing (zero compile-time dependency)
struct SdlAudioSpec {
    uint32_t format;
    int      channels;
    int      freq;
};

using PfnSdlInitSubSystem           = int (*)(uint32_t flags);
using PfnSdlQuitSubSystem           = void (*)(uint32_t flags);
using PfnSdlOpenAudioDeviceStream   = void* (*)(uint32_t devid, const SdlAudioSpec* spec, void* callback, void* userdata);
using PfnSdlResumeAudioStreamDevice = int (*)(void* stream);
using PfnSdlPutAudioStreamData      = int (*)(void* stream, const void* buf, int len);
using PfnSdlDestroyAudioStream      = void (*)(void* stream);

using PfnAvSetMmThreadCharacteristicsW    = HANDLE (WINAPI*)(LPCWSTR TaskName, LPDWORD TaskIndex);
using PfnAvRevertMmThreadCharacteristics = BOOL (WINAPI*)(HANDLE AvrtHandle);

constexpr uint32_t kSdlInitAudio                = 0x00000010u;
constexpr uint32_t kSdlAudioDeviceDefaultPlay   = 0xFFFFFFFFu;
constexpr uint32_t kSdlAudioF32Le               = 0x8120u;
#endif

} // namespace

struct AudioSink::Impl {
    std::thread             worker{};
    std::atomic<bool>       stop_flag{false};
    std::mutex              init_mutex{};
    std::condition_variable init_cv{};
    bool                    init_done   = false;
    bool                    init_ok     = false;

#ifdef _WIN32
    HANDLE stop_event = nullptr;
#endif
};

AudioSink::AudioSink() noexcept = default;

AudioSink::~AudioSink() {
    shutdown();
}

float AudioSink::sanitize_and_soft_limit(float sample) noexcept {
    const float s = sanitize_sample(sample);
    const float a = std::fabs(s);
    if (a <= kLimiterKnee) {
        return s;
    }
    const float headroom = kLimiterCeiling - kLimiterKnee;
    const float excess   = a - kLimiterKnee;
    const float shaped   = kLimiterKnee + headroom * std::tanh(excess / headroom);
    return (s < 0.0f) ? -shaped : shaped;
}

bool AudioSink::initialize(const AudioSinkConfig& cfg) {
    shutdown();

    config_ = cfg;
    if (config_.sample_rate == 0u) {
        config_.sample_rate = 48000u;
    }

    const std::size_t requested_ring = std::max<std::size_t>(cfg.ring_frames, 1024u);
    const std::size_t pow2_ring      = std::bit_ceil(requested_ring);
    config_.ring_frames = static_cast<uint32_t>(pow2_ring);
    ring_.assign(pow2_ring * 2u, 0.0f);
    ring_mask_ = pow2_ring - 1u;

    write_pos_.store(0u, std::memory_order_relaxed);
    cached_read_ = 0u;
    read_pos_.store(0u, std::memory_order_relaxed);
    cached_write_ = 0u;

    if (cfg.enable_qa_tap && cfg.qa_tap_max_frames > 0u) {
        const std::size_t pow2_tap = std::bit_ceil(std::max<std::size_t>(cfg.qa_tap_max_frames, 1024u));
        qa_tap_ring_.assign(pow2_tap * 2u, 0.0f);
        qa_tap_mask_ = pow2_tap - 1u;
    } else {
        qa_tap_ring_.clear();
        qa_tap_mask_ = 0u;
    }
    qa_tap_write_.store(0u, std::memory_order_relaxed);
    qa_tap_read_.store(0u, std::memory_order_relaxed);

    stream_primed_.store(false, std::memory_order_relaxed);
    fade_out_requested_.store(false, std::memory_order_relaxed);
    underrun_count_.store(0u, std::memory_order_relaxed);

    fade_in_pos_   = 0u;
    fade_out_pos_  = 0u;
    in_underrun_   = false;
    fade_out_done_ = false;
    last_out_l_    = 0.0f;
    last_out_r_    = 0.0f;

    if (cfg.preferred_backend == AudioBackendKind::Null) {
        active_backend_ = AudioBackendKind::Null;
        initialized_    = true;
        return true;
    }

    if (cfg.preferred_backend == AudioBackendKind::Sdl3Dynamic) {
        if (start_backend_thread(AudioBackendKind::Sdl3Dynamic)) {
            active_backend_ = AudioBackendKind::Sdl3Dynamic;
            initialized_    = true;
            return true;
        }
        return false;
    }

    if (cfg.preferred_backend == AudioBackendKind::WasapiLowLatency) {
        if (start_backend_thread(AudioBackendKind::WasapiLowLatency)) {
            active_backend_ = AudioBackendKind::WasapiLowLatency;
            initialized_    = true;
            return true;
        }
        return false;
    }

    // AudioBackendKind::Auto: probe SDL3.dll first if present, then native WASAPI, else clean Null fallback
    if (start_backend_thread(AudioBackendKind::Sdl3Dynamic)) {
        active_backend_ = AudioBackendKind::Sdl3Dynamic;
        initialized_    = true;
        return true;
    }
    if (start_backend_thread(AudioBackendKind::WasapiLowLatency)) {
        active_backend_ = AudioBackendKind::WasapiLowLatency;
        initialized_    = true;
        return true;
    }

    active_backend_ = AudioBackendKind::Null;
    initialized_    = true;
    return true;
}

void AudioSink::shutdown() noexcept {
    if (!initialized_ && !impl_) {
        return;
    }
    request_fade_out();
    stop_backend_thread();
    initialized_    = false;
    active_backend_ = AudioBackendKind::Null;
}

std::size_t AudioSink::push_stereo_f32(const float* interleaved_lr, std::size_t frames) noexcept {
    if (!initialized_ || interleaved_lr == nullptr || frames == 0u || ring_mask_ == 0u) {
        return 0u;
    }

    const std::size_t cap = ring_mask_ + 1u;
    const std::size_t w   = write_pos_.load(std::memory_order_relaxed);
    std::size_t       avail_write = cap - (w - cached_read_);
    if (avail_write < frames) {
        cached_read_ = read_pos_.load(std::memory_order_acquire);
        avail_write  = cap - (w - cached_read_);
    }

    const std::size_t to_write = std::min(frames, avail_write);
    if (to_write == 0u) {
        return 0u;
    }

    bool any_nonzero = false;
    for (std::size_t i = 0u; i < to_write; ++i) {
        const float l = sanitize_sample(interleaved_lr[i * 2u]);
        const float r = sanitize_sample(interleaved_lr[i * 2u + 1u]);
        if (l != 0.0f || r != 0.0f) {
            any_nonzero = true;
        }
        const std::size_t idx = ((w + i) & ring_mask_) * 2u;
        ring_[idx]            = l;
        ring_[idx + 1u]       = r;
    }

    if (config_.enable_qa_tap && qa_tap_mask_ != 0u) {
        record_qa_tap_f32(interleaved_lr, to_write);
    }

    write_pos_.store(w + to_write, std::memory_order_release);
    if (any_nonzero && !stream_primed_.load(std::memory_order_relaxed)) {
        stream_primed_.store(true, std::memory_order_release);
    }
    return to_write;
}

std::size_t AudioSink::push_stereo_s16(const int16_t* interleaved_lr, std::size_t frames) noexcept {
    if (!initialized_ || interleaved_lr == nullptr || frames == 0u || ring_mask_ == 0u) {
        return 0u;
    }

    constexpr float kInvS16 = 1.0f / 32768.0f;
    const std::size_t cap   = ring_mask_ + 1u;
    const std::size_t w     = write_pos_.load(std::memory_order_relaxed);
    std::size_t       avail_write = cap - (w - cached_read_);
    if (avail_write < frames) {
        cached_read_ = read_pos_.load(std::memory_order_acquire);
        avail_write  = cap - (w - cached_read_);
    }

    const std::size_t to_write = std::min(frames, avail_write);
    if (to_write == 0u) {
        return 0u;
    }

    bool any_nonzero = false;
    for (std::size_t i = 0u; i < to_write; ++i) {
        const int16_t sl = interleaved_lr[i * 2u];
        const int16_t sr = interleaved_lr[i * 2u + 1u];
        if (sl != 0 || sr != 0) {
            any_nonzero = true;
        }
        const float fl = static_cast<float>(sl) * kInvS16;
        const float fr = static_cast<float>(sr) * kInvS16;

        const std::size_t idx = ((w + i) & ring_mask_) * 2u;
        ring_[idx]            = fl;
        ring_[idx + 1u]       = fr;

        if (config_.enable_qa_tap && qa_tap_mask_ != 0u) {
            const float pair[2]{fl, fr};
            record_qa_tap_f32(pair, 1u);
        }
    }

    write_pos_.store(w + to_write, std::memory_order_release);
    if (any_nonzero && !stream_primed_.load(std::memory_order_relaxed)) {
        stream_primed_.store(true, std::memory_order_release);
    }
    return to_write;
}

std::size_t AudioSink::pull_render_frames(float* out_lr, std::size_t frames) noexcept {
    if (out_lr == nullptr || frames == 0u) {
        return 0u;
    }
    if (!initialized_ || ring_mask_ == 0u) {
        std::fill(out_lr, out_lr + frames * 2u, 0.0f);
        return 0u;
    }

    const std::size_t r = read_pos_.load(std::memory_order_relaxed);
    std::size_t avail = cached_write_ - r;
    if (avail < frames) {
        cached_write_ = write_pos_.load(std::memory_order_acquire);
        avail         = cached_write_ - r;
    }

    const std::size_t pulled = std::min(frames, avail);
    const bool        primed = stream_primed_.load(std::memory_order_acquire);
    const bool        fading_out = fade_out_requested_.load(std::memory_order_acquire);

    for (std::size_t i = 0u; i < pulled; ++i) {
        const std::size_t idx = ((r + i) & ring_mask_) * 2u;
        float l = ring_[idx];
        float rr = ring_[idx + 1u];

        float env = 1.0f;
        if (fading_out) {
            if (fade_out_done_) {
                env = 0.0f;
            } else {
                env = raised_cosine_out(fade_out_pos_, kFadeFrames);
                ++fade_out_pos_;
                if (fade_out_pos_ >= kFadeFrames) {
                    fade_out_done_ = true;
                }
            }
        } else if (primed) {
            if (in_underrun_) {
                fade_in_pos_ = 0u;
                in_underrun_ = false;
            }
            if (fade_in_pos_ < kFadeFrames) {
                env = raised_cosine_in(fade_in_pos_, kFadeFrames);
                ++fade_in_pos_;
            }
        }

        const float out_l = sanitize_and_soft_limit(l * env);
        const float out_r = sanitize_and_soft_limit(rr * env);
        out_lr[i * 2u]      = out_l;
        out_lr[i * 2u + 1u] = out_r;
        last_out_l_         = out_l;
        last_out_r_         = out_r;
    }

    if (pulled > 0u) {
        read_pos_.store(r + pulled, std::memory_order_release);
    }

    if (pulled < frames) {
        if (primed && !fading_out) {
            underrun_count_.fetch_add(1u, std::memory_order_relaxed);
            in_underrun_ = true;
        }
        // Smooth exponential tail decay on unexpected mid-stream underrun avoids hard-step click
        for (std::size_t i = pulled; i < frames; ++i) {
            last_out_l_ *= 0.94f;
            last_out_r_ *= 0.94f;
            if (std::fabs(last_out_l_) < 1e-6f) last_out_l_ = 0.0f;
            if (std::fabs(last_out_r_) < 1e-6f) last_out_r_ = 0.0f;
            out_lr[i * 2u]      = last_out_l_;
            out_lr[i * 2u + 1u] = last_out_r_;
        }
    }

    return pulled;
}

void AudioSink::request_fade_out() noexcept {
    fade_out_requested_.store(true, std::memory_order_release);
}

void AudioSink::record_qa_tap_f32(const float* interleaved_lr, std::size_t frames) noexcept {
    const std::size_t cap = qa_tap_mask_ + 1u;
    const std::size_t w   = qa_tap_write_.load(std::memory_order_relaxed);
    const std::size_t r   = qa_tap_read_.load(std::memory_order_acquire);
    const std::size_t free_slots = cap - (w - r);
    const std::size_t to_write   = std::min(frames, free_slots);
    for (std::size_t i = 0u; i < to_write; ++i) {
        const std::size_t idx = ((w + i) & qa_tap_mask_) * 2u;
        qa_tap_ring_[idx]      = sanitize_sample(interleaved_lr[i * 2u]);
        qa_tap_ring_[idx + 1u] = sanitize_sample(interleaved_lr[i * 2u + 1u]);
    }
    if (to_write > 0u) {
        qa_tap_write_.store(w + to_write, std::memory_order_release);
    }
}

void AudioSink::drain_qa_tap(std::vector<float>& out_interleaved_lr) {
    out_interleaved_lr.clear();
    if (qa_tap_mask_ == 0u) {
        return;
    }
    const std::size_t w = qa_tap_write_.load(std::memory_order_acquire);
    const std::size_t r = qa_tap_read_.load(std::memory_order_relaxed);
    const std::size_t avail = w - r;
    if (avail == 0u) {
        return;
    }
    out_interleaved_lr.resize(avail * 2u);
    for (std::size_t i = 0u; i < avail; ++i) {
        const std::size_t idx       = ((r + i) & qa_tap_mask_) * 2u;
        out_interleaved_lr[i * 2u]      = qa_tap_ring_[idx];
        out_interleaved_lr[i * 2u + 1u] = qa_tap_ring_[idx + 1u];
    }
    qa_tap_read_.store(r + avail, std::memory_order_release);
}

void AudioSink::clear_qa_tap() noexcept {
    qa_tap_read_.store(qa_tap_write_.load(std::memory_order_acquire), std::memory_order_release);
}

bool AudioSink::is_initialized() const noexcept { return initialized_; }
AudioBackendKind AudioSink::active_backend() const noexcept { return active_backend_; }
uint32_t AudioSink::sample_rate() const noexcept { return config_.sample_rate; }
uint32_t AudioSink::ring_capacity_frames() const noexcept { return config_.ring_frames; }
uint64_t AudioSink::underrun_count() const noexcept {
    return underrun_count_.load(std::memory_order_relaxed);
}

std::size_t AudioSink::available_read_frames() const noexcept {
    if (!initialized_) return 0u;
    return write_pos_.load(std::memory_order_acquire) - read_pos_.load(std::memory_order_acquire);
}

std::size_t AudioSink::available_write_frames() const noexcept {
    if (!initialized_ || ring_mask_ == 0u) return 0u;
    const std::size_t cap = ring_mask_ + 1u;
    return cap - available_read_frames();
}

bool AudioSink::start_backend_thread(AudioBackendKind target) {
#ifdef _WIN32
    auto new_impl = std::make_unique<Impl>();
    new_impl->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (new_impl->stop_event == nullptr) {
        return false;
    }

    Impl* raw_impl = new_impl.get();
    const uint32_t sr = config_.sample_rate;

    new_impl->worker = std::thread([this, raw_impl, target, sr]() {
        auto notify_init = [raw_impl](bool ok) {
            std::lock_guard<std::mutex> lk(raw_impl->init_mutex);
            raw_impl->init_ok   = ok;
            raw_impl->init_done = true;
            raw_impl->init_cv.notify_one();
        };

        if (target == AudioBackendKind::Sdl3Dynamic) {
            HMODULE sdl_mod = LoadLibraryW(L"SDL3.dll");
            if (sdl_mod == nullptr) {
                notify_init(false);
                return;
            }
            auto fn_init    = reinterpret_cast<PfnSdlInitSubSystem>(
                reinterpret_cast<void*>(GetProcAddress(sdl_mod, "SDL_InitSubSystem")));
            auto fn_quit    = reinterpret_cast<PfnSdlQuitSubSystem>(
                reinterpret_cast<void*>(GetProcAddress(sdl_mod, "SDL_QuitSubSystem")));
            auto fn_open    = reinterpret_cast<PfnSdlOpenAudioDeviceStream>(
                reinterpret_cast<void*>(GetProcAddress(sdl_mod, "SDL_OpenAudioDeviceStream")));
            auto fn_resume  = reinterpret_cast<PfnSdlResumeAudioStreamDevice>(
                reinterpret_cast<void*>(GetProcAddress(sdl_mod, "SDL_ResumeAudioStreamDevice")));
            auto fn_put     = reinterpret_cast<PfnSdlPutAudioStreamData>(
                reinterpret_cast<void*>(GetProcAddress(sdl_mod, "SDL_PutAudioStreamData")));
            auto fn_destroy = reinterpret_cast<PfnSdlDestroyAudioStream>(
                reinterpret_cast<void*>(GetProcAddress(sdl_mod, "SDL_DestroyAudioStream")));

            if (!fn_init || !fn_open || !fn_resume || !fn_put || !fn_destroy) {
                FreeLibrary(sdl_mod);
                notify_init(false);
                return;
            }
            if (fn_init(kSdlInitAudio) == 0) {
                FreeLibrary(sdl_mod);
                notify_init(false);
                return;
            }

            SdlAudioSpec spec{};
            spec.format   = kSdlAudioF32Le;
            spec.channels = 2;
            spec.freq     = static_cast<int>(sr);

            void* stream = fn_open(kSdlAudioDeviceDefaultPlay, &spec, nullptr, nullptr);
            if (stream == nullptr) {
                if (fn_quit) fn_quit(kSdlInitAudio);
                FreeLibrary(sdl_mod);
                notify_init(false);
                return;
            }
            fn_resume(stream);
            notify_init(true);

            constexpr std::size_t kChunkFrames = 480u; // 10 ms @ 48 kHz
            std::array<float, kChunkFrames * 2u> scratch{};
            while (!raw_impl->stop_flag.load(std::memory_order_acquire)) {
                const std::size_t avail = available_read_frames();
                if (avail > 0u) {
                    const std::size_t n = std::min(avail, kChunkFrames);
                    pull_render_frames(scratch.data(), n);
                    fn_put(stream, scratch.data(), static_cast<int>(n * 2u * sizeof(float)));
                } else {
                    WaitForSingleObject(raw_impl->stop_event, 5u);
                }
            }

            fn_destroy(stream);
            if (fn_quit) fn_quit(kSdlInitAudio);
            FreeLibrary(sdl_mod);
            return;
        }

        if (target == AudioBackendKind::WasapiLowLatency) {
            const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
            const bool    own_com = (hr_com == S_OK || hr_com == S_FALSE);
            if (FAILED(hr_com) && hr_com != RPC_E_CHANGED_MODE) {
                notify_init(false);
                return;
            }

            IMMDeviceEnumerator* enumerator    = nullptr;
            IMMDevice*           device        = nullptr;
            IAudioClient*        audio_client  = nullptr;
            IAudioRenderClient*  render_client = nullptr;
            HANDLE               audio_event   = CreateEventW(nullptr, FALSE, FALSE, nullptr);

            auto cleanup_com = [&]() {
                if (render_client) { render_client->Release(); render_client = nullptr; }
                if (audio_client)  { audio_client->Release();  audio_client = nullptr; }
                if (device)        { device->Release();        device = nullptr; }
                if (enumerator)    { enumerator->Release();    enumerator = nullptr; }
                if (audio_event)   { CloseHandle(audio_event); audio_event = nullptr; }
                if (own_com)       { CoUninitialize(); }
            };

            if (audio_event == nullptr) {
                cleanup_com();
                notify_init(false);
                return;
            }

            HRESULT hr = CoCreateInstance(kClsidMMDeviceEnumerator, nullptr, CLSCTX_ALL,
                                          kIidIMMDeviceEnumerator,
                                          reinterpret_cast<void**>(&enumerator));
            if (FAILED(hr) || enumerator == nullptr) {
                cleanup_com();
                notify_init(false);
                return;
            }

            hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
            if (FAILED(hr) || device == nullptr) {
                cleanup_com();
                notify_init(false);
                return;
            }

            hr = device->Activate(kIidIAudioClient, CLSCTX_ALL, nullptr,
                                  reinterpret_cast<void**>(&audio_client));
            if (FAILED(hr) || audio_client == nullptr) {
                cleanup_com();
                notify_init(false);
                return;
            }

            WAVEFORMATEX wfx{};
            wfx.wFormatTag      = kWaveFormatIeeeFloat;
            wfx.nChannels       = 2u;
            wfx.nSamplesPerSec  = sr;
            wfx.wBitsPerSample  = 32u;
            wfx.nBlockAlign     = 8u;
            wfx.nAvgBytesPerSec = sr * 8u;
            wfx.cbSize          = 0u;

            constexpr REFERENCE_TIME kHns10ms = 100000; // 10 ms in 100-ns units
            const DWORD stream_flags = kAudclntStreamFlagsEventCallback |
                                       kAudclntStreamFlagsAutoConvertPcm |
                                       kAudclntStreamFlagsSrcDefaultQuality;

            hr = audio_client->Initialize(AUDCLNT_SHAREMODE_SHARED, stream_flags,
                                          kHns10ms, 0, &wfx, nullptr);
            if (FAILED(hr)) {
                cleanup_com();
                notify_init(false);
                return;
            }

            hr = audio_client->SetEventHandle(audio_event);
            if (FAILED(hr)) {
                cleanup_com();
                notify_init(false);
                return;
            }

            UINT32 buffer_frames = 0u;
            hr = audio_client->GetBufferSize(&buffer_frames);
            if (FAILED(hr) || buffer_frames == 0u) {
                cleanup_com();
                notify_init(false);
                return;
            }

            hr = audio_client->GetService(kIidIAudioRenderClient,
                                          reinterpret_cast<void**>(&render_client));
            if (FAILED(hr) || render_client == nullptr) {
                cleanup_com();
                notify_init(false);
                return;
            }

            BYTE* init_data = nullptr;
            if (SUCCEEDED(render_client->GetBuffer(buffer_frames, &init_data)) && init_data != nullptr) {
                std::memset(init_data, 0, static_cast<std::size_t>(buffer_frames) * 8u);
                render_client->ReleaseBuffer(buffer_frames, AUDCLNT_BUFFERFLAGS_SILENT);
            }

            hr = audio_client->Start();
            if (FAILED(hr)) {
                cleanup_com();
                notify_init(false);
                return;
            }

            // Boost render thread priority via dynamic avrt.dll ("Pro Audio")
            HMODULE avrt_mod  = LoadLibraryW(L"avrt.dll");
            HANDLE  avrt_task = nullptr;
            PfnAvRevertMmThreadCharacteristics fn_avrt_revert = nullptr;
            if (avrt_mod != nullptr) {
                auto fn_avrt_set = reinterpret_cast<PfnAvSetMmThreadCharacteristicsW>(
                    reinterpret_cast<void*>(GetProcAddress(avrt_mod, "AvSetMmThreadCharacteristicsW")));
                fn_avrt_revert = reinterpret_cast<PfnAvRevertMmThreadCharacteristics>(
                    reinterpret_cast<void*>(GetProcAddress(avrt_mod, "AvRevertMmThreadCharacteristics")));
                if (fn_avrt_set != nullptr) {
                    DWORD task_idx = 0u;
                    avrt_task      = fn_avrt_set(L"Pro Audio", &task_idx);
                }
            }

            notify_init(true);

            const HANDLE wait_handles[2]{raw_impl->stop_event, audio_event};
            while (!raw_impl->stop_flag.load(std::memory_order_acquire)) {
                const DWORD wait_rc = WaitForMultipleObjects(2u, wait_handles, FALSE, 200u);
                if (wait_rc == WAIT_OBJECT_0) {
                    break;
                }
                UINT32 padding = 0u;
                if (FAILED(audio_client->GetCurrentPadding(&padding))) {
                    break;
                }
                if (padding >= buffer_frames) {
                    continue;
                }
                const UINT32 to_write = buffer_frames - padding;
                BYTE*        out_buf  = nullptr;
                if (SUCCEEDED(render_client->GetBuffer(to_write, &out_buf)) && out_buf != nullptr) {
                    pull_render_frames(reinterpret_cast<float*>(out_buf), static_cast<std::size_t>(to_write));
                    render_client->ReleaseBuffer(to_write, 0u);
                }
            }

            audio_client->Stop();
            if (avrt_task != nullptr && fn_avrt_revert != nullptr) {
                fn_avrt_revert(avrt_task);
            }
            if (avrt_mod != nullptr) {
                FreeLibrary(avrt_mod);
            }
            cleanup_com();
            return;
        }

        notify_init(false);
    });

    {
        std::unique_lock<std::mutex> lk(new_impl->init_mutex);
        new_impl->init_cv.wait(lk, [raw_impl]() { return raw_impl->init_done; });
    }

    if (!new_impl->init_ok) {
        new_impl->stop_flag.store(true, std::memory_order_release);
        SetEvent(new_impl->stop_event);
        if (new_impl->worker.joinable()) {
            new_impl->worker.join();
        }
        CloseHandle(new_impl->stop_event);
        new_impl->stop_event = nullptr;
        return false;
    }

    impl_ = std::move(new_impl);
    return true;
#else
    (void)target;
    return false;
#endif
}

void AudioSink::stop_backend_thread() noexcept {
    if (!impl_) {
        return;
    }
    impl_->stop_flag.store(true, std::memory_order_release);
#ifdef _WIN32
    if (impl_->stop_event != nullptr) {
        SetEvent(impl_->stop_event);
    }
#endif
    if (impl_->worker.joinable()) {
        impl_->worker.join();
    }
#ifdef _WIN32
    if (impl_->stop_event != nullptr) {
        CloseHandle(impl_->stop_event);
        impl_->stop_event = nullptr;
    }
#endif
    impl_.reset();
}

} // namespace ps2::host
