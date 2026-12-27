// include/host/qa_dump.hpp
#pragma once

#include "host/audio_sink.hpp"
#include "host/postfx_profile.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ps2::host {

// ============================================================================
// Pure C++20 Official BLAKE3 (1024-byte chunks, CV stack, 64-char hex)
// ============================================================================
[[nodiscard]] std::string blake3_hash_bytes(const void* data, std::size_t size);
[[nodiscard]] bool        blake3_hash_file(const std::string& path, std::string& out_hex);

// ============================================================================
// Byte-exact RQABUF01 binary dump contract (matching agy-vision/include/rqa_dump.h)
// ============================================================================
enum class RqaPixelFormat : uint16_t {
    Rgba8Unorm = 1,
    Bgra8Unorm = 2,
    Rgba16f    = 3,
    R32f       = 4,
    R16f       = 5,
    R8Unorm    = 6,
};

enum class RqaSemantic : uint16_t {
    SceneRaw    = 1,
    Depth       = 2,
    FogTrans    = 3,
    AoRaw       = 4,
    ScenePostFx = 5,
    UiPlane     = 6,
    Final       = 7,
    Native1x    = 8,
};

inline constexpr uint32_t kRqaFlagReversedZ          = (1u << 0);
inline constexpr uint32_t kRqaFlagPremultipliedAlpha = (1u << 1);
inline constexpr uint32_t kRqaFlagTopLeftOrigin     = (1u << 2);
inline constexpr uint32_t kRqaFlagSrgb               = (1u << 3);

struct alignas(8) RqaBufHeader {
    uint8_t  magic[8]{'R', 'Q', 'A', 'B', 'U', 'F', '0', '1'};
    uint32_t width           = 0u;
    uint32_t height          = 0u;
    uint32_t row_pitch_bytes = 0u;
    uint16_t pixel_format    = static_cast<uint16_t>(RqaPixelFormat::Rgba8Unorm);
    uint16_t semantic        = static_cast<uint16_t>(RqaSemantic::Final);
    uint32_t frame_index     = 0u;
    float    scale_factor    = 1.0f;
    float    depth_near      = 0.0f;
    float    depth_far       = 1.0f;
    uint32_t flags           = kRqaFlagTopLeftOrigin;
    uint32_t reserved_pad    = 0u;
    uint64_t payload_bytes   = 0u;
    uint64_t reserved_hash   = 0u;
};

static_assert(sizeof(RqaBufHeader) == 64u, "RqaBufHeader must be 64 bytes");
static_assert(offsetof(RqaBufHeader, payload_bytes) == 48u, "payload_bytes must be at offset 48");
static_assert(offsetof(RqaBufHeader, reserved_hash) == 56u, "reserved_hash must be at offset 56");

[[nodiscard]] constexpr uint32_t rqa_pixel_format_bpp(RqaPixelFormat fmt) noexcept {
    switch (fmt) {
        case RqaPixelFormat::Rgba8Unorm: return 4u;
        case RqaPixelFormat::Bgra8Unorm: return 4u;
        case RqaPixelFormat::Rgba16f:    return 8u;
        case RqaPixelFormat::R32f:       return 4u;
        case RqaPixelFormat::R16f:       return 2u;
        case RqaPixelFormat::R8Unorm:    return 1u;
    }
    return 0u;
}

[[nodiscard]] const char* rqa_semantic_name(RqaSemantic sem) noexcept;

// ============================================================================
// Phase 5 Host CLI Options
// ============================================================================
enum class HdrOutputMode : uint8_t {
    Sdr   = 0,
    Hdr10 = 1,
    ScRgb = 2,
};

enum class SmoothMotionMode : uint8_t {
    Off  = 0,
    On   = 1,
    Auto = 2,
};

enum class WidescreenMode : uint8_t {
    Aspect4_3  = 0,
    Aspect16_9 = 1,
    Aspect21_9 = 2,
    Custom     = 3,
};

struct HostCliOptions {
    std::string      qa_dump_dir{};
    uint32_t         qa_warmup          = 0u;
    uint32_t         qa_frames          = 2u;
    uint32_t         qa_audio_ms        = 250u;
    std::string      qa_scene           = "default_scene";
    bool             qa_static          = true;
    std::string      qa_project         = "ps2recomp_next";
    std::string      state_path{};
    bool             headless           = false;
    bool             qa_headless        = false;
    bool             hidden_window      = false;
    uint32_t         bench_vblanks      = 0u;
    std::string      bench_out{};
    float            upscale            = 1.0f;
    WidescreenMode   widescreen         = WidescreenMode::Aspect4_3;
    float            widescreen_aspect  = 4.0f / 3.0f;
    HdrOutputMode    hdr                = HdrOutputMode::Sdr;
    float            paper_white_nits   = 200.0f;
    float            peak_nits          = 1000.0f;
    SmoothMotionMode smooth_motion      = SmoothMotionMode::Off;
    PostFxPreset     postfx_preset      = PostFxPreset::Off;
    std::string      hd_pack_dir{};
    std::string      dump_textures_dir{};
    std::string      bake_hd_pack_src{};
    std::string      bake_hd_pack_dst{};
    std::string      pss_path{};
    AudioBackendKind audio_backend      = AudioBackendKind::Auto;
    bool             show_help          = false;
};

[[nodiscard]] bool parse_host_cli(int                argc,
                                  const char* const* argv,
                                  HostCliOptions&    out_opts,
                                  std::string&       out_error);

// ============================================================================
// QaDumper (agy-vision schema v1 + RQABUF01 + 48 kHz Float32 WAV)
// ============================================================================
struct QaTelemetry {
    uint64_t validation_errors     = 0u;
    uint64_t nan_vertex_rejections = 0u;
    uint64_t audio_ring_underruns  = 0u;
};

struct Ps2Telemetry {
    uint64_t render_passes_per_frame = 0u;
    uint64_t barriers_per_frame      = 0u;
    double   hw_rop_ratio            = 1.0;
    double   vu1_aot_hit_rate        = 1.0;
    uint64_t ee_cycles               = 0u;
    uint64_t gif_packets             = 0u;
};

struct QaDumpConfig {
    std::string              dump_dir{};
    std::string              project_id        = "ps2recomp_next";
    std::string              binary_path{};
    std::string              binary_blake3{};
    std::string              scene_id          = "default_scene";
    bool                     scene_static      = true;
    std::string              backend           = "vulkan";
    std::vector<std::string> frame_graph_order = {"scene_render", "hdr_tonemap", "ui_compose"};
    QaTelemetry              telemetry{};
    Ps2Telemetry             ps2_telemetry{};
};

class QaDumper {
public:
    bool begin_dump(const QaDumpConfig& cfg, std::string& out_error);

    bool write_buffer(uint32_t       frame_index,
                      RqaSemantic    semantic,
                      RqaPixelFormat format,
                      uint32_t       width,
                      uint32_t       height,
                      uint32_t       row_pitch_bytes,
                      float          scale_factor,
                      float          depth_near,
                      float          depth_far,
                      uint32_t       flags,
                      const void*    payload,
                      std::size_t    payload_bytes,
                      std::string&   out_error);

    bool write_audio_wav(const std::string& rel_filename,
                         uint32_t           sample_rate,
                         const float*       interleaved_lr,
                         std::size_t        frame_count,
                         bool               is_reference,
                         std::string&       out_error);

    void set_telemetry(const QaTelemetry& telemetry, const Ps2Telemetry& ps2_telemetry) noexcept;

    bool write_manifest(std::string& out_manifest_path, std::string& out_error);

    [[nodiscard]] static bool write_rqabuf_file(const std::string&  path,
                                                const RqaBufHeader& hdr,
                                                const void*         payload,
                                                std::size_t         payload_bytes,
                                                std::string&        out_error);

    [[nodiscard]] static bool write_wav_f32_stereo(const std::string& path,
                                                   uint32_t           sample_rate,
                                                   const float*       interleaved_lr,
                                                   std::size_t        frame_count,
                                                   std::string&       out_error);

private:
    struct FrameRecord {
        uint32_t                                      frame_index = 0u;
        std::vector<std::pair<std::string, std::string>> buffers{}; // (semantic, rel_path)
    };

    QaDumpConfig             config_{};
    std::vector<FrameRecord> frames_{};
    std::string              wav_rel_path_{};
    std::string              ref_wav_rel_path_{};
    bool                     begun_ = false;
};

// ============================================================================
// BenchHarness (--bench-vblanks P50/P95/P99 & PerformanceHelper JSON/CSV)
// ============================================================================
struct BenchStats {
    std::size_t sample_count = 0u;
    double      mean_ms      = 0.0;
    double      min_ms       = 0.0;
    double      max_ms       = 0.0;
    double      p50_ms       = 0.0;
    double      p95_ms       = 0.0;
    double      p99_ms       = 0.0;
    double      fps_p50      = 0.0;
};

class BenchHarness {
public:
    void reserve(std::size_t count);
    void clear() noexcept;

    void start_frame() noexcept;
    void end_frame();
    void record_frame_ms(double frame_ms);

    [[nodiscard]] BenchStats compute_summary() const;
    [[nodiscard]] bool       export_json(const std::string& path, const std::string& label = "ps2_next_host") const;
    [[nodiscard]] bool       export_csv(const std::string& path) const;
    [[nodiscard]] const std::vector<double>& samples_ms() const noexcept { return samples_ms_; }

private:
    std::chrono::steady_clock::time_point frame_start_{};
    std::vector<double>                   samples_ms_{};
};

} // namespace ps2::host
