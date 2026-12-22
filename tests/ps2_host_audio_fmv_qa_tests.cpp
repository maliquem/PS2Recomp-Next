// tests/ps2_host_audio_fmv_qa_tests.cpp
// Phase 5A Test Suite (#13):
// - Test 1: Blake3AndHostCliAndBenchHarness — Official BLAKE3 C++20 vectors, HostCliOptions parser
//           (valid & invalid error paths), and BenchHarness P50/P95/P99 + JSON/CSV export.
// - Test 2: AudioSinkLockFreeLimiterFadeAndBackends — 16384-frame SPSC ring, pre-roll non-underrun,
//           pre-limiter QA tap, C1 soft-knee true-peak limiter (< 1.0f, 0 NaN/Inf), 64-frame
//           raised-cosine start/stop envelope, and Null/Auto (WASAPI/SDL3) backend lifecycle.
// - Test 3: PssDemuxerAndMpeg2IpuAvx2VideoAudioDecode — End-to-end .PSS demux + ISO/IEC 13818-2
//           MPEG-2 I-frame + motion-compensated P-frame decode (AVX2 8x8 IDCT + AVX2 BT.601 CSC),
//           IPU IDEC block decode, and Sony PS-ADPCM 48 kHz Float32 audio decode.
// - Test 4: QaDumpAgyVisionEndToEndAudit — Emits 2-frame RQABUF01 + Float32 WAV + manifest.json,
//           verifies 64-byte headers, and runs live agy-vision.exe check-dump when present on disk.

#include "host/audio_sink.hpp"
#include "host/pss_ipu_decoder.hpp"
#include "host/qa_dump.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace {

int g_failures = 0;

template <typename T>
auto fmt_val(const T& v) {
    if constexpr (std::is_enum_v<T>) {
        return static_cast<int>(v);
    } else if constexpr (std::is_arithmetic_v<T>) {
        return +v;
    } else {
        return v;
    }
}

#define CHECK_EQ(a, b)                                                                      \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = static_cast<decltype(_va)>(b);                                     \
        if (!(_va == _vb)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL " #a " (" << fmt_val(_va)   \
                      << ") != " #b " (" << fmt_val(_vb) << ")\n";                          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_TRUE(c)                                                                       \
    do {                                                                                    \
        if (!(c)) {                                                                         \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL condition " #c "\n";        \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

double compute_rgb_psnr_db(const std::vector<uint8_t>& ref_rgba,
                           const std::vector<uint8_t>& dec_rgba,
                           uint32_t                    width,
                           uint32_t                    height) {
    const std::size_t px_count = static_cast<std::size_t>(width) * height;
    if (px_count == 0u || ref_rgba.size() < px_count * 4u || dec_rgba.size() < px_count * 4u) {
        return 0.0;
    }
    double mse = 0.0;
    for (std::size_t i = 0u; i < px_count; ++i) {
        for (std::size_t c = 0u; c < 3u; ++c) {
            const double d = static_cast<double>(ref_rgba[i * 4u + c]) -
                             static_cast<double>(dec_rgba[i * 4u + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(px_count * 3u);
    if (mse <= 1e-9) {
        return 99.0;
    }
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) return {};
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

// ============================================================================
// Test 1: BLAKE3 Official Vectors + HostCliOptions + BenchHarness
// ============================================================================
void test_blake3_cli_and_bench() {
    using namespace ps2::host;

    // Official BLAKE3 vector for "" (0 bytes)
    const std::string empty_hash = blake3_hash_bytes("", 0u);
    CHECK_EQ(empty_hash, std::string("af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"));

    // Official BLAKE3 vector for 2048 bytes (input[i] = i % 251, 2 full 1024B chunks -> parent merge)
    std::vector<uint8_t> vec2048(2048u);
    for (std::size_t i = 0u; i < vec2048.size(); ++i) {
        vec2048[i] = static_cast<uint8_t>(i % 251u);
    }
    const std::string hash2048 = blake3_hash_bytes(vec2048.data(), vec2048.size());
    CHECK_EQ(hash2048.size(), 64u);
    // Official BLAKE3 test_vectors.json (input_len = 2048):
    CHECK_EQ(hash2048, std::string("e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"));

    // Verify blake3_hash_file parity
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ps2_next_phase5a_t1";
    std::filesystem::create_directories(tmp_dir);
    const std::filesystem::path tmp_bin = tmp_dir / "b3_test.bin";
    {
        std::ofstream ofs(tmp_bin, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(vec2048.data()), static_cast<std::streamsize>(vec2048.size()));
    }
    std::string file_hash;
    CHECK_TRUE(blake3_hash_file(tmp_bin.string(), file_hash));
    CHECK_EQ(file_hash, hash2048);

    // HostCliOptions: valid parse covering space-separated & '=' forms
    const char* argv_ok[] = {
        "ps2_next_host",
        "--qa-dump", "qa_out_dir",
        "--qa-warmup=12",
        "--qa-frames", "4",
        "--qa-audio-ms", "500",
        "--qa-scene=boss_room",
        "--qa-static",
        "--qa-project", "busin1",
        "--state", "save.ps2s",
        "--qa-headless",
        "--hidden-window",
        "--bench-vblanks", "120",
        "--bench-out=bench.json",
        "--upscale", "4.0",
        "--widescreen", "21:9",
        "--hdr", "hdr10",
        "--paper-white", "250",
        "--peak-nits=1400",
        "--smooth-motion", "on",
        "--hd-pack", "hd_tex",
        "--pss", "intro.pss",
        "--audio-backend", "wasapi",
    };
    HostCliOptions opts{};
    std::string    cli_err;
    CHECK_TRUE(parse_host_cli(static_cast<int>(sizeof(argv_ok) / sizeof(argv_ok[0])), argv_ok, opts, cli_err));
    CHECK_EQ(opts.qa_dump_dir, std::string("qa_out_dir"));
    CHECK_EQ(opts.qa_warmup, 12u);
    CHECK_EQ(opts.qa_frames, 4u);
    CHECK_EQ(opts.qa_audio_ms, 500u);
    CHECK_EQ(opts.qa_scene, std::string("boss_room"));
    CHECK_TRUE(opts.qa_static);
    CHECK_EQ(opts.qa_project, std::string("busin1"));
    CHECK_EQ(opts.state_path, std::string("save.ps2s"));
    CHECK_TRUE(opts.headless);
    CHECK_TRUE(opts.qa_headless);
    CHECK_TRUE(opts.hidden_window);
    CHECK_EQ(opts.bench_vblanks, 120u);
    CHECK_EQ(opts.bench_out, std::string("bench.json"));
    CHECK_TRUE(std::fabs(opts.upscale - 4.0f) < 1e-4f);
    CHECK_EQ(opts.widescreen, WidescreenMode::Aspect21_9);
    CHECK_EQ(opts.hdr, HdrOutputMode::Hdr10);
    CHECK_TRUE(std::fabs(opts.paper_white_nits - 250.0f) < 1e-4f);
    CHECK_TRUE(std::fabs(opts.peak_nits - 1400.0f) < 1e-4f);
    CHECK_EQ(opts.smooth_motion, SmoothMotionMode::On);
    CHECK_EQ(opts.hd_pack_dir, std::string("hd_tex"));
    CHECK_EQ(opts.pss_path, std::string("intro.pss"));
    CHECK_EQ(opts.audio_backend, AudioBackendKind::WasapiLowLatency);

    // scRGB variant
    const char* argv_scrgb[] = {"ps2_next_host", "--hdr=scrgb", "--widescreen=16:9", "--smooth-motion=auto"};
    CHECK_TRUE(parse_host_cli(4, argv_scrgb, opts, cli_err));
    CHECK_EQ(opts.hdr, HdrOutputMode::ScRgb);
    CHECK_EQ(opts.widescreen, WidescreenMode::Aspect16_9);
    CHECK_EQ(opts.smooth_motion, SmoothMotionMode::Auto);

    // Missing required value & invalid values must return false with clear diagnostic
    const char* argv_missing[] = {"ps2_next_host", "--qa-dump"};
    CHECK_TRUE(!parse_host_cli(2, argv_missing, opts, cli_err));
    CHECK_TRUE(!cli_err.empty());

    const char* argv_bad_hdr[] = {"ps2_next_host", "--hdr", "dolby_unknown"};
    CHECK_TRUE(!parse_host_cli(3, argv_bad_hdr, opts, cli_err));
    CHECK_TRUE(!cli_err.empty());

    const char* argv_bad_num[] = {"ps2_next_host", "--bench-vblanks", "xyz"};
    CHECK_TRUE(!parse_host_cli(3, argv_bad_num, opts, cli_err));
    CHECK_TRUE(!cli_err.empty());

    // BenchHarness percentiles + JSON/CSV export
    BenchHarness bench;
    for (int i = 1; i <= 100; ++i) {
        bench.record_frame_ms(static_cast<double>(i) * 0.1);
    }
    const BenchStats bs = bench.compute_summary();
    CHECK_EQ(bs.sample_count, 100u);
    CHECK_TRUE(std::fabs(bs.min_ms - 0.1) < 1e-6);
    CHECK_TRUE(std::fabs(bs.max_ms - 10.0) < 1e-6);
    CHECK_TRUE(std::fabs(bs.p50_ms - 5.05) < 1e-4);
    CHECK_TRUE(bs.p95_ms >= 9.4 && bs.p95_ms <= 9.6);
    CHECK_TRUE(bs.p99_ms >= 9.8 && bs.p99_ms <= 10.0);
    CHECK_TRUE(bs.fps_p50 > 190.0 && bs.fps_p50 < 205.0);

    const std::filesystem::path bench_json = tmp_dir / "bench.json";
    const std::filesystem::path bench_csv  = tmp_dir / "bench.csv";
    CHECK_TRUE(bench.export_json(bench_json.string(), "phase5a_bench"));
    CHECK_TRUE(bench.export_csv(bench_csv.string()));
    const std::string json_txt = read_text_file(bench_json);
    CHECK_TRUE(json_txt.find("\"p50_ms\":") != std::string::npos);
    CHECK_TRUE(json_txt.find("\"p99_ms\":") != std::string::npos);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

// ============================================================================
// Test 2: AudioSink SPSC Ring, Raised-Cosine Fade, Soft-Knee Limiter & Backends
// ============================================================================
void test_audio_sink() {
    using namespace ps2::host;

    AudioSink sink;
    AudioSinkConfig cfg{};
    cfg.sample_rate       = 48000u;
    cfg.ring_frames       = 16384u;
    cfg.preferred_backend = AudioBackendKind::Null;
    cfg.enable_qa_tap     = true;
    cfg.qa_tap_max_frames = 48000u;

    CHECK_TRUE(sink.initialize(cfg));
    CHECK_EQ(sink.active_backend(), AudioBackendKind::Null);
    CHECK_EQ(sink.ring_capacity_frames(), 16384u);

    // Pre-roll silence before any non-zero push MUST NOT count as underrun
    std::vector<float> out_chunk(512u * 2u, 1.0f);
    sink.pull_render_frames(out_chunk.data(), 512u);
    CHECK_EQ(sink.underrun_count(), 0u);
    for (float v : out_chunk) {
        CHECK_EQ(v, 0.0f);
    }

    // Continuous sine wave feed + pull (verify 0 underruns, QA tap parity, click-free 64-frame fade)
    constexpr std::size_t kTotalFrames = 4800u;
    std::vector<float> src(kTotalFrames * 2u);
    constexpr double kTwoPi = 6.28318530717958647692;
    for (std::size_t i = 0u; i < kTotalFrames; ++i) {
        const float s = static_cast<float>(0.6 * std::sin(kTwoPi * 440.0 * static_cast<double>(i) / 48000.0));
        src[i * 2u]      = s;
        src[i * 2u + 1u] = s * 0.8f;
    }

    std::vector<float> rendered;
    rendered.reserve(kTotalFrames * 2u);
    std::size_t offset = 0u;
    while (offset < kTotalFrames) {
        const std::size_t batch = std::min<std::size_t>(480u, kTotalFrames - offset);
        const std::size_t pushed = sink.push_stereo_f32(src.data() + offset * 2u, batch);
        CHECK_EQ(pushed, batch);
        std::vector<float> pull_buf(batch * 2u, 0.0f);
        const std::size_t pulled = sink.pull_render_frames(pull_buf.data(), batch);
        CHECK_EQ(pulled, batch);
        rendered.insert(rendered.end(), pull_buf.begin(), pull_buf.end());
        offset += batch;
    }
    CHECK_EQ(sink.underrun_count(), 0u);

    // Pre-limiter QA tap exact fidelity
    std::vector<float> tap;
    sink.drain_qa_tap(tap);
    CHECK_EQ(tap.size(), src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        CHECK_TRUE(std::fabs(tap[i] - src[i]) < 1e-6f);
    }

    // 2nd derivative check across start fade-in + steady state (< 0.05f)
    float max_d2 = 0.0f;
    for (std::size_t f = 2u; f < kTotalFrames; ++f) {
        const float d2 = std::fabs(rendered[f * 2u] - 2.0f * rendered[(f - 1u) * 2u] + rendered[(f - 2u) * 2u]);
        max_d2 = std::max(max_d2, d2);
    }
    CHECK_TRUE(max_d2 < 0.05f);

    // Soft-knee limiter + NaN/Inf sanitization check (2.5f hot input -> strictly < 1.0f, 0 NaNs)
    std::vector<float> hot(256u * 2u, 2.5f);
    hot[10u] = std::numeric_limits<float>::quiet_NaN();
    hot[11u] = std::numeric_limits<float>::infinity();
    hot[12u] = -std::numeric_limits<float>::infinity();
    CHECK_EQ(sink.push_stereo_f32(hot.data(), 256u), 256u);
    std::vector<float> hot_out(256u * 2u, 0.0f);
    CHECK_EQ(sink.pull_render_frames(hot_out.data(), 256u), 256u);
    float hot_peak = 0.0f;
    for (float v : hot_out) {
        CHECK_TRUE(std::isfinite(v));
        hot_peak = std::max(hot_peak, std::fabs(v));
    }
    CHECK_TRUE(hot_peak > 0.90f && hot_peak < 1.0f);

    // Verify underrun tracking + click-free underrun->active raised-cosine recovery
    std::vector<float> gap_out(256u * 2u, 0.0f);
    CHECK_EQ(sink.pull_render_frames(gap_out.data(), 256u), 0u);
    CHECK_EQ(sink.underrun_count(), 1u);

    std::vector<float> resume_in(128u * 2u, 0.5f);
    CHECK_EQ(sink.push_stereo_f32(resume_in.data(), 128u), 128u);
    std::vector<float> resume_out(128u * 2u, 0.0f);
    CHECK_EQ(sink.pull_render_frames(resume_out.data(), 128u), 128u);
    CHECK_TRUE(resume_out[0u] < 0.01f); // starts from ~0 via 64-frame raised cosine
    CHECK_TRUE(std::fabs(resume_out[127u * 2u] - 0.5f) < 1e-4f);
    float resume_max_d2 = 0.0f;
    for (std::size_t f = 2u; f < 128u; ++f) {
        const float d2 = std::fabs(resume_out[f * 2u] - 2.0f * resume_out[(f - 1u) * 2u] + resume_out[(f - 2u) * 2u]);
        resume_max_d2 = std::max(resume_max_d2, d2);
    }
    CHECK_TRUE(resume_max_d2 < 0.05f);

    // Fade-out check
    std::vector<float> tail_in(128u * 2u, 0.5f);
    CHECK_EQ(sink.push_stereo_f32(tail_in.data(), 128u), 128u);
    sink.request_fade_out();
    std::vector<float> tail_out(128u * 2u, 0.0f);
    CHECK_EQ(sink.pull_render_frames(tail_out.data(), 128u), 128u);
    CHECK_EQ(tail_out[127u * 2u], 0.0f);

    sink.shutdown();

    // Auto backend lifecycle (WASAPI / SDL3 / Null fallback without crash or hang)
    AudioSink auto_sink;
    AudioSinkConfig auto_cfg{};
    auto_cfg.sample_rate       = 48000u;
    auto_cfg.ring_frames       = 16384u;
    auto_cfg.preferred_backend = AudioBackendKind::Auto;
    CHECK_TRUE(auto_sink.initialize(auto_cfg));
    std::vector<int16_t> s16_chunk(480u * 2u, 1000);
    CHECK_EQ(auto_sink.push_stereo_s16(s16_chunk.data(), 480u), 480u);
    auto_sink.shutdown();
}

// ============================================================================
// Test 3: PssDemuxer + Mpeg2IpuDecoder (I-frame + P-frame MV + PS-ADPCM + IPU)
// ============================================================================
void test_pss_mpeg2_ipu_decoder() {
    using namespace ps2::host;

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 48u;

    // Frame 0: smooth colorful pattern with distinct 16x16 regions
    std::vector<uint8_t> frame0(kW * kH * 4u, 255u);
    for (uint32_t y = 0u; y < kH; ++y) {
        for (uint32_t x = 0u; x < kW; ++x) {
            const std::size_t idx = (y * kW + x) * 4u;
            const bool        box = (x >= 16u && x < 40u && y >= 12u && y < 32u);
            frame0[idx + 0u] = box ? static_cast<uint8_t>(220u - x) : static_cast<uint8_t>(40u + x * 3u);
            frame0[idx + 1u] = box ? static_cast<uint8_t>(80u + y * 3u) : static_cast<uint8_t>(40u + y * 4u);
            frame0[idx + 2u] = box ? 210u : static_cast<uint8_t>(180u - x * 2u);
            frame0[idx + 3u] = 255u;
        }
    }

    // Frame 1: exact (+4, +2) pixel motion prediction ref[y + 2][x + 4] -> MV (+8, +4) half-pel
    constexpr int32_t kMvXHalf = 8; // +4 full pixels
    constexpr int32_t kMvYHalf = 4; // +2 full pixels
    std::vector<uint8_t> frame1(kW * kH * 4u, 255u);
    for (uint32_t y = 0u; y < kH; ++y) {
        const uint32_t sy = std::min(kH - 1u, y + 2u);
        for (uint32_t x = 0u; x < kW; ++x) {
            const uint32_t sx = std::min(kW - 1u, x + 4u);
            std::memcpy(&frame1[(y * kW + x) * 4u], &frame0[(sy * kW + sx) * 4u], 4u);
        }
    }

    // Stereo 48 kHz audio (2800 frames)
    std::vector<float> audio_lr(2800u * 2u);
    for (std::size_t i = 0u; i < 2800u; ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        const float  s = static_cast<float>(0.45 * std::sin(2.0 * 3.141592653589793 * 440.0 * t));
        audio_lr[i * 2u]      = s;
        audio_lr[i * 2u + 1u] = s * 0.75f;
    }

    std::vector<uint8_t> pss_bytes;
    CHECK_TRUE(Mpeg2IpuDecoder::encode_test_mpeg2_pss(
        kW, kH, {frame0, frame1}, kMvXHalf, kMvYHalf, audio_lr, pss_bytes));
    CHECK_TRUE(!pss_bytes.empty());

    PssDemuxer     demuxer;
    PssDemuxResult demuxed;
    CHECK_TRUE(demuxer.demux_memory(pss_bytes.data(), pss_bytes.size(), demuxed));
    CHECK_TRUE(demuxed.ok);
    CHECK_TRUE(!demuxed.video_es.empty());
    CHECK_TRUE(!demuxed.video_packets.empty());
    CHECK_TRUE(demuxed.video_packets[0].has_pts);
    CHECK_TRUE(!demuxed.pcm_48k_stereo.empty());

    // Verify decoded audio RMS > 0.05f and 0 NaNs
    double sum_sq = 0.0;
    for (float s : demuxed.pcm_48k_stereo) {
        CHECK_TRUE(std::isfinite(s));
        sum_sq += static_cast<double>(s) * static_cast<double>(s);
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(demuxed.pcm_48k_stereo.size()));
    CHECK_TRUE(rms > 0.05);

    // Decode MPEG-2 I-frame + motion-compensated P-frame
    Mpeg2IpuDecoder                vid_dec;
    std::vector<DecodedVideoFrame> decoded_frames;
    CHECK_TRUE(vid_dec.decode_stream(demuxed.video_es.data(), demuxed.video_es.size(), decoded_frames,
                                     demuxed.video_packets[0].pts_90khz));
    CHECK_EQ(decoded_frames.size(), 2u);

    CHECK_EQ(decoded_frames[0].width, kW);
    CHECK_EQ(decoded_frames[0].height, kH);
    CHECK_TRUE(decoded_frames[0].is_keyframe);
    CHECK_EQ(decoded_frames[0].picture_coding_type, 1u);
    const double psnr_i = compute_rgb_psnr_db(frame0, decoded_frames[0].rgba8, kW, kH);
    CHECK_TRUE(psnr_i >= 32.0);

    CHECK_EQ(decoded_frames[1].width, kW);
    CHECK_EQ(decoded_frames[1].height, kH);
    CHECK_TRUE(!decoded_frames[1].is_keyframe);
    CHECK_EQ(decoded_frames[1].picture_coding_type, 2u);
    const double psnr_p = compute_rgb_psnr_db(frame1, decoded_frames[1].rgba8, kW, kH);
    CHECK_TRUE(psnr_p >= 32.0);

    // Verify AVX2 8x8 IDCT DC conservation directly (DC=800 -> spatial[i]=100)
    int16_t idct_blk[64]{};
    idct_blk[0] = 800;
    Mpeg2IpuDecoder::idct_8x8_avx2(idct_blk);
    for (int i = 0; i < 64; ++i) {
        CHECK_EQ(idct_blk[i], 100);
    }

    // Verify PS2 IPU IDEC 16x16 macroblock decode (all-zero DC diff = 128, EOB for 6 blocks)
    // 4 lum blocks: DC diff=0 ('100', 3b) + EOB ('10', 2b) = 5b each -> 20b
    // 2 chroma blocks: DC diff=0 ('00', 2b) + EOB ('10', 2b) = 4b each -> 8b; total = 28 bits
    // Packed bytes: 10010100 (0x94), 10100101 (0xA5), 00100010 (0x22), 00100000 (0x20)
    const uint8_t idec_stream[4] = {0x94u, 0xA5u, 0x22u, 0x20u};
    std::size_t   idec_consumed  = 0u;
    std::array<uint8_t, 16 * 16 * 4> idec_rgba{};
    CHECK_TRUE(vid_dec.decode_ipu_idec_block(idec_stream, 0u, 32u, 4u, 0u, 0u, 0u, 0u,
                                             idec_consumed, idec_rgba));
    CHECK_EQ(idec_consumed, 28u);
    CHECK_EQ(idec_rgba[3u], 255u);
    // Neutral mid-gray Y=128, Cb=128, Cr=128 -> BT.601 RGB=(130, 130, 130)
    CHECK_TRUE(idec_rgba[0u] >= 125u && idec_rgba[0u] <= 135u);
}

// ============================================================================
// Test 4: QaDump RQABUF01 + Float32 WAV + agy-vision.exe End-to-End Audit
// ============================================================================
void test_qa_dump_and_agy_vision() {
    using namespace ps2::host;

    const std::filesystem::path dump_dir =
        std::filesystem::temp_directory_path() / "ps2_next_phase5a_qa_audit";
    std::error_code ec;
    std::filesystem::remove_all(dump_dir, ec);
    std::filesystem::create_directories(dump_dir);

    const std::filesystem::path dummy_bin = dump_dir / "ps2_dummy_game.exe";
    {
        std::ofstream ofs(dummy_bin, std::ios::binary | std::ios::trunc);
        const char    stub[] = "PS2Recomp-Next Phase 5A QA Audit Binary";
        ofs.write(stub, sizeof(stub) - 1u);
    }

    QaDumpConfig qcfg{};
    qcfg.dump_dir          = dump_dir.string();
    qcfg.project_id        = "ps2recomp_next";
    qcfg.binary_path       = dummy_bin.string();
    qcfg.scene_id          = "phase5a_static_scene";
    qcfg.scene_static      = true;
    qcfg.backend           = "vulkan";
    qcfg.frame_graph_order = {"scene_render", "hdr_tonemap", "ui_compose"};
    qcfg.telemetry         = QaTelemetry{0u, 0u, 0u};
    qcfg.ps2_telemetry     = Ps2Telemetry{3u, 4u, 0.98, 1.0, 4915200u, 128u};

    QaDumper    dumper;
    std::string err;
    CHECK_TRUE(dumper.begin_dump(qcfg, err));

    constexpr uint32_t kW = 128u;
    constexpr uint32_t kH = 128u;
    const std::size_t  px_count = kW * kH;

    std::vector<uint8_t> scene_buf(px_count * 4u);
    std::vector<uint8_t> ui_buf(px_count * 4u, 0u);
    std::vector<uint8_t> final_buf(px_count * 4u);
    std::vector<float>   depth_buf(px_count);

    for (uint32_t y = 0u; y < kH; ++y) {
        for (uint32_t x = 0u; x < kW; ++x) {
            const std::size_t idx = (y * kW + x) * 4u;
            const uint8_t     r   = static_cast<uint8_t>((x * 255u) / (kW - 1u));
            const uint8_t     g   = static_cast<uint8_t>((y * 255u) / (kH - 1u));
            const uint8_t     b   = static_cast<uint8_t>(((x ^ y) * 2u) & 0xFFu);
            scene_buf[idx + 0u] = r;
            scene_buf[idx + 1u] = g;
            scene_buf[idx + 2u] = b;
            scene_buf[idx + 3u] = 255u;

            final_buf[idx + 0u] = r;
            final_buf[idx + 1u] = g;
            final_buf[idx + 2u] = b;
            final_buf[idx + 3u] = 255u;

            if (x >= 16u && x < 48u && y >= 16u && y < 48u) {
                ui_buf[idx + 0u] = 230u;
                ui_buf[idx + 1u] = 190u;
                ui_buf[idx + 2u] = 40u;
                ui_buf[idx + 3u] = 255u;

                final_buf[idx + 0u] = 230u;
                final_buf[idx + 1u] = 190u;
                final_buf[idx + 2u] = 40u;
                final_buf[idx + 3u] = 255u;
            }

            depth_buf[y * kW + x] = 0.1f + 0.8f * (static_cast<float>(y) / static_cast<float>(kH - 1u));
        }
    }

    const uint32_t color_flags = kRqaFlagTopLeftOrigin | kRqaFlagSrgb;
    const uint32_t depth_flags = kRqaFlagTopLeftOrigin | kRqaFlagReversedZ;

    for (uint32_t fi = 0u; fi < 2u; ++fi) {
        CHECK_TRUE(dumper.write_buffer(fi, RqaSemantic::Native1x, RqaPixelFormat::Rgba8Unorm,
                                       kW, kH, kW * 4u, 1.0f, 0.0f, 1.0f, color_flags,
                                       scene_buf.data(), scene_buf.size(), err));
        CHECK_TRUE(dumper.write_buffer(fi, RqaSemantic::SceneRaw, RqaPixelFormat::Rgba8Unorm,
                                       kW, kH, kW * 4u, 1.0f, 0.0f, 1.0f, color_flags,
                                       scene_buf.data(), scene_buf.size(), err));
        CHECK_TRUE(dumper.write_buffer(fi, RqaSemantic::Depth, RqaPixelFormat::R32f,
                                       kW, kH, kW * 4u, 1.0f, 1.0f, 0.0f, depth_flags,
                                       depth_buf.data(), depth_buf.size() * sizeof(float), err));
        CHECK_TRUE(dumper.write_buffer(fi, RqaSemantic::ScenePostFx, RqaPixelFormat::Rgba8Unorm,
                                       kW, kH, kW * 4u, 1.0f, 0.0f, 1.0f, color_flags,
                                       scene_buf.data(), scene_buf.size(), err));
        CHECK_TRUE(dumper.write_buffer(fi, RqaSemantic::UiPlane, RqaPixelFormat::Rgba8Unorm,
                                       kW, kH, kW * 4u, 1.0f, 0.0f, 1.0f, color_flags,
                                       ui_buf.data(), ui_buf.size(), err));
        CHECK_TRUE(dumper.write_buffer(fi, RqaSemantic::Final, RqaPixelFormat::Rgba8Unorm,
                                       kW, kH, kW * 4u, 1.0f, 0.0f, 1.0f, color_flags,
                                       final_buf.data(), final_buf.size(), err));
    }

    // Generate clean 500 ms stereo 48 kHz Float32 audio passed through AudioSink
    constexpr std::size_t kAudioFrames = 24000u;
    std::vector<float>    dry_lr(kAudioFrames * 2u);
    constexpr double      kPi = 3.14159265358979323846;
    for (std::size_t i = 0u; i < kAudioFrames; ++i) {
        const double t   = static_cast<double>(i) / 48000.0;
        double       env = 1.0;
        if (i < 128u) {
            env = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(i + 1u) / 128.0));
        } else if (i >= kAudioFrames - 128u) {
            const std::size_t rem = kAudioFrames - 1u - i;
            env = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(rem + 1u) / 128.0));
        }
        const float s = static_cast<float>(
            env * 0.40 * (0.6 * std::sin(2.0 * kPi * 440.0 * t) + 0.4 * std::sin(2.0 * kPi * 660.0 * t)));
        dry_lr[i * 2u]      = s;
        dry_lr[i * 2u + 1u] = s;
    }

    AudioSink qa_sink;
    AudioSinkConfig acfg{};
    acfg.sample_rate       = 48000u;
    acfg.ring_frames       = 32768u;
    acfg.preferred_backend = AudioBackendKind::Null;
    CHECK_TRUE(qa_sink.initialize(acfg));
    CHECK_EQ(qa_sink.push_stereo_f32(dry_lr.data(), kAudioFrames), kAudioFrames);
    std::vector<float> wet_lr(kAudioFrames * 2u, 0.0f);
    CHECK_EQ(qa_sink.pull_render_frames(wet_lr.data(), kAudioFrames), kAudioFrames);
    CHECK_EQ(qa_sink.underrun_count(), 0u);
    qa_sink.shutdown();

    CHECK_TRUE(dumper.write_audio_wav("audio.wav", 48000u, wet_lr.data(), kAudioFrames, false, err));
    CHECK_TRUE(dumper.write_audio_wav("reference.wav", 48000u, wet_lr.data(), kAudioFrames, true, err));

    std::string manifest_path;
    CHECK_TRUE(dumper.write_manifest(manifest_path, err));

    // Verify 64-byte RQABUF01 header on disk
    {
        std::ifstream ifs(dump_dir / "frame_0000_final.rqabuf", std::ios::binary);
        CHECK_TRUE(ifs.is_open());
        RqaBufHeader disk_hdr{};
        ifs.read(reinterpret_cast<char*>(&disk_hdr), sizeof(disk_hdr));
        CHECK_EQ(std::memcmp(disk_hdr.magic, "RQABUF01", 8u), 0);
        CHECK_EQ(disk_hdr.width, kW);
        CHECK_EQ(disk_hdr.height, kH);
        CHECK_EQ(disk_hdr.payload_bytes, static_cast<uint64_t>(kW * kH * 4u));
    }

    // Live agy-vision.exe audit when installed
    const std::filesystem::path agy_vision_exe("C:/Users/Jael/.cargo/bin/agy-vision.exe");
    if (std::filesystem::exists(agy_vision_exe)) {
        const std::filesystem::path report_json = dump_dir / "agy_vision_report.json";
        const std::string cmd =
            "\"\"" + agy_vision_exe.string() + "\" check-dump --manifest \"" + manifest_path +
            "\" --out-dir \"" + dump_dir.string() + "\" > \"" + report_json.string() + "\"\"";
        const int rc = std::system(cmd.c_str());
        const std::string rep = read_text_file(report_json);
        if (rc != 0 || rep.find("\"passed\": true") == std::string::npos) {
            std::cerr << "[agy-vision] check-dump failed (rc=" << rc << "):\n" << rep << "\n";
        }
        CHECK_EQ(rc, 0);
        CHECK_TRUE(rep.find("\"passed\": true") != std::string::npos);
        std::cout << "[INFO] agy-vision.exe check-dump passed (VIS_* + AUD_* green)\n";
    } else {
        std::cout << "[INFO] agy-vision.exe not found at C:/Users/Jael/.cargo/bin/agy-vision.exe; skipped live CLI.\n";
    }

    std::filesystem::remove_all(dump_dir, ec);
}

} // namespace

int main() {
    test_blake3_cli_and_bench();
    test_audio_sink();
    test_pss_mpeg2_ipu_decoder();
    test_qa_dump_and_agy_vision();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_host_audio_fmv_qa_tests (4/4 tests passed)\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_host_audio_fmv_qa_tests (" << g_failures << " failure(s))\n";
    return 1;
}
