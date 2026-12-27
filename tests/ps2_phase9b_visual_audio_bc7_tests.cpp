// tests/ps2_phase9b_visual_audio_bc7_tests.cpp
// Phase 9B Test Suite (#19):
// Comprehensive verification of:
//  1. Vu1SceneProbe O(1) VIF1 V4-32 directional light extraction, basis/NaN rejection,
//     smooth slewing, 2D/disable fallback, and Ps2VmRuntime VIF1 DMA wiring without mutating
//     user-saved PostFxConfig::light_dir.
//  2. PostFxConfig v2 (SSR + GPU Auto-Exposure HDR + auto_vu1_light_probe) backward compatibility,
//     sanitizer bounds, NativeMenuKit Graphics/Audio tabs, .ini roundtrip, and SPU2/VM sync helpers.
//  3. Vulkan 1.3 hardware verification (enable_validation = true, 0 validation errors) of:
//     - Half-res Rough Screen-Space Reflections (gs_postfx_ssr.comp): colored wall reflection on
//       smooth 3D floor, roughness attenuation, and flat-2D bypass.
//     - GPU Auto-Exposure HDR (gs_postfx_auto_exposure.comp): dark boost, bright attenuation,
//       exponential temporal slew, flat-2D bypass, strict pre-UI_2D scRGB invariance at
//       paper_white_nits, and 240 Hz sub-frame cache stability without double-slewing.
//  4. HdTexManager v2: zero-dep PNG RGBA8 encode/decode roundtrip, SIMD Mode-6 BC7 mipmapped DDS
//     baker (PSNR >= 38 dB), optional _n / _orm PBR companion discovery & Vulkan bindless residency,
//     bake_hd_pack_directory verified XXH3-64 roundtrip, VkGsRenderer guest texture dump deduplication,
//     and ps2_next_host --bake-hd-pack CLI verification.
//  5. Spu2Avx2 Hi-Fi Studio Mode: 256-phase x 4-tap Kaiser-windowed polyphase sinc bit-exact
//     scalar == AVX2 parity, 14 kHz treble preservation over Ps2Gaussian, and energy-preserving
//     ~700 Hz LPF delayed headphone binaural crossfeed.
//  6. Mpeg2IpuDecoder & MpegHleBridge adaptive 8x8 block-boundary deblocking across Y/Cb/Cr
//     (smoothing quantization steps while preserving high-contrast edges bit-exact) + .PSS roundtrip.

#include "common/xxh3_64.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/gs_texture_key.hpp"
#include "gs_vk/hd_tex_manager.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "host/postfx_profile.hpp"
#include "host/ps2_vm_runtime.hpp"
#include "host/pss_ipu_decoder.hpp"
#include "host/qa_dump.hpp"
#include "host/vk_frame_graph.hpp"
#include "iop_hle/spu2_avx2.hpp"
#include "sdk/native_menu_kit.hpp"
#include "vif_vu1/vif1_unpack.hpp"
#include "vif_vu1/vu1_scene_probe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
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

#define CHECK_NEAR(a, b, eps)                                                               \
    do {                                                                                    \
        const double _va = static_cast<double>(a);                                          \
        const double _vb = static_cast<double>(b);                                          \
        const double _ve = static_cast<double>(eps);                                        \
        if (!(std::fabs(_va - _vb) <= _ve)) {                                               \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL |" #a " (" << _va           \
                      << ") - " #b " (" << _vb << ")| > " << _ve << "\n";                   \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

constexpr uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 0xFFu) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

float z_view_to_ps2_z(float z_view, float z_near = 0.15f, float z_far = 250.0f) noexcept {
    const float zc    = std::clamp(z_view, z_near, z_far);
    const float raw_d = (z_near * (z_far - zc)) / (zc * (z_far - z_near));
    return std::clamp(raw_d * 16777216.0f, 0.0f, 16777215.0f);
}

struct RgbMean {
    double r    = 0.0;
    double g    = 0.0;
    double b    = 0.0;
    double luma = 0.0;
};

RgbMean measure_rect_rgba8(const std::vector<uint8_t>& img,
                           uint32_t                    w,
                           uint32_t                    h,
                           uint32_t                    x0,
                           uint32_t                    y0,
                           uint32_t                    x1,
                           uint32_t                    y1) noexcept {
    double sr = 0.0, sg = 0.0, sb = 0.0;
    uint64_t cnt = 0u;
    const uint32_t ex = std::min(x1, w);
    const uint32_t ey = std::min(y1, h);
    for (uint32_t y = y0; y < ey; ++y) {
        for (uint32_t x = x0; x < ex; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4u;
            sr += img[idx + 0u];
            sg += img[idx + 1u];
            sb += img[idx + 2u];
            ++cnt;
        }
    }
    if (cnt == 0u) return {};
    const double inv = 1.0 / static_cast<double>(cnt);
    RgbMean m{};
    m.r    = sr * inv;
    m.g    = sg * inv;
    m.b    = sb * inv;
    m.luma = 0.2126 * m.r + 0.7152 * m.g + 0.0722 * m.b;
    return m;
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(stamp));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

bool write_binary_file(const std::filesystem::path& p, const void* data, std::size_t len) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    if (len > 0u) ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    return ofs.good();
}

// ============================================================================
// Test 1: Vu1SceneProbe Extraction, Slewing, Fallback & Ps2VmRuntime VIF1 Wiring
// ============================================================================
void test_vu1_scene_probe_and_vm_wiring() {
    using namespace ps2::vif1;
    using namespace ps2::host;

    Vu1SceneProbe probe;
    const float fallback[3] = {0.42f, 0.82f, 0.39f};

    // 1a. Disabled by default: ignores uploads and holds sanitized fallback
    const float valid_light[4] = {-0.60f, 0.70f, 0.387298f, 0.0f}; // unit length
    probe.inspect_v4_32_upload(4u, valid_light, 1u);
    probe.end_frame(fallback, false);
    CHECK_TRUE(!probe.has_probed_direction());
    CHECK_EQ(probe.total_candidates(), 0u);
    CHECK_NEAR(probe.effective_light_dir()[0], 0.42f / std::sqrt(0.42f * 0.42f + 0.82f * 0.82f + 0.39f * 0.39f), 1e-3);

    // 1b. Rejection of axis basis vectors, zero, NaN, out-of-range norm, bad w, high addr, num > 16
    probe.set_enabled(true);
    const float bad_qwords[8 * 4] = {
        1.0f, 0.0f, 0.0f, 0.0f,                                   // pure +X axis basis -> reject
        0.0f, -1.0f, 0.0f, 1.0f,                                  // pure -Y axis basis -> reject
        0.0f, 0.0f, 1.0f, 0.0f,                                   // pure +Z axis basis -> reject
        0.0f, 0.0f, 0.0f, 0.0f,                                   // zero vector -> reject
        std::numeric_limits<float>::quiet_NaN(), 0.7f, 0.7f, 0.0f,// NaN -> reject
        0.3f, 0.3f, 0.3f, 0.0f,                                   // norm ~0.52 < 0.92 -> reject
        0.9f, 0.9f, 0.9f, 0.0f,                                   // norm ~1.56 > 1.08 -> reject
        -0.60f, 0.70f, 0.387298f, 0.45f,                          // w=0.45 neither 0 nor 1 -> reject
    };
    probe.inspect_v4_32_upload(2u, bad_qwords, 8u);
    // High VU1 addr >= 64 rejected
    probe.inspect_v4_32_upload(64u, valid_light, 1u);
    // num_qw > 16 rejected
    float big_buf[20 * 4]{};
    std::memcpy(big_buf, valid_light, sizeof(valid_light));
    probe.inspect_v4_32_upload(0u, big_buf, 17u);
    // Non-V4-32 VIF1 UNPACK (e.g. V3-32: cmd = 0x68) rejected
    alignas(16) float vu_mem[64 * 4]{};
    std::memcpy(vu_mem + 4 * 4, valid_light, sizeof(valid_light));
    const uint32_t vif_v3_32 = (0x68u << 24u) | (1u << 16u) | 4u;
    probe.inspect_vif1_unpack(vif_v3_32, 4u, 1u, vu_mem);
    probe.end_frame(fallback, false);
    CHECK_EQ(probe.total_candidates(), 0u);
    CHECK_TRUE(!probe.has_probed_direction());

    // 1c. Valid V4-32 uploads (w ~ 0 and w ~ 1) extract and smoothly slew over frames
    const float valid_w1[4] = {-0.60f, 0.70f, 0.387298f, 1.0f};
    std::memcpy(vu_mem + 8 * 4, valid_w1, sizeof(valid_w1));
    const uint32_t vif_v4_32 = (0x6Cu << 24u) | (1u << 16u) | 8u;

    float prev_dot = -2.0f;
    for (int f = 0; f < 16; ++f) {
        probe.inspect_vif1_unpack(vif_v4_32, 8u, 1u, vu_mem);
        probe.end_frame(fallback, false);
        CHECK_TRUE(probe.has_probed_direction());
        const auto d = probe.effective_light_dir();
        const float dot = d[0] * valid_light[0] + d[1] * valid_light[1] + d[2] * valid_light[2];
        CHECK_TRUE(dot >= prev_dot - 1e-4f);
        prev_dot = dot;
    }
    CHECK_TRUE(prev_dot > 0.99f);
    CHECK_TRUE(probe.total_candidates() >= 16u);

    // 1d. Flat-2D scene bypass immediately falls back cleanly to configured fallback
    probe.inspect_vif1_unpack(vif_v4_32, 8u, 1u, vu_mem);
    probe.end_frame(fallback, true);
    CHECK_EQ(probe.confidence(), 0.0f);
    const float fb_len = std::sqrt(fallback[0] * fallback[0] + fallback[1] * fallback[1] + fallback[2] * fallback[2]);
    CHECK_NEAR(probe.effective_light_dir()[0], fallback[0] / fb_len, 1e-3);
    CHECK_NEAR(probe.effective_light_dir()[1], fallback[1] / fb_len, 1e-3);
    CHECK_NEAR(probe.effective_light_dir()[2], fallback[2] / fb_len, 1e-3);

#if PS2_HAS_VULKAN_HEADERS
    // 1e. Live Ps2VmRuntime VIF1 DMA integration: effective_light_dir slews while PostFxConfig::light_dir stays immutable
    Ps2VmRuntime vm;
    VmBootConfig bcfg{};
    bcfg.fb_width          = 160u;
    bcfg.fb_height         = 120u;
    bcfg.upscale_factor    = 1.0f;
    bcfg.headless          = true;
    bcfg.enable_vulkan     = true;
    bcfg.enable_validation = true;
    bcfg.enable_audio_sink = false;
    bcfg.postfx            = make_postfx_preset(PostFxPreset::UltraNextGen);
    bcfg.postfx.light_dir[0] = 0.25f;
    bcfg.postfx.light_dir[1] = 0.90f;
    bcfg.postfx.light_dir[2] = 0.35707f;
    bcfg.postfx.auto_vu1_light_probe = true;
    CHECK_TRUE(vm.init(bcfg));

    const auto saved_light = vm.postfx_config().light_dir;

    // Build a 1-quadword VIF1 UNPACK V4-32 DMA packet in EE RAM at 0x00100000 -> VU1 mem[2]
    const uint32_t pkt_addr = 0x00100000u;
    uint32_t pkt_words[8]{};
    pkt_words[0] = 0x00000000u;                         // NOP
    pkt_words[1] = 0x00000000u;                         // NOP
    pkt_words[2] = 0x00000000u;                         // NOP
    pkt_words[3] = (0x6Cu << 24u) | (1u << 16u) | 2u;   // UNPACK V4-32, num=1, dst=2
    std::memcpy(&pkt_words[4], valid_light, 16u);
    std::memcpy(vm.arena().rdram_ptr() + pkt_addr, pkt_words, sizeof(pkt_words));

    for (int f = 0; f < 10; ++f) {
        // Trigger EE DMAC Channel 1 (VIF1) normal transfer of 2 quadwords (32 bytes)
        vm.arena().mmio().write32(0x10009010u, pkt_addr); // D1_MADR
        vm.arena().mmio().write32(0x10009020u, 2u);       // D1_QWC = 2
        vm.arena().mmio().write32(0x10009000u, 0x0101u);  // D1_CHCR: DIR=1, MODE=0 (Normal), STR=1
        (void)vm.step_frame(ps2::ee::kVblankPeriodEeCycles / 64u, true);
    }

    CHECK_TRUE(vm.vu1_scene_probe().total_candidates() >= 10u);
    const auto eff = vm.frame_graph().effective_light_dir();
    const float eff_dot = eff[0] * valid_light[0] + eff[1] * valid_light[1] + eff[2] * valid_light[2];
    CHECK_TRUE(eff_dot > 0.90f);

    // Saved user light_dir must NEVER be mutated by Vu1SceneProbe
    CHECK_NEAR(vm.postfx_config().light_dir[0], saved_light[0], 1e-6);
    CHECK_NEAR(vm.postfx_config().light_dir[1], saved_light[1], 1e-6);
    CHECK_NEAR(vm.postfx_config().light_dir[2], saved_light[2], 1e-6);
    CHECK_NEAR(vm.frame_graph().postfx_config().light_dir[0], saved_light[0], 1e-6);

    // Turning off auto_vu1_light_probe restores effective_light_dir immediately to saved static light_dir
    PostFxConfig off_probe = vm.postfx_config();
    off_probe.auto_vu1_light_probe = false;
    vm.set_postfx_config(off_probe);
    const auto restored = vm.frame_graph().effective_light_dir();
    CHECK_NEAR(restored[0], saved_light[0], 1e-4);
    CHECK_NEAR(restored[1], saved_light[1], 1e-4);
    CHECK_NEAR(restored[2], saved_light[2], 1e-4);
    CHECK_EQ(vm.gs_renderer().validation_error_count(), 0u);
    vm.shutdown();
#endif

    std::cout << "[INFO] Test 1 (Vu1SceneProbe + Ps2VmRuntime VIF1 wiring) completed\n";
}

// ============================================================================
// Test 2: PostFxConfig v2 Presets/Sanitizer & NativeMenuKit v2 Roundtrip + Sync
// ============================================================================
void test_postfx_v2_and_native_menu_kit() {
    using namespace ps2::host;
    using namespace ps2::sdk;
    using namespace ps2::iop;

    // 2a. Preset backward compatibility & new Phase 9B toggles
    const PostFxConfig p_off  = make_postfx_preset(PostFxPreset::Off);
    const PostFxConfig p_auth = make_postfx_preset(PostFxPreset::AuthenticPlus);
    const PostFxConfig p_dung = make_postfx_preset(PostFxPreset::DungeonAtmospheric);
    const PostFxConfig p_out  = make_postfx_preset(PostFxPreset::OutdoorCinematic);
    const PostFxConfig p_ult  = make_postfx_preset(PostFxPreset::UltraNextGen);

    CHECK_TRUE(!p_off.ssr_enabled && !p_off.auto_exposure_enabled && !p_off.auto_vu1_light_probe);
    CHECK_TRUE(!p_auth.ssr_enabled && !p_auth.auto_exposure_enabled && !p_auth.auto_vu1_light_probe);
    CHECK_TRUE(p_dung.ssr_enabled && p_dung.auto_exposure_enabled && !p_dung.auto_vu1_light_probe);
    CHECK_TRUE(p_out.ssr_enabled && p_out.auto_exposure_enabled && !p_out.auto_vu1_light_probe);
    CHECK_TRUE(p_ult.ssr_enabled && p_ult.auto_exposure_enabled && p_ult.auto_vu1_light_probe);

    PostFxConfig ssr_only{};
    ssr_only.ssr_enabled = true;
    CHECK_TRUE(ssr_only.any_active());
    CHECK_TRUE(ssr_only.needs_depth_passes());

    PostFxConfig ae_only{};
    ae_only.auto_exposure_enabled = true;
    CHECK_TRUE(ae_only.any_active());
    CHECK_TRUE(!ae_only.needs_depth_passes());

    // 2b. Sanitizer clamps NaN/Inf/out-of-range
    PostFxConfig dirty{};
    dirty.ssr_intensity       = std::numeric_limits<float>::quiet_NaN();
    dirty.ssr_max_roughness   = 5.0f;
    dirty.auto_exposure_key   = -1.0f;
    dirty.auto_exposure_speed = 999.0f;
    const PostFxConfig clean = sanitize_postfx_config(dirty);
    CHECK_NEAR(clean.ssr_intensity, 0.45f, 1e-5);
    CHECK_NEAR(clean.ssr_max_roughness, 1.0f, 1e-5);
    CHECK_NEAR(clean.auto_exposure_key, 0.05f, 1e-5);
    CHECK_NEAR(clean.auto_exposure_speed, 10.0f, 1e-5);

    // 2c. NativeMenuKit .ini roundtrip + sync_to_spu2
    PcInputKit input;
    PortSettings s{};
    s.apply_postfx_preset(PostFxPreset::UltraNextGen);
    s.postfx_preset         = PostFxPreset::Custom;
    s.ssr_enabled           = true;
    s.ssr_intensity         = 0.85f;
    s.ssr_max_roughness     = 0.40f;
    s.auto_exposure_enabled = true;
    s.auto_exposure_key     = 0.24f;
    s.auto_exposure_speed   = 4.25f;
    s.auto_vu1_light_probe  = true;
    s.spu2_hifi_sinc        = true;
    s.headphone_binaural    = true;
    s.binaural_strength     = 0.27f;

    const std::string ini = NativeMenuKit::serialize_ini(s, input);
    PortSettings loaded{};
    PcInputKit   loaded_input;
    CHECK_TRUE(NativeMenuKit::deserialize_ini(ini, loaded, loaded_input));

    CHECK_EQ(loaded.ssr_enabled, true);
    CHECK_NEAR(loaded.ssr_intensity, 0.85f, 1e-3);
    CHECK_NEAR(loaded.ssr_max_roughness, 0.40f, 1e-3);
    CHECK_EQ(loaded.auto_exposure_enabled, true);
    CHECK_NEAR(loaded.auto_exposure_key, 0.24f, 1e-3);
    CHECK_NEAR(loaded.auto_exposure_speed, 4.25f, 1e-3);
    CHECK_EQ(loaded.auto_vu1_light_probe, true);
    CHECK_EQ(loaded.spu2_hifi_sinc, true);
    CHECK_EQ(loaded.headphone_binaural, true);
    CHECK_NEAR(loaded.binaural_strength, 0.27f, 1e-3);

    Spu2Avx2 spu2;
    NativeMenuKit::sync_to_spu2(loaded, spu2);
    CHECK_EQ(spu2.interp_mode(), Spu2InterpMode::HiFiPolyphaseSinc);
    CHECK_EQ(spu2.binaural_crossfeed_enabled(), true);
    CHECK_NEAR(spu2.binaural_crossfeed_strength(), 0.27f, 1e-4);

    std::cout << "[INFO] Test 2 (PostFxConfig v2 + NativeMenuKit .ini + sync_to_spu2) completed\n";
}

#if PS2_HAS_VULKAN_HEADERS

ps2::gs_vk::GsVertexHighRes make_vtx(float x, float y, float z, uint32_t rgba, uint32_t iip = 0u) noexcept {
    ps2::gs_vk::GsVertexHighRes v{};
    v.pos_xy[0] = x;
    v.pos_xy[1] = y;
    v.pos_z     = z;
    v.q         = 1.0f;
    v.rgba      = rgba;
    v.fog_flags = (iip << 8u);
    return v;
}

void draw_depth_quad(ps2::gs_vk::VkGsRenderer&       gs,
                     const ps2::gs_vk::GsContextRegs& regs,
                     float                            x0,
                     float                            y0,
                     float                            x1,
                     float                            y1,
                     float                            z_tl,
                     float                            z_tr,
                     float                            z_bl,
                     float                            z_br,
                     uint32_t                         rgba) {
    const auto tl = make_vtx(x0, y0, z_tl, rgba, 0u);
    const auto tr = make_vtx(x1, y0, z_tr, rgba, 0u);
    const auto bl = make_vtx(x0, y1, z_bl, rgba, 0u);
    const auto br = make_vtx(x1, y1, z_br, rgba, 0u);
    gs.submit_triangle(regs, tl, tr, br, 0.0f, 0.0f);
    gs.submit_triangle(regs, tl, br, bl, 0.0f, 0.0f);
}

// ============================================================================
// Test 3: Vulkan 1.3 Rough SSR + GPU Auto-Exposure HDR + Pre-UI_2D + 240 Hz Stability
// ============================================================================
void test_vulkan_ssr_and_auto_exposure_hdr() {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    constexpr uint32_t W = 320u;
    constexpr uint32_t H = 240u;

    VkGsRenderer gs;
    VkGsRendererConfig gcfg{};
    gcfg.fb_width          = W;
    gcfg.fb_height         = H;
    gcfg.upscale_factor    = 1.0f;
    gcfg.enable_validation = true;
    CHECK_TRUE(gs.init(gcfg));

    VkFrameGraph fg;
    VkFrameGraphConfig fcfg{};
    fcfg.scene_w           = W;
    fcfg.scene_h           = H;
    fcfg.hdr_mode          = HdrOutputMode::Sdr;
    fcfg.paper_white_nits  = 200.0f;
    fcfg.peak_nits         = 1000.0f;
    fcfg.smooth_motion     = SmoothMotionMode::Off;
    fcfg.widescreen        = WidescreenMode::Aspect4_3;
    fcfg.widescreen_aspect = 4.0f / 3.0f;
    CHECK_TRUE(fg.init(gs.vk_device(), gs.vk_physical_device(), gs.vk_queue(), gs.vk_queue_family(),
                       &gs.queue_mutex(), fcfg));

    // ---- 3A: Half-Res Rough Screen-Space Reflections (SSR) ----
    // Upper wall (y=0..144) at z=5.87 painted vivid cyan-green; lower true horizontal 3D floor
    // (y=144..240, y_view = -0.65 constant -> z=5.87 down to z=1.17, exact upward normal (0,+1,0))
    // painted smooth dark neutral slate.
    auto render_ssr_scene = [&](VkImage& out_img, PresentDepthInfo& out_depth, bool flat_2d) {
        CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(12u, 12u, 16u, 0xFFu)));
        GsContextRegs regs{};
        regs.iip             = false;
        regs.zte_enabled     = true;
        regs.ztst            = flat_2d ? 1u : 2u; // GEQUAL Reversed-Z for 3D scene; ALWAYS for flat 2D
        regs.clamp_region[2] = (W - 1u) << 16u;
        regs.clamp_region[3] = (H - 1u) << 16u;

        const float z_wall = z_view_to_ps2_z(5.87f);
        const float z_near = flat_2d ? z_wall : z_view_to_ps2_z(1.17f);
        // Bright cyan-green vertical wall in top region
        draw_depth_quad(gs, regs, 0.0f, 0.0f, static_cast<float>(W), 144.0f,
                        z_wall, z_wall, z_wall, z_wall, pack_rgba(25u, 235u, 250u, 0xFFu));
        // Smooth dark slate horizontal floor in bottom region (1/z linear interpolation -> flat y_view)
        draw_depth_quad(gs, regs, 0.0f, 144.0f, static_cast<float>(W), static_cast<float>(H),
                        z_wall, z_wall, z_near, z_near, pack_rgba(38u, 38u, 42u, 0xFFu));

        VkImageView iv = VK_NULL_HANDLE;
        uint32_t sw = 0u, sh = 0u;
        CHECK_TRUE(gs.prepare_present_frame_ex(0u, 5u, 0x00u, W, H, out_img, iv, sw, sh, &out_depth));
        CHECK_TRUE(out_depth.valid);
    };

    VkImage ssr_scene = VK_NULL_HANDLE;
    PresentDepthInfo ssr_depth{};
    render_ssr_scene(ssr_scene, ssr_depth, false);

    // Baseline: Post-FX Off
    fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(ssr_scene, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &ssr_depth, false));
    std::vector<uint8_t> sdr_off;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(sdr_off));

    // SSR Enabled (smooth reflective floor)
    PostFxConfig ssr_cfg{};
    ssr_cfg.preset            = PostFxPreset::Custom;
    ssr_cfg.ssr_enabled       = true;
    ssr_cfg.ssr_intensity     = 1.35f;
    ssr_cfg.ssr_max_roughness = 0.70f;
    fg.set_postfx_config(ssr_cfg);
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(ssr_scene, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &ssr_depth, false));
    std::vector<uint8_t> sdr_ssr;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(sdr_ssr));

    // Tight max roughness (attenuates SSR completely on est_roughness=0.10)
    PostFxConfig ssr_rough = ssr_cfg;
    ssr_rough.ssr_max_roughness = 0.08f;
    fg.set_postfx_config(ssr_rough);
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(ssr_scene, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &ssr_depth, false));
    std::vector<uint8_t> sdr_rough;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(sdr_rough));

    const RgbMean floor_off   = measure_rect_rgba8(sdr_off, W, H, 60u, 152u, 260u, 224u);
    const RgbMean floor_ssr   = measure_rect_rgba8(sdr_ssr, W, H, 60u, 152u, 260u, 224u);
    const RgbMean floor_rough = measure_rect_rgba8(sdr_rough, W, H, 60u, 152u, 260u, 224u);

    CHECK_TRUE(floor_ssr.g > floor_off.g + 6.0);
    CHECK_TRUE(floor_ssr.b > floor_off.b + 6.0);
    // Reflected light must carry cyan wall chromaticity (G/B gain much larger than R gain)
    CHECK_TRUE((floor_ssr.b - floor_ssr.r) > (floor_off.b - floor_off.r) + 5.0);
    // Tight roughness cutoff suppresses SSR
    CHECK_TRUE(floor_rough.b < floor_ssr.b - 4.0);

    // Flat-2D depth bypass on SSR
    VkImage flat_scene = VK_NULL_HANDLE;
    PresentDepthInfo flat_depth{};
    render_ssr_scene(flat_scene, flat_depth, true);
    fg.set_postfx_config(ssr_cfg);
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(flat_scene, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &flat_depth, false));
    std::vector<uint8_t> sdr_flat_ssr;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(sdr_flat_ssr));
    const RgbMean floor_flat = measure_rect_rgba8(sdr_flat_ssr, W, H, 60u, 152u, 260u, 224u);
    CHECK_NEAR(floor_flat.b, floor_off.b, 2.0);

    // ---- 3B: GPU Auto-Exposure HDR + Pre-UI_2D Invariance + 240 Hz Sub-Frame Stability ----
    auto render_3d_luma_scene = [&](uint8_t rgb_val, VkImage& out_img, PresentDepthInfo& out_depth) {
        CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(rgb_val, rgb_val, rgb_val, 0xFFu)));
        GsContextRegs regs{};
        regs.iip             = false;
        regs.zte_enabled     = true;
        regs.ztst            = 2u; // GEQUAL Reversed-Z so VkGsRenderer marks frame as 3D (is_2d_only == false)
        regs.clamp_region[2] = (W - 1u) << 16u;
        regs.clamp_region[3] = (H - 1u) << 16u;
        // Sloped 3D depth so auto_2d_depth_bypass recognizes this as a real 3D frame
        draw_depth_quad(gs, regs, 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                        z_view_to_ps2_z(4.0f), z_view_to_ps2_z(4.0f),
                        z_view_to_ps2_z(1.4f), z_view_to_ps2_z(1.4f),
                        pack_rgba(rgb_val, rgb_val, rgb_val, 0xFFu));
        VkImageView iv = VK_NULL_HANDLE;
        uint32_t sw = 0u, sh = 0u;
        CHECK_TRUE(gs.prepare_present_frame_ex(0u, 5u, 0x00u, W, H, out_img, iv, sw, sh, &out_depth));
        CHECK_TRUE(out_depth.valid && !out_depth.is_2d_only);
    };

    // Build an isolated crisp white UI_2D sprite in slot 0x8000 (top-left box).
    // Rendered right before each execute_frame_ex pair so the 2-slot VkGsRenderer ring holds
    // scene in slot A and UI in slot B simultaneously without aliasing!
    auto render_ui_plane = [&](VkImage& out_ui) {
        CHECK_TRUE(gs.select_framebuffer(0x8000u, 5u, 0x00u, 0x9800u, W, H, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(0x00000000u));
        GsContextRegs ur{};
        ur.iip             = false;
        ur.zte_enabled     = false;
        ur.clamp_region[2] = (W - 1u) << 16u;
        ur.clamp_region[3] = (H - 1u) << 16u;
        gs.submit_sprite(ur,
                         make_vtx(16.0f, 16.0f, 1.0f, pack_rgba(240u, 240u, 240u, 0xFFu)),
                         make_vtx(96.0f, 72.0f, 1.0f, pack_rgba(240u, 240u, 240u, 0xFFu)),
                         0.0f, 0.0f);
        VkImageView uiv = VK_NULL_HANDLE;
        uint32_t uw = 0u, uh = 0u;
        CHECK_TRUE(gs.prepare_present_frame(0x8000u, 5u, 0x00u, W, H, out_ui, uiv, uw, uh));
        CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
    };

    PostFxConfig ae_cfg{};
    ae_cfg.preset                = PostFxPreset::Custom;
    ae_cfg.auto_exposure_enabled = true;
    ae_cfg.auto_exposure_key     = 0.18f;
    ae_cfg.auto_exposure_speed   = 2.50f;
    ae_cfg.auto_2d_depth_bypass  = true;

    fg.set_runtime_options(HdrOutputMode::ScRgb, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect4_3, 4.0f / 3.0f);
    fg.set_postfx_config(ae_cfg);

    // 1. Dark 3D scene -> immediate snap boost (exposure_mult > 1.25)
    VkImage dark_img = VK_NULL_HANDLE, ui_img = VK_NULL_HANDLE;
    PresentDepthInfo dark_depth{};
    render_3d_luma_scene(42u, dark_img, dark_depth);
    render_ui_plane(ui_img);
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(dark_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   ui_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   1.0f, true, &dark_depth, false));
    float luma_dark = 0.0f, exp_dark = 0.0f;
    CHECK_TRUE(fg.readback_auto_exposure(luma_dark, exp_dark));
    CHECK_TRUE(exp_dark > 1.25f && exp_dark <= 2.7501f);

    std::vector<float> hdr_dark;
    CHECK_TRUE(fg.readback_final_hdr_rgba32f(hdr_dark));
    const std::size_t ui_idx = (40u * W + 48u) * 4u;
    const float ui_luma_dark = 0.2126f * hdr_dark[ui_idx + 0u] +
                               0.7152f * hdr_dark[ui_idx + 1u] +
                               0.0722f * hdr_dark[ui_idx + 2u];

    // 2. Bright 3D scene -> attenuation (exposure_mult < 0.85, clamped >= 0.35)
    VkImage bright_img = VK_NULL_HANDLE;
    PresentDepthInfo bright_depth{};
    render_3d_luma_scene(230u, bright_img, bright_depth);
    render_ui_plane(ui_img);
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(bright_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   ui_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   1.0f, true, &bright_depth, false));
    float luma_bright = 0.0f, exp_bright = 0.0f;
    CHECK_TRUE(fg.readback_auto_exposure(luma_bright, exp_bright));
    CHECK_TRUE(exp_bright >= 0.3499f && exp_bright < 0.85f);

    std::vector<float> hdr_bright;
    CHECK_TRUE(fg.readback_final_hdr_rgba32f(hdr_bright));
    const float ui_luma_bright = 0.2126f * hdr_bright[ui_idx + 0u] +
                                 0.7152f * hdr_bright[ui_idx + 1u] +
                                 0.0722f * hdr_bright[ui_idx + 2u];

    // Strict UI_2D luminance invariance in scRGB: paper_white=200 nits -> 200/80 = 2.5 linear scale
    // UI color 240/255 sRGB (~0.871 linear) * 2.5 ~= 2.18 scRGB units, strictly unaffected by exposure_mult!
    CHECK_NEAR(ui_luma_dark, ui_luma_bright, 0.015);
    CHECK_TRUE(ui_luma_dark > 1.8f && ui_luma_dark < 2.6f);

    // 3. Moderate transition temporal slewing (exponential smoothing without instant jump)
    VkImage mid_dark_img = VK_NULL_HANDLE;
    PresentDepthInfo mid_dark_depth{};
    render_3d_luma_scene(75u, mid_dark_img, mid_dark_depth);
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(mid_dark_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &mid_dark_depth, false));
    float l0 = 0.0f, e0 = 0.0f;
    CHECK_TRUE(fg.readback_auto_exposure(l0, e0));

    VkImage mid_bright_img = VK_NULL_HANDLE;
    PresentDepthInfo mid_bright_depth{};
    render_3d_luma_scene(175u, mid_bright_img, mid_bright_depth);
    CHECK_TRUE(fg.execute_frame_ex(mid_bright_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &mid_bright_depth, false));
    float l1 = 0.0f, e1 = 0.0f;
    CHECK_TRUE(fg.readback_auto_exposure(l1, e1));

    for (int f = 0; f < 10; ++f) {
        CHECK_TRUE(fg.execute_frame_ex(mid_bright_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                       1.0f, true, &mid_bright_depth, false));
    }
    float l11 = 0.0f, e11 = 0.0f;
    CHECK_TRUE(fg.readback_auto_exposure(l11, e11));
    // Must decrease smoothly over frames: e0 > e1 > e11
    CHECK_TRUE(e0 > e1 + 0.01f);
    CHECK_TRUE(e1 > e11 + 0.05f);

    // 4. Flat-2D depth bypass forces neutral exposure_mult == 1.0
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(flat_scene, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &flat_depth, false));
    float l_flat = 0.0f, e_flat = 0.0f;
    CHECK_TRUE(fg.readback_auto_exposure(l_flat, e_flat));
    CHECK_NEAR(e_flat, 1.0f, 1e-4);

    // 5. 240 Hz Sub-Frame Replay (SmoothMotion::On + SSR + Auto-Exposure): zero double-slewing
    PostFxConfig ultra = make_postfx_preset(PostFxPreset::UltraNextGen);
    fg.set_runtime_options(HdrOutputMode::ScRgb, 200.0f, 1000.0f, SmoothMotionMode::On,
                           WidescreenMode::Aspect16_9, 16.0f / 9.0f);
    fg.set_postfx_config(ultra);
    fg.reset_history();
    render_ssr_scene(ssr_scene, ssr_depth, false);
    render_ui_plane(ui_img);
    CHECK_TRUE(fg.execute_frame_ex(ssr_scene, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   ui_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   1.0f, true, &ssr_depth, false));
    render_3d_luma_scene(75u, mid_dark_img, mid_dark_depth);
    render_ui_plane(ui_img);
    CHECK_TRUE(fg.execute_frame_ex(mid_dark_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   ui_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   1.0f, true, &mid_dark_depth, false));
    float l_base = 0.0f, e_base = 0.0f;
    CHECK_TRUE(fg.readback_auto_exposure(l_base, e_base));

    for (float alpha : {0.25f, 0.50f, 0.75f}) {
        CHECK_TRUE(fg.execute_interpolated_subframe(alpha));
        float l_sub = 0.0f, e_sub = 0.0f;
        CHECK_TRUE(fg.readback_auto_exposure(l_sub, e_sub));
        CHECK_EQ(l_sub, l_base);
        CHECK_EQ(e_sub, e_base);
    }

    CHECK_EQ(gs.validation_error_count(), 0u);
    fg.shutdown();
    gs.shutdown();
    std::cout << "[INFO] Test 3 (Vulkan SSR + GPU Auto-Exposure HDR + Pre-UI_2D + 240Hz) completed\n";
}

// ============================================================================
// Test 4: HdTexManager v2 (PNG Encode, Mode-6 BC7 Mipmapped DDS, PBR Companions, Dump, CLI)
// ============================================================================
void test_hd_tex_v2_png_bc7_pbr_and_dump() {
    using namespace ps2::gs_vk;

    // 4a. Zero-dep PNG RGBA8 bit-exact roundtrip
    constexpr uint32_t W = 64u, H = 64u;
    std::vector<uint8_t> src_rgba(static_cast<std::size_t>(W) * H * 4u);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            const std::size_t i = (static_cast<std::size_t>(y) * W + x) * 4u;
            src_rgba[i + 0u] = static_cast<uint8_t>((x * 4u + y) & 0xFFu);
            src_rgba[i + 1u] = static_cast<uint8_t>((y * 4u) & 0xFFu);
            src_rgba[i + 2u] = static_cast<uint8_t>(220u - ((x + y) & 0x7Fu));
            src_rgba[i + 3u] = static_cast<uint8_t>(128u + ((x * 2u) & 0x7Fu));
        }
    }

    std::vector<uint8_t> png_bytes;
    std::string err;
    CHECK_TRUE(encode_png_rgba8(src_rgba.data(), W, H, png_bytes, &err));
    CHECK_TRUE(png_bytes.size() > 64u);

    DecodedPngRgba8 dec_png{};
    CHECK_TRUE(decode_png_rgba8(png_bytes.data(), png_bytes.size(), HdAlphaMode::Full_255, dec_png, &err));
    CHECK_EQ(dec_png.width, W);
    CHECK_EQ(dec_png.height, H);
    CHECK_EQ(dec_png.rgba8.size(), src_rgba.size());
    CHECK_EQ(std::memcmp(dec_png.rgba8.data(), src_rgba.data(), src_rgba.size()), 0);

    // 4b. Mode-6 BC7 mipmapped DDS bake + CPU decode PSNR >= 38 dB
    std::vector<uint8_t> dds_bytes;
    CHECK_TRUE(bake_rgba8_to_bc7_dds(src_rgba.data(), W, H, true, dds_bytes, &err));

    DecodedDdsBc7 dds{};
    CHECK_TRUE(parse_dds_dx10_bc7(dds_bytes.data(), dds_bytes.size(), dds, &err));
    CHECK_EQ(dds.width, W);
    CHECK_EQ(dds.height, H);
    CHECK_EQ(dds.mip_count, 7u); // 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1

    std::vector<uint8_t> dec_bc7;
    CHECK_TRUE(!dds.mips.empty());
    CHECK_TRUE(decode_bc7_mip_to_rgba8(dds.data.data() + dds.mips[0].byte_offset, dds.mips[0].byte_size, W, H, dec_bc7));
    CHECK_EQ(dec_bc7.size(), src_rgba.size());

    double mse_rgba = 0.0;
    for (std::size_t i = 0u; i < src_rgba.size(); ++i) {
        const double d = static_cast<double>(src_rgba[i]) - static_cast<double>(dec_bc7[i]);
        mse_rgba += d * d;
    }
    mse_rgba /= static_cast<double>(src_rgba.size());
    const double psnr_db = (mse_rgba > 1e-9) ? (10.0 * std::log10((255.0 * 255.0) / mse_rgba)) : 99.0;
    CHECK_TRUE(psnr_db >= 38.0);
    std::cout << "[INFO] Mode-6 BC7 64x64 RGBA PSNR = " << psnr_db << " dB\n";

    // 4c. PBR companion discovery (_n / _orm) + bake_hd_pack_directory + Vulkan bindless residency
    TempDirGuard tmp("ps2_phase9b_hd_pack");
    const std::filesystem::path src_pack_dir = tmp.dir / "src_pack";
    const std::filesystem::path dst_pack_dir = tmp.dir / "baked_pack";

    // Normal map (tangent flat blue-purple) & ORM map (AO=255, Roughness=90, Metallic=30)
    std::vector<uint8_t> n_rgba(static_cast<std::size_t>(W) * H * 4u);
    std::vector<uint8_t> orm_rgba(static_cast<std::size_t>(W) * H * 4u);
    for (std::size_t i = 0u; i < static_cast<std::size_t>(W) * H; ++i) {
        n_rgba[i * 4u + 0u] = 128u; n_rgba[i * 4u + 1u] = 128u; n_rgba[i * 4u + 2u] = 255u; n_rgba[i * 4u + 3u] = 255u;
        orm_rgba[i * 4u + 0u] = 255u; orm_rgba[i * 4u + 1u] = 90u; orm_rgba[i * 4u + 2u] = 30u; orm_rgba[i * 4u + 3u] = 255u;
    }
    std::vector<uint8_t> n_png, orm_png;
    CHECK_TRUE(encode_png_rgba8(n_rgba.data(), W, H, n_png, &err));
    CHECK_TRUE(encode_png_rgba8(orm_rgba.data(), W, H, orm_png, &err));

    const uint64_t key = compute_canonical_texture_key(W, H, src_rgba.data());
    CHECK_TRUE(key != 0u);
    const uint64_t png_hash = ps2::common::xxh3_64(png_bytes.data(), png_bytes.size());

    CHECK_TRUE(write_binary_file(src_pack_dir / "textures/hero.png", png_bytes.data(), png_bytes.size()));
    CHECK_TRUE(write_binary_file(src_pack_dir / "textures/hero_n.png", n_png.data(), n_png.size()));
    CHECK_TRUE(write_binary_file(src_pack_dir / "textures/hero_orm.png", orm_png.data(), orm_png.size()));

    const std::string toml = "format_version = 1\nhash_spec = \"ps2t-v1-xxh3-64\"\nindex = \"textures.tsv\"\n";
    CHECK_TRUE(write_binary_file(src_pack_dir / "pack.toml", toml.data(), toml.size()));

    char row_buf[256]{};
    std::snprintf(row_buf, sizeof(row_buf),
                  "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n"
                  "%016llx\t%u\t%u\t1\tpng\t0x00\tfull_255\t%016llx\ttextures/hero.png\n",
                  static_cast<unsigned long long>(key), W, H, static_cast<unsigned long long>(png_hash));
    CHECK_TRUE(write_binary_file(src_pack_dir / "textures.tsv", row_buf, std::strlen(row_buf)));

    HdTexturePack src_loaded;
    CHECK_TRUE(src_loaded.load_from_dir(src_pack_dir.string(), true, &err));
    const HdTexEntry* src_e = src_loaded.find_texture(key);
    CHECK_TRUE(src_e != nullptr);
    if (src_e != nullptr) {
        CHECK_TRUE(src_e->has_normal_map());
        CHECK_TRUE(src_e->has_orm_map());
        CHECK_EQ(src_e->normal_rel_path, std::string("textures/hero_n.png"));
        CHECK_EQ(src_e->orm_rel_path, std::string("textures/hero_orm.png"));
    }

    // Reject in-place baking (src_pack_dir == dst_pack_dir) cleanly without corrupting source pack
    {
        HdPackBakeStats inplace_stats{};
        std::string     inplace_err;
        CHECK_TRUE(!bake_hd_pack_directory(src_pack_dir.string(), src_pack_dir.string(), &inplace_stats, &inplace_err));
        CHECK_TRUE(!inplace_err.empty());
        CHECK_EQ(inplace_stats.textures_baked, 0u);
        CHECK_EQ(inplace_stats.total_output_bytes, 0u);

        HdTexturePack intact_src;
        CHECK_TRUE(intact_src.load_from_dir(src_pack_dir.string(), true, &err));
        const HdTexEntry* intact_e = intact_src.find_texture(key);
        CHECK_TRUE(intact_e != nullptr);
        if (intact_e != nullptr) {
            CHECK_EQ(intact_e->format, HdTexFormat::PngRgba8);
            CHECK_EQ(intact_e->rel_path, std::string("textures/hero.png"));
        }
    }

    HdPackBakeStats bstats{};
    CHECK_TRUE(bake_hd_pack_directory(src_pack_dir.string(), dst_pack_dir.string(), &bstats, &err));
    CHECK_EQ(bstats.textures_baked, 1u);
    CHECK_EQ(bstats.companions_baked, 2u);

    HdTexturePack baked_loaded;
    CHECK_TRUE(baked_loaded.load_from_dir(dst_pack_dir.string(), true, &err));
    const HdTexEntry* baked_e = baked_loaded.find_texture(key);
    CHECK_TRUE(baked_e != nullptr);
    if (baked_e != nullptr) {
        CHECK_EQ(baked_e->format, HdTexFormat::DdsBc7);
        CHECK_TRUE(baked_e->has_normal_map());
        CHECK_TRUE(baked_e->has_orm_map());
        CHECK_EQ(baked_e->normal_format, HdTexFormat::DdsBc7);
        CHECK_EQ(baked_e->orm_format, HdTexFormat::DdsBc7);
    }

    // Mount baked pack on live VkGsRenderer + HdTexManager to verify companion bindless slots & dump dedup
    VkGsRenderer gs;
    VkGsRendererConfig gcfg{};
    gcfg.fb_width          = 128u;
    gcfg.fb_height         = 128u;
    gcfg.upscale_factor    = 1.0f;
    gcfg.enable_validation = true;
    CHECK_TRUE(gs.init(gcfg));

    // Direct HdTexManager companion residency test
    {
        VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0u};
        VkSemaphoreCreateInfo     sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &tci, 0u};
        VkSemaphore               tsem = VK_NULL_HANDLE;
        CHECK_EQ(vkCreateSemaphore(gs.vk_device(), &sci, nullptr, &tsem), VK_SUCCESS);

        HdTexManager mgr;
        HdTexManagerConfig mcfg{};
        mcfg.pack_dir          = dst_pack_dir.string();
        mcfg.sync_load         = true;
        mcfg.verify_files      = true;
        mcfg.bc7_gpu_supported = gs.supports_bc7();

        VkBindlessTable btable;
        CHECK_TRUE(btable.init(gs.vk_device(), false, 1.0f));
        CHECK_TRUE(mgr.init(gs.vk_device(), gs.vk_physical_device(), tsem, &btable, mcfg));
        const HdResidentTexture* res = mgr.resolve_or_request(key, 1u);
        CHECK_TRUE(res != nullptr);
        if (res != nullptr) {
            CHECK_EQ(res->mip_count, 7u);
            CHECK_TRUE(res->slot != VkBindlessTable::kInvalidSlot);
            CHECK_TRUE(res->has_normal_map());
            CHECK_TRUE(res->has_orm_map());
            CHECK_TRUE(res->normal_slot != res->slot);
            CHECK_TRUE(res->orm_slot != res->slot);
            CHECK_TRUE(res->normal_slot != res->orm_slot);
        }
        mgr.shutdown();
        btable.destroy();
        vkDestroySemaphore(gs.vk_device(), tsem, nullptr);
    }

    // 4d. Guest texture dump deduplication in VkGsRenderer
    const std::filesystem::path dump_dir = tmp.dir / "dumped_tex";
    CHECK_TRUE(gs.set_texture_dump_dir(dump_dir.string()));
    CHECK_EQ(gs.dumped_texture_count(), 0u);

    // Upload a 32x32 PSMCT32 texture into VRAM at tbp0 = 0x0400 (page 32, well outside FB)
    constexpr uint32_t TW = 32u, TH = 32u;
    std::vector<uint8_t> guest_tex(TW * TH * 4u);
    for (uint32_t y = 0u; y < TH; ++y) {
        for (uint32_t x = 0u; x < TW; ++x) {
            const std::size_t idx = (y * TW + x) * 4u;
            guest_tex[idx + 0u] = static_cast<uint8_t>(x * 8u);
            guest_tex[idx + 1u] = static_cast<uint8_t>(y * 8u);
            guest_tex[idx + 2u] = 180u;
            guest_tex[idx + 3u] = 0x80u; // PS2 opaque alpha
        }
    }
    CHECK_TRUE(gs.upload_vram_swizzled(0x0400u, 1u, 0x00u, 0u, 0u, TW, TH, guest_tex.data(), guest_tex.size()));

    // Resolve the exact same texture across 3 frames -> must dump strictly ONCE (deduplicated)
    for (int f = 0; f < 3; ++f) {
        CHECK_TRUE(gs.select_framebuffer(0u, 2u, 0x00u, 0x100u, 128u, 128u, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(0xFF000000u));
        bool is_rtt = false;
        const uint32_t tid = gs.resolve_texture(0x0400u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0x80u, TW, TH, is_rtt);
        GsContextRegs tr{};
        tr.tme             = true;
        tr.clamp_region[2] = 127u << 16u;
        tr.clamp_region[3] = 127u << 16u;
        GsVertexHighRes v0 = make_vtx(8.0f, 8.0f, 1.0f, 0x80808080u);
        v0.st[0] = 0.0f; v0.st[1] = 0.0f;
        GsVertexHighRes v1 = make_vtx(72.0f, 72.0f, 1.0f, 0x80808080u);
        v1.st[0] = 1.0f; v1.st[1] = 1.0f;
        gs.submit_sprite(tr, v0, v1, 0.0f, 0.0f, tid, 0u, 0u, TW, TH);
        CHECK_TRUE(gs.flush_and_wait());
    }
    CHECK_EQ(gs.dumped_texture_count(), 1u);

    // Reload the dumped directory as a verified HdTexturePack!
    HdTexturePack dumped_pack;
    CHECK_TRUE(dumped_pack.load_from_dir(dump_dir.string(), true, &err));
    CHECK_EQ(dumped_pack.texture_count(), 1u);

    CHECK_EQ(gs.validation_error_count(), 0u);
    gs.shutdown();

#ifdef PS2_HOST_EXE
    // 4e. ps2_next_host --bake-hd-pack CLI verification
    const std::filesystem::path host_exe(PS2_HOST_EXE);
    if (std::filesystem::exists(host_exe)) {
        const std::filesystem::path cli_baked_dir = tmp.dir / "cli_baked";
        const std::string cmd =
            "\"\"" + host_exe.string() + "\" --bake-hd-pack \"" + src_pack_dir.string() +
            "\" \"" + cli_baked_dir.string() + "\"\"";
        CHECK_EQ(std::system(cmd.c_str()), 0);
        HdTexturePack cli_pack;
        CHECK_TRUE(cli_pack.load_from_dir(cli_baked_dir.string(), true, &err));
        CHECK_EQ(cli_pack.texture_count(), 1u);
    }
#endif

    std::cout << "[INFO] Test 4 (HdTexManager v2 PNG/BC7/PBR/Dump/CLI) completed\n";
}

#endif // PS2_HAS_VULKAN_HEADERS

// ============================================================================
// Test 5: Spu2Avx2 Hi-Fi Polyphase Sinc (Scalar==AVX2 + 14 kHz Treble) & Binaural Crossfeed
// ============================================================================
void test_spu2_hifi_sinc_and_binaural() {
    using namespace ps2::iop;

    // 5a. Exhaustive bit-exact scalar == AVX2 parity across all 256 phases & extreme boundaries
    const std::array<std::array<int16_t, 4>, 6> edge_quads = {{
        {-32768,  32767, -32768,  32767}, // full-scale Nyquist square wave (worst-case overshoot)
        { 32767, -32768,  32767, -32768},
        { 32767,  32767,  32767,  32767}, // DC max
        {-32768, -32768, -32768, -32768}, // DC min
        {     0,      0,      0,      0}, // silence
        {-18432,  12288,  29100, -24500}, // asymmetric waveform
    }};

    for (const auto& q : edge_quads) {
        for (uint32_t base_p = 0u; base_p < 256u; base_p += 8u) {
            int16_t  s3[8], s2[8], s1[8], s0[8], avx_out[8];
            uint32_t ph[8];
            for (uint32_t k = 0u; k < 8u; ++k) {
                s3[k] = q[0]; s2[k] = q[1]; s1[k] = q[2]; s0[k] = q[3];
                ph[k] = ((base_p + k) << 4u) | (k & 0xFu);
            }
            Spu2Avx2::interpolate_polyphase_sinc_avx2_8(s3, s2, s1, s0, ph, avx_out);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const int16_t sc = Spu2Avx2::interpolate_polyphase_sinc_scalar(s3[k], s2[k], s1[k], s0[k], ph[k]);
                CHECK_EQ(avx_out[k], sc);
            }
        }
    }

    // 5b. 14 kHz treble preservation: HiFiPolyphaseSinc vs Ps2Gaussian
    // Encode a clean 14 kHz sine into PS-ADPCM (filter 0, loopable) and play at fractional pitch 0x1040 (~1.015x)
    // so fractional phases sweep uniformly across all 256 phases in the 14 kHz treble band.
    constexpr std::size_t kNumBlocks = 40u;
    constexpr std::size_t kSrcSamples = kNumBlocks * 28u;
    std::vector<uint8_t> adpcm(kNumBlocks * 16u, 0u);
    constexpr double kTwoPi = 6.28318530717958647692;
    for (std::size_t b = 0u; b < kNumBlocks; ++b) {
        adpcm[b * 16u + 0u] = 0x00u; // filter=0, shift=0 -> nibbles << 12 ([-32768..+28672])
        adpcm[b * 16u + 1u] = (b + 1u == kNumBlocks) ? 0x03u : 0x00u; // LoopEnd + LoopRepeat
        for (std::size_t i = 0u; i < 14u; ++i) {
            const double t0 = static_cast<double>(b * 28u + i * 2u + 0u);
            const double t1 = static_cast<double>(b * 28u + i * 2u + 1u);
            const int n0 = std::clamp(static_cast<int>(std::llround(6.0 * std::sin(kTwoPi * 14000.0 * t0 / 48000.0))), -8, 7);
            const int n1 = std::clamp(static_cast<int>(std::llround(6.0 * std::sin(kTwoPi * 14000.0 * t1 / 48000.0))), -8, 7);
            adpcm[b * 16u + 2u + i] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4u));
        }
    }
    (void)kSrcSamples;

    auto measure_treble_rms = [&](Spu2InterpMode mode) -> double {
        Spu2Avx2 spu;
        spu.set_interp_mode(mode);
        spu.write_ram(0x1000u, adpcm.data(), adpcm.size());
        spu.sd_set_addr(sd::make_voice_entry(sd::kVaSsa, 0u, 0u), 0x1000u);
        spu.sd_set_addr(sd::make_voice_entry(sd::kVaLsax, 0u, 0u), 0x1000u);
        spu.sd_set_param(sd::make_voice_entry(sd::kVpPitch, 0u, 0u), 0x1040u); // ~14.2 kHz fractional resample
        spu.sd_set_param(sd::make_voice_entry(sd::kVpVoll, 0u, 0u), 0x3FFFu);
        spu.sd_set_param(sd::make_voice_entry(sd::kVpVolr, 0u, 0u), 0x3FFFu);
        spu.sd_set_param(sd::make_voice_entry(sd::kVpAdsr1, 0u, 0u), 0x000Fu); // instant attack, max sustain
        spu.sd_set_param(sd::make_voice_entry(sd::kVpAdsr2, 0u, 0u), 0x1F00u);
        spu.sd_set_switch(sd::make_core_entry(sd::kSKon, 0u), 1u);

        std::vector<float> out_f32(2048u * 2u, 0.0f);
        spu.mix_stereo_frames(2048u, nullptr, out_f32.data());

        double sq = 0.0;
        std::size_t cnt = 0u;
        for (std::size_t i = 256u; i < 2048u; ++i) {
            const float l = out_f32[i * 2u];
            CHECK_TRUE(std::isfinite(l));
            sq += static_cast<double>(l) * static_cast<double>(l);
            ++cnt;
        }
        return std::sqrt(sq / static_cast<double>(cnt));
    };

    const double rms_gauss = measure_treble_rms(Spu2InterpMode::Ps2Gaussian);
    const double rms_sinc  = measure_treble_rms(Spu2InterpMode::HiFiPolyphaseSinc);
    const double gain_db   = 20.0 * std::log10(std::max(rms_sinc, 1e-9) / std::max(rms_gauss, 1e-9));
    CHECK_TRUE(gain_db >= 2.5);
    std::cout << "[INFO] SPU2 14.2 kHz treble gain HiFiPolyphaseSinc vs Ps2Gaussian = +" << gain_db << " dB\n";

    // 5c. Energy-preserving ~700 Hz LPF delayed headphone binaural crossfeed
    auto run_hard_left_tone = [&](double freq_hz, bool enable_cf, float strength,
                                  double& out_rms_l, double& out_rms_r, float& out_early_r_max) {
        Spu2Avx2 spu;
        spu.set_binaural_crossfeed(enable_cf, strength);
        constexpr std::size_t kFrames = 2400u;
        std::vector<int16_t> adma(kFrames * 2u, 0);
        for (std::size_t i = 0u; i < kFrames; ++i) {
            adma[i * 2u + 0u] = static_cast<int16_t>(std::llround(18000.0 * std::sin(kTwoPi * freq_hz * static_cast<double>(i) / 48000.0)));
            adma[i * 2u + 1u] = 0; // Hard-panned Left only
        }
        spu.push_adma_pcm(0u, adma.data(), kFrames);
        std::vector<float> out(kFrames * 2u, 0.0f);
        spu.mix_stereo_frames(kFrames, nullptr, out.data());

        out_early_r_max = 0.0f;
        for (std::size_t i = 0u; i < 10u; ++i) {
            out_early_r_max = std::max(out_early_r_max, std::fabs(out[i * 2u + 1u]));
        }

        double sql = 0.0, sqr = 0.0;
        for (std::size_t i = 400u; i < kFrames; ++i) {
            sql += static_cast<double>(out[i * 2u + 0u]) * out[i * 2u + 0u];
            sqr += static_cast<double>(out[i * 2u + 1u]) * out[i * 2u + 1u];
        }
        out_rms_l = std::sqrt(sql / static_cast<double>(kFrames - 400u));
        out_rms_r = std::sqrt(sqr / static_cast<double>(kFrames - 400u));
    };

    double l_dry = 0.0, r_dry = 0.0, l_low = 0.0, r_low = 0.0, l_hi = 0.0, r_hi = 0.0;
    float  early_dry = 0.0f, early_low = 0.0f, early_hi = 0.0f;
    run_hard_left_tone(250.0,  false, 0.25f, l_dry, r_dry, early_dry);
    run_hard_left_tone(250.0,  true,  0.25f, l_low, r_low, early_low);
    run_hard_left_tone(8000.0, true,  0.25f, l_hi,  r_hi,  early_hi);

    CHECK_NEAR(r_dry, 0.0, 1e-6);
    CHECK_TRUE(early_low < 1e-5f); // ~250 us ITD delay means first 10 samples of R are silent
    CHECK_TRUE(r_low > 0.16 * l_low); // Low-frequency crossfeed reaches opposite ear
    // Energy preservation at low frequency: L^2 + R^2 ~= dry L^2
    const double e_dry = l_dry * l_dry;
    const double e_low = l_low * l_low + r_low * r_low;
    CHECK_NEAR(e_low, e_dry, 0.05 * e_dry);
    // ~700 Hz LPF head-shadow: 8 kHz crossfeed ratio must be >= 4x weaker than 250 Hz crossfeed ratio
    CHECK_TRUE((r_hi / std::max(l_hi, 1e-6)) * 4.0 < (r_low / std::max(l_low, 1e-6)));

    // Reset clears filter state cleanly while preserving configured flags, and chunking is continuous
    Spu2Avx2 spu_a, spu_b;
    spu_a.set_interp_mode(Spu2InterpMode::HiFiPolyphaseSinc);
    spu_a.set_binaural_crossfeed(true, 0.22f);
    spu_b.set_interp_mode(Spu2InterpMode::HiFiPolyphaseSinc);
    spu_b.set_binaural_crossfeed(true, 0.22f);

    std::vector<int16_t> chunk_in(1600u * 2u, 0);
    for (std::size_t i = 0u; i < 1600u; ++i) {
        chunk_in[i * 2u + 0u] = static_cast<int16_t>(16000.0 * std::sin(kTwoPi * 330.0 * static_cast<double>(i) / 48000.0));
        chunk_in[i * 2u + 1u] = static_cast<int16_t>(12000.0 * std::cos(kTwoPi * 440.0 * static_cast<double>(i) / 48000.0));
    }
    spu_a.push_adma_pcm(0u, chunk_in.data(), 1600u);
    spu_b.push_adma_pcm(0u, chunk_in.data(), 1600u);

    std::vector<float> out_one(1600u * 2u, 0.0f);
    std::vector<float> out_four(1600u * 2u, 0.0f);
    spu_a.mix_stereo_frames(1600u, nullptr, out_one.data());
    for (std::size_t c = 0u; c < 4u; ++c) {
        spu_b.mix_stereo_frames(400u, nullptr, out_four.data() + c * 400u * 2u);
    }
    for (std::size_t i = 0u; i < out_one.size(); ++i) {
        CHECK_NEAR(out_one[i], out_four[i], 1e-6);
    }

    spu_a.reset();
    CHECK_EQ(spu_a.interp_mode(), Spu2InterpMode::HiFiPolyphaseSinc);
    CHECK_EQ(spu_a.binaural_crossfeed_enabled(), true);
    std::vector<float> sil(128u * 2u, 1.0f);
    spu_a.mix_stereo_frames(128u, nullptr, sil.data());
    for (float v : sil) {
        CHECK_EQ(v, 0.0f);
    }

    std::cout << "[INFO] Test 5 (Spu2Avx2 HiFiPolyphaseSinc + Binaural Crossfeed) completed\n";
}

// ============================================================================
// Test 6: Mpeg2IpuDecoder & MpegHleBridge Adaptive 8x8 Block-Boundary Deblocking
// ============================================================================
void test_pss_mpeg2_8x8_deblocking() {
    using namespace ps2::host;

    // 6a. Direct 8x8 YCbCr 4:2:0 deblocking test: smooths quantization steps while preserving true edges bit-exact
    constexpr uint32_t W = 64u, H = 64u;
    constexpr uint32_t CW = W / 2u, CH = H / 2u;
    std::vector<uint8_t> y_plane(W * H, 100u);
    std::vector<uint8_t> cb_plane(CW * CH, 120u);
    std::vector<uint8_t> cr_plane(CW * CH, 122u);

    // Block step of +16 at x=8..15 (Y=116) and y=8..15 -> classic MPEG-2 quantization blocking
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 8u; x < 32u; ++x) {
            y_plane[y * W + x] = 116u;
        }
        // True high-contrast edge at x=40: 30 | 220 (step = 190 >> thr_edge)
        for (uint32_t x = 32u; x < 40u; ++x) y_plane[y * W + x] = 30u;
        for (uint32_t x = 40u; x < W; ++x)   y_plane[y * W + x] = 220u;
    }
    // Chroma 8x8 block step at cx=8..15 (Cb=132, Cr=134)
    for (uint32_t cy = 0u; cy < CH; ++cy) {
        for (uint32_t cx = 8u; cx < CW; ++cx) {
            cb_plane[cy * CW + cx] = 132u;
            cr_plane[cy * CW + cx] = 134u;
        }
    }

    const int y_step_before  = std::abs(static_cast<int>(y_plane[4u * W + 8u]) - static_cast<int>(y_plane[4u * W + 7u]));
    const int cb_step_before = std::abs(static_cast<int>(cb_plane[4u * CW + 8u]) - static_cast<int>(cb_plane[4u * CW + 7u]));
    const int cr_step_before = std::abs(static_cast<int>(cr_plane[4u * CW + 8u]) - static_cast<int>(cr_plane[4u * CW + 7u]));
    CHECK_EQ(y_step_before, 16);
    CHECK_EQ(cb_step_before, 12);
    CHECK_EQ(cr_step_before, 12);

    Mpeg2IpuDecoder::deblock_ycbcr420_8x8(y_plane.data(), W, cb_plane.data(), cr_plane.data(), CW, W, H, 16u);

    const int y_step_after  = std::abs(static_cast<int>(y_plane[4u * W + 8u]) - static_cast<int>(y_plane[4u * W + 7u]));
    const int cb_step_after = std::abs(static_cast<int>(cb_plane[4u * CW + 8u]) - static_cast<int>(cb_plane[4u * CW + 7u]));
    const int cr_step_after = std::abs(static_cast<int>(cr_plane[4u * CW + 8u]) - static_cast<int>(cr_plane[4u * CW + 7u]));

    CHECK_TRUE(y_step_after <= y_step_before / 2);
    CHECK_TRUE(cb_step_after <= cb_step_before / 2);
    CHECK_TRUE(cr_step_after <= cr_step_before / 2);

    // Real high-contrast edge at x=40 MUST remain 100% bit-exact (zero edge blur!)
    CHECK_EQ(y_plane[20u * W + 39u], 30u);
    CHECK_EQ(y_plane[20u * W + 40u], 220u);

    // 6b. Encoded .PSS (I + P frames) decode roundtrip with deblocking off vs on + MpegHleBridge toggle
    std::vector<uint8_t> f0(W * H * 4u, 0u);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            const uint8_t blk_val = static_cast<uint8_t>(90u + ((x / 8u) & 1u) * 18u + ((y / 8u) & 1u) * 14u);
            const std::size_t i = (y * W + x) * 4u;
            f0[i + 0u] = blk_val;
            f0[i + 1u] = blk_val;
            f0[i + 2u] = blk_val;
            f0[i + 3u] = 255u;
        }
    }
    std::vector<uint8_t> pss;
    CHECK_TRUE(Mpeg2IpuDecoder::encode_test_mpeg2_pss(W, H, {f0, f0}, 0, 0, {}, pss));

    PssDemuxer demuxer;
    PssDemuxResult dm{};
    CHECK_TRUE(demuxer.demux_memory(pss.data(), pss.size(), dm));
    CHECK_TRUE(!dm.video_es.empty());

    Mpeg2IpuDecoder dec_raw, dec_deb;
    dec_raw.set_deblock_enabled(false);
    dec_deb.set_deblock_enabled(true);
    CHECK_TRUE(!dec_raw.deblock_enabled());
    CHECK_TRUE(dec_deb.deblock_enabled());

    std::vector<DecodedVideoFrame> frames_raw, frames_deb;
    CHECK_TRUE(dec_raw.decode_stream(dm.video_es.data(), dm.video_es.size(), frames_raw));
    CHECK_TRUE(dec_deb.decode_stream(dm.video_es.data(), dm.video_es.size(), frames_deb));
    CHECK_EQ(frames_raw.size(), 2u);
    CHECK_EQ(frames_deb.size(), 2u);

    auto measure_8x8_boundary_step = [&](const DecodedVideoFrame& fr) -> double {
        double sum = 0.0;
        uint64_t cnt = 0u;
        for (uint32_t y = 0u; y < fr.height; ++y) {
            for (uint32_t bx = 8u; bx < fr.width; bx += 8u) {
                const int a = fr.rgba8[(y * fr.width + bx - 1u) * 4u];
                const int b = fr.rgba8[(y * fr.width + bx) * 4u];
                sum += std::abs(b - a);
                ++cnt;
            }
        }
        return (cnt > 0u) ? (sum / static_cast<double>(cnt)) : 0.0;
    };

    const double raw_b0 = measure_8x8_boundary_step(frames_raw[0]);
    const double deb_b0 = measure_8x8_boundary_step(frames_deb[0]);
    const double raw_b1 = measure_8x8_boundary_step(frames_raw[1]);
    const double deb_b1 = measure_8x8_boundary_step(frames_deb[1]);
    CHECK_TRUE(deb_b0 < raw_b0 * 0.65);
    CHECK_TRUE(deb_b1 < raw_b1 * 0.65);
    // Out-of-loop deblocking preserves P-frame stability (frame 1 matches frame 0 for zero-MV copy)
    CHECK_NEAR(deb_b0, deb_b1, 0.5);

    // MpegHleBridge forwarder check
    MpegHleBridge bridge;
    CHECK_TRUE(!bridge.deblock_enabled());
    bridge.set_deblock_enabled(true);
    CHECK_TRUE(bridge.deblock_enabled());
    bridge.set_deblock_enabled(false);
    CHECK_TRUE(!bridge.deblock_enabled());

    std::cout << "[INFO] Test 6 (Mpeg2IpuDecoder + MpegHleBridge 8x8 Deblocking) completed\n";
}

} // namespace

int main() {
    test_vu1_scene_probe_and_vm_wiring();
    test_postfx_v2_and_native_menu_kit();
#if PS2_HAS_VULKAN_HEADERS
    test_vulkan_ssr_and_auto_exposure_hdr();
    test_hd_tex_v2_png_bc7_pbr_and_dump();
#endif
    test_spu2_hifi_sinc_and_binaural();
    test_pss_mpeg2_8x8_deblocking();

    if (g_failures != 0) {
        std::cerr << "[FAIL] ps2_phase9b_visual_audio_bc7_tests: " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] ps2_phase9b_visual_audio_bc7_tests: ALL Phase 9B suites passed!\n";
    return 0;
}
