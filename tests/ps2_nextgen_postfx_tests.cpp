// tests/ps2_nextgen_postfx_tests.cpp
// Phase 8B Test Suite (#17):
// Quantitative GPU hardware verification (enable_validation = true, 0 Vulkan validation errors) of:
//  (a) GTAO crevice darkening + Jimenez multi-bounce colored AO retention;
//  (b) SSGI 1-bounce warm color bleed onto neutral receiver + bilateral/temporal denoiser stability;
//  (c) PCSS contact-hardening penumbra widening with blocker distance without darkening unoccluded backfaces;
//  (d) Volumetric Fog Beer-Lambert extinction + bounded Henyey-Greenstein forward scattering on distant geometry & sky;
//  (e) 5-Mip HDR Bloom smooth halo + Karis 5-group firefly suppression;
//  (f) Andreev Short/Long-Edge + Temporal DLAA + HDR-Safe RCAS diagonal staircasing reduction & zero 16x16 tile seams;
//  (g) Auto-2D flat-depth bypass, lazy QA 4K bandwidth gating, Ps2VmRuntime + --postfx CLI integration, and
//      strict UI_2D zero-bleed invariance audited live by agy-vision check-dump (UltraNextGen, 16:9, scRGB).

#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "host/postfx_profile.hpp"
#include "host/ps2_vm_runtime.hpp"
#include "host/qa_dump.hpp"
#include "host/vk_frame_graph.hpp"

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

constexpr uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 0xFFu) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

// Exact inverse of gs_postfx_gtao_ssgi.comp linearize_depth() for Reversed-Z 24-bit PS2 ZBUF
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
    x0 = std::min(x0, w);
    x1 = std::min(x1, w);
    y0 = std::min(y0, h);
    y1 = std::min(y1, h);
    if (x0 >= x1 || y0 >= y1) return {};
    double sr = 0.0, sg = 0.0, sb = 0.0;
    uint64_t cnt = 0u;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4u;
            sr += static_cast<double>(img[idx + 0u]);
            sg += static_cast<double>(img[idx + 1u]);
            sb += static_cast<double>(img[idx + 2u]);
            ++cnt;
        }
    }
    const double inv = 1.0 / static_cast<double>(std::max<uint64_t>(cnt, 1u));
    RgbMean m{};
    m.r    = sr * inv;
    m.g    = sg * inv;
    m.b    = sb * inv;
    m.luma = 0.2126 * m.r + 0.7152 * m.g + 0.0722 * m.b;
    return m;
}

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) return {};
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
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
    const auto tl = make_vtx(x0, y0, z_tl, rgba, regs.iip ? 1u : 0u);
    const auto tr = make_vtx(x1, y0, z_tr, rgba, regs.iip ? 1u : 0u);
    const auto bl = make_vtx(x0, y1, z_bl, rgba, regs.iip ? 1u : 0u);
    const auto br = make_vtx(x1, y1, z_br, rgba, regs.iip ? 1u : 0u);
    gs.submit_triangle(regs, tl, tr, bl, 0.0f, 0.0f);
    gs.submit_triangle(regs, tr, br, bl, 0.0f, 0.0f);
}

// ============================================================================
// Test (a): GTAO Crevice Darkening + Jimenez Multi-Bounce Color Retention
// ============================================================================
void test_a_gtao_crevice_and_multibounce(ps2::gs_vk::VkGsRenderer& gs, ps2::host::VkFrameGraph& fg) {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    constexpr uint32_t W = 320u, H = 240u;
    CHECK_TRUE(fg.resize(W, H));

    auto render_gtao_scene = [&](uint32_t wall_rgba, VkImage& out_img, PresentDepthInfo& out_depth) {
        CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(40u, 45u, 55u, 0xFFu)));

        GsContextRegs regs{};
        regs.iip             = false;
        regs.zte_enabled     = true;
        regs.ztst            = 1u; // ALWAYS for full-screen background depth seed
        regs.clamp_region[2] = (W - 1u) << 16u;
        regs.clamp_region[3] = (H - 1u) << 16u;

        // Wall at z_view = 2.0 across full viewport
        const float z_wall   = z_view_to_ps2_z(2.0f);
        const float z_pillar = z_view_to_ps2_z(1.45f);
        draw_depth_quad(gs, regs, 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                        z_wall, z_wall, z_wall, z_wall, wall_rgba);

        // Recessed crevice (x=120..146, y=40..200) flanked on BOTH sides by foreground pillars at z_view = 1.45
        regs.ztst = 2u; // GEQUAL Reversed-Z
        draw_depth_quad(gs, regs, 40.0f, 40.0f, 120.0f, 200.0f,
                        z_pillar, z_pillar, z_pillar, z_pillar, pack_rgba(120u, 110u, 100u, 0xFFu));
        draw_depth_quad(gs, regs, 146.0f, 40.0f, 212.0f, 200.0f,
                        z_pillar, z_pillar, z_pillar, z_pillar, pack_rgba(120u, 110u, 100u, 0xFFu));

        VkImageView iv = VK_NULL_HANDLE;
        uint32_t    sw = 0u, sh = 0u;
        CHECK_TRUE(gs.prepare_present_frame_ex(0u, 5u, 0x00u, W, H, out_img, iv, sw, sh, &out_depth));
        CHECK_TRUE(out_depth.valid);
        CHECK_TRUE(out_depth.reversed_z);
    };

    // Colored terracotta wall exercises both crevice darkening and Jimenez colored multi-bounce retention
    const uint32_t wall_color = pack_rgba(220u, 115u, 45u, 0xFFu);
    VkImage          scene_img = VK_NULL_HANDLE;
    PresentDepthInfo depth_info{};
    render_gtao_scene(wall_color, scene_img, depth_info);

    // 1. Baseline Off
    fg.set_runtime_options(HdrOutputMode::Sdr, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect4_3, 4.0f / 3.0f);
    fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &depth_info, false));
    std::vector<uint8_t> out_off;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_off));

    // 2. Single-Bounce GTAO (multi_bounce = false)
    PostFxConfig gtao_sb{};
    gtao_sb.preset            = PostFxPreset::Custom;
    gtao_sb.gtao_enabled      = true;
    gtao_sb.gtao_intensity    = 1.25f;
    gtao_sb.gtao_radius       = 1.25f;
    gtao_sb.gtao_multi_bounce = false;
    fg.set_postfx_config(gtao_sb);
    for (int f = 0; f < 3; ++f) {
        CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                       1.0f, true, &depth_info, false));
    }
    std::vector<uint8_t> out_sb;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_sb));

    // 3. Multi-Bounce GTAO (Jimenez colored AO, multi_bounce = true)
    PostFxConfig gtao_mb = gtao_sb;
    gtao_mb.gtao_multi_bounce = true;
    fg.set_postfx_config(gtao_mb);
    for (int f = 0; f < 3; ++f) {
        CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                       1.0f, true, &depth_info, false));
    }
    std::vector<uint8_t> out_mb;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_mb));

    // Crevice flanked by both pillars (x=124..142, y=70..170) vs open unoccluded wall (x=250..295, y=70..170)
    const RgbMean crev_off = measure_rect_rgba8(out_off, W, H, 124u, 70u, 142u, 170u);
    const RgbMean crev_sb  = measure_rect_rgba8(out_sb,  W, H, 124u, 70u, 142u, 170u);
    const RgbMean open_sb  = measure_rect_rgba8(out_sb,  W, H, 250u, 70u, 295u, 170u);
    const RgbMean crev_mb  = measure_rect_rgba8(out_mb,  W, H, 124u, 70u, 142u, 170u);

    CHECK_TRUE(crev_sb.luma < crev_off.luma * 0.85);
    CHECK_TRUE(crev_sb.luma < open_sb.luma * 0.85);
    // Open flat wall far from pillar must remain nearly unoccluded
    CHECK_TRUE(std::fabs(open_sb.luma - crev_off.luma) < 6.0);
    // Multi-bounce must still darken the crevice relative to Off, while retaining visibly more bounce color than single-bounce
    CHECK_TRUE(crev_mb.luma < crev_off.luma * 0.94);
    CHECK_TRUE(crev_mb.luma > crev_sb.luma + 3.0);
    CHECK_TRUE(crev_mb.r > crev_sb.r + 6.0);
    CHECK_EQ(gs.validation_error_count(), 0u);
    std::cout << "[INFO] Test (a) GTAO passed: off=" << crev_off.luma
              << " sb=" << crev_sb.luma << " mb=" << crev_mb.luma
              << " open=" << open_sb.luma << "\n";
}

// ============================================================================
// Test (b): SSGI 1-Bounce Warm Color Bleed + Bilateral/Temporal Denoiser Stability
// ============================================================================
void test_b_ssgi_color_bleed_and_denoiser(ps2::gs_vk::VkGsRenderer& gs, ps2::host::VkFrameGraph& fg) {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    constexpr uint32_t W = 320u, H = 240u;
    CHECK_TRUE(fg.resize(W, H));

    CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(32u, 32u, 32u, 0xFFu)));

    GsContextRegs regs{};
    regs.iip             = false;
    regs.zte_enabled     = true;
    regs.ztst            = 1u;
    regs.clamp_region[2] = (W - 1u) << 16u;
    regs.clamp_region[3] = (H - 1u) << 16u;

    // Seed background at z = 6.0
    const float z_bg = z_view_to_ps2_z(6.0f);
    draw_depth_quad(gs, regs, 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                    z_bg, z_bg, z_bg, z_bg, pack_rgba(32u, 32u, 32u, 0xFFu));

    regs.ztst = 2u; // GEQUAL Reversed-Z
    const float z_corner = z_view_to_ps2_z(3.0f);
    const float z_left   = z_view_to_ps2_z(1.35f);
    const float z_right  = z_view_to_ps2_z(2.15f);

    // Left emitter wall (x=24..152, y=24..216): vivid warm crimson-orange angled toward right wall
    draw_depth_quad(gs, regs, 24.0f, 24.0f, 152.0f, 216.0f,
                    z_left, z_corner, z_left, z_corner, pack_rgba(250u, 70u, 20u, 0xFFu));
    // Right neutral receiver wall (x=152..296, y=24..216): neutral gray angled toward left emitter wall
    draw_depth_quad(gs, regs, 152.0f, 24.0f, 296.0f, 216.0f,
                    z_corner, z_right, z_corner, z_right, pack_rgba(128u, 128u, 128u, 0xFFu));

    VkImage          scene_img = VK_NULL_HANDLE;
    VkImageView      iv        = VK_NULL_HANDLE;
    uint32_t         sw = 0u, sh = 0u;
    PresentDepthInfo depth_info{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 5u, 0x00u, W, H, scene_img, iv, sw, sh, &depth_info));
    CHECK_TRUE(depth_info.valid);

    // Baseline Off
    fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &depth_info, false));
    std::vector<uint8_t> out_off;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_off));

    // SSGI active (zero sky ambient boost so 1-bounce warm bleed is isolated cleanly)
    PostFxConfig ssgi{};
    ssgi.preset                 = PostFxPreset::Custom;
    ssgi.ssgi_enabled           = true;
    ssgi.ssgi_intensity         = 1.45f;
    ssgi.ssgi_radius            = 3.20f;
    ssgi.ssgi_bounce_saturation = 1.35f;
    ssgi.ssgi_ambient_boost     = 0.0f;
    ssgi.dlaa_temporal_weight   = 0.85f;
    fg.set_postfx_config(ssgi);

    std::vector<uint8_t> out_f3, out_f4;
    for (int f = 0; f < 5; ++f) {
        CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                       1.0f, true, &depth_info, false));
        if (f == 3) CHECK_TRUE(fg.readback_final_sdr_rgba8(out_f3));
        if (f == 4) CHECK_TRUE(fg.readback_final_sdr_rgba8(out_f4));
    }

    const RgbMean rec_off = measure_rect_rgba8(out_off, W, H, 162u, 70u, 206u, 170u);
    const RgbMean rec_gi  = measure_rect_rgba8(out_f4,  W, H, 162u, 70u, 206u, 170u);

    CHECK_TRUE(std::fabs(rec_off.r - rec_off.b) < 2.0);
    // Neutral receiver must pick up unmistakable warm red indirect bounce from the left emitter
    CHECK_TRUE(rec_gi.r > rec_off.r + 5.0);
    CHECK_TRUE(rec_gi.r > rec_gi.b + 6.0);

    // Temporal denoiser stability between static frames 3 and 4
    double delta_sum = 0.0;
    uint64_t delta_n = 0u;
    for (uint32_t y = 70u; y < 170u; ++y) {
        for (uint32_t x = 162u; x < 206u; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4u;
            for (std::size_t c = 0u; c < 3u; ++c) {
                delta_sum += std::fabs(static_cast<double>(out_f4[idx + c]) - static_cast<double>(out_f3[idx + c]));
                ++delta_n;
            }
        }
    }
    const double mean_temporal_delta = delta_sum / static_cast<double>(std::max<uint64_t>(delta_n, 1u));
    CHECK_TRUE(mean_temporal_delta < 2.5);
    CHECK_EQ(gs.validation_error_count(), 0u);
    std::cout << "[INFO] Test (b) SSGI passed: off=(" << rec_off.r << "," << rec_off.b
              << ") gi=(" << rec_gi.r << "," << rec_gi.b
              << ") temporal_delta=" << mean_temporal_delta << "\n";
}

// ============================================================================
// Test (c): PCSS Contact-Hardening Penumbra Widening + Unoccluded Backface Safety
// ============================================================================
void test_c_pcss_penumbra_and_backface_safety(ps2::gs_vk::VkGsRenderer& gs, ps2::host::VkFrameGraph& fg) {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    constexpr uint32_t W = 320u, H = 240u;
    CHECK_TRUE(fg.resize(W, H));

    CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(180u, 180u, 180u, 0xFFu)));

    GsContextRegs regs{};
    regs.iip             = false;
    regs.zte_enabled     = true;
    regs.ztst            = 1u;
    regs.clamp_region[2] = (W - 1u) << 16u;
    regs.clamp_region[3] = (H - 1u) << 16u;

    // Receiver wall at z_view = 4.0 facing camera (+Z)
    const float z_rec = z_view_to_ps2_z(4.0f);
    draw_depth_quad(gs, regs, 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                    z_rec, z_rec, z_rec, z_rec, pack_rgba(180u, 180u, 180u, 0xFFu));

    regs.ztst = 2u; // GEQUAL Reversed-Z

    // Light comes from (+0.78, 0.0, +0.62) (right & slightly front), casting shadows to the LEFT (-X) of blockers.
    // Upper blocker (y=24..104): CLOSE to receiver (z_view = 3.74) -> short blocker distance -> SHARP contact shadow edge!
    const float z_close = z_view_to_ps2_z(3.74f);
    draw_depth_quad(gs, regs, 160.0f, 24.0f, 212.0f, 104.0f,
                    z_close, z_close, z_close, z_close, pack_rgba(90u, 90u, 110u, 0xFFu));

    // Lower blocker (y=136..216): FARTHER along the light ray (z_view = 3.30) -> larger blocker distance -> WIDER penumbra!
    const float z_far_blk = z_view_to_ps2_z(3.30f);
    draw_depth_quad(gs, regs, 160.0f, 136.0f, 212.0f, 216.0f,
                    z_far_blk, z_far_blk, z_far_blk, z_far_blk, pack_rgba(90u, 90u, 110u, 0xFFu));

    // Unoccluded backface on far right (x=250..308, y=40..200): sharply tilted away from (+X) light
    // z goes from 3.90 (left) to 1.60 (right) => normal points strongly (-X, +Z), dot(n, light_dir) < 0!
    const float z_bf_l = z_view_to_ps2_z(3.90f);
    const float z_bf_r = z_view_to_ps2_z(1.60f);
    draw_depth_quad(gs, regs, 250.0f, 40.0f, 308.0f, 200.0f,
                    z_bf_l, z_bf_r, z_bf_l, z_bf_r, pack_rgba(165u, 165u, 165u, 0xFFu));

    VkImage          scene_img = VK_NULL_HANDLE;
    VkImageView      iv        = VK_NULL_HANDLE;
    uint32_t         sw = 0u, sh = 0u;
    PresentDepthInfo depth_info{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 5u, 0x00u, W, H, scene_img, iv, sw, sh, &depth_info));
    CHECK_TRUE(depth_info.valid);

    // Baseline Off
    fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &depth_info, false));
    std::vector<uint8_t> out_off;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_off));

    // PCSS only
    PostFxConfig pcss{};
    pcss.preset          = PostFxPreset::Custom;
    pcss.pcss_enabled    = true;
    pcss.pcss_intensity  = 0.85f;
    pcss.pcss_light_size = 0.25f;
    pcss.pcss_max_radius = 16.0f;
    pcss.light_dir[0]    = 0.78f;
    pcss.light_dir[1]    = 0.00f;
    pcss.light_dir[2]    = 0.62f;
    fg.set_postfx_config(pcss);
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &depth_info, false));
    std::vector<uint8_t> out_pcss;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_pcss));

    // Analyze horizontal shadow profile on receiver to the left of each blocker (x = 90..158)
    auto analyze_shadow_band = [&](uint32_t y0, uint32_t y1, double& out_min_luma, double& out_soft_ratio) {
        std::vector<double> profile(68u, 0.0);
        double min_v = 255.0;
        for (uint32_t i = 0u; i < 68u; ++i) {
            const uint32_t x = 90u + i;
            const RgbMean  m = measure_rect_rgba8(out_pcss, W, H, x, y0, x + 1u, y1);
            profile[i]       = m.luma;
            min_v            = std::min(min_v, m.luma);
        }
        out_min_luma = min_v;
        // Count pixels in the penumbra transition zone (between 15% and 85% of the shadow drop)
        const double lit_v = profile.front();
        const double drop  = std::max(lit_v - min_v, 1.0);
        const double lo    = min_v + 0.15 * drop;
        const double hi    = min_v + 0.85 * drop;
        uint32_t penumbra_px = 0u;
        for (double v : profile) {
            if (v >= lo && v <= hi) ++penumbra_px;
        }
        out_soft_ratio = static_cast<double>(penumbra_px);
    };

    double close_min = 255.0, close_penumbra = 0.0;
    double far_min   = 255.0, far_penumbra   = 0.0;
    analyze_shadow_band(44u, 84u,  close_min, close_penumbra);
    analyze_shadow_band(156u, 196u, far_min,  far_penumbra);

    const RgbMean unocc_rec = measure_rect_rgba8(out_pcss, W, H, 16u, 44u, 60u, 84u);
    CHECK_TRUE(close_min < unocc_rec.luma * 0.80);
    CHECK_TRUE(far_min   < unocc_rec.luma * 0.90);
    // Far blocker must yield a wider (softer) penumbra or shallower contact shadow core than the close contact blocker
    CHECK_TRUE(far_penumbra > close_penumbra || far_min > close_min + 4.0);

    // Unoccluded backface on far right (x=262..298, y=60..180) must NOT be darkened by PCSS!
    const RgbMean bf_off  = measure_rect_rgba8(out_off,  W, H, 262u, 60u, 298u, 180u);
    const RgbMean bf_pcss = measure_rect_rgba8(out_pcss, W, H, 262u, 60u, 298u, 180u);
    CHECK_TRUE(std::fabs(bf_pcss.luma - bf_off.luma) < 1.5);

    CHECK_EQ(gs.validation_error_count(), 0u);
    std::cout << "[INFO] Test (c) PCSS passed: unocc=" << unocc_rec.luma
              << " close_min=" << close_min << " (pen_px=" << close_penumbra << ")"
              << " far_min=" << far_min << " (pen_px=" << far_penumbra << ")"
              << " backface_diff=" << std::fabs(bf_pcss.luma - bf_off.luma) << "\n";
}

// ============================================================================
// Test (d): Volumetric Fog Beer-Lambert Extinction + Bounded Henyey-Greenstein
// ============================================================================
void test_d_volumetric_fog_extinction_and_hg(ps2::gs_vk::VkGsRenderer& gs, ps2::host::VkFrameGraph& fg) {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    constexpr uint32_t W = 320u, H = 240u;
    CHECK_TRUE(fg.resize(W, H));

    CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(24u, 32u, 48u, 0xFFu)));

    GsContextRegs regs{};
    regs.iip             = false;
    regs.zte_enabled     = true;
    regs.ztst            = 1u;
    regs.clamp_region[2] = (W - 1u) << 16u;
    regs.clamp_region[3] = (H - 1u) << 16u;

    // Sky (raw_d = 0.0 -> z_far) across top and background
    draw_depth_quad(gs, regs, 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                    0.0f, 0.0f, 0.0f, 0.0f, pack_rgba(24u, 32u, 48u, 0xFFu));

    regs.ztst = 2u; // GEQUAL Reversed-Z
    // Near geometry slab (z_view = 1.5) on left
    const float z_near_obj = z_view_to_ps2_z(1.5f);
    draw_depth_quad(gs, regs, 20.0f, 100.0f, 130.0f, 220.0f,
                    z_near_obj, z_near_obj, z_near_obj, z_near_obj, pack_rgba(40u, 40u, 40u, 0xFFu));
    // Distant geometry slab (z_view = 45.0) on right (same base dark albedo)
    const float z_far_obj = z_view_to_ps2_z(45.0f);
    draw_depth_quad(gs, regs, 190.0f, 100.0f, 300.0f, 220.0f,
                    z_far_obj, z_far_obj, z_far_obj, z_far_obj, pack_rgba(40u, 40u, 40u, 0xFFu));

    VkImage          scene_img = VK_NULL_HANDLE;
    VkImageView      iv        = VK_NULL_HANDLE;
    uint32_t         sw = 0u, sh = 0u;
    PresentDepthInfo depth_info{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 5u, 0x00u, W, H, scene_img, iv, sw, sh, &depth_info));
    CHECK_TRUE(depth_info.valid);

    // Baseline Off
    fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &depth_info, false));
    std::vector<uint8_t> out_off;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_off));

    // Fog with back-lit light_dir (0, 0, +1 -> behind camera, cos_theta < 0)
    PostFxConfig fog_back{};
    fog_back.preset                 = PostFxPreset::Custom;
    fog_back.volumetric_fog_enabled = true;
    fog_back.fog_density            = 0.055f;
    fog_back.fog_height_falloff     = 0.12f;
    fog_back.fog_anisotropy_g       = 0.78f;
    fog_back.fog_shaft_intensity    = 1.20f;
    fog_back.fog_color_rgb[0]       = 0.45f;
    fog_back.fog_color_rgb[1]       = 0.56f;
    fog_back.fog_color_rgb[2]       = 0.72f;
    fog_back.light_dir[0]           = 0.0f;
    fog_back.light_dir[1]           = 0.0f;
    fog_back.light_dir[2]           = 1.0f;
    fg.set_postfx_config(fog_back);
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &depth_info, false));
    std::vector<uint8_t> out_fog_back;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_fog_back));

    // Fog with forward-scattering light_dir (0, 0, -1 -> ahead of camera, cos_theta > 0 -> HG peak!)
    PostFxConfig fog_fwd = fog_back;
    fog_fwd.light_dir[2] = -1.0f;
    fg.set_postfx_config(fog_fwd);
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &depth_info, false));
    std::vector<uint8_t> out_fog_fwd;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_fog_fwd));
    std::vector<float> hdr_fog_fwd;
    CHECK_TRUE(fg.readback_final_hdr_rgba32f(hdr_fog_fwd));
    for (float v : hdr_fog_fwd) {
        CHECK_TRUE(std::isfinite(v) && v >= 0.0f && v <= 4.0f);
    }

    const RgbMean near_off  = measure_rect_rgba8(out_off,      W, H, 40u,  120u, 110u, 200u);
    const RgbMean far_off   = measure_rect_rgba8(out_off,      W, H, 210u, 120u, 280u, 200u);
    const RgbMean sky_off   = measure_rect_rgba8(out_off,      W, H, 100u, 12u,  220u, 60u);
    const RgbMean near_back = measure_rect_rgba8(out_fog_back, W, H, 40u,  120u, 110u, 200u);
    const RgbMean far_back  = measure_rect_rgba8(out_fog_back, W, H, 210u, 120u, 280u, 200u);
    const RgbMean sky_back  = measure_rect_rgba8(out_fog_back, W, H, 100u, 12u,  220u, 60u);
    const RgbMean far_fwd   = measure_rect_rgba8(out_fog_fwd,  W, H, 210u, 120u, 280u, 200u);
    const RgbMean sky_fwd   = measure_rect_rgba8(out_fog_fwd,  W, H, 100u, 12u,  220u, 60u);

    const double delta_near = near_back.luma - near_off.luma;
    const double delta_far  = far_back.luma  - far_off.luma;
    // Beer-Lambert extinction + inscatter: distant object must pick up far more fog than near object
    CHECK_TRUE(delta_far > 25.0);
    CHECK_TRUE(delta_far > delta_near * 3.0);
    // Sky receives bounded volumetric scattering (brighter than clear sky, strictly below clip saturation)
    CHECK_TRUE(sky_back.luma > sky_off.luma + 15.0);
    CHECK_TRUE(sky_fwd.luma < 252.0);
    // Henyey-Greenstein forward scattering increases inscatter when looking toward light
    CHECK_TRUE(far_fwd.luma > far_back.luma + 8.0);
    CHECK_TRUE(sky_fwd.luma > sky_back.luma + 8.0);

    // Regression (Finding #2): uniform upper-sky volumetric fog when sky spans >35% of viewport
    // (horizon at y=100 = 41.7% height -> y=8..28 is >35% above ground; must NOT drop to 0% fog!).
    const RgbMean upper_sky_top = measure_rect_rgba8(out_fog_back, W, H, 100u, 4u, 220u, 20u);
    CHECK_TRUE(upper_sky_top.luma > sky_off.luma + 12.0);
    CHECK_TRUE(std::fabs(upper_sky_top.luma - sky_back.luma) < 12.0);

    CHECK_EQ(gs.validation_error_count(), 0u);
    std::cout << "[INFO] Test (d) VolFog passed: delta_near=" << delta_near
              << " delta_far=" << delta_far << " sky_back=" << sky_back.luma
              << " sky_fwd=" << sky_fwd.luma << "\n";
}

// ============================================================================
// Test (e): 5-Mip HDR Bloom Smooth Halo + Karis 5-Group Firefly Suppression
// ============================================================================
void test_e_bloom_halo_and_karis_firefly(ps2::gs_vk::VkGsRenderer& gs, ps2::host::VkFrameGraph& fg) {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    constexpr uint32_t W = 320u, H = 240u;
    CHECK_TRUE(fg.resize(W, H));

    CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W, H, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(12u, 14u, 18u, 0xFFu)));

    GsContextRegs regs{};
    regs.iip             = false;
    regs.zte_enabled     = false;
    regs.clamp_region[2] = (W - 1u) << 16u;
    regs.clamp_region[3] = (H - 1u) << 16u;

    // Region 1 (left): solid 32x32 bright white emitter (x=64..96, y=104..136)
    gs.submit_sprite(regs,
                     make_vtx(64.0f, 104.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)),
                     make_vtx(96.0f, 136.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)), 0.0f, 0.0f);

    // Region 2 (right): isolated 1x1 sub-resolution firefly pixel at (240, 120)
    gs.submit_sprite(regs,
                     make_vtx(240.0f, 120.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)),
                     make_vtx(241.0f, 121.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)), 0.0f, 0.0f);

    VkImage     scene_img = VK_NULL_HANDLE;
    VkImageView iv        = VK_NULL_HANDLE;
    uint32_t    sw = 0u, sh = 0u;
    CHECK_TRUE(gs.prepare_present_frame(0u, 5u, 0x00u, W, H, scene_img, iv, sw, sh));

    PostFxConfig blm{};
    blm.preset          = PostFxPreset::Custom;
    blm.bloom_enabled   = true;
    blm.bloom_intensity = 0.60f;
    blm.bloom_threshold = 0.75f;
    blm.bloom_soft_knee = 0.45f;
    fg.set_postfx_config(blm);
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, nullptr, false));

    std::vector<uint8_t> out_blm;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_blm));

    const RgbMean bg      = measure_rect_rgba8(out_blm, W, H, 8u,   8u,   28u,  28u);
    const RgbMean halo_r6 = measure_rect_rgba8(out_blm, W, H, 100u, 114u, 106u, 126u); // ~6 px right of 32x32 emitter
    const RgbMean halo_r20 = measure_rect_rgba8(out_blm, W, H, 114u, 114u, 120u, 126u); // ~20 px right of 32x32 emitter
    const RgbMean firefly_halo = measure_rect_rgba8(out_blm, W, H, 244u, 116u, 250u, 124u); // ~4 px right of 1x1 firefly

    // Smooth monotonic radial decay of multi-mip halo
    CHECK_TRUE(halo_r6.luma > bg.luma + 10.0);
    CHECK_TRUE(halo_r20.luma > bg.luma + 1.5);
    CHECK_TRUE(halo_r6.luma > halo_r20.luma + 3.0);
    // Karis 5-group weighting suppresses single-pixel firefly blow-up relative to real emitter
    CHECK_TRUE((firefly_halo.luma - bg.luma) < (halo_r6.luma - bg.luma) * 0.35);

    CHECK_EQ(gs.validation_error_count(), 0u);
    std::cout << "[INFO] Test (e) 5-Mip Bloom passed: bg=" << bg.luma
              << " halo_r6=" << halo_r6.luma << " halo_r20=" << halo_r20.luma
              << " firefly_r4=" << firefly_halo.luma << "\n";
}

// ============================================================================
// Test (f): Andreev + Temporal DLAA + RCAS Staircasing Reduction & Zero 16x16 Tile Seams
// ============================================================================
void test_f_dlaa_rcas_and_zero_tile_seams(ps2::gs_vk::VkGsRenderer& gs, ps2::host::VkFrameGraph& fg) {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    constexpr uint32_t W = 256u, H = 256u;
    CHECK_TRUE(fg.resize(W, H));

    CHECK_TRUE(gs.select_framebuffer(0u, 4u, 0x00u, 200u, W, H, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(18u, 26u, 48u, 0xFFu)));

    GsContextRegs regs{};
    regs.iip             = false;
    regs.zte_enabled     = false;
    regs.clamp_region[2] = (W - 1u) << 16u;
    regs.clamp_region[3] = (H - 1u) << 16u;

    // 1. High-contrast shallow diagonal triangle crossing 16x16 tile borders (slope ~1:2.2 -> strong jagged steps)
    gs.submit_triangle(regs,
                       make_vtx(16.0f,  20.0f, 1.0f, pack_rgba(240u, 236u, 224u, 0xFFu)),
                       make_vtx(240.0f, 118.0f, 1.0f, pack_rgba(240u, 236u, 224u, 0xFFu)),
                       make_vtx(16.0f,  118.0f, 1.0f, pack_rgba(240u, 236u, 224u, 0xFFu)),
                       0.0f, 0.0f);

    // 2. Smooth horizontal Gouraud gradient across lower half (y=136..240) crossing ALL x=16*k & y=16*k seams!
    GsContextRegs grad_regs = regs;
    grad_regs.iip           = true;
    const auto gtl = make_vtx(0.0f,  136.0f, 1.0f, pack_rgba(40u,  70u, 110u, 0xFFu), 1u);
    const auto gtr = make_vtx(256.0f, 136.0f, 1.0f, pack_rgba(210u, 180u, 130u, 0xFFu), 1u);
    const auto gbl = make_vtx(0.0f,  240.0f, 1.0f, pack_rgba(60u,  120u, 160u, 0xFFu), 1u);
    const auto gbr = make_vtx(256.0f, 240.0f, 1.0f, pack_rgba(230u, 200u, 150u, 0xFFu), 1u);
    gs.submit_triangle(grad_regs, gtl, gtr, gbl, 0.0f, 0.0f);
    gs.submit_triangle(grad_regs, gtr, gbr, gbl, 0.0f, 0.0f);

    VkImage     scene_img = VK_NULL_HANDLE;
    VkImageView iv        = VK_NULL_HANDLE;
    uint32_t    sw = 0u, sh = 0u;
    CHECK_TRUE(gs.prepare_present_frame(0u, 4u, 0x00u, W, H, scene_img, iv, sw, sh));

    // Baseline Off
    fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, nullptr, false));
    std::vector<uint8_t> out_off;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_off));

    // Andreev DLAA + Temporal AA + RCAS (run 4 frames so temporal TAA + RCAS is fully active)
    PostFxConfig dlaa{};
    dlaa.preset               = PostFxPreset::Custom;
    dlaa.dlaa_enabled         = true;
    dlaa.dlaa_temporal_weight = 0.85f;
    dlaa.dlaa_rcas_sharpness  = 0.35f;
    fg.set_postfx_config(dlaa);
    for (int f = 0; f < 4; ++f) {
        CHECK_TRUE(fg.execute_frame_ex(scene_img, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                       1.0f, true, nullptr, false));
    }
    std::vector<uint8_t> out_dlaa;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(out_dlaa));

    // Count smooth intermediate AA transition pixels (luma in [45..210]) along the diagonal band (y=18..116, x=18..238)
    auto count_aa_pixels = [&](const std::vector<uint8_t>& img) -> uint32_t {
        uint32_t n = 0u;
        for (uint32_t y = 18u; y < 116u; ++y) {
            for (uint32_t x = 18u; x < 238u; ++x) {
                const std::size_t idx  = (static_cast<std::size_t>(y) * W + x) * 4u;
                const double      luma = 0.2126 * img[idx] + 0.7152 * img[idx + 1u] + 0.0722 * img[idx + 2u];
                if (luma > 45.0 && luma < 210.0) {
                    ++n;
                }
            }
        }
        return n;
    };

    const uint32_t aa_off  = count_aa_pixels(out_off);
    const uint32_t aa_dlaa = count_aa_pixels(out_dlaa);
    CHECK_TRUE(aa_dlaa > aa_off + 60u);

    // Verify ZERO 16x16 workgroup tile seams across the smooth Gouraud gradient AND across the diagonal!
    // At every x = 16*k boundary, compare |I(x) - I(x-1)| against local interior step |I(x-1) - I(x-2)|.
    int max_x_seam_excess = 0;
    for (uint32_t y = 144u; y < 232u; ++y) {
        for (uint32_t bx = 16u; bx < W - 16u; bx += 16u) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                const int v_m2 = static_cast<int>(out_dlaa[(y * W + (bx - 2u)) * 4u + c]);
                const int v_m1 = static_cast<int>(out_dlaa[(y * W + (bx - 1u)) * 4u + c]);
                const int v_0  = static_cast<int>(out_dlaa[(y * W + bx)        * 4u + c]);
                const int v_p1 = static_cast<int>(out_dlaa[(y * W + (bx + 1u)) * 4u + c]);
                const int bnd_step = std::abs(v_0 - v_m1);
                const int int_step = std::max(std::abs(v_m1 - v_m2), std::abs(v_p1 - v_0));
                max_x_seam_excess  = std::max(max_x_seam_excess, bnd_step - int_step);
            }
        }
    }
    int max_y_seam_excess = 0;
    for (uint32_t by = 144u; by < 232u; by += 16u) {
        for (uint32_t x = 8u; x < W - 8u; ++x) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                const int v_m2 = static_cast<int>(out_dlaa[((by - 2u) * W + x) * 4u + c]);
                const int v_m1 = static_cast<int>(out_dlaa[((by - 1u) * W + x) * 4u + c]);
                const int v_0  = static_cast<int>(out_dlaa[(by        * W + x) * 4u + c]);
                const int v_p1 = static_cast<int>(out_dlaa[((by + 1u) * W + x) * 4u + c]);
                const int bnd_step = std::abs(v_0 - v_m1);
                const int int_step = std::max(std::abs(v_m1 - v_m2), std::abs(v_p1 - v_0));
                max_y_seam_excess  = std::max(max_y_seam_excess, bnd_step - int_step);
            }
        }
    }
    CHECK_TRUE(max_x_seam_excess <= 2);
    CHECK_TRUE(max_y_seam_excess <= 2);

    CHECK_EQ(gs.validation_error_count(), 0u);
    std::cout << "[INFO] Test (f) DLAA+TAA+RCAS passed: aa_px_off=" << aa_off
              << " aa_px_dlaa=" << aa_dlaa
              << " max_seam_excess=(x:" << max_x_seam_excess << ", y:" << max_y_seam_excess << ")\n";
}

// ============================================================================
// Test (g): Auto-2D Flat-Depth Bypass, Lazy QA Bandwidth Gating, Ps2VmRuntime,
//           --postfx CLI, UI_2D Zero-Bleed & Live agy-vision check-dump (UltraNextGen, 16:9, scRGB)
// ============================================================================
void test_g_auto2d_lazy_qa_vm_runtime_ui_bleed_and_agy_vision(ps2::gs_vk::VkGsRenderer& gs,
                                                              ps2::host::VkFrameGraph&  fg) {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    // --- Part G1: Auto-2D Flat-Depth Bypass ---
    constexpr uint32_t W2 = 320u, H2 = 240u;
    CHECK_TRUE(fg.resize(W2, H2));

    CHECK_TRUE(gs.select_framebuffer(0u, 5u, 0x00u, 200u, W2, H2, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(96u, 118u, 148u, 0xFFu)));
    GsContextRegs flat_regs{};
    flat_regs.iip             = false;
    flat_regs.zte_enabled     = true;
    flat_regs.ztst            = 1u; // ALWAYS
    flat_regs.clamp_region[2] = (W2 - 1u) << 16u;
    flat_regs.clamp_region[3] = (H2 - 1u) << 16u;
    // Constant flat depth z_view = 5.0 across 100% of viewport (2D title screen / menu)
    const float z_flat = z_view_to_ps2_z(5.0f);
    draw_depth_quad(gs, flat_regs, 0.0f, 0.0f, static_cast<float>(W2), static_cast<float>(H2),
                    z_flat, z_flat, z_flat, z_flat, pack_rgba(96u, 118u, 148u, 0xFFu));
    draw_depth_quad(gs, flat_regs, 60.0f, 60.0f, 180.0f, 180.0f,
                    z_flat, z_flat, z_flat, z_flat, pack_rgba(210u, 160u, 80u, 0xFFu));

    VkImage          flat_img = VK_NULL_HANDLE;
    VkImageView      flat_iv  = VK_NULL_HANDLE;
    uint32_t         fw = 0u, fh = 0u;
    PresentDepthInfo flat_depth{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 5u, 0x00u, W2, H2, flat_img, flat_iv, fw, fh, &flat_depth));
    CHECK_TRUE(flat_depth.valid);

    fg.set_runtime_options(HdrOutputMode::Sdr, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect4_3, 4.0f / 3.0f);
    fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
    fg.reset_history();
    CHECK_TRUE(fg.execute_frame_ex(flat_img, W2, H2, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &flat_depth, false));
    std::vector<uint8_t> flat_off;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(flat_off));

    PostFxConfig all_depth_fx{};
    all_depth_fx.preset                 = PostFxPreset::Custom;
    all_depth_fx.gtao_enabled           = true;
    all_depth_fx.gtao_intensity         = 1.4f;
    all_depth_fx.ssgi_enabled           = true;
    all_depth_fx.ssgi_intensity         = 1.2f;
    all_depth_fx.pcss_enabled           = true;
    all_depth_fx.pcss_intensity         = 0.9f;
    all_depth_fx.volumetric_fog_enabled = true;
    all_depth_fx.fog_density            = 0.12f;
    all_depth_fx.auto_2d_depth_bypass   = true;
    fg.set_postfx_config(all_depth_fx);
    CHECK_TRUE(fg.execute_frame_ex(flat_img, W2, H2, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED,
                                   1.0f, true, &flat_depth, false));
    std::vector<uint8_t> flat_bypassed;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(flat_bypassed));

    int max_flat_diff = 0;
    for (std::size_t i = 0u; i < flat_off.size(); ++i) {
        max_flat_diff = std::max(max_flat_diff, std::abs(static_cast<int>(flat_bypassed[i]) - static_cast<int>(flat_off[i])));
    }
    CHECK_TRUE(max_flat_diff <= 1);
    std::cout << "[INFO] Test (g1) Auto-2D flat-depth bypass passed: max_diff=" << max_flat_diff << "\n";

    // --- Part G2: Lazy QA Bandwidth Gating + pass_order() Contract ---
    PostFxConfig ultra = make_postfx_preset(PostFxPreset::UltraNextGen);
    fg.set_runtime_options(HdrOutputMode::ScRgb, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect16_9, 16.0f / 9.0f);
    fg.set_postfx_config(ultra);

    const auto ord_ultra = fg.pass_order();
    CHECK_EQ(ord_ultra.size(), 4u);
    CHECK_EQ(ord_ultra[0], std::string("scene_render"));
    CHECK_EQ(ord_ultra[1], std::string("postfx_lighting"));
    CHECK_EQ(ord_ultra[2], std::string("hdr_tonemap"));
    CHECK_EQ(ord_ultra[3], std::string("ui_compose"));

    fg.set_runtime_options(HdrOutputMode::ScRgb, 200.0f, 1000.0f, SmoothMotionMode::On,
                           WidescreenMode::Aspect16_9, 16.0f / 9.0f);
    const auto ord_sm_ultra = fg.pass_order();
    CHECK_EQ(ord_sm_ultra.size(), 5u);
    CHECK_EQ(ord_sm_ultra[0], std::string("scene_render"));
    CHECK_EQ(ord_sm_ultra[1], std::string("smooth_motion"));
    CHECK_EQ(ord_sm_ultra[2], std::string("postfx_lighting"));
    CHECK_EQ(ord_sm_ultra[3], std::string("hdr_tonemap"));
    CHECK_EQ(ord_sm_ultra[4], std::string("ui_compose"));

    // --- Part G3: Strict UI_2D Zero-Bleed Invariance + Live agy-vision check-dump (UltraNextGen, 16:9, scRGB) ---
    constexpr uint32_t W16 = 640u, H16 = 360u, UI_W = 480u;
    CHECK_TRUE(fg.resize(W16, H16));
    fg.set_runtime_options(HdrOutputMode::ScRgb, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect16_9, 16.0f / 9.0f);
    fg.set_postfx_config(ultra);
    fg.reset_history();

    auto render_16_9_world_and_ui = [&](VkImage& out_world, PresentDepthInfo& out_depth, VkImage& out_ui) {
        CHECK_TRUE(gs.select_framebuffer(0u, 10u, 0x00u, 320u, W16, H16, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(pack_rgba(32u, 52u, 88u, 0xFFu)));

        GsContextRegs wr{};
        wr.iip             = true;
        wr.zte_enabled     = true;
        wr.ztst            = 1u;
        wr.clamp_region[2] = (W16 - 1u) << 16u;
        wr.clamp_region[3] = (H16 - 1u) << 16u;

        // Sky + floor depth gradient (far sky z=0 -> near floor z=2.0)
        const float z_sky   = 0.0f;
        const float z_hor   = z_view_to_ps2_z(18.0f);
        const float z_floor = z_view_to_ps2_z(2.2f);
        draw_depth_quad(gs, wr, 0.0f, 0.0f, static_cast<float>(W16), static_cast<float>(H16) * 0.52f,
                        z_sky, z_sky, z_sky, z_sky, pack_rgba(52u, 82u, 134u, 0xFFu));
        draw_depth_quad(gs, wr, 0.0f, static_cast<float>(H16) * 0.52f, static_cast<float>(W16), static_cast<float>(H16),
                        z_hor, z_hor, z_floor, z_floor, pack_rgba(78u, 102u, 84u, 0xFFu));

        // 3D geometric architecture + bright emitter + specular highlight (exercises all 6 Post-FX stages!)
        wr.ztst = 2u; // GEQUAL Reversed-Z
        wr.iip  = false;
        const float z_pil = z_view_to_ps2_z(3.2f);
        draw_depth_quad(gs, wr, 24.0f, 70.0f, 92.0f, 290.0f,
                        z_pil, z_pil, z_pil, z_pil, pack_rgba(168u, 118u, 74u, 0xFFu));
        draw_depth_quad(gs, wr, 548.0f, 70.0f, 616.0f, 290.0f,
                        z_pil, z_pil, z_pil, z_pil, pack_rgba(82u, 144u, 178u, 0xFFu));

        const float z_tri = z_view_to_ps2_z(2.6f);
        gs.submit_triangle(wr,
                           make_vtx(320.0f, 68.0f,  z_tri, pack_rgba(214u, 168u, 82u, 0xFFu)),
                           make_vtx(430.0f, 270.0f, z_tri, pack_rgba(176u, 78u, 96u, 0xFFu)),
                           make_vtx(210.0f, 270.0f, z_tri, pack_rgba(62u, 138u, 174u, 0xFFu)),
                           0.0f, 0.0f);

        // Small crisp specular patch (<1% area) for Bloom + HDR expansion
        const float z_spec = z_view_to_ps2_z(2.1f);
        draw_depth_quad(gs, wr, 306.0f, 112.0f, 334.0f, 132.0f,
                        z_spec, z_spec, z_spec, z_spec, pack_rgba(255u, 255u, 255u, 0xFFu));

        VkImageView wv = VK_NULL_HANDLE;
        uint32_t    ww = 0u, wh = 0u;
        CHECK_TRUE(gs.prepare_present_frame_ex(0u, 10u, 0x00u, W16, H16, out_world, wv, ww, wh, &out_depth));
        CHECK_TRUE(out_depth.valid);

        // Isolated transparent 4:3 UI_2D framebuffer (480x360)
        CHECK_TRUE(gs.select_framebuffer(160u, 8u, 0x00u, 480u, UI_W, H16, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(0x00000000u));
        GsContextRegs ur{};
        ur.iip             = false;
        ur.zte_enabled     = false;
        ur.clamp_region[2] = (UI_W - 1u) << 16u;
        ur.clamp_region[3] = (H16 - 1u) << 16u;
        // Opaque dark HUD panel + green HP gauge + paper-white badge directly over active 3D post-fx geometry!
        gs.submit_sprite(ur, make_vtx(24.0f, 20.0f, 1.0f, pack_rgba(24u, 32u, 48u, 0xFFu)),
                         make_vtx(196.0f, 64.0f, 1.0f, pack_rgba(24u, 32u, 48u, 0xFFu)), 0.0f, 0.0f);
        gs.submit_sprite(ur, make_vtx(32.0f, 30.0f, 1.0f, pack_rgba(72u, 208u, 112u, 0xFFu)),
                         make_vtx(168.0f, 44.0f, 1.0f, pack_rgba(72u, 208u, 112u, 0xFFu)), 0.0f, 0.0f);
        gs.submit_sprite(ur, make_vtx(UI_W - 72.0f, 20.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)),
                         make_vtx(UI_W - 24.0f, 52.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)), 0.0f, 0.0f);

        VkImageView uv = VK_NULL_HANDLE;
        uint32_t    uw = 0u, uh = 0u;
        CHECK_TRUE(gs.prepare_present_frame(160u, 8u, 0x00u, UI_W, H16, out_ui, uv, uw, uh));
    };

    VkImage          world_img = VK_NULL_HANDLE;
    VkImage          ui_img    = VK_NULL_HANDLE;
    PresentDepthInfo world_depth{};
    render_16_9_world_and_ui(world_img, world_depth, ui_img);

    // Warm up temporal histories with write_qa_outputs = false and verify lazy QA gating flag!
    for (int f = 0; f < 2; ++f) {
        CHECK_TRUE(fg.execute_frame_ex(world_img, W16, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       ui_img, UI_W, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       1.0f, true, &world_depth, false));
        CHECK_TRUE(!fg.last_qa_outputs_valid());
    }

    // Verify strict UI_2D zero-bleed invariance in HDR scRGB (paper_white = 200 -> 2.500 exact on opaque white badge!)
    // Badge is at UI x=[408..456], y=[20..52]; centered 4:3 offset in 640px 16:9 is +80px => x=[488..536]
    std::vector<float> ultra_hdr;
    CHECK_TRUE(fg.readback_final_hdr_rgba32f(ultra_hdr));
    const std::size_t badge_px = (36u * W16 + 512u) * 4u;
    CHECK_TRUE(std::fabs(ultra_hdr[badge_px + 0u] - 2.50f) < 0.04f);
    CHECK_TRUE(std::fabs(ultra_hdr[badge_px + 1u] - 2.50f) < 0.04f);
    CHECK_TRUE(std::fabs(ultra_hdr[badge_px + 2u] - 2.50f) < 0.04f);

    // Also verify opaque green HP gauge in SDR matches exact UI color (72, 208, 112) with zero Post-FX bleed
    // HP gauge UI x=[32..168], y=[30..44] => output x=[112..248], y=[30..44]
    // (In scRGB mode with write_qa_outputs=false, readback_final_sdr_rgba8 also exercises lazy kOutSdr materialization!)
    std::vector<uint8_t> ultra_sdr;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(ultra_sdr));
    const std::size_t hp_px = (37u * W16 + 180u) * 4u;
    CHECK_TRUE(std::abs(static_cast<int>(ultra_sdr[hp_px + 0u]) - 72)  <= 2);
    CHECK_TRUE(std::abs(static_cast<int>(ultra_sdr[hp_px + 1u]) - 208) <= 2);
    CHECK_TRUE(std::abs(static_cast<int>(ultra_sdr[hp_px + 2u]) - 112) <= 2);

    // Regression (Finding #3): high additive bloom + specular in scRGB (peak_ch > 1.8) must remain finite & bright
    // (clamped tanh prevents exp(2x) FP32 overflow -> NaN black holes in specular cores).
    {
        PostFxConfig bright_hdr = make_postfx_preset(PostFxPreset::UltraNextGen);
        bright_hdr.bloom_intensity = 1.45f;
        bright_hdr.bloom_threshold = 0.25f;
        fg.set_postfx_config(bright_hdr);
        CHECK_TRUE(fg.execute_frame_ex(world_img, W16, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       ui_img, UI_W, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       1.0f, false, &world_depth, false));
        std::vector<float> high_hdr;
        CHECK_TRUE(fg.readback_final_hdr_rgba32f(high_hdr));
        for (float v : high_hdr) {
            CHECK_TRUE(std::isfinite(v) && v >= 0.0f);
        }
        // Specular patch center at (320, 122) must approach peak_nits/80 = 12.5 scRGB, NEVER black (0.0)!
        const std::size_t spec_px = (122u * W16 + 320u) * 4u;
        CHECK_TRUE(high_hdr[spec_px + 0u] > 8.0f && high_hdr[spec_px + 1u] > 8.0f && high_hdr[spec_px + 2u] > 8.0f);
        // Restore UltraNextGen before QA dump below
        fg.set_postfx_config(make_postfx_preset(PostFxPreset::UltraNextGen));
        CHECK_TRUE(fg.execute_frame_ex(world_img, W16, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       ui_img, UI_W, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       1.0f, true, &world_depth, false));
    }

    // Dump 2 frames via QaDumper (frame 0 lazily materializes from write_qa_outputs=false; frame 1 writes directly!)
    TempDirGuard tmp("ps2_phase8b_postfx_qa");
    const std::filesystem::path dump_dir = tmp.dir / "ultra_16_9_scrgb";
    QaDumper                    dumper;
    QaDumpConfig                qcfg{};
    qcfg.dump_dir          = dump_dir.string();
    qcfg.project_id        = "ps2recomp_next";
#ifdef PS2_HOST_EXE
    qcfg.binary_path       = PS2_HOST_EXE;
#else
    qcfg.binary_blake3     = blake3_hash_bytes("ps2_nextgen_postfx_tests", 24u);
#endif
    qcfg.scene_id          = "phase8b_ultra_16_9_scrgb";
    qcfg.scene_static      = true;
    qcfg.backend           = "vulkan";
    qcfg.frame_graph_order = fg.pass_order();
    std::string qa_err;
    CHECK_TRUE(dumper.begin_dump(qcfg, qa_err));

    // Frame 0: executed with write_qa_outputs=false -> dump_frame_to_qa MUST lazily materialize QA images!
    CHECK_TRUE(!fg.last_qa_outputs_valid());
    CHECK_TRUE(fg.dump_frame_to_qa(dumper, 0u, 1.0f, nullptr, 0u, 0u, nullptr, qa_err));
    CHECK_TRUE(fg.last_qa_outputs_valid());

    // Frame 1: executed with write_qa_outputs=true -> already materialized
    CHECK_TRUE(fg.execute_frame_ex(world_img, W16, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   ui_img, UI_W, H16, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   1.0f, true, &world_depth, true));
    CHECK_TRUE(fg.last_qa_outputs_valid());
    CHECK_TRUE(fg.dump_frame_to_qa(dumper, 1u, 1.0f, nullptr, 0u, 0u, nullptr, qa_err));

    QaTelemetry qtel{};
    qtel.validation_errors = gs.validation_error_count();
    Ps2Telemetry ptel{};
    ptel.render_passes_per_frame = 2u;
    ptel.barriers_per_frame      = 4u;
    ptel.hw_rop_ratio            = 1.0;
    ptel.vu1_aot_hit_rate        = 1.0;
    dumper.set_telemetry(qtel, ptel);

    std::string manifest_path;
    CHECK_TRUE(dumper.write_manifest(manifest_path, qa_err));

    const std::filesystem::path agy_vision_exe("C:/Users/Jael/.cargo/bin/agy-vision.exe");
    if (std::filesystem::exists(agy_vision_exe)) {
        const std::filesystem::path rep_path = dump_dir / "agy_vision_report.json";
        const std::string av_cmd =
            "\"\"" + agy_vision_exe.string() + "\" check-dump --manifest \"" + manifest_path +
            "\" --out-dir \"" + dump_dir.string() + "\" > \"" + rep_path.string() + "\"\"";
        const int av_rc = std::system(av_cmd.c_str());
        const std::string rep = read_text_file(rep_path);
        if (av_rc != 0 || rep.find("\"passed\": true") == std::string::npos ||
            rep.find("\"failed_rules\": []") == std::string::npos) {
            std::cerr << "[agy-vision] UltraNextGen 16:9 scRGB FAILED (rc=" << av_rc << "):\n" << rep << "\n";
        }
        CHECK_EQ(av_rc, 0);
        CHECK_TRUE(rep.find("\"passed\": true") != std::string::npos);
        CHECK_TRUE(rep.find("\"failed_rules\": []") != std::string::npos);
        std::cout << "[INFO] Test (g3) Live agy-vision check-dump PASSED (UltraNextGen 16:9 scRGB, failed_rules: [])\n";
    }

    CHECK_EQ(gs.validation_error_count(), 0u);
}

// ============================================================================
// Test (h): Ps2VmRuntime PostFx Integration + --postfx CLI + ps2_next_host E2E
// ============================================================================
void test_h_vm_runtime_and_host_cli_postfx() {
    using namespace ps2::host;
    using namespace ps2::gs_vk;

    // 1. CLI --postfx parsing across all documented aliases + invalid rejection
    auto check_cli_preset = [](const char* val, PostFxPreset expected) {
        const char* argv[] = {"ps2_next_host", "--postfx", val};
        HostCliOptions opts{};
        std::string    err;
        CHECK_TRUE(parse_host_cli(3, argv, opts, err));
        CHECK_EQ(opts.postfx_preset, expected);
    };
    check_cli_preset("off",       PostFxPreset::Off);
    check_cli_preset("authentic", PostFxPreset::AuthenticPlus);
    check_cli_preset("dungeon",   PostFxPreset::DungeonAtmospheric);
    check_cli_preset("cinematic", PostFxPreset::OutdoorCinematic);
    check_cli_preset("ultra",     PostFxPreset::UltraNextGen);
    {
        const char* argv_eq[] = {"ps2_next_host", "--postfx=ultra"};
        HostCliOptions opts{};
        std::string    err;
        CHECK_TRUE(parse_host_cli(2, argv_eq, opts, err));
        CHECK_EQ(opts.postfx_preset, PostFxPreset::UltraNextGen);

        const char* argv_bad[] = {"ps2_next_host", "--postfx", "invalid_preset"};
        CHECK_TRUE(!parse_host_cli(3, argv_bad, opts, err));
    }

    // 2. Ps2VmRuntime boots with PostFxConfig, forwards depth via prepare_present_frame_ex, and hot-switches presets
    Ps2VmRuntime vm;
    VmBootConfig bcfg{};
    bcfg.fb_width          = 320u;
    bcfg.fb_height         = 240u;
    bcfg.upscale_factor    = 1.0f;
    bcfg.headless          = true;
    bcfg.enable_vulkan     = true;
    bcfg.enable_validation = true;
    bcfg.enable_audio_sink = false;
    bcfg.postfx            = make_postfx_preset(PostFxPreset::UltraNextGen);
    CHECK_TRUE(vm.init(bcfg));
    CHECK_EQ(vm.postfx_config().preset, PostFxPreset::UltraNextGen);
    CHECK_EQ(vm.frame_graph().postfx_config().preset, PostFxPreset::UltraNextGen);

    vm.set_ui_overlay_callback([](Ps2VmRuntime& r) {
        r.ensure_ui_target_selected();
        GsContextRegs ur{};
        ur.iip             = false;
        ur.zte_enabled     = false;
        ur.clamp_region[2] = 319u << 16u;
        ur.clamp_region[3] = 239u << 16u;
        r.gs_renderer().submit_sprite(
            ur,
            make_vtx(16.0f, 16.0f, 1.0f, pack_rgba(240u, 240u, 240u, 0xFFu)),
            make_vtx(64.0f, 40.0f, 1.0f, pack_rgba(240u, 240u, 240u, 0xFFu)),
            0.0f, 0.0f);
    });

    (void)vm.step_frame(ps2::ee::kVblankPeriodEeCycles / 64u, true);
    CHECK_TRUE(!vm.frame_graph().last_qa_outputs_valid()); // Normal gameplay skips QA storage writes!

    vm.set_postfx_config(make_postfx_preset(PostFxPreset::AuthenticPlus));
    CHECK_EQ(vm.postfx_config().preset, PostFxPreset::AuthenticPlus);
    CHECK_EQ(vm.frame_graph().postfx_config().preset, PostFxPreset::AuthenticPlus);
    (void)vm.step_frame(ps2::ee::kVblankPeriodEeCycles / 64u, true);

    std::vector<uint8_t> vm_sdr;
    CHECK_TRUE(vm.readback_final_sdr_rgba8(vm_sdr));
    CHECK_EQ(vm_sdr.size(), 320u * 240u * 4u);
    // Verify UI overlay pixel at (32, 24) remained crisp white
    const std::size_t ui_px = (24u * 320u + 32u) * 4u;
    CHECK_TRUE(vm_sdr[ui_px + 0u] >= 235u && vm_sdr[ui_px + 1u] >= 235u && vm_sdr[ui_px + 2u] >= 235u);
    CHECK_EQ(vm.gs_renderer().validation_error_count(), 0u);
    vm.shutdown();

    // 3. End-to-end ps2_next_host.exe with --postfx ultra --widescreen 16:9 --hdr scrgb + live agy-vision audit
#ifdef PS2_HOST_EXE
    const std::filesystem::path host_exe(PS2_HOST_EXE);
    if (std::filesystem::exists(host_exe)) {
        TempDirGuard tmp("ps2_phase8b_host_ultra");
        const std::filesystem::path dump_dir = tmp.dir / "host_ultra_scrgb";
        const std::string host_cmd =
            "\"\"" + host_exe.string() + "\" --qa-dump \"" + dump_dir.string() +
            "\" --qa-headless --qa-warmup 2 --qa-frames 2 --qa-audio-ms 300 "
            "--qa-scene phase8b_host_ultra --upscale 2 --widescreen 16:9 --hdr scrgb "
            "--paper-white 200 --peak-nits 1000 --postfx ultra\"";
        CHECK_EQ(std::system(host_cmd.c_str()), 0);
        const std::filesystem::path manifest = dump_dir / "manifest.json";
        CHECK_TRUE(std::filesystem::exists(manifest));

        const std::filesystem::path agy_vision_exe("C:/Users/Jael/.cargo/bin/agy-vision.exe");
        if (std::filesystem::exists(agy_vision_exe)) {
            const std::filesystem::path rep_path = dump_dir / "agy_vision_report.json";
            const std::string av_cmd =
                "\"\"" + agy_vision_exe.string() + "\" check-dump --manifest \"" + manifest.string() +
                "\" --out-dir \"" + dump_dir.string() + "\" > \"" + rep_path.string() + "\"\"";
            const int av_rc = std::system(av_cmd.c_str());
            const std::string rep = read_text_file(rep_path);
            if (av_rc != 0 || rep.find("\"passed\": true") == std::string::npos ||
                rep.find("\"failed_rules\": []") == std::string::npos) {
                std::cerr << "[agy-vision] ps2_next_host --postfx ultra FAILED (rc=" << av_rc << "):\n" << rep << "\n";
            }
            CHECK_EQ(av_rc, 0);
            CHECK_TRUE(rep.find("\"passed\": true") != std::string::npos);
            CHECK_TRUE(rep.find("\"failed_rules\": []") != std::string::npos);
            std::cout << "[INFO] Test (h) ps2_next_host --postfx ultra live agy-vision PASSED\n";
        }
    }
#endif
}

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace

int main() {
#if PS2_HAS_VULKAN_HEADERS
    {
        ps2::gs_vk::VkGsRenderer       gs;
        ps2::gs_vk::VkGsRendererConfig gcfg{};
        gcfg.fb_width          = 640u;
        gcfg.fb_height         = 360u;
        gcfg.upscale_factor    = 1.0f;
        gcfg.headless          = true;
        gcfg.enable_swapchain  = false;
        gcfg.enable_fast_rop   = true;
        gcfg.enable_validation = true;
        CHECK_TRUE(gs.init(gcfg));

        ps2::host::VkFrameGraph       fg;
        ps2::host::VkFrameGraphConfig fg_cfg{};
        fg_cfg.scene_w = 320u;
        fg_cfg.scene_h = 240u;
        CHECK_TRUE(fg.init(gs.vk_device(), gs.vk_physical_device(), gs.vk_queue(),
                           gs.vk_queue_family(), &gs.queue_mutex(), fg_cfg));

        test_a_gtao_crevice_and_multibounce(gs, fg);
        test_b_ssgi_color_bleed_and_denoiser(gs, fg);
        test_c_pcss_penumbra_and_backface_safety(gs, fg);
        test_d_volumetric_fog_extinction_and_hg(gs, fg);
        test_e_bloom_halo_and_karis_firefly(gs, fg);
        test_f_dlaa_rcas_and_zero_tile_seams(gs, fg);
        test_g_auto2d_lazy_qa_vm_runtime_ui_bleed_and_agy_vision(gs, fg);

        CHECK_EQ(gs.validation_error_count(), 0u);
        fg.shutdown();
        gs.shutdown();
    }

    test_h_vm_runtime_and_host_cli_postfx();
#endif

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_nextgen_postfx_tests (all Phase 8B GPU Post-FX & agy-vision tests passed)\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_nextgen_postfx_tests (" << g_failures << " failure(s))\n";
    return 1;
}
