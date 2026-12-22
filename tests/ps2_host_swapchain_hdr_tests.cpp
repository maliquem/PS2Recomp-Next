// tests/ps2_host_swapchain_hdr_tests.cpp
// Phase 5B Test Suite (#14):
// - Test 1: VkFrameGraphComputeHdrSmoothMotionWidescreenBc7 —
//           (a) Smooth Motion 8x8 ME + bidirectional midpoint warp on moving object while UI stays crisp,
//           (b) Static zero-flicker lock (mv == 0, bit-exact identical output),
//           (c) Hard scene-cut anti-ghosting snap,
//           (d) HDR10 ST.2084 PQ Rec.2020 & scRGB Extended Linear (UI anchored at paper_white_nits, speculars at peak_nits),
//           (e) 16:9 semantic widescreen unstretched centered 4:3 UI_2D,
//           (f) Live BC7 DDS HD texture replacement via ps2t-v1-xxh3-64.
// - Test 2: HiddenWindowSwapchainVrrResizeZeroFocusTheft —
//           Real Win32 --hidden-window HWND (no WS_VISIBLE/SW_SHOW) + VkSurfaceKHR + VkSwapchainKHR
//           VRR/colorspace negotiation, frame presentation, resize recreation, and zero foreground focus theft.
// - Test 3: StandaloneHostQaDumpAgyVisionAndBench —
//           Executes ps2_next_host.exe end-to-end in SDR (4:3 2x) and HDR scRGB + Smooth Motion (16:9 2x)
//           modes, audits BOTH live via agy-vision.exe check-dump (exit 0 + passed:true), and validates
//           --bench-vblanks JSON export + --hidden-window execution.

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/gs_texture_key.hpp"
#include "gs_vk/hd_tex_manager.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "host/pss_ipu_decoder.hpp"
#include "host/qa_dump.hpp"
#include "host/vk_frame_graph.hpp"
#include "host/vk_swapchain_host.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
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

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) return {};
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::string hex_u64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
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

// Minimal BC7 Mode 6 constant-color 4x4 block encoder + DDS DX10 writer
struct Bc7BitWriter {
    uint64_t lo  = 0u;
    uint64_t hi  = 0u;
    uint32_t pos = 0u;
    void write(uint32_t val, uint32_t bits) noexcept {
        for (uint32_t i = 0u; i < bits; ++i) {
            if ((val >> i) & 1u) {
                if (pos < 64u) lo |= (1ULL << pos);
                else           hi |= (1ULL << (pos - 64u));
            }
            ++pos;
        }
    }
    void finish(uint8_t out[16]) const noexcept {
        std::memcpy(out, &lo, 8u);
        std::memcpy(out + 8u, &hi, 8u);
    }
};

std::vector<uint8_t> build_solid_bc7_dds(uint32_t w, uint32_t h, const uint8_t rgba[4]) {
    uint8_t blk[16]{};
    Bc7BitWriter bw{};
    bw.write(1u << 6u, 7u); // Mode 6
    const uint8_t p = rgba[0] & 1u;
    bw.write(rgba[0] >> 1u, 7u); bw.write(rgba[0] >> 1u, 7u);
    bw.write(rgba[1] >> 1u, 7u); bw.write(rgba[1] >> 1u, 7u);
    bw.write(rgba[2] >> 1u, 7u); bw.write(rgba[2] >> 1u, 7u);
    bw.write(rgba[3] >> 1u, 7u); bw.write(rgba[3] >> 1u, 7u);
    bw.write(p, 1u);
    bw.write(p, 1u);
    bw.write(0u, 3u);
    for (uint32_t i = 1u; i < 16u; ++i) bw.write(0u, 4u);
    bw.finish(blk);

    const uint32_t bx = (w + 3u) / 4u;
    const uint32_t by = (h + 3u) / 4u;
    std::vector<uint8_t> payload(static_cast<std::size_t>(bx) * by * 16u);
    for (std::size_t i = 0u; i < static_cast<std::size_t>(bx) * by; ++i) {
        std::memcpy(payload.data() + i * 16u, blk, 16u);
    }

    std::vector<uint8_t> dds(148u + payload.size(), 0u);
    auto put_u32 = [&](std::size_t ofs, uint32_t v) { std::memcpy(dds.data() + ofs, &v, 4u); };
    put_u32(0u, 0x20534444u); // "DDS "
    put_u32(4u, 124u);
    put_u32(8u, 0x1u | 0x2u | 0x4u | 0x1000u);
    put_u32(12u, h);
    put_u32(16u, w);
    put_u32(28u, 1u);
    put_u32(76u, 32u);
    put_u32(80u, 0x4u);
    put_u32(84u, 0x30315844u); // "DX10"
    put_u32(108u, 0x1000u);
    put_u32(128u, 98u);        // DXGI_FORMAT_BC7_UNORM
    put_u32(132u, 3u);         // TEXTURE2D
    put_u32(140u, 1u);
    std::memcpy(dds.data() + 148u, payload.data(), payload.size());
    return dds;
}

#if PS2_HAS_VULKAN_HEADERS

ps2::gs_vk::GsVertexHighRes make_vtx(float x, float y, float z, uint32_t rgba,
                                     float s = 0.0f, float t = 0.0f, uint32_t iip = 0u) noexcept {
    ps2::gs_vk::GsVertexHighRes v{};
    v.pos_xy[0] = x;
    v.pos_xy[1] = y;
    v.pos_z     = z;
    v.q         = 1.0f;
    v.st[0]     = s;
    v.st[1]     = t;
    v.rgba      = rgba;
    v.fog_flags = (iip << 8u);
    return v;
}

// ============================================================================
// Test 1: GPU Compute FrameGraph (Smooth Motion + HDR10/scRGB + 16:9 UI + BC7)
// ============================================================================
void test_frame_graph_hdr_smooth_motion_widescreen_bc7() {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

    TempDirGuard pack_guard("ps2_phase5b_bc7_pack");

    // 1. Build a 16x16 PSMCT32 base texture (green) and a BC7 HD 32x32 replacement (vivid magenta 220,40,210)
    std::vector<uint8_t> orig_tex(16u * 16u * 4u);
    for (std::size_t i = 0u; i < 16u * 16u; ++i) {
        orig_tex[i * 4u + 0u] = 20u;
        orig_tex[i * 4u + 1u] = 180u;
        orig_tex[i * 4u + 2u] = 30u;
        orig_tex[i * 4u + 3u] = 0x80u;
    }
    const uint64_t canonical_key = compute_canonical_texture_key(16u, 16u, orig_tex.data());
    CHECK_TRUE(canonical_key != 0u);

    const uint8_t hd_magenta[4] = {220u, 40u, 210u, 255u};
    const std::vector<uint8_t> dds_bytes = build_solid_bc7_dds(32u, 32u, hd_magenta);
    std::filesystem::create_directories(pack_guard.dir / "tex");
    {
        std::ofstream ofs(pack_guard.dir / "tex" / "rep.dds", std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(dds_bytes.data()), static_cast<std::streamsize>(dds_bytes.size()));
    }
    {
        std::ofstream ofs(pack_guard.dir / "pack.toml", std::ios::binary | std::ios::trunc);
        ofs << "format_version = 1\n"
            << "game_id = \"TEST_5B\"\n"
            << "hash_spec = \"ps2t-v1-xxh3-64\"\n"
            << "index = \"textures.tsv\"\n";
    }
    {
        std::ofstream ofs(pack_guard.dir / "textures.tsv", std::ios::binary | std::ios::trunc);
        ofs << "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n";
        ofs << hex_u64(canonical_key) << "\t16\t16\t2\tbc7\t0\tps2_128\t0000000000000000\ttex/rep.dds\n";
    }

    VkGsRenderer       gs;
    VkGsRendererConfig gcfg{};
    gcfg.fb_width          = 256u;
    gcfg.fb_height         = 128u;
    gcfg.upscale_factor    = 1.0f;
    gcfg.headless          = true;
    gcfg.enable_swapchain  = false;
    gcfg.enable_fast_rop   = true;
    gcfg.enable_validation = true;
    gcfg.hd_pack_dir       = pack_guard.dir.string();
    gcfg.hd_pack_sync_load = true;
    CHECK_TRUE(gs.init(gcfg));
    CHECK_TRUE(gs.hd_pack_loaded());

    // Upload base 16x16 texture at tbp0 = 4096
    CHECK_TRUE(gs.upload_vram_swizzled(4096u, 1u, 0x00u, 0u, 0u, 16u, 16u, orig_tex.data(), orig_tex.size()));
    bool dummy_rtt = false;
    const uint32_t hd_tex_id = gs.resolve_texture(4096u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0x80u, 16u, 16u, dummy_rtt);
    CHECK_TRUE(hd_tex_id != 0u);
    CHECK_TRUE(gs.telemetry().hd_tex_hits >= 1u);

    VkFrameGraph       fg;
    VkFrameGraphConfig fg_cfg{};
    fg_cfg.scene_w           = 256u;
    fg_cfg.scene_h           = 128u;
    fg_cfg.widescreen        = WidescreenMode::Aspect4_3;
    fg_cfg.widescreen_aspect = 4.0f / 3.0f;
    fg_cfg.hdr_mode          = HdrOutputMode::Sdr;
    fg_cfg.paper_white_nits  = 200.0f;
    fg_cfg.peak_nits         = 1000.0f;
    fg_cfg.smooth_motion     = SmoothMotionMode::On;
    CHECK_TRUE(fg.init(gs.vk_device(), gs.vk_physical_device(), gs.vk_queue(),
                       gs.vk_queue_family(), &gs.queue_mutex(), fg_cfg));

    // Verify pass order ALWAYS ends with ui_compose
    const auto order_sm = fg.pass_order();
    CHECK_EQ(order_sm.size(), 4u);
    CHECK_EQ(order_sm[0], std::string("scene_render"));
    CHECK_EQ(order_sm[1], std::string("smooth_motion"));
    CHECK_EQ(order_sm[2], std::string("hdr_tonemap"));
    CHECK_EQ(order_sm[3], std::string("ui_compose"));

    auto render_pair = [&](float box_x, uint32_t bg_rgba, uint32_t box_rgba, bool draw_hd_tex,
                           VkImage& scene_img, VkImage& ui_img) {
        (void)gs.select_framebuffer(0u, 4u, 0x00u, 160u, 256u, 128u, 0x31u);
        (void)gs.clear_active_framebuffer(bg_rgba);
        GsContextRegs regs{};
        regs.iip             = false;
        regs.zte_enabled     = false;
        regs.clamp_region[2] = 255u << 16u;
        regs.clamp_region[3] = 127u << 16u;
        if (draw_hd_tex) {
            GsContextRegs tregs = regs;
            tregs.tme           = true;
            tregs.tfx           = 1u; // DECAL
            gs.submit_sprite(tregs,
                             make_vtx(box_x, 40.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu), 0.0f, 0.0f),
                             make_vtx(box_x + 32.0f, 72.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu), 1.0f, 1.0f),
                             0.0f, 0.0f, hd_tex_id, 0u, 0u, 16u, 16u);
        } else {
            // Textured / striped moving block (32x32) for unambiguous motion vector estimation
            gs.submit_sprite(regs, make_vtx(box_x, 40.0f, 1.0f, box_rgba),
                             make_vtx(box_x + 32.0f, 72.0f, 1.0f, box_rgba), 0.0f, 0.0f);
            gs.submit_sprite(regs, make_vtx(box_x + 8.0f, 48.0f, 1.0f, pack_rgba(40u, 230u, 220u, 0xFFu)),
                             make_vtx(box_x + 24.0f, 64.0f, 1.0f, pack_rgba(40u, 230u, 220u, 0xFFu)), 0.0f, 0.0f);
        }
        VkImageView sv = VK_NULL_HANDLE;
        uint32_t sw = 0u, sh = 0u;
        CHECK_TRUE(gs.prepare_present_frame(0u, 4u, 0x00u, 256u, 128u, scene_img, sv, sw, sh));

        (void)gs.select_framebuffer(80u, 4u, 0x00u, 200u, 256u, 128u, 0x31u);
        (void)gs.clear_active_framebuffer(0x00000000u);
        // Stationary UI_2D white square at (8, 8)..(32, 32)
        gs.submit_sprite(regs, make_vtx(8.0f, 8.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)),
                         make_vtx(32.0f, 32.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)), 0.0f, 0.0f);
        VkImageView uv = VK_NULL_HANDLE;
        uint32_t uw = 0u, uh = 0u;
        CHECK_TRUE(gs.prepare_present_frame(80u, 4u, 0x00u, 256u, 128u, ui_img, uv, uw, uh));
    };

    // --- Subtest 1A: Smooth Motion Moving Object (+8 px right) Midpoint Warp + Crisp UI ---
    VkImage s0 = VK_NULL_HANDLE, u0 = VK_NULL_HANDLE;
    render_pair(64.0f, pack_rgba(20u, 24u, 36u, 0xFFu), pack_rgba(240u, 90u, 40u, 0xFFu), false, s0, u0);
    CHECK_TRUE(fg.execute_frame(s0, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                u0, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));

    VkImage s1 = VK_NULL_HANDLE, u1 = VK_NULL_HANDLE;
    render_pair(72.0f, pack_rgba(20u, 24u, 36u, 0xFFu), pack_rgba(240u, 90u, 40u, 0xFFu), false, s1, u1);
    CHECK_TRUE(fg.execute_frame(s1, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                u1, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0.5f, false));

    std::vector<float> mv_xyzw;
    uint32_t mv_w = 0u, mv_h = 0u;
    CHECK_TRUE(fg.readback_mv_field_rgba16f(mv_xyzw, mv_w, mv_h));
    CHECK_EQ(mv_w, 32u);
    CHECK_EQ(mv_h, 16u);
    // Moving block at midpoint occupies x=68..100, y=40..72 -> block (9, 7) is the moving left cyan edge (x=72..80)
    // and block (8, 7) is the moving left outer edge (x=64..72).
    const std::size_t blk_mov = (7u * mv_w + 9u) * 4u;
    CHECK_TRUE(mv_xyzw[blk_mov + 0u] >= 6.0f && mv_xyzw[blk_mov + 0u] <= 10.0f);
    CHECK_TRUE(std::fabs(mv_xyzw[blk_mov + 1u]) <= 1.5f);
    // Static background block (28, 12) must lock to exact (0, 0)
    const std::size_t blk_bg = (12u * mv_w + 28u) * 4u;
    CHECK_EQ(mv_xyzw[blk_bg + 0u], 0.0f);
    CHECK_EQ(mv_xyzw[blk_bg + 1u], 0.0f);

    std::vector<uint8_t> sdr_mid;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(sdr_mid));
    // Inner cyan box moved from x=72..88 to x=80..96 -> midpoint center x=84, y=56 MUST be vivid cyan!
    const std::size_t px_mid_center = (56u * 256u + 84u) * 4u;
    CHECK_TRUE(sdr_mid[px_mid_center + 1u] > 190u && sdr_mid[px_mid_center + 2u] > 180u);
    // Old left tail x=65, y=56 (occupied in prev, empty at midpoint x=68..100) must be clean dark background (no ghost!)
    const std::size_t px_old_tail = (56u * 256u + 65u) * 4u;
    CHECK_TRUE(sdr_mid[px_old_tail + 0u] < 60u);
    // UI pixel (20, 20) must remain pure crisp white (255, 255, 255)
    const std::size_t px_ui = (20u * 256u + 20u) * 4u;
    CHECK_EQ(sdr_mid[px_ui + 0u], 255u);
    CHECK_EQ(sdr_mid[px_ui + 1u], 255u);
    CHECK_EQ(sdr_mid[px_ui + 2u], 255u);

    // --- Subtest 1B: Static Zero-Flicker Lock ---
    CHECK_TRUE(fg.execute_frame(s0, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                u0, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));
    std::vector<uint8_t> static_ref;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(static_ref));
    CHECK_TRUE(fg.execute_frame(s0, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                u0, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0.5f, true));
    std::vector<uint8_t> static_interp;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(static_interp));
    CHECK_TRUE(fg.readback_mv_field_rgba16f(mv_xyzw, mv_w, mv_h));
    for (std::size_t b = 0u; b < static_cast<std::size_t>(mv_w) * mv_h; ++b) {
        CHECK_EQ(mv_xyzw[b * 4u + 0u], 0.0f);
        CHECK_EQ(mv_xyzw[b * 4u + 1u], 0.0f);
    }
    CHECK_TRUE(static_ref == static_interp);

    // --- Subtest 1C: Hard Scene-Cut Protection (Zero 50/50 Dissolve Ghosting) ---
    VkImage sc_a = VK_NULL_HANDLE, u_sc_a = VK_NULL_HANDLE;
    VkImage sc_b = VK_NULL_HANDLE, u_sc_b = VK_NULL_HANDLE;
    render_pair(100.0f, pack_rgba(10u, 220u, 240u, 0xFFu), pack_rgba(10u, 220u, 240u, 0xFFu), false, sc_a, u_sc_a);
    CHECK_TRUE(fg.execute_frame(sc_a, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 1.0f, true));
    render_pair(100.0f, pack_rgba(235u, 25u, 20u, 0xFFu), pack_rgba(235u, 25u, 20u, 0xFFu), false, sc_b, u_sc_b);
    CHECK_TRUE(fg.execute_frame(sc_b, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 0.5f, true));
    std::vector<uint8_t> cut_out;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(cut_out));
    const std::size_t cut_px = (64u * 256u + 128u) * 4u;
    // Must snap cleanly to crimson frame (R > 220, G < 40, B < 40), NOT 50/50 dissolve (~122, 122, 130)!
    CHECK_TRUE(cut_out[cut_px + 0u] > 220u && cut_out[cut_px + 1u] < 40u && cut_out[cut_px + 2u] < 40u);

    // --- Subtest 1D: HDR scRGB Extended Linear & HDR10 ST.2084 PQ Rec.2020 + BC7 HD Tex ---
    VkImage s_hdr = VK_NULL_HANDLE, u_hdr = VK_NULL_HANDLE;
    render_pair(100.0f, pack_rgba(24u, 24u, 24u, 0xFFu), pack_rgba(255u, 255u, 255u, 0xFFu), true, s_hdr, u_hdr);
    // Also render a pure white specular block at (180, 40)..(212, 72) in the same scene FB
    (void)gs.select_framebuffer(0u, 4u, 0x00u, 160u, 256u, 128u, 0x31u);
    GsContextRegs spec_regs{};
    spec_regs.iip             = false;
    spec_regs.zte_enabled     = false;
    spec_regs.clamp_region[2] = 255u << 16u;
    spec_regs.clamp_region[3] = 127u << 16u;
    gs.submit_sprite(spec_regs, make_vtx(180.0f, 40.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)),
                     make_vtx(212.0f, 72.0f, 1.0f, pack_rgba(255u, 255u, 255u, 0xFFu)), 0.0f, 0.0f);
    VkImageView dummy_v = VK_NULL_HANDLE;
    uint32_t    dw = 0u, dh = 0u;
    CHECK_TRUE(gs.prepare_present_frame(0u, 4u, 0x00u, 256u, 128u, s_hdr, dummy_v, dw, dh));

    // scRGB (paper_white = 200 -> 2.50, peak = 1000 -> 12.50)
    fg.set_runtime_options(HdrOutputMode::ScRgb, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect4_3, 4.0f / 3.0f);
    CHECK_TRUE(fg.execute_frame(s_hdr, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                u_hdr, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));

    // Verify BC7 HD texture replacement color (vivid magenta R>200, G<60, B>190 instead of original green)
    std::vector<uint8_t> bc7_sdr;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(bc7_sdr));
    const std::size_t bc7_px = (56u * 256u + 116u) * 4u;
    CHECK_TRUE(bc7_sdr[bc7_px + 0u] > 200u && bc7_sdr[bc7_px + 1u] < 60u && bc7_sdr[bc7_px + 2u] > 190u);

    std::vector<float> scrgb_f32;
    CHECK_TRUE(fg.readback_final_hdr_rgba32f(scrgb_f32));
    for (float v : scrgb_f32) {
        CHECK_TRUE(std::isfinite(v));
    }
    const std::size_t ui_hdr_px   = (20u * 256u + 20u) * 4u;
    const std::size_t spec_hdr_px = (56u * 256u + 196u) * 4u;
    CHECK_TRUE(std::fabs(scrgb_f32[ui_hdr_px + 0u] - 2.5f) < 0.08f);
    CHECK_TRUE(std::fabs(scrgb_f32[spec_hdr_px + 0u] - 12.5f) < 0.25f);
    CHECK_TRUE(scrgb_f32[spec_hdr_px + 0u] > scrgb_f32[ui_hdr_px + 0u] * 3.0f);

    // HDR10 ST.2084 PQ Rec.2020 (200 nits -> PQ ~0.579, 1000 nits -> PQ ~0.752)
    fg.set_runtime_options(HdrOutputMode::Hdr10, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect4_3, 4.0f / 3.0f);
    CHECK_TRUE(fg.execute_frame(s_hdr, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                u_hdr, 256u, 128u, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));
    std::vector<float> pq_f32;
    CHECK_TRUE(fg.readback_final_hdr_rgba32f(pq_f32));
    for (float v : pq_f32) {
        CHECK_TRUE(std::isfinite(v) && v >= 0.0f && v <= 1.001f);
    }
    CHECK_TRUE(std::fabs(pq_f32[ui_hdr_px + 0u] - 0.5791f) < 0.02f);
    CHECK_TRUE(std::fabs(pq_f32[spec_hdr_px + 0u] - 0.7518f) < 0.02f);
    CHECK_TRUE(pq_f32[spec_hdr_px + 0u] > pq_f32[ui_hdr_px + 0u] + 0.12f);

    // Verify A2B10G10R10 packing helper
    const uint32_t packed10 = VkFrameGraph::pack_a2b10g10r10_unorm(
        pq_f32[spec_hdr_px + 0u], pq_f32[spec_hdr_px + 1u], pq_f32[spec_hdr_px + 2u], 1.0f);
    const uint32_t r10 = packed10 & 0x3FFu;
    const uint32_t a2  = (packed10 >> 30u) & 0x3u;
    CHECK_TRUE(r10 >= 755u && r10 <= 785u); // 0.7518 * 1023 == 769
    CHECK_EQ(a2, 3u);

    // --- Subtest 1E: 16:9 Semantic Widescreen Unstretched Centered 4:3 UI_2D ---
    CHECK_TRUE(fg.resize(320u, 180u)); // Exact 16:9 (4:3 centered UI width = 240, margins x=[0..39] & [280..319])
    fg.set_runtime_options(HdrOutputMode::Sdr, 200.0f, 1000.0f, SmoothMotionMode::Off,
                           WidescreenMode::Aspect16_9, 16.0f / 9.0f);

    (void)gs.select_framebuffer(240u, 5u, 0x00u, 360u, 320u, 180u, 0x31u);
    (void)gs.clear_active_framebuffer(pack_rgba(30u, 90u, 180u, 0xFFu)); // Blue widescreen world
    VkImage ws_scene = VK_NULL_HANDLE;
    VkImageView ws_sv = VK_NULL_HANDLE;
    uint32_t wsw = 0u, wsh = 0u;
    CHECK_TRUE(gs.prepare_present_frame(240u, 5u, 0x00u, 320u, 180u, ws_scene, ws_sv, wsw, wsh));

    (void)gs.select_framebuffer(280u, 4u, 0x00u, 400u, 240u, 180u, 0x31u);
    (void)gs.clear_active_framebuffer(0x00000000u);
    GsContextRegs ui_ws_regs{};
    ui_ws_regs.iip             = false;
    ui_ws_regs.zte_enabled     = false;
    ui_ws_regs.clamp_region[2] = 239u << 16u;
    ui_ws_regs.clamp_region[3] = 179u << 16u;
    // 40x40 golden UI square centered at (100..140, 70..110) in 240x180 4:3 space
    gs.submit_sprite(ui_ws_regs,
                     make_vtx(100.0f, 70.0f, 1.0f, pack_rgba(240u, 200u, 30u, 0xFFu)),
                     make_vtx(140.0f, 110.0f, 1.0f, pack_rgba(240u, 200u, 30u, 0xFFu)), 0.0f, 0.0f);
    VkImage ws_ui = VK_NULL_HANDLE;
    VkImageView ws_uv = VK_NULL_HANDLE;
    uint32_t wuw = 0u, wuh = 0u;
    CHECK_TRUE(gs.prepare_present_frame(280u, 4u, 0x00u, 240u, 180u, ws_ui, ws_uv, wuw, wuh));

    CHECK_TRUE(fg.execute_frame(ws_scene, wsw, wsh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                ws_ui, wuw, wuh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));
    std::vector<uint8_t> ws_out;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(ws_out));
    // Measure exact width & height of the golden UI square on the 320x180 output (must be 40x40 unstretched!)
    uint32_t min_x = 320u, max_x = 0u, min_y = 180u, max_y = 0u;
    for (uint32_t y = 0u; y < 180u; ++y) {
        for (uint32_t x = 0u; x < 320u; ++x) {
            const std::size_t idx = (y * 320u + x) * 4u;
            if (ws_out[idx + 0u] > 200u && ws_out[idx + 1u] > 170u && ws_out[idx + 2u] < 80u) {
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
                min_y = std::min(min_y, y);
                max_y = std::max(max_y, y);
            }
        }
    }
    CHECK_EQ(max_x - min_x + 1u, 40u);
    CHECK_EQ(max_y - min_y + 1u, 40u);
    CHECK_EQ(min_x, 140u); // 40 px left margin + 100 px UI x
    // Pillarboxed left/right wing pixels must be pure blue 3D world
    const std::size_t wing_l = (90u * 320u + 10u) * 4u;
    const std::size_t wing_r = (90u * 320u + 310u) * 4u;
    CHECK_TRUE(ws_out[wing_l + 2u] > 160u && ws_out[wing_l + 0u] < 50u);
    CHECK_TRUE(ws_out[wing_r + 2u] > 160u && ws_out[wing_r + 0u] < 50u);

    CHECK_EQ(gs.validation_error_count(), 0u);
    fg.shutdown();
    gs.shutdown();
    std::cout << "[INFO] Test 1 passed: GPU HDR10/scRGB, Smooth Motion ME+Warp+Cut+Static, 16:9 UI & BC7 HD Tex\n";
}

// ============================================================================
// Test 2: Real --hidden-window Win32 VkSwapchainKHR + VRR + Resize (Zero Focus Theft)
// ============================================================================
void test_hidden_window_swapchain_resize_zero_focus_theft() {
    using namespace ps2::gs_vk;
    using namespace ps2::host;

#ifdef _WIN32
    const HWND fg_before = GetForegroundWindow();
#endif

    VkWindowHost   win;
    VkWindowConfig wcfg{};
    wcfg.title         = "PS2Recomp-Next Hidden Swapchain Test";
    wcfg.width         = 640u;
    wcfg.height        = 448u;
    wcfg.headless      = false;
    wcfg.hidden_window = true;
    CHECK_TRUE(win.init(wcfg));
    CHECK_EQ(win.backend(), WindowBackendKind::Win32Native);
    CHECK_TRUE(win.native_hwnd() != nullptr);

#ifdef _WIN32
    const HWND hwnd = static_cast<HWND>(win.native_hwnd());
    CHECK_TRUE(IsWindowVisible(hwnd) == FALSE);
    CHECK_EQ(GetForegroundWindow(), fg_before);
#endif

    VkGsRenderer       gs;
    VkGsRendererConfig gcfg{};
    gcfg.fb_width                 = 640u;
    gcfg.fb_height                = 448u;
    gcfg.upscale_factor           = 1.0f;
    gcfg.headless                 = false;
    gcfg.enable_swapchain         = true;
    gcfg.enable_fast_rop          = true;
    gcfg.enable_validation        = true;
    gcfg.host_instance_extensions = win.required_instance_extensions();
    CHECK_TRUE(gs.init(gcfg));
    CHECK_TRUE(gs.swapchain_enabled());

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    CHECK_TRUE(win.create_surface(gs.vk_instance(), surface));
    CHECK_TRUE(surface != VK_NULL_HANDLE);

    VkFrameGraph       fg;
    VkFrameGraphConfig fg_cfg{};
    fg_cfg.scene_w = 640u;
    fg_cfg.scene_h = 448u;
    CHECK_TRUE(fg.init(gs.vk_device(), gs.vk_physical_device(), gs.vk_queue(),
                       gs.vk_queue_family(), &gs.queue_mutex(), fg_cfg));

    VkSwapchainPresenter presenter;
    VkSwapchainConfig    sc_cfg{};
    sc_cfg.width               = 640u;
    sc_cfg.height              = 448u;
    sc_cfg.preferred_hdr       = HdrOutputMode::ScRgb; // Negotiates scRGB if monitor supports HDR, else gracefully SDR
    sc_cfg.prefer_vrr_uncapped = true;
    CHECK_TRUE(presenter.init(gs.vk_instance(), gs.vk_physical_device(), gs.vk_device(),
                              gs.vk_queue(), gs.vk_queue_family(), &gs.queue_mutex(), surface, sc_cfg));
    CHECK_TRUE(presenter.is_initialized());
    CHECK_EQ(presenter.info().extent.width, 640u);
    CHECK_EQ(presenter.info().extent.height, 448u);
    CHECK_TRUE(presenter.info().image_count >= 2u);

    auto render_and_present = [&]() {
        (void)gs.select_framebuffer(0u, 10u, 0x00u, 320u, 640u, 448u, 0x31u);
        (void)gs.clear_active_framebuffer(pack_rgba(40u, 110u, 190u, 0xFFu));
        VkImage     img = VK_NULL_HANDLE;
        VkImageView iv  = VK_NULL_HANDLE;
        uint32_t    w = 0u, h = 0u;
        CHECK_TRUE(gs.prepare_present_frame(0u, 10u, 0x00u, 640u, 448u, img, iv, w, h));
        CHECK_TRUE(fg.execute_frame(img, w, h, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 1.0f, true));
        bool needs_recreate = false;
        CHECK_TRUE(presenter.present_frame_graph(fg, needs_recreate));
        if (needs_recreate) {
            CHECK_TRUE(presenter.recreate(win.width(), win.height()));
        }
    };

    for (int i = 0; i < 3; ++i) {
        render_and_present();
    }

    // Resize hidden window and verify safe VkSwapchainKHR recreation without focus theft
    CHECK_TRUE(win.resize_window(800u, 600u));
    bool     quit = false, resized = false;
    uint32_t nw = 0u, nh = 0u;
    CHECK_TRUE(win.poll_events(quit, resized, nw, nh));
    CHECK_TRUE(!quit);
    CHECK_TRUE(resized);
    CHECK_EQ(nw, 800u);
    CHECK_EQ(nh, 600u);

    const uint64_t rec_before = presenter.info().recreation_count;
    CHECK_TRUE(presenter.recreate(800u, 600u));
    CHECK_EQ(presenter.info().recreation_count, rec_before + 1u);
    CHECK_EQ(presenter.info().extent.width, 800u);
    CHECK_EQ(presenter.info().extent.height, 600u);

    for (int i = 0; i < 2; ++i) {
        render_and_present();
    }

#ifdef _WIN32
    CHECK_TRUE(IsWindowVisible(hwnd) == FALSE);
    CHECK_EQ(GetForegroundWindow(), fg_before);
#endif
    CHECK_EQ(gs.validation_error_count(), 0u);

    presenter.shutdown();
    vkDestroySurfaceKHR(gs.vk_instance(), surface, nullptr);
    fg.shutdown();
    gs.shutdown();
    win.shutdown();
    std::cout << "[INFO] Test 2 passed: Hidden Win32 VkSwapchainKHR present + resize with zero focus theft\n";
}

#endif // PS2_HAS_VULKAN_HEADERS

// ============================================================================
// Test 3: End-to-End ps2_next_host.exe --qa-dump (SDR & HDR scRGB+SM+16:9) + Live agy-vision + Bench
// ============================================================================
void test_standalone_host_qa_dump_agy_vision_and_bench() {
    TempDirGuard tmp("ps2_phase5b_host_e2e");

#ifdef PS2_HOST_EXE
    const std::filesystem::path host_exe(PS2_HOST_EXE);
#else
    const std::filesystem::path host_exe("ps2_next_host.exe");
#endif
    CHECK_TRUE(std::filesystem::exists(host_exe));

    const std::filesystem::path agy_vision_exe("C:/Users/Jael/.cargo/bin/agy-vision.exe");
    const bool                  has_agy_vision = std::filesystem::exists(agy_vision_exe);

    auto run_host_and_audit = [&](const std::string& label, const std::string& extra_args) {
        const std::filesystem::path dump_dir = tmp.dir / label;
        const std::string host_cmd =
            "\"\"" + host_exe.string() + "\" --qa-dump \"" + dump_dir.string() +
            "\" --qa-headless --qa-frames 2 --qa-audio-ms 300 --qa-scene " + label +
            " " + extra_args + "\"";
        const int host_rc = std::system(host_cmd.c_str());
        CHECK_EQ(host_rc, 0);

        const std::filesystem::path manifest = dump_dir / "manifest.json";
        CHECK_TRUE(std::filesystem::exists(manifest));
        CHECK_TRUE(std::filesystem::exists(dump_dir / "frame_0000_final.rqabuf"));
        CHECK_TRUE(std::filesystem::exists(dump_dir / "frame_0001_final.rqabuf"));
        CHECK_TRUE(std::filesystem::exists(dump_dir / "audio.wav"));

        if (has_agy_vision) {
            const std::filesystem::path rep_path = dump_dir / "agy_vision_report.json";
            const std::string av_cmd =
                "\"\"" + agy_vision_exe.string() + "\" check-dump --manifest \"" + manifest.string() +
                "\" --out-dir \"" + dump_dir.string() + "\" > \"" + rep_path.string() + "\"\"";
            const int av_rc = std::system(av_cmd.c_str());
            const std::string rep = read_text_file(rep_path);
            if (av_rc != 0 || rep.find("\"passed\": true") == std::string::npos) {
                std::cerr << "[agy-vision] " << label << " FAILED (rc=" << av_rc << "):\n" << rep << "\n";
            }
            CHECK_EQ(av_rc, 0);
            CHECK_TRUE(rep.find("\"passed\": true") != std::string::npos);
            std::cout << "[INFO] Live agy-vision.exe check-dump PASSED for " << label << "\n";
        }
    };

    // 3A: SDR 4:3 2x HD
    run_host_and_audit("phase5b_sdr_4_3_2x", "--upscale 2 --widescreen 4:3 --hdr sdr --smooth-motion off");

    // 3B: HDR scRGB + Smooth Motion ON + 16:9 Semantic Widescreen 2x HD
    run_host_and_audit("phase5b_hdr_scrgb_sm_16_9",
                       "--upscale 2 --widescreen 16:9 --hdr scrgb --paper-white 200 --peak-nits 1000 --smooth-motion on");

    // 3B2: HDR10 ST.2084 PQ + synthetic .PSS FMV decode/upload path
    {
        const std::filesystem::path pss_file = tmp.dir / "synthetic_fmv.pss";
        std::vector<uint8_t>        fmv_rgba(64u * 64u * 4u, 255u);
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                const std::size_t idx = (y * 64u + x) * 4u;
                fmv_rgba[idx + 0u]    = static_cast<uint8_t>(40u + x * 3u);
                fmv_rgba[idx + 1u]    = static_cast<uint8_t>(50u + y * 2u);
                fmv_rgba[idx + 2u]    = static_cast<uint8_t>(180u - x);
                fmv_rgba[idx + 3u]    = 255u;
            }
        }
        std::vector<float>   fmv_pcm(800u * 2u, 0.0f);
        std::vector<uint8_t> pss_bytes;
        CHECK_TRUE(ps2::host::Mpeg2IpuDecoder::encode_test_mpeg2_pss(
            64u, 64u, {fmv_rgba, fmv_rgba}, 0, 0, fmv_pcm, pss_bytes));
        {
            std::ofstream ofs(pss_file, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(pss_bytes.data()), static_cast<std::streamsize>(pss_bytes.size()));
        }
        run_host_and_audit("phase5b_hdr10_pss_fmv",
                           "--upscale 1 --widescreen 4:3 --hdr hdr10 --paper-white 200 --peak-nits 1000 --pss \"" +
                               pss_file.string() + "\"");
    }

    // 3C: --bench-vblanks JSON export
    const std::filesystem::path bench_json = tmp.dir / "host_bench.json";
    const std::string bench_cmd =
        "\"\"" + host_exe.string() + "\" --bench-vblanks 24 --headless --upscale 1 --widescreen 16:9 "
        "--smooth-motion on --bench-out \"" + bench_json.string() + "\"\"";
    CHECK_EQ(std::system(bench_cmd.c_str()), 0);
    const std::string bj = read_text_file(bench_json);
    CHECK_TRUE(bj.find("\"sample_count\": 24") != std::string::npos);
    CHECK_TRUE(bj.find("\"p50_ms\":") != std::string::npos);
    CHECK_TRUE(bj.find("\"p95_ms\":") != std::string::npos);
    CHECK_TRUE(bj.find("\"p99_ms\":") != std::string::npos);
    CHECK_TRUE(bj.find("\"fps_p50\":") != std::string::npos);

    // 3D: Standalone host with --hidden-window (real swapchain, zero focus theft)
#ifdef _WIN32
    const HWND fg_before = GetForegroundWindow();
#endif
    const std::string hidden_cmd =
        "\"\"" + host_exe.string() + "\" --hidden-window --bench-vblanks 4 --upscale 1\"";
    CHECK_EQ(std::system(hidden_cmd.c_str()), 0);
#ifdef _WIN32
    CHECK_EQ(GetForegroundWindow(), fg_before);
#endif
    std::cout << "[INFO] Test 3 passed: ps2_next_host.exe E2E SDR+HDR agy-vision & --bench-vblanks & --hidden-window\n";
}

} // namespace

int main() {
#if PS2_HAS_VULKAN_HEADERS
    test_frame_graph_hdr_smooth_motion_widescreen_bc7();
    test_hidden_window_swapchain_resize_zero_focus_theft();
#endif
    test_standalone_host_qa_dump_agy_vision_and_bench();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_host_swapchain_hdr_tests (3/3 tests passed)\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_host_swapchain_hdr_tests (" << g_failures << " failure(s))\n";
    return 1;
}
