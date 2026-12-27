// tests/ps2_port_sdk_tests.cpp
// Phase 6 Test Suite (#15): Universal ps2_port_sdk
// - Test 1: HookRegistryAndGuestPtrFastMemArena
// - Test 2: PcInputKitRebindingCameraAndPadManSynthesis
// - Test 3: PromptIconsAndCursorKitAtlasesAndHysteresis
// - Test 4: L10nOverlayKitJsonlAndVwfHdLayout
// - Test 5: NativeMenuKit6TabMouseIniAndLiveHostSync (compile-time <= 80 lines plugin showcase)
// - Test 6: HeadlessVkGsRendererAndFrameGraphUi2dShowcase

#include "ee/ee_context.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "host/postfx_profile.hpp"
#include "host/qa_dump.hpp"
#include "host/vk_frame_graph.hpp"
#include "iop_hle/mc_pad_hle.hpp"
#include "sdk/ps2_port_sdk.hpp"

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
#include <string>
#include <thread>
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

struct GuestTestStruct {
    uint32_t hp;
    float    yaw;
    uint16_t flags;
    uint16_t pad;
};
static_assert(std::is_trivially_copyable_v<GuestTestStruct>);

int g_orig_calls     = 0;
int g_unhooked_calls = 0;

void guest_fn_target(ps2::ee::EEContext& ctx, void*) {
    ++g_orig_calls;
    const uint32_t a0 = ps2::sdk::MipsAbi::arg_u32(ctx, 0u);
    const int32_t  a1 = ps2::sdk::MipsAbi::arg_s32(ctx, 1u);
    const float    f0 = ps2::sdk::MipsAbi::arg_f32(ctx, 0u);
    ps2::sdk::MipsAbi::set_ret_s32(ctx, static_cast<int32_t>(a0) + a1);
    ps2::sdk::MipsAbi::set_ret_f32(ctx, f0 * 2.0f);
}

void guest_fn_unhooked(ps2::ee::EEContext& ctx, void*) {
    ++g_unhooked_calls;
    ps2::sdk::MipsAbi::set_ret_u32(ctx, 0xCAFEBABEu);
}

// ============================================================================
// Test 1: HookRegistry + GuestPtr<T> / GuestSpan<T> + MipsAbi + FastMemArena
// ============================================================================
void test_hook_registry_and_guest_ptr_fastmem() {
    using namespace ps2::sdk;

    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());

    ps2::ee::EEContext ctx{};
    ctx.init(arena.rdram_ptr(), ps2::ee::kFastMemRdramBytes);
    ctx.bind_fastmem(arena.base());

    // GuestPtr<T> across hardware mirrors (0x00100000, 0x20100000, 0x80100000)
    GuestPtr<GuestTestStruct> p_kuseg(0x00100000u);
    GuestPtr<GuestTestStruct> p_uncached(0x20100000u);
    GuestPtr<GuestTestStruct> p_kseg0(0x80100000u);
    CHECK_TRUE(static_cast<bool>(p_kuseg));
    CHECK_TRUE(!static_cast<bool>(GuestPtr<uint32_t>{}));

    p_kuseg.write(ctx, GuestTestStruct{250u, 1.25f, 0x1234u, 0u});
    const GuestTestStruct r1 = p_uncached.read(arena.base());
    const GuestTestStruct r2 = p_kseg0.read(ctx);
    CHECK_EQ(r1.hp, 250u);
    CHECK_EQ(r2.flags, 0x1234u);
    CHECK_TRUE(std::fabs(r2.yaw - 1.25f) < 1e-5f);
    CHECK_TRUE(p_kuseg.host_ptr(arena.base()) != nullptr);

    // GuestSpan<T> & array indexing via at()
    GuestPtr<uint32_t> arr_ptr(0x00101000u);
    for (int i = 0; i < 4; ++i) {
        arr_ptr.at(i).write(arena.base(), static_cast<uint32_t>(100 + i * 10));
    }
    GuestSpan<uint32_t> span(arr_ptr, 4u);
    auto resolved = span.resolve(arena.base());
    CHECK_EQ(resolved.size(), 4u);
    CHECK_EQ(resolved[2], 120u);

    // Guest C-string helpers
    const std::size_t written = write_guest_cstring(arena.base(), 0x00102000u, "Busin0_SaveSlot", 32u);
    CHECK_EQ(written, 15u);
    CHECK_EQ(read_guest_cstring(arena.base(), 0x20102000u), std::string("Busin0_SaveSlot"));

    // FlatFnTable + HookRegistry
    ps2::ee::FlatFnTable table;
    constexpr uint32_t kTargetPc   = 0x00200400u;
    constexpr uint32_t kUnhookedPc = 0x00200800u;
    table.register_fn(kTargetPc, &guest_fn_target);
    table.register_fn(kUnhookedPc, &guest_fn_unhooked);

    HookRegistry hooks(table, arena.base());
    CHECK_TRUE(hooks.is_attached());
    // Unhooked PC keeps direct raw pointer with zero hook overhead
    CHECK_TRUE(table.lookup(kUnhookedPc) == &guest_fn_unhooked);

    int pre_count  = 0;
    int post_count = 0;
    bool skip_orig = false;
    uint32_t tag_inside_orig = 0u;

    const HookId h_tag = hooks.add_draw_tag_scope(kTargetPc, "hud_ui_scope", ps2::gif::RecompDrawTag::UI_2D);
    const HookId h_pre = hooks.add_pre_hook(kTargetPc, "pre_check", [&](uint32_t, ps2::ee::EEContext& c, void*) {
        ++pre_count;
        tag_inside_orig = c.current_recomp_draw_tag;
        return skip_orig ? PreHookAction::SkipOriginal : PreHookAction::Continue;
    });
    const HookId h_post = hooks.add_post_hook(kTargetPc, "post_check", [&](uint32_t, ps2::ee::EEContext& c, void*) {
        ++post_count;
        CHECK_EQ(c.current_recomp_draw_tag, static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D));
    });

    CHECK_EQ(hooks.find_by_name("hud_ui_scope"), h_tag);
    CHECK_EQ(hooks.active_hook_count(), 3u);

    g_orig_calls = 0;
    ctx.current_recomp_draw_tag = static_cast<uint32_t>(ps2::gif::RecompDrawTag::World_3D_Widescreen);
    MipsAbi::set_arg_u32(ctx, 0u, 30u);
    MipsAbi::set_arg_s32(ctx, 1u, -12);
    MipsAbi::set_arg_f32(ctx, 0u, 3.5f);
    ctx.set_gpr_u32(29u, 0x01FFF000u);
    ctx.set_gpr_u32(31u, 0x00200100u);
    CHECK_EQ(MipsAbi::sp(ctx), 0x01FFF000u);
    CHECK_EQ(MipsAbi::ra(ctx), 0x00200100u);

    table.dispatch(kTargetPc, ctx);
    CHECK_EQ(g_orig_calls, 1);
    CHECK_EQ(pre_count, 1);
    CHECK_EQ(post_count, 1);
    CHECK_EQ(MipsAbi::ret_s32(ctx), 18);
    CHECK_TRUE(std::fabs(MipsAbi::ret_f32(ctx) - 7.0f) < 1e-5f);
    // Scoped draw tag restored after call
    CHECK_EQ(ctx.current_recomp_draw_tag, static_cast<uint32_t>(ps2::gif::RecompDrawTag::World_3D_Widescreen));
    CHECK_EQ(hooks.hit_count(h_pre), 1u);
    CHECK_EQ(hooks.hit_count(h_tag), 1u);

    // PreHookAction::SkipOriginal skips original while post hook & draw tag scope still balance!
    skip_orig = true;
    MipsAbi::set_ret_s32(ctx, 777);
    table.dispatch(kTargetPc, ctx);
    CHECK_EQ(g_orig_calls, 1);
    CHECK_EQ(pre_count, 2);
    CHECK_EQ(post_count, 2);
    CHECK_EQ(MipsAbi::ret_s32(ctx), 777);
    CHECK_EQ(ctx.current_recomp_draw_tag, static_cast<uint32_t>(ps2::gif::RecompDrawTag::World_3D_Widescreen));
    (void)tag_inside_orig;

    // Disable pre hook + install replace hook
    CHECK_TRUE(hooks.set_enabled(h_pre, false));
    const HookId h_rep = hooks.add_replace_hook(kTargetPc, "rep_fn", [](uint32_t, ps2::ee::EEContext& c, void*) {
        MipsAbi::set_ret_u32(c, 0x1337u);
    });
    table.dispatch(kTargetPc, ctx);
    CHECK_EQ(MipsAbi::ret_u32(ctx), 0x1337u);
    CHECK_EQ(hooks.hit_count(h_rep), 1u);

    // Reversible memory patches
    arena.write<uint32_t>(0x00103000u, 0x11223344u);
    const PatchId pid_u32 = hooks.patch_u32(0x00103000u, 0xDEADBEEFu);
    const PatchId pid_nop = hooks.patch_mips_nop(0x00103004u);
    CHECK_EQ(arena.read<uint32_t>(0x00103000u), 0xDEADBEEFu);
    CHECK_EQ(arena.read<uint32_t>(0x00103004u), 0x00000000u);
    CHECK_EQ(hooks.active_patch_count(), 2u);
    CHECK_TRUE(hooks.revert_patch(pid_u32));
    CHECK_EQ(arena.read<uint32_t>(0x00103000u), 0x11223344u);
    (void)pid_nop;
    hooks.revert_all_patches();
    CHECK_EQ(hooks.active_patch_count(), 0u);

    // Remove all hooks & verify direct pointer restoration
    CHECK_TRUE(hooks.remove(h_post));
    hooks.remove_all_at(kTargetPc);
    CHECK_EQ(hooks.active_hook_count(), 0u);
    CHECK_TRUE(table.lookup(kTargetPc) == &guest_fn_target);

    table.dispatch(kUnhookedPc, ctx);
    CHECK_EQ(g_unhooked_calls, 1);
    CHECK_EQ(MipsAbi::ret_u32(ctx), 0xCAFEBABEu);

    arena.shutdown();
    std::cout << "[INFO] Test 1 passed: HookRegistry + GuestPtr<T> + MipsAbi + FastMemArena\n";
}

// ============================================================================
// Test 2: PcInputKit Rebinding, Alt+Enter Guard, Camera Rig & PadManHle
// ============================================================================
void test_pc_input_kit_camera_and_padman() {
    using namespace ps2::sdk;

    PcInputKit kit;
    // Binding serialization round-trip
    InputBinding parsed{};
    CHECK_TRUE(PcInputKit::parse_binding("Key:F5", parsed));
    CHECK_EQ(PcInputKit::serialize_binding(parsed), std::string("Key:F5"));
    CHECK_TRUE(PcInputKit::parse_binding("Mouse:RMB", parsed));
    CHECK_EQ(PcInputKit::serialize_binding(parsed), std::string("Mouse:RMB"));
    CHECK_TRUE(PcInputKit::parse_binding("Pad:South", parsed));
    CHECK_EQ(PcInputKit::serialize_binding(parsed), std::string("Pad:South"));

    // Conflict resolution: bind Action1 primary to Key:E (currently Confirm's Alt)
    const std::size_t cleared = kit.set_binding(
        static_cast<ActionId>(StdAction::Action1), BindingSlot::Primary, InputBinding::key(KeyCode::E));
    CHECK_EQ(cleared, 1u);
    CHECK_TRUE(!kit.get_binding(static_cast<ActionId>(StdAction::Confirm), BindingSlot::Alt).is_bound());

    // Alt+Enter guard: LAlt + Return must NOT fire Confirm
    HostInputFrame f{};
    f.set_key(KeyCode::LAlt, true);
    f.set_key(KeyCode::Return, true);
    kit.begin_frame(f);
    CHECK_TRUE(!kit.is_action_down(StdAction::Confirm));

    // Plain Return fires Confirm
    f.set_key(KeyCode::LAlt, false);
    kit.begin_frame(f);
    CHECK_TRUE(kit.is_action_down(StdAction::Confirm));
    CHECK_TRUE(kit.was_action_pressed(StdAction::Confirm));

    // Radial deadzone
    float dx = 1.0f, dy = 1.0f;
    PcInputKit::apply_radial_deadzone(0.08f, 0.08f, 0.15f, 1.5f, dx, dy);
    CHECK_EQ(dx, 0.0f);
    CHECK_EQ(dy, 0.0f);
    PcInputKit::apply_radial_deadzone(1.0f, 0.0f, 0.15f, 1.5f, dx, dy);
    CHECK_TRUE(dx > 0.99f && std::fabs(dy) < 1e-5f);

    // CameraRigState: HoldRmbLook vs FirstPersonHybrid 45-deg auto-turn
    CameraRigConfig cam_cfg{};
    cam_cfg.mode = CameraMode::HoldRmbLook;
    CameraRigState cam_st{};
    HostInputFrame cam_f{};
    cam_f.mouse_dx = 100.0f;
    PcInputKit::step_camera_rig(cam_f, 1.0f / 60.0f, cam_cfg, cam_st);
    CHECK_EQ(cam_st.yaw_rad, 0.0f); // Ignored without RMB
    cam_f.mouse_buttons = static_cast<uint8_t>(MouseButton::Rmb);
    PcInputKit::step_camera_rig(cam_f, 1.0f / 60.0f, cam_cfg, cam_st);
    CHECK_TRUE(cam_st.yaw_rad > 0.25f);

    cam_cfg.mode = CameraMode::FirstPersonHybrid;
    cam_cfg.auto_turn_deg = 45.0f;
    cam_st = CameraRigState{};
    cam_f.mouse_buttons = 0u;
    cam_f.mouse_dx = 260.0f; // 260 * 0.0032 = 0.832 rad > 0.7854 rad (45 deg)
    PcInputKit::step_camera_rig(cam_f, 1.0f / 60.0f, cam_cfg, cam_st);
    CHECK_EQ(cam_st.auto_turn_dir, 1);
    CHECK_TRUE(cam_st.yaw_4096 > 0);

    // 4:3 pillarbox UI unprojection on 16:9 (1920x1080 -> active 4:3 is x=[240..1680])
    float vx = 0.0f, vy = 0.0f;
    CHECK_TRUE(!PcInputKit::window_to_virtual_ui(120.0f, 540.0f, 1920.0f, 1080.0f, 640.0f, 448.0f, true, vx, vy));
    CHECK_TRUE(PcInputKit::window_to_virtual_ui(960.0f, 540.0f, 1920.0f, 1080.0f, 640.0f, 448.0f, true, vx, vy));
    CHECK_TRUE(std::fabs(vx - 320.0f) < 0.05f && std::fabs(vy - 224.0f) < 0.05f);

    // PadManHle synthesis + 12-button pressure ramp
    ps2::iop::PadManHle padman;
    std::vector<uint8_t> rdram(128u * 1024u, 0u);
    CHECK_TRUE(padman.open_port(0u, 0u, 0x00010000u));

    kit.reset_default_actions();
    kit.set_pressure_ramp_ms(60.0f);
    HostInputFrame pad_f{};
    pad_f.set_key(KeyCode::Return, true); // Confirm -> DS2 Cross (bit 14, pressure[6])
    pad_f.set_key(KeyCode::W, true);      // LeftYNeg
    kit.push_to_padman(padman, 0u, 0u, 0.030f, pad_f);
    padman.vblank_dma_sync(rdram.data(), rdram.size());

    const uint8_t* pkt = rdram.data() + 0x00010000u;
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffStatus], 0x00u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffModeId], 0x79u);
    const uint16_t btns = static_cast<uint16_t>(static_cast<uint16_t>(pkt[3]) | (static_cast<uint16_t>(pkt[4]) << 8u));
    CHECK_TRUE((btns & (1u << 14u)) == 0u); // Cross active-low
    CHECK_TRUE(pkt[ps2::iop::PadManHle::kOffLy] < 10u); // Stick pushed up
    const uint8_t mid_pressure = pkt[ps2::iop::PadManHle::kOffPressure + 6u];
    CHECK_TRUE(mid_pressure >= 120u && mid_pressure <= 135u);

    kit.push_to_padman(padman, 0u, 0u, 0.040f, pad_f);
    padman.vblank_dma_sync(rdram.data(), rdram.size());
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffPressure + 6u], 255u);

    std::cout << "[INFO] Test 2 passed: PcInputKit Rebinding + Alt+Enter + CameraRig + PadManHle\n";
}

// ============================================================================
// Test 3: PromptIconsKit & CursorKit Atlases + Hysteresis + Auto-Hide
// ============================================================================
void test_prompt_icons_and_cursor_kit() {
    using namespace ps2::sdk;

    PromptIconsKit icons;
    CHECK_EQ(icons.atlas_rgba8().size(), PromptIconsKit::kAtlasWidth * PromptIconsKit::kAtlasHeight * 4u);

    // Check that all 4 device rows contain rendered opaque pixels
    for (PromptDevice dev : {PromptDevice::KeyboardMouse, PromptDevice::DualSense, PromptDevice::DualShock2, PromptDevice::Xbox}) {
        const PromptGlyphUv uv = icons.glyph_uv(dev, PromptGlyph::South);
        uint32_t opaque = 0u;
        for (uint32_t y = uv.py; y < uv.py + uv.ph; ++y) {
            for (uint32_t x = uv.px; x < uv.px + uv.pw; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * PromptIconsKit::kAtlasWidth + x) * 4u;
                if (icons.atlas_rgba8()[idx + 3u] > 200u) ++opaque;
            }
        }
        CHECK_TRUE(opaque > 100u);
    }

    // Hysteresis device switching
    icons.set_hysteresis_frames(4u);
    icons.reset_active_device(PromptDevice::KeyboardMouse);
    HostInputFrame prev{};
    HostInputFrame pad_active{};
    pad_active.gamepad.connected     = true;
    pad_active.gamepad.hardware_kind = PromptDevice::DualSense;
    pad_active.gamepad.buttons_mask  = static_cast<uint32_t>(GamepadButton::South);
    CHECK_EQ(icons.update_active_device(prev, pad_active), PromptDevice::DualSense);

    // Immediate KBM movement within 4-frame cooldown is suppressed
    HostInputFrame kbm_active{};
    kbm_active.mouse_dx = 15.0f;
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ(icons.update_active_device(pad_active, kbm_active), PromptDevice::DualSense);
    }
    // After cooldown expires, switches back to KBM
    CHECK_EQ(icons.update_active_device(pad_active, kbm_active), PromptDevice::KeyboardMouse);

    // Inline [BTN:*] token parsing
    const auto toks = PromptIconsKit::parse_inline_tokens("Press [BTN:Confirm] or [BTN:Cancel] [unclosed");
    CHECK_EQ(toks.size(), 5u);
    CHECK_EQ(toks[0].kind, InlinePromptToken::Kind::Text);
    CHECK_EQ(toks[1].kind, InlinePromptToken::Kind::ActionBadge);
    CHECK_EQ(toks[1].text, std::string("Confirm"));
    CHECK_EQ(toks[3].text, std::string("Cancel"));
    CHECK_EQ(toks[4].kind, InlinePromptToken::Kind::Text);

    // CursorKit strip, custom RGBA8, auto-hide & delta wake
    CursorKit cursor;
    CHECK_EQ(cursor.atlas_rgba8().size(), CursorKit::kAtlasWidth * CursorKit::kAtlasHeight * 4u);
    std::vector<uint8_t> custom_px(32u * 32u * 4u, 0xFFu);
    cursor.set_custom_rgba8(custom_px.data(), 8.0f, 8.0f);
    CHECK_EQ(cursor.atlas_revision(), 2u);
    cursor.set_shape(CursorShape::Custom);
    cursor.set_auto_hide_sec(2.0f);
    cursor.set_wake_delta_px(3.0f);

    cursor.update(0.016f, 300.0f, 200.0f, 5.0f, 0.0f, 0u, false);
    CHECK_TRUE(cursor.is_visible());
    const CursorQuad cq = cursor.build_quad(1.0f);
    CHECK_TRUE(cq.visible);
    CHECK_TRUE(std::fabs(cq.x0 - 292.0f) < 1e-4f);
    CHECK_TRUE(std::fabs(cq.u0 - 0.75f) < 1e-4f);

    // Idle hides cursor
    cursor.update(2.5f, 300.0f, 200.0f, 0.0f, 0.0f, 0u, false);
    CHECK_TRUE(!cursor.is_visible());
    // Sub-threshold jitter keeps it hidden
    cursor.update(0.016f, 301.0f, 200.0f, 1.0f, 0.0f, 0u, false);
    CHECK_TRUE(!cursor.is_visible());
    // Delta wake brings it back
    cursor.update(0.016f, 305.0f, 200.0f, 4.0f, 0.0f, 0u, false);
    CHECK_TRUE(cursor.is_visible());
    // Gamepad hides instantly
    cursor.update(0.016f, 305.0f, 200.0f, 0.0f, 0.0f, 0u, true);
    CHECK_TRUE(!cursor.is_visible());

    std::cout << "[INFO] Test 3 passed: PromptIconsKit & CursorKit Atlases + Hysteresis\n";
}

// ============================================================================
// Test 4: L10nOverlayKit .jsonl Loader (Surrogates, XXH3, Reload) & 4x VWF
// ============================================================================
void test_l10n_overlay_jsonl_and_vwf() {
    using namespace ps2::sdk;

    TempDirGuard tmp("ps2_port_sdk_l10n");
    const std::filesystem::path jsonl_path = tmp.dir / "strings_ptbr.jsonl";
    {
        std::ofstream ofs(jsonl_path, std::ios::binary | std::ios::trunc);
        ofs << "# GameTranslation PT-BR test pack\n"
            << "{\"id\":\"UI_OK\",\"source\":\"Confirm\\nAction\",\"translation\":\"Confirmar\\nA\\u00e7\\u00e3o \\uD83D\\uDE00\"}\n"
            << "{\"id\":\"UI_OPTS\",\"source\":\"Options\",\"translation\":\"Op\\u00e7\\u00f5es\"}\n";
    }

    L10nOverlayKit l10n;
    std::string err;
    CHECK_TRUE(l10n.load_jsonl_file(jsonl_path.string(), &err));
    CHECK_EQ(l10n.entry_count(), 2u);
    CHECK_EQ(l10n.translate("Options"), std::string_view("Op\xC3\xA7\xC3\xB5" "es"));
    const std::string_view tr_ok = l10n.translate_by_id("UI_OK");
    CHECK_TRUE(tr_ok.find("Confirmar\nA\xC3\xA7\xC3\xA3o") != std::string_view::npos);
    // 4-byte UTF-8 U+1F600 (F0 9F 98 80) from surrogate pair \uD83D\uDE00
    CHECK_TRUE(tr_ok.find("\xF0\x9F\x98\x80") != std::string_view::npos);

    // Override & guest cstring lookup
    std::vector<uint8_t> dummy_mem(4096u, 0u);
    std::memcpy(dummy_mem.data() + 128u, "Options", 8u);
    CHECK_EQ(l10n.translate_guest_cstring(dummy_mem.data(), 128u), std::string("Op\xC3\xA7\xC3\xB5" "es"));
    l10n.set_override("Options", "Configura\xC3\xA7\xC3\xB5" "es");
    CHECK_EQ(l10n.translate("Options"), std::string_view("Configura\xC3\xA7\xC3\xB5" "es"));
    l10n.clear_overrides();

    // Hot-reload on file update
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    {
        std::ofstream ofs(jsonl_path, std::ios::binary | std::ios::app);
        ofs << "{\"id\":\"UI_NEW\",\"source\":\"Save\",\"translation\":\"Salvar\"}\n";
    }
    CHECK_TRUE(l10n.reload_if_modified());
    CHECK_EQ(l10n.entry_count(), 3u);
    CHECK_EQ(l10n.translate("Save"), std::string_view("Salvar"));

    // 4x HD VWF Atlas & PT-BR diacritics + proportional advance + kerning + word-wrap + [BTN:*]
    CHECK_EQ(l10n.font_atlas_rgba8().size(),
             L10nOverlayKit::kFontAtlasWidth * L10nOverlayKit::kFontAtlasHeight * 4u);
    const auto* gi = l10n.find_glyph('i');
    const auto* gW = l10n.find_glyph('W');
    const auto* gCced = l10n.find_glyph(0xE7u); // ç
    const auto* gAtilde = l10n.find_glyph(0xC3u); // Ã
    CHECK_TRUE(gi != nullptr && gW != nullptr && gCced != nullptr && gAtilde != nullptr);
    CHECK_TRUE(gi->advance_px < gW->advance_px);
    CHECK_TRUE(l10n.measure_kerning('A', 'V') < 0.0f);

    PromptIconsKit icons;
    PcInputKit     input;
    VwfLayoutStyle st{};
    st.x            = 20.0f;
    st.y            = 40.0f;
    st.max_width_px = 180.0f;
    st.scale        = 0.8f;
    const VwfLayoutResult res = l10n.layout_text(
        "Op\xC3\xA7\xC3\xB5" "es r\xC3\xA1pidas: pressione [BTN:Confirm] para confirmar a a\xC3\xA7\xC3\xA3o.",
        st, &icons, &input);
    CHECK_TRUE(res.line_count >= 2u);
    CHECK_TRUE(res.total_width_px <= 185.0f);
    bool has_badge_quad = false;
    bool has_font_quad  = false;
    for (const VwfQuad& q : res.quads) {
        if (q.atlas == VwfQuad::Atlas::PromptIcons) has_badge_quad = true;
        if (q.atlas == VwfQuad::Atlas::Font)        has_font_quad  = true;
    }
    CHECK_TRUE(has_badge_quad && has_font_quad);

    std::cout << "[INFO] Test 4 passed: L10nOverlayKit .jsonl + 4x HD VWF PT-BR Word-Wrap\n";
}

// ============================================================================
// Test 5: NativeMenuKit 6-Tab Showcase (<= 80 lines plugin contract)
// ============================================================================
constexpr int kMenuPluginStartLine = __LINE__;
struct GameMenuPluginShowcase {
    ps2::sdk::PortSdkSuite sdk{};
    uint32_t                rects_drawn  = 0u;
    uint32_t                texts_drawn  = 0u;
    uint32_t                quads_drawn  = 0u;
    uint32_t                sfx_played   = 0u;
    uint32_t                changed_hits = 0u;
    bool                    quit_fired   = false;

    ps2::sdk::NativeOptionsBackend backend() noexcept {
        ps2::sdk::NativeOptionsBackend b{};
        b.user_data = this;
        b.draw_rect = [](void* u, float, float, float, float, uint32_t, ps2::sdk::NativeUiLayer) {
            ++static_cast<GameMenuPluginShowcase*>(u)->rects_drawn;
        };
        b.draw_text = [](void* u, float, float, std::string_view, float, uint32_t, ps2::sdk::NativeUiLayer) {
            ++static_cast<GameMenuPluginShowcase*>(u)->texts_drawn;
        };
        b.draw_uv_quad = [](void* u, ps2::sdk::AtlasKind, float, float, float, float,
                            float, float, float, float, uint32_t, ps2::sdk::NativeUiLayer) {
            ++static_cast<GameMenuPluginShowcase*>(u)->quads_drawn;
        };
        b.play_sfx = [](void* u, ps2::sdk::MenuSfx) {
            ++static_cast<GameMenuPluginShowcase*>(u)->sfx_played;
        };
        b.on_settings_changed = [](void* u, const ps2::sdk::PortSettings&) {
            ++static_cast<GameMenuPluginShowcase*>(u)->changed_hits;
        };
        b.on_quit_confirmed = [](void* u) {
            static_cast<GameMenuPluginShowcase*>(u)->quit_fired = true;
        };
        return b;
    }

    void tick(float dt, const ps2::sdk::HostInputFrame& frame, float win_w, float win_h) {
        auto b = backend();
        sdk.menu.update(dt, frame, win_w, win_h, sdk.input, sdk.prompt_icons, sdk.cursor, b);
        sdk.menu.render(b, &sdk.input, &sdk.prompt_icons, &sdk.cursor);
    }
};
constexpr int kMenuPluginEndLine = __LINE__;
static_assert((kMenuPluginEndLine - kMenuPluginStartLine) <= 80,
              "Game menu plugin showcase must remain <= 80 lines!");

void test_native_menu_kit_6tab_mouse_ini_and_sync() {
    using namespace ps2::sdk;

    GameMenuPluginShowcase game{};
    HostInputFrame f{};

    // Open menu via StdAction::Menu (Tab)
    f.set_key(KeyCode::Tab, true);
    game.tick(1.0f / 60.0f, f, 1280.0f, 720.0f);
    CHECK_TRUE(game.sdk.menu.is_open());
    CHECK_TRUE(game.rects_drawn > 0u && game.texts_drawn > 0u);

    f.set_key(KeyCode::Tab, false);
    game.tick(1.0f / 60.0f, f, 1280.0f, 720.0f);

    // Click GRAPHICS tab via mouse in 1280x720 (4:3 active is x=[160..1120], scale=1.5x)
    // Tab 1 center in virtual 640x448: x = 40 + 560/6 * 1.5 = 180, y = 47
    auto to_win_x = [](float vx) { return 160.0f + (vx / 640.0f) * 960.0f; };
    auto to_win_y = [](float vy) { return (vy / 448.0f) * 720.0f; };

    HostInputFrame click_gfx{};
    click_gfx.mouse_x       = to_win_x(180.0f);
    click_gfx.mouse_y       = to_win_y(47.0f);
    click_gfx.mouse_dx      = 10.0f;
    click_gfx.mouse_buttons = static_cast<uint8_t>(MouseButton::Lmb);
    game.tick(1.0f / 60.0f, click_gfx, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.active_tab(), MenuTab::Graphics);
    CHECK_TRUE(game.quads_drawn > 0u); // Visible cursor quad drawn!

    // Release mouse, then click AUDIO tab (Tab 2 center vx ~ 273) and drag Master Volume slider to 50%
    HostInputFrame rel{};
    rel.mouse_x = click_gfx.mouse_x;
    rel.mouse_y = click_gfx.mouse_y;
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);

    HostInputFrame click_audio{};
    click_audio.mouse_x       = to_win_x(273.0f);
    click_audio.mouse_y       = to_win_y(47.0f);
    click_audio.mouse_buttons = static_cast<uint8_t>(MouseButton::Lmb);
    game.tick(1.0f / 60.0f, click_audio, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.active_tab(), MenuTab::Audio);
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);

    // Master Volume is row 0 (y=74..106), slider bar x=[320..520] -> 50% is vx=420, vy=90
    HostInputFrame drag_vol{};
    drag_vol.mouse_x       = to_win_x(420.0f);
    drag_vol.mouse_y       = to_win_y(90.0f);
    drag_vol.mouse_buttons = static_cast<uint8_t>(MouseButton::Lmb);
    game.tick(1.0f / 60.0f, drag_vol, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.settings().master_vol, 50);
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);

    // Navigate to BINDS tab via PageNext twice (Audio -> Controls -> Binds), capture F6 on MoveForward
    for (int i = 0; i < 2; ++i) {
        HostInputFrame pn{};
        pn.set_key(KeyCode::Num2, true);
        game.tick(1.0f / 60.0f, pn, 1280.0f, 720.0f);
        game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);
    }
    CHECK_EQ(game.sdk.menu.active_tab(), MenuTab::Binds);

    HostInputFrame enter_cap{};
    enter_cap.set_key(KeyCode::Return, true);
    game.tick(1.0f / 60.0f, enter_cap, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.active_modal(), NativeMenuKit::ModalKind::CaptureBind);
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);

    HostInputFrame press_f6{};
    press_f6.set_key(KeyCode::F6, true);
    game.tick(1.0f / 60.0f, press_f6, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.active_modal(), NativeMenuKit::ModalKind::None);
    CHECK_TRUE(game.sdk.input.get_binding(static_cast<ActionId>(StdAction::MoveForward), BindingSlot::Primary) ==
               InputBinding::key(KeyCode::F6));
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);

    // Navigate to SYSTEM tab and confirm Quit modal
    HostInputFrame to_sys{};
    to_sys.set_key(KeyCode::Num2, true);
    game.tick(1.0f / 60.0f, to_sys, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.active_tab(), MenuTab::System);
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);

    // Click row 4 ("Quit to Desktop", y = 74 + 4*32 + 12 = 214)
    HostInputFrame click_quit_row{};
    click_quit_row.mouse_x       = to_win_x(200.0f);
    click_quit_row.mouse_y       = to_win_y(214.0f);
    click_quit_row.mouse_buttons = static_cast<uint8_t>(MouseButton::Lmb);
    game.tick(1.0f / 60.0f, click_quit_row, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.active_modal(), NativeMenuKit::ModalKind::ConfirmQuit);
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);

    HostInputFrame click_confirm{};
    click_confirm.mouse_x       = to_win_x(240.0f);
    click_confirm.mouse_y       = to_win_y(255.0f);
    click_confirm.mouse_buttons = static_cast<uint8_t>(MouseButton::Lmb);
    game.tick(1.0f / 60.0f, click_confirm, 1280.0f, 720.0f);
    CHECK_TRUE(game.quit_fired);

    // .ini save / load round-trip + HostCliOptions sync
    TempDirGuard ini_tmp("ps2_port_sdk_ini");
    const std::filesystem::path ini_file = ini_tmp.dir / "port_settings.ini";
    game.sdk.menu.settings().upscale_factor = 4.0f;
    game.sdk.menu.settings().hdr_mode       = ps2::host::HdrOutputMode::Hdr10;
    game.sdk.menu.settings().smooth_motion  = ps2::host::SmoothMotionMode::On;
    CHECK_TRUE(NativeMenuKit::save_ini(ini_file.string(), game.sdk.menu.settings(), game.sdk.input));

    PortSettings loaded_s{};
    PcInputKit   loaded_i{};
    CHECK_TRUE(NativeMenuKit::load_ini(ini_file.string(), loaded_s, loaded_i));
    CHECK_EQ(loaded_s.master_vol, 50);
    CHECK_EQ(loaded_s.upscale_factor, 4.0f);
    CHECK_EQ(loaded_s.hdr_mode, ps2::host::HdrOutputMode::Hdr10);
    CHECK_TRUE(loaded_i.get_binding(static_cast<ActionId>(StdAction::MoveForward), BindingSlot::Primary) ==
               InputBinding::key(KeyCode::F6));

    ps2::host::HostCliOptions cli{};
    NativeMenuKit::sync_to_host_cli(loaded_s, cli);
    CHECK_EQ(cli.upscale, 4.0f);
    CHECK_EQ(cli.hdr, ps2::host::HdrOutputMode::Hdr10);
    CHECK_EQ(cli.smooth_motion, ps2::host::SmoothMotionMode::On);

    // Verify PS2 GS canonical RGBA8 byte order (R=bits 0..7, G=8..15, B=16..23, A=24..31)
    {
        struct CapturedRect {
            float         x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
            uint32_t      rgba8 = 0u;
            NativeUiLayer layer = NativeUiLayer::Backdrop;
        };
        std::vector<CapturedRect> rects;
        NativeOptionsBackend cap{};
        cap.user_data = &rects;
        cap.draw_rect = [](void* u, float x, float y, float w, float h, uint32_t rgba8, NativeUiLayer layer) {
            static_cast<std::vector<CapturedRect>*>(u)->push_back({x, y, w, h, rgba8, layer});
        };

        auto ch_r = [](uint32_t c) noexcept -> uint8_t { return static_cast<uint8_t>(c & 0xFFu); };
        auto ch_g = [](uint32_t c) noexcept -> uint8_t { return static_cast<uint8_t>((c >> 8u) & 0xFFu); };
        auto ch_b = [](uint32_t c) noexcept -> uint8_t { return static_cast<uint8_t>((c >> 16u) & 0xFFu); };
        auto ch_a = [](uint32_t c) noexcept -> uint8_t { return static_cast<uint8_t>((c >> 24u) & 0xFFu); };

        PortSdkSuite color_sdk{};
        color_sdk.menu.open(false);
        color_sdk.menu.set_active_tab(MenuTab::Audio);
        color_sdk.menu.settings().master_vol = 80;
        color_sdk.menu.render(cap, &color_sdk.input, &color_sdk.prompt_icons, &color_sdk.cursor);

        bool saw_backdrop    = false;
        bool saw_panel       = false;
        bool saw_active_tab  = false;
        bool saw_slider_fill = false;
        for (const CapturedRect& rc : rects) {
            if (rc.layer == NativeUiLayer::Backdrop) {
                saw_backdrop = true;
                CHECK_EQ(ch_r(rc.rgba8), 0x0Au);
                CHECK_EQ(ch_g(rc.rgba8), 0x0Eu);
                CHECK_EQ(ch_b(rc.rgba8), 0x16u);
                CHECK_EQ(ch_a(rc.rgba8), 0xB8u);
                CHECK_TRUE(ch_b(rc.rgba8) > ch_r(rc.rgba8));
            } else if (rc.layer == NativeUiLayer::Panel) {
                saw_panel = true;
                CHECK_EQ(ch_r(rc.rgba8), 0x14u);
                CHECK_EQ(ch_g(rc.rgba8), 0x1Bu);
                CHECK_EQ(ch_b(rc.rgba8), 0x29u);
                CHECK_EQ(ch_a(rc.rgba8), 0xE6u);
                CHECK_TRUE(ch_b(rc.rgba8) > ch_r(rc.rgba8));
            } else if (rc.layer == NativeUiLayer::Widget && std::fabs(rc.y - 32.0f) < 0.5f && ch_b(rc.rgba8) == 0xE6u) {
                saw_active_tab = true;
                CHECK_EQ(ch_r(rc.rgba8), 0x2Du);
                CHECK_EQ(ch_g(rc.rgba8), 0x6Cu);
                CHECK_EQ(ch_b(rc.rgba8), 0xE6u);
                CHECK_EQ(ch_a(rc.rgba8), 0xFFu);
                CHECK_TRUE(ch_b(rc.rgba8) > ch_r(rc.rgba8));
            } else if (rc.layer == NativeUiLayer::Widget && std::fabs(rc.h - 10.0f) < 0.5f && ch_b(rc.rgba8) == 0xFFu) {
                saw_slider_fill = true;
                CHECK_EQ(ch_r(rc.rgba8), 0x47u);
                CHECK_EQ(ch_g(rc.rgba8), 0xA0u);
                CHECK_EQ(ch_b(rc.rgba8), 0xFFu);
                CHECK_EQ(ch_a(rc.rgba8), 0xFFu);
                CHECK_TRUE(ch_b(rc.rgba8) > ch_r(rc.rgba8));
            }
        }
        CHECK_TRUE(saw_backdrop);
        CHECK_TRUE(saw_panel);
        CHECK_TRUE(saw_active_tab);
        CHECK_TRUE(saw_slider_fill);

        // Verify scrollbar thumb (Graphics tab > 9 rows) also uses cobalt/sky blue (B > R)
        rects.clear();
        color_sdk.menu.set_active_tab(MenuTab::Graphics);
        color_sdk.menu.render(cap, &color_sdk.input, &color_sdk.prompt_icons, &color_sdk.cursor);
        bool saw_scroll_thumb = false;
        for (const CapturedRect& rc : rects) {
            if (rc.layer == NativeUiLayer::Widget && std::fabs(rc.w - 4.0f) < 0.5f && ch_b(rc.rgba8) == 0xFFu) {
                saw_scroll_thumb = true;
                CHECK_EQ(ch_r(rc.rgba8), 0x47u);
                CHECK_EQ(ch_g(rc.rgba8), 0xA0u);
                CHECK_EQ(ch_b(rc.rgba8), 0xFFu);
                CHECK_TRUE(ch_b(rc.rgba8) > ch_r(rc.rgba8));
            }
        }
        CHECK_TRUE(saw_scroll_thumb);

        // Verify ConfirmQuit selected Confirm button uses crimson red (R > B)
        color_sdk.menu.set_active_tab(MenuTab::System);
        HostInputFrame click_quit{};
        click_quit.mouse_x       = to_win_x(200.0f);
        click_quit.mouse_y       = to_win_y(214.0f);
        click_quit.mouse_buttons = static_cast<uint8_t>(MouseButton::Lmb);
        color_sdk.menu.update(1.0f / 60.0f, click_quit, 1280.0f, 720.0f,
                              color_sdk.input, color_sdk.prompt_icons, color_sdk.cursor, cap);
        color_sdk.menu.update(1.0f / 60.0f, rel, 1280.0f, 720.0f,
                              color_sdk.input, color_sdk.prompt_icons, color_sdk.cursor, cap);
        HostInputFrame move_left{};
        move_left.set_key(KeyCode::A, true);
        color_sdk.menu.update(1.0f / 60.0f, move_left, 1280.0f, 720.0f,
                              color_sdk.input, color_sdk.prompt_icons, color_sdk.cursor, cap);
        rects.clear();
        color_sdk.menu.render(cap, &color_sdk.input, &color_sdk.prompt_icons, &color_sdk.cursor);
        bool saw_confirm_red = false;
        for (const CapturedRect& rc : rects) {
            if (rc.layer == NativeUiLayer::Modal && std::fabs(rc.x - 185.0f) < 0.5f && std::fabs(rc.y - 240.0f) < 0.5f) {
                saw_confirm_red = true;
                CHECK_EQ(ch_r(rc.rgba8), 0xB8u);
                CHECK_EQ(ch_g(rc.rgba8), 0x32u);
                CHECK_EQ(ch_b(rc.rgba8), 0x32u);
                CHECK_EQ(ch_a(rc.rgba8), 0xFFu);
                CHECK_TRUE(ch_r(rc.rgba8) > ch_b(rc.rgba8));
            }
        }
        CHECK_TRUE(saw_confirm_red);
    }

    std::cout << "[INFO] Test 5 passed: NativeMenuKit 6-Tab Mouse/Keyboard + RGBA8 Byte Order + INI + Live Sync\n";
}

// ============================================================================
// Test 5B: Phase 8A PostFxProfile Presets, Graphics Tab Scroll, Custom-Switch & INI Roundtrip
// ============================================================================
void test_postfx_profile_menu_scroll_and_ini_roundtrip() {
    using namespace ps2::host;
    using namespace ps2::sdk;

    // 1. Preset definitions, any_active(), needs_depth_passes(), name/parse roundtrips
    const PostFxConfig p_off = make_postfx_preset(PostFxPreset::Off);
    CHECK_TRUE(!p_off.any_active());
    CHECK_TRUE(!p_off.needs_depth_passes());

    const PostFxConfig p_auth = make_postfx_preset(PostFxPreset::AuthenticPlus);
    CHECK_TRUE(p_auth.any_active());
    CHECK_TRUE(p_auth.needs_depth_passes()); // GTAO enabled
    CHECK_TRUE(p_auth.gtao_enabled && p_auth.bloom_enabled && p_auth.dlaa_enabled);
    CHECK_TRUE(!p_auth.ssgi_enabled && !p_auth.pcss_enabled && !p_auth.volumetric_fog_enabled);

    const PostFxConfig p_dung = make_postfx_preset(PostFxPreset::DungeonAtmospheric);
    CHECK_TRUE(p_dung.gtao_enabled && p_dung.ssgi_enabled && p_dung.pcss_enabled &&
               p_dung.volumetric_fog_enabled && p_dung.bloom_enabled && p_dung.dlaa_enabled);

    const PostFxConfig p_out = make_postfx_preset(PostFxPreset::OutdoorCinematic);
    CHECK_TRUE(p_out.any_active() && p_out.needs_depth_passes());

    const PostFxConfig p_ultra = make_postfx_preset(PostFxPreset::UltraNextGen);
    CHECK_TRUE(p_ultra.gtao_intensity > p_auth.gtao_intensity);
    CHECK_TRUE(p_ultra.ssgi_enabled && p_ultra.pcss_enabled && p_ultra.volumetric_fog_enabled);

    for (uint8_t i = 0u; i < kPostFxPresetCount; ++i) {
        const auto preset = static_cast<PostFxPreset>(i);
        PostFxPreset parsed = PostFxPreset::Off;
        CHECK_TRUE(parse_postfx_preset(postfx_preset_name(preset), parsed));
        CHECK_EQ(parsed, preset);
    }
    PostFxPreset alias_p = PostFxPreset::Off;
    CHECK_TRUE(parse_postfx_preset("authentic+", alias_p));
    CHECK_EQ(alias_p, PostFxPreset::AuthenticPlus);
    CHECK_TRUE(parse_postfx_preset("DUNGEON", alias_p));
    CHECK_EQ(alias_p, PostFxPreset::DungeonAtmospheric);
    CHECK_TRUE(!parse_postfx_preset("invalid_preset_xyz", alias_p));

    // 2. Sanitizer guards NaN/Inf, out-of-range floats, degenerate light_dir, and near/far ordering
    PostFxConfig dirty{};
    dirty.preset               = static_cast<PostFxPreset>(99u);
    dirty.gtao_intensity       = std::numeric_limits<float>::quiet_NaN();
    dirty.gtao_radius          = -5.0f;
    dirty.ssgi_intensity       = std::numeric_limits<float>::infinity();
    dirty.pcss_light_size      = 0.0f;
    dirty.light_dir[0]         = 0.0f;
    dirty.light_dir[1]         = 0.0f;
    dirty.light_dir[2]         = 0.0f;
    dirty.fog_anisotropy_g     = 2.0f;
    dirty.dlaa_temporal_weight = 1.5f;
    dirty.depth_near           = 8.0f;
    dirty.depth_far            = 5.0f;
    const PostFxConfig clean = sanitize_postfx_config(dirty);
    CHECK_EQ(clean.preset, PostFxPreset::Off);
    CHECK_TRUE(std::isfinite(clean.gtao_intensity) && clean.gtao_intensity >= 0.0f);
    CHECK_TRUE(clean.gtao_radius >= 0.10f);
    CHECK_TRUE(std::isfinite(clean.ssgi_intensity) && clean.ssgi_intensity <= 2.0f);
    CHECK_TRUE(clean.pcss_light_size >= 0.01f);
    const float lnorm = std::sqrt(clean.light_dir[0] * clean.light_dir[0] +
                                  clean.light_dir[1] * clean.light_dir[1] +
                                  clean.light_dir[2] * clean.light_dir[2]);
    CHECK_TRUE(std::fabs(lnorm - 1.0f) < 1e-4f);
    CHECK_TRUE(clean.fog_anisotropy_g <= 0.92f);
    CHECK_TRUE(clean.dlaa_temporal_weight <= 0.96f);
    CHECK_TRUE(clean.depth_far >= clean.depth_near + 1.0f);

    // 3. NativeMenuKit Graphics tab scroll + Preset selection + Custom auto-switch
    GameMenuPluginShowcase game{};
    HostInputFrame rel{};
    game.sdk.menu.open(false);
    game.sdk.menu.set_active_tab(MenuTab::Graphics);
    CHECK_EQ(game.sdk.menu.scroll_offset(), 0u);

    // Navigate down 9 rows to Row 9 ("Post-FX Preset"), triggering scrolling past 9 visible rows
    for (int step = 0; step < 9; ++step) {
        HostInputFrame dn{};
        dn.set_key(KeyCode::S, true);
        game.tick(1.0f / 60.0f, dn, 1280.0f, 720.0f);
        game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);
    }
    CHECK_EQ(game.sdk.menu.selected_row(), 9u);
    CHECK_TRUE(game.sdk.menu.scroll_offset() >= 1u);

    // Step right twice: Off -> AuthenticPlus -> DungeonAtmospheric
    for (int step = 0; step < 2; ++step) {
        HostInputFrame rt{};
        rt.set_key(KeyCode::D, true);
        game.tick(1.0f / 60.0f, rt, 1280.0f, 720.0f);
        game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);
    }
    CHECK_EQ(game.sdk.menu.settings().postfx_preset, PostFxPreset::DungeonAtmospheric);
    CHECK_TRUE(game.sdk.menu.settings().gtao_enabled);
    CHECK_TRUE(game.sdk.menu.settings().volumetric_fog_enabled);

    // Navigate down 2 rows to Row 11 ("GTAO Intensity") and bump it -> auto-switches to Custom
    for (int step = 0; step < 2; ++step) {
        HostInputFrame dn{};
        dn.set_key(KeyCode::S, true);
        game.tick(1.0f / 60.0f, dn, 1280.0f, 720.0f);
        game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);
    }
    CHECK_EQ(game.sdk.menu.selected_row(), 11u);
    CHECK_TRUE(game.sdk.menu.scroll_offset() >= 3u);
    const float prev_gtao = game.sdk.menu.settings().gtao_intensity;
    HostInputFrame bump{};
    bump.set_key(KeyCode::D, true);
    game.tick(1.0f / 60.0f, bump, 1280.0f, 720.0f);
    game.tick(1.0f / 60.0f, rel, 1280.0f, 720.0f);
    CHECK_EQ(game.sdk.menu.settings().postfx_preset, PostFxPreset::Custom);
    CHECK_TRUE(game.sdk.menu.settings().gtao_intensity > prev_gtao + 0.01f);

    // Mouse wheel scroll down on Graphics tab advances scroll_offset further
    const std::size_t scroll_before_wheel = game.sdk.menu.scroll_offset();
    HostInputFrame wheel{};
    wheel.mouse_x       = 640.0f;
    wheel.mouse_y       = 360.0f;
    wheel.mouse_wheel_y = -1.0f;
    game.tick(1.0f / 60.0f, wheel, 1280.0f, 720.0f);
    CHECK_TRUE(game.sdk.menu.scroll_offset() > scroll_before_wheel);

    // 4. Full INI roundtrip of all Post-FX fields + to_postfx_config()
    game.sdk.menu.settings().ssgi_bounce_saturation = 1.45f;
    game.sdk.menu.settings().fog_anisotropy_g       = 0.77f;
    game.sdk.menu.settings().bloom_threshold        = 1.10f;
    game.sdk.menu.settings().dlaa_rcas_sharpness    = 0.60f;
    game.sdk.menu.settings().auto_2d_depth_bypass   = false;

    const std::string ini_text = NativeMenuKit::serialize_ini(game.sdk.menu.settings(), game.sdk.input);
    CHECK_TRUE(ini_text.find("[PostFX]") != std::string::npos);

    PortSettings rt_settings{};
    PcInputKit   rt_input{};
    CHECK_TRUE(NativeMenuKit::deserialize_ini(ini_text, rt_settings, rt_input));
    CHECK_EQ(rt_settings.postfx_preset, PostFxPreset::Custom);
    CHECK_TRUE(rt_settings.gtao_enabled && rt_settings.ssgi_enabled && rt_settings.pcss_enabled &&
               rt_settings.volumetric_fog_enabled && rt_settings.bloom_enabled && rt_settings.dlaa_enabled);
    CHECK_TRUE(std::fabs(rt_settings.gtao_intensity - game.sdk.menu.settings().gtao_intensity) < 1e-3f);
    CHECK_TRUE(std::fabs(rt_settings.ssgi_bounce_saturation - 1.45f) < 1e-3f);
    CHECK_TRUE(std::fabs(rt_settings.fog_anisotropy_g - 0.77f) < 1e-3f);
    CHECK_TRUE(std::fabs(rt_settings.bloom_threshold - 1.10f) < 1e-3f);
    CHECK_TRUE(std::fabs(rt_settings.dlaa_rcas_sharpness - 0.60f) < 1e-3f);
    CHECK_TRUE(!rt_settings.auto_2d_depth_bypass);

    const PostFxConfig rt_cfg = rt_settings.to_postfx_config();
    CHECK_EQ(rt_cfg.preset, PostFxPreset::Custom);
    CHECK_TRUE(rt_cfg.any_active() && rt_cfg.needs_depth_passes());
    CHECK_TRUE(!rt_cfg.auto_2d_depth_bypass);

    // 4B. Verify NativeMenuKit::sync_to_host_cli forwards postfx_preset
    ps2::host::HostCliOptions synced_cli{};
    NativeMenuKit::sync_to_host_cli(rt_settings, synced_cli);
    CHECK_EQ(synced_cli.postfx_preset, PostFxPreset::Custom);
    PortSettings ultra_s{};
    ultra_s.apply_postfx_preset(PostFxPreset::UltraNextGen);
    NativeMenuKit::sync_to_host_cli(ultra_s, synced_cli);
    CHECK_EQ(synced_cli.postfx_preset, PostFxPreset::UltraNextGen);

    // 5. Order-independent [PostFX] INI loading (preset= AFTER overrides must not clobber them,
    //    and preset=Custom must not leak stale fields from a prior PortSettings)
    const std::string reordered_ini =
        "[PostFX]\n"
        "gtao_intensity=1.75\n"
        "fog_density=0.42\n"
        "bloom_threshold=3.50\n"
        "preset=DungeonAtmospheric\n";
    PortSettings reord_s{};
    PcInputKit   reord_i{};
    CHECK_TRUE(NativeMenuKit::deserialize_ini(reordered_ini, reord_s, reord_i));
    CHECK_EQ(reord_s.postfx_preset, PostFxPreset::DungeonAtmospheric);
    CHECK_TRUE(reord_s.gtao_enabled && reord_s.volumetric_fog_enabled);
    CHECK_TRUE(std::fabs(reord_s.gtao_intensity - 1.75f) < 1e-3f);
    CHECK_TRUE(std::fabs(reord_s.fog_density - 0.42f) < 1e-3f);
    CHECK_TRUE(std::fabs(reord_s.bloom_threshold - 3.50f) < 1e-3f);

    const std::string partial_custom_ini =
        "[PostFX]\n"
        "preset=Custom\n"
        "bloom_enabled=1\n";
    PortSettings custom_s{};
    custom_s.apply_postfx_preset(PostFxPreset::UltraNextGen); // Pre-populated stale state
    CHECK_TRUE(NativeMenuKit::deserialize_ini(partial_custom_ini, custom_s, reord_i));
    CHECK_EQ(custom_s.postfx_preset, PostFxPreset::Custom);
    CHECK_TRUE(custom_s.bloom_enabled);
    CHECK_TRUE(!custom_s.gtao_enabled && !custom_s.ssgi_enabled && !custom_s.volumetric_fog_enabled);

    std::cout << "[INFO] Test 5B passed: PostFxProfile Presets, Graphics Scroll, Custom-Switch & INI Roundtrip\n";
}

// ============================================================================
// Test 6: Headless VkGsRenderer + VkFrameGraph UI_2D Rendering Showcase
// ============================================================================
void test_headless_vk_gs_renderer_ui2d_showcase() {
#if PS2_HAS_VULKAN_HEADERS
    using namespace ps2::gs_vk;
    using namespace ps2::host;
    using namespace ps2::sdk;

    VkGsRenderer       gs;
    VkGsRendererConfig gcfg{};
    gcfg.fb_width          = 640u;
    gcfg.fb_height         = 448u;
    gcfg.upscale_factor    = 1.0f;
    gcfg.headless          = true;
    gcfg.enable_swapchain  = false;
    gcfg.enable_fast_rop   = true;
    gcfg.enable_validation = true;
    CHECK_TRUE(gs.init(gcfg));

    VkFrameGraph       fg;
    VkFrameGraphConfig fg_cfg{};
    fg_cfg.scene_w           = 640u;
    fg_cfg.scene_h           = 360u;
    fg_cfg.widescreen        = WidescreenMode::Aspect16_9;
    fg_cfg.widescreen_aspect = 16.0f / 9.0f;
    fg_cfg.hdr_mode          = HdrOutputMode::Sdr;
    CHECK_TRUE(fg.init(gs.vk_device(), gs.vk_physical_device(), gs.vk_queue(),
                       gs.vk_queue_family(), &gs.queue_mutex(), fg_cfg));

    PortSdkSuite sdk{};
    sdk.menu.open(false);
    sdk.menu.set_active_tab(MenuTab::Graphics);
    NativeMenuKit::sync_to_frame_graph(sdk.menu.settings(), fg);

    GsPrimitiveUiDrawer drawer;
    CHECK_TRUE(drawer.init(gs, sdk.l10n, sdk.prompt_icons, sdk.cursor));
    drawer.set_viewport_scissor(640u, 448u);

    // 1. Render 16:9 widescreen 3D background scene FB (blocks 0..2999, clear of UI FB and tbp0 >= 9600)
    CHECK_TRUE(gs.select_framebuffer(0u, 10u, 0x00u, 3000u, 640u, 360u, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(0xFF883C18u)); // Rich blue world background
    VkImage     scene_img = VK_NULL_HANDLE;
    VkImageView scene_iv  = VK_NULL_HANDLE;
    uint32_t    sw = 0u, sh = 0u;
    PresentDepthInfo clear_depth{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 10u, 0x00u, 640u, 360u, scene_img, scene_iv, sw, sh, &clear_depth));
    CHECK_TRUE(!clear_depth.valid); // Color-only clear without Z-writes must not export stale depth

    // 1B. Render 3D triangle with Z-write (ZTST=GEQUAL -> reversed_z=true), plus a trailing
    //     ZTST=ALWAYS sprite in the same frame — reversed_z must remain true!
    CHECK_TRUE(gs.select_framebuffer(0u, 10u, 0x00u, 3000u, 640u, 360u, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(0xFF883C18u));
    GsContextRegs z_regs{};
    z_regs.zte_enabled = true;
    z_regs.ztst        = 2u; // GEQUAL -> Reverse-Z
    z_regs.zmsk        = false;
    GsVertexHighRes zv0{{180.0f, 80.0f}, 8000000.0f, 1.0f, {0.0f, 0.0f}, 0x803060C0u, 0u};
    GsVertexHighRes zv1{{460.0f, 80.0f}, 8000000.0f, 1.0f, {1.0f, 0.0f}, 0x803060C0u, 0u};
    GsVertexHighRes zv2{{320.0f, 280.0f}, 6000000.0f, 1.0f, {0.5f, 1.0f}, 0x803060C0u, 0u};
    gs.submit_triangle(z_regs, zv0, zv1, zv2, 0.0f, 0.0f);
    GsContextRegs overlay_regs{};
    overlay_regs.zte_enabled = false;
    overlay_regs.ztst        = 1u; // ALWAYS
    overlay_regs.zmsk        = false;
    GsVertexHighRes ov0{{10.0f, 10.0f}, 100.0f, 1.0f, {0.0f, 0.0f}, 0x80FFFFFFu, 0u};
    GsVertexHighRes ov1{{30.0f, 30.0f}, 100.0f, 1.0f, {1.0f, 1.0f}, 0x80FFFFFFu, 0u};
    gs.submit_sprite(overlay_regs, ov0, ov1, 0.0f, 0.0f);
    PresentDepthInfo rev_depth{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 10u, 0x00u, 640u, 360u, scene_img, scene_iv, sw, sh, &rev_depth));
    CHECK_TRUE(rev_depth.valid);
    CHECK_TRUE(rev_depth.reversed_z);
    CHECK_TRUE(rev_depth.depth_img != VK_NULL_HANDLE && rev_depth.depth_view != VK_NULL_HANDLE);
    CHECK_EQ(rev_depth.width, sw);
    CHECK_EQ(rev_depth.height, sh);
    CHECK_EQ(rev_depth.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // 1B2. Next frame on same FBP with ONLY ZMSK=1 2D sprite (no host clear) must NOT export stale depth
    GsContextRegs noz_regs{};
    noz_regs.zte_enabled = false;
    noz_regs.zmsk        = true;
    gs.submit_sprite(noz_regs, ov0, ov1, 0.0f, 0.0f);
    PresentDepthInfo stale_depth{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 10u, 0x00u, 640u, 360u, scene_img, scene_iv, sw, sh, &stale_depth));
    CHECK_TRUE(!stale_depth.valid);

    // 1C. Normal-Z only (ZTST=ALWAYS) + extent mismatch depth blit (VK_FILTER_NEAREST) with 0 validation errors
    z_regs.ztst = 1u; // ALWAYS -> reversed_z = false
    gs.submit_triangle(z_regs, zv0, zv1, zv2, 0.0f, 0.0f);
    VkImage     scaled_img = VK_NULL_HANDLE;
    VkImageView scaled_iv  = VK_NULL_HANDLE;
    uint32_t    bsw = 0u, bsh = 0u;
    PresentDepthInfo norm_depth{};
    CHECK_TRUE(gs.prepare_present_frame_ex(0u, 10u, 0x00u, 704u, 400u, scaled_img, scaled_iv, bsw, bsh, &norm_depth));
    CHECK_TRUE(norm_depth.valid);
    CHECK_TRUE(!norm_depth.reversed_z);
    CHECK_EQ(norm_depth.width, 704u);
    CHECK_EQ(norm_depth.height, 400u);
    CHECK_EQ(norm_depth.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // 1D. Mixed Fast-Path + ROV depth write -> ROV->D32 sync + export with 0 validation errors
    if (gs.supports_fragment_interlock()) {
        CHECK_TRUE(gs.select_framebuffer(0u, 10u, 0x00u, 3000u, 640u, 360u, 0x31u));
        CHECK_TRUE(gs.clear_active_framebuffer(0xFF883C18u));
        z_regs.ztst = 2u;
        gs.submit_triangle(z_regs, zv0, zv1, zv2, 0.0f, 0.0f); // Fast-Path Z write
        gs.set_fast_rop_enabled(false);
        gs.submit_triangle(z_regs, zv0, zv1, zv2, 0.0f, 0.0f); // ROV Z write (sets fast_depth_dirty)
        gs.set_fast_rop_enabled(true);
        PresentDepthInfo rov_depth{};
        CHECK_TRUE(gs.prepare_present_frame_ex(0u, 10u, 0x00u, 640u, 360u, scene_img, scene_iv, sw, sh, &rov_depth));
        CHECK_TRUE(rov_depth.valid);
        CHECK_TRUE(rov_depth.reversed_z);
        CHECK_EQ(rov_depth.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK_EQ(gs.validation_error_count(), 0u);
    }

    // Re-present pure blue 640x360 scene for UI_2D wing check below
    CHECK_TRUE(gs.select_framebuffer(0u, 10u, 0x00u, 3000u, 640u, 360u, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(0xFF883C18u));
    CHECK_TRUE(gs.prepare_present_frame(0u, 10u, 0x00u, 640u, 360u, scene_img, scene_iv, sw, sh));

    // 2. Render scrolled NativeMenuKit (Post-FX rows 9..17 + DungeonAtmospheric preset + scrollbar)
    //    + PT-BR VWF accented overlay + CursorKit onto UI_2D FB (blocks 4000..8999)
    sdk.menu.settings().apply_postfx_preset(PostFxPreset::DungeonAtmospheric);
    NativeMenuKit::sync_to_frame_graph(sdk.menu.settings(), fg);
    CHECK_EQ(fg.postfx_config().preset, PostFxPreset::DungeonAtmospheric);
    CHECK_TRUE(fg.postfx_config().gtao_enabled && fg.postfx_config().volumetric_fog_enabled);
    sdk.menu.settings().apply_postfx_preset(PostFxPreset::Off);
    NativeMenuKit::sync_to_frame_graph(sdk.menu.settings(), fg);
    CHECK_EQ(fg.postfx_config().preset, PostFxPreset::Off);
    sdk.menu.settings().apply_postfx_preset(PostFxPreset::DungeonAtmospheric);
    auto backend = drawer.make_backend(&sdk.input);
    for (int step = 0; step < 11; ++step) {
        HostInputFrame dn{};
        dn.set_key(KeyCode::S, true);
        sdk.menu.update(1.0f / 60.0f, dn, 1280.0f, 720.0f, sdk.input, sdk.prompt_icons, sdk.cursor, backend);
        HostInputFrame up{};
        sdk.menu.update(1.0f / 60.0f, up, 1280.0f, 720.0f, sdk.input, sdk.prompt_icons, sdk.cursor, backend);
    }
    CHECK_TRUE(sdk.menu.scroll_offset() >= 3u);

    HostInputFrame ui_f{};
    ui_f.mouse_x  = 640.0f;
    ui_f.mouse_y  = 220.0f;
    ui_f.mouse_dx = 12.0f;
    sdk.menu.update(1.0f / 60.0f, ui_f, 1280.0f, 720.0f, sdk.input, sdk.prompt_icons, sdk.cursor, backend);

    CHECK_TRUE(gs.select_framebuffer(4000u, 10u, 0x00u, 3000u, 640u, 448u, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(0x00000000u));
    sdk.menu.render(backend, &sdk.input, &sdk.prompt_icons, &sdk.cursor);
    drawer.draw_text(52.0f, 418.0f, "Op\xC3\xA7\xC3\xB5" "es — [BTN:Confirm] Confirmar", 0.52f, 0xFFFFFFFFu, &sdk.input);

    VkImage     ui_img = VK_NULL_HANDLE;
    VkImageView ui_iv  = VK_NULL_HANDLE;
    uint32_t    uw = 0u, uh = 0u;
    CHECK_TRUE(gs.prepare_present_frame(4000u, 10u, 0x00u, 640u, 448u, ui_img, ui_iv, uw, uh));

    CHECK_TRUE(fg.execute_frame(scene_img, sw, sh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                ui_img, uw, uh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));

    std::vector<uint8_t> final_rgba;
    CHECK_TRUE(fg.readback_final_sdr_rgba8(final_rgba));
    CHECK_EQ(final_rgba.size(), 640u * 360u * 4u);

    // Left 16:9 widescreen wing (x=20, y=180) remains pure blue world background
    const std::size_t wing_px = (180u * 640u + 20u) * 4u;
    CHECK_TRUE(final_rgba[wing_px + 2u] > 100u && final_rgba[wing_px + 0u] < 40u);

    // Active centered 4:3 menu region (x=160..480) contains bright text/widget pixels
    uint32_t bright_ui_px = 0u;
    for (uint32_t y = 24u; y < 340u; ++y) {
        for (uint32_t x = 160u; x < 480u; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * 640u + x) * 4u;
            if (final_rgba[idx + 0u] > 180u && final_rgba[idx + 1u] > 180u && final_rgba[idx + 2u] > 180u) {
                ++bright_ui_px;
            }
        }
    }
    CHECK_TRUE(bright_ui_px > 200u);
    CHECK_EQ(gs.validation_error_count(), 0u);

    if (const char* qa_dir = std::getenv("PS2_SDK_QA_DUMP_DIR"); qa_dir != nullptr && qa_dir[0] != '\0') {
        QaDumper    dumper;
        QaDumpConfig qcfg{};
        qcfg.dump_dir          = qa_dir;
        qcfg.project_id        = "ps2recomp_next";
        qcfg.scene_id          = "phase8a_graphics_menu_scrolled";
        qcfg.scene_static      = true;
        qcfg.frame_graph_order = fg.pass_order();
        std::string qerr;
        CHECK_TRUE(dumper.begin_dump(qcfg, qerr));
        CHECK_TRUE(fg.dump_frame_to_qa(dumper, 0u, 1.0f, nullptr, 0u, 0u, nullptr, qerr));
        std::string mpath;
        CHECK_TRUE(dumper.write_manifest(mpath, qerr));
    }

    fg.shutdown();
    gs.shutdown();
    std::cout << "[INFO] Test 6 passed: Headless VkGsRenderer + VkFrameGraph UI_2D Showcase ("
              << bright_ui_px << " bright UI pixels, 0 validation errors)\n";
#else
    std::cout << "[INFO] Test 6 skipped (no Vulkan headers)\n";
#endif
}

} // namespace

int main() {
    test_hook_registry_and_guest_ptr_fastmem();
    test_pc_input_kit_camera_and_padman();
    test_prompt_icons_and_cursor_kit();
    test_l10n_overlay_jsonl_and_vwf();
    test_native_menu_kit_6tab_mouse_ini_and_sync();
    test_postfx_profile_menu_scroll_and_ini_roundtrip();
    test_headless_vk_gs_renderer_ui2d_showcase();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_port_sdk_tests (7/7 tests passed)\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_port_sdk_tests (" << g_failures << " failure(s))\n";
    return 1;
}
