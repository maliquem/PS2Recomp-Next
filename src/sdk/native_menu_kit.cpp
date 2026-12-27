// src/sdk/native_menu_kit.cpp

#include "sdk/native_menu_kit.hpp"
#include "host/ps2_vm_runtime.hpp"
#include "iop_hle/spu2_avx2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace ps2::sdk {
namespace {

constexpr float kPanelX     = 40.0f;
constexpr float kPanelY     = 24.0f;
constexpr float kPanelW     = 560.0f;
constexpr float kPanelH     = 400.0f;
constexpr float kTabBarY    = 32.0f;
constexpr float kTabBarH    = 30.0f;
constexpr float kListTopY   = 74.0f;
constexpr float kRowH       = 32.0f;
constexpr std::size_t kVisibleRows = 9u;
constexpr float kWidgetX    = 320.0f;
constexpr float kWidgetW    = 260.0f;

// PS2 GS canonical RGBA8 byte order (R in bits 0..7, G in 8..15, B in 16..23, A in 24..31),
// matching GsPrimitiveUiDrawer::draw_rect / draw_text / to_ps2_modulate_rgba.
constexpr uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 0xFFu) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

constexpr std::array<const char*, NativeMenuKit::kTabCount> kTabNames = {
    "DISPLAY", "GRAPHICS", "AUDIO", "CONTROLS", "BINDS", "SYSTEM"
};

constexpr std::array<std::pair<uint32_t, uint32_t>, 4> kResolutions = {{
    {1280u, 720u}, {1920u, 1080u}, {2560u, 1440u}, {3840u, 2160u}
}};

constexpr std::array<float, 5> kUpscales = {1.0f, 2.0f, 3.0f, 4.0f, 6.0f};
constexpr std::array<uint32_t, 4> kAniso = {1u, 2u, 4u, 8u};
constexpr std::array<const char*, 4> kLanguages = {"pt-BR", "en", "ja", "es"};

template <typename T, std::size_t N>
std::size_t step_index(const std::array<T, N>& arr, const T& val, int delta) noexcept {
    std::size_t cur = 0u;
    for (std::size_t i = 0u; i < N; ++i) {
        if (arr[i] == val) {
            cur = i;
            break;
        }
    }
    const int next = (static_cast<int>(cur) + delta + static_cast<int>(N)) % static_cast<int>(N);
    return static_cast<std::size_t>(next);
}

std::string trim_sv(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r')) sv.remove_prefix(1u);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r')) sv.remove_suffix(1u);
    return std::string(sv);
}

std::string widescreen_str(ps2::host::WidescreenMode m) {
    switch (m) {
        case ps2::host::WidescreenMode::Aspect4_3:  return "4:3";
        case ps2::host::WidescreenMode::Aspect16_9: return "16:9";
        case ps2::host::WidescreenMode::Aspect21_9: return "21:9";
        case ps2::host::WidescreenMode::Custom:     return "Custom";
    }
    return "16:9";
}

std::string hdr_str(ps2::host::HdrOutputMode m) {
    switch (m) {
        case ps2::host::HdrOutputMode::Sdr:   return "SDR";
        case ps2::host::HdrOutputMode::Hdr10: return "HDR10";
        case ps2::host::HdrOutputMode::ScRgb: return "scRGB";
    }
    return "SDR";
}

std::string sm_str(ps2::host::SmoothMotionMode m) {
    switch (m) {
        case ps2::host::SmoothMotionMode::Off:  return "Off";
        case ps2::host::SmoothMotionMode::On:   return "On";
        case ps2::host::SmoothMotionMode::Auto: return "Auto";
    }
    return "Off";
}

std::string postfx_preset_ui_str(ps2::host::PostFxPreset p) {
    switch (p) {
        case ps2::host::PostFxPreset::Off:                return "Off";
        case ps2::host::PostFxPreset::AuthenticPlus:      return "Authentic+";
        case ps2::host::PostFxPreset::DungeonAtmospheric: return "Dungeon";
        case ps2::host::PostFxPreset::OutdoorCinematic:   return "Outdoor";
        case ps2::host::PostFxPreset::UltraNextGen:       return "Ultra";
        case ps2::host::PostFxPreset::Custom:             return "Custom";
    }
    return "Off";
}

std::string fmt_f2(float v) {
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
    return std::string(buf);
}

std::string fmt_pct(float v) {
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "%d%%", static_cast<int>(std::lround(v * 100.0f)));
    return std::string(buf);
}

std::string cam_str(CameraMode m) {
    switch (m) {
        case CameraMode::FreeOrbit3D:       return "Free Orbit 3D";
        case CameraMode::FirstPersonHybrid: return "1st-Person Hybrid";
        case CameraMode::HoldRmbLook:       return "Hold RMB Look";
    }
    return "Free Orbit 3D";
}

std::string dev_str(PromptDevice d) {
    switch (d) {
        case PromptDevice::Auto:          return "Auto";
        case PromptDevice::KeyboardMouse: return "KBM";
        case PromptDevice::DualSense:     return "DualSense";
        case PromptDevice::DualShock2:    return "DualShock 2";
        case PromptDevice::Xbox:          return "Xbox";
    }
    return "Auto";
}

bool point_in_rect(float px, float py, float x, float y, float w, float h) noexcept {
    return px >= x && px <= (x + w) && py >= y && py <= (y + h);
}

} // namespace

void PortSettings::apply_postfx_preset(ps2::host::PostFxPreset preset) noexcept {
    if (preset == ps2::host::PostFxPreset::Custom) {
        postfx_preset = ps2::host::PostFxPreset::Custom;
        return;
    }
    const ps2::host::PostFxConfig cfg = ps2::host::make_postfx_preset(preset);
    postfx_preset          = cfg.preset;
    gtao_enabled           = cfg.gtao_enabled;
    gtao_intensity         = cfg.gtao_intensity;
    gtao_radius            = cfg.gtao_radius;
    gtao_multi_bounce      = cfg.gtao_multi_bounce;
    ssgi_enabled           = cfg.ssgi_enabled;
    ssgi_intensity         = cfg.ssgi_intensity;
    ssgi_radius            = cfg.ssgi_radius;
    ssgi_bounce_saturation = cfg.ssgi_bounce_saturation;
    ssgi_ambient_boost     = cfg.ssgi_ambient_boost;
    pcss_enabled           = cfg.pcss_enabled;
    pcss_intensity         = cfg.pcss_intensity;
    pcss_light_size        = cfg.pcss_light_size;
    pcss_max_radius        = cfg.pcss_max_radius;
    pcss_light_dir[0]      = cfg.light_dir[0];
    pcss_light_dir[1]      = cfg.light_dir[1];
    pcss_light_dir[2]      = cfg.light_dir[2];
    volumetric_fog_enabled = cfg.volumetric_fog_enabled;
    fog_density            = cfg.fog_density;
    fog_height_falloff     = cfg.fog_height_falloff;
    fog_anisotropy_g       = cfg.fog_anisotropy_g;
    fog_shaft_intensity    = cfg.fog_shaft_intensity;
    fog_color_rgb[0]       = cfg.fog_color_rgb[0];
    fog_color_rgb[1]       = cfg.fog_color_rgb[1];
    fog_color_rgb[2]       = cfg.fog_color_rgb[2];
    bloom_enabled          = cfg.bloom_enabled;
    bloom_intensity        = cfg.bloom_intensity;
    bloom_threshold        = cfg.bloom_threshold;
    bloom_soft_knee        = cfg.bloom_soft_knee;
    dlaa_enabled           = cfg.dlaa_enabled;
    dlaa_temporal_weight   = cfg.dlaa_temporal_weight;
    dlaa_rcas_sharpness    = cfg.dlaa_rcas_sharpness;
    depth_near             = cfg.depth_near;
    depth_far              = cfg.depth_far;
    depth_fov_y_deg        = cfg.depth_fov_y_deg;
    auto_2d_depth_bypass   = cfg.auto_2d_depth_bypass;
    ssr_enabled            = cfg.ssr_enabled;
    ssr_intensity          = cfg.ssr_intensity;
    ssr_max_roughness      = cfg.ssr_max_roughness;
    auto_exposure_enabled  = cfg.auto_exposure_enabled;
    auto_exposure_key      = cfg.auto_exposure_key;
    auto_exposure_speed    = cfg.auto_exposure_speed;
    auto_vu1_light_probe   = cfg.auto_vu1_light_probe;
}

ps2::host::PostFxConfig PortSettings::to_postfx_config() const noexcept {
    ps2::host::PostFxConfig cfg{};
    cfg.preset                 = postfx_preset;
    cfg.gtao_enabled           = gtao_enabled;
    cfg.gtao_intensity         = gtao_intensity;
    cfg.gtao_radius            = gtao_radius;
    cfg.gtao_multi_bounce      = gtao_multi_bounce;
    cfg.ssgi_enabled           = ssgi_enabled;
    cfg.ssgi_intensity         = ssgi_intensity;
    cfg.ssgi_radius            = ssgi_radius;
    cfg.ssgi_bounce_saturation = ssgi_bounce_saturation;
    cfg.ssgi_ambient_boost     = ssgi_ambient_boost;
    cfg.pcss_enabled           = pcss_enabled;
    cfg.pcss_intensity         = pcss_intensity;
    cfg.pcss_light_size        = pcss_light_size;
    cfg.pcss_max_radius        = pcss_max_radius;
    cfg.light_dir[0]           = pcss_light_dir[0];
    cfg.light_dir[1]           = pcss_light_dir[1];
    cfg.light_dir[2]           = pcss_light_dir[2];
    cfg.volumetric_fog_enabled = volumetric_fog_enabled;
    cfg.fog_density            = fog_density;
    cfg.fog_height_falloff     = fog_height_falloff;
    cfg.fog_anisotropy_g       = fog_anisotropy_g;
    cfg.fog_shaft_intensity    = fog_shaft_intensity;
    cfg.fog_color_rgb[0]       = fog_color_rgb[0];
    cfg.fog_color_rgb[1]       = fog_color_rgb[1];
    cfg.fog_color_rgb[2]       = fog_color_rgb[2];
    cfg.bloom_enabled          = bloom_enabled;
    cfg.bloom_intensity        = bloom_intensity;
    cfg.bloom_threshold        = bloom_threshold;
    cfg.bloom_soft_knee        = bloom_soft_knee;
    cfg.dlaa_enabled           = dlaa_enabled;
    cfg.dlaa_temporal_weight   = dlaa_temporal_weight;
    cfg.dlaa_rcas_sharpness    = dlaa_rcas_sharpness;
    cfg.depth_near             = depth_near;
    cfg.depth_far              = depth_far;
    cfg.depth_fov_y_deg        = depth_fov_y_deg;
    cfg.auto_2d_depth_bypass   = auto_2d_depth_bypass;
    cfg.ssr_enabled            = ssr_enabled;
    cfg.ssr_intensity          = ssr_intensity;
    cfg.ssr_max_roughness      = ssr_max_roughness;
    cfg.auto_exposure_enabled  = auto_exposure_enabled;
    cfg.auto_exposure_key      = auto_exposure_key;
    cfg.auto_exposure_speed    = auto_exposure_speed;
    cfg.auto_vu1_light_probe   = auto_vu1_light_probe;
    return ps2::host::sanitize_postfx_config(cfg);
}

void NativeMenuKit::open(bool play_sound) {
    open_            = true;
    modal_           = ModalKind::None;
    dragging_slider_ = false;
    (void)play_sound;
}

void NativeMenuKit::close(bool play_sound) {
    open_            = false;
    modal_           = ModalKind::None;
    dragging_slider_ = false;
    (void)play_sound;
}

void NativeMenuKit::set_active_tab(MenuTab tab) {
    if (tab < MenuTab::Count) {
        active_tab_    = tab;
        selected_row_  = 0u;
        scroll_offset_ = 0u;
    }
}

void NativeMenuKit::reset_defaults() {
    settings_ = PortSettings{};
}

void NativeMenuKit::emit_sfx(const NativeOptionsBackend& backend, MenuSfx sfx) const noexcept {
    if (backend.play_sfx != nullptr) {
        backend.play_sfx(backend.user_data, sfx);
    }
}

void NativeMenuKit::notify_changed(const NativeOptionsBackend& backend) const noexcept {
    if (backend.on_settings_changed != nullptr) {
        backend.on_settings_changed(backend.user_data, settings_);
    }
}

std::vector<NativeMenuKit::MenuItemView> NativeMenuKit::build_tab_items(const PcInputKit& input) const {
    std::vector<MenuItemView> items;
    auto toggle = [&](std::string lbl, bool on) {
        items.push_back({std::move(lbl), on ? "ON" : "OFF", WidgetKind::Toggle, on ? 1.0f : 0.0f, 0u});
    };
    auto stepper = [&](std::string lbl, std::string val) {
        items.push_back({std::move(lbl), std::move(val), WidgetKind::Stepper, 0.0f, 0u});
    };
    auto slider = [&](std::string lbl, std::string val, float norm) {
        items.push_back({std::move(lbl), std::move(val), WidgetKind::Slider, std::clamp(norm, 0.0f, 1.0f), 0u});
    };

    switch (active_tab_) {
        case MenuTab::Display: {
            stepper("Resolution", std::to_string(settings_.window_width) + "x" + std::to_string(settings_.window_height));
            toggle("Fullscreen", settings_.fullscreen);
            toggle("VSync", settings_.vsync);
            toggle("Show FPS Counter", settings_.show_fps);
            break;
        }
        case MenuTab::Graphics: {
            char buf[32]{};
            std::snprintf(buf, sizeof(buf), "%.0fx HD", static_cast<double>(settings_.upscale_factor));
            stepper("Internal Resolution", buf);
            toggle("HD Texture Pack", settings_.hd_textures);
            stepper("Anisotropic Filtering", std::to_string(settings_.anisotropy) + "x");
            stepper("Aspect Ratio", widescreen_str(settings_.widescreen_mode));
            stepper("HDR Output", hdr_str(settings_.hdr_mode));
            slider("Paper White (nits)", std::to_string(static_cast<int>(std::lround(settings_.paper_white_nits))),
                   (settings_.paper_white_nits - 80.0f) / 320.0f);
            slider("Peak Luminance (nits)", std::to_string(static_cast<int>(std::lround(settings_.peak_nits))),
                   (settings_.peak_nits - 400.0f) / 1600.0f);
            stepper("Smooth Motion", sm_str(settings_.smooth_motion));
            toggle("Safe 4:3 UI Anchor", settings_.safe_ui_4_3);
            stepper("Post-FX Preset", postfx_preset_ui_str(settings_.postfx_preset));
            toggle("GTAO Ambient Occlusion", settings_.gtao_enabled);
            slider("GTAO Intensity", fmt_f2(settings_.gtao_intensity), settings_.gtao_intensity / 2.0f);
            slider("GTAO Radius", fmt_f2(settings_.gtao_radius), (settings_.gtao_radius - 0.10f) / 3.90f);
            toggle("GTAO Multi-Bounce", settings_.gtao_multi_bounce);
            toggle("SSGI Indirect Light", settings_.ssgi_enabled);
            slider("SSGI Intensity", fmt_f2(settings_.ssgi_intensity), settings_.ssgi_intensity / 2.0f);
            slider("SSGI Bounce Radius", fmt_f2(settings_.ssgi_radius), (settings_.ssgi_radius - 0.25f) / 7.75f);
            toggle("PCSS Soft Shadows", settings_.pcss_enabled);
            slider("PCSS Shadow Strength", fmt_pct(settings_.pcss_intensity), settings_.pcss_intensity);
            slider("PCSS Light Size", fmt_f2(settings_.pcss_light_size), (settings_.pcss_light_size - 0.01f) / 0.49f);
            toggle("Volumetric Fog", settings_.volumetric_fog_enabled);
            slider("Fog Density", fmt_f2(settings_.fog_density), settings_.fog_density / 0.50f);
            slider("Fog Light Shafts", fmt_f2(settings_.fog_shaft_intensity), settings_.fog_shaft_intensity / 2.0f);
            toggle("HDR Bloom (5-Mip)", settings_.bloom_enabled);
            slider("Bloom Intensity", fmt_f2(settings_.bloom_intensity), settings_.bloom_intensity / 1.50f);
            slider("Bloom Threshold", fmt_f2(settings_.bloom_threshold), settings_.bloom_threshold / 4.0f);
            toggle("DLAA + Temporal AA", settings_.dlaa_enabled);
            slider("DLAA Temporal Weight", fmt_pct(settings_.dlaa_temporal_weight), settings_.dlaa_temporal_weight / 0.96f);
            slider("DLAA RCAS Sharpness", fmt_pct(settings_.dlaa_rcas_sharpness), settings_.dlaa_rcas_sharpness);
            toggle("Auto 2D Depth Bypass", settings_.auto_2d_depth_bypass);
            toggle("Screen-Space Reflections", settings_.ssr_enabled);
            slider("SSR Intensity", fmt_f2(settings_.ssr_intensity), settings_.ssr_intensity / 1.50f);
            slider("SSR Max Roughness", fmt_f2(settings_.ssr_max_roughness), (settings_.ssr_max_roughness - 0.05f) / 0.95f);
            toggle("Auto-Exposure HDR", settings_.auto_exposure_enabled);
            slider("Auto-Exposure Key", fmt_f2(settings_.auto_exposure_key), (settings_.auto_exposure_key - 0.05f) / 0.55f);
            slider("Auto-Exposure Speed", fmt_f2(settings_.auto_exposure_speed), (settings_.auto_exposure_speed - 0.25f) / 9.75f);
            toggle("Auto VU1 Light Probe", settings_.auto_vu1_light_probe);
            break;
        }
        case MenuTab::Audio: {
            slider("Master Volume", std::to_string(settings_.master_vol) + "%", static_cast<float>(settings_.master_vol) * 0.01f);
            slider("Music Volume", std::to_string(settings_.music_vol) + "%", static_cast<float>(settings_.music_vol) * 0.01f);
            slider("SFX Volume", std::to_string(settings_.sfx_vol) + "%", static_cast<float>(settings_.sfx_vol) * 0.01f);
            slider("Voice Volume", std::to_string(settings_.voice_vol) + "%", static_cast<float>(settings_.voice_vol) * 0.01f);
            slider("FMV Volume", std::to_string(settings_.fmv_vol) + "%", static_cast<float>(settings_.fmv_vol) * 0.01f);
            toggle("Mute When Unfocused", settings_.mute_bg);
            toggle("SPU2 Hi-Fi Sinc", settings_.spu2_hifi_sinc);
            toggle("Headphone Binaural", settings_.headphone_binaural);
            slider("Binaural Crossfeed", fmt_pct(settings_.binaural_strength), settings_.binaural_strength / 0.65f);
            break;
        }
        case MenuTab::Controls: {
            stepper("Camera Mode", cam_str(settings_.camera_mode));
            char sens_buf[24]{};
            std::snprintf(sens_buf, sizeof(sens_buf), "%.2fx", static_cast<double>(settings_.mouse_sensitivity));
            slider("Mouse Sensitivity", sens_buf, (settings_.mouse_sensitivity - 0.2f) / 2.8f);
            toggle("Invert Camera Y", settings_.invert_y);
            toggle("Invert Camera X", settings_.invert_x);
            slider("Stick Deadzone", std::to_string(settings_.deadzone_pct) + "%",
                   static_cast<float>(settings_.deadzone_pct) / 40.0f);
            stepper("Prompt Icons", dev_str(settings_.prompt_device));
            toggle("Controller Vibration", settings_.vibration);
            toggle("Mouse in Menus", settings_.mouse_in_menus);
            break;
        }
        case MenuTab::Binds: {
            for (ActionId id : input.registered_actions()) {
                const ActionDescriptor* d = input.find_descriptor(id);
                if (d == nullptr) continue;
                const ActionBindings b = input.get_bindings(id);
                const std::string val = PcInputKit::serialize_binding(b.primary) + " | " +
                                        PcInputKit::serialize_binding(b.gamepad);
                items.push_back({d->menu_label, val, WidgetKind::Bind, 0.0f, id});
            }
            break;
        }
        case MenuTab::System: {
            stepper("Language", settings_.language_code);
            char hide_buf[24]{};
            std::snprintf(hide_buf, sizeof(hide_buf), "%.1fs", static_cast<double>(settings_.cursor_auto_hide_sec));
            slider("Cursor Auto-Hide", hide_buf, settings_.cursor_auto_hide_sec / 10.0f);
            stepper("Quick-Save Slot", "Slot " + std::to_string(settings_.quick_save_slot + 1));
            items.push_back({"Reset All Defaults", "Apply", WidgetKind::Action, 0.0f, 0u});
            items.push_back({"Quit to Desktop", "Exit", WidgetKind::Action, 0.0f, 0u});
            break;
        }
        case MenuTab::Count:
            break;
    }
    return items;
}

void NativeMenuKit::adjust_item(std::size_t                 row,
                                int                         delta,
                                bool                        has_abs_norm,
                                float                       abs_norm,
                                PcInputKit&                 input,
                                const NativeOptionsBackend& backend) {
    const float n = std::clamp(abs_norm, 0.0f, 1.0f);
    bool changed  = true;

    switch (active_tab_) {
        case MenuTab::Display: {
            if (row == 0u) {
                const auto idx = step_index(kResolutions, std::pair{settings_.window_width, settings_.window_height}, delta);
                settings_.window_width  = kResolutions[idx].first;
                settings_.window_height = kResolutions[idx].second;
            } else if (row == 1u) { settings_.fullscreen = !settings_.fullscreen; }
            else if (row == 2u)   { settings_.vsync      = !settings_.vsync; }
            else if (row == 3u)   { settings_.show_fps   = !settings_.show_fps; }
            else changed = false;
            break;
        }
        case MenuTab::Graphics: {
            if (row == 0u) {
                settings_.upscale_factor = kUpscales[step_index(kUpscales, settings_.upscale_factor, delta)];
            } else if (row == 1u) {
                settings_.hd_textures = !settings_.hd_textures;
            } else if (row == 2u) {
                settings_.anisotropy = kAniso[step_index(kAniso, settings_.anisotropy, delta)];
            } else if (row == 3u) {
                const int m = (static_cast<int>(settings_.widescreen_mode) + delta + 3) % 3;
                settings_.widescreen_mode = static_cast<ps2::host::WidescreenMode>(m);
            } else if (row == 4u) {
                const int m = (static_cast<int>(settings_.hdr_mode) + delta + 3) % 3;
                settings_.hdr_mode = static_cast<ps2::host::HdrOutputMode>(m);
            } else if (row == 5u) {
                settings_.paper_white_nits = has_abs_norm
                    ? (80.0f + std::round(n * 32.0f) * 10.0f)
                    : std::clamp(settings_.paper_white_nits + static_cast<float>(delta) * 20.0f, 80.0f, 400.0f);
            } else if (row == 6u) {
                settings_.peak_nits = has_abs_norm
                    ? (400.0f + std::round(n * 16.0f) * 100.0f)
                    : std::clamp(settings_.peak_nits + static_cast<float>(delta) * 100.0f, 400.0f, 2000.0f);
            } else if (row == 7u) {
                const int m = (static_cast<int>(settings_.smooth_motion) + delta + 3) % 3;
                settings_.smooth_motion = static_cast<ps2::host::SmoothMotionMode>(m);
            } else if (row == 8u) {
                settings_.safe_ui_4_3 = !settings_.safe_ui_4_3;
            } else if (row == 9u) {
                constexpr int kCnt = static_cast<int>(ps2::host::kPostFxPresetCount);
                const int m = (static_cast<int>(settings_.postfx_preset) + delta + kCnt) % kCnt;
                settings_.apply_postfx_preset(static_cast<ps2::host::PostFxPreset>(m));
            } else if (row >= 10u && row <= 36u) {
                auto adj_f = [&](float& v, float lo, float hi, float step) {
                    v = has_abs_norm
                        ? (lo + n * (hi - lo))
                        : std::clamp(v + static_cast<float>(delta) * step, lo, hi);
                };
                switch (row) {
                    case 10u: settings_.gtao_enabled = !settings_.gtao_enabled; break;
                    case 11u: adj_f(settings_.gtao_intensity, 0.0f, 2.0f, 0.05f); break;
                    case 12u: adj_f(settings_.gtao_radius, 0.10f, 4.0f, 0.10f); break;
                    case 13u: settings_.gtao_multi_bounce = !settings_.gtao_multi_bounce; break;
                    case 14u: settings_.ssgi_enabled = !settings_.ssgi_enabled; break;
                    case 15u: adj_f(settings_.ssgi_intensity, 0.0f, 2.0f, 0.05f); break;
                    case 16u: adj_f(settings_.ssgi_radius, 0.25f, 8.0f, 0.25f); break;
                    case 17u: settings_.pcss_enabled = !settings_.pcss_enabled; break;
                    case 18u: adj_f(settings_.pcss_intensity, 0.0f, 1.0f, 0.05f); break;
                    case 19u: adj_f(settings_.pcss_light_size, 0.01f, 0.50f, 0.02f); break;
                    case 20u: settings_.volumetric_fog_enabled = !settings_.volumetric_fog_enabled; break;
                    case 21u: adj_f(settings_.fog_density, 0.0f, 0.50f, 0.01f); break;
                    case 22u: adj_f(settings_.fog_shaft_intensity, 0.0f, 2.0f, 0.05f); break;
                    case 23u: settings_.bloom_enabled = !settings_.bloom_enabled; break;
                    case 24u: adj_f(settings_.bloom_intensity, 0.0f, 1.50f, 0.05f); break;
                    case 25u: adj_f(settings_.bloom_threshold, 0.0f, 4.0f, 0.10f); break;
                    case 26u: settings_.dlaa_enabled = !settings_.dlaa_enabled; break;
                    case 27u: adj_f(settings_.dlaa_temporal_weight, 0.0f, 0.96f, 0.04f); break;
                    case 28u: adj_f(settings_.dlaa_rcas_sharpness, 0.0f, 1.0f, 0.05f); break;
                    case 29u: settings_.auto_2d_depth_bypass = !settings_.auto_2d_depth_bypass; break;
                    case 30u: settings_.ssr_enabled = !settings_.ssr_enabled; break;
                    case 31u: adj_f(settings_.ssr_intensity, 0.0f, 1.50f, 0.05f); break;
                    case 32u: adj_f(settings_.ssr_max_roughness, 0.05f, 1.0f, 0.05f); break;
                    case 33u: settings_.auto_exposure_enabled = !settings_.auto_exposure_enabled; break;
                    case 34u: adj_f(settings_.auto_exposure_key, 0.05f, 0.60f, 0.02f); break;
                    case 35u: adj_f(settings_.auto_exposure_speed, 0.25f, 10.0f, 0.25f); break;
                    case 36u: settings_.auto_vu1_light_probe = !settings_.auto_vu1_light_probe; break;
                    default: changed = false; break;
                }
                if (changed) {
                    settings_.postfx_preset = ps2::host::PostFxPreset::Custom;
                }
            } else {
                changed = false;
            }
            break;
        }
        case MenuTab::Audio: {
            auto adj_vol = [&](int32_t& v) {
                v = has_abs_norm ? static_cast<int32_t>(std::lround(n * 100.0f))
                                 : std::clamp(v + delta * 5, 0, 100);
            };
            if (row == 0u)      adj_vol(settings_.master_vol);
            else if (row == 1u) adj_vol(settings_.music_vol);
            else if (row == 2u) adj_vol(settings_.sfx_vol);
            else if (row == 3u) adj_vol(settings_.voice_vol);
            else if (row == 4u) adj_vol(settings_.fmv_vol);
            else if (row == 5u) settings_.mute_bg = !settings_.mute_bg;
            else if (row == 6u) settings_.spu2_hifi_sinc = !settings_.spu2_hifi_sinc;
            else if (row == 7u) settings_.headphone_binaural = !settings_.headphone_binaural;
            else if (row == 8u) {
                settings_.binaural_strength = has_abs_norm
                    ? (n * 0.65f)
                    : std::clamp(settings_.binaural_strength + static_cast<float>(delta) * 0.03f, 0.0f, 0.65f);
            }
            else changed = false;
            break;
        }
        case MenuTab::Controls: {
            if (row == 0u) {
                const int m = (static_cast<int>(settings_.camera_mode) + delta + 3) % 3;
                settings_.camera_mode = static_cast<CameraMode>(m);
            } else if (row == 1u) {
                settings_.mouse_sensitivity = has_abs_norm
                    ? (0.2f + n * 2.8f)
                    : std::clamp(settings_.mouse_sensitivity + static_cast<float>(delta) * 0.1f, 0.2f, 3.0f);
            } else if (row == 2u) {
                settings_.invert_y = !settings_.invert_y;
            } else if (row == 3u) {
                settings_.invert_x = !settings_.invert_x;
            } else if (row == 4u) {
                settings_.deadzone_pct = has_abs_norm
                    ? static_cast<int32_t>(std::lround(n * 40.0f))
                    : std::clamp(settings_.deadzone_pct + delta * 5, 0, 40);
                input.set_deadzone_pct(settings_.deadzone_pct);
            } else if (row == 5u) {
                const int m = (static_cast<int>(settings_.prompt_device) + delta + 5) % 5;
                settings_.prompt_device = static_cast<PromptDevice>(m);
            } else if (row == 6u) {
                settings_.vibration = !settings_.vibration;
            } else if (row == 7u) {
                settings_.mouse_in_menus = !settings_.mouse_in_menus;
            } else {
                changed = false;
            }
            break;
        }
        case MenuTab::Binds:
            changed = false;
            break;
        case MenuTab::System: {
            if (row == 0u) {
                std::size_t cur = 0u;
                for (std::size_t i = 0u; i < kLanguages.size(); ++i) {
                    if (settings_.language_code == kLanguages[i]) { cur = i; break; }
                }
                const int next = (static_cast<int>(cur) + delta + static_cast<int>(kLanguages.size())) %
                                 static_cast<int>(kLanguages.size());
                settings_.language_code = kLanguages[static_cast<std::size_t>(next)];
            } else if (row == 1u) {
                settings_.cursor_auto_hide_sec = has_abs_norm
                    ? (n * 10.0f)
                    : std::clamp(settings_.cursor_auto_hide_sec + static_cast<float>(delta) * 0.5f, 0.0f, 10.0f);
            } else if (row == 2u) {
                settings_.quick_save_slot = (settings_.quick_save_slot + delta + 8) % 8;
            } else {
                changed = false;
            }
            break;
        }
        case MenuTab::Count:
            changed = false;
            break;
    }

    if (changed) {
        emit_sfx(backend, MenuSfx::Adjust);
        notify_changed(backend);
    }
}

void NativeMenuKit::activate_item(std::size_t                      row,
                                  const std::vector<MenuItemView>& items,
                                  PcInputKit&                      input,
                                  const NativeOptionsBackend&      backend) {
    if (row >= items.size()) return;
    const MenuItemView& item = items[row];
    if (item.kind == WidgetKind::Toggle || item.kind == WidgetKind::Stepper) {
        adjust_item(row, 1, false, 0.0f, input, backend);
        return;
    }
    if (item.kind == WidgetKind::Bind) {
        modal_               = ModalKind::CaptureBind;
        capture_action_      = item.bind_action;
        capture_slot_        = BindingSlot::Primary;
        capture_skip_frames_ = 1u;
        emit_sfx(backend, MenuSfx::Confirm);
        return;
    }
    if (active_tab_ == MenuTab::System) {
        if (row == 3u) {
            reset_defaults();
            input.reset_default_actions();
            emit_sfx(backend, MenuSfx::Confirm);
            notify_changed(backend);
        } else if (row == 4u) {
            modal_             = ModalKind::ConfirmQuit;
            quit_modal_choice_ = 1;
            emit_sfx(backend, MenuSfx::Confirm);
        }
    }
}

void NativeMenuKit::handle_modal_input(const HostInputFrame&       raw_frame,
                                       float                       vx,
                                       float                       vy,
                                       bool                        lmb_clicked,
                                       PcInputKit&                 input,
                                       const NativeOptionsBackend& backend) {
    if (modal_ == ModalKind::CaptureBind) {
        if (capture_skip_frames_ > 0u) {
            --capture_skip_frames_;
            return;
        }
        if (raw_frame.is_key_down(KeyCode::Escape)) {
            modal_ = ModalKind::None;
            emit_sfx(backend, MenuSfx::Cancel);
            return;
        }
        // Capture first newly pressed key
        for (std::size_t k = 1u; k < static_cast<std::size_t>(KeyCode::Count); ++k) {
            const KeyCode kc = static_cast<KeyCode>(k);
            if (raw_frame.is_key_down(kc) && !input.prev_frame().is_key_down(kc)) {
                (void)input.set_binding(capture_action_, BindingSlot::Primary, InputBinding::key(kc));
                modal_ = ModalKind::None;
                emit_sfx(backend, MenuSfx::BindCaptured);
                return;
            }
        }
        // Capture gamepad button
        if (raw_frame.gamepad.connected && raw_frame.gamepad.buttons_mask != 0u) {
            const uint32_t newly = raw_frame.gamepad.buttons_mask & ~input.prev_frame().gamepad.buttons_mask;
            if (newly != 0u) {
                for (uint32_t bit = 0u; bit < 16u; ++bit) {
                    if ((newly & (1u << bit)) != 0u) {
                        const auto gb = static_cast<GamepadButton>(1u << bit);
                        (void)input.set_binding(capture_action_, BindingSlot::Gamepad, InputBinding::pad(gb));
                        modal_ = ModalKind::None;
                        emit_sfx(backend, MenuSfx::BindCaptured);
                        return;
                    }
                }
            }
        }
        return;
    }

    if (modal_ == ModalKind::ConfirmQuit) {
        if (lmb_clicked) {
            if (point_in_rect(vx, vy, 185.0f, 240.0f, 120.0f, 34.0f)) {
                modal_ = ModalKind::None;
                emit_sfx(backend, MenuSfx::Confirm);
                if (backend.on_quit_confirmed != nullptr) {
                    backend.on_quit_confirmed(backend.user_data);
                }
                return;
            }
            if (point_in_rect(vx, vy, 335.0f, 240.0f, 120.0f, 34.0f)) {
                modal_ = ModalKind::None;
                emit_sfx(backend, MenuSfx::Cancel);
                return;
            }
        }
        if (input.was_action_pressed(StdAction::MoveLeft) || input.was_action_pressed(StdAction::MoveRight)) {
            quit_modal_choice_ = 1 - quit_modal_choice_;
            emit_sfx(backend, MenuSfx::Navigate);
        } else if (input.was_action_pressed(StdAction::Cancel)) {
            modal_ = ModalKind::None;
            emit_sfx(backend, MenuSfx::Cancel);
        } else if (input.was_action_pressed(StdAction::Confirm)) {
            modal_ = ModalKind::None;
            if (quit_modal_choice_ == 0) {
                emit_sfx(backend, MenuSfx::Confirm);
                if (backend.on_quit_confirmed != nullptr) {
                    backend.on_quit_confirmed(backend.user_data);
                }
            } else {
                emit_sfx(backend, MenuSfx::Cancel);
            }
        }
    }
}

void NativeMenuKit::update(float                       dt_sec,
                           const HostInputFrame&       raw_frame,
                           float                       window_w,
                           float                       window_h,
                           PcInputKit&                 input,
                           PromptIconsKit&             icons,
                           CursorKit&                  cursor,
                           const NativeOptionsBackend& backend) {
    input.begin_frame(raw_frame);
    const PromptDevice dev = icons.update_active_device(input.prev_frame(), raw_frame, settings_.prompt_device);

    if (input.was_action_pressed(StdAction::Menu) && modal_ == ModalKind::None) {
        if (open_) {
            close();
            emit_sfx(backend, MenuSfx::Cancel);
        } else {
            open();
            emit_sfx(backend, MenuSfx::Confirm);
        }
        return;
    }

    if (!open_) return;

    float vx = 0.0f, vy = 0.0f;
    const bool in_ui = PcInputKit::window_to_virtual_ui(
        raw_frame.mouse_x, raw_frame.mouse_y, window_w, window_h,
        kVirtualWidth, kVirtualHeight, settings_.safe_ui_4_3, vx, vy);

    cursor.set_enabled(settings_.mouse_in_menus);
    cursor.set_auto_hide_sec(settings_.cursor_auto_hide_sec);
    cursor.update(dt_sec, vx, vy, raw_frame.mouse_dx, raw_frame.mouse_dy, raw_frame.mouse_buttons,
                  dev != PromptDevice::KeyboardMouse);

    const bool lmb_down    = raw_frame.is_mouse_down(MouseButton::Lmb);
    const bool lmb_clicked = lmb_down && !prev_lmb_down_;
    prev_lmb_down_         = lmb_down;
    if (!lmb_down) {
        dragging_slider_ = false;
    }

    if (modal_ != ModalKind::None) {
        handle_modal_input(raw_frame, vx, vy, lmb_clicked, input, backend);
        return;
    }

    const std::vector<MenuItemView> items = build_tab_items(input);
    const std::size_t n_items = items.size();
    if (selected_row_ >= n_items && n_items > 0u) {
        selected_row_ = n_items - 1u;
    }
    const std::size_t max_scroll_bound = (n_items > kVisibleRows) ? (n_items - kVisibleRows) : 0u;
    if (scroll_offset_ > max_scroll_bound) {
        scroll_offset_ = max_scroll_bound;
    }

    // Tab switching via PagePrev / PageNext
    if (input.was_action_pressed(StdAction::PagePrev)) {
        const std::size_t prev_tab = (static_cast<std::size_t>(active_tab_) + kTabCount - 1u) % kTabCount;
        set_active_tab(static_cast<MenuTab>(prev_tab));
        emit_sfx(backend, MenuSfx::TabSwitch);
        return;
    }
    if (input.was_action_pressed(StdAction::PageNext)) {
        const std::size_t next_tab = (static_cast<std::size_t>(active_tab_) + 1u) % kTabCount;
        set_active_tab(static_cast<MenuTab>(next_tab));
        emit_sfx(backend, MenuSfx::TabSwitch);
        return;
    }

    // Mouse interaction in menus
    if (settings_.mouse_in_menus && in_ui) {
        if (dragging_slider_ && lmb_down && dragging_row_ < n_items) {
            const float norm = (vx - kWidgetX) / (kWidgetW - 60.0f);
            adjust_item(dragging_row_, 0, true, norm, input, backend);
            return;
        }

        // Hover / click tab bar
        if (vy >= kTabBarY && vy <= (kTabBarY + kTabBarH) && vx >= kPanelX && vx <= (kPanelX + kPanelW)) {
            const float tab_w = kPanelW / static_cast<float>(kTabCount);
            const std::size_t ti = static_cast<std::size_t>(std::clamp((vx - kPanelX) / tab_w, 0.0f, static_cast<float>(kTabCount - 1u)));
            if (lmb_clicked && ti != static_cast<std::size_t>(active_tab_)) {
                set_active_tab(static_cast<MenuTab>(ti));
                emit_sfx(backend, MenuSfx::TabSwitch);
                return;
            }
        }

        // Mouse wheel scroll
        if (std::fabs(raw_frame.mouse_wheel_y) > 0.1f && n_items > kVisibleRows) {
            const int step = (raw_frame.mouse_wheel_y > 0.0f) ? -1 : 1;
            const int max_scroll = static_cast<int>(n_items - kVisibleRows);
            scroll_offset_ = static_cast<std::size_t>(std::clamp(static_cast<int>(scroll_offset_) + step, 0, max_scroll));
        }

        // Hover / click visible rows
        for (std::size_t vr = 0u; vr < kVisibleRows; ++vr) {
            const std::size_t row_idx = scroll_offset_ + vr;
            if (row_idx >= n_items) break;
            const float ry = kListTopY + static_cast<float>(vr) * kRowH;
            if (point_in_rect(vx, vy, kPanelX + 8.0f, ry, kPanelW - 16.0f, kRowH - 2.0f)) {
                cursor.set_shape(CursorShape::Hand);
                if (std::hypot(raw_frame.mouse_dx, raw_frame.mouse_dy) >= 1.0f || lmb_clicked) {
                    selected_row_ = row_idx;
                }
                if (lmb_clicked) {
                    const MenuItemView& it = items[row_idx];
                    if (it.kind == WidgetKind::Slider && vx >= kWidgetX && vx <= (kWidgetX + kWidgetW - 50.0f)) {
                        dragging_slider_ = true;
                        dragging_row_    = row_idx;
                        adjust_item(row_idx, 0, true, (vx - kWidgetX) / (kWidgetW - 60.0f), input, backend);
                    } else if (it.kind == WidgetKind::Stepper && vx >= kWidgetX && vx <= (kWidgetX + 36.0f)) {
                        adjust_item(row_idx, -1, false, 0.0f, input, backend);
                    } else if (it.kind == WidgetKind::Stepper && vx >= (kWidgetX + kWidgetW - 36.0f) && vx <= (kWidgetX + kWidgetW)) {
                        adjust_item(row_idx, 1, false, 0.0f, input, backend);
                    } else {
                        activate_item(row_idx, items, input, backend);
                    }
                    return;
                }
                break;
            }
        }
        if (vy < kListTopY || vy > kListTopY + static_cast<float>(kVisibleRows) * kRowH) {
            cursor.set_shape(CursorShape::Arrow);
        }
    }

    // Keyboard / Gamepad row navigation
    if (n_items > 0u) {
        if (input.was_action_pressed(StdAction::MoveForward) || input.was_action_pressed(StdAction::CameraUp)) {
            selected_row_ = (selected_row_ + n_items - 1u) % n_items;
            if (selected_row_ < scroll_offset_) scroll_offset_ = selected_row_;
            if (selected_row_ >= scroll_offset_ + kVisibleRows) scroll_offset_ = selected_row_ - kVisibleRows + 1u;
            emit_sfx(backend, MenuSfx::Navigate);
        } else if (input.was_action_pressed(StdAction::MoveBack) || input.was_action_pressed(StdAction::CameraDown)) {
            selected_row_ = (selected_row_ + 1u) % n_items;
            if (selected_row_ < scroll_offset_) scroll_offset_ = selected_row_;
            if (selected_row_ >= scroll_offset_ + kVisibleRows) scroll_offset_ = selected_row_ - kVisibleRows + 1u;
            emit_sfx(backend, MenuSfx::Navigate);
        } else if (input.was_action_pressed(StdAction::MoveLeft) || input.was_action_pressed(StdAction::CameraLeft)) {
            adjust_item(selected_row_, -1, false, 0.0f, input, backend);
        } else if (input.was_action_pressed(StdAction::MoveRight) || input.was_action_pressed(StdAction::CameraRight)) {
            adjust_item(selected_row_, 1, false, 0.0f, input, backend);
        } else if (input.was_action_pressed(StdAction::Confirm)) {
            activate_item(selected_row_, items, input, backend);
        } else if (input.was_action_pressed(StdAction::Cancel)) {
            close();
            emit_sfx(backend, MenuSfx::Cancel);
        }
    }
    (void)repeat_timer_;
}

void NativeMenuKit::render(const NativeOptionsBackend& backend,
                           const PcInputKit*           input,
                           const PromptIconsKit*       icons,
                           const CursorKit*            cursor) const {
    if (!open_) return;

    auto rect = [&](float x, float y, float w, float h, uint32_t rgba, NativeUiLayer layer) {
        if (backend.draw_rect != nullptr) backend.draw_rect(backend.user_data, x, y, w, h, rgba, layer);
    };
    auto text = [&](float x, float y, std::string_view str, float scale, uint32_t rgba, NativeUiLayer layer) {
        if (backend.draw_text != nullptr) backend.draw_text(backend.user_data, x, y, str, scale, rgba, layer);
    };

    // Backdrop + main panel
    rect(0.0f, 0.0f, kVirtualWidth, kVirtualHeight, pack_rgba(0x0Au, 0x0Eu, 0x16u, 0xB8u), NativeUiLayer::Backdrop);
    rect(kPanelX, kPanelY, kPanelW, kPanelH, pack_rgba(0x14u, 0x1Bu, 0x29u, 0xE6u), NativeUiLayer::Panel);

    // 6-tab bar
    const float tab_w = kPanelW / static_cast<float>(kTabCount);
    for (std::size_t i = 0u; i < kTabCount; ++i) {
        const bool active = (i == static_cast<std::size_t>(active_tab_));
        const float tx    = kPanelX + static_cast<float>(i) * tab_w;
        rect(tx + 2.0f, kTabBarY, tab_w - 4.0f, kTabBarH,
             active ? pack_rgba(0x2Du, 0x6Cu, 0xE6u) : pack_rgba(0x1Fu, 0x29u, 0x3Du), NativeUiLayer::Widget);
        text(tx + 10.0f, kTabBarY + 5.0f, kTabNames[i], 0.55f,
             active ? pack_rgba(0xFFu, 0xFFu, 0xFFu) : pack_rgba(0xB0u, 0xBCu, 0xD0u), NativeUiLayer::Text);
    }

    // Items
    static const PcInputKit kDefaultInput{};
    const PcInputKit&       eff_input = (input != nullptr) ? *input : kDefaultInput;
    const std::vector<MenuItemView> items = build_tab_items(eff_input);

    for (std::size_t vr = 0u; vr < kVisibleRows; ++vr) {
        const std::size_t idx = scroll_offset_ + vr;
        if (idx >= items.size()) break;
        const MenuItemView& item = items[idx];
        const bool sel = (idx == selected_row_);
        const float ry = kListTopY + static_cast<float>(vr) * kRowH;

        rect(kPanelX + 10.0f, ry, kPanelW - 20.0f, kRowH - 3.0f,
             sel ? pack_rgba(0x23u, 0x38u, 0x5Cu) : pack_rgba(0x19u, 0x22u, 0x34u, 0xCCu), NativeUiLayer::Widget);
        text(kPanelX + 20.0f, ry + 5.0f, item.label, 0.58f,
             sel ? pack_rgba(0xFFu, 0xFFu, 0xFFu) : pack_rgba(0xD0u, 0xD8u, 0xE8u), NativeUiLayer::Text);

        if (item.kind == WidgetKind::Slider) {
            rect(kWidgetX, ry + 9.0f, kWidgetW - 60.0f, 10.0f, pack_rgba(0x0Eu, 0x14u, 0x20u), NativeUiLayer::Widget);
            rect(kWidgetX, ry + 9.0f, (kWidgetW - 60.0f) * item.slider_norm, 10.0f, pack_rgba(0x47u, 0xA0u, 0xFFu), NativeUiLayer::Widget);
            text(kWidgetX + kWidgetW - 52.0f, ry + 5.0f, item.value_text, 0.55f, pack_rgba(0xFFu, 0xFFu, 0xFFu), NativeUiLayer::Text);
        } else if (item.kind == WidgetKind::Stepper) {
            text(kWidgetX + 4.0f, ry + 5.0f, "<", 0.58f, pack_rgba(0x8Fu, 0xB8u, 0xFFu), NativeUiLayer::Text);
            text(kWidgetX + 30.0f, ry + 5.0f, item.value_text, 0.58f, pack_rgba(0xFFu, 0xFFu, 0xFFu), NativeUiLayer::Text);
            text(kWidgetX + kWidgetW - 20.0f, ry + 5.0f, ">", 0.58f, pack_rgba(0x8Fu, 0xB8u, 0xFFu), NativeUiLayer::Text);
        } else {
            text(kWidgetX + 12.0f, ry + 5.0f, item.value_text, 0.58f, pack_rgba(0x9Eu, 0xE6u, 0xFFu), NativeUiLayer::Text);
        }
    }

    // Subtle scrollbar track + thumb when list exceeds visible rows
    if (items.size() > kVisibleRows) {
        const float track_x = kPanelX + kPanelW - 7.0f;
        const float track_y = kListTopY;
        const float track_h = static_cast<float>(kVisibleRows) * kRowH - 3.0f;
        const float thumb_h = std::max(18.0f, track_h * (static_cast<float>(kVisibleRows) / static_cast<float>(items.size())));
        const float max_off = static_cast<float>(items.size() - kVisibleRows);
        const float frac    = (max_off > 0.0f) ? (static_cast<float>(scroll_offset_) / max_off) : 0.0f;
        const float thumb_y = track_y + frac * (track_h - thumb_h);
        rect(track_x, track_y, 4.0f, track_h, pack_rgba(0x0Eu, 0x14u, 0x20u), NativeUiLayer::Widget);
        rect(track_x, thumb_y, 4.0f, thumb_h, pack_rgba(0x47u, 0xA0u, 0xFFu), NativeUiLayer::Widget);
    }

    // Footer bar with inline prompt tokens
    rect(kPanelX + 10.0f, 384.0f, kPanelW - 20.0f, 30.0f, pack_rgba(0x0Eu, 0x14u, 0x20u), NativeUiLayer::Widget);
    text(kPanelX + 20.0f, 388.0f,
         "[BTN:Confirm] Select   [BTN:Cancel] Close   [BTN:PagePrev]/[BTN:PageNext] Tab",
         0.52f, pack_rgba(0xC8u, 0xD4u, 0xE8u), NativeUiLayer::Text);

    // Active modals
    if (modal_ == ModalKind::CaptureBind) {
        rect(140.0f, 150.0f, 360.0f, 130.0f, pack_rgba(0x12u, 0x19u, 0x26u, 0xF5u), NativeUiLayer::Modal);
        text(165.0f, 175.0f, "Press any Key or Gamepad Button...", 0.65f, pack_rgba(0xFFu, 0xFFu, 0xFFu), NativeUiLayer::Modal);
        text(195.0f, 220.0f, "Press [ESC] to Cancel", 0.55f, pack_rgba(0xB0u, 0xC0u, 0xD8u), NativeUiLayer::Modal);
    } else if (modal_ == ModalKind::ConfirmQuit) {
        rect(150.0f, 145.0f, 340.0f, 145.0f, pack_rgba(0x12u, 0x19u, 0x26u, 0xF5u), NativeUiLayer::Modal);
        text(200.0f, 172.0f, "Quit to Desktop?", 0.72f, pack_rgba(0xFFu, 0xFFu, 0xFFu), NativeUiLayer::Modal);
        rect(185.0f, 240.0f, 120.0f, 34.0f,
             (quit_modal_choice_ == 0) ? pack_rgba(0xB8u, 0x32u, 0x32u) : pack_rgba(0x28u, 0x32u, 0x44u), NativeUiLayer::Modal);
        text(205.0f, 247.0f, "Confirm", 0.58f, pack_rgba(0xFFu, 0xFFu, 0xFFu), NativeUiLayer::Modal);
        rect(335.0f, 240.0f, 120.0f, 34.0f,
             (quit_modal_choice_ == 1) ? pack_rgba(0x2Du, 0x6Cu, 0xE6u) : pack_rgba(0x28u, 0x32u, 0x44u), NativeUiLayer::Modal);
        text(360.0f, 247.0f, "Cancel", 0.58f, pack_rgba(0xFFu, 0xFFu, 0xFFu), NativeUiLayer::Modal);
    }

    // Hardware-synced custom cursor quad on top
    if (cursor != nullptr && backend.draw_uv_quad != nullptr) {
        const CursorQuad cq = cursor->build_quad(1.0f);
        if (cq.visible) {
            backend.draw_uv_quad(backend.user_data, AtlasKind::Cursor,
                                 cq.x0, cq.y0, cq.x1 - cq.x0, cq.y1 - cq.y0,
                                 cq.u0, cq.v0, cq.u1, cq.v1, pack_rgba(0xFFu, 0xFFu, 0xFFu), NativeUiLayer::Cursor);
        }
    }
    (void)icons;
}

std::string NativeMenuKit::serialize_ini(const PortSettings& s, const PcInputKit& input) {
    std::ostringstream oss;
    oss << "[Display]\n"
        << "window_width=" << s.window_width << "\n"
        << "window_height=" << s.window_height << "\n"
        << "fullscreen=" << (s.fullscreen ? 1 : 0) << "\n"
        << "vsync=" << (s.vsync ? 1 : 0) << "\n"
        << "show_fps=" << (s.show_fps ? 1 : 0) << "\n\n"
        << "[Graphics]\n"
        << "upscale_factor=" << s.upscale_factor << "\n"
        << "hd_textures=" << (s.hd_textures ? 1 : 0) << "\n"
        << "anisotropy=" << s.anisotropy << "\n"
        << "widescreen_mode=" << static_cast<int>(s.widescreen_mode) << "\n"
        << "hdr_mode=" << static_cast<int>(s.hdr_mode) << "\n"
        << "paper_white_nits=" << s.paper_white_nits << "\n"
        << "peak_nits=" << s.peak_nits << "\n"
        << "smooth_motion=" << static_cast<int>(s.smooth_motion) << "\n"
        << "safe_ui_4_3=" << (s.safe_ui_4_3 ? 1 : 0) << "\n\n"
        << "[PostFX]\n"
        << "preset=" << ps2::host::postfx_preset_name(s.postfx_preset) << "\n"
        << "gtao_enabled=" << (s.gtao_enabled ? 1 : 0) << "\n"
        << "gtao_intensity=" << s.gtao_intensity << "\n"
        << "gtao_radius=" << s.gtao_radius << "\n"
        << "gtao_multi_bounce=" << (s.gtao_multi_bounce ? 1 : 0) << "\n"
        << "ssgi_enabled=" << (s.ssgi_enabled ? 1 : 0) << "\n"
        << "ssgi_intensity=" << s.ssgi_intensity << "\n"
        << "ssgi_radius=" << s.ssgi_radius << "\n"
        << "ssgi_bounce_saturation=" << s.ssgi_bounce_saturation << "\n"
        << "ssgi_ambient_boost=" << s.ssgi_ambient_boost << "\n"
        << "pcss_enabled=" << (s.pcss_enabled ? 1 : 0) << "\n"
        << "pcss_intensity=" << s.pcss_intensity << "\n"
        << "pcss_light_size=" << s.pcss_light_size << "\n"
        << "pcss_max_radius=" << s.pcss_max_radius << "\n"
        << "light_dir_x=" << s.pcss_light_dir[0] << "\n"
        << "light_dir_y=" << s.pcss_light_dir[1] << "\n"
        << "light_dir_z=" << s.pcss_light_dir[2] << "\n"
        << "volumetric_fog_enabled=" << (s.volumetric_fog_enabled ? 1 : 0) << "\n"
        << "fog_density=" << s.fog_density << "\n"
        << "fog_height_falloff=" << s.fog_height_falloff << "\n"
        << "fog_anisotropy_g=" << s.fog_anisotropy_g << "\n"
        << "fog_shaft_intensity=" << s.fog_shaft_intensity << "\n"
        << "fog_color_r=" << s.fog_color_rgb[0] << "\n"
        << "fog_color_g=" << s.fog_color_rgb[1] << "\n"
        << "fog_color_b=" << s.fog_color_rgb[2] << "\n"
        << "bloom_enabled=" << (s.bloom_enabled ? 1 : 0) << "\n"
        << "bloom_intensity=" << s.bloom_intensity << "\n"
        << "bloom_threshold=" << s.bloom_threshold << "\n"
        << "bloom_soft_knee=" << s.bloom_soft_knee << "\n"
        << "dlaa_enabled=" << (s.dlaa_enabled ? 1 : 0) << "\n"
        << "dlaa_temporal_weight=" << s.dlaa_temporal_weight << "\n"
        << "dlaa_rcas_sharpness=" << s.dlaa_rcas_sharpness << "\n"
        << "depth_near=" << s.depth_near << "\n"
        << "depth_far=" << s.depth_far << "\n"
        << "depth_fov_y_deg=" << s.depth_fov_y_deg << "\n"
        << "auto_2d_depth_bypass=" << (s.auto_2d_depth_bypass ? 1 : 0) << "\n"
        << "ssr_enabled=" << (s.ssr_enabled ? 1 : 0) << "\n"
        << "ssr_intensity=" << s.ssr_intensity << "\n"
        << "ssr_max_roughness=" << s.ssr_max_roughness << "\n"
        << "auto_exposure_enabled=" << (s.auto_exposure_enabled ? 1 : 0) << "\n"
        << "auto_exposure_key=" << s.auto_exposure_key << "\n"
        << "auto_exposure_speed=" << s.auto_exposure_speed << "\n"
        << "auto_vu1_light_probe=" << (s.auto_vu1_light_probe ? 1 : 0) << "\n\n"
        << "[Audio]\n"
        << "master_vol=" << s.master_vol << "\n"
        << "music_vol=" << s.music_vol << "\n"
        << "sfx_vol=" << s.sfx_vol << "\n"
        << "voice_vol=" << s.voice_vol << "\n"
        << "fmv_vol=" << s.fmv_vol << "\n"
        << "mute_bg=" << (s.mute_bg ? 1 : 0) << "\n"
        << "spu2_hifi_sinc=" << (s.spu2_hifi_sinc ? 1 : 0) << "\n"
        << "headphone_binaural=" << (s.headphone_binaural ? 1 : 0) << "\n"
        << "binaural_strength=" << s.binaural_strength << "\n\n"
        << "[Controls]\n"
        << "camera_mode=" << static_cast<int>(s.camera_mode) << "\n"
        << "mouse_sensitivity=" << s.mouse_sensitivity << "\n"
        << "invert_y=" << (s.invert_y ? 1 : 0) << "\n"
        << "invert_x=" << (s.invert_x ? 1 : 0) << "\n"
        << "deadzone_pct=" << s.deadzone_pct << "\n"
        << "prompt_device=" << static_cast<int>(s.prompt_device) << "\n"
        << "vibration=" << (s.vibration ? 1 : 0) << "\n"
        << "mouse_in_menus=" << (s.mouse_in_menus ? 1 : 0) << "\n\n"
        << "[System]\n"
        << "language_code=" << s.language_code << "\n"
        << "cursor_auto_hide_sec=" << s.cursor_auto_hide_sec << "\n"
        << "quick_save_slot=" << s.quick_save_slot << "\n\n"
        << "[Binds]\n";

    for (ActionId id : input.registered_actions()) {
        const ActionDescriptor* d = input.find_descriptor(id);
        if (d == nullptr) continue;
        const ActionBindings b = input.get_bindings(id);
        oss << d->name << "="
            << PcInputKit::serialize_binding(b.primary) << ","
            << PcInputKit::serialize_binding(b.alt) << ","
            << PcInputKit::serialize_binding(b.gamepad) << "\n";
    }
    return oss.str();
}

bool NativeMenuKit::deserialize_ini(std::string_view ini, PortSettings& s, PcInputKit& input) {
    std::string section;
    std::size_t pos = 0u;
    bool has_postfx_preset = false;
    ps2::host::PostFxPreset parsed_postfx_preset = ps2::host::PostFxPreset::Off;
    std::vector<std::pair<std::string, std::string>> postfx_overrides;

    while (pos < ini.size()) {
        const std::size_t nl = ini.find('\n', pos);
        std::string_view raw = (nl == std::string_view::npos) ? ini.substr(pos) : ini.substr(pos, nl - pos);
        pos = (nl == std::string_view::npos) ? ini.size() : (nl + 1u);

        const std::string line = trim_sv(raw);
        if (line.empty() || line[0] == ';' || line[0] == '#') continue;
        if (line.front() == '[' && line.back() == ']') {
            section = line.substr(1u, line.size() - 2u);
            continue;
        }
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = trim_sv(std::string_view(line).substr(0u, eq));
        const std::string val = trim_sv(std::string_view(line).substr(eq + 1u));

        auto as_int   = [&]() { return std::stoi(val); };
        auto as_u32   = [&]() { return static_cast<uint32_t>(std::stoul(val)); };
        auto as_float = [&]() { return std::stof(val); };
        auto as_bool  = [&]() { return val == "1" || val == "true" || val == "TRUE"; };

        try {
            if (section == "Display") {
                if (key == "window_width")       s.window_width  = as_u32();
                else if (key == "window_height") s.window_height = as_u32();
                else if (key == "fullscreen")    s.fullscreen    = as_bool();
                else if (key == "vsync")         s.vsync         = as_bool();
                else if (key == "show_fps")      s.show_fps      = as_bool();
            } else if (section == "Graphics") {
                if (key == "upscale_factor")        s.upscale_factor   = as_float();
                else if (key == "hd_textures")      s.hd_textures      = as_bool();
                else if (key == "anisotropy")       s.anisotropy       = as_u32();
                else if (key == "widescreen_mode")  s.widescreen_mode  = static_cast<ps2::host::WidescreenMode>(as_int());
                else if (key == "hdr_mode")         s.hdr_mode         = static_cast<ps2::host::HdrOutputMode>(as_int());
                else if (key == "paper_white_nits") s.paper_white_nits = as_float();
                else if (key == "peak_nits")        s.peak_nits        = as_float();
                else if (key == "smooth_motion")    s.smooth_motion    = static_cast<ps2::host::SmoothMotionMode>(as_int());
                else if (key == "safe_ui_4_3")      s.safe_ui_4_3      = as_bool();
                else if (key == "postfx_preset") {
                    ps2::host::PostFxPreset p = ps2::host::PostFxPreset::Off;
                    if (ps2::host::parse_postfx_preset(val, p)) {
                        has_postfx_preset    = true;
                        parsed_postfx_preset = p;
                    }
                }
            } else if (section == "PostFX") {
                if (key == "preset") {
                    ps2::host::PostFxPreset p = ps2::host::PostFxPreset::Off;
                    if (ps2::host::parse_postfx_preset(val, p)) {
                        has_postfx_preset    = true;
                        parsed_postfx_preset = p;
                    }
                } else {
                    postfx_overrides.emplace_back(key, val);
                }
            } else if (section == "Audio") {
                if (key == "master_vol")             s.master_vol         = std::clamp(as_int(), 0, 100);
                else if (key == "music_vol")         s.music_vol          = std::clamp(as_int(), 0, 100);
                else if (key == "sfx_vol")           s.sfx_vol            = std::clamp(as_int(), 0, 100);
                else if (key == "voice_vol")         s.voice_vol          = std::clamp(as_int(), 0, 100);
                else if (key == "fmv_vol")           s.fmv_vol            = std::clamp(as_int(), 0, 100);
                else if (key == "mute_bg")           s.mute_bg            = as_bool();
                else if (key == "spu2_hifi_sinc")    s.spu2_hifi_sinc     = as_bool();
                else if (key == "headphone_binaural") s.headphone_binaural = as_bool();
                else if (key == "binaural_strength") {
                    const float bs = as_float();
                    s.binaural_strength = std::isfinite(bs) ? std::clamp(bs, 0.0f, 0.65f) : 0.18f;
                }
            } else if (section == "Controls") {
                if (key == "camera_mode")            s.camera_mode       = static_cast<CameraMode>(as_int());
                else if (key == "mouse_sensitivity") s.mouse_sensitivity = as_float();
                else if (key == "invert_y")          s.invert_y          = as_bool();
                else if (key == "invert_x")          s.invert_x          = as_bool();
                else if (key == "deadzone_pct")      s.deadzone_pct      = std::clamp(as_int(), 0, 50);
                else if (key == "prompt_device")     s.prompt_device     = static_cast<PromptDevice>(as_int());
                else if (key == "vibration")         s.vibration         = as_bool();
                else if (key == "mouse_in_menus")    s.mouse_in_menus    = as_bool();
            } else if (section == "System") {
                if (key == "language_code")             s.language_code        = val;
                else if (key == "cursor_auto_hide_sec") s.cursor_auto_hide_sec = as_float();
                else if (key == "quick_save_slot")      s.quick_save_slot      = std::clamp(as_int(), 0, 7);
            } else if (section == "Binds") {
                const ActionDescriptor* d = input.find_by_name(key);
                if (d != nullptr) {
                    const std::size_t c1 = val.find(',');
                    const std::size_t c2 = (c1 != std::string::npos) ? val.find(',', c1 + 1u) : std::string::npos;
                    if (c1 != std::string::npos && c2 != std::string::npos) {
                        InputBinding b0{}, b1{}, b2{};
                        if (PcInputKit::parse_binding(trim_sv(std::string_view(val).substr(0u, c1)), b0)) {
                            (void)input.set_binding(d->id, BindingSlot::Primary, b0);
                        }
                        if (PcInputKit::parse_binding(trim_sv(std::string_view(val).substr(c1 + 1u, c2 - c1 - 1u)), b1)) {
                            (void)input.set_binding(d->id, BindingSlot::Alt, b1);
                        }
                        if (PcInputKit::parse_binding(trim_sv(std::string_view(val).substr(c2 + 1u)), b2)) {
                            (void)input.set_binding(d->id, BindingSlot::Gamepad, b2);
                        }
                    }
                }
            }
        } catch (...) {
            // Skip malformed numeric value gracefully without aborting INI load
        }
    }
    // Apply [PostFX] in two phases: preset baseline first (resetting defaults for Custom so prior
    // PortSettings state never leaks), then individual overrides regardless of INI key ordering.
    if (has_postfx_preset) {
        if (parsed_postfx_preset == ps2::host::PostFxPreset::Custom) {
            s.apply_postfx_preset(ps2::host::PostFxPreset::Off);
            s.postfx_preset = ps2::host::PostFxPreset::Custom;
        } else {
            s.apply_postfx_preset(parsed_postfx_preset);
        }
    }
    for (const auto& [key, val] : postfx_overrides) {
        try {
            auto as_float = [&]() { return std::stof(val); };
            auto as_bool  = [&]() { return val == "1" || val == "true" || val == "TRUE"; };
            if (key == "gtao_enabled")                  s.gtao_enabled           = as_bool();
            else if (key == "gtao_intensity")           s.gtao_intensity         = as_float();
            else if (key == "gtao_radius")              s.gtao_radius            = as_float();
            else if (key == "gtao_multi_bounce")        s.gtao_multi_bounce      = as_bool();
            else if (key == "ssgi_enabled")             s.ssgi_enabled           = as_bool();
            else if (key == "ssgi_intensity")           s.ssgi_intensity         = as_float();
            else if (key == "ssgi_radius")              s.ssgi_radius            = as_float();
            else if (key == "ssgi_bounce_saturation")   s.ssgi_bounce_saturation = as_float();
            else if (key == "ssgi_ambient_boost")       s.ssgi_ambient_boost     = as_float();
            else if (key == "pcss_enabled")             s.pcss_enabled           = as_bool();
            else if (key == "pcss_intensity")           s.pcss_intensity         = as_float();
            else if (key == "pcss_light_size")          s.pcss_light_size        = as_float();
            else if (key == "pcss_max_radius")          s.pcss_max_radius        = as_float();
            else if (key == "light_dir_x")              s.pcss_light_dir[0]      = as_float();
            else if (key == "light_dir_y")              s.pcss_light_dir[1]      = as_float();
            else if (key == "light_dir_z")              s.pcss_light_dir[2]      = as_float();
            else if (key == "volumetric_fog_enabled")   s.volumetric_fog_enabled = as_bool();
            else if (key == "fog_density")              s.fog_density            = as_float();
            else if (key == "fog_height_falloff")       s.fog_height_falloff     = as_float();
            else if (key == "fog_anisotropy_g")         s.fog_anisotropy_g       = as_float();
            else if (key == "fog_shaft_intensity")      s.fog_shaft_intensity    = as_float();
            else if (key == "fog_color_r")              s.fog_color_rgb[0]       = as_float();
            else if (key == "fog_color_g")              s.fog_color_rgb[1]       = as_float();
            else if (key == "fog_color_b")              s.fog_color_rgb[2]       = as_float();
            else if (key == "bloom_enabled")            s.bloom_enabled          = as_bool();
            else if (key == "bloom_intensity")          s.bloom_intensity        = as_float();
            else if (key == "bloom_threshold")          s.bloom_threshold        = as_float();
            else if (key == "bloom_soft_knee")          s.bloom_soft_knee        = as_float();
            else if (key == "dlaa_enabled")             s.dlaa_enabled           = as_bool();
            else if (key == "dlaa_temporal_weight")     s.dlaa_temporal_weight   = as_float();
            else if (key == "dlaa_rcas_sharpness")      s.dlaa_rcas_sharpness    = as_float();
            else if (key == "depth_near")               s.depth_near             = as_float();
            else if (key == "depth_far")                s.depth_far              = as_float();
            else if (key == "depth_fov_y_deg")          s.depth_fov_y_deg        = as_float();
            else if (key == "auto_2d_depth_bypass")     s.auto_2d_depth_bypass   = as_bool();
            else if (key == "ssr_enabled")              s.ssr_enabled            = as_bool();
            else if (key == "ssr_intensity")            s.ssr_intensity          = as_float();
            else if (key == "ssr_max_roughness")        s.ssr_max_roughness      = as_float();
            else if (key == "auto_exposure_enabled")    s.auto_exposure_enabled  = as_bool();
            else if (key == "auto_exposure_key")        s.auto_exposure_key      = as_float();
            else if (key == "auto_exposure_speed")      s.auto_exposure_speed    = as_float();
            else if (key == "auto_vu1_light_probe")     s.auto_vu1_light_probe   = as_bool();
        } catch (...) {
            // Skip malformed numeric value gracefully
        }
    }

    // Clamp and sanitize loaded PostFX settings against out-of-range or NaN INI input
    const ps2::host::PostFxConfig clean_pfx = s.to_postfx_config();
    s.postfx_preset          = clean_pfx.preset;
    s.gtao_intensity         = clean_pfx.gtao_intensity;
    s.gtao_radius            = clean_pfx.gtao_radius;
    s.ssgi_intensity         = clean_pfx.ssgi_intensity;
    s.ssgi_radius            = clean_pfx.ssgi_radius;
    s.ssgi_bounce_saturation = clean_pfx.ssgi_bounce_saturation;
    s.ssgi_ambient_boost     = clean_pfx.ssgi_ambient_boost;
    s.pcss_intensity         = clean_pfx.pcss_intensity;
    s.pcss_light_size        = clean_pfx.pcss_light_size;
    s.pcss_max_radius        = clean_pfx.pcss_max_radius;
    s.pcss_light_dir[0]      = clean_pfx.light_dir[0];
    s.pcss_light_dir[1]      = clean_pfx.light_dir[1];
    s.pcss_light_dir[2]      = clean_pfx.light_dir[2];
    s.fog_density            = clean_pfx.fog_density;
    s.fog_height_falloff     = clean_pfx.fog_height_falloff;
    s.fog_anisotropy_g       = clean_pfx.fog_anisotropy_g;
    s.fog_shaft_intensity    = clean_pfx.fog_shaft_intensity;
    s.fog_color_rgb[0]       = clean_pfx.fog_color_rgb[0];
    s.fog_color_rgb[1]       = clean_pfx.fog_color_rgb[1];
    s.fog_color_rgb[2]       = clean_pfx.fog_color_rgb[2];
    s.bloom_intensity        = clean_pfx.bloom_intensity;
    s.bloom_threshold        = clean_pfx.bloom_threshold;
    s.bloom_soft_knee        = clean_pfx.bloom_soft_knee;
    s.dlaa_temporal_weight   = clean_pfx.dlaa_temporal_weight;
    s.dlaa_rcas_sharpness    = clean_pfx.dlaa_rcas_sharpness;
    s.depth_near             = clean_pfx.depth_near;
    s.depth_far              = clean_pfx.depth_far;
    s.depth_fov_y_deg        = clean_pfx.depth_fov_y_deg;
    s.ssr_intensity          = clean_pfx.ssr_intensity;
    s.ssr_max_roughness      = clean_pfx.ssr_max_roughness;
    s.auto_exposure_key      = clean_pfx.auto_exposure_key;
    s.auto_exposure_speed    = clean_pfx.auto_exposure_speed;
    if (!std::isfinite(s.binaural_strength)) s.binaural_strength = 0.18f;
    s.binaural_strength      = std::clamp(s.binaural_strength, 0.0f, 0.65f);
    input.set_deadzone_pct(s.deadzone_pct);
    return true;
}

bool NativeMenuKit::save_ini(const std::string& path, const PortSettings& settings, const PcInputKit& input) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    const std::string text = serialize_ini(settings, input);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    return ofs.good();
}

bool NativeMenuKit::load_ini(const std::string& path, PortSettings& settings, PcInputKit& input) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return deserialize_ini(oss.str(), settings, input);
}

void NativeMenuKit::sync_to_host_cli(const PortSettings& s, ps2::host::HostCliOptions& cli) noexcept {
    cli.upscale          = s.upscale_factor;
    cli.widescreen       = s.widescreen_mode;
    switch (s.widescreen_mode) {
        case ps2::host::WidescreenMode::Aspect4_3:  cli.widescreen_aspect = 4.0f / 3.0f;  break;
        case ps2::host::WidescreenMode::Aspect16_9: cli.widescreen_aspect = 16.0f / 9.0f; break;
        case ps2::host::WidescreenMode::Aspect21_9: cli.widescreen_aspect = 21.0f / 9.0f; break;
        case ps2::host::WidescreenMode::Custom:     break;
    }
    cli.hdr              = s.hdr_mode;
    cli.paper_white_nits = s.paper_white_nits;
    cli.peak_nits        = s.peak_nits;
    cli.smooth_motion    = s.smooth_motion;
    cli.postfx_preset    = s.postfx_preset;
}

void NativeMenuKit::sync_to_spu2(const PortSettings& s, ps2::iop::Spu2Avx2& spu2) noexcept {
    spu2.set_bus_gain(ps2::iop::Spu2AudioBus::Master,  static_cast<float>(std::clamp(s.master_vol, 0, 100)) * 0.01f);
    spu2.set_bus_gain(ps2::iop::Spu2AudioBus::Music,   static_cast<float>(std::clamp(s.music_vol, 0, 100)) * 0.01f);
    spu2.set_bus_gain(ps2::iop::Spu2AudioBus::Effects, static_cast<float>(std::clamp(s.sfx_vol, 0, 100)) * 0.01f);
    spu2.set_bus_gain(ps2::iop::Spu2AudioBus::Voice,   static_cast<float>(std::clamp(s.voice_vol, 0, 100)) * 0.01f);
    spu2.set_interp_mode(s.spu2_hifi_sinc ? ps2::iop::Spu2InterpMode::HiFiPolyphaseSinc
                                          : ps2::iop::Spu2InterpMode::Ps2Gaussian);
    spu2.set_binaural_crossfeed(s.headphone_binaural, s.binaural_strength);
}

void NativeMenuKit::sync_to_vm_runtime(const PortSettings& s, ps2::host::Ps2VmRuntime& vm) noexcept {
    sync_to_spu2(s, vm.iop().spu2());
    vm.sync_audio_and_postfx_settings(s.to_postfx_config(),
                                      s.spu2_hifi_sinc,
                                      s.headphone_binaural,
                                      s.binaural_strength);
#if PS2_HAS_VULKAN_HEADERS
    if (vm.is_vulkan_initialized() && vm.frame_graph().is_initialized()) {
        sync_to_frame_graph(s, vm.frame_graph());
    }
#endif
}

#if PS2_HAS_VULKAN_HEADERS
void NativeMenuKit::sync_to_frame_graph(const PortSettings& s, ps2::host::VkFrameGraph& fg) noexcept {
    float aspect = 4.0f / 3.0f;
    if (s.widescreen_mode == ps2::host::WidescreenMode::Aspect16_9)      aspect = 16.0f / 9.0f;
    else if (s.widescreen_mode == ps2::host::WidescreenMode::Aspect21_9) aspect = 21.0f / 9.0f;
    fg.set_runtime_options(s.hdr_mode, s.paper_white_nits, s.peak_nits,
                           s.smooth_motion, s.widescreen_mode, aspect);
    fg.set_postfx_config(s.to_postfx_config());
}
#endif

} // namespace ps2::sdk
