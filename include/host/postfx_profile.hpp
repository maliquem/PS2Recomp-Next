// include/host/postfx_profile.hpp
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace ps2::host {

enum class PostFxPreset : uint8_t {
    Off                = 0,
    AuthenticPlus      = 1,
    DungeonAtmospheric = 2,
    OutdoorCinematic   = 3,
    UltraNextGen       = 4,
    Custom             = 5,
};

inline constexpr uint32_t kPostFxPresetCount = 6u;

struct PostFxConfig {
    PostFxPreset preset = PostFxPreset::Off;

    // 1) Horizon-Based Ground-Truth Ambient Occlusion (GTAO)
    bool  gtao_enabled      = false;
    float gtao_intensity    = 0.85f; // [0.0 .. 2.0]
    float gtao_radius       = 0.85f; // [0.1 .. 4.0]
    bool  gtao_multi_bounce = true;  // Jimenez multi-bounce colored AO

    // 2) Screen-Space Global Illumination & Indirect Light (SSGI)
    bool  ssgi_enabled           = false;
    float ssgi_intensity         = 0.70f; // [0.0 .. 2.0]
    float ssgi_radius            = 2.20f; // [0.25 .. 8.0]
    float ssgi_bounce_saturation = 1.15f; // [0.0 .. 2.0]
    float ssgi_ambient_boost     = 0.08f; // [0.0 .. 0.5]

    // 3) Screen-Space PCSS Contact-Hardening Soft Shadows
    bool  pcss_enabled    = false;
    float pcss_intensity  = 0.65f; // [0.0 .. 1.0]
    float pcss_light_size = 0.08f; // [0.01 .. 0.5]
    float pcss_max_radius = 10.0f; // [1.0 .. 24.0]
    float light_dir[3]    = {0.42f, 0.82f, 0.39f};

    // 4) Volumetric Fog & Light Shafts (Beer-Lambert + Henyey-Greenstein)
    bool  volumetric_fog_enabled = false;
    float fog_density            = 0.025f; // [0.0 .. 0.5]
    float fog_height_falloff     = 0.35f;  // [0.0 .. 4.0]
    float fog_anisotropy_g       = 0.62f;  // [-0.85 .. 0.92]
    float fog_shaft_intensity    = 0.45f;  // [0.0 .. 2.0]
    float fog_color_rgb[3]       = {0.58f, 0.66f, 0.78f};

    // 5) 5-Mip Physical HDR Bloom (Jimenez 13-tap Downsample + Karis + 3x3 Tent Upsample)
    bool  bloom_enabled   = false;
    float bloom_intensity = 0.22f; // [0.0 .. 1.5]
    float bloom_threshold = 0.85f; // [0.0 .. 4.0]
    float bloom_soft_knee = 0.45f; // [0.0 .. 1.0]

    // 6) Andreev Short/Long-Edge Directional DLAA + Motion-Compensated YCoCg TAA + RCAS
    bool  dlaa_enabled         = false;
    float dlaa_temporal_weight = 0.85f; // [0.0 .. 0.96]
    float dlaa_rcas_sharpness  = 0.35f; // [0.0 .. 1.0]

    // 7) Half-Res Rough Screen-Space Reflections (SSR)
    bool  ssr_enabled       = false;
    float ssr_intensity     = 0.45f; // [0.0 .. 1.5]
    float ssr_max_roughness = 0.55f; // [0.05 .. 1.0]

    // 8) GPU Temporal Log-Luminance Auto-Exposure HDR
    bool  auto_exposure_enabled = false;
    float auto_exposure_key     = 0.18f; // [0.05 .. 0.60]
    float auto_exposure_speed   = 2.5f;  // [0.25 .. 10.0]

    // 9) Automatic VU1 Constant-Upload Directional Light Probe
    bool  auto_vu1_light_probe  = false;

    // Depth Linearization Calibration (PS2 GS 24-bit D32_SFLOAT)
    float depth_near      = 0.15f;  // [0.01 .. 10.0]
    float depth_far       = 250.0f; // [depth_near + 1.0 .. 10000.0]
    float depth_fov_y_deg = 58.0f;  // [20.0 .. 120.0]

    // Automatic flat-2D / menu / title-screen depth bypass
    bool auto_2d_depth_bypass = true;

    [[nodiscard]] constexpr bool any_active() const noexcept {
        return gtao_enabled || ssgi_enabled || pcss_enabled ||
               volumetric_fog_enabled || bloom_enabled || dlaa_enabled ||
               ssr_enabled || auto_exposure_enabled;
    }

    [[nodiscard]] constexpr bool needs_depth_passes() const noexcept {
        return gtao_enabled || ssgi_enabled || pcss_enabled || volumetric_fog_enabled || ssr_enabled;
    }
};

namespace detail {

[[nodiscard]] inline float sanitize_float(float v, float lo, float hi, float fallback) noexcept {
    if (!std::isfinite(v)) {
        return std::clamp(fallback, lo, hi);
    }
    return std::clamp(v, lo, hi);
}

[[nodiscard]] constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

} // namespace detail

[[nodiscard]] inline PostFxConfig sanitize_postfx_config(PostFxConfig cfg) noexcept {
    const uint8_t raw_preset = static_cast<uint8_t>(cfg.preset);
    if (raw_preset >= kPostFxPresetCount) {
        cfg.preset = PostFxPreset::Off;
    }

    cfg.gtao_intensity = detail::sanitize_float(cfg.gtao_intensity, 0.0f, 2.0f, 0.85f);
    cfg.gtao_radius    = detail::sanitize_float(cfg.gtao_radius, 0.10f, 4.0f, 0.85f);

    cfg.ssgi_intensity         = detail::sanitize_float(cfg.ssgi_intensity, 0.0f, 2.0f, 0.70f);
    cfg.ssgi_radius            = detail::sanitize_float(cfg.ssgi_radius, 0.25f, 8.0f, 2.20f);
    cfg.ssgi_bounce_saturation = detail::sanitize_float(cfg.ssgi_bounce_saturation, 0.0f, 2.0f, 1.15f);
    cfg.ssgi_ambient_boost     = detail::sanitize_float(cfg.ssgi_ambient_boost, 0.0f, 0.50f, 0.08f);

    cfg.pcss_intensity  = detail::sanitize_float(cfg.pcss_intensity, 0.0f, 1.0f, 0.65f);
    cfg.pcss_light_size = detail::sanitize_float(cfg.pcss_light_size, 0.01f, 0.50f, 0.08f);
    cfg.pcss_max_radius = detail::sanitize_float(cfg.pcss_max_radius, 1.0f, 24.0f, 10.0f);

    float lx = std::isfinite(cfg.light_dir[0]) ? cfg.light_dir[0] : 0.42f;
    float ly = std::isfinite(cfg.light_dir[1]) ? cfg.light_dir[1] : 0.82f;
    float lz = std::isfinite(cfg.light_dir[2]) ? cfg.light_dir[2] : 0.39f;
    const float l_len = std::sqrt(lx * lx + ly * ly + lz * lz);
    if (!std::isfinite(l_len) || l_len < 1e-4f) {
        lx = 0.42f;
        ly = 0.82f;
        lz = 0.39f;
        const float def_len = std::sqrt(lx * lx + ly * ly + lz * lz);
        cfg.light_dir[0] = lx / def_len;
        cfg.light_dir[1] = ly / def_len;
        cfg.light_dir[2] = lz / def_len;
    } else {
        cfg.light_dir[0] = lx / l_len;
        cfg.light_dir[1] = ly / l_len;
        cfg.light_dir[2] = lz / l_len;
    }

    cfg.fog_density         = detail::sanitize_float(cfg.fog_density, 0.0f, 0.50f, 0.025f);
    cfg.fog_height_falloff  = detail::sanitize_float(cfg.fog_height_falloff, 0.0f, 4.0f, 0.35f);
    cfg.fog_anisotropy_g    = detail::sanitize_float(cfg.fog_anisotropy_g, -0.85f, 0.92f, 0.62f);
    cfg.fog_shaft_intensity = detail::sanitize_float(cfg.fog_shaft_intensity, 0.0f, 2.0f, 0.45f);
    cfg.fog_color_rgb[0]    = detail::sanitize_float(cfg.fog_color_rgb[0], 0.0f, 4.0f, 0.58f);
    cfg.fog_color_rgb[1]    = detail::sanitize_float(cfg.fog_color_rgb[1], 0.0f, 4.0f, 0.66f);
    cfg.fog_color_rgb[2]    = detail::sanitize_float(cfg.fog_color_rgb[2], 0.0f, 4.0f, 0.78f);

    cfg.bloom_intensity = detail::sanitize_float(cfg.bloom_intensity, 0.0f, 1.5f, 0.22f);
    cfg.bloom_threshold = detail::sanitize_float(cfg.bloom_threshold, 0.0f, 4.0f, 0.85f);
    cfg.bloom_soft_knee = detail::sanitize_float(cfg.bloom_soft_knee, 0.0f, 1.0f, 0.45f);

    cfg.dlaa_temporal_weight = detail::sanitize_float(cfg.dlaa_temporal_weight, 0.0f, 0.96f, 0.85f);
    cfg.dlaa_rcas_sharpness  = detail::sanitize_float(cfg.dlaa_rcas_sharpness, 0.0f, 1.0f, 0.35f);

    cfg.ssr_intensity         = detail::sanitize_float(cfg.ssr_intensity, 0.0f, 1.50f, 0.45f);
    cfg.ssr_max_roughness     = detail::sanitize_float(cfg.ssr_max_roughness, 0.05f, 1.0f, 0.55f);
    cfg.auto_exposure_key     = detail::sanitize_float(cfg.auto_exposure_key, 0.05f, 0.60f, 0.18f);
    cfg.auto_exposure_speed   = detail::sanitize_float(cfg.auto_exposure_speed, 0.25f, 10.0f, 2.5f);

    cfg.depth_near      = detail::sanitize_float(cfg.depth_near, 0.01f, 10.0f, 0.15f);
    cfg.depth_far       = detail::sanitize_float(cfg.depth_far, cfg.depth_near + 1.0f, 10000.0f, 250.0f);
    cfg.depth_fov_y_deg = detail::sanitize_float(cfg.depth_fov_y_deg, 20.0f, 120.0f, 58.0f);

    return cfg;
}

[[nodiscard]] inline PostFxConfig make_postfx_preset(PostFxPreset preset) noexcept {
    PostFxConfig cfg{};
    cfg.preset               = preset;
    cfg.auto_2d_depth_bypass = true;

    switch (preset) {
        case PostFxPreset::Off:
            break;

        case PostFxPreset::AuthenticPlus:
            cfg.gtao_enabled         = true;
            cfg.gtao_intensity       = 0.55f;
            cfg.gtao_radius          = 0.65f;
            cfg.gtao_multi_bounce    = true;
            cfg.bloom_enabled        = true;
            cfg.bloom_intensity      = 0.14f;
            cfg.bloom_threshold      = 0.92f;
            cfg.bloom_soft_knee      = 0.40f;
            cfg.dlaa_enabled         = true;
            cfg.dlaa_temporal_weight = 0.82f;
            cfg.dlaa_rcas_sharpness  = 0.28f;
            break;

        case PostFxPreset::DungeonAtmospheric:
            cfg.gtao_enabled           = true;
            cfg.gtao_intensity         = 1.05f;
            cfg.gtao_radius            = 0.95f;
            cfg.gtao_multi_bounce      = true;
            cfg.ssgi_enabled           = true;
            cfg.ssgi_intensity         = 0.80f;
            cfg.ssgi_radius            = 2.40f;
            cfg.ssgi_bounce_saturation = 1.20f;
            cfg.ssgi_ambient_boost     = 0.06f;
            cfg.pcss_enabled           = true;
            cfg.pcss_intensity         = 0.72f;
            cfg.pcss_light_size        = 0.09f;
            cfg.pcss_max_radius        = 12.0f;
            cfg.light_dir[0]           = 0.32f;
            cfg.light_dir[1]           = 0.86f;
            cfg.light_dir[2]           = 0.40f;
            cfg.volumetric_fog_enabled = true;
            cfg.fog_density            = 0.045f;
            cfg.fog_height_falloff     = 0.55f;
            cfg.fog_anisotropy_g       = 0.68f;
            cfg.fog_shaft_intensity    = 0.65f;
            cfg.fog_color_rgb[0]       = 0.44f;
            cfg.fog_color_rgb[1]       = 0.50f;
            cfg.fog_color_rgb[2]       = 0.62f;
            cfg.bloom_enabled          = true;
            cfg.bloom_intensity        = 0.28f;
            cfg.bloom_threshold        = 0.80f;
            cfg.bloom_soft_knee        = 0.50f;
            cfg.dlaa_enabled           = true;
            cfg.dlaa_temporal_weight   = 0.85f;
            cfg.dlaa_rcas_sharpness    = 0.35f;
            cfg.ssr_enabled            = true;
            cfg.ssr_intensity          = 0.35f;
            cfg.ssr_max_roughness      = 0.50f;
            cfg.auto_exposure_enabled  = true;
            cfg.auto_exposure_key      = 0.18f;
            cfg.auto_exposure_speed    = 2.0f;
            break;

        case PostFxPreset::OutdoorCinematic:
            cfg.gtao_enabled           = true;
            cfg.gtao_intensity         = 0.75f;
            cfg.gtao_radius            = 1.10f;
            cfg.gtao_multi_bounce      = true;
            cfg.ssgi_enabled           = true;
            cfg.ssgi_intensity         = 0.65f;
            cfg.ssgi_radius            = 3.00f;
            cfg.ssgi_bounce_saturation = 1.15f;
            cfg.ssgi_ambient_boost     = 0.12f;
            cfg.pcss_enabled           = true;
            cfg.pcss_intensity         = 0.68f;
            cfg.pcss_light_size        = 0.06f;
            cfg.pcss_max_radius        = 10.0f;
            cfg.light_dir[0]           = 0.55f;
            cfg.light_dir[1]           = 0.76f;
            cfg.light_dir[2]           = 0.35f;
            cfg.volumetric_fog_enabled = true;
            cfg.fog_density            = 0.018f;
            cfg.fog_height_falloff     = 0.25f;
            cfg.fog_anisotropy_g       = 0.74f;
            cfg.fog_shaft_intensity    = 0.55f;
            cfg.fog_color_rgb[0]       = 0.68f;
            cfg.fog_color_rgb[1]       = 0.76f;
            cfg.fog_color_rgb[2]       = 0.88f;
            cfg.bloom_enabled          = true;
            cfg.bloom_intensity        = 0.24f;
            cfg.bloom_threshold        = 0.88f;
            cfg.bloom_soft_knee        = 0.45f;
            cfg.dlaa_enabled           = true;
            cfg.dlaa_temporal_weight   = 0.86f;
            cfg.dlaa_rcas_sharpness    = 0.32f;
            cfg.ssr_enabled            = true;
            cfg.ssr_intensity          = 0.40f;
            cfg.ssr_max_roughness      = 0.55f;
            cfg.auto_exposure_enabled  = true;
            cfg.auto_exposure_key      = 0.20f;
            cfg.auto_exposure_speed    = 2.5f;
            break;

        case PostFxPreset::UltraNextGen:
            cfg.gtao_enabled           = true;
            cfg.gtao_intensity         = 1.15f;
            cfg.gtao_radius            = 1.05f;
            cfg.gtao_multi_bounce      = true;
            cfg.ssgi_enabled           = true;
            cfg.ssgi_intensity         = 1.00f;
            cfg.ssgi_radius            = 3.20f;
            cfg.ssgi_bounce_saturation = 1.25f;
            cfg.ssgi_ambient_boost     = 0.10f;
            cfg.pcss_enabled           = true;
            cfg.pcss_intensity         = 0.78f;
            cfg.pcss_light_size        = 0.08f;
            cfg.pcss_max_radius        = 14.0f;
            cfg.light_dir[0]           = 0.42f;
            cfg.light_dir[1]           = 0.82f;
            cfg.light_dir[2]           = 0.39f;
            cfg.volumetric_fog_enabled = true;
            cfg.fog_density            = 0.030f;
            cfg.fog_height_falloff     = 0.40f;
            cfg.fog_anisotropy_g       = 0.70f;
            cfg.fog_shaft_intensity    = 0.70f;
            cfg.fog_color_rgb[0]       = 0.58f;
            cfg.fog_color_rgb[1]       = 0.68f;
            cfg.fog_color_rgb[2]       = 0.82f;
            cfg.bloom_enabled          = true;
            cfg.bloom_intensity        = 0.30f;
            cfg.bloom_threshold        = 0.82f;
            cfg.bloom_soft_knee        = 0.50f;
            cfg.dlaa_enabled           = true;
            cfg.dlaa_temporal_weight   = 0.88f;
            cfg.dlaa_rcas_sharpness    = 0.40f;
            cfg.ssr_enabled            = true;
            cfg.ssr_intensity          = 0.55f;
            cfg.ssr_max_roughness      = 0.60f;
            cfg.auto_exposure_enabled  = true;
            cfg.auto_exposure_key      = 0.18f;
            cfg.auto_exposure_speed    = 2.5f;
            cfg.auto_vu1_light_probe   = true;
            break;

        case PostFxPreset::Custom:
            cfg = make_postfx_preset(PostFxPreset::AuthenticPlus);
            cfg.preset = PostFxPreset::Custom;
            break;
    }

    return sanitize_postfx_config(cfg);
}

[[nodiscard]] constexpr const char* postfx_preset_name(PostFxPreset preset) noexcept {
    switch (preset) {
        case PostFxPreset::Off:                return "Off";
        case PostFxPreset::AuthenticPlus:      return "AuthenticPlus";
        case PostFxPreset::DungeonAtmospheric: return "DungeonAtmospheric";
        case PostFxPreset::OutdoorCinematic:   return "OutdoorCinematic";
        case PostFxPreset::UltraNextGen:       return "UltraNextGen";
        case PostFxPreset::Custom:             return "Custom";
    }
    return "Off";
}

[[nodiscard]] inline bool parse_postfx_preset(std::string_view text, PostFxPreset& out) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
        text.remove_prefix(1u);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
        text.remove_suffix(1u);
    }
    if (text.empty()) return false;

    using detail::iequals_ascii;
    if (iequals_ascii(text, "off") || iequals_ascii(text, "none") || text == "0") {
        out = PostFxPreset::Off;
        return true;
    }
    if (iequals_ascii(text, "authenticplus") || iequals_ascii(text, "authentic_plus") ||
        iequals_ascii(text, "authentic+") || iequals_ascii(text, "authentic") || text == "1") {
        out = PostFxPreset::AuthenticPlus;
        return true;
    }
    if (iequals_ascii(text, "dungeonatmospheric") || iequals_ascii(text, "dungeon_atmospheric") ||
        iequals_ascii(text, "dungeon") || text == "2") {
        out = PostFxPreset::DungeonAtmospheric;
        return true;
    }
    if (iequals_ascii(text, "outdoorcinematic") || iequals_ascii(text, "outdoor_cinematic") ||
        iequals_ascii(text, "outdoor") || text == "3") {
        out = PostFxPreset::OutdoorCinematic;
        return true;
    }
    if (iequals_ascii(text, "ultranextgen") || iequals_ascii(text, "ultra_next_gen") ||
        iequals_ascii(text, "ultra") || text == "4") {
        out = PostFxPreset::UltraNextGen;
        return true;
    }
    if (iequals_ascii(text, "custom") || text == "5") {
        out = PostFxPreset::Custom;
        return true;
    }
    return false;
}

} // namespace ps2::host
