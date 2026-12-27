// include/sdk/native_menu_kit.hpp
#pragma once

#include "host/postfx_profile.hpp"
#include "host/qa_dump.hpp"
#include "host/vk_frame_graph.hpp"
#include "sdk/cursor_kit.hpp"
#include "sdk/l10n_overlay_kit.hpp"
#include "sdk/pc_input_kit.hpp"
#include "sdk/prompt_icons.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ps2::iop {
class Spu2Avx2;
} // namespace ps2::iop

namespace ps2::host {
class Ps2VmRuntime;
} // namespace ps2::host

namespace ps2::sdk {

enum class MenuTab : uint8_t {
    Display  = 0,
    Graphics = 1,
    Audio    = 2,
    Controls = 3,
    Binds    = 4,
    System   = 5,
    Count    = 6,
};

enum class NativeUiLayer : uint8_t {
    Backdrop = 0,
    Panel    = 1,
    Widget   = 2,
    Text     = 3,
    Modal    = 4,
    Cursor   = 5,
};

enum class AtlasKind : uint8_t {
    FontVwf     = 0,
    PromptIcons = 1,
    Cursor      = 2,
};

enum class MenuSfx : uint8_t {
    Navigate     = 0,
    Confirm      = 1,
    Cancel       = 2,
    Adjust       = 3,
    TabSwitch    = 4,
    BindCaptured = 5,
};

struct PortSettings {
    // Display
    uint32_t window_width  = 1280u;
    uint32_t window_height = 720u;
    bool     fullscreen    = false;
    bool     vsync         = true;
    bool     show_fps      = false;

    // Graphics
    float                      upscale_factor   = 2.0f;
    bool                       hd_textures      = true;
    uint32_t                   anisotropy       = 8u;
    ps2::host::WidescreenMode  widescreen_mode  = ps2::host::WidescreenMode::Aspect16_9;
    ps2::host::HdrOutputMode   hdr_mode         = ps2::host::HdrOutputMode::Sdr;
    float                      paper_white_nits = 200.0f;
    float                      peak_nits        = 1000.0f;
    ps2::host::SmoothMotionMode smooth_motion   = ps2::host::SmoothMotionMode::Off;
    bool                       safe_ui_4_3      = true;

    // Graphics — Universal Post-FX Profile (Phase 8A)
    ps2::host::PostFxPreset postfx_preset          = ps2::host::PostFxPreset::Off;
    bool                    gtao_enabled           = false;
    float                   gtao_intensity         = 0.85f;
    float                   gtao_radius            = 0.85f;
    bool                    gtao_multi_bounce      = true;
    bool                    ssgi_enabled           = false;
    float                   ssgi_intensity         = 0.70f;
    float                   ssgi_radius            = 2.20f;
    float                   ssgi_bounce_saturation = 1.15f;
    float                   ssgi_ambient_boost     = 0.08f;
    bool                    pcss_enabled           = false;
    float                   pcss_intensity         = 0.65f;
    float                   pcss_light_size        = 0.08f;
    float                   pcss_max_radius        = 10.0f;
    float                   pcss_light_dir[3]      = {0.42f, 0.82f, 0.39f};
    bool                    volumetric_fog_enabled = false;
    float                   fog_density            = 0.025f;
    float                   fog_height_falloff     = 0.35f;
    float                   fog_anisotropy_g       = 0.62f;
    float                   fog_shaft_intensity    = 0.45f;
    float                   fog_color_rgb[3]       = {0.58f, 0.66f, 0.78f};
    bool                    bloom_enabled          = false;
    float                   bloom_intensity        = 0.22f;
    float                   bloom_threshold        = 0.85f;
    float                   bloom_soft_knee        = 0.45f;
    bool                    dlaa_enabled           = false;
    float                   dlaa_temporal_weight   = 0.85f;
    float                   dlaa_rcas_sharpness    = 0.35f;
    float                   depth_near             = 0.15f;
    float                   depth_far              = 250.0f;
    float                   depth_fov_y_deg        = 58.0f;
    bool                    auto_2d_depth_bypass   = true;

    // Graphics — Phase 9B Post-FX (SSR, GPU Auto-Exposure HDR, Auto VU1 Light Probe)
    bool                    ssr_enabled            = false;
    float                   ssr_intensity          = 0.45f;
    float                   ssr_max_roughness      = 0.55f;
    bool                    auto_exposure_enabled  = false;
    float                   auto_exposure_key      = 0.18f;
    float                   auto_exposure_speed    = 2.50f;
    bool                    auto_vu1_light_probe   = false;

    void apply_postfx_preset(ps2::host::PostFxPreset preset) noexcept;
    [[nodiscard]] ps2::host::PostFxConfig to_postfx_config() const noexcept;

    // Audio
    int32_t master_vol         = 100;
    int32_t music_vol          = 85;
    int32_t sfx_vol            = 90;
    int32_t voice_vol          = 100;
    int32_t fmv_vol            = 100;
    bool    mute_bg            = true;
    bool    spu2_hifi_sinc     = false;
    bool    headphone_binaural = false;
    float   binaural_strength  = 0.18f;

    // Controls
    CameraMode   camera_mode       = CameraMode::FreeOrbit3D;
    float        mouse_sensitivity = 1.0f;
    bool         invert_y          = false;
    bool         invert_x          = false;
    int32_t      deadzone_pct      = 15;
    PromptDevice prompt_device     = PromptDevice::Auto;
    bool         vibration         = true;
    bool         mouse_in_menus    = true;

    // System
    std::string language_code        = "pt-BR";
    float       cursor_auto_hide_sec = 3.0f;
    int32_t     quick_save_slot      = 0;
};

struct NativeOptionsBackend {
    void* user_data = nullptr;
    void (*draw_rect)(void* user, float x, float y, float w, float h, uint32_t rgba8, NativeUiLayer layer) = nullptr;
    void (*draw_text)(void*            user,
                      float            x,
                      float            y,
                      std::string_view utf8_text,
                      float            scale,
                      uint32_t         rgba8,
                      NativeUiLayer    layer) = nullptr;
    void (*draw_uv_quad)(void*         user,
                         AtlasKind     atlas,
                         float         x,
                         float         y,
                         float         w,
                         float         h,
                         float         u0,
                         float         v0,
                         float         u1,
                         float         v1,
                         uint32_t      rgba8,
                         NativeUiLayer layer) = nullptr;
    void (*play_sfx)(void* user, MenuSfx sfx) = nullptr;
    void (*on_settings_changed)(void* user, const PortSettings& settings) = nullptr;
    void (*on_quit_confirmed)(void* user) = nullptr;
};

// ============================================================================
// NativeMenuKit: Zero-RmlUi 6-Tab Native PC Options Menu Over GS Primitives
// ============================================================================
class NativeMenuKit {
public:
    static constexpr float       kVirtualWidth  = 640.0f;
    static constexpr float       kVirtualHeight = 448.0f;
    static constexpr std::size_t kTabCount      = static_cast<std::size_t>(MenuTab::Count);

    enum class ModalKind : uint8_t {
        None        = 0,
        CaptureBind = 1,
        ConfirmQuit = 2,
    };

    NativeMenuKit() = default;

    void open(bool play_sound = true);
    void close(bool play_sound = true);
    [[nodiscard]] bool is_open() const noexcept { return open_; }

    void set_active_tab(MenuTab tab);
    [[nodiscard]] MenuTab     active_tab() const noexcept { return active_tab_; }
    [[nodiscard]] std::size_t selected_row() const noexcept { return selected_row_; }
    [[nodiscard]] std::size_t scroll_offset() const noexcept { return scroll_offset_; }
    [[nodiscard]] ModalKind   active_modal() const noexcept { return modal_; }

    [[nodiscard]] PortSettings&       settings() noexcept { return settings_; }
    [[nodiscard]] const PortSettings& settings() const noexcept { return settings_; }

    void reset_defaults();

    // Per-frame update (keyboard/gamepad navigation + full mouse hover/click/drag + modals)
    void update(float                       dt_sec,
                const HostInputFrame&       raw_frame,
                float                       window_w,
                float                       window_h,
                PcInputKit&                 input,
                PromptIconsKit&             icons,
                CursorKit&                  cursor,
                const NativeOptionsBackend& backend);

    void render(const NativeOptionsBackend& backend,
                const PcInputKit*           input  = nullptr,
                const PromptIconsKit*       icons  = nullptr,
                const CursorKit*            cursor = nullptr) const;

    // .ini persistence
    [[nodiscard]] static std::string serialize_ini(const PortSettings& settings, const PcInputKit& input);
    static bool deserialize_ini(std::string_view ini, PortSettings& settings, PcInputKit& input);
    static bool save_ini(const std::string& path, const PortSettings& settings, const PcInputKit& input);
    static bool load_ini(const std::string& path, PortSettings& settings, PcInputKit& input);

    // Live Host Synchronization
    static void sync_to_host_cli(const PortSettings& settings, ps2::host::HostCliOptions& cli) noexcept;
    static void sync_to_spu2(const PortSettings& settings, ps2::iop::Spu2Avx2& spu2) noexcept;
    static void sync_to_vm_runtime(const PortSettings& settings, ps2::host::Ps2VmRuntime& vm) noexcept;
#if PS2_HAS_VULKAN_HEADERS
    static void sync_to_frame_graph(const PortSettings& settings, ps2::host::VkFrameGraph& fg) noexcept;
#endif

private:
    enum class WidgetKind : uint8_t {
        Toggle  = 0,
        Stepper = 1,
        Slider  = 2,
        Action  = 3,
        Bind    = 4,
    };

    struct MenuItemView {
        std::string label{};
        std::string value_text{};
        WidgetKind  kind         = WidgetKind::Action;
        float       slider_norm  = 0.0f;
        ActionId    bind_action  = 0u;
    };

    [[nodiscard]] std::vector<MenuItemView> build_tab_items(const PcInputKit& input) const;
    void adjust_item(std::size_t                 row,
                     int                         delta,
                     bool                        has_abs_norm,
                     float                       abs_norm,
                     PcInputKit&                 input,
                     const NativeOptionsBackend& backend);
    void activate_item(std::size_t                 row,
                       const std::vector<MenuItemView>& items,
                       PcInputKit&                 input,
                       const NativeOptionsBackend& backend);
    void handle_modal_input(const HostInputFrame&       raw_frame,
                            float                       vx,
                            float                       vy,
                            bool                        lmb_clicked,
                            PcInputKit&                 input,
                            const NativeOptionsBackend& backend);
    void emit_sfx(const NativeOptionsBackend& backend, MenuSfx sfx) const noexcept;
    void notify_changed(const NativeOptionsBackend& backend) const noexcept;

    PortSettings settings_{};
    bool         open_                  = false;
    MenuTab      active_tab_            = MenuTab::Display;
    std::size_t  selected_row_          = 0u;
    std::size_t  scroll_offset_         = 0u;
    ModalKind    modal_                 = ModalKind::None;
    ActionId     capture_action_        = 0u;
    BindingSlot  capture_slot_          = BindingSlot::Primary;
    uint32_t     capture_skip_frames_   = 0u;
    int32_t      quit_modal_choice_     = 1; // 0=Confirm, 1=Cancel
    bool         dragging_slider_       = false;
    std::size_t  dragging_row_          = 0u;
    bool         prev_lmb_down_         = false;
    float        repeat_timer_          = 0.0f;
};

} // namespace ps2::sdk
