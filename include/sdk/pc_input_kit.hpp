// include/sdk/pc_input_kit.hpp
#pragma once

#include "iop_hle/mc_pad_hle.hpp"
#include "sdk/prompt_icons.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ps2::sdk {

// ============================================================================
// Platform-Neutral Host Input Snapshot
// ============================================================================
enum class KeyCode : uint16_t {
    None = 0,
    A = 1, B, C, D, E, F, G, H, I, J, K, L, M,
    N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    Num0 = 27, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
    F1 = 37, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
    Up = 49, Down, Left, Right,
    Space, Return, Escape, Tab, Backspace,
    LShift, RShift, LCtrl, RCtrl, LAlt, RAlt,
    PageUp, PageDown, Home, End, Insert, Delete,
    Count = 128
};

enum class MouseButton : uint8_t {
    None = 0u,
    Lmb  = 1u << 0u,
    Rmb  = 1u << 1u,
    Mmb  = 1u << 2u,
    X1   = 1u << 3u,
    X2   = 1u << 4u,
};

enum class GamepadButton : uint32_t {
    None      = 0u,
    South     = 1u << 0u,
    East      = 1u << 1u,
    West      = 1u << 2u,
    North     = 1u << 3u,
    L1        = 1u << 4u,
    R1        = 1u << 5u,
    L2Btn     = 1u << 6u,
    R2Btn     = 1u << 7u,
    Select    = 1u << 8u,
    Start     = 1u << 9u,
    L3        = 1u << 10u,
    R3        = 1u << 11u,
    DpadUp    = 1u << 12u,
    DpadDown  = 1u << 13u,
    DpadLeft  = 1u << 14u,
    DpadRight = 1u << 15u,
};

struct HostInputFrame {
    std::array<bool, static_cast<std::size_t>(KeyCode::Count)> keys{};

    float   mouse_x       = 0.0f;
    float   mouse_y       = 0.0f;
    float   mouse_dx      = 0.0f;
    float   mouse_dy      = 0.0f;
    float   mouse_wheel_y = 0.0f;
    uint8_t mouse_buttons = 0u;

    struct GamepadState {
        bool         connected     = false;
        PromptDevice hardware_kind = PromptDevice::Xbox;
        uint32_t     buttons_mask  = 0u;
        float        lx            = 0.0f;
        float        ly            = 0.0f;
        float        rx            = 0.0f;
        float        ry            = 0.0f;
        float        lt            = 0.0f;
        float        rt            = 0.0f;
    } gamepad{};

    [[nodiscard]] bool is_key_down(KeyCode k) const noexcept {
        const std::size_t idx = static_cast<std::size_t>(k);
        return (k != KeyCode::None && idx < keys.size()) ? keys[idx] : false;
    }

    void set_key(KeyCode k, bool down) noexcept {
        const std::size_t idx = static_cast<std::size_t>(k);
        if (k != KeyCode::None && idx < keys.size()) {
            keys[idx] = down;
        }
    }

    [[nodiscard]] bool is_mouse_down(MouseButton btn) const noexcept {
        return (mouse_buttons & static_cast<uint8_t>(btn)) != 0u;
    }

    [[nodiscard]] bool is_pad_down(GamepadButton btn) const noexcept {
        return gamepad.connected && (gamepad.buttons_mask & static_cast<uint32_t>(btn)) != 0u;
    }
};

// ============================================================================
// Semantic Action Table, Bindings & Camera Rig Contracts
// ============================================================================
using ActionId = uint8_t;

enum class StdAction : uint8_t {
    MoveForward = 0,
    MoveBack    = 1,
    MoveLeft    = 2,
    MoveRight   = 3,
    CameraUp    = 4,
    CameraDown  = 5,
    CameraLeft  = 6,
    CameraRight = 7,
    Confirm     = 8,
    Cancel      = 9,
    Menu        = 10,
    SubMenu     = 11,
    Action1     = 12,
    Action2     = 13,
    PagePrev    = 14,
    PageNext    = 15,
    TriggerL2   = 16,
    TriggerR2   = 17,
    StickL3     = 18,
    StickR3     = 19,
    Count       = 20,
};

enum class BindingKind : uint8_t {
    None       = 0,
    Key        = 1,
    MouseBtn   = 2,
    GamepadBtn = 3,
};

enum class BindingSlot : uint8_t {
    Primary = 0,
    Alt     = 1,
    Gamepad = 2,
};

struct InputBinding {
    BindingKind kind = BindingKind::None;
    uint32_t    code = 0u;

    [[nodiscard]] constexpr bool is_bound() const noexcept {
        return kind != BindingKind::None && code != 0u;
    }

    [[nodiscard]] constexpr bool operator==(const InputBinding&) const noexcept = default;

    [[nodiscard]] static constexpr InputBinding key(KeyCode k) noexcept {
        return {BindingKind::Key, static_cast<uint32_t>(k)};
    }

    [[nodiscard]] static constexpr InputBinding mouse(MouseButton m) noexcept {
        return {BindingKind::MouseBtn, static_cast<uint32_t>(m)};
    }

    [[nodiscard]] static constexpr InputBinding pad(GamepadButton g) noexcept {
        return {BindingKind::GamepadBtn, static_cast<uint32_t>(g)};
    }
};

enum class Ds2AxisTarget : uint8_t {
    None      = 0,
    LeftYNeg  = 1,
    LeftYPos  = 2,
    LeftXNeg  = 3,
    LeftXPos  = 4,
    RightYNeg = 5,
    RightYPos = 6,
    RightXNeg = 7,
    RightXPos = 8,
};

struct ActionDescriptor {
    ActionId      id                  = 0u;
    std::string   name{};
    std::string   menu_label{};
    uint32_t      conflict_group_mask = 0xFFFFFFFFu;
    uint16_t      ds2_button_bit      = 0xFFFFu; // 0..15 Sony active-low bit, 0xFFFF = none
    Ds2AxisTarget ds2_axis_target     = Ds2AxisTarget::None;
};

struct ActionBindings {
    InputBinding primary{};
    InputBinding alt{};
    InputBinding gamepad{};
};

enum class CameraMode : uint8_t {
    FreeOrbit3D       = 0,
    FirstPersonHybrid = 1,
    HoldRmbLook       = 2,
};

struct CameraRigConfig {
    CameraMode mode              = CameraMode::FreeOrbit3D;
    float      mouse_sensitivity = 1.0f;
    float      stick_speed_rad_s = 2.4f;
    bool       invert_x          = false;
    bool       invert_y          = false;
    float      pitch_min_rad     = -1.25f;
    float      pitch_max_rad     = 1.25f;
    float      auto_turn_deg     = 45.0f; // 35, 45, or 60 degrees
    float      deadzone          = 0.15f;
    float      response_gamma    = 1.6f;
};

struct CameraRigState {
    float   yaw_rad              = 0.0f;
    float   pitch_rad            = 0.0f;
    int32_t yaw_4096             = 0;
    int32_t pitch_4096           = 0;
    int32_t auto_turn_dir        = 0; // -1, 0, +1 on threshold crossing
    float   accumulated_turn_rad = 0.0f;
};

// ============================================================================
// SplitRateCameraKit: 30/60 Hz Guest -> 120-240 Hz VRR Camera Pose Interpolator
// ============================================================================
struct SplitRateCameraPose {
    float pos[3]{0.0f, 0.0f, 0.0f};
    float yaw_rad   = 0.0f;
    float pitch_rad = 0.0f;
    float roll_rad  = 0.0f;
    float fov_y_deg = 60.0f;
};

class SplitRateCameraInterpolator {
public:
    float cut_distance_threshold  = 50.0f;
    float cut_angle_rad_threshold = 1.04719755f; // 60 degrees (pi / 3)

    explicit SplitRateCameraInterpolator(float cut_dist      = 50.0f,
                                         float cut_angle_rad = 1.04719755f) noexcept
        : cut_distance_threshold(cut_dist),
          cut_angle_rad_threshold(cut_angle_rad) {}

    void reset() noexcept {
        prev_     = SplitRateCameraPose{};
        curr_     = SplitRateCameraPose{};
        has_pose_ = false;
        last_cut_ = false;
    }

    // Pushes a new guest simulation pose (auto-snaps on camera cuts / teleports)
    void push_guest_pose(const SplitRateCameraPose& pose) noexcept;

    // Samples shortest-arc interpolated pose across [prev, curr] + optional sub-frame mouse-look preview
    [[nodiscard]] SplitRateCameraPose sample(float alpha,
                                             float extra_yaw_rad   = 0.0f,
                                             float extra_pitch_rad = 0.0f) const noexcept;

    [[nodiscard]] bool has_pose() const noexcept { return has_pose_; }
    [[nodiscard]] bool last_push_was_cut() const noexcept { return last_cut_; }
    [[nodiscard]] const SplitRateCameraPose& prev_pose() const noexcept { return prev_; }
    [[nodiscard]] const SplitRateCameraPose& curr_pose() const noexcept { return curr_; }

    // Shortest-arc radian wrap-around helpers across [-pi, pi]
    [[nodiscard]] static float wrap_angle_rad(float rad) noexcept;
    [[nodiscard]] static float shortest_angle_delta_rad(float from_rad, float to_rad) noexcept;
    [[nodiscard]] static float lerp_angle_rad(float prev_rad, float curr_rad, float alpha) noexcept;

    // Shortest-arc fixed-point wrap-around interpolation for Sony 12-bit (4096) & 16-bit (65536) guest angle registers
    [[nodiscard]] static int32_t lerp_angle_fixed(int32_t prev_angle,
                                                  int32_t curr_angle,
                                                  int32_t modulus_pow2,
                                                  float   alpha) noexcept;

private:
    SplitRateCameraPose prev_{};
    SplitRateCameraPose curr_{};
    bool                has_pose_ = false;
    bool                last_cut_ = false;
};

// ============================================================================
// PcInputKit: 64-Action Rebinding, Alt+Enter Guard, Camera Rig & PadManHle
// ============================================================================
class PcInputKit {
public:
    static constexpr std::size_t kMaxActions = 64u;

    PcInputKit();

    void reset_default_actions();

    bool register_action(const ActionDescriptor& desc, const ActionBindings& defaults = {});
    [[nodiscard]] bool                    has_action(ActionId id) const noexcept;
    [[nodiscard]] const ActionDescriptor* find_descriptor(ActionId id) const noexcept;
    [[nodiscard]] const ActionDescriptor* find_by_name(std::string_view name) const noexcept;
    [[nodiscard]] std::vector<ActionId>   registered_actions() const;

    // Dual-slot KBM + Gamepad rebinding with automatic conflict resolution
    std::size_t set_binding(ActionId id, BindingSlot slot, InputBinding binding);
    [[nodiscard]] ActionBindings get_bindings(ActionId id) const noexcept;
    [[nodiscard]] InputBinding   get_binding(ActionId id, BindingSlot slot) const noexcept;

    [[nodiscard]] static std::string serialize_binding(const InputBinding& b);
    [[nodiscard]] static bool        parse_binding(std::string_view s, InputBinding& out);

    // Frame input ingestion & semantic action queries (enforces Alt+Enter guard)
    void begin_frame(const HostInputFrame& frame) noexcept;
    [[nodiscard]] const HostInputFrame& prev_frame() const noexcept { return prev_; }
    [[nodiscard]] const HostInputFrame& curr_frame() const noexcept { return curr_; }

    [[nodiscard]] bool is_action_down(ActionId id) const noexcept;
    [[nodiscard]] bool was_action_pressed(ActionId id) const noexcept;
    [[nodiscard]] bool was_action_released(ActionId id) const noexcept;

    [[nodiscard]] bool is_action_down(StdAction a) const noexcept {
        return is_action_down(static_cast<ActionId>(a));
    }
    [[nodiscard]] bool was_action_pressed(StdAction a) const noexcept {
        return was_action_pressed(static_cast<ActionId>(a));
    }
    [[nodiscard]] bool was_action_released(StdAction a) const noexcept {
        return was_action_released(static_cast<ActionId>(a));
    }

    // Active prompt glyph lookup for inline [BTN:Action] rendering
    [[nodiscard]] InputBinding active_binding_for_action(ActionId id, PromptDevice device) const noexcept;

    // Deadzone, response curve, camera rig & 4:3 pillarbox UI unprojection
    static void apply_radial_deadzone(float  in_x,
                                      float  in_y,
                                      float  deadzone,
                                      float  gamma,
                                      float& out_x,
                                      float& out_y) noexcept;

    static void step_camera_rig(const HostInputFrame& frame,
                                float                 dt_sec,
                                const CameraRigConfig& cfg,
                                CameraRigState&       state) noexcept;

    static bool window_to_virtual_ui(float  win_x,
                                     float  win_y,
                                     float  win_w,
                                     float  win_h,
                                     float  virtual_w,
                                     float  virtual_h,
                                     bool   pillarbox_4_3,
                                     float& out_vx,
                                     float& out_vy) noexcept;

    // DualShock 2 state & pressure ramp synthesis into PadManHle
    void set_deadzone_pct(int32_t pct) noexcept { deadzone_pct_ = pct; }
    [[nodiscard]] int32_t deadzone_pct() const noexcept { return deadzone_pct_; }

    void set_pressure_ramp_ms(float ms) noexcept { pressure_ramp_ms_ = (ms > 0.0f) ? ms : 1.0f; }
    [[nodiscard]] float pressure_ramp_ms() const noexcept { return pressure_ramp_ms_; }

    void synthesize_ds2_pad(float                         dt_sec,
                            const HostInputFrame&         frame,
                            ps2::iop::DualShock2PadState& out_pad);

    void push_to_padman(ps2::iop::PadManHle& padman,
                        uint32_t             port,
                        uint32_t             slot,
                        float                dt_sec,
                        const HostInputFrame& frame);

private:
    struct ActionSlot {
        bool             registered = false;
        ActionDescriptor desc{};
        ActionBindings   bindings{};
    };

    [[nodiscard]] bool is_binding_down(const HostInputFrame& frame, const InputBinding& b) const noexcept;

    std::array<ActionSlot, kMaxActions> actions_{};
    HostInputFrame                      prev_{};
    HostInputFrame                      curr_{};
    std::array<float, 12>               pressure_ramps_{};
    int32_t                             deadzone_pct_     = 15;
    float                               pressure_ramp_ms_ = 60.0f;
};

} // namespace ps2::sdk
