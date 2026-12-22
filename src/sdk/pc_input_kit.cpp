// src/sdk/pc_input_kit.cpp

#include "sdk/pc_input_kit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace ps2::sdk {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;

struct KeyNameEntry {
    KeyCode          code;
    std::string_view name;
};

constexpr std::array<KeyNameEntry, 68> kKeyNames = {{
    {KeyCode::A, "A"}, {KeyCode::B, "B"}, {KeyCode::C, "C"}, {KeyCode::D, "D"},
    {KeyCode::E, "E"}, {KeyCode::F, "F"}, {KeyCode::G, "G"}, {KeyCode::H, "H"},
    {KeyCode::I, "I"}, {KeyCode::J, "J"}, {KeyCode::K, "K"}, {KeyCode::L, "L"},
    {KeyCode::M, "M"}, {KeyCode::N, "N"}, {KeyCode::O, "O"}, {KeyCode::P, "P"},
    {KeyCode::Q, "Q"}, {KeyCode::R, "R"}, {KeyCode::S, "S"}, {KeyCode::T, "T"},
    {KeyCode::U, "U"}, {KeyCode::V, "V"}, {KeyCode::W, "W"}, {KeyCode::X, "X"},
    {KeyCode::Y, "Y"}, {KeyCode::Z, "Z"},
    {KeyCode::Num0, "0"}, {KeyCode::Num1, "1"}, {KeyCode::Num2, "2"}, {KeyCode::Num3, "3"},
    {KeyCode::Num4, "4"}, {KeyCode::Num5, "5"}, {KeyCode::Num6, "6"}, {KeyCode::Num7, "7"},
    {KeyCode::Num8, "8"}, {KeyCode::Num9, "9"},
    {KeyCode::F1, "F1"}, {KeyCode::F2, "F2"}, {KeyCode::F3, "F3"}, {KeyCode::F4, "F4"},
    {KeyCode::F5, "F5"}, {KeyCode::F6, "F6"}, {KeyCode::F7, "F7"}, {KeyCode::F8, "F8"},
    {KeyCode::F9, "F9"}, {KeyCode::F10, "F10"}, {KeyCode::F11, "F11"}, {KeyCode::F12, "F12"},
    {KeyCode::Up, "Up"}, {KeyCode::Down, "Down"}, {KeyCode::Left, "Left"}, {KeyCode::Right, "Right"},
    {KeyCode::Space, "Space"}, {KeyCode::Return, "Return"}, {KeyCode::Escape, "Escape"},
    {KeyCode::Tab, "Tab"}, {KeyCode::Backspace, "Backspace"},
    {KeyCode::LShift, "LShift"}, {KeyCode::RShift, "RShift"},
    {KeyCode::LCtrl, "LCtrl"}, {KeyCode::RCtrl, "RCtrl"},
    {KeyCode::LAlt, "LAlt"}, {KeyCode::RAlt, "RAlt"},
    {KeyCode::PageUp, "PageUp"}, {KeyCode::PageDown, "PageDown"},
    {KeyCode::Home, "Home"}, {KeyCode::End, "End"}, {KeyCode::Insert, "Insert"},
}};

struct PadNameEntry {
    GamepadButton    btn;
    std::string_view name;
};

constexpr std::array<PadNameEntry, 16> kPadNames = {{
    {GamepadButton::South, "South"}, {GamepadButton::East, "East"},
    {GamepadButton::West, "West"}, {GamepadButton::North, "North"},
    {GamepadButton::L1, "L1"}, {GamepadButton::R1, "R1"},
    {GamepadButton::L2Btn, "L2"}, {GamepadButton::R2Btn, "R2"},
    {GamepadButton::Select, "Select"}, {GamepadButton::Start, "Start"},
    {GamepadButton::L3, "L3"}, {GamepadButton::R3, "R3"},
    {GamepadButton::DpadUp, "DpadUp"}, {GamepadButton::DpadDown, "DpadDown"},
    {GamepadButton::DpadLeft, "DpadLeft"}, {GamepadButton::DpadRight, "DpadRight"},
}};

// Maps DS2 button bit [0..15] to PadManHle pressure index [0..11] (-1 if digital-only)
constexpr int ds2_bit_to_pressure_idx(uint16_t bit) noexcept {
    switch (bit) {
        case 5u:  return 0;  // Right
        case 7u:  return 1;  // Left
        case 4u:  return 2;  // Up
        case 6u:  return 3;  // Down
        case 12u: return 4;  // Triangle
        case 13u: return 5;  // Circle
        case 14u: return 6;  // Cross
        case 15u: return 7;  // Square
        case 10u: return 8;  // L1
        case 11u: return 9;  // R1
        case 8u:  return 10; // L2
        case 9u:  return 11; // R2
        default:  return -1;
    }
}

uint8_t axis_float_to_u8(float v) noexcept {
    const float clamped = std::clamp(v, -1.0f, 1.0f);
    const int   scaled  = static_cast<int>(std::lround(128.0f + clamped * 127.0f));
    return static_cast<uint8_t>(std::clamp(scaled, 0, 255));
}

} // namespace

PcInputKit::PcInputKit() {
    reset_default_actions();
}

void PcInputKit::reset_default_actions() {
    actions_.fill(ActionSlot{});
    pressure_ramps_.fill(0.0f);

    auto reg = [&](StdAction a,
                   std::string_view name,
                   std::string_view label,
                   uint32_t conflict_mask,
                   uint16_t ds2_bit,
                   Ds2AxisTarget axis,
                   InputBinding prim,
                   InputBinding alt,
                   InputBinding pad) {
        ActionDescriptor d{};
        d.id                  = static_cast<ActionId>(a);
        d.name                = std::string(name);
        d.menu_label          = std::string(label);
        d.conflict_group_mask = conflict_mask;
        d.ds2_button_bit      = ds2_bit;
        d.ds2_axis_target     = axis;
        ActionBindings b{prim, alt, pad};
        (void)register_action(d, b);
    };

    reg(StdAction::MoveForward, "MoveForward", "Move Forward", 0x01u, 0xFFFFu, Ds2AxisTarget::LeftYNeg,
        InputBinding::key(KeyCode::W), InputBinding::key(KeyCode::Up), InputBinding::pad(GamepadButton::DpadUp));
    reg(StdAction::MoveBack, "MoveBack", "Move Back", 0x01u, 0xFFFFu, Ds2AxisTarget::LeftYPos,
        InputBinding::key(KeyCode::S), InputBinding::key(KeyCode::Down), InputBinding::pad(GamepadButton::DpadDown));
    reg(StdAction::MoveLeft, "MoveLeft", "Move Left", 0x01u, 0xFFFFu, Ds2AxisTarget::LeftXNeg,
        InputBinding::key(KeyCode::A), InputBinding::key(KeyCode::Left), InputBinding::pad(GamepadButton::DpadLeft));
    reg(StdAction::MoveRight, "MoveRight", "Move Right", 0x01u, 0xFFFFu, Ds2AxisTarget::LeftXPos,
        InputBinding::key(KeyCode::D), InputBinding::key(KeyCode::Right), InputBinding::pad(GamepadButton::DpadRight));

    reg(StdAction::CameraUp, "CameraUp", "Camera Up", 0x01u, 0xFFFFu, Ds2AxisTarget::RightYNeg,
        InputBinding::key(KeyCode::I), {}, {});
    reg(StdAction::CameraDown, "CameraDown", "Camera Down", 0x01u, 0xFFFFu, Ds2AxisTarget::RightYPos,
        InputBinding::key(KeyCode::K), {}, {});
    reg(StdAction::CameraLeft, "CameraLeft", "Camera Left", 0x01u, 0xFFFFu, Ds2AxisTarget::RightXNeg,
        InputBinding::key(KeyCode::J), {}, {});
    reg(StdAction::CameraRight, "CameraRight", "Camera Right", 0x01u, 0xFFFFu, Ds2AxisTarget::RightXPos,
        InputBinding::key(KeyCode::L), {}, {});

    reg(StdAction::Confirm, "Confirm", "Confirm / Interact", 0x03u, 14u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::Return), InputBinding::key(KeyCode::E), InputBinding::pad(GamepadButton::South));
    reg(StdAction::Cancel, "Cancel", "Cancel / Back", 0x03u, 13u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::Escape), InputBinding::key(KeyCode::Backspace), InputBinding::pad(GamepadButton::East));
    reg(StdAction::Menu, "Menu", "Pause / Options Menu", 0x03u, 3u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::Tab), InputBinding::key(KeyCode::M), InputBinding::pad(GamepadButton::Start));
    reg(StdAction::SubMenu, "SubMenu", "Sub-Menu / Camp", 0x03u, 12u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::Q), {}, InputBinding::pad(GamepadButton::North));

    reg(StdAction::Action1, "Action1", "Primary Action", 0x01u, 15u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::Space), InputBinding::key(KeyCode::F), InputBinding::pad(GamepadButton::West));
    reg(StdAction::Action2, "Action2", "Secondary / Map", 0x01u, 0u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::R), {}, InputBinding::pad(GamepadButton::Select));
    reg(StdAction::PagePrev, "PagePrev", "Page / Tab Previous", 0x03u, 10u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::Num1), InputBinding::key(KeyCode::PageUp), InputBinding::pad(GamepadButton::L1));
    reg(StdAction::PageNext, "PageNext", "Page / Tab Next", 0x03u, 11u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::Num2), InputBinding::key(KeyCode::PageDown), InputBinding::pad(GamepadButton::R1));

    reg(StdAction::TriggerL2, "TriggerL2", "Left Trigger (L2)", 0x01u, 8u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::LShift), {}, InputBinding::pad(GamepadButton::L2Btn));
    reg(StdAction::TriggerR2, "TriggerR2", "Right Trigger (R2)", 0x01u, 9u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::RShift), {}, InputBinding::pad(GamepadButton::R2Btn));
    reg(StdAction::StickL3, "StickL3", "Left Stick Click (L3)", 0x01u, 1u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::LCtrl), {}, InputBinding::pad(GamepadButton::L3));
    reg(StdAction::StickR3, "StickR3", "Right Stick Click (R3)", 0x01u, 2u, Ds2AxisTarget::None,
        InputBinding::key(KeyCode::RCtrl), {}, InputBinding::pad(GamepadButton::R3));
}

bool PcInputKit::register_action(const ActionDescriptor& desc, const ActionBindings& defaults) {
    if (desc.id >= kMaxActions) return false;
    ActionSlot& slot = actions_[desc.id];
    slot.registered  = true;
    slot.desc        = desc;
    slot.bindings    = defaults;
    return true;
}

bool PcInputKit::has_action(ActionId id) const noexcept {
    return id < kMaxActions && actions_[id].registered;
}

const ActionDescriptor* PcInputKit::find_descriptor(ActionId id) const noexcept {
    return has_action(id) ? &actions_[id].desc : nullptr;
}

const ActionDescriptor* PcInputKit::find_by_name(std::string_view name) const noexcept {
    for (const ActionSlot& slot : actions_) {
        if (slot.registered && slot.desc.name == name) {
            return &slot.desc;
        }
    }
    return nullptr;
}

std::vector<ActionId> PcInputKit::registered_actions() const {
    std::vector<ActionId> out;
    for (std::size_t i = 0u; i < kMaxActions; ++i) {
        if (actions_[i].registered) {
            out.push_back(static_cast<ActionId>(i));
        }
    }
    return out;
}

std::size_t PcInputKit::set_binding(ActionId id, BindingSlot slot, InputBinding binding) {
    if (!has_action(id)) return 0u;

    std::size_t cleared = 0u;
    if (binding.is_bound()) {
        const uint32_t group_mask = actions_[id].desc.conflict_group_mask;
        for (std::size_t i = 0u; i < kMaxActions; ++i) {
            if (i == id || !actions_[i].registered) continue;
            if ((actions_[i].desc.conflict_group_mask & group_mask) == 0u) continue;

            if (slot == BindingSlot::Gamepad) {
                if (actions_[i].bindings.gamepad == binding) {
                    actions_[i].bindings.gamepad = InputBinding{};
                    ++cleared;
                }
            } else {
                if (actions_[i].bindings.primary == binding) {
                    actions_[i].bindings.primary = InputBinding{};
                    ++cleared;
                }
                if (actions_[i].bindings.alt == binding) {
                    actions_[i].bindings.alt = InputBinding{};
                    ++cleared;
                }
            }
        }
    }

    ActionBindings& dst = actions_[id].bindings;
    if (slot == BindingSlot::Primary)      dst.primary = binding;
    else if (slot == BindingSlot::Alt)     dst.alt     = binding;
    else                                   dst.gamepad = binding;
    return cleared;
}

ActionBindings PcInputKit::get_bindings(ActionId id) const noexcept {
    return has_action(id) ? actions_[id].bindings : ActionBindings{};
}

InputBinding PcInputKit::get_binding(ActionId id, BindingSlot slot) const noexcept {
    if (!has_action(id)) return {};
    const ActionBindings& b = actions_[id].bindings;
    if (slot == BindingSlot::Primary)  return b.primary;
    if (slot == BindingSlot::Alt)      return b.alt;
    return b.gamepad;
}

std::string PcInputKit::serialize_binding(const InputBinding& b) {
    if (!b.is_bound()) return "None";
    if (b.kind == BindingKind::Key) {
        const KeyCode kc = static_cast<KeyCode>(b.code);
        for (const auto& e : kKeyNames) {
            if (e.code == kc) return std::string("Key:") + std::string(e.name);
        }
        return "KeyCode:" + std::to_string(b.code);
    }
    if (b.kind == BindingKind::MouseBtn) {
        switch (static_cast<MouseButton>(b.code)) {
            case MouseButton::Lmb: return "Mouse:LMB";
            case MouseButton::Rmb: return "Mouse:RMB";
            case MouseButton::Mmb: return "Mouse:MMB";
            case MouseButton::X1:  return "Mouse:X1";
            case MouseButton::X2:  return "Mouse:X2";
            default:               return "None";
        }
    }
    if (b.kind == BindingKind::GamepadBtn) {
        const GamepadButton gb = static_cast<GamepadButton>(b.code);
        for (const auto& e : kPadNames) {
            if (e.btn == gb) return std::string("Pad:") + std::string(e.name);
        }
    }
    return "None";
}

bool PcInputKit::parse_binding(std::string_view s, InputBinding& out) {
    out = InputBinding{};
    if (s.empty() || s == "None") return true;

    if (s.rfind("Key:", 0u) == 0u) {
        const std::string_view name = s.substr(4u);
        for (const auto& e : kKeyNames) {
            if (e.name == name) {
                out = InputBinding::key(e.code);
                return true;
            }
        }
        return false;
    }
    if (s.rfind("Mouse:", 0u) == 0u) {
        const std::string_view name = s.substr(6u);
        if (name == "LMB") { out = InputBinding::mouse(MouseButton::Lmb); return true; }
        if (name == "RMB") { out = InputBinding::mouse(MouseButton::Rmb); return true; }
        if (name == "MMB") { out = InputBinding::mouse(MouseButton::Mmb); return true; }
        if (name == "X1")  { out = InputBinding::mouse(MouseButton::X1);  return true; }
        if (name == "X2")  { out = InputBinding::mouse(MouseButton::X2);  return true; }
        return false;
    }
    if (s.rfind("Pad:", 0u) == 0u) {
        const std::string_view name = s.substr(4u);
        for (const auto& e : kPadNames) {
            if (e.name == name) {
                out = InputBinding::pad(e.btn);
                return true;
            }
        }
        return false;
    }
    return false;
}

void PcInputKit::begin_frame(const HostInputFrame& frame) noexcept {
    prev_ = curr_;
    curr_ = frame;
}

bool PcInputKit::is_binding_down(const HostInputFrame& frame, const InputBinding& b) const noexcept {
    if (!b.is_bound()) return false;
    if (b.kind == BindingKind::Key) {
        const KeyCode kc = static_cast<KeyCode>(b.code);
        // Alt+Enter guard: Return must never trigger Confirm/gameplay while Alt is held
        if (kc == KeyCode::Return &&
            (frame.is_key_down(KeyCode::LAlt) || frame.is_key_down(KeyCode::RAlt))) {
            return false;
        }
        return frame.is_key_down(kc);
    }
    if (b.kind == BindingKind::MouseBtn) {
        return frame.is_mouse_down(static_cast<MouseButton>(b.code));
    }
    if (b.kind == BindingKind::GamepadBtn) {
        return frame.is_pad_down(static_cast<GamepadButton>(b.code));
    }
    return false;
}

bool PcInputKit::is_action_down(ActionId id) const noexcept {
    if (!has_action(id)) return false;
    const ActionBindings& b = actions_[id].bindings;
    return is_binding_down(curr_, b.primary) ||
           is_binding_down(curr_, b.alt) ||
           is_binding_down(curr_, b.gamepad);
}

bool PcInputKit::was_action_pressed(ActionId id) const noexcept {
    if (!has_action(id)) return false;
    const ActionBindings& b = actions_[id].bindings;
    const bool now = is_binding_down(curr_, b.primary) ||
                     is_binding_down(curr_, b.alt) ||
                     is_binding_down(curr_, b.gamepad);
    const bool old = is_binding_down(prev_, b.primary) ||
                     is_binding_down(prev_, b.alt) ||
                     is_binding_down(prev_, b.gamepad);
    return now && !old;
}

bool PcInputKit::was_action_released(ActionId id) const noexcept {
    if (!has_action(id)) return false;
    const ActionBindings& b = actions_[id].bindings;
    const bool now = is_binding_down(curr_, b.primary) ||
                     is_binding_down(curr_, b.alt) ||
                     is_binding_down(curr_, b.gamepad);
    const bool old = is_binding_down(prev_, b.primary) ||
                     is_binding_down(prev_, b.alt) ||
                     is_binding_down(prev_, b.gamepad);
    return !now && old;
}

InputBinding PcInputKit::active_binding_for_action(ActionId id, PromptDevice device) const noexcept {
    if (!has_action(id)) return {};
    const ActionBindings& b = actions_[id].bindings;
    if (device == PromptDevice::KeyboardMouse) {
        return b.primary.is_bound() ? b.primary : b.alt;
    }
    if (b.gamepad.is_bound()) return b.gamepad;
    return b.primary.is_bound() ? b.primary : b.alt;
}

void PcInputKit::apply_radial_deadzone(float  in_x,
                                       float  in_y,
                                       float  deadzone,
                                       float  gamma,
                                       float& out_x,
                                       float& out_y) noexcept {
    const float dz  = std::clamp(deadzone, 0.0f, 0.95f);
    const float mag = std::hypot(in_x, in_y);
    if (mag <= dz || mag <= 1e-6f) {
        out_x = 0.0f;
        out_y = 0.0f;
        return;
    }
    const float norm   = std::clamp((mag - dz) / (1.0f - dz), 0.0f, 1.0f);
    const float curved = std::pow(norm, std::max(0.1f, gamma));
    const float scale  = curved / mag;
    out_x = std::clamp(in_x * scale, -1.0f, 1.0f);
    out_y = std::clamp(in_y * scale, -1.0f, 1.0f);
}

void PcInputKit::step_camera_rig(const HostInputFrame&  frame,
                                 float                  dt_sec,
                                 const CameraRigConfig& cfg,
                                 CameraRigState&        state) noexcept {
    state.auto_turn_dir = 0;

    float rx = 0.0f;
    float ry = 0.0f;
    if (frame.gamepad.connected) {
        apply_radial_deadzone(frame.gamepad.rx, frame.gamepad.ry, cfg.deadzone, cfg.response_gamma, rx, ry);
    }

    const bool mouse_look_enabled =
        (cfg.mode != CameraMode::HoldRmbLook) || frame.is_mouse_down(MouseButton::Rmb);
    constexpr float kMouseRadPerPx = 0.0032f;
    float dyaw = rx * cfg.stick_speed_rad_s * std::max(0.0f, dt_sec);
    float dpitch = ry * cfg.stick_speed_rad_s * std::max(0.0f, dt_sec);

    if (mouse_look_enabled) {
        dyaw   += frame.mouse_dx * kMouseRadPerPx * cfg.mouse_sensitivity;
        dpitch += frame.mouse_dy * kMouseRadPerPx * cfg.mouse_sensitivity;
    }

    if (cfg.invert_x) dyaw   = -dyaw;
    if (cfg.invert_y) dpitch = -dpitch;

    state.yaw_rad += dyaw;
    while (state.yaw_rad < 0.0f) state.yaw_rad += kTwoPi;
    while (state.yaw_rad >= kTwoPi) state.yaw_rad -= kTwoPi;

    state.pitch_rad = std::clamp(state.pitch_rad + dpitch, cfg.pitch_min_rad, cfg.pitch_max_rad);

    state.yaw_4096   = static_cast<int32_t>(std::lround(state.yaw_rad * (4096.0f / kTwoPi))) & 4095;
    state.pitch_4096 = static_cast<int32_t>(std::lround(state.pitch_rad * (4096.0f / kTwoPi)));

    if (cfg.mode == CameraMode::FirstPersonHybrid) {
        const float thresh = std::clamp(cfg.auto_turn_deg, 15.0f, 89.0f) * kDegToRad;
        state.accumulated_turn_rad += dyaw;
        if (state.accumulated_turn_rad >= thresh) {
            state.auto_turn_dir = 1;
            state.accumulated_turn_rad -= thresh;
        } else if (state.accumulated_turn_rad <= -thresh) {
            state.auto_turn_dir = -1;
            state.accumulated_turn_rad += thresh;
        }
    } else {
        state.accumulated_turn_rad = 0.0f;
    }
}

bool PcInputKit::window_to_virtual_ui(float  win_x,
                                      float  win_y,
                                      float  win_w,
                                      float  win_h,
                                      float  virtual_w,
                                      float  virtual_h,
                                      bool   pillarbox_4_3,
                                      float& out_vx,
                                      float& out_vy) noexcept {
    if (win_w <= 0.0f || win_h <= 0.0f || virtual_w <= 0.0f || virtual_h <= 0.0f) {
        out_vx = 0.0f;
        out_vy = 0.0f;
        return false;
    }

    float active_w = win_w;
    float active_h = win_h;
    float off_x    = 0.0f;
    float off_y    = 0.0f;

    if (pillarbox_4_3) {
        constexpr float kBaseAspect = 4.0f / 3.0f;
        const float win_aspect = win_w / win_h;
        if (win_aspect > kBaseAspect) {
            active_w = win_h * kBaseAspect;
            off_x    = (win_w - active_w) * 0.5f;
        } else if (win_aspect < kBaseAspect) {
            active_h = win_w / kBaseAspect;
            off_y    = (win_h - active_h) * 0.5f;
        }
    }

    const float u = (win_x - off_x) / active_w;
    const float v = (win_y - off_y) / active_h;
    out_vx = u * virtual_w;
    out_vy = v * virtual_h;
    return (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f);
}

void PcInputKit::synthesize_ds2_pad(float                         dt_sec,
                                    const HostInputFrame&         frame,
                                    ps2::iop::DualShock2PadState& out_pad) {
    begin_frame(frame);

    out_pad.connected = true;
    out_pad.mode_id   = ps2::iop::PadManHle::kModeDualShock2;
    out_pad.buttons   = 0xFFFFu;

    float lx = 0.0f, ly = 0.0f;
    float rx = 0.0f, ry = 0.0f;
    if (frame.gamepad.connected) {
        const float dz = static_cast<float>(std::clamp(deadzone_pct_, 0, 50)) * 0.01f;
        apply_radial_deadzone(frame.gamepad.lx, frame.gamepad.ly, dz, 1.35f, lx, ly);
        apply_radial_deadzone(frame.gamepad.rx, frame.gamepad.ry, dz, 1.35f, rx, ry);

        if (frame.is_pad_down(GamepadButton::DpadUp))    out_pad.buttons &= static_cast<uint16_t>(~(1u << 4u));
        if (frame.is_pad_down(GamepadButton::DpadRight)) out_pad.buttons &= static_cast<uint16_t>(~(1u << 5u));
        if (frame.is_pad_down(GamepadButton::DpadDown))  out_pad.buttons &= static_cast<uint16_t>(~(1u << 6u));
        if (frame.is_pad_down(GamepadButton::DpadLeft))  out_pad.buttons &= static_cast<uint16_t>(~(1u << 7u));
    }

    for (std::size_t i = 0u; i < kMaxActions; ++i) {
        if (!actions_[i].registered) continue;
        const ActionId id = static_cast<ActionId>(i);
        if (!is_action_down(id)) continue;

        const ActionDescriptor& d = actions_[i].desc;
        if (d.ds2_button_bit < 16u) {
            out_pad.buttons &= static_cast<uint16_t>(~(1u << d.ds2_button_bit));
        }
        switch (d.ds2_axis_target) {
            case Ds2AxisTarget::LeftYNeg:  ly -= 1.0f; break;
            case Ds2AxisTarget::LeftYPos:  ly += 1.0f; break;
            case Ds2AxisTarget::LeftXNeg:  lx -= 1.0f; break;
            case Ds2AxisTarget::LeftXPos:  lx += 1.0f; break;
            case Ds2AxisTarget::RightYNeg: ry -= 1.0f; break;
            case Ds2AxisTarget::RightYPos: ry += 1.0f; break;
            case Ds2AxisTarget::RightXNeg: rx -= 1.0f; break;
            case Ds2AxisTarget::RightXPos: rx += 1.0f; break;
            case Ds2AxisTarget::None:      break;
        }
    }

    out_pad.lx = axis_float_to_u8(lx);
    out_pad.ly = axis_float_to_u8(ly);
    out_pad.rx = axis_float_to_u8(rx);
    out_pad.ry = axis_float_to_u8(ry);

    const float ramp_sec  = std::max(0.001f, pressure_ramp_ms_ * 0.001f);
    const float ramp_step = std::clamp(dt_sec, 0.0f, 1.0f) / ramp_sec;

    for (uint16_t bit = 0u; bit < 16u; ++bit) {
        const int p_idx = ds2_bit_to_pressure_idx(bit);
        if (p_idx < 0) continue;
        const bool pressed = ((out_pad.buttons & (1u << bit)) == 0u);
        if (pressed) {
            pressure_ramps_[static_cast<std::size_t>(p_idx)] =
                std::min(1.0f, pressure_ramps_[static_cast<std::size_t>(p_idx)] + ramp_step);
        } else {
            pressure_ramps_[static_cast<std::size_t>(p_idx)] = 0.0f;
        }

        float level = pressure_ramps_[static_cast<std::size_t>(p_idx)];
        if (frame.gamepad.connected && p_idx == 10 && frame.gamepad.lt > 0.02f) {
            level = std::max(level, std::clamp(frame.gamepad.lt, 0.0f, 1.0f));
        }
        if (frame.gamepad.connected && p_idx == 11 && frame.gamepad.rt > 0.02f) {
            level = std::max(level, std::clamp(frame.gamepad.rt, 0.0f, 1.0f));
        }
        out_pad.pressure[static_cast<std::size_t>(p_idx)] =
            static_cast<uint8_t>(std::lround(std::clamp(level, 0.0f, 1.0f) * 255.0f));
    }
}

void PcInputKit::push_to_padman(ps2::iop::PadManHle&  padman,
                                uint32_t              port,
                                uint32_t              slot,
                                float                 dt_sec,
                                const HostInputFrame& frame) {
    ps2::iop::DualShock2PadState ds2{};
    synthesize_ds2_pad(dt_sec, frame, ds2);
    padman.set_host_input(port, slot, ds2);
}

} // namespace ps2::sdk
