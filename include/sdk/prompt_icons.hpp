// include/sdk/prompt_icons.hpp
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ps2::sdk {

struct HostInputFrame;
struct InputBinding;

// Target hardware family for button prompt glyphs & auto-detection
enum class PromptDevice : uint8_t {
    Auto          = 0,
    KeyboardMouse = 1,
    DualSense     = 2,
    DualShock2    = 3,
    Xbox          = 4,
};

// 16 canonical prompt glyph tiles per device row
enum class PromptGlyph : uint8_t {
    South     = 0,
    East      = 1,
    West      = 2,
    North     = 3,
    L1        = 4,
    R1        = 5,
    L2        = 6,
    R2        = 7,
    Select    = 8,
    Start     = 9,
    L3        = 10,
    R3        = 11,
    DpadUp    = 12,
    DpadDown  = 13,
    DpadLeft  = 14,
    DpadRight = 15,
    Count     = 16,
};

struct PromptGlyphUv {
    float    u0 = 0.0f;
    float    v0 = 0.0f;
    float    u1 = 0.0f;
    float    v1 = 0.0f;
    uint32_t px = 0u;
    uint32_t py = 0u;
    uint32_t pw = 0u;
    uint32_t ph = 0u;
};

struct InlinePromptToken {
    enum class Kind : uint8_t {
        Text        = 0,
        ActionBadge = 1,
    };

    Kind        kind = Kind::Text;
    std::string text{};
};

// ============================================================================
// PromptIconsKit: Zero-Asset Procedural 512x128 RGBA8 Button Prompt Atlas,
//                 Hysteresis Active-Device Detector & [BTN:Action] Token Parser
// ============================================================================
class PromptIconsKit {
public:
    static constexpr uint32_t kAtlasWidth  = 512u;
    static constexpr uint32_t kAtlasHeight = 128u;
    static constexpr uint32_t kTileSize    = 32u;
    static constexpr uint32_t kDeviceRows  = 4u;
    static constexpr uint32_t kGlyphCols   = 16u;

    PromptIconsKit();

    [[nodiscard]] const std::vector<uint8_t>& atlas_rgba8() const noexcept { return atlas_rgba8_; }
    [[nodiscard]] uint32_t atlas_width() const noexcept { return kAtlasWidth; }
    [[nodiscard]] uint32_t atlas_height() const noexcept { return kAtlasHeight; }

    [[nodiscard]] PromptGlyphUv glyph_uv(PromptDevice resolved_device, PromptGlyph glyph) const noexcept;
    [[nodiscard]] PromptGlyph   glyph_for_binding(const InputBinding& binding) const noexcept;

    void set_hysteresis_frames(uint32_t cooldown_frames) noexcept { hysteresis_frames_ = cooldown_frames; }
    [[nodiscard]] uint32_t hysteresis_frames() const noexcept { return hysteresis_frames_; }

    void reset_active_device(PromptDevice device = PromptDevice::KeyboardMouse) noexcept {
        active_device_      = (device == PromptDevice::Auto) ? PromptDevice::KeyboardMouse : device;
        cooldown_remaining_ = 0u;
    }

    PromptDevice update_active_device(const HostInputFrame& prev,
                                      const HostInputFrame& curr,
                                      PromptDevice          preferred_mode = PromptDevice::Auto) noexcept;

    [[nodiscard]] PromptDevice active_device() const noexcept { return active_device_; }

    [[nodiscard]] static std::vector<InlinePromptToken> parse_inline_tokens(std::string_view text);

private:
    void build_procedural_atlas();

    std::vector<uint8_t> atlas_rgba8_{};
    PromptDevice         active_device_      = PromptDevice::KeyboardMouse;
    uint32_t             hysteresis_frames_  = 12u;
    uint32_t             cooldown_remaining_ = 0u;
};

} // namespace ps2::sdk
