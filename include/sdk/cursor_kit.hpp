// include/sdk/cursor_kit.hpp
#pragma once

#include <cstdint>
#include <vector>

namespace ps2::sdk {

enum class CursorShape : uint8_t {
    Arrow     = 0,
    Hand      = 1,
    Crosshair = 2,
    Custom    = 3,
    Count     = 4,
};

struct CursorQuad {
    float x0      = 0.0f;
    float y0      = 0.0f;
    float x1      = 0.0f;
    float y1      = 0.0f;
    float u0      = 0.0f;
    float v0      = 0.0f;
    float u1      = 0.0f;
    float v1      = 0.0f;
    bool  visible = false;
};

// ============================================================================
// CursorKit: Procedural 128x32 RGBA8 Cursor Strip + Auto-Hide & Delta Wake
// ============================================================================
class CursorKit {
public:
    static constexpr uint32_t kAtlasWidth  = 128u; // 4 tiles x 32 px
    static constexpr uint32_t kAtlasHeight = 32u;
    static constexpr uint32_t kTileSize    = 32u;

    CursorKit();

    [[nodiscard]] const std::vector<uint8_t>& atlas_rgba8() const noexcept { return atlas_rgba8_; }
    [[nodiscard]] uint32_t atlas_width() const noexcept { return kAtlasWidth; }
    [[nodiscard]] uint32_t atlas_height() const noexcept { return kAtlasHeight; }
    [[nodiscard]] uint32_t atlas_revision() const noexcept { return atlas_revision_; }

    void set_custom_rgba8(const uint8_t* rgba32x32, float hot_x, float hot_y);

    void set_shape(CursorShape shape) noexcept { shape_ = shape; }
    [[nodiscard]] CursorShape shape() const noexcept { return shape_; }

    void set_enabled(bool enabled) noexcept {
        enabled_ = enabled;
        if (!enabled_) {
            visible_ = false;
        }
    }
    [[nodiscard]] bool is_enabled() const noexcept { return enabled_; }

    void set_auto_hide_sec(float sec) noexcept { auto_hide_sec_ = sec; }
    [[nodiscard]] float auto_hide_sec() const noexcept { return auto_hide_sec_; }

    void set_wake_delta_px(float px) noexcept { wake_delta_px_ = (px > 0.0f) ? px : 0.1f; }
    [[nodiscard]] float wake_delta_px() const noexcept { return wake_delta_px_; }

    void update(float   dt_sec,
                float   cursor_vx,
                float   cursor_vy,
                float   mouse_dx,
                float   mouse_dy,
                uint8_t mouse_buttons,
                bool    gamepad_active) noexcept;

    [[nodiscard]] bool       is_visible() const noexcept { return visible_; }
    [[nodiscard]] CursorQuad build_quad(float scale = 1.0f) const noexcept;

private:
    void build_procedural_strip();

    std::vector<uint8_t> atlas_rgba8_{};
    uint32_t             atlas_revision_ = 1u;
    CursorShape          shape_          = CursorShape::Arrow;
    bool                 enabled_        = true;
    bool                 visible_        = false;
    float                pos_x_          = 320.0f;
    float                pos_y_          = 224.0f;
    float                idle_sec_       = 0.0f;
    float                auto_hide_sec_  = 3.0f;
    float                wake_delta_px_  = 2.5f;
    float                custom_hot_x_   = 2.0f;
    float                custom_hot_y_   = 2.0f;
};

} // namespace ps2::sdk
