// src/sdk/prompt_icons.cpp

#include "sdk/prompt_icons.hpp"
#include "sdk/pc_input_kit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace ps2::sdk {
namespace {

constexpr uint32_t pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

void blend_pixel(std::vector<uint8_t>& atlas,
                 uint32_t              atlas_w,
                 int                   x,
                 int                   y,
                 uint8_t               r,
                 uint8_t               g,
                 uint8_t               b,
                 float                 cov) noexcept {
    if (x < 0 || y < 0 || x >= static_cast<int>(atlas_w) || cov <= 0.0f) return;
    const std::size_t idx = (static_cast<std::size_t>(y) * atlas_w + static_cast<std::size_t>(x)) * 4u;
    if (idx + 3u >= atlas.size()) return;

    const float a_src = std::clamp(cov, 0.0f, 1.0f);
    const float a_dst = static_cast<float>(atlas[idx + 3u]) * (1.0f / 255.0f);
    const float a_out = a_src + a_dst * (1.0f - a_src);
    if (a_out <= 1e-5f) return;

    const float sr = static_cast<float>(r);
    const float sg = static_cast<float>(g);
    const float sb = static_cast<float>(b);
    const float dr = static_cast<float>(atlas[idx + 0u]);
    const float dg = static_cast<float>(atlas[idx + 1u]);
    const float db = static_cast<float>(atlas[idx + 2u]);

    atlas[idx + 0u] = static_cast<uint8_t>(std::lround(std::clamp((sr * a_src + dr * a_dst * (1.0f - a_src)) / a_out, 0.0f, 255.0f)));
    atlas[idx + 1u] = static_cast<uint8_t>(std::lround(std::clamp((sg * a_src + dg * a_dst * (1.0f - a_src)) / a_out, 0.0f, 255.0f)));
    atlas[idx + 2u] = static_cast<uint8_t>(std::lround(std::clamp((sb * a_src + db * a_dst * (1.0f - a_src)) / a_out, 0.0f, 255.0f)));
    atlas[idx + 3u] = static_cast<uint8_t>(std::lround(std::clamp(a_out * 255.0f, 0.0f, 255.0f)));
}

float sd_round_box(float px, float py, float cx, float cy, float hx, float hy, float r) noexcept {
    const float dx = std::fabs(px - cx) - (hx - r);
    const float dy = std::fabs(py - cy) - (hy - r);
    const float mx = std::max(dx, 0.0f);
    const float my = std::max(dy, 0.0f);
    return std::hypot(mx, my) + std::min(std::max(dx, dy), 0.0f) - r;
}

float sd_segment(float px, float py, float ax, float ay, float bx, float by) noexcept {
    const float pax = px - ax;
    const float pay = py - ay;
    const float bax = bx - ax;
    const float bay = by - ay;
    const float denom = bax * bax + bay * bay;
    const float h = (denom > 1e-6f) ? std::clamp((pax * bax + pay * bay) / denom, 0.0f, 1.0f) : 0.0f;
    return std::hypot(pax - bax * h, pay - bay * h);
}

void draw_sdf_round_rect(std::vector<uint8_t>& atlas,
                         uint32_t              ox,
                         uint32_t              oy,
                         float                 hx,
                         float                 hy,
                         float                 radius,
                         uint32_t              fill_rgba,
                         uint32_t              border_rgba,
                         float                 border_w = 1.6f) noexcept {
    const uint8_t fr = static_cast<uint8_t>(fill_rgba & 0xFFu);
    const uint8_t fg = static_cast<uint8_t>((fill_rgba >> 8u) & 0xFFu);
    const uint8_t fb = static_cast<uint8_t>((fill_rgba >> 16u) & 0xFFu);
    const uint8_t br = static_cast<uint8_t>(border_rgba & 0xFFu);
    const uint8_t bg = static_cast<uint8_t>((border_rgba >> 8u) & 0xFFu);
    const uint8_t bb = static_cast<uint8_t>((border_rgba >> 16u) & 0xFFu);

    for (uint32_t y = 0u; y < PromptIconsKit::kTileSize; ++y) {
        for (uint32_t x = 0u; x < PromptIconsKit::kTileSize; ++x) {
            const float px = static_cast<float>(x) + 0.5f;
            const float py = static_cast<float>(y) + 0.5f;
            const float d  = sd_round_box(px, py, 16.0f, 16.0f, hx, hy, radius);
            const float fill_cov   = std::clamp(0.5f - d, 0.0f, 1.0f);
            const float border_cov = std::clamp(border_w * 0.5f - std::fabs(d + border_w * 0.5f) + 0.5f, 0.0f, 1.0f);
            if (fill_cov > 0.0f) {
                blend_pixel(atlas, PromptIconsKit::kAtlasWidth, static_cast<int>(ox + x), static_cast<int>(oy + y), fr, fg, fb, fill_cov);
            }
            if (border_cov > 0.0f) {
                blend_pixel(atlas, PromptIconsKit::kAtlasWidth, static_cast<int>(ox + x), static_cast<int>(oy + y), br, bg, bb, border_cov);
            }
        }
    }
}

void draw_sdf_circle_badge(std::vector<uint8_t>& atlas,
                           uint32_t              ox,
                           uint32_t              oy,
                           float                 r,
                           uint32_t              fill_rgba,
                           uint32_t              border_rgba) noexcept {
    draw_sdf_round_rect(atlas, ox, oy, r, r, r, fill_rgba, border_rgba, 1.8f);
}

void draw_sdf_stroke(std::vector<uint8_t>& atlas,
                     uint32_t              ox,
                     uint32_t              oy,
                     float                 ax,
                     float                 ay,
                     float                 bx,
                     float                 by,
                     float                 thickness,
                     uint32_t              rgba) noexcept {
    const uint8_t r = static_cast<uint8_t>(rgba & 0xFFu);
    const uint8_t g = static_cast<uint8_t>((rgba >> 8u) & 0xFFu);
    const uint8_t b = static_cast<uint8_t>((rgba >> 16u) & 0xFFu);
    const float half_t = thickness * 0.5f;
    for (uint32_t y = 0u; y < PromptIconsKit::kTileSize; ++y) {
        for (uint32_t x = 0u; x < PromptIconsKit::kTileSize; ++x) {
            const float d   = sd_segment(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f, ax, ay, bx, by);
            const float cov = std::clamp(half_t + 0.6f - d, 0.0f, 1.0f);
            if (cov > 0.0f) {
                blend_pixel(atlas, PromptIconsKit::kAtlasWidth, static_cast<int>(ox + x), static_cast<int>(oy + y), r, g, b, cov);
            }
        }
    }
}

void draw_mini_char(std::vector<uint8_t>& atlas,
                    uint32_t              ox,
                    uint32_t              oy,
                    float                 cx,
                    float                 cy,
                    char                  ch,
                    float                 scale,
                    uint32_t              rgba) noexcept {
    auto seg = [&](float x0, float y0, float x1, float y1) {
        draw_sdf_stroke(atlas, ox, oy, cx + x0 * scale, cy + y0 * scale, cx + x1 * scale, cy + y1 * scale, 1.6f * scale, rgba);
    };
    switch (ch) {
        case 'A': seg(-2, 3, 0, -3); seg(0, -3, 2, 3); seg(-1.3f, 0.8f, 1.3f, 0.8f); break;
        case 'B': seg(-2, -3, -2, 3); seg(-2, -3, 1.2f, -3); seg(1.2f, -3, 1.8f, -1.5f); seg(1.8f, -1.5f, 1.0f, 0); seg(-2, 0, 1.2f, 0); seg(1.2f, 0, 2, 1.5f); seg(2, 1.5f, 1.2f, 3); seg(1.2f, 3, -2, 3); break;
        case 'C': seg(2, -2, 0.5f, -3); seg(0.5f, -3, -1.5f, -2); seg(-1.5f, -2, -1.5f, 2); seg(-1.5f, 2, 0.5f, 3); seg(0.5f, 3, 2, 2); break;
        case 'D': seg(-2, -3, -2, 3); seg(-2, -3, 0.8f, -3); seg(0.8f, -3, 2, -1.2f); seg(2, -1.2f, 2, 1.2f); seg(2, 1.2f, 0.8f, 3); seg(0.8f, 3, -2, 3); break;
        case 'E': seg(-1.8f, -3, -1.8f, 3); seg(-1.8f, -3, 1.8f, -3); seg(-1.8f, 0, 1.2f, 0); seg(-1.8f, 3, 1.8f, 3); break;
        case 'F': seg(-1.8f, -3, -1.8f, 3); seg(-1.8f, -3, 1.8f, -3); seg(-1.8f, 0, 1.2f, 0); break;
        case 'H': seg(-1.8f, -3, -1.8f, 3); seg(1.8f, -3, 1.8f, 3); seg(-1.8f, 0, 1.8f, 0); break;
        case 'L': seg(-1.6f, -3, -1.6f, 3); seg(-1.6f, 3, 1.8f, 3); break;
        case 'M': seg(-2.2f, 3, -2.2f, -3); seg(-2.2f, -3, 0, 0.5f); seg(0, 0.5f, 2.2f, -3); seg(2.2f, -3, 2.2f, 3); break;
        case 'N': seg(-1.8f, 3, -1.8f, -3); seg(-1.8f, -3, 1.8f, 3); seg(1.8f, 3, 1.8f, -3); break;
        case 'P': seg(-1.8f, 3, -1.8f, -3); seg(-1.8f, -3, 1.5f, -3); seg(1.5f, -3, 1.5f, 0); seg(1.5f, 0, -1.8f, 0); break;
        case 'Q': seg(0, -3, 1.8f, -1.5f); seg(1.8f, -1.5f, 1.8f, 1.5f); seg(1.8f, 1.5f, 0, 3); seg(0, 3, -1.8f, 1.5f); seg(-1.8f, 1.5f, -1.8f, -1.5f); seg(-1.8f, -1.5f, 0, -3); seg(0.5f, 1.2f, 2.2f, 3.2f); break;
        case 'R': seg(-1.8f, 3, -1.8f, -3); seg(-1.8f, -3, 1.4f, -3); seg(1.4f, -3, 1.4f, 0); seg(1.4f, 0, -1.8f, 0); seg(0, 0, 1.8f, 3); break;
        case 'S': seg(1.6f, -2.6f, -1.0f, -3); seg(-1.0f, -3, -1.6f, -1.2f); seg(-1.6f, -1.2f, 1.6f, 1.0f); seg(1.6f, 1.0f, 1.0f, 3); seg(1.0f, 3, -1.8f, 2.6f); break;
        case 'T': seg(0, -3, 0, 3); seg(-2, -3, 2, -3); break;
        case 'W': seg(-2.4f, -3, -1.2f, 3); seg(-1.2f, 3, 0, -0.5f); seg(0, -0.5f, 1.2f, 3); seg(1.2f, 3, 2.4f, -3); break;
        case 'X': seg(-2, -3, 2, 3); seg(2, -3, -2, 3); break;
        case 'Y': seg(-2, -3, 0, 0); seg(2, -3, 0, 0); seg(0, 0, 0, 3); break;
        case '1': seg(0, -3, 0, 3); seg(-1.2f, -2, 0, -3); seg(-1.5f, 3, 1.5f, 3); break;
        case '2': seg(-1.6f, -2, 0, -3); seg(0, -3, 1.6f, -2); seg(1.6f, -2, -1.6f, 3); seg(-1.6f, 3, 1.8f, 3); break;
        case '3': seg(-1.6f, -3, 1.6f, -3); seg(1.6f, -3, 0, 0); seg(0, 0, 1.6f, 1.5f); seg(1.6f, 1.5f, 0, 3); seg(0, 3, -1.6f, 2.5f); break;
        default: break;
    }
}

void draw_mini_label(std::vector<uint8_t>& atlas,
                     uint32_t              ox,
                     uint32_t              oy,
                     std::string_view      label,
                     float                 scale,
                     uint32_t              rgba) noexcept {
    if (label.empty()) return;
    const float spacing = 5.6f * scale;
    const float start_x = 16.0f - 0.5f * static_cast<float>(label.size() - 1u) * spacing;
    for (std::size_t i = 0u; i < label.size(); ++i) {
        draw_mini_char(atlas, ox, oy, start_x + static_cast<float>(i) * spacing, 16.0f, label[i], scale, rgba);
    }
}

uint32_t device_row(PromptDevice d) noexcept {
    switch (d) {
        case PromptDevice::KeyboardMouse: return 0u;
        case PromptDevice::DualSense:     return 1u;
        case PromptDevice::DualShock2:    return 2u;
        case PromptDevice::Xbox:          return 3u;
        case PromptDevice::Auto:          return 0u;
    }
    return 0u;
}

bool has_kbm_activity(const HostInputFrame& prev, const HostInputFrame& curr) noexcept {
    if (std::hypot(curr.mouse_dx, curr.mouse_dy) >= 2.0f || std::fabs(curr.mouse_wheel_y) > 0.05f) {
        return true;
    }
    if ((curr.mouse_buttons & ~prev.mouse_buttons) != 0u || curr.mouse_buttons != 0u) {
        return true;
    }
    for (std::size_t i = 1u; i < curr.keys.size(); ++i) {
        if (curr.keys[i] && !prev.keys[i]) {
            return true;
        }
    }
    return false;
}

bool has_pad_activity(const HostInputFrame& prev, const HostInputFrame& curr) noexcept {
    if (!curr.gamepad.connected) return false;
    if ((curr.gamepad.buttons_mask & ~prev.gamepad.buttons_mask) != 0u || curr.gamepad.buttons_mask != 0u) {
        return true;
    }
    if (curr.gamepad.lt > 0.25f || curr.gamepad.rt > 0.25f) {
        return true;
    }
    const float max_stick = std::max({
        std::fabs(curr.gamepad.lx),
        std::fabs(curr.gamepad.ly),
        std::fabs(curr.gamepad.rx),
        std::fabs(curr.gamepad.ry),
    });
    return max_stick > 0.30f;
}

} // namespace

PromptIconsKit::PromptIconsKit() {
    build_procedural_atlas();
}

void PromptIconsKit::build_procedural_atlas() {
    atlas_rgba8_.assign(static_cast<std::size_t>(kAtlasWidth) * kAtlasHeight * 4u, 0u);

    const uint32_t kBgKey      = pack_rgba8(38u, 42u, 52u, 255u);
    const uint32_t kBorderKey  = pack_rgba8(210u, 218u, 232u, 255u);
    const uint32_t kTextWhite  = pack_rgba8(248u, 250u, 255u, 255u);
    const uint32_t kDsDark     = pack_rgba8(28u, 32u, 40u, 255u);
    const uint32_t kDsBorder   = pack_rgba8(228u, 234u, 244u, 255u);

    // Row 0: Keyboard & Mouse
    static constexpr std::array<const char*, 16> kKbmLabels = {
        "ENT", "ESC", "Q", "TAB", "1", "2", "SHF", "SPC",
        "BKS", "F1", "LMB", "RMB", "W", "S", "A", "D"
    };
    for (uint32_t g = 0u; g < kGlyphCols; ++g) {
        const uint32_t ox = g * kTileSize;
        const uint32_t oy = 0u * kTileSize;
        if (g == static_cast<uint32_t>(PromptGlyph::L3) || g == static_cast<uint32_t>(PromptGlyph::R3)) {
            // Mouse silhouette
            draw_sdf_round_rect(atlas_rgba8_, ox, oy, 9.5f, 12.5f, 6.0f, kBgKey, kBorderKey, 1.5f);
            draw_sdf_stroke(atlas_rgba8_, ox, oy, 16.0f, 4.0f, 16.0f, 15.0f, 1.2f, kBorderKey);
            draw_sdf_stroke(atlas_rgba8_, ox, oy, 7.0f, 15.0f, 25.0f, 15.0f, 1.2f, kBorderKey);
            const uint32_t accent = pack_rgba8(80u, 195u, 255u, 255u);
            if (g == static_cast<uint32_t>(PromptGlyph::L3)) {
                draw_sdf_stroke(atlas_rgba8_, ox, oy, 11.5f, 9.5f, 11.5f, 11.5f, 4.2f, accent);
            } else {
                draw_sdf_stroke(atlas_rgba8_, ox, oy, 20.5f, 9.5f, 20.5f, 11.5f, 4.2f, accent);
            }
        } else {
            const float hx = (std::strlen(kKbmLabels[g]) >= 3u) ? 13.5f : 12.0f;
            draw_sdf_round_rect(atlas_rgba8_, ox, oy, hx, 11.5f, 4.0f, kBgKey, kBorderKey, 1.5f);
            const float sc = (std::strlen(kKbmLabels[g]) >= 3u) ? 0.85f : 1.15f;
            draw_mini_label(atlas_rgba8_, ox, oy, kKbmLabels[g], sc, kTextWhite);
        }
    }

    // Row 1 (DualSense monochrome high-contrast) & Row 2 (DualShock 2 colored)
    for (uint32_t row : {1u, 2u}) {
        const bool ds2_color = (row == 2u);
        const uint32_t c_cross    = ds2_color ? pack_rgba8(110u, 165u, 255u, 255u) : kTextWhite;
        const uint32_t c_circle   = ds2_color ? pack_rgba8(255u, 105u, 105u, 255u) : kTextWhite;
        const uint32_t c_square   = ds2_color ? pack_rgba8(235u, 130u, 225u, 255u) : kTextWhite;
        const uint32_t c_triangle = ds2_color ? pack_rgba8(90u, 230u, 165u, 255u)  : kTextWhite;

        for (uint32_t g = 0u; g < kGlyphCols; ++g) {
            const uint32_t ox = g * kTileSize;
            const uint32_t oy = row * kTileSize;
            switch (static_cast<PromptGlyph>(g)) {
                case PromptGlyph::South:
                    draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, kDsDark, kDsBorder);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 10.5f, 10.5f, 21.5f, 21.5f, 2.2f, c_cross);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 21.5f, 10.5f, 10.5f, 21.5f, 2.2f, c_cross);
                    break;
                case PromptGlyph::East:
                    draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, kDsDark, kDsBorder);
                    draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 6.5f, pack_rgba8(28, 32, 40, 0), c_circle);
                    break;
                case PromptGlyph::West:
                    draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, kDsDark, kDsBorder);
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 5.8f, 5.8f, 0.8f, pack_rgba8(28, 32, 40, 0), c_square, 2.0f);
                    break;
                case PromptGlyph::North:
                    draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, kDsDark, kDsBorder);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 16.0f, 9.5f, 22.0f, 20.5f, 2.1f, c_triangle);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 22.0f, 20.5f, 10.0f, 20.5f, 2.1f, c_triangle);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 10.0f, 20.5f, 16.0f, 9.5f, 2.1f, c_triangle);
                    break;
                case PromptGlyph::L1:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 13.0f, 9.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                    draw_mini_label(atlas_rgba8_, ox, oy, "L1", 1.0f, kTextWhite);
                    break;
                case PromptGlyph::R1:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 13.0f, 9.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                    draw_mini_label(atlas_rgba8_, ox, oy, "R1", 1.0f, kTextWhite);
                    break;
                case PromptGlyph::L2:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 12.5f, 11.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                    draw_mini_label(atlas_rgba8_, ox, oy, "L2", 1.0f, kTextWhite);
                    break;
                case PromptGlyph::R2:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 12.5f, 11.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                    draw_mini_label(atlas_rgba8_, ox, oy, "R2", 1.0f, kTextWhite);
                    break;
                case PromptGlyph::Select:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 13.0f, 8.5f, 3.0f, kDsDark, kDsBorder, 1.5f);
                    draw_mini_label(atlas_rgba8_, ox, oy, "SEL", 0.8f, kTextWhite);
                    break;
                case PromptGlyph::Start:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 13.0f, 8.5f, 3.0f, kDsDark, kDsBorder, 1.5f);
                    draw_mini_label(atlas_rgba8_, ox, oy, "STR", 0.8f, kTextWhite);
                    break;
                case PromptGlyph::L3:
                    draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 11.5f, kDsDark, kDsBorder);
                    draw_mini_label(atlas_rgba8_, ox, oy, "L3", 0.95f, kTextWhite);
                    break;
                case PromptGlyph::R3:
                    draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 11.5f, kDsDark, kDsBorder);
                    draw_mini_label(atlas_rgba8_, ox, oy, "R3", 0.95f, kTextWhite);
                    break;
                case PromptGlyph::DpadUp:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 11.5f, 11.5f, 3.0f, kDsDark, kDsBorder, 1.4f);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 16.0f, 8.5f, 10.5f, 18.5f, 2.2f, kTextWhite);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 16.0f, 8.5f, 21.5f, 18.5f, 2.2f, kTextWhite);
                    break;
                case PromptGlyph::DpadDown:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 11.5f, 11.5f, 3.0f, kDsDark, kDsBorder, 1.4f);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 16.0f, 23.5f, 10.5f, 13.5f, 2.2f, kTextWhite);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 16.0f, 23.5f, 21.5f, 13.5f, 2.2f, kTextWhite);
                    break;
                case PromptGlyph::DpadLeft:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 11.5f, 11.5f, 3.0f, kDsDark, kDsBorder, 1.4f);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 8.5f, 16.0f, 18.5f, 10.5f, 2.2f, kTextWhite);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 8.5f, 16.0f, 18.5f, 21.5f, 2.2f, kTextWhite);
                    break;
                case PromptGlyph::DpadRight:
                    draw_sdf_round_rect(atlas_rgba8_, ox, oy, 11.5f, 11.5f, 3.0f, kDsDark, kDsBorder, 1.4f);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 23.5f, 16.0f, 13.5f, 10.5f, 2.2f, kTextWhite);
                    draw_sdf_stroke(atlas_rgba8_, ox, oy, 23.5f, 16.0f, 13.5f, 21.5f, 2.2f, kTextWhite);
                    break;
                case PromptGlyph::Count:
                    break;
            }
        }
    }

    // Row 3: Xbox colored ABXY + bumpers/triggers
    for (uint32_t g = 0u; g < kGlyphCols; ++g) {
        const uint32_t ox = g * kTileSize;
        const uint32_t oy = 3u * kTileSize;
        switch (static_cast<PromptGlyph>(g)) {
            case PromptGlyph::South:
                draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, pack_rgba8(32, 135, 58, 255), kDsBorder);
                draw_mini_label(atlas_rgba8_, ox, oy, "A", 1.25f, kTextWhite);
                break;
            case PromptGlyph::East:
                draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, pack_rgba8(175, 42, 42, 255), kDsBorder);
                draw_mini_label(atlas_rgba8_, ox, oy, "B", 1.25f, kTextWhite);
                break;
            case PromptGlyph::West:
                draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, pack_rgba8(36, 102, 185, 255), kDsBorder);
                draw_mini_label(atlas_rgba8_, ox, oy, "X", 1.25f, kTextWhite);
                break;
            case PromptGlyph::North:
                draw_sdf_circle_badge(atlas_rgba8_, ox, oy, 12.0f, pack_rgba8(190, 148, 28, 255), kDsBorder);
                draw_mini_label(atlas_rgba8_, ox, oy, "Y", 1.25f, kTextWhite);
                break;
            case PromptGlyph::L1:
                draw_sdf_round_rect(atlas_rgba8_, ox, oy, 13.0f, 9.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                draw_mini_label(atlas_rgba8_, ox, oy, "LB", 1.0f, kTextWhite);
                break;
            case PromptGlyph::R1:
                draw_sdf_round_rect(atlas_rgba8_, ox, oy, 13.0f, 9.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                draw_mini_label(atlas_rgba8_, ox, oy, "RB", 1.0f, kTextWhite);
                break;
            case PromptGlyph::L2:
                draw_sdf_round_rect(atlas_rgba8_, ox, oy, 12.5f, 11.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                draw_mini_label(atlas_rgba8_, ox, oy, "LT", 1.0f, kTextWhite);
                break;
            case PromptGlyph::R2:
                draw_sdf_round_rect(atlas_rgba8_, ox, oy, 12.5f, 11.5f, 4.5f, kDsDark, kDsBorder, 1.5f);
                draw_mini_label(atlas_rgba8_, ox, oy, "RT", 1.0f, kTextWhite);
                break;
            default: {
                // Copy D-pad / L3 / R3 / Select / Start cleanly from DualSense row
                const uint32_t src_oy = 1u * kTileSize;
                for (uint32_t y = 0u; y < kTileSize; ++y) {
                    const std::size_t src_idx = (static_cast<std::size_t>(src_oy + y) * kAtlasWidth + ox) * 4u;
                    const std::size_t dst_idx = (static_cast<std::size_t>(oy + y) * kAtlasWidth + ox) * 4u;
                    std::memcpy(atlas_rgba8_.data() + dst_idx, atlas_rgba8_.data() + src_idx, kTileSize * 4u);
                }
                break;
            }
        }
    }
}

PromptGlyphUv PromptIconsKit::glyph_uv(PromptDevice resolved_device, PromptGlyph glyph) const noexcept {
    const uint32_t row = device_row(resolved_device);
    const uint32_t col = std::min(static_cast<uint32_t>(glyph), kGlyphCols - 1u);
    const uint32_t px  = col * kTileSize;
    const uint32_t py  = row * kTileSize;

    PromptGlyphUv uv{};
    uv.px = px;
    uv.py = py;
    uv.pw = kTileSize;
    uv.ph = kTileSize;
    uv.u0 = static_cast<float>(px) / static_cast<float>(kAtlasWidth);
    uv.v0 = static_cast<float>(py) / static_cast<float>(kAtlasHeight);
    uv.u1 = static_cast<float>(px + kTileSize) / static_cast<float>(kAtlasWidth);
    uv.v1 = static_cast<float>(py + kTileSize) / static_cast<float>(kAtlasHeight);
    return uv;
}

PromptGlyph PromptIconsKit::glyph_for_binding(const InputBinding& binding) const noexcept {
    if (binding.kind == BindingKind::GamepadBtn) {
        const uint32_t bit = binding.code;
        if (bit == static_cast<uint32_t>(GamepadButton::South))     return PromptGlyph::South;
        if (bit == static_cast<uint32_t>(GamepadButton::East))      return PromptGlyph::East;
        if (bit == static_cast<uint32_t>(GamepadButton::West))      return PromptGlyph::West;
        if (bit == static_cast<uint32_t>(GamepadButton::North))     return PromptGlyph::North;
        if (bit == static_cast<uint32_t>(GamepadButton::L1))        return PromptGlyph::L1;
        if (bit == static_cast<uint32_t>(GamepadButton::R1))        return PromptGlyph::R1;
        if (bit == static_cast<uint32_t>(GamepadButton::L2Btn))     return PromptGlyph::L2;
        if (bit == static_cast<uint32_t>(GamepadButton::R2Btn))     return PromptGlyph::R2;
        if (bit == static_cast<uint32_t>(GamepadButton::Select))    return PromptGlyph::Select;
        if (bit == static_cast<uint32_t>(GamepadButton::Start))     return PromptGlyph::Start;
        if (bit == static_cast<uint32_t>(GamepadButton::L3))        return PromptGlyph::L3;
        if (bit == static_cast<uint32_t>(GamepadButton::R3))        return PromptGlyph::R3;
        if (bit == static_cast<uint32_t>(GamepadButton::DpadUp))    return PromptGlyph::DpadUp;
        if (bit == static_cast<uint32_t>(GamepadButton::DpadDown))  return PromptGlyph::DpadDown;
        if (bit == static_cast<uint32_t>(GamepadButton::DpadLeft))  return PromptGlyph::DpadLeft;
        if (bit == static_cast<uint32_t>(GamepadButton::DpadRight)) return PromptGlyph::DpadRight;
        return PromptGlyph::South;
    }

    if (binding.kind == BindingKind::MouseBtn) {
        if (binding.code == static_cast<uint32_t>(MouseButton::Rmb)) return PromptGlyph::R3;
        return PromptGlyph::L3;
    }

    if (binding.kind == BindingKind::Key) {
        switch (static_cast<KeyCode>(binding.code)) {
            case KeyCode::Return:
            case KeyCode::E:         return PromptGlyph::South;
            case KeyCode::Escape:    return PromptGlyph::East;
            case KeyCode::Q:         return PromptGlyph::West;
            case KeyCode::Tab:       return PromptGlyph::North;
            case KeyCode::Num1:      return PromptGlyph::L1;
            case KeyCode::Num2:      return PromptGlyph::R1;
            case KeyCode::LShift:
            case KeyCode::RShift:    return PromptGlyph::L2;
            case KeyCode::Space:     return PromptGlyph::R2;
            case KeyCode::Backspace: return PromptGlyph::Select;
            case KeyCode::F1:        return PromptGlyph::Start;
            case KeyCode::W:
            case KeyCode::Up:        return PromptGlyph::DpadUp;
            case KeyCode::S:
            case KeyCode::Down:      return PromptGlyph::DpadDown;
            case KeyCode::A:
            case KeyCode::Left:      return PromptGlyph::DpadLeft;
            case KeyCode::D:
            case KeyCode::Right:     return PromptGlyph::DpadRight;
            default:                 return PromptGlyph::South;
        }
    }
    return PromptGlyph::South;
}

PromptDevice PromptIconsKit::update_active_device(const HostInputFrame& prev,
                                                  const HostInputFrame& curr,
                                                  PromptDevice          preferred_mode) noexcept {
    if (preferred_mode != PromptDevice::Auto) {
        active_device_      = preferred_mode;
        cooldown_remaining_ = 0u;
        return active_device_;
    }

    if (cooldown_remaining_ > 0u) {
        --cooldown_remaining_;
        return active_device_;
    }

    const bool kbm = has_kbm_activity(prev, curr);
    const bool pad = has_pad_activity(prev, curr);

    if (pad && !kbm) {
        const PromptDevice target =
            (curr.gamepad.hardware_kind != PromptDevice::Auto &&
             curr.gamepad.hardware_kind != PromptDevice::KeyboardMouse)
                ? curr.gamepad.hardware_kind
                : PromptDevice::Xbox;
        if (active_device_ != target) {
            active_device_      = target;
            cooldown_remaining_ = hysteresis_frames_;
        }
    } else if (kbm && !pad) {
        if (active_device_ != PromptDevice::KeyboardMouse) {
            active_device_      = PromptDevice::KeyboardMouse;
            cooldown_remaining_ = hysteresis_frames_;
        }
    }
    return active_device_;
}

std::vector<InlinePromptToken> PromptIconsKit::parse_inline_tokens(std::string_view text) {
    std::vector<InlinePromptToken> tokens;
    std::size_t pos = 0u;
    while (pos < text.size()) {
        const std::size_t open = text.find("[BTN:", pos);
        if (open == std::string_view::npos) {
            if (pos < text.size()) {
                tokens.push_back({InlinePromptToken::Kind::Text, std::string(text.substr(pos))});
            }
            break;
        }
        if (open > pos) {
            tokens.push_back({InlinePromptToken::Kind::Text, std::string(text.substr(pos, open - pos))});
        }
        const std::size_t close = text.find(']', open + 5u);
        if (close == std::string_view::npos) {
            tokens.push_back({InlinePromptToken::Kind::Text, std::string(text.substr(open))});
            break;
        }
        const std::string_view action_name = text.substr(open + 5u, close - (open + 5u));
        tokens.push_back({InlinePromptToken::Kind::ActionBadge, std::string(action_name)});
        pos = close + 1u;
    }
    return tokens;
}

} // namespace ps2::sdk
