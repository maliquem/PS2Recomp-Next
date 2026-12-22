// src/sdk/cursor_kit.cpp

#include "sdk/cursor_kit.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ps2::sdk {
namespace {

void set_px(std::vector<uint8_t>& atlas,
            uint32_t              x,
            uint32_t              y,
            uint8_t               r,
            uint8_t               g,
            uint8_t               b,
            uint8_t               a) noexcept {
    if (x >= CursorKit::kAtlasWidth || y >= CursorKit::kAtlasHeight) return;
    const std::size_t idx = (static_cast<std::size_t>(y) * CursorKit::kAtlasWidth + x) * 4u;
    atlas[idx + 0u] = r;
    atlas[idx + 1u] = g;
    atlas[idx + 2u] = b;
    atlas[idx + 3u] = a;
}

void blend_px(std::vector<uint8_t>& atlas,
              uint32_t              x,
              uint32_t              y,
              uint8_t               r,
              uint8_t               g,
              uint8_t               b,
              float                 cov) noexcept {
    if (x >= CursorKit::kAtlasWidth || y >= CursorKit::kAtlasHeight || cov <= 0.0f) return;
    const std::size_t idx = (static_cast<std::size_t>(y) * CursorKit::kAtlasWidth + x) * 4u;
    const float a_src = std::clamp(cov, 0.0f, 1.0f);
    const float a_dst = static_cast<float>(atlas[idx + 3u]) * (1.0f / 255.0f);
    const float a_out = a_src + a_dst * (1.0f - a_src);
    if (a_out <= 1e-5f) return;
    atlas[idx + 0u] = static_cast<uint8_t>(std::lround(
        (static_cast<float>(r) * a_src + static_cast<float>(atlas[idx + 0u]) * a_dst * (1.0f - a_src)) / a_out));
    atlas[idx + 1u] = static_cast<uint8_t>(std::lround(
        (static_cast<float>(g) * a_src + static_cast<float>(atlas[idx + 1u]) * a_dst * (1.0f - a_src)) / a_out));
    atlas[idx + 2u] = static_cast<uint8_t>(std::lround(
        (static_cast<float>(b) * a_src + static_cast<float>(atlas[idx + 2u]) * a_dst * (1.0f - a_src)) / a_out));
    atlas[idx + 3u] = static_cast<uint8_t>(std::lround(std::clamp(a_out * 255.0f, 0.0f, 255.0f)));
}

float sd_triangle(float px, float py, float x0, float y0, float x1, float y1, float x2, float y2) noexcept {
    auto edge = [&](float ax, float ay, float bx, float by) noexcept {
        const float ex = bx - ax;
        const float ey = by - ay;
        const float wx = px - ax;
        const float wy = py - ay;
        const float len2 = ex * ex + ey * ey;
        const float t = (len2 > 1e-6f) ? std::clamp((wx * ex + wy * ey) / len2, 0.0f, 1.0f) : 0.0f;
        const float dx = wx - ex * t;
        const float dy = wy - ey * t;
        const float d2 = dx * dx + dy * dy;
        const float s  = ex * wy - ey * wx;
        return std::pair<float, float>{d2, s};
    };
    const auto e0 = edge(x0, y0, x1, y1);
    const auto e1 = edge(x1, y1, x2, y2);
    const auto e2 = edge(x2, y2, x0, y0);
    const float min_d = std::sqrt(std::min({e0.first, e1.first, e2.first}));
    const bool inside = (e0.second >= 0.0f && e1.second >= 0.0f && e2.second >= 0.0f) ||
                        (e0.second <= 0.0f && e1.second <= 0.0f && e2.second <= 0.0f);
    return inside ? -min_d : min_d;
}

float sd_seg(float px, float py, float ax, float ay, float bx, float by) noexcept {
    const float ex = bx - ax;
    const float ey = by - ay;
    const float len2 = ex * ex + ey * ey;
    const float t = (len2 > 1e-6f) ? std::clamp(((px - ax) * ex + (py - ay) * ey) / len2, 0.0f, 1.0f) : 0.0f;
    return std::hypot(px - (ax + ex * t), py - (ay + ey * t));
}

void rasterize_arrow(std::vector<uint8_t>& atlas, uint32_t tile_x) noexcept {
    for (uint32_t y = 0u; y < CursorKit::kTileSize; ++y) {
        for (uint32_t x = 0u; x < CursorKit::kTileSize; ++x) {
            const float px = static_cast<float>(x) + 0.5f;
            const float py = static_cast<float>(y) + 0.5f;
            const float d_head = sd_triangle(px, py, 2.0f, 2.0f, 2.0f, 22.0f, 17.0f, 15.0f);
            const float d_tail = sd_seg(px, py, 9.0f, 15.0f, 15.5f, 26.5f) - 1.9f;
            const float d      = std::min(d_head, d_tail);
            if (d < 1.8f) {
                const float outline = std::clamp(1.6f - d, 0.0f, 1.0f);
                blend_px(atlas, tile_x + x, y, 16u, 18u, 26u, outline);
            }
            if (d < 0.6f) {
                const float fill = std::clamp(0.4f - d, 0.0f, 1.0f);
                blend_px(atlas, tile_x + x, y, 250u, 252u, 255u, fill);
            }
        }
    }
}

} // namespace

CursorKit::CursorKit() {
    build_procedural_strip();
}

void CursorKit::build_procedural_strip() {
    atlas_rgba8_.assign(static_cast<std::size_t>(kAtlasWidth) * kAtlasHeight * 4u, 0u);

    // Tile 0: Arrow (hotspot 2,2)
    rasterize_arrow(atlas_rgba8_, 0u * kTileSize);

    // Tile 1: Hand pointer (hotspot 10,2)
    {
        const uint32_t ox = 1u * kTileSize;
        for (uint32_t y = 0u; y < kTileSize; ++y) {
            for (uint32_t x = 0u; x < kTileSize; ++x) {
                const float px = static_cast<float>(x) + 0.5f;
                const float py = static_cast<float>(y) + 0.5f;
                const float d_idx  = sd_seg(px, py, 10.0f, 3.0f, 10.0f, 15.0f) - 2.3f;
                const float d_f2   = sd_seg(px, py, 14.5f, 10.0f, 14.5f, 16.0f) - 2.1f;
                const float d_f3   = sd_seg(px, py, 18.8f, 11.5f, 18.8f, 17.0f) - 2.0f;
                const float d_palm = std::max(std::fabs(px - 14.0f) - 6.5f, std::fabs(py - 19.0f) - 5.0f);
                const float d_thmb = sd_seg(px, py, 5.5f, 15.0f, 9.0f, 20.0f) - 2.1f;
                const float d      = std::min({d_idx, d_f2, d_f3, d_palm, d_thmb});
                if (d < 1.8f) {
                    blend_px(atlas_rgba8_, ox + x, y, 16u, 18u, 26u, std::clamp(1.6f - d, 0.0f, 1.0f));
                }
                if (d < 0.6f) {
                    blend_px(atlas_rgba8_, ox + x, y, 250u, 248u, 240u, std::clamp(0.4f - d, 0.0f, 1.0f));
                }
            }
        }
    }

    // Tile 2: Crosshair (hotspot 16,16)
    {
        const uint32_t ox = 2u * kTileSize;
        for (uint32_t y = 0u; y < kTileSize; ++y) {
            for (uint32_t x = 0u; x < kTileSize; ++x) {
                const float px = static_cast<float>(x) + 0.5f;
                const float py = static_cast<float>(y) + 0.5f;
                const float r  = std::hypot(px - 16.0f, py - 16.0f);
                const float ring = std::fabs(r - 9.5f) - 1.1f;
                const float tick_l = sd_seg(px, py, 3.0f, 16.0f, 8.0f, 16.0f) - 1.0f;
                const float tick_r = sd_seg(px, py, 24.0f, 16.0f, 29.0f, 16.0f) - 1.0f;
                const float tick_t = sd_seg(px, py, 16.0f, 3.0f, 16.0f, 8.0f) - 1.0f;
                const float tick_b = sd_seg(px, py, 16.0f, 24.0f, 16.0f, 29.0f) - 1.0f;
                const float dot    = r - 1.8f;
                const float d      = std::min({ring, tick_l, tick_r, tick_t, tick_b, dot});
                if (d < 1.6f) {
                    blend_px(atlas_rgba8_, ox + x, y, 16u, 18u, 26u, std::clamp(1.5f - d, 0.0f, 1.0f));
                }
                if (d < 0.6f) {
                    blend_px(atlas_rgba8_, ox + x, y, 90u, 235u, 255u, std::clamp(0.4f - d, 0.0f, 1.0f));
                }
            }
        }
    }

    // Tile 3: Custom default fallback = Arrow
    rasterize_arrow(atlas_rgba8_, 3u * kTileSize);
}

void CursorKit::set_custom_rgba8(const uint8_t* rgba32x32, float hot_x, float hot_y) {
    if (rgba32x32 == nullptr) return;
    const uint32_t ox = 3u * kTileSize;
    for (uint32_t y = 0u; y < kTileSize; ++y) {
        for (uint32_t x = 0u; x < kTileSize; ++x) {
            const std::size_t src_idx = (static_cast<std::size_t>(y) * kTileSize + x) * 4u;
            set_px(atlas_rgba8_, ox + x, y,
                   rgba32x32[src_idx + 0u],
                   rgba32x32[src_idx + 1u],
                   rgba32x32[src_idx + 2u],
                   rgba32x32[src_idx + 3u]);
        }
    }
    custom_hot_x_ = hot_x;
    custom_hot_y_ = hot_y;
    ++atlas_revision_;
}

void CursorKit::update(float   dt_sec,
                       float   cursor_vx,
                       float   cursor_vy,
                       float   mouse_dx,
                       float   mouse_dy,
                       uint8_t mouse_buttons,
                       bool    gamepad_active) noexcept {
    if (!enabled_) {
        visible_ = false;
        return;
    }

    pos_x_ = cursor_vx;
    pos_y_ = cursor_vy;

    if (gamepad_active) {
        visible_  = false;
        idle_sec_ = auto_hide_sec_;
        return;
    }

    const float delta = std::hypot(mouse_dx, mouse_dy);
    if (delta >= wake_delta_px_ || mouse_buttons != 0u) {
        visible_  = true;
        idle_sec_ = 0.0f;
    } else if (visible_ && auto_hide_sec_ > 0.0f) {
        idle_sec_ += std::max(0.0f, dt_sec);
        if (idle_sec_ >= auto_hide_sec_) {
            visible_ = false;
        }
    }
}

CursorQuad CursorKit::build_quad(float scale) const noexcept {
    float hot_x = 2.0f;
    float hot_y = 2.0f;
    switch (shape_) {
        case CursorShape::Arrow:     hot_x = 2.0f;          hot_y = 2.0f;          break;
        case CursorShape::Hand:      hot_x = 10.0f;         hot_y = 2.0f;          break;
        case CursorShape::Crosshair: hot_x = 16.0f;         hot_y = 16.0f;         break;
        case CursorShape::Custom:    hot_x = custom_hot_x_; hot_y = custom_hot_y_; break;
        case CursorShape::Count:     break;
    }

    const uint32_t tile = std::min(static_cast<uint32_t>(shape_), 3u);
    const float    sz   = static_cast<float>(kTileSize) * std::max(0.25f, scale);

    CursorQuad q{};
    q.x0      = pos_x_ - hot_x * std::max(0.25f, scale);
    q.y0      = pos_y_ - hot_y * std::max(0.25f, scale);
    q.x1      = q.x0 + sz;
    q.y1      = q.y0 + sz;
    q.u0      = static_cast<float>(tile) * 0.25f;
    q.v0      = 0.0f;
    q.u1      = static_cast<float>(tile + 1u) * 0.25f;
    q.v1      = 1.0f;
    q.visible = visible_ && enabled_;
    return q;
}

} // namespace ps2::sdk
