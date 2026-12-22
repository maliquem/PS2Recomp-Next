// include/sdk/ps2_port_sdk.hpp
#pragma once

#include "sdk/cursor_kit.hpp"
#include "sdk/hook_registry.hpp"
#include "sdk/l10n_overlay_kit.hpp"
#include "sdk/native_menu_kit.hpp"
#include "sdk/pc_input_kit.hpp"
#include "sdk/prompt_icons.hpp"

#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_gs_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ps2::sdk {

// Convenience aggregate owning the full 6-module PC Port SDK
struct PortSdkSuite {
    HookRegistry   hooks{};
    PcInputKit     input{};
    PromptIconsKit prompt_icons{};
    CursorKit      cursor{};
    L10nOverlayKit l10n{};
    NativeMenuKit  menu{};
};

#if PS2_HAS_VULKAN_HEADERS

// ============================================================================
// GsPrimitiveUiDrawer: Renders NativeMenuKit / VWF Text / PromptIcons / Cursor
//                      directly onto VkGsRenderer as semantic UI_2D sprites.
// ============================================================================
class GsPrimitiveUiDrawer {
public:
    static constexpr uint32_t kDefaultFontTbp0   = 9600u;  // 512x256 RGBA8 = 2048 blocks
    static constexpr uint32_t kDefaultPromptTbp0 = 11648u; // 512x128 RGBA8 = 1024 blocks
    static constexpr uint32_t kDefaultCursorTbp0 = 12672u; // 128x32  RGBA8 = 64 blocks

    GsPrimitiveUiDrawer() = default;

    bool init(ps2::gs_vk::VkGsRenderer& renderer,
              const L10nOverlayKit&     l10n,
              const PromptIconsKit&     icons,
              const CursorKit&          cursor,
              uint32_t                  base_tbp0 = kDefaultFontTbp0) {
        renderer_    = &renderer;
        l10n_        = &l10n;
        icons_       = &icons;
        cursor_      = &cursor;
        font_tbp0_   = base_tbp0;
        prompt_tbp0_ = base_tbp0 + 2048u;
        cursor_tbp0_ = base_tbp0 + 3072u;
        return upload_all_atlases();
    }

    bool upload_all_atlases() {
        if (renderer_ == nullptr || l10n_ == nullptr || icons_ == nullptr || cursor_ == nullptr) {
            return false;
        }
        bool ok = true;
        ok = ok && upload_atlas_ps2(font_tbp0_, 8u,
                                    L10nOverlayKit::kFontAtlasWidth,
                                    L10nOverlayKit::kFontAtlasHeight,
                                    l10n_->font_atlas_rgba8(), font_tex_id_);
        ok = ok && upload_atlas_ps2(prompt_tbp0_, 8u,
                                    PromptIconsKit::kAtlasWidth,
                                    PromptIconsKit::kAtlasHeight,
                                    icons_->atlas_rgba8(), prompt_tex_id_);
        ok = ok && upload_atlas_ps2(cursor_tbp0_, 2u,
                                    CursorKit::kAtlasWidth,
                                    CursorKit::kAtlasHeight,
                                    cursor_->atlas_rgba8(), cursor_tex_id_);
        last_cursor_rev_ = cursor_->atlas_revision();
        return ok;
    }

    void sync_cursor_if_dirty() {
        if (renderer_ != nullptr && cursor_ != nullptr && cursor_->atlas_revision() != last_cursor_rev_) {
            (void)upload_atlas_ps2(cursor_tbp0_, 2u,
                                   CursorKit::kAtlasWidth,
                                   CursorKit::kAtlasHeight,
                                   cursor_->atlas_rgba8(), cursor_tex_id_);
            last_cursor_rev_ = cursor_->atlas_revision();
        }
    }

    void set_viewport_scissor(uint32_t fb_w, uint32_t fb_h) noexcept {
        fb_w_ = (fb_w > 0u) ? fb_w : 1u;
        fb_h_ = (fb_h > 0u) ? fb_h : 1u;
    }

    void draw_rect(float x, float y, float w, float h, uint32_t rgba8) {
        if (renderer_ == nullptr || w <= 0.0f || h <= 0.0f) return;
        const uint8_t a_u8 = static_cast<uint8_t>((rgba8 >> 24u) & 0xFFu);
        ps2::gs_vk::GsContextRegs regs = make_ui_regs(false);
        regs.alpha_c   = 2u; // FIX alpha factor so out_color.a keeps [0..255] for ui_compose
        regs.alpha_fix = static_cast<uint8_t>((static_cast<uint32_t>(a_u8) * 128u + 127u) / 255u);
        const auto v0 = make_vtx(x, y, rgba8, 0.0f, 0.0f);
        const auto v1 = make_vtx(x + w, y + h, rgba8, 0.0f, 0.0f);
        renderer_->submit_sprite(regs, v0, v1, 0.0f, 0.0f, 0u, 0u, kUiDrawTag);
    }

    void draw_uv_quad(AtlasKind atlas,
                      float     x,
                      float     y,
                      float     w,
                      float     h,
                      float     u0,
                      float     v0,
                      float     u1,
                      float     v1,
                      uint32_t  rgba8) {
        if (renderer_ == nullptr || w <= 0.0f || h <= 0.0f) return;
        sync_cursor_if_dirty();
        uint32_t tex_id = font_tex_id_;
        uint32_t tex_w  = L10nOverlayKit::kFontAtlasWidth;
        uint32_t tex_h  = L10nOverlayKit::kFontAtlasHeight;
        if (atlas == AtlasKind::PromptIcons) {
            tex_id = prompt_tex_id_;
            tex_w  = PromptIconsKit::kAtlasWidth;
            tex_h  = PromptIconsKit::kAtlasHeight;
        } else if (atlas == AtlasKind::Cursor) {
            tex_id = cursor_tex_id_;
            tex_w  = CursorKit::kAtlasWidth;
            tex_h  = CursorKit::kAtlasHeight;
        }

        ps2::gs_vk::GsContextRegs regs = make_ui_regs(true);
        const uint32_t mod_col = to_ps2_modulate_rgba(rgba8);
        const auto gv0 = make_vtx(x, y, mod_col, u0, v0);
        const auto gv1 = make_vtx(x + w, y + h, mod_col, u1, v1);
        renderer_->submit_sprite(regs, gv0, gv1, 0.0f, 0.0f, tex_id, 1u, kUiDrawTag, tex_w, tex_h);
    }

    void draw_text(float            x,
                   float            y,
                   std::string_view utf8_text,
                   float            scale,
                   uint32_t         rgba8,
                   const PcInputKit* input = nullptr) {
        if (renderer_ == nullptr || l10n_ == nullptr) return;
        VwfLayoutStyle style{};
        style.x           = x;
        style.y           = y;
        style.scale       = scale;
        style.color_rgba8 = rgba8;
        const VwfLayoutResult layout = l10n_->layout_text(utf8_text, style, icons_, input);
        for (const VwfQuad& q : layout.quads) {
            const AtlasKind ak = (q.atlas == VwfQuad::Atlas::PromptIcons) ? AtlasKind::PromptIcons : AtlasKind::FontVwf;
            draw_uv_quad(ak, q.x0, q.y0, q.x1 - q.x0, q.y1 - q.y0, q.u0, q.v0, q.u1, q.v1, q.rgba8);
        }
    }

    [[nodiscard]] NativeOptionsBackend make_backend(const PcInputKit* input = nullptr) noexcept {
        last_input_ = input;
        NativeOptionsBackend b{};
        b.user_data    = this;
        b.draw_rect    = &GsPrimitiveUiDrawer::cb_draw_rect;
        b.draw_text    = &GsPrimitiveUiDrawer::cb_draw_text;
        b.draw_uv_quad = &GsPrimitiveUiDrawer::cb_draw_uv_quad;
        return b;
    }

    [[nodiscard]] uint32_t font_tex_id() const noexcept { return font_tex_id_; }
    [[nodiscard]] uint32_t prompt_tex_id() const noexcept { return prompt_tex_id_; }
    [[nodiscard]] uint32_t cursor_tex_id() const noexcept { return cursor_tex_id_; }

private:
    static constexpr uint32_t kUiDrawTag = static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D);

    static void cb_draw_rect(void* user, float x, float y, float w, float h, uint32_t rgba8, NativeUiLayer) {
        static_cast<GsPrimitiveUiDrawer*>(user)->draw_rect(x, y, w, h, rgba8);
    }

    static void cb_draw_text(void*            user,
                             float            x,
                             float            y,
                             std::string_view utf8_text,
                             float            scale,
                             uint32_t         rgba8,
                             NativeUiLayer) {
        auto* self = static_cast<GsPrimitiveUiDrawer*>(user);
        self->draw_text(x, y, utf8_text, scale, rgba8, self->last_input_);
    }

    static void cb_draw_uv_quad(void*         user,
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
                                NativeUiLayer) {
        static_cast<GsPrimitiveUiDrawer*>(user)->draw_uv_quad(atlas, x, y, w, h, u0, v0, u1, v1, rgba8);
    }

    [[nodiscard]] ps2::gs_vk::GsContextRegs make_ui_regs(bool textured) const noexcept {
        ps2::gs_vk::GsContextRegs r{};
        r.iip             = false;
        r.tme             = textured;
        r.tcc             = true;
        r.tfx             = 0u; // MODULATE
        r.abe_enabled     = true;
        r.alpha_a         = 0u;
        r.alpha_b         = 1u;
        r.alpha_c         = 0u;
        r.alpha_d         = 1u;
        r.zte_enabled     = false;
        r.clamp_region[2] = (fb_w_ - 1u) << 16u;
        r.clamp_region[3] = (fb_h_ - 1u) << 16u;
        return r;
    }

    [[nodiscard]] static uint32_t to_ps2_modulate_rgba(uint32_t rgba8) noexcept {
        const uint32_t r = (((rgba8 & 0xFFu) * 128u + 127u) / 255u);
        const uint32_t g = ((((rgba8 >> 8u) & 0xFFu) * 128u + 127u) / 255u);
        const uint32_t b = ((((rgba8 >> 16u) & 0xFFu) * 128u + 127u) / 255u);
        const uint32_t a = ((((rgba8 >> 24u) & 0xFFu) * 128u + 127u) / 255u);
        return r | (g << 8u) | (b << 16u) | (a << 24u);
    }

    [[nodiscard]] static ps2::gs_vk::GsVertexHighRes make_vtx(
        float x, float y, uint32_t rgba, float s, float t) noexcept {
        ps2::gs_vk::GsVertexHighRes v{};
        v.pos_xy[0] = x;
        v.pos_xy[1] = y;
        v.pos_z     = 1.0f;
        v.q         = 1.0f;
        v.st[0]     = s;
        v.st[1]     = t;
        v.rgba      = rgba;
        v.fog_flags = 0u;
        return v;
    }

    bool upload_atlas_ps2(uint32_t                    tbp0,
                          uint32_t                    tbw,
                          uint32_t                    w,
                          uint32_t                    h,
                          const std::vector<uint8_t>& src_rgba8,
                          uint32_t&                   out_tex_id) {
        if (src_rgba8.size() != static_cast<std::size_t>(w) * h * 4u) return false;
        if (!renderer_->upload_vram_swizzled(tbp0, tbw, 0x00u, 0u, 0u, w, h, src_rgba8.data(), src_rgba8.size())) {
            return false;
        }
        bool is_rtt = false;
        out_tex_id = renderer_->resolve_texture(tbp0, tbw, 0x00u, 0u, 0u, 0u, 0u, 0x80u, w, h, is_rtt);
        return out_tex_id != 0u;
    }

    ps2::gs_vk::VkGsRenderer* renderer_        = nullptr;
    const L10nOverlayKit*     l10n_            = nullptr;
    const PromptIconsKit*     icons_           = nullptr;
    const CursorKit*          cursor_          = nullptr;
    const PcInputKit*         last_input_      = nullptr;
    uint32_t                  fb_w_            = 640u;
    uint32_t                  fb_h_            = 448u;
    uint32_t                  font_tbp0_       = kDefaultFontTbp0;
    uint32_t                  prompt_tbp0_     = kDefaultPromptTbp0;
    uint32_t                  cursor_tbp0_     = kDefaultCursorTbp0;
    uint32_t                  font_tex_id_     = 0u;
    uint32_t                  prompt_tex_id_   = 0u;
    uint32_t                  cursor_tex_id_   = 0u;
    uint32_t                  last_cursor_rev_ = 0u;
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::sdk
