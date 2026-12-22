// include/sdk/l10n_overlay_kit.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ps2::sdk {

class PcInputKit;
class PromptIconsKit;

struct L10nEntry {
    std::string id{};
    std::string source{};
    std::string translation{};
    std::string context{};
};

enum class TextAlign : uint8_t {
    Left   = 0,
    Center = 1,
    Right  = 2,
};

struct VwfLayoutStyle {
    float     x              = 0.0f;
    float     y              = 0.0f;
    float     max_width_px   = 0.0f; // <= 0 disables word-wrap
    float     scale          = 1.0f;
    float     line_height_px = 0.0f; // <= 0 uses 30.0f * scale
    TextAlign align          = TextAlign::Left;
    uint32_t  color_rgba8    = 0xFFFFFFFFu;
    float     icon_size_px   = 22.0f;
};

struct VwfQuad {
    enum class Atlas : uint8_t {
        Font        = 0,
        PromptIcons = 1,
    };

    Atlas    atlas     = Atlas::Font;
    float    x0        = 0.0f;
    float    y0        = 0.0f;
    float    x1        = 0.0f;
    float    y1        = 0.0f;
    float    u0        = 0.0f;
    float    v0        = 0.0f;
    float    u1        = 0.0f;
    float    v1        = 0.0f;
    uint32_t rgba8     = 0xFFFFFFFFu;
    uint32_t codepoint = 0u;
};

struct VwfLayoutResult {
    std::vector<VwfQuad> quads{};
    float                total_width_px  = 0.0f;
    float                total_height_px = 0.0f;
    uint32_t             line_count      = 0u;
};

struct VwfGlyphMetrics {
    uint32_t codepoint  = 0u;
    uint16_t cell_x     = 0u;
    uint16_t cell_y     = 0u;
    float    bearing_x  = 0.0f;
    float    advance_px = 12.0f;
};

// ============================================================================
// L10nOverlayKit: Zero-Dependency GameTranslation .jsonl Loader (XXH3-64)
//                 + Built-in 4x HD 512x256 RGBA8 VWF Font & Word-Wrap Engine
// ============================================================================
class L10nOverlayKit {
public:
    static constexpr uint32_t kFontAtlasWidth  = 512u;
    static constexpr uint32_t kFontAtlasHeight = 256u;
    static constexpr uint32_t kFontCellWidth   = 24u;
    static constexpr uint32_t kFontCellHeight  = 32u;
    static constexpr uint32_t kFontBaselinePx  = 24u;
    static constexpr uint32_t kFontCols        = 21u;
    static constexpr uint32_t kFontRows        = 8u;

    L10nOverlayKit();

    void clear() noexcept;
    [[nodiscard]] bool load_jsonl_string(std::string_view content, std::string* out_error = nullptr);
    [[nodiscard]] bool load_jsonl_file(const std::string& path, std::string* out_error = nullptr);
    bool               reload_if_modified();

    void set_override(std::string_view id_or_source, std::string_view translation);
    void clear_overrides() noexcept { overrides_.clear(); }

    [[nodiscard]] std::size_t entry_count() const noexcept { return entries_.size(); }

    [[nodiscard]] std::string_view translate(std::string_view source) const noexcept;
    [[nodiscard]] std::string_view translate_by_id(std::string_view id,
                                                   std::string_view fallback = {}) const noexcept;
    [[nodiscard]] std::string      translate_guest_cstring(const uint8_t* fastmem_base,
                                                           uint32_t       guest_addr) const;

    // Built-in 4x HD Variable-Width Font (VWF) Atlas & Metrics
    [[nodiscard]] const std::vector<uint8_t>& font_atlas_rgba8() const noexcept { return font_atlas_rgba8_; }
    [[nodiscard]] uint32_t font_atlas_width() const noexcept { return kFontAtlasWidth; }
    [[nodiscard]] uint32_t font_atlas_height() const noexcept { return kFontAtlasHeight; }

    [[nodiscard]] const VwfGlyphMetrics* find_glyph(uint32_t codepoint) const noexcept;
    [[nodiscard]] float                  measure_kerning(uint32_t prev_cp, uint32_t curr_cp) const noexcept;

    [[nodiscard]] VwfLayoutResult layout_text(std::string_view      utf8_text,
                                              const VwfLayoutStyle& style,
                                              const PromptIconsKit* icons = nullptr,
                                              const PcInputKit*     input = nullptr) const;

    [[nodiscard]] static bool decode_utf8_next(std::string_view text,
                                               std::size_t&     cursor,
                                               uint32_t&        out_codepoint) noexcept;

private:
    void build_vwf_font_atlas();
    void index_entry(std::size_t idx);

    std::vector<L10nEntry>                             entries_{};
    std::unordered_map<uint64_t, std::vector<std::size_t>> id_index_{};
    std::unordered_map<uint64_t, std::vector<std::size_t>> source_index_{};
    std::unordered_map<std::string, std::string>       overrides_{};
    std::string                                        loaded_path_{};
    int64_t                                            loaded_mtime_ns_ = 0;

    std::vector<uint8_t>                               font_atlas_rgba8_{};
    std::unordered_map<uint32_t, VwfGlyphMetrics>      glyphs_{};
};

} // namespace ps2::sdk
