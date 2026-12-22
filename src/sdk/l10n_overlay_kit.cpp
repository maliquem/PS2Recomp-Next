// src/sdk/l10n_overlay_kit.cpp

#include "sdk/l10n_overlay_kit.hpp"
#include "common/xxh3_64.hpp"
#include "sdk/hook_registry.hpp"
#include "sdk/pc_input_kit.hpp"
#include "sdk/prompt_icons.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace ps2::sdk {
namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6u) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12u) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18u) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool parse_hex4(std::string_view s, std::size_t& pos, uint16_t& out) noexcept {
    if (pos + 4u > s.size()) return false;
    uint16_t v = 0u;
    for (std::size_t i = 0u; i < 4u; ++i) {
        const char c = s[pos + i];
        uint16_t   d = 0u;
        if (c >= '0' && c <= '9')      d = static_cast<uint16_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint16_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') d = static_cast<uint16_t>(10 + c - 'A');
        else                           return false;
        v = static_cast<uint16_t>((v << 4u) | d);
    }
    pos += 4u;
    out = v;
    return true;
}

void skip_ws(std::string_view s, std::size_t& pos) noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

bool parse_json_string(std::string_view s, std::size_t& pos, std::string& out) {
    out.clear();
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            const char esc = s[pos++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint16_t u1 = 0u;
                    if (!parse_hex4(s, pos, u1)) return false;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (pos + 2u <= s.size() && s[pos] == '\\' && s[pos + 1u] == 'u') {
                            pos += 2u;
                            uint16_t u2 = 0u;
                            if (!parse_hex4(s, pos, u2) || u2 < 0xDC00u || u2 > 0xDFFFu) return false;
                            const uint32_t cp =
                                0x10000u + ((static_cast<uint32_t>(u1 - 0xD800u) << 10u) |
                                            static_cast<uint32_t>(u2 - 0xDC00u));
                            append_utf8(out, cp);
                        } else {
                            return false;
                        }
                    } else {
                        append_utf8(out, u1);
                    }
                    break;
                }
                default:
                    return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool skip_json_value(std::string_view s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '"') {
        std::string dummy;
        return parse_json_string(s, pos, dummy);
    }
    if (c == '{' || c == '[') {
        const char open  = c;
        const char close = (c == '{') ? '}' : ']';
        int depth = 0;
        while (pos < s.size()) {
            const char cur = s[pos++];
            if (cur == '"') {
                --pos;
                std::string dummy;
                if (!parse_json_string(s, pos, dummy)) return false;
            } else if (cur == open) {
                ++depth;
            } else if (cur == close) {
                if (--depth == 0) return true;
            }
        }
        return false;
    }
    // Number, bool, null
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           s[pos] != ' ' && s[pos] != '\t') {
        ++pos;
    }
    return true;
}

bool parse_jsonl_object(std::string_view line, L10nEntry& out) {
    out = L10nEntry{};
    std::size_t pos = 0u;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;

    skip_ws(line, pos);
    if (pos < line.size() && line[pos] == '}') {
        ++pos;
        skip_ws(line, pos);
        return pos == line.size();
    }

    std::string key;
    std::string val;
    while (pos < line.size()) {
        skip_ws(line, pos);
        if (!parse_json_string(line, pos, key)) return false;
        skip_ws(line, pos);
        if (pos >= line.size() || line[pos] != ':') return false;
        ++pos;
        skip_ws(line, pos);

        if (pos < line.size() && line[pos] == '"') {
            if (!parse_json_string(line, pos, val)) return false;
            if (key == "id" || key == "key") {
                out.id = val;
            } else if (key == "source" || key == "orig" || key == "ja" || key == "en") {
                if (out.source.empty() || key == "source") out.source = val;
            } else if (key == "translation" || key == "text" || key == "pt_br" || key == "target") {
                if (out.translation.empty() || key == "translation") out.translation = val;
            } else if (key == "context") {
                out.context = val;
            }
        } else {
            if (!skip_json_value(line, pos)) return false;
        }

        skip_ws(line, pos);
        if (pos >= line.size()) return false;
        if (line[pos] == ',') {
            ++pos;
            continue;
        }
        if (line[pos] == '}') {
            ++pos;
            skip_ws(line, pos);
            return pos == line.size();
        }
        return false;
    }
    return false;
}

// ============================================================================
// Vector-Stroke SDF Glyph Generator for 4x HD VWF Atlas (24x32 cells)
// ============================================================================
struct StrokeSeg {
    float x0, y0, x1, y1;
};

struct GlyphSpec {
    std::vector<StrokeSeg> segs{};
    float                  advance_px = 12.0f;
};

float sd_seg_v(float px, float py, float ax, float ay, float bx, float by) noexcept {
    const float ex = bx - ax;
    const float ey = by - ay;
    const float len2 = ex * ex + ey * ey;
    const float t = (len2 > 1e-6f) ? std::clamp(((px - ax) * ex + (py - ay) * ey) / len2, 0.0f, 1.0f) : 0.0f;
    return std::hypot(px - (ax + ex * t), py - (ay + ey * t));
}

void add_arc(std::vector<StrokeSeg>& segs,
             float                   cx,
             float                   cy,
             float                   rx,
             float                   ry,
             float                   deg0,
             float                   deg1,
             int                     steps = 6) {
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    for (int i = 0; i < steps; ++i) {
        const float a0 = (deg0 + (deg1 - deg0) * (static_cast<float>(i) / static_cast<float>(steps))) * kDeg2Rad;
        const float a1 = (deg0 + (deg1 - deg0) * (static_cast<float>(i + 1) / static_cast<float>(steps))) * kDeg2Rad;
        segs.push_back({cx + std::cos(a0) * rx, cy + std::sin(a0) * ry,
                        cx + std::cos(a1) * rx, cy + std::sin(a1) * ry});
    }
}

enum class AccentKind : uint8_t { None, Acute, Grave, Circumflex, Tilde, Diaeresis, Cedilla };

void decompose_latin1(uint32_t cp, uint32_t& base_cp, AccentKind& accent) noexcept {
    accent  = AccentKind::None;
    base_cp = cp;
    switch (cp) {
        case 0xC1u: base_cp = 'A'; accent = AccentKind::Acute;      break;
        case 0xC0u: base_cp = 'A'; accent = AccentKind::Grave;      break;
        case 0xC2u: base_cp = 'A'; accent = AccentKind::Circumflex; break;
        case 0xC3u: base_cp = 'A'; accent = AccentKind::Tilde;      break;
        case 0xC4u: base_cp = 'A'; accent = AccentKind::Diaeresis;  break;
        case 0xC9u: base_cp = 'E'; accent = AccentKind::Acute;      break;
        case 0xC8u: base_cp = 'E'; accent = AccentKind::Grave;      break;
        case 0xCAu: base_cp = 'E'; accent = AccentKind::Circumflex; break;
        case 0xCBu: base_cp = 'E'; accent = AccentKind::Diaeresis;  break;
        case 0xCDu: base_cp = 'I'; accent = AccentKind::Acute;      break;
        case 0xCCu: base_cp = 'I'; accent = AccentKind::Grave;      break;
        case 0xCEu: base_cp = 'I'; accent = AccentKind::Circumflex; break;
        case 0xCFu: base_cp = 'I'; accent = AccentKind::Diaeresis;  break;
        case 0xD3u: base_cp = 'O'; accent = AccentKind::Acute;      break;
        case 0xD2u: base_cp = 'O'; accent = AccentKind::Grave;      break;
        case 0xD4u: base_cp = 'O'; accent = AccentKind::Circumflex; break;
        case 0xD5u: base_cp = 'O'; accent = AccentKind::Tilde;      break;
        case 0xD6u: base_cp = 'O'; accent = AccentKind::Diaeresis;  break;
        case 0xDAu: base_cp = 'U'; accent = AccentKind::Acute;      break;
        case 0xD9u: base_cp = 'U'; accent = AccentKind::Grave;      break;
        case 0xDBu: base_cp = 'U'; accent = AccentKind::Circumflex; break;
        case 0xDCu: base_cp = 'U'; accent = AccentKind::Diaeresis;  break;
        case 0xC7u: base_cp = 'C'; accent = AccentKind::Cedilla;    break;
        case 0xD1u: base_cp = 'N'; accent = AccentKind::Tilde;      break;

        case 0xE1u: base_cp = 'a'; accent = AccentKind::Acute;      break;
        case 0xE0u: base_cp = 'a'; accent = AccentKind::Grave;      break;
        case 0xE2u: base_cp = 'a'; accent = AccentKind::Circumflex; break;
        case 0xE3u: base_cp = 'a'; accent = AccentKind::Tilde;      break;
        case 0xE4u: base_cp = 'a'; accent = AccentKind::Diaeresis;  break;
        case 0xE9u: base_cp = 'e'; accent = AccentKind::Acute;      break;
        case 0xE8u: base_cp = 'e'; accent = AccentKind::Grave;      break;
        case 0xEAu: base_cp = 'e'; accent = AccentKind::Circumflex; break;
        case 0xEBu: base_cp = 'e'; accent = AccentKind::Diaeresis;  break;
        case 0xEDu: base_cp = 'i'; accent = AccentKind::Acute;      break;
        case 0xECu: base_cp = 'i'; accent = AccentKind::Grave;      break;
        case 0xEEu: base_cp = 'i'; accent = AccentKind::Circumflex; break;
        case 0xEFu: base_cp = 'i'; accent = AccentKind::Diaeresis;  break;
        case 0xF3u: base_cp = 'o'; accent = AccentKind::Acute;      break;
        case 0xF2u: base_cp = 'o'; accent = AccentKind::Grave;      break;
        case 0xF4u: base_cp = 'o'; accent = AccentKind::Circumflex; break;
        case 0xF5u: base_cp = 'o'; accent = AccentKind::Tilde;      break;
        case 0xF6u: base_cp = 'o'; accent = AccentKind::Diaeresis;  break;
        case 0xFAu: base_cp = 'u'; accent = AccentKind::Acute;      break;
        case 0xF9u: base_cp = 'u'; accent = AccentKind::Grave;      break;
        case 0xFBu: base_cp = 'u'; accent = AccentKind::Circumflex; break;
        case 0xFCu: base_cp = 'u'; accent = AccentKind::Diaeresis;  break;
        case 0xE7u: base_cp = 'c'; accent = AccentKind::Cedilla;    break;
        case 0xF1u: base_cp = 'n'; accent = AccentKind::Tilde;      break;
        default: break;
    }
}

GlyphSpec build_glyph_spec(uint32_t cp) {
    uint32_t   base   = cp;
    AccentKind accent = AccentKind::None;
    decompose_latin1(cp, base, accent);

    GlyphSpec g{};
    auto s = [&](float x0, float y0, float x1, float y1) { g.segs.push_back({x0, y0, x1, y1}); };
    // Coordinate space inside 24x32 cell:
    // Cap top = 8.0, x-height top = 13.0, baseline = 24.0, descender = 29.0, x left = 3.0
    constexpr float kTop = 8.0f;
    constexpr float kMid = 16.0f;
    constexpr float kXh  = 13.0f;
    constexpr float kBase = 24.0f;
    constexpr float kDesc = 29.0f;

    switch (base) {
        case ' ': g.advance_px = 6.5f; break;
        case '!': s(5, kTop, 5, 20); s(5, 23, 5, 24); g.advance_px = 6.5f; break;
        case '"': s(4, kTop, 4, 12); s(8, kTop, 8, 12); g.advance_px = 9.0f; break;
        case '#': s(5, kTop, 4, kBase); s(10, kTop, 9, kBase); s(3, 13, 12, 13); s(2, 19, 11, 19); g.advance_px = 13.0f; break;
        case '$': add_arc(g.segs, 7.5f, 12.0f, 4.0f, 3.5f, 110, 340); add_arc(g.segs, 7.5f, 19.5f, 4.0f, 3.5f, -70, 160); s(7.5f, 6.5f, 7.5f, 25.5f); g.advance_px = 13.0f; break;
        case '%': add_arc(g.segs, 5.5f, 11.0f, 2.5f, 2.5f, 0, 360); add_arc(g.segs, 13.5f, 21.0f, 2.5f, 2.5f, 0, 360); s(4, kBase, 15, kTop); g.advance_px = 17.0f; break;
        case '&': add_arc(g.segs, 7.5f, 11.0f, 3.0f, 3.0f, 0, 360); s(5, 13, 13, kBase); add_arc(g.segs, 7.5f, 19.5f, 4.5f, 4.5f, 40, 260); g.advance_px = 14.5f; break;
        case '\'': s(4.5f, kTop, 4.5f, 12.5f); g.advance_px = 5.5f; break;
        case '(': add_arc(g.segs, 9.0f, 16.5f, 5.0f, 10.0f, 120, 240); g.advance_px = 8.5f; break;
        case ')': add_arc(g.segs, 2.0f, 16.5f, 5.0f, 10.0f, -60, 60); g.advance_px = 8.5f; break;
        case '*': s(7, 9, 7, 17); s(3.5f, 11, 10.5f, 15); s(10.5f, 11, 3.5f, 15); g.advance_px = 11.5f; break;
        case '+': s(7.5f, 11, 7.5f, 21); s(3, 16, 12, 16); g.advance_px = 12.5f; break;
        case ',': s(5, 22.5f, 3.5f, 26.5f); g.advance_px = 6.5f; break;
        case '-': s(3, 17, 10, 17); g.advance_px = 10.0f; break;
        case '.': s(4.5f, 23, 4.5f, 24); g.advance_px = 6.0f; break;
        case '/': s(3, kBase, 10, kTop); g.advance_px = 10.5f; break;
        case '0': add_arc(g.segs, 8.0f, 16.0f, 4.8f, 8.0f, 0, 360, 10); s(4.5f, 21, 11.5f, 11); g.advance_px = 13.5f; break;
        case '1': s(8, kTop, 8, kBase); s(5, 11, 8, kTop); s(4.5f, kBase, 11.5f, kBase); g.advance_px = 12.0f; break;
        case '2': add_arc(g.segs, 8.0f, 12.0f, 4.5f, 4.0f, 190, 380); s(12.2f, 13.5f, 3.5f, kBase); s(3.5f, kBase, 12.5f, kBase); g.advance_px = 13.5f; break;
        case '3': add_arc(g.segs, 7.5f, 12.0f, 4.5f, 4.0f, 200, 440); add_arc(g.segs, 7.5f, 20.0f, 4.5f, 4.0f, -80, 160); g.advance_px = 13.5f; break;
        case '4': s(11, kTop, 11, kBase); s(11, kTop, 3, 19); s(3, 19, 13, 19); g.advance_px = 13.5f; break;
        case '5': s(12, kTop, 4, kTop); s(4, kTop, 4, 15); add_arc(g.segs, 7.5f, 19.5f, 4.8f, 4.5f, -120, 150); g.advance_px = 13.5f; break;
        case '6': add_arc(g.segs, 8.5f, 16.0f, 5.0f, 8.0f, 140, 290); add_arc(g.segs, 8.0f, 19.5f, 4.5f, 4.5f, 0, 360); g.advance_px = 13.5f; break;
        case '7': s(3, kTop, 12.5f, kTop); s(12.5f, kTop, 6, kBase); g.advance_px = 13.0f; break;
        case '8': add_arc(g.segs, 8.0f, 12.0f, 4.2f, 4.0f, 0, 360); add_arc(g.segs, 8.0f, 20.0f, 4.6f, 4.0f, 0, 360); g.advance_px = 13.5f; break;
        case '9': add_arc(g.segs, 8.0f, 12.5f, 4.5f, 4.5f, 0, 360); add_arc(g.segs, 8.0f, 16.0f, 4.5f, 8.0f, -20, 120); g.advance_px = 13.5f; break;
        case ':': s(4.5f, 14.5f, 4.5f, 15.5f); s(4.5f, 23, 4.5f, 24); g.advance_px = 6.5f; break;
        case ';': s(4.5f, 14.5f, 4.5f, 15.5f); s(4.5f, 22.5f, 3.2f, 26.5f); g.advance_px = 6.5f; break;
        case '<': s(11, 11, 3.5f, 16.5f); s(3.5f, 16.5f, 11, 22); g.advance_px = 12.0f; break;
        case '=': s(3, 14, 11, 14); s(3, 19, 11, 19); g.advance_px = 12.0f; break;
        case '>': s(3.5f, 11, 11, 16.5f); s(11, 16.5f, 3.5f, 22); g.advance_px = 12.0f; break;
        case '?': add_arc(g.segs, 7.5f, 12.0f, 4.2f, 4.0f, 180, 390); s(10.5f, 14.5f, 7.0f, 19.5f); s(7.0f, 23, 7.0f, 24); g.advance_px = 12.0f; break;
        case '@': add_arc(g.segs, 10.5f, 16.5f, 3.2f, 3.5f, 0, 360); add_arc(g.segs, 10.5f, 16.5f, 7.2f, 7.5f, 30, 350, 10); g.advance_px = 18.0f; break;
        case 'A': s(3, kBase, 8.5f, kTop); s(8.5f, kTop, 14, kBase); s(5, 19, 12, 19); g.advance_px = 14.0f; break;
        case 'B': s(3.5f, kTop, 3.5f, kBase); s(3.5f, kTop, 9, kTop); add_arc(g.segs, 9, 12, 3.8f, 4, -90, 90); s(9, 16, 3.5f, 16); add_arc(g.segs, 9.2f, 20, 4.2f, 4, -90, 90); s(9.2f, kBase, 3.5f, kBase); g.advance_px = 14.0f; break;
        case 'C': add_arc(g.segs, 9.5f, 16.0f, 6.0f, 8.0f, 45, 315, 10); g.advance_px = 14.0f; break;
        case 'D': s(3.5f, kTop, 3.5f, kBase); s(3.5f, kTop, 8, kTop); add_arc(g.segs, 8, 16, 5.8f, 8, -90, 90, 8); s(8, kBase, 3.5f, kBase); g.advance_px = 14.5f; break;
        case 'E': s(3.5f, kTop, 3.5f, kBase); s(3.5f, kTop, 12.5f, kTop); s(3.5f, kMid, 11.0f, kMid); s(3.5f, kBase, 12.5f, kBase); g.advance_px = 13.5f; break;
        case 'F': s(3.5f, kTop, 3.5f, kBase); s(3.5f, kTop, 12.5f, kTop); s(3.5f, kMid, 11.0f, kMid); g.advance_px = 13.0f; break;
        case 'G': add_arc(g.segs, 9.5f, 16.0f, 6.0f, 8.0f, 20, 315, 10); s(9.5f, 17, 15.2f, 17); s(15.2f, 17, 15.2f, kBase); g.advance_px = 15.5f; break;
        case 'H': s(3.5f, kTop, 3.5f, kBase); s(13.0f, kTop, 13.0f, kBase); s(3.5f, kMid, 13.0f, kMid); g.advance_px = 14.5f; break;
        case 'I': s(5.0f, kTop, 5.0f, kBase); s(3.0f, kTop, 7.0f, kTop); s(3.0f, kBase, 7.0f, kBase); g.advance_px = 8.0f; break;
        case 'J': s(10.0f, kTop, 10.0f, 20.0f); add_arc(g.segs, 6.5f, 20.0f, 3.5f, 4.0f, 0, 175); g.advance_px = 11.5f; break;
        case 'K': s(3.5f, kTop, 3.5f, kBase); s(13.0f, kTop, 3.5f, 17.0f); s(6.5f, 15.0f, 13.5f, kBase); g.advance_px = 14.0f; break;
        case 'L': s(3.5f, kTop, 3.5f, kBase); s(3.5f, kBase, 12.0f, kBase); g.advance_px = 12.5f; break;
        case 'M': s(3.0f, kBase, 3.0f, kTop); s(3.0f, kTop, 9.5f, 19.0f); s(9.5f, 19.0f, 16.0f, kTop); s(16.0f, kTop, 16.0f, kBase); g.advance_px = 17.5f; break;
        case 'N': s(3.5f, kBase, 3.5f, kTop); s(3.5f, kTop, 13.0f, kBase); s(13.0f, kBase, 13.0f, kTop); g.advance_px = 14.5f; break;
        case 'O': add_arc(g.segs, 9.5f, 16.0f, 6.0f, 8.0f, 0, 360, 10); g.advance_px = 15.5f; break;
        case 'P': s(3.5f, kTop, 3.5f, kBase); s(3.5f, kTop, 9, kTop); add_arc(g.segs, 9, 12, 4.0f, 4.0f, -90, 90); s(9, 16, 3.5f, 16); g.advance_px = 13.5f; break;
        case 'Q': add_arc(g.segs, 9.5f, 16.0f, 6.0f, 8.0f, 0, 360, 10); s(11.0f, 20.0f, 15.5f, 25.5f); g.advance_px = 16.0f; break;
        case 'R': s(3.5f, kTop, 3.5f, kBase); s(3.5f, kTop, 9, kTop); add_arc(g.segs, 9, 12, 4.0f, 4.0f, -90, 90); s(9, 16, 3.5f, 16); s(8.5f, 16, 13.5f, kBase); g.advance_px = 14.0f; break;
        case 'S': add_arc(g.segs, 8.5f, 11.8f, 4.5f, 3.8f, 140, 340); s(4.8f, 14.2f, 11.8f, 17.8f); add_arc(g.segs, 8.5f, 20.2f, 4.5f, 3.8f, -40, 165); g.advance_px = 13.5f; break;
        case 'T': s(8.5f, kTop, 8.5f, kBase); s(3.0f, kTop, 14.0f, kTop); g.advance_px = 13.5f; break;
        case 'U': s(3.5f, kTop, 3.5f, 19.0f); add_arc(g.segs, 8.5f, 19.0f, 5.0f, 5.0f, 0, 180); s(13.5f, 19.0f, 13.5f, kTop); g.advance_px = 14.5f; break;
        case 'V': s(3.0f, kTop, 8.5f, kBase); s(8.5f, kBase, 14.0f, kTop); g.advance_px = 14.0f; break;
        case 'W': s(2.5f, kTop, 6.0f, kBase); s(6.0f, kBase, 9.5f, 14.0f); s(9.5f, 14.0f, 13.0f, kBase); s(13.0f, kBase, 16.5f, kTop); g.advance_px = 17.5f; break;
        case 'X': s(3.0f, kTop, 13.0f, kBase); s(13.0f, kTop, 3.0f, kBase); g.advance_px = 13.5f; break;
        case 'Y': s(3.0f, kTop, 8.5f, 16.5f); s(14.0f, kTop, 8.5f, 16.5f); s(8.5f, 16.5f, 8.5f, kBase); g.advance_px = 13.5f; break;
        case 'Z': s(3.0f, kTop, 13.0f, kTop); s(13.0f, kTop, 3.0f, kBase); s(3.0f, kBase, 13.0f, kBase); g.advance_px = 13.5f; break;
        case '[': s(7, kTop, 4, kTop); s(4, kTop, 4, 26); s(4, 26, 7, 26); g.advance_px = 8.5f; break;
        case '\\': s(3, kTop, 10, kBase); g.advance_px = 10.5f; break;
        case ']': s(3, kTop, 6, kTop); s(6, kTop, 6, 26); s(6, 26, 3, 26); g.advance_px = 8.5f; break;
        case '^': s(4, 13, 8, 8); s(8, 8, 12, 13); g.advance_px = 12.0f; break;
        case '_': s(2.5f, 26, 12.5f, 26); g.advance_px = 12.5f; break;
        case '`': s(4, 7, 6.5f, 10.5f); g.advance_px = 7.5f; break;
        case 'a': add_arc(g.segs, 7.5f, 18.5f, 4.2f, 5.2f, 200, 380); s(11.5f, 16.5f, 11.5f, kBase); add_arc(g.segs, 7.5f, 20.5f, 4.0f, 3.5f, 0, 360); g.advance_px = 12.0f; break;
        case 'b': s(3.5f, kTop, 3.5f, kBase); add_arc(g.segs, 7.8f, 18.5f, 4.3f, 5.5f, 0, 360); g.advance_px = 12.5f; break;
        case 'c': add_arc(g.segs, 8.0f, 18.5f, 4.6f, 5.5f, 45, 315, 8); g.advance_px = 11.5f; break;
        case 'd': s(12.0f, kTop, 12.0f, kBase); add_arc(g.segs, 7.7f, 18.5f, 4.3f, 5.5f, 0, 360); g.advance_px = 12.5f; break;
        case 'e': s(3.5f, 18.2f, 12.2f, 18.2f); add_arc(g.segs, 7.8f, 18.5f, 4.4f, 5.5f, 35, 360, 8); g.advance_px = 12.0f; break;
        case 'f': s(6.0f, 10.5f, 6.0f, kBase); add_arc(g.segs, 8.0f, 10.5f, 2.0f, 2.5f, 180, 340); s(3.0f, 14.0f, 9.0f, 14.0f); g.advance_px = 8.5f; break;
        case 'g': add_arc(g.segs, 7.7f, 18.0f, 4.3f, 5.0f, 0, 360); s(12.0f, kXh, 12.0f, 25.5f); add_arc(g.segs, 7.5f, 25.5f, 4.5f, 3.5f, 0, 160); g.advance_px = 12.5f; break;
        case 'h': s(3.5f, kTop, 3.5f, kBase); add_arc(g.segs, 7.8f, 17.5f, 4.2f, 4.5f, 180, 360); s(12.0f, 17.5f, 12.0f, kBase); g.advance_px = 12.5f; break;
        case 'i': s(4.5f, kXh, 4.5f, kBase); s(4.5f, 9.0f, 4.5f, 9.6f); g.advance_px = 6.0f; break;
        case 'j': s(6.5f, kXh, 6.5f, 25.5f); add_arc(g.segs, 4.0f, 25.5f, 2.5f, 3.5f, 0, 160); s(6.5f, 9.0f, 6.5f, 9.6f); g.advance_px = 7.5f; break;
        case 'k': s(3.5f, kTop, 3.5f, kBase); s(11.0f, kXh, 3.5f, 19.0f); s(6.0f, 17.5f, 11.5f, kBase); g.advance_px = 11.5f; break;
        case 'l': s(4.5f, kTop, 4.5f, kBase); g.advance_px = 6.0f; break;
        case 'm': s(3.0f, kXh, 3.0f, kBase); add_arc(g.segs, 6.0f, 16.5f, 3.0f, 3.5f, 180, 360); s(9.0f, 16.5f, 9.0f, kBase); add_arc(g.segs, 12.0f, 16.5f, 3.0f, 3.5f, 180, 360); s(15.0f, 16.5f, 15.0f, kBase); g.advance_px = 16.5f; break;
        case 'n': s(3.5f, kXh, 3.5f, kBase); add_arc(g.segs, 7.8f, 17.0f, 4.2f, 4.0f, 180, 360); s(12.0f, 17.0f, 12.0f, kBase); g.advance_px = 12.5f; break;
        case 'o': add_arc(g.segs, 8.0f, 18.5f, 4.6f, 5.5f, 0, 360, 8); g.advance_px = 12.5f; break;
        case 'p': s(3.5f, kXh, 3.5f, kDesc); add_arc(g.segs, 7.8f, 18.5f, 4.3f, 5.5f, 0, 360); g.advance_px = 12.5f; break;
        case 'q': s(12.0f, kXh, 12.0f, kDesc); add_arc(g.segs, 7.7f, 18.5f, 4.3f, 5.5f, 0, 360); g.advance_px = 12.5f; break;
        case 'r': s(3.5f, kXh, 3.5f, kBase); add_arc(g.segs, 6.8f, 16.5f, 3.3f, 3.5f, 180, 330); g.advance_px = 9.0f; break;
        case 's': add_arc(g.segs, 7.5f, 15.5f, 3.6f, 2.5f, 150, 340); s(4.5f, 17.2f, 10.5f, 19.6f); add_arc(g.segs, 7.5f, 21.5f, 3.6f, 2.5f, -30, 165); g.advance_px = 11.0f; break;
        case 't': s(5.5f, 9.5f, 5.5f, 21.5f); add_arc(g.segs, 7.5f, 21.5f, 2.0f, 2.5f, 40, 180); s(3.0f, 13.5f, 8.5f, 13.5f); g.advance_px = 8.5f; break;
        case 'u': s(3.5f, kXh, 3.5f, 20.0f); add_arc(g.segs, 7.8f, 20.0f, 4.2f, 4.0f, 0, 180); s(12.0f, 20.0f, 12.0f, kXh); g.advance_px = 12.5f; break;
        case 'v': s(3.0f, kXh, 7.5f, kBase); s(7.5f, kBase, 12.0f, kXh); g.advance_px = 11.5f; break;
        case 'w': s(2.5f, kXh, 5.5f, kBase); s(5.5f, kBase, 8.5f, 15.5f); s(8.5f, 15.5f, 11.5f, kBase); s(11.5f, kBase, 14.5f, kXh); g.advance_px = 15.5f; break;
        case 'x': s(3.0f, kXh, 11.0f, kBase); s(11.0f, kXh, 3.0f, kBase); g.advance_px = 11.5f; break;
        case 'y': s(3.0f, kXh, 7.5f, kBase); s(12.0f, kXh, 5.5f, kDesc); g.advance_px = 11.5f; break;
        case 'z': s(3.0f, kXh, 11.0f, kXh); s(11.0f, kXh, 3.0f, kBase); s(3.0f, kBase, 11.0f, kBase); g.advance_px = 11.5f; break;
        case '{': add_arc(g.segs, 7.5f, 12.0f, 3.0f, 4.0f, 110, 270); add_arc(g.segs, 7.5f, 21.0f, 3.0f, 4.0f, 90, 250); g.advance_px = 9.0f; break;
        case '|': s(4.5f, 7, 4.5f, 27); g.advance_px = 6.0f; break;
        case '}': add_arc(g.segs, 4.0f, 12.0f, 3.0f, 4.0f, -90, 70); add_arc(g.segs, 4.0f, 21.0f, 3.0f, 4.0f, -70, 90); g.advance_px = 9.0f; break;
        case '~': add_arc(g.segs, 5.5f, 16.5f, 2.5f, 2.0f, 180, 360); add_arc(g.segs, 10.5f, 16.5f, 2.5f, 2.0f, 0, 180); g.advance_px = 13.0f; break;
        case 0xA1u: s(5, 13, 5, 25); s(5, 9, 5, 10); g.advance_px = 6.5f; break; // ¡
        case 0xBFu: add_arc(g.segs, 7.5f, 21.0f, 4.2f, 4.0f, 0, 210); s(4.5f, 18.5f, 8.0f, 13.5f); s(8.0f, 9.5f, 8.0f, 10.5f); g.advance_px = 12.0f; break; // ¿
        case 0xABu: s(7, 13, 3.5f, 17); s(3.5f, 17, 7, 21); s(11.5f, 13, 8, 17); s(8, 17, 11.5f, 21); g.advance_px = 12.5f; break; // «
        case 0xBBu: s(3.5f, 13, 7, 17); s(7, 17, 3.5f, 21); s(8, 13, 11.5f, 17); s(11.5f, 17, 8, 21); g.advance_px = 12.5f; break; // »
        case 0x2014u: s(2.5f, 17, 17.5f, 17); g.advance_px = 18.0f; break; // —
        case 0x2026u: s(4, 23, 4, 24); s(8.5f, 23, 8.5f, 24); s(13, 23, 13, 24); g.advance_px = 15.0f; break; // …
        default: s(3, kTop, 11, kTop); s(11, kTop, 11, kBase); s(11, kBase, 3, kBase); s(3, kBase, 3, kTop); g.advance_px = 13.0f; break;
    }

    if (accent != AccentKind::None) {
        const float cx = g.advance_px * 0.5f;
        const float ay = (base >= 'A' && base <= 'Z') ? 4.2f : 9.0f;
        switch (accent) {
            case AccentKind::Acute:
                s(cx - 1.5f, ay + 1.5f, cx + 2.2f, ay - 2.0f);
                break;
            case AccentKind::Grave:
                s(cx - 2.2f, ay - 2.0f, cx + 1.5f, ay + 1.5f);
                break;
            case AccentKind::Circumflex:
                s(cx - 3.2f, ay + 1.5f, cx, ay - 1.8f);
                s(cx, ay - 1.8f, cx + 3.2f, ay + 1.5f);
                break;
            case AccentKind::Tilde:
                s(cx - 3.5f, ay + 0.8f, cx - 1.0f, ay - 1.2f);
                s(cx - 1.0f, ay - 1.2f, cx + 1.0f, ay + 1.2f);
                s(cx + 1.0f, ay + 1.2f, cx + 3.5f, ay - 0.8f);
                break;
            case AccentKind::Diaeresis:
                s(cx - 2.2f, ay, cx - 2.2f, ay + 0.8f);
                s(cx + 2.2f, ay, cx + 2.2f, ay + 0.8f);
                break;
            case AccentKind::Cedilla:
                s(8.5f, 24.5f, 9.5f, 27.5f);
                s(9.5f, 27.5f, 7.0f, 28.5f);
                break;
            case AccentKind::None:
                break;
        }
    }
    return g;
}

std::vector<uint32_t> build_supported_codepoints() {
    std::vector<uint32_t> cps;
    for (uint32_t c = 0x20u; c <= 0x7Eu; ++c) {
        cps.push_back(c);
    }
    static constexpr std::array<uint32_t, 52> kLatinAndPunct = {
        0xC1u, 0xC0u, 0xC2u, 0xC3u, 0xC4u, 0xC9u, 0xC8u, 0xCAu, 0xCBu, 0xCDu, 0xCCu, 0xCEu, 0xCFu,
        0xD3u, 0xD2u, 0xD4u, 0xD5u, 0xD6u, 0xDAu, 0xD9u, 0xDBu, 0xDCu, 0xC7u, 0xD1u,
        0xE1u, 0xE0u, 0xE2u, 0xE3u, 0xE4u, 0xE9u, 0xE8u, 0xEAu, 0xEBu, 0xEDu, 0xECu, 0xEEu, 0xEFu,
        0xF3u, 0xF2u, 0xF4u, 0xF5u, 0xF6u, 0xFAu, 0xF9u, 0xFBu, 0xFCu, 0xE7u, 0xF1u,
        0xA1u, 0xBFu, 0xABu, 0xBBu,
    };
    for (uint32_t c : kLatinAndPunct) cps.push_back(c);
    cps.push_back(0x2014u);
    cps.push_back(0x2026u);
    return cps;
}

} // namespace

L10nOverlayKit::L10nOverlayKit() {
    build_vwf_font_atlas();
}

void L10nOverlayKit::clear() noexcept {
    entries_.clear();
    id_index_.clear();
    source_index_.clear();
    overrides_.clear();
    loaded_path_.clear();
    loaded_mtime_ns_ = 0;
}

void L10nOverlayKit::index_entry(std::size_t idx) {
    const L10nEntry& e = entries_[idx];
    if (!e.id.empty()) {
        const uint64_t h = ps2::common::xxh3_64(e.id.data(), e.id.size());
        id_index_[h].push_back(idx);
    }
    if (!e.source.empty()) {
        const uint64_t h = ps2::common::xxh3_64(e.source.data(), e.source.size());
        source_index_[h].push_back(idx);
    }
}

bool L10nOverlayKit::load_jsonl_string(std::string_view content, std::string* out_error) {
    entries_.clear();
    id_index_.clear();
    source_index_.clear();

    if (content.size() >= 3u &&
        static_cast<uint8_t>(content[0]) == 0xEFu &&
        static_cast<uint8_t>(content[1]) == 0xBBu &&
        static_cast<uint8_t>(content[2]) == 0xBFu) {
        content.remove_prefix(3u);
    }

    std::size_t cursor  = 0u;
    std::size_t line_no = 0u;
    while (cursor < content.size()) {
        ++line_no;
        const std::size_t nl = content.find('\n', cursor);
        std::string_view line = (nl == std::string_view::npos)
                                    ? content.substr(cursor)
                                    : content.substr(cursor, nl - cursor);
        cursor = (nl == std::string_view::npos) ? content.size() : (nl + 1u);

        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.remove_suffix(1u);
        }
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
            line.remove_prefix(1u);
        }
        if (line.empty() || line[0] == '#' || (line.size() >= 2u && line[0] == '/' && line[1] == '/')) {
            continue;
        }

        L10nEntry entry{};
        if (!parse_jsonl_object(line, entry)) {
            if (out_error != nullptr) {
                *out_error = "Malformed JSONL object at line " + std::to_string(line_no);
            }
            return false;
        }
        const std::size_t idx = entries_.size();
        entries_.push_back(std::move(entry));
        index_entry(idx);
    }
    return true;
}

bool L10nOverlayKit::load_jsonl_file(const std::string& path, std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error != nullptr) {
            *out_error = "Unable to open JSONL file: " + path;
        }
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!load_jsonl_string(oss.str(), out_error)) {
        return false;
    }
    loaded_path_ = path;
    std::error_code ec;
    const auto ftime = std::filesystem::last_write_time(path, ec);
    loaded_mtime_ns_ = ec ? 0 : static_cast<int64_t>(ftime.time_since_epoch().count());
    return true;
}

bool L10nOverlayKit::reload_if_modified() {
    if (loaded_path_.empty()) return false;
    std::error_code ec;
    const auto ftime = std::filesystem::last_write_time(loaded_path_, ec);
    if (ec) return false;
    const int64_t mtime_ns = static_cast<int64_t>(ftime.time_since_epoch().count());
    if (mtime_ns == loaded_mtime_ns_) return false;
    return load_jsonl_file(loaded_path_, nullptr);
}

void L10nOverlayKit::set_override(std::string_view id_or_source, std::string_view translation) {
    overrides_[std::string(id_or_source)] = std::string(translation);
}

std::string_view L10nOverlayKit::translate(std::string_view source) const noexcept {
    if (!overrides_.empty()) {
        auto oit = overrides_.find(std::string(source));
        if (oit != overrides_.end()) {
            return oit->second;
        }
    }
    const uint64_t h  = ps2::common::xxh3_64(source.data(), source.size());
    const auto     it = source_index_.find(h);
    if (it != source_index_.end()) {
        for (std::size_t idx : it->second) {
            if (entries_[idx].source == source && !entries_[idx].translation.empty()) {
                return entries_[idx].translation;
            }
        }
    }
    return source;
}

std::string_view L10nOverlayKit::translate_by_id(std::string_view id, std::string_view fallback) const noexcept {
    if (!overrides_.empty()) {
        auto oit = overrides_.find(std::string(id));
        if (oit != overrides_.end()) {
            return oit->second;
        }
    }
    const uint64_t h  = ps2::common::xxh3_64(id.data(), id.size());
    const auto     it = id_index_.find(h);
    if (it != id_index_.end()) {
        for (std::size_t idx : it->second) {
            if (entries_[idx].id == id && !entries_[idx].translation.empty()) {
                return entries_[idx].translation;
            }
        }
    }
    return fallback;
}

std::string L10nOverlayKit::translate_guest_cstring(const uint8_t* fastmem_base, uint32_t guest_addr) const {
    const std::string src = read_guest_cstring(fastmem_base, guest_addr);
    if (src.empty()) return {};
    return std::string(translate(src));
}

bool L10nOverlayKit::decode_utf8_next(std::string_view text,
                                      std::size_t&     cursor,
                                      uint32_t&        out_codepoint) noexcept {
    if (cursor >= text.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(text[cursor]);
    if (b0 < 0x80u) {
        out_codepoint = b0;
        ++cursor;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && cursor + 1u < text.size()) {
        const uint8_t b1 = static_cast<uint8_t>(text[cursor + 1u]);
        if ((b1 & 0xC0u) == 0x80u) {
            out_codepoint = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
            cursor += 2u;
            return true;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && cursor + 2u < text.size()) {
        const uint8_t b1 = static_cast<uint8_t>(text[cursor + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(text[cursor + 2u]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            out_codepoint = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                            (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                            static_cast<uint32_t>(b2 & 0x3Fu);
            cursor += 3u;
            return true;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && cursor + 3u < text.size()) {
        const uint8_t b1 = static_cast<uint8_t>(text[cursor + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(text[cursor + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(text[cursor + 3u]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            out_codepoint = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                            (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                            (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                            static_cast<uint32_t>(b3 & 0x3Fu);
            cursor += 4u;
            return true;
        }
    }
    out_codepoint = '?';
    ++cursor;
    return true;
}

void L10nOverlayKit::build_vwf_font_atlas() {
    font_atlas_rgba8_.assign(static_cast<std::size_t>(kFontAtlasWidth) * kFontAtlasHeight * 4u, 0u);
    glyphs_.clear();

    const std::vector<uint32_t> cps = build_supported_codepoints();
    constexpr float kStrokeRadius = 1.15f;

    for (std::size_t idx = 0u; idx < cps.size(); ++idx) {
        const uint32_t cp   = cps[idx];
        const uint32_t col  = static_cast<uint32_t>(idx) % kFontCols;
        const uint32_t row  = static_cast<uint32_t>(idx) / kFontCols;
        if (row >= kFontRows) break;

        const GlyphSpec spec = build_glyph_spec(cp);
        const uint32_t  ox   = col * kFontCellWidth;
        const uint32_t  oy   = row * kFontCellHeight;

        VwfGlyphMetrics gm{};
        gm.codepoint  = cp;
        gm.cell_x     = static_cast<uint16_t>(col);
        gm.cell_y     = static_cast<uint16_t>(row);
        gm.bearing_x  = 0.0f;
        gm.advance_px = spec.advance_px;
        glyphs_.emplace(cp, gm);

        if (spec.segs.empty()) continue;

        for (uint32_t py = 0u; py < kFontCellHeight; ++py) {
            for (uint32_t px = 0u; px < kFontCellWidth; ++px) {
                float cov_sum = 0.0f;
                // 3x3 supersampling for crisp anti-aliased strokes & accents
                for (int sy = 0; sy < 3; ++sy) {
                    for (int sx = 0; sx < 3; ++sx) {
                        const float x = static_cast<float>(px) + (static_cast<float>(sx) + 0.5f) / 3.0f;
                        const float y = static_cast<float>(py) + (static_cast<float>(sy) + 0.5f) / 3.0f;
                        float min_d = 1e6f;
                        for (const StrokeSeg& seg : spec.segs) {
                            min_d = std::min(min_d, sd_seg_v(x, y, seg.x0, seg.y0, seg.x1, seg.y1));
                        }
                        if (min_d <= kStrokeRadius) {
                            cov_sum += 1.0f;
                        } else if (min_d < kStrokeRadius + 0.65f) {
                            cov_sum += std::clamp((kStrokeRadius + 0.65f - min_d) / 0.65f, 0.0f, 1.0f);
                        }
                    }
                }
                const float cov = cov_sum * (1.0f / 9.0f);
                if (cov > 0.0f) {
                    const std::size_t out_idx =
                        (static_cast<std::size_t>(oy + py) * kFontAtlasWidth + (ox + px)) * 4u;
                    font_atlas_rgba8_[out_idx + 0u] = 255u;
                    font_atlas_rgba8_[out_idx + 1u] = 255u;
                    font_atlas_rgba8_[out_idx + 2u] = 255u;
                    font_atlas_rgba8_[out_idx + 3u] =
                        static_cast<uint8_t>(std::lround(std::clamp(cov, 0.0f, 1.0f) * 255.0f));
                }
            }
        }
    }
}

const VwfGlyphMetrics* L10nOverlayKit::find_glyph(uint32_t codepoint) const noexcept {
    auto it = glyphs_.find(codepoint);
    if (it != glyphs_.end()) return &it->second;
    auto fallback = glyphs_.find('?');
    return (fallback != glyphs_.end()) ? &fallback->second : nullptr;
}

float L10nOverlayKit::measure_kerning(uint32_t prev_cp, uint32_t curr_cp) const noexcept {
    if (prev_cp == 'A' && (curr_cp == 'V' || curr_cp == 'W' || curr_cp == 'T' || curr_cp == 'Y')) return -1.8f;
    if ((prev_cp == 'V' || prev_cp == 'W' || prev_cp == 'Y') && (curr_cp == 'A' || curr_cp == 'a' || curr_cp == 'o' || curr_cp == 'e')) return -1.5f;
    if (prev_cp == 'T' && (curr_cp == 'o' || curr_cp == 'a' || curr_cp == 'e' || curr_cp == 'A')) return -1.6f;
    if (prev_cp == 'L' && (curr_cp == 'T' || curr_cp == 'V' || curr_cp == 'Y')) return -1.6f;
    if (prev_cp == 'P' && curr_cp == 'A') return -1.5f;
    if ((prev_cp == 'f' || prev_cp == 'r') && (curr_cp == '.' || curr_cp == ',')) return -1.2f;
    return 0.0f;
}

VwfLayoutResult L10nOverlayKit::layout_text(std::string_view      utf8_text,
                                            const VwfLayoutStyle& style,
                                            const PromptIconsKit* icons,
                                            const PcInputKit*     input) const {
    VwfLayoutResult result{};
    const float sc = (style.scale > 0.05f) ? style.scale : 1.0f;
    const float lh = (style.line_height_px > 0.0f) ? style.line_height_px : (30.0f * sc);

    struct Atom {
        bool        is_badge    = false;
        bool        is_space    = false;
        bool        is_newline  = false;
        std::string text{};
        PromptGlyph badge_glyph = PromptGlyph::South;
        PromptDevice badge_dev  = PromptDevice::KeyboardMouse;
        float       width_px    = 0.0f;
    };

    auto measure_text_segment = [&](std::string_view seg, float& first_kern_cp_out, uint32_t& last_cp) -> float {
        float w = 0.0f;
        uint32_t prev = 0u;
        std::size_t c = 0u;
        uint32_t cp   = 0u;
        bool first    = true;
        while (decode_utf8_next(seg, c, cp)) {
            if (first) {
                first_kern_cp_out = static_cast<float>(cp);
                first             = false;
            } else {
                w += measure_kerning(prev, cp) * sc;
            }
            const VwfGlyphMetrics* gm = find_glyph(cp);
            w += (gm != nullptr ? gm->advance_px : 12.0f) * sc;
            prev = cp;
        }
        last_cp = prev;
        return w;
    };

    std::vector<Atom> atoms;
    const std::vector<InlinePromptToken> tokens = PromptIconsKit::parse_inline_tokens(utf8_text);
    const PromptDevice resolved_dev =
        (icons != nullptr)
            ? ((icons->active_device() == PromptDevice::Auto) ? PromptDevice::KeyboardMouse : icons->active_device())
            : PromptDevice::KeyboardMouse;

    for (const InlinePromptToken& tok : tokens) {
        if (tok.kind == InlinePromptToken::Kind::ActionBadge) {
            Atom a{};
            a.is_badge  = true;
            a.badge_dev = resolved_dev;
            if (icons != nullptr && input != nullptr) {
                const ActionDescriptor* desc = input->find_by_name(tok.text);
                if (desc != nullptr) {
                    const InputBinding b = input->active_binding_for_action(desc->id, resolved_dev);
                    a.badge_glyph        = icons->glyph_for_binding(b);
                } else if (tok.text == "Cancel") {
                    a.badge_glyph = PromptGlyph::East;
                }
            } else if (tok.text == "Cancel") {
                a.badge_glyph = PromptGlyph::East;
            } else if (tok.text == "PagePrev") {
                a.badge_glyph = PromptGlyph::L1;
            } else if (tok.text == "PageNext") {
                a.badge_glyph = PromptGlyph::R1;
            }
            a.width_px = style.icon_size_px * sc + 3.0f * sc;
            atoms.push_back(std::move(a));
            continue;
        }

        // Split text token into newlines, spaces, and words for clean greedy wrapping
        std::size_t p = 0u;
        while (p < tok.text.size()) {
            if (tok.text[p] == '\n') {
                Atom a{};
                a.is_newline = true;
                atoms.push_back(std::move(a));
                ++p;
            } else if (tok.text[p] == ' ' || tok.text[p] == '\t') {
                const std::size_t start = p;
                while (p < tok.text.size() && (tok.text[p] == ' ' || tok.text[p] == '\t')) ++p;
                Atom a{};
                a.is_space = true;
                a.text     = tok.text.substr(start, p - start);
                float fk = 0.0f;
                uint32_t lc = 0u;
                a.width_px = measure_text_segment(a.text, fk, lc);
                atoms.push_back(std::move(a));
            } else {
                const std::size_t start = p;
                while (p < tok.text.size() && tok.text[p] != '\n' && tok.text[p] != ' ' && tok.text[p] != '\t') ++p;
                Atom a{};
                a.text     = tok.text.substr(start, p - start);
                float fk   = 0.0f;
                uint32_t lc = 0u;
                a.width_px = measure_text_segment(a.text, fk, lc);
                atoms.push_back(std::move(a));
            }
        }
    }

    // Build wrapped lines
    struct LineRange {
        std::size_t begin = 0u;
        std::size_t end   = 0u;
        float       width = 0.0f;
    };
    std::vector<LineRange> lines;
    std::size_t line_start = 0u;
    float       cur_w      = 0.0f;
    const bool  wrap_on    = style.max_width_px > 0.0f;

    for (std::size_t i = 0u; i < atoms.size(); ++i) {
        const Atom& a = atoms[i];
        if (a.is_newline) {
            lines.push_back({line_start, i, cur_w});
            line_start = i + 1u;
            cur_w      = 0.0f;
            continue;
        }
        if (wrap_on && !a.is_space && i > line_start && (cur_w + a.width_px > style.max_width_px)) {
            std::size_t trim_end = i;
            float trimmed_w = cur_w;
            while (trim_end > line_start && atoms[trim_end - 1u].is_space) {
                trimmed_w -= atoms[trim_end - 1u].width_px;
                --trim_end;
            }
            lines.push_back({line_start, trim_end, std::max(0.0f, trimmed_w)});
            line_start = i;
            cur_w      = a.width_px;
            continue;
        }
        if (i == line_start && a.is_space) {
            // Drop leading space right after automatic wrap
            if (lines.empty()) {
                cur_w += a.width_px;
            } else {
                line_start = i + 1u;
            }
            continue;
        }
        cur_w += a.width_px;
    }
    if (line_start <= atoms.size()) {
        std::size_t trim_end = atoms.size();
        float trimmed_w = cur_w;
        while (trim_end > line_start && atoms[trim_end - 1u].is_space) {
            trimmed_w -= atoms[trim_end - 1u].width_px;
            --trim_end;
        }
        if (trim_end > line_start || lines.empty()) {
            lines.push_back({line_start, trim_end, std::max(0.0f, trimmed_w)});
        }
    }

    result.line_count = static_cast<uint32_t>(lines.size());
    float max_line_w  = 0.0f;

    for (std::size_t li = 0u; li < lines.size(); ++li) {
        const LineRange& lr = lines[li];
        max_line_w = std::max(max_line_w, lr.width);

        float line_x = style.x;
        if (style.align == TextAlign::Center) {
            line_x -= lr.width * 0.5f;
        } else if (style.align == TextAlign::Right) {
            line_x -= lr.width;
        }
        const float line_y = style.y + static_cast<float>(li) * lh;
        float       pen_x  = line_x;

        for (std::size_t ai = lr.begin; ai < lr.end; ++ai) {
            const Atom& a = atoms[ai];
            if (a.is_badge) {
                const PromptGlyphUv uv =
                    (icons != nullptr)
                        ? icons->glyph_uv(a.badge_dev, a.badge_glyph)
                        : PromptGlyphUv{0.0f, 0.0f, 1.0f / 16.0f, 0.25f, 0, 0, 32, 32};
                const float icon_sz = style.icon_size_px * sc;
                const float iy      = line_y + (static_cast<float>(kFontBaselinePx) * sc - icon_sz) * 0.65f;
                VwfQuad q{};
                q.atlas = VwfQuad::Atlas::PromptIcons;
                q.x0    = pen_x + 1.5f * sc;
                q.y0    = iy;
                q.x1    = q.x0 + icon_sz;
                q.y1    = q.y0 + icon_sz;
                q.u0    = uv.u0;
                q.v0    = uv.v0;
                q.u1    = uv.u1;
                q.v1    = uv.v1;
                q.rgba8 = 0xFFFFFFFFu;
                result.quads.push_back(q);
                pen_x += a.width_px;
                continue;
            }

            std::size_t c       = 0u;
            uint32_t    cp      = 0u;
            uint32_t    prev_cp = 0u;
            while (decode_utf8_next(a.text, c, cp)) {
                if (prev_cp != 0u) {
                    pen_x += measure_kerning(prev_cp, cp) * sc;
                }
                const VwfGlyphMetrics* gm = find_glyph(cp);
                if (gm != nullptr) {
                    if (cp != ' ') {
                        const float px = static_cast<float>(gm->cell_x * kFontCellWidth);
                        const float py = static_cast<float>(gm->cell_y * kFontCellHeight);
                        VwfQuad q{};
                        q.atlas     = VwfQuad::Atlas::Font;
                        q.x0        = pen_x + gm->bearing_x * sc;
                        q.y0        = line_y;
                        q.x1        = q.x0 + static_cast<float>(kFontCellWidth) * sc;
                        q.y1        = q.y0 + static_cast<float>(kFontCellHeight) * sc;
                        q.u0        = px / static_cast<float>(kFontAtlasWidth);
                        q.v0        = py / static_cast<float>(kFontAtlasHeight);
                        q.u1        = (px + static_cast<float>(kFontCellWidth)) / static_cast<float>(kFontAtlasWidth);
                        q.v1        = (py + static_cast<float>(kFontCellHeight)) / static_cast<float>(kFontAtlasHeight);
                        q.rgba8     = style.color_rgba8;
                        q.codepoint = cp;
                        result.quads.push_back(q);
                    }
                    pen_x += gm->advance_px * sc;
                } else {
                    pen_x += 12.0f * sc;
                }
                prev_cp = cp;
            }
        }
    }

    result.total_width_px  = max_line_w;
    result.total_height_px = static_cast<float>(lines.size()) * lh;
    return result;
}

} // namespace ps2::sdk
