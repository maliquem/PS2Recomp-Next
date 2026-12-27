// src/gs_vk/vk_gs_renderer.cpp
#include "gs_vk/vk_gs_renderer.hpp"

#include "common/xxh3_64.hpp"
#include "gs_vk/gs_texture_key.hpp"
#include "gs_vk/hd_tex_manager.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if PS2_HAS_VULKAN_HEADERS

namespace ps2::gs_vk {

namespace {

struct DrawPushConstants {
    VkDeviceAddress state_buf;
    float           upscale_factor;
    float           widescreen_aspect;
};
static_assert(sizeof(DrawPushConstants) == 16);

struct SwizzleUploadPC {
    uint32_t dbp;
    uint32_t dbw;
    uint32_t dpsm;
    uint32_t dsax;
    uint32_t dsay;
    uint32_t rrw;
    uint32_t rrh;
    uint32_t src_word_ofs;
};

struct UnswizzlePC {
    uint32_t tbp0;
    uint32_t tbw;
    uint32_t psm;
    uint32_t cbp;
    uint32_t cpsm;
    uint32_t csm;
    uint32_t csa;
    uint32_t tex_aem_ta;
    uint32_t width;
    uint32_t height;
};

struct ZSyncPC {
    uint32_t x0;
    uint32_t y0;
    uint32_t w;
    uint32_t h;
};

struct PipelineCacheFileHeader {
    uint32_t magic;        // 0x50325350u ("PS2P" LE)
    uint32_t version;      // 1u
    uint32_t vendor_id;
    uint32_t device_id;
    uint8_t  uuid[VK_UUID_SIZE];
    uint64_t payload_xxh3; // XXH3-64 of raw VkPipelineCache payload
};
static_assert(sizeof(PipelineCacheFileHeader) == 40u);
inline constexpr uint32_t kPipelineCacheMagic   = 0x50325350u; // "PS2P"
inline constexpr uint32_t kPipelineCacheVersion = 1u;

constexpr uint32_t kPageSwizzle32[32] = {
     0u,  1u,  4u,  5u, 16u, 17u, 20u, 21u,
     2u,  3u,  6u,  7u, 18u, 19u, 22u, 23u,
     8u,  9u, 12u, 13u, 24u, 25u, 28u, 29u,
    10u, 11u, 14u, 15u, 26u, 27u, 30u, 31u,
};

constexpr uint32_t kPageSwizzle16[32] = {
     0u,  2u,  8u, 10u,  1u,  3u,  9u, 11u,
     4u,  6u, 12u, 14u,  5u,  7u, 13u, 15u,
    16u, 18u, 24u, 26u, 17u, 19u, 25u, 27u,
    20u, 22u, 28u, 30u, 21u, 23u, 29u, 31u,
};

constexpr uint32_t kPageSwizzle16S[32] = {
     0u,  2u, 16u, 18u,  1u,  3u, 17u, 19u,
     8u, 10u, 24u, 26u,  9u, 11u, 25u, 27u,
     4u,  6u, 20u, 22u,  5u,  7u, 21u, 23u,
    12u, 14u, 28u, 30u, 13u, 15u, 29u, 31u,
};

inline uint32_t psmct32_col_index(uint32_t base_block, uint32_t bw_64px, uint32_t x, uint32_t y) noexcept {
    const uint32_t pitch = std::max<uint32_t>(bw_64px, 1u);
    const uint32_t page  = (y >> 5) * pitch + (x >> 6);
    const uint32_t blk   = (base_block + (page << 5) + kPageSwizzle32[((y >> 3) & 3u) * 8u + ((x >> 3) & 7u)]) & 0x3FFFu;
    return (blk << 2) | ((y >> 1) & 3u);
}

#if defined(__AVX2__)
inline void reduce_minmax_alpha_avx2(__m256i vmin256, __m256i vmax256,
                                     uint8_t& out_lo, uint8_t& out_hi) noexcept {
    __m128i vmin128 = _mm_min_epu32(_mm256_castsi256_si128(vmin256), _mm256_extracti128_si256(vmin256, 1));
    __m128i vmax128 = _mm_max_epu32(_mm256_castsi256_si128(vmax256), _mm256_extracti128_si256(vmax256, 1));
    vmin128 = _mm_min_epu32(vmin128, _mm_shuffle_epi32(vmin128, _MM_SHUFFLE(1, 0, 3, 2)));
    vmax128 = _mm_max_epu32(vmax128, _mm_shuffle_epi32(vmax128, _MM_SHUFFLE(1, 0, 3, 2)));
    vmin128 = _mm_min_epu32(vmin128, _mm_shuffle_epi32(vmin128, _MM_SHUFFLE(2, 3, 0, 1)));
    vmax128 = _mm_max_epu32(vmax128, _mm_shuffle_epi32(vmax128, _MM_SHUFFLE(2, 3, 0, 1)));
    out_lo = static_cast<uint8_t>(_mm_cvtsi128_si32(vmin128));
    out_hi = static_cast<uint8_t>(_mm_cvtsi128_si32(vmax128));
}
#endif

inline ps2::gs::VramBlockTracker::BlockRange compute_rect_range(
    uint32_t bp, uint32_t bw, uint32_t psm, uint32_t x, uint32_t y, uint32_t w, uint32_t h) noexcept
{
    return ps2::gs::VramBlockTracker::compute_surface_range(bp, bw, psm, x + w, y + h);
}

inline void add_range_to_pages(ps2::gs::VramBlockTracker::BlockRange rng, VkGsRenderer::PageMask& out) noexcept {
    const uint32_t cnt = std::min<uint32_t>(rng.block_count, 16384u);
    for (uint32_t b = 0; b < cnt; ++b) {
        out.set(((rng.first_block + b) & 0x3FFFu) >> 5);
    }
}

inline uint64_t bit_span_mask(uint32_t b0, uint32_t b1) noexcept {
    // Bits inclusivos [b0, b1] em [0, 63]
    const uint64_t lo = ~0ULL << b0;
    const uint64_t hi = (b1 >= 63u) ? ~0ULL : ((1ULL << (b1 + 1u)) - 1ULL);
    return lo & hi;
}

inline void reset_dirty_bits(
    std::vector<uint64_t>& bits, uint32_t& bw, uint32_t& bh, uint32_t w, uint32_t h) noexcept
{
    bw = (w + 63u) >> 6u;
    bh = h;
    bits.assign(static_cast<std::size_t>(bw) * bh, 0ULL);
}

inline void clear_dirty_bits_rect(
    std::vector<uint64_t>& bits, uint32_t bw, uint32_t bh, const VkGsRenderer::DirtyRect& r) noexcept
{
    if (r.empty() || bw == 0u || bh == 0u) return;
    const uint32_t y1 = std::min(r.y1, bh);
    const uint32_t w0 = r.x0 >> 6u;
    const uint32_t w1 = std::min((r.x1 - 1u) >> 6u, bw - 1u);
    for (uint32_t y = r.y0; y < y1; ++y) {
        uint64_t* row = bits.data() + static_cast<std::size_t>(y) * bw;
        for (uint32_t wi = w0; wi <= w1; ++wi) row[wi] = 0ULL;
    }
}

inline void mark_dirty_bits_rect(
    std::vector<uint64_t>& bits, uint32_t bw, uint32_t bh, const VkGsRenderer::DirtyRect& r) noexcept
{
    if (r.empty() || bw == 0u || bh == 0u) return;
    const uint32_t y1 = std::min(r.y1, bh);
    const uint32_t w0 = r.x0 >> 6u;
    const uint32_t w1 = std::min((r.x1 - 1u) >> 6u, bw - 1u);
    for (uint32_t y = r.y0; y < y1; ++y) {
        uint64_t* row = bits.data() + static_cast<std::size_t>(y) * bw;
        for (uint32_t wi = w0; wi <= w1; ++wi) {
            const uint32_t b0 = (wi == w0) ? (r.x0 & 63u) : 0u;
            const uint32_t b1 = (wi == w1) ? ((r.x1 - 1u) & 63u) : 63u;
            row[wi] |= bit_span_mask(b0, b1);
        }
    }
}

inline bool test_dirty_bits_overlap(
    const std::vector<uint64_t>& bits, uint32_t bw, uint32_t bh,
    const VkGsRenderer::DirtyRect& a, const VkGsRenderer::DirtyRect& b) noexcept
{
    if (!a.overlaps(b) || bw == 0u || bh == 0u) return false;
    const uint32_t x0 = std::max(a.x0, b.x0);
    const uint32_t y0 = std::max(a.y0, b.y0);
    const uint32_t x1 = std::min(a.x1, b.x1);
    const uint32_t y1 = std::min({a.y1, b.y1, bh});
    const uint32_t w0 = x0 >> 6u;
    const uint32_t w1 = std::min((x1 - 1u) >> 6u, bw - 1u);
    for (uint32_t y = y0; y < y1; ++y) {
        const uint64_t* row = bits.data() + static_cast<std::size_t>(y) * bw;
        for (uint32_t wi = w0; wi <= w1; ++wi) {
            const uint32_t b0 = (wi == w0) ? (x0 & 63u) : 0u;
            const uint32_t b1 = (wi == w1) ? ((x1 - 1u) & 63u) : 63u;
            if ((row[wi] & bit_span_mask(b0, b1)) != 0ULL) return true;
        }
    }
    return false;
}

inline VkGsRenderer::DirtyRect compute_prim_dest_rect_1x(
    const GsVertexHighRes* verts, uint32_t count,
    const GsContextRegs& regs, float xyoff_x, float xyoff_y,
    uint32_t recomp_tag, float widescreen_aspect, uint32_t fb_w, uint32_t fb_h) noexcept
{
    VkGsRenderer::DirtyRect full{0u, 0u, fb_w, fb_h};
    if (fb_w == 0u || fb_h == 0u || count == 0u) return {};
    float min_x = 1e30f, min_y = 1e30f, max_x = -1e30f, max_y = -1e30f;
    const float half_w = 0.5f * static_cast<float>(fb_w);
    for (uint32_t i = 0u; i < count; ++i) {
        float x = verts[i].pos_xy[0] - xyoff_x;
        const float y = verts[i].pos_xy[1] - xyoff_y;
        if (recomp_tag == 2u) x = (x - half_w) * widescreen_aspect + half_w;
        if (!std::isfinite(x) || !std::isfinite(y)) return full;
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }
    const float ffw = static_cast<float>(fb_w);
    const float ffh = static_cast<float>(fb_h);
    uint32_t x0 = static_cast<uint32_t>(std::clamp(std::floor(min_x), 0.0f, ffw));
    uint32_t y0 = static_cast<uint32_t>(std::clamp(std::floor(min_y), 0.0f, ffh));
    uint32_t x1 = static_cast<uint32_t>(std::clamp(std::ceil(max_x), 0.0f, ffw));
    uint32_t y1 = static_cast<uint32_t>(std::clamp(std::ceil(max_y), 0.0f, ffh));
    if (regs.clamp_region[2] != 0u || regs.clamp_region[3] != 0u) {
        const uint32_t sx0 = regs.clamp_region[2] & 0x7FFu;
        const uint32_t sx1 = (regs.clamp_region[2] >> 16) & 0x7FFu;
        const uint32_t sy0 = regs.clamp_region[3] & 0x7FFu;
        const uint32_t sy1 = (regs.clamp_region[3] >> 16) & 0x7FFu;
        if (sx0 > sx1 || sy0 > sy1) return {};
        x0 = std::max(x0, sx0);
        y0 = std::max(y0, sy0);
        x1 = std::min(x1, sx1 + 1u);
        y1 = std::min(y1, sy1 + 1u);
    }
    if (x0 >= x1 || y0 >= y1) return {};
    return VkGsRenderer::DirtyRect{x0, y0, x1, y1};
}

inline bool triangles_guaranteed_raster_disjoint(
    const VkGsRenderer::TwoPassTri2D& a, const VkGsRenderer::TwoPassTri2D& b, bool same_xform) noexcept
{
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(a.x[i]) || !std::isfinite(a.y[i]) ||
            !std::isfinite(b.x[i]) || !std::isfinite(b.y[i])) {
            return false;
        }
    }
    const float area_a = (a.x[1] - a.x[0]) * (a.y[2] - a.y[0]) - (a.y[1] - a.y[0]) * (a.x[2] - a.x[0]);
    const float area_b = (b.x[1] - b.x[0]) * (b.y[2] - b.y[0]) - (b.y[1] - b.y[0]) * (b.x[2] - b.x[0]);
    if (std::fabs(area_a) < 1e-3f || std::fabs(area_b) < 1e-3f) return false;

    int shared = 0;
    int a_match[3]{-1, -1, -1};
    int b_matched[3]{0, 0, 0};
    if (same_xform) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (a.x[i] == b.x[j] && a.y[i] == b.y[j]) {
                    a_match[i]   = j;
                    b_matched[j] = 1;
                    ++shared;
                    break;
                }
            }
        }
    }
    if (shared == 3) return false;

    if (shared == 2) {
        int s_idx[2]{-1, -1};
        int s_cnt = 0;
        int ra_idx = -1, rb_idx = -1;
        for (int i = 0; i < 3; ++i) {
            if (a_match[i] >= 0) s_idx[s_cnt++] = i;
            else ra_idx = i;
            if (!b_matched[i]) rb_idx = i;
        }
        if (s_cnt != 2 || ra_idx < 0 || rb_idx < 0) return false;
        const float px = a.x[s_idx[0]], py = a.y[s_idx[0]];
        const float dx = a.x[s_idx[1]] - px;
        const float dy = a.y[s_idx[1]] - py;
        const float len = std::hypot(dx, dy);
        if (len <= 1e-4f) return false;
        const float sa = dx * (a.y[ra_idx] - py) - dy * (a.x[ra_idx] - px);
        const float sb = dx * (b.y[rb_idx] - py) - dy * (b.x[rb_idx] - px);
        const float margin = 0.02f * len;
        return ((sa > 0.0f) != (sb > 0.0f)) && std::fabs(sa) >= margin && std::fabs(sb) >= margin;
    }

    if (shared == 1) {
        int va = -1, vb = -1;
        int oa[2]{}, ob[2]{};
        int ca = 0, cb = 0;
        for (int i = 0; i < 3; ++i) {
            if (a_match[i] >= 0) { va = i; vb = a_match[i]; }
            else oa[ca++] = i;
            if (!b_matched[i]) ob[cb++] = i;
        }
        if (va < 0 || vb < 0 || ca != 2 || cb != 2) return false;
        const float vx = a.x[va], vy = a.y[va];
        const float ax1 = a.x[oa[0]] - vx, ay1 = a.y[oa[0]] - vy;
        const float ax2 = a.x[oa[1]] - vx, ay2 = a.y[oa[1]] - vy;
        const float bx1 = b.x[ob[0]] - vx, by1 = b.y[ob[0]] - vy;
        const float bx2 = b.x[ob[1]] - vx, by2 = b.y[ob[1]] - vy;
        const float ex[4]{ax1, ax2, bx1, bx2};
        const float ey[4]{ay1, ay2, by1, by2};
        for (int k = 0; k < 4; ++k) {
            const float len = std::hypot(ex[k], ey[k]);
            if (len <= 1e-4f) continue;
            const float nx = -ey[k], ny = ex[k];
            const float margin = 0.02f * len;
            const float da1 = (k == 0) ? 0.0f : (nx * ax1 + ny * ay1);
            const float da2 = (k == 1) ? 0.0f : (nx * ax2 + ny * ay2);
            const float db1 = (k == 2) ? 0.0f : (nx * bx1 + ny * by1);
            const float db2 = (k == 3) ? 0.0f : (nx * bx2 + ny * by2);
            const bool a_pos_b_neg = (da1 >= 0.0f && da2 >= 0.0f && (da1 >= margin || da2 >= margin) &&
                                      db1 <= -margin && db2 <= -margin);
            const bool a_neg_b_pos = (da1 <= 0.0f && da2 <= 0.0f && (da1 <= -margin || da2 <= -margin) &&
                                      db1 >= margin && db2 >= margin);
            const bool b_pos_a_neg = (db1 >= 0.0f && db2 >= 0.0f && (db1 >= margin || db2 >= margin) &&
                                      da1 <= -margin && da2 <= -margin);
            const bool b_neg_a_pos = (db1 <= 0.0f && db2 <= 0.0f && (db1 <= -margin || db2 <= -margin) &&
                                      da1 >= margin && da2 >= margin);
            if (a_pos_b_neg || a_neg_b_pos || b_pos_a_neg || b_neg_a_pos) return true;
        }
        return false;
    }

    auto sat_separates = [&](const VkGsRenderer::TwoPassTri2D& src) noexcept -> bool {
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            const float ox = src.x[i], oy = src.y[i];
            const float dx = src.x[j] - ox;
            const float dy = src.y[j] - oy;
            const float len = std::hypot(dx, dy);
            if (len <= 1e-4f) continue;
            const float nx = -dy, ny = dx;
            const float margin = 0.02f * len;
            float min_a =  1e30f, max_a = -1e30f;
            float min_b =  1e30f, max_b = -1e30f;
            for (int k = 0; k < 3; ++k) {
                const float pa = nx * (a.x[k] - ox) + ny * (a.y[k] - oy);
                const float pb = nx * (b.x[k] - ox) + ny * (b.y[k] - oy);
                if (pa < min_a) min_a = pa;
                if (pa > max_a) max_a = pa;
                if (pb < min_b) min_b = pb;
                if (pb > max_b) max_b = pb;
            }
            if (max_a + margin < min_b || max_b + margin < min_a) return true;
        }
        return false;
    };
    return sat_separates(a) || sat_separates(b);
}

inline VkGsRenderer::DirtyRect compute_prim_sample_rect_1x(
    const GsVertexHighRes* verts, uint32_t count,
    const GsContextRegs& regs, uint32_t sampler_id, float upscale,
    uint32_t tex_w, uint32_t tex_h, uint32_t fb_w, uint32_t fb_h) noexcept
{
    VkGsRenderer::DirtyRect full{0u, 0u, fb_w, fb_h};
    if (fb_w == 0u || fb_h == 0u || tex_w == 0u || tex_h == 0u || count == 0u) return full;
    float min_u = 1e30f, min_v = 1e30f, max_u = -1e30f, max_v = -1e30f;
    bool has_pos_q = false, has_neg_q = false;
    for (uint32_t i = 0u; i < count; ++i) {
        const bool use_uv = ((verts[i].fog_flags >> 9) & 1u) != 0u;
        float u = 0.0f, v = 0.0f;
        if (use_uv) {
            u = verts[i].st[0];
            v = verts[i].st[1];
        } else {
            const float q = verts[i].q;
            if (!std::isfinite(q) || q == 0.0f) return full;
            if (q > 0.0f) has_pos_q = true;
            else has_neg_q = true;
            const float inv_q = 1.0f / q;
            u = verts[i].st[0] * inv_q * static_cast<float>(fb_w);
            v = verts[i].st[1] * inv_q * static_cast<float>(fb_h);
        }
        if (!std::isfinite(u) || !std::isfinite(v)) return full;
        if (u < min_u) min_u = u;
        if (u > max_u) max_u = u;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    if (has_pos_q && has_neg_q) return full;

    const float ffw = static_cast<float>(fb_w);
    const float ffh = static_cast<float>(fb_h);
    const bool repeat_sampler = (sampler_id & 2u) != 0u;
    const uint32_t wms = regs.clamp_region[0] & 3u;
    const uint32_t wmt = (regs.clamp_region[0] >> 2) & 3u;
    if (wms == 2u) {
        float lo = static_cast<float>((regs.clamp_region[0] >> 4) & 0x3FFu);
        float hi = static_cast<float>(((regs.clamp_region[0] >> 14) & 0x3FFu) + 1u);
        if (lo > hi) std::swap(lo, hi);
        min_u = std::clamp(min_u, lo, hi);
        max_u = std::clamp(max_u, lo, hi);
    } else if (wms == 3u || (wms == 0u && repeat_sampler && (min_u < 0.0f || max_u > static_cast<float>(tex_w)))) {
        min_u = 0.0f; max_u = ffw;
    }
    if (wmt == 2u) {
        float lo = static_cast<float>(regs.clamp_region[1] & 0x3FFu);
        float hi = static_cast<float>(((regs.clamp_region[1] >> 10) & 0x3FFu) + 1u);
        if (lo > hi) std::swap(lo, hi);
        min_v = std::clamp(min_v, lo, hi);
        max_v = std::clamp(max_v, lo, hi);
    } else if (wmt == 3u || (wmt == 0u && repeat_sampler && (min_v < 0.0f || max_v > static_cast<float>(tex_h)))) {
        min_v = 0.0f; max_v = ffh;
    }

    // Pad bilinear aplicado APOS REGION_CLAMP (shaders aplicam apply_gs_clamp antes de texture())
    const float pad = ((sampler_id & 1u) != 0u) ? (0.5f / std::max(upscale, 1.0f)) : 0.0f;
    min_u -= pad; max_u += pad;
    min_v -= pad; max_v += pad;

    uint32_t ix0 = static_cast<uint32_t>(std::clamp(std::floor(min_u), 0.0f, ffw));
    uint32_t iy0 = static_cast<uint32_t>(std::clamp(std::floor(min_v), 0.0f, ffh));
    uint32_t ix1 = static_cast<uint32_t>(std::clamp(std::ceil(max_u), 0.0f, ffw));
    uint32_t iy1 = static_cast<uint32_t>(std::clamp(std::ceil(max_v), 0.0f, ffh));
    // CLAMP_TO_EDGE: UV >= fb_w (ou fb_h) ainda amostra a borda fb_w-1 (ou fb_h-1)
    if (ix0 >= fb_w) { ix0 = fb_w - 1u; ix1 = fb_w; } else if (ix1 <= ix0) { ix1 = ix0 + 1u; }
    if (iy0 >= fb_h) { iy0 = fb_h - 1u; iy1 = fb_h; } else if (iy1 <= iy0) { iy1 = iy0 + 1u; }
    return VkGsRenderer::DirtyRect{ix0, iy0, ix1, iy1};
}

inline VkGsRenderer::PageMask compute_texture_pages(
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm,
    uint32_t w, uint32_t h) noexcept
{
    VkGsRenderer::PageMask pm{};
    const uint32_t pm_t = psm & 0x3Fu;
    add_range_to_pages(ps2::gs::VramBlockTracker::compute_surface_range(tbp0, tbw, pm_t, w, h), pm);
    if (pm_t == 0x13u || pm_t == 0x14u || pm_t == 0x1Bu || pm_t == 0x24u || pm_t == 0x2Cu) {
        const uint32_t cp = cpsm & 0xFu;
        const bool is_16  = (cp == 0x02u || cp == 0x0Au);
        const uint32_t cw = (csm == 0u) ? 16u : (is_16 ? 512u : 256u);
        const uint32_t ch = (csm == 0u) ? (is_16 ? 32u : 16u) : 1u;
        const uint32_t cbw = (csm == 0u) ? 1u : 4u;
        add_range_to_pages(ps2::gs::VramBlockTracker::compute_surface_range(cbp, cbw, cp, cw, ch), pm);
    }
    return pm;
}

inline VkCompareOp gs_ztst_to_vk(uint8_t ztst) noexcept {
    switch (ztst & 3u) {
        case 0u: return VK_COMPARE_OP_NEVER;
        case 1u: return VK_COMPARE_OP_ALWAYS;
        case 2u: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        default: return VK_COMPARE_OP_GREATER;
    }
}

inline VkRect2D compute_scaled_scissor(
    uint32_t sx, uint32_t sy, float sc, uint32_t rt_w, uint32_t rt_h) noexcept
{
    if (sx == 0u && sy == 0u) {
        return VkRect2D{{0, 0}, {rt_w, rt_h}};
    }
    const uint32_t x0 = sx & 0x7FFu;
    const uint32_t x1 = (sx >> 16) & 0x7FFu;
    const uint32_t y0 = sy & 0x7FFu;
    const uint32_t y1 = (sy >> 16) & 0x7FFu;
    if (x0 > x1 || y0 > y1) {
        return VkRect2D{{0, 0}, {0u, 0u}};
    }
    const uint32_t px0 = std::min(static_cast<uint32_t>(std::floor(static_cast<float>(x0) * sc)), rt_w);
    const uint32_t py0 = std::min(static_cast<uint32_t>(std::floor(static_cast<float>(y0) * sc)), rt_h);
    const uint32_t px1 = std::min(static_cast<uint32_t>(std::ceil(static_cast<float>(x1 + 1u) * sc)), rt_w);
    const uint32_t py1 = std::min(static_cast<uint32_t>(std::ceil(static_cast<float>(y1 + 1u) * sc)), rt_h);
    return VkRect2D{
        {static_cast<int32_t>(px0), static_cast<int32_t>(py0)},
        {px1 > px0 ? (px1 - px0) : 0u, py1 > py0 ? (py1 - py0) : 0u},
    };
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_messenger_cb(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data)
{
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        auto* renderer = static_cast<VkGsRenderer*>(user_data);
        if (renderer != nullptr) {
            renderer->increment_validation_error();
        }
        std::cerr << "[VK_VALIDATION ERROR] " << (data && data->pMessage ? data->pMessage : "") << "\n";
    } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
        std::cerr << "[VK_VALIDATION WARN] " << (data && data->pMessage ? data->pMessage : "") << "\n";
    }
    return VK_FALSE;
}

inline void cmd_image_barrier2(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2 src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2 dst_access,
    VkImageLayout old_layout,
    VkImageLayout new_layout) noexcept
{
    VkImageMemoryBarrier2 b{};
    b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask                    = src_stage;
    b.srcAccessMask                   = src_access;
    b.dstStageMask                    = dst_stage;
    b.dstAccessMask                   = dst_access;
    b.oldLayout                       = old_layout;
    b.newLayout                       = new_layout;
    b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.image                           = image;
    b.subresourceRange.aspectMask     = aspect;
    b.subresourceRange.baseMipLevel   = 0;
    b.subresourceRange.levelCount     = 1;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount     = 1;

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1u;
    dep.pImageMemoryBarriers    = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

inline void ensure_color_layout(
    VkCommandBuffer cmd, VkImage img, VkImageLayout& cur, VkImageLayout dst,
    bool force_same_layout_barrier = false) noexcept
{
    if (cur == dst && !force_same_layout_barrier) return;
    VkPipelineStageFlags2 src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    VkAccessFlags2 src_access = 0;
    switch (cur) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            src_stage  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            src_access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_GENERAL:
            src_stage  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            src_access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_2_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            src_stage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            src_access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            src_stage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            src_access = 0;
            break;
        default:
            break;
    }
    VkPipelineStageFlags2 dst_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkAccessFlags2 dst_access = 0;
    switch (dst) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            dst_stage  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            dst_access = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_GENERAL:
            dst_stage  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            dst_access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                         VK_ACCESS_2_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            dst_stage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            dst_access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            dst_stage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            dst_access = VK_ACCESS_2_TRANSFER_READ_BIT;
            break;
        default:
            break;
    }
    cmd_image_barrier2(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, src_stage, src_access, dst_stage, dst_access, cur, dst);
    cur = dst;
}

} // namespace

VkGsRenderer::VkGsRenderer() = default;

VkGsRenderer::~VkGsRenderer() {
    shutdown();
}

bool VkGsRenderer::hd_pack_loaded() const noexcept {
    return hd_tex_mgr_ && hd_tex_mgr_->has_pack();
}

bool VkGsRenderer::has_pending_hd_uploads() const noexcept {
    return hd_tex_mgr_ && hd_tex_mgr_->has_pending_uploads();
}

bool VkGsRenderer::set_texture_dump_dir(const std::string& dir) {
    if (dir.empty()) {
        texture_dump_dir_.clear();
        dumped_texture_keys_.clear();
        dumped_texture_count_ = 0u;
        return true;
    }

    try {
        const std::filesystem::path root(dir);
        std::error_code ec;
        std::filesystem::create_directories(root / "textures", ec);
        if (ec) return false;

        const std::filesystem::path manifest_path = root / "pack.toml";
        if (!std::filesystem::exists(manifest_path, ec) || std::filesystem::file_size(manifest_path, ec) == 0u) {
            std::ofstream mfs(manifest_path, std::ios::binary | std::ios::trunc);
            if (!mfs.is_open()) return false;
            mfs << "format_version = 1\n"
                << "hash_spec = \"ps2t-v1-xxh3-64\"\n"
                << "index = \"textures.tsv\"\n";
            if (!mfs.good()) return false;
        }

        dumped_texture_keys_.clear();
        dumped_texture_count_ = 0u;

        const std::filesystem::path tsv_path = root / "textures.tsv";
        if (!std::filesystem::exists(tsv_path, ec) || std::filesystem::file_size(tsv_path, ec) == 0u) {
            std::ofstream tfs(tsv_path, std::ios::binary | std::ios::trunc);
            if (!tfs.is_open()) return false;
            tfs << "key\torig_w\torig_h\tscale\tformat\tpsm\talpha_mode\tfile_xxh3\trel_path\n";
            if (!tfs.good()) return false;
        } else {
            // Pre-seed already-dumped canonical keys to keep resumed sessions deduplicated
            std::ifstream ifs(tsv_path, std::ios::binary);
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.empty() || line[0] == '#' || line.rfind("key\t", 0u) == 0u) continue;
                const std::size_t tab = line.find('\t');
                if (tab == std::string::npos || tab == 0u || tab > 18u) continue;
                const std::string key_str = line.substr(0u, tab);
                try {
                    const uint64_t k = std::stoull(key_str, nullptr, 16);
                    if (k != 0u) dumped_texture_keys_.insert(k);
                } catch (...) {
                    // Ignore malformed line
                }
            }
        }

        if (vram_cpu_mirror_.size() != kPs2VramBytes) {
            vram_cpu_mirror_.assign(kPs2VramBytes, 0u);
            if (device_ != VK_NULL_HANDLE) {
                (void)download_vram_raw(vram_cpu_mirror_.data(), vram_cpu_mirror_.size());
            }
        }

        texture_dump_dir_ = dir;
        return true;
    } catch (...) {
        return false;
    }
}

void VkGsRenderer::dump_guest_texture_if_needed(
    uint64_t canonical_key,
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t w, uint32_t h) noexcept
{
    if (texture_dump_dir_.empty() || canonical_key == 0u || vram_cpu_mirror_.size() < kPs2VramBytes) {
        return;
    }
    try {
        if (!dumped_texture_keys_.insert(canonical_key).second) {
            return;
        }

        std::vector<uint8_t> rgba32;
        if (!decode_vram_texture_canonical_rgba32(
                vram_cpu_mirror_.data(), vram_cpu_mirror_.size(),
                tbp0, tbw, psm, cbp, cpsm, csm, csa, w, h, rgba32)) {
            dumped_texture_keys_.erase(canonical_key);
            return;
        }

        const std::size_t px_count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        for (std::size_t i = 0u; i < px_count; ++i) {
            rgba32[i * 4u + 3u] = ps2_alpha_to_disk(rgba32[i * 4u + 3u]);
        }

        std::vector<uint8_t> png_bytes;
        if (!encode_png_rgba8(rgba32.data(), w, h, png_bytes, nullptr)) {
            dumped_texture_keys_.erase(canonical_key);
            return;
        }

        char key_hex[20]{};
        std::snprintf(key_hex, sizeof(key_hex), "%016llx", static_cast<unsigned long long>(canonical_key));
        const std::string rel_path = std::string("textures/ps2t-v1-") + key_hex + ".png";

        const std::filesystem::path root(texture_dump_dir_);
        const std::filesystem::path png_path = root / std::filesystem::path(rel_path);
        {
            std::ofstream pfs(png_path, std::ios::binary | std::ios::trunc);
            if (!pfs.is_open()) {
                dumped_texture_keys_.erase(canonical_key);
                return;
            }
            pfs.write(reinterpret_cast<const char*>(png_bytes.data()),
                      static_cast<std::streamsize>(png_bytes.size()));
            if (!pfs.good()) {
                dumped_texture_keys_.erase(canonical_key);
                return;
            }
        }

        const uint64_t file_hash = ps2::common::xxh3_64(png_bytes.data(), png_bytes.size());
        char hash_hex[20]{};
        std::snprintf(hash_hex, sizeof(hash_hex), "%016llx", static_cast<unsigned long long>(file_hash));
        char psm_hex[16]{};
        std::snprintf(psm_hex, sizeof(psm_hex), "0x%02x", psm & 0x3Fu);

        std::ofstream tfs(root / "textures.tsv", std::ios::binary | std::ios::app);
        if (tfs.is_open()) {
            tfs << key_hex << "\t"
                << w << "\t"
                << h << "\t"
                << 1u << "\t"
                << "png\t"
                << psm_hex << "\t"
                << "ps2_128\t"
                << hash_hex << "\t"
                << rel_path << "\n";
        }
        ++dumped_texture_count_;
    } catch (...) {
        dumped_texture_keys_.erase(canonical_key);
    }
}

bool VkGsRenderer::init_pipeline_cache() noexcept {
    telemetry_.pipeline_cache_loaded_bytes = 0u;
    if (device_ == VK_NULL_HANDLE) return false;

    std::vector<uint8_t> loaded_payload{};
    if (!cfg_.pipeline_cache_path.empty()) {
        try {
            std::error_code ec;
            const std::filesystem::path p(cfg_.pipeline_cache_path);
            const auto fsz = std::filesystem::file_size(p, ec);
            if (!ec && fsz > sizeof(PipelineCacheFileHeader) && fsz <= 256u * 1024u * 1024u) {
                std::ifstream ifs(p, std::ios::binary);
                if (ifs) {
                    PipelineCacheFileHeader hdr{};
                    ifs.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
                    const std::size_t payload_sz = static_cast<std::size_t>(fsz) - sizeof(hdr);
                    std::vector<uint8_t> buf(payload_sz);
                    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(payload_sz));
                    if (ifs.gcount() == static_cast<std::streamsize>(payload_sz) &&
                        hdr.magic == kPipelineCacheMagic &&
                        hdr.version == kPipelineCacheVersion &&
                        hdr.vendor_id == phys_vendor_id_ &&
                        hdr.device_id == phys_device_id_ &&
                        std::memcmp(hdr.uuid, phys_cache_uuid_.data(), VK_UUID_SIZE) == 0 &&
                        ps2::common::xxh3_64(buf.data(), buf.size()) == hdr.payload_xxh3) {
                        loaded_payload = std::move(buf);
                    }
                }
            }
        } catch (...) {
            loaded_payload.clear();
        }
    }

    VkPipelineCacheCreateInfo pcci{};
    pcci.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    pcci.initialDataSize = loaded_payload.size();
    pcci.pInitialData    = loaded_payload.empty() ? nullptr : loaded_payload.data();
    if (vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_) == VK_SUCCESS) {
        telemetry_.pipeline_cache_loaded_bytes = static_cast<uint64_t>(loaded_payload.size());
        return true;
    }

    // Fallback: driver rejected cached blob -> gracefully create empty cache
    pcci.initialDataSize = 0u;
    pcci.pInitialData    = nullptr;
    telemetry_.pipeline_cache_loaded_bytes = 0u;
    return vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_) == VK_SUCCESS;
}

bool VkGsRenderer::save_pipeline_cache() const noexcept {
    if (device_ == VK_NULL_HANDLE || pipeline_cache_ == VK_NULL_HANDLE || cfg_.pipeline_cache_path.empty()) {
        return false;
    }
    try {
        std::size_t data_size = 0u;
        if (vkGetPipelineCacheData(device_, pipeline_cache_, &data_size, nullptr) != VK_SUCCESS || data_size == 0u) {
            return false;
        }
        std::vector<uint8_t> payload(data_size);
        if (vkGetPipelineCacheData(device_, pipeline_cache_, &data_size, payload.data()) != VK_SUCCESS || data_size == 0u) {
            return false;
        }
        payload.resize(data_size);

        PipelineCacheFileHeader hdr{};
        hdr.magic        = kPipelineCacheMagic;
        hdr.version      = kPipelineCacheVersion;
        hdr.vendor_id    = phys_vendor_id_;
        hdr.device_id    = phys_device_id_;
        std::memcpy(hdr.uuid, phys_cache_uuid_.data(), VK_UUID_SIZE);
        hdr.payload_xxh3 = ps2::common::xxh3_64(payload.data(), payload.size());

        const std::filesystem::path dst_path(cfg_.pipeline_cache_path);
        const std::filesystem::path parent = dst_path.parent_path();
        if (!parent.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(parent, ec);
        }
        const std::filesystem::path tmp_path(cfg_.pipeline_cache_path + ".tmp");
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs) return false;
            ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
            ofs.flush();
            if (!ofs.good()) return false;
        }
#ifdef _WIN32
        if (!MoveFileExW(tmp_path.c_str(), dst_path.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#else
        std::error_code ec;
        std::filesystem::rename(tmp_path, dst_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#endif
        return true;
    } catch (...) {
        return false;
    }
}

uint32_t VkGsRenderer::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const noexcept {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VkGsRenderer::create_buffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags fallback,
    bool query_bda,
    RingBuffer& out) noexcept
{
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = usage | (query_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);

    uint32_t mem_idx = find_memory_type(req.memoryTypeBits, preferred);
    out.is_rebar     = (mem_idx != UINT32_MAX) &&
                       ((preferred & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
                        (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
    if (mem_idx == UINT32_MAX) {
        mem_idx = find_memory_type(req.memoryTypeBits, fallback);
    }
    if (mem_idx == UINT32_MAX) {
        destroy_buffer(out);
        return false;
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = query_bda ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0u;

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = query_bda ? &flags_info : nullptr;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mem_idx;

    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        destroy_buffer(out);
        return false;
    }
    if (vkBindBufferMemory(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
        destroy_buffer(out);
        return false;
    }

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mp);
    if ((mp.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
        if (vkMapMemory(device_, out.memory, 0, size, 0, &out.mapped) != VK_SUCCESS) {
            destroy_buffer(out);
            return false;
        }
    }

    if (query_bda) {
        VkBufferDeviceAddressInfo bda_info{};
        bda_info.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda_info.buffer = out.buffer;
        out.bda         = vkGetBufferDeviceAddress(device_, &bda_info);
    }

    out.size = size;
    return true;
}

void VkGsRenderer::destroy_buffer(RingBuffer& b) noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    if (b.mapped != nullptr && b.memory != VK_NULL_HANDLE) {
        vkUnmapMemory(device_, b.memory);
        b.mapped = nullptr;
    }
    if (b.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, b.buffer, nullptr);
        b.buffer = VK_NULL_HANDLE;
    }
    if (b.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, b.memory, nullptr);
        b.memory = VK_NULL_HANDLE;
    }
    b.bda  = 0;
    b.size = 0;
}

VkShaderModule VkGsRenderer::load_shader_module(const std::string& path) const noexcept {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[VkGsRenderer] Failed to open SPIR-V shader: " << path << "\n";
        return VK_NULL_HANDLE;
    }
    const std::streamsize sz = file.tellg();
    if (sz <= 0 || (sz % 4) != 0) return VK_NULL_HANDLE;

    std::vector<uint32_t> code(static_cast<std::size_t>(sz) / 4u);
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(code.data()), sz);

    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = static_cast<std::size_t>(sz);
    smci.pCode    = code.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

bool VkGsRenderer::init(const VkGsRendererConfig& cfg) {
    cfg_                  = cfg;
    validation_errors_.store(0u, std::memory_order_relaxed);
    vram_generation_      = 1u;
    page_gen_.fill(0u);
    pre_submit_hook_      = nullptr;
    pre_submit_hook_user_ = nullptr;
    for (auto& f : frames_) {
        f.reset_pass_telemetry();
    }
    if (cfg_.shader_dir.empty()) {
#ifdef PS2_SHADER_BIN_DIR
        cfg_.shader_dir = PS2_SHADER_BIN_DIR;
#else
        cfg_.shader_dir = "shaders";
#endif
    }

    // 1) Instance Vulkan 1.3 (+ opcional VK_LAYER_KHRONOS_validation)
    VkApplicationInfo app{};
    app.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName   = "ps2_recomp_engine";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName        = "ps2_gs_vk";
    app.engineVersion      = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion         = VK_API_VERSION_1_3;

    std::vector<const char*> layers;
    std::vector<const char*> inst_exts;
    auto push_unique_ext = [](std::vector<const char*>& dst, const char* name) {
        if (!name || !*name) return;
        for (const char* cur : dst) {
            if (std::strcmp(cur, name) == 0) return;
        }
        dst.push_back(name);
    };
    for (const auto& ext : cfg_.host_instance_extensions) {
        push_unique_ext(inst_exts, ext.c_str());
    }
    if (cfg_.enable_swapchain) {
        uint32_t avail_ext_cnt = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &avail_ext_cnt, nullptr);
        std::vector<VkExtensionProperties> avail_exts(avail_ext_cnt);
        vkEnumerateInstanceExtensionProperties(nullptr, &avail_ext_cnt, avail_exts.data());
        for (const auto& ep : avail_exts) {
            if (std::strcmp(ep.extensionName, "VK_EXT_swapchain_colorspace") == 0) {
                push_unique_ext(inst_exts, "VK_EXT_swapchain_colorspace");
                break;
            }
        }
    }
    if (cfg_.enable_validation) {
        uint32_t layer_cnt = 0;
        vkEnumerateInstanceLayerProperties(&layer_cnt, nullptr);
        std::vector<VkLayerProperties> avail(layer_cnt);
        vkEnumerateInstanceLayerProperties(&layer_cnt, avail.data());
        for (const auto& lp : avail) {
            if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                push_unique_ext(inst_exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
                break;
            }
        }
    }

    VkInstanceCreateInfo ici{};
    ici.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo        = &app;
    ici.enabledLayerCount       = static_cast<uint32_t>(layers.size());
    ici.ppEnabledLayerNames     = layers.data();
    ici.enabledExtensionCount   = static_cast<uint32_t>(inst_exts.size());
    ici.ppEnabledExtensionNames = inst_exts.data();

    if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        return false;
    }

    if (!layers.empty()) {
        auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (create_fn != nullptr) {
            VkDebugUtilsMessengerCreateInfoEXT dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            dci.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            dci.messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            dci.pfnUserCallback = debug_messenger_cb;
            dci.pUserData       = this;
            create_fn(instance_, &dci, nullptr, &debug_msg_);
        }
    }

    // 2) Seleciona PhysicalDevice Vulkan 1.3 (preferindo GPU discreta com VK_EXT_fragment_shader_interlock)
    uint32_t dev_cnt = 0;
    vkEnumeratePhysicalDevices(instance_, &dev_cnt, nullptr);
    if (dev_cnt == 0u) {
        shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_cnt);
    vkEnumeratePhysicalDevices(instance_, &dev_cnt, devs.data());

    int best_score = -1;
    bool best_swapchain = false;
    bool best_hdr_metadata = false;
    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        uint32_t ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, exts.data());
        bool has_interlock = false;
        bool has_swapchain = false;
        bool has_hdr_metadata = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME) == 0) {
                has_interlock = true;
            } else if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
                has_swapchain = true;
            } else if (std::strcmp(e.extensionName, VK_EXT_HDR_METADATA_EXTENSION_NAME) == 0) {
                has_hdr_metadata = true;
            }
        }
        if (cfg_.enable_swapchain && !has_swapchain) continue;

        int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 100 : 10) +
                    (has_interlock ? 50 : 0);
        if (score > best_score) {
            best_score              = score;
            phys_dev_               = pd;
            interlock_supported_    = has_interlock;
            best_swapchain          = has_swapchain && cfg_.enable_swapchain;
            best_hdr_metadata       = has_hdr_metadata && best_swapchain;
            device_name_            = props.deviceName;
            timestamp_period_ns_    = props.limits.timestampPeriod;
            phys_vendor_id_         = props.vendorID;
            phys_device_id_         = props.deviceID;
            max_sampler_anisotropy_ = std::min(8.0f, props.limits.maxSamplerAnisotropy);
            std::memcpy(phys_cache_uuid_.data(), props.pipelineCacheUUID, VK_UUID_SIZE);
        }
    }
    swapchain_enabled_ = best_swapchain;
    if (phys_dev_ == VK_NULL_HANDLE) {
        shutdown();
        return false;
    }

    // 3) Queue Graphics + Compute + Transfer
    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_cnt, qfs.data());
    queue_family_ = UINT32_MAX;
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            queue_family_ = i;
            break;
        }
    }
    if (queue_family_ == UINT32_MAX) {
        shutdown();
        return false;
    }

    // 4) Device Vulkan 1.3 com Dynamic Rendering, Timeline Semaphore, BDA, Descriptor Indexing, Sync2 e Interlock
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock_feat{};
    interlock_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT;
    interlock_feat.fragmentShaderPixelInterlock = VK_TRUE;

    VkPhysicalDeviceVulkan13Features vk13{};
    vk13.sType                          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.pNext                          = interlock_supported_ ? static_cast<void*>(&interlock_feat) : nullptr;
    vk13.dynamicRendering               = VK_TRUE;
    vk13.synchronization2               = VK_TRUE;
    vk13.shaderDemoteToHelperInvocation = VK_TRUE;
    vk13.maintenance4                   = VK_TRUE;

    VkPhysicalDeviceVulkan12Features vk12{};
    vk12.sType                                         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12.pNext                                         = &vk13;
    vk12.timelineSemaphore                             = VK_TRUE;
    vk12.bufferDeviceAddress                           = VK_TRUE;
    vk12.scalarBlockLayout                             = VK_TRUE;
    vk12.descriptorIndexing                            = VK_TRUE;
    vk12.shaderSampledImageArrayNonUniformIndexing     = VK_TRUE;
    vk12.descriptorBindingPartiallyBound               = VK_TRUE;
    vk12.descriptorBindingSampledImageUpdateAfterBind  = VK_TRUE;
    vk12.descriptorBindingUpdateUnusedWhilePending     = VK_TRUE;
    vk12.runtimeDescriptorArray                        = VK_TRUE;

    VkPhysicalDeviceVulkan11Features vk11{};
    vk11.sType                = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vk11.pNext                = &vk12;
    vk11.shaderDrawParameters = VK_TRUE;

    VkPhysicalDeviceFeatures avail_core{};
    vkGetPhysicalDeviceFeatures(phys_dev_, &avail_core);
    VkPhysicalDeviceFeatures core_feats{};
    core_feats.fragmentStoresAndAtomics  = VK_TRUE;
    core_feats.multiDrawIndirect         = VK_TRUE;
    core_feats.drawIndirectFirstInstance = VK_TRUE;
    core_feats.samplerAnisotropy         = avail_core.samplerAnisotropy;
    core_feats.dualSrcBlend              = avail_core.dualSrcBlend;
    core_feats.textureCompressionBC      = avail_core.textureCompressionBC;
    core_feats.shaderStorageImageExtendedFormats = avail_core.shaderStorageImageExtendedFormats;
    dual_src_blend_supported_            = (avail_core.dualSrcBlend == VK_TRUE);
    bc7_supported_                       = (avail_core.textureCompressionBC == VK_TRUE);
    VkFormatProperties d32_fp{};
    vkGetPhysicalDeviceFormatProperties(phys_dev_, VK_FORMAT_D32_SFLOAT, &d32_fp);
    constexpr VkFormatFeatureFlags kDepthBlitFeats =
        VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    d32_blit_supported_ = (d32_fp.optimalTilingFeatures & kDepthBlitFeats) == kDepthBlitFeats;
    anisotropy_enabled_                  = (avail_core.samplerAnisotropy == VK_TRUE);

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount       = 1u;
    qci.pQueuePriorities = &q_prio;

    std::vector<const char*> dev_exts;
    if (interlock_supported_) {
        dev_exts.push_back(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME);
    }
    if (swapchain_enabled_) {
        dev_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        if (best_hdr_metadata) {
            dev_exts.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
        }
    }

    VkDeviceCreateInfo dci{};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &vk11;
    dci.queueCreateInfoCount    = 1u;
    dci.pQueueCreateInfos       = &qci;
    dci.enabledExtensionCount   = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    dci.pEnabledFeatures        = &core_feats;

    if (vkCreateDevice(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) {
        shutdown();
        return false;
    }
    vkGetDeviceQueue(device_, queue_family_, 0u, &queue_);

    // 5) Command Pool + Command Buffer + Timeline Semaphore
    VkCommandPoolCreateInfo cpci{};
    cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = cmd_pool_;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(device_, &cbai, &cmd_buf_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    VkSemaphoreTypeCreateInfo sem_type{};
    sem_type.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    sem_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    sem_type.initialValue  = 0u;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &sem_type;
    if (vkCreateSemaphore(device_, &sci, nullptr, &timeline_sem_) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    // Ring-buffer de 2 frames-in-flight (CommandPool + CommandBuffer + QueryPool de timestamps)
    for (uint32_t fi = 0; fi < kFramesInFlight; ++fi) {
        if (vkCreateCommandPool(device_, &cpci, nullptr, &frames_[fi].cmd_pool) != VK_SUCCESS) {
            shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo fcbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                          frames_[fi].cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
        if (vkAllocateCommandBuffers(device_, &fcbai, &frames_[fi].cmd_buf) != VK_SUCCESS) {
            shutdown();
            return false;
        }
        VkQueryPoolCreateInfo qpci{};
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2u;
        if (vkCreateQueryPool(device_, &qpci, nullptr, &frames_[fi].ts_pool) != VK_SUCCESS) {
            shutdown();
            return false;
        }
    }

    // 6) VRAM canônica de 4 MiB + Staging (16 MiB para 2 frames) + Resizable BAR Ring Buffers (2 metades)
    constexpr VkMemoryPropertyFlags kRebar =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (!create_buffer(4u * 1024u * 1024u,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, kHostCoherent, false, vram_ssbo_) ||
        !create_buffer(16u * 1024u * 1024u,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       kHostCoherent, kHostCoherent, false, upload_staging_) ||
        !create_buffer(16u * 1024u * 1024u, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kRebar, kHostCoherent, false, vb_ring_) ||
        !create_buffer(8u * 1024u * 1024u,  VK_BUFFER_USAGE_INDEX_BUFFER_BIT,  kRebar, kHostCoherent, false, ib_ring_) ||
        !create_buffer(4u * 1024u * 1024u,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kRebar, kHostCoherent, true, state_bda_ring_) ||
        !create_buffer(2u * 1024u * 1024u,  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, kRebar, kHostCoherent, false, indirect_ring_)) {
        shutdown();
        return false;
    }

    active_fb_w_1x_ = cfg_.fb_width;
    active_fb_h_1x_ = cfg_.fb_height;
    active_fb_hd_w_ = cfg_.fb_width;
    active_fb_hd_h_ = cfg_.fb_height;
    active_fb_psm_  = 0x00u;
    slot_rtt_fbp_.fill(UINT32_MAX);
    slot_hd_meta_.fill(SlotHdMeta{});

    // Pre-reserve command-tape vectors once at init to eliminate steady-state frame reallocations
    assembler_.vertices.reserve(65536u);
    assembler_.indices.reserve(98304u);
    states_.reserve(4096u);
    preamble_ops_.reserve(256u);
    body_ops_.reserve(1024u);
    tape_cmds_.reserve(4096u);
    body_copies_.reserve(256u);
    body_kill_masks_.reserve(128u);
    body_rtt_reads_.reserve(256u);
    pre_img_barriers_.reserve(128u);
    post_img_barriers_.reserve(128u);

    if (!bindless_.init(device_, anisotropy_enabled_, max_sampler_anisotropy_) ||
        !create_targets() || !init_pipeline_cache() || !create_pipelines()) {
        shutdown();
        return false;
    }

    if (!cfg_.hd_pack_dir.empty()) {
        HdTexManagerConfig hcfg{};
        hcfg.pack_dir          = cfg_.hd_pack_dir;
        hcfg.sync_load         = cfg_.hd_pack_sync_load;
        hcfg.bc7_gpu_supported = bc7_supported_;
        auto mgr = std::make_unique<HdTexManager>();
        if (mgr->init(device_, phys_dev_, timeline_sem_, &bindless_, hcfg) && mgr->has_pack()) {
            hd_tex_mgr_ = std::move(mgr);
            vram_cpu_mirror_.assign(kPs2VramBytes, 0u);
        }
    }

    return true;
}

bool VkGsRenderer::create_targets() noexcept {
    // Cor compartilhada entre Fast-Path (R8G8B8A8_UNORM) e Interlock-Path (R32_UINT via MUTABLE_FORMAT)
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags         = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent        = {cfg_.fb_width, cfg_.fb_height, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device_, &ici, nullptr, &color_img_) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, color_img_, &req);
    uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &color_mem_) != VK_SUCCESS) return false;
    vkBindImageMemory(device_, color_img_, color_mem_, 0);

    VkImageViewCreateInfo ivci{};
    ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image                           = color_img_;
    ivci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format                          = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount     = 1u;
    ivci.subresourceRange.layerCount     = 1u;
    if (vkCreateImageView(device_, &ivci, nullptr, &color_view_unorm_) != VK_SUCCESS) return false;

    ivci.format = VK_FORMAT_R32_UINT;
    if (vkCreateImageView(device_, &ivci, nullptr, &color_view_r32ui_) != VK_SUCCESS) return false;

    // Depth R32_UINT para Interlock (u_DepthZB)
    ici.flags  = 0;
    ici.format = VK_FORMAT_R32_UINT;
    ici.usage  = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(device_, &ici, nullptr, &depth_img_) != VK_SUCCESS) return false;
    vkGetImageMemoryRequirements(device_, depth_img_, &req);
    m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mai   = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &depth_mem_) != VK_SUCCESS) return false;
    vkBindImageMemory(device_, depth_img_, depth_mem_, 0);

    ivci.image  = depth_img_;
    ivci.format = VK_FORMAT_R32_UINT;
    if (vkCreateImageView(device_, &ivci, nullptr, &depth_view_r32ui_) != VK_SUCCESS) return false;

    // Depth D32_SFLOAT para Fast-Path Hardware Early-Z (SAMPLED para sync D32->R32 e TRANSFER_SRC para depth export)
    ici.format = VK_FORMAT_D32_SFLOAT;
    ici.usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (vkCreateImage(device_, &ici, nullptr, &fast_depth_img_) != VK_SUCCESS) return false;
    vkGetImageMemoryRequirements(device_, fast_depth_img_, &req);
    m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mai   = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &fast_depth_mem_) != VK_SUCCESS) return false;
    vkBindImageMemory(device_, fast_depth_img_, fast_depth_mem_, 0);

    ivci.image                       = fast_depth_img_;
    ivci.format                      = VK_FORMAT_D32_SFLOAT;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (vkCreateImageView(device_, &ivci, nullptr, &fast_depth_view_) != VK_SUCCESS) return false;

    // Descriptor Set 1 (u_ColorFB, u_DepthZB) para gs_interlock_rov.frag
    VkDescriptorSetLayoutBinding rov_b[2]{};
    rov_b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    rov_b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, rov_b};
    if (vkCreateDescriptorSetLayout(device_, &dlci, nullptr, &rov_set_layout_) != VK_SUCCESS) return false;

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024u};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
                                    VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 512u, 1u, &dps};
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &rov_pool_) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, rov_pool_, 1u, &rov_set_layout_};
    if (vkAllocateDescriptorSets(device_, &dsai, &rov_set_) != VK_SUCCESS) return false;
    active_rov_set_ = rov_set_;

    VkDescriptorImageInfo img_infos[2]{
        {VK_NULL_HANDLE, color_view_r32ui_, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, depth_view_r32ui_, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = rov_set_;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo      = &img_infos[i];
    }
    vkUpdateDescriptorSets(device_, 2u, writes, 0u, nullptr);

    // Compute Descriptor Set Layouts: Upload (2 SSBOs) e Unswizzle (1 SSBO + 1 Storage Image)
    VkDescriptorSetLayoutBinding comp_b[2]{};
    comp_b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    comp_b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo clci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, comp_b};
    if (vkCreateDescriptorSetLayout(device_, &clci, nullptr, &compute_set_layout_) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding unswz_b[2]{};
    unswz_b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    unswz_b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ulci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, unswz_b};
    if (vkCreateDescriptorSetLayout(device_, &ulci, nullptr, &unswizzle_set_layout_) != VK_SUCCESS) return false;

    VkDescriptorPoolSize c_sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  2u},
    };
    VkDescriptorPoolCreateInfo c_pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2u, 2u, c_sizes};
    if (vkCreateDescriptorPool(device_, &c_pci, nullptr, &compute_pool_) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo u_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, compute_pool_, 1u, &compute_set_layout_};
    if (vkAllocateDescriptorSets(device_, &u_ai, &upload_set_) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo unswz_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, compute_pool_, 1u, &unswizzle_set_layout_};
    if (vkAllocateDescriptorSets(device_, &unswz_ai, &unswizzle_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo buf_infos[2]{
        {upload_staging_.buffer, 0, upload_staging_.size},
        {vram_ssbo_.buffer,      0, vram_ssbo_.size},
    };
    VkWriteDescriptorSet c_writes[3]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        c_writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        c_writes[i].dstSet          = upload_set_;
        c_writes[i].dstBinding      = i;
        c_writes[i].descriptorCount = 1u;
        c_writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        c_writes[i].pBufferInfo     = &buf_infos[i];
    }
    c_writes[2].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    c_writes[2].dstSet          = unswizzle_set_;
    c_writes[2].dstBinding      = 0u;
    c_writes[2].descriptorCount = 1u;
    c_writes[2].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    c_writes[2].pBufferInfo     = &buf_infos[1];
    vkUpdateDescriptorSets(device_, 3u, c_writes, 0u, nullptr);

    // Pool dedicado para descriptor sets de unswizzle em cache (1 set por textura/versao, sem mutar in-flight)
    VkDescriptorPoolSize tu_sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3072u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  3072u},
    };
    VkDescriptorPoolCreateInfo tu_pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
                                      VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 3072u, 2u, tu_sizes};
    if (vkCreateDescriptorPool(device_, &tu_pci, nullptr, &tex_unswz_pool_) != VK_SUCCESS) return false;

    // Descriptor sets dedicados para sync Z-buffer (D32_SFLOAT <-> R32_UINT) sem alias com u_ColorFB
    VkDescriptorSetLayoutBinding zs_b[2]{};
    zs_b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    zs_b[1] = {1u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo zslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, zs_b};
    if (vkCreateDescriptorSetLayout(device_, &zslci, nullptr, &z_sync_set_layout_) != VK_SUCCESS) return false;
    VkDescriptorPoolSize zs_sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256u},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256u},
    };
    VkDescriptorPoolCreateInfo zspci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
                                     VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 256u, 2u, zs_sizes};
    if (vkCreateDescriptorPool(device_, &zspci, nullptr, &z_sync_pool_) != VK_SUCCESS) return false;
    z_sync_set_ = allocate_z_sync_set(depth_view_r32ui_, fast_depth_view_);
    if (z_sync_set_ == VK_NULL_HANDLE) return false;
    col_min_alpha_.fill(0u);
    col_max_alpha_.fill(255u);
    slot_min_alpha_.fill(0u);
    slot_max_alpha_.fill(255u);
    slot_min_alpha_[0u] = 255u; // fallback 1x1 branca (1,1,1,1)

    // Textura fallback 1x1 branca no slot bindless 0 (evita acesso inválido quando tme=0/slot=0)
    VkImageCreateInfo fici{};
    fici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    fici.imageType     = VK_IMAGE_TYPE_2D;
    fici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    fici.extent        = {1u, 1u, 1u};
    fici.mipLevels     = 1u;
    fici.arrayLayers   = 1u;
    fici.samples       = VK_SAMPLE_COUNT_1_BIT;
    fici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    fici.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    fici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    fici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &fici, nullptr, &fallback_tex_img_) != VK_SUCCESS) return false;
    vkGetImageMemoryRequirements(device_, fallback_tex_img_, &req);
    m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mai   = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &fallback_tex_mem_) != VK_SUCCESS) return false;
    vkBindImageMemory(device_, fallback_tex_img_, fallback_tex_mem_, 0);
    VkImageViewCreateInfo fivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, fallback_tex_img_,
                                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (vkCreateImageView(device_, &fivci, nullptr, &fallback_tex_view_) != VK_SUCCESS) return false;
    fallback_tex_slot_ = 0u; // Slot 0 reservado exclusivamente para fallback
    bindless_.update_texture_view(fallback_tex_slot_, fallback_tex_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // Inicializa fallback 1x1 para branco em SHADER_READ_ONLY_OPTIMAL
    {
        // Wait for any in-flight async FrameSlot before writing to offset 0 of shared ring buffers via cmd_buf_.
    wait_idle();
    vkResetCommandBuffer(cmd_buf_, 0);
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer(cmd_buf_, &cbi);
        cmd_image_barrier2(cmd_buf_, fallback_tex_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                           VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue white{};
        white.float32[0] = white.float32[1] = white.float32[2] = white.float32[3] = 1.0f;
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(cmd_buf_, fallback_tex_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1u, &rng);
        cmd_image_barrier2(cmd_buf_, fallback_tex_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vkEndCommandBuffer(cmd_buf_);
        const uint64_t sv = ++timeline_val_;
        VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
        VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, sv, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
        {
            std::scoped_lock lk(queue_mutex_);
            vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE);
        }
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &sv};
        vkWaitSemaphores(device_, &wi, UINT64_MAX);
    }

    return true;
}

bool VkGsRenderer::create_pipelines() noexcept {
    // 1) Graphics Pipeline Layout: Set 0 (Bindless) + Set 1 (ROV targets) + Push Constants (16 B)
    VkDescriptorSetLayout set_layouts[2]{bindless_.layout(), rov_set_layout_};
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(DrawPushConstants)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 2u;
    plci.pSetLayouts            = set_layouts;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges    = &pcr;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &gfx_pipe_layout_) != VK_SUCCESS) return false;

    vert_mod_             = load_shader_module(cfg_.shader_dir + "/gs_uber.vert.spv");
    fast_frag_mod_        = load_shader_module(cfg_.shader_dir + "/gs_fast.frag.spv");
    fast_earlyz_frag_mod_ = load_shader_module(cfg_.shader_dir + "/gs_fast_earlyz.frag.spv");
    VkShaderModule rov_frag_mod = load_shader_module(cfg_.shader_dir + "/gs_interlock_rov.frag.spv");
    if (vert_mod_ == VK_NULL_HANDLE || fast_frag_mod_ == VK_NULL_HANDLE) {
        if (rov_frag_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, rov_frag_mod, nullptr);
        return false;
    }
    if (fast_earlyz_frag_mod_ == VK_NULL_HANDLE) fast_earlyz_frag_mod_ = fast_frag_mod_;

    // Pre-cria variante opaca Early-Z e, quando prewarm_fast_pipelines=true, pre-aquece variantes comuns de FastRopKey
    if (get_or_create_fast_pipeline(FastRopKey{0u, 0u, 1u}) == VK_NULL_HANDLE ||
        get_or_create_fast_pipeline(FastRopKey{0u, 0u, 0u}) == VK_NULL_HANDLE) {
        if (rov_frag_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, rov_frag_mod, nullptr);
        return false;
    }
    if (cfg_.prewarm_fast_pipelines) {
        const uint8_t max_bm = dual_src_blend_supported_ ? 7u : 1u;
        for (uint8_t bm = 0u; bm < max_bm; ++bm) {
            for (uint8_t wm = 0u; wm < 2u; ++wm) {
                for (uint8_t ez = 0u; ez < 2u; ++ez) {
                    (void)get_or_create_fast_pipeline(FastRopKey{bm, wm, ez});
                }
            }
        }
    }

    // Vertex Input para GsVertexHighRes (32 bytes) — usado pelo pipeline Interlock (ROV)
    VkVertexInputBindingDescription vbind{0u, sizeof(GsVertexHighRes), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[6]{
        {0u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GsVertexHighRes, pos_xy)},
        {1u, 0u, VK_FORMAT_R32_SFLOAT,    offsetof(GsVertexHighRes, pos_z)},
        {2u, 0u, VK_FORMAT_R32_SFLOAT,    offsetof(GsVertexHighRes, q)},
        {3u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GsVertexHighRes, st)},
        {4u, 0u, VK_FORMAT_R32_UINT,      offsetof(GsVertexHighRes, rgba)},
        {5u, 0u, VK_FORMAT_R32_UINT,      offsetof(GsVertexHighRes, fog_flags)},
    };
    VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1u, &vbind, 6u, vattrs};
    VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1u, nullptr, 1u, nullptr};

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkDynamicState dyn_states[2]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2u, dyn_states};

    // Interlock-Path (ROV) Graphics Pipeline (sem color/depth attachment; escreve em u_ColorFB/u_DepthZB sob pixel_interlock_ordered)
    if (interlock_supported_ && rov_frag_mod != VK_NULL_HANDLE) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod_, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, rov_frag_mod, "main", nullptr};

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 0u;

        VkPipelineRenderingCreateInfo rend{};
        rend.sType                = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rend.colorAttachmentCount = 0u;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext               = &rend;
        gpci.stageCount          = 2u;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vis;
        gpci.pInputAssemblyState = &ias;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.pDynamicState       = &dyn;
        gpci.layout              = gfx_pipe_layout_;

        if (vkCreateGraphicsPipelines(device_, pipeline_cache_, 1u, &gpci, nullptr, &interlock_pipeline_) != VK_SUCCESS) {
            vkDestroyShaderModule(device_, rov_frag_mod, nullptr);
            return false;
        }
    }

    if (rov_frag_mod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, rov_frag_mod, nullptr);

    // 1b) Z-Sync Pipelines: D32_SFLOAT -> R32_UINT (compute) e R32_UINT -> D32_SFLOAT (depth-only fullscreen draw)
    {
        VkPushConstantRange zpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ZSyncPC)};
        VkPipelineLayoutCreateInfo zplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &z_sync_set_layout_, 1u, &zpcr};
        if (vkCreatePipelineLayout(device_, &zplci, nullptr, &z_sync_pipe_layout_) == VK_SUCCESS) {
            VkShaderModule d2r_mod = load_shader_module(cfg_.shader_dir + "/gs_z_d32_to_r32.comp.spv");
            if (d2r_mod != VK_NULL_HANDLE) {
                VkComputePipelineCreateInfo cpci{};
                cpci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                cpci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, d2r_mod, "main", nullptr};
                cpci.layout = z_sync_pipe_layout_;
                vkCreateComputePipelines(device_, pipeline_cache_, 1u, &cpci, nullptr, &z_d32_to_r32_pipe_);
                vkDestroyShaderModule(device_, d2r_mod, nullptr);
            }
            VkShaderModule r2d_v = load_shader_module(cfg_.shader_dir + "/gs_z_r32_to_d32.vert.spv");
            VkShaderModule r2d_f = load_shader_module(cfg_.shader_dir + "/gs_z_r32_to_d32.frag.spv");
            if (r2d_v != VK_NULL_HANDLE && r2d_f != VK_NULL_HANDLE) {
                VkPipelineShaderStageCreateInfo stages[2]{
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, r2d_v, "main", nullptr},
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, r2d_f, "main", nullptr},
                };
                VkPipelineVertexInputStateCreateInfo empty_vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 0u, nullptr, 0u, nullptr};
                VkPipelineDepthStencilStateCreateInfo ds{};
                ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
                ds.depthTestEnable  = VK_TRUE;
                ds.depthWriteEnable = VK_TRUE;
                ds.depthCompareOp   = VK_COMPARE_OP_ALWAYS;
                VkPipelineColorBlendAttachmentState cba{};
                cba.colorWriteMask = 0u; // Nao toca em cor; roda dentro do mesmo RenderPass Fast-Path
                VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1u, &cba, {}};
                VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
                VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1u, &color_fmt, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED};
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rend, 0, 2u, stages,
                                                  &empty_vis, &ias, nullptr, &vps, &rs, &ms, &ds, &cb, &dyn,
                                                  z_sync_pipe_layout_, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, -1};
                vkCreateGraphicsPipelines(device_, pipeline_cache_, 1u, &gpci, nullptr, &z_r32_to_d32_pipe_);
            }
            if (r2d_v != VK_NULL_HANDLE) vkDestroyShaderModule(device_, r2d_v, nullptr);
            if (r2d_f != VK_NULL_HANDLE) vkDestroyShaderModule(device_, r2d_f, nullptr);
        }
        if (interlock_supported_ && (z_d32_to_r32_pipe_ == VK_NULL_HANDLE || z_r32_to_d32_pipe_ == VK_NULL_HANDLE)) {
            return false;
        }
    }

    // 2) Compute Pipelines em cache: gs_swizzle_upload.comp.spv e gs_unswizzle_clut.comp.spv
    VkShaderModule swz_mod = load_shader_module(cfg_.shader_dir + "/gs_swizzle_upload.comp.spv");
    if (swz_mod != VK_NULL_HANDLE) {
        VkPushConstantRange spcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SwizzleUploadPC)};
        VkPipelineLayoutCreateInfo splci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &compute_set_layout_, 1u, &spcr};
        if (vkCreatePipelineLayout(device_, &splci, nullptr, &swizzle_pipe_layout_) == VK_SUCCESS) {
            VkComputePipelineCreateInfo cpci{};
            cpci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, swz_mod, "main", nullptr};
            cpci.layout = swizzle_pipe_layout_;
            vkCreateComputePipelines(device_, pipeline_cache_, 1u, &cpci, nullptr, &swizzle_upload_pipe_);
        }
        vkDestroyShaderModule(device_, swz_mod, nullptr);
    }

    VkShaderModule unswz_mod = load_shader_module(cfg_.shader_dir + "/gs_unswizzle_clut.comp.spv");
    if (unswz_mod != VK_NULL_HANDLE) {
        VkPushConstantRange upcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(UnswizzlePC)};
        VkPipelineLayoutCreateInfo uplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &unswizzle_set_layout_, 1u, &upcr};
        if (vkCreatePipelineLayout(device_, &uplci, nullptr, &unswizzle_pipe_layout_) == VK_SUCCESS) {
            VkComputePipelineCreateInfo cpci{};
            cpci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, unswz_mod, "main", nullptr};
            cpci.layout = unswizzle_pipe_layout_;
            vkCreateComputePipelines(device_, pipeline_cache_, 1u, &cpci, nullptr, &unswizzle_clut_pipe_);
        }
        vkDestroyShaderModule(device_, unswz_mod, nullptr);
    }

    return true;
}

void VkGsRenderer::destroy_hd_caches(bool destroy_present) noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    for (auto& [k, fb] : fb_cache_) {
        (void)k;
        if (fb.bindless_tex_id != 0u) {
            if (fb.bindless_tex_id < slot_hd_meta_.size()) slot_hd_meta_[fb.bindless_tex_id] = SlotHdMeta{};
            bindless_.release_texture_slot(fb.bindless_tex_id);
        }
        if (fb.color_view_r32ui != VK_NULL_HANDLE) vkDestroyImageView(device_, fb.color_view_r32ui, nullptr);
        if (fb.color_view_unorm != VK_NULL_HANDLE) vkDestroyImageView(device_, fb.color_view_unorm, nullptr);
        if (fb.color_img != VK_NULL_HANDLE)        vkDestroyImage(device_, fb.color_img, nullptr);
        if (fb.color_mem != VK_NULL_HANDLE)        vkFreeMemory(device_, fb.color_mem, nullptr);
    }
    fb_cache_.clear();

    for (auto& [k, zb] : zb_cache_) {
        (void)k;
        if (zb.z_sync_set != VK_NULL_HANDLE && z_sync_pool_ != VK_NULL_HANDLE) {
            vkFreeDescriptorSets(device_, z_sync_pool_, 1u, &zb.z_sync_set);
        }
        if (zb.fast_depth_view != VK_NULL_HANDLE)  vkDestroyImageView(device_, zb.fast_depth_view, nullptr);
        if (zb.fast_depth_img != VK_NULL_HANDLE)   vkDestroyImage(device_, zb.fast_depth_img, nullptr);
        if (zb.fast_depth_mem != VK_NULL_HANDLE)   vkFreeMemory(device_, zb.fast_depth_mem, nullptr);
        if (zb.depth_view_r32ui != VK_NULL_HANDLE) vkDestroyImageView(device_, zb.depth_view_r32ui, nullptr);
        if (zb.depth_img != VK_NULL_HANDLE)        vkDestroyImage(device_, zb.depth_img, nullptr);
        if (zb.depth_mem != VK_NULL_HANDLE)        vkFreeMemory(device_, zb.depth_mem, nullptr);
    }
    zb_cache_.clear();

    if (rov_pool_ != VK_NULL_HANDLE) {
        for (auto& [k, ds] : rov_pair_cache_) {
            (void)k;
            if (ds != VK_NULL_HANDLE) vkFreeDescriptorSets(device_, rov_pool_, 1u, &ds);
        }
    }
    rov_pair_cache_.clear();

    if (destroy_present) {
        for (auto& f : frames_) {
            if (f.present_view != VK_NULL_HANDLE)       { vkDestroyImageView(device_, f.present_view, nullptr); f.present_view = VK_NULL_HANDLE; }
            if (f.present_img != VK_NULL_HANDLE)        { vkDestroyImage(device_, f.present_img, nullptr); f.present_img = VK_NULL_HANDLE; }
            if (f.present_mem != VK_NULL_HANDLE)        { vkFreeMemory(device_, f.present_mem, nullptr); f.present_mem = VK_NULL_HANDLE; }
            f.present_w = f.present_h = 0;
            f.present_init = false;
            if (f.present_depth_view != VK_NULL_HANDLE) { vkDestroyImageView(device_, f.present_depth_view, nullptr); f.present_depth_view = VK_NULL_HANDLE; }
            if (f.present_depth_img != VK_NULL_HANDLE)  { vkDestroyImage(device_, f.present_depth_img, nullptr); f.present_depth_img = VK_NULL_HANDLE; }
            if (f.present_depth_mem != VK_NULL_HANDLE)  { vkFreeMemory(device_, f.present_depth_mem, nullptr); f.present_depth_mem = VK_NULL_HANDLE; }
            f.present_depth_w = f.present_depth_h = 0;
            f.present_depth_init = false;
        }
    }

    if (self_rtt_slot_ != 0u) {
        if (self_rtt_slot_ < slot_hd_meta_.size()) slot_hd_meta_[self_rtt_slot_] = SlotHdMeta{};
        bindless_.release_texture_slot(self_rtt_slot_);
        self_rtt_slot_ = 0u;
    }
    if (self_rtt_view_ != VK_NULL_HANDLE) { vkDestroyImageView(device_, self_rtt_view_, nullptr); self_rtt_view_ = VK_NULL_HANDLE; }
    if (self_rtt_img_ != VK_NULL_HANDLE)  { vkDestroyImage(device_, self_rtt_img_, nullptr); self_rtt_img_ = VK_NULL_HANDLE; }
    if (self_rtt_mem_ != VK_NULL_HANDLE)  { vkFreeMemory(device_, self_rtt_mem_, nullptr); self_rtt_mem_ = VK_NULL_HANDLE; }
    self_rtt_w_ = self_rtt_h_ = 0u;
    self_rtt_img_initialized_ = false;
    invalidate_self_rtt();

    active_fb_      = nullptr;
    active_zb_      = nullptr;
    active_fb_key_  = FbKey{UINT32_MAX, 0u, 0u};
    active_zb_key_  = UINT64_MAX;
    active_rov_set_ = rov_set_;
    active_fb_w_1x_ = cfg_.fb_width;
    active_fb_h_1x_ = cfg_.fb_height;
    active_fb_hd_w_ = cfg_.fb_width;
    active_fb_hd_h_ = cfg_.fb_height;
    active_fb_psm_  = 0x00u;
    slot_rtt_fbp_.fill(UINT32_MAX);
}

void VkGsRenderer::destroy_host_textures() noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    for (auto& [slot, ht] : host_textures_) {
        if (slot != 0u) {
            if (slot < slot_hd_meta_.size())   slot_hd_meta_[slot]   = SlotHdMeta{};
            if (slot < slot_min_alpha_.size()) slot_min_alpha_[slot] = 0u;
            if (slot < slot_max_alpha_.size()) slot_max_alpha_[slot] = 255u;
            if (slot < slot_rtt_fbp_.size())   slot_rtt_fbp_[slot]   = UINT32_MAX;
            bindless_.release_texture_slot(slot);
        }
        if (ht.view != VK_NULL_HANDLE) vkDestroyImageView(device_, ht.view, nullptr);
        if (ht.img != VK_NULL_HANDLE)  vkDestroyImage(device_, ht.img, nullptr);
        if (ht.mem != VK_NULL_HANDLE)  vkFreeMemory(device_, ht.mem, nullptr);
    }
    host_textures_.clear();
}

void VkGsRenderer::destroy_tex_cache(bool include_host_textures) noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    for (auto& [k, grp] : tex_cache_) {
        (void)k;
        for (auto& t : grp.versions) {
            if (t.slot != 0u) {
                if (t.slot < slot_hd_meta_.size()) slot_hd_meta_[t.slot] = SlotHdMeta{};
                bindless_.release_texture_slot(t.slot);
            }
            if (t.unswz_set != VK_NULL_HANDLE && tex_unswz_pool_ != VK_NULL_HANDLE) {
                vkFreeDescriptorSets(device_, tex_unswz_pool_, 1u, &t.unswz_set);
            }
            if (t.view != VK_NULL_HANDLE) vkDestroyImageView(device_, t.view, nullptr);
            if (t.img != VK_NULL_HANDLE)  vkDestroyImage(device_, t.img, nullptr);
            if (t.mem != VK_NULL_HANDLE)  vkFreeMemory(device_, t.mem, nullptr);
        }
    }
    tex_cache_.clear();
    total_cached_textures_ = 0u;

    if (include_host_textures) {
        destroy_host_textures();
    }
}

void VkGsRenderer::wait_idle() noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    if (timeline_sem_ != VK_NULL_HANDLE && timeline_val_ > 0u) {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &timeline_val_};
        vkWaitSemaphores(device_, &wi, UINT64_MAX);
    } else {
        std::scoped_lock lk(queue_mutex_);
        vkDeviceWaitIdle(device_);
    }
}

void VkGsRenderer::set_upscale_factor(float factor) noexcept {
    const float clamped = std::clamp(factor, 1.0f, 8.0f);
    if (std::abs(clamped - cfg_.upscale_factor) < 1e-4f) return;
    if (device_ == VK_NULL_HANDLE) { cfg_.upscale_factor = clamped; return; }
    flush_and_submit_open_slot(true);
    clear_tape();
    cfg_.upscale_factor = clamped;
    destroy_hd_caches(false);
}

void VkGsRenderer::reset_hd_caches() noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    clear_tape();
    {
        std::scoped_lock lk(queue_mutex_);
        vkDeviceWaitIdle(device_);
    }
    for (auto& f : frames_) {
        if (f.cmd_pool != VK_NULL_HANDLE) {
            vkResetCommandPool(device_, f.cmd_pool, 0);
        }
        f.recording   = false;
        f.pending_val = 0u;
        f.ts_valid    = false;
        f.reset_pass_telemetry();
    }
    destroy_hd_caches(false);
    destroy_tex_cache(false);
    if (hd_tex_mgr_) {
        hd_tex_mgr_->reset_gpu_resources();
    }
    slot_hd_meta_.fill(SlotHdMeta{});
    for (const auto& [slot, ht] : host_textures_) {
        if (slot < slot_hd_meta_.size()) {
            slot_hd_meta_[slot] = ht.hd_meta;
        }
    }
    ++vram_generation_;
}

void VkGsRenderer::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        {
            std::scoped_lock lk(queue_mutex_);
            vkDeviceWaitIdle(device_);
        }
        if (pipeline_cache_ != VK_NULL_HANDLE && vert_mod_ != VK_NULL_HANDLE && !cfg_.pipeline_cache_path.empty()) {
            (void)save_pipeline_cache();
        }
        if (hd_tex_mgr_) {
            hd_tex_mgr_->shutdown();
            hd_tex_mgr_.reset();
        }
        texture_dump_dir_.clear();
        dumped_texture_keys_.clear();
        dumped_texture_count_ = 0u;
        vram_cpu_mirror_.clear();
        slot_hd_meta_.fill(SlotHdMeta{});
        destroy_tex_cache(true);
        destroy_hd_caches();

        if (fallback_tex_view_ != VK_NULL_HANDLE) vkDestroyImageView(device_, fallback_tex_view_, nullptr);
        if (fallback_tex_img_ != VK_NULL_HANDLE)  vkDestroyImage(device_, fallback_tex_img_, nullptr);
        if (fallback_tex_mem_ != VK_NULL_HANDLE)  vkFreeMemory(device_, fallback_tex_mem_, nullptr);
        fallback_tex_view_ = VK_NULL_HANDLE;
        fallback_tex_img_  = VK_NULL_HANDLE;
        fallback_tex_mem_  = VK_NULL_HANDLE;

        for (auto& f : frames_) {
            if (f.ts_pool != VK_NULL_HANDLE)  { vkDestroyQueryPool(device_, f.ts_pool, nullptr); f.ts_pool = VK_NULL_HANDLE; }
            if (f.cmd_pool != VK_NULL_HANDLE) { vkDestroyCommandPool(device_, f.cmd_pool, nullptr); f.cmd_pool = VK_NULL_HANDLE; }
            f.cmd_buf = VK_NULL_HANDLE;
            f.pending_val = 0;
            f.recording = false;
            f.ts_valid = false;
        }

        if (unswizzle_clut_pipe_ != VK_NULL_HANDLE)   vkDestroyPipeline(device_, unswizzle_clut_pipe_, nullptr);
        if (unswizzle_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, unswizzle_pipe_layout_, nullptr);
        if (swizzle_upload_pipe_ != VK_NULL_HANDLE)   vkDestroyPipeline(device_, swizzle_upload_pipe_, nullptr);
        if (swizzle_pipe_layout_ != VK_NULL_HANDLE)   vkDestroyPipelineLayout(device_, swizzle_pipe_layout_, nullptr);
        if (z_r32_to_d32_pipe_ != VK_NULL_HANDLE)     vkDestroyPipeline(device_, z_r32_to_d32_pipe_, nullptr);
        if (z_d32_to_r32_pipe_ != VK_NULL_HANDLE)     vkDestroyPipeline(device_, z_d32_to_r32_pipe_, nullptr);
        if (z_sync_pipe_layout_ != VK_NULL_HANDLE)    vkDestroyPipelineLayout(device_, z_sync_pipe_layout_, nullptr);
        if (interlock_pipeline_ != VK_NULL_HANDLE)    vkDestroyPipeline(device_, interlock_pipeline_, nullptr);
        for (auto& fp : fast_pipelines_) {
            if (fp != VK_NULL_HANDLE) { vkDestroyPipeline(device_, fp, nullptr); fp = VK_NULL_HANDLE; }
        }
        if (gfx_pipe_layout_ != VK_NULL_HANDLE)       vkDestroyPipelineLayout(device_, gfx_pipe_layout_, nullptr);
        if (fast_earlyz_frag_mod_ != VK_NULL_HANDLE && fast_earlyz_frag_mod_ != fast_frag_mod_) {
            vkDestroyShaderModule(device_, fast_earlyz_frag_mod_, nullptr);
        }
        if (fast_frag_mod_ != VK_NULL_HANDLE)         vkDestroyShaderModule(device_, fast_frag_mod_, nullptr);
        if (vert_mod_ != VK_NULL_HANDLE)              vkDestroyShaderModule(device_, vert_mod_, nullptr);

        if (z_sync_pool_ != VK_NULL_HANDLE)           vkDestroyDescriptorPool(device_, z_sync_pool_, nullptr);
        if (z_sync_set_layout_ != VK_NULL_HANDLE)     vkDestroyDescriptorSetLayout(device_, z_sync_set_layout_, nullptr);
        if (tex_unswz_pool_ != VK_NULL_HANDLE)        vkDestroyDescriptorPool(device_, tex_unswz_pool_, nullptr);
        if (compute_pool_ != VK_NULL_HANDLE)         vkDestroyDescriptorPool(device_, compute_pool_, nullptr);
        if (unswizzle_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, unswizzle_set_layout_, nullptr);
        if (compute_set_layout_ != VK_NULL_HANDLE)   vkDestroyDescriptorSetLayout(device_, compute_set_layout_, nullptr);
        if (rov_pool_ != VK_NULL_HANDLE)             vkDestroyDescriptorPool(device_, rov_pool_, nullptr);
        if (rov_set_layout_ != VK_NULL_HANDLE)       vkDestroyDescriptorSetLayout(device_, rov_set_layout_, nullptr);
        bindless_.destroy();

        if (fast_depth_view_ != VK_NULL_HANDLE)  vkDestroyImageView(device_, fast_depth_view_, nullptr);
        if (fast_depth_img_ != VK_NULL_HANDLE)   vkDestroyImage(device_, fast_depth_img_, nullptr);
        if (fast_depth_mem_ != VK_NULL_HANDLE)   vkFreeMemory(device_, fast_depth_mem_, nullptr);
        if (depth_view_r32ui_ != VK_NULL_HANDLE) vkDestroyImageView(device_, depth_view_r32ui_, nullptr);
        if (depth_img_ != VK_NULL_HANDLE)        vkDestroyImage(device_, depth_img_, nullptr);
        if (depth_mem_ != VK_NULL_HANDLE)        vkFreeMemory(device_, depth_mem_, nullptr);
        if (color_view_r32ui_ != VK_NULL_HANDLE) vkDestroyImageView(device_, color_view_r32ui_, nullptr);
        if (color_view_unorm_ != VK_NULL_HANDLE) vkDestroyImageView(device_, color_view_unorm_, nullptr);
        if (color_img_ != VK_NULL_HANDLE)        vkDestroyImage(device_, color_img_, nullptr);
        if (color_mem_ != VK_NULL_HANDLE)        vkFreeMemory(device_, color_mem_, nullptr);

        destroy_buffer(indirect_ring_);
        destroy_buffer(state_bda_ring_);
        destroy_buffer(ib_ring_);
        destroy_buffer(vb_ring_);
        destroy_buffer(upload_staging_);
        destroy_buffer(vram_ssbo_);

        if (timeline_sem_ != VK_NULL_HANDLE) vkDestroySemaphore(device_, timeline_sem_, nullptr);
        if (pipeline_cache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
        if (cmd_pool_ != VK_NULL_HANDLE)     vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE) {
        if (debug_msg_ != VK_NULL_HANDLE) {
            auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy_fn != nullptr) destroy_fn(instance_, debug_msg_, nullptr);
            debug_msg_ = VK_NULL_HANDLE;
        }
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }

    unswizzle_clut_pipe_ = swizzle_upload_pipe_ = z_r32_to_d32_pipe_ = z_d32_to_r32_pipe_ = interlock_pipeline_ = VK_NULL_HANDLE;
    unswizzle_pipe_layout_ = swizzle_pipe_layout_ = z_sync_pipe_layout_ = gfx_pipe_layout_ = VK_NULL_HANDLE;
    vert_mod_ = fast_frag_mod_ = fast_earlyz_frag_mod_ = VK_NULL_HANDLE;
    z_sync_pool_ = tex_unswz_pool_ = compute_pool_ = rov_pool_ = VK_NULL_HANDLE;
    z_sync_set_layout_ = unswizzle_set_layout_ = compute_set_layout_ = rov_set_layout_ = VK_NULL_HANDLE;
    z_sync_set_ = upload_set_ = unswizzle_set_ = rov_set_ = VK_NULL_HANDLE;
    fast_depth_view_ = depth_view_r32ui_ = color_view_r32ui_ = color_view_unorm_ = VK_NULL_HANDLE;
    fast_depth_img_ = depth_img_ = color_img_ = VK_NULL_HANDLE;
    fast_depth_mem_ = depth_mem_ = color_mem_ = VK_NULL_HANDLE;
    timeline_sem_ = VK_NULL_HANDLE;
    pipeline_cache_ = VK_NULL_HANDLE;
    cmd_pool_ = VK_NULL_HANDLE;
    pre_submit_hook_ = nullptr;
    pre_submit_hook_user_ = nullptr;
    for (auto& f : frames_) {
        f.reset_pass_telemetry();
    }
    page_gen_.fill(0u);
    vram_generation_ = 1u;
}

void VkGsRenderer::merge_frame_telemetry(const VkGsTelemetry& prev_pass) noexcept {
    telemetry_.rov_gpu_ms            += prev_pass.rov_gpu_ms;
    telemetry_.semaphore_wait_ms     += prev_pass.semaphore_wait_ms;
    telemetry_.upload_buffer_mb      += prev_pass.upload_buffer_mb;
    telemetry_.frame_draws           += prev_pass.frame_draws;
    telemetry_.frame_indirect_cmds   += prev_pass.frame_indirect_cmds;
    telemetry_.fast_rop_draws        += prev_pass.fast_rop_draws;
    telemetry_.rov_fallback_draws    += prev_pass.rov_fallback_draws;
    telemetry_.fast_rov_transitions  += prev_pass.fast_rov_transitions;
    telemetry_.frame_render_passes   += prev_pass.frame_render_passes;
    telemetry_.frame_segments        += prev_pass.frame_segments;
    telemetry_.frame_self_rtt_copies += prev_pass.frame_self_rtt_copies;
    telemetry_.frame_hd_copies       += prev_pass.frame_hd_copies;
    telemetry_.uber_batch_coalescence = (telemetry_.frame_indirect_cmds > 0u)
        ? (static_cast<double>(telemetry_.frame_draws) / static_cast<double>(telemetry_.frame_indirect_cmds))
        : 1.0;
}

bool VkGsRenderer::has_display_surface(
    uint32_t disp_fbp, uint32_t disp_fbw, uint32_t disp_psm,
    uint32_t disp_w_1x, uint32_t disp_h_1x,
    uint32_t* out_fb_w_1x, uint32_t* out_fb_h_1x) const noexcept
{
    if (out_fb_w_1x != nullptr) *out_fb_w_1x = 0u;
    if (out_fb_h_1x != nullptr) *out_fb_h_1x = 0u;
    if (device_ == VK_NULL_HANDLE) return false;

    if (auto it = fb_cache_.find(FbKey{disp_fbp, 0u, 0u});
        it != fb_cache_.end() && it->second.initialized && it->second.rtt_valid) {
        if (out_fb_w_1x != nullptr) *out_fb_w_1x = it->second.width_1x;
        if (out_fb_h_1x != nullptr) *out_fb_h_1x = it->second.height_1x;
        return true;
    }
    if (disp_fbp >= kGuestVramBlocks) return false;

    const uint32_t w1      = std::clamp(disp_w_1x > 0u ? disp_w_1x : (disp_fbw > 0u ? disp_fbw * 64u : 512u), 64u, 1024u);
    const uint32_t h1      = std::clamp(disp_h_1x > 0u ? disp_h_1x : 448u, 64u, 1024u);
    const uint32_t use_fbw = (disp_fbw > 0u) ? disp_fbw : std::max<uint32_t>((w1 + 63u) / 64u, 1u);
    PageMask pm{};
    add_range_to_pages(ps2::gs::VramBlockTracker::compute_surface_range(
        disp_fbp, use_fbw, disp_psm & 0x3Fu, w1, h1), pm);
    for (int i = 0; i < 8; ++i) {
        uint64_t m = pm.w[i];
        while (m != 0u) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
            if (page_gen_[static_cast<std::size_t>(i * 64) + bit] > 0u) {
                return true;
            }
            m &= (m - 1u);
        }
    }
    return false;
}

bool VkGsRenderer::dispatch_hle_postfx(const ps2::gif::HlePostProcessDesc& desc) noexcept {
    if (hle_postfx_ == nullptr) return false;
    return hle_postfx_->execute(desc);
}

bool VkGsRenderer::clear_targets(uint32_t clear_rgba_u32, uint32_t clear_depth_u32) {
    if (device_ == VK_NULL_HANDLE) return false;
    const std::size_t px_count = static_cast<std::size_t>(cfg_.fb_width) * cfg_.fb_height;
    const VkDeviceSize bytes   = px_count * sizeof(uint32_t);
    if (bytes * 2u > upload_staging_.size) return false;
    if (frames_[cur_frame_].recording) {
        flush_and_submit_open_slot(true);
    } else {
        // Wait for any in-flight async FrameSlot before writing to offset 0 of upload_staging_.
        wait_idle();
    }

    auto* staging_u32 = static_cast<uint32_t*>(upload_staging_.mapped);
    std::fill_n(staging_u32, px_count, clear_rgba_u32);
    std::fill_n(staging_u32 + px_count, px_count, clear_depth_u32);

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    region.imageExtent      = {cfg_.fb_width, cfg_.fb_height, 1u};
    vkCmdCopyBufferToImage(cmd_buf_, upload_staging_.buffer, color_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

    region.bufferOffset = bytes;
    vkCmdCopyBufferToImage(cmd_buf_, upload_staging_.buffer, depth_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

    cmd_image_barrier2(cmd_buf_, color_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

    // Inicializa fast_depth_img_ (D32_SFLOAT) com o mesmo valor inicial de u_DepthZB em escala exp2(-24)
    cmd_image_barrier2(cmd_buf_, fast_depth_img_, VK_IMAGE_ASPECT_DEPTH_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearDepthStencilValue clear_z{static_cast<float>(std::min(clear_depth_u32, 0xFFFFFFu)) * (1.0f / 16777216.0f), 0u};
    VkImageSubresourceRange z_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
    vkCmdClearDepthStencilImage(cmd_buf_, fast_depth_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear_z, 1u, &z_range);
    cmd_image_barrier2(cmd_buf_, fast_depth_img_, VK_IMAGE_ASPECT_DEPTH_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    color_layout_           = VK_IMAGE_LAYOUT_GENERAL;
    fast_depth_layout_      = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    fast_depth_needs_clear_ = false;
    fast_depth_dirty_       = false;
    rov_depth_dirty_        = false;
    rov_dirty_rect_.reset();
    fast_dirty_rect_.reset();

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }

    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    return vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS;
}

bool VkGsRenderer::upload_vram_raw(const void* vram_bytes, std::size_t byte_len) {
    if (device_ == VK_NULL_HANDLE || vram_bytes == nullptr || byte_len == 0u) return false;
    const std::size_t copy_len = std::min<std::size_t>(byte_len, static_cast<std::size_t>(vram_ssbo_.size));
    if (frames_[cur_frame_].recording) {
        flush_and_submit_open_slot(true);
    } else {
        wait_idle();
    }
    std::memcpy(upload_staging_.mapped, vram_bytes, copy_len);
    if (!vram_cpu_mirror_.empty()) {
        std::memcpy(vram_cpu_mirror_.data(), vram_bytes, std::min(copy_len, vram_cpu_mirror_.size()));
    }

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);
    VkBufferCopy reg{0u, 0u, static_cast<VkDeviceSize>(copy_len)};
    vkCmdCopyBuffer(cmd_buf_, upload_staging_.buffer, vram_ssbo_.buffer, 1u, &reg);
    VkMemoryBarrier2 mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep{};
    dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers    = &mb;
    vkCmdPipelineBarrier2(cmd_buf_, &dep);
    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) != VK_SUCCESS) return false;
    col_min_alpha_.fill(0u);
    col_max_alpha_.fill(255u);
    const auto* raw_u8 = static_cast<const uint8_t*>(vram_bytes);
    const std::size_t n_cols = std::min<std::size_t>(copy_len / 64u, col_min_alpha_.size());
    for (std::size_t c = 0; c < n_cols; ++c) {
        const uint8_t* p = raw_u8 + c * 64u;
        uint8_t lo = 255u, hi = 0u;
        for (std::size_t i = 0; i < 16u; ++i) {
            const uint8_t a = p[i * 4u + 3u];
            if (a < lo) lo = a;
            if (a > hi) hi = a;
        }
        col_min_alpha_[c] = lo;
        col_max_alpha_[c] = hi;
    }
    ++vram_generation_;
    page_gen_.fill(vram_generation_);
    return true;
}

bool VkGsRenderer::upload_vram_pages(const void* vram_bytes, std::size_t byte_len, const PageMask& pages) {
    if (device_ == VK_NULL_HANDLE || vram_bytes == nullptr || byte_len == 0u) return false;
    if (!pages.any()) return true;
    const std::size_t max_len = std::min<std::size_t>(
        byte_len, std::min<std::size_t>(static_cast<std::size_t>(vram_ssbo_.size), static_cast<std::size_t>(upload_staging_.size)));
    if (frames_[cur_frame_].recording) {
        flush_and_submit_open_slot(true);
    } else {
        wait_idle();
    }

    const auto* src = static_cast<const uint8_t*>(vram_bytes);
    auto* dst = static_cast<uint8_t*>(upload_staging_.mapped);
    std::vector<VkBufferCopy> copies;
    copies.reserve(16u);
    uint32_t p = 0u;
    auto has_page = [&](uint32_t idx) noexcept { return ((pages.w[idx >> 6u] >> (idx & 63u)) & 1ull) != 0ull; };
    while (p < 512u) {
        if (!has_page(p)) { ++p; continue; }
        const uint32_t start = p;
        while (p < 512u && has_page(p)) ++p;
        const std::size_t ofs = static_cast<std::size_t>(start) * 8192u;
        if (ofs >= max_len) break;
        const std::size_t len = std::min<std::size_t>(static_cast<std::size_t>(p - start) * 8192u, max_len - ofs);
        std::memcpy(dst + ofs, src + ofs, len);
        if (!vram_cpu_mirror_.empty() && ofs + len <= vram_cpu_mirror_.size()) {
            std::memcpy(vram_cpu_mirror_.data() + ofs, src + ofs, len);
        }
        copies.push_back(VkBufferCopy{ofs, ofs, len});
        const std::size_t c0 = ofs / 64u;
        const std::size_t cn = len / 64u;
        const std::size_t c_end = std::min<std::size_t>(c0 + cn, col_min_alpha_.size());
        for (std::size_t c = c0; c < c_end; ++c) {
            const uint8_t* col = src + c * 64u;
            uint8_t lo = 255u, hi = 0u;
            for (std::size_t i = 0u; i < 16u; ++i) {
                const uint8_t a = col[i * 4u + 3u];
                if (a < lo) lo = a;
                if (a > hi) hi = a;
            }
            col_min_alpha_[c] = lo;
            col_max_alpha_[c] = hi;
        }
    }
    if (copies.empty()) return true;

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);
    vkCmdCopyBuffer(cmd_buf_, upload_staging_.buffer, vram_ssbo_.buffer, static_cast<uint32_t>(copies.size()), copies.data());
    VkMemoryBarrier2 mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1u, &mb, 0u, nullptr, 0u, nullptr};
    vkCmdPipelineBarrier2(cmd_buf_, &dep);
    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) != VK_SUCCESS) return false;
    mark_pages_written(pages);
    return true;
}

bool VkGsRenderer::download_vram_raw(void* dst_bytes, std::size_t byte_len) {
    if (device_ == VK_NULL_HANDLE || dst_bytes == nullptr || byte_len == 0u) return false;
    const std::size_t max_len = std::min<std::size_t>(
        static_cast<std::size_t>(vram_ssbo_.size), static_cast<std::size_t>(upload_staging_.size));
    const std::size_t copy_len = std::min<std::size_t>(byte_len, max_len);
    if (copy_len == 0u) return false;
    if (frames_[cur_frame_].recording) {
        flush_and_submit_open_slot(true);
    } else {
        wait_idle();
    }

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    VkMemoryBarrier2 pre_mb{};
    pre_mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    pre_mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    pre_mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    pre_mb.dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
    pre_mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1u, &pre_mb, 0u, nullptr, 0u, nullptr};
    vkCmdPipelineBarrier2(cmd_buf_, &pre_dep);

    VkBufferCopy reg{0u, 0u, static_cast<VkDeviceSize>(copy_len)};
    vkCmdCopyBuffer(cmd_buf_, vram_ssbo_.buffer, upload_staging_.buffer, 1u, &reg);

    VkMemoryBarrier2 post_mb{};
    post_mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    post_mb.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
    post_mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    post_mb.dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT;
    post_mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1u, &post_mb, 0u, nullptr, 0u, nullptr};
    vkCmdPipelineBarrier2(cmd_buf_, &post_dep);
    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) != VK_SUCCESS) return false;
    std::memcpy(dst_bytes, upload_staging_.mapped, copy_len);
    return true;
}

bool VkGsRenderer::queue_vram_linear_page_copy(uint32_t sbp, uint32_t dbp, uint32_t num_pages) noexcept {
    if (num_pages == 0u || num_pages > 256u) return false;
    uint32_t sp = (sbp >> 5u) & 511u;
    uint32_t dp = (dbp >> 5u) & 511u;
    if (((dp - sp) & 511u) < num_pages || ((sp - dp) & 511u) < num_pages) return false;
    if (!ensure_frame_recording()) return false;

    uint32_t rem = num_pages;
    while (rem > 0u) {
        const uint32_t chunk = std::min({rem, 512u - sp, 512u - dp});
        PreambleOp op{};
        op.kind         = PreambleOp::Kind::VramCopyLinear;
        op.src_byte_ofs = static_cast<VkDeviceSize>(sp) * 8192u;
        op.dst_byte_ofs = static_cast<VkDeviceSize>(dp) * 8192u;
        op.copy_bytes   = static_cast<VkDeviceSize>(chunk) * 8192u;
        for (uint32_t i = 0u; i < chunk; ++i) {
            op.read_pages.set(sp + i);
            op.write_pages.set(dp + i);
        }
        preamble_ops_.push_back(op);
        sp = (sp + chunk) & 511u;
        dp = (dp + chunk) & 511u;
        rem -= chunk;
    }

    const uint32_t sp0 = (sbp >> 5u) & 511u;
    const uint32_t dp0 = (dbp >> 5u) & 511u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        const uint32_t sp_i = (sp0 + i) & 511u;
        const uint32_t dp_i = (dp0 + i) & 511u;
        if (vram_cpu_mirror_.size() >= kPs2VramBytes) {
            std::memcpy(vram_cpu_mirror_.data() + static_cast<std::size_t>(dp_i) * 8192u,
                        vram_cpu_mirror_.data() + static_cast<std::size_t>(sp_i) * 8192u, 8192u);
        }
        const std::size_t sc = static_cast<std::size_t>(sp_i) * 128u;
        const std::size_t dc = static_cast<std::size_t>(dp_i) * 128u;
        for (std::size_t c = 0u; c < 128u; ++c) {
            col_min_alpha_[dc + c] = col_min_alpha_[sc + c];
            col_max_alpha_[dc + c] = col_max_alpha_[sc + c];
        }
    }
    return true;
}

bool VkGsRenderer::upload_vram_swizzled(
    uint32_t dbp, uint32_t dbw, uint32_t dpsm,
    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
    const void* src_bytes, std::size_t byte_len)
{
    if (device_ == VK_NULL_HANDLE || swizzle_upload_pipe_ == VK_NULL_HANDLE) return false;
    if (byte_len == 0u || rrw == 0u || rrh == 0u) return true;

    const auto dma_range = compute_rect_range(dbp, dbw, dpsm, dsax, dsay, rrw, rrh);
    PageMask dma_pages{};
    add_range_to_pages(dma_range, dma_pages);

    // No frame continuo: enfileira no Compute Preamble do Command Tape (sem quebrar RenderPass!).
    // So fecha o segmento se o upload sobrepuser paginas do FBP/ZBP ativo ou o ring de 8 MiB encher.
    FrameSlot& slot = frames_[cur_frame_];
    const VkDeviceSize half_up = upload_staging_.size / kFramesInFlight;
    const VkDeviceSize aligned_len = (static_cast<VkDeviceSize>(byte_len) + 15u) & ~VkDeviceSize(15u);
    if (aligned_len <= half_up && ensure_frame_recording()) {
        if ((!body_ops_.empty() || !pending_twopass_.empty()) && dma_pages.overlaps(active_rt_page_mask())) {
            (void)flush_segment();
        }
        if (slot.up_cursor + aligned_len > half_up) {
            flush_and_submit_open_slot(false);
            if (!ensure_frame_recording()) return false;
        }
        const VkDeviceSize base_ofs = static_cast<VkDeviceSize>(cur_frame_) * half_up + slot.up_cursor;
        std::memcpy(static_cast<uint8_t*>(upload_staging_.mapped) + base_ofs, src_bytes, byte_len);
        slot.up_cursor += aligned_len;

        PreambleOp op{};
        op.kind         = PreambleOp::Kind::SwizzleUpload;
        op.write_pages  = dma_pages;
        op.dbp          = dbp;
        op.dbw          = dbw;
        op.dpsm         = dpsm;
        op.dsax         = dsax;
        op.dsay         = dsay;
        op.rrw          = rrw;
        op.rrh          = rrh;
        op.src_word_ofs = static_cast<uint32_t>(base_ofs / 4u);
        preamble_ops_.push_back(op);

        vram_tracker_.mark_dma_upload(dma_range);
        if (!vram_cpu_mirror_.empty()) {
            swizzle_write_vram_rect(vram_cpu_mirror_.data(), vram_cpu_mirror_.size(),
                                    dbp, dbw, dpsm, dsax, dsay, rrw, rrh, src_bytes, byte_len);
        }
        update_alpha_range_on_upload(dbp, dbw, dpsm, dsax, dsay, rrw, rrh, src_bytes, byte_len);
        mark_pages_written(dma_pages);
        return true;
    }

    if (byte_len > upload_staging_.size) return false;
    if (slot.recording) {
        flush_and_submit_open_slot(false);
    }
    wait_idle();
    std::memcpy(upload_staging_.mapped, src_bytes, byte_len);

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_upload_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_pipe_layout_, 0u, 1u, &upload_set_, 0u, nullptr);

    SwizzleUploadPC pc{dbp, dbw, dpsm, dsax, dsay, rrw, rrh, 0u};
    vkCmdPushConstants(cmd_buf_, swizzle_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd_buf_, (rrw + 7u) / 8u, (rrh + 7u) / 8u, 1u);

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }

    vram_tracker_.mark_dma_upload(dma_range);
    if (!vram_cpu_mirror_.empty()) {
        swizzle_write_vram_rect(vram_cpu_mirror_.data(), vram_cpu_mirror_.size(),
                                dbp, dbw, dpsm, dsax, dsay, rrw, rrh, src_bytes, byte_len);
    }
    update_alpha_range_on_upload(dbp, dbw, dpsm, dsax, dsay, rrw, rrh, src_bytes, byte_len);
    mark_pages_written(dma_pages);

    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    return vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS;
}

bool VkGsRenderer::copy_vram_local_to_local(
    uint32_t sbp, uint32_t sbw, uint32_t spsm, uint32_t ssax, uint32_t ssay,
    uint32_t dbp, uint32_t dbw, uint32_t dpsm, uint32_t dsax, uint32_t dsay,
    uint32_t rrw, uint32_t rrh, bool* out_handled_hd)
{
    if (out_handled_hd != nullptr) *out_handled_hd = false;
    if (device_ == VK_NULL_HANDLE || rrw == 0u || rrh == 0u) return true;
    if (sbp >= kGuestVramBlocks || dbp >= kGuestVramBlocks) return true;

    const bool is_linear_page_stream_ct32 = [&]() noexcept -> bool {
        if (sbw != 1u || dbw != 1u || ssax != 0u || ssay != 0u || dsax != 0u || dsay != 0u) return false;
        if (rrw != 64u || rrh < 32u || (rrh % 32u) != 0u) return false;
        if ((spsm & 0x3Fu) != 0u || (dpsm & 0x3Fu) != 0u || (sbp & 31u) != 0u || (dbp & 31u) != 0u) return false;
        const uint32_t np = rrh / 32u;
        if (np == 0u || np > 256u) return false;
        const uint32_t sp = (sbp >> 5u) & 511u;
        const uint32_t dp = (dbp >> 5u) & 511u;
        return ((dp - sp) & 511u) >= np && ((sp - dp) & 511u) >= np;
    }();

    // Procura FB HD de origem (sbp): exato OU página dentro de [fbp, fbp + fb_blocks) para cópias lineares em stream (sbw=1, dbw=1)
    HdFramebuffer* src_fb = nullptr;
    uint32_t src_start_page = 0u;
    for (auto& [k, fb] : fb_cache_) {
        if (k.fbp >= kGuestVramBlocks) continue;
        if (!fb.initialized || !fb.rtt_valid) continue;
        const uint32_t pages_x   = std::max<uint32_t>(fb.width_1x / 64u, 1u);
        const uint32_t pages_y   = std::max<uint32_t>((fb.height_1x + 31u) / 32u, 1u);
        const uint32_t fb_blocks = pages_x * pages_y * 32u;
        if (sbp >= k.fbp && sbp < k.fbp + fb_blocks && ((sbp - k.fbp) & 31u) == 0u) {
            src_fb = &fb;
            src_start_page = (sbp - k.fbp) >> 5;
            break;
        }
    }
    if (!src_fb) {
        // Invalida rtt_valid de eventual FB destino em cache sobreposto por cópia VRAM->VRAM 1x
        const auto dst_range = compute_rect_range(dbp, dbw, dpsm, dsax, dsay, rrw, rrh);
        PageMask dst_pages{};
        add_range_to_pages(dst_range, dst_pages);
        if (frames_[cur_frame_].recording && (!body_ops_.empty() || !pending_twopass_.empty()) &&
            dst_pages.overlaps(active_rt_page_mask())) {
            (void)flush_segment();
        }
        if (is_linear_page_stream_ct32) {
            if (!queue_vram_linear_page_copy(sbp, dbp, rrh / 32u)) return false;
        }
        mark_pages_written(dst_pages);
        return true;
    }

    const FbKey src_key = src_fb->key;
    const bool is_linear_page_stream =
        (sbw == 1u && dbw == 1u && ssax == 0u && ssay == 0u && dsax == 0u && dsay == 0u &&
         rrw == 64u && rrh >= 32u && (rrh % 32u) == 0u);
    if (!is_linear_page_stream && src_start_page != 0u) return true;

    if (!ensure_frame_recording()) return false;

    const uint32_t dst_base_fbp = (is_linear_page_stream && dbp >= src_start_page * 32u)
                                      ? (dbp - src_start_page * 32u)
                                      : dbp;
    const uint32_t dst_w_1x = is_linear_page_stream ? src_fb->width_1x : std::max(src_fb->width_1x, dsax + rrw);
    const uint32_t dst_h_1x = is_linear_page_stream ? src_fb->height_1x : std::max(src_fb->height_1x, dsay + rrh);
    const uint32_t use_dbw  = is_linear_page_stream ? std::max<uint32_t>(src_fb->width_1x / 64u, 1u)
                                                    : ((dbw > 0u) ? dbw : src_fb->key.fbw);

    const FbKey dst_key{dst_base_fbp, 0u, 0u};
    HdFramebuffer* dst_fb = nullptr;
    if (auto it = fb_cache_.find(dst_key); it != fb_cache_.end() && it->second.initialized) {
        dst_fb = &it->second;
    }
    if (!dst_fb || dst_fb->width_1x < dst_w_1x || dst_fb->height_1x < dst_h_1x) {
        const bool had_prev = (active_fb_ != nullptr);
        const FbKey prev_fb_key = active_fb_key_;
        const uint64_t prev_zb_key = active_zb_key_;
        ZbufTarget* prev_zb = active_zb_;
        if (select_framebuffer(dst_base_fbp, use_dbw, dpsm, prev_zb ? prev_zb->zbp : 0u, dst_w_1x, dst_h_1x, active_zpsm_)) {
            dst_fb = active_fb_;
        }
        src_fb = nullptr;
        if (auto sit = fb_cache_.find(src_key); sit != fb_cache_.end() && sit->second.initialized) src_fb = &sit->second;
        dst_fb = nullptr;
        if (auto dit = fb_cache_.find(dst_key); dit != fb_cache_.end() && dit->second.initialized) dst_fb = &dit->second;
        if (had_prev) {
            if (auto pit = fb_cache_.find(prev_fb_key); pit != fb_cache_.end() && pit->second.initialized) {
                active_fb_      = &pit->second;
                active_fb_key_  = prev_fb_key;
                active_zb_key_  = prev_zb_key;
                auto zit = zb_cache_.find(prev_zb_key);
                active_zb_      = (zit != zb_cache_.end()) ? &zit->second : prev_zb;
                active_rov_set_ = (active_zb_ != nullptr)
                                      ? get_or_create_rov_set(active_fb_->color_view_r32ui, active_zb_->depth_view_r32ui)
                                      : rov_set_;
                active_fb_w_1x_ = active_fb_->width_1x;
                active_fb_h_1x_ = active_fb_->height_1x;
                active_fb_hd_w_ = active_fb_->hd_width;
                active_fb_hd_h_ = active_fb_->hd_height;
            }
        }
    }
    if (!src_fb || !dst_fb || src_fb->color_img == VK_NULL_HANDLE || dst_fb->color_img == VK_NULL_HANDLE) return true;

    const float sc = std::max(cfg_.upscale_factor, 1.0f);
    if (is_linear_page_stream) {
        const uint32_t pages_x   = std::max<uint32_t>(src_fb->width_1x / 64u, 1u);
        const uint32_t pages_y   = std::max<uint32_t>((src_fb->height_1x + 31u) / 32u, 1u);
        const uint32_t max_pages = pages_x * pages_y;
        const uint32_t num_pages = rrh / 32u;
        const uint32_t p_end     = std::min(src_start_page + num_pages, max_pages);

        const uint32_t first_copy = static_cast<uint32_t>(body_copies_.size());
        TileMask copy_kill{};
        uint32_t p = src_start_page;
        while (p < p_end) {
            const uint32_t row  = p / pages_x;
            const uint32_t col0 = p % pages_x;
            const uint32_t row_end_p = std::min(p_end, (row + 1u) * pages_x);
            const uint32_t col1 = col0 + (row_end_p - p);

            const uint32_t x0 = std::min(static_cast<uint32_t>(static_cast<float>(col0 * 64u) * sc + 0.5f), src_fb->hd_width);
            const uint32_t x1 = std::min(static_cast<uint32_t>(static_cast<float>(col1 * 64u) * sc + 0.5f), std::min(src_fb->hd_width, dst_fb->hd_width));
            const uint32_t y0 = std::min(static_cast<uint32_t>(static_cast<float>(row * 32u) * sc + 0.5f), src_fb->hd_height);
            const uint32_t y1 = std::min(static_cast<uint32_t>(static_cast<float>((row + 1u) * 32u) * sc + 0.5f), std::min(src_fb->hd_height, dst_fb->hd_height));
            if (x1 > x0 && y1 > y0) {
                VkImageCopy cp{};
                cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                cp.srcOffset      = {static_cast<int32_t>(x0), static_cast<int32_t>(y0), 0};
                cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                cp.dstOffset      = {static_cast<int32_t>(x0), static_cast<int32_t>(y0), 0};
                cp.extent         = {x1 - x0, y1 - y0, 1u};
                body_copies_.push_back(cp);
                copy_kill.mark_rect(col0 * 64u, row * 32u,
                                    std::min(col1 * 64u, dst_fb->width_1x),
                                    std::min((row + 1u) * 32u, dst_fb->height_1x),
                                    dst_fb->width_1x, dst_fb->height_1x);
            }
            p = row_end_p;
        }
        const uint32_t added = static_cast<uint32_t>(body_copies_.size()) - first_copy;
        if (added > 0u) {
            flush_pending_twopass();
            // Funde copias consecutivas no mesmo par (src, dst) (ex.: 4x 64x896 do Busin 0 -> 1 vkCmdCopyImage)
            if (!body_ops_.empty() && body_ops_.back().kind == BodyOp::Kind::HdCopy &&
                !body_ops_.back().is_blit && body_ops_.back().fb_key == src_key &&
                body_ops_.back().dst_fb_key == dst_key &&
                body_ops_.back().copy_first + body_ops_.back().copy_count == first_copy) {
                body_ops_.back().copy_count += added;
                if (copy_kill.any()) {
                    if (body_ops_.back().color_kill_idx == UINT32_MAX) {
                        body_ops_.back().color_kill_idx = static_cast<uint32_t>(body_kill_masks_.size());
                        body_kill_masks_.push_back(copy_kill);
                    } else {
                        auto& dst_m = body_kill_masks_[body_ops_.back().color_kill_idx];
                        for (int mi = 0; mi < 64; ++mi) dst_m.rows[mi] |= copy_kill.rows[mi];
                    }
                }
            } else {
                BodyOp op{};
                op.kind       = BodyOp::Kind::HdCopy;
                op.fb_key     = src_key;
                op.dst_fb_key = dst_key;
                op.copy_first = first_copy;
                op.copy_count = added;
                if (copy_kill.any()) {
                    op.color_kill_idx = static_cast<uint32_t>(body_kill_masks_.size());
                    body_kill_masks_.push_back(copy_kill);
                }
                body_ops_.push_back(op);
            }
            if (src_fb != dst_fb) src_fb->cpu_needs_rtt_prep = true;
            ++dst_fb->write_gen;
            dst_fb->sampled_gen        = dst_fb->write_gen;
            dst_fb->cpu_needs_rtt_prep = false;
            invalidate_self_rtt_for(dst_key);
        }
        if (is_linear_page_stream_ct32) {
            if (!queue_vram_linear_page_copy(sbp, dbp, num_pages)) return false;
            PageMask dst_pages{};
            for (uint32_t i = 0u; i < num_pages; ++i) dst_pages.set(((dbp >> 5u) + i) & 511u);
            mark_pages_written(dst_pages);
        }
        dst_fb->rtt_valid        = true;
        dst_fb->last_drawn_frame = frame_counter_;
        if (out_handled_hd != nullptr) *out_handled_hd = true;
        return true;
    }

    auto clamp_i32 = [](int32_t v, int32_t hi) noexcept -> int32_t {
        return std::clamp(v, 0, hi);
    };
    const int32_t sx0 = clamp_i32(static_cast<int32_t>(static_cast<float>(ssax) * sc), static_cast<int32_t>(src_fb->hd_width));
    const int32_t sy0 = clamp_i32(static_cast<int32_t>(static_cast<float>(ssay) * sc), static_cast<int32_t>(src_fb->hd_height));
    const int32_t sx1 = clamp_i32(static_cast<int32_t>(static_cast<float>(ssax + rrw) * sc), static_cast<int32_t>(src_fb->hd_width));
    const int32_t sy1 = clamp_i32(static_cast<int32_t>(static_cast<float>(ssay + rrh) * sc), static_cast<int32_t>(src_fb->hd_height));
    const int32_t dx0 = clamp_i32(static_cast<int32_t>(static_cast<float>(dsax) * sc), static_cast<int32_t>(dst_fb->hd_width));
    const int32_t dy0 = clamp_i32(static_cast<int32_t>(static_cast<float>(dsay) * sc), static_cast<int32_t>(dst_fb->hd_height));
    const int32_t dx1 = clamp_i32(static_cast<int32_t>(static_cast<float>(dsax + rrw) * sc), static_cast<int32_t>(dst_fb->hd_width));
    const int32_t dy1 = clamp_i32(static_cast<int32_t>(static_cast<float>(dsay + rrh) * sc), static_cast<int32_t>(dst_fb->hd_height));
    if (sx1 <= sx0 || sy1 <= sy0 || dx1 <= dx0 || dy1 <= dy0) return true;

    flush_pending_twopass();
    BodyOp op{};
    op.kind                = BodyOp::Kind::HdCopy;
    op.is_blit             = true;
    op.fb_key              = src_key;
    op.dst_fb_key          = dst_key;
    op.blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    op.blit.srcOffsets[0]  = {sx0, sy0, 0};
    op.blit.srcOffsets[1]  = {sx1, sy1, 1};
    op.blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    op.blit.dstOffsets[0]  = {dx0, dy0, 0};
    op.blit.dstOffsets[1]  = {dx1, dy1, 1};
    {
        TileMask blit_kill{};
        blit_kill.mark_rect(dsax, dsay,
                            std::min(dsax + rrw, dst_fb->width_1x),
                            std::min(dsay + rrh, dst_fb->height_1x),
                            dst_fb->width_1x, dst_fb->height_1x);
        if (blit_kill.any()) {
            op.color_kill_idx = static_cast<uint32_t>(body_kill_masks_.size());
            body_kill_masks_.push_back(blit_kill);
        }
    }
    body_ops_.push_back(op);
    if (src_fb != dst_fb) src_fb->cpu_needs_rtt_prep = true;
    ++dst_fb->write_gen;
    dst_fb->sampled_gen        = dst_fb->write_gen;
    dst_fb->cpu_needs_rtt_prep = false;
    invalidate_self_rtt_for(dst_key);
    dst_fb->rtt_valid          = true;
    dst_fb->last_drawn_frame   = frame_counter_;
    if (out_handled_hd != nullptr) *out_handled_hd = true;
    return true;
}

bool VkGsRenderer::unswizzle_vram_to_rgba8(
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t tex_aem_ta, uint32_t width, uint32_t height,
    std::vector<uint32_t>& out_rgba_u32)
{
    if (device_ == VK_NULL_HANDLE || unswizzle_clut_pipe_ == VK_NULL_HANDLE || width == 0u || height == 0u) return false;
    if (frames_[cur_frame_].recording) {
        flush_and_submit_open_slot(true);
    }

    // Usa o pipeline/layout/descriptor set em cache (sem recarregar SPIR-V nem recriar VkPipeline por chamada)
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent        = {width, height, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage tmp_img = VK_NULL_HANDLE;
    VkDeviceMemory tmp_mem = VK_NULL_HANDLE;
    VkImageView tmp_view = VK_NULL_HANDLE;
    if (vkCreateImage(device_, &ici, nullptr, &tmp_img) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, tmp_img, &req);
    uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &tmp_mem) != VK_SUCCESS) {
        vkDestroyImage(device_, tmp_img, nullptr);
        return false;
    }
    vkBindImageMemory(device_, tmp_img, tmp_mem, 0);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, tmp_img,
                               VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    vkCreateImageView(device_, &ivci, nullptr, &tmp_view);

    VkDescriptorImageInfo ii{VK_NULL_HANDLE, tmp_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, unswizzle_set_, 1u, 0u, 1u,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii, nullptr, nullptr};
    vkUpdateDescriptorSets(device_, 1u, &ws, 0u, nullptr);

    bool ok = false;
    // Wait for any in-flight async FrameSlot before writing to offset 0 of shared ring buffers via cmd_buf_.
    wait_idle();
    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    cmd_image_barrier2(cmd_buf_, tmp_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, unswizzle_clut_pipe_);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, unswizzle_pipe_layout_, 0u, 1u, &unswizzle_set_, 0u, nullptr);
    UnswizzlePC pc{tbp0, tbw, psm, cbp, cpsm, csm, csa, tex_aem_ta, width, height};
    vkCmdPushConstants(cmd_buf_, unswizzle_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd_buf_, (width + 7u) / 8u, (height + 7u) / 8u, 1u);

    cmd_image_barrier2(cmd_buf_, tmp_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    reg.imageExtent      = {width, height, 1u};
    vkCmdCopyImageToBuffer(cmd_buf_, tmp_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload_staging_.buffer, 1u, &reg);
    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    bool submit_ok = false;
    {
        std::scoped_lock lk(queue_mutex_);
        submit_ok = (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    }
    if (submit_ok) {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
        if (vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS) {
            out_rgba_u32.resize(static_cast<std::size_t>(width) * height);
            std::memcpy(out_rgba_u32.data(), upload_staging_.mapped, out_rgba_u32.size() * sizeof(uint32_t));
            ok = true;
        }
    }

    vkDestroyImageView(device_, tmp_view, nullptr);
    vkDestroyImage(device_, tmp_img, nullptr);
    vkFreeMemory(device_, tmp_mem, nullptr);
    return ok;
}

void VkGsRenderer::clear_tape() noexcept {
    assembler_.clear();
    states_.clear();
    preamble_ops_.clear();
    body_ops_.clear();
    body_copies_.clear();
    body_kill_masks_.clear();
    body_rtt_reads_.clear();
    tape_cmds_.clear();
    pending_twopass_.clear();
    clear_dirty_bits_rect(twopass_dirty_bits_, twopass_bits_w_, twopass_bits_h_, twopass_dirty_1x_);
    twopass_dirty_1x_.reset();
    last_state_idx_[0] = UINT32_MAX;
    last_state_idx_[1] = UINT32_MAX;
    ++current_segment_id_;
}

uint32_t VkGsRenderer::intern_state(const GsPrimitiveState& pst) noexcept {
    uint32_t state_idx = UINT32_MAX;
    if (!states_.empty() && states_.back() == pst) {
        state_idx = static_cast<uint32_t>(states_.size() - 1u);
    } else if (last_state_idx_[0] < states_.size() && states_[last_state_idx_[0]] == pst) {
        state_idx = last_state_idx_[0];
    } else if (last_state_idx_[1] < states_.size() && states_[last_state_idx_[1]] == pst) {
        state_idx = last_state_idx_[1];
    } else {
        state_idx = static_cast<uint32_t>(states_.size());
        states_.push_back(pst);
    }
    if (last_state_idx_[0] != state_idx) {
        last_state_idx_[1] = last_state_idx_[0];
        last_state_idx_[0] = state_idx;
    }
    return state_idx;
}

void VkGsRenderer::emit_body_draw(
    const FbKey& fb_key, uint64_t zb_key, bool is_rov, const FastDrawState& fds, bool wz,
    uint32_t first_idx, uint32_t idx_count, uint32_t state_idx, const uint32_t* rov_scissor,
    const DrawAccessInfo& access) noexcept
{
    const bool same_bucket = !body_ops_.empty() &&
                             body_ops_.back().kind == BodyOp::Kind::Draw &&
                             body_ops_.back().fb_key == fb_key &&
                             body_ops_.back().zb_key == zb_key &&
                             body_ops_.back().interlock == is_rov &&
                             body_ops_.back().is_pure_kill == access.is_pure_kill &&
                             (is_rov || body_ops_.back().fast == fds);
    if (!same_bucket) {
        BodyOp op{};
        op.kind            = BodyOp::Kind::Draw;
        op.fb_key          = fb_key;
        op.zb_key          = zb_key;
        op.interlock       = is_rov;
        op.writes_color    = access.writes_color;
        op.writes_z        = wz;
        op.has_reversed_z_write = wz && (fds.depth_op == 2u || fds.depth_op == 3u);
        op.reads_dst_color = access.reads_dst_color;
        op.reads_dst_z     = access.reads_dst_z;
        op.reads_self_rtt  = access.reads_self_rtt;
        op.is_pure_kill    = access.is_pure_kill;
        op.fast            = fds;
        op.first_cmd       = static_cast<uint32_t>(tape_cmds_.size());
        op.cmd_count       = 0u;
        op.rtt_read_first  = static_cast<uint32_t>(body_rtt_reads_.size());
        op.rtt_read_count  = 0u;
        body_ops_.push_back(op);
    } else {
        auto& prev = body_ops_.back();
        if (access.writes_color)    prev.writes_color    = true;
        if (wz) {
            prev.writes_z      = true;
            prev.fast.depth_op = fds.depth_op;
            if (fds.depth_op == 2u || fds.depth_op == 3u) {
                prev.has_reversed_z_write = true;
            }
        }
        if (access.reads_dst_color) prev.reads_dst_color = true;
        if (access.reads_dst_z)     prev.reads_dst_z     = true;
        if (access.reads_self_rtt)  prev.reads_self_rtt  = true;
    }

    auto& cur_op = body_ops_.back();
    if (access.rtt_src_fbp != UINT32_MAX) {
        bool found = false;
        for (uint32_t r = 0u; r < cur_op.rtt_read_count; ++r) {
            if (body_rtt_reads_[cur_op.rtt_read_first + r] == access.rtt_src_fbp) {
                found = true;
                break;
            }
        }
        if (!found) {
            body_rtt_reads_.push_back(access.rtt_src_fbp);
            ++cur_op.rtt_read_count;
        }
    }
    if (access.color_kill_1x != nullptr && !access.color_kill_1x->empty()) {
        if (cur_op.color_kill_idx == UINT32_MAX) {
            cur_op.color_kill_idx = static_cast<uint32_t>(body_kill_masks_.size());
            body_kill_masks_.push_back(TileMask{});
        }
        body_kill_masks_[cur_op.color_kill_idx].mark_rect(
            access.color_kill_1x->x0, access.color_kill_1x->y0,
            access.color_kill_1x->x1, access.color_kill_1x->y1,
            access.fb_w_1x, access.fb_h_1x);
    }
    if (access.z_kill_1x != nullptr && !access.z_kill_1x->empty()) {
        if (cur_op.z_kill_idx == UINT32_MAX) {
            cur_op.z_kill_idx = static_cast<uint32_t>(body_kill_masks_.size());
            body_kill_masks_.push_back(TileMask{});
        }
        body_kill_masks_[cur_op.z_kill_idx].mark_rect(
            access.z_kill_1x->x0, access.z_kill_1x->y0,
            access.z_kill_1x->x1, access.z_kill_1x->y1,
            access.fb_w_1x, access.fb_h_1x);
    }
    if (is_rov && wz && rov_scissor != nullptr) {
        if (rov_scissor[0] == 0u && rov_scissor[1] == 0u) {
            cur_op.rov_sc_full = true;
        } else if (!cur_op.rov_sc_full) {
            const uint32_t x0 = rov_scissor[0] & 0x7FFu;
            const uint32_t x1 = (rov_scissor[0] >> 16) & 0x7FFu;
            const uint32_t y0 = rov_scissor[1] & 0x7FFu;
            const uint32_t y1 = (rov_scissor[1] >> 16) & 0x7FFu;
            if (x0 <= x1 && y0 <= y1) {
                cur_op.rov_sc_1x.unite(x0, y0, x1 + 1u, y1 + 1u);
            }
        }
    }

    if (cur_op.cmd_count > 0u && !tape_cmds_.empty() &&
        tape_cmds_.back().firstIndex + tape_cmds_.back().indexCount == first_idx &&
        tape_cmds_.back().firstInstance == state_idx) {
        tape_cmds_.back().indexCount += idx_count;
        return;
    }
    tape_cmds_.push_back(VkDrawIndexedIndirectCommand{idx_count, 1u, first_idx, 0, state_idx});
    ++cur_op.cmd_count;
}

void VkGsRenderer::flush_pending_twopass() noexcept {
    if (pending_twopass_.empty()) return;
    for (uint8_t pi = 0u; pi < 2u; ++pi) {
        const FastDrawState& fds = (pi == 0u) ? twopass_fds0_ : twopass_fds1_;
        const bool           wz  = (pi == 0u) ? twopass_wz0_  : twopass_wz1_;
        const bool           wc  = (fds.pipe_key.write_mask != 3u);
        for (const auto& e : pending_twopass_) {
            const uint32_t sidx = (pi == 0u) ? e.state_idx0 : e.state_idx1;
            DrawAccessInfo acc{};
            acc.writes_color    = wc;
            acc.reads_dst_color = twopass_reads_dst_color_;
            acc.reads_dst_z     = twopass_reads_dst_z_;
            acc.reads_self_rtt  = e.reads_self_rtt;
            acc.rtt_src_fbp     = e.rtt_src_fbp;
            acc.is_pure_kill    = false;
            emit_body_draw(twopass_fb_key_, twopass_zb_key_, false, fds, wz, e.first_idx, e.idx_count, sidx, nullptr, acc);
        }
    }
    clear_dirty_bits_rect(twopass_dirty_bits_, twopass_bits_w_, twopass_bits_h_, twopass_dirty_1x_);
    twopass_dirty_1x_.reset();
    pending_twopass_.clear();
}

void VkGsRenderer::prune_overwritten_body_ops() noexcept {
    if (body_ops_.size() <= 1u) return;

    std::unordered_map<FbKey, TileMask, FbKeyHash>               color_live;
    std::unordered_map<FbKey, bool, FbKeyHash>                   rtt_prep_live;
    std::unordered_map<uint64_t, TileMask>                       z_live;
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>>  z_dims;

    auto fb_dims = [&](const FbKey& fk) noexcept -> std::pair<uint32_t, uint32_t> {
        if (fk.fbp != UINT32_MAX) {
            if (auto it = fb_cache_.find(fk); it != fb_cache_.end()) {
                return {it->second.width_1x, it->second.height_1x};
            }
        }
        return {cfg_.fb_width, cfg_.fb_height};
    };

    auto ensure_fb_state = [&](const FbKey& fk) -> TileMask& {
        auto it = color_live.find(fk);
        if (it == color_live.end()) {
            const auto [w, h] = fb_dims(fk);
            TileMask m{};
            if (w > 0u && h > 0u && w <= 1024u && h <= 1024u) m.set_full(w, h);
            else m.rows[0] = 1ULL;
            it = color_live.emplace(fk, m).first;
            bool need_prep = false;
            if (fk.fbp != UINT32_MAX) {
                if (auto fit = fb_cache_.find(fk); fit != fb_cache_.end()) {
                    need_prep = !fit->second.cpu_needs_rtt_prep;
                }
            }
            rtt_prep_live.emplace(fk, need_prep);
        }
        return it->second;
    };

    auto ensure_z_state = [&](uint64_t zk, const FbKey& fk) -> TileMask& {
        auto it = z_live.find(zk);
        if (it == z_live.end()) {
            const auto [w, h] = fb_dims(fk);
            TileMask m{};
            if (w > 0u && h > 0u && w <= 1024u && h <= 1024u) m.set_full(w, h);
            else m.rows[0] = 1ULL;
            z_dims.emplace(zk, std::pair<uint32_t, uint32_t>{w, h});
            it = z_live.emplace(zk, m).first;
        }
        return it->second;
    };

    auto revive_fb_full = [&](const FbKey& fk) {
        auto& mask = ensure_fb_state(fk);
        const auto [w, h] = fb_dims(fk);
        if (w > 0u && h > 0u && w <= 1024u && h <= 1024u) mask.set_full(w, h);
        else mask.rows[0] = 1ULL;
    };

    auto revive_z_full = [&](uint64_t zk, const FbKey& fk) {
        auto& mask = ensure_z_state(zk, fk);
        auto dit = z_dims.find(zk);
        const auto [w, h] = (dit != z_dims.end()) ? dit->second : fb_dims(fk);
        if (w > 0u && h > 0u && w <= 1024u && h <= 1024u) mask.set_full(w, h);
        else mask.rows[0] = 1ULL;
    };

    bool  self_rtt_live    = self_rtt_valid_;
    FbKey self_rtt_live_fb = self_rtt_valid_ ? self_rtt_fb_key_ : FbKey{UINT32_MAX, 0u, 0u};

    std::vector<uint8_t> keep(body_ops_.size(), 0u);
    std::size_t live_count = 0u;

    for (std::size_t idx = body_ops_.size(); idx-- > 0u; ) {
        const BodyOp& op = body_ops_[idx];
        if (op.kind == BodyOp::Kind::ClearFb) {
            auto& cl = ensure_fb_state(op.fb_key);
            if (!cl.any()) continue;
            keep[idx] = 1u;
            ++live_count;
            cl.reset();
            rtt_prep_live[op.fb_key] = false;
            continue;
        }
        if (op.kind == BodyOp::Kind::PrepareRtt) {
            (void)ensure_fb_state(op.fb_key);
            if (!rtt_prep_live[op.fb_key]) continue;
            keep[idx] = 1u;
            ++live_count;
            rtt_prep_live[op.fb_key] = false;
            continue;
        }
        if (op.kind == BodyOp::Kind::SelfRttCopy) {
            if (!self_rtt_live || !(self_rtt_live_fb == op.fb_key)) continue;
            keep[idx] = 1u;
            ++live_count;
            revive_fb_full(op.fb_key);
            const auto [fw, fh] = fb_dims(op.fb_key);
            const bool covers_all = op.rov_sc_full ||
                                    (fw > 0u && fh > 0u &&
                                     op.rov_sc_1x.x0 == 0u && op.rov_sc_1x.y0 == 0u &&
                                     op.rov_sc_1x.x1 >= fw && op.rov_sc_1x.y1 >= fh);
            if (covers_all) {
                self_rtt_live = false;
            }
            continue;
        }
        if (op.kind == BodyOp::Kind::HdCopy) {
            auto& dl = ensure_fb_state(op.dst_fb_key);
            if (!dl.any()) continue;
            keep[idx] = 1u;
            ++live_count;
            if (op.color_kill_idx < body_kill_masks_.size()) {
                dl.clear_mask(body_kill_masks_[op.color_kill_idx]);
            }
            if (!dl.any()) {
                rtt_prep_live[op.dst_fb_key] = false;
            }
            revive_fb_full(op.fb_key);
            continue;
        }

        // BodyOp::Kind::Draw
        if (op.cmd_count == 0u) continue;
        auto& cl = ensure_fb_state(op.fb_key);
        auto& zl = ensure_z_state(op.zb_key, op.fb_key);
        const bool color_needed = op.writes_color && cl.any();
        const bool z_needed     = op.writes_z && zl.any();
        if (!color_needed && !z_needed) continue;

        keep[idx] = 1u;
        ++live_count;

        if (op.color_kill_idx < body_kill_masks_.size()) {
            cl.clear_mask(body_kill_masks_[op.color_kill_idx]);
        }
        if (op.z_kill_idx < body_kill_masks_.size()) {
            zl.clear_mask(body_kill_masks_[op.z_kill_idx]);
        }
        if (op.reads_dst_color) {
            revive_fb_full(op.fb_key);
        }
        if (op.reads_dst_z) {
            revive_z_full(op.zb_key, op.fb_key);
        }
        if (op.reads_self_rtt) {
            self_rtt_live    = true;
            self_rtt_live_fb = op.fb_key;
        }
        for (uint32_t r = 0u; r < op.rtt_read_count; ++r) {
            const FbKey src_fk{body_rtt_reads_[op.rtt_read_first + r], 0u, 0u};
            revive_fb_full(src_fk);
            rtt_prep_live[src_fk] = true;
        }
    }

    if (live_count == body_ops_.size()) return;

    std::size_t write_op  = 0u;
    std::size_t write_cmd = 0u;
    for (std::size_t i = 0u; i < body_ops_.size(); ++i) {
        if (!keep[i]) continue;
        BodyOp op = body_ops_[i];
        if (op.kind == BodyOp::Kind::Draw && op.cmd_count > 0u) {
            const uint32_t new_first = static_cast<uint32_t>(write_cmd);
            if (write_cmd != op.first_cmd) {
                std::memmove(tape_cmds_.data() + write_cmd,
                             tape_cmds_.data() + op.first_cmd,
                             static_cast<std::size_t>(op.cmd_count) * sizeof(VkDrawIndexedIndirectCommand));
            }
            write_cmd += op.cmd_count;
            op.first_cmd = new_first;
        }
        body_ops_[write_op++] = op;
    }
    body_ops_.resize(write_op);
    tape_cmds_.resize(write_cmd);
}

void VkGsRenderer::begin_batch() noexcept {
    if (!preamble_ops_.empty() && frames_[cur_frame_].recording) {
        (void)flush_segment();
        return;
    }
    if (!body_ops_.empty() || !pending_twopass_.empty()) {
        invalidate_self_rtt();
    }
    clear_tape();
}

void VkGsRenderer::mark_pages_written(const PageMask& pages) noexcept {
    if (!pages.any()) return;
    for (auto& [fk, fb] : fb_cache_) {
        if (fk.fbp >= kGuestVramBlocks) continue;
        const uint32_t px = std::max<uint32_t>(fb.width_1x / 64u, 1u);
        const uint32_t py = std::max<uint32_t>((fb.height_1x + 31u) / 32u, 1u);
        PageMask fb_pages{};
        add_range_to_pages({static_cast<uint16_t>(fk.fbp & 0x3FFFu), static_cast<uint16_t>(std::min<uint32_t>(px * py * 32u, 16384u))}, fb_pages);
        if (pages.overlaps(fb_pages)) {
            fb.rtt_valid = false;
            invalidate_self_rtt_for(fk);
        }
    }
    const uint64_t g = ++vram_generation_;
    for (int i = 0; i < 8; ++i) {
        uint64_t m = pages.w[i];
        while (m != 0u) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
            page_gen_[static_cast<std::size_t>(i * 64) + bit] = g;
            m &= (m - 1u);
        }
    }
}

bool VkGsRenderer::is_pages_fresh(const PageMask& pages, uint64_t content_gen, uint64_t& checked_gen) const noexcept {
    if (checked_gen == vram_generation_) return true;
    for (int i = 0; i < 8; ++i) {
        uint64_t m = pages.w[i];
        while (m != 0u) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
            if (page_gen_[static_cast<std::size_t>(i * 64) + bit] > content_gen) {
                return false;
            }
            m &= (m - 1u);
        }
    }
    checked_gen = vram_generation_;
    return true;
}

bool VkGsRenderer::is_texture_fresh(CachedTexture& ct) const noexcept {
    return is_pages_fresh(ct.pages, ct.content_gen, ct.checked_gen);
}

VkGsRenderer::PageMask VkGsRenderer::active_rt_page_mask() const noexcept {
    PageMask pm{};
    if (active_fb_ != nullptr) {
        const uint32_t fbw = std::max<uint32_t>(active_fb_->width_1x / 64u, 1u);
        if (active_fb_->key.fbp < kGuestVramBlocks) {
            add_range_to_pages(ps2::gs::VramBlockTracker::compute_surface_range(
                active_fb_->key.fbp, fbw, 0x00u, active_fb_->width_1x, active_fb_->height_1x), pm);
        }
        if (active_zb_ != nullptr && active_zb_->zbp < kGuestVramBlocks) {
            add_range_to_pages(ps2::gs::VramBlockTracker::compute_surface_range(
                active_zb_->zbp, fbw, active_zpsm_, active_fb_->width_1x, active_fb_->height_1x), pm);
        }
    }
    return pm;
}

bool VkGsRenderer::flush_segment() noexcept {
    FrameSlot& slot = frames_[cur_frame_];
    if (!slot.recording || tape_empty()) return true;
    const bool ok = record_segment(slot.cmd_buf, &slot);
    clear_tape();
    return ok;
}

void VkGsRenderer::flush_and_submit_open_slot(bool wait_all_idle) noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    FrameSlot& slot = frames_[cur_frame_];
    if (slot.recording) {
        (void)flush_segment();
        slot.flushed_upload_bytes += slot.vb_cursor + slot.ib_cursor + slot.st_cursor + slot.ind_cursor + slot.up_cursor;
        if (vkEndCommandBuffer(slot.cmd_buf) == VK_SUCCESS) {
            const uint64_t flush_val = ++timeline_val_;
            VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, slot.cmd_buf, 0};
            VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, flush_val,
                                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
            VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
            std::scoped_lock lk(queue_mutex_);
            if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS) {
                slot.pending_val = flush_val;
                if (hd_tex_mgr_) hd_tex_mgr_->mark_submitted(flush_val);
            }
        }
        slot.recording = false;
        slot.ts_valid  = false;
    }
    if (wait_all_idle) {
        {
            std::scoped_lock lk(queue_mutex_);
            vkDeviceWaitIdle(device_);
        }
        for (auto& f : frames_) {
            if (f.cmd_pool != VK_NULL_HANDLE) vkResetCommandPool(device_, f.cmd_pool, 0);
            f.recording   = false;
            f.pending_val = 0u;
            f.ts_valid    = false;
        }
        if (hd_tex_mgr_) {
            hd_tex_mgr_->collect_garbage();
        }
    }
}

void VkGsRenderer::ensure_tape_ring_space(
    std::size_t extra_v, std::size_t extra_i, std::size_t extra_s, std::size_t extra_c) noexcept
{
    FrameSlot& slot = frames_[cur_frame_];
    if (!slot.recording) return;
    auto align16 = [](std::size_t n) noexcept -> VkDeviceSize {
        return (static_cast<VkDeviceSize>(n) + 15u) & ~VkDeviceSize(15u);
    };
    const VkDeviceSize vb_half  = vb_ring_.size / kFramesInFlight;
    const VkDeviceSize ib_half  = ib_ring_.size / kFramesInFlight;
    const VkDeviceSize st_half  = state_bda_ring_.size / kFramesInFlight;
    const VkDeviceSize ind_half = indirect_ring_.size / kFramesInFlight;
    const VkDeviceSize need_vb  = align16((assembler_.vertices.size() + extra_v) * sizeof(GsVertexHighRes));
    const VkDeviceSize need_ib  = align16((assembler_.indices.size() + extra_i) * sizeof(uint32_t));
    const VkDeviceSize need_st  = align16((states_.size() + extra_s) * sizeof(GsPrimitiveState));
    const VkDeviceSize need_ind = align16((tape_cmds_.size() + 2u * pending_twopass_.size() + extra_c) * sizeof(VkDrawIndexedIndirectCommand));
    if (slot.vb_cursor + need_vb > vb_half || slot.ib_cursor + need_ib > ib_half ||
        slot.st_cursor + need_st > st_half || slot.ind_cursor + need_ind > ind_half) {
        flush_and_submit_open_slot(false);
        (void)ensure_frame_recording();
    }
}

bool VkGsRenderer::create_cached_texture(uint32_t w, uint32_t h, const PageMask& pages, CachedTexture& ct) noexcept {
    ct = CachedTexture{};
    ct.width       = w;
    ct.height      = h;
    ct.pages       = pages;
    ct.content_gen = vram_generation_;
    ct.checked_gen = vram_generation_;
    ct.last_frame  = frame_counter_;
    ct.initialized = false;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent        = {w, h, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ici, nullptr, &ct.img) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, ct.img, &req);
    const uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &ct.mem) != VK_SUCCESS) {
        vkDestroyImage(device_, ct.img, nullptr);
        ct.img = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(device_, ct.img, ct.mem, 0);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, ct.img,
                               VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (vkCreateImageView(device_, &ivci, nullptr, &ct.view) != VK_SUCCESS) {
        vkDestroyImage(device_, ct.img, nullptr);
        vkFreeMemory(device_, ct.mem, nullptr);
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                     tex_unswz_pool_, 1u, &unswizzle_set_layout_};
    if (vkAllocateDescriptorSets(device_, &dsai, &ct.unswz_set) != VK_SUCCESS) {
        vkDestroyImageView(device_, ct.view, nullptr);
        vkDestroyImage(device_, ct.img, nullptr);
        vkFreeMemory(device_, ct.mem, nullptr);
        return false;
    }

    VkDescriptorBufferInfo bi{vram_ssbo_.buffer, 0, vram_ssbo_.size};
    VkDescriptorImageInfo  ii{VK_NULL_HANDLE, ct.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ct.unswz_set, 0u, 0u, 1u,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ct.unswz_set, 1u, 0u, 1u,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii, nullptr, nullptr};
    vkUpdateDescriptorSets(device_, 2u, writes, 0u, nullptr);

    ct.slot = bindless_.allocate_texture_slot();
    if (ct.slot == VkBindlessTable::kInvalidSlot) {
        vkFreeDescriptorSets(device_, tex_unswz_pool_, 1u, &ct.unswz_set);
        vkDestroyImageView(device_, ct.view, nullptr);
        vkDestroyImage(device_, ct.img, nullptr);
        vkFreeMemory(device_, ct.mem, nullptr);
        return false;
    }
    if (ct.slot < slot_hd_meta_.size()) {
        slot_hd_meta_[ct.slot] = SlotHdMeta{};
    }
    if (ct.slot < slot_rtt_fbp_.size()) {
        slot_rtt_fbp_[ct.slot] = UINT32_MAX;
    }
    bindless_.update_texture_view(ct.slot, ct.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    ++total_cached_textures_;
    return true;
}

VkDescriptorSet VkGsRenderer::get_or_create_rov_set(VkImageView color_r32ui, VkImageView depth_r32ui) noexcept {
    RovPairKey key{reinterpret_cast<uint64_t>(color_r32ui), reinterpret_cast<uint64_t>(depth_r32ui)};
    if (auto it = rov_pair_cache_.find(key); it != rov_pair_cache_.end()) {
        return it->second;
    }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, rov_pool_, 1u, &rov_set_layout_};
    if (vkAllocateDescriptorSets(device_, &dsai, &ds) != VK_SUCCESS) {
        return rov_set_;
    }
    VkDescriptorImageInfo img_infos[2]{
        {VK_NULL_HANDLE, color_r32ui, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, depth_r32ui, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = ds;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo      = &img_infos[i];
    }
    vkUpdateDescriptorSets(device_, 2u, writes, 0u, nullptr);
    rov_pair_cache_.emplace(key, ds);
    return ds;
}

VkDescriptorSet VkGsRenderer::allocate_z_sync_set(VkImageView depth_r32ui, VkImageView fast_depth_view) noexcept {
    if (z_sync_pool_ == VK_NULL_HANDLE || z_sync_set_layout_ == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, z_sync_pool_, 1u, &z_sync_set_layout_};
    if (vkAllocateDescriptorSets(device_, &dsai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo infos[2]{
        {VK_NULL_HANDLE, depth_r32ui,     VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, fast_depth_view, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL},
    };
    VkWriteDescriptorSet writes[2]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &infos[0], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &infos[1], nullptr, nullptr},
    };
    vkUpdateDescriptorSets(device_, 2u, writes, 0u, nullptr);
    return ds;
}

VkPipeline VkGsRenderer::get_or_create_fast_pipeline(FastRopKey key) noexcept {
    const uint32_t idx = key.index();
    if (idx >= kFastRopPipelineCount) return VK_NULL_HANDLE;
    if (fast_pipelines_[idx] != VK_NULL_HANDLE) return fast_pipelines_[idx];
    if (device_ == VK_NULL_HANDLE || vert_mod_ == VK_NULL_HANDLE || fast_frag_mod_ == VK_NULL_HANDLE) return VK_NULL_HANDLE;

    VkShaderModule fmod = (key.early_z != 0u && fast_earlyz_frag_mod_ != VK_NULL_HANDLE)
                              ? fast_earlyz_frag_mod_
                              : fast_frag_mod_;
    VkPipelineShaderStageCreateInfo stages[2]{
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod_, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fmod, "main", nullptr},
    };
    VkVertexInputBindingDescription vbind{0u, sizeof(GsVertexHighRes), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[6]{
        {0u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GsVertexHighRes, pos_xy)},
        {1u, 0u, VK_FORMAT_R32_SFLOAT,    offsetof(GsVertexHighRes, pos_z)},
        {2u, 0u, VK_FORMAT_R32_SFLOAT,    offsetof(GsVertexHighRes, q)},
        {3u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GsVertexHighRes, st)},
        {4u, 0u, VK_FORMAT_R32_UINT,      offsetof(GsVertexHighRes, rgba)},
        {5u, 0u, VK_FORMAT_R32_UINT,      offsetof(GsVertexHighRes, fog_flags)},
    };
    VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1u, &vbind, 6u, vattrs};
    VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1u, nullptr, 1u, nullptr};

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    constexpr VkColorComponentFlags kAll =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    constexpr VkColorComponentFlags kRgb =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    switch (key.write_mask & 3u) {
        case 0u: cba.colorWriteMask = kAll; break;
        case 1u: cba.colorWriteMask = kRgb; break;
        case 2u: cba.colorWriteMask = VK_COLOR_COMPONENT_A_BIT; break;
        default: cba.colorWriteMask = 0u; break;
    }
    const auto bmode = static_cast<FastRopBlendMode>(key.blend_mode & 7u);
    if (bmode != FastRopBlendMode::Opaque) {
        cba.blendEnable         = VK_TRUE;
        cba.alphaBlendOp        = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        switch (bmode) {
            case FastRopBlendMode::Alpha:
                cba.colorBlendOp        = VK_BLEND_OP_ADD;
                cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
                cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
                break;
            case FastRopBlendMode::Additive:
                cba.colorBlendOp        = VK_BLEND_OP_ADD;
                cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
                cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                break;
            case FastRopBlendMode::Subtractive:
                cba.colorBlendOp        = VK_BLEND_OP_REVERSE_SUBTRACT;
                cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
                cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                break;
            case FastRopBlendMode::RevAlpha:
                cba.colorBlendOp        = VK_BLEND_OP_ADD;
                cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
                cba.dstColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
                break;
            case FastRopBlendMode::DstAttenuate:
                cba.colorBlendOp        = VK_BLEND_OP_ADD;
                cba.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
                cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
                break;
            case FastRopBlendMode::SrcModulate:
                cba.colorBlendOp        = VK_BLEND_OP_ADD;
                cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
                break;
            default:
                return VK_NULL_HANDLE;
        }
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1u, &cba, {}};

    const VkDynamicState dyn_states[5]{
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    };
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 5u, dyn_states};

    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1u, &color_fmt, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rend, 0, 2u, stages,
                                      &vis, &ias, nullptr, &vps, &rs, &ms, &ds, &cb, &dyn,
                                      gfx_pipe_layout_, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, -1};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, pipeline_cache_, 1u, &gpci, nullptr, &pipe) == VK_SUCCESS) {
        fast_pipelines_[idx] = pipe;
    }
    return pipe;
}

bool VkGsRenderer::sync_z_d32_to_r32(
    VkCommandBuffer cmd, VkImage depth_img, VkImage fast_depth_img,
    VkImageLayout& fast_depth_layout, VkDescriptorSet z_sync_set,
    const DirtyRect& rect, uint32_t rt_w, uint32_t rt_h) noexcept
{
    if (z_d32_to_r32_pipe_ == VK_NULL_HANDLE || z_sync_set == VK_NULL_HANDLE) return false;
    if (fast_depth_layout == VK_IMAGE_LAYOUT_UNDEFINED || rect.empty()) return false;
    const uint32_t x0 = std::min(rect.x0, rt_w);
    const uint32_t y0 = std::min(rect.y0, rt_h);
    const uint32_t x1 = std::min(rect.x1, rt_w);
    const uint32_t y1 = std::min(rect.y1, rt_h);
    if (x0 >= x1 || y0 >= y1) return false;

    if (fast_depth_layout != VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
        cmd_image_barrier2(cmd, fast_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           fast_depth_layout, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
        fast_depth_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    }
    cmd_image_barrier2(cmd, depth_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, z_d32_to_r32_pipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, z_sync_pipe_layout_, 0u, 1u, &z_sync_set, 0u, nullptr);
    const ZSyncPC zpc{x0, y0, x1 - x0, y1 - y0};
    vkCmdPushConstants(cmd, z_sync_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(zpc), &zpc);
    vkCmdDispatch(cmd, (zpc.w + 7u) / 8u, (zpc.h + 7u) / 8u, 1u);

    cmd_image_barrier2(cmd, depth_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    return true;
}

void VkGsRenderer::update_alpha_range_on_upload(
    uint32_t dbp, uint32_t dbw, uint32_t dpsm,
    uint32_t dsax, uint32_t dsay, uint32_t rrw, uint32_t rrh,
    const void* src_bytes, std::size_t byte_len) noexcept
{
    const uint32_t pm = dpsm & 0x3Fu;
    if (pm == 0x01u || pm == 0x31u) return; // PSMCT24/PSMZ24 preservam o byte alpha
    if (rrw == 0u || rrh == 0u) return;
    if (pm == 0x00u && src_bytes != nullptr) {
        const auto* u8 = static_cast<const uint8_t*>(src_bytes);
        const bool col_aligned = ((dsax & 7u) == 0u) && ((dsay & 1u) == 0u) &&
                                 ((rrw & 7u) == 0u) && ((rrh & 1u) == 0u);
        const uint64_t total_px = static_cast<uint64_t>(rrw) * rrh;
        const bool complete = (total_px > 0u) && (total_px <= (byte_len / 4u));
        if (col_aligned && complete) {
            // Sempre calcula min/max por coluna 8x2 (evita contaminar CLUTs empacotadas num DMA PSMCT32 > 4096 px)
            for (uint32_t cy = 0u; cy < rrh; cy += 2u) {
                for (uint32_t cx = 0u; cx < rrw; cx += 8u) {
                    uint8_t lo = 255u, hi = 0u;
#if defined(__AVX2__)
                    const std::size_t row0_ofs = (static_cast<std::size_t>(cy) * rrw + cx) * 4u;
                    const std::size_t row1_ofs = (static_cast<std::size_t>(cy + 1u) * rrw + cx) * 4u;
                    const __m256i a0 = _mm256_srli_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u8 + row0_ofs)), 24);
                    const __m256i a1 = _mm256_srli_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u8 + row1_ofs)), 24);
                    reduce_minmax_alpha_avx2(_mm256_min_epu32(a0, a1), _mm256_max_epu32(a0, a1), lo, hi);
#else
                    for (uint32_t ry = 0u; ry < 2u; ++ry) {
                        const std::size_t row_ofs = (static_cast<std::size_t>(cy + ry) * rrw + cx) * 4u;
                        for (uint32_t rx = 0u; rx < 8u; ++rx) {
                            const uint8_t a = u8[row_ofs + rx * 4u + 3u];
                            if (a < lo) lo = a;
                            if (a > hi) hi = a;
                        }
                    }
#endif
                    const uint32_t ci = psmct32_col_index(dbp, dbw, dsax + cx, dsay + cy);
                    col_min_alpha_[ci] = lo;
                    col_max_alpha_[ci] = hi;
                }
            }
            return;
        }
        uint8_t lo = complete ? 255u : 0u;
        uint8_t hi = complete ? 0u : 255u;
        if (complete) {
            const std::size_t n_px = static_cast<std::size_t>(total_px);
            std::size_t i = 0u;
#if defined(__AVX2__)
            __m256i vmin256 = _mm256_set1_epi32(255);
            __m256i vmax256 = _mm256_setzero_si256();
            for (; i + 8u <= n_px; i += 8u) {
                const __m256i a = _mm256_srli_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u8 + i * 4u)), 24);
                vmin256 = _mm256_min_epu32(vmin256, a);
                vmax256 = _mm256_max_epu32(vmax256, a);
            }
            if (i > 0u) {
                reduce_minmax_alpha_avx2(vmin256, vmax256, lo, hi);
            }
#endif
            for (; i < n_px && !(lo == 0u && hi == 255u); ++i) {
                const uint8_t a = u8[i * 4u + 3u];
                if (a < lo) lo = a;
                if (a > hi) hi = a;
            }
        }
        const uint32_t pitch = std::max<uint32_t>(dbw, 1u);
        const uint32_t x0 = dsax & ~7u, x1 = dsax + rrw;
        const uint32_t y0 = dsay & ~7u, y1 = dsay + rrh;
        for (uint32_t y = y0; y < y1; y += 8u) {
            for (uint32_t x = x0; x < x1; x += 8u) {
                const uint32_t page = (y >> 5u) * pitch + (x >> 6u);
                const std::size_t blk = static_cast<std::size_t>(
                    (dbp + (page << 5u) + kPageSwizzle32[((y >> 3u) & 3u) * 8u + ((x >> 3u) & 7u)]) & 0x3FFFu) << 2;
                for (std::size_t k = 0u; k < 4u; ++k) {
                    if (lo < col_min_alpha_[blk + k]) col_min_alpha_[blk + k] = lo;
                    if (hi > col_max_alpha_[blk + k]) col_max_alpha_[blk + k] = hi;
                }
            }
        }
        return;
    }
    auto poison_block = [&](uint32_t blk_idx) noexcept {
        const std::size_t blk = static_cast<std::size_t>(blk_idx & 0x3FFFu) << 2;
        for (std::size_t k = 0u; k < 4u; ++k) {
            col_min_alpha_[blk + k] = 0u;
            col_max_alpha_[blk + k] = 255u;
        }
    };
    // Invalidacao exata por bloco de 256 B (evita sujar CLUTs que dividem a mesma pagina de 8 KiB com PSMT8/PSMT4!)
    if (pm == 0x13u) { // PSMT8 (bloco 16x16, pagina 128x64)
        const uint32_t pitch = std::max<uint32_t>(dbw >> 1u, 1u);
        for (uint32_t y = dsay & ~15u; y < dsay + rrh; y += 16u) {
            for (uint32_t x = dsax & ~15u; x < dsax + rrw; x += 16u) {
                const uint32_t page = (y >> 6u) * pitch + (x >> 7u);
                poison_block(dbp + (page << 5u) + kPageSwizzle32[((y >> 4u) & 3u) * 8u + ((x >> 4u) & 7u)]);
            }
        }
        return;
    }
    if (pm == 0x14u) { // PSMT4 (bloco 32x16, pagina 128x128)
        const uint32_t pitch = std::max<uint32_t>(dbw >> 1u, 1u);
        for (uint32_t y = dsay & ~15u; y < dsay + rrh; y += 16u) {
            for (uint32_t x = dsax & ~31u; x < dsax + rrw; x += 32u) {
                const uint32_t page = (y >> 7u) * pitch + (x >> 7u);
                poison_block(dbp + (page << 5u) + kPageSwizzle16[((y >> 4u) & 7u) * 4u + ((x >> 5u) & 3u)]);
            }
        }
        return;
    }
    if (pm == 0x02u || pm == 0x0Au) { // PSMCT16 / 16S (bloco 16x8, pagina 64x64)
        const uint32_t pitch = std::max<uint32_t>(dbw, 1u);
        const uint32_t* swz = (pm == 0x0Au) ? kPageSwizzle16S : kPageSwizzle16;
        for (uint32_t y = dsay & ~7u; y < dsay + rrh; y += 8u) {
            for (uint32_t x = dsax & ~15u; x < dsax + rrw; x += 16u) {
                const uint32_t page = (y >> 6u) * pitch + (x >> 6u);
                poison_block(dbp + (page << 5u) + swz[((y >> 3u) & 7u) * 4u + ((x >> 4u) & 3u)]);
            }
        }
        return;
    }
    const auto rng = compute_rect_range(dbp, dbw, dpsm, dsax, dsay, rrw, rrh);
    for (uint16_t b = 0u; b < rng.block_count; ++b) {
        poison_block(rng.first_block + b);
    }
}

void VkGsRenderer::compute_texture_alpha_range(
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t tex_aem_ta, uint32_t w, uint32_t h,
    uint8_t& out_min, uint8_t& out_max) const noexcept
{
    const uint32_t pm  = psm & 0x3Fu;
    const uint8_t  ta0 = static_cast<uint8_t>(tex_aem_ta & 0xFFu);
    const uint8_t  ta1 = static_cast<uint8_t>((tex_aem_ta >> 8) & 0xFFu);
    const bool     aem = ((tex_aem_ta >> 16) & 1u) != 0u;
    if (pm == 0x01u) { // PSMCT24
        out_min = aem ? 0u : ta0;
        out_max = ta0;
        return;
    }
    if (pm == 0x02u || pm == 0x0Au) { // PSMCT16 / 16S
        out_min = aem ? 0u : std::min(ta0, ta1);
        out_max = std::max(ta0, ta1);
        return;
    }
    if (pm == 0x13u || pm == 0x14u || pm == 0x1Bu || pm == 0x24u || pm == 0x2Cu) {
        const uint32_t cp = cpsm & 0xFu;
        if (cp == 0x02u || cp == 0x0Au) {
            out_min = aem ? 0u : std::min(ta0, ta1);
            out_max = std::max(ta0, ta1);
            return;
        }
        const bool four_bit  = (pm == 0x14u || pm == 0x24u || pm == 0x2Cu);
        const uint32_t start = (csa & 0x0Fu) << 4;
        const uint32_t count = four_bit ? 16u : 256u;
        uint8_t lo = 255u, hi = 0u;
        for (uint32_t i = 0u; i < count; i += 8u) {
            const uint32_t logical = (start + i) & 0xFFu;
            uint32_t ci = 0u;
            if (csm == 0u) {
                const uint32_t bank = logical & 0x18u;
                const uint32_t swz  = (bank == 0x08u || bank == 0x10u) ? (logical ^ 0x18u) : logical;
                ci = psmct32_col_index(cbp, 1u, swz & 15u, swz >> 4);
            } else {
                ci = psmct32_col_index(cbp, 4u, logical, 0u);
            }
            if (col_min_alpha_[ci] < lo) lo = col_min_alpha_[ci];
            if (col_max_alpha_[ci] > hi) hi = col_max_alpha_[ci];
            if (lo == 0u && hi == 255u) break;
        }
        out_min = (lo <= hi) ? lo : 0u;
        out_max = (lo <= hi) ? hi : 255u;
        return;
    }
    if (pm == 0x00u && w > 0u && h > 0u && w <= 1024u && h <= 1024u) {
        uint8_t lo = 255u, hi = 0u;
        for (uint32_t y = 0u; y < h; y += 2u) {
            for (uint32_t x = 0u; x < w; x += 8u) {
                const uint32_t ci = psmct32_col_index(tbp0, tbw, x, y);
                if (col_min_alpha_[ci] < lo) lo = col_min_alpha_[ci];
                if (col_max_alpha_[ci] > hi) hi = col_max_alpha_[ci];
                if (lo == 0u && hi == 255u) { out_min = 0u; out_max = 255u; return; }
            }
        }
        out_min = (lo <= hi) ? lo : 0u;
        out_max = (lo <= hi) ? hi : 255u;
        return;
    }
    out_min = 0u;
    out_max = 255u;
}

bool VkGsRenderer::ensure_present_image(FrameSlot& slot, uint32_t w, uint32_t h) noexcept {
    if (slot.present_img != VK_NULL_HANDLE && slot.present_w == w && slot.present_h == h) {
        return true;
    }
    if (slot.present_img != VK_NULL_HANDLE) {
        std::scoped_lock lk(queue_mutex_);
        vkDeviceWaitIdle(device_);
        if (slot.present_view != VK_NULL_HANDLE) { vkDestroyImageView(device_, slot.present_view, nullptr); slot.present_view = VK_NULL_HANDLE; }
        vkDestroyImage(device_, slot.present_img, nullptr); slot.present_img = VK_NULL_HANDLE;
        if (slot.present_mem != VK_NULL_HANDLE)  { vkFreeMemory(device_, slot.present_mem, nullptr); slot.present_mem = VK_NULL_HANDLE; }
    }
    slot.present_init = false;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent        = {w, h, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ici, nullptr, &slot.present_img) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, slot.present_img, &req);
    const uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &slot.present_mem) != VK_SUCCESS) {
        vkDestroyImage(device_, slot.present_img, nullptr); slot.present_img = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(device_, slot.present_img, slot.present_mem, 0);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, slot.present_img,
                               VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (vkCreateImageView(device_, &ivci, nullptr, &slot.present_view) != VK_SUCCESS) {
        vkDestroyImage(device_, slot.present_img, nullptr); slot.present_img = VK_NULL_HANDLE;
        vkFreeMemory(device_, slot.present_mem, nullptr); slot.present_mem = VK_NULL_HANDLE;
        return false;
    }
    slot.present_w = w;
    slot.present_h = h;
    return true;
}

bool VkGsRenderer::ensure_present_depth_image(FrameSlot& slot, uint32_t w, uint32_t h) noexcept {
    if (slot.present_depth_img != VK_NULL_HANDLE && slot.present_depth_w == w && slot.present_depth_h == h) {
        return true;
    }
    if (slot.present_depth_img != VK_NULL_HANDLE) {
        std::scoped_lock lk(queue_mutex_);
        vkDeviceWaitIdle(device_);
        if (slot.present_depth_view != VK_NULL_HANDLE) { vkDestroyImageView(device_, slot.present_depth_view, nullptr); slot.present_depth_view = VK_NULL_HANDLE; }
        vkDestroyImage(device_, slot.present_depth_img, nullptr); slot.present_depth_img = VK_NULL_HANDLE;
        if (slot.present_depth_mem != VK_NULL_HANDLE)  { vkFreeMemory(device_, slot.present_depth_mem, nullptr); slot.present_depth_mem = VK_NULL_HANDLE; }
    }
    slot.present_depth_init = false;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_D32_SFLOAT;
    ici.extent        = {w, h, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ici, nullptr, &slot.present_depth_img) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, slot.present_depth_img, &req);
    const uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (m_idx == UINT32_MAX) {
        vkDestroyImage(device_, slot.present_depth_img, nullptr);
        slot.present_depth_img = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &slot.present_depth_mem) != VK_SUCCESS ||
        vkBindImageMemory(device_, slot.present_depth_img, slot.present_depth_mem, 0) != VK_SUCCESS) {
        if (slot.present_depth_mem != VK_NULL_HANDLE) { vkFreeMemory(device_, slot.present_depth_mem, nullptr); slot.present_depth_mem = VK_NULL_HANDLE; }
        vkDestroyImage(device_, slot.present_depth_img, nullptr);
        slot.present_depth_img = VK_NULL_HANDLE;
        return false;
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, slot.present_depth_img,
                               VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT, {},
                               {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u}};
    if (vkCreateImageView(device_, &ivci, nullptr, &slot.present_depth_view) != VK_SUCCESS) {
        vkDestroyImage(device_, slot.present_depth_img, nullptr); slot.present_depth_img = VK_NULL_HANDLE;
        vkFreeMemory(device_, slot.present_depth_mem, nullptr); slot.present_depth_mem = VK_NULL_HANDLE;
        return false;
    }
    slot.present_depth_w = w;
    slot.present_depth_h = h;
    return true;
}

bool VkGsRenderer::ensure_frame_recording() noexcept {
    if (device_ == VK_NULL_HANDLE) return false;
    FrameSlot& slot = frames_[cur_frame_];
    if (slot.recording) return true;

    // Aguarda APENAS o slot de 2 frames atrás via Timeline Semaphore (zero vkQueueWaitIdle!)
    if (slot.pending_val > 0u) {
        const auto t0 = std::chrono::steady_clock::now();
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &slot.pending_val};
        if (vkWaitSemaphores(device_, &wi, UINT64_MAX) != VK_SUCCESS) return false;
        const auto t1 = std::chrono::steady_clock::now();
        slot.last_wait_ms           += std::chrono::duration<double, std::milli>(t1 - t0).count();
        telemetry_.semaphore_wait_ms = slot.last_wait_ms;
        slot.pending_val = 0u;
        if (hd_tex_mgr_) {
            hd_tex_mgr_->collect_garbage();
        }

        if (slot.ts_valid && slot.ts_pool != VK_NULL_HANDLE) {
            uint64_t ts[2]{0u, 0u};
            if (vkGetQueryPoolResults(device_, slot.ts_pool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] >= ts[0]) {
                slot.last_gpu_ms     += static_cast<double>(ts[1] - ts[0]) *
                                        static_cast<double>(timestamp_period_ns_) * 1e-6;
                telemetry_.rov_gpu_ms = slot.last_gpu_ms;
            }
            slot.ts_valid = false;
        }
    }

    if (vkResetCommandPool(device_, slot.cmd_pool, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                 VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    if (vkBeginCommandBuffer(slot.cmd_buf, &cbi) != VK_SUCCESS) return false;

    if (slot.ts_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(slot.cmd_buf, slot.ts_pool, 0u, 2u);
        vkCmdWriteTimestamp2(slot.cmd_buf, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, slot.ts_pool, 0u);
    }

    // Ring cursors reset per command buffer; pass telemetry counters persist across mid-pass flushes
    // and are reset only when prepare_present_frame() publishes the complete pass.
    slot.vb_cursor  = 0;
    slot.ib_cursor  = 0;
    slot.st_cursor  = 0;
    slot.ind_cursor = 0;
    slot.up_cursor  = 0;
    slot.recording  = true;
    return true;
}

bool VkGsRenderer::select_framebuffer(
    uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t zbp,
    uint32_t width_1x, uint32_t height_1x, uint32_t zpsm)
{
    if (device_ == VK_NULL_HANDLE) return false;
    active_fb_psm_ = psm & 0x3Fu;
    active_zpsm_   = zpsm;
    const uint32_t req_w1 = std::clamp(width_1x > 0u ? width_1x : (fbw > 0u ? fbw * 64u : 512u), 64u, 1024u);
    const uint32_t req_h1 = std::clamp(height_1x > 0u ? height_1x : 448u, 64u, 1024u);
    const float sc        = std::max(cfg_.upscale_factor, 1.0f);
    const uint32_t req_hd_w = std::clamp(static_cast<uint32_t>(static_cast<float>(req_w1) * sc + 0.5f), 64u, 8192u);
    const uint32_t req_hd_h = std::clamp(static_cast<uint32_t>(static_cast<float>(req_h1) * sc + 0.5f), 64u, 8192u);

    // Chave canônica por endereço base VRAM em blocos (PSMCT32/24 e variações de scissor compartilham o mesmo RT)
    const FbKey fk{fbp, 0u, 0u};

    if (active_fb_ != nullptr && active_fb_->key == fk &&
        req_hd_w <= active_fb_->hd_width && req_hd_h <= active_fb_->hd_height &&
        active_zb_ != nullptr && active_zb_->zbp == zbp &&
        active_zb_->hd_width == active_fb_->hd_width && active_zb_->hd_height == active_fb_->hd_height) {
        if (!ensure_frame_recording()) return false;
        active_fb_->rtt_valid        = true;
        active_fb_->last_drawn_frame = frame_counter_;
        active_fb_->last_zb_key      = active_zb_key_;
        return true;
    }

    if (!ensure_frame_recording()) return false;
    FrameSlot& slot = frames_[cur_frame_];

    // 1) Busca ou cria HdFramebuffer para fbp (nunca encolhe nem limpa um RT já preenchido ao variar SCISSOR)
    auto fb_it = fb_cache_.find(fk);
    const bool need_alloc = (fb_it == fb_cache_.end()) ||
                            (req_hd_w > fb_it->second.hd_width) ||
                            (req_hd_h > fb_it->second.hd_height);
    if (need_alloc) {
        if (fb_it != fb_cache_.end()) {
            (void)flush_segment();
        }
        const uint32_t w1   = (fb_it != fb_cache_.end()) ? std::max(fb_it->second.width_1x, req_w1) : req_w1;
        const uint32_t h1   = (fb_it != fb_cache_.end()) ? std::max(fb_it->second.height_1x, req_h1) : req_h1;
        const uint32_t hd_w = std::clamp(static_cast<uint32_t>(static_cast<float>(w1) * sc + 0.5f), 64u, 8192u);
        const uint32_t hd_h = std::clamp(static_cast<uint32_t>(static_cast<float>(h1) * sc + 0.5f), 64u, 8192u);

        HdFramebuffer fb{};
        fb.key       = fk;
        fb.width_1x  = w1;
        fb.height_1x = h1;
        fb.hd_width  = hd_w;
        fb.hd_height = hd_h;

        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags         = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent        = {hd_w, hd_h, 1u};
        ici.mipLevels     = 1u;
        ici.arrayLayers   = 1u;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(device_, &ici, nullptr, &fb.color_img) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device_, fb.color_img, &req);
        const uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
        if (vkAllocateMemory(device_, &mai, nullptr, &fb.color_mem) != VK_SUCCESS) return false;
        vkBindImageMemory(device_, fb.color_img, fb.color_mem, 0);

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, fb.color_img,
                                   VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                                   {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        if (vkCreateImageView(device_, &ivci, nullptr, &fb.color_view_unorm) != VK_SUCCESS) return false;
        ivci.format = VK_FORMAT_R32_UINT;
        if (vkCreateImageView(device_, &ivci, nullptr, &fb.color_view_r32ui) != VK_SUCCESS) return false;

        fb.bindless_tex_id = bindless_.allocate_texture_slot();
        if (fb.bindless_tex_id == VkBindlessTable::kInvalidSlot) {
            vkDestroyImageView(device_, fb.color_view_r32ui, nullptr);
            vkDestroyImageView(device_, fb.color_view_unorm, nullptr);
            vkDestroyImage(device_, fb.color_img, nullptr);
            vkFreeMemory(device_, fb.color_mem, nullptr);
            return false;
        }
        bindless_.update_texture_view(fb.bindless_tex_id, fb.color_view_unorm, VK_IMAGE_LAYOUT_GENERAL);
        if (fb.bindless_tex_id < slot_rtt_fbp_.size()) {
            slot_rtt_fbp_[fb.bindless_tex_id] = fk.fbp;
        }
        if (fb.bindless_tex_id < slot_hd_meta_.size()) {
            slot_hd_meta_[fb.bindless_tex_id] = SlotHdMeta{};
        }

        // Inicializa a imagem HD em GENERAL limpa (0,0,0,0) e preserva conteúdo anterior se cresceu
        cmd_image_barrier2(slot.cmd_buf, fb.color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                           VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue zero_col{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(slot.cmd_buf, fb.color_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1u, &rng);

        if (fb_it != fb_cache_.end()) {
            HdFramebuffer old_fb = fb_it->second;
            ensure_color_layout(slot.cmd_buf, old_fb.color_img, old_fb.color_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, true);
            VkImageCopy cp{};
            cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            cp.extent         = {old_fb.hd_width, old_fb.hd_height, 1u};
            vkCmdCopyImage(slot.cmd_buf, old_fb.color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           fb.color_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &cp);
            // Submete/aguarda apenas nesse crescimento raro para poder destruir old_fb com segurança
            cmd_image_barrier2(slot.cmd_buf, fb.color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            vkEndCommandBuffer(slot.cmd_buf);
            slot.recording = false;
            const uint64_t grow_val = ++timeline_val_;
            VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, slot.cmd_buf, 0};
            VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, grow_val,
                                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
            VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
            {
                std::scoped_lock lk(queue_mutex_);
                vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE);
            }
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &grow_val};
            vkWaitSemaphores(device_, &wi, UINT64_MAX);
            slot.pending_val = 0;
            if (old_fb.bindless_tex_id != 0u) {
                if (old_fb.bindless_tex_id < slot_rtt_fbp_.size()) {
                    slot_rtt_fbp_[old_fb.bindless_tex_id] = UINT32_MAX;
                }
                if (old_fb.bindless_tex_id < slot_hd_meta_.size()) {
                    slot_hd_meta_[old_fb.bindless_tex_id] = SlotHdMeta{};
                }
                bindless_.release_texture_slot(old_fb.bindless_tex_id);
            }
            for (auto rit = rov_pair_cache_.begin(); rit != rov_pair_cache_.end(); ) {
                if (rit->first.color_view == reinterpret_cast<uint64_t>(old_fb.color_view_r32ui)) {
                    if (rov_pool_ != VK_NULL_HANDLE && rit->second != VK_NULL_HANDLE)
                        vkFreeDescriptorSets(device_, rov_pool_, 1u, &rit->second);
                    rit = rov_pair_cache_.erase(rit);
                } else {
                    ++rit;
                }
            }
            if (old_fb.color_view_r32ui != VK_NULL_HANDLE) vkDestroyImageView(device_, old_fb.color_view_r32ui, nullptr);
            if (old_fb.color_view_unorm != VK_NULL_HANDLE) vkDestroyImageView(device_, old_fb.color_view_unorm, nullptr);
            if (old_fb.color_img != VK_NULL_HANDLE) vkDestroyImage(device_, old_fb.color_img, nullptr);
            if (old_fb.color_mem != VK_NULL_HANDLE) vkFreeMemory(device_, old_fb.color_mem, nullptr);
            fb_cache_.erase(fb_it);
            if (!ensure_frame_recording()) return false;
        } else {
            cmd_image_barrier2(slot.cmd_buf, fb.color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        }
        fb.color_layout       = VK_IMAGE_LAYOUT_GENERAL;
        fb.initialized        = true;
        fb.dirty_for_sample   = false;
        fb.cpu_needs_rtt_prep = false;
        fb.write_gen          = 1u;
        fb.sampled_gen        = 1u;
        invalidate_self_rtt_for(fk);
        fb_it = fb_cache_.emplace(fk, fb).first;
    }

    const uint32_t hd_w = fb_it->second.hd_width;
    const uint32_t hd_h = fb_it->second.hd_height;
    const uint64_t zk = (static_cast<uint64_t>(zbp) << 32) | (static_cast<uint64_t>(hd_w) << 16) | hd_h;
    FrameSlot& cur_slot = frames_[cur_frame_];

    // 2) Busca ou cria ZbufTarget compartilhado para (ZBP, hd_w, hd_h)
    auto zb_it = zb_cache_.find(zk);
    if (zb_it == zb_cache_.end()) {
        ZbufTarget zb{};
        zb.zbp       = zbp;
        zb.hd_width  = hd_w;
        zb.hd_height = hd_h;

        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = VK_FORMAT_R32_UINT;
        ici.extent        = {hd_w, hd_h, 1u};
        ici.mipLevels     = 1u;
        ici.arrayLayers   = 1u;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(device_, &ici, nullptr, &zb.depth_img) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device_, zb.depth_img, &req);
        uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
        if (vkAllocateMemory(device_, &mai, nullptr, &zb.depth_mem) != VK_SUCCESS) return false;
        vkBindImageMemory(device_, zb.depth_img, zb.depth_mem, 0);

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, zb.depth_img,
                                   VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_UINT, {},
                                   {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        if (vkCreateImageView(device_, &ivci, nullptr, &zb.depth_view_r32ui) != VK_SUCCESS) return false;

        ici.format = VK_FORMAT_D32_SFLOAT;
        ici.usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (vkCreateImage(device_, &ici, nullptr, &zb.fast_depth_img) != VK_SUCCESS) return false;
        vkGetImageMemoryRequirements(device_, zb.fast_depth_img, &req);
        m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        mai   = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
        if (vkAllocateMemory(device_, &mai, nullptr, &zb.fast_depth_mem) != VK_SUCCESS) return false;
        vkBindImageMemory(device_, zb.fast_depth_img, zb.fast_depth_mem, 0);

        ivci.image                       = zb.fast_depth_img;
        ivci.format                      = VK_FORMAT_D32_SFLOAT;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        if (vkCreateImageView(device_, &ivci, nullptr, &zb.fast_depth_view) != VK_SUCCESS) return false;

        cmd_image_barrier2(cur_slot.cmd_buf, zb.depth_img, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                           VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue zero_z{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(cur_slot.cmd_buf, zb.depth_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_z, 1u, &rng);
        cmd_image_barrier2(cur_slot.cmd_buf, zb.depth_img, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

        zb.z_sync_set             = allocate_z_sync_set(zb.depth_view_r32ui, zb.fast_depth_view);
        zb.fast_depth_layout      = VK_IMAGE_LAYOUT_UNDEFINED;
        zb.initialized            = true;
        zb.fast_depth_needs_clear = true;
        zb.fast_depth_dirty       = false;
        zb.rov_depth_dirty        = false;
        zb_it = zb_cache_.emplace(zk, zb).first;
    }

    if (!pending_twopass_.empty() && (fk != active_fb_key_ || zk != active_zb_key_)) {
        flush_pending_twopass();
    }

    active_fb_      = &fb_it->second;
    active_zb_      = &zb_it->second;
    active_fb_key_  = fk;
    active_zb_key_  = zk;
    active_rov_set_ = get_or_create_rov_set(active_fb_->color_view_r32ui, active_zb_->depth_view_r32ui);
    active_fb_w_1x_ = active_fb_->width_1x;
    active_fb_h_1x_ = active_fb_->height_1x;
    active_fb_hd_w_ = active_fb_->hd_width;
    active_fb_hd_h_ = active_fb_->hd_height;
    active_fb_->rtt_valid        = true;
    active_fb_->last_drawn_frame = frame_counter_;
    active_fb_->last_zb_key      = active_zb_key_;
    return true;
}

bool VkGsRenderer::clear_active_framebuffer(uint32_t clear_rgba_u32) {
    if (device_ == VK_NULL_HANDLE || active_fb_ == nullptr) return false;
    if (!ensure_frame_recording()) return false;
    flush_pending_twopass();
    BodyOp op{};
    op.kind       = BodyOp::Kind::ClearFb;
    op.fb_key     = active_fb_key_;
    op.zb_key     = active_zb_key_;
    op.clear_rgba = clear_rgba_u32;
    body_ops_.push_back(op);
    ++active_fb_->write_gen;
    active_fb_->sampled_gen        = active_fb_->write_gen;
    active_fb_->cpu_needs_rtt_prep = false;
    if (active_zb_key_ != UINT64_MAX) {
        active_fb_->last_zb_key = active_zb_key_;
    }
    invalidate_self_rtt_for(active_fb_key_);
    return true;
}

bool VkGsRenderer::create_host_rgba8_image(
    uint32_t w, uint32_t h, VkImage& out_img, VkDeviceMemory& out_mem, VkImageView& out_view) noexcept
{
    out_img  = VK_NULL_HANDLE;
    out_mem  = VK_NULL_HANDLE;
    out_view = VK_NULL_HANDLE;

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent        = {w, h, 1u};
    ici.mipLevels     = 1u;
    ici.arrayLayers   = 1u;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ici, nullptr, &out_img) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out_img, &req);
    const uint32_t m_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (m_idx == UINT32_MAX) {
        vkDestroyImage(device_, out_img, nullptr);
        out_img = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, m_idx};
    if (vkAllocateMemory(device_, &mai, nullptr, &out_mem) != VK_SUCCESS ||
        vkBindImageMemory(device_, out_img, out_mem, 0) != VK_SUCCESS) {
        if (out_mem != VK_NULL_HANDLE) vkFreeMemory(device_, out_mem, nullptr);
        vkDestroyImage(device_, out_img, nullptr);
        out_img = VK_NULL_HANDLE;
        out_mem = VK_NULL_HANDLE;
        return false;
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, out_img,
                               VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (vkCreateImageView(device_, &ivci, nullptr, &out_view) != VK_SUCCESS) {
        vkDestroyImage(device_, out_img, nullptr);
        vkFreeMemory(device_, out_mem, nullptr);
        out_img = VK_NULL_HANDLE;
        out_mem = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool VkGsRenderer::submit_host_rgba8_copy(
    VkBuffer src_buf, VkImage dst_img, uint32_t w, uint32_t h, bool reuse_image) noexcept
{
    if (vkResetCommandBuffer(cmd_buf_, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                 VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    if (vkBeginCommandBuffer(cmd_buf_, &cbi) != VK_SUCCESS) return false;

    const VkImageLayout         old_layout = reuse_image ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    const VkPipelineStageFlags2 src_stage  = reuse_image ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    const VkAccessFlags2        src_access = reuse_image ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VkAccessFlags2{0};

    cmd_image_barrier2(cmd_buf_, dst_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       src_stage, src_access,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       old_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    region.imageExtent      = {w, h, 1u};
    vkCmdCopyBufferToImage(cmd_buf_, src_buf, dst_img,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

    cmd_image_barrier2(cmd_buf_, dst_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;

    // Commit timeline_val_ only after vkQueueSubmit2 succeeds so a failed submit never deadlocks wait_idle().
    const uint64_t signal_val = timeline_val_ + 1u;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val,
                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
            return false;
        }
    }
    timeline_val_ = signal_val;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    return vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS;
}

namespace {

void scan_host_rgba8_alpha_bounds(
    const uint8_t* bytes, std::size_t pixel_count, bool ps2_alpha_range,
    uint8_t& out_min, uint8_t& out_max) noexcept
{
    uint8_t       min_a        = 255u;
    uint8_t       max_a        = 0u;
    const uint8_t max_possible = ps2_alpha_range ? 255u : 128u;
    for (std::size_t i = 0u; i < pixel_count; ++i) {
        const uint8_t raw_a = bytes[i * 4u + 3u];
        const uint8_t a     = ps2_alpha_range
                                  ? raw_a
                                  : static_cast<uint8_t>((static_cast<uint32_t>(raw_a) * 128u + 127u) / 255u);
        if (a < min_a) min_a = a;
        if (a > max_a) max_a = a;
        if (min_a == 0u && max_a == max_possible) break;
    }
    out_min = min_a;
    out_max = max_a;
}

} // namespace

uint32_t VkGsRenderer::upload_host_rgba8_texture(
    uint32_t width, uint32_t height, const void* rgba8_bytes, bool ps2_alpha_range, uint32_t existing_slot)
{
    if (device_ == VK_NULL_HANDLE || rgba8_bytes == nullptr || width == 0u || height == 0u ||
        width > 16384u || height > 16384u) {
        return 0u;
    }

    const VkDeviceSize byte_len = static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4ULL;
    auto existing_it = (existing_slot != 0u) ? host_textures_.find(existing_slot) : host_textures_.end();
    const bool updating_existing = (existing_it != host_textures_.end());
    const bool reuse_image = updating_existing &&
                             existing_it->second.img != VK_NULL_HANDLE &&
                             existing_it->second.view != VK_NULL_HANDLE &&
                             existing_it->second.width == width &&
                             existing_it->second.height == height;

    if (updating_existing) {
        // Flush any queued CPU-tape draws or recorded frame commands referencing existing_slot before mutating it.
        if (frames_[cur_frame_].recording || !tape_empty()) {
            (void)flush_and_wait();
        } else {
            wait_idle();
        }
    }

    uint32_t slot = updating_existing ? existing_it->first : bindless_.allocate_texture_slot();
    if (!updating_existing && (slot == VkBindlessTable::kInvalidSlot || slot == 0u || slot >= slot_hd_meta_.size())) {
        if (slot != VkBindlessTable::kInvalidSlot && slot != 0u) {
            bindless_.release_texture_slot(slot);
        }
        return 0u;
    }

    VkImage        new_img  = reuse_image ? existing_it->second.img : VK_NULL_HANDLE;
    VkDeviceMemory new_mem  = reuse_image ? existing_it->second.mem : VK_NULL_HANDLE;
    VkImageView    new_view = reuse_image ? existing_it->second.view : VK_NULL_HANDLE;
    auto cleanup_new = [&]() noexcept {
        if (!reuse_image) {
            if (new_view != VK_NULL_HANDLE) vkDestroyImageView(device_, new_view, nullptr);
            if (new_img != VK_NULL_HANDLE)  vkDestroyImage(device_, new_img, nullptr);
            if (new_mem != VK_NULL_HANDLE)  vkFreeMemory(device_, new_mem, nullptr);
        }
        if (!updating_existing) {
            bindless_.release_texture_slot(slot);
        }
    };

    if (!reuse_image && !create_host_rgba8_image(width, height, new_img, new_mem, new_view)) {
        cleanup_new();
        return 0u;
    }

    // Reuse persistent upload_staging_ when GPU is idle and frame is not recording (zero per-upload vkAllocateMemory!).
    const bool can_reuse_staging = !frames_[cur_frame_].recording && tape_empty() &&
                                   upload_staging_.buffer != VK_NULL_HANDLE &&
                                   upload_staging_.mapped != nullptr &&
                                   byte_len <= upload_staging_.size;
    RingBuffer temp_staging{};
    VkBuffer   src_buf = VK_NULL_HANDLE;
    if (can_reuse_staging) {
        if (!updating_existing) wait_idle();
        std::memcpy(upload_staging_.mapped, rgba8_bytes, static_cast<std::size_t>(byte_len));
        src_buf = upload_staging_.buffer;
    } else {
        const VkMemoryPropertyFlags host_props =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (!create_buffer(byte_len, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, host_props, false, temp_staging) ||
            temp_staging.mapped == nullptr) {
            destroy_buffer(temp_staging);
            cleanup_new();
            return 0u;
        }
        std::memcpy(temp_staging.mapped, rgba8_bytes, static_cast<std::size_t>(byte_len));
        src_buf = temp_staging.buffer;
    }

    const bool upload_ok = submit_host_rgba8_copy(src_buf, new_img, width, height, reuse_image);
    destroy_buffer(temp_staging);
    if (!upload_ok) {
        cleanup_new();
        return 0u;
    }

    if (updating_existing && !reuse_image) {
        HostTexture& old = existing_it->second;
        if (old.view != VK_NULL_HANDLE) vkDestroyImageView(device_, old.view, nullptr);
        if (old.img != VK_NULL_HANDLE)  vkDestroyImage(device_, old.img, nullptr);
        if (old.mem != VK_NULL_HANDLE)  vkFreeMemory(device_, old.mem, nullptr);
    }
    if (!reuse_image) {
        bindless_.update_texture_view(slot, new_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    uint8_t min_a = 0u;
    uint8_t max_a = 255u;
    scan_host_rgba8_alpha_bounds(static_cast<const uint8_t*>(rgba8_bytes),
                                 static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                 ps2_alpha_range, min_a, max_a);

    SlotHdMeta hm{};
    hm.is_hd     = ps2_alpha_range ? 0u : 1u;
    hm.alpha_ps2 = ps2_alpha_range ? 0u : 1u;
    hm.mip_count = 1u;

    slot_min_alpha_[slot] = min_a;
    slot_max_alpha_[slot] = max_a;
    slot_rtt_fbp_[slot]   = UINT32_MAX;
    slot_hd_meta_[slot]   = hm;

    HostTexture& entry = host_textures_[slot];
    entry.img          = new_img;
    entry.mem          = new_mem;
    entry.view         = new_view;
    entry.width        = width;
    entry.height       = height;
    entry.slot         = slot;
    entry.hd_meta      = hm;
    return slot;
}

uint32_t VkGsRenderer::resolve_texture(
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t tex_aem_ta, uint32_t width, uint32_t height,
    bool& out_is_rtt,
    uint32_t* out_rtt_off_x, uint32_t* out_rtt_off_y,
    uint32_t* out_rtt_w, uint32_t* out_rtt_h)
{
    return resolve_texture_impl(tbp0, tbw, psm, cbp, cpsm, csm, csa, tex_aem_ta, width, height,
                                true, out_is_rtt, out_rtt_off_x, out_rtt_off_y, out_rtt_w, out_rtt_h);
}

uint32_t VkGsRenderer::resolve_texture_impl(
    uint32_t tbp0, uint32_t tbw, uint32_t psm,
    uint32_t cbp, uint32_t cpsm, uint32_t csm, uint32_t csa,
    uint32_t tex_aem_ta, uint32_t width, uint32_t height,
    bool allow_hd, bool& out_is_rtt,
    uint32_t* out_rtt_off_x, uint32_t* out_rtt_off_y,
    uint32_t* out_rtt_w, uint32_t* out_rtt_h)
{
    out_is_rtt = false;
    if (out_rtt_off_x) *out_rtt_off_x = 0u;
    if (out_rtt_off_y) *out_rtt_off_y = 0u;
    if (out_rtt_w)     *out_rtt_w     = width;
    if (out_rtt_h)     *out_rtt_h     = height;
    if (device_ == VK_NULL_HANDLE || width == 0u || height == 0u) return fallback_tex_slot_;

    // 1) Render-to-Texture 6x HD: se TEX0.TBP0 cai em página de um FBP ativo no cache HD
    //    (suporta strips verticais de 64/128 px usadas por jogos PS2 para cópia/pós-processamento sem thrash da cache GS)
    const uint32_t psm_m = psm & 0x3Fu;
    if (psm_m == 0x00u || psm_m == 0x01u) {
        for (auto& [fk, fb] : fb_cache_) {
            if (fk.fbp >= kGuestVramBlocks) continue;
            if (!fb.initialized || !fb.rtt_valid || fb.bindless_tex_id == 0u) continue;
            if (fb.last_drawn_frame + 8u < frame_counter_) continue;
            const uint32_t fb_pages_x = std::max<uint32_t>(fb.width_1x / 64u, 1u);
            const uint32_t fb_pages_y = std::max<uint32_t>((fb.height_1x + 31u) / 32u, 1u);
            const uint32_t fb_blocks  = fb_pages_x * fb_pages_y * 32u;
            if (tbp0 >= fk.fbp && tbp0 < fk.fbp + fb_blocks && ((tbp0 - fk.fbp) & 31u) == 0u) {
                const uint32_t delta_pages = (tbp0 - fk.fbp) >> 5;
                if (out_rtt_off_x) *out_rtt_off_x = (delta_pages % fb_pages_x) * 64u;
                if (out_rtt_off_y) *out_rtt_off_y = (delta_pages / fb_pages_x) * 32u;
                if (out_rtt_w)     *out_rtt_w     = fb.width_1x;
                if (out_rtt_h)     *out_rtt_h     = fb.height_1x;
                if (ensure_frame_recording()) {
                    if (&fb == active_fb_) {
                        // Self-RTT: copia active_fb_ para imagem scratch dedicada (evita feedback loop no mesmo VkImage)
                        if (self_rtt_img_ == VK_NULL_HANDLE || self_rtt_w_ != fb.hd_width || self_rtt_h_ != fb.hd_height) {
                            if (self_rtt_img_ != VK_NULL_HANDLE) {
                                flush_and_submit_open_slot(true);
                                if (self_rtt_slot_ != 0u) {
        if (self_rtt_slot_ < slot_hd_meta_.size()) slot_hd_meta_[self_rtt_slot_] = SlotHdMeta{};
        bindless_.release_texture_slot(self_rtt_slot_);
        self_rtt_slot_ = 0u;
    }
                                if (self_rtt_view_ != VK_NULL_HANDLE) { vkDestroyImageView(device_, self_rtt_view_, nullptr); self_rtt_view_ = VK_NULL_HANDLE; }
                                vkDestroyImage(device_, self_rtt_img_, nullptr); self_rtt_img_ = VK_NULL_HANDLE;
                                if (self_rtt_mem_ != VK_NULL_HANDLE) { vkFreeMemory(device_, self_rtt_mem_, nullptr); self_rtt_mem_ = VK_NULL_HANDLE; }
                                self_rtt_w_ = self_rtt_h_ = 0u;
                                self_rtt_img_initialized_ = false;
                                invalidate_self_rtt();
                                if (!ensure_frame_recording()) return fallback_tex_slot_;
                            }
                            VkImageCreateInfo sici{};
                            sici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                            sici.imageType = VK_IMAGE_TYPE_2D;
                            sici.format = VK_FORMAT_R8G8B8A8_UNORM;
                            sici.extent = {fb.hd_width, fb.hd_height, 1u};
                            sici.mipLevels = 1u; sici.arrayLayers = 1u; sici.samples = VK_SAMPLE_COUNT_1_BIT;
                            sici.tiling = VK_IMAGE_TILING_OPTIMAL;
                            sici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                            sici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                            sici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                            if (vkCreateImage(device_, &sici, nullptr, &self_rtt_img_) == VK_SUCCESS) {
                                VkMemoryRequirements sreq{};
                                vkGetImageMemoryRequirements(device_, self_rtt_img_, &sreq);
                                VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sreq.size,
                                                          find_memory_type(sreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                                if (vkAllocateMemory(device_, &smai, nullptr, &self_rtt_mem_) == VK_SUCCESS) {
                                    vkBindImageMemory(device_, self_rtt_img_, self_rtt_mem_, 0);
                                    VkImageViewCreateInfo sivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, self_rtt_img_,
                                                                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {},
                                                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
                                    if (vkCreateImageView(device_, &sivci, nullptr, &self_rtt_view_) == VK_SUCCESS) {
                                        const uint32_t sslot = bindless_.allocate_texture_slot();
                                        if (sslot != VkBindlessTable::kInvalidSlot) {
                                            self_rtt_slot_ = sslot;
                                            if (self_rtt_slot_ < slot_hd_meta_.size()) {
                                                slot_hd_meta_[self_rtt_slot_] = SlotHdMeta{};
                                            }
                                            if (self_rtt_slot_ < slot_rtt_fbp_.size()) {
                                                slot_rtt_fbp_[self_rtt_slot_] = UINT32_MAX;
                                            }
                                            bindless_.update_texture_view(self_rtt_slot_, self_rtt_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                                            self_rtt_w_ = fb.hd_width; self_rtt_h_ = fb.hd_height;
                                            self_rtt_img_initialized_ = false;
                                            invalidate_self_rtt();
                                        }
                                    }
                                }
                            }
                        }
                        if (self_rtt_img_ != VK_NULL_HANDLE && self_rtt_slot_ != 0u) {
                            // Adia a decisao de SelfRttCopy para submit_indexed(), onde o UV bbox exato do draw e conhecido
                            slot_min_alpha_[self_rtt_slot_] = 0u;
                            slot_max_alpha_[self_rtt_slot_] = 255u;
                            slot_hd_meta_[self_rtt_slot_]   = SlotHdMeta{};
                            out_is_rtt = true;
                            ++telemetry_.rtt_hits;
                            return self_rtt_slot_;
                        }
                    }
                    if (fb.sampled_gen != fb.write_gen || fb.cpu_needs_rtt_prep) {
                        if (!pending_twopass_.empty() && twopass_fb_key_ == fk) {
                            flush_pending_twopass();
                        }
                        BodyOp op{};
                        op.kind   = BodyOp::Kind::PrepareRtt;
                        op.fb_key = fk;
                        body_ops_.push_back(op);
                        fb.sampled_gen        = fb.write_gen;
                        fb.cpu_needs_rtt_prep = false;
                    }
                }
                slot_min_alpha_[fb.bindless_tex_id] = 0u;
                slot_max_alpha_[fb.bindless_tex_id] = 255u;
                slot_hd_meta_[fb.bindless_tex_id]   = SlotHdMeta{};
                out_is_rtt = true;
                ++telemetry_.rtt_hits;
                return fb.bindless_tex_id;
            }
        }
    }

    if (unswizzle_clut_pipe_ == VK_NULL_HANDLE) return fallback_tex_slot_;

    const uint32_t w = std::clamp(width, 1u, 1024u);
    const uint32_t h = std::clamp(height, 1u, 1024u);
    const BindlessTextureKey key{tbp0, tbw, psm, cbp, cpsm, csm, csa, w, h, tex_aem_ta};

    auto it = tex_cache_.find(key);

    // 1b) HD Texture Replacement & Optional Unique-Key Guest Texture Dumping (ps2t-v1-xxh3-64)
    const bool hd_enabled   = allow_hd && hd_tex_mgr_ && hd_tex_mgr_->has_pack();
    const bool dump_enabled = !texture_dump_dir_.empty();
    if ((hd_enabled || dump_enabled) && !vram_cpu_mirror_.empty()) {
        if (it == tex_cache_.end()) {
            if (tex_cache_.size() >= kMaxCachedTextures * 2u) {
                for (auto prune_it = tex_cache_.begin(); prune_it != tex_cache_.end(); ) {
                    if (prune_it->second.versions.empty()) prune_it = tex_cache_.erase(prune_it);
                    else ++prune_it;
                }
            }
            it = tex_cache_.emplace(key, CachedTextureGroup{}).first;
        }
        auto& hkc = it->second.hd_key;
        if (!hkc.valid || !is_pages_fresh(hkc.pages, hkc.content_gen, hkc.checked_gen)) {
            hkc.pages         = compute_texture_pages(tbp0, tbw, psm, cbp, cpsm, csm, w, h);
            hkc.canonical_key = compute_canonical_texture_key_from_vram(
                vram_cpu_mirror_.data(), vram_cpu_mirror_.size(),
                tbp0, tbw, psm, cbp, cpsm, csm, csa, w, h);
            hkc.content_gen   = vram_generation_;
            hkc.checked_gen   = vram_generation_;
            hkc.valid         = true;
        }
        if (dump_enabled && hkc.canonical_key != 0u) {
            dump_guest_texture_if_needed(hkc.canonical_key, tbp0, tbw, psm, cbp, cpsm, csm, csa, w, h);
        }
        if (hd_enabled && hkc.canonical_key != 0u) {
            const HdResidentTexture* hd = hd_tex_mgr_->resolve_or_request(hkc.canonical_key, frame_counter_);
            telemetry_.hd_tex_uploads = hd_tex_mgr_->total_uploads();
            if (hd_tex_mgr_->has_pending_uploads()) {
                if (!ensure_frame_recording() && hd != nullptr) {
                    return fallback_tex_slot_;
                }
            }
            if (hd != nullptr && hd->slot < slot_hd_meta_.size()) {
                SlotHdMeta hm{};
                hm.is_hd     = 1u;
                hm.alpha_ps2 = (hd->alpha_mode == HdAlphaMode::Ps2_128) ? 1u : 0u;
                hm.mip_count = static_cast<uint8_t>(std::min<uint32_t>(hd->mip_count, 255u));
                const uint8_t ta0 = static_cast<uint8_t>(tex_aem_ta & 0xFFu);
                const bool    aem = ((tex_aem_ta >> 16u) & 1u) != 0u;
                if (psm_m == 0x01u && !aem && ta0 != 0x80u && hd->alpha_mode == HdAlphaMode::Ps2_128) {
                    hm.has_texa_ovr = 1u;
                    hm.texa_scale   = ta0;
                }
                slot_hd_meta_[hd->slot]   = hm;
                slot_min_alpha_[hd->slot] = hd->min_ps2_alpha;
                slot_max_alpha_[hd->slot] = hd->max_ps2_alpha;
                slot_rtt_fbp_[hd->slot]   = UINT32_MAX;
                ++telemetry_.hd_tex_hits;
                return hd->slot;
            }
        }
    }

    if (it != tex_cache_.end()) {
        // 1) Procura versao ja atualizada (nenhuma pagina de textura/CLUT mudou desde content_gen)
        for (auto& ct : it->second.versions) {
            if (is_texture_fresh(ct)) {
                ct.used_in_segment = current_segment_id_;
                ct.last_frame      = frame_counter_;
                ++telemetry_.tex_cache_hits;
                return ct.slot;
            }
        }
    }

    const PageMask tex_pages = compute_texture_pages(tbp0, tbw, psm, cbp, cpsm, csm, w, h);

    auto queue_unswizzle = [&](CachedTexture& ct) {
        if (!ensure_frame_recording()) return;
        PreambleOp op{};
        op.kind          = PreambleOp::Kind::UnswizzleTex;
        op.dst_undefined = !ct.initialized;
        op.read_pages    = tex_pages;
        op.dst_img       = ct.img;
        op.unswz_set     = ct.unswz_set;
        op.tbp0          = tbp0;
        op.tbw           = tbw;
        op.psm           = psm;
        op.cbp           = cbp;
        op.cpsm          = cpsm;
        op.csm           = csm;
        op.csa           = csa;
        op.tex_aem_ta    = tex_aem_ta;
        op.w             = w;
        op.h             = h;
        preamble_ops_.push_back(op);
        ct.pages           = tex_pages;
        ct.content_gen     = vram_generation_;
        ct.checked_gen     = vram_generation_;
        ct.used_in_segment = current_segment_id_;
        ct.last_frame      = frame_counter_;
        ct.initialized     = true;
        if (ct.slot < slot_hd_meta_.size()) slot_hd_meta_[ct.slot] = SlotHdMeta{};
        compute_texture_alpha_range(tbp0, tbw, psm, cbp, cpsm, csm, csa, tex_aem_ta, w, h,
                                    slot_min_alpha_[ct.slot], slot_max_alpha_[ct.slot]);
    };

    if (it != tex_cache_.end()) {
        auto& versions = it->second.versions;
        // 2) VRAM mudou: reaproveita versao ociosa (nao lida por nenhum draw do segmento aberto)
        for (auto& ct : versions) {
            if (ct.used_in_segment != current_segment_id_) {
                queue_unswizzle(ct);
                ++telemetry_.tex_cache_misses;
                return ct.slot;
            }
        }
        // 3) Sobrescrita mid-segment (ex.: CLUT no mesmo CBP): aloca nova versao bindless para nao quebrar RenderPass!
        const std::size_t max_versions = (static_cast<uint64_t>(w) * h <= 256u * 256u) ? 64u : 8u;
        if (versions.size() < max_versions && total_cached_textures_ < kMaxCachedTextures) {
            CachedTexture ct{};
            if (create_cached_texture(w, h, tex_pages, ct)) {
                queue_unswizzle(ct);
                const uint32_t out_slot = ct.slot;
                versions.push_back(ct);
                ++telemetry_.tex_cache_misses;
                return out_slot;
            }
        }
        // 4) Valvula de seguranca: fecha segmento atual e reaproveita a versao 0
        if (!versions.empty()) {
            (void)flush_segment();
            queue_unswizzle(versions[0]);
            ++telemetry_.tex_cache_misses;
            return versions[0].slot;
        }
    }

    if (total_cached_textures_ >= kMaxCachedTextures) {
        flush_and_submit_open_slot(true);
        destroy_tex_cache(false);
    }

    if (!ensure_frame_recording()) return fallback_tex_slot_;

    CachedTexture ct{};
    if (!create_cached_texture(w, h, tex_pages, ct)) return fallback_tex_slot_;
    queue_unswizzle(ct);
    const uint32_t out_slot = ct.slot;
    tex_cache_[key].versions.push_back(ct);
    ++telemetry_.tex_cache_misses;
    return out_slot;
}

void VkGsRenderer::submit_indexed(
    const GsContextRegs& regs, uint32_t first_vtx, uint32_t first_idx, uint32_t idx_count,
    uint32_t min_vertex_alpha, uint32_t max_vertex_alpha,
    float xyoff_x, float xyoff_y, uint32_t tex_id, uint32_t sampler_id, uint32_t recomp_tag,
    uint32_t tex_w, uint32_t tex_h,
    const DirtyRect* dest_rect_1x, const DirtyRect* sample_rect_1x,
    bool is_tiled_sprite, float tile_dx, float tile_dy, float tile_w, float tile_h,
    const DirtyRect* kill_color_1x, const DirtyRect* kill_z_1x)
{
    const SlotHdMeta hm = (regs.tme && tex_id < slot_hd_meta_.size()) ? slot_hd_meta_[tex_id] : SlotHdMeta{};
    uint32_t c_min = min_vertex_alpha;
    uint32_t c_max = max_vertex_alpha;
    if (regs.tme && regs.tcc) {
        uint32_t t_min = (tex_id < slot_min_alpha_.size()) ? slot_min_alpha_[tex_id] : 0u;
        uint32_t t_max = (tex_id < slot_max_alpha_.size()) ? slot_max_alpha_[tex_id] : 255u;
        if (hm.is_hd != 0u && hm.has_texa_ovr != 0u) {
            t_min = std::min((t_min * hm.texa_scale) >> 7u, 255u);
            t_max = std::min((t_max * hm.texa_scale) >> 7u, 255u);
        }
        if (regs.tfx == 0u) {
            c_min = std::min((t_min * min_vertex_alpha) >> 7, 255u);
            c_max = std::min((t_max * max_vertex_alpha) >> 7, 255u);
        } else if (regs.tfx == 1u || regs.tfx == 3u) {
            c_min = t_min;
            c_max = t_max;
        } else {
            c_min = std::min(min_vertex_alpha + t_min, 255u);
            c_max = std::min(max_vertex_alpha + t_max, 255u);
        }
    }

    const bool z_sync_ready = (active_zb_ != nullptr) ? (active_zb_->z_sync_set != VK_NULL_HANDLE)
                                                      : (z_sync_set_ != VK_NULL_HANDLE);
    const FastRopPlan plan = (cfg_.enable_fast_rop && z_sync_ready)
                                 ? plan_hardware_rop_fast_path(regs, active_zpsm_, dual_src_blend_supported_,
                                                               static_cast<uint8_t>(c_min),
                                                               static_cast<uint8_t>(c_max))
                                 : FastRopPlan{};
    if (plan.supported && plan.pass_count == 0u) {
        if (first_idx + idx_count == assembler_.indices.size()) {
            assembler_.indices.resize(first_idx);
            if (first_vtx <= assembler_.vertices.size()) {
                assembler_.vertices.resize(first_vtx);
            }
        }
        return; // Draw provadamente no-op (ex.: ATE=NEVER com AFAIL=KEEP ou FBMSK=0xFFFFFFFF com ZMSK=1)
    }

    const uint32_t vtx_count = (first_vtx <= assembler_.vertices.size())
                                   ? static_cast<uint32_t>(assembler_.vertices.size() - first_vtx)
                                   : 0u;
    const bool is_twopass = plan.supported && (plan.pass_count == 2u);
    const uint32_t fb_w_1x = active_fb_ ? active_fb_->width_1x : active_fb_w_1x_;
    const uint32_t fb_h_1x = active_fb_ ? active_fb_->height_1x : active_fb_h_1x_;
    DirtyRect twopass_drect{};
    if (is_twopass && fb_w_1x > 0u && fb_h_1x > 0u) {
        twopass_drect = (dest_rect_1x != nullptr)
                            ? *dest_rect_1x
                            : compute_prim_dest_rect_1x(assembler_.vertices.data() + first_vtx, vtx_count, regs,
                                                        xyoff_x, xyoff_y, recomp_tag, cfg_.widescreen_aspect,
                                                        fb_w_1x, fb_h_1x);
        if (twopass_drect.empty()) {
            if (first_idx + idx_count == assembler_.indices.size()) {
                assembler_.indices.resize(first_idx);
                if (first_vtx <= assembler_.vertices.size()) {
                    assembler_.vertices.resize(first_vtx);
                }
            }
            return;
        }
    }

    const uint32_t effective_sampler =
        (hm.is_hd != 0u && hm.mip_count > 1u) ? ((sampler_id & 3u) | 4u) : (sampler_id & 3u);
    GsPrimitiveState st = regs.to_primitive_state(
        xyoff_x, xyoff_y, active_fb_w_1x_, active_fb_h_1x_, tex_w, tex_h, tex_id, effective_sampler, recomp_tag);
    if (hm.is_hd != 0u) {
        st.gs_flags |= kGsFlagHdTexture;
        if (hm.alpha_ps2 != 0u) {
            st.gs_flags |= kGsFlagHdAlphaPs2_128;
        }
        if (hm.has_texa_ovr != 0u) {
            st.gs_flags |= kGsFlagHdTexaScale | (static_cast<uint32_t>(hm.texa_scale) << 16u);
        }
    }
    // Snapshot Self-RTT sob demanda:
    // - 1 copia inicial quando invalido ou mudou de FB.
    // - Sequencia contigua de SPRITEs 1:1 disjuntos com mesmo estado e deslocamento |d| < 0.5*tile (ex.: blur 32x32 do GS)
    //   compartilha o snapshot pre-passe (1 copia por passe em vez de 1 por tile).
    // - Fora disso, so copia a sub-regiao suja se o UV bbox interceptar pixels realmente escritos no bitmap 1-bit.
    const bool is_self_rtt = regs.tme && active_fb_ != nullptr && self_rtt_slot_ != 0u &&
                             tex_id == self_rtt_slot_ && self_rtt_img_ != VK_NULL_HANDLE;
    const bool is_blur_tile = is_self_rtt && is_tiled_sprite && tile_w >= 4.0f && tile_h >= 4.0f &&
                              std::fabs(tile_dx) < 0.5f * tile_w && std::fabs(tile_dy) < 0.5f * tile_h;
    if (is_self_rtt) {
        const bool same_fb = self_rtt_valid_ && (self_rtt_fb_key_ == active_fb_key_) &&
                             (self_rtt_w_ == active_fb_->hd_width) && (self_rtt_h_ == active_fb_->hd_height);
        if (!same_fb) {
            flush_pending_twopass();
            BodyOp sop{};
            sop.kind        = BodyOp::Kind::SelfRttCopy;
            sop.fb_key      = active_fb_key_;
            sop.rov_sc_full = true;
            body_ops_.push_back(sop);
            active_fb_->cpu_needs_rtt_prep = true;
            self_rtt_valid_                = true;
            self_rtt_fb_key_               = active_fb_key_;
            self_rtt_dirty_1x_.reset();
            reset_dirty_bits(self_rtt_dirty_bits_, self_rtt_bits_w_, self_rtt_bits_h_,
                             active_fb_->width_1x, active_fb_->height_1x);
            self_rtt_pass_active_ = is_blur_tile;
            if (is_blur_tile) {
                self_rtt_pass_dx_    = tile_dx;
                self_rtt_pass_dy_    = tile_dy;
                self_rtt_pass_state_ = st;
            }
        } else {
            const DirtyRect drect = (dest_rect_1x != nullptr)
                                        ? *dest_rect_1x
                                        : DirtyRect{0u, 0u, active_fb_->width_1x, active_fb_->height_1x};
            const bool dest_disjoint = !test_dirty_bits_overlap(
                self_rtt_dirty_bits_, self_rtt_bits_w_, self_rtt_bits_h_, drect, self_rtt_dirty_1x_);
            const bool same_tiled_pass =
                self_rtt_pass_active_ && is_blur_tile && dest_disjoint &&
                (st == self_rtt_pass_state_) &&
                std::fabs(tile_dx - self_rtt_pass_dx_) <= 0.0625f &&
                std::fabs(tile_dy - self_rtt_pass_dy_) <= 0.0625f;
            if (!same_tiled_pass) {
                if (!self_rtt_dirty_1x_.empty()) {
                    const DirtyRect srect = (sample_rect_1x != nullptr)
                                                ? *sample_rect_1x
                                                : DirtyRect{0u, 0u, active_fb_->width_1x, active_fb_->height_1x};
                    if (test_dirty_bits_overlap(self_rtt_dirty_bits_, self_rtt_bits_w_, self_rtt_bits_h_,
                                                srect, self_rtt_dirty_1x_)) {
                        flush_pending_twopass();
                        BodyOp sop{};
                        sop.kind        = BodyOp::Kind::SelfRttCopy;
                        sop.fb_key      = active_fb_key_;
                        sop.rov_sc_full = false;
                        sop.rov_sc_1x   = self_rtt_dirty_1x_;
                        body_ops_.push_back(sop);
                        active_fb_->cpu_needs_rtt_prep = true;
                        clear_dirty_bits_rect(self_rtt_dirty_bits_, self_rtt_bits_w_, self_rtt_bits_h_, self_rtt_dirty_1x_);
                        self_rtt_dirty_1x_.reset();
                    }
                }
                self_rtt_pass_active_ = is_blur_tile && self_rtt_dirty_1x_.empty();
                if (self_rtt_pass_active_) {
                    self_rtt_pass_dx_    = tile_dx;
                    self_rtt_pass_dy_    = tile_dy;
                    self_rtt_pass_state_ = st;
                }
            }
        }
    } else if (active_fb_ != nullptr && self_rtt_valid_ && self_rtt_fb_key_ == active_fb_key_ &&
               regs.fb_mask != 0xFFFFFFFFu) {
        self_rtt_pass_active_ = false;
    }
    const bool needs_interlock = !plan.supported && interlock_supported_;
    const bool writes_color = plan.supported
                                  ? ((plan.pass[0].key.write_mask != 3u) ||
                                     (plan.pass_count > 1u && plan.pass[1].key.write_mask != 3u))
                                  : (regs.fb_mask != 0xFFFFFFFFu);
    if (active_fb_ != nullptr) {
        // Draw Fast-Path Z-only (fb_mask == 0xFFFFFFFF) ainda transiciona color_layout -> COLOR_ATTACHMENT_OPTIMAL
        active_fb_->cpu_needs_rtt_prep = true;
        if (writes_color) {
            const DirtyRect drect = (dest_rect_1x != nullptr)
                                        ? *dest_rect_1x
                                        : DirtyRect{0u, 0u, active_fb_->width_1x, active_fb_->height_1x};
            if (!drect.empty()) {
                ++active_fb_->write_gen;
                if (self_rtt_valid_ && self_rtt_fb_key_ == active_fb_key_) {
                    if (drect.x0 == 0u && drect.y0 == 0u &&
                        drect.x1 >= active_fb_->width_1x && drect.y1 >= active_fb_->height_1x) {
                        invalidate_self_rtt();
                    } else {
                        self_rtt_dirty_1x_.unite(drect);
                        mark_dirty_bits_rect(self_rtt_dirty_bits_, self_rtt_bits_w_, self_rtt_bits_h_, drect);
                    }
                }
            }
        }
    }

    const uint32_t rtt_src_fbp = (regs.tme && !is_self_rtt && tex_id < slot_rtt_fbp_.size())
                                     ? slot_rtt_fbp_[tex_id]
                                     : UINT32_MAX;
    const bool reads_dst_color = regs.abe_enabled || regs.date_enabled || regs.pabe_enabled;
    const bool reads_dst_z     = regs.zte_enabled && (regs.ztst != 1u);
    const bool is_pure_kill    = (kill_color_1x != nullptr || kill_z_1x != nullptr) &&
                                 !reads_dst_color && !reads_dst_z && !is_self_rtt &&
                                 (rtt_src_fbp == UINT32_MAX);

    auto emit_draw_pass = [&](bool is_rov, const FastDrawState& fds, bool wz, const GsPrimitiveState& pst, bool wc) {
        const uint32_t state_idx = intern_state(pst);
        DrawAccessInfo acc{};
        acc.writes_color    = wc;
        acc.reads_dst_color = reads_dst_color;
        acc.reads_dst_z     = reads_dst_z;
        acc.reads_self_rtt  = is_self_rtt;
        acc.is_pure_kill    = is_pure_kill;
        acc.rtt_src_fbp     = rtt_src_fbp;
        acc.color_kill_1x   = wc ? kill_color_1x : nullptr;
        acc.z_kill_1x       = wz ? kill_z_1x : nullptr;
        acc.fb_w_1x         = fb_w_1x;
        acc.fb_h_1x         = fb_h_1x;
        emit_body_draw(active_fb_key_, active_zb_key_, is_rov, fds, wz, first_idx, idx_count, state_idx,
                       is_rov ? &regs.clamp_region[2] : nullptr, acc);
    };

    if (is_twopass && fb_w_1x > 0u && fb_h_1x > 0u) {
        const bool z_never = regs.zte_enabled && (regs.ztst == 0u);
        auto build_pass = [&](uint8_t pi, FastDrawState& out_fds, bool& out_wz, uint32_t& out_sidx) {
            const FastRopPass& pp = plan.pass[pi];
            out_fds               = FastDrawState{};
            out_fds.pipe_key      = pp.key;
            out_fds.depth_write   = pp.write_z;
            out_fds.depth_test    = reads_dst_z || pp.write_z;
            out_fds.depth_op      = regs.zte_enabled ? (regs.ztst & 3u) : 1u;
            out_fds.scissor_x     = regs.clamp_region[2];
            out_fds.scissor_y     = regs.clamp_region[3];
            out_wz                = pp.write_z && !z_never;
            GsPrimitiveState pst  = st;
            pst.test_reg          = (pst.test_reg & ~0x0Fu) |
                                    (pp.ate_enabled ? 1u : 0u) |
                                    (static_cast<uint32_t>(pp.atst & 7u) << 1);
            out_sidx              = intern_state(pst);
        };
        FastDrawState fds0{}, fds1{};
        bool wz0 = false, wz1 = false;
        uint32_t sidx0 = 0u, sidx1 = 0u;
        build_pass(0u, fds0, wz0, sidx0);
        build_pass(1u, fds1, wz1, sidx1);

        PendingTwoPassPrim item{};
        item.first_idx      = first_idx;
        item.idx_count      = idx_count;
        item.state_idx0     = sidx0;
        item.state_idx1     = sidx1;
        item.rtt_src_fbp    = rtt_src_fbp;
        item.reads_self_rtt = is_self_rtt;
        item.drect          = twopass_drect;

        const float half_w = 0.5f / st.rt_inv_size[0];
        auto xform_vtx = [&](const GsVertexHighRes& v, float& ox, float& oy) noexcept {
            float x = v.pos_xy[0] - xyoff_x;
            const float y = v.pos_xy[1] - xyoff_y;
            if (recomp_tag == 2u) x = (x - half_w) * cfg_.widescreen_aspect + half_w;
            ox = x;
            oy = y;
        };
        if (vtx_count == 3u && idx_count == 3u) {
            item.tri_count = 1u;
            for (int k = 0; k < 3; ++k) {
                xform_vtx(assembler_.vertices[first_vtx + static_cast<uint32_t>(k)],
                          item.tris[0].x[k], item.tris[0].y[k]);
            }
        } else if (vtx_count == 4u && idx_count == 6u) {
            item.tri_count = 2u;
            float px[4]{}, py[4]{};
            for (int k = 0; k < 4; ++k) {
                xform_vtx(assembler_.vertices[first_vtx + static_cast<uint32_t>(k)], px[k], py[k]);
            }
            constexpr int qidx[2][3]{{0, 1, 2}, {2, 1, 3}};
            for (int t = 0; t < 2; ++t) {
                for (int k = 0; k < 3; ++k) {
                    item.tris[t].x[k] = px[qidx[t][k]];
                    item.tris[t].y[k] = py[qidx[t][k]];
                }
            }
        }

        if (!pending_twopass_.empty()) {
            const bool compat = (twopass_fb_key_ == active_fb_key_) &&
                                (twopass_zb_key_ == active_zb_key_) &&
                                (twopass_fds0_ == fds0) &&
                                (twopass_fds1_ == fds1) &&
                                (twopass_wz0_ == wz0) &&
                                (twopass_wz1_ == wz1) &&
                                (twopass_reads_dst_color_ == reads_dst_color) &&
                                (twopass_reads_dst_z_ == reads_dst_z) &&
                                (pending_twopass_.size() < kMaxPendingTwoPass);
            if (!compat) {
                flush_pending_twopass();
            } else if (test_dirty_bits_overlap(twopass_dirty_bits_, twopass_bits_w_, twopass_bits_h_,
                                               twopass_drect, twopass_dirty_1x_)) {
                bool conflict = (item.tri_count == 0u);
                if (!conflict) {
                    for (const auto& e : pending_twopass_) {
                        if (!e.drect.overlaps(twopass_drect)) continue;
                        if (e.tri_count == 0u) { conflict = true; break; }
                        const auto& es = states_[e.state_idx0];
                        const bool same_xform = (es.xyoffset[0] == st.xyoffset[0]) &&
                                                (es.xyoffset[1] == st.xyoffset[1]) &&
                                                (es.recomp_tag == st.recomp_tag);
                        for (uint8_t i = 0u; i < e.tri_count && !conflict; ++i) {
                            for (uint8_t j = 0u; j < item.tri_count; ++j) {
                                if (!triangles_guaranteed_raster_disjoint(e.tris[i], item.tris[j], same_xform)) {
                                    conflict = true;
                                    break;
                                }
                            }
                        }
                        if (conflict) break;
                    }
                }
                if (conflict) {
                    flush_pending_twopass();
                }
            }
        }

        if (pending_twopass_.empty()) {
            const uint32_t need_bw = (fb_w_1x + 63u) >> 6u;
            if (twopass_bits_w_ != need_bw || twopass_bits_h_ != fb_h_1x) {
                reset_dirty_bits(twopass_dirty_bits_, twopass_bits_w_, twopass_bits_h_, fb_w_1x, fb_h_1x);
            }
            twopass_fb_key_ = active_fb_key_;
            twopass_zb_key_ = active_zb_key_;
            twopass_fds0_   = fds0;
            twopass_fds1_   = fds1;
            twopass_wz0_             = wz0;
            twopass_wz1_             = wz1;
            twopass_reads_dst_color_ = reads_dst_color;
            twopass_reads_dst_z_     = reads_dst_z;
        }
        twopass_dirty_1x_.unite(twopass_drect);
        mark_dirty_bits_rect(twopass_dirty_bits_, twopass_bits_w_, twopass_bits_h_, twopass_drect);
        pending_twopass_.push_back(item);
        return;
    }

    flush_pending_twopass();

    if (plan.supported) {
        const bool z_never = regs.zte_enabled && (regs.ztst == 0u);
        for (uint8_t pi = 0u; pi < plan.pass_count; ++pi) {
            const FastRopPass& pp = plan.pass[pi];
            // No GS, ZTE=0 com !ZMSK ainda escreve Z; em Vulkan depthTestEnable=FALSE bloqueia escrita, entao usa ALWAYS.
            // Quando nao le Z (!ZTE || ZTST==ALWAYS) e nao escreve Z (ZMSK=1), desabilita depth_test/depth_write com ALWAYS.
            FastDrawState fds{};
            fds.pipe_key    = pp.key;
            fds.depth_write = pp.write_z;
            fds.depth_test  = reads_dst_z || pp.write_z;
            fds.depth_op    = regs.zte_enabled ? (regs.ztst & 3u) : 1u;
            fds.scissor_x   = regs.clamp_region[2];
            fds.scissor_y   = regs.clamp_region[3];
            GsPrimitiveState pst = st;
            pst.test_reg = (pst.test_reg & ~0x0Fu) |
                           (pp.ate_enabled ? 1u : 0u) |
                           (static_cast<uint32_t>(pp.atst & 7u) << 1);
            emit_draw_pass(false, fds, pp.write_z && !z_never, pst, pp.key.write_mask != 3u);
        }
        return;
    }

    FastDrawState fds{};
    fds.depth_op = regs.zte_enabled ? (regs.ztst & 3u) : 1u;
    if (!needs_interlock) {
        fds.depth_write = !regs.zmsk;
        fds.depth_test  = regs.zte_enabled ? true : !regs.zmsk;
        fds.scissor_x   = regs.clamp_region[2];
        fds.scissor_y   = regs.clamp_region[3];
    }
    const bool writes_z = !regs.zmsk && !(regs.ate_enabled && regs.atst == 0u && regs.afail != 2u) &&
                          !(regs.zte_enabled && regs.ztst == 0u);
    emit_draw_pass(needs_interlock, fds, writes_z, st, regs.fb_mask != 0xFFFFFFFFu);
}

void VkGsRenderer::submit_sprite(
    const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1,
    float xyoff_x, float xyoff_y, uint32_t tex_id, uint32_t sampler_id, uint32_t recomp_tag,
    uint32_t tex_w, uint32_t tex_h)
{
    if (pre_submit_hook_ != nullptr) {
        PreSubmitHook fn      = pre_submit_hook_;
        void*         user    = pre_submit_hook_user_;
        pre_submit_hook_      = nullptr;
        pre_submit_hook_user_ = nullptr;
        fn(user);
    }
    DirtyRect drect{}, srect{};
    const DirtyRect* dptr = nullptr;
    const DirtyRect* sptr = nullptr;
    bool is_tiled = false;
    float tdx = 0.0f, tdy = 0.0f, tw = 0.0f, th = 0.0f;
    if (active_fb_ != nullptr) {
        const bool is_self = regs.tme && self_rtt_slot_ != 0u && tex_id == self_rtt_slot_;
        const bool track_dirty = is_self || (self_rtt_valid_ && self_rtt_fb_key_ == active_fb_key_);
        if (track_dirty) {
            const GsVertexHighRes sv[2]{v0, v1};
            drect = compute_prim_dest_rect_1x(sv, 2u, regs, xyoff_x, xyoff_y, recomp_tag,
                                              cfg_.widescreen_aspect, active_fb_->width_1x, active_fb_->height_1x);
            if (drect.empty()) return;
            dptr = &drect;
            if (is_self) {
                srect = compute_prim_sample_rect_1x(sv, 2u, regs, sampler_id, cfg_.upscale_factor,
                                                    tex_w, tex_h, active_fb_->width_1x, active_fb_->height_1x);
                sptr = &srect;
                const bool uv0 = ((v0.fog_flags >> 9) & 1u) != 0u;
                const bool uv1 = ((v1.fog_flags >> 9) & 1u) != 0u;
                const float dx0 = v0.pos_xy[0] - xyoff_x, dy0 = v0.pos_xy[1] - xyoff_y;
                const float dx1 = v1.pos_xy[0] - xyoff_x, dy1 = v1.pos_xy[1] - xyoff_y;
                const float ffw = static_cast<float>(active_fb_->width_1x);
                const float ffh = static_cast<float>(active_fb_->height_1x);
                const float u0 = uv0 ? (v0.st[0] - 0.5f) : (v0.st[0] * ffw);
                const float u1 = uv1 ? (v1.st[0] - 0.5f) : (v1.st[0] * ffw);
                const float w0 = uv0 ? (v0.st[1] - 0.5f) : (v0.st[1] * ffh);
                const float w1 = uv1 ? (v1.st[1] - 0.5f) : (v1.st[1] * ffh);
                if (uv0 == uv1 && (uv0 || (v0.q == 1.0f && v1.q == 1.0f)) &&
                    recomp_tag != 2u &&
                    std::isfinite(dx0) && std::isfinite(dx1) && std::isfinite(u0) && std::isfinite(u1) &&
                    std::isfinite(dy0) && std::isfinite(dy1) && std::isfinite(w0) && std::isfinite(w1)) {
                    const float dw = dx1 - dx0, dh = dy1 - dy0;
                    const float sw = u1 - u0, sh = w1 - w0;
                    if (dw > 0.0f && dh > 0.0f &&
                        std::fabs(dw - sw) <= 0.0625f && std::fabs(dh - sh) <= 0.0625f) {
                        is_tiled = true;
                        tdx = dx0 - u0;
                        tdy = dy0 - w0;
                        tw  = dw;
                        th  = dh;
                    }
                }
            }
        }
    }
    ensure_tape_ring_space(4u, 6u, 2u, 2u);
    const uint32_t first_vtx = static_cast<uint32_t>(assembler_.vertices.size());
    const uint32_t first_idx = static_cast<uint32_t>(assembler_.indices.size());
    assembler_.append_sprite(v0, v1);
    const uint32_t idx_count = static_cast<uint32_t>(assembler_.indices.size()) - first_idx;
    const uint32_t va = (v1.rgba >> 24) & 0xFFu;
    DirtyRect kill_rect_1x{};
    bool can_kill_color = false;
    bool can_kill_z     = false;
    const uint32_t fb_w_1x = active_fb_ ? active_fb_->width_1x : cfg_.fb_width;
    const uint32_t fb_h_1x = active_fb_ ? active_fb_->height_1x : cfg_.fb_height;
    if (!regs.tme && !regs.date_enabled && recomp_tag != 2u &&
        fb_w_1x > 0u && fb_h_1x > 0u && fb_w_1x <= 1024u && fb_h_1x <= 1024u &&
        (!regs.zte_enabled || regs.ztst == 1u)) {
        const float x0f = std::min(v0.pos_xy[0], v1.pos_xy[0]) - xyoff_x;
        const float x1f = std::max(v0.pos_xy[0], v1.pos_xy[0]) - xyoff_x;
        const float y0f = std::min(v0.pos_xy[1], v1.pos_xy[1]) - xyoff_y;
        const float y1f = std::max(v0.pos_xy[1], v1.pos_xy[1]) - xyoff_y;
        if (std::isfinite(x0f) && std::isfinite(x1f) && std::isfinite(y0f) && std::isfinite(y1f) &&
            x1f > x0f && y1f > y0f) {
            const float ffw = static_cast<float>(fb_w_1x);
            const float ffh = static_cast<float>(fb_h_1x);
            uint32_t ix0 = static_cast<uint32_t>(std::clamp(std::ceil(x0f), 0.0f, ffw));
            uint32_t iy0 = static_cast<uint32_t>(std::clamp(std::ceil(y0f), 0.0f, ffh));
            uint32_t ix1 = static_cast<uint32_t>(std::clamp(std::floor(x1f), 0.0f, ffw));
            uint32_t iy1 = static_cast<uint32_t>(std::clamp(std::floor(y1f), 0.0f, ffh));
            if (regs.clamp_region[2] != 0u || regs.clamp_region[3] != 0u) {
                const uint32_t sx0 = regs.clamp_region[2] & 0x7FFu;
                const uint32_t sx1 = (regs.clamp_region[2] >> 16) & 0x7FFu;
                const uint32_t sy0 = regs.clamp_region[3] & 0x7FFu;
                const uint32_t sy1 = (regs.clamp_region[3] >> 16) & 0x7FFu;
                if (sx0 <= sx1 && sy0 <= sy1) {
                    ix0 = std::max(ix0, sx0);
                    iy0 = std::max(iy0, sy0);
                    ix1 = std::min(ix1, sx1 + 1u);
                    iy1 = std::min(iy1, sy1 + 1u);
                } else {
                    ix0 = ix1 = 0u;
                }
            }
            if (ix0 < ix1 && iy0 < iy1) {
                const uint8_t va8 = static_cast<uint8_t>(va);
                const bool ate_always_pass = !regs.ate_enabled ||
                                             (eval_ate_range(regs.atst, regs.aref, va8, va8) == AteRangeOutcome::AlwaysPass);
                const bool full_color_mask = (regs.fb_mask == 0u) ||
                                             (regs.fb_mask == 0xFF000000u && active_fb_psm_ == 0x01u);
                if (!regs.abe_enabled && !regs.pabe_enabled && full_color_mask &&
                    (ate_always_pass || regs.afail == 1u)) {
                    can_kill_color = true;
                }
                if (!regs.zmsk && (ate_always_pass || regs.afail == 2u)) {
                    can_kill_z = true;
                }
                if (can_kill_color || can_kill_z) {
                    kill_rect_1x = DirtyRect{ix0, iy0, ix1, iy1};
                }
            }
        }
    }
    submit_indexed(regs, first_vtx, first_idx, idx_count, va, va,
                   xyoff_x, xyoff_y, tex_id, sampler_id, recomp_tag, tex_w, tex_h,
                   dptr, sptr, is_tiled, tdx, tdy, tw, th,
                   can_kill_color ? &kill_rect_1x : nullptr,
                   can_kill_z ? &kill_rect_1x : nullptr);
}

void VkGsRenderer::submit_triangle(
    const GsContextRegs& regs, const GsVertexHighRes& v0, const GsVertexHighRes& v1, const GsVertexHighRes& v2,
    float xyoff_x, float xyoff_y, uint32_t tex_id, uint32_t sampler_id, uint32_t recomp_tag,
    uint32_t tex_w, uint32_t tex_h)
{
    if (pre_submit_hook_ != nullptr) {
        PreSubmitHook fn      = pre_submit_hook_;
        void*         user    = pre_submit_hook_user_;
        pre_submit_hook_      = nullptr;
        pre_submit_hook_user_ = nullptr;
        fn(user);
    }
    DirtyRect drect{}, srect{};
    const DirtyRect* dptr = nullptr;
    const DirtyRect* sptr = nullptr;
    if (active_fb_ != nullptr) {
        const bool is_self = regs.tme && self_rtt_slot_ != 0u && tex_id == self_rtt_slot_;
        const bool track_dirty = is_self || (self_rtt_valid_ && self_rtt_fb_key_ == active_fb_key_);
        if (track_dirty) {
            const GsVertexHighRes tv[3]{v0, v1, v2};
            drect = compute_prim_dest_rect_1x(tv, 3u, regs, xyoff_x, xyoff_y, recomp_tag,
                                              cfg_.widescreen_aspect, active_fb_->width_1x, active_fb_->height_1x);
            if (drect.empty()) return;
            dptr = &drect;
            if (is_self) {
                srect = compute_prim_sample_rect_1x(tv, 3u, regs, sampler_id, cfg_.upscale_factor,
                                                    tex_w, tex_h, active_fb_->width_1x, active_fb_->height_1x);
                sptr = &srect;
            }
        }
    }
    ensure_tape_ring_space(3u, 3u, 2u, 2u);
    const uint32_t first_vtx = static_cast<uint32_t>(assembler_.vertices.size());
    const uint32_t first_idx = static_cast<uint32_t>(assembler_.indices.size());
    assembler_.append_triangle(v0, v1, v2);
    const uint32_t idx_count = static_cast<uint32_t>(assembler_.indices.size()) - first_idx;
    const uint32_t a0 = (v0.rgba >> 24) & 0xFFu;
    const uint32_t a1 = (v1.rgba >> 24) & 0xFFu;
    const uint32_t a2 = (v2.rgba >> 24) & 0xFFu;
    const uint32_t min_va = std::min({a0, a1, a2});
    const uint32_t max_va = std::max({a0, a1, a2});
    submit_indexed(regs, first_vtx, first_idx, idx_count, min_va, max_va,
                   xyoff_x, xyoff_y, tex_id, sampler_id, recomp_tag, tex_w, tex_h, dptr, sptr);
}

bool VkGsRenderer::record_segment(VkCommandBuffer cmd, FrameSlot* slot) noexcept {
    flush_pending_twopass();
    if (tape_empty()) return true;
    prune_overwritten_body_ops();

    // 0) Upload pendente de texturas HD (BC7/RGBA8 + mips) antes de qualquer draw do segmento
    if (hd_tex_mgr_ && hd_tex_mgr_->has_pending_uploads()) {
        hd_tex_mgr_->record_pending_uploads(cmd);
        telemetry_.hd_tex_uploads = hd_tex_mgr_->total_uploads();
    }

    // 1) Bloco Compute Preamble: todos os uploads TRXDIR=0, copias VRAM lineares e unswizzles antes de qualquer RenderPass!
    if (!preamble_ops_.empty()) {
        pre_img_barriers_.clear();
        post_img_barriers_.clear();
        for (const auto& op : preamble_ops_) {
            if (op.kind != PreambleOp::Kind::UnswizzleTex || op.dst_img == VK_NULL_HANDLE) continue;
            VkImageMemoryBarrier2 pre{};
            pre.sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            pre.srcStageMask     = op.dst_undefined ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
                                                    : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT);
            pre.srcAccessMask    = 0;
            pre.dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre.dstAccessMask    = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre.oldLayout        = op.dst_undefined ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            pre.newLayout        = VK_IMAGE_LAYOUT_GENERAL;
            pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre.image            = op.dst_img;
            pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            pre_img_barriers_.push_back(pre);

            VkImageMemoryBarrier2 post = pre;
            post.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post.dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            post.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
            post.oldLayout     = VK_IMAGE_LAYOUT_GENERAL;
            post.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post_img_barriers_.push_back(post);
        }

        // 1 barreira inicial cobrindo hazards cross-segment/frame em vram_ssbo_ + todas as transicoes -> GENERAL
        VkMemoryBarrier2 init_mb{};
        init_mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        init_mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
        init_mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        init_mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
        init_mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo pre_dep{};
        pre_dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        pre_dep.memoryBarrierCount      = 1u;
        pre_dep.pMemoryBarriers         = &init_mb;
        pre_dep.imageMemoryBarrierCount = static_cast<uint32_t>(pre_img_barriers_.size());
        pre_dep.pImageMemoryBarriers    = pre_img_barriers_.data();
        vkCmdPipelineBarrier2(cmd, &pre_dep);

        PageMask written_comp{}, written_copy{}, read_comp{}, read_copy{};
        VkPipeline bound_comp = VK_NULL_HANDLE;
        for (const auto& op : preamble_ops_) {
            const bool hazard = op.read_pages.overlaps(written_comp) || op.read_pages.overlaps(written_copy) ||
                                op.write_pages.overlaps(written_comp) || op.write_pages.overlaps(written_copy) ||
                                op.write_pages.overlaps(read_comp) || op.write_pages.overlaps(read_copy);
            if (hazard) {
                VkMemoryBarrier2 mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                if (written_comp.any() || read_comp.any()) mb.srcStageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                if (written_copy.any() || read_copy.any()) mb.srcStageMask |= VK_PIPELINE_STAGE_2_COPY_BIT;
                if (written_comp.any()) mb.srcAccessMask |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                if (written_copy.any()) mb.srcAccessMask |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                   VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1u, &mb, 0u, nullptr, 0u, nullptr};
                vkCmdPipelineBarrier2(cmd, &dep);
                written_comp.reset(); written_copy.reset();
                read_comp.reset();    read_copy.reset();
            }

            if (op.kind == PreambleOp::Kind::SwizzleUpload) {
                if (bound_comp != swizzle_upload_pipe_) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_upload_pipe_);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_pipe_layout_, 0u, 1u, &upload_set_, 0u, nullptr);
                    bound_comp = swizzle_upload_pipe_;
                }
                const SwizzleUploadPC pc{op.dbp, op.dbw, op.dpsm, op.dsax, op.dsay, op.rrw, op.rrh, op.src_word_ofs};
                vkCmdPushConstants(cmd, swizzle_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (op.rrw + 7u) / 8u, (op.rrh + 7u) / 8u, 1u);
                written_comp.unite(op.write_pages);
            } else if (op.kind == PreambleOp::Kind::VramCopyLinear) {
                const VkBufferCopy cp{op.src_byte_ofs, op.dst_byte_ofs, op.copy_bytes};
                vkCmdCopyBuffer(cmd, vram_ssbo_.buffer, vram_ssbo_.buffer, 1u, &cp);
                read_copy.unite(op.read_pages);
                written_copy.unite(op.write_pages);
            } else if (op.kind == PreambleOp::Kind::UnswizzleTex) {
                if (bound_comp != unswizzle_clut_pipe_) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unswizzle_clut_pipe_);
                    bound_comp = unswizzle_clut_pipe_;
                }
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unswizzle_pipe_layout_, 0u, 1u, &op.unswz_set, 0u, nullptr);
                const UnswizzlePC pc{op.tbp0, op.tbw, op.psm, op.cbp, op.cpsm, op.csm, op.csa, op.tex_aem_ta, op.w, op.h};
                vkCmdPushConstants(cmd, unswizzle_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (op.w + 7u) / 8u, (op.h + 7u) / 8u, 1u);
                read_comp.unite(op.read_pages);
            }
        }

        // 1 unica barreira COMPUTE_WRITE -> FRAGMENT_SHADER_READ para todas as texturas decodificadas do segmento
        if (!post_img_barriers_.empty()) {
            VkDependencyInfo post_dep{};
            post_dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            post_dep.imageMemoryBarrierCount = static_cast<uint32_t>(post_img_barriers_.size());
            post_dep.pImageMemoryBarriers    = post_img_barriers_.data();
            vkCmdPipelineBarrier2(cmd, &post_dep);
        }
    }

    if (body_ops_.empty()) {
        if (slot != nullptr) ++slot->frame_segments;
        else ++telemetry_.frame_segments;
        return true;
    }

    // 2) Upload unico dos ring buffers de geometria/estado/indireto para todo o segmento
    VkDeviceSize vb_ofs = 0u, ib_ofs = 0u, st_ofs = 0u, ind_ofs = 0u;
    const bool has_draws = !tape_cmds_.empty();
    if (has_draws) {
        const std::size_t vb_bytes  = assembler_.vertices.size() * sizeof(GsVertexHighRes);
        const std::size_t ib_bytes  = assembler_.indices.size() * sizeof(uint32_t);
        const std::size_t st_bytes  = states_.size() * sizeof(GsPrimitiveState);
        const std::size_t ind_bytes = tape_cmds_.size() * sizeof(VkDrawIndexedIndirectCommand);
        uint64_t total_tris = 0u;
        for (const auto& c : tape_cmds_) total_tris += c.indexCount / 3u;

        if (slot != nullptr) {
            const VkDeviceSize vb_half  = vb_ring_.size / kFramesInFlight;
            const VkDeviceSize ib_half  = ib_ring_.size / kFramesInFlight;
            const VkDeviceSize st_half  = state_bda_ring_.size / kFramesInFlight;
            const VkDeviceSize ind_half = indirect_ring_.size / kFramesInFlight;
            const VkDeviceSize vb_al    = (static_cast<VkDeviceSize>(vb_bytes) + 15u) & ~VkDeviceSize(15u);
            const VkDeviceSize ib_al    = (static_cast<VkDeviceSize>(ib_bytes) + 15u) & ~VkDeviceSize(15u);
            const VkDeviceSize st_al    = (static_cast<VkDeviceSize>(st_bytes) + 15u) & ~VkDeviceSize(15u);
            const VkDeviceSize ind_al   = (static_cast<VkDeviceSize>(ind_bytes) + 15u) & ~VkDeviceSize(15u);
            if (slot->vb_cursor + vb_al > vb_half || slot->ib_cursor + ib_al > ib_half ||
                slot->st_cursor + st_al > st_half || slot->ind_cursor + ind_al > ind_half) {
                return false;
            }
            vb_ofs  = static_cast<VkDeviceSize>(cur_frame_) * vb_half  + slot->vb_cursor;
            ib_ofs  = static_cast<VkDeviceSize>(cur_frame_) * ib_half  + slot->ib_cursor;
            st_ofs  = static_cast<VkDeviceSize>(cur_frame_) * st_half  + slot->st_cursor;
            ind_ofs = static_cast<VkDeviceSize>(cur_frame_) * ind_half + slot->ind_cursor;
            slot->vb_cursor   += vb_al;
            slot->ib_cursor   += ib_al;
            slot->st_cursor   += st_al;
            slot->ind_cursor  += ind_al;
            slot->frame_draws += total_tris;
            slot->frame_cmds  += tape_cmds_.size();
        } else {
            if (vb_bytes > vb_ring_.size || ib_bytes > ib_ring_.size ||
                st_bytes > state_bda_ring_.size || ind_bytes > indirect_ring_.size) {
                return false;
            }
        }
        std::memcpy(static_cast<uint8_t*>(vb_ring_.mapped) + vb_ofs, assembler_.vertices.data(), vb_bytes);
        std::memcpy(static_cast<uint8_t*>(ib_ring_.mapped) + ib_ofs, assembler_.indices.data(), ib_bytes);
        std::memcpy(static_cast<uint8_t*>(state_bda_ring_.mapped) + st_ofs, states_.data(), st_bytes);
        std::memcpy(static_cast<uint8_t*>(indirect_ring_.mapped) + ind_ofs, tape_cmds_.data(), ind_bytes);

        vkCmdBindVertexBuffers(cmd, 0u, 1u, &vb_ring_.buffer, &vb_ofs);
        vkCmdBindIndexBuffer(cmd, ib_ring_.buffer, ib_ofs, VK_INDEX_TYPE_UINT32);
    }

    // 3) Executa BodyOps mantendo vkCmdBeginRendering aberto enquanto (FB, ZB, Fast/ROV) nao mudar!
    const VkDescriptorSet bindless_set = bindless_.set();
    bool       rp_open   = false;
    VkImage    rp_c_img  = VK_NULL_HANDLE;
    VkImage    rp_z_img  = VK_NULL_HANDLE;
    bool       rp_is_rov = false;
    VkPipeline cur_pipe  = VK_NULL_HANDLE;
    bool       depth_set = false, cur_dt = false, cur_dw = false;
    uint8_t    cur_dop   = 0u;
    bool       sc_set    = false;
    uint32_t   cur_sx    = 0u, cur_sy = 0u;
    uint64_t   fast_draws = 0u, rov_draws = 0u, transitions = 0u, rp_count = 0u;
    uint64_t   self_rtt_copies = 0u, hd_copies = 0u;

    auto close_rp = [&]() noexcept {
        if (rp_open) {
            vkCmdEndRendering(cmd);
            rp_open   = false;
            cur_pipe  = VK_NULL_HANDLE;
            depth_set = false;
            sc_set    = false;
        }
    };

    for (std::size_t op_idx = 0u; op_idx < body_ops_.size(); ++op_idx) {
        const auto& op = body_ops_[op_idx];
        if (op.kind == BodyOp::Kind::ClearFb) {
            auto it = fb_cache_.find(op.fb_key);
            if (it == fb_cache_.end() || it->second.color_img == VK_NULL_HANDLE) continue;
            close_rp();
            auto& fb = it->second;
            VkClearColorValue cv{};
            cv.float32[0] = static_cast<float>(op.clear_rgba & 0xFFu) / 255.0f;
            cv.float32[1] = static_cast<float>((op.clear_rgba >> 8) & 0xFFu) / 255.0f;
            cv.float32[2] = static_cast<float>((op.clear_rgba >> 16) & 0xFFu) / 255.0f;
            cv.float32[3] = static_cast<float>((op.clear_rgba >> 24) & 0xFFu) / 255.0f;
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            ensure_color_layout(cmd, fb.color_img, fb.color_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
            vkCmdClearColorImage(cmd, fb.color_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1u, &rng);
            ensure_color_layout(cmd, fb.color_img, fb.color_layout, VK_IMAGE_LAYOUT_GENERAL, true);
            fb.dirty_for_sample = false;
            if (op.zb_key != UINT64_MAX) {
                fb.last_zb_key = op.zb_key;
            }
            fb.depth_written        = false;
            fb.saw_reversed_z_write = false;
            fb.last_reversed_z      = true;
            fb.presented_since_draw = false;
            continue;
        }
        if (op.kind == BodyOp::Kind::HdCopy) {
            auto sit = fb_cache_.find(op.fb_key);
            auto dit = fb_cache_.find(op.dst_fb_key);
            if (sit == fb_cache_.end() || dit == fb_cache_.end()) continue;
            auto& sfb = sit->second;
            auto& dfb = dit->second;
            if (sfb.color_img == VK_NULL_HANDLE || dfb.color_img == VK_NULL_HANDLE) continue;
            close_rp();
            const VkImageLayout src_l = (&sfb == &dfb) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            ensure_color_layout(cmd, sfb.color_img, sfb.color_layout, src_l, true);
            if (&sfb != &dfb) {
                ensure_color_layout(cmd, dfb.color_img, dfb.color_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
            }
            if (op.is_blit) {
                vkCmdBlitImage(cmd, sfb.color_img, sfb.color_layout, dfb.color_img, dfb.color_layout,
                               1u, &op.blit, VK_FILTER_LINEAR);
            } else if (op.copy_count > 0u) {
                vkCmdCopyImage(cmd, sfb.color_img, sfb.color_layout, dfb.color_img, dfb.color_layout,
                               op.copy_count, body_copies_.data() + op.copy_first);
                ++hd_copies;
            }
            ensure_color_layout(cmd, dfb.color_img, dfb.color_layout, VK_IMAGE_LAYOUT_GENERAL, true);
            dfb.dirty_for_sample = false;
            continue;
        }
        if (op.kind == BodyOp::Kind::SelfRttCopy) {
            auto it = fb_cache_.find(op.fb_key);
            if (it == fb_cache_.end() || self_rtt_img_ == VK_NULL_HANDLE) continue;
            auto& fb = it->second;
            const uint32_t max_w = std::min(fb.hd_width, self_rtt_w_);
            const uint32_t max_h = std::min(fb.hd_height, self_rtt_h_);
            if (max_w == 0u || max_h == 0u) continue;
            const bool is_full = op.rov_sc_full || !self_rtt_img_initialized_;
            uint32_t px0 = 0u, py0 = 0u, px1 = max_w, py1 = max_h;
            if (!is_full) {
                const float sc = std::max(cfg_.upscale_factor, 1.0f);
                px0 = std::min(static_cast<uint32_t>(std::floor(static_cast<float>(op.rov_sc_1x.x0) * sc)), max_w);
                py0 = std::min(static_cast<uint32_t>(std::floor(static_cast<float>(op.rov_sc_1x.y0) * sc)), max_h);
                px1 = std::min(static_cast<uint32_t>(std::ceil(static_cast<float>(op.rov_sc_1x.x1) * sc)), max_w);
                py1 = std::min(static_cast<uint32_t>(std::ceil(static_cast<float>(op.rov_sc_1x.y1) * sc)), max_h);
                if (px0 >= px1 || py0 >= py1) continue;
            }
            close_rp();
            ensure_color_layout(cmd, fb.color_img, fb.color_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, true);
            const VkImageLayout old_sl = self_rtt_img_initialized_
                                             ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                             : VK_IMAGE_LAYOUT_UNDEFINED;
            cmd_image_barrier2(cmd, self_rtt_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                               self_rtt_img_initialized_ ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                                         : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                               0,
                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               old_sl, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageCopy cp{};
            cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            cp.srcOffset      = {static_cast<int32_t>(px0), static_cast<int32_t>(py0), 0};
            cp.dstOffset      = {static_cast<int32_t>(px0), static_cast<int32_t>(py0), 0};
            cp.extent         = {px1 - px0, py1 - py0, 1u};
            vkCmdCopyImage(cmd, fb.color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           self_rtt_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &cp);
            cmd_image_barrier2(cmd, self_rtt_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            self_rtt_img_initialized_ = true;
            ++self_rtt_copies;
            continue;
        }
        if (op.kind == BodyOp::Kind::PrepareRtt) {
            auto it = fb_cache_.find(op.fb_key);
            if (it == fb_cache_.end()) continue;
            auto& fb = it->second;
            if (fb.color_layout != VK_IMAGE_LAYOUT_GENERAL || fb.dirty_for_sample) {
                close_rp();
                ensure_color_layout(cmd, fb.color_img, fb.color_layout, VK_IMAGE_LAYOUT_GENERAL, true);
                fb.dirty_for_sample = false;
            }
            continue;
        }

        // BodyOp::Kind::Draw
        if (op.cmd_count == 0u) continue;
        HdFramebuffer* fb = nullptr;
        ZbufTarget*    zb = nullptr;
        if (op.fb_key.fbp != UINT32_MAX) {
            auto fit = fb_cache_.find(op.fb_key);
            if (fit == fb_cache_.end()) continue;
            fb = &fit->second;
        }
        if (op.zb_key != UINT64_MAX) {
            auto zit = zb_cache_.find(op.zb_key);
            if (zit == zb_cache_.end()) continue;
            zb = &zit->second;
        }

        const bool      is_rov    = op.interlock && (interlock_pipeline_ != VK_NULL_HANDLE);
        VkImage         c_img     = fb ? fb->color_img        : color_img_;
        VkImageView     c_unorm   = fb ? fb->color_view_unorm : color_view_unorm_;
        VkImageLayout&  c_layout  = fb ? fb->color_layout     : color_layout_;
        VkImage         d_img     = zb ? zb->depth_img        : depth_img_;
        VkImageView     d_r32ui   = zb ? zb->depth_view_r32ui : depth_view_r32ui_;
        VkImage         fd_img    = zb ? zb->fast_depth_img   : fast_depth_img_;
        VkImageView     fd_view   = zb ? zb->fast_depth_view  : fast_depth_view_;
        VkImageLayout&  fd_layout = zb ? zb->fast_depth_layout : fast_depth_layout_;
        VkDescriptorSet zs_set    = zb ? zb->z_sync_set       : z_sync_set_;
        bool&           fd_clear  = zb ? zb->fast_depth_needs_clear : fast_depth_needs_clear_;
        bool&           fd_dirty  = zb ? zb->fast_depth_dirty : fast_depth_dirty_;
        bool&           rov_dirty = zb ? zb->rov_depth_dirty  : rov_depth_dirty_;
        DirtyRect&      rov_rect  = zb ? zb->rov_dirty_rect   : rov_dirty_rect_;
        DirtyRect&      fast_rect = zb ? zb->fast_dirty_rect  : fast_dirty_rect_;
        const uint32_t  rt_w      = fb ? fb->hd_width         : cfg_.fb_width;
        const uint32_t  rt_h      = fb ? fb->hd_height        : cfg_.fb_height;
        const float     sc_factor = fb ? std::max(cfg_.upscale_factor, 1.0f) : 1.0f;
        const VkImage   z_key_img = is_rov ? d_img : fd_img;

        const bool needs_z_restore_now = !is_rov && (op.reads_dst_z || op.writes_z) &&
                                         fd_dirty && !rov_rect.empty() &&
                                         z_r32_to_d32_pipe_ != VK_NULL_HANDLE && zs_set != VK_NULL_HANDLE;
        if (rp_open && (rp_c_img != c_img || rp_z_img != z_key_img || rp_is_rov != is_rov || needs_z_restore_now)) {
            close_rp();
        }

        if (!rp_open) {
            const VkViewport vp{0.0f, 0.0f, static_cast<float>(rt_w), static_cast<float>(rt_h), 0.0f, 1.0f};
            const VkRect2D   full_sc{{0, 0}, {rt_w, rt_h}};
            const DrawPushConstants pc{state_bda_ring_.bda + st_ofs, sc_factor, cfg_.widescreen_aspect};

            if (is_rov) {
                bool did_z_sync = false;
                if (rov_dirty) {
                    did_z_sync = sync_z_d32_to_r32(cmd, d_img, fd_img, fd_layout, zs_set, fast_rect, rt_w, rt_h);
                    if (did_z_sync) ++transitions;
                    if (did_z_sync || fast_rect.empty() || fd_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        rov_dirty = false;
                        fast_rect.reset();
                    }
                }
                if (!did_z_sync && fd_dirty) {
                    cmd_image_barrier2(cmd, d_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
                }
                if (c_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && !did_z_sync) ++transitions;
                ensure_color_layout(cmd, c_img, c_layout, VK_IMAGE_LAYOUT_GENERAL, true);

                VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1u, 0u, 0u, nullptr, nullptr, nullptr};
                vkCmdBeginRendering(cmd, &ri);
                vkCmdSetViewport(cmd, 0u, 1u, &vp);
                vkCmdSetScissor(cmd, 0u, 1u, &full_sc);
                VkDescriptorSet r_set = fb ? get_or_create_rov_set(fb->color_view_r32ui, d_r32ui) : rov_set_;
                VkDescriptorSet sets[2]{bindless_set, r_set};
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe_layout_, 0u, 2u, sets, 0u, nullptr);
                vkCmdPushConstants(cmd, gfx_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(pc), &pc);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, interlock_pipeline_);
                cur_pipe = interlock_pipeline_;
            } else {
                const bool from_general = (c_layout == VK_IMAGE_LAYOUT_GENERAL);
                ensure_color_layout(cmd, c_img, c_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
                if (fd_layout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
                    const VkPipelineStageFlags2 src_st = (fd_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL)
                                                             ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                                                             : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    cmd_image_barrier2(cmd, fd_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                                       src_st, 0,
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       fd_layout, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
                    fd_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                } else {
                    cmd_image_barrier2(cmd, fd_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
                }
                bool pass_uses_z = false;
                for (std::size_t j = op_idx; j < body_ops_.size(); ++j) {
                    const BodyOp& nxt = body_ops_[j];
                    if (nxt.kind == BodyOp::Kind::PrepareRtt) {
                        auto pit = fb_cache_.find(nxt.fb_key);
                        if (pit == fb_cache_.end() ||
                            (pit->second.color_layout == VK_IMAGE_LAYOUT_GENERAL && !pit->second.dirty_for_sample)) {
                            continue; // No-op PrepareRtt does not close the open render pass
                        }
                        break;
                    }
                    if (nxt.kind == BodyOp::Kind::SelfRttCopy) {
                        auto sit = fb_cache_.find(nxt.fb_key);
                        if (sit == fb_cache_.end() || self_rtt_img_ == VK_NULL_HANDLE) {
                            continue;
                        }
                        break;
                    }
                    if (nxt.kind != BodyOp::Kind::Draw) break;
                    if (nxt.cmd_count == 0u) continue;
                    const bool nxt_rov = nxt.interlock && (interlock_pipeline_ != VK_NULL_HANDLE);
                    if (nxt_rov || !(nxt.fb_key == op.fb_key) || nxt.zb_key != op.zb_key) break;
                    if (nxt.reads_dst_z || nxt.writes_z) {
                        pass_uses_z = true;
                        break;
                    }
                }
                const bool do_z_restore = pass_uses_z && fd_dirty && !rov_rect.empty() &&
                                          z_r32_to_d32_pipe_ != VK_NULL_HANDLE && zs_set != VK_NULL_HANDLE;
                if (do_z_restore) {
                    cmd_image_barrier2(cmd, d_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
                }

                VkRenderingAttachmentInfo color_att{};
                color_att.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                color_att.imageView   = c_unorm;
                color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
                color_att.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingAttachmentInfo depth_att{};
                depth_att.sType                   = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                depth_att.imageView               = fd_view;
                depth_att.imageLayout             = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth_att.loadOp                  = fd_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                depth_att.storeOp                 = VK_ATTACHMENT_STORE_OP_STORE;
                depth_att.clearValue.depthStencil = {0.0f, 0u};

                VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1u, 0u, 1u, &color_att, &depth_att, nullptr};
                vkCmdBeginRendering(cmd, &ri);
                vkCmdSetViewport(cmd, 0u, 1u, &vp);
                fd_clear = false;

                if (do_z_restore) {
                    const uint32_t rx0 = std::min(rov_rect.x0, rt_w);
                    const uint32_t ry0 = std::min(rov_rect.y0, rt_h);
                    const uint32_t rx1 = std::min(rov_rect.x1, rt_w);
                    const uint32_t ry1 = std::min(rov_rect.y1, rt_h);
                    if (rx0 < rx1 && ry0 < ry1) {
                        const VkRect2D dsc{{static_cast<int32_t>(rx0), static_cast<int32_t>(ry0)}, {rx1 - rx0, ry1 - ry0}};
                        vkCmdSetScissor(cmd, 0u, 1u, &dsc);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, z_r32_to_d32_pipe_);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, z_sync_pipe_layout_, 0u, 1u, &zs_set, 0u, nullptr);
                        vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
                        ++transitions;
                    }
                } else if (from_general && rp_count > 0u) {
                    ++transitions;
                }
                if (do_z_restore || (pass_uses_z && rov_rect.empty())) {
                    fd_dirty = false;
                    rov_rect.reset();
                }

                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe_layout_, 0u, 1u, &bindless_set, 0u, nullptr);
                vkCmdPushConstants(cmd, gfx_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(pc), &pc);
            }

            rp_open   = true;
            rp_c_img  = c_img;
            rp_z_img  = z_key_img;
            rp_is_rov = is_rov;
            ++rp_count;
        }

        if (is_rov) {
            vkCmdDrawIndexedIndirect(cmd, indirect_ring_.buffer,
                                     ind_ofs + static_cast<VkDeviceSize>(op.first_cmd) * sizeof(VkDrawIndexedIndirectCommand),
                                     op.cmd_count, sizeof(VkDrawIndexedIndirectCommand));
            rov_draws += op.cmd_count;
            if (op.writes_z) {
                fd_dirty = true;
                if (op.rov_sc_full) {
                    rov_rect.unite(0u, 0u, rt_w, rt_h);
                } else if (!op.rov_sc_1x.empty()) {
                    const uint32_t sx0 = std::min(static_cast<uint32_t>(std::floor(static_cast<float>(op.rov_sc_1x.x0) * sc_factor)), rt_w);
                    const uint32_t sy0 = std::min(static_cast<uint32_t>(std::floor(static_cast<float>(op.rov_sc_1x.y0) * sc_factor)), rt_h);
                    const uint32_t sx1 = std::min(static_cast<uint32_t>(std::ceil(static_cast<float>(op.rov_sc_1x.x1) * sc_factor)), rt_w);
                    const uint32_t sy1 = std::min(static_cast<uint32_t>(std::ceil(static_cast<float>(op.rov_sc_1x.y1) * sc_factor)), rt_h);
                    rov_rect.unite(sx0, sy0, sx1, sy1);
                }
            }
        } else {
            VkPipeline pipe = get_or_create_fast_pipeline(op.fast.pipe_key);
            if (pipe == VK_NULL_HANDLE) continue;
            if (pipe != cur_pipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                cur_pipe = pipe;
            }
            if (!depth_set || op.fast.depth_test != cur_dt || op.fast.depth_write != cur_dw || op.fast.depth_op != cur_dop) {
                vkCmdSetDepthTestEnable(cmd, op.fast.depth_test ? VK_TRUE : VK_FALSE);
                vkCmdSetDepthWriteEnable(cmd, op.fast.depth_write ? VK_TRUE : VK_FALSE);
                vkCmdSetDepthCompareOp(cmd, gs_ztst_to_vk(op.fast.depth_op));
                cur_dt = op.fast.depth_test;
                cur_dw = op.fast.depth_write;
                cur_dop = op.fast.depth_op;
                depth_set = true;
            }
            const VkRect2D rsc = compute_scaled_scissor(op.fast.scissor_x, op.fast.scissor_y, sc_factor, rt_w, rt_h);
            if (!sc_set || op.fast.scissor_x != cur_sx || op.fast.scissor_y != cur_sy) {
                vkCmdSetScissor(cmd, 0u, 1u, &rsc);
                cur_sx = op.fast.scissor_x;
                cur_sy = op.fast.scissor_y;
                sc_set = true;
            }
            vkCmdDrawIndexedIndirect(cmd, indirect_ring_.buffer,
                                     ind_ofs + static_cast<VkDeviceSize>(op.first_cmd) * sizeof(VkDrawIndexedIndirectCommand),
                                     op.cmd_count, sizeof(VkDrawIndexedIndirectCommand));
            fast_draws += op.cmd_count;
            if (op.writes_z) {
                fast_rect.unite(static_cast<uint32_t>(rsc.offset.x), static_cast<uint32_t>(rsc.offset.y),
                                static_cast<uint32_t>(rsc.offset.x) + rsc.extent.width,
                                static_cast<uint32_t>(rsc.offset.y) + rsc.extent.height);
                rov_dirty = true;
            }
        }

        if (fb != nullptr) {
            if (fb->presented_since_draw) {
                // First new draw after a present resets per-frame Z-write latches so subsequent
                // 2D/FMV redraws without Z writes never export stale 3D depth.
                fb->depth_written        = false;
                fb->saw_reversed_z_write = false;
                fb->presented_since_draw = false;
            }
            fb->dirty_for_sample = true;
            if (zb != nullptr && op.zb_key != UINT64_MAX) {
                fb->last_zb_key = op.zb_key;
                if (op.writes_z) {
                    fb->depth_written      = true;
                    zb->last_writer_fb_key = fb->key;
                    zb->has_writer_fb      = true;
                    if (op.has_reversed_z_write || op.fast.depth_op == 2u || op.fast.depth_op == 3u) {
                        fb->saw_reversed_z_write = true;
                    }
                    fb->last_reversed_z = fb->saw_reversed_z_write;
                }
            }
        }
    }

    close_rp();

    if (slot != nullptr) {
        slot->frame_fast_draws    += fast_draws;
        slot->frame_rov_draws     += rov_draws;
        slot->frame_transitions   += transitions;
        slot->frame_render_passes   += rp_count;
        slot->frame_segments        += 1u;
        slot->frame_self_rtt_copies += self_rtt_copies;
        slot->frame_hd_copies       += hd_copies;
    } else {
        telemetry_.fast_rop_draws        += fast_draws;
        telemetry_.rov_fallback_draws    += rov_draws;
        telemetry_.fast_rov_transitions  += transitions;
        telemetry_.frame_render_passes   += rp_count;
        telemetry_.frame_segments        += 1u;
        telemetry_.frame_self_rtt_copies += self_rtt_copies;
        telemetry_.frame_hd_copies       += hd_copies;
    }
    return true;
}

bool VkGsRenderer::prepare_present_frame(
    uint32_t disp_fbp, uint32_t disp_fbw, uint32_t disp_psm,
    uint32_t disp_w_1x, uint32_t disp_h_1x,
    VkImage& out_img, VkImageView& out_view,
    uint32_t& out_w, uint32_t& out_h)
{
    return prepare_present_frame_ex(disp_fbp, disp_fbw, disp_psm, disp_w_1x, disp_h_1x,
                                    out_img, out_view, out_w, out_h, nullptr);
}

bool VkGsRenderer::prepare_present_frame_ex(
    uint32_t disp_fbp, uint32_t disp_fbw, uint32_t disp_psm,
    uint32_t disp_w_1x, uint32_t disp_h_1x,
    VkImage& out_img, VkImageView& out_view,
    uint32_t& out_w, uint32_t& out_h,
    PresentDepthInfo* out_depth)
{
    if (out_depth != nullptr) {
        *out_depth = PresentDepthInfo{};
    }
    if (device_ == VK_NULL_HANDLE) return false;
    if (!ensure_frame_recording()) return false;
    if (!flush_segment()) return false;
    FrameSlot& slot = frames_[cur_frame_];

    // Seleciona o HD Framebuffer correspondente ao DISPFB1/2 (somente se rtt_valid; senão unswizzle VRAM/FMV!)
    HdFramebuffer* disp_fb = nullptr;
    if (auto it = fb_cache_.find(FbKey{disp_fbp, 0u, 0u}); it != fb_cache_.end() && it->second.initialized && it->second.rtt_valid) {
        disp_fb = &it->second;
    }

    const uint32_t w1 = std::clamp(disp_w_1x > 0u ? disp_w_1x : (disp_fb ? disp_fb->width_1x : 512u), 64u, 1024u);
    const uint32_t h1 = std::clamp(disp_h_1x > 0u ? disp_h_1x : (disp_fb ? disp_fb->height_1x : 448u), 64u, 1024u);
    const float sc    = std::max(cfg_.upscale_factor, 1.0f);
    const uint32_t target_w = std::clamp(static_cast<uint32_t>(static_cast<float>(w1) * sc + 0.5f), 64u, 8192u);
    const uint32_t target_h = std::clamp(static_cast<uint32_t>(static_cast<float>(h1) * sc + 0.5f), 64u, 8192u);
    if (!ensure_present_image(slot, target_w, target_h)) return false;

    // Optional Hardware 32-bit Depth Export (sync ROV->D32 before color blit if ROV wrote Z)
    ZbufTarget* export_zb = nullptr;
    if (out_depth != nullptr && disp_fb != nullptr && disp_fb->depth_written && disp_fb->last_zb_key != UINT64_MAX) {
        if (auto zit = zb_cache_.find(disp_fb->last_zb_key);
            zit != zb_cache_.end() && zit->second.fast_depth_img != VK_NULL_HANDLE &&
            (!zit->second.has_writer_fb || zit->second.last_writer_fb_key == disp_fb->key)) {
            export_zb = &zit->second;
            // Note: in ZbufTarget, fast_depth_dirty + rov_dirty_rect indicates ROV wrote depth_img (R32_UINT)
            // and fast_depth_img (D32_SFLOAT) must be synchronized via z_r32_to_d32_pipe_.
            const bool need_rov_to_d32 =
                export_zb->fast_depth_dirty && !export_zb->rov_dirty_rect.empty() &&
                z_r32_to_d32_pipe_ != VK_NULL_HANDLE && export_zb->z_sync_set != VK_NULL_HANDLE &&
                disp_fb->color_view_unorm != VK_NULL_HANDLE &&
                export_zb->hd_width == disp_fb->hd_width && export_zb->hd_height == disp_fb->hd_height;
            if (need_rov_to_d32) {
                ensure_color_layout(slot.cmd_buf, disp_fb->color_img, disp_fb->color_layout,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
                if (export_zb->fast_depth_layout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
                    const VkPipelineStageFlags2 src_st =
                        (export_zb->fast_depth_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL)
                            ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)
                            : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    cmd_image_barrier2(slot.cmd_buf, export_zb->fast_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                                       src_st, 0,
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       export_zb->fast_depth_layout, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
                    export_zb->fast_depth_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                } else {
                    cmd_image_barrier2(slot.cmd_buf, export_zb->fast_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
                }
                cmd_image_barrier2(slot.cmd_buf, export_zb->depth_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                   VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);

                const VkRect2D   full_area{{0, 0}, {export_zb->hd_width, export_zb->hd_height}};
                const VkViewport vp{0.0f, 0.0f, static_cast<float>(export_zb->hd_width),
                                    static_cast<float>(export_zb->hd_height), 0.0f, 1.0f};
                VkRenderingAttachmentInfo color_att{};
                color_att.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                color_att.imageView   = disp_fb->color_view_unorm;
                color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
                color_att.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingAttachmentInfo depth_att{};
                depth_att.sType                   = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                depth_att.imageView               = export_zb->fast_depth_view;
                depth_att.imageLayout             = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth_att.loadOp                  = export_zb->fast_depth_needs_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                depth_att.storeOp                 = VK_ATTACHMENT_STORE_OP_STORE;
                depth_att.clearValue.depthStencil = {0.0f, 0u};

                VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_area, 1u, 0u, 1u, &color_att, &depth_att, nullptr};
                vkCmdBeginRendering(slot.cmd_buf, &ri);
                vkCmdSetViewport(slot.cmd_buf, 0u, 1u, &vp);
                const uint32_t rx0 = std::min(export_zb->rov_dirty_rect.x0, export_zb->hd_width);
                const uint32_t ry0 = std::min(export_zb->rov_dirty_rect.y0, export_zb->hd_height);
                const uint32_t rx1 = std::min(export_zb->rov_dirty_rect.x1, export_zb->hd_width);
                const uint32_t ry1 = std::min(export_zb->rov_dirty_rect.y1, export_zb->hd_height);
                if (rx0 < rx1 && ry0 < ry1) {
                    const VkRect2D dsc{{static_cast<int32_t>(rx0), static_cast<int32_t>(ry0)}, {rx1 - rx0, ry1 - ry0}};
                    vkCmdSetScissor(slot.cmd_buf, 0u, 1u, &dsc);
                    vkCmdBindPipeline(slot.cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, z_r32_to_d32_pipe_);
                    vkCmdBindDescriptorSets(slot.cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, z_sync_pipe_layout_,
                                            0u, 1u, &export_zb->z_sync_set, 0u, nullptr);
                    vkCmdDraw(slot.cmd_buf, 3u, 1u, 0u, 0u);
                }
                vkCmdEndRendering(slot.cmd_buf);
                export_zb->fast_depth_needs_clear = false;
                export_zb->fast_depth_dirty       = false;
                export_zb->rov_dirty_rect.reset();
            } else if (export_zb->fast_depth_dirty) {
                // ROV wrote depth but could not be synchronized into fast_depth_img; never export stale depth.
                export_zb = nullptr;
            }
        }
    }

    const VkImageLayout old_pl = slot.present_init ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    cmd_image_barrier2(slot.cmd_buf, slot.present_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       old_pl, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    if (disp_fb != nullptr && disp_fb->color_img != VK_NULL_HANDLE) {
        ensure_color_layout(slot.cmd_buf, disp_fb->color_img, disp_fb->color_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, true);
        disp_fb->cpu_needs_rtt_prep = true;
        const int32_t src_w = static_cast<int32_t>(std::min(disp_fb->hd_width, target_w));
        const int32_t src_h = static_cast<int32_t>(std::min(disp_fb->hd_height, target_h));
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.srcOffsets[0]  = {0, 0, 0};
        blit.srcOffsets[1]  = {src_w, src_h, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.dstOffsets[0]  = {0, 0, 0};
        blit.dstOffsets[1]  = {static_cast<int32_t>(target_w), static_cast<int32_t>(target_h), 1};
        vkCmdBlitImage(slot.cmd_buf, disp_fb->color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       slot.present_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &blit, VK_FILTER_LINEAR);
    } else if (disp_fbp >= kGuestVramBlocks) {
        // Virtual host target (e.g., isolated UI_2D >= 0x4000u) not yet drawn: clear directly to transparent black
        // without reading or polluting guest 4 MiB vram_ssbo_.
        VkClearColorValue transparent_black{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(slot.cmd_buf, slot.present_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &transparent_black, 1u, &rng);
    } else if (unswizzle_clut_pipe_ != VK_NULL_HANDLE) {
        // Display apenas em VRAM (FMV IPU/MPEG2, splash ou DMA direto): unswizzle 1x da vram_ssbo_ -> blit para present_img
        bool dummy_rtt = false;
        const uint32_t use_fbw = (disp_fbw > 0u) ? disp_fbw : std::max<uint32_t>((w1 + 63u) / 64u, 1u);
        const uint32_t disp_slot = resolve_texture_impl(disp_fbp, use_fbw, disp_psm & 0x3Fu, 0u, 0u, 0u, 0u, 0x80u, w1, h1,
                                                        false, dummy_rtt, nullptr, nullptr, nullptr, nullptr);
        if (!ensure_frame_recording()) return false;
        (void)flush_segment();
        const BindlessTextureKey vkey{disp_fbp, use_fbw, disp_psm & 0x3Fu, 0u, 0u, 0u, 0u, w1, h1, 0x80u};
        VkImage disp_tex_img = VK_NULL_HANDLE;
        if (auto tit = tex_cache_.find(vkey); tit != tex_cache_.end()) {
            for (const auto& v : tit->second.versions) {
                if (v.slot == disp_slot) { disp_tex_img = v.img; break; }
            }
        }
        if (disp_tex_img != VK_NULL_HANDLE) {
            FrameSlot& cur_s = frames_[cur_frame_];
            cmd_image_barrier2(cur_s.cmd_buf, disp_tex_img, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            blit.srcOffsets[0]  = {0, 0, 0};
            blit.srcOffsets[1]  = {static_cast<int32_t>(w1), static_cast<int32_t>(h1), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            blit.dstOffsets[0]  = {0, 0, 0};
            blit.dstOffsets[1]  = {static_cast<int32_t>(target_w), static_cast<int32_t>(target_h), 1};
            vkCmdBlitImage(cur_s.cmd_buf, disp_tex_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           cur_s.present_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &blit, VK_FILTER_LINEAR);
            cmd_image_barrier2(cur_s.cmd_buf, disp_tex_img, VK_IMAGE_ASPECT_COLOR_BIT,
                               VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        } else {
            VkClearColorValue black{};
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            vkCmdClearColorImage(slot.cmd_buf, slot.present_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1u, &rng);
        }
    } else {
        VkClearColorValue black{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdClearColorImage(slot.cmd_buf, slot.present_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1u, &rng);
    }

    cmd_image_barrier2(slot.cmd_buf, slot.present_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    slot.present_init = true;

    bool exported_depth = false;
    if (export_zb != nullptr && disp_fb != nullptr && export_zb->fast_depth_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
        // Match color blit source crop exactly so depth and color remain pixel-aligned
        const uint32_t d_src_w = std::min({disp_fb->hd_width, export_zb->hd_width, target_w});
        const uint32_t d_src_h = std::min({disp_fb->hd_height, export_zb->hd_height, target_h});
        const bool     exact_copy = (d_src_w == target_w && d_src_h == target_h);
        if ((exact_copy || d32_blit_supported_) && ensure_present_depth_image(slot, target_w, target_h)) {
            const VkImageLayout orig_zb_layout = export_zb->fast_depth_layout;
            VkPipelineStageFlags2 zb_src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            VkAccessFlags2        zb_src_acc   = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
            if (orig_zb_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
                zb_src_stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                zb_src_acc   = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            } else if (orig_zb_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
                zb_src_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                zb_src_acc   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            }

            cmd_image_barrier2(slot.cmd_buf, export_zb->fast_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                               zb_src_stage, zb_src_acc,
                               VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT,
                               VK_ACCESS_2_TRANSFER_READ_BIT,
                               orig_zb_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

            const VkImageLayout old_dl = slot.present_depth_init
                                             ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                             : VK_IMAGE_LAYOUT_UNDEFINED;
            cmd_image_barrier2(slot.cmd_buf, slot.present_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                               slot.present_depth_init
                                   ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT)
                                   : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                               slot.present_depth_init
                                   ? (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT)
                                   : 0,
                               VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT,
                               VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               old_dl, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            if (exact_copy) {
                VkImageCopy dcopy{};
                dcopy.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u};
                dcopy.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u};
                dcopy.extent         = {target_w, target_h, 1u};
                vkCmdCopyImage(slot.cmd_buf, export_zb->fast_depth_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               slot.present_depth_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &dcopy);
            } else {
                VkImageBlit dblit{};
                dblit.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u};
                dblit.srcOffsets[0]  = {0, 0, 0};
                dblit.srcOffsets[1]  = {static_cast<int32_t>(d_src_w), static_cast<int32_t>(d_src_h), 1};
                dblit.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u};
                dblit.dstOffsets[0]  = {0, 0, 0};
                dblit.dstOffsets[1]  = {static_cast<int32_t>(target_w), static_cast<int32_t>(target_h), 1};
                vkCmdBlitImage(slot.cmd_buf, export_zb->fast_depth_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               slot.present_depth_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &dblit, VK_FILTER_NEAREST);
            }

            cmd_image_barrier2(slot.cmd_buf, slot.present_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                               VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT,
                               VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                               VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            slot.present_depth_init = true;

            VkPipelineStageFlags2 zb_dst_stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            VkAccessFlags2        zb_dst_acc   = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            if (orig_zb_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
                zb_dst_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                zb_dst_acc   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            }
            cmd_image_barrier2(slot.cmd_buf, export_zb->fast_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                               VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT,
                               VK_ACCESS_2_TRANSFER_READ_BIT,
                               zb_dst_stage, zb_dst_acc,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, orig_zb_layout);
            export_zb->fast_depth_layout = orig_zb_layout;
            exported_depth               = true;
        }
    }

    if (slot.ts_pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(slot.cmd_buf, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, slot.ts_pool, 1u);
        slot.ts_valid = true;
    }

    if (vkEndCommandBuffer(slot.cmd_buf) != VK_SUCCESS) {
        slot.recording = false;
        return false;
    }

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, slot.cmd_buf, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val,
                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
            slot.recording = false;
            return false;
        }
    }

    slot.pending_val = signal_val;
    slot.recording   = false;
    if (hd_tex_mgr_) {
        hd_tex_mgr_->mark_submitted(signal_val);
    }

    telemetry_.rov_gpu_ms            = slot.last_gpu_ms;
    telemetry_.semaphore_wait_ms     = slot.last_wait_ms;
    telemetry_.frame_draws          = slot.frame_draws;
    telemetry_.frame_indirect_cmds  = slot.frame_cmds;
    telemetry_.fast_rop_draws       = slot.frame_fast_draws;
    telemetry_.rov_fallback_draws   = slot.frame_rov_draws;
    telemetry_.fast_rov_transitions = slot.frame_transitions;
    telemetry_.frame_render_passes   = slot.frame_render_passes;
    telemetry_.frame_segments        = slot.frame_segments;
    telemetry_.frame_self_rtt_copies = slot.frame_self_rtt_copies;
    telemetry_.frame_hd_copies       = slot.frame_hd_copies;
    telemetry_.uber_batch_coalescence = (slot.frame_cmds > 0u)
        ? (static_cast<double>(slot.frame_draws) / static_cast<double>(slot.frame_cmds))
        : 1.0;
    const VkDeviceSize total_up = slot.flushed_upload_bytes +
                                  slot.vb_cursor + slot.ib_cursor + slot.st_cursor + slot.ind_cursor + slot.up_cursor;
    telemetry_.upload_buffer_mb = static_cast<double>(total_up) / (1024.0 * 1024.0);
    ++frame_counter_;
    ++telemetry_.total_frames;
    slot.reset_pass_telemetry();

    out_img  = slot.present_img;
    out_view = slot.present_view;
    out_w    = slot.present_w;
    out_h    = slot.present_h;
    if (out_depth != nullptr && exported_depth) {
        out_depth->depth_img  = slot.present_depth_img;
        out_depth->depth_view = slot.present_depth_view;
        out_depth->width      = slot.present_depth_w;
        out_depth->height     = slot.present_depth_h;
        out_depth->layout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        out_depth->valid      = true;
        out_depth->reversed_z = disp_fb->last_reversed_z;
        out_depth->is_2d_only = !disp_fb->saw_reversed_z_write;
    }
    if (disp_fb != nullptr) {
        // Preserve depth_written across repeated presents of an unchanged 30 FPS / static frame;
        // the next frame's first draw to disp_fb clears the latch before recording new Z writes.
        disp_fb->presented_since_draw = true;
    }

    vram_tracker_.flush_batch();
    cur_frame_ = (cur_frame_ + 1u) % kFramesInFlight;
    return true;
}

bool VkGsRenderer::flush_and_wait() {
    if (device_ == VK_NULL_HANDLE || (tape_empty() && !frames_[cur_frame_].recording)) return true;

    if (frames_[cur_frame_].recording) {
        const bool ok = flush_segment();
        FrameSlot& slot = frames_[cur_frame_];
        telemetry_.frame_draws           += (slot.frame_draws - slot.reported_draws);
        telemetry_.frame_indirect_cmds   += (slot.frame_cmds - slot.reported_cmds);
        telemetry_.fast_rop_draws        += (slot.frame_fast_draws - slot.reported_fast_draws);
        telemetry_.rov_fallback_draws    += (slot.frame_rov_draws - slot.reported_rov_draws);
        telemetry_.fast_rov_transitions  += (slot.frame_transitions - slot.reported_transitions);
        telemetry_.frame_render_passes   += (slot.frame_render_passes - slot.reported_render_passes);
        telemetry_.frame_segments        += (slot.frame_segments - slot.reported_segments);
        telemetry_.frame_self_rtt_copies += (slot.frame_self_rtt_copies - slot.reported_self_rtt_copies);
        telemetry_.frame_hd_copies       += (slot.frame_hd_copies - slot.reported_hd_copies);
        slot.reported_draws              = slot.frame_draws;
        slot.reported_cmds               = slot.frame_cmds;
        slot.reported_fast_draws         = slot.frame_fast_draws;
        slot.reported_rov_draws          = slot.frame_rov_draws;
        slot.reported_transitions        = slot.frame_transitions;
        slot.reported_render_passes      = slot.frame_render_passes;
        slot.reported_segments           = slot.frame_segments;
        slot.reported_self_rtt_copies    = slot.frame_self_rtt_copies;
        slot.reported_hd_copies          = slot.frame_hd_copies;
        flush_and_submit_open_slot(true);
        vram_tracker_.flush_batch();
        return ok;
    }

    // Wait for any in-flight async FrameSlot before writing to offset 0 of shared ring buffers via cmd_buf_.
    wait_idle();
    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    if (!record_segment(cmd_buf_, nullptr)) {
        vkEndCommandBuffer(cmd_buf_);
        clear_tape();
        return false;
    }
    clear_tape();

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }

    if (hd_tex_mgr_) {
        hd_tex_mgr_->mark_submitted(signal_val);
    }
    vram_tracker_.flush_batch();
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    const bool waited = (vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_SUCCESS);
    if (waited && hd_tex_mgr_) {
        hd_tex_mgr_->collect_garbage();
    }
    return waited;
}

bool VkGsRenderer::readback_targets(
    std::vector<uint32_t>& out_color_u32,
    std::vector<uint32_t>& out_depth_u32)
{
    if (device_ == VK_NULL_HANDLE) return false;
    if (frames_[cur_frame_].recording) {
        flush_and_submit_open_slot(true);
    }
    const std::size_t px_count = static_cast<std::size_t>(cfg_.fb_width) * cfg_.fb_height;
    const VkDeviceSize bytes   = px_count * sizeof(uint32_t);
    if (bytes * 2u > upload_staging_.size) return false;

    // Wait for any in-flight async FrameSlot before writing to offset 0 of shared ring buffers via cmd_buf_.
    wait_idle();
    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd_buf_, &cbi);

    if (rov_depth_dirty_) {
        (void)sync_z_d32_to_r32(cmd_buf_, depth_img_, fast_depth_img_, fast_depth_layout_, z_sync_set_,
                                fast_dirty_rect_, cfg_.fb_width, cfg_.fb_height);
        rov_depth_dirty_ = false;
        fast_dirty_rect_.reset();
    }

    ensure_color_layout(cmd_buf_, color_img_, color_layout_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, true);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    reg.imageExtent      = {cfg_.fb_width, cfg_.fb_height, 1u};
    vkCmdCopyImageToBuffer(cmd_buf_, color_img_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload_staging_.buffer, 1u, &reg);

    reg.bufferOffset = bytes;
    vkCmdCopyImageToBuffer(cmd_buf_, depth_img_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload_staging_.buffer, 1u, &reg);

    ensure_color_layout(cmd_buf_, color_img_, color_layout_, VK_IMAGE_LAYOUT_GENERAL, true);
    cmd_image_barrier2(cmd_buf_, depth_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

    vkEndCommandBuffer(cmd_buf_);

    const uint64_t signal_val = ++timeline_val_;
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd_buf_, 0};
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_sem_, signal_val, VK_PIPELINE_STAGE_2_COPY_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1u, &cbsi, 1u, &ssi};
    {
        std::scoped_lock lk(queue_mutex_);
        if (vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    }

    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1u, &timeline_sem_, &signal_val};
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) != VK_SUCCESS) return false;

    out_color_u32.resize(px_count);
    out_depth_u32.resize(px_count);
    const auto* staging_u32 = static_cast<const uint32_t*>(upload_staging_.mapped);
    std::memcpy(out_color_u32.data(), staging_u32, bytes);
    std::memcpy(out_depth_u32.data(), staging_u32 + px_count, bytes);
    return true;
}

} // namespace ps2::gs_vk

#endif // PS2_HAS_VULKAN_HEADERS
