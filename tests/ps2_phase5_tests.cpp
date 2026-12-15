// tests/ps2_phase5_tests.cpp
// Suíte de Testes Unitários C++20 — Fase 5 (PS2 Static Recomp Engine: GS Pixel Pipeline & Vulkan Uber-Batching)
//
// Escopo Validado (Oráculo Bit-Exato para o Shader gs_interlock_rov.frag e VkGsRenderer):
//   1. Combinador de Textura de Ciclo Único (TFX: MODULATE, DECAL, HIGHLIGHT, HIGHLIGHT2 + TCC, escala 0x80 = 1.0) e Fog
//   2. Blending GS (((A - B) * C >> 7) + D): fatores acima de 1.0 (0x80..0xFF), Clamping vs Wrapping de 8 bits (COLCLAMP)
//   3. PABE (Blending Condicional por Pixel via bit 7 do Alpha fonte) e FBA (Alpha Correction bitwise OR 0x80, diferente de 0xFF)
//   4. DATE (Destination Alpha Test via bit 7 do Framebuffer) e todos os 8 modos de ATST + 4 modos de AFAIL parcial
//      (KEEP, FB_ONLY, ZB_ONLY, RGB_ONLY) interagindo com ZTST (NEVER, ALWAYS, GEQUAL, GREATER) e ZMSK
//   5. Máscara bit-a-bit FRAME.FBMSK (proteção de PSMCT24 / PSMT8H em 0xFF000000 e bit-planes sub-canal)
//   6. Seletor automático Fast-Path vs Interlock-Path (requires_interlock_pipeline) e Uber-Batching BDA + Expansão SPRITE
//
// Modos de Compilação Suportados para o Agente Neon:
//   1) Standalone (zero dependências externas):
//      g++ -std=c++20 -O2 -mavx2 -mfma -Wall -Wextra -Werror -pthread tests/ps2_phase5_tests.cpp -o run_p5 && ./run_p5
//
//   2) Contra os headers reais do repositório (-Iinclude):
//      g++ -std=c++20 -O2 -mavx2 -mfma -Wall -Wextra -Werror -pthread -Iinclude tests/ps2_phase5_tests.cpp -o run_p5 && ./run_p5
//
//   3) Integrado ao GoogleTest via CMake (-DPS2_USE_GTEST=1 e GTest::gtest_main).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

// ============================================================================
// 0. INTEGRAÇÃO GOOGLETEST OU HARNESS STANDALONE ZERO-DEPENDENCY
// ============================================================================
#if defined(PS2_USE_GTEST)
#include <gtest/gtest.h>
#else
namespace ps2_minitest {

struct TestEntry {
    const char* suite;
    const char* name;
    void (*fn)();
};

inline std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> r;
    return r;
}

inline int& failure_count() {
    static int f = 0;
    return f;
}

inline bool& current_test_failed() {
    static bool cf = false;
    return cf;
}

struct Registrar {
    Registrar(const char* suite, const char* name, void (*fn)()) {
        registry().push_back(TestEntry{suite, name, fn});
    }
};

template <typename A, typename B>
inline void check_eq(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line, bool fatal) {
    if (!(a == static_cast<A>(b))) {
        std::cerr << file << ":" << line << ": Failure\n"
                  << "  Expected equality of:\n"
                  << "    " << expr_a << " (which is " << +a << ")\n"
                  << "    " << expr_b << " (which is " << +b << ")\n";
        ++failure_count();
        current_test_failed() = true;
        if (fatal) std::abort();
    }
}

inline void check_float_eq(float a, float b, const char* expr_a, const char* expr_b,
                           const char* file, int line) {
    const float diff = std::fabs(a - b);
    const float tol  = 1e-5f * std::max({1.0f, std::fabs(a), std::fabs(b)});
    if (!(diff <= tol)) {
        std::cerr << file << ":" << line << ": Failure\n"
                  << "  Expected float equality of:\n"
                  << "    " << expr_a << " (" << a << ")\n"
                  << "    " << expr_b << " (" << b << ")\n";
        ++failure_count();
        current_test_failed() = true;
    }
}

inline void check_cond(bool cond, const char* expr, const char* file, int line, bool fatal) {
    if (!cond) {
        std::cerr << file << ":" << line << ": Failure\n"
                  << "  Condition failed: " << expr << "\n";
        ++failure_count();
        current_test_failed() = true;
        if (fatal) std::abort();
    }
}

} // namespace ps2_minitest

#define TEST(Suite, Name)                                                                \
    static void ps2_test_##Suite##_##Name();                                             \
    static ::ps2_minitest::Registrar ps2_reg_##Suite##_##Name(#Suite, #Name,             \
                                                              &ps2_test_##Suite##_##Name); \
    static void ps2_test_##Suite##_##Name()

#define EXPECT_EQ(a, b) ::ps2_minitest::check_eq((a), (b), #a, #b, __FILE__, __LINE__, false)
#define ASSERT_EQ(a, b) ::ps2_minitest::check_eq((a), (b), #a, #b, __FILE__, __LINE__, true)
#define EXPECT_FLOAT_EQ(a, b) ::ps2_minitest::check_float_eq((a), (b), #a, #b, __FILE__, __LINE__)
#define EXPECT_TRUE(c)  ::ps2_minitest::check_cond(static_cast<bool>(c), #c, __FILE__, __LINE__, false)
#define ASSERT_TRUE(c)  ::ps2_minitest::check_cond(static_cast<bool>(c), #c, __FILE__, __LINE__, true)
#define EXPECT_FALSE(c) ::ps2_minitest::check_cond(!static_cast<bool>(c), "!(" #c ")", __FILE__, __LINE__, false)
#endif

// ============================================================================
// 1. CONTRATOS E ORÁCULO BIT-EXATO DA FASE 5 (AUTO-SUBSTITUÍVEIS POR -Iinclude)
// ============================================================================
#if __has_include("gs_vk/gs_state.hpp") && __has_include("gs_vk/vk_gs_renderer.hpp")
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#else
namespace ps2::gs_vk {

struct alignas(16) GsVertexHighRes {
    float    pos_xy[2];
    float    pos_z;
    float    q;
    float    st[2];
    uint32_t rgba;
    uint32_t fog_flags;
};
static_assert(sizeof(GsVertexHighRes) == 32);

struct alignas(16) GsPrimitiveState {
    float    xyoffset[2];
    float    rt_inv_size[2];
    float    tex_inv_size[2];
    uint32_t clamp_region[4];

    uint32_t tex_bindless_id;
    uint32_t sampler_id;
    uint32_t gs_flags;
    uint32_t alpha_reg;

    uint32_t test_reg;
    uint32_t fb_mask;
    uint32_t fog_color_rgb;
    uint32_t recomp_tag;

    [[nodiscard]] bool operator==(const GsPrimitiveState& o) const noexcept {
        return std::memcmp(this, &o, sizeof(GsPrimitiveState)) == 0;
    }
};
static_assert(sizeof(GsPrimitiveState) == 80);

struct GsContextRegs {
    // PRIM / TEX0
    uint8_t  tfx              = 0;     // 0=MODULATE, 1=DECAL, 2=HIGHLIGHT, 3=HIGHLIGHT2
    bool     tcc              = true;  // 0=RGB, 1=RGBA
    bool     tme              = false; // Texture Mapping Enable
    bool     fge              = false; // Fog Enable
    bool     iip              = true;  // 0=Flat, 1=Gouraud

    // ALPHA_1 + PABE + COLCLAMP + FBA_1
    bool     abe_enabled      = false;
    bool     pabe_enabled     = false;
    bool     colclamp_enabled = true;
    bool     fba_enabled      = false;
    uint8_t  alpha_a          = 0;     // 0=Cs, 1=Cd, 2=0
    uint8_t  alpha_b          = 1;     // 0=Cs, 1=Cd, 2=0
    uint8_t  alpha_c          = 0;     // 0=As, 1=Ad, 2=FIX
    uint8_t  alpha_d          = 1;     // 0=Cs, 1=Cd, 2=0
    uint8_t  alpha_fix        = 0x80;

    // TEST_1
    bool     ate_enabled      = false;
    uint8_t  atst             = 1;     // 0=NEVER, 1=ALWAYS, 2=LESS, 3=LEQUAL, 4=EQUAL, 5=GEQUAL, 6=GREATER, 7=NOTEQUAL
    uint8_t  aref             = 0;
    uint8_t  afail            = 0;     // 0=KEEP, 1=FB_ONLY, 2=ZB_ONLY, 3=RGB_ONLY
    bool     date_enabled     = false;
    uint8_t  datm             = 0;     // 0 ou 1
    bool     zte_enabled      = true;  // No hardware do GS, ZTE=0 é bugado/raro; ZTST=1 desativa teste
    uint8_t  ztst             = 2;     // 0=NEVER, 1=ALWAYS, 2=GEQUAL, 3=GREATER

    // FRAME_1 / ZBUF_1 / FOGCOL
    uint32_t fb_mask          = 0x00000000u; // 1 = bit protegido, 0 = bit gravável
    bool     zmsk             = false;       // true = escrita de Z desabilitada
    uint32_t fog_color_rgb    = 0x00000000u;
};

// Predicado exato da Especificação §5.4 para roteamento entre Fast-Path Raster e Interlock-Path (ROV)
[[nodiscard]] constexpr bool requires_interlock_pipeline(const GsContextRegs& r) noexcept {
    if (r.date_enabled) return true;
    if (r.pabe_enabled) return true;
    if (r.fba_enabled)  return true;
    if (r.ate_enabled && r.afail != 0u) return true;
    if (r.fb_mask != 0u) {
        // Máscaras de canal inteiro (ex.: 0xFF000000 p/ PSMCT24 ou 0x00FFFFFF p/ gravar só Alpha)
        // cabem em VkColorComponentFlags; máscaras sub-byte (bit-planes) exigem read-modify-write sob Interlock!
        const auto is_full_byte = [](uint32_t byte_m) constexpr { return byte_m == 0x00u || byte_m == 0xFFu; };
        if (!is_full_byte(r.fb_mask & 0xFFu) ||
            !is_full_byte((r.fb_mask >> 8) & 0xFFu) ||
            !is_full_byte((r.fb_mask >> 16) & 0xFFu) ||
            !is_full_byte((r.fb_mask >> 24) & 0xFFu)) {
            return true;
        }
    }
    if (r.abe_enabled) {
        if (!r.colclamp_enabled) return true; // Wrapping modular 8-bit (& 0xFF) exige Interlock!
        // Subtração (Cs - Cd) ou (Cd - Cs) com fatores > 0x80 ou fórmulas que dependem de leitura exata fora do Dual-Source Blend
        if (r.alpha_c == 1u) return true;     // Fator Ad no GS usa escala >> 7 (0x80 = 1.0, até ~2.0!), incompatível com DST_ALPHA UNORM!
        if (r.alpha_c == 2u && r.alpha_fix > 0x80u) return true;
    }
    return false;
}

} // namespace ps2::gs_vk
#endif

// ============================================================================
// 2. ORÁCULO BIT-EXATO DO PIXEL PIPELINE DO GS (ESPELHO C++ DO gs_interlock_rov.frag)
// ============================================================================
namespace ps2::gs_oracle {

struct Rgba8 {
    uint8_t r, g, b, a;

    [[nodiscard]] constexpr uint32_t pack() const noexcept {
        return uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (uint32_t(a) << 24);
    }

    [[nodiscard]] static constexpr Rgba8 unpack(uint32_t raw) noexcept {
        return Rgba8{
            static_cast<uint8_t>(raw & 0xFFu),
            static_cast<uint8_t>((raw >> 8) & 0xFFu),
            static_cast<uint8_t>((raw >> 16) & 0xFFu),
            static_cast<uint8_t>((raw >> 24) & 0xFFu),
        };
    }
};

struct PixelSampleInput {
    Rgba8    vertex_col{128, 128, 128, 128};
    Rgba8    tex_col{255, 255, 255, 128};
    uint8_t  fog = 255; // 255 = sem atenuação de névoa, 0 = 100% cor da névoa
    uint32_t z   = 0;
};

struct FramebufferPixel {
    uint32_t color = 0x00000000u;
    uint32_t depth = 0x00000000u;
};

[[nodiscard]] constexpr bool eval_alpha_test(uint8_t atst, uint8_t a, uint8_t aref) noexcept {
    switch (atst & 7u) {
        case 0u: return false;      // NEVER
        case 1u: return true;       // ALWAYS
        case 2u: return a <  aref;  // LESS
        case 3u: return a <= aref;  // LEQUAL
        case 4u: return a == aref;  // EQUAL
        case 5u: return a >= aref;  // GEQUAL
        case 6u: return a >  aref;  // GREATER
        case 7u: return a != aref;  // NOTEQUAL
    }
    return true;
}

[[nodiscard]] constexpr bool eval_z_test(uint8_t ztst, uint32_t z_src, uint32_t z_dst) noexcept {
    switch (ztst & 3u) {
        case 0u: return false;          // NEVER
        case 1u: return true;           // ALWAYS
        case 2u: return z_src >= z_dst; // GEQUAL
        case 3u: return z_src >  z_dst; // GREATER
    }
    return true;
}

// Executa 1 fragmento sobre (fb.color, fb.depth) seguindo bit-a-bit o hardware GS e o gs_interlock_rov.frag
inline void shade_gs_pixel(
    const ps2::gs_vk::GsContextRegs& regs,
    const PixelSampleInput& in,
    FramebufferPixel& fb) noexcept
{
    int cs_r = in.vertex_col.r;
    int cs_g = in.vertex_col.g;
    int cs_b = in.vertex_col.b;
    int cs_a = in.vertex_col.a;

    // 1) Combinador de Textura TFX + TCC (escala 0x80 == 1.0 -> >> 7)
    if (regs.tme) {
        const int ct_r = in.tex_col.r;
        const int ct_g = in.tex_col.g;
        const int ct_b = in.tex_col.b;
        const int ct_a = in.tex_col.a;
        const int cv_r = cs_r, cv_g = cs_g, cv_b = cs_b, cv_a = cs_a;

        switch (regs.tfx & 3u) {
            case 0u: // MODULATE
                cs_r = std::min((ct_r * cv_r) >> 7, 255);
                cs_g = std::min((ct_g * cv_g) >> 7, 255);
                cs_b = std::min((ct_b * cv_b) >> 7, 255);
                cs_a = regs.tcc ? std::min((ct_a * cv_a) >> 7, 255) : cv_a;
                break;
            case 1u: // DECAL
                cs_r = ct_r;
                cs_g = ct_g;
                cs_b = ct_b;
                cs_a = regs.tcc ? ct_a : cv_a;
                break;
            case 2u: // HIGHLIGHT
                cs_r = std::min(((ct_r * cv_r) >> 7) + cv_a, 255);
                cs_g = std::min(((ct_g * cv_g) >> 7) + cv_a, 255);
                cs_b = std::min(((ct_b * cv_b) >> 7) + cv_a, 255);
                cs_a = regs.tcc ? std::min(ct_a + cv_a, 255) : cv_a;
                break;
            case 3u: // HIGHLIGHT2
                cs_r = std::min(((ct_r * cv_r) >> 7) + cv_a, 255);
                cs_g = std::min(((ct_g * cv_g) >> 7) + cv_a, 255);
                cs_b = std::min(((ct_b * cv_b) >> 7) + cv_a, 255);
                cs_a = regs.tcc ? ct_a : cv_a;
                break;
        }
    }

    // 2) Fog: ((Cs * F) + FogCol * (256 - F)) >> 8
    if (regs.fge) {
        const Rgba8 fcol = Rgba8::unpack(regs.fog_color_rgb);
        const int f = in.fog;
        cs_r = ((cs_r * f) + int(fcol.r) * (256 - f)) >> 8;
        cs_g = ((cs_g * f) + int(fcol.g) * (256 - f)) >> 8;
        cs_b = ((cs_b * f) + int(fcol.b) * (256 - f)) >> 8;
    }

    // 3) Alpha Test + AFAIL Partial Discard
    bool write_rgb = true;
    bool write_a   = true;
    bool write_z   = !regs.zmsk;

    if (regs.ate_enabled && !eval_alpha_test(regs.atst, static_cast<uint8_t>(cs_a), regs.aref)) {
        switch (regs.afail & 3u) {
            case 0u: return;                                  // KEEP: descarta tudo
            case 1u: write_z = false; break;                  // FB_ONLY
            case 2u: write_rgb = false; write_a = false; break; // ZB_ONLY
            case 3u: write_a = false;   write_z = false; break; // RGB_ONLY
        }
    }

    const Rgba8 cd = Rgba8::unpack(fb.color);

    // 4) Destination Alpha Test (DATE): testa bit 7 do Alpha do destino ANTES de gravar Z ou Cor!
    if (regs.date_enabled) {
        const uint8_t dst_msb = (cd.a >> 7) & 1u;
        if (dst_msb != (regs.datm & 1u)) {
            return;
        }
    }

    // 5) Depth Test (ZTST)
    if (regs.zte_enabled && !eval_z_test(regs.ztst, in.z, fb.depth)) {
        return;
    }

    if (write_z) {
        fb.depth = in.z;
    }

    if (!write_rgb && !write_a) {
        return;
    }

    // 6) Alpha Blending (((A - B) * C >> 7) + D) + PABE + COLCLAMP
    int out_r = cs_r, out_g = cs_g, out_b = cs_b;
    const bool do_blend = regs.abe_enabled && (!regs.pabe_enabled || ((cs_a & 0x80) != 0));
    if (do_blend) {
        const auto pick_rgb = [&](uint8_t sel) -> std::array<int, 3> {
            if (sel == 0u) return {cs_r, cs_g, cs_b};
            if (sel == 1u) return {int(cd.r), int(cd.g), int(cd.b)};
            return {0, 0, 0};
        };
        const int factor_c = (regs.alpha_c == 0u) ? cs_a : ((regs.alpha_c == 1u) ? int(cd.a) : int(regs.alpha_fix));
        const auto A = pick_rgb(regs.alpha_a);
        const auto B = pick_rgb(regs.alpha_b);
        const auto D = pick_rgb(regs.alpha_d);

        const int br = (((A[0] - B[0]) * factor_c) >> 7) + D[0];
        const int bg = (((A[1] - B[1]) * factor_c) >> 7) + D[1];
        const int bb = (((A[2] - B[2]) * factor_c) >> 7) + D[2];

        if (regs.colclamp_enabled) {
            out_r = std::clamp(br, 0, 255);
            out_g = std::clamp(bg, 0, 255);
            out_b = std::clamp(bb, 0, 255);
        } else {
            out_r = br & 0xFF;
            out_g = bg & 0xFF;
            out_b = bb & 0xFF;
        }
    }

    // 7) Alpha Correction (FBA: bitwise OR 0x80)
    int out_a = cs_a;
    if (regs.fba_enabled) {
        out_a |= 0x80;
    }

    const Rgba8 candidate{
        write_rgb ? static_cast<uint8_t>(out_r) : cd.r,
        write_rgb ? static_cast<uint8_t>(out_g) : cd.g,
        write_rgb ? static_cast<uint8_t>(out_b) : cd.b,
        write_a   ? static_cast<uint8_t>(out_a) : cd.a,
    };

    // 8) FRAME.FBMSK (1 = protege bit existente, 0 = grava novo bit)
    const uint32_t packed_new = candidate.pack();
    fb.color = (fb.color & regs.fb_mask) | (packed_new & ~regs.fb_mask);
}

// Expansor sem Geometry Shader para primitiva GS SPRITE (2 vértices -> 4 vértices + 6 índices, flat attribute de v1!)
struct SpriteQuadExpansion {
    std::array<ps2::gs_vk::GsVertexHighRes, 4> verts{};
    std::array<uint16_t, 6> indices{0, 1, 2, 2, 1, 3};
};

[[nodiscard]] inline SpriteQuadExpansion expand_gs_sprite_no_geom_shader(
    const ps2::gs_vk::GsVertexHighRes& v0,
    const ps2::gs_vk::GsVertexHighRes& v1) noexcept
{
    SpriteQuadExpansion out{};
    // No GS, um SPRITE usa (x0,y0)-(x1,y1) e (s0,t0)-(s1,t1), mas Z, Q, Cor RGBA e Fog vêm SEMPRE de v1 (flat)!
    const float xs[2]{v0.pos_xy[0], v1.pos_xy[0]};
    const float ys[2]{v0.pos_xy[1], v1.pos_xy[1]};
    const float ss[2]{v0.st[0],     v1.st[0]};
    const float ts[2]{v0.st[1],     v1.st[1]};

    for (int corner = 0; corner < 4; ++corner) {
        const int ix = corner & 1;
        const int iy = (corner >> 1) & 1;
        auto& dst       = out.verts[static_cast<std::size_t>(corner)];
        dst.pos_xy[0]   = xs[ix];
        dst.pos_xy[1]   = ys[iy];
        dst.pos_z       = v1.pos_z;
        dst.q           = v1.q;
        dst.st[0]       = ss[ix];
        dst.st[1]       = ts[iy];
        dst.rgba        = v1.rgba;
        dst.fog_flags   = v1.fog_flags & ~0x100u; // Força IIP = 0 (Flat) em SPRITE!
    }
    return out;
}

// Acumulador de Uber-Batching via BDA (gl_BaseInstance indexando GsPrimitiveState)
struct IndirectDrawCmd {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t  vertex_offset;
    uint32_t first_instance; // == índice em StateBuffer::states[]!
};

class UberBatchBuilder {
public:
    bool active_interlock_mode = false;
    uint32_t pipeline_flushes  = 0;
    std::vector<ps2::gs_vk::GsPrimitiveState> states;
    std::vector<IndirectDrawCmd>              indirect_cmds;

    void submit_subdraw(bool needs_interlock, const ps2::gs_vk::GsPrimitiveState& st,
                        uint32_t first_idx, uint32_t idx_count) {
        if (!indirect_cmds.empty() && needs_interlock != active_interlock_mode) {
            ++pipeline_flushes;
        }
        active_interlock_mode = needs_interlock;

        uint32_t state_idx = 0;
        if (!states.empty() && states.back() == st) {
            state_idx = static_cast<uint32_t>(states.size() - 1);
            // Se o estado é idêntico e os índices são contíguos, funde na própria draw call anterior!
            auto& prev = indirect_cmds.back();
            if (prev.first_index + prev.index_count == first_idx && prev.first_instance == state_idx) {
                prev.index_count += idx_count;
                return;
            }
        } else {
            state_idx = static_cast<uint32_t>(states.size());
            states.push_back(st);
        }

        indirect_cmds.push_back(IndirectDrawCmd{
            .index_count    = idx_count,
            .instance_count = 1u,
            .first_index    = first_idx,
            .vertex_offset  = 0,
            .first_instance = state_idx,
        });
    }
};

} // namespace ps2::gs_oracle

// ============================================================================
// SUITE 1: COMBINADOR DE TEXTURA TFX (ESCALA 0x80) & FOG
// ============================================================================

TEST(GsPixelPipelineTest, TfxModulateDecalHighlightAndHighlight2Follow0x80UnityScale) {
    using namespace ps2::gs_oracle;
    ps2::gs_vk::GsContextRegs regs{};
    regs.tme = true;

    PixelSampleInput sample{};
    // Cor de vértice = {0x80 (1.0), 0xFF (~1.992), 0x40 (0.5), Alpha = 0x60}
    sample.vertex_col = Rgba8{0x80, 0xFF, 0x40, 0x60};
    // Textura = {200, 200, 200, Alpha = 0x80}
    sample.tex_col    = Rgba8{200, 200, 200, 0x80};
    sample.z          = 1000;

    // 1) MODULATE com TCC = 1:
    //    R = (200 * 128) >> 7 = 200
    //    G = min((200 * 255) >> 7 = 398, 255) = 255 (overbright 2x saturado!)
    //    B = (200 * 64) >> 7 = 100
    //    A = (128 * 96) >> 7 = 96 (0x60)
    regs.tfx = 0;
    regs.tcc = true;
    FramebufferPixel fb{};
    shade_gs_pixel(regs, sample, fb);
    Rgba8 out = Rgba8::unpack(fb.color);
    EXPECT_EQ(out.r, 200u);
    EXPECT_EQ(out.g, 255u);
    EXPECT_EQ(out.b, 100u);
    EXPECT_EQ(out.a, 0x60u);

    // 2) DECAL com TCC = 0 (usa RGB da textura, mas mantém Alpha do vértice!)
    regs.tfx = 1;
    regs.tcc = false;
    fb = {};
    shade_gs_pixel(regs, sample, fb);
    out = Rgba8::unpack(fb.color);
    EXPECT_EQ(out.r, 200u);
    EXPECT_EQ(out.g, 200u);
    EXPECT_EQ(out.b, 200u);
    EXPECT_EQ(out.a, 0x60u);

    // 3) HIGHLIGHT (TFX=2, TCC=1): RGB soma Cv.a (0x60 = 96); Alpha = min(Ct.a + Cv.a, 255) = 128 + 96 = 224!
    regs.tfx = 2;
    regs.tcc = true;
    fb = {};
    shade_gs_pixel(regs, sample, fb);
    out = Rgba8::unpack(fb.color);
    EXPECT_EQ(out.r, 255u); // min(200 + 96, 255)
    EXPECT_EQ(out.b, 196u); // 100 + 96
    EXPECT_EQ(out.a, 224u); // Ct.a (128) + Cv.a (96)

    // 4) HIGHLIGHT2 (TFX=3, TCC=1): RGB idêntico ao HIGHLIGHT, mas Alpha = Ct.a (128)!
    regs.tfx = 3;
    regs.tcc = true;
    fb = {};
    shade_gs_pixel(regs, sample, fb);
    out = Rgba8::unpack(fb.color);
    EXPECT_EQ(out.b, 196u);
    EXPECT_EQ(out.a, 128u);
}

TEST(GsPixelPipelineTest, FogInterpolatesWith8BitFixedShift) {
    using namespace ps2::gs_oracle;
    ps2::gs_vk::GsContextRegs regs{};
    regs.fge           = true;
    regs.fog_color_rgb = Rgba8{40, 80, 200, 0}.pack();

    PixelSampleInput sample{};
    sample.vertex_col = Rgba8{200, 160, 40, 128};
    sample.fog        = 128; // 50% entre Cs e FogCol: ((200*128 + 40*128) >> 8) = 120
    sample.z          = 100;

    FramebufferPixel fb{};
    shade_gs_pixel(regs, sample, fb);
    const Rgba8 out = Rgba8::unpack(fb.color);
    EXPECT_EQ(out.r, 120u);
    EXPECT_EQ(out.g, 120u);
    EXPECT_EQ(out.b, 120u);
}

// ============================================================================
// SUITE 2: BLENDING 0x80..0xFF, COLCLAMP vs WRAPPING 8-BIT, PABE & FBA
// ============================================================================

TEST(GsPixelPipelineTest, BlendingOverbrightAndModular8BitColorWrappingWhenColclampDisabled) {
    using namespace ps2::gs_oracle;
    ps2::gs_vk::GsContextRegs regs{};
    regs.abe_enabled = true;
    // Fórmula padrão: ((Cs - Cd) * As >> 7) + Cd -> A=0(Cs), B=1(Cd), C=0(As), D=1(Cd)
    regs.alpha_a = 0; regs.alpha_b = 1; regs.alpha_c = 0; regs.alpha_d = 1;

    // 1) Extrapolação Overbright com As = 0xFF (255 -> ~1.992x) e COLCLAMP = 1:
    //    Cs = 180, Cd = 100 -> ((180 - 100) * 255 >> 7) + 100 = (20400 >> 7) + 100 = 159 + 100 = 259 -> clamp 255!
    //    Canal G subtrativo: Cs = 20, Cd = 100 -> ((-80 * 255) >> 7) + 100 = -160 + 100 = -60 -> clamp 0!
    regs.colclamp_enabled = true;
    FramebufferPixel fb{Rgba8{100, 100, 50, 0x80}.pack(), 10};
    PixelSampleInput sample{Rgba8{180, 20, 90, 0xFF}, {}, 255, 20};
    shade_gs_pixel(regs, sample, fb);
    Rgba8 out = Rgba8::unpack(fb.color);
    EXPECT_EQ(out.r, 255u);
    EXPECT_EQ(out.g, 0u);

    // 2) Mesmo cálculo com COLCLAMP = 0 (Wrapping Modular de 8 bits do hardware GS!):
    //    R = 259 & 0xFF == 3!
    //    G = (-60) & 0xFF == 196!
    regs.colclamp_enabled = false;
    fb = FramebufferPixel{Rgba8{100, 100, 50, 0x80}.pack(), 10};
    shade_gs_pixel(regs, sample, fb);
    out = Rgba8::unpack(fb.color);
    EXPECT_EQ(out.r, 3u);
    EXPECT_EQ(out.g, 196u);
}

TEST(GsPixelPipelineTest, PabeConditionalBlendingAndFbaBitwiseOrMsb) {
    using namespace ps2::gs_oracle;
    ps2::gs_vk::GsContextRegs regs{};
    regs.abe_enabled  = true;
    regs.pabe_enabled = true; // Só faz blend se bit 7 de Cs.a == 1!
    regs.fba_enabled  = true; // Faz OR 0x80 no Alpha gravado (preservando bits 0..6!)
    // Blend aditivo puro: (Cs - 0) * FIX(0x80) >> 7 + Cd == Cs + Cd
    regs.alpha_a = 0; regs.alpha_b = 2; regs.alpha_c = 2; regs.alpha_d = 1; regs.alpha_fix = 0x80;

    // Pixel A: Cs.a = 0x15 (bit 7 == 0) -> PABE desliga o blending (grava Cs.rgb puro!), e FBA grava 0x15 | 0x80 = 0x95!
    FramebufferPixel fb_a{Rgba8{50, 50, 50, 0x00}.pack(), 0};
    shade_gs_pixel(regs, PixelSampleInput{Rgba8{100, 110, 120, 0x15}, {}, 255, 10}, fb_a);
    const Rgba8 out_a = Rgba8::unpack(fb_a.color);
    EXPECT_EQ(out_a.r, 100u); // Sem soma com Cd (50)!
    EXPECT_EQ(out_a.a, 0x95u); // 0x15 | 0x80 == 0x95 (NÃO 0xFF como alphaToOne faria!)

    // Pixel B: Cs.a = 0x85 (bit 7 == 1) -> PABE ativa o blending (100 + 50 = 150)!
    FramebufferPixel fb_b{Rgba8{50, 50, 50, 0x00}.pack(), 0};
    shade_gs_pixel(regs, PixelSampleInput{Rgba8{100, 110, 120, 0x85}, {}, 255, 10}, fb_b);
    const Rgba8 out_b = Rgba8::unpack(fb_b.color);
    EXPECT_EQ(out_b.r, 150u);
    EXPECT_EQ(out_b.a, 0x85u);
}

// ============================================================================
// SUITE 3: AFAIL PARCIAL (KEEP/FB_ONLY/ZB_ONLY/RGB_ONLY), DATE & FBMSK
// ============================================================================

TEST(GsPixelPipelineTest, PartialAlphaTestDiscardModesAfailAndFbmskBitplanes) {
    using namespace ps2::gs_oracle;
    ps2::gs_vk::GsContextRegs regs{};
    regs.ate_enabled = true;
    regs.atst        = 5;    // GEQUAL
    regs.aref        = 0x80; // Exige Cs.a >= 0x80; vamos enviar Cs.a = 0x20 para REPROVAR no Alpha Test!

    const FramebufferPixel initial{Rgba8{10, 20, 30, 0xAA}.pack(), 500u};
    const PixelSampleInput failing_px{Rgba8{200, 210, 220, 0x20}, {}, 255, 900u};

    // 0) AFAIL = KEEP (0): nem Cor nem Z mudam
    regs.afail = 0;
    FramebufferPixel fb0 = initial;
    shade_gs_pixel(regs, failing_px, fb0);
    EXPECT_EQ(fb0.color, initial.color);
    EXPECT_EQ(fb0.depth, 500u);

    // 1) AFAIL = FB_ONLY (1): atualiza Cor+Alpha, mas NÃO atualiza Z!
    regs.afail = 1;
    FramebufferPixel fb1 = initial;
    shade_gs_pixel(regs, failing_px, fb1);
    EXPECT_EQ(Rgba8::unpack(fb1.color).r, 200u);
    EXPECT_EQ(Rgba8::unpack(fb1.color).a, 0x20u);
    EXPECT_EQ(fb1.depth, 500u);

    // 2) AFAIL = ZB_ONLY (2): atualiza Z (900 >= 500), mas mantém Cor+Alpha intocados!
    regs.afail = 2;
    FramebufferPixel fb2 = initial;
    shade_gs_pixel(regs, failing_px, fb2);
    EXPECT_EQ(fb2.color, initial.color);
    EXPECT_EQ(fb2.depth, 900u);

    // 3) AFAIL = RGB_ONLY (3): atualiza RGB, mas preserva Alpha de destino (0xAA) e preserva Z (500)!
    regs.afail = 3;
    FramebufferPixel fb3 = initial;
    shade_gs_pixel(regs, failing_px, fb3);
    EXPECT_EQ(Rgba8::unpack(fb3.color).r, 200u);
    EXPECT_EQ(Rgba8::unpack(fb3.color).a, 0xAAu);
    EXPECT_EQ(fb3.depth, 500u);

    // 4) FBMSK sub-canal (0xFF0F0F0F: protege Alpha inteiro e os nibbles baixos de R, G e B!)
    regs.ate_enabled = false;
    regs.fb_mask     = 0xFF0F0F0Fu;
    FramebufferPixel fb4{0xCC152A3Fu, 100u};
    shade_gs_pixel(regs, PixelSampleInput{Rgba8{0xE0, 0xD0, 0xB0, 0x11}, {}, 255, 200u}, fb4);
    // Novo RGB pega nibble alto de {0xB0, 0xD0, 0xE0} e mantém nibble baixo de {0x15, 0x2A, 0x3F}, Alpha mantém 0xCC!
    EXPECT_EQ(fb4.color, 0xCCB5DAEFu);
}

TEST(GsPixelPipelineTest, MultiPrimitiveOrderedSequenceWithDateStencilAndZbOnlyOccluder) {
    using namespace ps2::gs_oracle;

    // Simula 4 triângulos sobrepostos no MESMO pixel validando ordenação estrita ROV / Fragment Interlock:
    FramebufferPixel fb{Rgba8{0, 0, 0, 0x00}.pack(), 100u};

    // Passada 1: Geometria base em Z=500 grava RGB={40,40,40} com FBA=1 (seta bit 7 do destino -> Ad = 0x80)
    ps2::gs_vk::GsContextRegs p1{};
    p1.fba_enabled = true;
    shade_gs_pixel(p1, PixelSampleInput{Rgba8{40, 40, 40, 0x00}, {}, 255, 500u}, fb);
    EXPECT_EQ(Rgba8::unpack(fb.color).a, 0x80u);
    EXPECT_EQ(fb.depth, 500u);

    // Passada 2: Volume de sombra/máscara com DATE=1, DATM=0 -> DEVE SER REJEITADO porque bit 7 do destino == 1!
    ps2::gs_vk::GsContextRegs p2{};
    p2.date_enabled = true;
    p2.datm         = 0;
    shade_gs_pixel(p2, PixelSampleInput{Rgba8{255, 0, 0, 0x80}, {}, 255, 9999u}, fb);
    EXPECT_EQ(Rgba8::unpack(fb.color).r, 40u);
    EXPECT_EQ(fb.depth, 500u); // DATE rejeita antes da escrita de Z!

    // Passada 3: Oclusor invisível (ATE=1, ATST=NEVER, AFAIL=ZB_ONLY) com DATE=1, DATM=1 -> passa DATE e grava SÓ Z=2000!
    ps2::gs_vk::GsContextRegs p3{};
    p3.date_enabled = true;
    p3.datm         = 1;
    p3.ate_enabled  = true;
    p3.atst         = 0; // NEVER
    p3.afail        = 2; // ZB_ONLY
    shade_gs_pixel(p3, PixelSampleInput{Rgba8{255, 255, 255, 0x80}, {}, 255, 2000u}, fb);
    EXPECT_EQ(Rgba8::unpack(fb.color).r, 40u); // Cor preservada!
    EXPECT_EQ(fb.depth, 2000u);                // Z avançou para 2000!

    // Passada 4: Partícula em Z=1500 (< 2000) com ZTST=GEQUAL -> bloqueada pelo Z=2000 gravado pelo AFAIL=ZB_ONLY!
    ps2::gs_vk::GsContextRegs p4{};
    p4.ztst = 2; // GEQUAL
    shade_gs_pixel(p4, PixelSampleInput{Rgba8{0, 255, 0, 0x80}, {}, 255, 1500u}, fb);
    EXPECT_EQ(Rgba8::unpack(fb.color).g, 40u);
}

// ============================================================================
// SUITE 4: SELETOR FAST-PATH vs INTERLOCK, EXPANSÃO SPRITE E UBER-BATCHING BDA
// ============================================================================

TEST(VkGsRendererRoutingTest, FastPathVsInterlockSelectorClassifiesAllGsHazardsAccurately) {
    using namespace ps2::gs_vk;

    // Geometria 3D opaca ou com Alpha Test KEEP padrão -> Fast-Path (Hardware Early-Z!)
    GsContextRegs opaque{};
    opaque.ate_enabled = true;
    opaque.atst        = 5; // GEQUAL
    opaque.afail       = 0; // KEEP
    opaque.fb_mask     = 0xFF000000u; // Máscara de byte inteiro (PSMCT24) cabe em ColorWriteMask!
    EXPECT_FALSE(requires_interlock_pipeline(opaque));

    // Blend padrão com COLCLAMP=1 e fator As (alpha_c=0) -> Fast-Path (Dual-Source Blending!)
    GsContextRegs simple_blend = opaque;
    simple_blend.abe_enabled      = true;
    simple_blend.colclamp_enabled = true;
    simple_blend.alpha_c          = 0;
    EXPECT_FALSE(requires_interlock_pipeline(simple_blend));

    // Casos que OBRIGATORIAMENTE exigem VK_EXT_fragment_shader_interlock:
    GsContextRegs c_wrap = simple_blend; c_wrap.colclamp_enabled = false;
    EXPECT_TRUE(requires_interlock_pipeline(c_wrap));

    GsContextRegs c_date = opaque; c_date.date_enabled = true;
    EXPECT_TRUE(requires_interlock_pipeline(c_date));

    GsContextRegs c_pabe = simple_blend; c_pabe.pabe_enabled = true;
    EXPECT_TRUE(requires_interlock_pipeline(c_pabe));

    GsContextRegs c_fba = opaque; c_fba.fba_enabled = true;
    EXPECT_TRUE(requires_interlock_pipeline(c_fba));

    GsContextRegs c_afail = opaque; c_afail.afail = 2; // ZB_ONLY
    EXPECT_TRUE(requires_interlock_pipeline(c_afail));

    GsContextRegs c_bitmask = opaque; c_bitmask.fb_mask = 0x0F0F0F0Fu; // Sub-byte bitplane!
    EXPECT_TRUE(requires_interlock_pipeline(c_bitmask));

    GsContextRegs c_dst_alpha = simple_blend; c_dst_alpha.alpha_c = 1; // Ad em escala 0x80!
    EXPECT_TRUE(requires_interlock_pipeline(c_dst_alpha));
}

TEST(VkGsRendererRoutingTest, SpriteExpansionLatchesFlatAttributesFromV1AndUberBatchCoalescesStates) {
    using namespace ps2::gs_vk;
    using namespace ps2::gs_oracle;

    GsVertexHighRes v0{
        .pos_xy    = {10.0f, 20.0f},
        .pos_z     = 111.0f,
        .q         = 0.5f,
        .st        = {0.0f, 0.0f},
        .rgba      = 0x11111111u,
        .fog_flags = 0x100u | 10u, // Gouraud bit set em v0 (deve ser forçado p/ Flat no SPRITE!)
    };
    GsVertexHighRes v1{
        .pos_xy    = {110.0f, 220.0f},
        .pos_z     = 999.0f,
        .q         = 1.0f,
        .st        = {1.0f, 1.0f},
        .rgba      = 0x80AABBCCu,
        .fog_flags = 0x100u | 240u,
    };

    const auto quad = expand_gs_sprite_no_geom_shader(v0, v1);
    // Canto superior-esquerdo (x0, y0, s0, t0), mas Z, Q, RGBA e Fog herdados de v1!
    EXPECT_FLOAT_EQ(quad.verts[0].pos_xy[0], 10.0f);
    EXPECT_FLOAT_EQ(quad.verts[0].pos_xy[1], 20.0f);
    EXPECT_FLOAT_EQ(quad.verts[0].pos_z, 999.0f);
    EXPECT_EQ(quad.verts[0].rgba, 0x80AABBCCu);
    EXPECT_EQ(quad.verts[0].fog_flags & 0xFFu, 240u);
    EXPECT_EQ((quad.verts[0].fog_flags >> 8) & 1u, 0u); // IIP == 0 (Flat) garantido!

    // Uber-Batching via BDA:
    // - Draws 1 e 2 compartilham exatamente o mesmo GsPrimitiveState -> fundidos em 1 único comando indireto (12 índices)!
    // - Draw 3 troca a textura bindless (tex_bindless_id = 42), mas permanece em Fast-Path -> zero pipeline flushes, gl_BaseInstance = 1!
    // - Draw 4 ativa Interlock -> contabiliza 1 transição de pipeline!
    UberBatchBuilder batcher;
    GsPrimitiveState st_tex1{};
    st_tex1.tex_bindless_id = 7;

    GsPrimitiveState st_tex2 = st_tex1;
    st_tex2.tex_bindless_id = 42;

    batcher.submit_subdraw(false, st_tex1, 0, 6);
    batcher.submit_subdraw(false, st_tex1, 6, 6);
    batcher.submit_subdraw(false, st_tex2, 12, 18);

    EXPECT_EQ(batcher.pipeline_flushes, 0u);
    ASSERT_EQ(batcher.states.size(), 2u);
    ASSERT_EQ(batcher.indirect_cmds.size(), 2u);
    EXPECT_EQ(batcher.indirect_cmds[0].index_count, 12u);
    EXPECT_EQ(batcher.indirect_cmds[0].first_instance, 0u);
    EXPECT_EQ(batcher.indirect_cmds[1].first_instance, 1u);

    batcher.submit_subdraw(true, st_tex2, 30, 6);
    EXPECT_EQ(batcher.pipeline_flushes, 1u);
}

// ============================================================================
// MAIN RUNNER (ATIVO QUANDO COMPILADO SEM GTEST::GTEST_MAIN)
// ============================================================================
#if !defined(PS2_USE_GTEST)
int main() {
    const auto& tests = ps2_minitest::registry();
    std::printf("[==========] Running %zu tests from PS2 Phase 5 Test Suite.\n", tests.size());

    std::size_t passed = 0;
    for (const auto& t : tests) {
        ps2_minitest::current_test_failed() = false;
        std::printf("[ RUN      ] %s.%s\n", t.suite, t.name);
        t.fn();
        if (!ps2_minitest::current_test_failed()) {
            std::printf("[       OK ] %s.%s\n", t.suite, t.name);
            ++passed;
        } else {
            std::printf("[  FAILED  ] %s.%s\n", t.suite, t.name);
        }
    }

    std::printf("[==========] %zu/%zu tests passed (%d assertion failures).\n",
                passed, tests.size(), ps2_minitest::failure_count());
    return ps2_minitest::failure_count() == 0 ? 0 : 1;
}
#endif
