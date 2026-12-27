// include/gs_vk/gs_state.hpp
#pragma once

#include <cstdint>
#include <cstring>

namespace ps2::gs_vk {

// Vértice de alta precisão de 32 bytes alimentado pela sombra pré-FTOI4 da VU1 ou GIF PATH 2/3
struct alignas(16) GsVertexHighRes {
    float    pos_xy[2]; // Coordenadas de janela GS em pixels float32
    float    pos_z;     // Profundidade float32
    float    q;         // STQ.Q
    float    st[2];     // Coordenadas S, T ou UV
    uint32_t rgba;      // R8G8B8A8 (no GS, Alpha 0x80 == 1.0)
    uint32_t fog_flags; // [7:0]=Fog, [8]=IIP (0=Flat, 1=Gouraud), [9]=UseUV
};
static_assert(sizeof(GsVertexHighRes) == 32);

// Estado por sub-batch indexado via gl_BaseInstance em Buffer Device Address (80 bytes)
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
    uint32_t _pad0 = 0u;
    uint32_t _pad1 = 0u;

    [[nodiscard]] bool operator==(const GsPrimitiveState& o) const noexcept {
        return std::memcmp(this, &o, sizeof(GsPrimitiveState)) == 0;
    }
};
static_assert(sizeof(GsPrimitiveState) == 80);

// Flags extras empacotadas em GsPrimitiveState::gs_flags para texturas HD (bits 10..23)
inline constexpr uint32_t kGsFlagHdAlphaPs2_128 = (1u << 10u); // Remapeia Ct.a de [0..255] para escala PS2 [0..128]
inline constexpr uint32_t kGsFlagHdTexture      = (1u << 11u); // Preserva offset sub-texel fracionario em REGION_REPEAT
inline constexpr uint32_t kGsFlagHdTexaScale    = (1u << 12u); // Escala Ct.a por TA0 (bits [23:16]) em PSMCT24 !AEM

// Registradores decodificados de um contexto GS (Context 1 ou 2)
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
    uint8_t  datm             = 0;
    bool     zte_enabled      = true;
    uint8_t  ztst             = 2;     // 0=NEVER, 1=ALWAYS, 2=GEQUAL, 3=GREATER

    // FRAME_1 / ZBUF_1 / FOGCOL / CLAMP_1 / SCISSOR_1
    uint32_t fb_mask          = 0x00000000u; // 1 = bit protegido, 0 = bit gravável
    bool     zmsk             = false;
    uint32_t fog_color_rgb    = 0x00000000u;
    uint32_t clamp_region[4]{0u, 0u, 0u, 0u}; // [0]: WMS/WMT/MINU/MAXU, [1]: MINV/MAXV, [2]: SCISSOR X0/X1, [3]: SCISSOR Y0/Y1

    // Empacota registradores GS nos campos de bits esperados por gs_uber.vert / gs_fast.frag / gs_interlock_rov.frag
    [[nodiscard]] constexpr GsPrimitiveState to_primitive_state(
        float xyoff_x, float xyoff_y,
        uint32_t fb_w, uint32_t fb_h,
        uint32_t tex_w = 1u, uint32_t tex_h = 1u,
        uint32_t bindless_tex_id = 0u,
        uint32_t sampler_idx = 0u,
        uint32_t semantic_tag = 0u) const noexcept
    {
        GsPrimitiveState st{};
        st.xyoffset[0]     = xyoff_x;
        st.xyoffset[1]     = xyoff_y;
        st.rt_inv_size[0]  = (fb_w > 0u) ? (1.0f / static_cast<float>(fb_w)) : 1.0f;
        st.rt_inv_size[1]  = (fb_h > 0u) ? (1.0f / static_cast<float>(fb_h)) : 1.0f;
        st.tex_inv_size[0] = (tex_w > 0u) ? (1.0f / static_cast<float>(tex_w)) : 1.0f;
        st.tex_inv_size[1] = (tex_h > 0u) ? (1.0f / static_cast<float>(tex_h)) : 1.0f;
        st.clamp_region[0] = clamp_region[0];
        st.clamp_region[1] = clamp_region[1];
        st.clamp_region[2] = clamp_region[2];
        st.clamp_region[3] = clamp_region[3];
        st.tex_bindless_id = bindless_tex_id;
        st.sampler_id      = sampler_idx;
        st.gs_flags =
            (static_cast<uint32_t>(tfx & 3u)) |
            (tcc              ? (1u << 2) : 0u) |
            (tme              ? (1u << 3) : 0u) |
            (fge              ? (1u << 4) : 0u) |
            (abe_enabled      ? (1u << 5) : 0u) |
            (pabe_enabled     ? (1u << 6) : 0u) |
            (fba_enabled      ? (1u << 7) : 0u) |
            (colclamp_enabled ? (1u << 8) : 0u) |
            (zmsk             ? (1u << 9) : 0u);
        st.alpha_reg =
            (static_cast<uint32_t>(alpha_a & 3u)) |
            (static_cast<uint32_t>(alpha_b & 3u) << 2) |
            (static_cast<uint32_t>(alpha_c & 3u) << 4) |
            (static_cast<uint32_t>(alpha_d & 3u) << 6) |
            (static_cast<uint32_t>(alpha_fix) << 8);
        st.test_reg =
            (ate_enabled ? 1u : 0u) |
            (static_cast<uint32_t>(atst & 7u) << 1) |
            (static_cast<uint32_t>(aref) << 4) |
            (static_cast<uint32_t>(afail & 3u) << 12) |
            (date_enabled ? (1u << 14) : 0u) |
            (static_cast<uint32_t>(datm & 1u) << 15) |
            (zte_enabled ? (1u << 16) : 0u) |
            (static_cast<uint32_t>(ztst & 3u) << 17);
        st.fb_mask       = fb_mask;
        st.fog_color_rgb = fog_color_rgb;
        st.recomp_tag    = semantic_tag;
        return st;
    }
};

// Registradores completos de textura, framebuffer e transferência (BITBLTBUF / TRXPOS / TRXREG / TRXDIR)
struct GsRegisterFile {
    uint8_t  prim_type = 3; // 0=Point, 1=Line, 2=LineStrip, 3=Tri, 4=TriStrip, 5=TriFan, 6=Sprite
    uint8_t  active_ctx = 0; // 0 = Context 1, 1 = Context 2
    GsContextRegs ctx[2]{};

    // XYOFFSET_1/2 em pixels (raw 12.4 / 16.0f)
    float    xyoffset[2][2]{};
    uint32_t fb_base_block[2]{0, 0};
    uint32_t fb_width_64px[2]{10, 10};
    uint32_t fb_psm[2]{0, 0};
    uint32_t zb_base_block[2]{0, 0};
    uint32_t zb_psm[2]{0x30, 0x30};

    // TEX0_1/2
    uint32_t tex_tbp0[2]{0, 0};
    uint32_t tex_tbw[2]{1, 1};
    uint32_t tex_psm[2]{0, 0};
    uint32_t tex_w[2]{64, 64};
    uint32_t tex_h[2]{64, 64};
    uint32_t tex_cbp[2]{0, 0};
    uint32_t tex_cpsm[2]{0, 0};
    uint32_t tex_csm[2]{0, 0};
    uint32_t tex_csa[2]{0, 0};

    // TEXA
    uint8_t  texa_ta0 = 0x80;
    uint8_t  texa_ta1 = 0x80;
    bool     texa_aem = false;

    // Transferência VRAM (BITBLTBUF / TRXPOS / TRXREG / TRXDIR)
    uint32_t sbp = 0, sbw = 1, spsm = 0;
    uint32_t dbp = 0, dbw = 1, dpsm = 0;
    uint32_t ssax = 0, ssay = 0, dsax = 0, dsay = 0;
    uint32_t rrw = 0, rrh = 0;
    uint32_t trxdir = 3;

    // Aplica uma escrita de 64 bits no registrador interno `reg_addr` do GS (A+D / REGLIST)
    inline void write_reg(uint8_t reg_addr, uint64_t val) noexcept {
        switch (reg_addr) {
            case 0x00u: { // PRIM
                prim_type  = static_cast<uint8_t>(val & 0x7u);
                active_ctx = static_cast<uint8_t>((val >> 9) & 1u);
                auto& c = ctx[active_ctx];
                c.iip         = ((val >> 3) & 1u) != 0u;
                c.tme         = ((val >> 4) & 1u) != 0u;
                c.fge         = ((val >> 5) & 1u) != 0u;
                c.abe_enabled = ((val >> 6) & 1u) != 0u;
                break;
            }
            case 0x06u: // TEX0_1
            case 0x07u: { // TEX0_2
                const int i = (reg_addr == 0x07u) ? 1 : 0;
                tex_tbp0[i] = static_cast<uint32_t>(val & 0x3FFFu);
                tex_tbw[i]  = static_cast<uint32_t>((val >> 14) & 0x3Fu);
                tex_psm[i]  = static_cast<uint32_t>((val >> 20) & 0x3Fu);
                tex_w[i]    = 1u << static_cast<uint32_t>((val >> 26) & 0xFu);
                tex_h[i]    = 1u << static_cast<uint32_t>((val >> 30) & 0xFu);
                ctx[i].tcc  = ((val >> 34) & 1u) != 0u;
                ctx[i].tfx  = static_cast<uint8_t>((val >> 35) & 0x3u);
                tex_cbp[i]  = static_cast<uint32_t>((val >> 37) & 0x3FFFu);
                tex_cpsm[i] = static_cast<uint32_t>((val >> 51) & 0xFu);
                tex_csm[i]  = static_cast<uint32_t>((val >> 55) & 1u);
                tex_csa[i]  = static_cast<uint32_t>((val >> 56) & 0x1Fu);
                break;
            }
            case 0x08u: // CLAMP_1
            case 0x09u: { // CLAMP_2
                const int i = (reg_addr == 0x09u) ? 1 : 0;
                const uint32_t wms  = static_cast<uint32_t>(val & 3u);
                const uint32_t wmt  = static_cast<uint32_t>((val >> 2) & 3u);
                const uint32_t minu = static_cast<uint32_t>((val >> 4) & 0x3FFu);
                const uint32_t maxu = static_cast<uint32_t>((val >> 14) & 0x3FFu);
                const uint32_t minv = static_cast<uint32_t>((val >> 24) & 0x3FFu);
                const uint32_t maxv = static_cast<uint32_t>((val >> 34) & 0x3FFu);
                ctx[i].clamp_region[0] = wms | (wmt << 2) | (minu << 4) | (maxu << 14);
                ctx[i].clamp_region[1] = minv | (maxv << 10);
                break;
            }
            case 0x18u: // XYOFFSET_1
            case 0x19u: { // XYOFFSET_2
                const int i = (reg_addr == 0x19u) ? 1 : 0;
                xyoffset[i][0] = static_cast<float>(val & 0xFFFFu) * (1.0f / 16.0f);
                xyoffset[i][1] = static_cast<float>((val >> 32) & 0xFFFFu) * (1.0f / 16.0f);
                break;
            }
            case 0x3Bu: // TEXA
                texa_ta0 = static_cast<uint8_t>(val & 0xFFu);
                texa_aem = ((val >> 15) & 1u) != 0u;
                texa_ta1 = static_cast<uint8_t>((val >> 32) & 0xFFu);
                break;
            case 0x3Du: // FOGCOL
                ctx[0].fog_color_rgb = static_cast<uint32_t>(val & 0x00FFFFFFu);
                ctx[1].fog_color_rgb = static_cast<uint32_t>(val & 0x00FFFFFFu);
                break;
            case 0x40u: // SCISSOR_1
            case 0x41u: { // SCISSOR_2
                const int i = (reg_addr == 0x41u) ? 1 : 0;
                const uint32_t x0 = static_cast<uint32_t>(val & 0x7FFu);
                const uint32_t x1 = static_cast<uint32_t>((val >> 16) & 0x7FFu);
                const uint32_t y0 = static_cast<uint32_t>((val >> 32) & 0x7FFu);
                const uint32_t y1 = static_cast<uint32_t>((val >> 48) & 0x7FFu);
                ctx[i].clamp_region[2] = x0 | (x1 << 16);
                ctx[i].clamp_region[3] = y0 | (y1 << 16);
                break;
            }
            case 0x42u: // ALPHA_1
            case 0x43u: { // ALPHA_2
                const int i = (reg_addr == 0x43u) ? 1 : 0;
                ctx[i].alpha_a   = static_cast<uint8_t>(val & 3u);
                ctx[i].alpha_b   = static_cast<uint8_t>((val >> 2) & 3u);
                ctx[i].alpha_c   = static_cast<uint8_t>((val >> 4) & 3u);
                ctx[i].alpha_d   = static_cast<uint8_t>((val >> 6) & 3u);
                ctx[i].alpha_fix = static_cast<uint8_t>((val >> 32) & 0xFFu);
                break;
            }
            case 0x46u: // COLCLAMP
                ctx[0].colclamp_enabled = (val & 1u) != 0u;
                ctx[1].colclamp_enabled = (val & 1u) != 0u;
                break;
            case 0x47u: // TEST_1
            case 0x48u: { // TEST_2
                const int i = (reg_addr == 0x48u) ? 1 : 0;
                ctx[i].ate_enabled  = (val & 1u) != 0u;
                ctx[i].atst         = static_cast<uint8_t>((val >> 1) & 7u);
                ctx[i].aref         = static_cast<uint8_t>((val >> 4) & 0xFFu);
                ctx[i].afail        = static_cast<uint8_t>((val >> 12) & 3u);
                ctx[i].date_enabled = ((val >> 14) & 1u) != 0u;
                ctx[i].datm         = static_cast<uint8_t>((val >> 15) & 1u);
                ctx[i].zte_enabled  = ((val >> 16) & 1u) != 0u;
                ctx[i].ztst         = static_cast<uint8_t>((val >> 17) & 3u);
                break;
            }
            case 0x49u: // PABE
                ctx[0].pabe_enabled = (val & 1u) != 0u;
                ctx[1].pabe_enabled = (val & 1u) != 0u;
                break;
            case 0x4Au: // FBA_1
                ctx[0].fba_enabled = (val & 1u) != 0u;
                break;
            case 0x4Bu: // FBA_2
                ctx[1].fba_enabled = (val & 1u) != 0u;
                break;
            case 0x4Cu: // FRAME_1
            case 0x4Du: { // FRAME_2
                const int i = (reg_addr == 0x4Du) ? 1 : 0;
                fb_base_block[i] = static_cast<uint32_t>((val & 0x1FFu) << 5);
                fb_width_64px[i] = static_cast<uint32_t>((val >> 16) & 0x3Fu);
                fb_psm[i]        = static_cast<uint32_t>((val >> 24) & 0x3Fu);
                ctx[i].fb_mask   = static_cast<uint32_t>((val >> 32) & 0xFFFFFFFFu);
                break;
            }
            case 0x4Eu: // ZBUF_1
            case 0x4Fu: { // ZBUF_2
                const int i = (reg_addr == 0x4Fu) ? 1 : 0;
                zb_base_block[i] = static_cast<uint32_t>((val & 0x1FFu) << 5);
                zb_psm[i]        = static_cast<uint32_t>(0x30u | ((val >> 24) & 0xFu));
                ctx[i].zmsk      = ((val >> 32) & 1u) != 0u;
                break;
            }
            case 0x50u: // BITBLTBUF
                sbp  = static_cast<uint32_t>(val & 0x3FFFu);
                sbw  = static_cast<uint32_t>((val >> 16) & 0x3Fu);
                spsm = static_cast<uint32_t>((val >> 24) & 0x3Fu);
                dbp  = static_cast<uint32_t>((val >> 32) & 0x3FFFu);
                dbw  = static_cast<uint32_t>((val >> 48) & 0x3Fu);
                dpsm = static_cast<uint32_t>((val >> 56) & 0x3Fu);
                break;
            case 0x51u: // TRXPOS
                ssax = static_cast<uint32_t>(val & 0x7FFu);
                ssay = static_cast<uint32_t>((val >> 16) & 0x7FFu);
                dsax = static_cast<uint32_t>((val >> 32) & 0x7FFu);
                dsay = static_cast<uint32_t>((val >> 48) & 0x7FFu);
                break;
            case 0x52u: // TRXREG
                rrw = static_cast<uint32_t>(val & 0xFFFu);
                rrh = static_cast<uint32_t>((val >> 32) & 0xFFFu);
                break;
            case 0x53u: // TRXDIR
                trxdir = static_cast<uint32_t>(val & 0x3u);
                break;
            default:
                break;
        }
    }
};

// Predicado exato da Especificação §5.4 para roteamento Fast-Path Raster vs Interlock-Path (ROV)
[[nodiscard]] constexpr bool requires_interlock_pipeline(const GsContextRegs& r) noexcept {
    if (r.date_enabled) return true;
    if (r.pabe_enabled) return true;
    if (r.fba_enabled)  return true;
    if (r.ate_enabled && r.afail != 0u) return true;
    if (r.fb_mask != 0u) {
        const auto is_full_byte = [](uint32_t byte_m) constexpr { return byte_m == 0x00u || byte_m == 0xFFu; };
        if (!is_full_byte(r.fb_mask & 0xFFu) ||
            !is_full_byte((r.fb_mask >> 8) & 0xFFu) ||
            !is_full_byte((r.fb_mask >> 16) & 0xFFu) ||
            !is_full_byte((r.fb_mask >> 24) & 0xFFu)) {
            return true;
        }
    }
    if (r.abe_enabled) {
        if (!r.colclamp_enabled) return true;
        if (r.alpha_c == 1u) return true;
        if (r.alpha_c == 2u && r.alpha_fix > 0x80u) return true;
    }
    return false;
}

enum class FastRopBlendMode : uint8_t {
    Opaque       = 0u, // ABE=0 (ou blend desabilitado)
    Alpha        = 1u, // (Cs - Cd) * C + Cd, C <= 0x80 (Dual-Source SRC1_COLOR / ONE_MINUS_SRC1_COLOR)
    Additive     = 2u, // (Cs - 0) * C + Cd, C in 0..0xFF (pre-multiplicado >> 7 em out_color)
    Subtractive  = 3u, // (0 - Cs) * C + Cd, C in 0..0xFF (pre-multiplicado em out_color, REVERSE_SUBTRACT)
    RevAlpha     = 4u, // (Cd - Cs) * C + Cs = Cs * (1 - f) + Cd * f, C <= 0x80 (ONE_MINUS_SRC1_COLOR / SRC1_COLOR)
    DstAttenuate = 5u, // (0 - Cd) * C + Cd = Cd * (1 - f), C <= 0x80 (ZERO / ONE_MINUS_SRC1_COLOR)
    SrcModulate  = 6u, // (Cs - 0) * C + 0 = Cs * f, C in 0..0xFF (pre-multiplicado >> 7 em out_color, ONE / ZERO)
};

struct FastRopKey {
    uint8_t blend_mode = 0u; // FastRopBlendMode (0..6)
    uint8_t write_mask = 0u; // 0=RGBA, 1=RGB, 2=A, 3=None
    uint8_t early_z    = 0u; // 1 quando ATE==0 || ATST==ALWAYS (zero discard)

    [[nodiscard]] constexpr uint32_t index() const noexcept {
        return (static_cast<uint32_t>(blend_mode & 7u) << 3) |
               (static_cast<uint32_t>(write_mask & 3u) << 1) |
               static_cast<uint32_t>(early_z & 1u);
    }
    [[nodiscard]] constexpr bool operator==(const FastRopKey& o) const noexcept = default;
};

static constexpr uint32_t kFastRopPipelineCount = 64u;

// Predicado estrito da Etapa 5.1 para roteamento Fast-Path Hardware ROP vs ROV (FragmentShaderPixelInterlockEXT).
// Mantem requires_interlock_pipeline() inalterado para o contrato de ps2_phase5_tests.cpp.
[[nodiscard]] constexpr bool can_use_hardware_rop_fast_path(
    const GsContextRegs& r,
    uint32_t zpsm,
    bool dual_src_blend_supported,
    bool src_alpha_le_128,
    FastRopKey& out_key) noexcept
{
    if (r.date_enabled || r.pabe_enabled) return false;
    // AFAIL != KEEP (FB_ONLY / ZB_ONLY / RGB_ONLY) exige escrita parcial de Cor/Z no ROV
    if (r.ate_enabled && r.atst != 1u && r.afail != 0u) return false;

    uint8_t wmask = 0u;
    switch (r.fb_mask) {
        case 0x00000000u: wmask = 0u; break; // R|G|B|A
        case 0xFF000000u: wmask = 1u; break; // R|G|B
        case 0x00FFFFFFu: wmask = 2u; break; // A
        case 0xFFFFFFFFu: wmask = 3u; break; // 0
        default:          return false;      // Mascara parcial de bits permanece no ROV
    }

    // PSMZ24 (0x31), PSMZ16 (0x32), PSMZ16S (0x3A) cabem bit-exact na mantissa de 24 bits de D32_SFLOAT
    const uint32_t zp = zpsm & 0x3Fu;
    if (zp != 0x31u && zp != 0x32u && zp != 0x3Au) return false;

    FastRopBlendMode bmode = FastRopBlendMode::Opaque;
    if (r.abe_enabled) {
        if (!dual_src_blend_supported || !r.colclamp_enabled) return false;
        if (r.alpha_c != 0u && r.alpha_c != 2u) return false; // Ad (1) ou reservado (3) -> ROV

        if (r.alpha_a == 0u && r.alpha_b == 1u && r.alpha_d == 1u) {
            if (r.alpha_c == 2u) {
                if (r.alpha_fix > 0x80u) return false;
            } else {
                const bool ate_caps_alpha =
                    r.ate_enabled &&
                    ((r.atst == 2u && r.aref <= 0x81u) ||
                     ((r.atst == 3u || r.atst == 4u) && r.aref <= 0x80u));
                if (!src_alpha_le_128 && !ate_caps_alpha) return false;
            }
            bmode = FastRopBlendMode::Alpha;
        } else if (r.alpha_a == 0u && r.alpha_b == 2u && r.alpha_d == 1u) {
            bmode = FastRopBlendMode::Additive;
        } else if (r.alpha_a == 2u && r.alpha_b == 0u && r.alpha_d == 1u) {
            bmode = FastRopBlendMode::Subtractive;
        } else {
            return false;
        }
    }

    out_key.blend_mode = static_cast<uint8_t>(bmode);
    out_key.write_mask = wmask;
    out_key.early_z    = (!r.ate_enabled || r.atst == 1u) ? 1u : 0u;
    return true;
}

enum class AteRangeOutcome : uint8_t { AlwaysPass = 0u, AlwaysFail = 1u, Mixed = 2u };

[[nodiscard]] constexpr AteRangeOutcome eval_ate_range(
    uint8_t atst, uint8_t aref, uint8_t min_a, uint8_t max_a) noexcept
{
    switch (atst & 7u) {
        case 0u: return AteRangeOutcome::AlwaysFail; // NEVER
        case 1u: return AteRangeOutcome::AlwaysPass; // ALWAYS
        case 2u: // LESS
            if (max_a < aref) return AteRangeOutcome::AlwaysPass;
            return (min_a >= aref) ? AteRangeOutcome::AlwaysFail : AteRangeOutcome::Mixed;
        case 3u: // LEQUAL
            if (max_a <= aref) return AteRangeOutcome::AlwaysPass;
            return (min_a > aref) ? AteRangeOutcome::AlwaysFail : AteRangeOutcome::Mixed;
        case 4u: // EQUAL
            if (min_a == aref && max_a == aref) return AteRangeOutcome::AlwaysPass;
            return (max_a < aref || min_a > aref) ? AteRangeOutcome::AlwaysFail : AteRangeOutcome::Mixed;
        case 5u: // GEQUAL
            if (min_a >= aref) return AteRangeOutcome::AlwaysPass;
            return (max_a < aref) ? AteRangeOutcome::AlwaysFail : AteRangeOutcome::Mixed;
        case 6u: // GREATER
            if (min_a > aref) return AteRangeOutcome::AlwaysPass;
            return (max_a <= aref) ? AteRangeOutcome::AlwaysFail : AteRangeOutcome::Mixed;
        default: // NOTEQUAL
            if (max_a < aref || min_a > aref) return AteRangeOutcome::AlwaysPass;
            return (min_a == aref && max_a == aref) ? AteRangeOutcome::AlwaysFail : AteRangeOutcome::Mixed;
    }
}

[[nodiscard]] constexpr uint8_t invert_atst(uint8_t atst) noexcept {
    constexpr uint8_t kInv[8]{1u, 0u, 5u, 6u, 7u, 2u, 3u, 4u};
    return kInv[atst & 7u];
}

struct FastRopPass {
    FastRopKey key{};
    bool       ate_enabled = false;
    uint8_t    atst        = 1u;
    bool       write_z     = false;
};

struct FastRopPlan {
    bool        supported  = false;
    uint8_t     pass_count = 0u; // 0=no-op, 1=single-pass, 2=two-pass (AFAIL=FB_ONLY/RGB_ONLY)
    FastRopPass pass[2]{};
};

// Planejador da Etapa 6.2: inclui AFAIL=FB_ONLY e AFAIL=RGB_ONLY no Hardware ROP (0, 1 ou 2 passadas
// no mesmo dyn_rp, zero ping-pong Fast<->ROV). Mantem requires_interlock_pipeline e
// can_use_hardware_rop_fast_path inalterados para compatibilidade com os testes anteriores.
[[nodiscard]] constexpr FastRopPlan plan_hardware_rop_fast_path(
    const GsContextRegs& r,
    uint32_t zpsm,
    bool dual_src_blend_supported,
    uint8_t min_src_alpha,
    uint8_t max_src_alpha) noexcept
{
    FastRopPlan plan{};
    if (r.date_enabled || r.pabe_enabled) return plan;

    uint8_t wmask = 0u;
    switch (r.fb_mask) {
        case 0x00000000u: wmask = 0u; break; // R|G|B|A
        case 0xFF000000u: wmask = 1u; break; // R|G|B
        case 0x00FFFFFFu: wmask = 2u; break; // A
        case 0xFFFFFFFFu: wmask = 3u; break; // 0
        default:          return plan;
    }

    const uint32_t zp = zpsm & 0x3Fu;
    const bool zpsm_hw_d32_compatible = (zp == 0x31u || zp == 0x32u || zp == 0x3Au);
    const bool z_test_reads_depth     = r.zte_enabled && (r.ztst != 1u);
    if (!zpsm_hw_d32_compatible && z_test_reads_depth) return plan;

    const AteRangeOutcome ate_out = r.ate_enabled
                                        ? eval_ate_range(r.atst, r.aref, min_src_alpha, max_src_alpha)
                                        : AteRangeOutcome::AlwaysPass;
    if (r.ate_enabled && ate_out != AteRangeOutcome::AlwaysPass && r.afail == 2u) {
        return plan; // AFAIL=ZB_ONLY permanece no ROV
    }
    if (r.ate_enabled && ate_out == AteRangeOutcome::AlwaysFail && r.afail == 0u) {
        plan.supported = true; // Nenhum pixel sobrevive (no-op)
        return plan;
    }

    FastRopBlendMode bmode = FastRopBlendMode::Opaque;
    if (r.abe_enabled) {
        if (!dual_src_blend_supported || !r.colclamp_enabled) return plan;
        if (r.alpha_c != 0u && r.alpha_c != 2u) return plan;

        auto blend_factor_le_128 = [&]() constexpr noexcept -> bool {
            if (r.alpha_c == 2u) {
                return r.alpha_fix <= 0x80u;
            }
            // Em AFAIL=FB_ONLY/RGB_ONLY, pixels que falham no ATE ainda sao misturados; so KEEP limita As!
            const bool ate_caps_alpha =
                r.ate_enabled && r.afail == 0u &&
                ((r.atst == 2u && r.aref <= 0x81u) ||
                 ((r.atst == 3u || r.atst == 4u) && r.aref <= 0x80u));
            return (max_src_alpha <= 0x80u) || ate_caps_alpha;
        };

        if (r.alpha_a == 0u && r.alpha_b == 1u && r.alpha_d == 1u) {
            if (!blend_factor_le_128()) return plan;
            bmode = FastRopBlendMode::Alpha;
        } else if (r.alpha_a == 0u && r.alpha_b == 2u && r.alpha_d == 1u) {
            bmode = FastRopBlendMode::Additive;
        } else if (r.alpha_a == 2u && r.alpha_b == 0u && r.alpha_d == 1u) {
            bmode = FastRopBlendMode::Subtractive;
        } else if (r.alpha_a == 1u && r.alpha_b == 0u && r.alpha_d == 0u) {
            if (!blend_factor_le_128()) return plan;
            bmode = FastRopBlendMode::RevAlpha;
        } else if (r.alpha_a == 2u && r.alpha_b == 1u && r.alpha_d == 1u) {
            if (!blend_factor_le_128()) return plan;
            bmode = FastRopBlendMode::DstAttenuate;
        } else if (r.alpha_a == 0u && r.alpha_b == 2u && r.alpha_d == 2u) {
            bmode = FastRopBlendMode::SrcModulate;
        } else {
            return plan;
        }
    }

    auto add_pass = [&](uint8_t pm, bool ate, uint8_t atst, bool wz) constexpr noexcept {
        if (pm == 3u && !wz) return;
        const uint8_t ez = (!ate || atst == 1u) ? 1u : 0u;
        plan.pass[plan.pass_count++] = FastRopPass{
            FastRopKey{static_cast<uint8_t>(bmode), pm, ez}, ate, static_cast<uint8_t>(atst & 7u), wz};
    };

    const uint8_t rgb_only_mask = (wmask == 0u) ? 1u : ((wmask == 2u) ? 3u : wmask);
    if (!r.ate_enabled || ate_out == AteRangeOutcome::AlwaysPass) {
        add_pass(wmask, false, 1u, !r.zmsk);
    } else if (ate_out == AteRangeOutcome::AlwaysFail) {
        add_pass((r.afail == 3u) ? rgb_only_mask : wmask, false, 1u, false);
    } else if (r.afail == 0u) {
        add_pass(wmask, true, r.atst, !r.zmsk);
    } else if (r.afail == 1u || rgb_only_mask == wmask) {
        if (r.zmsk) {
            add_pass(wmask, false, 1u, false);
        } else {
            add_pass(wmask, true, r.atst, true);
            add_pass(wmask, true, invert_atst(r.atst), false);
        }
    } else {
        // AFAIL=RGB_ONLY com canal Alpha gravavel (wmask==RGBA ou A)
        add_pass(wmask, true, r.atst, !r.zmsk);
        add_pass(rgb_only_mask, true, invert_atst(r.atst), false);
    }

    if (!zpsm_hw_d32_compatible) {
        for (uint8_t i = 0u; i < plan.pass_count; ++i) {
            if (plan.pass[i].write_z) {
                return FastRopPlan{};
            }
        }
    }

    plan.supported = true;
    return plan;
}

} // namespace ps2::gs_vk
