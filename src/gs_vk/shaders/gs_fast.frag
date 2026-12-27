#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference2    : require
#extension GL_EXT_scalar_block_layout  : require

// Fast-Path Hardware ROP Fragment Shader (com ATE/discard para AFAIL==KEEP e Dual-Source Blending).
// Sem FragmentShaderPixelInterlockEXT e sem toque em u_DepthZB (usa D32_SFLOAT + ROP nativo).
struct GsPrimitiveState {
    vec2  xyoffset;
    vec2  rt_inv_size;
    vec2  tex_inv_size;
    uvec4 clamp_region;
    uint  tex_bindless_id;
    uint  sampler_id;
    uint  gs_flags;
    uint  alpha_reg;
    uint  test_reg;
    uint  fb_mask;
    uint  fog_color_rgb;
    uint  recomp_tag;
    uint  _pad0;
    uint  _pad1;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer StateBuffer {
    GsPrimitiveState states[];
};

layout(push_constant, scalar) uniform DrawPC {
    StateBuffer state_buf;
    float       upscale_factor;
    float       widescreen_aspect;
} pc;

layout(set = 0, binding = 0) uniform texture2D g_Textures[];
layout(set = 0, binding = 1) uniform sampler   g_Samplers[];

layout(location = 0) in      vec3  v_stq;
layout(location = 1) in      vec4  v_color_gouraud;
layout(location = 2) flat in vec4  v_color_flat;
layout(location = 3) in      float v_fog;
layout(location = 4) flat in uint  v_state_idx;
layout(location = 5) flat in uint  v_iip;
layout(location = 6) in      float v_depth_f32;

layout(location = 0, index = 0) out vec4 out_color;
layout(location = 0, index = 1) out vec4 out_blend;

bool eval_alpha_test(uint atst, uint a, uint aref) {
    switch (atst) {
        case 0u: return false;
        case 1u: return true;
        case 2u: return a <  aref;
        case 3u: return a <= aref;
        case 4u: return a == aref;
        case 5u: return a >= aref;
        case 6u: return a >  aref;
        case 7u: return a != aref;
    }
    return true;
}

vec2 apply_gs_clamp(vec2 uv, uvec4 clamp_reg, vec2 tex_inv_size, bool is_hd_tex) {
    uint wms = clamp_reg.x & 3u;
    uint wmt = (clamp_reg.x >> 2) & 3u;
    if (wms == 2u) {
        float minu = float((clamp_reg.x >> 4) & 0x3FFu) * tex_inv_size.x;
        float maxu = float(((clamp_reg.x >> 14) & 0x3FFu) + 1u) * tex_inv_size.x;
        uv.x = clamp(uv.x, minu, maxu);
    } else if (wms == 3u) {
        uint  minu = (clamp_reg.x >> 4) & 0x3FFu;
        uint  maxu = (clamp_reg.x >> 14) & 0x3FFu;
        float cx   = max(uv.x / max(tex_inv_size.x, 1e-6), 0.0);
        float fx   = floor(cx);
        uint  tx   = uint(fx);
        float subx = is_hd_tex ? (cx - fx) : 0.5;
        uv.x = (float((tx & minu) | maxu) + subx) * tex_inv_size.x;
    }
    if (wmt == 2u) {
        float minv = float(clamp_reg.y & 0x3FFu) * tex_inv_size.y;
        float maxv = float(((clamp_reg.y >> 10) & 0x3FFu) + 1u) * tex_inv_size.y;
        uv.y = clamp(uv.y, minv, maxv);
    } else if (wmt == 3u) {
        uint  minv = clamp_reg.y & 0x3FFu;
        uint  maxv = (clamp_reg.y >> 10) & 0x3FFu;
        float cy   = max(uv.y / max(tex_inv_size.y, 1e-6), 0.0);
        float fy   = floor(cy);
        uint  ty   = uint(fy);
        float suby = is_hd_tex ? (cy - fy) : 0.5;
        uv.y = (float((ty & minv) | maxv) + suby) * tex_inv_size.y;
    }
    return uv;
}

void main() {
    const GsPrimitiveState st = pc.state_buf.states[v_state_idx];

    const bool iip    = (v_iip & 1u) != 0u;
    const bool use_uv = ((v_iip >> 1) & 1u) != 0u;
    const vec4 vtx_f  = iip ? v_color_gouraud : v_color_flat;
    ivec4 Cv = ivec4(clamp(vtx_f + 0.5, 0.0, 255.0));

    const uint tfx = st.gs_flags & 3u;
    const bool tcc = ((st.gs_flags >> 2) & 1u) != 0u;
    const bool tme = ((st.gs_flags >> 3) & 1u) != 0u;
    const bool fge = ((st.gs_flags >> 4) & 1u) != 0u;
    const bool abe           = ((st.gs_flags >> 5) & 1u) != 0u;
    const bool fba           = ((st.gs_flags >> 7) & 1u) != 0u;
    const bool hd_alpha_128  = ((st.gs_flags >> 10) & 1u) != 0u;
    const bool is_hd_tex     = ((st.gs_flags >> 11) & 1u) != 0u;
    const bool hd_texa_scale = ((st.gs_flags >> 12) & 1u) != 0u;

    ivec4 Cs = Cv;
    if (tme) {
        vec2 uv_raw = use_uv
            ? (v_stq.xy * st.tex_inv_size)
            : (v_stq.xy * ((v_stq.z != 0.0) ? (1.0 / v_stq.z) : 1.0));
        vec2 uv = uv_raw;
        const bool has_region_clamp = (st.clamp_region.x & 0xAu) != 0u;
        vec4 tex_sample;
        if (has_region_clamp) {
            uv = apply_gs_clamp(uv_raw, st.clamp_region, st.tex_inv_size, is_hd_tex);
            if (is_hd_tex) {
                tex_sample = textureGrad(
                    nonuniformEXT(sampler2D(g_Textures[st.tex_bindless_id], g_Samplers[st.sampler_id])),
                    uv, dFdx(uv_raw), dFdy(uv_raw)
                );
            } else {
                tex_sample = texture(
                    nonuniformEXT(sampler2D(g_Textures[st.tex_bindless_id], g_Samplers[st.sampler_id])),
                    uv
                );
            }
        } else {
            tex_sample = texture(
                nonuniformEXT(sampler2D(g_Textures[st.tex_bindless_id], g_Samplers[st.sampler_id])),
                uv
            );
        }
        ivec4 Ct = ivec4(floor(tex_sample * 255.0 + 0.5));
        if (hd_alpha_128) {
            Ct.a = (Ct.a * 128 + 127) / 255;
        }
        if (hd_texa_scale) {
            Ct.a = min((Ct.a * int((st.gs_flags >> 16) & 0xFFu)) >> 7, 255);
        }

        if (tfx == 0u) {
            Cs.rgb = min((Ct.rgb * Cv.rgb) >> 7, ivec3(255));
            Cs.a   = tcc ? min((Ct.a * Cv.a) >> 7, 255) : Cv.a;
        } else if (tfx == 1u) {
            Cs.rgb = Ct.rgb;
            Cs.a   = tcc ? Ct.a : Cv.a;
        } else if (tfx == 2u) {
            Cs.rgb = min(((Ct.rgb * Cv.rgb) >> 7) + Cv.aaa, ivec3(255));
            Cs.a   = tcc ? min(Cv.a + Ct.a, 255) : Cv.a;
        } else {
            Cs.rgb = min(((Ct.rgb * Cv.rgb) >> 7) + Cv.aaa, ivec3(255));
            Cs.a   = tcc ? Ct.a : Cv.a;
        }
    }

    if (fge) {
        int f = int(clamp(v_fog, 0.0, 255.0));
        ivec3 fcol = ivec3(st.fog_color_rgb & 0xFFu, (st.fog_color_rgb >> 8) & 0xFFu, (st.fog_color_rgb >> 16) & 0xFFu);
        Cs.rgb = ((Cs.rgb * f) + fcol * (256 - f)) >> 8;
    }

    const bool ate  = (st.test_reg & 1u) != 0u;
    const uint atst = (st.test_reg >> 1) & 7u;
    const uint aref = (st.test_reg >> 4) & 0xFFu;
    if (ate && !eval_alpha_test(atst, uint(Cs.a), aref)) {
        discard;
    }

    vec3  out_rgb_f    = vec3(Cs.rgb);
    float blend_factor = 1.0;
    if (abe) {
        const uint sel_a = st.alpha_reg & 3u;
        const uint sel_b = (st.alpha_reg >> 2) & 3u;
        const uint sel_c = (st.alpha_reg >> 4) & 3u;
        const uint sel_d = (st.alpha_reg >> 6) & 3u;
        const int  C     = (sel_c == 0u) ? Cs.a : int((st.alpha_reg >> 8) & 0xFFu);
        if (sel_a == 0u && sel_b == 1u && sel_d == 1u) {
            // Alpha: ((Cs - Cd) * C >> 7) + Cd com C <= 0x80 via SRC1_COLOR / ONE_MINUS_SRC1_COLOR.
            // O ROP UNORM8 quantiza out_color/out_blend em 8 bits e usa round() vs >> 7 (floor) do GS.
            // Emite fb_u8 exato e limita k*fb_u8 <= 127 (C in 1..63) para manter Cs==Cd exato cortando vies +0.5 LSB.
            const int fb_u8 = (C * 255 + 64) >> 7;
            blend_factor = float(fb_u8) * (1.0 / 255.0);
            if (C > 0 && C < 64) {
                const int q = 1 << findLSB(C);
                const int k = min((128 - q + C) / (C * 2), 127 / max(fb_u8, 1));
                out_rgb_f = vec3(max(Cs.rgb - k, ivec3(0)));
            }
        } else if (sel_a == 1u && sel_b == 0u && sel_d == 0u) {
            // RevAlpha: ((Cd - Cs) * C >> 7) + Cs = Cs * (1 - f) + Cd * f, C <= 0x80 via ONE_MINUS_SRC1_COLOR / SRC1_COLOR
            const int fb_u8 = (C * 255 + 64) >> 7;
            blend_factor = float(fb_u8) * (1.0 / 255.0);
        } else if (sel_a == 2u && sel_b == 1u && sel_d == 1u) {
            // DstAttenuate: ((0 - Cd) * C >> 7) + Cd = Cd * (1 - f), C <= 0x80 via ZERO / ONE_MINUS_SRC1_COLOR
            const int fb_u8 = (C * 255 + 64) >> 7;
            blend_factor = float(fb_u8) * (1.0 / 255.0);
            out_rgb_f = vec3(0.0);
        } else if (sel_a == 0u && sel_b == 2u) {
            // Aditivo (D=1): ((Cs - 0) * C >> 7) + Cd; SrcModulate (D=2): ((Cs - 0) * C >> 7) + 0
            // Pre-multiplica p/ suportar >> 7 exato e C > 0x80 em UNORM sob COLCLAMP
            out_rgb_f = vec3(min((Cs.rgb * C) >> 7, ivec3(255)));
        } else {
            // Subtrativo (A=2, B=0, D=1): ((0 - Cs) * C >> 7) + Cd: (-x)>>7 == -((x+127)>>7)
            out_rgb_f = vec3(min((Cs.rgb * C + 127) >> 7, ivec3(255)));
        }
    }

    const int out_a = fba ? (Cs.a | 0x80) : Cs.a;
    out_color = vec4(out_rgb_f, float(out_a)) * (1.0 / 255.0);
    out_blend = vec4(blend_factor);
}
