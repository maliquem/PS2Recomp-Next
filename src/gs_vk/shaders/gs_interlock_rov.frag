#version 460
#extension GL_EXT_nonuniform_qualifier      : require
#extension GL_EXT_buffer_reference2         : require
#extension GL_EXT_scalar_block_layout       : require
#extension GL_ARB_fragment_shader_interlock : require

// Ordenação estrita por pixel das primitivas submetidas (ROV / Fragment Shader Interlock)
layout(pixel_interlock_ordered) in;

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

layout(set = 1, binding = 0, r32ui) coherent uniform uimage2D u_ColorFB;
layout(set = 1, binding = 1, r32ui) coherent uniform uimage2D u_DepthZB;

layout(location = 0) in      vec3  v_stq;
layout(location = 1) in      vec4  v_color_gouraud;
layout(location = 2) flat in vec4  v_color_flat;
layout(location = 3) in      float v_fog;
layout(location = 4) flat in uint  v_state_idx;
layout(location = 5) flat in uint  v_iip;
layout(location = 6) in      float v_depth_f32;

uvec4 unpack_u8x4(uint v) {
    return uvec4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, (v >> 24) & 0xFFu);
}

uint pack_u8x4(uvec4 c) {
    return (c.r & 0xFFu) | ((c.g & 0xFFu) << 8) | ((c.b & 0xFFu) << 16) | ((c.a & 0xFFu) << 24);
}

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

bool eval_z_test(uint ztst, uint z_src, uint z_dst) {
    switch (ztst) {
        case 0u: return false;
        case 1u: return true;
        case 2u: return z_src >= z_dst;
        case 3u: return z_src >  z_dst;
    }
    return true;
}

void main() {
    const GsPrimitiveState st = pc.state_buf.states[v_state_idx];

    if (st.clamp_region.z != 0u || st.clamp_region.w != 0u) {
        uvec2 px = uvec2(gl_FragCoord.xy / max(pc.upscale_factor, 1.0));
        uint x0 = st.clamp_region.z & 0x7FFu;
        uint x1 = (st.clamp_region.z >> 16) & 0x7FFu;
        uint y0 = st.clamp_region.w & 0x7FFu;
        uint y1 = (st.clamp_region.w >> 16) & 0x7FFu;
        if (px.x < x0 || px.x > x1 || px.y < y0 || px.y > y1) {
            discard;
        }
    }

    const bool iip    = (v_iip & 1u) != 0u;
    const bool use_uv = ((v_iip >> 1) & 1u) != 0u;
    const vec4 vtx_f  = iip ? v_color_gouraud : v_color_flat;
    ivec4 Cv = ivec4(clamp(vtx_f + 0.5, 0.0, 255.0));

    const uint tfx      = st.gs_flags & 3u;
    const bool tcc      = ((st.gs_flags >> 2) & 1u) != 0u;
    const bool tme      = ((st.gs_flags >> 3) & 1u) != 0u;
    const bool fge      = ((st.gs_flags >> 4) & 1u) != 0u;
    const bool abe      = ((st.gs_flags >> 5) & 1u) != 0u;
    const bool pabe     = ((st.gs_flags >> 6) & 1u) != 0u;
    const bool fba      = ((st.gs_flags >> 7) & 1u) != 0u;
    const bool colclamp      = ((st.gs_flags >> 8) & 1u) != 0u;
    const bool zmsk          = ((st.gs_flags >> 9) & 1u) != 0u;
    const bool hd_alpha_128  = ((st.gs_flags >> 10) & 1u) != 0u;
    const bool is_hd_tex     = ((st.gs_flags >> 11) & 1u) != 0u;
    const bool hd_texa_scale = ((st.gs_flags >> 12) & 1u) != 0u;

    // 1) Combinador de textura TFX + TCC (escala 0x80 = 1.0 -> >> 7) com suporte a UV e CLAMP_1/2
    ivec4 Cs = Cv;
    if (tme) {
        vec2 uv_raw;
        if (use_uv) {
            uv_raw = v_stq.xy * st.tex_inv_size;
        } else {
            float inv_q = (v_stq.z != 0.0) ? (1.0 / v_stq.z) : 1.0;
            uv_raw = v_stq.xy * inv_q;
        }
        vec2 uv = uv_raw;
        uint wms = st.clamp_region.x & 3u;
        uint wmt = (st.clamp_region.x >> 2) & 3u;
        if (wms == 2u) {
            float minu = float((st.clamp_region.x >> 4) & 0x3FFu) * st.tex_inv_size.x;
            float maxu = float(((st.clamp_region.x >> 14) & 0x3FFu) + 1u) * st.tex_inv_size.x;
            uv.x = clamp(uv.x, minu, maxu);
        } else if (wms == 3u) {
            uint  minu = (st.clamp_region.x >> 4) & 0x3FFu;
            uint  maxu = (st.clamp_region.x >> 14) & 0x3FFu;
            float cx   = max(uv.x / max(st.tex_inv_size.x, 1e-6), 0.0);
            float fx   = floor(cx);
            uint  tx   = uint(fx);
            float subx = is_hd_tex ? (cx - fx) : 0.5;
            uv.x = (float((tx & minu) | maxu) + subx) * st.tex_inv_size.x;
        }
        if (wmt == 2u) {
            float minv = float(st.clamp_region.y & 0x3FFu) * st.tex_inv_size.y;
            float maxv = float(((st.clamp_region.y >> 10) & 0x3FFu) + 1u) * st.tex_inv_size.y;
            uv.y = clamp(uv.y, minv, maxv);
        } else if (wmt == 3u) {
            uint  minv = st.clamp_region.y & 0x3FFu;
            uint  maxv = (st.clamp_region.y >> 10) & 0x3FFu;
            float cy   = max(uv.y / max(st.tex_inv_size.y, 1e-6), 0.0);
            float fy   = floor(cy);
            uint  ty   = uint(fy);
            float suby = is_hd_tex ? (cy - fy) : 0.5;
            uv.y = (float((ty & minv) | maxv) + suby) * st.tex_inv_size.y;
        }
        vec4 tex_sample;
        if (is_hd_tex && ((st.clamp_region.x & 0xAu) != 0u)) {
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

    // 2) Fog: ((Cs * F) + FogCol * (256 - F)) >> 8
    if (fge) {
        int f = int(clamp(v_fog, 0.0, 255.0));
        ivec3 fcol = ivec3(unpack_u8x4(st.fog_color_rgb).rgb);
        Cs.rgb = ((Cs.rgb * f) + fcol * (256 - f)) >> 8;
    }

    // 3) Alpha Test + AFAIL Partial Discard
    const bool ate   = (st.test_reg & 1u) != 0u;
    const uint atst  = (st.test_reg >> 1) & 7u;
    const uint aref  = (st.test_reg >> 4) & 0xFFu;
    const uint afail = (st.test_reg >> 12) & 3u;
    const bool date  = ((st.test_reg >> 14) & 1u) != 0u;
    const uint datm  = (st.test_reg >> 15) & 1u;
    const bool zte   = ((st.test_reg >> 16) & 1u) != 0u;
    const uint ztst  = (st.test_reg >> 17) & 3u;

    bool write_rgb = true;
    bool write_a   = true;
    bool write_z   = !zmsk;

    if (ate && !eval_alpha_test(atst, uint(Cs.a), aref)) {
        if (afail == 0u) {
            discard;
        } else if (afail == 1u) {
            write_z = false;
        } else if (afail == 2u) {
            write_rgb = false;
            write_a   = false;
        } else {
            write_a = false;
            write_z = false;
        }
    }

    const ivec2 px_coord = ivec2(gl_FragCoord.xy);
    // Usa round() em vez de floor(x+0.5): acima de 2^23 (ULP=1), odd+0.5f arredondaria para cima em IEEE-754!
    const uint  z_src    = uint(clamp(round(v_depth_f32), 0.0, 4294967295.0));

    // ================= REGIÃO CRÍTICA POR PIXEL (ROV / INTERLOCK) =================
    beginInvocationInterlockARB();

    const uint  raw_dst_col = imageLoad(u_ColorFB, px_coord).r;
    const uint  raw_dst_z   = imageLoad(u_DepthZB, px_coord).r;
    const ivec4 Cd          = ivec4(unpack_u8x4(raw_dst_col));

    bool pass_all = true;
    if (date && (uint((Cd.a >> 7) & 1) != datm)) {
        pass_all = false;
    }

    if (pass_all && zte && !eval_z_test(ztst, z_src, raw_dst_z)) {
        pass_all = false;
    }

    if (pass_all) {
        if (write_z) {
            imageStore(u_DepthZB, px_coord, uvec4(z_src, 0u, 0u, 0u));
        }

        if (write_rgb || write_a) {
            ivec3 out_rgb = Cs.rgb;
            const bool do_blend = abe && (!pabe || ((Cs.a & 0x80) != 0));
            if (do_blend) {
                const uint sel_a = st.alpha_reg & 3u;
                const uint sel_b = (st.alpha_reg >> 2) & 3u;
                const uint sel_c = (st.alpha_reg >> 4) & 3u;
                const uint sel_d = (st.alpha_reg >> 6) & 3u;
                const int  fix   = int((st.alpha_reg >> 8) & 0xFFu);

                ivec3 A = (sel_a == 0u) ? Cs.rgb : ((sel_a == 1u) ? Cd.rgb : ivec3(0));
                ivec3 B = (sel_b == 0u) ? Cs.rgb : ((sel_b == 1u) ? Cd.rgb : ivec3(0));
                int   C = (sel_c == 0u) ? Cs.a   : ((sel_c == 1u) ? Cd.a   : fix);
                ivec3 D = (sel_d == 0u) ? Cs.rgb : ((sel_d == 1u) ? Cd.rgb : ivec3(0));

                ivec3 blended = (((A - B) * C) >> 7) + D;
                out_rgb = colclamp ? clamp(blended, ivec3(0), ivec3(255)) : (blended & ivec3(0xFF));
            }

            int out_a = Cs.a;
            if (fba) {
                out_a |= 0x80;
            }

            uvec4 candidate = uvec4(
                write_rgb ? uint(out_rgb.r) : uint(Cd.r),
                write_rgb ? uint(out_rgb.g) : uint(Cd.g),
                write_rgb ? uint(out_rgb.b) : uint(Cd.b),
                write_a   ? uint(out_a)     : uint(Cd.a)
            );

            uint packed_new = pack_u8x4(candidate);
            uint final_col  = (raw_dst_col & st.fb_mask) | (packed_new & ~st.fb_mask);
            imageStore(u_ColorFB, px_coord, uvec4(final_col, 0u, 0u, 0u));
        }
    }

    endInvocationInterlockARB();
    // ==============================================================================
}
