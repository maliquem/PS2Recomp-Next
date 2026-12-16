#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference2    : require
#extension GL_EXT_scalar_block_layout  : require

// Fast-Path Fragment Shader: geometria opaca e alpha-test KEEP com Early-Z + sincronização exata de u_DepthZB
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

layout(set = 1, binding = 1, r32ui) coherent uniform uimage2D u_DepthZB;

layout(location = 0) in      vec3  v_stq;
layout(location = 1) in      vec4  v_color_gouraud;
layout(location = 2) flat in vec4  v_color_flat;
layout(location = 3) in      float v_fog;
layout(location = 4) flat in uint  v_state_idx;
layout(location = 5) flat in uint  v_iip;
layout(location = 6) in      float v_depth_f32;

layout(location = 0) out vec4 out_color;

uvec4 unpack_u8x4(uint v) {
    return uvec4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, (v >> 24) & 0xFFu);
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

vec2 apply_gs_clamp(vec2 uv, uvec4 clamp_reg, vec2 tex_inv_size) {
    uint wms = clamp_reg.x & 3u;
    uint wmt = (clamp_reg.x >> 2) & 3u;
    if (wms == 2u) {
        float minu = float((clamp_reg.x >> 4) & 0x3FFu) * tex_inv_size.x;
        float maxu = float(((clamp_reg.x >> 14) & 0x3FFu) + 1u) * tex_inv_size.x;
        uv.x = clamp(uv.x, minu, maxu);
    } else if (wms == 3u) {
        uint minu = (clamp_reg.x >> 4) & 0x3FFu;
        uint maxu = (clamp_reg.x >> 14) & 0x3FFu;
        uint tx   = uint(max(floor(uv.x / max(tex_inv_size.x, 1e-6)), 0.0));
        uv.x = (float((tx & minu) | maxu) + 0.5) * tex_inv_size.x;
    }
    if (wmt == 2u) {
        float minv = float(clamp_reg.y & 0x3FFu) * tex_inv_size.y;
        float maxv = float(((clamp_reg.y >> 10) & 0x3FFu) + 1u) * tex_inv_size.y;
        uv.y = clamp(uv.y, minv, maxv);
    } else if (wmt == 3u) {
        uint minv = clamp_reg.y & 0x3FFu;
        uint maxv = (clamp_reg.y >> 10) & 0x3FFu;
        uint ty   = uint(max(floor(uv.y / max(tex_inv_size.y, 1e-6)), 0.0));
        uv.y = (float((ty & minv) | maxv) + 0.5) * tex_inv_size.y;
    }
    return uv;
}

void main() {
    const GsPrimitiveState st = pc.state_buf.states[v_state_idx];

    // Scissor GS opcional via clamp_region[2..3] (em coordenadas 1x GS -> divide por upscale_factor)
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

    const uint tfx  = st.gs_flags & 3u;
    const bool tcc  = ((st.gs_flags >> 2) & 1u) != 0u;
    const bool tme  = ((st.gs_flags >> 3) & 1u) != 0u;
    const bool fge  = ((st.gs_flags >> 4) & 1u) != 0u;
    const bool zmsk = ((st.gs_flags >> 9) & 1u) != 0u;

    ivec4 Cs = Cv;
    if (tme) {
        vec2 uv;
        if (use_uv) {
            uv = v_stq.xy * st.tex_inv_size;
        } else {
            float inv_q = (v_stq.z != 0.0) ? (1.0 / v_stq.z) : 1.0;
            uv = v_stq.xy * inv_q;
        }
        if ((st.clamp_region.x & 0xFu) != 0u) {
            uv = apply_gs_clamp(uv, st.clamp_region, st.tex_inv_size);
        }
        vec4 tex_sample = texture(
            nonuniformEXT(sampler2D(g_Textures[st.tex_bindless_id], g_Samplers[st.sampler_id])),
            uv
        );
        ivec4 Ct = ivec4(floor(tex_sample * 255.0 + 0.5));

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
        ivec3 fcol = ivec3(unpack_u8x4(st.fog_color_rgb).rgb);
        Cs.rgb = ((Cs.rgb * f) + fcol * (256 - f)) >> 8;
    }

    const bool ate  = (st.test_reg & 1u) != 0u;
    const uint atst = (st.test_reg >> 1) & 7u;
    const uint aref = (st.test_reg >> 4) & 0xFFu;
    if (ate && !eval_alpha_test(atst, uint(Cs.a), aref)) {
        discard;
    }

    // Mantém u_DepthZB (R32_UINT) 100% sincronizado com Fast-Path para batches ROV subsequentes
    const bool  zte   = ((st.test_reg >> 16) & 1u) != 0u;
    const uint  ztst  = (st.test_reg >> 17) & 3u;
    const ivec2 px_xy = ivec2(gl_FragCoord.xy);
    const uint  z_src = uint(clamp(v_depth_f32 + 0.5, 0.0, 4294967295.0));
    if (zte && !eval_z_test(ztst, z_src, imageLoad(u_DepthZB, px_xy).r)) {
        discard;
    }
    if (!zmsk) {
        imageAtomicMax(u_DepthZB, px_xy, z_src);
    }

    out_color = vec4(Cs) * (1.0 / 255.0);
}
