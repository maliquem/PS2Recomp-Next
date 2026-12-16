#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require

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

layout(location = 0) in vec2  in_pos_xy;
layout(location = 1) in float in_pos_z;
layout(location = 2) in float in_q;
layout(location = 3) in vec2  in_st;
layout(location = 4) in uint  in_rgba;
layout(location = 5) in uint  in_fog_flags;

layout(location = 0) out      vec3  v_stq;
layout(location = 1) out      vec4  v_color_gouraud;
layout(location = 2) flat out vec4  v_color_flat;
layout(location = 3) out      float v_fog;
layout(location = 4) flat out uint  v_state_idx;
layout(location = 5) flat out uint  v_iip;
layout(location = 6) out      float v_depth_f32;

void main() {
    const uint s_idx = uint(gl_BaseInstance);
    const GsPrimitiveState st = pc.state_buf.states[s_idx];

    vec2 fb_px = in_pos_xy - st.xyoffset;

    // Tag Semântica Recomp-Aware: recomp_tag == 2 (World_3D_Widescreen) aplica widescreen limpo no centro
    if (st.recomp_tag == 2u) {
        float half_w = 0.5 / st.rt_inv_size.x;
        fb_px.x = (fb_px.x - half_w) * pc.widescreen_aspect + half_w;
    }

    vec2 ndc_xy = (fb_px * st.rt_inv_size) * 2.0 - 1.0;
    // PSMZ24/16/16S ([0..16777215]) cabem bit-exact na mantissa de 24 bits de D32_SFLOAT via exp2(-24.0)
    float norm_z = clamp(in_pos_z * (1.0 / 16777216.0), 0.0, 1.0);

    gl_Position = vec4(ndc_xy, norm_z, 1.0);

    vec4 col = vec4(
        float(in_rgba & 0xFFu),
        float((in_rgba >> 8) & 0xFFu),
        float((in_rgba >> 16) & 0xFFu),
        float((in_rgba >> 24) & 0xFFu)
    );

    v_stq           = vec3(in_st, in_q);
    v_color_gouraud = col;
    v_color_flat    = col;
    v_fog           = float(in_fog_flags & 0xFFu);
    v_state_idx     = s_idx;
    v_iip           = (in_fog_flags >> 8) & 3u; // bit0=IIP, bit1=UseUV
    v_depth_f32     = in_pos_z;
}
