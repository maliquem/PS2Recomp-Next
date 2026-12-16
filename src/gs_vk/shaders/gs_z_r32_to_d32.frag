#version 460

// Restaura regiao dirty de R32_UINT (ROV) -> D32_SFLOAT (Fast-Path) dentro do mesmo RenderPass Fast-Path.
layout(set = 0, binding = 0, r32ui) readonly uniform uimage2D u_DepthR32;

void main() {
    uint z = imageLoad(u_DepthR32, ivec2(gl_FragCoord.xy)).r;
    gl_FragDepth = float(z & 0xFFFFFFu) * (1.0 / 16777216.0);
}
