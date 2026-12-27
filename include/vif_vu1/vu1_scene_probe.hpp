// include/vif_vu1/vu1_scene_probe.hpp
// Lightweight O(1) VIF1 V4-32 Constant-Upload Directional Light Probe.
// Inspects small VIF1 UNPACK V4-32 uploads into low VU1 data memory (num <= 16 quadwords)
// to extract plausible normalized directional light vectors and smoothly slew an effective
// scene light direction without mutating user-saved static PostFxConfig::light_dir settings.
#pragma once

#include <array>
#include <cstdint>

namespace ps2::vif1 {

class Vu1SceneProbe {
public:
    static constexpr uint32_t kMaxProbeQuadwords = 16u;
    static constexpr uint16_t kLowVu1MemLimitQw  = 64u;
    static constexpr float    kMinVectorNorm     = 0.92f;
    static constexpr float    kMaxVectorNorm     = 1.08f;
    static constexpr float    kMaxWDeviation     = 0.05f;
    static constexpr float    kAxisRejectCos     = 0.999f;

    Vu1SceneProbe() noexcept = default;

    void reset() noexcept;

    void set_enabled(bool enabled) noexcept;
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    void set_slew_rate(float rate) noexcept;
    [[nodiscard]] float slew_rate() const noexcept { return slew_rate_; }

    // Inspects a raw array of num_qw float4 quadwords uploaded to VU1 data memory at dst_qw.
    // O(num_qw) with early exit when disabled, num_qw > 16, or dst_qw >= kLowVu1MemLimitQw.
    void inspect_v4_32_upload(uint16_t dst_qw, const float* qwords_xyzw, uint32_t num_qw) noexcept;

    // Inspects a VIF1 UNPACK opcode and the resulting VU1 data memory buffer (1024 quadwords).
    // Filters strictly for V4-32 (vn=3, vl=0), num_qw <= 16, dst_qw < kLowVu1MemLimitQw.
    void inspect_vif1_unpack(uint32_t    vifcode,
                             uint16_t    dst_qw,
                             uint32_t    num_qw,
                             const void* vu_mem_qwords) noexcept;

    // Resolves per-VBlank accumulated candidates and smoothly slews effective_light_dir_ toward
    // the probed unit vector, falling back cleanly to fallback_light_dir when disabled,
    // confidence == 0, or is_2d_scene == true.
    void end_frame(const float fallback_light_dir[3], bool is_2d_scene = false) noexcept;

    void effective_light_dir(float out_dir[3]) const noexcept {
        out_dir[0] = effective_light_dir_[0];
        out_dir[1] = effective_light_dir_[1];
        out_dir[2] = effective_light_dir_[2];
    }

    [[nodiscard]] const std::array<float, 3>& effective_light_dir() const noexcept { return effective_light_dir_; }
    [[nodiscard]] float    confidence() const noexcept { return confidence_; }
    [[nodiscard]] uint32_t last_frame_candidates() const noexcept { return last_frame_candidates_; }
    [[nodiscard]] uint64_t total_candidates() const noexcept { return total_candidates_; }
    [[nodiscard]] bool     has_probed_direction() const noexcept { return enabled_ && confidence_ > 0.0f; }

private:
    static std::array<float, 3> sanitize_unit_dir(const float dir[3]) noexcept;

    bool                 enabled_               = false;
    bool                 has_effective_init_    = false;
    float                slew_rate_             = 0.20f;
    float                confidence_            = 0.0f;
    std::array<float, 3> frame_accum_           = {0.0f, 0.0f, 0.0f};
    uint32_t             frame_candidates_      = 0u;
    uint32_t             last_frame_candidates_ = 0u;
    uint64_t             total_candidates_      = 0u;
    std::array<float, 3> effective_light_dir_   = {0.42096f, 0.82187f, 0.39089f};
};

} // namespace ps2::vif1
