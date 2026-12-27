// src/vif_vu1/vu1_scene_probe.cpp
#include "vif_vu1/vu1_scene_probe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ps2::vif1 {

namespace {

inline constexpr std::array<float, 3> kDefaultLightDir = {0.420956f, 0.821867f, 0.390888f};

} // namespace

std::array<float, 3> Vu1SceneProbe::sanitize_unit_dir(const float dir[3]) noexcept {
    if (dir == nullptr) {
        return kDefaultLightDir;
    }
    const float x = dir[0];
    const float y = dir[1];
    const float z = dir[2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return kDefaultLightDir;
    }
    const float len2 = x * x + y * y + z * z;
    if (!std::isfinite(len2) || len2 < 1e-8f) {
        return kDefaultLightDir;
    }
    const float inv_len = 1.0f / std::sqrt(len2);
    return {x * inv_len, y * inv_len, z * inv_len};
}

void Vu1SceneProbe::reset() noexcept {
    has_effective_init_    = false;
    confidence_            = 0.0f;
    frame_accum_           = {0.0f, 0.0f, 0.0f};
    frame_candidates_      = 0u;
    last_frame_candidates_ = 0u;
    total_candidates_      = 0u;
    effective_light_dir_   = kDefaultLightDir;
}

void Vu1SceneProbe::set_enabled(bool enabled) noexcept {
    if (enabled_ == enabled) {
        return;
    }
    enabled_          = enabled;
    frame_accum_      = {0.0f, 0.0f, 0.0f};
    frame_candidates_ = 0u;
    if (!enabled_) {
        confidence_            = 0.0f;
        last_frame_candidates_ = 0u;
        has_effective_init_    = false;
    }
}

void Vu1SceneProbe::set_slew_rate(float rate) noexcept {
    if (!std::isfinite(rate)) {
        slew_rate_ = 0.20f;
        return;
    }
    slew_rate_ = std::clamp(rate, 0.02f, 1.0f);
}

void Vu1SceneProbe::inspect_v4_32_upload(uint16_t dst_qw, const float* qwords_xyzw, uint32_t num_qw) noexcept {
    if (!enabled_ || qwords_xyzw == nullptr || num_qw == 0u ||
        num_qw > kMaxProbeQuadwords || dst_qw >= kLowVu1MemLimitQw) {
        return;
    }

    for (uint32_t i = 0u; i < num_qw; ++i) {
        const float x = qwords_xyzw[i * 4u + 0u];
        const float y = qwords_xyzw[i * 4u + 1u];
        const float z = qwords_xyzw[i * 4u + 2u];
        const float w = qwords_xyzw[i * 4u + 3u];

        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(w)) {
            continue;
        }

        const bool w_is_dir = (std::fabs(w) <= kMaxWDeviation);
        const bool w_is_one = (std::fabs(w - 1.0f) <= kMaxWDeviation);
        if (!w_is_dir && !w_is_one) {
            continue;
        }

        const float norm2 = x * x + y * y + z * z;
        if (!std::isfinite(norm2) ||
            norm2 < (kMinVectorNorm * kMinVectorNorm) ||
            norm2 > (kMaxVectorNorm * kMaxVectorNorm)) {
            continue;
        }

        const float inv_norm = 1.0f / std::sqrt(norm2);
        const float nx       = x * inv_norm;
        const float ny       = y * inv_norm;
        const float nz       = z * inv_norm;

        // Reject pure coordinate axis basis vectors (+/-1,0,0), (0,+/-1,0), (0,0,+/-1)
        const float max_abs = std::max({std::fabs(nx), std::fabs(ny), std::fabs(nz)});
        if (max_abs >= kAxisRejectCos) {
            continue;
        }

        // Prefer homogeneous direction vectors (w ~= 0) slightly over w ~= 1 rows when both appear
        const float weight = w_is_dir ? 1.0f : 0.5f;
        frame_accum_[0] += nx * weight;
        frame_accum_[1] += ny * weight;
        frame_accum_[2] += nz * weight;
        ++frame_candidates_;
        ++total_candidates_;
    }
}

void Vu1SceneProbe::inspect_vif1_unpack(uint32_t    vifcode,
                                        uint16_t    dst_qw,
                                        uint32_t    num_qw,
                                        const void* vu_mem_qwords) noexcept {
    if (!enabled_ || vu_mem_qwords == nullptr || num_qw == 0u ||
        num_qw > kMaxProbeQuadwords || dst_qw >= kLowVu1MemLimitQw) {
        return;
    }

    const uint8_t cmd = static_cast<uint8_t>((vifcode >> 24u) & 0x7Fu);
    // UNPACK opcode is 0b11x_vvvv; V4-32 has vn=3, vl=0 -> (cmd & 0x0F) == 0x0C
    if ((cmd & 0x6Fu) != 0x6Cu) {
        return;
    }

    // dst_qw < 64 and num_qw <= 16, so [dst_qw .. dst_qw + num_qw) is strictly contiguous inside [0..1024)
    const auto* base_bytes = static_cast<const uint8_t*>(vu_mem_qwords);
    alignas(16) float tmp[kMaxProbeQuadwords * 4u];
    std::memcpy(tmp, base_bytes + static_cast<std::size_t>(dst_qw) * 16u,
                static_cast<std::size_t>(num_qw) * 16u);
    inspect_v4_32_upload(dst_qw, tmp, num_qw);
}

void Vu1SceneProbe::end_frame(const float fallback_light_dir[3], bool is_2d_scene) noexcept {
    const std::array<float, 3> fb = sanitize_unit_dir(fallback_light_dir);
    last_frame_candidates_        = frame_candidates_;

    if (!enabled_ || is_2d_scene) {
        frame_accum_        = {0.0f, 0.0f, 0.0f};
        frame_candidates_   = 0u;
        confidence_         = 0.0f;
        effective_light_dir_ = fb;
        has_effective_init_  = true;
        return;
    }

    if (!has_effective_init_) {
        effective_light_dir_ = fb;
        has_effective_init_  = true;
    }

    const float acc_len2 = frame_accum_[0] * frame_accum_[0] +
                           frame_accum_[1] * frame_accum_[1] +
                           frame_accum_[2] * frame_accum_[2];
    const bool has_valid_target = (frame_candidates_ > 0u) && std::isfinite(acc_len2) && (acc_len2 > 1e-8f);

    if (has_valid_target) {
        const float inv_len = 1.0f / std::sqrt(acc_len2);
        const std::array<float, 3> target = {
            frame_accum_[0] * inv_len,
            frame_accum_[1] * inv_len,
            frame_accum_[2] * inv_len,
        };

        confidence_ = std::min(1.0f, confidence_ + 0.35f);

        // Smooth unit-vector slew (guarding antipodal cancellation when dot(cur, target) ~= -1)
        const float dot_ct = effective_light_dir_[0] * target[0] +
                             effective_light_dir_[1] * target[1] +
                             effective_light_dir_[2] * target[2];
        const float a = slew_rate_;
        float sx = effective_light_dir_[0] * (1.0f - a) + target[0] * a;
        float sy = effective_light_dir_[1] * (1.0f - a) + target[1] * a;
        float sz = effective_light_dir_[2] * (1.0f - a) + target[2] * a;

        if (dot_ct < -0.995f) {
            // Orthogonal nudge breaks antipodal symmetry deterministically
            if (std::fabs(effective_light_dir_[1]) < 0.9f) {
                sy += 0.1f * a;
            } else {
                sx += 0.1f * a;
            }
        }

        const float slen2 = sx * sx + sy * sy + sz * sz;
        if (std::isfinite(slen2) && slen2 > 1e-8f) {
            const float inv_s = 1.0f / std::sqrt(slen2);
            effective_light_dir_ = {sx * inv_s, sy * inv_s, sz * inv_s};
        } else {
            effective_light_dir_ = target;
        }
    } else {
        confidence_ = std::max(0.0f, confidence_ - 0.25f);
        if (confidence_ <= 0.0f) {
            effective_light_dir_ = fb;
        } else {
            const float a  = slew_rate_;
            const float sx = effective_light_dir_[0] * (1.0f - a) + fb[0] * a;
            const float sy = effective_light_dir_[1] * (1.0f - a) + fb[1] * a;
            const float sz = effective_light_dir_[2] * (1.0f - a) + fb[2] * a;
            const float slen2 = sx * sx + sy * sy + sz * sz;
            if (std::isfinite(slen2) && slen2 > 1e-8f) {
                const float inv_s = 1.0f / std::sqrt(slen2);
                effective_light_dir_ = {sx * inv_s, sy * inv_s, sz * inv_s};
            } else {
                effective_light_dir_ = fb;
            }
        }
    }

    frame_accum_      = {0.0f, 0.0f, 0.0f};
    frame_candidates_ = 0u;
}

} // namespace ps2::vif1
