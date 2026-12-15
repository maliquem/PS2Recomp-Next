// include/gif/semantic_tags.hpp
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ps2::ee {
struct EEContext;
}

namespace ps2::gif {

// Tags semânticas out-of-band injetadas pelo código C++ recompilado do EE (Spec §6)
enum class RecompDrawTag : uint32_t {
    Default             = 0u,
    UI_2D               = 1u,
    World_3D_Widescreen = 2u,
    Shadow_Volume       = 3u,
    Skip_Replaced_By_HLE = 4u
};

// Tipos de pós-processamento HLE em 1 único Compute Dispatch substituindo passes de Channel Shuffle
enum class HlePostFxKind : uint32_t {
    None             = 0u,
    DepthOfField     = 1u,
    Bloom            = 2u,
    ColorLut256      = 3u,
    MotionBlur       = 4u,
    CustomCompute    = 5u
};

struct alignas(32) HlePostProcessDesc {
    HlePostFxKind kind           = HlePostFxKind::None;
    uint32_t      src_fb_block   = 0;
    uint32_t      src_zb_block   = 0;
    uint32_t      dst_fb_block   = 0;
    uint32_t      width          = 0;
    uint32_t      height         = 0;
    float         param0         = 0.0f; // Ex.: distância focal / threshold de bloom
    float         param1         = 0.0f; // Ex.: intensidade / raio
    uint32_t      lut_ee_addr    = 0;    // Endereço em RDRAM de tabela LUT RGB 256 entradas
    uint32_t      custom_pass_id = 0;
};

// RAII para marcar escopos de câmera 3D / HUD 2D no código recompilado
class ScopedRecompDrawTag {
    uint32_t& target_;
    uint32_t  prev_;

public:
    ScopedRecompDrawTag(uint32_t& tag_ref, RecompDrawTag new_tag) noexcept
        : target_(tag_ref), prev_(tag_ref) {
        target_ = static_cast<uint32_t>(new_tag);
    }

    ~ScopedRecompDrawTag() noexcept {
        target_ = prev_;
    }

    ScopedRecompDrawTag(const ScopedRecompDrawTag&) = delete;
    ScopedRecompDrawTag& operator=(const ScopedRecompDrawTag&) = delete;
};

// Registro estático de hooks/overrides por endereço de função do jogo (Spec §6)
using GameOverrideFn = bool (*)(ps2::ee::EEContext& ctx) noexcept;

struct GameOverrideEntry {
    uint32_t       ee_func_addr = 0;
    GameOverrideFn fn           = nullptr;
    const char*    name         = nullptr;
};

class GameOverrideRegistry {
    static constexpr std::size_t kMaxOverrides = 512;
    std::array<GameOverrideEntry, kMaxOverrides> entries_{};
    std::size_t count_ = 0;

public:
    static GameOverrideRegistry& instance() noexcept {
        static GameOverrideRegistry reg;
        return reg;
    }

    bool register_override(uint32_t ee_func_addr, GameOverrideFn fn, const char* name) noexcept {
        if (fn == nullptr) return false;
        for (std::size_t i = 0; i < count_; ++i) {
            if (entries_[i].ee_func_addr == ee_func_addr) {
                entries_[i] = GameOverrideEntry{ee_func_addr, fn, name};
                return true;
            }
        }
        if (count_ >= kMaxOverrides) return false;
        entries_[count_++] = GameOverrideEntry{ee_func_addr, fn, name};
        return true;
    }

    [[nodiscard]] GameOverrideFn find(uint32_t ee_func_addr) const noexcept {
        for (std::size_t i = 0; i < count_; ++i) {
            if (entries_[i].ee_func_addr == ee_func_addr) {
                return entries_[i].fn;
            }
        }
        return nullptr;
    }

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
};

struct GameOverrideAutoRegistrar {
    GameOverrideAutoRegistrar(uint32_t ee_func_addr, GameOverrideFn fn, const char* name) noexcept {
        GameOverrideRegistry::instance().register_override(ee_func_addr, fn, name);
    }
};

#define PS2_REGISTER_GAME_OVERRIDE(ee_addr, fn_sym)                                                 \
    static ::ps2::gif::GameOverrideAutoRegistrar _ps2_game_ovr_##fn_sym((ee_addr), &(fn_sym), #fn_sym)

} // namespace ps2::gif
