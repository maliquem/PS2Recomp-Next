// include/gs_vk/vram_page_tracker.hpp
#pragma once

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>

namespace ps2::gs {

// Rastreador dos 4 MiB de eDRAM do GS em 16.384 blocos de 256 bytes (512 páginas de 8 KiB)
// Elimina barreiras Vulkan redundantes entre draws disjuntos e sinaliza hazards RAW/WAR exatos.
class VramBlockTracker {
public:
    static constexpr std::size_t kTotalBlocks = 16384; // 4 MiB / 256 bytes
    static constexpr std::size_t kTotalPages  = 512;   // 4 MiB / 8 KiB

    struct BlockRange {
        uint16_t first_block = 0;
        uint16_t block_count = 0;
    };

private:
    std::bitset<kTotalBlocks>         pending_dma_write_{};
    std::bitset<kTotalBlocks>         active_rt_write_{};
    std::bitset<kTotalBlocks>         active_tex_read_{};
    std::array<uint64_t, kTotalPages> page_epoch_{};
    uint64_t                          current_epoch_ = 1;

public:
    // Marca blocos modificados por HOST->LOCAL (BITBLTBUF + TRXDIR) pendentes de barreira Compute->Raster
    void mark_dma_upload(BlockRange dst) noexcept;

    // Retorna true se o próximo draw tiver hazard RAW (Tex/CLUT lendo RT ou DMA pendente) ou WAR (RT sobrescrevendo Tex lida)
    [[nodiscard]] bool check_draw_hazard(
        BlockRange tex_range,
        BlockRange clut_range,
        BlockRange rt_range) const noexcept;

    // Registra leituras de textura/CLUT e escritas de Render Target no Render Pass atual
    void record_draw(
        BlockRange tex_range,
        BlockRange clut_range,
        BlockRange rt_range) noexcept;

    // Encerra o batch atual (após barreira Vulkan) e avança a epoch global
    void flush_batch() noexcept;

    [[nodiscard]] uint64_t page_version(uint16_t page_idx) const noexcept {
        return page_epoch_[page_idx & 0x1FFu];
    }

    [[nodiscard]] uint64_t current_epoch() const noexcept {
        return current_epoch_;
    }

    [[nodiscard]] bool has_pending_dma_writes() const noexcept {
        return pending_dma_write_.any();
    }

    // Calcula o intervalo de blocos de 256 B ocupado por uma superfície GS (PSMCT32/16/PSMT8/4/8H),
    // opcionalmente restringido pelo retângulo efetivo de CLAMP_1/2 REGION_CLAMP (evita colisões falsas).
    [[nodiscard]] static BlockRange compute_surface_range(
        uint32_t base_block,
        uint32_t bw_64px,
        uint32_t psm,
        uint32_t width,
        uint32_t height,
        uint32_t clamp_max_u = 0u,
        uint32_t clamp_max_v = 0u) noexcept;
};

} // namespace ps2::gs
