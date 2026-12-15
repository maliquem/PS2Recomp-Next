// src/gs_vk/vram_page_tracker.cpp
#include "gs_vk/vram_page_tracker.hpp"

#include <algorithm>

namespace ps2::gs {

void VramBlockTracker::mark_dma_upload(BlockRange dst) noexcept {
    for (uint16_t b = 0; b < dst.block_count; ++b) {
        const uint16_t idx = static_cast<uint16_t>((dst.first_block + b) & 0x3FFFu);
        pending_dma_write_.set(idx);
        page_epoch_[idx >> 5] = current_epoch_;
    }
}

bool VramBlockTracker::check_draw_hazard(
    BlockRange tex_range,
    BlockRange clut_range,
    BlockRange rt_range) const noexcept
{
    for (uint16_t b = 0; b < tex_range.block_count; ++b) {
        const uint16_t idx = static_cast<uint16_t>((tex_range.first_block + b) & 0x3FFFu);
        if (active_rt_write_.test(idx) || pending_dma_write_.test(idx)) {
            return true;
        }
    }
    for (uint16_t b = 0; b < clut_range.block_count; ++b) {
        const uint16_t idx = static_cast<uint16_t>((clut_range.first_block + b) & 0x3FFFu);
        if (active_rt_write_.test(idx) || pending_dma_write_.test(idx)) {
            return true;
        }
    }
    for (uint16_t b = 0; b < rt_range.block_count; ++b) {
        const uint16_t idx = static_cast<uint16_t>((rt_range.first_block + b) & 0x3FFFu);
        if (active_tex_read_.test(idx)) {
            return true;
        }
    }
    return false;
}

void VramBlockTracker::record_draw(
    BlockRange tex_range,
    BlockRange clut_range,
    BlockRange rt_range) noexcept
{
    for (uint16_t b = 0; b < tex_range.block_count; ++b) {
        active_tex_read_.set(static_cast<uint16_t>((tex_range.first_block + b) & 0x3FFFu));
    }
    for (uint16_t b = 0; b < clut_range.block_count; ++b) {
        active_tex_read_.set(static_cast<uint16_t>((clut_range.first_block + b) & 0x3FFFu));
    }
    for (uint16_t b = 0; b < rt_range.block_count; ++b) {
        const uint16_t idx = static_cast<uint16_t>((rt_range.first_block + b) & 0x3FFFu);
        active_rt_write_.set(idx);
        page_epoch_[idx >> 5] = current_epoch_;
    }
}

void VramBlockTracker::flush_batch() noexcept {
    pending_dma_write_.reset();
    active_rt_write_.reset();
    active_tex_read_.reset();
    ++current_epoch_;
}

VramBlockTracker::BlockRange VramBlockTracker::compute_surface_range(
    uint32_t base_block,
    uint32_t bw_64px,
    uint32_t psm,
    uint32_t width,
    uint32_t height,
    uint32_t clamp_max_u,
    uint32_t clamp_max_v) noexcept
{
    // REGION_CLAMP (WMS=2/WMT=2): usa extensão efetiva em vez de 1024x1024 de TEX0, evitando wrap/colisão falsa
    if (clamp_max_u > 0u) width  = std::min(width, clamp_max_u + 1u);
    if (clamp_max_v > 0u) height = std::min(height, clamp_max_v + 1u);
    if (width == 0u || height == 0u) {
        return BlockRange{static_cast<uint16_t>(base_block & 0x3FFFu), 0u};
    }

    uint32_t page_w = 64u;
    uint32_t page_h = 32u;
    uint32_t pitch_pages = std::max<uint32_t>(bw_64px, 1u);

    switch (psm) {
        case 0x02u: // PSMCT16
        case 0x0Au: // PSMCT16S
        case 0x32u: // PSMZ16
        case 0x3Au: // PSMZ16S
            page_w = 64u;
            page_h = 64u;
            break;
        case 0x13u: // PSMT8
            page_w      = 128u;
            page_h      = 64u;
            pitch_pages = std::max<uint32_t>(bw_64px >> 1, 1u);
            break;
        case 0x14u: // PSMT4
            page_w      = 128u;
            page_h      = 128u;
            pitch_pages = std::max<uint32_t>(bw_64px >> 1, 1u);
            break;
        default: // PSMCT32, PSMCT24, PSMZ32, PSMZ24, PSMT8H, PSMT4HL, PSMT4HH
            page_w = 64u;
            page_h = 32u;
            break;
    }

    const uint32_t pages_x = (width + page_w - 1u) / page_w;
    const uint32_t pages_y = (height + page_h - 1u) / page_h;
    const uint32_t total_pages  = (pages_y > 1u) ? ((pages_y - 1u) * pitch_pages + pages_x) : pages_x;
    const uint32_t total_blocks = std::min<uint32_t>(total_pages * 32u, static_cast<uint32_t>(kTotalBlocks));

    return BlockRange{
        static_cast<uint16_t>(base_block & 0x3FFFu),
        static_cast<uint16_t>(total_blocks),
    };
}

} // namespace ps2::gs
