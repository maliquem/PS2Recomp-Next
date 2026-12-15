// src/ee/dmac_walker.cpp
#include "ee/dmac_walker.hpp"

#include <algorithm>
#include <cstring>

namespace ps2::ee {

namespace {

constexpr uint32_t kMaxTagsPerChain = 65536u;

[[nodiscard]] inline uint32_t advance_chain_addr(
    const EEContext& ctx, uint32_t addr, uint32_t delta, bool mfifo_enabled) noexcept
{
    const uint32_t next = addr + delta;
    return mfifo_enabled ? ctx.mfifo.wrap_mfifo_addr(next) : next;
}

[[nodiscard]] inline bool copy_ring_or_linear(
    const EEContext& ctx,
    uint8_t* dst,
    uint32_t src_addr,
    bool spr_bit,
    uint32_t byte_len,
    bool mfifo_enabled) noexcept
{
    if (byte_len == 0u) return true;

    if (!mfifo_enabled || EEContext::is_scratchpad_addr(src_addr, spr_bit)) {
        const uint8_t* p = ctx.translate_read_ptr(src_addr, spr_bit, byte_len);
        if (p == nullptr) [[unlikely]] return false;
        if (dst != nullptr) {
            std::memcpy(dst, p, byte_len);
        }
        return true;
    }

    uint32_t remaining      = byte_len;
    uint32_t cur_addr       = ctx.mfifo.wrap_mfifo_addr(src_addr);
    const uint32_t ring_end = ctx.mfifo.d_rbor + ctx.mfifo.d_rbsr + 16u;

    while (remaining > 0u) {
        const uint32_t contiguous = (cur_addr < ring_end) ? std::min(remaining, ring_end - cur_addr) : remaining;
        const uint8_t* p = ctx.translate_read_ptr(cur_addr, false, contiguous);
        if (p == nullptr) [[unlikely]] return false;
        if (dst != nullptr) {
            std::memcpy(dst, p, contiguous);
            dst += contiguous;
        }
        remaining -= contiguous;
        cur_addr   = advance_chain_addr(ctx, cur_addr, contiguous, true);
    }
    return true;
}

struct ChainWalkSummary {
    DmaWalkStatus status          = DmaWalkStatus::Ok;
    uint32_t      total_bytes     = 0;
    uint32_t      total_spr_bytes = 0;
    uint32_t      tags_visited    = 0;
    uint32_t      final_tadr      = 0;
    uint32_t      final_madr      = 0;
    uint32_t      final_asr0      = 0;
    uint32_t      final_asr1      = 0;
    uint8_t       final_asp       = 0;
    bool          irq_triggered   = false;
};

// Se dst_base == nullptr, apenas mede e valida a cadeia; caso contrário copia sincronamente para dst_base.
[[nodiscard]] ChainWalkSummary run_chain_pass(
    const EEContext& ctx,
    const DmaChannelRegs& regs,
    bool mfifo_enabled,
    uint8_t* dst_base) noexcept
{
    ChainWalkSummary out{};
    uint8_t* write_cursor = dst_base;

    uint32_t cur_tadr = mfifo_enabled ? ctx.mfifo.wrap_mfifo_addr(regs.tadr) : (regs.tadr & 0x7FFFFFF0u);
    bool     tadr_spr = ((regs.tadr & 0x80000000u) != 0u) || EEContext::is_scratchpad_addr(regs.tadr);
    uint8_t  asp      = regs.asp();
    uint32_t asr[2]   = {regs.asr0, regs.asr1};
    uint32_t last_madr = regs.madr;
    const bool tte    = regs.tte();
    const bool tie    = regs.tie();

    bool done = false;
    while (!done) {
        if (out.tags_visited >= kMaxTagsPerChain) [[unlikely]] {
            out.status = DmaWalkStatus::MaxTagsExceeded;
            return out;
        }

        const uint8_t* tag_ptr = ctx.translate_read_ptr(cur_tadr, tadr_spr, 16u);
        if (tag_ptr == nullptr) [[unlikely]] {
            out.status = DmaWalkStatus::InvalidAddress;
            return out;
        }

        uint64_t tag_lo = 0, tag_hi = 0;
        std::memcpy(&tag_lo, tag_ptr, 8u);
        std::memcpy(&tag_hi, tag_ptr + 8u, 8u);
        const DmaTag tag = DmaTag::decode(tag_lo, tag_hi);
        ++out.tags_visited;

        if (tte) {
            if (write_cursor != nullptr) {
                std::memcpy(write_cursor, &tag.upper_64, 8u);
                write_cursor += 8u;
            }
            out.total_bytes += 8u;
        }

        const uint32_t data_bytes = static_cast<uint32_t>(tag.qwc) * 16u;
        const uint32_t after_tag  = advance_chain_addr(ctx, cur_tadr, 16u, mfifo_enabled && !tadr_spr);

        uint32_t data_addr  = 0;
        bool     data_spr   = false;
        bool     data_mfifo = false;
        uint32_t next_tadr  = cur_tadr;
        bool     next_spr   = tadr_spr;

        switch (tag.id) {
            case DmaTagId::REFE:
                data_addr  = tag.addr;
                data_spr   = tag.spr || EEContext::is_scratchpad_addr(tag.addr);
                data_mfifo = false;
                next_tadr  = after_tag;
                done       = true;
                break;

            case DmaTagId::CNT:
                data_addr  = after_tag;
                data_spr   = tadr_spr;
                data_mfifo = mfifo_enabled && !tadr_spr;
                next_tadr  = advance_chain_addr(ctx, after_tag, data_bytes, data_mfifo);
                break;

            case DmaTagId::NEXT:
                data_addr  = after_tag;
                data_spr   = tadr_spr;
                data_mfifo = mfifo_enabled && !tadr_spr;
                next_tadr  = (mfifo_enabled && !tag.spr) ? ctx.mfifo.wrap_mfifo_addr(tag.addr) : tag.addr;
                next_spr   = tag.spr || EEContext::is_scratchpad_addr(tag.addr);
                break;

            case DmaTagId::REF:
            case DmaTagId::REFS:
                data_addr  = tag.addr;
                data_spr   = tag.spr || EEContext::is_scratchpad_addr(tag.addr);
                data_mfifo = false;
                next_tadr  = after_tag;
                break;

            case DmaTagId::CALL: {
                if (asp >= 2u) [[unlikely]] {
                    out.status = DmaWalkStatus::CallStackOverflow;
                    return out;
                }
                data_addr  = after_tag;
                data_spr   = tadr_spr;
                data_mfifo = mfifo_enabled && !tadr_spr;
                const uint32_t ret_addr = advance_chain_addr(ctx, after_tag, data_bytes, data_mfifo);
                asr[asp++] = ret_addr | (tadr_spr ? 0x80000000u : 0u);
                next_tadr  = tag.addr;
                next_spr   = tag.spr || EEContext::is_scratchpad_addr(tag.addr);
                break;
            }

            case DmaTagId::RET:
                data_addr  = after_tag;
                data_spr   = tadr_spr;
                data_mfifo = mfifo_enabled && !tadr_spr;
                if (asp == 0u) {
                    next_tadr = advance_chain_addr(ctx, after_tag, data_bytes, data_mfifo);
                    done      = true;
                } else {
                    const uint32_t popped = asr[--asp];
                    next_spr  = ((popped & 0x80000000u) != 0u) || EEContext::is_scratchpad_addr(popped);
                    next_tadr = popped & 0x7FFFFFF0u;
                }
                break;

            case DmaTagId::END:
                data_addr  = after_tag;
                data_spr   = tadr_spr;
                data_mfifo = mfifo_enabled && !tadr_spr;
                next_tadr  = advance_chain_addr(ctx, after_tag, data_bytes, data_mfifo);
                done       = true;
                break;
        }

        if (data_bytes > 0u) {
            if (!copy_ring_or_linear(ctx, write_cursor, data_addr, data_spr, data_bytes, data_mfifo)) [[unlikely]] {
                out.status = DmaWalkStatus::InvalidAddress;
                return out;
            }
            if (write_cursor != nullptr) {
                write_cursor += data_bytes;
            }
            out.total_bytes += data_bytes;
            if (data_spr) {
                out.total_spr_bytes += data_bytes;
            }
        }

        last_madr = data_addr;
        cur_tadr  = next_tadr;
        tadr_spr  = next_spr;

        if (tag.irq && tie) {
            out.irq_triggered = true;
            done              = true;
        }
    }

    out.final_tadr = cur_tadr | (tadr_spr ? 0x80000000u : 0u);
    out.final_madr = last_madr;
    out.final_asr0 = asr[0];
    out.final_asr1 = asr[1];
    out.final_asp  = asp;
    return out;
}

} // namespace

LinearizedDmaTransfer walk_dma_transfer(
    EEContext& ctx,
    DmaChannelId channel,
    DmaChannelRegs& regs,
    ps2::runtime::FrameLinearArena& arena,
    bool mfifo_enabled) noexcept
{
    LinearizedDmaTransfer result{};
    result.causal_seq_id   = ctx.next_causal_seq();
    result.recomp_draw_tag = ctx.current_recomp_draw_tag;
    result.channel         = channel;

    const uint8_t mod = regs.mode();

    if (mod == 0u) {
        const uint32_t qwc   = (regs.qwc == 0u) ? 0x10000u : (regs.qwc & 0xFFFFu);
        const uint32_t bytes = qwc * 16u;
        const bool is_spr    = EEContext::is_scratchpad_addr(regs.madr, (regs.madr & 0x80000000u) != 0u);

        uint8_t* dst = arena.alloc_aligned(bytes, 16);
        if (dst == nullptr) [[unlikely]] {
            result.status = DmaWalkStatus::ArenaOutOfMemory;
            regs.clear_str();
            return result;
        }

        if (!copy_ring_or_linear(ctx, dst, regs.madr, is_spr, bytes, mfifo_enabled)) [[unlikely]] {
            result.status = DmaWalkStatus::InvalidAddress;
            regs.clear_str();
            return result;
        }

        regs.madr = advance_chain_addr(ctx, regs.madr, bytes, mfifo_enabled && !is_spr);
        regs.qwc  = 0u;
        regs.clear_str();

        result.payload_ptr      = dst;
        result.payload_bytes    = bytes;
        result.tags_visited     = 1u;
        result.spr_bytes_copied = is_spr ? bytes : 0u;
        return result;
    }

    // Passada 1: valida cadeia e mede tamanho total sem alocação heap
    const ChainWalkSummary measure = run_chain_pass(ctx, regs, mfifo_enabled, nullptr);
    if (measure.status != DmaWalkStatus::Ok) [[unlikely]] {
        result.status = measure.status;
        regs.clear_str();
        return result;
    }

    uint8_t* dst_base = (measure.total_bytes > 0u) ? arena.alloc_aligned(measure.total_bytes, 16) : nullptr;
    if (measure.total_bytes > 0u && dst_base == nullptr) [[unlikely]] {
        result.status = DmaWalkStatus::ArenaOutOfMemory;
        regs.clear_str();
        return result;
    }

    // Passada 2: copia sincronamente para a FrameLinearArena (inclui snapshot imediato de SPRAM)
    const ChainWalkSummary copied = run_chain_pass(ctx, regs, mfifo_enabled, dst_base);
    if (copied.status != DmaWalkStatus::Ok) [[unlikely]] {
        result.status = copied.status;
        regs.clear_str();
        return result;
    }

    regs.tadr = copied.final_tadr;
    regs.madr = copied.final_madr;
    regs.qwc  = 0u;
    regs.asr0 = copied.final_asr0;
    regs.asr1 = copied.final_asr1;
    regs.set_asp(copied.final_asp);
    regs.clear_str();

    if (mfifo_enabled) {
        const uint32_t tadr_phys = copied.final_tadr & 0x7FFFFFF0u;
        if (channel == DmaChannelId::VIF1) {
            ctx.mfifo.d1_tadr.store(tadr_phys, std::memory_order_release);
        } else if (channel == DmaChannelId::GIF) {
            ctx.mfifo.d2_tadr.store(tadr_phys, std::memory_order_release);
        }
    }

    result.payload_ptr      = dst_base;
    result.payload_bytes    = copied.total_bytes;
    result.tags_visited     = copied.tags_visited;
    result.spr_bytes_copied = copied.total_spr_bytes;
    result.irq_triggered    = copied.irq_triggered;
    return result;
}

DmaWalkStatus execute_from_spr_mfifo_write(EEContext& ctx, DmaChannelRegs& ch8_regs) noexcept {
    const uint32_t qwc   = (ch8_regs.qwc == 0u) ? 0x10000u : (ch8_regs.qwc & 0xFFFFu);
    const uint32_t bytes = qwc * 16u;

    const uint8_t* src = ctx.translate_read_ptr(ch8_regs.sadr, true, bytes);
    if (src == nullptr) [[unlikely]] {
        ch8_regs.clear_str();
        return DmaWalkStatus::InvalidAddress;
    }

    uint32_t dst_addr       = ctx.mfifo.wrap_mfifo_addr(ch8_regs.madr);
    uint32_t remaining      = bytes;
    const uint32_t ring_end = ctx.mfifo.d_rbor + ctx.mfifo.d_rbsr + 16u;

    while (remaining > 0u) {
        const uint32_t chunk = (dst_addr < ring_end) ? std::min(remaining, ring_end - dst_addr) : remaining;
        uint8_t* dst = ctx.translate_write_ptr(dst_addr, false, chunk);
        if (dst == nullptr) [[unlikely]] {
            ch8_regs.clear_str();
            return DmaWalkStatus::InvalidAddress;
        }
        std::memcpy(dst, src, chunk);
        src       += chunk;
        remaining -= chunk;
        dst_addr   = advance_chain_addr(ctx, dst_addr, chunk, true);
    }

    ch8_regs.madr = dst_addr;
    ch8_regs.sadr = (ch8_regs.sadr + bytes) & kScratchpadMask;
    ch8_regs.qwc  = 0u;
    ch8_regs.clear_str();
    ctx.mfifo.d8_madr.store(dst_addr, std::memory_order_release);
    return DmaWalkStatus::Ok;
}

} // namespace ps2::ee
