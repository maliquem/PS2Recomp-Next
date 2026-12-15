// include/ee/dmac_walker.hpp
#pragma once

#include "common/spsc_queue.hpp"
#include "ee/ee_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ps2::ee {

enum class DmaChannelId : uint8_t {
    VIF0    = 0,
    VIF1    = 1,
    GIF     = 2,
    fromIPU = 3,
    toIPU   = 4,
    SIF0    = 5,
    SIF1    = 6,
    SIF2    = 7,
    fromSPR = 8,
    toSPR   = 9
};

enum class DmaTagId : uint8_t {
    REFE = 0, // Transfere QWC de ADDR e encerra
    CNT  = 1, // Transfere QWC após tag; próxima tag após dados
    NEXT = 2, // Transfere QWC após tag; próxima tag em ADDR
    REF  = 3, // Transfere QWC de ADDR; próxima tag em TAG_ADDR + 16
    REFS = 4, // Igual REF com controle de stall (D_STADR)
    CALL = 5, // Transfere QWC após tag; empilha TAG_ADDR+16+QWC*16 em ASR0/1; salta p/ ADDR
    RET  = 6, // Transfere QWC após tag; desempilha ASR0/1 (encerra se ASP==0)
    END  = 7  // Transfere QWC após tag e encerra
};

struct DmaTag {
    uint16_t qwc      = 0;
    uint8_t  pce      = 0;
    DmaTagId id       = DmaTagId::END;
    bool     irq      = false;
    uint32_t addr     = 0;
    bool     spr      = false;
    uint64_t upper_64 = 0; // Bits [127:64] usados quando CHCR.TTE == 1

    [[nodiscard]] static DmaTag decode(uint64_t lo, uint64_t hi) noexcept {
        DmaTag t{};
        t.qwc      = static_cast<uint16_t>(lo & 0xFFFFu);
        t.pce      = static_cast<uint8_t>((lo >> 26) & 0x3u);
        t.id       = static_cast<DmaTagId>((lo >> 28) & 0x7u);
        t.irq      = ((lo >> 31) & 1u) != 0u;
        t.addr     = static_cast<uint32_t>((lo >> 32) & 0x7FFFFFF0u);
        t.spr      = ((lo >> 63) & 1u) != 0u;
        t.upper_64 = hi;
        return t;
    }
};

struct DmaChannelRegs {
    uint32_t chcr = 0; // bit0=DIR, [3:2]=MOD (0=Normal,1=Chain,2=Interleave), [5:4]=ASP, bit6=TTE, bit7=TIE, bit8=STR
    uint32_t madr = 0;
    uint32_t qwc  = 0;
    uint32_t tadr = 0;
    uint32_t asr0 = 0;
    uint32_t asr1 = 0;
    uint32_t sadr = 0;

    [[nodiscard]] uint8_t mode() const noexcept { return static_cast<uint8_t>((chcr >> 2) & 0x3u); }
    [[nodiscard]] uint8_t asp()  const noexcept { return static_cast<uint8_t>((chcr >> 4) & 0x3u); }
    [[nodiscard]] bool    tte()  const noexcept { return ((chcr >> 6) & 1u) != 0u; }
    [[nodiscard]] bool    tie()  const noexcept { return ((chcr >> 7) & 1u) != 0u; }
    [[nodiscard]] bool    str()  const noexcept { return ((chcr >> 8) & 1u) != 0u; }

    void set_asp(uint8_t v) noexcept {
        chcr = (chcr & ~(0x3u << 4)) | ((static_cast<uint32_t>(v) & 0x3u) << 4);
    }

    void clear_str() noexcept { chcr &= ~(1u << 8); }
};

enum class DmaWalkStatus : uint8_t {
    Ok = 0,
    ArenaOutOfMemory,
    InvalidAddress,
    CallStackOverflow,
    MaxTagsExceeded
};

// Pacote linearizado e imutável pronto para envio em fila SPSC (trivially copyable)
struct alignas(32) LinearizedDmaTransfer {
    uint64_t       causal_seq_id      = 0;
    const uint8_t* payload_ptr        = nullptr; // Sempre residente na FrameLinearArena (snapshot seguro)
    uint32_t       payload_bytes      = 0;
    uint32_t       recomp_draw_tag    = 0;
    uint32_t       tags_visited       = 0;
    uint32_t       spr_bytes_copied   = 0;
    DmaChannelId   channel            = DmaChannelId::VIF1;
    DmaWalkStatus  status             = DmaWalkStatus::Ok;
    bool           irq_triggered      = false;
};

// Lineariza sincronamente uma transferência DMA (Normal ou Source Chain, incluindo SPRAM snapshot, TTE e MFIFO)
// Deve ser chamado na thread EE antes de retornar ao jogo para satisfazer o Hard Invariant #4.
[[nodiscard]] LinearizedDmaTransfer walk_dma_transfer(
    EEContext& ctx,
    DmaChannelId channel,
    DmaChannelRegs& regs,
    ps2::runtime::FrameLinearArena& arena,
    bool mfifo_enabled = false) noexcept;

// Executa CH8 (fromSPR) gravando no anel MFIFO em RDRAM e opcionalmente gerando snapshot na arena
[[nodiscard]] DmaWalkStatus execute_from_spr_mfifo_write(
    EEContext& ctx,
    DmaChannelRegs& ch8_regs) noexcept;

} // namespace ps2::ee
