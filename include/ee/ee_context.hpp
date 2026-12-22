// include/ee/ee_context.hpp
#pragma once

#include <immintrin.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ps2::ee {

inline constexpr uint32_t kRdramSizeBytes      = 32u * 1024u * 1024u; // 32 MiB
inline constexpr uint32_t kScratchpadBaseAddr  = 0x70000000u;
inline constexpr uint32_t kScratchpadSizeBytes = 16u * 1024u;         // 16 KiB
inline constexpr uint32_t kScratchpadMask      = kScratchpadSizeBytes - 1u;

// Registradores globais de controle do DMAC e anel MFIFO (compartilhados lock-free entre EE e VIF1/GIF)
struct alignas(64) DmacMfifoState {
    uint32_t d_ctrl = 0; // Bits [3:2] = MFD (0=off, 2=VIF1, 3=GIF)
    uint32_t d_rbor = 0; // Ring Buffer Offset Register (base em RDRAM)
    uint32_t d_rbsr = 0; // Ring Buffer Size Register (máscara de wrap, ex.: 0xFFF0)
    uint32_t d_stadr = 0;

    alignas(64) std::atomic<uint32_t> d1_tadr{0};
    alignas(64) std::atomic<uint32_t> d2_tadr{0};
    alignas(64) std::atomic<uint32_t> d8_madr{0};

    [[nodiscard]] uint32_t mfifo_drain_channel() const noexcept {
        return (d_ctrl >> 2) & 0x3u;
    }

    [[nodiscard]] uint32_t wrap_mfifo_addr(uint32_t addr) const noexcept {
        return d_rbor | (addr & d_rbsr);
    }
};

// Contexto completo do Emotion Engine (R5900 128-bit GPRs + COP1 + VU0 Macro + SPRAM 16 KiB)
struct alignas(64) EEContext {
    // R5900 128-bit General Purpose Registers ($zero .. $ra)
    alignas(16) std::array<__m128i, 32> gpr{};
    uint64_t hi[2]{0, 0};
    uint64_t lo[2]{0, 0};
    uint32_t sa = 0;
    uint32_t pc = 0;

    // COP1 (FPU não-IEEE 754)
    alignas(16) std::array<float, 32> fpr{};
    float    fpu_acc = 0.0f;
    uint32_t fcr0    = 0x00002E00u;
    uint32_t fcr31   = 0;

    // COP2 / VU0 Macro Mode
    alignas(16) std::array<__m128, 32> vu0_vf{};
    std::array<uint16_t, 16>           vu0_vi{};
    alignas(16) __m128                 vu0_acc = _mm_setzero_ps();
    float    vu0_q      = 1.0f;
    float    vu0_p      = 0.0f;
    float    vu0_i      = 0.0f;
    uint32_t vu0_clip   = 0;
    uint32_t vu0_mac    = 0;
    uint32_t vu0_status = 0;

    // Scratchpad RAM (16 KiB @ 0x70000000) — exige snapshot síncrono imediato em DMA Kick!
    alignas(64) std::array<uint8_t, kScratchpadSizeBytes> scratchpad{};

    // Ponteiro externo para a RAM principal de 32 MiB do EE e FastMem Arena 4 GiB
    uint8_t*    rdram          = nullptr;
    std::size_t rdram_size     = kRdramSizeBytes;
    uint8_t*    fastmem_base   = nullptr;
    uint8_t*    scratchpad_ptr = nullptr;

    // Contabilidade determinística de ciclos (compile-time superblock cycle_budget)
    int64_t  cycle_budget = 0;
    uint64_t total_cycles = 0;

    // Registradores COP0 essenciais para exceções, timers internos e mascaramento de IRQ
    uint32_t cop0_status  = 0x70030C00u;
    uint32_t cop0_cause   = 0;
    uint32_t cop0_epc     = 0;
    uint32_t cop0_count   = 0;
    uint32_t cop0_compare = 0;

    // Estado de controle MFIFO
    DmacMfifoState mfifo{};

    // Tag semântica Recomp-Aware (Seção 6: 0=Default, 1=UI_2D, 2=World_3D, 3=Shadow, 4=Skip_HLE)
    uint32_t current_recomp_draw_tag = 0;

    // Contador causal monotônico para arbitragem determinística EE -> VIF1 / VU1 / GIF
    alignas(64) std::atomic<uint64_t> causal_seq_counter{1};

    void init(uint8_t* external_rdram, std::size_t size_bytes = kRdramSizeBytes) noexcept {
        rdram          = external_rdram;
        rdram_size     = size_bytes;
        fastmem_base   = nullptr;
        scratchpad_ptr = scratchpad.data();
        gpr.fill(_mm_setzero_si128());
        hi[0] = 0; hi[1] = 0;
        lo[0] = 0; lo[1] = 0;
        sa = 0;
        pc = 0;
        fpr.fill(0.0f);
        fpu_acc = 0.0f;
        fcr0    = 0x00002E00u;
        fcr31   = 0;
        vu0_vf.fill(_mm_setzero_ps());
        vu0_vf[0] = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f); // VF00 = (0, 0, 0, 1)
        vu0_vi.fill(0);
        vu0_acc    = _mm_setzero_ps();
        vu0_q      = 1.0f;
        vu0_p      = 0.0f;
        vu0_i      = 0.0f;
        vu0_clip   = 0;
        vu0_mac    = 0;
        vu0_status = 0;
        scratchpad.fill(0);
        cycle_budget = 0;
        total_cycles = 0;
        cop0_status  = 0x70030C00u;
        cop0_cause   = 0;
        cop0_epc     = 0;
        cop0_count   = 0;
        cop0_compare = 0;
        current_recomp_draw_tag = 0;
    }

    void bind_fastmem(uint8_t* arena_base) noexcept {
        fastmem_base   = arena_base;
        rdram          = arena_base;
        rdram_size     = kRdramSizeBytes;
        scratchpad_ptr = (arena_base != nullptr) ? (arena_base + kScratchpadBaseAddr) : scratchpad.data();
    }

    [[nodiscard]] uint64_t gpr_u64(std::size_t reg) const noexcept {
        if (reg == 0u || reg >= 32u) return 0u;
        uint64_t v = 0;
        std::memcpy(&v, &gpr[reg], sizeof(v));
        return v;
    }

    [[nodiscard]] uint32_t gpr_u32(std::size_t reg) const noexcept {
        return static_cast<uint32_t>(gpr_u64(reg));
    }

    [[nodiscard]] int32_t gpr_s32(std::size_t reg) const noexcept {
        return static_cast<int32_t>(gpr_u32(reg));
    }

    void set_gpr_u64(std::size_t reg, uint64_t val) noexcept {
        if (reg == 0u || reg >= 32u) return;
        gpr[reg] = _mm_cvtsi64_si128(static_cast<long long>(val));
    }

    void set_gpr_s32(std::size_t reg, int32_t val) noexcept {
        set_gpr_u64(reg, static_cast<uint64_t>(static_cast<int64_t>(val)));
    }

    void set_gpr_u32(std::size_t reg, uint32_t val) noexcept {
        set_gpr_u64(reg, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(val))));
    }

    [[nodiscard]] uint64_t next_causal_seq() noexcept {
        return causal_seq_counter.fetch_add(1u, std::memory_order_relaxed);
    }

    [[nodiscard]] static constexpr bool is_scratchpad_addr(uint32_t addr, bool spr_bit = false) noexcept {
        return spr_bit || ((addr & 0x70000000u) == kScratchpadBaseAddr);
    }

    [[nodiscard]] const uint8_t* translate_read_ptr(uint32_t addr, bool spr_bit, std::size_t bytes) const noexcept {
        if (is_scratchpad_addr(addr, spr_bit)) {
            const uint32_t ofs = addr & (kScratchpadMask & ~0xFu);
            if (ofs + bytes > kScratchpadSizeBytes) [[unlikely]] {
                return nullptr;
            }
            const uint8_t* spr = (scratchpad_ptr != nullptr) ? scratchpad_ptr : scratchpad.data();
            return spr + ofs;
        }
        if (rdram == nullptr) [[unlikely]] {
            return nullptr;
        }
        const uint32_t phys = addr & 0x01FFFFF0u;
        if (phys + bytes > rdram_size) [[unlikely]] {
            return nullptr;
        }
        return rdram + phys;
    }

    [[nodiscard]] uint8_t* translate_write_ptr(uint32_t addr, bool spr_bit, std::size_t bytes) noexcept {
        if (is_scratchpad_addr(addr, spr_bit)) {
            const uint32_t ofs = addr & (kScratchpadMask & ~0xFu);
            if (ofs + bytes > kScratchpadSizeBytes) [[unlikely]] {
                return nullptr;
            }
            uint8_t* spr = (scratchpad_ptr != nullptr) ? scratchpad_ptr : scratchpad.data();
            return spr + ofs;
        }
        if (rdram == nullptr) [[unlikely]] {
            return nullptr;
        }
        const uint32_t phys = addr & 0x01FFFFF0u;
        if (phys + bytes > rdram_size) [[unlikely]] {
            return nullptr;
        }
        return rdram + phys;
    }
};

} // namespace ps2::ee
