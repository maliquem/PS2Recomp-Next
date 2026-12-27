// include/vif_vu1/vif1_unpack.hpp
#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace ps2::vif1 {

struct VIF1State {
    uint8_t  cl   = 1;     // STCYCL.CL
    uint8_t  wl   = 1;     // STCYCL.WL
    uint8_t  mode = 0;     // STMOD (0=Normal, 1=Offset, 2=Difference, 3=WriteRow)
    uint32_t mask = 0;     // STMASK (4 ciclos x 4 canais x 2 bits)
    alignas(16) int32_t row[4]{0, 0, 0, 0}; // R0..R3 (STROW)
    alignas(16) int32_t col[4]{0, 0, 0, 0}; // C0..C3 (STCOL)

    uint16_t base   = 0;   // BASE (em quadwords na VU Mem)
    uint16_t offset = 0;   // OFFSET (em quadwords)
    uint16_t tops   = 0;   // TOPS (endereço alvo do próximo UNPACK com FLG=1)
    uint16_t top    = 0;   // TOP (endereço latched para XTOP na VU1)
    uint16_t itop   = 0;   // ITOP (latched para XITOP na VU1)
    uint16_t mark          = 0;   // MARK
    uint16_t last_mscal_pc = 0;   // Último PC de MSCAL/MSCALF para retomada via MSCNT
    bool     dbf           = false; // Double Buffer Flag
    bool     path3_masked = false;

    // Atualiza TOP/ITOP visíveis à VU1 e alterna TOPS entre BASE e BASE+OFFSET no MSCAL/MSCALF/MSCNT
    inline void latch_on_mscal(uint16_t& out_vu_top, uint16_t& out_vu_itop) noexcept {
        top         = tops & 0x3FFu;
        out_vu_top  = top;
        out_vu_itop = itop & 0x3FFu;
        if (dbf) {
            dbf  = false;
            tops = base & 0x3FFu;
        } else {
            dbf  = true;
            tops = (base + offset) & 0x3FFu;
        }
    }

    inline void set_base(uint16_t b) noexcept {
        base = b & 0x3FFu;
    }

    inline void set_offset(uint16_t off) noexcept {
        offset = off & 0x3FFu;
        dbf    = false;
        tops   = base & 0x3FFu;
    }
};

// Executa um comando VIF1 UNPACK completo (todos os 13 formatos, AVX2 fast-path, CL/WL, STMASK, STMOD, TOPS)
// Invalida automaticamente os bits correspondentes em shadow_valid_mask[16].
const uint8_t* execute_vif1_unpack(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint64_t* shadow_valid_mask,
    uint32_t vifcode,
    const uint8_t* payload_start) noexcept;

// Callbacks opcionais para executar um stream linearizado de VIFcodes completo
struct Vif1StreamCallbacks {
    void* user = nullptr;
    void (*on_mpg)(void* user, uint16_t dst_pc, const uint64_t* code64, uint32_t count) = nullptr;
    void (*on_mscal)(void* user, uint16_t entry_pc, bool is_mscnt, uint16_t vu_top, uint16_t vu_itop) = nullptr;
    void (*on_direct)(void* user, const uint8_t* gif_data, uint32_t byte_len, bool is_hl) = nullptr;
    void (*on_mskpath3)(void* user, bool masked) = nullptr;
    void (*on_flush)(void* user, uint8_t flush_cmd) = nullptr;
    void (*on_unpack)(void* user, uint32_t vifcode, uint16_t dst_addr, uint32_t num_qw, const __m128i* vu_mem_qwords) = nullptr;
};

// Decodifica e executa um bloco de VIFcodes (proveniente do DMAC Walker)
void execute_vif1_stream(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint64_t* shadow_valid_mask,
    const uint8_t* stream_start,
    std::size_t stream_bytes,
    const Vif1StreamCallbacks& cb = {}) noexcept;

} // namespace ps2::vif1
