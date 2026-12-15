// include/vif_vu1/vu1_context.hpp
#pragma once

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ps2::vu1 {

// Vértice de alta precisão emitido pelo parser XGKICK (fundindo shadow_f32 com bit ADC inteiro)
struct alignas(16) XgkickVertex {
    float    x = 0.0f;
    float    y = 0.0f;
    float    z = 0.0f;
    float    q = 1.0f;
    float    s = 0.0f;
    float    t = 0.0f;
    uint32_t rgba = 0x80808080u;
    uint32_t fog  = 0xFFu;
    bool     use_uv       = false;
    bool     drawing_kick = true;
};

struct XgkickRegWrite {
    uint8_t  reg_addr = 0;
    uint64_t value    = 0;
};

// Pacote extraído de um XGKICK (suporta GIFtag PACKED, REGLIST e IMAGE)
struct XgkickParsedPacket {
    uint8_t  flg      = 0; // 0=PACKED, 1=REGLIST, 2/3=IMAGE
    bool     eop      = true;
    bool     pre      = false;
    uint16_t prim_reg = 0;
    uint32_t qwords_consumed = 0;

    std::vector<XgkickVertex>   vertices;
    std::vector<XgkickRegWrite> reg_writes;
    std::vector<uint8_t>        image_bytes;
};

// Fila compacta de latência de 4 ciclos para MAC, STATUS e CLIP (cross-BB e intra-BB)
struct FlagPipe4 {
    enum Kind : uint8_t {
        None   = 0,
        Mac    = 1,
        Fsset  = 2,
        Clip   = 3,
    };

    struct Entry {
        uint32_t issue_cycle   = 0;
        uint32_t ready_cycle   = 0;
        uint32_t clip_val      = 0;
        uint16_t mac_val       = 0;
        uint16_t status_val    = 0;
        Kind     kind          = None;
        bool     writes_status = true;
    };

    static constexpr std::size_t kCap = 16u;
    std::array<Entry, kCap> slots{};
    uint8_t  head         = 0;
    uint8_t  count        = 0;
    uint32_t working_clip = 0;

    inline void reset(uint32_t init_clip = 0u) noexcept {
        head         = 0;
        count        = 0;
        working_clip = init_clip & 0xFFFFFFu;
    }

    inline void commit_entry(const Entry& e, uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        if (e.kind == Mac) {
            mac_flags = e.mac_val;
            if (e.writes_status) {
                const uint16_t live = e.status_val & 0xFu;
                // Preserva I/D ([5:4]) e sticky ([11:6]) existentes, atualiza live [3:0] e acumula sticky [9:6]
                status_flags = static_cast<uint16_t>((status_flags & 0xFF0u) | live | (live << 6));
            }
        } else if (e.kind == Fsset) {
            status_flags = static_cast<uint16_t>((status_flags & 0x3Fu) | (e.status_val & 0xFC0u));
        } else if (e.kind == Clip) {
            clip_flags = e.clip_val & 0xFFFFFFu;
        }
    }

    inline void retire(uint32_t cyc, uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        while (count > 0u) {
            const Entry& front = slots[head];
            if (front.ready_cycle > cyc) {
                break;
            }
            commit_entry(front, mac_flags, status_flags, clip_flags);
            head = static_cast<uint8_t>((head + 1u) & (kCap - 1u));
            --count;
        }
    }

    inline void flush_all(uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        while (count > 0u) {
            commit_entry(slots[head], mac_flags, status_flags, clip_flags);
            head = static_cast<uint8_t>((head + 1u) & (kCap - 1u));
            --count;
        }
    }

    inline void push(const Entry& e, uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        if (count >= kCap) {
            commit_entry(slots[head], mac_flags, status_flags, clip_flags);
            head = static_cast<uint8_t>((head + 1u) & (kCap - 1u));
            --count;
        }
        const uint8_t tail = static_cast<uint8_t>((head + count) & (kCap - 1u));
        slots[tail] = e;
        ++count;
    }

    inline void push_mac(uint32_t cyc, uint16_t mac_v, uint16_t status6, bool writes_status,
                         uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        Entry e{};
        e.issue_cycle   = cyc;
        e.ready_cycle   = cyc + 4u;
        e.mac_val       = mac_v;
        e.status_val    = status6;
        e.kind          = Mac;
        e.writes_status = writes_status;
        push(e, mac_flags, status_flags, clip_flags);
    }

    inline void push_fsset(uint32_t cyc, uint16_t sticky_imm,
                           uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        for (uint8_t i = 0; i < count; ++i) {
            Entry& sl = slots[(head + i) & (kCap - 1u)];
            if (sl.issue_cycle == cyc && sl.kind == Mac) {
                sl.writes_status = false;
            }
        }
        Entry e{};
        e.issue_cycle = cyc;
        e.ready_cycle = cyc + 4u;
        e.status_val  = sticky_imm & 0xFC0u;
        e.kind        = Fsset;
        push(e, mac_flags, status_flags, clip_flags);
    }

    inline void push_clip(uint32_t cyc, uint32_t clip6,
                          uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        working_clip = ((working_clip << 6) | (clip6 & 0x3Fu)) & 0xFFFFFFu;
        Entry e{};
        e.issue_cycle = cyc;
        e.ready_cycle = cyc + 4u;
        e.clip_val    = working_clip;
        e.kind        = Clip;
        push(e, mac_flags, status_flags, clip_flags);
    }

    inline void push_fcset(uint32_t cyc, uint32_t clip24,
                           uint16_t& mac_flags, uint16_t& status_flags, uint32_t& clip_flags) noexcept {
        working_clip = clip24 & 0xFFFFFFu;
        for (uint8_t i = 0; i < count; ++i) {
            Entry& sl = slots[(head + i) & (kCap - 1u)];
            if (sl.issue_cycle == cyc && sl.kind == Clip) {
                sl.kind = None;
            }
        }
        Entry e{};
        e.issue_cycle = cyc;
        e.ready_cycle = cyc + 4u;
        e.clip_val    = working_clip;
        e.kind        = Clip;
        push(e, mac_flags, status_flags, clip_flags);
    }
};

// Estado completo da VU1 + Shadow Float Memory pré-FTOI4 (Hard Invariant #5)
struct alignas(64) VU1Context {
    // 16 KiB VU1 Data Mem (1024 quadwords) — sempre preservada bit-a-bit em inteiros 12.4
    alignas(32) __m128 vu_mem[1024]{};
    // 16 KiB Shadow Float Memory pré-FTOI4 (precisão sub-pixel preservada)
    alignas(32) __m128 shadow_f32[1024]{};
    // Bitmask 1024 bits (16 x uint64_t): 1 = shadow_f32[addr] válido
    std::array<uint64_t, 16> shadow_mask{};

    // Registradores vetoriais VF00..VF31 e sua sombra pré-FTOI4
    alignas(32) __m128 vf[32]{};
    alignas(32) __m128 vf_shadow[32]{};
    uint32_t           vf_has_shadow_mask = 0u;
    alignas(16) __m128 acc = _mm_setzero_ps();

    // Registradores inteiros VI00..VI15 + especiais
    std::array<uint16_t, 16> vi{};
    uint16_t top         = 0;
    uint16_t itop        = 0;
    uint16_t xgkick_addr = 0;
    uint16_t exit_pc     = 0;
    bool     abnormal_exit = false;
    float    reg_q       = 1.0f;
    float    reg_p       = 0.0f;
    float    reg_i       = 0.0f;
    uint32_t clip_flags  = 0;
    uint16_t mac_flags   = 0;
    uint16_t status_flags = 0;
    uint32_t rng_state   = 0x3F800000u;
    FlagPipe4 flag_pipe{};

    // 16 KiB Micro Mem (2048 instruções VLIW de 64 bits)
    alignas(64) std::array<uint64_t, 2048> micro_mem{};

    // Callback opcional disparado em cada instrução XGKICK
    void* xgkick_user = nullptr;
    void (*on_xgkick)(void* user, const VU1Context& ctx, uint16_t kick_addr) = nullptr;

    // Ponteiro opcional para memória VU1 externa (16 KiB, zero-copy ao integrar com PS2Memory)
    __m128* ext_vu_mem = nullptr;

    [[nodiscard]] inline __m128* vu_mem_ptr() noexcept {
        return (ext_vu_mem != nullptr) ? ext_vu_mem : vu_mem;
    }
    [[nodiscard]] inline const __m128* vu_mem_ptr() const noexcept {
        return (ext_vu_mem != nullptr) ? ext_vu_mem : vu_mem;
    }

    void reset() noexcept {
        std::memset(vu_mem, 0, sizeof(vu_mem));
        std::memset(shadow_f32, 0, sizeof(shadow_f32));
        shadow_mask.fill(0ULL);
        for (auto& r : vf) r = _mm_setzero_ps();
        for (auto& r : vf_shadow) r = _mm_setzero_ps();
        vf[0] = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
        vf_has_shadow_mask = 0u;
        acc = _mm_setzero_ps();
        vi.fill(0);
        top = itop = xgkick_addr = 0;
        reg_q = 1.0f;
        reg_p = reg_i = 0.0f;
        clip_flags = 0;
        mac_flags = status_flags = 0;
        flag_pipe.reset(0u);
    }

    inline void store_plain(uint16_t addr, __m128 val) noexcept {
        const uint16_t a = addr & 0x3FFu;
        _mm_storeu_ps(reinterpret_cast<float*>(&vu_mem_ptr()[a]), val);
        shadow_mask[a >> 6] &= ~(1ULL << (a & 63u));
    }

    inline void store_shadow_ftoi4(uint16_t addr, __m128 raw_int_qword, __m128 pre_ftoi4_xyz) noexcept {
        const uint16_t a = addr & 0x3FFu;
        _mm_storeu_ps(reinterpret_cast<float*>(&vu_mem_ptr()[a]), raw_int_qword);
        shadow_f32[a] = pre_ftoi4_xyz;
        shadow_mask[a >> 6] |= (1ULL << (a & 63u));
    }

    [[nodiscard]] inline bool has_shadow(uint16_t addr) const noexcept {
        const uint16_t a = addr & 0x3FFu;
        return ((shadow_mask[a >> 6] >> (a & 63u)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] inline __m128 load_qword(uint16_t addr) const noexcept {
        return _mm_loadu_ps(reinterpret_cast<const float*>(&vu_mem_ptr()[addr & 0x3FFu]));
    }

    inline void trigger_xgkick(uint16_t addr) noexcept {
        xgkick_addr = addr & 0x3FFu;
        if (on_xgkick != nullptr) {
            on_xgkick(xgkick_user, *this, xgkick_addr);
        }
    }
};

// Helpers usados pelo código C++20 gerado pelo vu1_aot_compiler
[[gnu::always_inline]] inline void vu_store_plain(VU1Context& ctx, uint16_t addr, __m128 val) noexcept {
    ctx.store_plain(addr, val);
}

[[gnu::always_inline]] inline void vu_store_shadow_ftoi4(
    VU1Context& ctx, uint16_t addr, __m128 raw_int_qword, __m128 pre_ftoi4_xyz) noexcept
{
    ctx.store_shadow_ftoi4(addr, raw_int_qword, pre_ftoi4_xyz);
}

template <uint8_t Mask>
[[gnu::always_inline]] inline void vu_store_plain_masked(VU1Context& ctx, uint16_t addr, __m128 val) noexcept {
    const uint16_t a = addr & 0x3FFu;
    float* dst = reinterpret_cast<float*>(&ctx.vu_mem_ptr()[a]);
    if constexpr (Mask == 0xFu) {
        _mm_storeu_ps(dst, val);
    } else if constexpr (Mask != 0u) {
        _mm_storeu_ps(dst, _mm_blend_ps(_mm_loadu_ps(dst), val, Mask));
    }
    if constexpr ((Mask & 0x7u) != 0u) {
        ctx.shadow_mask[a >> 6] &= ~(1ULL << (a & 63u));
    }
}

template <uint8_t Mask>
[[gnu::always_inline]] inline void vu_store_shadow_ftoi4_masked(
    VU1Context& ctx, uint16_t addr, __m128 raw_int_qword, __m128 pre_ftoi4_xyz) noexcept
{
    const uint16_t a = addr & 0x3FFu;
    float* dst = reinterpret_cast<float*>(&ctx.vu_mem_ptr()[a]);
    if constexpr (Mask == 0xFu) {
        _mm_storeu_ps(dst, raw_int_qword);
    } else if constexpr (Mask != 0u) {
        _mm_storeu_ps(dst, _mm_blend_ps(_mm_loadu_ps(dst), raw_int_qword, Mask));
    }
    if constexpr ((Mask & 0x7u) == 0x7u) {
        ctx.shadow_f32[a] = pre_ftoi4_xyz;
        ctx.shadow_mask[a >> 6] |= (1ULL << (a & 63u));
    } else if constexpr ((Mask & 0x7u) != 0u) {
        ctx.shadow_mask[a >> 6] &= ~(1ULL << (a & 63u));
    }
}

[[gnu::always_inline]] inline uint16_t vu_load_ilw(const VU1Context& ctx, uint16_t addr, uint8_t dest_mask) noexcept {
    const uint16_t a = addr & 0x3FFu;
    alignas(16) uint32_t words[4];
    _mm_store_ps(reinterpret_cast<float*>(words), ctx.load_qword(a));
    int comp = 3;
    if ((dest_mask & 1u) != 0u) comp = 0;
    else if ((dest_mask & 2u) != 0u) comp = 1;
    else if ((dest_mask & 4u) != 0u) comp = 2;
    return static_cast<uint16_t>(words[comp] & 0xFFFFu);
}

template <uint8_t Mask>
[[gnu::always_inline]] inline void vu_store_isw(VU1Context& ctx, uint16_t addr, uint16_t val16) noexcept {
    const uint16_t a = addr & 0x3FFu;
    const __m128 v = _mm_castsi128_ps(_mm_set1_epi32(static_cast<int32_t>(val16)));
    vu_store_plain_masked<Mask>(ctx, a, v);
}

// Parser completo XGKICK (PATH 1): suporta GIFtag PACKED (0), REGLIST (1) e IMAGE (2/3),
// fundindo shadow_f32[addr].xyz com bit ADC inteiro de vu_mem[addr].w
[[nodiscard]] XgkickParsedPacket parse_xgkick_stream(
    const VU1Context& ctx,
    uint16_t kick_addr,
    uint32_t max_tags = 64u);

} // namespace ps2::vu1
