// src/vif_vu1/vif1_unpack_avx2.cpp
#include "vif_vu1/vif1_unpack.hpp"

#include <algorithm>
#include <cstring>

namespace ps2::vif1 {

namespace {

[[gnu::always_inline]] inline void clear_shadow_bit(uint64_t* shadow_valid_mask, uint16_t addr) noexcept {
    if (shadow_valid_mask == nullptr) return;
    const uint16_t a = addr & 0x3FFu;
    shadow_valid_mask[a >> 6] &= ~(1ULL << (a & 63u));
}

[[gnu::always_inline]] inline void apply_mode_and_mask_qword(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint16_t dst_qw,
    uint32_t write_cycle_idx,
    __m128i unpacked_data,
    bool use_mask,
    uint8_t vn = 3u,
    bool has_source = true) noexcept
{
    dst_qw &= 0x3FFu;
    const uint32_t cyc     = std::min<uint32_t>(write_cycle_idx, 3u);
    const uint8_t cyc_mask = use_mask ? static_cast<uint8_t>((st.mask >> (cyc * 8u)) & 0xFFu) : 0u;

    const __m128i r_vec   = _mm_load_si128(reinterpret_cast<const __m128i*>(st.row));
    const __m128i old_mem = _mm_loadu_si128(&vu_mem_qwords[dst_qw]);

    __m128i data_after_mod = unpacked_data;
    if (has_source && (st.mode == 1u || st.mode == 2u)) {
        data_after_mod = _mm_add_epi32(unpacked_data, r_vec);
    }

    if (cyc_mask == 0u) [[likely]] {
        if (!has_source) {
            _mm_storeu_si128(&vu_mem_qwords[dst_qw], r_vec);
            return;
        }
        __m128i out_vec = data_after_mod;
        if (st.mode == 0u && vn == 1u) {
            out_vec = _mm_castps_si128(_mm_blend_ps(_mm_castsi128_ps(old_mem), _mm_castsi128_ps(data_after_mod), 0x3));
        } else if (st.mode == 0u && vn == 2u) {
            out_vec = _mm_castps_si128(_mm_blend_ps(_mm_castsi128_ps(old_mem), _mm_castsi128_ps(data_after_mod), 0x7));
        }
        _mm_storeu_si128(&vu_mem_qwords[dst_qw], out_vec);
        if (st.mode == 2u) {
            _mm_store_si128(reinterpret_cast<__m128i*>(st.row), data_after_mod);
        } else if (st.mode == 3u) {
            _mm_store_si128(reinterpret_cast<__m128i*>(st.row), unpacked_data);
        }
        return;
    }

    alignas(16) int32_t d_arr[4], r_arr[4], old_arr[4], raw_arr[4], out_arr[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(d_arr), data_after_mod);
    _mm_store_si128(reinterpret_cast<__m128i*>(r_arr), r_vec);
    _mm_store_si128(reinterpret_cast<__m128i*>(old_arr), old_mem);
    _mm_store_si128(reinterpret_cast<__m128i*>(raw_arr), unpacked_data);

    for (int ch = 0; ch < 4; ++ch) {
        const uint8_t m = (cyc_mask >> (ch * 2)) & 0x3u;
        switch (m) {
            case 0: // Data (em Filling Write sem source, preenche com Row; em V2/V3 mode 0, preserva lanes > vn)
                if (!has_source) {
                    out_arr[ch] = r_arr[ch];
                } else if (st.mode == 0u && (vn == 1u || vn == 2u) && ch > static_cast<int>(vn)) {
                    out_arr[ch] = old_arr[ch];
                } else {
                    out_arr[ch] = d_arr[ch];
                    if (st.mode == 2u) st.row[ch] = d_arr[ch];
                    else if (st.mode == 3u) st.row[ch] = raw_arr[ch];
                }
                break;
            case 1: // MaskRow
                out_arr[ch] = r_arr[ch];
                break;
            case 2: // MaskCol
                out_arr[ch] = st.col[cyc];
                break;
            case 3: // WriteProtect
                out_arr[ch] = old_arr[ch];
                break;
        }
    }
    _mm_storeu_si128(&vu_mem_qwords[dst_qw], _mm_load_si128(reinterpret_cast<const __m128i*>(out_arr)));
}

[[gnu::always_inline]] inline const uint8_t* decode_one_vector(
    const uint8_t* src, uint8_t vn, uint8_t vl, bool usn, __m128i& out) noexcept
{
    const uint32_t fmt = (static_cast<uint32_t>(vn) << 2) | vl;
    switch (fmt) {
        case 0x0: { // S-32
            int32_t v = 0;
            std::memcpy(&v, src, 4);
            out = _mm_set1_epi32(v);
            return src + 4;
        }
        case 0x1: { // S-16
            uint16_t u = 0;
            std::memcpy(&u, src, 2);
            const int32_t v = usn ? static_cast<int32_t>(u) : static_cast<int32_t>(static_cast<int16_t>(u));
            out = _mm_set1_epi32(v);
            return src + 2;
        }
        case 0x2: { // S-8
            const uint8_t u = *src;
            const int32_t v = usn ? static_cast<int32_t>(u) : static_cast<int32_t>(static_cast<int8_t>(u));
            out = _mm_set1_epi32(v);
            return src + 1;
        }
        case 0x4: { // V2-32
            uint64_t u = 0;
            std::memcpy(&u, src, 8);
            out = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            return src + 8;
        }
        case 0x5: { // V2-16
            uint32_t u = 0;
            std::memcpy(&u, src, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 4;
        }
        case 0x6: { // V2-8
            uint16_t u = 0;
            std::memcpy(&u, src, 2);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 2;
        }
        case 0x8: { // V3-32 (12 bytes)
            int32_t tmp[4]{0, 0, 0, 0};
            std::memcpy(tmp, src, 12);
            out = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
            return src + 12;
        }
        case 0x9: { // V3-16 (6 bytes)
            uint8_t tmp[8]{};
            std::memcpy(tmp, src, 6);
            uint64_t u = 0;
            std::memcpy(&u, tmp, 8);
            const __m128i raw = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 6;
        }
        case 0xA: { // V3-8 (3 bytes)
            uint8_t tmp[4]{src[0], src[1], src[2], 0};
            uint32_t u = 0;
            std::memcpy(&u, tmp, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 3;
        }
        case 0xC: { // V4-32
            out = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            return src + 16;
        }
        case 0xD: { // V4-16
            uint64_t u = 0;
            std::memcpy(&u, src, 8);
            const __m128i raw = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 8;
        }
        case 0xE: { // V4-8
            uint32_t u = 0;
            std::memcpy(&u, src, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 4;
        }
        case 0xF: { // V4-5 (16-bit 5:5:5:1 unsigned, sem shift)
            uint16_t w = 0;
            std::memcpy(&w, src, 2);
            out = _mm_setr_epi32(w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F, (w >> 15) & 0x1);
            return src + 2;
        }
        default:
            out = _mm_setzero_si128();
            return src;
    }
}

// Fast-path AVX2 para transferências contíguas (CL == WL, sem STMASK, STMOD == 0)
[[nodiscard]] inline bool try_fast_avx2_contiguous(
    __m128i* vu_mem_qwords,
    uint64_t* shadow_valid_mask,
    uint16_t dst_addr,
    uint32_t num_qw,
    uint32_t fmt,
    bool usn,
    const uint8_t*& cur) noexcept
{
    // Garante que o bloco contíguo não dá wrap em 1024 para usar stores de 256 bits diretamente
    if (static_cast<uint32_t>(dst_addr) + num_qw > 1024u) {
        return false;
    }

    switch (fmt) {
        case 0xC: { // V4-32: copia 2 quadwords (32 B) por iteração via AVX2
            uint32_t i = 0;
            for (; i + 2u <= num_qw; i += 2u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&vu_mem_qwords[dst_addr + i]), v);
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i));
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i + 1u));
                cur += 32;
            }
            if (i < num_qw) {
                _mm_storeu_si128(&vu_mem_qwords[dst_addr + i], _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur)));
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i));
                cur += 16;
            }
            return true;
        }
        case 0xD: { // V4-16: expande 8 x int16 -> 8 x int32 (2 quadwords) por instrução AVX2
            uint32_t i = 0;
            for (; i + 2u <= num_qw; i += 2u) {
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur));
                const __m256i exp32 = usn ? _mm256_cvtepu16_epi32(raw16) : _mm256_cvtepi16_epi32(raw16);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&vu_mem_qwords[dst_addr + i]), exp32);
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i));
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i + 1u));
                cur += 16;
            }
            if (i < num_qw) {
                uint64_t u = 0;
                std::memcpy(&u, cur, 8);
                const __m128i raw = _mm_cvtsi64_si128(static_cast<int64_t>(u));
                _mm_storeu_si128(&vu_mem_qwords[dst_addr + i], usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw));
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i));
                cur += 8;
            }
            return true;
        }
        case 0xE: { // V4-8: expande 8 x int8 -> 8 x int32 (2 quadwords) por instrução AVX2
            uint32_t i = 0;
            for (; i + 2u <= num_qw; i += 2u) {
                uint64_t u = 0;
                std::memcpy(&u, cur, 8);
                const __m128i raw8  = _mm_cvtsi64_si128(static_cast<int64_t>(u));
                const __m256i exp32 = usn ? _mm256_cvtepu8_epi32(raw8) : _mm256_cvtepi8_epi32(raw8);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&vu_mem_qwords[dst_addr + i]), exp32);
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i));
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i + 1u));
                cur += 8;
            }
            if (i < num_qw) {
                uint32_t u = 0;
                std::memcpy(&u, cur, 4);
                const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
                _mm_storeu_si128(&vu_mem_qwords[dst_addr + i], usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw));
                clear_shadow_bit(shadow_valid_mask, static_cast<uint16_t>(dst_addr + i));
                cur += 4;
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace

const uint8_t* execute_vif1_unpack(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint64_t* shadow_valid_mask,
    uint32_t vifcode,
    const uint8_t* payload_start) noexcept
{
    const uint8_t  cmd      = static_cast<uint8_t>((vifcode >> 24) & 0x7Fu);
    const bool     use_mask = (cmd & 0x10u) != 0u;
    const uint8_t  vn       = (cmd >> 2) & 0x3u;
    const uint8_t  vl       = cmd & 0x3u;
    const uint32_t num_qw   = ((vifcode >> 16) & 0xFFu) == 0u ? 256u : ((vifcode >> 16) & 0xFFu);
    const uint16_t imm      = static_cast<uint16_t>(vifcode & 0xFFFFu);
    const bool     flg_tops = (imm & 0x8000u) != 0u;
    const bool     usn      = (imm & 0x4000u) != 0u;

    uint16_t dst_addr = static_cast<uint16_t>(((imm & 0x3FFu) + (flg_tops ? st.tops : 0u)) & 0x3FFu);
    const uint8_t cl  = (st.cl == 0u) ? 1u : st.cl;
    const uint8_t wl  = (st.wl == 0u) ? 1u : st.wl;

    const uint8_t* cur = payload_start;
    const uint32_t fmt = (static_cast<uint32_t>(vn) << 2) | vl;

    if (cl == wl && !use_mask && st.mode == 0u) {
        if (try_fast_avx2_contiguous(vu_mem_qwords, shadow_valid_mask, dst_addr, num_qw, fmt, usn, cur)) {
            const std::uintptr_t consumed = static_cast<std::uintptr_t>(cur - payload_start);
            const std::uintptr_t aligned  = (consumed + 3u) & ~std::uintptr_t(3u);
            return payload_start + aligned;
        }
    }

    __m128i last_vec = _mm_setzero_si128();

    if (cl >= wl) {
        // SKIPPING WRITE: escreve WL quadwords do stream e salta (CL - WL) quadwords na VU Mem
        uint32_t written = 0;
        while (written < num_qw) {
            for (uint8_t w = 0; w < wl && written < num_qw; ++w, ++written) {
                cur = decode_one_vector(cur, vn, vl, usn, last_vec);
                const uint16_t a = dst_addr & 0x3FFu;
                clear_shadow_bit(shadow_valid_mask, a);
                apply_mode_and_mask_qword(st, vu_mem_qwords, a, w, last_vec, use_mask, vn);
                dst_addr = static_cast<uint16_t>((dst_addr + 1u) & 0x3FFu);
            }
            if (written < num_qw) {
                dst_addr = static_cast<uint16_t>((dst_addr + static_cast<uint16_t>(cl - wl)) & 0x3FFu);
            }
        }
    } else {
        // FILLING WRITE (CL < WL): lê CL vetores do stream e preenche (WL - CL) vetores usando MASK/ROW/COL
        uint32_t written = 0;
        while (written < num_qw) {
            for (uint8_t w = 0; w < wl && written < num_qw; ++w, ++written) {
                const bool has_source = (w < cl);
                if (has_source) {
                    cur = decode_one_vector(cur, vn, vl, usn, last_vec);
                }
                const uint16_t a = dst_addr & 0x3FFu;
                clear_shadow_bit(shadow_valid_mask, a);
                apply_mode_and_mask_qword(st, vu_mem_qwords, a, w, last_vec, use_mask, vn, has_source);
                dst_addr = static_cast<uint16_t>((dst_addr + 1u) & 0x3FFu);
            }
        }
    }

    const std::uintptr_t consumed = static_cast<std::uintptr_t>(cur - payload_start);
    const std::uintptr_t aligned  = (consumed + 3u) & ~std::uintptr_t(3u);
    return payload_start + aligned;
}

void execute_vif1_stream(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint64_t* shadow_valid_mask,
    const uint8_t* stream_start,
    std::size_t stream_bytes,
    const Vif1StreamCallbacks& cb) noexcept
{
    const uint8_t* cur = stream_start;
    const uint8_t* end = stream_start + stream_bytes;

    while (cur + 4 <= end) {
        uint32_t vifcode = 0;
        std::memcpy(&vifcode, cur, 4);
        cur += 4;

        const uint8_t  cmd = static_cast<uint8_t>((vifcode >> 24) & 0x7Fu);
        const uint32_t num = (vifcode >> 16) & 0xFFu;
        const uint16_t imm = static_cast<uint16_t>(vifcode & 0xFFFFu);

        if ((cmd & 0x60u) == 0x60u) {
            // Verifica se o payload inteiro do UNPACK cabe em [cur, end) para evitar OOB em DMA partido
            const uint8_t  vn     = (cmd >> 2) & 0x3u;
            const uint8_t  vl     = cmd & 0x3u;
            const uint32_t num_qw = (num == 0u) ? 256u : num;
            const uint32_t cl     = (st.cl == 0u) ? 1u : st.cl;
            const uint32_t wl     = (st.wl == 0u) ? 1u : st.wl;
            uint32_t stream_vecs  = num_qw;
            if (cl < wl) {
                const uint32_t full = num_qw / wl;
                const uint32_t rem  = num_qw % wl;
                stream_vecs = full * cl + ((rem < cl) ? rem : cl);
            }
            const std::size_t elem_bits = (vl == 3u) ? 16u : (32u >> vl);
            const std::size_t vec_bytes = (vl == 3u) ? 2u : ((static_cast<std::size_t>(vn) + 1u) * (elem_bits >> 3));
            const std::size_t need_bytes = (static_cast<std::size_t>(stream_vecs) * vec_bytes + 3u) & ~std::size_t(3u);
            if (cur + need_bytes > end) {
                break;
            }
            const uint16_t dst_addr = static_cast<uint16_t>(((imm & 0x3FFu) + ((imm & 0x8000u) ? st.tops : 0u)) & 0x3FFu);
            cur = execute_vif1_unpack(st, vu_mem_qwords, shadow_valid_mask, vifcode, cur);
            if (cb.on_unpack != nullptr) {
                cb.on_unpack(cb.user, vifcode, dst_addr, num_qw, vu_mem_qwords);
            }
            continue;
        }

        switch (cmd) {
            case 0x00u: // NOP
                break;
            case 0x01u: // STCYCL
                st.cl = static_cast<uint8_t>(imm & 0xFFu);
                st.wl = static_cast<uint8_t>((imm >> 8) & 0xFFu);
                break;
            case 0x02u: // OFFSET
                st.set_offset(imm);
                break;
            case 0x03u: // BASE
                st.set_base(imm);
                break;
            case 0x04u: // ITOP
                st.itop = imm & 0x3FFu;
                break;
            case 0x05u: // STMOD
                st.mode = static_cast<uint8_t>(imm & 0x3u);
                break;
            case 0x06u: // MSKPATH3
                st.path3_masked = (imm & 0x8000u) != 0u;
                if (cb.on_mskpath3 != nullptr) {
                    cb.on_mskpath3(cb.user, st.path3_masked);
                }
                break;
            case 0x07u: // MARK
                st.mark = imm;
                break;
            case 0x10u: // FLUSHE
            case 0x11u: // FLUSH
            case 0x13u: // FLUSHA
                if (cb.on_flush != nullptr) {
                    cb.on_flush(cb.user, cmd);
                }
                break;
            case 0x14u: // MSCAL
            case 0x15u: // MSCALF
            case 0x17u: { // MSCNT
                uint16_t vu_top = 0, vu_itop = 0;
                st.latch_on_mscal(vu_top, vu_itop);
                const uint16_t entry_pc = (cmd == 0x17u) ? st.last_mscal_pc : static_cast<uint16_t>(imm & 0x7FFu);
                st.last_mscal_pc = entry_pc;
                if (cb.on_mscal != nullptr) {
                    cb.on_mscal(cb.user, entry_pc, cmd == 0x17u, vu_top, vu_itop);
                }
                break;
            }
            case 0x20u: // STMASK
                if (cur + 4 <= end) {
                    std::memcpy(&st.mask, cur, 4);
                    cur += 4;
                }
                break;
            case 0x30u: // STROW
                if (cur + 16 <= end) {
                    std::memcpy(st.row, cur, 16);
                    cur += 16;
                }
                break;
            case 0x31u: // STCOL
                if (cur + 16 <= end) {
                    std::memcpy(st.col, cur, 16);
                    cur += 16;
                }
                break;
            case 0x4Au: { // MPG
                const uint32_t count = (num == 0u) ? 256u : num;
                const std::size_t bytes = static_cast<std::size_t>(count) * 8u;
                if (cur + bytes <= end) {
                    if (cb.on_mpg != nullptr) {
                        alignas(8) uint64_t tmp_stack[256];
                        std::memcpy(tmp_stack, cur, bytes);
                        cb.on_mpg(cb.user, static_cast<uint16_t>(imm & 0x7FFu), tmp_stack, count);
                    }
                    cur += bytes;
                } else {
                    cur = end;
                }
                break;
            }
            case 0x50u: // DIRECT
            case 0x51u: { // DIRECTHL
                const uint32_t qwc      = (imm == 0u) ? 65536u : imm;
                const std::size_t bytes = static_cast<std::size_t>(qwc) * 16u;
                if (cur + bytes <= end) {
                    if (cb.on_direct != nullptr) {
                        cb.on_direct(cb.user, cur, static_cast<uint32_t>(bytes), cmd == 0x51u);
                    }
                    cur += bytes;
                } else {
                    cur = end;
                }
                break;
            }
            default:
                break;
        }
    }
}

} // namespace ps2::vif1
