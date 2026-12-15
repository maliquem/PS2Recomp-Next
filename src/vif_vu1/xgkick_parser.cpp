// src/vif_vu1/xgkick_parser.cpp
#include "vif_vu1/vu1_context.hpp"

#include <cstring>

namespace ps2::vu1 {

namespace {

inline void read_u64_pair(const __m128& qw, uint64_t& lo, uint64_t& hi) noexcept {
    std::memcpy(&lo, &qw, 8u);
    std::memcpy(&hi, reinterpret_cast<const uint8_t*>(&qw) + 8u, 8u);
}

inline void emit_packed_xyz(
    const VU1Context& ctx,
    uint16_t qw_addr,
    uint8_t reg_desc,
    const uint32_t u[4],
    float cur_s,
    float cur_t,
    float cur_q,
    uint32_t cur_rgba,
    uint32_t cur_fog,
    bool use_uv,
    std::vector<XgkickVertex>& out)
{
    XgkickVertex vtx{};
    vtx.s      = cur_s;
    vtx.t      = cur_t;
    vtx.q      = cur_q;
    vtx.rgba   = cur_rgba;
    vtx.use_uv = use_uv;

    // XYZF2 (0x04) e XYZ2 (0x05) carregam bit ADC em u[3] & 0x8000; XYZF3 (0x0C) / XYZ3 (0x0D) nunca dão kick
    const bool is_no_kick  = (reg_desc == 0x0Cu || reg_desc == 0x0Du);
    const bool adc_disable = is_no_kick || ((u[3] & 0x8000u) != 0u);
    vtx.drawing_kick       = !adc_disable;

    const bool has_fog = (reg_desc == 0x04u || reg_desc == 0x0Cu);
    vtx.fog = has_fog ? ((u[3] >> 4) & 0xFFu) : cur_fog;

    // Hard Invariant #5: funde coordenadas float32 pré-FTOI4 da shadow_f32 com bit ADC do inteiro original
    if (ctx.has_shadow(qw_addr)) {
        float sf[4];
        std::memcpy(sf, &ctx.shadow_f32[qw_addr], 16u);
        vtx.x = sf[0];
        vtx.y = sf[1];
        vtx.z = sf[2];
    } else {
        vtx.x = static_cast<float>(u[0] & 0xFFFFu) * (1.0f / 16.0f);
        vtx.y = static_cast<float>(u[1] & 0xFFFFu) * (1.0f / 16.0f);
        vtx.z = has_fog
            ? static_cast<float>((u[2] >> 4) & 0xFFFFFFu)
            : static_cast<float>(u[2]);
    }
    out.push_back(vtx);
}

inline void emit_reglist_xyz(
    uint8_t reg_desc,
    uint64_t val,
    float cur_s,
    float cur_t,
    float cur_q,
    uint32_t cur_rgba,
    uint32_t cur_fog,
    bool use_uv,
    std::vector<XgkickVertex>& out)
{
    XgkickVertex vtx{};
    vtx.s      = cur_s;
    vtx.t      = cur_t;
    vtx.q      = cur_q;
    vtx.rgba   = cur_rgba;
    vtx.use_uv = use_uv;
    vtx.x      = static_cast<float>(val & 0xFFFFu) * (1.0f / 16.0f);
    vtx.y      = static_cast<float>((val >> 16) & 0xFFFFu) * (1.0f / 16.0f);

    const bool has_fog = (reg_desc == 0x04u || reg_desc == 0x0Cu);
    if (has_fog) {
        vtx.z   = static_cast<float>((val >> 32) & 0xFFFFFFu);
        vtx.fog = static_cast<uint32_t>((val >> 56) & 0xFFu);
    } else {
        vtx.z   = static_cast<float>((val >> 32) & 0xFFFFFFFFu);
        vtx.fog = cur_fog;
    }
    vtx.drawing_kick = (reg_desc == 0x04u || reg_desc == 0x05u);
    out.push_back(vtx);
}

} // namespace

XgkickParsedPacket parse_xgkick_stream(
    const VU1Context& ctx,
    uint16_t kick_addr,
    uint32_t max_tags)
{
    XgkickParsedPacket pkt{};
    uint16_t cur = kick_addr & 0x3FFu;

    float    cur_s    = 0.0f;
    float    cur_t    = 0.0f;
    float    cur_q    = 1.0f;
    uint32_t cur_rgba = 0x80808080u;
    uint32_t cur_fog  = 0xFFu;
    bool     use_uv   = false;

    const __m128* vu_mem = ctx.vu_mem_ptr();
    for (uint32_t tag_iter = 0; tag_iter < max_tags; ++tag_iter) {
        uint64_t tag_lo = 0, tag_hi = 0;
        read_u64_pair(ctx.load_qword(cur), tag_lo, tag_hi);
        cur = static_cast<uint16_t>((cur + 1u) & 0x3FFu);
        ++pkt.qwords_consumed;

        const uint32_t nloop = static_cast<uint32_t>(tag_lo & 0x7FFFu);
        const bool     eop   = ((tag_lo >> 15) & 1u) != 0u;
        const bool     pre   = ((tag_lo >> 46) & 1u) != 0u;
        const uint16_t prim  = static_cast<uint16_t>((tag_lo >> 47) & 0x7FFu);
        const uint8_t  flg   = static_cast<uint8_t>((tag_lo >> 58) & 0x3u);
        uint32_t       nreg  = static_cast<uint32_t>((tag_lo >> 60) & 0xFu);
        if (nreg == 0u) nreg = 16u;

        pkt.flg = flg;
        pkt.eop = eop;
        if (pre) {
            pkt.pre      = true;
            pkt.prim_reg = prim;
            pkt.reg_writes.push_back(XgkickRegWrite{0x00u, prim});
        }

        if (flg == 0u) { // PACKED
            for (uint32_t loop = 0; loop < nloop; ++loop) {
                for (uint32_t r = 0; r < nreg; ++r) {
                    const uint8_t reg_desc = static_cast<uint8_t>((tag_hi >> (r * 4u)) & 0xFu);
                    const uint16_t qw_addr = cur;
                    cur = static_cast<uint16_t>((cur + 1u) & 0x3FFu);
                    ++pkt.qwords_consumed;

                    float    f[4];
                    uint32_t u[4];
                    std::memcpy(f, &vu_mem[qw_addr], 16u);
                    std::memcpy(u, &vu_mem[qw_addr], 16u);

                    switch (reg_desc) {
                        case 0x00u: // PRIM
                            pkt.reg_writes.push_back(XgkickRegWrite{0x00u, u[0] & 0x7FFu});
                            break;
                        case 0x01u: // RGBAQ
                            cur_rgba = (u[0] & 0xFFu) | ((u[1] & 0xFFu) << 8) |
                                       ((u[2] & 0xFFu) << 16) | ((u[3] & 0xFFu) << 24);
                            break;
                        case 0x02u: // ST
                            cur_s  = f[0];
                            cur_t  = f[1];
                            cur_q  = f[2];
                            use_uv = false;
                            break;
                        case 0x03u: // UV (10.4 unsigned fixed-point)
                            cur_s  = static_cast<float>(u[0] & 0x3FFFu) * (1.0f / 16.0f);
                            cur_t  = static_cast<float>(u[1] & 0x3FFFu) * (1.0f / 16.0f);
                            cur_q  = 1.0f;
                            use_uv = true;
                            break;
                        case 0x04u: // XYZF2
                        case 0x05u: // XYZ2
                        case 0x0Cu: // XYZF3
                        case 0x0Du: // XYZ3
                            emit_packed_xyz(ctx, qw_addr, reg_desc, u, cur_s, cur_t, cur_q,
                                            cur_rgba, cur_fog, use_uv, pkt.vertices);
                            break;
                        case 0x06u: // TEX0_1
                        case 0x07u: // TEX0_2
                        case 0x08u: // CLAMP_1
                        case 0x09u: // CLAMP_2
                        {
                            uint64_t lo = 0, hi = 0;
                            read_u64_pair(ctx.load_qword(qw_addr), lo, hi);
                            pkt.reg_writes.push_back(XgkickRegWrite{reg_desc, lo});
                            break;
                        }
                        case 0x0Au: // FOG
                            cur_fog = (u[3] >> 4) & 0xFFu;
                            break;
                        case 0x0Eu: { // A+D
                            uint64_t lo = 0, hi = 0;
                            read_u64_pair(ctx.load_qword(qw_addr), lo, hi);
                            const uint8_t addr = static_cast<uint8_t>(hi & 0xFFu);
                            if (addr != 0x7Fu) {
                                pkt.reg_writes.push_back(XgkickRegWrite{addr, lo});
                            }
                            break;
                        }
                        case 0x0Fu: // NOP
                        default:
                            break;
                    }
                }
            }
        } else if (flg == 1u) { // REGLIST (2 registros de 64 bits por quadword)
            const uint32_t total_regs = nloop * nreg;
            uint32_t emitted_regs = 0;
            while (emitted_regs < total_regs) {
                uint64_t words[2]{0, 0};
                read_u64_pair(ctx.load_qword(cur), words[0], words[1]);
                cur = static_cast<uint16_t>((cur + 1u) & 0x3FFu);
                ++pkt.qwords_consumed;

                for (int half = 0; half < 2 && emitted_regs < total_regs; ++half, ++emitted_regs) {
                    const uint32_t r = emitted_regs % nreg;
                    const uint8_t reg_desc = static_cast<uint8_t>((tag_hi >> (r * 4u)) & 0xFu);
                    const uint64_t val = words[half];

                    switch (reg_desc) {
                        case 0x01u: { // RGBAQ
                            cur_rgba = static_cast<uint32_t>(val & 0xFFFFFFFFu);
                            uint32_t q_bits = static_cast<uint32_t>(val >> 32);
                            std::memcpy(&cur_q, &q_bits, 4u);
                            break;
                        }
                        case 0x02u: { // ST
                            uint32_t s_bits = static_cast<uint32_t>(val & 0xFFFFFFFFu);
                            uint32_t t_bits = static_cast<uint32_t>(val >> 32);
                            std::memcpy(&cur_s, &s_bits, 4u);
                            std::memcpy(&cur_t, &t_bits, 4u);
                            use_uv = false;
                            break;
                        }
                        case 0x03u: // UV
                            cur_s  = static_cast<float>(val & 0x3FFFu) * (1.0f / 16.0f);
                            cur_t  = static_cast<float>((val >> 16) & 0x3FFFu) * (1.0f / 16.0f);
                            cur_q  = 1.0f;
                            use_uv = true;
                            break;
                        case 0x04u:
                        case 0x05u:
                        case 0x0Cu:
                        case 0x0Du:
                            emit_reglist_xyz(reg_desc, val, cur_s, cur_t, cur_q, cur_rgba, cur_fog, use_uv, pkt.vertices);
                            break;
                        case 0x0Au: // FOG
                            cur_fog = static_cast<uint32_t>((val >> 56) & 0xFFu);
                            break;
                        case 0x0Fu: // NOP
                            break;
                        default:
                            pkt.reg_writes.push_back(XgkickRegWrite{reg_desc, val});
                            break;
                    }
                }
            }
        } else { // IMAGE (flg == 2 ou 3): NLOOP quadwords brutos para HWREG
            const std::size_t old_size = pkt.image_bytes.size();
            pkt.image_bytes.resize(old_size + static_cast<std::size_t>(nloop) * 16u);
            for (uint32_t i = 0; i < nloop; ++i) {
                std::memcpy(pkt.image_bytes.data() + old_size + static_cast<std::size_t>(i) * 16u,
                            &vu_mem[cur], 16u);
                cur = static_cast<uint16_t>((cur + 1u) & 0x3FFu);
                ++pkt.qwords_consumed;
            }
        }

        if (eop) {
            break;
        }
    }

    return pkt;
}

} // namespace ps2::vu1
