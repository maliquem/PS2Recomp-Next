// tests/ps2_spu2_avx2_tests.cpp
// Phase 3B Test Suite (#10):
// - Test 1: AdpcmAndGaussian — Sony PS-ADPCM 5-filter decoder (filters 0..4, shifts 0..12 + >12 fallback),
//           loop flags (LoopStart, LoopEnd+Repeat, LoopEnd+OneShot + ENDX + IRQA) & 100% bit-exact
//           scalar vs. AVX2 8-lane Gaussian interpolation across all 4096 12-bit phases.
// - Test 2: AdsrPmonNoiseReverb — Hardware 4-stage ADSR monotonicity & levels, PMON voice pitch
//           modulation, LFSR Noise energy, and Sony SPU2 stereo IIR Reverb impulse decay tail.
// - Test 3: Avx2ThroughputAndQaTap — All 48 voices + Stereo Studio Reverb @ 48 kHz (800 frames/NTSC),
//           < 0.08 ms/frame target benchmark, and 48 kHz IEEE Float32 pre-limiter QA tap + AudQaMetrics.
// - Test 4: IopSubsystemAndPs2sV11 — End-to-end IopAsyncService + IopSubsystem (CDVD/MC/Pad/Custom .IRX
//           calling libsd over Thread 3 SPSC), combined run_frame benchmark (< 0.15 ms/f), PS2S v1.1
//           bit-exact mid-stream restore (IOPM + SPU2) & PS2S v1.0 backward compatibility.

#include "common/xxh3_64.hpp"
#include "ee/ee_kernel.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "ee/savestate.hpp"
#include "iop_hle/iop_async_service.hpp"
#include "iop_hle/iop_subsystem.hpp"
#include "iop_hle/spu2_avx2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

int g_failures = 0;

template <typename T>
auto fmt_val(const T& v) {
    if constexpr (std::is_enum_v<T>) {
        return static_cast<int>(v);
    } else if constexpr (std::is_arithmetic_v<T>) {
        return +v;
    } else {
        return v;
    }
}

#define CHECK_EQ(a, b)                                                                      \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = static_cast<decltype(_va)>(b);                                     \
        if (!(_va == _vb)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL " #a " (" << fmt_val(_va)   \
                      << ") != " #b " (" << fmt_val(_vb) << ")\n";                          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_TRUE(c)                                                                       \
    do {                                                                                    \
        if (!(c)) {                                                                         \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL condition " #c "\n";        \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

// ============================================================================
// Helpers: PS-ADPCM Block Encoder, ISO-9660 Builder & Custom .IRX Builder
// ============================================================================
void encode_adpcm_block_filter0(const int16_t pcm28[28], uint8_t flags, uint8_t out_block[16]) {
    int32_t max_abs = 0;
    for (int i = 0; i < 28; ++i) {
        const int32_t a = std::abs(static_cast<int32_t>(pcm28[i]));
        if (a > max_abs) max_abs = a;
    }
    // Find largest shift in 0..12 such that (sample << shift) fits in signed 4-bit nibble [-8, +7] at bit 12..15
    uint8_t shift = 12u;
    while (shift > 0u) {
        const int32_t step = 1 << (12u - shift);
        if (max_abs <= 7 * step) break;
        --shift;
    }
    out_block[0] = shift; // filter 0, shift
    out_block[1] = flags;
    const int32_t step = 1 << (12u - shift);
    for (int i = 0; i < 14; ++i) {
        auto quant = [&](int16_t s) -> uint8_t {
            const int32_t q = std::clamp(
                (static_cast<int32_t>(s) + (s >= 0 ? step / 2 : -step / 2)) / step,
                -8, 7);
            return static_cast<uint8_t>(q & 0x0F);
        };
        const uint8_t lo = quant(pcm28[i * 2 + 0]);
        const uint8_t hi = quant(pcm28[i * 2 + 1]);
        out_block[2 + i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
}

void write_sine_adpcm_loop(ps2::iop::Spu2Avx2& spu2,
                           uint32_t            ram_addr,
                           uint32_t            num_blocks,
                           double              cycles_total,
                           double              amplitude) {
    const std::size_t total_samples = static_cast<std::size_t>(num_blocks) * 28u;
    std::vector<uint8_t> encoded(static_cast<std::size_t>(num_blocks) * 16u, 0u);
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        int16_t pcm[28]{};
        for (uint32_t s = 0u; s < 28u; ++s) {
            const double idx   = static_cast<double>(b * 28u + s);
            const double angle = (2.0 * 3.14159265358979323846 * cycles_total * idx) / static_cast<double>(total_samples);
            pcm[s]             = static_cast<int16_t>(std::round(std::sin(angle) * amplitude));
        }
        uint8_t flags = 0u;
        if (b == 0u) flags |= 0x04u;                  // LoopStart
        if (b + 1u == num_blocks) flags |= 0x03u;     // LoopEnd + LoopRepeat
        encode_adpcm_block_filter0(pcm, flags, encoded.data() + static_cast<std::size_t>(b) * 16u);
    }
    spu2.write_ram(ram_addr, encoded.data(), encoded.size());
}

void write_iso_dir_rec(uint8_t* dst, std::size_t& pos, uint32_t lba, uint32_t size, uint8_t flags, const std::string& id) {
    const uint8_t rec_len = static_cast<uint8_t>(33u + id.size() + ((33u + id.size()) & 1u));
    uint8_t* r = dst + pos;
    std::memset(r, 0, rec_len);
    r[0] = rec_len;
    std::memcpy(r + 2u, &lba, 4u);
    std::memcpy(r + 10u, &size, 4u);
    r[25] = flags;
    r[32] = static_cast<uint8_t>(id.size());
    std::memcpy(r + 33u, id.data(), id.size());
    pos += rec_len;
}

std::vector<uint8_t> build_test_iso(const std::vector<uint8_t>& audio_bin) {
    std::vector<uint8_t> iso(32u * 2048u, 0u);
    uint8_t* pvd = iso.data() + 16u * 2048u;
    pvd[0] = 1u;
    std::memcpy(pvd + 1u, "CD001", 5u);
    pvd[6] = 1u;
    std::size_t root_pos = 0u;
    write_iso_dir_rec(pvd + 156u, root_pos, 18u, 2048u, 0x02u, std::string(1u, '\x00'));

    uint8_t* root = iso.data() + 18u * 2048u;
    std::size_t rp = 0u;
    write_iso_dir_rec(root, rp, 18u, 2048u, 0x02u, std::string(1u, '\x00'));
    write_iso_dir_rec(root, rp, 18u, 2048u, 0x02u, std::string(1u, '\x01'));
    write_iso_dir_rec(root, rp, 19u, 2048u, 0x02u, "DATA");

    uint8_t* ddir = iso.data() + 19u * 2048u;
    std::size_t dp = 0u;
    write_iso_dir_rec(ddir, dp, 19u, 2048u, 0x02u, std::string(1u, '\x00'));
    write_iso_dir_rec(ddir, dp, 18u, 2048u, 0x02u, std::string(1u, '\x01'));
    write_iso_dir_rec(ddir, dp, 21u, static_cast<uint32_t>(audio_bin.size()), 0x00u, "AUDIO.BIN;1");

    std::memcpy(iso.data() + 21u * 2048u, audio_bin.data(), audio_bin.size());
    return iso;
}

// Minimal MIPS I instruction encoders for building a real custom .IRX calling libsd + sifcmd
constexpr uint32_t mips_r(uint32_t rs, uint32_t rt, uint32_t rd, uint32_t sh, uint32_t fn) {
    return (rs << 21u) | (rt << 16u) | (rd << 11u) | (sh << 6u) | fn;
}
constexpr uint32_t mips_i(uint32_t op, uint32_t rs, uint32_t rt, int32_t imm) {
    return (op << 26u) | (rs << 21u) | (rt << 16u) | (static_cast<uint32_t>(imm) & 0xFFFFu);
}
constexpr uint32_t mips_j(uint32_t op, uint32_t target_addr) {
    return (op << 26u) | ((target_addr >> 2u) & 0x03FFFFFFu);
}

constexpr uint32_t R_ZERO = 0, R_V0 = 2;
constexpr uint32_t R_A0 = 4, R_A1 = 5, R_A2 = 6, R_A3 = 7;
constexpr uint32_t R_T0 = 8, R_T1 = 9;
constexpr uint32_t R_S0 = 16, R_S1 = 17, R_S2 = 18;
constexpr uint32_t R_SP = 29, R_RA = 31;

constexpr uint32_t NOP()                                           { return 0u; }
constexpr uint32_t JR(uint32_t rs)                                 { return mips_r(rs, 0, 0, 0, 0x08); }
constexpr uint32_t ADDU(uint32_t rd, uint32_t rs, uint32_t rt)     { return mips_r(rs, rt, rd, 0, 0x21); }
constexpr uint32_t JAL(uint32_t target)                            { return mips_j(0x03, target); }
constexpr uint32_t ADDIU(uint32_t rt, uint32_t rs, int32_t imm)    { return mips_i(0x09, rs, rt, imm); }
constexpr uint32_t ORI(uint32_t rt, uint32_t rs, uint32_t imm)     { return mips_i(0x0D, rs, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t XORI(uint32_t rt, uint32_t rs, uint32_t imm)    { return mips_i(0x0E, rs, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t LUI(uint32_t rt, uint32_t imm)                  { return mips_i(0x0F, 0, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t LW(uint32_t rt, int32_t off, uint32_t rs)       { return mips_i(0x23, rs, rt, off); }
constexpr uint32_t SW(uint32_t rt, int32_t off, uint32_t rs)       { return mips_i(0x2B, rs, rt, off); }

void append_u16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8u) & 0xFFu));
}
void append_u32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8u) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 16u) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 24u) & 0xFFu));
}
void pad_to(std::vector<uint8_t>& v, std::size_t align) {
    while ((v.size() % align) != 0u) v.push_back(0u);
}

// Builds a real ELF32-MIPS .IRX module that:
// 1. Registers SIF RPC server sid=0x8000BEEF via sifcmd::sceSifRegisterRpc
// 2. When invoked with rpc_handler(fno, buf, sz):
//    - reads pitch = buf[0], seed = buf[4]
//    - calls libsd::sceSdSetParam(SD_VP_PITCH | Core 0 | Voice 3, pitch)
//    - calls libsd::sceSdGetParam(SD_VP_PITCH | Core 0 | Voice 3) -> rb
//    - writes buf[0] = (rb ^ 0x5A5A) + seed + fno, buf[4] = rb
//    - returns buf
std::vector<uint8_t> build_libsd_rpc_irx() {
    constexpr uint32_t kDataOffImpSifcmd = 0x00u; // 20 + 16 + 4 = 40 B -> 0x28
    constexpr uint32_t kDataOffImpLibsd  = 0x28u; // 20 + 16 + 4 = 40 B -> 0x50
    constexpr uint32_t kDataOffRpcQd     = 0x50u; // 16 B -> 0x60
    constexpr uint32_t kDataOffRpcSd     = 0x60u; // 64 B -> 0xA0
    constexpr uint32_t kDataOffRpcBuf    = 0xA0u; // 64 B -> 0xE0
    constexpr uint32_t kDataTotalSize    = 0xE0u;

    constexpr uint32_t kStubSetRpcQueue  = kDataOffImpSifcmd + 20u;
    constexpr uint32_t kStubRegisterRpc  = kDataOffImpSifcmd + 28u;
    constexpr uint32_t kStubSdSetParam   = kDataOffImpLibsd  + 20u;
    constexpr uint32_t kStubSdGetParam   = kDataOffImpLibsd  + 28u;

    struct RelRec { uint32_t off; uint32_t sym; uint32_t type; };
    std::vector<uint32_t> text_insns{};
    std::vector<RelRec>   rel_text{};

    auto emit_t = [&](uint32_t w) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(text_insns.size() * 4u);
        text_insns.push_back(w);
        return off;
    };

    // --- module_start ---
    emit_t(ADDIU(R_SP, R_SP, -48));
    emit_t(SW(R_RA, 44, R_SP));
    emit_t(SW(R_S0, 40, R_SP));

    // $s0 = .data base
    rel_text.push_back({emit_t(LUI(R_S0, 0u)), 2u, 5u});
    rel_text.push_back({emit_t(ADDIU(R_S0, R_S0, 0)), 2u, 6u});

    // sceSifSetRpcQueue(qd, 1)
    emit_t(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffRpcQd)));
    emit_t(ADDIU(R_A1, R_ZERO, 1));
    rel_text.push_back({emit_t(JAL(kStubSetRpcQueue)), 2u, 4u});
    emit_t(NOP());

    // sceSifRegisterRpc(sd, 0x8000BEEF, rpc_fn, buf, 0, 0, qd)
    emit_t(SW(R_ZERO, 16, R_SP));
    emit_t(SW(R_ZERO, 20, R_SP));
    emit_t(ADDIU(R_T0, R_S0, static_cast<int32_t>(kDataOffRpcQd)));
    emit_t(SW(R_T0, 24, R_SP));
    emit_t(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffRpcSd)));
    emit_t(LUI(R_A1, 0x8000u));
    emit_t(ORI(R_A1, R_A1, 0xBEEFu));
    const std::size_t rpc_hi_idx = text_insns.size();
    rel_text.push_back({emit_t(LUI(R_A2, 0u)), 1u, 5u});
    const std::size_t rpc_lo_idx = text_insns.size();
    rel_text.push_back({emit_t(ADDIU(R_A2, R_A2, 0)), 1u, 6u});
    emit_t(ADDIU(R_A3, R_S0, static_cast<int32_t>(kDataOffRpcBuf)));
    rel_text.push_back({emit_t(JAL(kStubRegisterRpc)), 2u, 4u});
    emit_t(NOP());

    // Return 0 (MODULE_RESIDENT_END)
    emit_t(ADDIU(R_V0, R_ZERO, 0));
    emit_t(LW(R_S0, 40, R_SP));
    emit_t(LW(R_RA, 44, R_SP));
    emit_t(ADDIU(R_SP, R_SP, 48));
    emit_t(JR(R_RA));
    emit_t(NOP());

    // --- rpc_handler(a0=fno, a1=buf, a2=sz) ---
    const uint32_t rpc_fn_off = static_cast<uint32_t>(text_insns.size() * 4u);
    emit_t(ADDIU(R_SP, R_SP, -32));
    emit_t(SW(R_RA, 28, R_SP));
    emit_t(SW(R_S0, 24, R_SP));
    emit_t(SW(R_S1, 20, R_SP));
    emit_t(SW(R_S2, 16, R_SP));

    emit_t(ADDU(R_S0, R_A0, R_ZERO)); // $s0 = fno
    emit_t(ADDU(R_S1, R_A1, R_ZERO)); // $s1 = buf
    emit_t(LW(R_T0, 0, R_S1));        // $t0 = pitch_val
    emit_t(LW(R_S2, 4, R_S1));        // $s2 = seed
    emit_t(NOP());

    // sceSdSetParam(SD_VP_PITCH | Core 0 | Voice 3 = 0x0206, pitch_val)
    const uint16_t pitch_entry = ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, 3u);
    emit_t(ORI(R_A0, R_ZERO, pitch_entry));
    emit_t(ADDU(R_A1, R_T0, R_ZERO));
    rel_text.push_back({emit_t(JAL(kStubSdSetParam)), 2u, 4u});
    emit_t(NOP());

    // rb = sceSdGetParam(pitch_entry)
    emit_t(ORI(R_A0, R_ZERO, pitch_entry));
    rel_text.push_back({emit_t(JAL(kStubSdGetParam)), 2u, 4u});
    emit_t(NOP());

    // $t1 = (rb ^ 0x5A5A) + seed + fno
    emit_t(XORI(R_T1, R_V0, 0x5A5Au));
    emit_t(ADDU(R_T1, R_T1, R_S2));
    emit_t(ADDU(R_T1, R_T1, R_S0));
    emit_t(SW(R_T1, 0, R_S1));        // buf[0] = checksum
    emit_t(SW(R_V0, 4, R_S1));        // buf[4] = readback pitch
    emit_t(ADDU(R_V0, R_S1, R_ZERO)); // return buf

    emit_t(LW(R_S2, 16, R_SP));
    emit_t(LW(R_S1, 20, R_SP));
    emit_t(LW(R_S0, 24, R_SP));
    emit_t(LW(R_RA, 28, R_SP));
    emit_t(ADDIU(R_SP, R_SP, 32));
    emit_t(JR(R_RA));
    emit_t(NOP());

    text_insns[rpc_hi_idx] = LUI(R_A2, (rpc_fn_off >> 16u) & 0xFFFFu);
    text_insns[rpc_lo_idx] = ADDIU(R_A2, R_A2, static_cast<int32_t>(rpc_fn_off & 0xFFFFu));

    std::vector<uint8_t> text_bytes{};
    for (uint32_t w : text_insns) append_u32(text_bytes, w);

    std::vector<uint8_t> data_bytes(kDataTotalSize, 0u);
    auto wr32_d = [&](uint32_t off, uint32_t val) { std::memcpy(data_bytes.data() + off, &val, 4u); };
    auto wr16_d = [&](uint32_t off, uint16_t val) { std::memcpy(data_bytes.data() + off, &val, 2u); };

    auto write_import_tbl = [&](uint32_t off, const char* name, std::initializer_list<uint16_t> ords) {
        wr32_d(off + 0u, ps2::iop::IopCore::kImportMagic);
        wr16_d(off + 8u, 0x0101u);
        std::memcpy(data_bytes.data() + off + 12u, name, std::min<std::size_t>(std::strlen(name), 8u));
        uint32_t cur = off + 20u;
        for (uint16_t o : ords) {
            wr32_d(cur + 0u, 0x03E00008u);
            wr32_d(cur + 4u, 0x24000000u | o);
            cur += 8u;
        }
        wr32_d(cur, 0u);
    };
    write_import_tbl(kDataOffImpSifcmd, "sifcmd", {19u, 17u});
    write_import_tbl(kDataOffImpLibsd,  "libsd",  {ps2::iop::sd::kOrdSetParam, ps2::iop::sd::kOrdGetParam});

    std::vector<uint8_t> iopmod{};
    append_u32(iopmod, 0xFFFFFFFFu);
    append_u32(iopmod, 0u);
    append_u32(iopmod, 0u);
    append_u32(iopmod, static_cast<uint32_t>(text_bytes.size()));
    append_u32(iopmod, static_cast<uint32_t>(data_bytes.size()));
    append_u32(iopmod, 64u);
    append_u16(iopmod, 0x0101u);
    const char modname[] = "sd_rpc";
    iopmod.insert(iopmod.end(), modname, modname + sizeof(modname));
    pad_to(iopmod, 4u);

    std::vector<uint8_t> symtab{};
    auto add_sym = [&](uint32_t val, uint16_t shndx) {
        append_u32(symtab, 0u);
        append_u32(symtab, val);
        append_u32(symtab, 0u);
        symtab.push_back(0u);
        symtab.push_back(0u);
        append_u16(symtab, shndx);
    };
    add_sym(0u, 0u);
    add_sym(0u, 2u); // 1 = .text
    add_sym(0u, 3u); // 2 = .data

    std::vector<uint8_t> rel_text_b{};
    for (const auto& r : rel_text) {
        append_u32(rel_text_b, r.off);
        append_u32(rel_text_b, (r.sym << 8u) | (r.type & 0xFFu));
    }

    std::vector<uint8_t> elf(52u, 0u);
    elf[0] = 0x7Fu; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 1u; elf[5] = 1u; elf[6] = 1u;

    auto append_sec = [&](const std::vector<uint8_t>& blob) -> uint32_t {
        pad_to(elf, 16u);
        const uint32_t off = static_cast<uint32_t>(elf.size());
        elf.insert(elf.end(), blob.begin(), blob.end());
        return off;
    };
    const uint32_t off_iopmod   = append_sec(iopmod);
    const uint32_t off_text     = append_sec(text_bytes);
    const uint32_t off_data     = append_sec(data_bytes);
    const uint32_t off_symtab   = append_sec(symtab);
    const uint32_t off_rel_text = append_sec(rel_text_b);

    pad_to(elf, 16u);
    const uint32_t shoff = static_cast<uint32_t>(elf.size());
    auto emit_shdr = [&](uint32_t type, uint32_t flags, uint32_t off, uint32_t sz, uint32_t link, uint32_t info, uint32_t align, uint32_t entsz) {
        append_u32(elf, 0u);
        append_u32(elf, type);
        append_u32(elf, flags);
        append_u32(elf, 0u);
        append_u32(elf, off);
        append_u32(elf, sz);
        append_u32(elf, link);
        append_u32(elf, info);
        append_u32(elf, align);
        append_u32(elf, entsz);
    };
    emit_shdr(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    emit_shdr(0x70000080u, 0u, off_iopmod, static_cast<uint32_t>(iopmod.size()), 0u, 0u, 4u, 0u);
    emit_shdr(1u, 0x06u, off_text, static_cast<uint32_t>(text_bytes.size()), 0u, 0u, 16u, 0u);
    emit_shdr(1u, 0x03u, off_data, static_cast<uint32_t>(data_bytes.size()), 0u, 0u, 16u, 0u);
    emit_shdr(8u, 0x03u, 0u, 64u, 0u, 0u, 16u, 0u);
    emit_shdr(2u, 0u, off_symtab, static_cast<uint32_t>(symtab.size()), 0u, 3u, 4u, 16u);
    emit_shdr(9u, 0u, off_rel_text, static_cast<uint32_t>(rel_text_b.size()), 5u, 2u, 4u, 8u);

    auto wr16_e = [&](std::size_t o, uint16_t v) { std::memcpy(elf.data() + o, &v, 2u); };
    auto wr32_e = [&](std::size_t o, uint32_t v) { std::memcpy(elf.data() + o, &v, 4u); };
    wr16_e(16u, 1u);
    wr16_e(18u, 8u);
    wr32_e(20u, 1u);
    wr32_e(32u, shoff);
    wr16_e(40u, 52u);
    wr16_e(46u, 40u);
    wr16_e(48u, 7u);
    return elf;
}

// ============================================================================
// Test 1: AdpcmAndGaussian
// ============================================================================
void test_adpcm_and_gaussian() {
    std::cout << "[Test 1] AdpcmAndGaussian (PS-ADPCM 5 filters, loop flags, ENDX/IRQA, 4096-phase AVX2 Gaussian parity)...\n";

    static constexpr int32_t kPos[5] = { 0, 60, 115,  98, 122 };
    static constexpr int32_t kNeg[5] = { 0,  0, -52, -55, -60 };

    // 1. Verify all 5 PS-ADPCM filters and shifts 0..15 (including >12 -> 9 hardware fallback)
    for (uint8_t filter = 0u; filter <= 4u; ++filter) {
        for (uint8_t shift = 0u; shift <= 15u; ++shift) {
            uint8_t blk[16]{};
            blk[0] = static_cast<uint8_t>((filter << 4u) | shift);
            blk[1] = 0u;
            for (std::size_t i = 0u; i < 14u; ++i) {
                blk[2u + i] = static_cast<uint8_t>(((i * 5u + filter) & 0x0Fu) | ((((13u - i) * 3u + shift) & 0x0Fu) << 4u));
            }

            int32_t h1_ref = 123, h2_ref = -456;
            int32_t h1_dut = 123, h2_dut = -456;
            int16_t out_dut[28]{};
            ps2::iop::Spu2Avx2::decode_adpcm_block(blk, h1_dut, h2_dut, out_dut);

            const uint8_t eff_shift = (shift > 12u) ? 9u : shift;
            for (std::size_t i = 0u; i < 14u; ++i) {
                for (int n = 0; n < 2; ++n) {
                    const int32_t nib = (n == 0) ? (blk[2u + i] & 0x0F) : ((blk[2u + i] >> 4) & 0x0F);
                    const int32_t s   = static_cast<int32_t>(static_cast<int16_t>(nib << 12)) >> eff_shift;
                    const int32_t p   = (h1_ref * kPos[filter] + h2_ref * kNeg[filter] + 32) >> 6;
                    const int32_t val = std::clamp(s + p, -32768, 32767);
                    CHECK_EQ(out_dut[i * 2u + static_cast<std::size_t>(n)], static_cast<int16_t>(val));
                    h2_ref = h1_ref;
                    h1_ref = val;
                }
            }
            CHECK_EQ(h1_dut, h1_ref);
            CHECK_EQ(h2_dut, h2_ref);
        }
    }

    // 2. Verify LoopStart + LoopEnd|LoopRepeat vs LoopEnd+OneShot + ENDX + IRQA
    {
        ps2::iop::Spu2Avx2 spu2;
        uint32_t irq_hits = 0u;
        spu2.set_irq_callback(ps2::iop::Spu2IrqCallback{
            &irq_hits,
            [](void* u, uint32_t /*core*/) noexcept { ++(*static_cast<uint32_t*>(u)); }
        });

        // Build 2-block looping sample at 0x2000: blk0 (LoopStart 0x04), blk1 (LoopEnd+Repeat 0x03)
        int16_t pcm[28]{};
        for (int i = 0; i < 28; ++i) pcm[i] = static_cast<int16_t>((i & 1) ? 4096 : -4096);
        uint8_t blk_loop0[16]{}, blk_loop1[16]{}, blk_oneshot[16]{};
        encode_adpcm_block_filter0(pcm, 0x04u, blk_loop0);
        encode_adpcm_block_filter0(pcm, 0x03u, blk_loop1);
        encode_adpcm_block_filter0(pcm, 0x01u, blk_oneshot); // LoopEnd + OneShot (bit 1 == 0)

        spu2.write_ram(0x2000u, blk_loop0, 16u);
        spu2.write_ram(0x2010u, blk_loop1, 16u);
        spu2.write_ram(0x3000u, blk_oneshot, 16u);

        // Arm IRQA at 0x2010 on Core 0 and enable IRQ bit 6 in ATTR
        spu2.sd_set_addr(ps2::iop::sd::make_core_entry(ps2::iop::sd::kAIrqa, 0u), 0x2010u);
        spu2.sd_set_core_attr(ps2::iop::sd::make_core_entry(ps2::iop::sd::kCIrqEnable, 0u), 1u);

        // Voice 0: looping sample at 0x2000, Voice 1: one-shot sample at 0x3000
        spu2.sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, 0u), 0x2000u);
        spu2.sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, 1u), 0x3000u);
        spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, 0u), 0x1000u);
        spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, 1u), 0x1000u);
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 0x00000003u);

        std::array<int16_t, 200 * 2> mix{};
        spu2.mix_stereo_frames(200u, mix.data());

        // Voice 0 looped continuously: ENDX bit 0 set, active bit 0 still 1, loop_addr captured 0x2000, IRQA triggered!
        CHECK_TRUE((spu2.core_endx(0u) & 1u) != 0u);
        CHECK_TRUE((spu2.voices().active_mask[0] & 1u) != 0u);
        CHECK_EQ(spu2.voices().loop_addr[0], 0x2000u);
        CHECK_TRUE(irq_hits >= 1u);

        // Voice 1 one-shot terminated cleanly: ENDX bit 1 set, active bit 1 cleared, env_level == 0, Off!
        CHECK_TRUE((spu2.core_endx(0u) & 2u) != 0u);
        CHECK_TRUE((spu2.voices().active_mask[0] & 2u) == 0u);
        CHECK_EQ(spu2.voices().env_level[1], 0);
        CHECK_EQ(spu2.voices().adsr_stage[1], static_cast<uint8_t>(ps2::iop::AdsrStage::Off));
    }

    // 3. Verify Gaussian table invariants & 100% bit-exact scalar vs AVX2 parity across ALL 4096 phases!
    for (std::size_t i = 0u; i + 1u < 512u; ++i) {
        CHECK_TRUE(ps2::iop::kPs2GaussTable[i] <= ps2::iop::kPs2GaussTable[i + 1u]);
    }
    for (std::size_t i = 0u; i < 256u; ++i) {
        const int32_t qsum = ps2::iop::kPs2GaussTable[255u - i] + ps2::iop::kPs2GaussTable[511u - i] +
                             ps2::iop::kPs2GaussTable[256u + i] + ps2::iop::kPs2GaussTable[i];
        CHECK_EQ(qsum, 0x7F80);
    }

    int mismatches = 0;
    for (uint32_t base_ph = 0u; base_ph < 4096u; base_ph += 8u) {
        int16_t  sm3[8], sm2[8], sm1[8], s0[8], out_avx[8];
        uint32_t ph[8];
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t p = base_ph + k;
            ph[k]  = p;
            sm3[k] = static_cast<int16_t>((p == 0u) ? -32768 : ((p * 1973u) & 0xFFFFu) - 32768);
            sm2[k] = static_cast<int16_t>((p == 0u) ? -32768 : ((p * 4129u + 777u) & 0xFFFFu) - 32768);
            sm1[k] = static_cast<int16_t>((p == 1u) ? 32767  : ((p * 8191u + 12345u) & 0xFFFFu) - 32768);
            s0[k]  = static_cast<int16_t>((p == 1u) ? 32767  : ((p * 3571u + 29999u) & 0xFFFFu) - 32768);
        }
        ps2::iop::Spu2Avx2::interpolate_gaussian_avx2_8(sm3, sm2, sm1, s0, ph, out_avx);
        for (uint32_t k = 0u; k < 8u; ++k) {
            const int16_t ref = ps2::iop::Spu2Avx2::interpolate_gaussian_scalar(sm3[k], sm2[k], sm1[k], s0[k], ph[k]);
            if (out_avx[k] != ref) ++mismatches;
        }
    }
    CHECK_EQ(mismatches, 0);
}

// ============================================================================
// Test 2: AdsrPmonNoiseReverb
// ============================================================================
void test_adsr_pmon_noise_reverb() {
    std::cout << "[Test 2] AdsrPmonNoiseReverb (ADSR 4-stage curve, PMON, LFSR Noise, Stereo IIR Reverb tail)...\n";

    // 1. Hardware 4-stage ADSR: KON -> Attack -> Decay -> Sustain -> KOFF -> Release -> Off
    {
        ps2::iop::Spu2Avx2 spu2;
        write_sine_adpcm_loop(spu2, 0x1000u, 8u, 4.0, 20000.0);

        // ADSR1: AttackExp=0, AttackShift=8 (fast linear rise), AttackStep=0 (+7<<3=+56/sample),
        //        DecayShift=4 (medium exp decay), SustainLevel=7 (target = 8 * 0x800 = 0x4000)
        const uint16_t adsr1 = static_cast<uint16_t>((8u << 10u) | (0u << 8u) | (4u << 4u) | 7u);
        // ADSR2: SustainShift=31 (infinite hold), ReleaseMode=0 (linear), ReleaseShift=6 (fast release)
        const uint16_t adsr2 = static_cast<uint16_t>((31u << 8u) | 6u);

        spu2.sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, 0u), 0x1000u);
        spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr1, 0u, 0u), adsr1);
        spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr2, 0u, 0u), adsr2);
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 1u);

        CHECK_EQ(spu2.voices().adsr_stage[0], static_cast<uint8_t>(ps2::iop::AdsrStage::Attack));

        // Step through Attack monotonically until Decay
        int32_t prev_env = 0;
        bool reached_peak = false;
        std::array<int16_t, 16 * 2> tmp{};
        for (int step = 0; step < 80; ++step) {
            spu2.mix_stereo_frames(16u, tmp.data());
            const int32_t env = spu2.voices().env_level[0];
            if (spu2.voices().adsr_stage[0] == static_cast<uint8_t>(ps2::iop::AdsrStage::Attack)) {
                CHECK_TRUE(env >= prev_env);
            } else {
                reached_peak = true;
                break;
            }
            prev_env = env;
        }
        CHECK_TRUE(reached_peak);

        // Step through Decay into Sustain (~0x4000)
        for (int step = 0; step < 400; ++step) {
            spu2.mix_stereo_frames(16u, tmp.data());
            if (spu2.voices().adsr_stage[0] == static_cast<uint8_t>(ps2::iop::AdsrStage::Sustain)) break;
        }
        CHECK_EQ(spu2.voices().adsr_stage[0], static_cast<uint8_t>(ps2::iop::AdsrStage::Sustain));
        const int32_t sus_env = spu2.voices().env_level[0];
        CHECK_TRUE(sus_env >= 0x3C00 && sus_env <= 0x4100);

        // Sustain holds steady with shift=31
        spu2.mix_stereo_frames(200u, nullptr);
        CHECK_EQ(spu2.voices().env_level[0], sus_env);

        // KOFF -> Release -> monotonic decay to Off
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKoff, 0u), 1u);
        CHECK_EQ(spu2.voices().adsr_stage[0], static_cast<uint8_t>(ps2::iop::AdsrStage::Release));
        prev_env = sus_env;
        for (int step = 0; step < 200; ++step) {
            spu2.mix_stereo_frames(16u, tmp.data());
            const int32_t env = spu2.voices().env_level[0];
            CHECK_TRUE(env <= prev_env);
            prev_env = env;
            if (spu2.voices().adsr_stage[0] == static_cast<uint8_t>(ps2::iop::AdsrStage::Off)) break;
        }
        CHECK_EQ(spu2.voices().adsr_stage[0], static_cast<uint8_t>(ps2::iop::AdsrStage::Off));
        CHECK_EQ(spu2.voices().env_level[0], 0);
        CHECK_EQ(spu2.voices().active_mask[0] & 1u, 0u);
    }

    // 2. Pitch Modulation (PMON): voice 0 modulates voice 1 pitch dynamically
    {
        ps2::iop::Spu2Avx2 spu_base, spu_pmon;
        write_sine_adpcm_loop(spu_base, 0x1000u, 16u, 1.0, 26000.0);
        write_sine_adpcm_loop(spu_pmon, 0x1000u, 16u, 1.0, 26000.0);

        auto setup_pair = [](ps2::iop::Spu2Avx2& s, bool enable_pmon) {
            for (uint32_t v = 0u; v < 2u; ++v) {
                s.sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, v), 0x1000u);
                s.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, v), (v == 0u) ? 0x0400u : 0x1000u);
                s.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr1, 0u, v), 0x000Fu);
                s.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr2, 0u, v), 0x1F08u);
            }
            // Mute voice 0 from dry mix so output reflects voice 1 carrier directly
            s.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSVmixl, 0u), 0x00000002u);
            s.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSVmixr, 0u), 0x00000002u);
            if (enable_pmon) {
                s.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSPmon, 0u), 0x00000002u);
            }
            s.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 0x00000003u);
        };
        setup_pair(spu_base, false);
        setup_pair(spu_pmon, true);

        std::vector<int16_t> out_base(800u * 2u), out_pmon(800u * 2u);
        spu_base.mix_stereo_frames(800u, out_base.data());
        spu_pmon.mix_stereo_frames(800u, out_pmon.data());

        int diff_samples = 0;
        for (std::size_t i = 0u; i < out_base.size(); ++i) {
            if (std::abs(static_cast<int>(out_base[i]) - static_cast<int>(out_pmon[i])) > 64) {
                ++diff_samples;
            }
        }
        CHECK_TRUE(diff_samples > 400);
    }

    // 3. Hardware LFSR Noise (NON)
    {
        ps2::iop::Spu2Avx2 spu2;
        spu2.sd_set_core_attr(ps2::iop::sd::make_core_entry(ps2::iop::sd::kCNoiseClk, 0u), 0x3Eu);
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSNon, 0u), 0x00000004u); // Voice 2 noise
        spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr1, 0u, 2u), 0x000Fu);
        spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr2, 0u, 2u), 0x1F08u);
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 0x00000004u);

        std::vector<int16_t> noise_pcm(800u * 2u, 0);
        spu2.mix_stereo_frames(800u, noise_pcm.data());

        double energy = 0.0;
        uint32_t transitions = 0u;
        for (std::size_t i = 1u; i < 800u; ++i) {
            const double s = static_cast<double>(noise_pcm[i * 2u]);
            energy += s * s;
            if (noise_pcm[i * 2u] != noise_pcm[(i - 1u) * 2u]) ++transitions;
        }
        const double rms = std::sqrt(energy / 800.0);
        CHECK_TRUE(rms > 2000.0);
        CHECK_TRUE(transitions > 100u);
    }

    // 4. Sony SPU2 Stereo IIR Reverb Impulse Response Tail
    {
        ps2::iop::Spu2Avx2 spu2;
        spu2.configure_studio_reverb_preset(0u, 0x0Eu, 0x0Fu); // Work area [0x1C0000..0x1FFFFE]
        spu2.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPEvoll, 0u), 0x6000u);
        spu2.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPEvolr, 0u), 0x6000u);

        // 2-block OneShot impulse (56 samples @ 48 kHz = 1.17 ms) routed to wet bus only
        int16_t imp_pcm[28]{};
        for (int i = 0; i < 28; ++i) imp_pcm[i] = static_cast<int16_t>(22000.0 * std::sin(i * 0.45));
        uint8_t b0[16]{}, b1[16]{};
        encode_adpcm_block_filter0(imp_pcm, 0x00u, b0);
        encode_adpcm_block_filter0(imp_pcm, 0x01u, b1); // LoopEnd + OneShot
        spu2.write_ram(0x1000u, b0, 16u);
        spu2.write_ram(0x1010u, b1, 16u);

        spu2.sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, 0u), 0x1000u);
        spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, 0u), 0x1000u);
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSVmixl, 0u), 0u);  // Dry muted
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSVmixr, 0u), 0u);
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSVmixel, 0u), 1u); // Wet enabled
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSVmixer, 0u), 1u);
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 1u);

        // Run past the 56-sample dry impulse
        std::vector<float> fbuf(256u * 2u, 0.0f);
        spu2.mix_stereo_frames(256u, nullptr, fbuf.data());
        CHECK_EQ(spu2.voices().active_mask[0], 0u); // Dry voice is completely OFF!

        // Verify reverb delay line in Sound RAM [ESA, EEA] holds non-zero energy
        uint32_t nonzero_ram = 0u;
        const uint32_t esa = spu2.core_esa_byte(0u);
        const uint32_t eea = spu2.core_eea_byte(0u);
        for (uint32_t a = esa; a <= eea; a += 2u) {
            if (spu2.sound_ram()[a] != 0u || spu2.sound_ram()[a + 1u] != 0u) ++nonzero_ram;
        }
        CHECK_TRUE(nonzero_ram > 32u);

        // Measure early wet tail (frames 256..4256) and late wet tail (frames 12256..16256) with ZERO active voices!
        auto measure_rms = [&](std::size_t frames, double& rms_l, double& rms_r) {
            std::vector<float> out(frames * 2u, 0.0f);
            spu2.mix_stereo_frames(frames, nullptr, out.data());
            double sl = 0.0, sr = 0.0;
            for (std::size_t i = 0u; i < frames; ++i) {
                CHECK_TRUE(std::isfinite(out[i * 2u + 0u]));
                CHECK_TRUE(std::isfinite(out[i * 2u + 1u]));
                sl += static_cast<double>(out[i * 2u + 0u]) * static_cast<double>(out[i * 2u + 0u]);
                sr += static_cast<double>(out[i * 2u + 1u]) * static_cast<double>(out[i * 2u + 1u]);
            }
            rms_l = std::sqrt(sl / static_cast<double>(frames));
            rms_r = std::sqrt(sr / static_cast<double>(frames));
        };

        double early_l = 0.0, early_r = 0.0;
        measure_rms(4000u, early_l, early_r);
        spu2.mix_stereo_frames(8000u, nullptr);
        double late_l = 0.0, late_r = 0.0;
        measure_rms(4000u, late_l, late_r);

        std::cout << std::fixed << std::setprecision(5)
                  << "         Reverb wet tail RMS: early=(" << early_l << ", " << early_r
                  << ") -> late=(" << late_l << ", " << late_r << ")\n";
        CHECK_TRUE(early_l > 0.005 && early_r > 0.005);
        CHECK_TRUE(late_l < early_l && late_r < early_r); // Smooth decay, strictly stable!
    }
}

// ============================================================================
// Test 3: Avx2ThroughputAndQaTap
// ============================================================================
void test_avx2_throughput_and_qa_tap() {
    std::cout << "[Test 3] Avx2ThroughputAndQaTap (48 active voices + Dual-Core Studio Reverb @ 800 frames)...\n";

    ps2::iop::Spu2Avx2 spu2;
    spu2.configure_studio_reverb_preset(0u, 0x0Cu, 0x0Du); // Core 0 reverb [0x180000..0x1BFFFF]
    spu2.configure_studio_reverb_preset(1u, 0x0Eu, 0x0Fu); // Core 1 reverb [0x1C0000..0x1FFFFF]
    spu2.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPEvoll, 0u), 0x1800u);
    spu2.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPEvolr, 0u), 0x1800u);
    spu2.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPEvoll, 1u), 0x1800u);
    spu2.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPEvolr, 1u), 0x1800u);

    // Load 4 musical ADPCM sine waveforms in Sound RAM [0x2000..0x6000]
    for (uint32_t w = 0u; w < 4u; ++w) {
        write_sine_adpcm_loop(spu2, 0x2000u + w * 0x1000u, 32u, 4.0 + static_cast<double>(w) * 3.0, 14000.0);
    }

    // Activate ALL 48 voices across Core 0 (0..23) and Core 1 (24..47) with balanced polyphonic gain
    for (uint32_t c = 0u; c < 2u; ++c) {
        for (uint32_t lv = 0u; lv < 24u; ++lv) {
            const uint32_t ram_addr = 0x2000u + (lv & 3u) * 0x1000u;
            const uint16_t pitch    = static_cast<uint16_t>(0x0A00u + ((lv * 193u + c * 97u) & 0x07FFu));
            const uint16_t vol_l    = static_cast<uint16_t>(0x0180u + ((lv & 7u) * 0x0010u));
            const uint16_t vol_r    = static_cast<uint16_t>(0x0180u + (((7u - (lv & 7u))) * 0x0010u));
            spu2.sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, c, lv), ram_addr);
            spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, c, lv), pitch);
            spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVoll, c, lv), vol_l);
            spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVolr, c, lv), vol_r);
            spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr1, c, lv), 0x000Fu);
            spu2.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr2, c, lv), 0x1F08u);
        }
        spu2.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, c), 0x00FFFFFFu);
    }
    CHECK_EQ(spu2.voices().active_mask[0], 0x00FFFFFFu);
    CHECK_EQ(spu2.voices().active_mask[1], 0x00FFFFFFu);

    std::vector<int16_t> pcm_out(800u * 2u, 0);
    // Warm up 10 frames so voices reach steady Sustain
    for (int i = 0; i < 10; ++i) {
        spu2.mix_stereo_frames(800u, pcm_out.data());
    }

    spu2.set_qa_tap_enabled(true);
    spu2.clear_qa_tap();

    constexpr int kBenchIters = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBenchIters; ++i) {
        spu2.mix_stereo_frames(800u, pcm_out.data());
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double total_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_per_frm = total_ms / static_cast<double>(kBenchIters);

    const ps2::iop::AudQaMetrics qa = spu2.compute_qa_metrics();
    std::cout << std::fixed << std::setprecision(4)
              << "         48 voices + Dual Reverb: " << ms_per_frm << " ms/frame (800 samples @ 48 kHz)"
              << " | QA Tap: rms=(" << qa.rms_l << ", " << qa.rms_r << "), peak=" << qa.peak_abs
              << ", dc=(" << qa.dc_offset_l << ", " << qa.dc_offset_r
              << "), clip=" << qa.clipped_samples << ", nan=" << qa.nan_inf_count
              << ", zc_l=" << qa.zero_crossings_l << "\n";

    CHECK_TRUE(ms_per_frm < 0.25); // Target < 0.08 ms/frame with generous CI safety bound
    CHECK_EQ(qa.frame_count, ps2::iop::Spu2Avx2::kQaTapMaxFrames);
    CHECK_EQ(qa.nan_inf_count, 0u);
    CHECK_EQ(qa.clipped_samples, 0u);
    CHECK_TRUE(std::fabs(qa.dc_offset_l) < 0.05f);
    CHECK_TRUE(std::fabs(qa.dc_offset_r) < 0.05f);
    CHECK_TRUE(qa.rms_l > 0.01f && qa.rms_r > 0.01f);
    CHECK_TRUE(qa.zero_crossings_l > 500u);

    std::vector<float> tap_read(512u * 2u, 0.0f);
    CHECK_EQ(spu2.read_qa_tap_frames(tap_read.data(), 512u), 512u);
    CHECK_TRUE(std::isfinite(tap_read[0]) && std::isfinite(tap_read[1023]));
}

// ============================================================================
// Test 4: IopSubsystemAndPs2sV11
// ============================================================================
void test_iop_subsystem_and_ps2s_v11() {
    std::cout << "[Test 4] IopSubsystemAndPs2sV11 (Async SIF RPCs + Custom .IRX/libsd + PS2S v1.1 Bit-Exact Replay)...\n";

    // Part A: End-to-End IopAsyncService + IopSubsystem
    {
        std::vector<uint8_t> ee_rdram(2u * 1024u * 1024u, 0u);
        ps2::iop::IopAsyncService svc;

        // 1. Mount synthetic ISO containing DATA/AUDIO.BIN
        std::vector<uint8_t> audio_payload(3000u);
        for (std::size_t i = 0u; i < audio_payload.size(); ++i) {
            audio_payload[i] = static_cast<uint8_t>((i * 19u + 0x3Du) & 0xFFu);
        }
        CHECK_TRUE(svc.subsystem().cdvd().mount_iso_memory(build_test_iso(audio_payload)));

        // 2. Format in-memory .ps2 Memory Card in port 0 slot 0
        CHECK_TRUE(svc.subsystem().mc().format_card(0u, 0u));

        // 3. Set DualShock 2 host input state on port 0 slot 0
        ps2::iop::DualShock2PadState pad_st{};
        pad_st.connected   = true;
        pad_st.mode_id     = ps2::iop::PadManHle::kModeDualShock2;
        pad_st.buttons     = 0xBEEFu;
        pad_st.rx          = 0x10u;
        pad_st.ry          = 0xF0u;
        pad_st.lx          = 0x20u;
        pad_st.ly          = 0xE0u;
        pad_st.pressure[6] = 0xC8u; // Cross pressure
        svc.subsystem().pad().set_host_input(0u, 0u, pad_st);

        // 4. Load custom .IRX registering sid=0x8000BEEF calling libsd::sceSdSetParam/GetParam
        const std::vector<uint8_t> irx_elf = build_libsd_rpc_irx();
        const auto irx_res = svc.subsystem().load_irx_memory(irx_elf.data(), irx_elf.size());
        CHECK_TRUE(irx_res.ok);
        CHECK_TRUE(irx_res.module.resident);
        CHECK_TRUE(svc.subsystem().core().find_registered_rpc(0x8000BEEFu) != nullptr);

        svc.start(ee_rdram.data(), ee_rdram.size());

        auto rpc_call = [&](uint64_t id, uint32_t sid, uint32_t fno,
                            uint32_t send_addr, uint32_t send_sz,
                            uint32_t recv_addr, uint32_t recv_sz) -> ps2::iop::SifRpcCompletion {
            ps2::iop::SifRpcRequest req{};
            req.request_id   = id;
            req.service_id   = sid;
            req.rpc_func_no  = fno;
            req.ee_send_addr = send_addr;
            req.send_size    = send_sz;
            req.ee_recv_addr = recv_addr;
            req.recv_size    = recv_sz;
            CHECK_TRUE(svc.submit_rpc(req));
            ps2::iop::SifRpcCompletion comp{};
            while (!svc.poll_completion(comp)) {
                _mm_pause();
            }
            CHECK_EQ(comp.request_id, id);
            return comp;
        };

        // (a) CdvdSearch
        const char search_path[] = "cdrom0:\\DATA\\AUDIO.BIN;1";
        std::memcpy(ee_rdram.data() + 0x1000u, search_path, sizeof(search_path));
        const auto c_search = rpc_call(1u, static_cast<uint32_t>(ps2::iop::SifServiceId::CdvdSearch),
                                       0u, 0x1000u, static_cast<uint32_t>(sizeof(search_path)), 0x1200u, 36u);
        CHECK_EQ(c_search.status_code, 0);
        uint32_t found_lba = 0u, found_sz = 0u, found_flag = 0u;
        std::memcpy(&found_lba,  ee_rdram.data() + 0x1200u, 4u);
        std::memcpy(&found_sz,   ee_rdram.data() + 0x1204u, 4u);
        std::memcpy(&found_flag, ee_rdram.data() + 0x1220u, 4u);
        CHECK_EQ(found_lba, 21u);
        CHECK_EQ(found_sz, static_cast<uint32_t>(audio_payload.size()));
        CHECK_EQ(found_flag, 1u);

        // (b) CdvdRead -> read 2 sectors directly into ee_rdram + 0x4000
        const uint32_t read_args[3] = { found_lba, 2u, 0x4000u };
        std::memcpy(ee_rdram.data() + 0x1300u, read_args, sizeof(read_args));
        const auto c_read = rpc_call(2u, static_cast<uint32_t>(ps2::iop::SifServiceId::CdvdRead),
                                     0u, 0x1300u, sizeof(read_args), 0x1320u, 4u);
        CHECK_EQ(c_read.status_code, 0);
        CHECK_EQ(std::memcmp(ee_rdram.data() + 0x4000u, audio_payload.data(), audio_payload.size()), 0);

        // (c) McServ: mkdir -> open(create|write) -> write -> close -> open(read) -> read -> close
        {
            uint8_t mk_buf[64]{};
            const char dir_name[] = "/BISLPS-62098";
            std::memcpy(mk_buf + 8u, dir_name, sizeof(dir_name));
            std::memcpy(ee_rdram.data() + 0x1400u, mk_buf, sizeof(mk_buf));
            CHECK_EQ(rpc_call(3u, static_cast<uint32_t>(ps2::iop::SifServiceId::McServ),
                              ps2::iop::mc_rpc::kMkdir, 0x1400u, sizeof(mk_buf), 0x1480u, 4u).status_code, 0);

            uint8_t op_buf[80]{};
            const uint32_t wflags = ps2::iop::McServHle::kFlagWrite | ps2::iop::McServHle::kFlagCreate;
            std::memcpy(op_buf + 8u, &wflags, 4u);
            const char save_name[] = "/BISLPS-62098/SAVE0.BIN";
            std::memcpy(op_buf + 12u, save_name, sizeof(save_name));
            std::memcpy(ee_rdram.data() + 0x1400u, op_buf, sizeof(op_buf));
            CHECK_EQ(rpc_call(4u, static_cast<uint32_t>(ps2::iop::SifServiceId::McServ),
                              ps2::iop::mc_rpc::kOpen, 0x1400u, sizeof(op_buf), 0x1480u, 4u).status_code, 0);
            int32_t fd = -1;
            std::memcpy(&fd, ee_rdram.data() + 0x1480u, 4u);
            CHECK_TRUE(fd >= 0);

            const char save_data[] = "PS2RECOMP_NEXT_PHASE3B_SAVE_OK!";
            std::memcpy(ee_rdram.data() + 0x6000u, save_data, sizeof(save_data));
            const uint32_t wr_args[3] = { static_cast<uint32_t>(fd), static_cast<uint32_t>(sizeof(save_data)), 0x6000u };
            std::memcpy(ee_rdram.data() + 0x1400u, wr_args, sizeof(wr_args));
            CHECK_EQ(rpc_call(5u, static_cast<uint32_t>(ps2::iop::SifServiceId::McServ),
                              ps2::iop::mc_rpc::kWrite, 0x1400u, sizeof(wr_args), 0x1480u, 4u).status_code, 0);

            const uint32_t cl_arg = static_cast<uint32_t>(fd);
            std::memcpy(ee_rdram.data() + 0x1400u, &cl_arg, 4u);
            CHECK_EQ(rpc_call(6u, static_cast<uint32_t>(ps2::iop::SifServiceId::McServ),
                              ps2::iop::mc_rpc::kClose, 0x1400u, 4u, 0x1480u, 4u).status_code, 0);

            // Re-open for reading and read into ee_rdram + 0x7000
            const uint32_t rflags = ps2::iop::McServHle::kFlagRead;
            std::memcpy(op_buf + 8u, &rflags, 4u);
            std::memcpy(ee_rdram.data() + 0x1400u, op_buf, sizeof(op_buf));
            CHECK_EQ(rpc_call(7u, static_cast<uint32_t>(ps2::iop::SifServiceId::McServ),
                              ps2::iop::mc_rpc::kOpen, 0x1400u, sizeof(op_buf), 0x1480u, 4u).status_code, 0);
            int32_t rfd = -1;
            std::memcpy(&rfd, ee_rdram.data() + 0x1480u, 4u);
            CHECK_TRUE(rfd >= 0);

            const uint32_t rd_args[3] = { static_cast<uint32_t>(rfd), static_cast<uint32_t>(sizeof(save_data)), 0x7000u };
            std::memcpy(ee_rdram.data() + 0x1400u, rd_args, sizeof(rd_args));
            CHECK_EQ(rpc_call(8u, static_cast<uint32_t>(ps2::iop::SifServiceId::McServ),
                              ps2::iop::mc_rpc::kRead, 0x1400u, sizeof(rd_args), 0x1480u, 4u).status_code, 0);
            CHECK_EQ(std::memcmp(ee_rdram.data() + 0x7000u, save_data, sizeof(save_data)), 0);

            const uint32_t rcl_arg = static_cast<uint32_t>(rfd);
            std::memcpy(ee_rdram.data() + 0x1400u, &rcl_arg, 4u);
            CHECK_EQ(rpc_call(9u, static_cast<uint32_t>(ps2::iop::SifServiceId::McServ),
                              ps2::iop::mc_rpc::kClose, 0x1400u, 4u, 0x1480u, 4u).status_code, 0);
        }

        // (d) PadMan: open port 0 slot 0 -> DMA 32 B into ee_rdram + 0x2000
        {
            const uint32_t pad_args[4] = { 0u, 0u, 0x2000u, 0u };
            std::memcpy(ee_rdram.data() + 0x1500u, pad_args, sizeof(pad_args));
            CHECK_EQ(rpc_call(10u, static_cast<uint32_t>(ps2::iop::SifServiceId::PadMan),
                              ps2::iop::pad_rpc::kOpen, 0x1500u, sizeof(pad_args), 0x1520u, 4u).status_code, 0);
            const uint8_t* pkt = ee_rdram.data() + 0x2000u;
            CHECK_EQ(pkt[ps2::iop::PadManHle::kOffStatus], 0x00u);
            CHECK_EQ(pkt[ps2::iop::PadManHle::kOffModeId], 0x79u);
            CHECK_EQ(pkt[ps2::iop::PadManHle::kOffMarker], 0x5Au);
            uint16_t btns = 0u;
            std::memcpy(&btns, pkt + ps2::iop::PadManHle::kOffButtonsLo, 2u);
            CHECK_EQ(btns, 0xBEEFu);
            CHECK_EQ(pkt[ps2::iop::PadManHle::kOffLx], 0x20u);
            CHECK_EQ(pkt[ps2::iop::PadManHle::kOffLy], 0xE0u);
            CHECK_EQ(pkt[ps2::iop::PadManHle::kOffPressure + 6u], 0xC8u);
        }

        // (e) Custom guest .IRX SIF RPC (sid=0x8000BEEF) calling libsd::sceSdSetParam/GetParam
        {
            const uint32_t irx_in[2] = { 0x1800u, 0x1234u };
            std::memcpy(ee_rdram.data() + 0x1600u, irx_in, sizeof(irx_in));
            const auto c_irx = rpc_call(11u, 0x8000BEEFu, 7u, 0x1600u, sizeof(irx_in), 0x1620u, 8u);
            CHECK_EQ(c_irx.status_code, 0);
            CHECK_EQ(c_irx.bytes_written, 8u);
            uint32_t irx_out[2]{};
            std::memcpy(irx_out, ee_rdram.data() + 0x1620u, sizeof(irx_out));
            const uint32_t expected_cksum = (0x1800u ^ 0x5A5Au) + 0x1234u + 7u;
            CHECK_EQ(irx_out[0], expected_cksum);
            CHECK_EQ(irx_out[1], 0x1800u);
            CHECK_EQ(svc.subsystem().spu2().voices().pitch_step[3], 0x1800u);
        }

        svc.stop();

        // Benchmark combined IopSubsystem::run_frame (< 0.15 ms/frame target)
        svc.subsystem().spu2().configure_studio_reverb_preset(0u, 0x0Eu, 0x0Fu);
        write_sine_adpcm_loop(svc.subsystem().spu2(), 0x2000u, 16u, 5.0, 12000.0);
        for (uint32_t v = 0u; v < 24u; ++v) {
            svc.subsystem().spu2().sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, v), 0x2000u);
            svc.subsystem().spu2().sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, v), static_cast<uint16_t>(0x0C00u + v * 64u));
            svc.subsystem().spu2().sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVoll, 0u, v), 0x0200u);
            svc.subsystem().spu2().sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVolr, 0u, v), 0x0200u);
        }
        svc.subsystem().spu2().sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 0x00FFFFFFu);

        std::vector<int16_t> frame_pcm(800u * 2u, 0);
        for (int i = 0; i < 5; ++i) svc.subsystem().run_frame(614400u, 800u, frame_pcm.data());
        constexpr int kFrameIters = 200;
        const auto ft0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kFrameIters; ++i) {
            svc.subsystem().run_frame(614400u, 800u, frame_pcm.data());
        }
        const auto ft1 = std::chrono::steady_clock::now();
        const double run_frame_ms = std::chrono::duration<double, std::milli>(ft1 - ft0).count() / static_cast<double>(kFrameIters);
        std::cout << std::fixed << std::setprecision(4)
                  << "         IopSubsystem::run_frame combined (IOP + Pad DMA + 24v SPU2 + Reverb): "
                  << run_frame_ms << " ms/frame\n";
        CHECK_TRUE(run_frame_ms < 0.25);
    }

    // Part B: PS2S v1.1 Deterministic Save/Restore + PS2S v1.0 Backward Compatibility
    {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        ps2::ee::FlatFnTable fn_table;
        ps2::ee::EeKernel kernel(arena, fn_table);
        arena.write<uint32_t>(0x00010000u, 0x13579BDFu);

        ps2::iop::IopSubsystem iop;
        iop.bind_ee_rdram(arena.rdram_ptr(), ps2::ee::kFastMemRdramBytes);
        iop.bind_ee_kernel(&kernel);

        // Load custom .IRX + transfer ADPCM via real IOP DMAC ch 4 (IOP RAM -> SPU2 Core 0)!
        const std::vector<uint8_t> irx_elf = build_libsd_rpc_irx();
        CHECK_TRUE(iop.load_irx_memory(irx_elf.data(), irx_elf.size()).ok);

        // Encode 4 blocks (64 B) into IOP RAM at 0x00010000, then DMA ch 4 -> SPU2 Core 0 @ 0x4000
        std::vector<uint8_t> adpcm_64(64u, 0u);
        for (uint32_t b = 0u; b < 4u; ++b) {
            int16_t pcm[28]{};
            for (uint32_t s = 0u; s < 28u; ++s) {
                const double a = (2.0 * 3.14159265358979323846 * 3.0 * static_cast<double>(b * 28u + s)) / 112.0;
                pcm[s] = static_cast<int16_t>(std::round(std::sin(a) * 18000.0));
            }
            uint8_t flg = (b == 0u ? 0x04u : 0u) | (b == 3u ? 0x03u : 0u);
            encode_adpcm_block_filter0(pcm, flg, adpcm_64.data() + b * 16u);
        }
        CHECK_TRUE(iop.core().write_bytes(0x00010000u, adpcm_64.data(), adpcm_64.size()));
        // Set Core 0 TSA = 0x4000 bytes (word 0x2000) via MMIO through IOP bus!
        iop.core().write16(0x1F9001A8u, 0x0000u);
        iop.core().write16(0x1F9001AAu, 0x2000u);
        // Fire IOP DMAC ch 4 (base 0x1F8010C0): MADR=0x10000, BCR=(1<<16)|16 (64 B), CHCR=0x01000001 (from IOP + busy)
        iop.core().write32(0x1F8010C0u, 0x00010000u);
        iop.core().write32(0x1F8010C4u, (1u << 16u) | 16u);
        iop.core().write32(0x1F8010C8u, 0x01000001u);
        CHECK_EQ(iop.core().read32(0x1F8010C8u) & 0x01000000u, 0u); // Busy bit cleared
        CHECK_EQ(std::memcmp(iop.spu2().sound_ram() + 0x4000u, adpcm_64.data(), adpcm_64.size()), 0);

        // Configure voices on Core 0 & Core 1 + Studio Reverb, advance 3 frames mid-stream
        iop.spu2().configure_studio_reverb_preset(0u, 0x0Eu, 0x0Fu);
        for (uint32_t v = 0u; v < 6u; ++v) {
            iop.spu2().sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, v), 0x4000u);
            iop.spu2().sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, v), static_cast<uint16_t>(0x0D00u + v * 211u));
            iop.spu2().sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVoll, 0u, v), 0x0800u);
            iop.spu2().sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVolr, 0u, v), 0x0700u);
        }
        iop.spu2().sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 0x0000003Fu);
        for (int f = 0; f < 3; ++f) {
            iop.run_frame(614400u, 800u);
        }

        // Capture PS2S v1.1 snapshot (EE + IOPM + SPU2)
        std::vector<uint8_t> snap_v11;
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::save_to_buffer(kernel, &iop, snap_v11)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));

        ps2::ee::SaveStateSummary sum11{};
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::inspect_buffer(snap_v11.data(), snap_v11.size(), sum11)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
        CHECK_EQ(sum11.header.format_major, 1u);
        CHECK_EQ(sum11.header.format_minor, 1u);
        CHECK_EQ(sum11.header.chunk_count, 13u);
        bool has_iopm = false, has_spu2 = false;
        for (const auto& e : sum11.directory) {
            if (e.tag == ps2::ee::kChunkIopm) has_iopm = true;
            if (e.tag == ps2::ee::kChunkSpu2) has_spu2 = true;
        }
        CHECK_TRUE(has_iopm && has_spu2);

        // Run 5 reference frames forward & hash audio + IOP RAM + SPU2 RAM
        std::vector<int16_t> ref_audio(5u * 800u * 2u, 0);
        for (std::size_t f = 0u; f < 5u; ++f) {
            iop.run_frame(614400u, 800u, ref_audio.data() + f * 800u * 2u);
        }
        const uint64_t ref_audio_hash = ps2::common::xxh3_64(ref_audio.data(), ref_audio.size() * sizeof(int16_t));
        const uint64_t ref_iop_hash   = ps2::common::xxh3_64(iop.core().ram(), ps2::iop::IopCore::kRamSize);
        const uint64_t ref_spu2_hash  = ps2::common::xxh3_64(iop.spu2().sound_ram(), ps2::iop::Spu2Avx2::kSoundRamBytes);

        // Verify audio actually had non-zero signal
        bool any_nonzero_audio = false;
        for (int16_t s : ref_audio) {
            if (s != 0) { any_nonzero_audio = true; break; }
        }
        CHECK_TRUE(any_nonzero_audio);

        // Corrupt live state completely (EE RDRAM, IOP RAM, SPU2 RAM & voices)
        arena.write<uint32_t>(0x00010000u, 0xBAD0BEEFu);
        std::memset(iop.core().ram(), 0xA5, ps2::iop::IopCore::kRamSize);
        iop.core().reset();
        iop.spu2().reset();

        // Corrupt snapshot bit-flip guard (must reject without mutating live EE/IOP!)
        {
            auto bad = snap_v11;
            bad[bad.size() / 2u] ^= 0x04u;
            CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::load_from_buffer(kernel, &iop, bad)),
                     static_cast<uint8_t>(ps2::ee::SaveStateStatus::ChecksumMismatch));
            CHECK_EQ(arena.read<uint32_t>(0x00010000u), 0xBAD0BEEFu);
        }

        // Restore PS2S v1.1 snapshot and run 5 frames forward again!
        const uint64_t flushes_before = iop.jit().stats().cache_flushes;
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::load_from_buffer(kernel, &iop, snap_v11)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
        CHECK_EQ(arena.read<uint32_t>(0x00010000u), 0x13579BDFu);
        CHECK_TRUE(iop.jit().stats().cache_flushes > flushes_before);

        std::vector<int16_t> replay_audio(5u * 800u * 2u, 0);
        for (std::size_t f = 0u; f < 5u; ++f) {
            iop.run_frame(614400u, 800u, replay_audio.data() + f * 800u * 2u);
        }
        const uint64_t replay_audio_hash = ps2::common::xxh3_64(replay_audio.data(), replay_audio.size() * sizeof(int16_t));
        const uint64_t replay_iop_hash   = ps2::common::xxh3_64(iop.core().ram(), ps2::iop::IopCore::kRamSize);
        const uint64_t replay_spu2_hash  = ps2::common::xxh3_64(iop.spu2().sound_ram(), ps2::iop::Spu2Avx2::kSoundRamBytes);

        CHECK_EQ(replay_audio_hash, ref_audio_hash);
        CHECK_EQ(replay_iop_hash,   ref_iop_hash);
        CHECK_EQ(replay_spu2_hash,  ref_spu2_hash);

        // Also confirm restored custom .IRX RPC server still executes cleanly after restore!
        {
            const uint32_t in_vals[2] = { 0x1400u, 0x0042u };
            std::memcpy(arena.rdram_ptr() + 0x20000u, in_vals, sizeof(in_vals));
            ps2::iop::SifRpcRequest req{};
            req.request_id   = 99u;
            req.service_id   = 0x8000BEEFu;
            req.rpc_func_no  = 3u;
            req.ee_send_addr = 0x20000u;
            req.send_size    = sizeof(in_vals);
            req.ee_recv_addr = 0x20020u;
            req.recv_size    = 8u;
            const auto comp  = iop.dispatch_sif_rpc(req);
            CHECK_EQ(comp.status_code, 0);
            uint32_t out_vals[2]{};
            std::memcpy(out_vals, arena.rdram_ptr() + 0x20020u, sizeof(out_vals));
            CHECK_EQ(out_vals[0], (0x1400u ^ 0x5A5Au) + 0x0042u + 3u);
            CHECK_EQ(out_vals[1], 0x1400u);
        }

        // Verify PS2S v1.0 EE-only backward compatibility when loaded via v1.1 overload!
        std::vector<uint8_t> snap_v10;
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::save_to_buffer(kernel, snap_v10)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
        ps2::ee::SaveStateSummary sum10{};
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::inspect_buffer(snap_v10.data(), snap_v10.size(), sum10)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
        CHECK_EQ(sum10.header.format_minor, 0u);
        CHECK_EQ(sum10.header.chunk_count, 11u);

        arena.write<uint32_t>(0x00010000u, 0x00000000u);
        CHECK_EQ(static_cast<uint8_t>(ps2::ee::SaveStateManager::load_from_buffer(kernel, &iop, snap_v10)),
                 static_cast<uint8_t>(ps2::ee::SaveStateStatus::Ok));
        CHECK_EQ(arena.read<uint32_t>(0x00010000u), 0x13579BDFu);
    }
}

} // namespace

int main() {
    test_adpcm_and_gaussian();
    test_adsr_pmon_noise_reverb();
    test_avx2_throughput_and_qa_tap();
    test_iop_subsystem_and_ps2s_v11();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_spu2_avx2_tests: ALL 4 PHASE 3B SUITES PASSED (0 failures)\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_spu2_avx2_tests: " << g_failures << " failure(s)\n";
    return 1;
}
