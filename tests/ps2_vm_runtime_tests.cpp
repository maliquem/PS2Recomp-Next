// tests/ps2_vm_runtime_tests.cpp
// Phase 7 Prep Test Suite (#16): Commercial-ELF Ps2VmRuntime Core
// - Test 1: EeKernelDispatchOpaqueDmac10ChAndSifBridge
// - Test 2: IrxFnv1aHashIopCodeHooksAndSpu2AudioBuses
// - Test 3: Ps2VmRuntimeElfLoaderVfsOverlayAndSifRpcEndToEnd
// - Test 4: Ps2VmRuntimeGraphicsPipelineVif1Vu1GifAndUi2dIsolation
// - Test 5: Ps2VmRuntimeMpegHleBridgeZeroFfmpegAndQaDump

#include "ee/dmac_walker.hpp"
#include "ee/ee_kernel.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "gif/semantic_tags.hpp"
#include "host/ps2_vm_runtime.hpp"
#include "iop_hle/iop_subsystem.hpp"
#include "iop_hle/irx_loader.hpp"
#include "iop_hle/spu2_avx2.hpp"
#include "recomp/elf_analyzer.hpp"
#include "sdk/hook_registry.hpp"
#include "sdk/ps2_port_sdk.hpp"
#include "vif_vu1/vif1_unpack.hpp"
#include "vif_vu1/vu1_context.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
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

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(stamp));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// ============================================================================
// Binary & MIPS I Assembly Helpers (for synthetic EE ELF & IOP .IRX builders)
// ============================================================================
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

constexpr uint32_t mips_r(uint32_t rs, uint32_t rt, uint32_t rd, uint32_t sh, uint32_t fn) {
    return (rs << 21u) | (rt << 16u) | (rd << 11u) | (sh << 6u) | fn;
}
constexpr uint32_t mips_i(uint32_t op, uint32_t rs, uint32_t rt, int32_t imm) {
    return (op << 26u) | (rs << 21u) | (rt << 16u) | (static_cast<uint32_t>(imm) & 0xFFFFu);
}
constexpr uint32_t mips_j(uint32_t op, uint32_t target_addr) {
    return (op << 26u) | ((target_addr >> 2u) & 0x03FFFFFFu);
}

constexpr uint32_t R_ZERO = 0u, R_V0 = 2u;
constexpr uint32_t R_A0 = 4u, R_A1 = 5u, R_A2 = 6u, R_A3 = 7u;
constexpr uint32_t R_T0 = 8u, R_T1 = 9u;
constexpr uint32_t R_S0 = 16u, R_S1 = 17u, R_S2 = 18u;
constexpr uint32_t R_SP = 29u, R_RA = 31u;

constexpr uint32_t NOP()                                        { return 0u; }
constexpr uint32_t JR(uint32_t rs)                              { return mips_r(rs, 0u, 0u, 0u, 0x08u); }
constexpr uint32_t ADDU(uint32_t rd, uint32_t rs, uint32_t rt)  { return mips_r(rs, rt, rd, 0u, 0x21u); }
constexpr uint32_t JAL(uint32_t target)                         { return mips_j(0x03u, target); }
constexpr uint32_t BNE(uint32_t rs, uint32_t rt, int32_t off)   { return mips_i(0x05u, rs, rt, off); }
constexpr uint32_t ADDIU(uint32_t rt, uint32_t rs, int32_t imm) { return mips_i(0x09u, rs, rt, imm); }
constexpr uint32_t ORI(uint32_t rt, uint32_t rs, uint32_t imm)  { return mips_i(0x0Du, rs, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t XORI(uint32_t rt, uint32_t rs, uint32_t imm) { return mips_i(0x0Eu, rs, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t LUI(uint32_t rt, uint32_t imm)               { return mips_i(0x0Fu, 0u, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t LW(uint32_t rt, int32_t off, uint32_t rs)    { return mips_i(0x23u, rs, rt, off); }
constexpr uint32_t SW(uint32_t rt, int32_t off, uint32_t rs)    { return mips_i(0x2Bu, rs, rt, off); }

// Encodes a PS-ADPCM filter-0 block & fills a looping sine wave into SPU2 Sound RAM
void encode_adpcm_block_filter0(const int16_t pcm28[28], uint8_t flags, uint8_t out_block[16]) {
    int32_t max_abs = 0;
    for (int i = 0; i < 28; ++i) {
        max_abs = std::max(max_abs, std::abs(static_cast<int32_t>(pcm28[i])));
    }
    uint8_t shift = 12u;
    while (shift > 0u) {
        const int32_t step = 1 << (12u - shift);
        if (max_abs <= 7 * step) break;
        --shift;
    }
    out_block[0] = shift;
    out_block[1] = flags;
    const int32_t step = 1 << (12u - shift);
    for (int i = 0; i < 14; ++i) {
        auto quant = [&](int16_t s) -> uint8_t {
            const int32_t q = std::clamp(
                (static_cast<int32_t>(s) + (s >= 0 ? step / 2 : -step / 2)) / step,
                -8, 7);
            return static_cast<uint8_t>(q & 0x0F);
        };
        out_block[2 + i] = static_cast<uint8_t>(quant(pcm28[i * 2]) | (quant(pcm28[i * 2 + 1]) << 4u));
    }
}

void write_sine_adpcm_loop(ps2::iop::Spu2Avx2& spu2, uint32_t ram_addr, uint32_t num_blocks, double cycles, double amp) {
    const std::size_t total_samples = static_cast<std::size_t>(num_blocks) * 28u;
    std::vector<uint8_t> encoded(static_cast<std::size_t>(num_blocks) * 16u, 0u);
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        int16_t pcm[28]{};
        for (uint32_t s = 0u; s < 28u; ++s) {
            const double idx = static_cast<double>(b * 28u + s);
            const double ang = (2.0 * 3.14159265358979323846 * cycles * idx) / static_cast<double>(total_samples);
            pcm[s] = static_cast<int16_t>(std::round(std::sin(ang) * amp));
        }
        uint8_t flags = 0u;
        if (b == 0u) flags |= 0x04u;
        if (b + 1u == num_blocks) flags |= 0x03u;
        encode_adpcm_block_filter0(pcm, flags, encoded.data() + static_cast<std::size_t>(b) * 16u);
    }
    spu2.write_ram(ram_addr, encoded.data(), encoded.size());
}

struct HookableIrxSpec {
    std::vector<uint8_t> elf_bytes{};
    uint32_t             start_off     = 0u;
    uint32_t             loop_body_off = 0u;
    uint32_t             helper_off    = 0u;
    uint32_t             sid           = 0x77001234u;
};

// Builds a real ELF32-MIPS .IRX module that registers a SIF RPC server (sid=0x77001234),
// runs a 32-iteration hot loop inside the RPC handler (crosses TieredX64 threshold),
// and calls a leaf helper function (test target for PC redirect hook).
HookableIrxSpec build_hookable_loop_irx() {
    HookableIrxSpec spec{};
    constexpr uint32_t kDataOffImpSifcmd = 0x00u; // 40 B -> 0x28
    constexpr uint32_t kDataOffRpcQd     = 0x28u; // 16 B -> 0x38
    constexpr uint32_t kDataOffRpcSd     = 0x38u; // 64 B -> 0x78
    constexpr uint32_t kDataOffRpcBuf    = 0x78u; // 64 B -> 0xB8
    constexpr uint32_t kDataTotalSize    = 0xC0u;

    constexpr uint32_t kStubSetRpcQueue = kDataOffImpSifcmd + 20u;
    constexpr uint32_t kStubRegisterRpc = kDataOffImpSifcmd + 28u;

    struct RelRec { uint32_t off; uint32_t sym; uint32_t type; };
    std::vector<uint32_t> text{};
    std::vector<RelRec>   rel_text{};

    auto emit = [&](uint32_t w) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(text.size() * 4u);
        text.push_back(w);
        return off;
    };

    // --- module_start (offset 0x00) ---
    spec.start_off = 0u;
    emit(ADDIU(R_SP, R_SP, -48));
    emit(SW(R_RA, 44, R_SP));
    emit(SW(R_S0, 40, R_SP));

    rel_text.push_back({emit(LUI(R_S0, 0u)), 2u, 5u});
    rel_text.push_back({emit(ADDIU(R_S0, R_S0, 0)), 2u, 6u});

    emit(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffRpcQd)));
    emit(ADDIU(R_A1, R_ZERO, 1));
    rel_text.push_back({emit(JAL(kStubSetRpcQueue)), 2u, 4u});
    emit(NOP());

    emit(SW(R_ZERO, 16, R_SP));
    emit(SW(R_ZERO, 20, R_SP));
    emit(ADDIU(R_T0, R_S0, static_cast<int32_t>(kDataOffRpcQd)));
    emit(SW(R_T0, 24, R_SP));
    emit(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffRpcSd)));
    emit(LUI(R_A1, (spec.sid >> 16u) & 0xFFFFu));
    emit(ORI(R_A1, R_A1, spec.sid & 0xFFFFu));
    const std::size_t rpc_hi = text.size();
    rel_text.push_back({emit(LUI(R_A2, 0u)), 1u, 5u});
    const std::size_t rpc_lo = text.size();
    rel_text.push_back({emit(ADDIU(R_A2, R_A2, 0)), 1u, 6u});
    emit(ADDIU(R_A3, R_S0, static_cast<int32_t>(kDataOffRpcBuf)));
    rel_text.push_back({emit(JAL(kStubRegisterRpc)), 2u, 4u});
    emit(NOP());

    emit(ADDIU(R_V0, R_ZERO, 0));
    emit(LW(R_S0, 40, R_SP));
    emit(LW(R_RA, 44, R_SP));
    emit(ADDIU(R_SP, R_SP, 48));
    emit(JR(R_RA));
    emit(NOP());

    // --- rpc_handler(a0=fno, a1=buf, a2=sz) ---
    const uint32_t rpc_fn_off = static_cast<uint32_t>(text.size() * 4u);
    emit(ADDIU(R_SP, R_SP, -32));
    emit(SW(R_RA, 28, R_SP));
    emit(SW(R_S0, 24, R_SP));
    emit(ADDU(R_S0, R_A1, R_ZERO));   // $s0 = buf
    emit(ADDIU(R_T0, R_ZERO, 32));    // $t0 = 32 iterations
    emit(ADDIU(R_T1, R_ZERO, 0));     // $t1 = 0 accumulator

    // Loop body (hookable PC!)
    spec.loop_body_off = emit(ADDIU(R_T1, R_T1, 1));
    emit(ADDIU(R_T0, R_T0, -1));
    emit(BNE(R_T0, R_ZERO, -3));      // branch back to loop_body_off
    emit(NOP());

    // Call helper_fn
    const std::size_t call_helper_idx = text.size();
    rel_text.push_back({emit(JAL(0u)), 1u, 4u});
    emit(NOP());

    emit(SW(R_T1, 0, R_S0));          // buf[0] = loop count (32)
    emit(SW(R_V0, 4, R_S0));          // buf[4] = helper result (0x1111 or hooked 0xBEEFCAFE)
    emit(ADDU(R_V0, R_S0, R_ZERO));   // return buf

    emit(LW(R_S0, 24, R_SP));
    emit(LW(R_RA, 28, R_SP));
    emit(ADDIU(R_SP, R_SP, 32));
    emit(JR(R_RA));
    emit(NOP());

    // --- helper_fn() -> normally returns 0x1111 ---
    spec.helper_off = emit(ORI(R_V0, R_ZERO, 0x1111u));
    emit(JR(R_RA));
    emit(NOP());

    text[rpc_hi]          = LUI(R_A2, (rpc_fn_off >> 16u) & 0xFFFFu);
    text[rpc_lo]          = ADDIU(R_A2, R_A2, static_cast<int32_t>(rpc_fn_off & 0xFFFFu));
    text[call_helper_idx] = JAL(spec.helper_off);

    std::vector<uint8_t> text_bytes{};
    for (uint32_t w : text) append_u32(text_bytes, w);

    std::vector<uint8_t> data_bytes(kDataTotalSize, 0u);
    auto wr32_d = [&](uint32_t off, uint32_t val) { std::memcpy(data_bytes.data() + off, &val, 4u); };
    auto wr16_d = [&](uint32_t off, uint16_t val) { std::memcpy(data_bytes.data() + off, &val, 2u); };
    wr32_d(kDataOffImpSifcmd + 0u, ps2::iop::IopCore::kImportMagic);
    wr16_d(kDataOffImpSifcmd + 8u, 0x0101u);
    std::memcpy(data_bytes.data() + kDataOffImpSifcmd + 12u, "sifcmd", 6u);
    wr32_d(kDataOffImpSifcmd + 20u, 0x03E00008u);
    wr32_d(kDataOffImpSifcmd + 24u, 0x24000000u | 19u); // sceSifSetRpcQueue
    wr32_d(kDataOffImpSifcmd + 28u, 0x03E00008u);
    wr32_d(kDataOffImpSifcmd + 32u, 0x24000000u | 17u); // sceSifRegisterRpc
    wr32_d(kDataOffImpSifcmd + 36u, 0u);

    std::vector<uint8_t> iopmod{};
    append_u32(iopmod, 0xFFFFFFFFu);
    append_u32(iopmod, 0u);
    append_u32(iopmod, 0u);
    append_u32(iopmod, static_cast<uint32_t>(text_bytes.size()));
    append_u32(iopmod, static_cast<uint32_t>(data_bytes.size()));
    append_u32(iopmod, 64u);
    append_u16(iopmod, 0x0101u);
    const char modname[] = "hook_irx";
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

    std::vector<uint8_t> rel_b{};
    for (const auto& r : rel_text) {
        append_u32(rel_b, r.off);
        append_u32(rel_b, (r.sym << 8u) | (r.type & 0xFFu));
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
    const uint32_t off_iopmod = append_sec(iopmod);
    const uint32_t off_text   = append_sec(text_bytes);
    const uint32_t off_data   = append_sec(data_bytes);
    const uint32_t off_symtab = append_sec(symtab);
    const uint32_t off_rel    = append_sec(rel_b);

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
    emit_shdr(9u, 0u, off_rel, static_cast<uint32_t>(rel_b.size()), 5u, 2u, 4u, 8u);

    auto wr16_e = [&](std::size_t o, uint16_t v) { std::memcpy(elf.data() + o, &v, 2u); };
    auto wr32_e = [&](std::size_t o, uint32_t v) { std::memcpy(elf.data() + o, &v, 4u); };
    wr16_e(16u, 1u);
    wr16_e(18u, 8u);
    wr32_e(20u, 1u);
    wr32_e(32u, shoff);
    wr16_e(40u, 52u);
    wr16_e(46u, 40u);
    wr16_e(48u, 7u);
    spec.elf_bytes = std::move(elf);
    return spec;
}

// Builds a real ELF32-MIPS .IRX calling libsd::sceSdSetParam / sceSdGetParam over SIF RPC sid=0x8000BEEF
std::vector<uint8_t> build_libsd_rpc_irx() {
    constexpr uint32_t kDataOffImpSifcmd = 0x00u;
    constexpr uint32_t kDataOffImpLibsd  = 0x28u;
    constexpr uint32_t kDataOffRpcQd     = 0x50u;
    constexpr uint32_t kDataOffRpcSd     = 0x60u;
    constexpr uint32_t kDataOffRpcBuf    = 0xA0u;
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

    emit_t(ADDIU(R_SP, R_SP, -48));
    emit_t(SW(R_RA, 44, R_SP));
    emit_t(SW(R_S0, 40, R_SP));
    rel_text.push_back({emit_t(LUI(R_S0, 0u)), 2u, 5u});
    rel_text.push_back({emit_t(ADDIU(R_S0, R_S0, 0)), 2u, 6u});

    emit_t(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffRpcQd)));
    emit_t(ADDIU(R_A1, R_ZERO, 1));
    rel_text.push_back({emit_t(JAL(kStubSetRpcQueue)), 2u, 4u});
    emit_t(NOP());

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

    emit_t(ADDIU(R_V0, R_ZERO, 0));
    emit_t(LW(R_S0, 40, R_SP));
    emit_t(LW(R_RA, 44, R_SP));
    emit_t(ADDIU(R_SP, R_SP, 48));
    emit_t(JR(R_RA));
    emit_t(NOP());

    const uint32_t rpc_fn_off = static_cast<uint32_t>(text_insns.size() * 4u);
    emit_t(ADDIU(R_SP, R_SP, -32));
    emit_t(SW(R_RA, 28, R_SP));
    emit_t(SW(R_S0, 24, R_SP));
    emit_t(SW(R_S1, 20, R_SP));
    emit_t(SW(R_S2, 16, R_SP));

    emit_t(ADDU(R_S0, R_A0, R_ZERO));
    emit_t(ADDU(R_S1, R_A1, R_ZERO));
    emit_t(LW(R_T0, 0, R_S1));
    emit_t(LW(R_S2, 4, R_S1));
    emit_t(NOP());

    const uint16_t pitch_entry = ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, 3u);
    emit_t(ORI(R_A0, R_ZERO, pitch_entry));
    emit_t(ADDU(R_A1, R_T0, R_ZERO));
    rel_text.push_back({emit_t(JAL(kStubSdSetParam)), 2u, 4u});
    emit_t(NOP());

    emit_t(ORI(R_A0, R_ZERO, pitch_entry));
    rel_text.push_back({emit_t(JAL(kStubSdGetParam)), 2u, 4u});
    emit_t(NOP());

    emit_t(XORI(R_T1, R_V0, 0x5A5Au));
    emit_t(ADDU(R_T1, R_T1, R_S2));
    emit_t(ADDU(R_T1, R_T1, R_S0));
    emit_t(SW(R_T1, 0, R_S1));
    emit_t(SW(R_V0, 4, R_S1));
    emit_t(ADDU(R_V0, R_S1, R_ZERO));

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
    auto write_imp = [&](uint32_t off, const char* name, std::initializer_list<uint16_t> ords) {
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
    write_imp(kDataOffImpSifcmd, "sifcmd", {19u, 17u});
    write_imp(kDataOffImpLibsd, "libsd", {ps2::iop::sd::kOrdSetParam, ps2::iop::sd::kOrdGetParam});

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
    add_sym(0u, 2u);
    add_sym(0u, 3u);

    std::vector<uint8_t> rel_b{};
    for (const auto& r : rel_text) {
        append_u32(rel_b, r.off);
        append_u32(rel_b, (r.sym << 8u) | (r.type & 0xFFu));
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
    const uint32_t off_iopmod = append_sec(iopmod);
    const uint32_t off_text   = append_sec(text_bytes);
    const uint32_t off_data   = append_sec(data_bytes);
    const uint32_t off_symtab = append_sec(symtab);
    const uint32_t off_rel    = append_sec(rel_b);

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
    emit_shdr(9u, 0u, off_rel, static_cast<uint32_t>(rel_b.size()), 5u, 2u, 4u, 8u);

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

// Builds a minimal valid PS2 EE ELF32-MIPS executable with 1 PT_LOAD (text+data+BSS) and .reginfo ($gp)
std::vector<uint8_t> build_synthetic_ee_elf(uint32_t entry_vaddr, uint32_t gp_val,
                                            const std::vector<uint8_t>& payload, uint32_t memsz) {
    std::vector<uint8_t> elf(52u, 0u);
    elf[0] = 0x7Fu; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 1u; elf[5] = 1u; elf[6] = 1u;

    pad_to(elf, 16u);
    const uint32_t phoff = static_cast<uint32_t>(elf.size());
    elf.resize(elf.size() + 32u, 0u); // 1 Elf32_Phdr

    pad_to(elf, 16u);
    const uint32_t seg_off = static_cast<uint32_t>(elf.size());
    elf.insert(elf.end(), payload.begin(), payload.end());

    // SHT_MIPS_REGINFO (24 bytes, ri_gp_value at offset +20)
    pad_to(elf, 16u);
    const uint32_t reginfo_off = static_cast<uint32_t>(elf.size());
    for (int i = 0; i < 5; ++i) append_u32(elf, 0u);
    append_u32(elf, gp_val);

    pad_to(elf, 16u);
    const uint32_t shoff = static_cast<uint32_t>(elf.size());
    auto emit_shdr = [&](uint32_t type, uint32_t flags, uint32_t addr, uint32_t off, uint32_t sz) {
        append_u32(elf, 0u);
        append_u32(elf, type);
        append_u32(elf, flags);
        append_u32(elf, addr);
        append_u32(elf, off);
        append_u32(elf, sz);
        append_u32(elf, 0u);
        append_u32(elf, 0u);
        append_u32(elf, 16u);
        append_u32(elf, 0u);
    };
    emit_shdr(0u, 0u, 0u, 0u, 0u);
    emit_shdr(1u, 0x06u, entry_vaddr, seg_off, static_cast<uint32_t>(payload.size()));
    emit_shdr(0x70000006u, 0x02u, 0u, reginfo_off, 24u);

    auto wr16 = [&](std::size_t o, uint16_t v) { std::memcpy(elf.data() + o, &v, 2u); };
    auto wr32 = [&](std::size_t o, uint32_t v) { std::memcpy(elf.data() + o, &v, 4u); };
    wr16(16u, 2u);            // ET_EXEC
    wr16(18u, 8u);            // EM_MIPS
    wr32(20u, 1u);            // EV_CURRENT
    wr32(24u, entry_vaddr);   // e_entry
    wr32(28u, phoff);         // e_phoff
    wr32(32u, shoff);         // e_shoff
    wr16(40u, 52u);           // e_ehsize
    wr16(42u, 32u);           // e_phentsize
    wr16(44u, 1u);            // e_phnum
    wr16(46u, 40u);           // e_shentsize
    wr16(48u, 3u);            // e_shnum

    // Populate PT_LOAD phdr
    wr32(phoff + 0u, 1u);                                    // PT_LOAD
    wr32(phoff + 4u, seg_off);                               // p_offset
    wr32(phoff + 8u, entry_vaddr);                           // p_vaddr
    wr32(phoff + 12u, entry_vaddr);                          // p_paddr
    wr32(phoff + 16u, static_cast<uint32_t>(payload.size()));// p_filesz
    wr32(phoff + 20u, memsz);                                // p_memsz
    wr32(phoff + 24u, 7u);                                   // PF_R|W|X
    wr32(phoff + 28u, 16u);                                  // p_align
    return elf;
}

struct SyntheticPhdrSpec {
    uint32_t             vaddr = 0u;
    uint32_t             memsz = 0u;
    uint32_t             flags = 6u; // PF_R|W
    std::vector<uint8_t> payload{};
    uint32_t             override_filesz = 0u; // if non-zero, overrides p_filesz for truncation tests
};

std::vector<uint8_t> build_synthetic_ee_elf_multi_phdr(
    uint32_t                              entry_vaddr,
    uint32_t                              gp_val,
    const std::vector<SyntheticPhdrSpec>& specs)
{
    std::vector<uint8_t> elf(52u, 0u);
    elf[0] = 0x7Fu; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 1u; elf[5] = 1u; elf[6] = 1u;

    pad_to(elf, 16u);
    const uint32_t phoff = static_cast<uint32_t>(elf.size());
    elf.resize(elf.size() + specs.size() * 32u, 0u);

    std::vector<uint32_t> seg_offs(specs.size(), 0u);
    for (std::size_t i = 0u; i < specs.size(); ++i) {
        pad_to(elf, 16u);
        seg_offs[i] = static_cast<uint32_t>(elf.size());
        elf.insert(elf.end(), specs[i].payload.begin(), specs[i].payload.end());
    }

    pad_to(elf, 16u);
    const uint32_t reginfo_off = static_cast<uint32_t>(elf.size());
    for (int i = 0; i < 5; ++i) append_u32(elf, 0u);
    append_u32(elf, gp_val);

    pad_to(elf, 16u);
    const uint32_t shoff = static_cast<uint32_t>(elf.size());
    auto emit_shdr = [&](uint32_t type, uint32_t flags, uint32_t addr, uint32_t off, uint32_t sz) {
        append_u32(elf, 0u);
        append_u32(elf, type);
        append_u32(elf, flags);
        append_u32(elf, addr);
        append_u32(elf, off);
        append_u32(elf, sz);
        append_u32(elf, 0u);
        append_u32(elf, 0u);
        append_u32(elf, 16u);
        append_u32(elf, 0u);
    };
    emit_shdr(0u, 0u, 0u, 0u, 0u);
    emit_shdr(1u, 0x06u, entry_vaddr, seg_offs.empty() ? 0u : seg_offs[0],
              specs.empty() ? 0u : static_cast<uint32_t>(specs[0].payload.size()));
    emit_shdr(0x70000006u, 0x02u, 0u, reginfo_off, 24u);

    auto wr16 = [&](std::size_t o, uint16_t v) { std::memcpy(elf.data() + o, &v, 2u); };
    auto wr32 = [&](std::size_t o, uint32_t v) { std::memcpy(elf.data() + o, &v, 4u); };
    wr16(16u, 2u);                                        // ET_EXEC
    wr16(18u, 8u);                                        // EM_MIPS
    wr32(20u, 1u);                                        // EV_CURRENT
    wr32(24u, entry_vaddr);                               // e_entry
    wr32(28u, phoff);                                     // e_phoff
    wr32(32u, shoff);                                     // e_shoff
    wr16(40u, 52u);                                       // e_ehsize
    wr16(42u, 32u);                                       // e_phentsize
    wr16(44u, static_cast<uint16_t>(specs.size()));       // e_phnum
    wr16(46u, 40u);                                       // e_shentsize
    wr16(48u, 3u);                                        // e_shnum

    for (std::size_t i = 0u; i < specs.size(); ++i) {
        const std::size_t po = static_cast<std::size_t>(phoff) + i * 32u;
        const uint32_t filesz = (specs[i].override_filesz != 0u)
                                    ? specs[i].override_filesz
                                    : static_cast<uint32_t>(specs[i].payload.size());
        wr32(po + 0u, 1u);                 // PT_LOAD
        wr32(po + 4u, seg_offs[i]);        // p_offset
        wr32(po + 8u, specs[i].vaddr);     // p_vaddr
        wr32(po + 12u, specs[i].vaddr);    // p_paddr
        wr32(po + 16u, filesz);            // p_filesz
        wr32(po + 20u, specs[i].memsz);    // p_memsz
        wr32(po + 24u, specs[i].flags);    // p_flags
        wr32(po + 28u, 16u);               // p_align
    }
    return elf;
}

// ============================================================================
// Test 1: EeKernel set_dispatch_opaque + 10-ch DMAC MMIO + SIF Bridge + Heap
// ============================================================================
struct Test1OpaqueState {
    ps2::ee::EeKernel* kernel = nullptr;
    void* thread_opaque  = nullptr;
    void* intc_opaque    = nullptr;
    void* dmac_opaque    = nullptr;
    void* alarm_opaque   = nullptr;
    void* syscall_opaque = nullptr;
    int   intc_hits      = 0;
    int   dmac_hits      = 0;
    int   alarm_hits     = 0;
    int   syscall_hits   = 0;
};

Test1OpaqueState* g_t1 = nullptr;

void t1_default_thread(ps2::ee::EEContext&, void* opaque) {
    g_t1->thread_opaque = opaque;
    g_t1->kernel->exit_thread();
}

void t1_custom_thread(ps2::ee::EEContext& ctx, void* opaque) {
    g_t1->thread_opaque = opaque;
    // Install SetSyscall override for syscall 0x70 -> 0x00100500
    ctx.set_gpr_u32(3u, 0x74u);       // $v1 = SetSyscall
    ctx.set_gpr_u32(4u, 0x70u);       // $a0 = syscall num
    ctx.set_gpr_u32(5u, 0x00100500u); // $a1 = override handler PC
    (void)g_t1->kernel->dispatch_syscall(ctx);

    // Invoke overridden syscall 0x70
    ctx.set_gpr_u32(3u, 0x70u);
    (void)g_t1->kernel->dispatch_syscall(ctx);

    // Raise INTC cause 2 (VBlank Start) and DMAC ch 5 (SIF0)
    g_t1->kernel->raise_intc(2);
    g_t1->kernel->raise_dmac_irq(5);

    // Schedule HSync alarm for 1 tick and spin cycles so alarm fires
    (void)g_t1->kernel->set_alarm(1u, 0x00100400u, 0x1234u, 0u);
    for (int i = 0; i < 64 && g_t1->alarm_hits == 0; ++i) {
        (void)g_t1->kernel->consume_cycles(2000u, 0x00100100u);
    }
    g_t1->kernel->exit_thread();
}

void t1_intc_handler(ps2::ee::EEContext& ctx, void* opaque) {
    g_t1->intc_opaque = opaque;
    ++g_t1->intc_hits;
    ctx.set_gpr_u32(2u, 0u);
}

void t1_dmac_handler(ps2::ee::EEContext& ctx, void* opaque) {
    g_t1->dmac_opaque = opaque;
    ++g_t1->dmac_hits;
    ctx.set_gpr_u32(2u, 0u);
}

void t1_alarm_handler(ps2::ee::EEContext&, void* opaque) {
    g_t1->alarm_opaque = opaque;
    ++g_t1->alarm_hits;
}

void t1_syscall_override(ps2::ee::EEContext& ctx, void* opaque) {
    g_t1->syscall_opaque = opaque;
    ++g_t1->syscall_hits;
    ctx.set_gpr_u32(2u, 0x4242u);
}

void test_ee_kernel_dispatch_opaque_dmac10ch_and_sif_bridge() {
    std::cout << "[Test 1] EeKernel set_dispatch_opaque + 10-ch DMAC MMIO + SIF Bridge + 26.125 MiB Heap...\n";

    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    ps2::ee::FlatFnTable fn_table;
    ps2::ee::EeKernel kernel(arena, fn_table);
    kernel.reset();
    kernel.attach_mmio_handlers();

    Test1OpaqueState st{};
    st.kernel = &kernel;
    g_t1      = &st;

    // 1. Default dispatch_opaque() == &kernel when unset
    CHECK_EQ(kernel.dispatch_opaque(), static_cast<void*>(&kernel));
    fn_table.register_fn(0x00100000u, &t1_default_thread);
    ps2::ee::EeGuestThreadParam tp{};
    tp.func             = 0x00100000u;
    tp.stack            = 0x01FE0000u;
    tp.stack_size       = 0x10000;
    tp.initial_priority = 16;
    const int32_t tid0 = kernel.create_thread(tp);
    CHECK_TRUE(tid0 > 0);
    CHECK_EQ(kernel.start_thread(tid0, 0u), 0);
    (void)kernel.run_until_idle(200000u);
    CHECK_EQ(st.thread_opaque, static_cast<void*>(&kernel));

    // 2. Custom dispatch_opaque reaches ALL 5 dispatch sites (thread, INTC, DMAC, alarm, SetSyscall)
    int custom_sentinel = 0x7777;
    kernel.reset();
    kernel.attach_mmio_handlers();
    kernel.set_dispatch_opaque(&custom_sentinel);
    CHECK_EQ(kernel.dispatch_opaque(), static_cast<void*>(&custom_sentinel));

    fn_table.register_fn(0x00100100u, &t1_custom_thread);
    fn_table.register_fn(0x00100200u, &t1_intc_handler);
    fn_table.register_fn(0x00100300u, &t1_dmac_handler);
    fn_table.register_fn(0x00100400u, &t1_alarm_handler);
    fn_table.register_fn(0x00100500u, &t1_syscall_override);

    CHECK_TRUE(kernel.add_intc_handler(2, 0x00100200u, 0, 0u, 0u) >= 0);
    (void)kernel.enable_intc(2);
    CHECK_TRUE(kernel.add_dmac_handler(5, 0x00100300u, 0, 0u, 0u) >= 0);
    (void)kernel.enable_dmac(5);
    CHECK_TRUE(kernel.has_dmac_handler(5));

    tp.func = 0x00100100u;
    const int32_t tid1 = kernel.create_thread(tp);
    CHECK_TRUE(tid1 > 0);
    CHECK_EQ(kernel.start_thread(tid1, 0u), 0);
    (void)kernel.run_until_idle(500000u);

    CHECK_EQ(st.thread_opaque, static_cast<void*>(&custom_sentinel));
    CHECK_EQ(st.intc_hits, 1);
    CHECK_EQ(st.intc_opaque, static_cast<void*>(&custom_sentinel));
    CHECK_EQ(st.dmac_hits, 1);
    CHECK_EQ(st.dmac_opaque, static_cast<void*>(&custom_sentinel));
    CHECK_EQ(st.alarm_hits, 1);
    CHECK_EQ(st.alarm_opaque, static_cast<void*>(&custom_sentinel));
    CHECK_EQ(st.syscall_hits, 1);
    CHECK_EQ(st.syscall_opaque, static_cast<void*>(&custom_sentinel));

    // 3. All 10 Sony EE DMAC channel MMIO bases + global regs + D_ENABLER/W + IPU/GIF/VIF status
    static constexpr std::array<uint32_t, 10u> kChanBases = {
        0x10008000u, 0x10009000u, 0x1000A000u, 0x1000B000u, 0x1000B400u,
        0x1000C000u, 0x1000C400u, 0x1000C800u, 0x1000D000u, 0x1000D400u
    };
    for (uint32_t c = 0u; c < 10u; ++c) {
        const uint32_t base = kChanBases[c];
        arena.mmio().write32(base + 0x10u, 0x00200000u + c * 0x1000u); // MADR
        arena.mmio().write32(base + 0x20u, 16u + c);                   // QWC
        arena.mmio().write32(base + 0x30u, 0x00300000u + c * 0x100u);  // TADR
        arena.mmio().write32(base + 0x40u, 0x00400000u + c * 0x10u);   // ASR0
        arena.mmio().write32(base + 0x50u, 0x00500000u + c * 0x10u);   // ASR1
        arena.mmio().write32(base + 0x80u, (c * 0x40u) & 0x3FF0u);     // SADR

        CHECK_EQ(arena.mmio().read32(base + 0x10u), 0x00200000u + c * 0x1000u);
        CHECK_EQ(arena.mmio().read32(base + 0x20u), 16u + c);
        CHECK_EQ(arena.mmio().read32(base + 0x30u), 0x00300000u + c * 0x100u);
        CHECK_EQ(arena.mmio().read32(base + 0x40u), 0x00400000u + c * 0x10u);
        CHECK_EQ(arena.mmio().read32(base + 0x50u), 0x00500000u + c * 0x10u);
        CHECK_EQ(arena.mmio().read32(base + 0x80u), (c * 0x40u) & 0x3FF0u);

        const auto& regs = kernel.dmac_channel(static_cast<ps2::ee::DmaChannelId>(c));
        CHECK_EQ(regs.madr, 0x00200000u + c * 0x1000u);
        CHECK_EQ(regs.qwc, 16u + c);
    }

    // Global DMAC registers + D_ENABLER/D_ENABLEW + IPU/GIF/VIF ready status
    arena.mmio().write32(0x1000E000u, 0x00000001u); // D_CTRL
    arena.mmio().write32(0x1000E020u, 0x000003FFu); // D_PCR
    arena.mmio().write32(0x1000E030u, 0x00040008u); // D_SQWC
    arena.mmio().write32(0x1000E040u, 0x0000FFF0u); // D_RBSR
    arena.mmio().write32(0x1000E050u, 0x00800000u); // D_RBOR
    arena.mmio().write32(0x1000E060u, 0x00800040u); // D_STADR
    CHECK_EQ(arena.mmio().read32(0x1000E000u), 0x00000001u);
    CHECK_EQ(arena.mmio().read32(0x1000E020u), 0x000003FFu);
    CHECK_EQ(arena.mmio().read32(0x1000E030u), 0x00040008u);
    CHECK_EQ(arena.mmio().read32(0x1000E040u), 0x0000FFF0u);
    CHECK_EQ(arena.mmio().read32(0x1000E050u), 0x00800000u);
    CHECK_EQ(arena.mmio().read32(0x1000E060u), 0x00800040u);

    CHECK_EQ(arena.mmio().read32(0x1000F520u), 0x1201u); // D_ENABLER default
    arena.mmio().write32(0x1000F590u, 0x00011201u);      // D_ENABLEW
    CHECK_EQ(arena.mmio().read32(0x1000F520u), 0x00011201u);
    CHECK_EQ(arena.mmio().read32(0x10002010u), 0u); // IPU_CTRL idle
    CHECK_EQ(arena.mmio().read32(0x10003020u), 0u); // GIF_STAT idle
    CHECK_EQ(arena.mmio().read32(0x10003800u), 0u); // VIF0_STAT idle
    CHECK_EQ(arena.mmio().read32(0x10003C00u), 0u); // VIF1_STAT idle

    // 4. DmacStartCallbacks firing on CHCR.STR=1 + clearing STR/QWC + raising D_STAT
    struct DmacCapture {
        int                   calls = 0;
        ps2::ee::DmaChannelId ch    = ps2::ee::DmaChannelId::VIF0;
        uint32_t              qwc   = 0u;
    } dcap{};
    kernel.set_dmac_start_callbacks(ps2::ee::EeKernel::DmacStartCallbacks{
        &dcap,
        [](void* u, ps2::ee::EeKernel&, ps2::ee::DmaChannelId ch, ps2::ee::DmaChannelRegs& regs) -> bool {
            auto* c = static_cast<DmacCapture*>(u);
            ++c->calls;
            c->ch  = ch;
            c->qwc = regs.qwc;
            return true;
        }
    });
    arena.mmio().write32(0x10009020u, 24u);    // VIF1 QWC = 24
    arena.mmio().write32(0x10009000u, 0x101u); // VIF1 CHCR STR=1
    CHECK_EQ(dcap.calls, 1);
    CHECK_EQ(dcap.ch, ps2::ee::DmaChannelId::VIF1);
    CHECK_EQ(dcap.qwc, 24u);
    CHECK_EQ(arena.mmio().read32(0x10009000u) & 0x100u, 0u); // STR cleared
    CHECK_EQ(arena.mmio().read32(0x10009020u), 0u);          // QWC cleared
    CHECK_TRUE((arena.mmio().read32(0x1000E010u) & (1u << 1u)) != 0u); // D_STAT CIS1 set
    arena.mmio().write32(0x1000E010u, 1u << 1u);             // W1C clears CIS1
    CHECK_EQ(arena.mmio().read32(0x1000E010u) & (1u << 1u), 0u);

    // 5. SifBridgeCallbacks on SifSetDma / SifSetReg / SifGetReg (both normal and negative i* syscalls)
    struct SifCapture {
        int      dma_calls = 0;
        int      set_calls = 0;
        int      get_calls = 0;
        uint32_t last_sdd  = 0u;
        uint32_t last_cnt  = 0u;
        bool     last_irq  = false;
        uint32_t last_reg  = 0u;
        uint32_t last_val  = 0u;
    } scap{};
    kernel.set_sif_bridge_callbacks(ps2::ee::EeKernel::SifBridgeCallbacks{
        &scap,
        [](void* u, ps2::ee::EeKernel&, ps2::ee::EEContext&, uint32_t sdd, uint32_t cnt, bool irq) -> int32_t {
            auto* s = static_cast<SifCapture*>(u);
            ++s->dma_calls;
            s->last_sdd = sdd;
            s->last_cnt = cnt;
            s->last_irq = irq;
            return 77;
        },
        [](void* u, uint32_t reg, uint32_t val) -> int32_t {
            auto* s = static_cast<SifCapture*>(u);
            ++s->set_calls;
            s->last_reg = reg;
            s->last_val = val;
            return 1;
        },
        [](void* u, uint32_t reg) -> uint32_t {
            auto* s = static_cast<SifCapture*>(u);
            ++s->get_calls;
            s->last_reg = reg;
            return 0x00070000u;
        }
    });

    ps2::ee::EEContext sctx{};
    sctx.init(arena.rdram_ptr(), ps2::ee::kFastMemRdramBytes);
    sctx.bind_fastmem(arena.base());

    sctx.set_gpr_u32(4u, 0x00220000u);
    sctx.set_gpr_u32(5u, 2u);
    CHECK_EQ(kernel.dispatch_syscall(0x77, sctx), 77);
    CHECK_EQ(scap.dma_calls, 1);
    CHECK_EQ(scap.last_sdd, 0x00220000u);
    CHECK_EQ(scap.last_cnt, 2u);
    CHECK_TRUE(!scap.last_irq);

    CHECK_EQ(kernel.dispatch_syscall(-0x77, sctx), 77);
    CHECK_EQ(scap.dma_calls, 2);
    CHECK_TRUE(scap.last_irq);

    sctx.set_gpr_u32(4u, 0x80000000u);
    sctx.set_gpr_u32(5u, 0x00330000u);
    CHECK_EQ(kernel.dispatch_syscall(0x79, sctx), 1);
    CHECK_EQ(kernel.dispatch_syscall(-0x79, sctx), 1);
    CHECK_EQ(scap.set_calls, 2);
    CHECK_EQ(scap.last_val, 0x00330000u);

    sctx.set_gpr_u32(4u, 0x80000003u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, sctx)), 0x00070000u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(-0x7A, sctx)), 0x00070000u);
    CHECK_EQ(scap.get_calls, 2);

    // 6. Full guest heap up to 0x01FE0000u (fits Busin 0 26.125 MiB = 0x01A20000 without 24.75 MiB clamp)
    const uint32_t heap_end = kernel.setup_heap(0x00580000u, -1);
    CHECK_EQ(heap_end, ps2::ee::EeKernel::kMaxGuestHeapEnd);
    CHECK_EQ(kernel.end_of_heap(), 0x01FE0000u);
    const uint32_t big_blk = kernel.alloc_heap_bytes(0x01A20000u, 64u); // 26.125 MiB Busin 0 heap!
    CHECK_TRUE(big_blk >= 0x00580000u);
    CHECK_EQ(big_blk & 63u, 0u);
    CHECK_TRUE(big_blk + 0x01A20000u <= 0x01FE0000u);
    CHECK_EQ(kernel.alloc_heap_bytes(0x01000000u, 64u), 0u); // OOM cleanly returns 0

    g_t1 = nullptr;
    std::cout << "[INFO] Test 1 passed: EeKernel dispatch_opaque (5/5 sites), 10-ch DMAC, SIF bridge & 26.125 MiB heap\n";
}

// ============================================================================
// Test 2: IrxLoader FNV-1a Hash + IOP Module Code Hooks + Spu2Avx2 4-Bus Routing
// ============================================================================
void test_irx_fnv1a_iop_code_hooks_and_spu2_buses() {
    std::cout << "[Test 2] IrxLoader FNV-1a + IopSubsystem Code Hooks (Interp & TieredX64) + Spu2Avx2 4-Bus Routing...\n";

    const HookableIrxSpec spec = build_hookable_loop_irx();
    const uint64_t expected_hash = ps2::iop::IrxLoader::compute_fnv1a_64(spec.elf_bytes.data(), spec.elf_bytes.size());
    CHECK_TRUE(expected_hash != 0u);

    // Verify deterministic hook firing & PC redirection in BOTH ForceInterpreter and TieredX64 modes
    for (const ps2::iop::JitMode mode : {ps2::iop::JitMode::ForceInterpreter, ps2::iop::JitMode::TieredX64}) {
        ps2::iop::IopSubsystem iop;
        iop.reset();
        iop.jit().set_mode(mode);

        std::vector<uint8_t> ee_ram(4u * 1024u * 1024u, 0u);
        iop.bind_ee_rdram(ee_ram.data(), ee_ram.size());

        // Pre-load hook at module_start (proves hooks bind BEFORE module_start executes!)
        int start_hook_hits = 0;
        uint64_t seen_hash  = 0u;
        iop.add_code_hook(expected_hash, spec.start_off, [&](ps2::iop::IopCodeHookContext& hctx) {
            ++start_hook_hits;
            seen_hash = hctx.module_hash;
        });

        const auto load_res = iop.load_irx_memory(spec.elf_bytes.data(), spec.elf_bytes.size(), {}, true);
        CHECK_TRUE(load_res.ok);
        CHECK_EQ(load_res.module.fnv1a_hash, expected_hash);
        CHECK_EQ(start_hook_hits, 1);
        CHECK_EQ(seen_hash, expected_hash);

        // Post-load retroactive hooks: loop body counter + helper PC redirect override
        int loop_hook_hits   = 0;
        int helper_hook_hits = 0;
        iop.add_code_hook(expected_hash, spec.loop_body_off, [&](ps2::iop::IopCodeHookContext& hctx) {
            CHECK_TRUE(hctx.iop == &iop);
            CHECK_TRUE(hctx.gpr != nullptr);
            ++loop_hook_hits;
        });
        iop.add_code_hook(expected_hash, spec.helper_off, [&](ps2::iop::IopCodeHookContext& hctx) {
            ++helper_hook_hits;
            hctx.gpr[2] = 0xBEEFCAFEu;   // $v0 override
            hctx.pc     = hctx.gpr[31];  // Redirect directly to $ra (skip original ORI 0x1111)
        });

        // Execute RPC 20 times (20 * 32 = 640 loop iterations >> TieredX64 hot threshold!)
        for (int iter = 0; iter < 20; ++iter) {
            ps2::iop::SifRpcRequest req{};
            req.request_id   = static_cast<uint64_t>(iter + 1);
            req.service_id   = spec.sid;
            req.rpc_func_no  = 1u;
            req.ee_send_addr = 0x00010000u;
            req.send_size    = 16u;
            req.ee_recv_addr = 0x00011000u;
            req.recv_size    = 16u;
            const auto comp = iop.dispatch_sif_rpc(req);
            CHECK_EQ(comp.status_code, 0);

            uint32_t out0 = 0u, out1 = 0u;
            std::memcpy(&out0, ee_ram.data() + 0x00011000u, 4u);
            std::memcpy(&out1, ee_ram.data() + 0x00011004u, 4u);
            CHECK_EQ(out0, 32u);
            CHECK_EQ(out1, 0xBEEFCAFEu);
        }

        CHECK_EQ(loop_hook_hits, 20 * 32);
        CHECK_EQ(helper_hook_hits, 20);
    }

    // Verify Spu2Avx2 4-Bus Routing, Per-Bus Gain, Master Scaling, Sample Counters & PS2S v1.1 Roundtrip
    auto calc_rms = [](const std::vector<float>& lr) -> float {
        double sum = 0.0;
        for (float s : lr) sum += static_cast<double>(s) * static_cast<double>(s);
        return static_cast<float>(std::sqrt(sum / static_cast<double>(std::max<std::size_t>(lr.size(), 1u))));
    };

    auto setup_dual_voice_spu2 = [](ps2::iop::IopSubsystem& iop) {
        iop.reset();
        auto& spu = iop.spu2();
        write_sine_adpcm_loop(spu, 0x001000u, 16u, 4.0, 20000.0);
        write_sine_adpcm_loop(spu, 0x002000u, 16u, 7.0, 20000.0);

        for (uint32_t v = 0u; v < 2u; ++v) {
            spu.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVoll, 0u, v), 0x3FFFu);
            spu.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpVolr, 0u, v), 0x3FFFu);
            spu.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, v), 0x1000u);
            spu.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr1, 0u, v), 0x000Fu);
            spu.sd_set_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpAdsr2, 0u, v), 0x0000u);
            spu.sd_set_addr(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVaSsa, 0u, v), (v == 0u) ? 0x001000u : 0x002000u);
        }
        spu.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPMvoll, 0u), 0x3FFFu);
        spu.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPMvolr, 0u), 0x3FFFu);
        spu.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPMvoll, 1u), 0x3FFFu);
        spu.sd_set_param(ps2::iop::sd::make_core_entry(ps2::iop::sd::kPMvolr, 1u), 0x3FFFu);
        spu.sd_set_switch(ps2::iop::sd::make_core_entry(ps2::iop::sd::kSKon, 0u), 0x00000003u); // Voice 0 + Voice 1

        iop.set_voice_bus(0u, 0u, ps2::iop::Spu2AudioBus::Music);
        iop.set_voice_bus(0u, 1u, ps2::iop::Spu2AudioBus::Effects);
        iop.set_input_bus(1u, ps2::iop::Spu2AudioBus::Voice);
    };

    ps2::iop::IopSubsystem iop_full;
    setup_dual_voice_spu2(iop_full);
    CHECK_EQ(iop_full.voice_bus(0u, 0u), ps2::iop::Spu2AudioBus::Music);
    CHECK_EQ(iop_full.voice_bus(0u, 1u), ps2::iop::Spu2AudioBus::Effects);

    // Feed Core 1 ADMA on Voice bus
    std::vector<int16_t> adma_pcm(800u * 2u, 0);
    for (std::size_t i = 0u; i < 800u; ++i) {
        const int16_t s = static_cast<int16_t>(std::round(std::sin(static_cast<double>(i) * 0.12) * 12000.0));
        adma_pcm[i * 2u + 0u] = s;
        adma_pcm[i * 2u + 1u] = s;
    }
    iop_full.spu2().push_adma_pcm(1u, adma_pcm.data(), 800u);

    std::vector<float> buf_all(800u * 2u, 0.0f);
    iop_full.spu2().mix_stereo_frames(800u, nullptr, buf_all.data());
    const float rms_all = calc_rms(buf_all);
    CHECK_TRUE(rms_all > 0.05f);
    CHECK_EQ(iop_full.bus_samples(ps2::iop::Spu2AudioBus::Music), 800u);
    CHECK_EQ(iop_full.bus_samples(ps2::iop::Spu2AudioBus::Effects), 800u);
    CHECK_EQ(iop_full.bus_samples(ps2::iop::Spu2AudioBus::Voice), 800u);
    CHECK_EQ(iop_full.bus_samples(ps2::iop::Spu2AudioBus::Master), 800u);

    // Mute Music -> Effects still audible; mute both -> total silence
    iop_full.set_bus_gain(ps2::iop::Spu2AudioBus::Music, 0.0f);
    std::vector<float> buf_sfx_only(800u * 2u, 0.0f);
    iop_full.spu2().mix_stereo_frames(800u, nullptr, buf_sfx_only.data());
    CHECK_TRUE(calc_rms(buf_sfx_only) > 0.01f);

    iop_full.set_bus_gain(ps2::iop::Spu2AudioBus::Effects, 0.0f);
    std::vector<float> buf_muted(800u * 2u, 0.0f);
    iop_full.spu2().mix_stereo_frames(800u, nullptr, buf_muted.data());
    CHECK_TRUE(calc_rms(buf_muted) < 1e-6f);

    // Master 0.5x scaling check on identical fresh instances
    ps2::iop::IopSubsystem iop_m1, iop_m2;
    setup_dual_voice_spu2(iop_m1);
    setup_dual_voice_spu2(iop_m2);
    iop_m2.set_bus_gain(ps2::iop::Spu2AudioBus::Master, 0.5f);
    std::vector<float> out_m1(800u * 2u, 0.0f), out_m2(800u * 2u, 0.0f);
    iop_m1.spu2().mix_stereo_frames(800u, nullptr, out_m1.data());
    iop_m2.spu2().mix_stereo_frames(800u, nullptr, out_m2.data());
    const float rms_m1 = calc_rms(out_m1);
    const float rms_m2 = calc_rms(out_m2);
    CHECK_TRUE(rms_m1 > 0.05f);
    CHECK_TRUE(std::fabs(rms_m2 - rms_m1 * 0.5f) < 1e-4f);

    // PS2S v1.1 IOPM + SPU2 serialization roundtrip preserves fnv1a_hash & 4-bus routing
    CHECK_TRUE(iop_m2.load_irx_memory(spec.elf_bytes.data(), spec.elf_bytes.size(), {}, true).ok);
    std::vector<uint8_t> iopm_blob{}, spu2_blob{};
    iop_m2.serialize_iopm_chunk(iopm_blob);
    iop_m2.serialize_spu2_chunk(spu2_blob);

    ps2::iop::IopSubsystem iop_restored;
    iop_restored.reset();
    CHECK_TRUE(iop_restored.deserialize_iopm_chunk(iopm_blob.data(), iopm_blob.size()));
    CHECK_TRUE(iop_restored.deserialize_spu2_chunk(spu2_blob.data(), spu2_blob.size()));
    CHECK_EQ(iop_restored.loaded_modules().size(), 1u);
    CHECK_EQ(iop_restored.loaded_modules()[0].fnv1a_hash, expected_hash);
    CHECK_EQ(iop_restored.voice_bus(0u, 0u), ps2::iop::Spu2AudioBus::Music);
    CHECK_EQ(iop_restored.voice_bus(0u, 1u), ps2::iop::Spu2AudioBus::Effects);
    CHECK_TRUE(std::fabs(iop_restored.bus_gain(ps2::iop::Spu2AudioBus::Master) - 0.5f) < 1e-6f);
    CHECK_EQ(iop_restored.bus_samples(ps2::iop::Spu2AudioBus::Music), 800u);

    std::cout << "[INFO] Test 2 passed: IRX FNV-1a, Interpreter/TieredX64 code hooks + PC redirect & SPU2 4-bus routing\n";
}

// ============================================================================
// Test 3: Ps2VmRuntime ELF Loader, Standalone Overlay VFS & Sony SIFRPC End-to-End
// ============================================================================
struct Test3State {
    ps2::host::Ps2VmRuntime* vm = nullptr;
    int  ch5_irq_count          = 0;
    bool root_ran               = false;
    bool all_rpcs_ok            = false;
};

Test3State* g_t3 = nullptr;

constexpr uint32_t kT3SifCmdBuf = 0x00200000u;

// Emulates Sony libsifrpc `_sceSifCmdIntrHdlr` + `_request_end` on DMAC CH5 (SIF0)
void t3_guest_sif0_ch5_handler(ps2::ee::EEContext& ctx, void* opaque) {
    auto* vm = ps2::host::Ps2VmRuntime::from_runtime_opaque(opaque);
    CHECK_TRUE(vm == g_t3->vm);

    // Read SifRpcRendPkt from kT3SifCmdBuf (Sony libsifcmd returns immediately when psize == 0)
    uint8_t* const rdram = vm->arena().rdram_ptr();
    if (rdram[kT3SifCmdBuf] == 0u) {
        ctx.set_gpr_u32(2u, 0u);
        return;
    }
    ++g_t3->ch5_irq_count;

    uint32_t cid = 0u, client_cd = 0u, orig_cid = 0u, server = 0u, buff = 0u;
    std::memcpy(&cid, rdram + kT3SifCmdBuf + 0x08u, 4u);
    std::memcpy(&client_cd, rdram + kT3SifCmdBuf + 0x1Cu, 4u);
    std::memcpy(&orig_cid, rdram + kT3SifCmdBuf + 0x20u, 4u);
    std::memcpy(&server, rdram + kT3SifCmdBuf + 0x24u, 4u);
    std::memcpy(&buff, rdram + kT3SifCmdBuf + 0x28u, 4u);

    // Sony _sceSifCmdIntrHdlr zeroes cmd_buf[0] before calling iSifSetDChain (-0x78)
    const uint32_t zero_psize = 0u;
    std::memcpy(rdram + kT3SifCmdBuf, &zero_psize, 4u);
    CHECK_EQ(vm->kernel().dispatch_syscall(-0x78, ctx), 0);

    if (cid == 0x80000008u && client_cd != 0u) { // SIF_CMDC_REND
        const uint32_t cd_phys = client_cd & 0x01FFFFFFu;
        const uint32_t zero    = 0u;
        std::memcpy(rdram + cd_phys + 0x00u, &zero, 4u);
        if (orig_cid == 0x80000009u) { // BIND
            std::memcpy(rdram + cd_phys + 0x14u, &buff, 4u);
            std::memcpy(rdram + cd_phys + 0x24u, &server, 4u);
        }
        int32_t sema_id = 0;
        std::memcpy(&sema_id, rdram + cd_phys + 0x08u, 4u);
        if (sema_id > 0) {
            (void)vm->kernel().signal_sema(sema_id, true);
        }
    }
    ctx.set_gpr_u32(2u, 0u);
}

void t3_guest_root(ps2::ee::EEContext& ctx, void* opaque) {
    auto* vm = ps2::host::Ps2VmRuntime::from_runtime_opaque(opaque);
    CHECK_TRUE(vm == g_t3->vm);
    g_t3->root_ran = true;

    auto& kernel = vm->kernel();
    uint8_t* const base = vm->arena().base();

    auto wr32 = [&](uint32_t addr, uint32_t v) { std::memcpy(base + addr, &v, 4u); };
    auto rd32 = [&](uint32_t addr) -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, base + addr, 4u);
        return v;
    };

    // 1. Commercial Sony sceSifInitCmd cold-boot handshake + FastMem MMIO trap + IRQ syscalls
    // Cold boot: SifGetReg(0x80000000) == 0u so sceSifInitCmd takes cold-init branch
    ctx.set_gpr_u32(4u, 0x80000000u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx)), 0u);

    // Hardware SIF_REG_SMFLAG (1-based reg 4), SBUS MMIO 0x1000F230, and FastMem hardware MMIO trap
    ctx.set_gpr_u32(4u, 4u);
    const uint32_t smflag_reg4 = static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx));
    CHECK_TRUE((smflag_reg4 & 0x00020000u) != 0u);
    CHECK_TRUE((vm->arena().mmio().read32(0x1000F230u) & 0x00020000u) != 0u);
    const uint64_t traps_before = vm->arena().veh_mmio_trap_count();
    CHECK_TRUE((ps2::ee::fastmem_read<uint32_t>(base, 0x1000F230u) & 0x00020000u) != 0u);
    CHECK_TRUE(vm->arena().veh_mmio_trap_count() > traps_before);

    // Compatibility 0x80000003 boot-ready flags + W1S (reg 3) / W1C (reg 4) / upper sysreg 0x8000001F
    ctx.set_gpr_u32(4u, 0x80000003u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx)) & 0x00070000u, 0x00070000u);
    ctx.set_gpr_u32(4u, 3u);
    ctx.set_gpr_u32(5u, 0x00010000u);
    CHECK_EQ(kernel.dispatch_syscall(0x79, ctx), 1);
    ctx.set_gpr_u32(4u, 3u);
    ctx.set_gpr_u32(5u, 0x00020000u);
    CHECK_EQ(kernel.dispatch_syscall(0x79, ctx), 1);
    ctx.set_gpr_u32(4u, 3u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx)) & 0x00030000u, 0x00030000u);
    ctx.set_gpr_u32(4u, 4u);
    ctx.set_gpr_u32(5u, 0xFFFFFFFFu); // W1C attempt must preserve kSifBootReadyFlags
    CHECK_EQ(kernel.dispatch_syscall(0x79, ctx), 1);
    ctx.set_gpr_u32(4u, 4u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx)) & 0x00070000u, 0x00070000u);
    ctx.set_gpr_u32(4u, 0x8000001Fu);
    ctx.set_gpr_u32(5u, 0xCAFEBABEu);
    CHECK_EQ(kernel.dispatch_syscall(0x79, ctx), 1);
    ctx.set_gpr_u32(4u, 0x8000001Fu);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx)), 0xCAFEBABEu);

    // Read SIF_REG_SUBADDR (reg 2 == 0x001F0000u) and store to SIF_SYSREG_SUBADDR (0x80000000u)
    ctx.set_gpr_u32(4u, 2u);
    const uint32_t subaddr = static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx));
    CHECK_EQ(subaddr, 0x001F0000u);
    ctx.set_gpr_u32(4u, 0x80000000u);
    ctx.set_gpr_u32(5u, subaddr);
    CHECK_EQ(kernel.dispatch_syscall(0x79, ctx), 1);

    // Negative IRQ-mode syscalls: iSifSetDChain (-0x78), iSifWriteBackDCache (-0x80), iSetVSyncFlag (-0x73)
    CHECK_EQ(kernel.dispatch_syscall(-0x78, ctx), 0);
    CHECK_EQ(kernel.dispatch_syscall(-0x80, ctx), 0);
    ctx.set_gpr_u32(4u, 0u);
    ctx.set_gpr_u32(5u, 0u);
    CHECK_EQ(kernel.dispatch_syscall(-0x73, ctx), 0);

    // 2. Register uncached EE SIF cmd buffer via SIF_CMDC_INIT_CMD (0x80000002) & install DMAC CH5 handler
    CHECK_TRUE(kernel.add_dmac_handler(5, 0x00100080u, 0, 0u, 0u) >= 0);
    (void)kernel.enable_dmac(5);

    constexpr uint32_t kPktScratch  = 0x00210000u;
    constexpr uint32_t kDescScratch = 0x00211000u;
    constexpr uint32_t kCdAddr      = 0x00212000u;
    constexpr uint32_t kSendBuf     = 0x00214000u;
    constexpr uint32_t kRecvBuf     = 0x00216000u;
    constexpr uint32_t kUncached    = 0x20000000u;

    std::memset(base + kPktScratch, 0, 64u);
    wr32(kPktScratch + 0x00u, 20u);
    wr32(kPktScratch + 0x08u, 0x80000002u); // SIF_CMDC_INIT_CMD
    wr32(kPktScratch + 0x10u, kT3SifCmdBuf | kUncached);

    ps2::ee::EeSifDmaTransfer d0{kPktScratch | kUncached, subaddr, 20u, 0u};
    std::memcpy(base + kDescScratch, &d0, sizeof(d0));
    ctx.set_gpr_u32(4u, kDescScratch | kUncached);
    ctx.set_gpr_u32(5u, 1u);
    (void)kernel.dispatch_syscall(0x77, ctx);

    // SIF_CMDC_INIT_CMD must NOT clobber SifGetReg(0x80000000) (SUBADDR == 0x001F0000u)
    ctx.set_gpr_u32(4u, 0x80000000u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx)), 0x001F0000u);
    ctx.set_gpr_u32(4u, 1u);
    CHECK_EQ(static_cast<uint32_t>(kernel.dispatch_syscall(0x7A, ctx)), kT3SifCmdBuf | kUncached);

    // Create completion semaphore for Sony SifRpcClientData_t via 0x30xxxxxx uncached-accelerated
    // kernel struct pointers (verifies canonical RDRAM masking in read_guest_struct/write_guest_struct).
    constexpr uint32_t kUncachedAccel = 0x30000000u;
    constexpr uint32_t kSemaParamAddr = 0x00218000u;
    constexpr uint32_t kSemaStatAddr  = 0x00218040u;
    ps2::ee::EeGuestSemaParam sp{};
    sp.init_count = 0;
    sp.max_count  = 16;
    std::memcpy(base + kSemaParamAddr, &sp, sizeof(sp));
    ctx.set_gpr_u32(4u, kSemaParamAddr | kUncachedAccel);
    const int32_t rpc_sema = kernel.dispatch_syscall(0x40, ctx); // CreateSema
    CHECK_TRUE(rpc_sema > 0);
    std::memset(base + kSemaStatAddr, 0, sizeof(ps2::ee::EeGuestSemaParam));
    ctx.set_gpr_u32(4u, static_cast<uint32_t>(rpc_sema));
    ctx.set_gpr_u32(5u, kSemaStatAddr | kUncachedAccel);
    CHECK_EQ(kernel.dispatch_syscall(0x47, ctx), rpc_sema); // ReferSemaStatus
    ps2::ee::EeGuestSemaParam st_out{};
    std::memcpy(&st_out, base + kSemaStatAddr, sizeof(st_out));
    CHECK_EQ(st_out.max_count, 16);
    // Out-of-range 0x32xxxxxx (> 32 MiB RDRAM) must be rejected cleanly
    ctx.set_gpr_u32(4u, static_cast<uint32_t>(rpc_sema));
    ctx.set_gpr_u32(5u, 0x32000000u);
    CHECK_EQ(kernel.dispatch_syscall(0x47, ctx), ps2::ee::KE_ERROR);

    auto sif_bind = [&](uint32_t sid) -> uint32_t {
        std::memset(base + kCdAddr, 0, 0x28u);
        wr32(kCdAddr + 0x00u, 0xDEADBEEFu); // non-zero pending pkt_addr
        wr32(kCdAddr + 0x08u, static_cast<uint32_t>(rpc_sema));

        std::memset(base + kPktScratch, 0, 0x40u);
        wr32(kPktScratch + 0x00u, 0x24u);
        wr32(kPktScratch + 0x08u, 0x80000009u); // SIF_CMDC_BIND_RPC
        wr32(kPktScratch + 0x1Cu, kCdAddr | kUncached);
        wr32(kPktScratch + 0x20u, sid);

        ps2::ee::EeSifDmaTransfer td{kPktScratch | kUncached, subaddr, 0x24u, 0u};
        std::memcpy(base + kDescScratch, &td, sizeof(td));
        ctx.set_gpr_u32(4u, kDescScratch | kUncached);
        ctx.set_gpr_u32(5u, 1u);
        (void)kernel.dispatch_syscall(0x77, ctx);
        CHECK_EQ(kernel.wait_sema(rpc_sema), 0);
        return rd32(kCdAddr + 0x24u);
    };

    auto sif_call = [&](uint32_t server_h, uint32_t fno, uint32_t send_sz, uint32_t recv_sz,
                        uint32_t buf_seg = kUncached) {
        wr32(kCdAddr + 0x00u, 0xDEADBEEFu);
        wr32(kCdAddr + 0x08u, static_cast<uint32_t>(rpc_sema));

        std::memset(base + kPktScratch, 0, 0x40u);
        wr32(kPktScratch + 0x00u, 0x38u);
        wr32(kPktScratch + 0x04u, 0x001F8000u); // hdr.dest (IOP buf)
        wr32(kPktScratch + 0x08u, 0x8000000Au); // SIF_CMDC_CALL_RPC
        wr32(kPktScratch + 0x1Cu, kCdAddr | buf_seg);
        wr32(kPktScratch + 0x20u, fno);
        wr32(kPktScratch + 0x24u, send_sz);
        wr32(kPktScratch + 0x28u, kRecvBuf | buf_seg);
        wr32(kPktScratch + 0x2Cu, recv_sz);
        wr32(kPktScratch + 0x34u, server_h);

        ps2::ee::EeSifDmaTransfer tds[2]{};
        uint32_t cnt = 0u;
        if (send_sz > 0u) {
            tds[cnt++] = ps2::ee::EeSifDmaTransfer{kSendBuf | buf_seg, 0x001F8000u, send_sz, 0u};
        }
        tds[cnt++] = ps2::ee::EeSifDmaTransfer{kPktScratch | buf_seg, subaddr, 0x38u, 0u};
        std::memcpy(base + kDescScratch, tds, cnt * sizeof(ps2::ee::EeSifDmaTransfer));
        ctx.set_gpr_u32(4u, kDescScratch | buf_seg);
        ctx.set_gpr_u32(5u, cnt);
        (void)kernel.dispatch_syscall(0x77, ctx);
        CHECK_EQ(kernel.wait_sema(rpc_sema), 0);
    };

    // 3. LOADFILE (0x80000006): LF_F_GET_VERSION (0xFF), BIOS HLE module short-circuit, and cdrom0:\CUSTOM.IRX;1!
    const uint32_t lf_srv = sif_bind(0x80000006u);
    CHECK_TRUE(lf_srv != 0u);

    // 3a. LF_F_GET_VERSION (0xFF) writes Sony wildcard "...." (0x2E2E2E2Eu) into EE receive buffer
    std::memset(base + kRecvBuf, 0, 16u);
    sif_call(lf_srv, 0xFFu, 0u, 4u);
    CHECK_EQ(rd32(kRecvBuf + 0u), 0x2E2E2E2Eu);

    // 3b. LF_F_MOD_LOAD (0) short-circuits standard Sony BIOS HLE module via IrxLoader::is_standard_bios_hle_module
    std::memset(base + kSendBuf, 0, 512u);
    std::memset(base + kRecvBuf, 0xFF, 16u);
    const char hle_irx_path[] = "cdrom0:\\SIO2MAN.IRX;1";
    std::memcpy(base + kSendBuf + 8u, hle_irx_path, sizeof(hle_irx_path));
    sif_call(lf_srv, 0u, 512u, 8u);
    CHECK_TRUE(static_cast<int32_t>(rd32(kRecvBuf + 0u)) > 0);
    CHECK_EQ(static_cast<int32_t>(rd32(kRecvBuf + 4u)), 0);
    CHECK_EQ(vm->iop().loaded_modules().size(), 0u);

    // 3c. LF_F_MOD_LOAD (0) loads cdrom0:\CUSTOM.IRX;1 from standalone extracted directory overlay
    std::memset(base + kSendBuf, 0, 512u);
    std::memset(base + kRecvBuf, 0, 64u);
    const char irx_path[] = "cdrom0:\\CUSTOM.IRX;1";
    std::memcpy(base + kSendBuf + 8u, irx_path, sizeof(irx_path));
    sif_call(lf_srv, 0u, 512u, 16u);
    CHECK_TRUE(static_cast<int32_t>(rd32(kRecvBuf + 0u)) >= 1); // mod_id
    CHECK_EQ(static_cast<int32_t>(rd32(kRecvBuf + 4u)), 0);     // MODULE_RESIDENT_END
    CHECK_EQ(vm->iop().loaded_modules().size(), 1u);
    CHECK_TRUE(vm->iop().loaded_modules()[0].fnv1a_hash != 0u);

    // 4. Bind & Call custom .IRX server 0x8000BEEF (runs R3000A code + libsd)
    const uint32_t custom_srv = sif_bind(0x8000BEEFu);
    CHECK_TRUE(custom_srv != 0u);
    wr32(kSendBuf + 0u, 0x1400u); // pitch
    wr32(kSendBuf + 4u, 0x2222u); // seed
    std::memset(base + kRecvBuf, 0, 16u);
    sif_call(custom_srv, 7u, 16u, 16u);
    CHECK_EQ(rd32(kRecvBuf + 0u), ((0x1400u ^ 0x5A5Au) + 0x2222u + 7u));
    CHECK_EQ(rd32(kRecvBuf + 4u), 0x1400u);
    CHECK_EQ(vm->iop().spu2().sd_get_param(ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, 3u)), 0x1400u);

    // 5. CDVD Search (0x80000597) & CDVD Read (0x80000593) from standalone overlay dir!
    const uint32_t cd_search_srv = sif_bind(0x80000597u);
    CHECK_TRUE(cd_search_srv != 0u);
    std::memset(base + kSendBuf, 0, 256u);
    std::memset(base + kRecvBuf, 0, 64u);
    const char data_path[] = "\\DATA\\HELLO.BIN;1";
    std::memcpy(base + kSendBuf, data_path, sizeof(data_path));
    sif_call(cd_search_srv, 0u, 256u, 36u);
    const uint32_t lba   = rd32(kRecvBuf + 0u);
    const uint32_t fsize = rd32(kRecvBuf + 4u);
    const uint32_t found = rd32(kRecvBuf + 32u);
    CHECK_EQ(found, 1u);
    CHECK_EQ(fsize, 18u);

    const uint32_t cd_read_srv = sif_bind(0x80000593u);
    CHECK_TRUE(cd_read_srv != 0u);
    constexpr uint32_t kReadDst = 0x00220000u;
    std::memset(base + kReadDst, 0, 2048u);
    wr32(kSendBuf + 0u, lba);
    wr32(kSendBuf + 4u, 1u);
    wr32(kSendBuf + 8u, kReadDst);
    sif_call(cd_read_srv, 0u, 16u, 16u);
    CHECK_EQ(std::memcmp(base + kReadDst, "BUSIN_NEXT_VFS_OK!", 18u), 0);

    // 6. PadMan (0x80000100), McServ (0x80000400) & LibSd (0x80000701)
    const uint32_t pad_srv = sif_bind(0x80000100u);
    CHECK_TRUE(pad_srv != 0u);
    wr32(kSendBuf + 0u, 0u);
    sif_call(pad_srv, ps2::iop::pad_rpc::kInit, 16u, 16u);
    CHECK_EQ(rd32(kRecvBuf + 0u), 1u);

    const uint32_t mc_srv = sif_bind(0x80000400u);
    CHECK_TRUE(mc_srv != 0u);
    wr32(kSendBuf + 0u, 0u);
    wr32(kSendBuf + 4u, 0u);
    sif_call(mc_srv, ps2::iop::mc_rpc::kGetInfo, 16u, 32u);
    CHECK_EQ(static_cast<int32_t>(rd32(kRecvBuf + 0u)), 0);

    const uint32_t sd_srv = sif_bind(0x80000701u);
    CHECK_TRUE(sd_srv != 0u);
    wr32(kSendBuf + 0u, ps2::iop::sd::make_voice_entry(ps2::iop::sd::kVpPitch, 0u, 3u));
    // Also exercise uncached-accelerated 0x30xxxxxx RDRAM alias end-to-end
    sif_call(sd_srv, ps2::iop::sd::kOrdGetParam, 16u, 16u, 0x30000000u);
    CHECK_EQ(rd32(kRecvBuf + 0u), 0x1400u);

    g_t3->all_rpcs_ok = true;
    kernel.exit_thread();
}

void test_vm_runtime_elf_loader_vfs_overlay_and_sif_rpc() {
    std::cout << "[Test 3] Ps2VmRuntime ELF PT_LOAD + Standalone Overlay VFS + Full Sony SIFCmd/SIFRPC...\n";

    TempDirGuard tmp("ps2_vm_t3");
    const auto disc_dir = tmp.dir / "extracted";
    const auto mc0_dir  = tmp.dir / "mc0";
    std::filesystem::create_directories(disc_dir / "DATA");
    std::filesystem::create_directories(mc0_dir);

    // Write CUSTOM.IRX & DATA/HELLO.BIN into extracted host directory (no base .ISO!)
    const std::vector<uint8_t> custom_irx = build_libsd_rpc_irx();
    {
        std::ofstream ofs(disc_dir / "CUSTOM.IRX", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(custom_irx.data()), static_cast<std::streamsize>(custom_irx.size()));
    }
    {
        std::ofstream ofs(disc_dir / "DATA" / "HELLO.BIN", std::ios::binary);
        ofs.write("BUSIN_NEXT_VFS_OK!", 18);
    }

    ps2::host::Ps2VmRuntime vm;
    ps2::host::VmBootConfig cfg{};
    cfg.enable_vulkan      = false;
    cfg.enable_audio_sink  = true;
    cfg.audio_backend      = ps2::host::AudioBackendKind::Null;
    cfg.disc_root_or_image = disc_dir.string();
    cfg.mc0_folder_dir     = mc0_dir.string();
    CHECK_TRUE(vm.init(cfg));

    // Pre-fill BSS area in RDRAM with 0xCC to prove ELF loader zeroes BSS cleanly
    std::memset(vm.arena().rdram_ptr() + 0x00100100u, 0xCC, 0x0F00u);

    std::vector<uint8_t> elf_payload(0x100u, 0x5Au);
    elf_payload[0] = 0x12u;
    elf_payload[1] = 0x34u;
    const auto elf_bytes = build_synthetic_ee_elf(0x00100000u, 0x005A9AF0u, elf_payload, 0x1000u);

    const auto info = vm.load_elf_memory(elf_bytes.data(), elf_bytes.size());
    CHECK_TRUE(info.ok);
    CHECK_EQ(info.entry_pc, 0x00100000u);
    CHECK_EQ(info.initial_gp, 0x005A9AF0u);
    CHECK_EQ(info.heap_end, 0x01FE0000u);
    CHECK_EQ(info.segments_loaded, 1u);
    CHECK_TRUE(info.root_tid > 0);
    CHECK_EQ(vm.arena().rdram_ptr()[0x00100000u], 0x12u);
    CHECK_EQ(vm.arena().rdram_ptr()[0x00100001u], 0x34u);
    CHECK_EQ(vm.arena().rdram_ptr()[0x00100100u], 0x00u);
    CHECK_EQ(vm.arena().rdram_ptr()[0x00100FFFu], 0x00u);

    vm.fn_table().register_fn(0x00100000u, &t3_guest_root);
    vm.fn_table().register_fn(0x00100080u, &t3_guest_sif0_ch5_handler);

    Test3State st{};
    st.vm = &vm;
    g_t3  = &st;

    const auto fstats = vm.step_frame(ps2::ee::kVblankPeriodEeCycles, false);
    CHECK_TRUE(st.root_ran);
    CHECK_TRUE(st.all_rpcs_ok);
    CHECK_TRUE(st.ch5_irq_count >= 14);
    CHECK_TRUE(fstats.sif_rpc_calls >= 7u);
    CHECK_EQ(fstats.audio_frames_mixed, 800u);

    vm.shutdown();
    g_t3 = nullptr;
    std::cout << "[INFO] Test 3 passed: ELF PT_LOAD ($gp=0x005A9AF0), overlay VFS & "
              << st.ch5_irq_count << " native SIF0 CH5 completions\n";
}

// ============================================================================
// Test 4: Graphics Pipeline (PATH 1 VIF1->VU1->XGKICK, PATH 2 DIRECT UI_2D, PATH 3 GIF)
// ============================================================================
#if PS2_HAS_VULKAN_HEADERS
struct Test4State {
    ps2::host::Ps2VmRuntime* vm = nullptr;
    bool drew_frame = false;
};

Test4State* g_t4 = nullptr;

inline void push_qw(std::vector<uint8_t>& buf, uint64_t lo, uint64_t hi) {
    const std::size_t off = buf.size();
    buf.resize(off + 16u);
    std::memcpy(buf.data() + off, &lo, 8u);
    std::memcpy(buf.data() + off + 8u, &hi, 8u);
}

inline void push_qw_u32(std::vector<uint8_t>& buf, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    const std::size_t off = buf.size();
    buf.resize(off + 16u);
    std::memcpy(buf.data() + off + 0u, &w0, 4u);
    std::memcpy(buf.data() + off + 4u, &w1, 4u);
    std::memcpy(buf.data() + off + 8u, &w2, 4u);
    std::memcpy(buf.data() + off + 12u, &w3, 4u);
}

inline uint64_t make_giftag(uint16_t nloop, bool eop, bool pre, uint16_t prim, uint8_t flg, uint8_t nreg) {
    return static_cast<uint64_t>(nloop & 0x7FFFu) |
           (eop ? (1ULL << 15u) : 0ULL) |
           (pre ? (1ULL << 46u) : 0ULL) |
           (static_cast<uint64_t>(prim & 0x7FFu) << 47u) |
           (static_cast<uint64_t>(flg & 3u) << 58u) |
           (static_cast<uint64_t>(nreg & 0xFu) << 60u);
}

void t4_draw_hud_ui2d(ps2::ee::EEContext& ctx, void* opaque) {
    auto* vm = ps2::host::Ps2VmRuntime::from_runtime_opaque(opaque);
    CHECK_TRUE(vm == g_t4->vm);
    CHECK_EQ(ctx.current_recomp_draw_tag, static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D));

    // Build GIF packet for a crisp white untextured sprite at [260..380] x [180..268]
    std::vector<uint8_t> gif{};
    // 1. Setup PRIM=Sprite (6), untextured, Gouraud, ABE=0 via A+D, then emit 2 vertices in PACKED
    push_qw(gif, make_giftag(2u, true, true, 0x0006u, 0u, 2u), 0x0000000000000051ULL); // RGBAQ (1) + XYZ2 (5)
    // Vertex 0: (260, 180)
    push_qw_u32(gif, 255u, 255u, 255u, 0x80u);
    push_qw_u32(gif, 260u << 4u, 180u << 4u, 0u, 0u);
    // Vertex 1: (380, 268)
    push_qw_u32(gif, 255u, 255u, 255u, 0x80u);
    push_qw_u32(gif, 380u << 4u, 268u << 4u, 0u, 0u);

    // Wrap inside VIF1 DIRECT (PATH 2): 3 NOPs + DIRECT(qwc) so payload is 16-byte aligned!
    const uint32_t gif_qwc = static_cast<uint32_t>(gif.size() / 16u);
    std::vector<uint8_t> vif{};
    append_u32(vif, 0x00000000u);
    append_u32(vif, 0x00000000u);
    append_u32(vif, 0x00000000u);
    append_u32(vif, (0x50u << 24u) | (gif_qwc & 0xFFFFu)); // VIF1 DIRECT
    vif.insert(vif.end(), gif.begin(), gif.end());

    constexpr uint32_t kVifUiAddr = 0x00420000u;
    std::memcpy(vm->arena().base() + kVifUiAddr, vif.data(), vif.size());

    // Trigger DMAC CH1 (VIF1) normal transfer
    vm->arena().mmio().write32(0x10009010u, kVifUiAddr);
    vm->arena().mmio().write32(0x10009020u, static_cast<uint32_t>(vif.size() / 16u));
    vm->arena().mmio().write32(0x10009000u, 0x00000101u); // DIR=1, MODE=Normal, STR=1
}

void t4_frame_driver(ps2::ee::EEContext& ctx, void* opaque) {
    auto* vm = ps2::host::Ps2VmRuntime::from_runtime_opaque(opaque);
    CHECK_TRUE(vm == g_t4->vm);

    // --- PART A: PATH 3 (DMAC CH2 GIF) — Setup GS, Upload 32x32 Blue Texture & Draw 640x448 3D World BG ---
    std::vector<uint8_t> path3{};
    // 9 A+D register writes: FRAME_1, ZBUF_1, SCISSOR_1, XYOFFSET_1, TEST_1, BITBLTBUF, TRXPOS, TRXREG, TRXDIR=0
    push_qw(path3, make_giftag(9u, false, false, 0u, 0u, 1u), 0x000000000000000EULL);
    push_qw(path3, (0ULL) | (10ULL << 16u) | (0ULL << 24u), 0x4Cu);                  // FRAME_1 (FBP=0, FBW=10, PSM=0 -> blocks 0..2239)
    push_qw(path3, (96ULL) | (0x01ULL << 24u), 0x4Eu);                               // ZBUF_1 (page 96 = block 3072, PSMZ24)
    push_qw(path3, (0ULL) | (639ULL << 16u) | (0ULL << 32u) | (447ULL << 48u), 0x40u); // SCISSOR_1
    push_qw(path3, 0ULL, 0x18u);                                                     // XYOFFSET_1 = (0,0)
    push_qw(path3, (1ULL << 16u) | (1ULL << 17u), 0x47u);                            // TEST_1 (ZTE=1, ZTST=ALWAYS)
    push_qw(path3, (0x2800ULL << 32u) | (1ULL << 48u) | (0ULL << 56u), 0x50u);       // BITBLTBUF (DBP=0x2800, DBW=1, DPSM=0)
    push_qw(path3, 0ULL, 0x51u);                                                     // TRXPOS (0,0)
    push_qw(path3, 32ULL | (32ULL << 32u), 0x52u);                                   // TRXREG (32x32)
    push_qw(path3, 0ULL, 0x53u);                                                     // TRXDIR = Host->Local

    // IMAGE GIFtag: 32*32*4 = 4096 bytes = 256 QW (rich blue RGBA8 texture: R=24, G=64, B=220, A=0x80)
    push_qw(path3, make_giftag(256u, false, false, 0u, 2u, 0u), 0ULL);
    for (uint32_t px = 0u; px < 32u * 32u; ++px) {
        const uint32_t texel = 0x80DC4018u; // R=0x18(24), G=0x40(64), B=0xDC(220), A=0x80
        append_u32(path3, texel);
    }

    // Bind TEX0_1 (TBP0=0x2800, TBW=1, PSM=0, TW=5(32), TH=5(32), TCC=1, TFX=1 DECAL) + CLAMP_1
    push_qw(path3, make_giftag(2u, false, false, 0u, 0u, 1u), 0x000000000000000EULL);
    const uint64_t tex0 = 0x2800ULL | (1ULL << 14u) | (0ULL << 20u) | (5ULL << 26u) | (5ULL << 30u) | (1ULL << 34u) | (1ULL << 35u);
    push_qw(path3, tex0, 0x06u);
    push_qw(path3, 5ULL, 0x08u); // CLAMP_1 (CLAMP, CLAMP)

    // Draw full-screen 640x448 textured Sprite via REGLIST (flg=1, nreg=2: UV=3, XYZ2=5, PRE=1, PRIM=Sprite|TME|FST = 0x116)
    push_qw(path3, make_giftag(2u, true, true, 0x0116u, 1u, 2u), 0x0000000000000053ULL);
    // Vertex 0: UV=(0,0), XYZ2=(0,0)
    push_qw(path3, 0ULL, 0ULL);
    // Vertex 1: UV=(32<<4, 32<<4), XYZ2=(640<<4, 448<<4)
    const uint64_t uv1  = (32ULL << 4u) | ((32ULL << 4u) << 16u);
    const uint64_t xyz1 = (640ULL << 4u) | ((448ULL << 4u) << 16u);
    push_qw(path3, uv1, xyz1);

    constexpr uint32_t kGifPath3Addr = 0x00400000u;
    std::memcpy(vm->arena().base() + kGifPath3Addr, path3.data(), path3.size());
    vm->arena().mmio().write32(0x1000A010u, kGifPath3Addr);
    vm->arena().mmio().write32(0x1000A020u, static_cast<uint32_t>(path3.size() / 16u));
    vm->arena().mmio().write32(0x1000A000u, 0x00000101u); // GIF CH2 STR=1

    // --- PART B: PATH 1 (DMAC CH1 VIF1 -> MPG + UNPACK + MSCAL -> Vu1MicroJit -> XGKICK) ---
    // Build a bright green untextured 3D triangle spanning (180, 60)-(460, 60)-(320, 380) in VU1 Data Mem[0..6]
    std::vector<uint8_t> vu_gif{};
    push_qw(vu_gif, make_giftag(3u, true, true, 0x0003u, 0u, 2u), 0x0000000000000051ULL); // PRIM=Triangle, RGBAQ + XYZ2
    push_qw_u32(vu_gif, 0u, 255u, 0u, 0x80u);
    push_qw_u32(vu_gif, 180u << 4u, 60u << 4u, 0u, 0u);
    push_qw_u32(vu_gif, 0u, 255u, 0u, 0x80u);
    push_qw_u32(vu_gif, 460u << 4u, 60u << 4u, 0u, 0u);
    push_qw_u32(vu_gif, 0u, 255u, 0u, 0x80u);
    push_qw_u32(vu_gif, 320u << 4u, 380u << 4u, 0u, 0u);

    // Build VIF1 stream:
    // 1. MPG(num=3, addr=0): 3 VU1 VLIW instructions (24 bytes):
    //    PC 0: NOP | XGKICK VI00
    //    PC 1: NOP[E] | NOP
    //    PC 2: NOP | NOP (E-bit delay slot)
    // 2. STCYCL(WL=1, CL=1)
    // 3. UNPACK V4-32 (num=7, addr=0)
    // 4. MSCAL(0)
    std::vector<uint8_t> vif1{};
    append_u32(vif1, (0x4Au << 24u) | (3u << 16u) | 0u); // MPG num=3, addr=0
    const std::array<uint64_t, 3u> vu_code = {
        (0x000002FFULL << 32u) | 0x800006FCULL, // NOP | XGKICK VI00
        (0x400002FFULL << 32u) | 0x8000033CULL, // NOP[E] | NOP
        (0x000002FFULL << 32u) | 0x8000033CULL, // NOP | NOP
    };
    for (uint64_t insn : vu_code) {
        append_u32(vif1, static_cast<uint32_t>(insn & 0xFFFFFFFFULL));
        append_u32(vif1, static_cast<uint32_t>(insn >> 32u));
    }
    append_u32(vif1, (0x01u << 24u) | (1u << 8u) | 1u); // STCYCL WL=1, CL=1
    append_u32(vif1, (0x6Cu << 24u) | (7u << 16u) | 0u); // UNPACK V4-32, num=7, addr=0
    vif1.insert(vif1.end(), vu_gif.begin(), vu_gif.end());
    append_u32(vif1, (0x14u << 24u) | 0u); // MSCAL 0
    pad_to(vif1, 16u);

    constexpr uint32_t kVifPath1Addr = 0x00410000u;
    std::memcpy(vm->arena().base() + kVifPath1Addr, vif1.data(), vif1.size());
    vm->arena().mmio().write32(0x10009010u, kVifPath1Addr);
    vm->arena().mmio().write32(0x10009020u, static_cast<uint32_t>(vif1.size() / 16u));
    vm->arena().mmio().write32(0x10009000u, 0x00000101u); // VIF1 CH1 STR=1

    // --- PART C: PATH 2 (DIRECT) inside HookRegistry::add_draw_tag_scope(..., UI_2D) ---
    vm->fn_table().dispatch(0x00100200u, ctx, opaque);

    g_t4->drew_frame = true;
    vm->kernel().exit_thread();
}
#endif

void test_vm_runtime_graphics_vif1_vu1_gif_and_ui2d_isolation() {
#if PS2_HAS_VULKAN_HEADERS
    std::cout << "[Test 4] Ps2VmRuntime Graphics Pipeline (PATH1 VIF1->VU1->XGKICK, PATH2 UI_2D, PATH3 GIF, 16:9)...\n";

    ps2::host::Ps2VmRuntime vm;
    ps2::host::VmBootConfig cfg{};
    cfg.fb_width          = 640u;
    cfg.fb_height         = 448u;
    cfg.upscale_factor    = 1.0f;
    cfg.widescreen        = ps2::host::WidescreenMode::Aspect16_9;
    cfg.widescreen_aspect = 16.0f / 9.0f;
    cfg.hdr_mode          = ps2::host::HdrOutputMode::Sdr;
    cfg.headless          = true;
    cfg.enable_vulkan     = true;
    cfg.enable_validation = true;
    cfg.enable_fast_rop   = true;
    cfg.enable_audio_sink = true;
    cfg.audio_backend     = ps2::host::AudioBackendKind::Null;
    CHECK_TRUE(vm.init(cfg));
    CHECK_TRUE(vm.is_vulkan_initialized());

    vm.fn_table().register_fn(0x00100000u, &t4_frame_driver);
    vm.fn_table().register_fn(0x00100200u, &t4_draw_hud_ui2d);
    CHECK_TRUE(vm.hooks().add_draw_tag_scope(0x00100200u, "t4_hud_ui2d", ps2::gif::RecompDrawTag::UI_2D) != 0u);

    ps2::ee::EeGuestThreadParam tp{};
    tp.func             = 0x00100000u;
    tp.stack            = 0x01FE0000u;
    tp.stack_size       = 0x10000;
    tp.initial_priority = 16;
    const int32_t tid = vm.kernel().create_thread(tp);
    CHECK_TRUE(tid > 0);
    CHECK_EQ(vm.kernel().start_thread(tid, 0u), 0);

    Test4State st{};
    st.vm = &vm;
    g_t4  = &st;

    const auto fstats = vm.step_frame(ps2::ee::kVblankPeriodEeCycles, true);
    CHECK_TRUE(st.drew_frame);
    CHECK_TRUE(fstats.vram_uploads >= 1u);
    CHECK_TRUE(fstats.vu1_kicks >= 1u);
    CHECK_TRUE(fstats.xgkick_packets >= 1u);
    CHECK_TRUE(fstats.ui_primitives >= 1u);
    CHECK_TRUE(fstats.primitives_drawn >= 3u);

    std::vector<uint8_t> final_rgba{};
    CHECK_TRUE(vm.readback_final_sdr_rgba8(final_rgba));
    const uint32_t out_w = vm.frame_graph().config().scene_w;
    const uint32_t out_h = vm.frame_graph().config().scene_h;
    CHECK_EQ(final_rgba.size(), static_cast<std::size_t>(out_w) * out_h * 4u);

    // 1. Left & right 16:9 widescreen wings stay pure blue textured 3D background (zero UI bleed)
    const std::size_t left_px  = (static_cast<std::size_t>(out_h / 2u) * out_w + 16u) * 4u;
    const std::size_t right_px = (static_cast<std::size_t>(out_h / 2u) * out_w + (out_w - 16u)) * 4u;
    CHECK_TRUE(final_rgba[left_px + 2u] > 140u && final_rgba[left_px + 0u] < 80u);
    CHECK_TRUE(final_rgba[right_px + 2u] > 140u && final_rgba[right_px + 0u] < 80u);

    // 2. Green VU1 triangle rendered in 3D world above the centered HUD box
    uint32_t green_vu1_px = 0u;
    uint32_t white_ui_px  = 0u;
    for (uint32_t y = 0u; y < out_h; ++y) {
        for (uint32_t x = 0u; x < out_w; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * out_w + x) * 4u;
            const uint8_t r = final_rgba[idx + 0u];
            const uint8_t g = final_rgba[idx + 1u];
            const uint8_t b = final_rgba[idx + 2u];
            if (g > 180u && r < 60u && b < 60u) ++green_vu1_px;
            if (r > 220u && g > 220u && b > 220u) ++white_ui_px;
        }
    }
    CHECK_TRUE(green_vu1_px > 1000u);
    CHECK_TRUE(white_ui_px > 1000u);
    CHECK_EQ(vm.gs_renderer().validation_error_count(), 0u);

    vm.shutdown();
    g_t4 = nullptr;
    std::cout << "[INFO] Test 4 passed: PATH1 VU1 (" << green_vu1_px << " green px), PATH2 UI_2D ("
              << white_ui_px << " white px), PATH3 16:9 wings, 0 Vulkan validation errors\n";
#else
    std::cout << "[INFO] Test 4 skipped (no Vulkan headers)\n";
#endif
}

// ============================================================================
// Test 5: Zero-FFmpeg MpegHleBridge (sceIpuRGB32 16x16 Macroblocks) & QA Dump
// ============================================================================
void test_vm_runtime_mpeg_hle_zero_ffmpeg_and_qa_dump() {
    std::cout << "[Test 5] MpegHleBridge (Zero-FFmpeg .PSS -> sceIpuRGB32 16x16 MBs + Audio) & QaDumper...\n";

    constexpr uint32_t kW = 64u, kH = 48u;
    std::vector<uint8_t> f0(kW * kH * 4u, 0u);
    std::vector<uint8_t> f1(kW * kH * 4u, 0u);
    for (uint32_t i = 0u; i < kW * kH; ++i) {
        f0[i * 4u + 0u] = 220u; f0[i * 4u + 1u] = 110u; f0[i * 4u + 2u] = 30u; f0[i * 4u + 3u] = 255u;
        f1[i * 4u + 0u] = 210u; f1[i * 4u + 1u] = 120u; f1[i * 4u + 2u] = 40u; f1[i * 4u + 3u] = 255u;
    }
    std::vector<float> pss_pcm(1600u * 2u, 0.0f);
    for (std::size_t i = 0u; i < 1600u; ++i) {
        const float s = static_cast<float>(std::sin(static_cast<double>(i) * 0.08) * 0.4);
        pss_pcm[i * 2u + 0u] = s;
        pss_pcm[i * 2u + 1u] = -s;
    }
    std::vector<uint8_t> pss_bytes{};
    CHECK_TRUE(ps2::host::Mpeg2IpuDecoder::encode_test_mpeg2_pss(kW, kH, {f0, f1}, 0, 0, pss_pcm, pss_bytes));

    ps2::host::Ps2VmRuntime vm;
    ps2::host::VmBootConfig cfg{};
    cfg.fb_width          = 640u;
    cfg.fb_height         = 448u;
    cfg.headless          = true;
#if PS2_HAS_VULKAN_HEADERS
    cfg.enable_vulkan     = true;
    cfg.enable_validation = true;
#else
    cfg.enable_vulkan     = false;
#endif
    cfg.enable_audio_sink = true;
    cfg.audio_backend     = ps2::host::AudioBackendKind::Null;
    CHECK_TRUE(vm.init(cfg));

    std::string err{};
    CHECK_TRUE(vm.mpeg().load_pss_memory(pss_bytes.data(), pss_bytes.size(), err));
    CHECK_EQ(vm.mpeg().queued_video_frames(), 2u);
    CHECK_TRUE(vm.mpeg().queued_audio_frames() >= 800u);

    constexpr uint32_t kGuestDst = 0x00300000u;
    uint32_t out_w = 0u, out_h = 0u, mb_count = 0u;
    CHECK_TRUE(vm.mpeg().decode_rgb32_macroblocks(
        vm.arena().rdram_ptr(), ps2::ee::kFastMemRdramBytes,
        kGuestDst, kW * kH * 4u, out_w, out_h, mb_count));
    CHECK_EQ(out_w, kW);
    CHECK_EQ(out_h, kH);
    CHECK_EQ(mb_count, (kW / 16u) * (kH / 16u)); // 4 x 3 = 12 macroblocks

    // Validate warm orange RGB and exact PS2 GS alpha 0x80 across all 16x16 macroblocks in EE RDRAM
    double sum_r = 0.0, sum_b = 0.0;
    const uint8_t* mb_ptr = vm.arena().rdram_ptr() + kGuestDst;
    for (uint32_t p = 0u; p < kW * kH; ++p) {
        sum_r += static_cast<double>(mb_ptr[p * 4u + 0u]);
        sum_b += static_cast<double>(mb_ptr[p * 4u + 2u]);
        CHECK_EQ(mb_ptr[p * 4u + 3u], 0x80u);
    }
    const double mean_r = sum_r / static_cast<double>(kW * kH);
    const double mean_b = sum_b / static_cast<double>(kW * kH);
    CHECK_TRUE(mean_r > 150.0 && mean_b < 90.0);

    // Pull .PSS audio and verify non-zero RMS & 0 NaN/Inf
    std::vector<float> pulled_lr(800u * 2u, 0.0f);
    const std::size_t got = vm.mpeg().pull_audio_f32(pulled_lr.data(), 800u);
    CHECK_EQ(got, 800u);
    double audio_sq = 0.0;
    uint32_t bad_samples = 0u;
    for (float s : pulled_lr) {
        if (!std::isfinite(s)) ++bad_samples;
        audio_sq += static_cast<double>(s) * static_cast<double>(s);
    }
    CHECK_EQ(bad_samples, 0u);
    CHECK_TRUE(std::sqrt(audio_sq / static_cast<double>(pulled_lr.size())) > 0.05);

#if PS2_HAS_VULKAN_HEADERS
    TempDirGuard qa_tmp("ps2_vm_qa");
    ps2::host::QaDumpConfig qcfg{};
    qcfg.dump_dir   = qa_tmp.dir.string();
    qcfg.project_id = "ps2_vm_runtime_test";
    qcfg.scene_id   = "mpeg_and_qa_scene";
    CHECK_TRUE(vm.capture_qa_dump(qcfg, 2u, err));
    CHECK_TRUE(std::filesystem::exists(qa_tmp.dir / "manifest.json"));
    CHECK_TRUE(std::filesystem::exists(qa_tmp.dir / "audio.wav"));
    CHECK_TRUE(std::filesystem::exists(qa_tmp.dir / "frame_0000_final.rqabuf"));
    CHECK_EQ(vm.gs_renderer().validation_error_count(), 0u);
#endif

    vm.shutdown();
    std::cout << "[INFO] Test 5 passed: MpegHleBridge (" << mb_count << " 16x16 MBs, meanR=" << mean_r
              << "), 48kHz audio & QaDump artifacts verified\n";
}

// ============================================================================
// Test 6: FIFO-Queued SIF0 SifRpcRendPkt Delivery Under DIntr() -> EIntr()
// ============================================================================
struct Test6SifQueueState {
    ps2::host::Ps2VmRuntime* vm = nullptr;
    std::vector<int32_t>     received_rpc_ids{};
    int                      active_depth      = 0;
    int                      max_nesting_depth = 0;
};

Test6SifQueueState* g_t6 = nullptr;
constexpr uint32_t  kT6SifCmdBuf = 0x00240000u;

void t6_guest_sif0_ch5_handler(ps2::ee::EEContext& ctx, void* opaque) {
    auto* vm = ps2::host::Ps2VmRuntime::from_runtime_opaque(opaque);
    CHECK_TRUE(vm == g_t6->vm);

    ++g_t6->active_depth;
    if (g_t6->active_depth > g_t6->max_nesting_depth) {
        g_t6->max_nesting_depth = g_t6->active_depth;
    }

    uint8_t* const rdram = vm->arena().rdram_ptr();
    CHECK_TRUE(rdram[kT6SifCmdBuf] != 0u);

    ps2::host::SifRpcRendPkt pkt{};
    std::memcpy(&pkt, rdram + kT6SifCmdBuf, sizeof(pkt));
    CHECK_EQ(pkt.hdr.cid, 0x80000008u); // SIF_CMDC_REND

    // Sony _sceSifCmdIntrHdlr zeroes cmd_buf[0] then invokes iSifSetDChain (-0x78) BEFORE running callback
    const uint32_t zero_psize = 0u;
    std::memcpy(rdram + kT6SifCmdBuf, &zero_psize, 4u);
    CHECK_EQ(vm->kernel().dispatch_syscall(-0x78, ctx), 0);

    // Record completion after iSifSetDChain to prove non-reentrant exact FIFO callback order!
    g_t6->received_rpc_ids.push_back(pkt.rpc_id);

    if (pkt.client != 0u) {
        const uint32_t cd_phys = pkt.client & 0x01FFFFFFu;
        const uint32_t zero    = 0u;
        std::memcpy(rdram + cd_phys + 0x00u, &zero, 4u);
        if (pkt.cid == 0x80000009u) {
            std::memcpy(rdram + cd_phys + 0x14u, &pkt.buff, 4u);
            std::memcpy(rdram + cd_phys + 0x24u, &pkt.server, 4u);
        }
    }

    --g_t6->active_depth;
    ctx.set_gpr_u32(2u, 0u);
}

void test_vm_runtime_queued_sif0_rend_fifo_under_dintr() {
    std::cout << "[Test 6] Ps2VmRuntime FIFO-Queued SIF0 SifRpcRendPkt Under DIntr() -> EIntr()...\n";

    ps2::host::Ps2VmRuntime vm;
    ps2::host::VmBootConfig cfg{};
    cfg.enable_vulkan     = false;
    cfg.enable_audio_sink = false;
    CHECK_TRUE(vm.init(cfg));

    Test6SifQueueState st{};
    st.vm = &vm;
    g_t6  = &st;

    vm.fn_table().register_fn(0x00107000u, &t6_guest_sif0_ch5_handler);
    CHECK_TRUE(vm.kernel().add_dmac_handler(5, 0x00107000u, 0, 0u, 0u) >= 0);
    (void)vm.kernel().enable_dmac(5);

    uint8_t* const base = vm.arena().base();
    auto wr32 = [&](uint32_t addr, uint32_t v) { std::memcpy(base + addr, &v, 4u); };
    auto rd32 = [&](uint32_t addr) -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, base + addr, 4u);
        return v;
    };

    ps2::ee::EEContext ctx{};
    ctx.init(vm.arena().rdram_ptr(), ps2::ee::kFastMemRdramBytes);
    ctx.bind_fastmem(base);

    constexpr uint32_t kPktScratch  = 0x00250000u;
    constexpr uint32_t kDescScratch = 0x00251000u;
    constexpr uint32_t kCdAddr      = 0x00252000u;
    constexpr uint32_t kRecvBuf     = 0x00253000u;
    constexpr uint32_t kUncached    = 0x20000000u;
    constexpr uint32_t kSubAddr     = 0x001F0000u;

    // 1. Register SIF command buffer via SIF_CMDC_INIT_CMD (0x80000002)
    std::memset(base + kT6SifCmdBuf, 0, 64u);
    std::memset(base + kPktScratch, 0, 64u);
    wr32(kPktScratch + 0x00u, 20u);
    wr32(kPktScratch + 0x08u, 0x80000002u);
    wr32(kPktScratch + 0x10u, kT6SifCmdBuf | kUncached);
    {
        ps2::ee::EeSifDmaTransfer td{kPktScratch | kUncached, kSubAddr, 20u, 0u};
        std::memcpy(base + kDescScratch, &td, sizeof(td));
        ctx.set_gpr_u32(4u, kDescScratch | kUncached);
        ctx.set_gpr_u32(5u, 1u);
        (void)vm.kernel().dispatch_syscall(0x77, ctx);
    }

    // 2. Bind CDVD DiskReady RPC server (0x8000059A) while interrupts are enabled
    std::memset(base + kCdAddr, 0, 0x28u);
    std::memset(base + kPktScratch, 0, 0x40u);
    wr32(kPktScratch + 0x00u, 0x24u);
    wr32(kPktScratch + 0x08u, 0x80000009u); // SIF_CMDC_BIND_RPC
    wr32(kPktScratch + 0x18u, 1u);          // rpc_id = 1
    wr32(kPktScratch + 0x1Cu, kCdAddr | kUncached);
    wr32(kPktScratch + 0x20u, 0x8000059Au);
    {
        ps2::ee::EeSifDmaTransfer td{kPktScratch | kUncached, kSubAddr, 0x24u, 0u};
        std::memcpy(base + kDescScratch, &td, sizeof(td));
        ctx.set_gpr_u32(4u, kDescScratch | kUncached);
        ctx.set_gpr_u32(5u, 1u);
        (void)vm.kernel().dispatch_syscall(0x77, ctx);
    }
    const uint32_t srv_handle = rd32(kCdAddr + 0x24u);
    CHECK_TRUE(srv_handle != 0u);
    CHECK_EQ(st.received_rpc_ids.size(), 1u);
    st.received_rpc_ids.clear();

    // 3. Disable interrupts (DIntr) and issue 3 back-to-back SifCmdCallRpc transfers (rpc_id = 101, 102, 103)
    CHECK_EQ(vm.kernel().disable_interrupts(), 1);
    CHECK_TRUE(!vm.kernel().interrupts_enabled());

    for (int32_t rpc_id : {101, 102, 103}) {
        std::memset(base + kPktScratch, 0, 0x40u);
        wr32(kPktScratch + 0x00u, 0x38u);
        wr32(kPktScratch + 0x08u, 0x8000000Au); // SIF_CMDC_CALL_RPC
        wr32(kPktScratch + 0x18u, static_cast<uint32_t>(rpc_id));
        wr32(kPktScratch + 0x1Cu, kCdAddr | kUncached);
        wr32(kPktScratch + 0x20u, 0u);
        wr32(kPktScratch + 0x24u, 0u);
        wr32(kPktScratch + 0x28u, kRecvBuf | kUncached);
        wr32(kPktScratch + 0x2Cu, 4u);
        wr32(kPktScratch + 0x34u, srv_handle);

        ps2::ee::EeSifDmaTransfer td{kPktScratch | kUncached, kSubAddr, 0x38u, 0u};
        std::memcpy(base + kDescScratch, &td, sizeof(td));
        ctx.set_gpr_u32(4u, kDescScratch | kUncached);
        ctx.set_gpr_u32(5u, 1u);
        (void)vm.kernel().dispatch_syscall(0x77, ctx);
    }

    // While masked under DIntr(), 0 handlers ran and cmd_buf STILL holds packet 101 (unoverwritten!)
    CHECK_EQ(st.received_rpc_ids.size(), 0u);
    CHECK_EQ(static_cast<int32_t>(rd32(kT6SifCmdBuf + 0x18u)), 101);
    CHECK_TRUE((vm.kernel().dmac_stat() & (1u << 5u)) != 0u);

    // 4. Re-enable interrupts (EIntr) -> all 3 completions fire immediately in strict FIFO order without recursion!
    CHECK_EQ(vm.kernel().enable_interrupts(), 0);
    CHECK_TRUE(vm.kernel().interrupts_enabled());
    CHECK_EQ(st.max_nesting_depth, 1);
    CHECK_EQ(st.received_rpc_ids.size(), 3u);
    if (st.received_rpc_ids.size() == 3u) {
        CHECK_EQ(st.received_rpc_ids[0], 101);
        CHECK_EQ(st.received_rpc_ids[1], 102);
        CHECK_EQ(st.received_rpc_ids[2], 103);
    }
    CHECK_EQ(vm.arena().rdram_ptr()[kT6SifCmdBuf], 0u);

    // 5. Direct D5_CHCR (0x1000C000) STR=1 arming when queue is empty must NOT raise a spurious IRQ,
    //    and when a packet is queued with cmd_buf[0] == 0 it must pump and deliver cleanly.
    vm.arena().mmio().write32(0x1000C000u, 0x00000184u); // D5_CHCR: STR=1, chain mode
    CHECK_EQ(st.received_rpc_ids.size(), 3u);

    // Put a non-zero sentinel in cmd_buf[0] while issuing RPC 104 so it queues without delivering yet,
    // then clear cmd_buf[0] and arm D5_CHCR directly via MMIO to verify pump_pending_sif_rend() fires.
    vm.arena().rdram_ptr()[kT6SifCmdBuf] = 0x40u;
    {
        std::memset(base + kPktScratch, 0, 0x40u);
        wr32(kPktScratch + 0x00u, 0x38u);
        wr32(kPktScratch + 0x08u, 0x8000000Au);
        wr32(kPktScratch + 0x18u, 104u);
        wr32(kPktScratch + 0x1Cu, kCdAddr | kUncached);
        wr32(kPktScratch + 0x28u, kRecvBuf | kUncached);
        wr32(kPktScratch + 0x2Cu, 4u);
        wr32(kPktScratch + 0x34u, srv_handle);
        ps2::ee::EeSifDmaTransfer td{kPktScratch | kUncached, kSubAddr, 0x38u, 0u};
        std::memcpy(base + kDescScratch, &td, sizeof(td));
        ctx.set_gpr_u32(4u, kDescScratch | kUncached);
        ctx.set_gpr_u32(5u, 1u);
        (void)vm.kernel().dispatch_syscall(0x77, ctx);
    }
    CHECK_EQ(st.received_rpc_ids.size(), 3u);
    vm.arena().rdram_ptr()[kT6SifCmdBuf] = 0u;
    vm.arena().mmio().write32(0x1000C000u, 0x00000184u); // Direct D5_CHCR arm pumps RPC 104!
    CHECK_EQ(st.received_rpc_ids.size(), 4u);
    if (st.received_rpc_ids.size() == 4u) {
        CHECK_EQ(st.received_rpc_ids[3], 104);
    }

    vm.shutdown();
    g_t6 = nullptr;
    std::cout << "[INFO] Test 6 passed: 3/3 DIntr FIFO SIF0 REND + direct D5_CHCR pump verified\n";
}

// ============================================================================
// Test 7: Virtual UI_2D FBP Isolation (>= 0x4000u) & Host RGBA8 Bindless Textures
// ============================================================================
void test_vk_gs_virtual_ui_fbp_isolation_and_host_rgba8_textures() {
#if PS2_HAS_VULKAN_HEADERS
    std::cout << "[Test 7] Virtual UI_2D FBP Isolation (0x8000/0x9800) & Host RGBA8 Bindless Textures...\n";

    static_assert(ps2::host::Ps2VmRuntime::kUiVirtualFbp == 0x8000u);
    static_assert(ps2::host::Ps2VmRuntime::kUiVirtualZbp == 0x9800u);
    static_assert(ps2::gs_vk::VkGsRenderer::kGuestVramBlocks == 0x4000u);

    ps2::gs_vk::VkGsRenderer gs;
    ps2::gs_vk::VkGsRendererConfig gcfg{};
    gcfg.fb_width          = 256u;
    gcfg.fb_height         = 256u;
    gcfg.upscale_factor    = 1.0f;
    gcfg.headless          = true;
    gcfg.enable_validation = true;
    gcfg.enable_fast_rop   = true;
    CHECK_TRUE(gs.init(gcfg));

    ps2::host::VkFrameGraph fg;
    ps2::host::VkFrameGraphConfig fg_cfg{};
    fg_cfg.scene_w           = 256u;
    fg_cfg.scene_h           = 256u;
    fg_cfg.widescreen        = ps2::host::WidescreenMode::Aspect4_3;
    fg_cfg.widescreen_aspect = 4.0f / 3.0f;
    fg_cfg.hdr_mode          = ps2::host::HdrOutputMode::Sdr;
    CHECK_TRUE(fg.init(gs.vk_device(), gs.vk_physical_device(), gs.vk_queue(),
                       gs.vk_queue_family(), &gs.queue_mutex(), fg_cfg));

    // Zero guest 4 MiB VRAM explicitly
    std::vector<uint8_t> zero_vram(4u * 1024u * 1024u, 0u);
    CHECK_TRUE(gs.upload_vram_raw(zero_vram.data(), zero_vram.size()));

    // 1. Undrawn virtual FBP (>= 0x4000u) clears directly to transparent black (0,0,0,0) without reading vram_ssbo_:
    //    compositing it over a solid blue FBP=0 scene leaves the blue pixels untouched!
    CHECK_TRUE(gs.select_framebuffer(0u, 4u, 0x00u, 0x0800u, 256u, 256u, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(0xFFDC4018u)); // Solid blue (R=24, G=64, B=220, A=255)
    VkImage     scene_img = VK_NULL_HANDLE, v_img = VK_NULL_HANDLE;
    VkImageView scene_iv  = VK_NULL_HANDLE, v_view = VK_NULL_HANDLE;
    uint32_t    sw = 0u, sh = 0u, vw = 0u, vh = 0u;
    CHECK_TRUE(gs.prepare_present_frame(0u, 4u, 0x00u, 256u, 256u, scene_img, scene_iv, sw, sh));
    CHECK_TRUE(gs.prepare_present_frame(ps2::host::Ps2VmRuntime::kUiVirtualFbp, 4u, 0x00u, 256u, 256u,
                                        v_img, v_view, vw, vh));
    CHECK_TRUE(fg.execute_frame(scene_img, sw, sh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                v_img, vw, vh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));
    std::vector<uint8_t> rgba{};
    CHECK_TRUE(fg.readback_final_sdr_rgba8(rgba));
    const std::size_t mid_px = (128u * 256u + 128u) * 4u;
    CHECK_TRUE(rgba[mid_px + 0u] < 40u && rgba[mid_px + 2u] > 180u); // Pure blue -> UI plane was transparent black!

    // 2. Host RGBA8 bindless textures + GsPrimitiveUiDrawer never touch guest vram_ssbo_
    ps2::sdk::PortSdkSuite sdk{};
    ps2::sdk::GsPrimitiveUiDrawer drawer;
    CHECK_TRUE(drawer.init(gs, sdk.l10n, sdk.prompt_icons, sdk.cursor));
    CHECK_TRUE(drawer.font_tex_id() != 0u);
    CHECK_TRUE(drawer.prompt_tex_id() != 0u);
    CHECK_TRUE(drawer.cursor_tex_id() != 0u);

    // Upload standard [0..255] host RGBA8 red texture (ps2_alpha_range=false), update in-place & test resize
    std::vector<uint8_t> red_255(16u * 16u * 4u, 0u);
    for (std::size_t i = 0u; i < 16u * 16u; ++i) {
        red_255[i * 4u + 0u] = 240u;
        red_255[i * 4u + 1u] = 24u;
        red_255[i * 4u + 2u] = 16u;
        red_255[i * 4u + 3u] = 255u;
    }
    const uint32_t host_slot_red = gs.upload_host_rgba8_texture(16u, 16u, red_255.data(), false, 0u);
    CHECK_TRUE(host_slot_red != 0u);
    CHECK_EQ(gs.upload_host_rgba8_texture(16u, 16u, red_255.data(), false, host_slot_red), host_slot_red);

    // Upload green texture with ps2_alpha_range=true (full UI alpha 255 preserved without hd_alpha_128), plus resize reuse
    std::vector<uint8_t> green_small(16u * 16u * 4u, 0u);
    const uint32_t host_slot_green = gs.upload_host_rgba8_texture(16u, 16u, green_small.data(), true, 0u);
    CHECK_TRUE(host_slot_green != 0u && host_slot_green != host_slot_red);
    std::vector<uint8_t> green_ui(32u * 32u * 4u, 0u);
    for (std::size_t i = 0u; i < 32u * 32u; ++i) {
        green_ui[i * 4u + 0u] = 20u;
        green_ui[i * 4u + 1u] = 228u;
        green_ui[i * 4u + 2u] = 32u;
        green_ui[i * 4u + 3u] = 255u;
    }
    CHECK_EQ(gs.upload_host_rgba8_texture(32u, 32u, green_ui.data(), true, host_slot_green), host_slot_green);

    // Verify guest 4 MiB vram_ssbo_ remained 100% zero after SDK atlas & host RGBA8 uploads!
    std::vector<uint8_t> vram_check(4u * 1024u * 1024u, 0xAAu);
    CHECK_TRUE(gs.download_vram_raw(vram_check.data(), vram_check.size()));
    CHECK_EQ(std::memcmp(vram_check.data(), zero_vram.data(), zero_vram.size()), 0);

    // 3. Draw ps2_alpha_range=false red sprite on FBP=0 with PS2 alpha blend (ABE=1, C=As, vertex alpha 0x80)
    //    -> MUST use Fast-ROP (slot_max_alpha_ scaled 255 -> 128) and blend solid red over blue!
    CHECK_TRUE(gs.select_framebuffer(0u, 4u, 0x00u, 0x0800u, 256u, 256u, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(0xFFDC4018u));

    ps2::gs_vk::GsContextRegs regs{};
    regs.iip             = false;
    regs.tme             = true;
    regs.tcc             = true;
    regs.tfx             = 0u;
    regs.abe_enabled     = true;
    regs.alpha_a         = 0u;
    regs.alpha_b         = 1u;
    regs.alpha_c         = 0u;
    regs.alpha_d         = 1u;
    regs.zte_enabled     = false;
    regs.clamp_region[2] = 255u << 16u;
    regs.clamp_region[3] = 255u << 16u;

    ps2::gs_vk::GsVertexHighRes r0{}, r1{};
    r0.pos_xy[0] = 16.0f;  r0.pos_xy[1] = 16.0f;  r0.pos_z = 1.0f; r0.q = 1.0f;
    r0.st[0] = 0.0f;       r0.st[1] = 0.0f;       r0.rgba = 0x80808080u;
    r1.pos_xy[0] = 112.0f; r1.pos_xy[1] = 112.0f; r1.pos_z = 1.0f; r1.q = 1.0f;
    r1.st[0] = 1.0f;       r1.st[1] = 1.0f;       r1.rgba = 0x80808080u;

    gs.submit_sprite(regs, r0, r1, 0.0f, 0.0f, host_slot_red, 0u, 0u, 16u, 16u);
    CHECK_TRUE(gs.prepare_present_frame(0u, 4u, 0x00u, 256u, 256u, scene_img, scene_iv, sw, sh));
    CHECK_TRUE(gs.telemetry().fast_rop_draws >= 1u); // Proves ps2_alpha_range=false scaled slot_max_alpha_ to 128!

    // 4. Draw green sprite onto virtual UI_2D FB (0x8000u), then write guest VRAM page 0 (dbp=0).
    //    If mark_pages_written masked 0x8000u & 0x3FFFu -> 0, UI FB rtt_valid would be invalidated and clear to black!
    CHECK_TRUE(gs.select_framebuffer(ps2::host::Ps2VmRuntime::kUiVirtualFbp, 4u, 0x00u,
                                     ps2::host::Ps2VmRuntime::kUiVirtualZbp, 256u, 256u, 0x31u));
    CHECK_TRUE(gs.clear_active_framebuffer(0x00000000u));

    ps2::gs_vk::GsContextRegs ui_regs = regs;
    ui_regs.abe_enabled = false; // Raw UI alpha [0..255] written directly to UI_2D FB for VkFrameGraph ui_compose

    ps2::gs_vk::GsVertexHighRes g0{}, g1{};
    g0.pos_xy[0] = 144.0f; g0.pos_xy[1] = 144.0f; g0.pos_z = 1.0f; g0.q = 1.0f;
    g0.st[0] = 0.0f;       g0.st[1] = 0.0f;       g0.rgba = 0x80808080u;
    g1.pos_xy[0] = 240.0f; g1.pos_xy[1] = 240.0f; g1.pos_z = 1.0f; g1.q = 1.0f;
    g1.st[0] = 1.0f;       g1.st[1] = 1.0f;       g1.rgba = 0x80808080u;
    gs.submit_sprite(ui_regs, g0, g1, 0.0f, 0.0f, host_slot_green, 0u,
                     static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D), 32u, 32u);

    // Upload 64x32 block to guest VRAM page 0 (dbp=0) — must NOT invalidate virtual FBP 0x8000u!
    std::vector<uint8_t> page0_data(64u * 32u * 4u, 0x7Fu);
    CHECK_TRUE(gs.upload_vram_swizzled(0u, 1u, 0x00u, 0u, 0u, 64u, 32u, page0_data.data(), page0_data.size()));

    // copy_vram_local_to_local with virtual FBP must be safely ignored without touching HD caches
    bool handled_hd = true;
    CHECK_TRUE(gs.copy_vram_local_to_local(ps2::host::Ps2VmRuntime::kUiVirtualFbp, 4u, 0x00u, 0u, 0u,
                                           0u, 4u, 0x00u, 0u, 0u, 64u, 32u, &handled_hd));
    CHECK_TRUE(!handled_hd);

    CHECK_TRUE(gs.prepare_present_frame(ps2::host::Ps2VmRuntime::kUiVirtualFbp, 4u, 0x00u, 256u, 256u,
                                        v_img, v_view, vw, vh));
    CHECK_TRUE(fg.execute_frame(scene_img, sw, sh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                v_img, vw, vh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1.0f, true));
    CHECK_TRUE(fg.readback_final_sdr_rgba8(rgba));

    // Pixel (64, 64): solid red from ps2_alpha_range=false Fast-ROP draw on FBP=0
    const std::size_t red_px = (64u * 256u + 64u) * 4u;
    CHECK_TRUE(rgba[red_px + 0u] > 200u && rgba[red_px + 1u] < 50u && rgba[red_px + 2u] < 50u);
    // Pixel (192, 192): solid green from virtual UI_2D FBP (0x8000u) surviving guest VRAM page-0 write!
    const std::size_t green_px = (192u * 256u + 192u) * 4u;
    CHECK_TRUE(rgba[green_px + 1u] > 200u && rgba[green_px + 0u] < 50u && rgba[green_px + 2u] < 50u);
    // Pixel (200, 40): untouched blue background from FBP=0
    const std::size_t blue_px = (40u * 256u + 200u) * 4u;
    CHECK_TRUE(rgba[blue_px + 2u] > 180u && rgba[blue_px + 0u] < 40u);

    gs.wait_idle();
    CHECK_EQ(gs.validation_error_count(), 0u);

    fg.shutdown();
    gs.shutdown();
    std::cout << "[INFO] Test 7 passed: Virtual UI_2D FBP isolation, Fast-ROP host RGBA8 pixel readback & 0 VRAM pollution\n";
#else
    std::cout << "[INFO] Test 7 skipped (no Vulkan headers)\n";
#endif
}

// ============================================================================
// Test 8: Double-Buffered DISPFB Frontbuffer Presentation (sceGsSwapDBuff)
// ============================================================================
#if PS2_HAS_VULKAN_HEADERS
std::vector<uint8_t> build_solid_sprite_gif(uint32_t fbp_page,
                                            uint32_t fbw_64px,
                                            uint32_t zbp_page,
                                            uint32_t x0,
                                            uint32_t y0,
                                            uint32_t x1,
                                            uint32_t y1,
                                            uint8_t  r,
                                            uint8_t  g,
                                            uint8_t  b,
                                            uint8_t  a) {
    std::vector<uint8_t> gif{};
    // Configure FRAME_1, ZBUF_1, SCISSOR_1, XYOFFSET_1, TEST_1 (ZTE=0)
    push_qw(gif, make_giftag(5u, false, false, 0u, 0u, 1u), 0x000000000000000EULL);
    push_qw(gif, static_cast<uint64_t>(fbp_page & 0x1FFu) | (static_cast<uint64_t>(fbw_64px & 0x3Fu) << 16u), 0x4Cu);
    push_qw(gif, static_cast<uint64_t>(zbp_page & 0x1FFu) | (0x01ULL << 24u), 0x4Eu);
    push_qw(gif, (0ULL) | (639ULL << 16u) | (0ULL << 32u) | (447ULL << 48u), 0x40u);
    push_qw(gif, 0ULL, 0x18u);
    push_qw(gif, 0ULL, 0x47u);

    // Emit untextured opaque Sprite (PRIM=6, PRE=1, PACKED RGBAQ + XYZ2)
    push_qw(gif, make_giftag(2u, true, true, 0x0006u, 0u, 2u), 0x0000000000000051ULL);
    push_qw_u32(gif, r, g, b, a);
    push_qw_u32(gif, x0 << 4u, y0 << 4u, 0u, 0u);
    push_qw_u32(gif, r, g, b, a);
    push_qw_u32(gif, x1 << 4u, y1 << 4u, 0u, 0u);
    return gif;
}
#endif

void test_vm_runtime_double_buffered_dispfb_presentation() {
#if PS2_HAS_VULKAN_HEADERS
    std::cout << "[Test 8] Ps2VmRuntime Double-Buffered DISPFB Frontbuffer Presentation (sceGsSwapDBuff)...\n";

    auto vm_ptr = std::make_unique<ps2::host::Ps2VmRuntime>();
    auto& vm    = *vm_ptr;
    ps2::host::VmBootConfig cfg{};
    cfg.fb_width          = 640u;
    cfg.fb_height         = 448u;
    cfg.upscale_factor    = 1.0f;
    cfg.widescreen        = ps2::host::WidescreenMode::Aspect4_3;
    cfg.widescreen_aspect = 4.0f / 3.0f;
    cfg.hdr_mode          = ps2::host::HdrOutputMode::Sdr;
    cfg.headless          = true;
    cfg.enable_vulkan     = true;
    cfg.enable_validation = true;
    cfg.enable_fast_rop   = true;
    cfg.enable_audio_sink = false;
    CHECK_TRUE(vm.init(cfg));
    CHECK_TRUE(vm.is_vulkan_initialized());

    constexpr uint32_t kBuf0Page = 0u;    // FBP = 0x0000
    constexpr uint32_t kBuf1Page = 70u;   // FBP = 0x08C0 (640x448 PSMCT32 = 70 pages)
    constexpr uint32_t kZbufPage = 140u;  // ZBP = 0x1180
    constexpr uint32_t kFbw      = 10u;   // 640 / 64

    auto make_dispfb = [](uint32_t fbp_page, uint32_t fbw, uint32_t psm) -> uint64_t {
        return static_cast<uint64_t>(fbp_page & 0x1FFu) |
               (static_cast<uint64_t>(fbw & 0x3Fu) << 9u) |
               (static_cast<uint64_t>(psm & 0x1Fu) << 15u);
    };

    const uint32_t out_w   = vm.frame_graph().config().scene_w;
    const uint32_t out_h   = vm.frame_graph().config().scene_h;
    const std::size_t mid  = (static_cast<std::size_t>(out_h / 2u) * out_w + (out_w / 2u)) * 4u;
    std::vector<uint8_t> rgba{};

    // Frame 0: Draw bright RED into frontbuffer Buf0, point PMODE.EN2 + DISPFB2 -> Buf0,
    //          then immediately clear backbuffer Buf1 to pure BLACK (updates last_world_fbp_ to Buf1).
    vm.set_vblank_callback([&](ps2::host::Ps2VmRuntime& r, uint64_t vblank_idx) {
        auto& gsp = r.arena().mmio().gs_priv();
        if (vblank_idx == 0u) {
            const auto draw_red   = build_solid_sprite_gif(kBuf0Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 232u, 24u, 20u, 0x80u);
            const auto clear_blk  = build_solid_sprite_gif(kBuf1Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 0u, 0u, 0u, 0x80u);
            r.process_gif_packet(draw_red.data(), draw_red.size(), 0u);
            gsp.pmode   = 0x0062ULL; // EN2=1
            gsp.dispfb1 = 0ULL;
            gsp.dispfb2 = make_dispfb(kBuf0Page, kFbw, 0u);
            r.process_gif_packet(clear_blk.data(), clear_blk.size(), 0u);
        } else if (vblank_idx == 1u) {
            // Frame 1: Swap buffers — draw bright GREEN into Buf1, point DISPFB2 -> Buf1, clear Buf0 to BLACK
            const auto draw_grn  = build_solid_sprite_gif(kBuf1Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 20u, 224u, 32u, 0x80u);
            const auto clear_blk = build_solid_sprite_gif(kBuf0Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 0u, 0u, 0u, 0x80u);
            r.process_gif_packet(draw_grn.data(), draw_grn.size(), 0u);
            gsp.pmode   = 0x0062ULL; // EN2=1
            gsp.dispfb2 = make_dispfb(kBuf1Page, kFbw, 0u);
            r.process_gif_packet(clear_blk.data(), clear_blk.size(), 0u);
        } else if (vblank_idx == 2u) {
            // Frame 2: Verify Circuit 1 (PMODE.EN1=1 + DISPFB1 -> Buf0) presents bright BLUE even after Buf1 black clear
            const auto draw_blu  = build_solid_sprite_gif(kBuf0Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 24u, 48u, 236u, 0x80u);
            const auto clear_blk = build_solid_sprite_gif(kBuf1Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 0u, 0u, 0u, 0x80u);
            r.process_gif_packet(draw_blu.data(), draw_blu.size(), 0u);
            gsp.pmode   = 0x0061ULL; // EN1=1, EN2=0
            gsp.dispfb1 = make_dispfb(kBuf0Page, kFbw, 0u);
            gsp.dispfb2 = make_dispfb(kBuf1Page, kFbw, 0u); // Disabled circuit points at cleared backbuffer
            r.process_gif_packet(clear_blk.data(), clear_blk.size(), 0u);
        } else if (vblank_idx == 3u) {
            // Frame 3: Dual-circuit PMODE (EN1=1, EN2=1) with unconfigured DISPFB2==0 and valid DISPFB1 -> Buf1
            //          must present Buf1 (MAGENTA), NOT black Buf0!
            const auto draw_mag  = build_solid_sprite_gif(kBuf1Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 224u, 28u, 220u, 0x80u);
            const auto clear_blk = build_solid_sprite_gif(kBuf0Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 0u, 0u, 0u, 0x80u);
            r.process_gif_packet(draw_mag.data(), draw_mag.size(), 0u);
            gsp.pmode   = 0x0063ULL; // EN1=1, EN2=1
            gsp.dispfb1 = make_dispfb(kBuf1Page, kFbw, 0u);
            gsp.dispfb2 = 0ULL; // Unconfigured circuit 2
            r.process_gif_packet(clear_blk.data(), clear_blk.size(), 0u);
        } else if (vblank_idx == 4u) {
            // Frame 4: Dual-circuit PMODE with SLBG=1 (bit 7) prefers DISPFB1 (CYAN) over DISPFB2 (black Buf0)
            const auto draw_cyn  = build_solid_sprite_gif(kBuf1Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 24u, 224u, 232u, 0x80u);
            const auto clear_blk = build_solid_sprite_gif(kBuf0Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 0u, 0u, 0u, 0x80u);
            r.process_gif_packet(draw_cyn.data(), draw_cyn.size(), 0u);
            gsp.pmode   = 0x00E3ULL; // EN1=1, EN2=1, SLBG=1
            gsp.dispfb1 = make_dispfb(kBuf1Page, kFbw, 0u);
            gsp.dispfb2 = make_dispfb(kBuf0Page, kFbw, 0u);
            r.process_gif_packet(clear_blk.data(), clear_blk.size(), 0u);
        } else {
            // Frame 5: Single-buffered fallback when pmode==0 && dispfb1==0 && dispfb2==0 presents last_world_fbp_
            const auto draw_yel = build_solid_sprite_gif(kBuf1Page, kFbw, kZbufPage, 0u, 0u, 640u, 448u, 240u, 220u, 24u, 0x80u);
            gsp.pmode   = 0ULL;
            gsp.dispfb1 = 0ULL;
            gsp.dispfb2 = 0ULL;
            r.process_gif_packet(draw_yel.data(), draw_yel.size(), 0u);
        }
    });

    // Frame 0 -> RED frontbuffer (Buf0), NOT black backbuffer (Buf1)
    (void)vm.step_frame(0u, true);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 0u] > 180u && rgba[mid + 1u] < 60u && rgba[mid + 2u] < 60u);

    // Frame 1 -> GREEN frontbuffer (Buf1), NOT black backbuffer (Buf0)
    (void)vm.step_frame(0u, true);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 1u] > 180u && rgba[mid + 0u] < 60u && rgba[mid + 2u] < 60u);

    // Frame 2 -> BLUE frontbuffer via PMODE.EN1 / DISPFB1 (ignoring disabled DISPFB2 black backbuffer)
    (void)vm.step_frame(0u, true);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 2u] > 180u && rgba[mid + 0u] < 60u && rgba[mid + 1u] < 80u);

    // Frame 3 -> MAGENTA frontbuffer via DISPFB1 when EN1=1, EN2=1 and DISPFB2==0
    (void)vm.step_frame(0u, true);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 0u] > 180u && rgba[mid + 1u] < 60u && rgba[mid + 2u] > 180u);

    // Frame 4 -> CYAN frontbuffer via DISPFB1 when EN1=1, EN2=1 and SLBG=1
    (void)vm.step_frame(0u, true);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 0u] < 60u && rgba[mid + 1u] > 180u && rgba[mid + 2u] > 180u);

    // Frame 5 -> YELLOW via last_world_fbp_ fallback when PMODE/DISPFB1/DISPFB2 == 0
    (void)vm.step_frame(0u, true);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 0u] > 180u && rgba[mid + 1u] > 180u && rgba[mid + 2u] < 60u);

    CHECK_EQ(vm.gs_renderer().validation_error_count(), 0u);
    vm.shutdown();

    // Also verify 16:9 widescreen VRAM-only DISPFB surface (FMV/splash) avoids stride-wrap corruption!
    {
        auto vm_ws_ptr = std::make_unique<ps2::host::Ps2VmRuntime>();
        auto& vm_ws    = *vm_ws_ptr;
        ps2::host::VmBootConfig ws_cfg = cfg;
        ws_cfg.widescreen        = ps2::host::WidescreenMode::Aspect16_9;
        ws_cfg.widescreen_aspect = 16.0f / 9.0f;
        CHECK_TRUE(vm_ws.init(ws_cfg));

        constexpr uint32_t kFmvPage = 160u; // FBP = 0x1400 (5120 blocks), disjoint from FBP=0
        constexpr uint32_t kFmvFbp  = kFmvPage << 5u;
        // Upload 640x448 warm orange RGBA8 splash directly into guest VRAM (top half orange, right edge orange)
        std::vector<uint8_t> splash(640u * 448u * 4u, 0u);
        for (std::size_t i = 0u; i < 640u * 448u; ++i) {
            splash[i * 4u + 0u] = 236u;
            splash[i * 4u + 1u] = 128u;
            splash[i * 4u + 2u] = 24u;
            splash[i * 4u + 3u] = 0x80u;
        }
        CHECK_TRUE(vm_ws.gs_renderer().upload_vram_swizzled(
            kFmvFbp, kFbw, 0x00u, 0u, 0u, 640u, 448u, splash.data(), splash.size()));
        auto& gsp_ws = vm_ws.arena().mmio().gs_priv();
        // Standard NTSC 480i FIELD mode (INT=1, FFMD=0 -> smode2=0x1) with DISPLAY2 DH=447, MAGV=0, DW=2559, MAGH=3:
        // FIELD reads alternating lines from a full-height 640x448 FB (must NOT halve to 224!).
        const uint64_t display_640x448 =
            (3ULL << 23u) | (0ULL << 27u) | (2559ULL << 32u) | (447ULL << 44u);
        gsp_ws.pmode    = 0x0062ULL;
        gsp_ws.smode2   = 0x0001ULL; // INT=1, FFMD=0 (FIELD)
        gsp_ws.dispfb2  = make_dispfb(kFmvPage, kFbw, 0u);
        gsp_ws.display2 = display_640x448;

        const auto ws_st = vm_ws.step_frame(0u, true);
        CHECK_EQ(ws_st.scene_w, 640u); // Resolved from DISPFB2 pitch (10*64=640), NOT 852!
        CHECK_EQ(ws_st.scene_h, 448u); // Full-height 480i FIELD mode preserved!
        std::vector<uint8_t> ws_rgba{};
        CHECK_TRUE(vm_ws.readback_final_sdr_rgba8(ws_rgba));
        const uint32_t ws_w = vm_ws.frame_graph().config().scene_w;
        const uint32_t ws_h = vm_ws.frame_graph().config().scene_h;
        const std::size_t right_edge = (static_cast<std::size_t>(ws_h * 3u / 4u) * ws_w + (ws_w - 16u)) * 4u;
        CHECK_TRUE(ws_rgba[right_edge + 0u] > 180u && ws_rgba[right_edge + 1u] > 90u && ws_rgba[right_edge + 2u] < 60u);

        // Interlaced FRAME mode (INT=1, FFMD=1 -> smode2=0x3) with same DISPLAY2 DH=447 reads every line
        // from a half-height 640x224 FB -> scene_h must resolve to 224!
        gsp_ws.smode2 = 0x0003ULL; // INT=1, FFMD=1 (FRAME)
        const auto ws_frame_st = vm_ws.step_frame(0u, true);
        CHECK_EQ(ws_frame_st.scene_w, 640u);
        CHECK_EQ(ws_frame_st.scene_h, 224u);

        CHECK_EQ(vm_ws.gs_renderer().validation_error_count(), 0u);
        vm_ws.shutdown();
    }

    std::cout << "[INFO] Test 8 passed: DISPFB2 ping-pong, DISPFB1/SLBG, 16:9 VRAM splash & single-buffer fallback verified\n";
#else
    std::cout << "[INFO] Test 8 skipped (no Vulkan headers)\n";
#endif
}

// ============================================================================
// Test 9: Lazy Virtual UI_2D Activation & Combined World+UI Telemetry
// ============================================================================
void test_vm_runtime_lazy_ui_overlay_and_combined_telemetry() {
#if PS2_HAS_VULKAN_HEADERS
    std::cout << "[Test 9] Ps2VmRuntime Lazy Virtual UI_2D Target & Combined World+UI Telemetry...\n";

    auto vm_ptr = std::make_unique<ps2::host::Ps2VmRuntime>();
    auto& vm    = *vm_ptr;
    ps2::host::VmBootConfig cfg{};
    cfg.fb_width          = 640u;
    cfg.fb_height         = 448u;
    cfg.upscale_factor    = 1.0f;
    cfg.widescreen        = ps2::host::WidescreenMode::Aspect4_3;
    cfg.widescreen_aspect = 4.0f / 3.0f;
    cfg.hdr_mode          = ps2::host::HdrOutputMode::Sdr;
    cfg.headless          = true;
    cfg.enable_vulkan     = true;
    cfg.enable_validation = true;
    cfg.enable_fast_rop   = true;
    cfg.enable_audio_sink = false;
    CHECK_TRUE(vm.init(cfg));
    CHECK_TRUE(vm.is_vulkan_initialized());

    ps2::sdk::PortSdkSuite sdk{};
    ps2::sdk::GsPrimitiveUiDrawer drawer;
    CHECK_TRUE(drawer.init(vm.gs_renderer(), sdk.l10n, sdk.prompt_icons, sdk.cursor));
    drawer.set_viewport_scissor(640u, 448u);

    bool     draw_guest_ui       = false;
    bool     draw_host_ui        = false;
    bool     bump_cursor_mid_ui  = false;
    uint32_t overlay_cb_calls    = 0u;

    vm.set_vblank_callback([&](ps2::host::Ps2VmRuntime& r, uint64_t) {
        // Draw blue world background sprite onto FBP=0
        const auto world_gif = build_solid_sprite_gif(0u, 10u, 70u, 0u, 0u, 640u, 448u, 24u, 64u, 220u, 0x80u);
        r.process_gif_packet(world_gif.data(), world_gif.size(), 0u);
        if (draw_guest_ui) {
            const auto guest_ui_gif = build_solid_sprite_gif(0u, 10u, 70u, 32u, 32u, 160u, 128u, 245u, 245u, 245u, 0x80u);
            r.process_gif_packet(guest_ui_gif.data(), guest_ui_gif.size(),
                                 static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D));
        }
    });

    // Registered host overlay callback that draws nothing when draw_host_ui == false,
    // and draws via GsPrimitiveUiDrawer without calling ensure_ui_target_selected() manually.
    vm.set_ui_overlay_callback([&](ps2::host::Ps2VmRuntime&) {
        ++overlay_cb_calls;
        if (draw_host_ui) {
            drawer.draw_rect(220.0f, 160.0f, 200.0f, 128.0f, 0xFFFFFFFFu);
            if (bump_cursor_mid_ui) {
                std::vector<uint8_t> custom_cursor(32u * 32u * 4u, 0u);
                for (std::size_t i = 0u; i < 32u * 32u; ++i) {
                    custom_cursor[i * 4u + 0u] = 24u;
                    custom_cursor[i * 4u + 1u] = 236u;
                    custom_cursor[i * 4u + 2u] = 32u;
                    custom_cursor[i * 4u + 3u] = 255u;
                }
                sdk.cursor.set_custom_rgba8(custom_cursor.data(), 0.0f, 0.0f);
                drawer.draw_uv_quad(ps2::sdk::AtlasKind::Cursor, 480.0f, 320.0f, 64.0f, 64.0f,
                                    0.75f, 0.0f, 1.0f, 1.0f, 0xFFFFFFFFu);
            }
        }
    });

    const uint32_t out_w  = vm.frame_graph().config().scene_w;
    const uint32_t out_h  = vm.frame_graph().config().scene_h;
    const std::size_t mid = (static_cast<std::size_t>(out_h / 2u) * out_w + (out_w / 2u)) * 4u;
    std::vector<uint8_t> rgba{};

    // A. Idle overlay frame: callback registered but draws 0 primitives -> ui_w==0, 1 submit, world telemetry preserved,
    //    and kUiVirtualFbp never allocated/cleared!
    const uint64_t frames_before_idle = vm.gs_renderer().telemetry().total_frames;
    const auto st_idle = vm.step_frame(0u, true);
    CHECK_EQ(overlay_cb_calls, 1u);
    CHECK_EQ(st_idle.ui_w, 0u);
    CHECK_EQ(st_idle.ui_h, 0u);
    CHECK_TRUE(st_idle.scene_w > 0u && st_idle.scene_h > 0u);
    CHECK_TRUE(!vm.gs_renderer().has_display_surface(ps2::host::Ps2VmRuntime::kUiVirtualFbp, 10u, 0u, 640u, 448u));
    const auto tel_idle = vm.gs_renderer().telemetry();
    CHECK_EQ(tel_idle.total_frames, frames_before_idle + 1u);
    CHECK_TRUE(tel_idle.fast_rop_draws > 0u);
    CHECK_TRUE(tel_idle.frame_draws > 0u);
    CHECK_TRUE(tel_idle.frame_render_passes >= 1u);
    CHECK_TRUE(tel_idle.frame_segments >= 1u);
    CHECK_EQ(vm.last_gs_telemetry().fast_rop_draws, tel_idle.fast_rop_draws);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 2u] > 180u && rgba[mid + 0u] < 60u); // Pure blue world

    // B. Active host overlay frame: lazy hook selects & clears kUiVirtualFbp on first sprite;
    //    world + UI telemetry counters are accumulated rather than overwritten!
    draw_host_ui = true;
    const uint64_t frames_before_active = vm.gs_renderer().telemetry().total_frames;
    const auto st_active = vm.step_frame(0u, true);
    CHECK_EQ(overlay_cb_calls, 2u);
    CHECK_TRUE(st_active.ui_w > 0u && st_active.ui_h > 0u);
    const auto tel_active = vm.gs_renderer().telemetry();
    CHECK_EQ(tel_active.total_frames, frames_before_active + 2u);
    CHECK_TRUE(tel_active.fast_rop_draws > tel_idle.fast_rop_draws);
    CHECK_TRUE(tel_active.frame_draws > tel_idle.frame_draws);
    CHECK_TRUE(tel_active.frame_render_passes >= tel_idle.frame_render_passes + 1u);
    CHECK_TRUE(tel_active.frame_segments >= tel_idle.frame_segments + 1u);
    CHECK_EQ(vm.last_gs_telemetry().fast_rop_draws, tel_active.fast_rop_draws);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 0u] > 220u && rgba[mid + 1u] > 220u && rgba[mid + 2u] > 220u); // White centered overlay

    // C. Back to idle frame: overlay closes -> ui_w==0, single submit, stale white overlay disappears!
    draw_host_ui = false;
    const uint64_t frames_before_reidle = vm.gs_renderer().telemetry().total_frames;
    const auto st_reidle = vm.step_frame(0u, true);
    CHECK_EQ(st_reidle.ui_w, 0u);
    CHECK_EQ(st_reidle.ui_h, 0u);
    CHECK_EQ(vm.gs_renderer().telemetry().total_frames, frames_before_reidle + 1u);
    CHECK_TRUE(vm.gs_renderer().telemetry().fast_rop_draws > 0u);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[mid + 2u] > 180u && rgba[mid + 0u] < 60u); // World restored, overlay gone

    // D. Guest UI_2D drawn + idle host overlay callback: UI present runs with 0 new host draws,
    //    yet combined telemetry preserves world+guest-UI fast_rop_draws > 0 instead of overwriting with 0!
    draw_guest_ui = true;
    const auto st_guest_ui = vm.step_frame(0u, true);
    CHECK_TRUE(st_guest_ui.ui_w > 0u && st_guest_ui.ui_h > 0u);
    CHECK_TRUE(vm.gs_renderer().telemetry().fast_rop_draws >= tel_idle.fast_rop_draws);
    CHECK_TRUE(vm.gs_renderer().telemetry().frame_draws > tel_idle.frame_draws);
    CHECK_EQ(vm.last_gs_telemetry().fast_rop_draws, vm.gs_renderer().telemetry().fast_rop_draws);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    const std::size_t corner_px = (static_cast<std::size_t>(80u) * out_w + 80u) * 4u;
    CHECK_TRUE(rgba[corner_px + 0u] > 220u && rgba[corner_px + 1u] > 220u && rgba[corner_px + 2u] > 220u);

    // E. Simultaneous guest UI_2D + active host overlay + mid-overlay cursor atlas upload:
    //    both guest HUD (corner) and host overlay (center) + green cursor (bottom-right) must survive
    //    without wiping guest UI or dropping pre-flush draw_rect() from combined telemetry!
    draw_guest_ui      = true;
    draw_host_ui       = true;
    bump_cursor_mid_ui = true;
    const auto st_both = vm.step_frame(0u, true);
    CHECK_TRUE(st_both.ui_w > 0u && st_both.ui_h > 0u);
    CHECK_EQ(vm.gs_renderer().telemetry().frame_draws, tel_idle.frame_draws + 6u); // +guest UI (2) +draw_rect (2) +cursor (2)
    CHECK_EQ(vm.gs_renderer().telemetry().fast_rop_draws, tel_idle.fast_rop_draws + 2u); // +guest UI +draw_rect (pre-flush preserved!)
    CHECK_EQ(vm.gs_renderer().telemetry().fast_rop_draws + vm.gs_renderer().telemetry().rov_fallback_draws,
             tel_idle.fast_rop_draws + 3u);
    CHECK_EQ(vm.last_gs_telemetry().fast_rop_draws, vm.gs_renderer().telemetry().fast_rop_draws);
    CHECK_EQ(vm.last_gs_telemetry().frame_draws, vm.gs_renderer().telemetry().frame_draws);
    CHECK_TRUE(vm.readback_final_sdr_rgba8(rgba));
    CHECK_TRUE(rgba[corner_px + 0u] > 220u && rgba[corner_px + 1u] > 220u && rgba[corner_px + 2u] > 220u);
    CHECK_TRUE(rgba[mid + 0u] > 220u && rgba[mid + 1u] > 220u && rgba[mid + 2u] > 220u);
    const std::size_t cursor_px = (static_cast<std::size_t>(352u) * out_w + 512u) * 4u;
    CHECK_TRUE(rgba[cursor_px + 1u] > 180u && rgba[cursor_px + 0u] < 80u && rgba[cursor_px + 2u] < 80u);

    // F. Pure host overlay (draw_guest_ui = false) + mid-overlay cursor atlas upload:
    //    verifies pre-flush host draw_rect() is NOT dropped from UI pass Fast-ROP telemetry!
    draw_guest_ui      = false;
    draw_host_ui       = true;
    bump_cursor_mid_ui = true;
    const auto st_host_mid_flush = vm.step_frame(0u, true);
    CHECK_TRUE(st_host_mid_flush.ui_w > 0u && st_host_mid_flush.ui_h > 0u);
    CHECK_EQ(vm.gs_renderer().telemetry().frame_draws, tel_idle.frame_draws + 4u); // +draw_rect (2) +cursor (2)
    CHECK_EQ(vm.gs_renderer().telemetry().fast_rop_draws, tel_idle.fast_rop_draws + 1u); // +draw_rect preserved across flush!
    CHECK_EQ(vm.gs_renderer().telemetry().fast_rop_draws + vm.gs_renderer().telemetry().rov_fallback_draws,
             tel_idle.fast_rop_draws + 2u);
    CHECK_EQ(vm.last_gs_telemetry().fast_rop_draws, vm.gs_renderer().telemetry().fast_rop_draws);
    CHECK_EQ(vm.last_gs_telemetry().frame_draws, vm.gs_renderer().telemetry().frame_draws);

    CHECK_EQ(vm.gs_renderer().validation_error_count(), 0u);
    vm.shutdown();
    std::cout << "[INFO] Test 9 passed: Lazy UI_2D skip (0 clears, 1 submit), active overlay, guest+host UI & combined telemetry verified\n";
#else
    std::cout << "[INFO] Test 9 skipped (no Vulkan headers)\n";
#endif
}

// ============================================================================
// Test 10: Native 16 KiB EE Scratchpad PT_LOAD Support (ElfImage + Ps2VmRuntime)
// ============================================================================
void test_ee_scratchpad_pt_load_rdram_isolation_and_bounds() {
    std::cout << "[Test 10] Native 16 KiB EE Scratchpad PT_LOAD (BSS + Payload + Bounds Rejection)...\n";

    ps2::host::Ps2VmRuntime vm;
    ps2::host::VmBootConfig cfg{};
    cfg.enable_vulkan     = false;
    cfg.enable_audio_sink = false;
    CHECK_TRUE(vm.init(cfg));

    constexpr uint32_t kRdramVaddr = 0x00100000u;
    constexpr uint32_t kRdramMemsz = 0x00001000u;
    constexpr uint32_t kGpVal      = 0x00440000u;
    std::vector<uint8_t> rdram_payload(0x100u, 0x33u);
    rdram_payload[0] = 0x08u;
    rdram_payload[1] = 0x00u;
    rdram_payload[2] = 0xE0u;
    rdram_payload[3] = 0x03u; // JR $ra

    // Case A: Normal RDRAM PT_LOAD + full 16 KiB BSS-only Scratchpad PT_LOAD (0x70000000)
    {
        const auto elf = build_synthetic_ee_elf_multi_phdr(
            kRdramVaddr, kGpVal,
            {
                SyntheticPhdrSpec{kRdramVaddr, kRdramMemsz, 7u, rdram_payload, 0u},
                SyntheticPhdrSpec{0x70000000u, ps2::ee::kFastMemScratchpadActive, 6u, {}, 0u},
            });

        ps2::recomp::ElfImage img{};
        std::string err;
        CHECK_TRUE(img.load_from_bytes(elf.data(), elf.size(), err));
        CHECK_EQ(img.segments().size(), 1u);
        CHECK_EQ(img.segments()[0].vaddr, kRdramVaddr);
        uint32_t w0 = 0u;
        CHECK_TRUE(img.read32(kRdramVaddr, w0));
        CHECK_EQ(w0, 0x03E00008u);

        // Fill low RDRAM[0..16384) with sentinel 0xA5 and Scratchpad[0..16384) with 0xDD
        std::memset(vm.arena().rdram_ptr(), 0xA5, ps2::ee::kFastMemScratchpadActive);
        std::memset(vm.arena().scratchpad_ptr(), 0xDD, ps2::ee::kFastMemScratchpadActive);

        const auto info = vm.load_elf_memory(elf.data(), elf.size());
        CHECK_TRUE(info.ok);
        CHECK_EQ(info.min_vaddr, kRdramVaddr);
        CHECK_EQ(info.max_loaded_end, kRdramVaddr + kRdramMemsz);
        CHECK_EQ(info.heap_start, kRdramVaddr + kRdramMemsz);
        CHECK_EQ(info.heap_end, 0x01FE0000u);
        CHECK_EQ(info.segments_loaded, 2u);

        // Verify Scratchpad zeroed and RDRAM[0..16384) completely untouched
        bool spr_all_zero = true;
        bool rdram_intact = true;
        for (uint32_t i = 0u; i < ps2::ee::kFastMemScratchpadActive; ++i) {
            if (vm.arena().scratchpad_ptr()[i] != 0x00u) spr_all_zero = false;
            if (vm.arena().rdram_ptr()[i] != 0xA5u)      rdram_intact = false;
        }
        CHECK_TRUE(spr_all_zero);
        CHECK_TRUE(rdram_intact);
    }

    // Case B: Initialized payload + trailing BSS in KUSEG (0x70000200) and KSEG3 alias (0xF0001000)
    {
        std::vector<uint8_t> spr_payload(0x100u, 0u);
        for (std::size_t i = 0u; i < spr_payload.size(); ++i) {
            spr_payload[i] = static_cast<uint8_t>((i * 7u + 0x11u) & 0xFFu);
        }
        std::vector<uint8_t> kseg3_payload(0x40u, 0x9Au);

        const auto elf = build_synthetic_ee_elf_multi_phdr(
            kRdramVaddr, kGpVal,
            {
                SyntheticPhdrSpec{kRdramVaddr, kRdramMemsz, 7u, rdram_payload, 0u},
                SyntheticPhdrSpec{0x70000200u, 0x0800u, 6u, spr_payload, 0u},
                SyntheticPhdrSpec{0xF0001000u, 0x0080u, 6u, kseg3_payload, 0u},
            });

        ps2::recomp::ElfImage img{};
        std::string err;
        CHECK_TRUE(img.load_from_bytes(elf.data(), elf.size(), err));
        CHECK_EQ(img.segments().size(), 1u);

        std::memset(vm.arena().rdram_ptr(), 0x5C, ps2::ee::kFastMemScratchpadActive);
        std::memset(vm.arena().scratchpad_ptr(), 0xEE, ps2::ee::kFastMemScratchpadActive);

        const auto info = vm.load_elf_memory(elf.data(), elf.size());
        CHECK_TRUE(info.ok);
        CHECK_EQ(info.min_vaddr, kRdramVaddr);
        CHECK_EQ(info.max_loaded_end, kRdramVaddr + kRdramMemsz);
        CHECK_EQ(info.segments_loaded, 3u);

        // Untouched prefix before 0x200 remains 0xEE
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x0000u], 0xEEu);
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x01FFu], 0xEEu);
        // Payload [0x200..0x300) copied verbatim
        for (uint32_t i = 0u; i < 0x100u; ++i) {
            CHECK_EQ(vm.arena().scratchpad_ptr()[0x0200u + i], spr_payload[i]);
        }
        // Trailing BSS [0x300..0xA00) zeroed
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x0300u], 0x00u);
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x09FFu], 0x00u);
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x0A00u], 0xEEu);
        // KSEG3 alias [0x1000..0x1040) payload + [0x1040..0x1080) zeroed
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x1000u], 0x9Au);
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x103Fu], 0x9Au);
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x1040u], 0x00u);
        CHECK_EQ(vm.arena().scratchpad_ptr()[0x107Fu], 0x00u);

        // Low RDRAM[0..16384) remains completely untouched
        bool rdram_intact = true;
        for (uint32_t i = 0u; i < ps2::ee::kFastMemScratchpadActive; ++i) {
            if (vm.arena().rdram_ptr()[i] != 0x5Cu) rdram_intact = false;
        }
        CHECK_TRUE(rdram_intact);
    }

    // Case C: Reject overflowing 20 KiB Scratchpad, partial overflow at 0x70003F00, and truncated payload
    {
        const auto elf_20k = build_synthetic_ee_elf_multi_phdr(
            kRdramVaddr, kGpVal,
            {
                SyntheticPhdrSpec{kRdramVaddr, kRdramMemsz, 7u, rdram_payload, 0u},
                SyntheticPhdrSpec{0x70000000u, 0x5000u, 6u, {}, 0u},
            });
        ps2::recomp::ElfImage img{};
        std::string err;
        CHECK_TRUE(!img.load_from_bytes(elf_20k.data(), elf_20k.size(), err));
        CHECK_TRUE(!vm.load_elf_memory(elf_20k.data(), elf_20k.size()).ok);

        const auto elf_partial = build_synthetic_ee_elf_multi_phdr(
            kRdramVaddr, kGpVal,
            {
                SyntheticPhdrSpec{kRdramVaddr, kRdramMemsz, 7u, rdram_payload, 0u},
                SyntheticPhdrSpec{0x70003F00u, 0x0200u, 6u, {}, 0u},
            });
        CHECK_TRUE(!img.load_from_bytes(elf_partial.data(), elf_partial.size(), err));
        CHECK_TRUE(!vm.load_elf_memory(elf_partial.data(), elf_partial.size()).ok);

        const auto elf_trunc = build_synthetic_ee_elf_multi_phdr(
            kRdramVaddr, kGpVal,
            {
                SyntheticPhdrSpec{kRdramVaddr, kRdramMemsz, 7u, rdram_payload, 0u},
                SyntheticPhdrSpec{0x70000000u, 0x4000u, 6u, {0x01u, 0x02u}, 0x2000u},
            });
        CHECK_TRUE(!img.load_from_bytes(elf_trunc.data(), elf_trunc.size(), err));
        CHECK_TRUE(!vm.load_elf_memory(elf_trunc.data(), elf_trunc.size()).ok);
    }

    vm.shutdown();
    std::cout << "[INFO] Test 10 passed: 16 KiB EE Scratchpad PT_LOAD (BSS + payload + KSEG3 + bounds rejection)\n";
}

} // namespace

int main() {
    test_ee_kernel_dispatch_opaque_dmac10ch_and_sif_bridge();
    test_irx_fnv1a_iop_code_hooks_and_spu2_buses();
    test_vm_runtime_elf_loader_vfs_overlay_and_sif_rpc();
    test_vm_runtime_graphics_vif1_vu1_gif_and_ui2d_isolation();
    test_vm_runtime_mpeg_hle_zero_ffmpeg_and_qa_dump();
    test_vm_runtime_queued_sif0_rend_fifo_under_dintr();
    test_vk_gs_virtual_ui_fbp_isolation_and_host_rgba8_textures();
    test_vm_runtime_double_buffered_dispfb_presentation();
    test_vm_runtime_lazy_ui_overlay_and_combined_telemetry();
    test_ee_scratchpad_pt_load_rdram_isolation_and_bounds();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_vm_runtime_tests (10/10 tests passed)\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_vm_runtime_tests (" << g_failures << " failure(s))\n";
    return 1;
}
