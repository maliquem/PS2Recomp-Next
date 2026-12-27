// tests/ps2_r5900_vu0_lifter_tests.cpp
// Phase 4B Test Suite (#12):
// - Test 1: SsaLifterCompiledCppParityVsInterpreter — emits multi-shard C++20 from stripped
//           multi-function ELF (64-bit scalar promoted + 128-bit MMI + non-IEEE 754 COP1 +
//           VU0 Macro + 5-way VSA switch + indirect JALR + SYSCALL), compiles standalone DLL
//           with clang++ -shared -std=c++20 -O2 -mavx2 -mfma -ffp-contract=off -Werror,
//           loads via LoadLibraryW + FlatFnTable, and asserts 100% bit-exact register & RDRAM
//           parity vs R5900RefInterpreter!
// - Test 2: StaticMmioFoldingShardingAndCommercialBenchmark — verifies static MMIO folding
//           (0x120000E0 & 0x10002000) with 0 VEH traps, tests ps2_next_recomp CLI + JSON report,
//           and benchmarks < 2.0 s combined analysis + C++20 emission on SLPM_620.98 & SLPM_653.78.
// - Test 3: Vu1MicroJitDynamicFallbackAndSelfModifyingMicrocode — verifies unregistered VLIW
//           microprogram execution (XTOP, 4x4 transform, FTOI4.xyz + MFIR.w ADC preserving shadow,
//           SQI, CLIPw + FCAND 4-cycle FlagPipe4, DIV + WAITQ, ERSQRT + MFP, IADDI->IBNE hazard,
//           XGKICK + parse_xgkick_stream, E-bit), JIT cache hit, SMC hash invalidation, AOT registry
//           priority, and VU0 Micro Mode (execute_vu0_micro) bridge.

#include "common/simd_ps2_math.hpp"
#include "ee/ee_context.hpp"
#include "ee/ee_kernel.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "ee/r5900_runtime_ops.hpp"
#include "recomp/elf_analyzer.hpp"
#include "recomp/r5900_decoder.hpp"
#include "recomp/ssa_lifter_emitter.hpp"
#include "sdk/hook_registry.hpp"
#include "vif_vu1/vu1_aot_registry.hpp"
#include "vif_vu1/vu1_context.hpp"
#include "vif_vu1/vu1_micro_jit.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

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

#define CHECK_NEAR(a, b, eps)                                                               \
    do {                                                                                    \
        const float _va = (a);                                                              \
        const float _vb = (b);                                                              \
        if (!(std::fabs(_va - _vb) <= (eps))) {                                             \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL " #a " (" << _va            \
                      << ") != " #b " (" << _vb << ")\n";                                   \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

// ============================================================================
// Process & Dynamic Library Helpers
// ============================================================================
std::filesystem::path find_clangxx() {
#if defined(PS2_CXX_COMPILER)
    {
        std::filesystem::path p(PS2_CXX_COMPILER);
        if (std::filesystem::exists(p)) return p;
    }
#endif
    const std::filesystem::path canonical = "C:/Users/Jael/.local/share/retcomm/toolchains/cmake-clang-v1/latest/bin/clang++.exe";
    if (std::filesystem::exists(canonical)) return canonical;
    return "clang++";
}

std::filesystem::path find_repo_include_dir() {
#if defined(PS2_SOURCE_DIR)
    return std::filesystem::path(PS2_SOURCE_DIR) / "include";
#else
    return std::filesystem::current_path() / "include";
#endif
}

std::filesystem::path find_cli_binary() {
#if defined(PS2_BINARY_DIR)
    const std::filesystem::path base(PS2_BINARY_DIR);
#if defined(_WIN32)
    if (std::filesystem::exists(base / "ps2_next_recomp.exe")) return base / "ps2_next_recomp.exe";
    if (std::filesystem::exists(base / "Release" / "ps2_next_recomp.exe")) return base / "Release" / "ps2_next_recomp.exe";
#else
    if (std::filesystem::exists(base / "ps2_next_recomp")) return base / "ps2_next_recomp";
#endif
#endif
#if defined(_WIN32)
    return std::filesystem::current_path() / "ps2_next_recomp.exe";
#else
    return std::filesystem::current_path() / "ps2_next_recomp";
#endif
}

int run_process_args(const std::filesystem::path& exe, const std::vector<std::string>& args, std::string& out_log) {
    out_log.clear();
#if defined(_WIN32)
    auto quote_arg = [](const std::string& s) -> std::string {
        if (s.find_first_of(" \t\"") == std::string::npos) return s;
        std::string r = "\"";
        for (char c : s) {
            if (c == '"') r += "\\\"";
            else r.push_back(c);
        }
        r.push_back('"');
        return r;
    };

    std::string cmd = quote_arg(exe.string());
    for (const auto& a : args) {
        cmd.push_back(' ');
        cmd += quote_arg(a);
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE pipe_r = nullptr;
    HANDLE pipe_w = nullptr;
    if (!CreatePipe(&pipe_r, &pipe_w, &sa, 0)) {
        out_log = "CreatePipe failed";
        return -1;
    }
    SetHandleInformation(pipe_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = pipe_w;
    si.hStdError  = pipe_w;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::vector<char> mutable_cmd(cmd.begin(), cmd.end());
    mutable_cmd.push_back('\0');

    const BOOL ok = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(pipe_w);
    if (!ok) {
        CloseHandle(pipe_r);
        out_log = "CreateProcessA failed for: " + cmd;
        return -1;
    }

    char chunk[4096];
    DWORD bytes_read = 0;
    while (ReadFile(pipe_r, chunk, sizeof(chunk), &bytes_read, nullptr) && bytes_read > 0) {
        out_log.append(chunk, bytes_read);
    }
    CloseHandle(pipe_r);

    WaitForSingleObject(pi.hProcess, 60000);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
#else
    std::string cmd = "\"" + exe.string() + "\"";
    for (const auto& a : args) {
        cmd += " \"" + a + "\"";
    }
    return std::system(cmd.c_str());
#endif
}

struct ScopedSharedLib {
#if defined(_WIN32)
    HMODULE mod = nullptr;
    bool load(const std::filesystem::path& p) {
        mod = LoadLibraryW(p.c_str());
        return mod != nullptr;
    }
    void* sym(const char* name) const {
        return (mod != nullptr) ? reinterpret_cast<void*>(GetProcAddress(mod, name)) : nullptr;
    }
    void unload() {
        if (mod != nullptr) {
            FreeLibrary(mod);
            mod = nullptr;
        }
    }
    ~ScopedSharedLib() { unload(); }
#else
    void* mod = nullptr;
    bool load(const std::filesystem::path& p) {
        mod = dlopen(p.c_str(), RTLD_NOW);
        return mod != nullptr;
    }
    void* sym(const char* name) const {
        return (mod != nullptr) ? dlsym(mod, name) : nullptr;
    }
    void unload() {
        if (mod != nullptr) {
            dlclose(mod);
            mod = nullptr;
        }
    }
    ~ScopedSharedLib() { unload(); }
#endif
};

// ============================================================================
// R5900 / MMI / COP1 / COP2 / VU1 VLIW Instruction Encoders
// ============================================================================
constexpr uint32_t enc_r(uint32_t op, uint32_t rs, uint32_t rt, uint32_t rd, uint32_t sa, uint32_t fn) {
    return (op << 26u) | (rs << 21u) | (rt << 16u) | (rd << 11u) | (sa << 6u) | fn;
}
constexpr uint32_t enc_i(uint32_t op, uint32_t rs, uint32_t rt, int32_t imm) {
    return (op << 26u) | (rs << 21u) | (rt << 16u) | (static_cast<uint32_t>(imm) & 0xFFFFu);
}
constexpr uint32_t enc_j(uint32_t op, uint32_t target_addr) {
    return (op << 26u) | ((target_addr >> 2u) & 0x03FFFFFFu);
}

constexpr uint32_t kNop     = 0x00000000u;
constexpr uint32_t kSyscall = 0x0000000Cu;
constexpr uint32_t kJrRa    = enc_r(0u, 31u, 0u, 0u, 0u, 0x08u);

constexpr uint32_t enc_lui(uint32_t rt, uint32_t imm16)                  { return enc_i(0x0Fu, 0u, rt, static_cast<int32_t>(imm16)); }
constexpr uint32_t enc_addiu(uint32_t rt, uint32_t rs, int32_t imm)      { return enc_i(0x09u, rs, rt, imm); }
constexpr uint32_t enc_ori(uint32_t rt, uint32_t rs, uint32_t imm16)     { return enc_i(0x0Du, rs, rt, static_cast<int32_t>(imm16)); }
constexpr uint32_t enc_sltiu(uint32_t rt, uint32_t rs, int32_t imm)      { return enc_i(0x0Bu, rs, rt, imm); }
constexpr uint32_t enc_sll(uint32_t rd, uint32_t rt, uint32_t sa)        { return enc_r(0u, 0u, rt, rd, sa, 0x00u); }
constexpr uint32_t enc_dsll32(uint32_t rd, uint32_t rt, uint32_t sa)     { return enc_r(0u, 0u, rt, rd, sa, 0x3Cu); }
constexpr uint32_t enc_dsrl32(uint32_t rd, uint32_t rt, uint32_t sa)     { return enc_r(0u, 0u, rt, rd, sa, 0x3Eu); }
constexpr uint32_t enc_addu(uint32_t rd, uint32_t rs, uint32_t rt)       { return enc_r(0u, rs, rt, rd, 0u, 0x21u); }
constexpr uint32_t enc_daddu(uint32_t rd, uint32_t rs, uint32_t rt)      { return enc_r(0u, rs, rt, rd, 0u, 0x2Du); }
constexpr uint32_t enc_movz(uint32_t rd, uint32_t rs, uint32_t rt)       { return enc_r(0u, rs, rt, rd, 0u, 0x0Au); }
constexpr uint32_t enc_movn(uint32_t rd, uint32_t rs, uint32_t rt)       { return enc_r(0u, rs, rt, rd, 0u, 0x0Bu); }
constexpr uint32_t enc_mult(uint32_t rd, uint32_t rs, uint32_t rt)       { return enc_r(0u, rs, rt, rd, 0u, 0x18u); }
constexpr uint32_t enc_div(uint32_t rs, uint32_t rt)                     { return enc_r(0u, rs, rt, 0u, 0u, 0x1Au); }
constexpr uint32_t enc_divu(uint32_t rs, uint32_t rt)                    { return enc_r(0u, rs, rt, 0u, 0u, 0x1Bu); }
constexpr uint32_t enc_mfhi(uint32_t rd)                                 { return enc_r(0u, 0u, 0u, rd, 0u, 0x10u); }
constexpr uint32_t enc_mflo(uint32_t rd)                                 { return enc_r(0u, 0u, 0u, rd, 0u, 0x12u); }
constexpr uint32_t enc_mult1(uint32_t rd, uint32_t rs, uint32_t rt)      { return enc_r(0x1Cu, rs, rt, rd, 0u, 0x18u); }
constexpr uint32_t enc_madd1(uint32_t rd, uint32_t rs, uint32_t rt)      { return enc_r(0x1Cu, rs, rt, rd, 0u, 0x20u); }
constexpr uint32_t enc_mflo1(uint32_t rd)                                { return enc_r(0x1Cu, 0u, 0u, rd, 0u, 0x12u); }
constexpr uint32_t enc_plzcw(uint32_t rd, uint32_t rs)                   { return enc_r(0x1Cu, rs, 0u, rd, 0u, 0x04u); }
constexpr uint32_t enc_jr(uint32_t rs)                                   { return enc_r(0u, rs, 0u, 0u, 0u, 0x08u); }
constexpr uint32_t enc_jalr(uint32_t rd, uint32_t rs)                    { return enc_r(0u, rs, 0u, rd, 0u, 0x09u); }
constexpr uint32_t enc_jal(uint32_t addr)                                { return enc_j(0x03u, addr); }
constexpr uint32_t enc_beq(uint32_t rs, uint32_t rt, int32_t rel_words)  { return enc_i(0x04u, rs, rt, rel_words); }
constexpr uint32_t enc_bnel(uint32_t rs, uint32_t rt, int32_t rel_words) { return enc_i(0x15u, rs, rt, rel_words); }
constexpr uint32_t enc_lw(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x23u, rs, rt, off); }
constexpr uint32_t enc_sw(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x2Bu, rs, rt, off); }
constexpr uint32_t enc_ld(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x37u, rs, rt, off); }
constexpr uint32_t enc_sd(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x3Fu, rs, rt, off); }
constexpr uint32_t enc_lwl(uint32_t rt, int32_t off, uint32_t rs)        { return enc_i(0x22u, rs, rt, off); }
constexpr uint32_t enc_lwr(uint32_t rt, int32_t off, uint32_t rs)        { return enc_i(0x26u, rs, rt, off); }
constexpr uint32_t enc_swl(uint32_t rt, int32_t off, uint32_t rs)        { return enc_i(0x2Au, rs, rt, off); }
constexpr uint32_t enc_swr(uint32_t rt, int32_t off, uint32_t rs)        { return enc_i(0x2Eu, rs, rt, off); }
constexpr uint32_t enc_lq(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x1Eu, rs, rt, off); }
constexpr uint32_t enc_sq(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x1Fu, rs, rt, off); }
constexpr uint32_t enc_lqc2(uint32_t ft, int32_t off, uint32_t rs)       { return enc_i(0x36u, rs, ft, off); }
constexpr uint32_t enc_sqc2(uint32_t ft, int32_t off, uint32_t rs)       { return enc_i(0x3Eu, rs, ft, off); }
constexpr uint32_t enc_mtsab(uint32_t rs, int32_t imm)                   { return enc_i(0x01u, rs, 0x18u, imm); }

constexpr uint32_t enc_mmi0(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x08u); }
constexpr uint32_t enc_mmi1(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x28u); }
constexpr uint32_t enc_mmi2(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x09u); }
constexpr uint32_t enc_mmi3(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x29u); }

constexpr uint32_t enc_cop1_s(uint32_t fn, uint32_t fd, uint32_t fs, uint32_t ft) {
    return enc_r(0x11u, 0x10u, ft, fs, fd, fn);
}
constexpr uint32_t enc_mfc1(uint32_t rt, uint32_t fs) { return enc_r(0x11u, 0x00u, rt, fs, 0u, 0u); }

constexpr uint32_t enc_cop2_sp1(uint32_t dest, uint32_t ft, uint32_t fs, uint32_t fd, uint32_t fn) {
    return enc_r(0x12u, 0x10u | (dest & 0xFu), ft, fs, fd, fn);
}
constexpr uint32_t enc_cop2_sp2(uint32_t dest, uint32_t ft, uint32_t fs, uint32_t row, uint32_t col) {
    return enc_r(0x12u, 0x10u | (dest & 0xFu), ft, fs, row & 0x1Fu, 0x3Cu | (col & 3u));
}

// VU1 VLIW 64-bit Pair Encoders
constexpr uint32_t vu_upper_nop(bool e_bit = false, bool i_bit = false) {
    return (i_bit ? (1u << 31u) : 0u) | (e_bit ? (1u << 30u) : 0u) | 0x000002FFu;
}
constexpr uint32_t vu_upper_fmac(uint32_t dest, uint32_t ft, uint32_t fs, uint32_t fd, uint32_t op6,
                                 bool e_bit = false, bool i_bit = false) {
    return (i_bit ? (1u << 31u) : 0u) | (e_bit ? (1u << 30u) : 0u) |
           ((dest & 0xFu) << 21u) | ((ft & 0x1Fu) << 16u) | ((fs & 0x1Fu) << 11u) |
           ((fd & 0x1Fu) << 6u) | (op6 & 0x3Fu);
}
constexpr uint32_t vu_upper_sp2(uint32_t dest, uint32_t ft, uint32_t fs, uint32_t sp2,
                                bool e_bit = false, bool i_bit = false) {
    return (i_bit ? (1u << 31u) : 0u) | (e_bit ? (1u << 30u) : 0u) |
           ((dest & 0xFu) << 21u) | ((ft & 0x1Fu) << 16u) | ((fs & 0x1Fu) << 11u) |
           (((sp2 >> 2u) & 0x1Fu) << 6u) | (0x3Cu | (sp2 & 3u));
}
constexpr uint32_t vu_lower_nop() { return 0x8000033Cu; }
constexpr uint32_t vu_lower_sp2(uint32_t dest, uint32_t ft, uint32_t fs, uint32_t lsp2) {
    return (0x40u << 25u) | ((dest & 0xFu) << 21u) | ((ft & 0x1Fu) << 16u) |
           ((fs & 0x1Fu) << 11u) | (((lsp2 >> 2u) & 0x1Fu) << 6u) | (0x3Cu | (lsp2 & 3u));
}
constexpr uint32_t vu_lower_iaddi(uint32_t ft, uint32_t fs, int32_t imm5) {
    return (0x40u << 25u) | ((ft & 0x1Fu) << 16u) | ((fs & 0x1Fu) << 11u) |
           ((static_cast<uint32_t>(imm5) & 0x1Fu) << 6u) | 0x32u;
}
constexpr uint32_t vu_lower_iaddiu(uint32_t ft, uint32_t fs, uint32_t imm15) {
    return (0x08u << 25u) | (((imm15 >> 11u) & 0xFu) << 21u) | ((ft & 0x1Fu) << 16u) |
           ((fs & 0x1Fu) << 11u) | (imm15 & 0x7FFu);
}
constexpr uint32_t vu_lower_lq(uint32_t dest, uint32_t ft, uint32_t fs, int32_t imm11) {
    return (0x00u << 25u) | ((dest & 0xFu) << 21u) | ((ft & 0x1Fu) << 16u) |
           ((fs & 0x1Fu) << 11u) | (static_cast<uint32_t>(imm11) & 0x7FFu);
}
constexpr uint32_t vu_lower_sq(uint32_t dest, uint32_t fs, uint32_t ft, int32_t imm11) {
    return (0x01u << 25u) | ((dest & 0xFu) << 21u) | ((ft & 0x1Fu) << 16u) |
           ((fs & 0x1Fu) << 11u) | (static_cast<uint32_t>(imm11) & 0x7FFu);
}
constexpr uint32_t vu_lower_fcand(uint32_t imm24) {
    return (0x12u << 25u) | (imm24 & 0xFFFFFFu);
}
constexpr uint32_t vu_lower_ibne(uint32_t fs, uint32_t ft, int32_t rel11) {
    return (0x29u << 25u) | ((ft & 0x1Fu) << 16u) | ((fs & 0x1Fu) << 11u) |
           (static_cast<uint32_t>(rel11) & 0x7FFu);
}
constexpr uint64_t vu_pair(uint32_t upper, uint32_t lower) {
    return (static_cast<uint64_t>(upper) << 32u) | static_cast<uint64_t>(lower);
}

void write_le16(std::vector<uint8_t>& buf, std::size_t off, uint16_t v) {
    buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}
void write_le32(std::vector<uint8_t>& buf, std::size_t off, uint32_t v) {
    buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

std::vector<uint8_t> build_stripped_elf32(
    uint32_t entry_pc,
    uint32_t text_vaddr, const std::vector<uint32_t>& text_words,
    uint32_t rodata_vaddr, const std::vector<uint32_t>& rodata_words)
{
    const uint32_t text_off   = 0x100u;
    const uint32_t text_bytes = static_cast<uint32_t>(text_words.size() * 4u);
    const uint32_t ro_off     = (text_off + text_bytes + 0xFFu) & ~0xFFu;
    const uint32_t ro_bytes   = static_cast<uint32_t>(rodata_words.size() * 4u);
    const uint16_t phnum      = rodata_words.empty() ? 1u : 2u;

    std::vector<uint8_t> elf(ro_off + ro_bytes, 0u);
    elf[0] = 0x7Fu; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 1u; elf[5] = 1u; elf[6] = 1u;
    write_le16(elf, 16u, 2u);
    write_le16(elf, 18u, 8u);
    write_le32(elf, 20u, 1u);
    write_le32(elf, 24u, entry_pc);
    write_le32(elf, 28u, 52u);
    write_le32(elf, 32u, 0u);
    write_le32(elf, 36u, 0x20924001u);
    write_le16(elf, 40u, 52u);
    write_le16(elf, 42u, 32u);
    write_le16(elf, 44u, phnum);
    write_le16(elf, 46u, 0u);
    write_le16(elf, 48u, 0u);
    write_le16(elf, 50u, 0u);

    const std::size_t ph0 = 52u;
    write_le32(elf, ph0 + 0u, 1u);
    write_le32(elf, ph0 + 4u, text_off);
    write_le32(elf, ph0 + 8u, text_vaddr);
    write_le32(elf, ph0 + 12u, text_vaddr);
    write_le32(elf, ph0 + 16u, text_bytes);
    write_le32(elf, ph0 + 20u, text_bytes);
    write_le32(elf, ph0 + 24u, 5u);
    write_le32(elf, ph0 + 28u, 0x100u);

    if (phnum == 2u) {
        const std::size_t ph1 = 84u;
        write_le32(elf, ph1 + 0u, 1u);
        write_le32(elf, ph1 + 4u, ro_off);
        write_le32(elf, ph1 + 8u, rodata_vaddr);
        write_le32(elf, ph1 + 12u, rodata_vaddr);
        write_le32(elf, ph1 + 16u, ro_bytes);
        write_le32(elf, ph1 + 20u, ro_bytes);
        write_le32(elf, ph1 + 24u, 4u);
        write_le32(elf, ph1 + 28u, 0x100u);
    }

    for (std::size_t i = 0u; i < text_words.size(); ++i) {
        write_le32(elf, text_off + i * 4u, text_words[i]);
    }
    for (std::size_t i = 0u; i < rodata_words.size(); ++i) {
        write_le32(elf, ro_off + i * 4u, rodata_words[i]);
    }
    return elf;
}

bool compile_aot_dll(const ps2::recomp::SsaEmitResult& emit_res,
                     const std::filesystem::path& dll_out,
                     std::string& out_log)
{
    const std::filesystem::path clang = find_clangxx();
    const std::filesystem::path inc   = find_repo_include_dir();

    std::vector<std::string> args = {
        "-shared",
        "-std=c++20",
        "-O2",
        "-mavx2",
        "-mfma",
        "-msse4.1",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wconversion",
        "-Werror",
        "-I" + inc.string(),
    };
    for (const auto& sf : emit_res.shard_files) {
        args.push_back(sf.string());
    }
    args.push_back(emit_res.registry_file.string());
    args.push_back("-o");
    args.push_back(dll_out.string());

    const int rc = run_process_args(clang, args, out_log);
    if (rc != 0) {
        std::cerr << "  [clang++ FAIL rc=" << rc << "]\n" << out_log << "\n";
        return false;
    }
    return std::filesystem::exists(dll_out);
}

// ============================================================================
// Test 1: SsaLifterCompiledCppParityVsInterpreter
// ============================================================================
void test_ssa_lifter_compiled_cpp_parity_vs_interpreter() {
    std::cout << "[Test 1] SsaLifterCompiledCppParityVsInterpreter...\n";

    constexpr uint32_t kTextBase   = 0x00100000u;
    constexpr uint32_t kRodataBase = 0x00120000u;
    constexpr uint32_t kDataAddr   = 0x00140000u;
    constexpr uint32_t kStackTop   = 0x00180000u;
    constexpr uint32_t kStopPc     = 0xFFFFFFFCu;

    std::vector<uint32_t> text;
    std::vector<uint32_t> rodata;
    auto cur_pc = [&]() -> uint32_t { return kTextBase + static_cast<uint32_t>(text.size() * 4u); };
    auto emit   = [&](uint32_t w) -> uint32_t { const uint32_t pc = cur_pc(); text.push_back(w); return pc; };

    // ---- Function A (scalar-only 64-bit promoted): 5-way VSA switch ----
    const uint32_t fn_switch5 = cur_pc();
    emit(enc_sltiu(1u, 4u, 5));
    const std::size_t sw_beq_idx = text.size();
    emit(kNop); // patched to beq $at, $zero, default
    emit(kNop);
    emit(enc_sll(8u, 4u, 2u));
    emit(enc_lui(9u, kRodataBase >> 16u));
    emit(enc_addu(9u, 9u, 8u));
    emit(enc_lw(10u, 0, 9u));
    emit(enc_jr(10u));
    emit(kNop);

    std::array<uint32_t, 5> sw_cases{};
    for (int c = 0; c < 5; ++c) {
        sw_cases[static_cast<std::size_t>(c)] = cur_pc();
        emit(enc_addiu(2u, 0u, (c + 1) * 111));
        emit(kJrRa);
        emit(kNop);
    }
    const uint32_t sw_default = cur_pc();
    emit(enc_addiu(2u, 0u, -7));
    emit(kJrRa);
    emit(kNop);

    text[sw_beq_idx] = enc_beq(1u, 0u,
        static_cast<int32_t>(sw_default - (kTextBase + static_cast<uint32_t>(sw_beq_idx * 4u) + 4u)) / 4);
    for (uint32_t cp : sw_cases) rodata.push_back(cp);

    // ---- Function B (scalar-only 64-bit promoted): indirect JALR target ----
    const uint32_t fn_indirect_callee = cur_pc();
    emit(enc_addiu(29u, 29u, -16));
    emit(enc_sd(31u, 0, 29u));
    emit(enc_sll(2u, 4u, 3u));
    emit(enc_addiu(2u, 2u, 19));
    emit(enc_ld(31u, 0, 29u));
    emit(kJrRa);
    emit(enc_addiu(29u, 29u, 16));
    // Place in .rodata vtable so ElfAnalyzer discovers it cleanly without direct JAL!
    rodata.push_back(0xCAFEBABEu);
    rodata.push_back(fn_indirect_callee);
    rodata.push_back(fn_indirect_callee);

    // ---- Function C (scalar-only 64-bit promoted): ALU, unaligned LWL/LWR/SWL/SWR, MULT, MADD1, #DE-safe DIV, BNEL ----
    const uint32_t fn_scalar_test = cur_pc();
    emit(enc_addiu(29u, 29u, -32));
    emit(enc_sd(31u, 0, 29u));
    emit(enc_lui(16u, kDataAddr >> 16u));         // $s0 = kDataAddr
    // 64-bit shifts + DADDU + SD/LD
    emit(enc_addiu(8u, 0u, 0x1234));
    emit(enc_dsll32(8u, 8u, 0u));                 // 0x00001234_00000000
    emit(enc_ori(9u, 0u, 0x5678u));
    emit(enc_daddu(10u, 8u, 9u));                 // 0x00001234_00005678
    emit(enc_sd(10u, 0x200, 16u));
    emit(enc_ld(11u, 0x200, 16u));
    emit(enc_dsrl32(12u, 11u, 0u));               // 0x1234
    // Unaligned SWL/SWR & LWL/LWR at offset +0x209 (unaligned by 1 byte!)
    emit(enc_lui(13u, 0xAABB));
    emit(enc_ori(13u, 13u, 0xCCDDu));
    emit(enc_swl(13u, 0x20C, 16u));               // MSB at +0x20C
    emit(enc_swr(13u, 0x209, 16u));               // LSB at +0x209
    emit(enc_addiu(14u, 0u, 0));
    emit(enc_lwl(14u, 0x20C, 16u));
    emit(enc_lwr(14u, 0x209, 16u));               // $t6 == 0xAABBCCDD
    emit(enc_sw(14u, 0x210, 16u));
    // PLZCW + MOVZ/MOVN
    emit(enc_plzcw(15u, 13u));
    emit(enc_sw(15u, 0x214, 16u));
    emit(enc_movn(15u, 12u, 14u));                // taken -> 0x1234
    emit(enc_movz(15u, 9u, 14u));                 // not taken -> stays 0x1234
    emit(enc_sw(15u, 0x218, 16u));
    // MULT (writes rd + LO0) & MULT1 + MADD1
    emit(enc_addiu(8u, 0u, 13));
    emit(enc_addiu(9u, 0u, -7));
    emit(enc_mult(10u, 8u, 9u));                  // $t2 = -91, LO0 = -91
    emit(enc_sw(10u, 0x21C, 16u));
    emit(enc_mult1(0u, 8u, 8u));                  // LO1 = 169
    emit(enc_madd1(11u, 8u, 9u));                 // LO1 = 169 - 91 = 78, $t3 = 78
    emit(enc_mflo1(12u));
    emit(enc_sw(11u, 0x220, 16u));
    emit(enc_sw(12u, 0x224, 16u));
    // #DE-safe DIV by 0 and INT32_MIN / -1
    emit(enc_div(8u, 0u));                        // 13 / 0 -> LO0 = -1, HI0 = 13
    emit(enc_mflo(10u)); emit(enc_mfhi(11u));
    emit(enc_sw(10u, 0x228, 16u)); emit(enc_sw(11u, 0x22C, 16u));
    emit(enc_lui(8u, 0x8000u));                   // INT32_MIN
    emit(enc_addiu(9u, 0u, -1));
    emit(enc_div(8u, 9u));                        // INT32_MIN / -1 -> LO0 = 0x80000000, HI0 = 0
    emit(enc_mflo(10u)); emit(enc_mfhi(11u));
    emit(enc_sw(10u, 0x230, 16u)); emit(enc_sw(11u, 0x234, 16u));
    emit(enc_divu(8u, 0u));                       // 0x80000000 / 0 -> LO0 = 0xFFFFFFFF, HI0 = 0x80000000
    emit(enc_mflo(10u)); emit(enc_mfhi(11u));
    emit(enc_sw(10u, 0x238, 16u)); emit(enc_sw(11u, 0x23C, 16u));
    // BNEL not-taken (nullify!) and BNEL taken (execute slot + skip poison!)
    emit(enc_addiu(17u, 0u, 42));
    emit(enc_bnel(8u, 8u, 2));                    // NOT taken
    emit(enc_addiu(17u, 0u, 999));                // MUST BE NULLIFIED
    emit(enc_bnel(8u, 9u, 2));                    // TAKEN
    emit(enc_addiu(17u, 17u, 8));                 // MUST RUN -> 50
    emit(enc_addiu(17u, 0u, 777));                // SKIPPED
    emit(enc_sw(17u, 0x240, 16u));
    emit(enc_ld(31u, 0, 29u));
    emit(kJrRa);
    emit(enc_addiu(29u, 29u, 32));

    // ---- Function D (128-bit MMI + COP1 + VU0 Macro + JALR + SYSCALL) ----
    const uint32_t fn_simd_cop1_vu0 = cur_pc();
    emit(enc_addiu(29u, 29u, -32));
    emit(enc_sd(31u, 0, 29u));
    emit(enc_lui(16u, kDataAddr >> 16u));

    // 128-bit MMI
    emit(enc_lq(20u, 0x00, 16u));                 // vecA {10,20,30,40}
    emit(enc_lq(21u, 0x10, 16u));                 // vecB {1,2,3,4}
    emit(enc_mmi0(0x00u, 22u, 20u, 21u));         // PADDW
    emit(enc_sq(22u, 0x300, 16u));
    emit(enc_mmi0(0x12u, 23u, 20u, 21u));         // PEXTLW
    emit(enc_sq(23u, 0x310, 16u));
    emit(enc_mmi2(0x0Eu, 24u, 20u, 21u));         // PCPYLD
    emit(enc_sq(24u, 0x320, 16u));
    emit(enc_lq(20u, 0x20, 16u));                 // hvecA
    emit(enc_lq(21u, 0x30, 16u));                 // hvecB
    emit(enc_mmi0(0x07u, 22u, 20u, 21u));         // PMAXH
    emit(enc_sq(22u, 0x330, 16u));
    emit(enc_mmi0(0x17u, 23u, 20u, 21u));         // PPACH
    emit(enc_sq(23u, 0x340, 16u));
    emit(enc_mmi1(0x04u, 24u, 20u, 21u));         // PADSBH
    emit(enc_sq(24u, 0x350, 16u));
    emit(enc_mmi0(0x10u, 25u, 20u, 21u));         // PADDSW
    emit(enc_sq(25u, 0x360, 16u));
    // PMULTUW + PMADDUW + QFSRV
    emit(enc_lq(20u, 0x00, 16u));
    emit(enc_lq(21u, 0x10, 16u));
    emit(enc_mmi3(0x0Cu, 22u, 20u, 21u));         // PMULTUW
    emit(enc_mmi3(0x00u, 22u, 20u, 21u));         // PMADDUW
    emit(enc_sq(22u, 0x370, 16u));
    emit(enc_mtsab(0u, 4));                       // SA = 32 bits
    emit(enc_mmi1(0x1Bu, 25u, 20u, 21u));         // QFSRV
    emit(enc_sq(25u, 0x380, 16u));

    // COP1 non-IEEE 754 (f1=2, f2=3, f3=4, f4=1e20f)
    emit(enc_cop1_s(0x18u, 0u, 1u, 2u));          // ADDA.S
    emit(enc_cop1_s(0x1Eu, 0u, 2u, 3u));          // MADDA.S
    emit(enc_cop1_s(0x1Du, 5u, 1u, 3u));          // MSUB.S
    emit(enc_cop1_s(0x16u, 6u, 3u, 3u));          // RSQRT.S
    emit(enc_cop1_s(0x24u, 7u, 4u, 0u));          // CVT.W.S (1e20f -> 0x7FFFFFFF)
    emit(enc_mfc1(8u, 7u));
    emit(enc_sw(8u, 0x390, 16u));

    // VU0 Macro 4x4 Matrix-Vector + VCLIPw + VFTOI4
    emit(enc_lqc2(1u, 0x40, 16u));
    emit(enc_lqc2(2u, 0x50, 16u));
    emit(enc_lqc2(3u, 0x60, 16u));
    emit(enc_lqc2(4u, 0x70, 16u));
    emit(enc_lqc2(5u, 0x80, 16u));
    emit(enc_cop2_sp2(0xFu, 5u, 1u, 0x06u, 0u));  // VMULAx
    emit(enc_cop2_sp2(0xFu, 5u, 2u, 0x02u, 1u));  // VMADDAy
    emit(enc_cop2_sp2(0xFu, 5u, 3u, 0x02u, 2u));  // VMADDAz
    emit(enc_cop2_sp1(0xFu, 5u, 4u, 6u, 0x0Bu));  // VMADDw
    emit(enc_cop2_sp2(0xEu, 6u, 6u, 0x07u, 3u));  // VCLIPw
    emit(enc_sqc2(6u, 0x3A0, 16u));
    emit(enc_cop2_sp2(0xFu, 7u, 6u, 0x05u, 1u));  // VFTOI4 (sp2 = 0x15 -> row=5, col=1)
    emit(enc_sqc2(7u, 0x3B0, 16u));

    // Indirect JALR to fn_indirect_callee (loaded via LUI+ORI)
    emit(enc_lui(10u, fn_indirect_callee >> 16u));
    emit(enc_ori(10u, 10u, fn_indirect_callee & 0xFFFFu));
    emit(enc_jalr(31u, 10u));
    emit(enc_addiu(4u, 0u, 10));                  // $a0 = 10 -> returns 10*8 + 19 = 99
    emit(enc_sw(2u, 0x3C0, 16u));

    // SYSCALL GetMemorySize (0x7F)
    emit(enc_addiu(3u, 0u, 0x7F));
    emit(kSyscall);
    emit(enc_sw(2u, 0x3C4, 16u));

    emit(enc_ld(31u, 0, 29u));
    emit(kJrRa);
    emit(enc_addiu(29u, 29u, 32));

    // ---- Function E (tail-call trampoline via direct J to fn_switch5) ----
    const uint32_t fn_tail_switch = cur_pc();
    emit(enc_j(0x02u, fn_switch5));
    emit(kNop);

    // ---- Entry function _start calling scalar, switch(0,2,4,9), tail_switch(3), simd_cop1_vu0 ----
    const uint32_t entry_pc = cur_pc();
    emit(enc_addiu(29u, 29u, -32));
    emit(enc_sd(31u, 0, 29u));
    emit(enc_lui(16u, kDataAddr >> 16u));
    emit(enc_jal(fn_scalar_test));    emit(kNop);
    emit(enc_jal(fn_switch5));        emit(enc_addiu(4u, 0u, 0));  // 111
    emit(enc_sw(2u, 0x250, 16u));
    emit(enc_jal(fn_switch5));        emit(enc_addiu(4u, 0u, 2));  // 333
    emit(enc_sw(2u, 0x254, 16u));
    emit(enc_jal(fn_switch5));        emit(enc_addiu(4u, 0u, 4));  // 555
    emit(enc_sw(2u, 0x258, 16u));
    emit(enc_jal(fn_switch5));        emit(enc_addiu(4u, 0u, 9));  // -7 (default)
    emit(enc_sw(2u, 0x25C, 16u));
    emit(enc_jal(fn_tail_switch));    emit(enc_addiu(4u, 0u, 3));  // 444 via tail J
    emit(enc_sw(2u, 0x260, 16u));
    emit(enc_jal(fn_simd_cop1_vu0));  emit(kNop);
    emit(enc_ld(31u, 0, 29u));
    emit(kJrRa);
    emit(enc_addiu(29u, 29u, 32));

    const std::vector<uint8_t> elf_bytes = build_stripped_elf32(entry_pc, kTextBase, text, kRodataBase, rodata);

    ps2::recomp::ElfImage img{};
    std::string err;
    CHECK_TRUE(img.load_from_bytes(elf_bytes.data(), elf_bytes.size(), err));
    const auto analysis = ps2::recomp::ElfAnalyzer::analyze_image(img);
    CHECK_TRUE(analysis.ok);
    CHECK_TRUE(analysis.find_function(fn_switch5) != nullptr);
    CHECK_TRUE(analysis.find_function(fn_tail_switch) != nullptr);
    CHECK_TRUE(analysis.find_function(fn_indirect_callee) != nullptr);
    CHECK_TRUE(analysis.find_function(fn_scalar_test) != nullptr);
    CHECK_TRUE(analysis.find_function(fn_simd_cop1_vu0) != nullptr);

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ps2recomp_phase4b_t1_parity";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    ps2::recomp::SsaEmitterConfig emit_cfg{};
    emit_cfg.functions_per_shard = 2u; // force multi-shard compilation!
    const auto emit_res = ps2::recomp::SsaLifterEmitter::emit_to_directory(img, analysis, tmp_dir, emit_cfg);
    CHECK_TRUE(emit_res.ok);
    CHECK_TRUE(emit_res.emitted_shards >= 2u);
    CHECK_TRUE(emit_res.scalar_promoted_functions >= 3u);
    CHECK_TRUE(emit_res.simd_128_functions >= 1u);
    CHECK_TRUE(emit_res.emitted_jump_tables >= 1u);

    const std::filesystem::path dll_path = tmp_dir / "aot_parity.dll";
    std::string build_log;
    const bool compiled = compile_aot_dll(emit_res, dll_path, build_log);
    CHECK_TRUE(compiled);
    if (!compiled) {
        std::filesystem::remove_all(tmp_dir, ec);
        return;
    }

    // Prepare identical FastMemArena + EeKernel + EEContext for Interpreter vs AOT
    auto setup_state = [&](ps2::ee::FastMemArena& arena, ps2::ee::EEContext& ctx) {
        CHECK_TRUE(arena.init());
        ctx.init(arena.rdram_ptr());
        ctx.bind_fastmem(arena.base());
        // Load ELF .text and .rodata into RDRAM
        for (std::size_t i = 0u; i < text.size(); ++i) {
            arena.write<uint32_t>(kTextBase + static_cast<uint32_t>(i * 4u), text[i]);
        }
        for (std::size_t i = 0u; i < rodata.size(); ++i) {
            arena.write<uint32_t>(kRodataBase + static_cast<uint32_t>(i * 4u), rodata[i]);
        }
        // Seed test vectors & 4x4 matrix
        const uint32_t vecA[4] = {10u, 20u, 30u, 40u};
        const uint32_t vecB[4] = {1u, 2u, 3u, 4u};
        const int16_t  hvecA[8] = {10, -5, 100, 20, 50, -30, 7, 9};
        const int16_t  hvecB[8] = {3, 4, 50, 200, 60, -10, 1, 99};
        const float col0[4] = {2.0f, 0.0f, 0.0f, 0.0f};
        const float col1[4] = {0.0f, 3.0f, 0.0f, 0.0f};
        const float col2[4] = {0.0f, 0.0f, 4.0f, 0.0f};
        const float col3[4] = {10.0f, 20.0f, 30.0f, 1.0f};
        const float vin[4]  = {2.0f, 3.0f, 4.0f, 1.0f};
        std::memcpy(arena.base() + kDataAddr + 0x00u, vecA, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x10u, vecB, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x20u, hvecA, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x30u, hvecB, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x40u, col0, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x50u, col1, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x60u, col2, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x70u, col3, 16u);
        std::memcpy(arena.base() + kDataAddr + 0x80u, vin,  16u);

        ctx.fpr[1] = 2.0f;
        ctx.fpr[2] = 3.0f;
        ctx.fpr[3] = 4.0f;
        ctx.fpr[4] = 1.0e20f;
        ctx.set_gpr_u32(29u, kStackTop);
        ctx.set_gpr_u32(31u, kStopPc);
        ctx.pc = entry_pc;
    };

    ps2::ee::FastMemArena arena_ref;
    ps2::ee::FlatFnTable  table_ref;
    ps2::ee::EeKernel     kernel_ref(arena_ref, table_ref);
    ps2::ee::EEContext    ctx_ref{};
    setup_state(arena_ref, ctx_ref);
    kernel_ref.reset();

    const uint64_t retired = ps2::recomp::R5900RefInterpreter::run(ctx_ref, arena_ref, &kernel_ref, 50000u, kStopPc);
    CHECK_TRUE(retired >= 100u);
    CHECK_EQ(ctx_ref.pc, kStopPc);

    // Load compiled AOT DLL & register all functions into FlatFnTable
    {
        ScopedSharedLib lib;
        CHECK_TRUE(lib.load(dll_path));
        using RegisterAllFn = void (*)(ps2::ee::FlatFnTable*);
        auto reg_fn = reinterpret_cast<RegisterAllFn>(lib.sym("ps2_aot_register_all"));
        CHECK_TRUE(reg_fn != nullptr);

        ps2::ee::FastMemArena arena_aot;
        ps2::ee::FlatFnTable  table_aot;
        ps2::ee::EeKernel     kernel_aot(arena_aot, table_aot);
        ps2::ee::EEContext    ctx_aot{};
        setup_state(arena_aot, ctx_aot);
        kernel_aot.reset();

        if (reg_fn != nullptr) {
            reg_fn(&table_aot);
            CHECK_TRUE(table_aot.is_mapped(entry_pc));
            CHECK_TRUE(table_aot.is_mapped(fn_tail_switch));
            CHECK_TRUE(table_aot.is_mapped(fn_indirect_callee));

            ps2::ee::aot::HostRuntimeBinder<ps2::ee::FastMemArena, ps2::ee::EeKernel, ps2::ee::FlatFnTable> binder{
                &arena_aot, &kernel_aot, &table_aot, nullptr
            };
            ps2::ee::aot::RecompRuntimeCtx rctx = binder.make_ctx();

            {
                const ps2::vu1::ScopedPs2Mxcsr mxcsr_guard{};
                table_aot.dispatch(entry_pc, ctx_aot, &rctx);
            }

            // 100% Bit-exact architectural parity check!
            CHECK_EQ(ctx_aot.pc, ctx_ref.pc);
            CHECK_EQ(ctx_aot.sa, ctx_ref.sa);
            CHECK_EQ(ctx_aot.lo[0], ctx_ref.lo[0]);
            CHECK_EQ(ctx_aot.lo[1], ctx_ref.lo[1]);
            CHECK_EQ(ctx_aot.hi[0], ctx_ref.hi[0]);
            CHECK_EQ(ctx_aot.hi[1], ctx_ref.hi[1]);
            CHECK_EQ(std::bit_cast<uint32_t>(ctx_aot.fpu_acc), std::bit_cast<uint32_t>(ctx_ref.fpu_acc));
            CHECK_EQ(ctx_aot.fcr31, ctx_ref.fcr31);
            CHECK_EQ(ctx_aot.vu0_clip, ctx_ref.vu0_clip);
            CHECK_EQ(ctx_aot.vu0_mac, ctx_ref.vu0_mac);
            CHECK_EQ(std::bit_cast<uint32_t>(ctx_aot.vu0_q), std::bit_cast<uint32_t>(ctx_ref.vu0_q));
            CHECK_EQ(std::memcmp(&ctx_aot.vu0_acc, &ctx_ref.vu0_acc, 16u), 0);

            for (std::size_t r = 0u; r < 32u; ++r) {
                uint64_t a[2]{}, b[2]{};
                std::memcpy(a, &ctx_aot.gpr[r], 16u);
                std::memcpy(b, &ctx_ref.gpr[r], 16u);
                if (a[0] != b[0] || a[1] != b[1]) {
                    std::cerr << "  GPR[" << r << "] mismatch: aot=(" << std::hex << a[1] << ":" << a[0]
                              << ") ref=(" << b[1] << ":" << b[0] << ")" << std::dec << "\n";
                    ++g_failures;
                }
            }
            for (std::size_t f = 0u; f < 32u; ++f) {
                CHECK_EQ(std::bit_cast<uint32_t>(ctx_aot.fpr[f]), std::bit_cast<uint32_t>(ctx_ref.fpr[f]));
            }
            for (std::size_t v = 0u; v < 32u; ++v) {
                CHECK_EQ(std::memcmp(&ctx_aot.vu0_vf[v], &ctx_ref.vu0_vf[v], 16u), 0);
            }
            for (std::size_t vi = 0u; vi < 16u; ++vi) {
                CHECK_EQ(ctx_aot.vu0_vi[vi], ctx_ref.vu0_vi[vi]);
            }

            // Full RDRAM data & output region parity (0x00140000 .. 0x00140400)
            CHECK_EQ(std::memcmp(arena_aot.base() + kDataAddr, arena_ref.base() + kDataAddr, 0x400u), 0);

            // Spot-check key semantic outputs
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x210u), 0xAABBCCDDu); // LWL/LWR/SWL/SWR
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x240u), 50u);         // BNEL nullification
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x250u), 111u);        // switch case 0
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x254u), 333u);        // switch case 2
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x258u), 555u);        // switch case 4
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x25Cu), static_cast<uint32_t>(-7)); // default
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x260u), 444u);        // tail J -> switch case 3
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x390u), 0x7FFFFFFFu); // saturating CVT.W.S
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x3C0u), 99u);         // indirect JALR
            CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x3C4u), ps2::ee::kFastMemRdramBytes); // SYSCALL

            // Verify compile-time indexed FlatFnTable dispatch intercepts 100% of internal direct JAL & tail J calls
            CHECK_TRUE(rctx.fn_l1_pages == table_aot.l1_pages());
            auto reset_aot_for_rerun = [&]() {
                ctx_aot.init(arena_aot.rdram_ptr());
                ctx_aot.bind_fastmem(arena_aot.base());
                ctx_aot.fpr[1] = 2.0f;
                ctx_aot.fpr[2] = 3.0f;
                ctx_aot.fpr[3] = 4.0f;
                ctx_aot.fpr[4] = 1.0e20f;
                ctx_aot.set_gpr_u32(29u, kStackTop);
                ctx_aot.set_gpr_u32(31u, kStopPc);
                ctx_aot.pc = entry_pc;
                for (uint32_t off = 0x250u; off <= 0x260u; off += 4u) {
                    arena_aot.write<uint32_t>(kDataAddr + off, 0u);
                }
            };

            // (a) FlatFnTable pre/post hook on internal direct JAL + tail J target (fn_switch5)
            {
                struct DirectHookLog {
                    uint32_t expected_pc = 0u;
                    uint32_t pre_hits    = 0u;
                    uint32_t post_hits   = 0u;
                    bool     all_pc_ok   = true;
                    std::vector<uint32_t> seen_args{};
                } hlog{ fn_switch5 };

                auto pre_cb = [](uint32_t guest_pc, ps2::ee::EEContext& c, void*, void* u) {
                    auto* log = static_cast<DirectHookLog*>(u);
                    ++log->pre_hits;
                    if (guest_pc != log->expected_pc || c.pc != log->expected_pc) {
                        log->all_pc_ok = false;
                    }
                    log->seen_args.push_back(c.gpr_u32(4u));
                };
                auto post_cb = [](uint32_t guest_pc, ps2::ee::EEContext& c, void*, void* u) {
                    auto* log = static_cast<DirectHookLog*>(u);
                    ++log->post_hits;
                    if (guest_pc != log->expected_pc) {
                        log->all_pc_ok = false;
                    }
                    c.set_gpr_u32(2u, c.gpr_u32(2u) + 1000u);
                };

                CHECK_TRUE(table_aot.install_pre_post_hook(fn_switch5, pre_cb, post_cb, &hlog));
                reset_aot_for_rerun();
                {
                    const ps2::vu1::ScopedPs2Mxcsr mxcsr_guard{};
                    table_aot.dispatch(entry_pc, ctx_aot, &rctx);
                }
                CHECK_EQ(hlog.pre_hits, 5u);  // 4 direct JAL + 1 tail J
                CHECK_EQ(hlog.post_hits, 5u);
                CHECK_TRUE(hlog.all_pc_ok);
                CHECK_EQ(hlog.seen_args.size(), 5u);
                if (hlog.seen_args.size() == 5u) {
                    CHECK_EQ(hlog.seen_args[0], 0u);
                    CHECK_EQ(hlog.seen_args[1], 2u);
                    CHECK_EQ(hlog.seen_args[2], 4u);
                    CHECK_EQ(hlog.seen_args[3], 9u);
                    CHECK_EQ(hlog.seen_args[4], 3u);
                }
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x250u), 1111u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x254u), 1333u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x258u), 1555u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x25Cu), 993u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x260u), 1444u);
                table_aot.remove_hooks(fn_switch5);
            }

            // (b) FlatFnTable direct replace hook on fn_switch5 (proves ctx.pc == fn_switch5 on entry)
            {
                auto replace_cb = [](ps2::ee::EEContext& c, void*) {
                    c.set_gpr_u32(2u, c.pc + 0x5000u + c.gpr_u32(4u));
                };
                table_aot.install_replace_hook(fn_switch5, replace_cb);
                reset_aot_for_rerun();
                {
                    const ps2::vu1::ScopedPs2Mxcsr mxcsr_guard{};
                    table_aot.dispatch(entry_pc, ctx_aot, &rctx);
                }
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x250u), fn_switch5 + 0x5000u + 0u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x254u), fn_switch5 + 0x5000u + 2u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x258u), fn_switch5 + 0x5000u + 4u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x25Cu), fn_switch5 + 0x5000u + 9u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x260u), fn_switch5 + 0x5000u + 3u);

                // Verify nullptr fn_l1_pages fallback still invokes direct compiled fn_XXXXXXXX
                ps2::ee::aot::RecompRuntimeCtx rctx_no_l1 = rctx;
                rctx_no_l1.fn_l1_pages = nullptr;
                reset_aot_for_rerun();
                {
                    const ps2::vu1::ScopedPs2Mxcsr mxcsr_guard{};
                    table_aot.dispatch(entry_pc, ctx_aot, &rctx_no_l1);
                }
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x250u), 111u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x254u), 333u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x258u), 555u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x25Cu), static_cast<uint32_t>(-7));
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x260u), 444u);

                table_aot.remove_hooks(fn_switch5);
            }

            // (c) ps2::sdk::HookRegistry pre/post + replace hooks intercept direct JAL & tail J
            {
                ps2::sdk::HookRegistry hooks(table_aot, arena_aot.base());
                CHECK_TRUE(hooks.is_attached());

                uint32_t sdk_pre_hits = 0u;
                bool     sdk_pc_match = true;
                const auto pre_id = hooks.add_pre_hook(
                    fn_switch5, "direct_jal_pre",
                    [&](uint32_t pc, ps2::ee::EEContext&, void*) -> ps2::sdk::PreHookAction {
                        ++sdk_pre_hits;
                        if (pc != fn_switch5) sdk_pc_match = false;
                        return ps2::sdk::PreHookAction::Continue;
                    });
                const auto rep_id = hooks.add_replace_hook(
                    fn_switch5, "direct_jal_replace",
                    [&](uint32_t pc, ps2::ee::EEContext& c, void*) {
                        if (pc != fn_switch5) sdk_pc_match = false;
                        ps2::sdk::MipsAbi::set_ret_u32(c, 7000u + ps2::sdk::MipsAbi::arg_u32(c, 0u));
                    });
                CHECK_TRUE(pre_id != 0u);
                CHECK_TRUE(rep_id != 0u);

                reset_aot_for_rerun();
                {
                    const ps2::vu1::ScopedPs2Mxcsr mxcsr_guard{};
                    table_aot.dispatch(entry_pc, ctx_aot, &rctx);
                }
                CHECK_EQ(sdk_pre_hits, 5u);
                CHECK_TRUE(sdk_pc_match);
                CHECK_EQ(hooks.hit_count(pre_id), 5u);
                CHECK_EQ(hooks.hit_count(rep_id), 5u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x250u), 7000u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x254u), 7002u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x258u), 7004u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x25Cu), 7009u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x260u), 7003u);

                hooks.detach();
                reset_aot_for_rerun();
                {
                    const ps2::vu1::ScopedPs2Mxcsr mxcsr_guard{};
                    table_aot.dispatch(entry_pc, ctx_aot, &rctx);
                }
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x250u), 111u);
                CHECK_EQ(arena_aot.read<uint32_t>(kDataAddr + 0x260u), 444u);
            }
        }
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

// ============================================================================
// Test 2: StaticMmioFoldingShardingAndCommercialBenchmark
// ============================================================================
void test_static_mmio_folding_sharding_and_commercial_benchmark() {
    std::cout << "[Test 2] StaticMmioFoldingShardingAndCommercialBenchmark...\n";

    constexpr uint32_t kTextBase = 0x00100000u;
    std::vector<uint32_t> text;
    auto emit = [&](uint32_t w) { text.push_back(w); };

    // Function writing GS_BGCOLOR (0x120000E0) and EE_IO (0x10002000) via static constant bases
    emit(enc_lui(8u, 0x1200u));              // $t0 = 0x12000000
    emit(enc_sw(4u, 0x00E0, 8u));            // *(0x120000E0) = $a0 (GS_BGCOLOR)
    emit(enc_lui(9u, 0x1000u));              // $t1 = 0x10000000
    emit(enc_ori(9u, 9u, 0x2000u));          // $t1 = 0x10002000
    emit(enc_sw(5u, 0, 9u));                 // *(0x10002000) = $a1
    emit(enc_lw(2u, 0, 9u));                 // $v0 = *(0x10002000)
    emit(kJrRa);
    emit(kNop);

    const std::vector<uint8_t> elf_bytes = build_stripped_elf32(kTextBase, kTextBase, text, 0u, {});

    ps2::recomp::ElfImage img{};
    std::string err;
    CHECK_TRUE(img.load_from_bytes(elf_bytes.data(), elf_bytes.size(), err));
    const auto analysis = ps2::recomp::ElfAnalyzer::analyze_image(img);
    CHECK_TRUE(analysis.ok);

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ps2recomp_phase4b_t2_mmio";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    ps2::recomp::SsaEmitterConfig cfg{};
    cfg.fold_static_mmio = true;
    const auto emit_res = ps2::recomp::SsaLifterEmitter::emit_to_directory(img, analysis, tmp_dir, cfg);
    CHECK_TRUE(emit_res.ok);
    CHECK_EQ(emit_res.folded_mmio_ops, 3u);
    CHECK_TRUE(!emit_res.shard_files.empty());

    // Verify compiler-portable warning-suppression pragma block is emitted into generated shards
    {
        std::ifstream ifs(emit_res.shard_files[0], std::ios::binary);
        CHECK_TRUE(ifs.is_open());
        const std::string shard_src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK_TRUE(shard_src.find("#pragma GCC diagnostic push") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma GCC diagnostic ignored \"-Wunused-label\"") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma GCC diagnostic ignored \"-Wunused-variable\"") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma GCC diagnostic ignored \"-Wunused-parameter\"") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma GCC diagnostic ignored \"-Wconversion\"") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma GCC diagnostic ignored \"-Wself-assign\"") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma warning(push)") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma warning(disable : 4100 4101 4102)") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma GCC diagnostic pop") != std::string::npos);
        CHECK_TRUE(shard_src.find("#pragma warning(pop)") != std::string::npos);
    }

    const std::filesystem::path dll_path = tmp_dir / "aot_mmio.dll";
    std::string build_log;
    CHECK_TRUE(compile_aot_dll(emit_res, dll_path, build_log));

    {
        ScopedSharedLib lib;
        CHECK_TRUE(lib.load(dll_path));
        using RegisterAllFn = void (*)(ps2::ee::FlatFnTable*);
        auto reg_fn = reinterpret_cast<RegisterAllFn>(lib.sym("ps2_aot_register_all"));
        CHECK_TRUE(reg_fn != nullptr);

        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        CHECK_TRUE(arena.enable_fault_trap(true));

        ps2::ee::FlatFnTable fn_table;
        ps2::ee::EeKernel    kernel(arena, fn_table);
        kernel.reset();

        if (reg_fn != nullptr) {
            reg_fn(&fn_table);
            ps2::ee::EEContext ctx{};
            ctx.init(arena.rdram_ptr());
            ctx.bind_fastmem(arena.base());
            ctx.set_gpr_u32(4u, 0x00445566u); // GS_BGCOLOR
            ctx.set_gpr_u32(5u, 0x13579BDFu); // EE I/O 0x10002000
            ctx.set_gpr_u32(31u, 0xFFFFFFFCu);

            ps2::ee::aot::HostRuntimeBinder<ps2::ee::FastMemArena, ps2::ee::EeKernel, ps2::ee::FlatFnTable> binder{
                &arena, &kernel, &fn_table, nullptr
            };
            ps2::ee::aot::RecompRuntimeCtx rctx = binder.make_ctx();
            fn_table.dispatch(kTextBase, ctx, &rctx);

            CHECK_EQ(arena.veh_mmio_trap_count(), 0u); // ZERO VEH traps via static MMIO folding!
            CHECK_EQ(arena.mmio().gs_priv().bgcolor, 0x00445566ULL);
            CHECK_EQ(ctx.gpr_u32(2u), 0x13579BDFu);
        }

        arena.enable_fault_trap(false);
    }

    // Exercise ps2_next_recomp CLI end-to-end
    const std::filesystem::path cli_exe = find_cli_binary();
    CHECK_TRUE(std::filesystem::exists(cli_exe));
    if (std::filesystem::exists(cli_exe)) {
        const std::filesystem::path elf_file = tmp_dir / "synthetic.elf";
        const std::filesystem::path cli_out  = tmp_dir / "cli_out";
        {
            std::ofstream ofs(elf_file, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(elf_bytes.data()), static_cast<std::streamsize>(elf_bytes.size()));
        }
        std::string cli_log;
        const int rc = run_process_args(cli_exe, {
            "--elf", elf_file.string(),
            "--out", cli_out.string(),
            "--shards", "2"
        }, cli_log);
        CHECK_EQ(rc, 0);
        CHECK_TRUE(std::filesystem::exists(cli_out / "recomp_report.json"));
        CHECK_TRUE(std::filesystem::exists(cli_out / "recomp_functions.hpp"));
        CHECK_TRUE(std::filesystem::exists(cli_out / "recomp_registry.cpp"));
        CHECK_TRUE(std::filesystem::exists(cli_out / "recomp_shard_000.cpp"));

        std::ifstream ifs(cli_out / "recomp_report.json");
        std::string json_text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK_TRUE(json_text.find("\"folded_mmio_ops\": 3") != std::string::npos);
    }

    std::filesystem::remove_all(tmp_dir, ec);

    // Commercial stripped PS2 ELF end-to-end benchmark (analyze + multi-shard C++20 emit < 2.0 s)
    struct CommercialElf {
        const char* label;
        const char* path;
    };
    const CommercialElf targets[] = {
        { "Busin 1 (SLPM_620.98)", "C:/src/Busin Project Recomp/Game/extracted/busin1/SLPM_620.98" },
        { "Busin 0 (SLPM_653.78)", "C:/src/Busin Project Recomp/Game/extracted/busin0/SLPM_653.78" },
    };

    for (const auto& t : targets) {
        const std::filesystem::path p(t.path);
        if (!std::filesystem::exists(p)) {
            std::cout << "  [INFO] Skipping " << t.label << " (not present on disk)\n";
            continue;
        }

        ps2::recomp::ElfImage cimg{};
        std::string cerr_str;
        CHECK_TRUE(cimg.load_from_file(p, cerr_str));
        const auto can = ps2::recomp::ElfAnalyzer::analyze_image(cimg);
        CHECK_TRUE(can.ok);

        const std::filesystem::path bench_out = std::filesystem::temp_directory_path() / "ps2recomp_phase4b_bench_out";
        std::filesystem::remove_all(bench_out, ec);

        ps2::recomp::SsaEmitterConfig bcfg{};
        bcfg.functions_per_shard = 256u;
        const auto cemit = ps2::recomp::SsaLifterEmitter::emit_to_directory(cimg, can, bench_out, bcfg);
        CHECK_TRUE(cemit.ok);

        const double total_ms = can.elapsed_ms + cemit.emit_elapsed_ms;
        std::cout << "  [BENCH] " << t.label
                  << " | analyze=" << std::fixed << std::setprecision(2) << can.elapsed_ms << " ms"
                  << " | emit=" << cemit.emit_elapsed_ms << " ms"
                  << " | total=" << total_ms << " ms"
                  << " | funcs=" << cemit.emitted_functions
                  << " | shards=" << cemit.emitted_shards
                  << " | scalar64=" << cemit.scalar_promoted_functions
                  << " | simd128=" << cemit.simd_128_functions
                  << " | scalar_gprs=" << cemit.scalar_promoted_gprs
                  << " | simd_gprs=" << cemit.simd_128_gprs
                  << " | mmio_folded=" << cemit.folded_mmio_ops
                  << " | jt=" << cemit.emitted_jump_tables << "\n";

        CHECK_TRUE(total_ms < 2000.0);
        CHECK_TRUE(cemit.emitted_functions >= 2500u);
        CHECK_TRUE(cemit.emitted_shards >= 10u);
        // Even on EABI binaries that save/restore callee-saved $s0-$s7 via SQ/LQ (e.g. Busin 0),
        // thousands of leaf/small functions remain pure scalar-64 and >75% of all GPRs promote to uint64_t.
        CHECK_TRUE(cemit.scalar_promoted_functions >= 2500u);
        CHECK_TRUE(cemit.scalar_promoted_gprs > cemit.simd_128_gprs * 3u);

        std::filesystem::remove_all(bench_out, ec);
    }
}

// ============================================================================
// Test 3: Vu1MicroJitDynamicFallbackAndSelfModifyingMicrocode
// ============================================================================
void test_vu1_micro_jit_dynamic_fallback_and_smc() {
    std::cout << "[Test 3] Vu1MicroJitDynamicFallbackAndSelfModifyingMicrocode...\n";

    ps2::vu1::Vu1MicroJit jit{};
    auto vctx = std::make_unique<ps2::vu1::VU1Context>();

    // Helper to populate VU1 data memory + context inputs cleanly
    auto init_vu1_scene = [&](ps2::vu1::VU1Context& c) {
        c.reset();
        c.top = 0u;
        // [0..3]: 4x4 matrix col0..col3: scale (2,3,4) + translate (10.125, 20.25, 30.5)
        // M * (2.5, 3.25, 4.125, 1.0) = (15.125, 30.0, 47.0, 1.0)
        // Note: 15.125 * 16 = 242, let's use sub-pixel fractional coord 15.03125 so shadow_f32 preserves precision!
        c.vu_mem[0] = _mm_setr_ps(2.0f, 0.0f, 0.0f, 0.0f);
        c.vu_mem[1] = _mm_setr_ps(0.0f, 3.0f, 0.0f, 0.0f);
        c.vu_mem[2] = _mm_setr_ps(0.0f, 0.0f, 4.0f, 0.0f);
        c.vu_mem[3] = _mm_setr_ps(10.03125f, 20.0625f, 30.125f, 1.0f);
        c.vu_mem[4] = _mm_setr_ps(2.5f, 3.0f, 4.0f, 1.0f);   // input vertex -> (15.03125, 29.0625, 46.125, 1.0)
        c.vu_mem[5] = _mm_setr_ps(16.0f, 4.0f, 9.0f, 2.0f);  // DIV/ERSQRT input: 16/4=4, 1/sqrt(9)=1/3
        // GIFtag at [10]: PACKED, NLOOP=1, EOP=1, NREG=1, REG0=0x05 (XYZ2)
        alignas(16) uint64_t giftag[2] = { (1ULL << 60u) | (1ULL << 15u) | 1ULL, 0x5ULL };
        std::memcpy(&c.vu_mem[10], giftag, 16u);
    };

    // Build unregistered VLIW microprogram covering all VU1 AOT invariants:
    //   PC 0: NOP | XTOP vi1                        (vi1 = 0)
    //   PC 1: NOP | LQI.xyzw vf1, (vi1++)           (col0)
    //   PC 2: NOP | LQI.xyzw vf2, (vi1++)           (col1)
    //   PC 3: NOP | LQI.xyzw vf3, (vi1++)           (col2)
    //   PC 4: NOP | LQI.xyzw vf4, (vi1++)           (col3)
    //   PC 5: NOP | LQI.xyzw vf5, (vi1++)           (vin)
    //   PC 6: MULAx.xyzw  vf1, vf5x | LQ.xyzw vf8, 0(vi1)   (vf8 = vu_mem[5] = {16,4,9,2})
    //   PC 7: MADDAy.xyzw vf2, vf5y | IADDIU vi2, vi0, 11   (output vertex slot = 11)
    //   PC 8: MADDAz.xyzw vf3, vf5z | IADDIU vi3, vi0, 0x8000 (ADC=1 flag in vi3!)
    //   PC 9: MADDw.xyzw  vf6, vf4, vf5w | DIV Q, vf8x, vf8y (16 / 4 = 4.0)
    //  PC 10: FTOI4.xyz   vf7, vf6 | ERSQRT P, vf8z         (1 / sqrt(9) = 1/3)
    //  PC 11: CLIPw.xyz   vf6, vf6 | MFIR.w vf7, vi3        (ADC in .w, MUST preserve vf7.xyz shadow!)
    //  PC 12: NOP | SQI.xyzw vf7, (vi2++)                   (store transformed vertex + shadow @ [11])
    //  PC 13: NOP | WAITQ                                   (stall until Q ready = 4.0)
    //  PC 14: MULq.xyzw   vf9, vf8, Q | MFP.x vf10, P       (vf9 = {64,16,36,8}, vf10.x = 1/3)
    //  PC 15: NOP | NOP                                     (wait for CLIPw 4-cycle FlagPipe4!)
    //  PC 16: NOP | FCAND vi1, 0x3F                         (CLIPw matured -> +X,+Y,+Z => vi1 = 1)
    //  PC 17: NOP | IADDIU vi4, vi0, 2                      (loop counter = 2)
    //  PC 18: NOP | IADDIU vi5, vi0, 0                      (accumulator = 0)
    //  -- loop_body (PC 19) testing IALU -> IBNE vi_pre_hazard! --
    //  PC 19: NOP | IADDI vi4, vi4, -1                      (vi4: 2->1, 1->0, 0->-1)
    //  PC 20: NOP | IBNE  vi4, vi0, -2                      (reads OLD vi4 before PC 19! iterates for old=2,1; exits at old=0!)
    //  PC 21: NOP | IADDI vi5, vi5, 10                      (delay slot: runs 3 times -> vi5 = 30! patched later to +100!)
    //  PC 22: NOP | IADDIU vi6, vi0, 10                     (GIFtag @ [10])
    //  PC 23: NOP[E] | XGKICK vi6                           (kick GIFtag + vertex [11]!)
    //  PC 24: NOP | NOP                                     (E-bit delay slot)
    std::array<uint64_t, 2048> micro{};
    micro[0]  = vu_pair(vu_upper_nop(), vu_lower_sp2(0u, 1u, 0u, 0x68u));                              // XTOP vi1
    micro[1]  = vu_pair(vu_upper_nop(), vu_lower_sp2(0xFu, 1u, 1u, 0x34u));                            // LQI vf1, (vi1++)
    micro[2]  = vu_pair(vu_upper_nop(), vu_lower_sp2(0xFu, 2u, 1u, 0x34u));                            // LQI vf2, (vi1++)
    micro[3]  = vu_pair(vu_upper_nop(), vu_lower_sp2(0xFu, 3u, 1u, 0x34u));                            // LQI vf3, (vi1++)
    micro[4]  = vu_pair(vu_upper_nop(), vu_lower_sp2(0xFu, 4u, 1u, 0x34u));                            // LQI vf4, (vi1++)
    micro[5]  = vu_pair(vu_upper_nop(), vu_lower_sp2(0xFu, 5u, 1u, 0x34u));                            // LQI vf5, (vi1++)
    micro[6]  = vu_pair(vu_upper_sp2(0xFu, 5u, 1u, 0x18u), vu_lower_lq(0xFu, 8u, 1u, 0));              // MULAx | LQ vf8, 0(vi1)
    micro[7]  = vu_pair(vu_upper_sp2(0xFu, 5u, 2u, 0x09u), vu_lower_iaddiu(2u, 0u, 11u));              // MADDAy | IADDIU vi2, 11
    micro[8]  = vu_pair(vu_upper_sp2(0xFu, 5u, 3u, 0x0Au), vu_lower_iaddi(3u, 0u, -1));                // MADDAz | IADDI vi3, -1 (0xFFFF -> ADC bit 0x8000 set)
    micro[9]  = vu_pair(vu_upper_fmac(0xFu, 5u, 4u, 6u, 0x0Bu), vu_lower_sp2((1u << 2u) | 0u, 8u, 8u, 0x38u)); // MADDw | DIV vf8x/vf8y
    micro[10] = vu_pair(vu_upper_sp2(0xEu, 7u, 6u, 0x15u), vu_lower_sp2(2u, 0u, 8u, 0x77u));           // FTOI4.xyz vf7, vf6 | ERSQRT vf8z
    micro[11] = vu_pair(vu_upper_sp2(0xEu, 6u, 6u, 0x1Fu), vu_lower_sp2(0x1u, 7u, 3u, 0x3Du));         // CLIPw | MFIR.w vf7, vi3
    micro[12] = vu_pair(vu_upper_nop(), vu_lower_sp2(0xFu, 2u, 7u, 0x35u));                            // SQI vf7, (vi2++)
    micro[13] = vu_pair(vu_upper_nop(), vu_lower_sp2(0u, 0u, 0u, 0x3Bu));                              // WAITQ
    micro[14] = vu_pair(vu_upper_fmac(0xFu, 0u, 8u, 9u, 0x1Cu), vu_lower_sp2(0x8u, 10u, 0u, 0x64u));   // MULq vf9 | MFP.x vf10
    micro[15] = vu_pair(vu_upper_nop(), vu_lower_nop());
    micro[16] = vu_pair(vu_upper_nop(), vu_lower_fcand(0x3Fu));                                        // FCAND vi1, 0x3F
    micro[17] = vu_pair(vu_upper_nop(), vu_lower_iaddiu(4u, 0u, 2u));                                  // vi4 = 2
    micro[18] = vu_pair(vu_upper_nop(), vu_lower_iaddiu(5u, 0u, 0u));                                  // vi5 = 0
    micro[19] = vu_pair(vu_upper_nop(), vu_lower_iaddi(4u, 4u, -1));                                   // vi4 -= 1
    micro[20] = vu_pair(vu_upper_nop(), vu_lower_ibne(4u, 0u, -2));                                    // IBNE (pc+1-2 = 19) -> vi_pre_hazard!
    micro[21] = vu_pair(vu_upper_nop(), vu_lower_iaddi(5u, 5u, 10));                                   // delay slot: vi5 += 10
    micro[22] = vu_pair(vu_upper_nop(), vu_lower_iaddiu(6u, 0u, 10u));                                 // vi6 = 10
    micro[23] = vu_pair(vu_upper_nop(true), vu_lower_sp2(0u, 0u, 6u, 0x6Cu));                          // E-bit | XGKICK vi6
    micro[24] = vu_pair(vu_upper_nop(), vu_lower_nop());

    struct KickCapture {
        int      count    = 0;
        uint16_t addr     = 0;
        bool     host_csr_restored = false;
        unsigned int expected_csr = 0;
        ps2::vu1::XgkickParsedPacket pkt{};
    } kick_cap{};
    kick_cap.expected_csr = _mm_getcsr();

    auto run_once = [&]() {
        init_vu1_scene(*vctx);
        kick_cap.count = 0;
        vctx->xgkick_user = &kick_cap;
        vctx->on_xgkick = [](void* u, const ps2::vu1::VU1Context& c, uint16_t kick_addr) {
            auto* cap = static_cast<KickCapture*>(u);
            ++cap->count;
            cap->addr = kick_addr;
            cap->host_csr_restored = (_mm_getcsr() == cap->expected_csr);
            cap->pkt = ps2::vu1::parse_xgkick_stream(c, kick_addr);
        };
        return jit.execute_dynamic(*vctx, reinterpret_cast<const uint8_t*>(micro.data()), 0u);
    };

    // Run 1: JIT cache miss -> compile & execute
    CHECK_TRUE(run_once());
    CHECK_EQ(jit.jit_compiles(), 1u);
    CHECK_EQ(jit.jit_cache_hits(), 0u);
    CHECK_EQ(jit.aot_hits(), 0u);

    // Check transformed vertex, shadow preservation across MFIR.w, DIV/WAITQ, ERSQRT/MFP, CLIP/FCAND, IALU->IBNE hazard, XGKICK
    CHECK_TRUE(vctx->has_shadow(11u)); // MFIR.w MUST preserve .xyz pre-FTOI4 shadow!
    alignas(16) float f9[4], f10[4], sh11[4];
    _mm_store_ps(f9,   vctx->vf[9]);
    _mm_store_ps(f10,  vctx->vf[10]);
    _mm_store_ps(sh11, vctx->shadow_f32[11]);
    CHECK_NEAR(sh11[0], 15.03125f, 1e-5f);
    CHECK_NEAR(sh11[1], 29.0625f,  1e-5f);
    CHECK_NEAR(sh11[2], 46.125f,   1e-5f);
    CHECK_NEAR(f9[0],   64.0f,     1e-4f); // 16 * (16/4)
    CHECK_NEAR(f10[0],  1.0f / 3.0f, 1e-5f);
    CHECK_EQ(vctx->vi[1], 1u);             // FCAND saw CLIPw flags (+X,+Y,+Z)
    CHECK_EQ(vctx->vi[5], 30u);            // vi_pre_hazard: loop ran with old vi4 = 2, 1, 0 -> 3 * 10 = 30!
    CHECK_EQ(kick_cap.count, 1);
    CHECK_EQ(kick_cap.addr, 10u);
    CHECK_TRUE(kick_cap.host_csr_restored);
    CHECK_EQ(kick_cap.pkt.vertices.size(), 1u);
    if (!kick_cap.pkt.vertices.empty()) {
        CHECK_NEAR(kick_cap.pkt.vertices[0].x, 15.03125f, 1e-5f);
        CHECK_NEAR(kick_cap.pkt.vertices[0].y, 29.0625f,  1e-5f);
        CHECK_EQ(kick_cap.pkt.vertices[0].drawing_kick, false); // ADC bit 0x8000 disables drawing kick!
    }

    // Run 2: Identical microcode -> JIT cache hit!
    CHECK_TRUE(run_once());
    CHECK_EQ(jit.jit_compiles(), 1u);
    CHECK_EQ(jit.jit_cache_hits(), 1u);
    CHECK_EQ(vctx->vi[5], 30u);

    // Run 3: In-place runtime self-modifying microcode (patch PC 21 delay slot from +10 to +15) -> hash invalidation & recompile!
    micro[21] = vu_pair(vu_upper_nop(), vu_lower_iaddi(5u, 5u, 15));
    CHECK_TRUE(run_once());
    CHECK_EQ(jit.jit_compiles(), 2u);
    CHECK_EQ(jit.jit_cache_hits(), 1u);
    CHECK_EQ(vctx->vi[5], 45u); // 3 * 15 = 45!

    // Run 4: Registered static AOT kernel takes priority over dynamic JIT!
    {
        std::array<uint64_t, 2048> aot_micro{};
        aot_micro[0] = vu_pair(vu_upper_nop(true), vu_lower_nop());
        aot_micro[1] = vu_pair(vu_upper_nop(), vu_lower_nop());
        const uint64_t aot_hash = ps2::vu1::Vu1AotRegistry::hash_micro_program(aot_micro.data(), 0u, 2048u);
        auto mock_aot = [](ps2::vu1::VU1Context& c) noexcept {
            c.vi[7] = 0x5A5Au;
            c.abnormal_exit = false;
        };
        CHECK_TRUE(ps2::vu1::Vu1AotRegistry::instance().register_kernel(aot_hash, 0u, ps2::vu1::kKernelNone, mock_aot, "mock_aot_t3"));
        vctx->reset();
        CHECK_TRUE(jit.execute_or_compile(*vctx, aot_micro.data(), 0u, 2048u));
        CHECK_EQ(jit.aot_hits(), 1u);
        CHECK_EQ(vctx->vi[7], 0x5A5Au);
    }

    // Run 5: VU0 Micro Mode bridge (execute_vu0_micro for VCALLMS/VCALLMSR)
    {
        ps2::ee::FastMemArena arena;
        CHECK_TRUE(arena.init());
        ps2::ee::EEContext ee_ctx{};
        ee_ctx.init(arena.rdram_ptr());
        ee_ctx.bind_fastmem(arena.base());

        // Seed VU0 data mem [0] = (1.0, 2.0, 3.0, 4.0)
        const float v0_in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        std::memcpy(arena.vu0_data_ptr(), v0_in, 16u);

        // VU0 microprogram @ byte 0:
        //   PC 0: NOP[I] | 2.5f               (loads reg_i = 2.5f)
        //   PC 1: NOP    | LQ.xyzw vf1, 0(vi0)
        //   PC 2: MULi.xyzw vf2, vf1, I | NOP
        //   PC 3: NOP[E] | SQ.xyzw vf2, 1(vi0)
        //   PC 4: NOP    | NOP
        std::array<uint64_t, 512> vu0_prog{};
        vu0_prog[0] = vu_pair(vu_upper_nop(false, true), std::bit_cast<uint32_t>(2.5f));
        vu0_prog[1] = vu_pair(vu_upper_nop(), vu_lower_lq(0xFu, 1u, 0u, 0));
        vu0_prog[2] = vu_pair(vu_upper_fmac(0xFu, 0u, 1u, 2u, 0x1Eu), vu_lower_nop());
        vu0_prog[3] = vu_pair(vu_upper_nop(true), vu_lower_sq(0xFu, 2u, 0u, 1));
        vu0_prog[4] = vu_pair(vu_upper_nop(), vu_lower_nop());
        std::memcpy(arena.vu0_code_ptr(), vu0_prog.data(), vu0_prog.size() * sizeof(uint64_t));

        CHECK_TRUE(jit.execute_vu0_micro(ee_ctx, arena, 0u));

        alignas(16) float vf2[4], mem1[4];
        _mm_store_ps(vf2, ee_ctx.vu0_vf[2]);
        std::memcpy(mem1, arena.vu0_data_ptr() + 16u, 16u);
        CHECK_NEAR(vf2[0],  2.5f,  1e-5f);
        CHECK_NEAR(vf2[1],  5.0f,  1e-5f);
        CHECK_NEAR(vf2[2],  7.5f,  1e-5f);
        CHECK_NEAR(vf2[3],  10.0f, 1e-5f);
        CHECK_EQ(std::memcmp(vf2, mem1, 16u), 0);
    }
}

} // namespace

int main() {
    test_ssa_lifter_compiled_cpp_parity_vs_interpreter();
    test_static_mmio_folding_sharding_and_commercial_benchmark();
    test_vu1_micro_jit_dynamic_fallback_and_smc();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_r5900_vu0_lifter_tests (Suite #12) — 0 failures.\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_r5900_vu0_lifter_tests (Suite #12) — " << g_failures << " failure(s).\n";
    return 1;
}
