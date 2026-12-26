// tests/ps2_iop_irx_jit_tests.cpp
// Phase 3A Test Suite (#9):
// - Test 1: Zero-dependency DEFLATE / Zlib codec (empty, small, RLE, 128 KiB random, zero-alloc into, corrupt rejection)
// - Test 2: ELF32-MIPS .IRX relocatable loader (.iopmod, R_MIPS_HI16+negative LO16, R_MIPS_26, R_MIPS_32),
//           O(1) 0x41C00000/0x41E00000 export/import dispatch, SIF RPC registration & IOPRP ROMDIR Fast-HLE interception
// - Test 3: R3000aMiniJit bit-exactness (ForceInterpreter vs TieredX64) across full MIPS I ISA, DIV/DIVU edge cases,
//           LWL/LWR/SWL/SWR, load-delay & cancelled load-delay, branch-delay, SMC mid-loop invalidation, HLE calls & >=10x speedup
// - Test 4: CdvdVfs (.ISO 2048 B, .BIN Mode 2 XA Form 1 2352 B, .CHD v5 cdzl DEFLATE + LRU cache, Host L10N Overlay VFS)
// - Test 5: McServHle (8 MiB .ps2 528 B pages + 128 B Hamming SEC-DED ECC, FAT/dirs/wildcards, Virtual Folder Card)
//           & PadManHle (lock-free seq-lock DualShock 2 modes 0x41/0x73/0x79 + actuators + 32 B EE RDRAM DMA sync)

#include "common/deflate_codec.hpp"
#include "common/xxh3_64.hpp"
#include "iop_hle/cdvd_vfs.hpp"
#include "iop_hle/iop_core.hpp"
#include "iop_hle/irx_loader.hpp"
#include "iop_hle/mc_pad_hle.hpp"
#include "iop_hle/r3000a_mini_jit.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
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
// MIPS I Instruction Encoders (for programmatic .IRX & R3000A test assembly)
// ============================================================================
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
constexpr uint32_t R_T0 = 8, R_T1 = 9, R_T2 = 10, R_T3 = 11, R_T4 = 12, R_T5 = 13, R_T6 = 14, R_T7 = 15;
constexpr uint32_t R_S0 = 16, R_S1 = 17, R_S2 = 18, R_S3 = 19, R_S4 = 20, R_S5 = 21, R_S6 = 22, R_S7 = 23;
constexpr uint32_t R_SP = 29, R_RA = 31;

constexpr uint32_t NOP()                                { return 0u; }
constexpr uint32_t SLL(uint32_t rd, uint32_t rt, uint32_t sh)  { return mips_r(0, rt, rd, sh, 0x00); }
constexpr uint32_t SRL(uint32_t rd, uint32_t rt, uint32_t sh)  { return mips_r(0, rt, rd, sh, 0x02); }
constexpr uint32_t SRA(uint32_t rd, uint32_t rt, uint32_t sh)  { return mips_r(0, rt, rd, sh, 0x03); }
constexpr uint32_t SLLV(uint32_t rd, uint32_t rt, uint32_t rs) { return mips_r(rs, rt, rd, 0, 0x04); }
constexpr uint32_t SRLV(uint32_t rd, uint32_t rt, uint32_t rs) { return mips_r(rs, rt, rd, 0, 0x06); }
constexpr uint32_t SRAV(uint32_t rd, uint32_t rt, uint32_t rs) { return mips_r(rs, rt, rd, 0, 0x07); }
constexpr uint32_t JR(uint32_t rs)                      { return mips_r(rs, 0, 0, 0, 0x08); }
constexpr uint32_t JALR(uint32_t rd, uint32_t rs)       { return mips_r(rs, 0, rd, 0, 0x09); }
constexpr uint32_t MFHI(uint32_t rd)                    { return mips_r(0, 0, rd, 0, 0x10); }
constexpr uint32_t MFLO(uint32_t rd)                    { return mips_r(0, 0, rd, 0, 0x12); }
constexpr uint32_t MULT(uint32_t rs, uint32_t rt)       { return mips_r(rs, rt, 0, 0, 0x18); }
constexpr uint32_t MULTU(uint32_t rs, uint32_t rt)      { return mips_r(rs, rt, 0, 0, 0x19); }
constexpr uint32_t DIV(uint32_t rs, uint32_t rt)        { return mips_r(rs, rt, 0, 0, 0x1A); }
constexpr uint32_t DIVU(uint32_t rs, uint32_t rt)       { return mips_r(rs, rt, 0, 0, 0x1B); }
constexpr uint32_t ADDU(uint32_t rd, uint32_t rs, uint32_t rt) { return mips_r(rs, rt, rd, 0, 0x21); }
constexpr uint32_t SUBU(uint32_t rd, uint32_t rs, uint32_t rt) { return mips_r(rs, rt, rd, 0, 0x23); }
constexpr uint32_t AND_(uint32_t rd, uint32_t rs, uint32_t rt) { return mips_r(rs, rt, rd, 0, 0x24); }
constexpr uint32_t OR_(uint32_t rd, uint32_t rs, uint32_t rt)  { return mips_r(rs, rt, rd, 0, 0x25); }
constexpr uint32_t XOR_(uint32_t rd, uint32_t rs, uint32_t rt) { return mips_r(rs, rt, rd, 0, 0x26); }
constexpr uint32_t NOR_(uint32_t rd, uint32_t rs, uint32_t rt) { return mips_r(rs, rt, rd, 0, 0x27); }
constexpr uint32_t SLT(uint32_t rd, uint32_t rs, uint32_t rt)  { return mips_r(rs, rt, rd, 0, 0x2A); }
constexpr uint32_t SLTU(uint32_t rd, uint32_t rs, uint32_t rt) { return mips_r(rs, rt, rd, 0, 0x2B); }
constexpr uint32_t BLTZAL(uint32_t rs, int32_t off)     { return mips_i(0x01, rs, 0x10, off); }
constexpr uint32_t BGEZAL(uint32_t rs, int32_t off)     { return mips_i(0x01, rs, 0x11, off); }
constexpr uint32_t J_(uint32_t target)                  { return mips_j(0x02, target); }
constexpr uint32_t JAL(uint32_t target)                 { return mips_j(0x03, target); }
constexpr uint32_t BEQ(uint32_t rs, uint32_t rt, int32_t off)  { return mips_i(0x04, rs, rt, off); }
constexpr uint32_t BNE(uint32_t rs, uint32_t rt, int32_t off)  { return mips_i(0x05, rs, rt, off); }
constexpr uint32_t BLEZ(uint32_t rs, int32_t off)       { return mips_i(0x06, rs, 0, off); }
constexpr uint32_t BGTZ(uint32_t rs, int32_t off)       { return mips_i(0x07, rs, 0, off); }
constexpr uint32_t ADDIU(uint32_t rt, uint32_t rs, int32_t imm){ return mips_i(0x09, rs, rt, imm); }
constexpr uint32_t SLTI(uint32_t rt, uint32_t rs, int32_t imm) { return mips_i(0x0A, rs, rt, imm); }
constexpr uint32_t SLTIU(uint32_t rt, uint32_t rs, int32_t imm){ return mips_i(0x0B, rs, rt, imm); }
constexpr uint32_t ANDI(uint32_t rt, uint32_t rs, uint32_t imm){ return mips_i(0x0C, rs, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t ORI(uint32_t rt, uint32_t rs, uint32_t imm) { return mips_i(0x0D, rs, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t XORI(uint32_t rt, uint32_t rs, uint32_t imm){ return mips_i(0x0E, rs, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t LUI(uint32_t rt, uint32_t imm)       { return mips_i(0x0F, 0, rt, static_cast<int32_t>(imm)); }
constexpr uint32_t LB(uint32_t rt, int32_t off, uint32_t rs)   { return mips_i(0x20, rs, rt, off); }
constexpr uint32_t LH(uint32_t rt, int32_t off, uint32_t rs)   { return mips_i(0x21, rs, rt, off); }
constexpr uint32_t LWL(uint32_t rt, int32_t off, uint32_t rs)  { return mips_i(0x22, rs, rt, off); }
constexpr uint32_t LW(uint32_t rt, int32_t off, uint32_t rs)   { return mips_i(0x23, rs, rt, off); }
constexpr uint32_t LBU(uint32_t rt, int32_t off, uint32_t rs)  { return mips_i(0x24, rs, rt, off); }
constexpr uint32_t LHU(uint32_t rt, int32_t off, uint32_t rs)  { return mips_i(0x25, rs, rt, off); }
constexpr uint32_t LWR(uint32_t rt, int32_t off, uint32_t rs)  { return mips_i(0x26, rs, rt, off); }
constexpr uint32_t SB(uint32_t rt, int32_t off, uint32_t rs)   { return mips_i(0x28, rs, rt, off); }
constexpr uint32_t SH(uint32_t rt, int32_t off, uint32_t rs)   { return mips_i(0x29, rs, rt, off); }
constexpr uint32_t SWL(uint32_t rt, int32_t off, uint32_t rs)  { return mips_i(0x2A, rs, rt, off); }
constexpr uint32_t SW(uint32_t rt, int32_t off, uint32_t rs)   { return mips_i(0x2B, rs, rt, off); }
constexpr uint32_t SWR(uint32_t rt, int32_t off, uint32_t rs)  { return mips_i(0x2E, rs, rt, off); }

// ============================================================================
// Test 1: Zero-Dependency DEFLATE & Zlib Codec
// ============================================================================
void test_deflate_codec() {
    std::cout << "[Test 1] DeflateCodec (RFC 1951 raw DEFLATE + RFC 1950 Zlib)...\n";

    auto check_roundtrip = [](const std::vector<uint8_t>& input, const char* label, bool expect_compress) {
        const std::vector<uint8_t> raw_comp = ps2::common::deflate_compress_raw(input.data(), input.size());
        CHECK_TRUE(!raw_comp.empty());
        if (expect_compress) {
            CHECK_TRUE(raw_comp.size() < input.size() / 4u);
        }

        std::vector<uint8_t> raw_dec{};
        CHECK_TRUE(ps2::common::inflate_raw_deflate(raw_comp.data(), raw_comp.size(), raw_dec));
        CHECK_EQ(raw_dec.size(), input.size());
        if (raw_dec.size() == input.size() && !input.empty()) {
            CHECK_EQ(std::memcmp(raw_dec.data(), input.data(), input.size()), 0);
        }

        // Zero-allocation hot path
        std::vector<uint8_t> into_buf(input.size() + 16u, 0xAAu);
        std::size_t written = 0u;
        CHECK_TRUE(ps2::common::inflate_raw_deflate_into(raw_comp.data(), raw_comp.size(), into_buf.data(), input.size(), written));
        CHECK_EQ(written, input.size());
        if (!input.empty()) {
            CHECK_EQ(std::memcmp(into_buf.data(), input.data(), input.size()), 0);
        }

        // Zlib RFC 1950 round-trip
        const std::vector<uint8_t> zcomp = ps2::common::zlib_compress(input.data(), input.size());
        std::vector<uint8_t> zdec{};
        CHECK_TRUE(ps2::common::inflate_zlib(zcomp.data(), zcomp.size(), zdec));
        CHECK_EQ(zdec.size(), input.size());
        if (zdec.size() == input.size() && !input.empty()) {
            CHECK_EQ(std::memcmp(zdec.data(), input.data(), input.size()), 0);
        }

        (void)label;
    };

    // 1. Empty
    check_roundtrip({}, "empty", false);

    // 2. Small text
    {
        const std::string s = "PS2Recomp-Next Phase 3A: R3000A Mini-JIT + CHD v5 cdzl";
        check_roundtrip(std::vector<uint8_t>(s.begin(), s.end()), "small", false);
    }

    // 3. Repetitive RLE (64 KiB)
    {
        std::vector<uint8_t> rle(64u * 1024u);
        for (std::size_t i = 0u; i < rle.size(); ++i) {
            rle[i] = static_cast<uint8_t>((i & 15u) ^ ((i >> 10u) & 3u));
        }
        check_roundtrip(rle, "rle_64k", true);
    }

    // 4. 128 KiB pseudo-random (incompressible)
    {
        std::mt19937 rng(0x50533252u);
        std::vector<uint8_t> rnd(128u * 1024u);
        for (uint8_t& b : rnd) b = static_cast<uint8_t>(rng() & 0xFFu);
        check_roundtrip(rnd, "random_128k", false);
    }

    // 5. Corrupt & truncated stream rejections
    {
        const std::string payload = "Hello PS2 IOP World! Hello PS2 IOP World! Hello PS2 IOP World!";
        std::vector<uint8_t> zcomp = ps2::common::zlib_compress(
            reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
        std::vector<uint8_t> out{};

        // Corrupt Adler-32 trailer
        std::vector<uint8_t> bad_adler = zcomp;
        bad_adler.back() ^= 0x01u;
        CHECK_TRUE(!ps2::common::inflate_zlib(bad_adler.data(), bad_adler.size(), out));

        // Corrupt zlib header FCHECK
        std::vector<uint8_t> bad_hdr = zcomp;
        bad_hdr[1] ^= 0x03u;
        CHECK_TRUE(!ps2::common::inflate_zlib(bad_hdr.data(), bad_hdr.size(), out));

        // Truncated stream
        CHECK_TRUE(!ps2::common::inflate_zlib(zcomp.data(), zcomp.size() - 3u, out));

        // Reserved DEFLATE BTYPE=3 (bits 0b111 = 0x07)
        const uint8_t bad_btype[2] = {0x07u, 0x00u};
        CHECK_TRUE(!ps2::common::inflate_raw_deflate(bad_btype, sizeof(bad_btype), out));

        // Insufficient output capacity in zero-alloc path
        const std::vector<uint8_t> raw = ps2::common::deflate_compress_raw(
            reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
        uint8_t tiny[4]{};
        std::size_t w = 0u;
        CHECK_TRUE(!ps2::common::inflate_raw_deflate_into(raw.data(), raw.size(), tiny, sizeof(tiny), w));
    }
}

// ============================================================================
// Test 2: ELF32-MIPS .IRX Relocatable Loader, O(1) Exports/Imports & IOPRP ROMDIR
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

std::vector<uint8_t> build_synthetic_irx() {
    // Sections:
    // 0: NULL
    // 1: .iopmod (SHT_SCE_IOPMOD = 0x70000080)
    // 2: .text   (SHF_ALLOC | SHF_EXECINSTR)
    // 3: .data   (SHF_ALLOC | SHF_WRITE)
    // 4: .bss    (SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 256 B)
    // 5: .symtab (SHT_SYMTAB)
    // 6: .rel.text (SHT_REL, sh_link=5, sh_info=2)
    // 7: .rel.data (SHT_REL, sh_link=5, sh_info=3)
    //
    // Symbols:
    // 0: UNDEF
    // 1: sec .text (shndx=2, val=0)
    // 2: sec .data (shndx=3, val=0)
    // 3: sec .bss  (shndx=4, val=0)
    // 4: data_magic_plus16 (shndx=3, val=32)  <-- referenced with negative -16 LO16 -> hits .data + 16!

    // Layout inside .data:
    // +0x00: uint32_t ptr_to_bss (relocated by R_MIPS_32 with sym 3 [.bss])
    // +0x04: uint32_t pad[3]
    // +0x10: uint32_t magic = 0xCAFEBABEu  <-- targeted by (sym4 - 16) via HI16 + negative LO16!
    // +0x14: char msg[] = "BUSIN_IRX_OK\0" (13 B -> padded to +0x24)
    // +0x24: iop_sema_t {attr=0, opt=0, initial=1, max=4} (16 B -> +0x34)
    // +0x34: Export table 0x41C00000 ("custsnd", ver 0x0102): 5 fptrs (0..3 = module_start, 4 = custom_add_mul) + 0
    //        size = 20 + 6*4 = 44 B -> ends at +0x60
    // +0x60: Import table "sysmem"  (ord 4: AllocSysMemory) -> 20 + 8 + 4 = 32 B -> +0x80
    // +0x80: Import table "thsemap" (ord 4: CreateSema, ord 6: SignalSema, ord 9: PollSema) -> 20 + 24 + 4 = 48 B -> +0xB0
    // +0xB0: Import table "sysclib" (ord 23: strcpy, ord 27: strlen) -> 20 + 16 + 4 = 40 B -> +0xD8
    // +0xD8: Import table "sifcmd"  (ord 19: sceSifSetRpcQueue, ord 17: sceSifRegisterRpc) -> 20 + 16 + 4 = 40 B -> +0x100
    // +0x100: SifRpcDataQueue (16 B) at +0x100, SifRpcServerData (64 B) at +0x110, rpc_buf (32 B) at +0x150 -> total 0x170

    constexpr uint32_t kDataOffBssPtr     = 0x00u;
    constexpr uint32_t kDataOffMagic      = 0x10u;
    constexpr uint32_t kDataOffMsg        = 0x14u;
    constexpr uint32_t kDataOffSemaParam  = 0x24u;
    constexpr uint32_t kDataOffExport     = 0x34u;
    constexpr uint32_t kDataOffImpSysmem  = 0x60u;
    constexpr uint32_t kDataOffImpThsema  = 0x80u;
    constexpr uint32_t kDataOffImpSysclib = 0xB0u;
    constexpr uint32_t kDataOffImpSifcmd  = 0xD8u;
    constexpr uint32_t kDataOffRpcQd      = 0x100u;
    constexpr uint32_t kDataOffRpcSd      = 0x110u;
    constexpr uint32_t kDataOffRpcBuf     = 0x150u;
    constexpr uint32_t kDataTotalSize     = 0x170u;

    // Stub offsets inside .data (20 bytes past each import table header)
    constexpr uint32_t kStubAllocSysMem   = kDataOffImpSysmem  + 20u;
    constexpr uint32_t kStubCreateSema    = kDataOffImpThsema  + 20u;
    constexpr uint32_t kStubSignalSema    = kDataOffImpThsema  + 28u;
    constexpr uint32_t kStubPollSema      = kDataOffImpThsema  + 36u;
    constexpr uint32_t kStubStrcpy        = kDataOffImpSysclib + 20u;
    constexpr uint32_t kStubStrlen        = kDataOffImpSysclib + 28u;
    constexpr uint32_t kStubSetRpcQueue   = kDataOffImpSifcmd  + 20u;
    constexpr uint32_t kStubRegisterRpc   = kDataOffImpSifcmd  + 28u;

    struct RelRec { uint32_t off; uint32_t sym; uint32_t type; };
    std::vector<uint32_t> text_insns{};
    std::vector<RelRec>   rel_text{};
    std::vector<RelRec>   rel_data{};

    auto emit_t = [&](uint32_t w) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(text_insns.size() * 4u);
        text_insns.push_back(w);
        return off;
    };

    // --- module_start (at .text + 0) ---
    emit_t(ADDIU(R_SP, R_SP, -64));
    emit_t(SW(R_RA, 60, R_SP));
    emit_t(SW(R_S0, 56, R_SP));
    emit_t(SW(R_S1, 52, R_SP));
    emit_t(SW(R_S2, 48, R_SP));
    emit_t(SW(R_S3, 44, R_SP));

    // 1. Load .data base into $s0 via R_MIPS_HI16 + R_MIPS_LO16 (sym 2 = .data)
    rel_text.push_back({emit_t(LUI(R_S0, 0u)), 2u, 5u});
    rel_text.push_back({emit_t(ADDIU(R_S0, R_S0, 0)), 2u, 6u});

    // 2. Load magic 0xCAFEBABE using sym 4 (.data + 32) with NEGATIVE -16 LO16 addend!
    rel_text.push_back({emit_t(LUI(R_T0, 0u)), 4u, 5u});
    rel_text.push_back({emit_t(ADDIU(R_T0, R_T0, -16)), 4u, 6u});
    emit_t(LW(R_S1, 0, R_T0)); // $s1 = 0xCAFEBABE (after delay)
    emit_t(NOP());

    // 3. Load relocated .bss pointer from .data + 0 into $s2 (relocated via R_MIPS_32 in .rel.data)
    emit_t(LW(R_S2, static_cast<int32_t>(kDataOffBssPtr), R_S0));
    emit_t(NOP());
    emit_t(SW(R_S1, 0, R_S2)); // bss[0] = 0xCAFEBABE

    // 4. Call sysmem::AllocSysMemory(0, 256, 0) via R_MIPS_26 JAL to import stub in .data
    emit_t(ADDIU(R_A0, R_ZERO, 0));
    emit_t(ADDIU(R_A1, R_ZERO, 256));
    emit_t(ADDIU(R_A2, R_ZERO, 0));
    rel_text.push_back({emit_t(JAL(kStubAllocSysMem)), 2u, 4u}); // R_MIPS_26 targeting .data + stub
    emit_t(NOP());
    emit_t(ADDU(R_S3, R_V0, R_ZERO)); // $s3 = allocated IOP buffer
    emit_t(SW(R_S3, 4, R_S2));        // bss[1] = alloc ptr

    // 5. Call sysclib::strcpy($s3, .data + kDataOffMsg) then strlen($s3)
    emit_t(ADDU(R_A0, R_S3, R_ZERO));
    emit_t(ADDIU(R_A1, R_S0, static_cast<int32_t>(kDataOffMsg)));
    rel_text.push_back({emit_t(JAL(kStubStrcpy)), 2u, 4u});
    emit_t(NOP());

    emit_t(ADDU(R_A0, R_S3, R_ZERO));
    rel_text.push_back({emit_t(JAL(kStubStrlen)), 2u, 4u});
    emit_t(NOP());
    emit_t(SW(R_V0, 8, R_S2)); // bss[2] = strlen("BUSIN_IRX_OK") == 12

    // 6. Call thsemap::CreateSema(.data + kDataOffSemaParam), SignalSema, PollSema
    emit_t(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffSemaParam)));
    rel_text.push_back({emit_t(JAL(kStubCreateSema)), 2u, 4u});
    emit_t(NOP());
    emit_t(SW(R_V0, 12, R_S2)); // bss[3] = sema_id
    emit_t(ADDU(R_A0, R_V0, R_ZERO));
    rel_text.push_back({emit_t(JAL(kStubSignalSema)), 2u, 4u});
    emit_t(NOP());
    emit_t(LW(R_A0, 12, R_S2));
    emit_t(NOP());
    rel_text.push_back({emit_t(JAL(kStubPollSema)), 2u, 4u});
    emit_t(NOP());
    emit_t(SW(R_V0, 16, R_S2)); // bss[4] = poll rc (0)

    // 7. Call sifcmd::sceSifSetRpcQueue(qd, 1) and sceSifRegisterRpc(sd, 0x80009999, rpc_fn, buf, 0, 0, qd)
    emit_t(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffRpcQd)));
    emit_t(ADDIU(R_A1, R_ZERO, 1));
    rel_text.push_back({emit_t(JAL(kStubSetRpcQueue)), 2u, 4u});
    emit_t(NOP());

    // Push stack args: sp+16 = 0 (cfunc), sp+20 = 0 (cbuf), sp+24 = qd
    emit_t(SW(R_ZERO, 16, R_SP));
    emit_t(SW(R_ZERO, 20, R_SP));
    emit_t(ADDIU(R_T1, R_S0, static_cast<int32_t>(kDataOffRpcQd)));
    emit_t(SW(R_T1, 24, R_SP));
    emit_t(ADDIU(R_A0, R_S0, static_cast<int32_t>(kDataOffRpcSd)));
    emit_t(LUI(R_A1, 0x8000u));
    emit_t(ORI(R_A1, R_A1, 0x9999u));
    // $a2 = .text + rpc_fn_off (patch offset after we know rpc_fn_off!)
    const std::size_t rpc_hi_idx = text_insns.size();
    rel_text.push_back({emit_t(LUI(R_A2, 0u)), 1u, 5u});
    const std::size_t rpc_lo_idx = text_insns.size();
    rel_text.push_back({emit_t(ADDIU(R_A2, R_A2, 0)), 1u, 6u});
    emit_t(ADDIU(R_A3, R_S0, static_cast<int32_t>(kDataOffRpcBuf)));
    rel_text.push_back({emit_t(JAL(kStubRegisterRpc)), 2u, 4u});
    emit_t(NOP());

    // Return 0 (MODULE_RESIDENT_END)
    emit_t(ADDIU(R_V0, R_ZERO, 0));
    emit_t(LW(R_S3, 44, R_SP));
    emit_t(LW(R_S2, 48, R_SP));
    emit_t(LW(R_S1, 52, R_SP));
    emit_t(LW(R_S0, 56, R_SP));
    emit_t(LW(R_RA, 60, R_SP));
    emit_t(ADDIU(R_SP, R_SP, 64));
    emit_t(JR(R_RA));
    emit_t(NOP());

    // --- custom_add_mul(a0, a1) -> (a0 + a1) * 3 ---
    const uint32_t custom_fn_off = static_cast<uint32_t>(text_insns.size() * 4u);
    emit_t(ADDU(R_T0, R_A0, R_A1));
    emit_t(SLL(R_T1, R_T0, 1u));
    emit_t(JR(R_RA));
    emit_t(ADDU(R_V0, R_T0, R_T1)); // delay slot!

    // --- rpc_handler(fno, buf, sz) -> returns buf ---
    const uint32_t rpc_fn_off = static_cast<uint32_t>(text_insns.size() * 4u);
    emit_t(JR(R_RA));
    emit_t(ADDU(R_V0, R_A1, R_ZERO));

    // Patch rpc_fn_off into LUI/ADDIU
    text_insns[rpc_hi_idx] = LUI(R_A2, (rpc_fn_off >> 16u) & 0xFFFFu);
    text_insns[rpc_lo_idx] = ADDIU(R_A2, R_A2, static_cast<int32_t>(rpc_fn_off & 0xFFFFu));

    std::vector<uint8_t> text_bytes{};
    for (uint32_t w : text_insns) append_u32(text_bytes, w);

    // Build .data bytes
    std::vector<uint8_t> data_bytes(kDataTotalSize, 0u);
    auto wr32_d = [&](uint32_t off, uint32_t val) { std::memcpy(data_bytes.data() + off, &val, 4u); };
    auto wr16_d = [&](uint32_t off, uint16_t val) { std::memcpy(data_bytes.data() + off, &val, 2u); };

    wr32_d(kDataOffBssPtr, 0u);
    rel_data.push_back({kDataOffBssPtr, 3u, 2u}); // R_MIPS_32 -> .bss + 0
    wr32_d(kDataOffMagic, 0xCAFEBABEu);
    std::memcpy(data_bytes.data() + kDataOffMsg, "BUSIN_IRX_OK", 13u);
    wr32_d(kDataOffSemaParam + 8u, 1u); // initial=1
    wr32_d(kDataOffSemaParam + 12u, 4u); // max=4

    // Export table 0x41C00000 "custsnd" ver 0x0102
    wr32_d(kDataOffExport + 0u, ps2::iop::IopCore::kExportMagic);
    wr16_d(kDataOffExport + 8u, 0x0102u);
    std::memcpy(data_bytes.data() + kDataOffExport + 12u, "custsnd", 7u);
    for (uint32_t i = 0u; i < 4u; ++i) {
        wr32_d(kDataOffExport + 20u + i * 4u, 0u); // module_start
        rel_data.push_back({kDataOffExport + 20u + i * 4u, 1u, 2u});
    }
    wr32_d(kDataOffExport + 36u, custom_fn_off); // ordinal 4 = custom_add_mul
    rel_data.push_back({kDataOffExport + 36u, 1u, 2u});
    wr32_d(kDataOffExport + 40u, 0u); // null terminator

    auto write_import_tbl = [&](uint32_t off, const char* name, std::initializer_list<uint16_t> ords) {
        wr32_d(off + 0u, ps2::iop::IopCore::kImportMagic);
        wr16_d(off + 8u, 0x0101u);
        std::memcpy(data_bytes.data() + off + 12u, name, std::min<std::size_t>(std::strlen(name), 8u));
        uint32_t cur = off + 20u;
        for (uint16_t o : ords) {
            wr32_d(cur + 0u, 0x03E00008u);           // jr $ra
            wr32_d(cur + 4u, 0x24000000u | o);       // addiu $zero, $zero, ord
            cur += 8u;
        }
        wr32_d(cur, 0u);
    };
    write_import_tbl(kDataOffImpSysmem,  "sysmem",  {4u});
    write_import_tbl(kDataOffImpThsema,  "thsemap", {4u, 6u, 9u});
    write_import_tbl(kDataOffImpSysclib, "sysclib", {23u, 27u});
    write_import_tbl(kDataOffImpSifcmd,  "sifcmd",  {19u, 17u});

    // .iopmod payload
    std::vector<uint8_t> iopmod{};
    append_u32(iopmod, 0xFFFFFFFFu); // moduleinfo_off
    append_u32(iopmod, 0u);          // entry_off (.text + 0)
    append_u32(iopmod, 0u);          // gp_value
    append_u32(iopmod, static_cast<uint32_t>(text_bytes.size()));
    append_u32(iopmod, static_cast<uint32_t>(data_bytes.size()));
    append_u32(iopmod, 256u);        // bss_size
    append_u16(iopmod, 0x0102u);     // version
    const char modname[] = "cust_snd";
    iopmod.insert(iopmod.end(), modname, modname + sizeof(modname));
    pad_to(iopmod, 4u);

    // .symtab (5 Elf32_Sym entries, 16 bytes each)
    std::vector<uint8_t> symtab{};
    auto add_sym = [&](uint32_t val, uint16_t shndx) {
        append_u32(symtab, 0u);    // st_name
        append_u32(symtab, val);   // st_value
        append_u32(symtab, 0u);    // st_size
        symtab.push_back(0u);      // st_info
        symtab.push_back(0u);      // st_other
        append_u16(symtab, shndx); // st_shndx
    };
    add_sym(0u, 0u);  // 0: UNDEF
    add_sym(0u, 2u);  // 1: .text
    add_sym(0u, 3u);  // 2: .data
    add_sym(0u, 4u);  // 3: .bss
    add_sym(32u, 3u); // 4: .data + 32 (for negative -16 LO16 test!)

    auto pack_rels = [](const std::vector<RelRec>& rels) {
        std::vector<uint8_t> b{};
        for (const auto& r : rels) {
            append_u32(b, r.off);
            append_u32(b, (r.sym << 8u) | (r.type & 0xFFu));
        }
        return b;
    };
    const std::vector<uint8_t> rel_text_b = pack_rels(rel_text);
    const std::vector<uint8_t> rel_data_b = pack_rels(rel_data);

    // Assemble ELF32 file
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
    const uint32_t off_rel_data = append_sec(rel_data_b);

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
    emit_shdr(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);                                                                // 0: NULL
    emit_shdr(0x70000080u, 0u, off_iopmod, static_cast<uint32_t>(iopmod.size()), 0u, 0u, 4u, 0u);             // 1: .iopmod
    emit_shdr(1u, 0x06u, off_text, static_cast<uint32_t>(text_bytes.size()), 0u, 0u, 16u, 0u);                // 2: .text
    emit_shdr(1u, 0x03u, off_data, static_cast<uint32_t>(data_bytes.size()), 0u, 0u, 16u, 0u);                // 3: .data
    emit_shdr(8u, 0x03u, 0u, 256u, 0u, 0u, 16u, 0u);                                                          // 4: .bss
    emit_shdr(2u, 0u, off_symtab, static_cast<uint32_t>(symtab.size()), 0u, 5u, 4u, 16u);                     // 5: .symtab
    emit_shdr(9u, 0u, off_rel_text, static_cast<uint32_t>(rel_text_b.size()), 5u, 2u, 4u, 8u);                // 6: .rel.text
    emit_shdr(9u, 0u, off_rel_data, static_cast<uint32_t>(rel_data_b.size()), 5u, 3u, 4u, 8u);                // 7: .rel.data

    // Fill ELF32 header fields
    auto wr16_e = [&](std::size_t o, uint16_t v) { std::memcpy(elf.data() + o, &v, 2u); };
    auto wr32_e = [&](std::size_t o, uint32_t v) { std::memcpy(elf.data() + o, &v, 4u); };
    wr16_e(16u, 1u);   // e_type = ET_REL
    wr16_e(18u, 8u);   // e_machine = EM_MIPS
    wr32_e(20u, 1u);   // e_version
    wr32_e(24u, 0u);   // e_entry
    wr32_e(32u, shoff);
    wr16_e(40u, 52u);  // e_ehsize
    wr16_e(46u, 40u);  // e_shentsize
    wr16_e(48u, 8u);   // e_shnum
    return elf;
}

std::vector<uint8_t> build_synthetic_ioprp(const std::vector<uint8_t>& custom_irx) {
    // Entries: RESET (0 B), ROMDIR (6*16=96 B), EXTINFO (0 B), CDVDMAN (64 B dummy), PADMAN (64 B dummy), CUSTSND (custom_irx)
    struct Item { const char* name; std::vector<uint8_t> data; };
    std::vector<uint8_t> dummy_cdvd(64u, 0xCCu);
    std::vector<uint8_t> dummy_pad(64u, 0xDDu);

    std::vector<uint8_t> romdir{};
    auto add_rd = [&](const char* name, uint32_t fsz) {
        uint8_t rec[16]{};
        std::memcpy(rec, name, std::min<std::size_t>(std::strlen(name), 10u));
        std::memcpy(rec + 12u, &fsz, 4u);
        romdir.insert(romdir.end(), rec, rec + 16u);
    };
    // 6 records + 1 null terminator = 7 * 16 = 112 bytes
    add_rd("RESET",   0u);
    add_rd("ROMDIR",  112u);
    add_rd("EXTINFO", 0u);
    add_rd("CDVDMAN", static_cast<uint32_t>(dummy_cdvd.size()));
    add_rd("PADMAN",  static_cast<uint32_t>(dummy_pad.size()));
    add_rd("CUSTSND", static_cast<uint32_t>(custom_irx.size()));
    romdir.insert(romdir.end(), 16u, 0u);

    std::vector<uint8_t> img{};
    // RESET payload (0 B)
    img.insert(img.end(), romdir.begin(), romdir.end()); pad_to(img, 16u);
    // EXTINFO (0 B)
    img.insert(img.end(), dummy_cdvd.begin(), dummy_cdvd.end()); pad_to(img, 16u);
    img.insert(img.end(), dummy_pad.begin(), dummy_pad.end()); pad_to(img, 16u);
    img.insert(img.end(), custom_irx.begin(), custom_irx.end()); pad_to(img, 16u);
    return img;
}

void test_irx_loader_and_o1_imports() {
    std::cout << "[Test 2] IrxLoader, MIPS Relocations, O(1) Imports/Exports & IOPRP ROMDIR...\n";

    ps2::iop::IopCore core{};
    ps2::iop::R3000aMiniJit jit(ps2::iop::JitMode::TieredX64);

    const std::vector<uint8_t> irx_bin   = build_synthetic_irx();
    const std::vector<uint8_t> ioprp_img = build_synthetic_ioprp(irx_bin);

    const ps2::iop::IoprpLoadResult res = ps2::iop::IrxLoader::load_ioprp(core, jit, ioprp_img.data(), ioprp_img.size());
    CHECK_TRUE(res.ok);
    CHECK_EQ(res.hle_intercepted_modules.size(), 2u);
    CHECK_EQ(res.loaded_custom_modules.size(), 1u);

    if (!res.loaded_custom_modules.empty()) {
        const auto& mod = res.loaded_custom_modules[0];
        CHECK_EQ(mod.name, std::string("cust_snd"));
        CHECK_EQ(mod.version, 0x0102u);
        CHECK_TRUE(mod.resident);
        CHECK_EQ(mod.start_return_code, 0);
        CHECK_TRUE(mod.relocs_applied >= 15u);
        CHECK_TRUE(mod.exports_linked >= 1u);
        CHECK_TRUE(mod.imports_linked >= 4u);

        // Locate .bss via relocated pointer at .data + 0 (we can read .bss indirectly from sysmem allocation or check RPC)
        const auto* rpc = core.find_registered_rpc(0x80009999u);
        CHECK_TRUE(rpc != nullptr);
        if (rpc != nullptr) {
            CHECK_EQ(rpc->sid, 0x80009999u);
            CHECK_TRUE(rpc->func_addr >= mod.base_addr && rpc->func_addr < mod.base_addr + mod.image_size);
        }

        // Verify .bss outputs written by module_start:
        // .text size = mod.text_size aligned to 16 -> .data starts at base + align_up(text_size, 16)
        const uint32_t data_addr = mod.base_addr + ((mod.text_size + 15u) & ~15u);
        const uint32_t bss_addr  = core.read32(data_addr);
        CHECK_TRUE(bss_addr >= mod.base_addr && bss_addr < mod.base_addr + mod.image_size);
        CHECK_EQ(core.read32(bss_addr + 0u), 0xCAFEBABEu); // Negative -16 LO16 + HI16 relocation verified!
        const uint32_t alloc_ptr = core.read32(bss_addr + 4u);
        CHECK_TRUE(alloc_ptr >= ps2::iop::IopCore::kSysmemBase && (alloc_ptr & 15u) == 0u);
        CHECK_EQ(core.read_cstring(alloc_ptr), std::string("BUSIN_IRX_OK"));
        CHECK_EQ(core.read32(bss_addr + 8u), 12u);         // strlen("BUSIN_IRX_OK")
        CHECK_TRUE(core.read32(bss_addr + 12u) >= 1u);     // valid sema_id
        CHECK_EQ(core.read32(bss_addr + 16u), 0u);         // PollSema succeeded!
    }

    // Verify O(1) guest-to-guest export callout via 0x41E00000 import stub targeting "custsnd" ordinal 4
    const uint32_t test_mem = core.alloc_sys_memory(0, 1024u, 0u);
    CHECK_TRUE(test_mem != 0u);
    const uint32_t imp_tbl  = test_mem + 0x100u;
    const uint32_t imp_stub = imp_tbl + 20u;
    core.write32(imp_tbl + 0u, ps2::iop::IopCore::kImportMagic);
    core.write16(imp_tbl + 8u, 0x0101u); // same major 1 -> matches export 0x0102
    core.write_bytes(imp_tbl + 12u, "custsnd", 8u);
    core.write32(imp_stub + 0u, 0x03E00008u); // jr $ra
    core.write32(imp_stub + 4u, 0x24000004u); // addiu $zero, $zero, 4
    core.write32(imp_stub + 8u, 0u);
    CHECK_TRUE(core.link_import_table(imp_tbl));
    CHECK_TRUE(core.lookup_stub_thunk(imp_stub) != 0u);

    // Emit caller at test_mem: JAL imp_stub; NOP; JR $ra; NOP
    const uint32_t caller_pc = test_mem;
    core.write32(caller_pc + 0u,  ADDIU(R_SP, R_SP, -16));
    core.write32(caller_pc + 4u,  SW(R_RA, 12, R_SP));
    core.write32(caller_pc + 8u,  JAL(imp_stub));
    core.write32(caller_pc + 12u, NOP());
    core.write32(caller_pc + 16u, LW(R_RA, 12, R_SP));
    core.write32(caller_pc + 20u, ADDIU(R_SP, R_SP, 16));
    core.write32(caller_pc + 24u, JR(R_RA));
    core.write32(caller_pc + 28u, NOP());

    ps2::iop::R3000aState call_st{};
    const uint32_t out_val = jit.call_guest_function(core, call_st, caller_pc, test_mem + 960u, 0u, 11u, 7u);
    CHECK_EQ(out_val, 54u); // (11 + 7) * 3 == 54 via O(1) pre-linked guest export!
}

// ============================================================================
// Test 3: R3000aMiniJit Bit-Exactness (ForceInterpreter vs TieredX64) & Speedup
// ============================================================================
void load_r3000a_torture_program(ps2::iop::IopCore& core, uint32_t code_base, uint32_t data_base, uint32_t hot_iters) {
    std::vector<uint32_t> prog{};
    auto emit = [&](uint32_t w) -> uint32_t {
        const uint32_t pc = code_base + static_cast<uint32_t>(prog.size() * 4u);
        prog.push_back(w);
        return pc;
    };

    // Place test string & initial words in data_base
    core.write32(data_base + 0u, 0x11223344u);
    core.write32(data_base + 4u, 0x55667788u);
    core.write32(data_base + 8u, 0x99AABBCCu);
    core.write_bytes(data_base + 0x100u, "R3000A_JIT_OK", 14u);

    // Pre-linked HLE import stub (sysclib::strlen) at data_base + 0x200
    const uint32_t imp_tbl  = data_base + 0x200u;
    const uint32_t imp_stub = imp_tbl + 20u;
    core.write32(imp_tbl + 0u, ps2::iop::IopCore::kImportMagic);
    core.write16(imp_tbl + 8u, 0x0101u);
    core.write_bytes(imp_tbl + 12u, "sysclib", 8u);
    core.write32(imp_stub + 0u, 0x03E00008u);
    core.write32(imp_stub + 4u, 0x24000000u | ps2::iop::ord::sysclib::kStrlen);
    core.write32(imp_stub + 8u, 0u);
    (void)core.link_import_table(imp_tbl);

    // Save caller $ra on stack so JAL / JALR / BLTZAL / BGEZAL can execute freely
    emit(ADDIU(R_SP, R_SP, -16));
    emit(SW(R_RA, 12, R_SP));

    // $s0 = data_base
    emit(LUI(R_S0, (data_base >> 16u) & 0xFFFFu));
    emit(ORI(R_S0, R_S0, data_base & 0xFFFFu));

    // Run the full ISA torture suite 6 times so iterations 5..6 execute inside compiled x86-64 JIT blocks!
    emit(ADDIU(R_S5, R_ZERO, 6));
    const uint32_t torture_loop_pc = emit(NOP());

    // --- 1. Full ALU, Shifts, Logical & Byte/Halfword Loads/Stores ---
    emit(LUI(R_T0, 0x8000u));
    emit(ADDIU(R_T1, R_ZERO, -1));
    emit(SRA(R_T2, R_T0, 4u));             // 0xF8000000
    emit(SRL(R_T3, R_T0, 4u));             // 0x08000000
    emit(ADDIU(R_T4, R_ZERO, 3));
    emit(SLLV(R_T5, R_T3, R_T4));          // 0x40000000
    emit(SRLV(R_T6, R_T5, R_T4));          // 0x08000000
    emit(SRAV(R_T7, R_T2, R_T4));          // 0xFF000000
    emit(SUBU(R_T5, R_T5, R_T6));
    emit(AND_(R_T6, R_T5, R_T7));
    emit(OR_(R_T6, R_T6, R_T2));
    emit(NOR_(R_T6, R_T6, R_T3));
    emit(XOR_(R_T7, R_T5, R_T6));
    emit(ANDI(R_T7, R_T7, 0xF0F0u));
    emit(XORI(R_T7, R_T7, 0x0F0Fu));
    emit(SLT(R_S1, R_T0, R_T3));           // signed: -2^31 < +0x08000000 -> 1
    emit(SLTU(R_S2, R_T0, R_T3));          // unsigned: 0x80000000 < 0x08000000 -> 0
    emit(SLTI(R_T5, R_T1, 0));             // -1 < 0 -> 1
    emit(SLTIU(R_T6, R_T1, 5));            // 0xFFFFFFFF < 5 -> 0
    emit(ADDU(R_S1, R_S1, R_T5));          // 2
    emit(ADDU(R_S2, R_S2, R_T6));          // 0
    emit(SW(R_T2, 0x20, R_S0));
    emit(SW(R_T7, 0x24, R_S0));
    emit(SW(R_S1, 0x28, R_S0));
    emit(SW(R_S2, 0x2C, R_S0));

    // Byte/Halfword sign- & zero-extension tests (SB/SH/LB/LBU/LH/LHU)
    emit(ORI(R_T5, R_ZERO, 0x81FEu));
    emit(SH(R_T5, 0xA0, R_S0));
    emit(SB(R_T5, 0xA2, R_S0));
    emit(LH(R_T6, 0xA0, R_S0));            // 0xFFFF81FE
    emit(LHU(R_T7, 0xA0, R_S0));           // 0x000081FE
    emit(LB(R_T2, 0xA2, R_S0));            // 0xFFFFFFFE
    emit(LBU(R_T3, 0xA2, R_S0));           // 0x000000FE
    emit(NOP());
    emit(SW(R_T6, 0xA4, R_S0));
    emit(SW(R_T7, 0xA8, R_S0));
    emit(SW(R_T2, 0xAC, R_S0));
    emit(SW(R_T3, 0xB0, R_S0));

    // --- 2. MULT/MULTU & Hardware DIV/DIVU Edge Cases (INT32_MIN/-1 and /0!) ---
    emit(ADDIU(R_T4, R_ZERO, -30000));
    emit(ADDIU(R_T5, R_ZERO, 50000));
    emit(MULT(R_T4, R_T5));
    emit(MFLO(R_T2));
    emit(MFHI(R_T3));
    emit(SW(R_T2, 0xB4, R_S0));
    emit(SW(R_T3, 0xB8, R_S0));

    emit(MULTU(R_T0, R_T1));
    emit(MFLO(R_T2));
    emit(MFHI(R_T3));
    emit(SW(R_T2, 0xBC, R_S0));
    emit(SW(R_T3, 0xC0, R_S0));

    emit(DIV(R_T0, R_T1));                 // INT32_MIN / -1 -> lo=0x80000000, hi=0
    emit(MFLO(R_T2));
    emit(MFHI(R_T3));
    emit(SW(R_T2, 0x30, R_S0));
    emit(SW(R_T3, 0x34, R_S0));

    emit(ADDIU(R_T4, R_ZERO, 42));
    emit(DIV(R_T4, R_ZERO));               // +42 / 0 -> lo=-1, hi=42
    emit(MFLO(R_T2));
    emit(MFHI(R_T3));
    emit(SW(R_T2, 0x38, R_S0));
    emit(SW(R_T3, 0x3C, R_S0));

    emit(ADDIU(R_T4, R_ZERO, -42));
    emit(DIV(R_T4, R_ZERO));               // -42 / 0 -> lo=+1, hi=-42
    emit(MFLO(R_T2));
    emit(MFHI(R_T3));
    emit(SW(R_T2, 0x40, R_S0));
    emit(SW(R_T3, 0x44, R_S0));

    emit(ORI(R_T4, R_ZERO, 12345u));
    emit(DIVU(R_T4, R_ZERO));              // DIVU / 0 -> lo=0xFFFFFFFF, hi=12345
    emit(MFLO(R_T2));
    emit(MFHI(R_T3));
    emit(SW(R_T2, 0x48, R_S0));
    emit(SW(R_T3, 0x4C, R_S0));

    emit(ADDIU(R_T4, R_ZERO, -100));
    emit(ADDIU(R_T5, R_ZERO, 7));
    emit(DIV(R_T4, R_T5));
    emit(MFLO(R_T2));
    emit(MFHI(R_T3));
    emit(SW(R_T2, 0x50, R_S0));
    emit(SW(R_T3, 0x54, R_S0));

    // --- 3. Branch Family Coverage (BEQ, BLEZ, BGTZ, BLTZAL, BGEZAL, J, JALR) ---
    emit(ADDIU(R_T6, R_ZERO, 0));
    emit(BEQ(R_ZERO, R_ZERO, 2));          // taken -> skips +100
    emit(ADDIU(R_T6, R_T6, 1));
    emit(ADDIU(R_T6, R_T6, 100));
    emit(BLEZ(R_ZERO, 2));                 // taken -> skips +200
    emit(ADDIU(R_T6, R_T6, 2));
    emit(ADDIU(R_T6, R_T6, 200));
    emit(ADDIU(R_T4, R_ZERO, 5));
    emit(BGTZ(R_T4, 2));                   // taken -> skips +300
    emit(ADDIU(R_T6, R_T6, 4));
    emit(ADDIU(R_T6, R_T6, 300));
    emit(BLTZAL(R_T4, 2));                 // not taken (5 >= 0), still links $ra
    emit(ADDIU(R_T6, R_T6, 8));
    emit(BGEZAL(R_T4, 2));                 // taken -> skips +400
    emit(ADDIU(R_T6, R_T6, 16));
    emit(ADDIU(R_T6, R_T6, 400));
    const uint32_t j_pc = emit(J_(0u));    // patched below -> skips +500
    emit(ADDIU(R_T6, R_T6, 32));
    emit(ADDIU(R_T6, R_T6, 500));
    const uint32_t j_land_pc = emit(NOP());
    prog[(j_pc - code_base) / 4u] = J_(j_land_pc);

    // JALR test jumping over 1 instruction
    const uint32_t jalr_lui_idx = static_cast<uint32_t>(prog.size());
    emit(LUI(R_T5, 0u));
    const uint32_t jalr_ori_idx = static_cast<uint32_t>(prog.size());
    emit(ORI(R_T5, R_T5, 0u));
    emit(JALR(R_RA, R_T5));
    emit(ADDIU(R_T6, R_T6, 64));
    emit(ADDIU(R_T6, R_T6, 600));          // skipped!
    const uint32_t jalr_land_pc = emit(SW(R_T6, 0xC4, R_S0)); // 1+2+4+8+16+32+64 = 127!
    prog[jalr_lui_idx] = LUI(R_T5, (jalr_land_pc >> 16u) & 0xFFFFu);
    prog[jalr_ori_idx] = ORI(R_T5, R_T5, jalr_land_pc & 0xFFFFu);

    // --- 4. Unaligned SWL/SWR + LWL/LWR (with back-to-back load-delay forwarding!) ---
    emit(LUI(R_T0, 0xDEADu));
    emit(ORI(R_T0, R_T0, 0xBEEFu));
    emit(SWL(R_T0, 0x64, R_S0));           // unaligned store at data_base + 0x61
    emit(SWR(R_T0, 0x61, R_S0));
    emit(ADDIU(R_T1, R_ZERO, 0));
    emit(LWL(R_T1, 0x64, R_S0));           // unaligned load with immediate LWR forwarding into same $t1!
    emit(LWR(R_T1, 0x61, R_S0));
    emit(NOP());
    emit(SW(R_T1, 0x68, R_S0));            // MUST be 0xDEADBEEF!

    // --- 5. Exact Load-Delay Slot & Cancelled Load-Delay Slot ---
    emit(ADDIU(R_T0, R_ZERO, 100));        // old $t0 = 100
    emit(LW(R_T0, 0, R_S0));               // loads 0x11223344 into $t0 (delayed!)
    emit(ADDIU(R_T1, R_T0, 5));            // MUST see old $t0 == 100 -> $t1 == 105!
    emit(SW(R_T1, 0x70, R_S0));            // 105
    emit(SW(R_T0, 0x74, R_S0));            // now committed -> 0x11223344

    // Cancelled load-delay: immediately overwrite $t0 in delay slot!
    emit(LW(R_T0, 0, R_S0));               // loads 0x11223344 (delayed)
    emit(ADDIU(R_T0, R_ZERO, 777));        // CANCELS pending load!
    emit(NOP());
    emit(SW(R_T0, 0x78, R_S0));            // MUST be 777!

    // --- 6. HLE Callout mid-program (sysclib::strlen) ---
    emit(ADDIU(R_A0, R_S0, 0x100));
    emit(JAL(imp_stub));
    emit(NOP());
    emit(SW(R_V0, 0x7C, R_S0));            // strlen("R3000A_JIT_OK") == 13

    // End of 6-iteration ISA torture loop
    emit(ADDIU(R_S5, R_S5, -1));
    const uint32_t torture_br_pc = emit(BNE(R_S5, R_ZERO, 0));
    emit(NOP());
    prog[(torture_br_pc - code_base) / 4u] =
        BNE(R_S5, R_ZERO, static_cast<int32_t>(torture_loop_pc - (torture_br_pc + 4u)) >> 2);

    // --- 6. Self-Modifying Code (SMC) Mid-Run Invalidation ---
    // Run loop 10 times (compiles to JIT after 4 iterations!), then patch the increment insn
    // inside the SAME code page from +1 to +7 and run the loop 10 more times!
    emit(ADDIU(R_S3, R_ZERO, 0));          // accumulator
    emit(ADDIU(R_S4, R_ZERO, 10));         // outer counter (10)
    const uint32_t smc_loop_pc = emit(ADDIU(R_S4, R_S4, -1));
    const uint32_t smc_patch_pc = emit(ADDIU(R_S3, R_S3, 1)); // WILL BE PATCHED TO +7!
    emit(BNE(R_S4, R_ZERO, -3));           // branch back to smc_loop_pc
    emit(NOP());
    emit(SW(R_S3, 0x80, R_S0));            // 10

    // Patch smc_patch_pc in IOP RAM to ADDIU(R_S3, R_S3, 7)
    const uint32_t patched_insn = ADDIU(R_S3, R_S3, 7);
    emit(LUI(R_T0, (smc_patch_pc >> 16u) & 0xFFFFu));
    emit(ORI(R_T0, R_T0, smc_patch_pc & 0xFFFFu));
    emit(LUI(R_T1, (patched_insn >> 16u) & 0xFFFFu));
    emit(ORI(R_T1, R_T1, patched_insn & 0xFFFFu));
    emit(SW(R_T1, 0, R_T0));               // SMC write to code page!

    // Jump back to smc_loop_pc for 10 more iterations using a flag in $s5
    emit(ADDIU(R_S5, R_S5, 1));            // $s5 starts 0 -> becomes 1 on pass 1, 2 on pass 2
    emit(ADDIU(R_T2, R_ZERO, 2));
    const uint32_t smc_branch_pc = emit(BNE(R_S5, R_T2, 0)); // patched below -> jump to smc_reload_pc?
    emit(NOP());
    // Wait: simpler — just run a second copy / jump back to smc_loop_pc with $s4=10!
    const int32_t rel_to_smc = static_cast<int32_t>(smc_loop_pc - (smc_branch_pc + 4u)) >> 2;
    prog[(smc_branch_pc - code_base) / 4u] = BNE(R_S5, R_T2, rel_to_smc);
    prog[(smc_branch_pc - code_base) / 4u + 1u] = ADDIU(R_S4, R_ZERO, 10); // delay slot sets $s4 = 10!
    // After pass 2: $s3 = 10*1 + 10*7 = 80!
    emit(SW(R_S3, 0x84, R_S0));

    // --- 7. Hot Arithmetic + Memory Tight Loop for Throughput Benchmark ---
    emit(LUI(R_S6, (hot_iters >> 16u) & 0xFFFFu));
    emit(ORI(R_S6, R_S6, hot_iters & 0xFFFFu));
    emit(ADDIU(R_S7, R_ZERO, 0x1234));
    emit(ADDIU(R_T0, R_ZERO, 0x5678));

    const uint32_t hot_pc = emit(ADDU(R_S7, R_S7, R_T0));
    emit(XOR_(R_T0, R_T0, R_S7));
    emit(SLL(R_T1, R_S7, 3u));
    emit(SRL(R_T2, R_T0, 5u));
    emit(ADDU(R_S7, R_S7, R_T1));
    emit(XOR_(R_S7, R_S7, R_T2));
    emit(SW(R_S7, 0x90, R_S0));
    emit(LW(R_T3, 0x90, R_S0));
    emit(ADDIU(R_S6, R_S6, -1));           // load-delay slot for $t3
    const uint32_t hot_br = emit(BNE(R_S6, R_ZERO, 0));
    emit(ADDU(R_T0, R_T0, R_T3));          // branch delay slot uses committed $t3!
    prog[(hot_br - code_base) / 4u] = BNE(R_S6, R_ZERO, static_cast<int32_t>(hot_pc - (hot_br + 4u)) >> 2);

    emit(SW(R_S7, 0x94, R_S0));
    emit(SW(R_T0, 0x98, R_S0));

    // Done: restore saved $ra and return to kGuestCallReturnPc
    emit(LW(R_RA, 12, R_SP));
    emit(ADDIU(R_SP, R_SP, 16));
    emit(JR(R_RA));
    emit(ADDU(R_V0, R_S7, R_ZERO));

    for (std::size_t i = 0u; i < prog.size(); ++i) {
        core.write32(code_base + static_cast<uint32_t>(i * 4u), prog[i]);
    }
}

void test_r3000a_mini_jit_bit_exact_and_speedup() {
    std::cout << "[Test 3] R3000aMiniJit Bit-Exactness (ForceInterpreter vs TieredX64) & Speedup...\n";

    constexpr uint32_t kCodeBase = 0x00040000u;
    constexpr uint32_t kDataBase = 0x00080000u;
    constexpr uint32_t kStackTop = 0x001E0000u;
    constexpr uint32_t kHotIters = 250000u; // ~2.75M R3000A instructions

    ps2::iop::IopCore core_interp{};
    ps2::iop::IopCore core_jit{};
    load_r3000a_torture_program(core_interp, kCodeBase, kDataBase, kHotIters);
    load_r3000a_torture_program(core_jit,    kCodeBase, kDataBase, kHotIters);

    ps2::iop::R3000aMiniJit jit_interp(ps2::iop::JitMode::ForceInterpreter);
    ps2::iop::R3000aMiniJit jit_x64(ps2::iop::JitMode::TieredX64);
    CHECK_TRUE(jit_x64.has_executable_buffer());

    ps2::iop::R3000aState st_interp{};
    ps2::iop::R3000aState st_jit{};

    const auto t0 = std::chrono::steady_clock::now();
    (void)jit_interp.call_guest_function(core_interp, st_interp, kCodeBase, kStackTop, 0u, 0u, 0u, 0u, 0u, 20000000u);
    const auto t1 = std::chrono::steady_clock::now();
    (void)jit_x64.call_guest_function(core_jit, st_jit, kCodeBase, kStackTop, 0u, 0u, 0u, 0u, 0u, 20000000u);
    const auto t2 = std::chrono::steady_clock::now();

    const double ms_interp = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_jit    = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double speedup   = (ms_jit > 0.0001) ? (ms_interp / ms_jit) : 0.0;

    std::cout << std::fixed << std::setprecision(3)
              << "         Interpreter: " << ms_interp << " ms | TieredX64 JIT: " << ms_jit
              << " ms | Speedup: " << speedup << "x"
              << " (jit_insns=" << jit_x64.stats().jit_insns
              << ", blocks=" << jit_x64.stats().blocks_compiled
              << ", smc_inv=" << jit_x64.stats().invalidations << ")\n";

    // Assert specific architectural results first
    CHECK_EQ(core_jit.read32(kDataBase + 0x30u), 0x80000000u); // INT32_MIN / -1 lo
    CHECK_EQ(core_jit.read32(kDataBase + 0x34u), 0u);          // INT32_MIN / -1 hi
    CHECK_EQ(core_jit.read32(kDataBase + 0x38u), 0xFFFFFFFFu); // +42 / 0 lo
    CHECK_EQ(core_jit.read32(kDataBase + 0x3Cu), 42u);         // +42 / 0 hi
    CHECK_EQ(core_jit.read32(kDataBase + 0x40u), 1u);          // -42 / 0 lo
    CHECK_EQ(core_jit.read32(kDataBase + 0x44u), static_cast<uint32_t>(-42));
    CHECK_EQ(core_jit.read32(kDataBase + 0x48u), 0xFFFFFFFFu); // DIVU / 0 lo
    CHECK_EQ(core_jit.read32(kDataBase + 0x4Cu), 12345u);      // DIVU / 0 hi
    CHECK_EQ(core_jit.read32(kDataBase + 0x68u), 0xDEADBEEFu); // SWL/SWR + LWL/LWR forwarding
    CHECK_EQ(core_jit.read32(kDataBase + 0x70u), 105u);        // Load-delay saw old $t0 == 100
    CHECK_EQ(core_jit.read32(kDataBase + 0x74u), 0x11223344u); // Load committed afterward
    CHECK_EQ(core_jit.read32(kDataBase + 0x78u), 777u);        // Cancelled load-delay preserved 777
    CHECK_EQ(core_jit.read32(kDataBase + 0x7Cu), 13u);         // HLE sysclib::strlen
    CHECK_EQ(core_jit.read32(kDataBase + 0x84u), 80u);         // SMC: 10*1 + 10*7 = 80!
    CHECK_EQ(core_jit.read32(kDataBase + 0xA4u), 0xFFFF81FEu); // LH sign-extend
    CHECK_EQ(core_jit.read32(kDataBase + 0xA8u), 0x000081FEu); // LHU zero-extend
    CHECK_EQ(core_jit.read32(kDataBase + 0xACu), 0xFFFFFFFEu); // LB sign-extend
    CHECK_EQ(core_jit.read32(kDataBase + 0xB0u), 0x000000FEu); // LBU zero-extend
    CHECK_EQ(core_jit.read32(kDataBase + 0xC4u), 127u);        // BEQ/BLEZ/BGTZ/BLTZAL/BGEZAL/J/JALR mask

    // Assert 100% BIT-EXACT architectural parity across ALL 32 GPRs, HI/LO, PC, cycles & 2 MiB IOP RAM XXH3-64!
    for (int r = 0; r < 32; ++r) {
        CHECK_EQ(st_jit.gpr[r], st_interp.gpr[r]);
    }
    CHECK_EQ(st_jit.hi,              st_interp.hi);
    CHECK_EQ(st_jit.lo,              st_interp.lo);
    CHECK_EQ(st_jit.pc,              st_interp.pc);
    CHECK_EQ(st_jit.next_pc,         st_interp.next_pc);
    CHECK_EQ(st_jit.in_branch_delay, st_interp.in_branch_delay);
    CHECK_EQ(st_jit.load_delay_reg,  st_interp.load_delay_reg);
    CHECK_EQ(st_jit.load_delay_val,  st_interp.load_delay_val);
    CHECK_EQ(st_jit.total_cycles,    st_interp.total_cycles);

    const uint64_t hash_interp = ps2::common::xxh3_64(core_interp.ram(), ps2::iop::IopCore::kRamSize);
    const uint64_t hash_jit    = ps2::common::xxh3_64(core_jit.ram(),    ps2::iop::IopCore::kRamSize);
    CHECK_EQ(hash_jit, hash_interp);

    CHECK_TRUE(jit_x64.stats().blocks_compiled > 0u);
    CHECK_TRUE(jit_x64.stats().jit_insns > 2000000u);
    CHECK_TRUE(jit_x64.stats().invalidations >= 1u);
    CHECK_TRUE(speedup >= 10.0);
}

// ============================================================================
// Test 4: CdvdVfs (.ISO / .BIN Mode 2 XA Form 1 / .CHD v5 cdzl & Host Overlay VFS)
// ============================================================================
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

std::vector<uint8_t> build_synthetic_iso(
    const std::vector<uint8_t>& sys_cnf,
    const std::vector<uint8_t>& text_bin,
    const std::vector<uint8_t>& adj_bin)
{
    constexpr uint32_t kTotalSectors = 32u;
    std::vector<uint8_t> iso(kTotalSectors * 2048u, 0u);

    // Sector 16: Primary Volume Descriptor
    uint8_t* pvd = iso.data() + 16u * 2048u;
    pvd[0] = 1u;
    std::memcpy(pvd + 1u, "CD001", 5u);
    pvd[6] = 1u;
    std::size_t root_pos = 0u;
    write_iso_dir_rec(pvd + 156u, root_pos, 18u, 2048u, 0x02u, std::string(1u, '\x00'));

    // Sector 18: Root Directory (SYSTEM.CNF;1 at LBA 20, DATA dir at LBA 19)
    uint8_t* root = iso.data() + 18u * 2048u;
    std::size_t rp = 0u;
    write_iso_dir_rec(root, rp, 18u, 2048u, 0x02u, std::string(1u, '\x00'));
    write_iso_dir_rec(root, rp, 18u, 2048u, 0x02u, std::string(1u, '\x01'));
    write_iso_dir_rec(root, rp, 20u, static_cast<uint32_t>(sys_cnf.size()), 0x00u, "SYSTEM.CNF;1");
    write_iso_dir_rec(root, rp, 19u, 2048u, 0x02u, "DATA");

    // Sector 19: DATA Directory (TEXT.BIN;1 at LBA 21, ADJACENT.BIN;1 at LBA 22)
    uint8_t* ddir = iso.data() + 19u * 2048u;
    std::size_t dp = 0u;
    write_iso_dir_rec(ddir, dp, 19u, 2048u, 0x02u, std::string(1u, '\x00'));
    write_iso_dir_rec(ddir, dp, 18u, 2048u, 0x02u, std::string(1u, '\x01'));
    write_iso_dir_rec(ddir, dp, 21u, static_cast<uint32_t>(text_bin.size()), 0x00u, "TEXT.BIN;1");
    write_iso_dir_rec(ddir, dp, 22u, static_cast<uint32_t>(adj_bin.size()),  0x00u, "ADJACENT.BIN;1");

    // File payloads
    std::memcpy(iso.data() + 20u * 2048u, sys_cnf.data(), sys_cnf.size());
    std::memcpy(iso.data() + 21u * 2048u, text_bin.data(), text_bin.size());
    std::memcpy(iso.data() + 22u * 2048u, adj_bin.data(), adj_bin.size());
    return iso;
}

std::vector<uint8_t> wrap_iso_as_mode2_xa_bin(const std::vector<uint8_t>& iso) {
    static constexpr uint8_t kSync[12] = {0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0};
    const std::size_t sectors = iso.size() / 2048u;
    std::vector<uint8_t> bin(sectors * 2352u, 0u);
    for (std::size_t s = 0u; s < sectors; ++s) {
        uint8_t* dst = bin.data() + s * 2352u;
        std::memcpy(dst, kSync, 12u);
        dst[15] = 2u;     // Mode 2 XA
        dst[18] = 0x08u;  // Form 1 (bit 5 == 0)
        std::memcpy(dst + 24u, iso.data() + s * 2048u, 2048u);
    }
    return bin;
}

void test_cdvd_vfs_iso_bin_chd_and_overlay() {
    std::cout << "[Test 4] CdvdVfs (.ISO, .BIN Mode 2 XA Form 1, .CHD v5 cdzl & Host L10N Overlay)...\n";

    const std::string cnf_str = "BOOT2 = cdrom0:\\SLPM_620.98;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    std::vector<uint8_t> sys_cnf(cnf_str.begin(), cnf_str.end());
    std::vector<uint8_t> text_bin(2048u);
    for (std::size_t i = 0u; i < text_bin.size(); ++i) text_bin[i] = static_cast<uint8_t>((i * 7u + 3u) & 0xFFu);
    std::vector<uint8_t> adj_bin(5000u);
    for (std::size_t i = 0u; i < adj_bin.size(); ++i) adj_bin[i] = static_cast<uint8_t>((i * 13u + 0x5Au) & 0xFFu);

    const std::vector<uint8_t> iso_img = build_synthetic_iso(sys_cnf, text_bin, adj_bin);
    const std::vector<uint8_t> bin_img = wrap_iso_as_mode2_xa_bin(iso_img);
    const std::vector<uint8_t> chd_img = ps2::iop::CdvdVfs::build_chd_v5_cdzl_from_bin(bin_img.data(), bin_img.size(), 8u);
    CHECK_TRUE(!chd_img.empty());
    CHECK_TRUE(chd_img.size() < bin_img.size() / 2u); // Real cdzl DEFLATE compression achieved!

    auto verify_mounted_disc = [&](ps2::iop::CdvdVfs& vfs) {
        ps2::iop::CdFileEntry e{};
        CHECK_TRUE(vfs.search_file("cdrom0:\\SYSTEM.CNF;1", e));
        CHECK_EQ(e.lba, 20u);
        CHECK_EQ(e.size, sys_cnf.size());

        CHECK_TRUE(vfs.search_file("data/adjacent.bin", e));
        CHECK_EQ(e.lba, 22u);
        CHECK_EQ(e.size, adj_bin.size());
        std::vector<uint8_t> buf(3u * 2048u, 0u);
        CHECK_TRUE(vfs.read_sectors(e.lba, 3u, buf.data()));
        CHECK_EQ(std::memcmp(buf.data(), adj_bin.data(), adj_bin.size()), 0);
    };

    // 1. ISO (2048 B)
    ps2::iop::CdvdVfs vfs_iso{};
    CHECK_TRUE(vfs_iso.mount_iso_memory(iso_img));
    verify_mounted_disc(vfs_iso);

    // 2. BIN Mode 2 XA Form 1 (2352 B)
    ps2::iop::CdvdVfs vfs_bin{};
    CHECK_TRUE(vfs_bin.mount_bin_memory(bin_img));
    verify_mounted_disc(vfs_bin);

    // 3. CHD v5 (cdzl) + LRU Cache Verification
    ps2::iop::CdvdVfs vfs_chd{};
    CHECK_TRUE(vfs_chd.mount_chd_memory(chd_img));
    verify_mounted_disc(vfs_chd);
    const uint64_t hits_before = vfs_chd.chd_cache_hits();
    verify_mounted_disc(vfs_chd);
    CHECK_TRUE(vfs_chd.chd_cache_hits() > hits_before);

    // 4. Mod / L10N Host Overlay VFS (enlarged override file + brand-new file)
    const std::filesystem::path ov_dir =
        std::filesystem::temp_directory_path() / "ps2recomp_phase3a_overlay_test";
    std::error_code ec;
    std::filesystem::remove_all(ov_dir, ec);
    std::filesystem::create_directories(ov_dir / "DATA", ec);
    std::filesystem::create_directories(ov_dir / "L10N", ec);

    std::vector<uint8_t> enlarged_text(7123u); // 4 sectors (original was 1 sector at LBA 21!)
    for (std::size_t i = 0u; i < enlarged_text.size(); ++i) {
        enlarged_text[i] = static_cast<uint8_t>(0xA0u ^ (i & 0x3Fu));
    }
    {
        std::ofstream f(ov_dir / "DATA" / "TEXT.BIN", std::ios::binary);
        f.write(reinterpret_cast<const char*>(enlarged_text.data()), static_cast<std::streamsize>(enlarged_text.size()));
    }
    const std::string brand_new = "PT-BR_LOCALIZATION_ACTIVE";
    {
        std::ofstream f(ov_dir / "L10N" / "PTBR.TXT", std::ios::binary);
        f.write(brand_new.data(), static_cast<std::streamsize>(brand_new.size()));
    }

    CHECK_TRUE(vfs_chd.mount_overlay_dir(ov_dir));

    ps2::iop::CdFileEntry ov_text{};
    CHECK_TRUE(vfs_chd.search_file("cdrom0:\\DATA\\TEXT.BIN;1", ov_text));
    CHECK_TRUE(ov_text.is_overlay);
    CHECK_EQ(ov_text.size, enlarged_text.size());
    CHECK_TRUE(ov_text.lba >= ps2::iop::CdvdVfs::kOverlayBaseLba);

    std::vector<uint8_t> ov_read(4u * 2048u, 0xFFu);
    CHECK_TRUE(vfs_chd.read_sectors(ov_text.lba, 4u, ov_read.data()));
    CHECK_EQ(std::memcmp(ov_read.data(), enlarged_text.data(), enlarged_text.size()), 0);
    CHECK_EQ(ov_read[7123u], 0u); // Zero-padded final sector tail

    // Original adjacent ISO file MUST remain completely untouched at LBA 22!
    ps2::iop::CdFileEntry orig_adj{};
    CHECK_TRUE(vfs_chd.search_file("cdrom0:\\DATA\\ADJACENT.BIN;1", orig_adj));
    CHECK_TRUE(!orig_adj.is_overlay);
    CHECK_EQ(orig_adj.lba, 22u);
    CHECK_EQ(orig_adj.size, adj_bin.size());
    std::vector<uint8_t> adj_read(3u * 2048u, 0u);
    CHECK_TRUE(vfs_chd.read_sectors(orig_adj.lba, 3u, adj_read.data()));
    CHECK_EQ(std::memcmp(adj_read.data(), adj_bin.data(), adj_bin.size()), 0);

    // Brand-new overlay file accessible seamlessly
    ps2::iop::CdFileEntry new_l10n{};
    CHECK_TRUE(vfs_chd.search_file("cdrom0:\\L10N\\PTBR.TXT", new_l10n));
    CHECK_TRUE(new_l10n.is_overlay);
    CHECK_EQ(new_l10n.size, brand_new.size());

    std::filesystem::remove_all(ov_dir, ec);
}

// ============================================================================
// Test 5: McServHle (8 MiB .ps2 Hamming ECC + Virtual Folder Card) & PadManHle
// ============================================================================
void test_mcserv_ecc_and_padman_lockfree() {
    std::cout << "[Test 5] McServHle (.ps2 528B Hamming ECC + Virtual Folder Card) & PadManHle...\n";

    ps2::iop::McServHle mc{};
    CHECK_TRUE(mc.format_card(0u, 0u));
    CHECK_EQ(mc.raw_card_size(0u, 0u), ps2::iop::McServHle::kCardImageBytes);

    ps2::iop::McCardInfo info{};
    CHECK_TRUE(mc.getinfo(0u, 0u, info));
    CHECK_EQ(info.card_type, 2);
    CHECK_EQ(info.formatted, 1);
    CHECK_EQ(info.free_clusters, 8134);

    // 1. Verify 528-byte page Hamming ECC (clean, 1-bit auto-correction, 2-bit uncorrectable detection)
    uint8_t* page0 = mc.raw_page_ptr(0u, 0u, 0u);
    CHECK_TRUE(page0 != nullptr);
    CHECK_EQ(ps2::iop::McServHle::verify_page_ecc(page0), ps2::iop::McEccStatus::Ok);

    const uint8_t orig_byte = page0[200];
    page0[200] ^= 0x08u; // Flip single bit (bit 3) in quarter 1
    CHECK_EQ(ps2::iop::McServHle::verify_page_ecc(page0), ps2::iop::McEccStatus::CorrectedSingleBit);
    CHECK_EQ(page0[200], orig_byte); // Exact bit restored!

    const uint8_t orig_b1 = page0[10];
    const uint8_t orig_b2 = page0[11];
    page0[10] ^= 0x01u;
    page0[11] ^= 0x02u; // Flip 2 bits in quarter 0 -> uncorrectable
    CHECK_EQ(ps2::iop::McServHle::verify_page_ecc(page0), ps2::iop::McEccStatus::Uncorrectable);
    page0[10] = orig_b1;
    page0[11] = orig_b2;
    CHECK_EQ(ps2::iop::McServHle::verify_page_ecc(page0), ps2::iop::McEccStatus::Ok);

    // 2. Directory + multi-cluster save file write / seek / read / wildcard getdir / remove
    //    Verify 0-based reusable FDs (FD 0, FD 1, reuse of FD 0 after close, and rejection of fd < 0)
    CHECK_EQ(mc.mkdir(0u, 0u, "/BISLPS-62098"), 0);
    CHECK_EQ(mc.close(-1), -9);
    CHECK_EQ(mc.seek(-1, 0, 0), -9);
    uint8_t dummy_b = 0u;
    CHECK_EQ(mc.read(-1, &dummy_b, 1u), -9);
    CHECK_EQ(mc.write(-1, &dummy_b, 1u), -9);

    const int32_t wfd = mc.open(0u, 0u, "/BISLPS-62098/SAVE01.BIN",
                                ps2::iop::McServHle::kFlagWrite | ps2::iop::McServHle::kFlagCreate);
    CHECK_EQ(wfd, 0);
    std::vector<uint8_t> save_payload(3500u);
    for (std::size_t i = 0u; i < save_payload.size(); ++i) {
        save_payload[i] = static_cast<uint8_t>((i * 29u + 17u) & 0xFFu);
    }
    CHECK_EQ(mc.write(wfd, save_payload.data(), static_cast<uint32_t>(save_payload.size())), 3500);
    CHECK_EQ(mc.close(wfd), 0);

    // Re-opening after closing FD 0 MUST reuse FD 0
    const int32_t rfd = mc.open(0u, 0u, "/BISLPS-62098/SAVE01.BIN", ps2::iop::McServHle::kFlagRead);
    CHECK_EQ(rfd, 0);
    std::vector<uint8_t> save_read(3500u, 0u);
    CHECK_EQ(mc.read(rfd, save_read.data(), 3500u), 3500);
    CHECK_EQ(std::memcmp(save_read.data(), save_payload.data(), save_payload.size()), 0);
    CHECK_EQ(mc.seek(rfd, 1024, 0), 1024);
    uint8_t mid_byte = 0u;
    CHECK_EQ(mc.read(rfd, &mid_byte, 1u), 1);
    CHECK_EQ(mid_byte, save_payload[1024]);

    // Second concurrent open gets FD 1; closing FD 0 then opening reuses FD 0 while FD 1 stays valid
    const int32_t wfd2 = mc.open(0u, 0u, "/BISLPS-62098/SAVE02.BIN",
                                 ps2::iop::McServHle::kFlagWrite | ps2::iop::McServHle::kFlagCreate);
    CHECK_EQ(wfd2, 1);
    CHECK_EQ(mc.close(rfd), 0);
    const int32_t rfd_reuse = mc.open(0u, 0u, "/BISLPS-62098/SAVE01.BIN", ps2::iop::McServHle::kFlagRead);
    CHECK_EQ(rfd_reuse, 0);
    CHECK_EQ(mc.close(rfd_reuse), 0);
    const char tag[] = "SLOT2";
    CHECK_EQ(mc.write(wfd2, tag, 5u), 5);
    CHECK_EQ(mc.close(wfd2), 0);

    std::vector<ps2::iop::McDirEntry> entries{};
    CHECK_EQ(mc.getdir(0u, 0u, "/BISLPS-62098/SAVE*.BIN", entries), 2);
    CHECK_EQ(mc.remove(0u, 0u, "/BISLPS-62098/SAVE02.BIN"), 0);
    CHECK_EQ(mc.getdir(0u, 0u, "/BISLPS-62098/SAVE*.BIN", entries), 1);
    CHECK_EQ(entries[0].name, std::string("SAVE01.BIN"));
    CHECK_EQ(entries[0].size, 3500u);

    // 3. Virtual Folder Card Mode (Busin 1 -> Busin 0 cross-game save sharing)
    const std::filesystem::path mc_dir =
        std::filesystem::temp_directory_path() / "ps2recomp_phase3a_folder_mc_test";
    std::error_code ec;
    std::filesystem::remove_all(mc_dir, ec);
    CHECK_TRUE(mc.mount_folder_card(0u, 1u, mc_dir));
    CHECK_EQ(mc.mkdir(0u, 1u, "/BISLPS-62098"), 0);
    const int32_t b1_fd = mc.open(0u, 1u, "/BISLPS-62098/BUSIN1.SAV",
                                  ps2::iop::McServHle::kFlagWrite | ps2::iop::McServHle::kFlagCreate);
    CHECK_EQ(b1_fd, 0);
    const std::string b1_party = "BUSIN1_PARTY_LV99_IMPORT";
    CHECK_EQ(mc.write(b1_fd, b1_party.data(), static_cast<uint32_t>(b1_party.size())),
             static_cast<int32_t>(b1_party.size()));
    CHECK_EQ(mc.close(b1_fd), 0);

    // Separate McServHle instance (simulating Busin 0) reads Busin 1's save directly
    ps2::iop::McServHle mc_busin0{};
    CHECK_TRUE(mc_busin0.mount_folder_card(0u, 0u, mc_dir));
    const int32_t b0_fd = mc_busin0.open(0u, 0u, "/BISLPS-62098/BUSIN1.SAV", ps2::iop::McServHle::kFlagRead);
    CHECK_EQ(b0_fd, 0);
    std::string b0_read(b1_party.size(), '\0');
    CHECK_EQ(mc_busin0.read(b0_fd, b0_read.data(), static_cast<uint32_t>(b0_read.size())),
             static_cast<int32_t>(b1_party.size()));
    CHECK_EQ(b0_read, b1_party);
    CHECK_EQ(mc_busin0.close(b0_fd), 0);
    std::filesystem::remove_all(mc_dir, ec);

    // 4. PadManHle Lock-Free Seq-Lock DualShock 2 (0x79 / 0x73 / 0x41 + Actuators + 32 B RDRAM DMA Sync)
    ps2::iop::PadManHle pad{};
    std::vector<uint8_t> ee_rdram(128u * 1024u, 0xCCu);
    constexpr uint32_t kPadDmaPhys = 0x00010000u;
    CHECK_TRUE(pad.open_port(0u, 0u, kPadDmaPhys));

    ps2::iop::DualShock2PadState ds2{};
    ds2.connected = true;
    ds2.mode_id   = ps2::iop::PadManHle::kModeDualShock2; // 0x79
    ds2.buttons   = static_cast<uint16_t>(~(1u << 14u) & ~(1u << 3u)); // Cross + Start pressed (active-low)
    ds2.rx        = 0x20u;
    ds2.ry        = 0xE0u;
    ds2.lx        = 0x40u;
    ds2.ly        = 0xC0u;
    for (std::size_t i = 0u; i < 12u; ++i) {
        ds2.pressure[i] = static_cast<uint8_t>(10u + i * 20u);
    }
    pad.set_host_input(0u, 0u, ds2);
    pad.set_actuators(0u, 0u, 1u, 200u);

    uint8_t sm = 0u, lg = 0u;
    pad.get_actuators(0u, 0u, sm, lg);
    CHECK_EQ(sm, 1u);
    CHECK_EQ(lg, 200u);

    pad.vblank_dma_sync(ee_rdram.data(), ee_rdram.size());
    const uint8_t* pkt = ee_rdram.data() + kPadDmaPhys;
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffStatus],    0x00u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffModeId],    0x79u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffMarker],    0x5Au);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffButtonsLo], static_cast<uint8_t>(ds2.buttons & 0xFFu));
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffButtonsHi], static_cast<uint8_t>(ds2.buttons >> 8u));
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffRx],        0x20u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffRy],        0xE0u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffLx],        0x40u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffLy],        0xC0u);
    for (std::size_t i = 0u; i < 12u; ++i) {
        CHECK_EQ(pkt[ps2::iop::PadManHle::kOffPressure + i], static_cast<uint8_t>(10u + i * 20u));
    }

    // Mode 0x41 (Digital): analog & pressure bytes zeroed
    pad.set_main_mode(0u, 0u, ps2::iop::PadManHle::kModeDigital, true);
    pad.vblank_dma_sync(ee_rdram.data(), ee_rdram.size());
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffModeId], 0x41u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffRx],     0x00u);
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffPressure], 0x00u);

    // Disconnected -> status 0xFF
    ds2.connected = false;
    pad.set_host_input(0u, 0u, ds2);
    pad.vblank_dma_sync(ee_rdram.data(), ee_rdram.size());
    CHECK_EQ(pkt[ps2::iop::PadManHle::kOffStatus], 0xFFu);
}

} // namespace

int main() {
    test_deflate_codec();
    test_irx_loader_and_o1_imports();
    test_r3000a_mini_jit_bit_exact_and_speedup();
    test_cdvd_vfs_iso_bin_chd_and_overlay();
    test_mcserv_ecc_and_padman_lockfree();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_iop_irx_jit_tests: all 5 Phase 3A test groups passed (0 failures).\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_iop_irx_jit_tests: " << g_failures << " failure(s).\n";
    return 1;
}
