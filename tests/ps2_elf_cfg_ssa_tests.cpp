// tests/ps2_elf_cfg_ssa_tests.cpp
// Phase 4A Test Suite (#11):
// - Test 1: Stripped ELF32-MIPS R5900 multi-pass CFG, $gp recovery, 7-way VSA jump table,
//           4-entry .rodata vtable, tail-call split, Sony EE syscall DB (positive & negative i*),
//           masked PS2SDK signatures (sceDmaGetChan, memclr) & optional Ghidra CSV override
// - Test 2: Full R5900 + MMI0..3 + non-IEEE 754 COP1 + COP2 VU0 Macro decoder & reference
//           interpreter parity (DADDU/DSLL32/LD/SD/MULT/MADD1, BNEL nullification, LQ/SQ,
//           PADDW/PEXTLW/PPACH/PMAXH/PCPYLD/PMADDUW/QFSRV, ADDA.S/MADDA.S/MSUB.S/RSQRT.S/CVT.W.S,
//           VU0 4x4 matrix-vector transform + VCLIPw, SYSCALL + MMIO + reads_128/writes_128 masks)
// - Test 3: Commercial stripped PS2 ELF benchmark (SLPM_620.98 & SLPM_653.78 when present on disk)

#include "ee/ee_context.hpp"
#include "ee/ee_kernel.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "recomp/elf_analyzer.hpp"
#include "recomp/r5900_decoder.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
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
// R5900 / MMI / COP1 / COP2 Instruction Encoders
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
constexpr uint32_t enc_addu(uint32_t rd, uint32_t rs, uint32_t rt)       { return enc_r(0u, rs, rt, rd, 0u, 0x21u); }
constexpr uint32_t enc_daddu(uint32_t rd, uint32_t rs, uint32_t rt)      { return enc_r(0u, rs, rt, rd, 0u, 0x2Du); }
constexpr uint32_t enc_mult(uint32_t rd, uint32_t rs, uint32_t rt)       { return enc_r(0u, rs, rt, rd, 0u, 0x18u); }
constexpr uint32_t enc_mflo(uint32_t rd)                                 { return enc_r(0u, 0u, 0u, rd, 0u, 0x12u); }
constexpr uint32_t enc_mult1(uint32_t rd, uint32_t rs, uint32_t rt)      { return enc_r(0x1Cu, rs, rt, rd, 0u, 0x18u); }
constexpr uint32_t enc_madd1(uint32_t rd, uint32_t rs, uint32_t rt)      { return enc_r(0x1Cu, rs, rt, rd, 0u, 0x20u); }
constexpr uint32_t enc_mflo1(uint32_t rd)                                { return enc_r(0x1Cu, 0u, 0u, rd, 0u, 0x12u); }
constexpr uint32_t enc_jr(uint32_t rs)                                   { return enc_r(0u, rs, 0u, 0u, 0u, 0x08u); }
constexpr uint32_t enc_j(uint32_t addr)                                  { return enc_j(0x02u, addr); }
constexpr uint32_t enc_jal(uint32_t addr)                                { return enc_j(0x03u, addr); }
constexpr uint32_t enc_beq(uint32_t rs, uint32_t rt, int32_t rel_words)  { return enc_i(0x04u, rs, rt, rel_words); }
constexpr uint32_t enc_bne(uint32_t rs, uint32_t rt, int32_t rel_words)  { return enc_i(0x05u, rs, rt, rel_words); }
constexpr uint32_t enc_bnel(uint32_t rs, uint32_t rt, int32_t rel_words) { return enc_i(0x15u, rs, rt, rel_words); }
constexpr uint32_t enc_lw(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x23u, rs, rt, off); }
constexpr uint32_t enc_sw(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x2Bu, rs, rt, off); }
constexpr uint32_t enc_ld(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x37u, rs, rt, off); }
constexpr uint32_t enc_sd(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x3Fu, rs, rt, off); }
constexpr uint32_t enc_sb(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x28u, rs, rt, off); }
constexpr uint32_t enc_lq(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x1Eu, rs, rt, off); }
constexpr uint32_t enc_sq(uint32_t rt, int32_t off, uint32_t rs)         { return enc_i(0x1Fu, rs, rt, off); }
constexpr uint32_t enc_lqc2(uint32_t ft, int32_t off, uint32_t rs)       { return enc_i(0x36u, rs, ft, off); }
constexpr uint32_t enc_sqc2(uint32_t ft, int32_t off, uint32_t rs)       { return enc_i(0x3Eu, rs, ft, off); }
constexpr uint32_t enc_mtsab(uint32_t rs, int32_t imm)                   { return enc_i(0x01u, rs, 0x18u, imm); }

// MMI0/1/2/3 helpers
constexpr uint32_t enc_mmi0(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x08u); }
constexpr uint32_t enc_mmi1(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x28u); }
constexpr uint32_t enc_mmi2(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x09u); }
constexpr uint32_t enc_mmi3(uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { return enc_r(0x1Cu, rs, rt, rd, sa, 0x29u); }

// COP1 helpers (rs=0x10 FMT_S, ft=rt, fs=rd, fd=sa)
constexpr uint32_t enc_cop1_s(uint32_t fn, uint32_t fd, uint32_t fs, uint32_t ft) {
    return enc_r(0x11u, 0x10u, ft, fs, fd, fn);
}
constexpr uint32_t enc_mfc1(uint32_t rt, uint32_t fs) { return enc_r(0x11u, 0x00u, rt, fs, 0u, 0u); }

// COP2 VU0 Macro helpers (bit25=1 -> rs = 0x10 | dest)
constexpr uint32_t enc_cop2_sp1(uint32_t dest, uint32_t ft, uint32_t fs, uint32_t fd, uint32_t fn) {
    return enc_r(0x12u, 0x10u | (dest & 0xFu), ft, fs, fd, fn);
}
constexpr uint32_t enc_cop2_sp2(uint32_t dest, uint32_t ft, uint32_t fs, uint32_t row, uint32_t col) {
    return enc_r(0x12u, 0x10u | (dest & 0xFu), ft, fs, row & 0x1Fu, 0x3Cu | (col & 3u));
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

// Builds a completely stripped ELF32-MIPS binary (e_shnum == 0, 0 .symtab entries)
std::vector<uint8_t> build_stripped_elf32(
    uint32_t entry_pc,
    uint32_t text_vaddr, const std::vector<uint32_t>& text_words,
    uint32_t rodata_vaddr, const std::vector<uint32_t>& rodata_words)
{
    const uint32_t text_off   = 0x100u;
    const uint32_t text_bytes = static_cast<uint32_t>(text_words.size() * 4u);
    const uint32_t ro_off     = (text_off + text_bytes + 0xFFu) & ~0xFFu;
    const uint32_t ro_bytes   = static_cast<uint32_t>(rodata_words.size() * 4u);

    std::vector<uint8_t> elf(ro_off + ro_bytes, 0u);

    // ELF32 header (52 bytes)
    elf[0] = 0x7Fu; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 1u; // ELFCLASS32
    elf[5] = 1u; // ELFDATA2LSB
    elf[6] = 1u; // EV_CURRENT
    write_le16(elf, 16u, 2u);       // ET_EXEC
    write_le16(elf, 18u, 8u);       // EM_MIPS
    write_le32(elf, 20u, 1u);       // EV_CURRENT
    write_le32(elf, 24u, entry_pc); // e_entry
    write_le32(elf, 28u, 52u);      // e_phoff
    write_le32(elf, 32u, 0u);       // e_shoff = 0 (stripped!)
    write_le32(elf, 36u, 0x20924001u); // EABI32 MIPS III R5900
    write_le16(elf, 40u, 52u);      // e_ehsize
    write_le16(elf, 42u, 32u);      // e_phentsize
    write_le16(elf, 44u, 2u);       // e_phnum = 2 (PT_LOAD .text + PT_LOAD .rodata)
    write_le16(elf, 46u, 0u);       // e_shentsize
    write_le16(elf, 48u, 0u);       // e_shnum = 0 (completely stripped!)
    write_le16(elf, 50u, 0u);       // e_shstrndx

    // PHDR 0: .text (PF_R | PF_X = 5)
    const std::size_t ph0 = 52u;
    write_le32(elf, ph0 + 0u, 1u);          // PT_LOAD
    write_le32(elf, ph0 + 4u, text_off);
    write_le32(elf, ph0 + 8u, text_vaddr);
    write_le32(elf, ph0 + 12u, text_vaddr);
    write_le32(elf, ph0 + 16u, text_bytes);
    write_le32(elf, ph0 + 20u, text_bytes);
    write_le32(elf, ph0 + 24u, 5u);         // PF_R | PF_X
    write_le32(elf, ph0 + 28u, 0x100u);

    // PHDR 1: .rodata (PF_R = 4)
    const std::size_t ph1 = 84u;
    write_le32(elf, ph1 + 0u, 1u);          // PT_LOAD
    write_le32(elf, ph1 + 4u, ro_off);
    write_le32(elf, ph1 + 8u, rodata_vaddr);
    write_le32(elf, ph1 + 12u, rodata_vaddr);
    write_le32(elf, ph1 + 16u, ro_bytes);
    write_le32(elf, ph1 + 20u, ro_bytes);
    write_le32(elf, ph1 + 24u, 4u);         // PF_R
    write_le32(elf, ph1 + 28u, 0x100u);

    for (std::size_t i = 0u; i < text_words.size(); ++i) {
        write_le32(elf, text_off + i * 4u, text_words[i]);
    }
    for (std::size_t i = 0u; i < rodata_words.size(); ++i) {
        write_le32(elf, ro_off + i * 4u, rodata_words[i]);
    }
    return elf;
}

// ============================================================================
// Test 1: Stripped ELF CFG, $gp, 7-way VSA Jump Table, Vtable, Tail-Call,
//         Sony EE Syscalls (positive & negative i*), SDK Signatures & CSV
// ============================================================================
void test_stripped_elf_cfg_jump_tables_and_sdk_db() {
    std::cout << "[Test 1] StrippedElfCfgJumpTablesAndSdkDb...\n";

    constexpr uint32_t kTextBase   = 0x00100000u;
    constexpr uint32_t kRodataBase = 0x00200000u;
    constexpr uint32_t kExpectedGp = 0x00287FF0u;

    std::vector<uint32_t> text;
    std::vector<uint32_t> rodata;

    auto cur_pc = [&]() -> uint32_t {
        return kTextBase + static_cast<uint32_t>(text.size() * 4u);
    };
    auto emit = [&](uint32_t w) -> uint32_t {
        const uint32_t pc = cur_pc();
        text.push_back(w);
        return pc;
    };

    // Placeholders for forward calls
    const uint32_t start_pc = cur_pc();
    emit(enc_lui(28u, 0x0028u));                // lui $gp, 0x0028
    emit(enc_addiu(28u, 28u, 0x7FF0));          // addiu $gp, $gp, 0x7FF0 -> $gp = 0x00287FF0
    const std::size_t start_jal_main_idx = text.size();
    emit(kNop);                                 // patched to jal main
    emit(kNop);
    emit(kJrRa);
    emit(kNop);

    // ---- 6 Sony EE Syscall Stubs (positive & negative i* IDs) ----
    const uint32_t sys_create_thread = cur_pc();
    emit(enc_addiu(3u, 0u, 0x20));
    emit(kSyscall);
    emit(kJrRa);
    emit(kNop);

    const uint32_t sys_wait_sema = cur_pc();
    emit(enc_addiu(3u, 0u, 0x44));
    emit(kSyscall);
    emit(kJrRa);
    emit(kNop);

    const uint32_t sys_isignal_sema = cur_pc();
    emit(enc_addiu(3u, 0u, -0x43)); // negative iSignalSema (-0x43)
    emit(kSyscall);
    emit(kJrRa);
    emit(kNop);

    const uint32_t sys_ichange_prio = cur_pc();
    emit(enc_addiu(3u, 0u, -0x2A)); // negative iChangeThreadPriority (-0x2A)
    emit(kSyscall);
    emit(kJrRa);
    emit(kNop);

    const uint32_t sys_set_gs_crt = cur_pc();
    emit(enc_addiu(3u, 0u, 0x02));
    emit(kSyscall);
    emit(kJrRa);
    emit(kNop);

    const uint32_t sys_flush_cache = cur_pc();
    emit(enc_addiu(3u, 0u, 0x64));
    emit(kSyscall);
    emit(kJrRa);
    emit(kNop);

    // ---- Masked Sony SDK Patterns: sceDmaGetChan & memclr ----
    const uint32_t fn_sce_dma_get_chan = cur_pc();
    emit(enc_lui(2u, 0x1000u));                 // 0x10000000
    emit(enc_ori(2u, 2u, 0x8000u));             // 0x10008000 (DMAC ch0 VIF0)
    emit(enc_sll(4u, 4u, 10u));                 // a0 << 10
    emit(enc_addu(2u, 2u, 4u));
    emit(kJrRa);
    emit(kNop);

    const uint32_t fn_memclr = cur_pc();
    emit(enc_beq(5u, 0u, 5));                   // if (len == 0) jump to JR $ra
    emit(kNop);
    const uint32_t memclr_loop = cur_pc();
    emit(enc_sb(0u, 0, 4u));                    // *dst = 0
    emit(enc_addiu(5u, 5u, -1));
    emit(enc_bne(5u, 0u, static_cast<int32_t>((static_cast<int32_t>(memclr_loop) - static_cast<int32_t>(cur_pc() + 4u)) / 4)));
    emit(enc_addiu(4u, 4u, 1));
    emit(kJrRa);
    emit(kNop);

    // ---- 7-Way Switch Function using SLTIU + LUI + SLL + ADDU + LW + JR ----
    const uint32_t fn_switch = cur_pc();
    const uint32_t jt_vaddr  = kRodataBase; // offset 0 in .rodata
    emit(enc_sltiu(1u, 4u, 7));                 // $at = ($a0 < 7)
    const std::size_t switch_beq_idx = text.size();
    emit(kNop);                                 // patched to beq $at, $zero, default
    emit(kNop);
    emit(enc_sll(8u, 4u, 2u));                  // $t0 = $a0 << 2
    emit(enc_lui(9u, 0x0020u));                 // $t1 = 0x00200000
    emit(enc_addu(9u, 9u, 8u));                 // $t1 = 0x00200000 + ($a0 << 2)
    emit(enc_lw(10u, 0, 9u));                   // $t2 = jt[$a0]
    const uint32_t switch_jr_pc = emit(enc_jr(10u));
    emit(kNop);

    std::array<uint32_t, 7> case_pcs{};
    for (int c = 0; c < 7; ++c) {
        case_pcs[static_cast<std::size_t>(c)] = cur_pc();
        emit(enc_addiu(2u, 0u, (c + 1) * 10));
        emit(kJrRa);
        emit(kNop);
    }
    const uint32_t default_pc = cur_pc();
    emit(enc_addiu(2u, 0u, -1));
    emit(kJrRa);
    emit(kNop);

    // Patch BEQ default displacement
    const int32_t beq_rel = static_cast<int32_t>(default_pc - (kTextBase + static_cast<uint32_t>(switch_beq_idx * 4u) + 4u)) / 4;
    text[switch_beq_idx] = enc_beq(1u, 0u, beq_rel);

    // Write 7 jump-table targets at .rodata[0..6]
    for (uint32_t cp : case_pcs) {
        rodata.push_back(cp);
    }
    rodata.push_back(0xDEADBEEFu); // separator between jump table and vtable

    // ---- 4-Entry .rodata Function-Pointer Vtable (never directly JAL'd!) ----
    std::array<uint32_t, 4> vtable_pcs{};
    for (int v = 0; v < 4; ++v) {
        vtable_pcs[static_cast<std::size_t>(v)] = cur_pc();
        emit(enc_addiu(29u, 29u, -16));
        emit(enc_sd(31u, 0, 29u));
        emit(enc_addiu(2u, 0u, 100 + v));
        emit(enc_ld(31u, 0, 29u));
        emit(kJrRa);
        emit(enc_addiu(29u, 29u, 16));
        rodata.push_back(vtable_pcs[static_cast<std::size_t>(v)]);
    }

    // ---- Tail-Call Caller & Separate Callee ----
    const uint32_t fn_tail_callee = cur_pc();
    emit(enc_addiu(29u, 29u, -32));
    emit(enc_sd(31u, 0, 29u));
    emit(enc_addiu(2u, 4u, 77));
    emit(enc_ld(31u, 0, 29u));
    emit(kJrRa);
    emit(enc_addiu(29u, 29u, 32));

    const uint32_t fn_tail_caller = cur_pc();
    emit(enc_addiu(4u, 4u, 1));
    emit(enc_j(fn_tail_callee));
    emit(kNop);

    // ---- main() calling switch, tail_caller, syscalls, and SDK helpers ----
    const uint32_t main_pc = cur_pc();
    emit(enc_addiu(29u, 29u, -32));
    emit(enc_sd(31u, 0, 29u));
    emit(enc_jal(fn_switch));         emit(enc_addiu(4u, 0u, 3));
    emit(enc_jal(fn_tail_caller));    emit(kNop);
    emit(enc_jal(sys_create_thread)); emit(kNop);
    emit(enc_jal(sys_wait_sema));     emit(kNop);
    emit(enc_jal(sys_isignal_sema));  emit(kNop);
    emit(enc_jal(sys_ichange_prio));  emit(kNop);
    emit(enc_jal(sys_set_gs_crt));    emit(kNop);
    emit(enc_jal(sys_flush_cache));   emit(kNop);
    emit(enc_jal(fn_sce_dma_get_chan)); emit(enc_addiu(4u, 0u, 1));
    emit(enc_jal(fn_memclr));         emit(enc_addiu(5u, 0u, 16));
    emit(enc_ld(31u, 0, 29u));
    emit(kJrRa);
    emit(enc_addiu(29u, 29u, 32));

    text[start_jal_main_idx] = enc_jal(main_pc);

    // Build stripped ELF & analyze with ZERO Ghidra input
    const std::vector<uint8_t> elf_bytes = build_stripped_elf32(start_pc, kTextBase, text, kRodataBase, rodata);
    const ps2::recomp::ElfAnalysisResult res = ps2::recomp::ElfAnalyzer::analyze_bytes(elf_bytes.data(), elf_bytes.size());

    CHECK_TRUE(res.ok);
    CHECK_EQ(res.entry_pc, start_pc);
    CHECK_EQ(res.recovered_gp, kExpectedGp);
    CHECK_EQ(res.main_pc, main_pc);
    CHECK_EQ(res.total_jump_tables, 1u);
    CHECK_EQ(res.total_syscall_stubs, 6u);
    CHECK_TRUE(res.total_sdk_matches >= 2u);

    // Verify switch jump table recovery
    const auto* sw_fn = res.find_function(fn_switch);
    CHECK_TRUE(sw_fn != nullptr);
    if (sw_fn != nullptr) {
        CHECK_EQ(sw_fn->jump_tables.size(), 1u);
        if (!sw_fn->jump_tables.empty()) {
            const auto& jt = sw_fn->jump_tables[0];
            CHECK_EQ(jt.jr_pc, switch_jr_pc);
            CHECK_EQ(jt.table_vaddr, jt_vaddr);
            CHECK_EQ(jt.index_reg, 4u);
            CHECK_EQ(jt.targets.size(), 7u);
            for (std::size_t i = 0u; i < std::min<std::size_t>(jt.targets.size(), 7u); ++i) {
                CHECK_EQ(jt.targets[i], case_pcs[i]);
            }
        }
    }

    // Verify all 4 vtable targets recovered purely from .rodata
    for (uint32_t vp : vtable_pcs) {
        CHECK_TRUE(res.find_function(vp) != nullptr);
    }

    // Verify tail-call split
    const auto* tc_caller = res.find_function(fn_tail_caller);
    const auto* tc_callee = res.find_function(fn_tail_callee);
    CHECK_TRUE(tc_caller != nullptr);
    CHECK_TRUE(tc_callee != nullptr);
    if (tc_caller != nullptr) {
        CHECK_TRUE(tc_caller->has_tail_call);
    }

    // Verify all 6 Sony EE syscall stub names (including negative i* syscalls)
    auto check_fn_name = [&](uint32_t pc, const char* expected) {
        const auto* f = res.find_function(pc);
        CHECK_TRUE(f != nullptr);
        if (f != nullptr) CHECK_EQ(f->name, std::string(expected));
    };
    check_fn_name(start_pc,          "_start");
    check_fn_name(sys_create_thread, "ps2_sys_CreateThread");
    check_fn_name(sys_wait_sema,     "ps2_sys_WaitSema");
    check_fn_name(sys_isignal_sema,  "ps2_sys_iSignalSema");
    check_fn_name(sys_ichange_prio,  "ps2_sys_iChangeThreadPriority");
    check_fn_name(sys_set_gs_crt,    "ps2_sys_SetGsCrt");
    check_fn_name(sys_flush_cache,   "ps2_sys_FlushCache");
    check_fn_name(fn_sce_dma_get_chan, "sceDmaGetChan");
    check_fn_name(fn_memclr,         "memclr");

    // Verify optional Ghidra CSV override merging
    ps2::recomp::ElfAnalysisOptions csv_opts{};
    char csv_buf[256];
    std::snprintf(csv_buf, sizeof(csv_buf),
                  "# Ghidra export\n0x%08X,game_main_entry\nvtable_handler_0,%08X\n",
                  main_pc, vtable_pcs[0]);
    CHECK_TRUE(csv_opts.load_ghidra_csv_text(csv_buf));
    const auto res_csv = ps2::recomp::ElfAnalyzer::analyze_bytes(elf_bytes.data(), elf_bytes.size(), csv_opts);
    CHECK_TRUE(res_csv.ok);
    const auto* renamed_main = res_csv.find_function(main_pc);
    const auto* renamed_vt0  = res_csv.find_function(vtable_pcs[0]);
    CHECK_TRUE(renamed_main != nullptr && renamed_main->name == "game_main_entry");
    CHECK_TRUE(renamed_vt0 != nullptr && renamed_vt0->name == "vtable_handler_0");
}

// ============================================================================
// Test 2: Full R5900 + MMI0..3 + Non-IEEE 754 COP1 + VU0 Macro Interpreter
// ============================================================================
void test_r5900_mmi_cop1_vu0_decoder_and_ref_interpreter() {
    std::cout << "[Test 2] R5900MmiCop1Vu0DecoderAndRefInterpreter...\n";

    ps2::ee::FastMemArena arena;
    CHECK_TRUE(arena.init());
    ps2::ee::FlatFnTable fn_table;
    ps2::ee::EeKernel kernel(arena, fn_table);
    kernel.reset();

    ps2::ee::EEContext ctx{};
    ctx.init(arena.rdram_ptr());
    ctx.bind_fastmem(arena.base());

    constexpr uint32_t kCodeAddr = 0x00100000u;
    constexpr uint32_t kDataAddr = 0x00110000u;
    constexpr uint32_t kStopPc   = 0xFFFFFFFCu;

    // Seed data in RDRAM for 128-bit MMI & VU0 tests
    // [kDataAddr + 0x00]: vecA u32x4 = {10, 20, 30, 40}
    // [kDataAddr + 0x10]: vecB u32x4 = {1, 2, 3, 4}
    // [kDataAddr + 0x20]: hvecA i16x8 = {10, -5, 100, 20, 50, -30, 7, 9}
    // [kDataAddr + 0x30]: hvecB i16x8 = {3, 4, 50, 200, 60, -10, 1, 99}
    // [kDataAddr + 0x40..0x70]: 4x4 matrix columns (col0..col3)
    // [kDataAddr + 0x80]: input vector (2.0f, 3.0f, 4.0f, 1.0f)
    const uint32_t vecA[4] = {10u, 20u, 30u, 40u};
    const uint32_t vecB[4] = {1u, 2u, 3u, 4u};
    const int16_t  hvecA[8] = {10, -5, 100, 20, 50, -30, 7, 9};
    const int16_t  hvecB[8] = {3, 4, 50, 200, 60, -10, 1, 99};
    std::memcpy(arena.base() + kDataAddr + 0x00u, vecA, 16u);
    std::memcpy(arena.base() + kDataAddr + 0x10u, vecB, 16u);
    std::memcpy(arena.base() + kDataAddr + 0x20u, hvecA, 16u);
    std::memcpy(arena.base() + kDataAddr + 0x30u, hvecB, 16u);

    // 4x4 Matrix (column-major):
    // col0 = (2, 0, 0, 0), col1 = (0, 3, 0, 0), col2 = (0, 0, 4, 0), col3 = (10, 20, 30, 1)
    // M * (2, 3, 4, 1) = (14, 29, 46, 1)
    const float col0[4] = {2.0f, 0.0f, 0.0f, 0.0f};
    const float col1[4] = {0.0f, 3.0f, 0.0f, 0.0f};
    const float col2[4] = {0.0f, 0.0f, 4.0f, 0.0f};
    const float col3[4] = {10.0f, 20.0f, 30.0f, 1.0f};
    const float vin[4]  = {2.0f, 3.0f, 4.0f, 1.0f};
    std::memcpy(arena.base() + kDataAddr + 0x40u, col0, 16u);
    std::memcpy(arena.base() + kDataAddr + 0x50u, col1, 16u);
    std::memcpy(arena.base() + kDataAddr + 0x60u, col2, 16u);
    std::memcpy(arena.base() + kDataAddr + 0x70u, col3, 16u);
    std::memcpy(arena.base() + kDataAddr + 0x80u, vin,  16u);

    std::vector<uint32_t> prog;
    auto emit = [&](uint32_t w) { prog.push_back(w); };

    // Base pointer $s0 (reg 16) = kDataAddr (0x00110000)
    emit(enc_lui(16u, 0x0011u));

    // ---- 1. 64-bit Integer, MULT (rd + LO!), MADD1, SD/LD, BNEL delay-slot nullification ----
    emit(enc_addiu(8u, 0u, 0x1234));            // $t0 = 0x1234
    emit(enc_dsll32(8u, 8u, 0u));               // $t0 = 0x00001234_00000000
    emit(enc_ori(9u, 0u, 0x5678u));             // $t1 = 0x5678
    emit(enc_daddu(10u, 8u, 9u));               // $t2 = 0x00001234_00005678
    emit(enc_sd(10u, 0x100, 16u));              // mem[+0x100] = $t2
    emit(enc_ld(11u, 0x100, 16u));              // $t3 = mem[+0x100]

    // MULT $t4, $t5, $t6 -> writes BOTH LO and $t4 on R5900!
    emit(enc_addiu(13u, 0u, 7));                // $t5 = 7
    emit(enc_addiu(14u, 0u, 9));                // $t6 = 9
    emit(enc_mult(12u, 13u, 14u));              // $t4 = 63, LO0 = 63
    emit(enc_mflo(15u));                        // $t7 = 63

    // MULT1 + MADD1 on dual pipeline 1
    emit(enc_mult1(0u, 13u, 14u));              // LO1 = 63
    emit(enc_madd1(17u, 13u, 13u));             // LO1 = 63 + 49 = 112, $s1 = 112
    emit(enc_mflo1(18u));                       // $s2 = 112

    // BNEL not-taken test: $t5 == $t5 -> branch NOT taken, delay slot MUST be nullified!
    emit(enc_addiu(19u, 0u, 42));               // $s3 = 42
    emit(enc_bnel(13u, 13u, 2));                // NOT taken!
    emit(enc_addiu(19u, 0u, 999));              // MUST BE NULLIFIED ($s3 stays 42!)
    // BNEL taken test: $t5 != $t6 -> branch TAKEN, delay slot MUST execute and skip poison insn!
    emit(enc_bnel(13u, 14u, 2));                // TAKEN (target = pc + 12, skipping poison at pc + 8)
    emit(enc_addiu(19u, 19u, 8));               // MUST EXECUTE ($s3 = 50!)
    emit(enc_addiu(19u, 0u, 777));              // MUST BE SKIPPED!

    // ---- 2. 128-bit LQ/SQ & MMI0..3 SIMD ----
    const uint32_t w_lq_v0   = enc_lq(20u, 0x00, 16u);                  // $s4 = vecA {10,20,30,40}
    const uint32_t w_lq_v1   = enc_lq(21u, 0x10, 16u);                  // $s5 = vecB {1,2,3,4}
    const uint32_t w_paddw   = enc_mmi0(0x00u, 22u, 20u, 21u);          // $s6 = PADDW($s4,$s5) = {11,22,33,44}
    const uint32_t w_sq_res  = enc_sq(22u, 0x110, 16u);                 // store $s6 -> +0x110
    const uint32_t w_pextlw  = enc_mmi0(0x12u, 23u, 20u, 21u);          // $s7 = PEXTLW($s4,$s5) = {1,10,2,20}
    const uint32_t w_sq_ext  = enc_sq(23u, 0x120, 16u);
    const uint32_t w_pcpyld  = enc_mmi2(0x0Eu, 24u, 20u, 21u);          // $t8 = PCPYLD($s4,$s5) = {1,2,10,20}
    const uint32_t w_sq_cpy  = enc_sq(24u, 0x130, 16u);
    const uint32_t w_lq_ha   = enc_lq(20u, 0x20, 16u);
    const uint32_t w_lq_hb   = enc_lq(21u, 0x30, 16u);
    const uint32_t w_pmaxh   = enc_mmi0(0x07u, 22u, 20u, 21u);          // $s6 = PMAXH(hvecA, hvecB)
    const uint32_t w_sq_maxh = enc_sq(22u, 0x140, 16u);
    const uint32_t w_ppach   = enc_mmi0(0x17u, 23u, 20u, 21u);          // $s7 = PPACH(hvecA, hvecB)
    const uint32_t w_sq_pach = enc_sq(23u, 0x150, 16u);
    emit(w_lq_v0); emit(w_lq_v1); emit(w_paddw); emit(w_sq_res);
    emit(w_pextlw); emit(w_sq_ext); emit(w_pcpyld); emit(w_sq_cpy);
    emit(w_lq_ha); emit(w_lq_hb); emit(w_pmaxh); emit(w_sq_maxh);
    emit(w_ppach); emit(w_sq_pach);

    // PMADDUW (accumulates into HI:LO & outputs 2x 64-bit products)
    emit(enc_lq(20u, 0x00, 16u));               // {10, 20, 30, 40} -> lanes 0,2 are 10, 30
    emit(enc_lq(21u, 0x10, 16u));               // {1, 2, 3, 4} -> lanes 0,2 are 1, 3
    emit(enc_mmi3(0x0Cu, 22u, 20u, 21u));       // PMULTUW: {10*1=10, 30*3=90}
    const uint32_t w_pmadduw = enc_mmi3(0x00u, 22u, 20u, 21u); // PMADDUW: {20, 180}
    emit(w_pmadduw);
    emit(enc_sq(22u, 0x160, 16u));

    // QFSRV with MTSAB (shift right by 4 bytes = 32 bits of (vecA || vecB))
    emit(enc_mtsab(0u, 4));                     // SA = 4 * 8 = 32 bits
    const uint32_t w_qfsrv = enc_mmi1(0x1Bu, 25u, 20u, 21u); // $t9 = (vecA || vecB) >> 32 = {2, 3, 4, 10}
    emit(w_qfsrv);
    emit(enc_sq(25u, 0x170, 16u));

    // ---- 3. Non-IEEE 754 COP1 FPU (ADDA.S, MADDA.S, MSUB.S, RSQRT.S, saturating CVT.W.S) ----
    // f1=2.0f, f2=3.0f, f3=4.0f, f4=1.0e20f
    ctx.fpr[1] = 2.0f;
    ctx.fpr[2] = 3.0f;
    ctx.fpr[3] = 4.0f;
    ctx.fpr[4] = 1.0e20f;
    emit(enc_cop1_s(0x18u, 0u, 1u, 2u));        // ADDA.S f1, f2 -> ACC = 5.0
    emit(enc_cop1_s(0x1Eu, 0u, 2u, 3u));        // MADDA.S f2, f3 -> ACC = 5 + 12 = 17.0
    emit(enc_cop1_s(0x1Du, 5u, 1u, 3u));        // MSUB.S f5, f1, f3 -> f5 = 17 - 8 = 9.0
    emit(enc_cop1_s(0x16u, 6u, 3u, 3u));        // RSQRT.S f6, f3, f3 -> 4.0 / sqrt(4.0) = 2.0
    emit(enc_cop1_s(0x24u, 7u, 4u, 0u));        // CVT.W.S f7, f4 (1e20f) -> MUST saturate to 0x7FFFFFFF!
    emit(enc_mfc1(4u, 7u));                     // $a0 = bits(f7)

    // ---- 4. COP2 VU0 Macro 4x4 Matrix-Vector Transform & VCLIPw ----
    emit(enc_lqc2(1u, 0x40, 16u));              // VF01 = col0
    emit(enc_lqc2(2u, 0x50, 16u));              // VF02 = col1
    emit(enc_lqc2(3u, 0x60, 16u));              // VF03 = col2
    emit(enc_lqc2(4u, 0x70, 16u));              // VF04 = col3
    emit(enc_lqc2(5u, 0x80, 16u));              // VF05 = (2, 3, 4, 1)
    emit(enc_cop2_sp2(0xFu, 5u, 1u, 0x06u, 0u)); // VMULAx.xyzw  VF01, VF05x
    emit(enc_cop2_sp2(0xFu, 5u, 2u, 0x02u, 1u)); // VMADDAy.xyzw VF02, VF05y
    emit(enc_cop2_sp2(0xFu, 5u, 3u, 0x02u, 2u)); // VMADDAz.xyzw VF03, VF05z
    emit(enc_cop2_sp1(0xFu, 5u, 4u, 6u, 0x0Bu)); // VMADDw.xyzw  VF06, VF04, VF05w
    emit(enc_cop2_sp2(0xEu, 6u, 6u, 0x07u, 3u)); // VCLIPw.xyz   VF06, VF06 -> +X,+Y,+Z all > 1.0 => 0x15
    emit(enc_sqc2(6u, 0x180, 16u));             // store VF06 -> +0x180

    // ---- 5. MMIO Write (GS_BGCOLOR @ 0x120000E0) & SYSCALL (GetMemorySize 0x7F) ----
    emit(enc_lui(5u, 0x1200u));
    emit(enc_ori(6u, 0u, 0x1234u));
    emit(enc_sw(6u, 0x00E0, 5u));
    emit(enc_addiu(3u, 0u, 0x7F));              // $v1 = GetMemorySize
    emit(kSyscall);                             // $v0 = 32 MiB

    // Jump to kStopPc
    emit(enc_lui(31u, 0xFFFFu));
    emit(enc_ori(31u, 31u, 0xFFFCu));
    emit(kJrRa);
    emit(kNop);

    for (std::size_t i = 0u; i < prog.size(); ++i) {
        arena.write<uint32_t>(kCodeAddr + static_cast<uint32_t>(i * 4u), prog[i]);
    }

    ctx.pc = kCodeAddr;
    const uint64_t retired = ps2::recomp::R5900RefInterpreter::run(ctx, arena, &kernel, 1000u, kStopPc);
    CHECK_TRUE(retired >= 40u);
    CHECK_EQ(ctx.pc, kStopPc);

    // Check 64-bit integer, MULT, MADD1, BNEL nullification
    CHECK_EQ(ctx.gpr_u64(11u), 0x0000123400005678ULL);
    CHECK_EQ(ctx.gpr_u64(12u), 63ULL); // R5900 MULT writes rd!
    CHECK_EQ(ctx.gpr_u64(15u), 63ULL); // MFLO
    CHECK_EQ(ctx.gpr_u64(17u), 112ULL); // MADD1 writes rd!
    CHECK_EQ(ctx.gpr_u64(18u), 112ULL); // MFLO1
    CHECK_EQ(ctx.gpr_u64(19u), 50ULL);  // BNEL untaken nullified 999, taken ran +8 -> 42+8=50

    // Check 128-bit MMI results
    uint32_t out_w[4]{};
    std::memcpy(out_w, arena.base() + kDataAddr + 0x110u, 16u);
    CHECK_EQ(out_w[0], 11u); CHECK_EQ(out_w[1], 22u); CHECK_EQ(out_w[2], 33u); CHECK_EQ(out_w[3], 44u);

    std::memcpy(out_w, arena.base() + kDataAddr + 0x120u, 16u); // PEXTLW
    CHECK_EQ(out_w[0], 1u); CHECK_EQ(out_w[1], 10u); CHECK_EQ(out_w[2], 2u); CHECK_EQ(out_w[3], 20u);

    std::memcpy(out_w, arena.base() + kDataAddr + 0x130u, 16u); // PCPYLD
    CHECK_EQ(out_w[0], 1u); CHECK_EQ(out_w[1], 2u); CHECK_EQ(out_w[2], 10u); CHECK_EQ(out_w[3], 20u);

    int16_t out_h[8]{};
    std::memcpy(out_h, arena.base() + kDataAddr + 0x140u, 16u); // PMAXH
    CHECK_EQ(out_h[0], 10); CHECK_EQ(out_h[1], 4); CHECK_EQ(out_h[2], 100); CHECK_EQ(out_h[3], 200);
    CHECK_EQ(out_h[4], 60); CHECK_EQ(out_h[5], -10); CHECK_EQ(out_h[6], 7); CHECK_EQ(out_h[7], 99);

    std::memcpy(out_h, arena.base() + kDataAddr + 0x150u, 16u); // PPACH
    CHECK_EQ(out_h[0], 3); CHECK_EQ(out_h[1], 50); CHECK_EQ(out_h[2], 60); CHECK_EQ(out_h[3], 1);
    CHECK_EQ(out_h[4], 10); CHECK_EQ(out_h[5], 100); CHECK_EQ(out_h[6], 50); CHECK_EQ(out_h[7], 7);

    uint64_t out_d[2]{};
    std::memcpy(out_d, arena.base() + kDataAddr + 0x160u, 16u); // PMADDUW
    CHECK_EQ(out_d[0], 20ULL);
    CHECK_EQ(out_d[1], 180ULL);

    std::memcpy(out_w, arena.base() + kDataAddr + 0x170u, 16u); // QFSRV (SA=32 bits)
    CHECK_EQ(out_w[0], 2u); CHECK_EQ(out_w[1], 3u); CHECK_EQ(out_w[2], 4u); CHECK_EQ(out_w[3], 10u);

    // Check COP1 non-IEEE 754 results
    CHECK_NEAR(ctx.fpu_acc, 17.0f, 1e-5f);
    CHECK_NEAR(ctx.fpr[5],   9.0f, 1e-5f);
    CHECK_NEAR(ctx.fpr[6],   2.0f, 1e-5f);
    CHECK_EQ(ctx.gpr_u32(4u), 0x7FFFFFFFu); // saturating CVT.W.S!

    // Check VU0 Macro 4x4 transform & VCLIPw
    float out_f[4]{};
    std::memcpy(out_f, arena.base() + kDataAddr + 0x180u, 16u);
    CHECK_NEAR(out_f[0], 14.0f, 1e-4f);
    CHECK_NEAR(out_f[1], 29.0f, 1e-4f);
    CHECK_NEAR(out_f[2], 46.0f, 1e-4f);
    CHECK_NEAR(out_f[3],  1.0f, 1e-4f);
    CHECK_EQ(ctx.vu0_clip & 0x3Fu, 0x15u); // +X (0x01) | +Y (0x04) | +Z (0x10)

    // Check MMIO & SYSCALL
    CHECK_EQ(arena.mmio().gs_priv().bgcolor, 0x1234ULL);
    CHECK_EQ(ctx.gpr_u32(2u), ps2::ee::kFastMemRdramBytes);

    // Check static reads_128_mask / writes_128_mask decoder metadata
    const auto d_lq    = ps2::recomp::R5900Decoder::decode(w_lq_v0);
    const auto d_sq    = ps2::recomp::R5900Decoder::decode(w_sq_res);
    const auto d_paddw = ps2::recomp::R5900Decoder::decode(w_paddw);
    const auto d_qfsrv = ps2::recomp::R5900Decoder::decode(w_qfsrv);
    const auto d_addu  = ps2::recomp::R5900Decoder::decode(enc_daddu(10u, 8u, 9u));
    CHECK_EQ(d_lq.reads_128_mask,  0u);
    CHECK_EQ(d_lq.writes_128_mask, (1u << 20u));
    CHECK_EQ(d_sq.reads_128_mask,  (1u << 22u));
    CHECK_EQ(d_sq.writes_128_mask, 0u);
    CHECK_EQ(d_paddw.reads_128_mask,  (1u << 20u) | (1u << 21u));
    CHECK_EQ(d_paddw.writes_128_mask, (1u << 22u));
    CHECK_EQ(d_qfsrv.reads_128_mask,  (1u << 20u) | (1u << 21u));
    CHECK_EQ(d_qfsrv.writes_128_mask, (1u << 25u));
    CHECK_EQ(d_addu.reads_128_mask,  0u);
    CHECK_EQ(d_addu.writes_128_mask, 0u);
}

// ============================================================================
// Test 3: Real Commercial Stripped PS2 ELFs Benchmark (if present on disk)
// ============================================================================
void test_commercial_stripped_elfs_benchmark_if_present() {
    std::cout << "[Test 3] CommercialStrippedElfsBenchmarkIfPresent...\n";

    struct CommercialTarget {
        const char* label;
        const char* path;
        uint32_t    expected_gp; // 0 if unchecked
    };

    const CommercialTarget targets[] = {
        { "Busin 1 (SLPM_620.98)", "C:/src/Busin Project Recomp/Game/extracted/busin1/SLPM_620.98", 0x005A9AF0u },
        { "Busin 0 (SLPM_653.78)", "C:/src/Busin Project Recomp/Game/extracted/busin0/SLPM_653.78", 0u },
    };

    for (const auto& t : targets) {
        const std::filesystem::path p(t.path);
        if (!std::filesystem::exists(p)) {
            std::cout << "  [INFO] Skipping " << t.label << " (not present at " << t.path << ")\n";
            continue;
        }

        const auto res = ps2::recomp::ElfAnalyzer::analyze_file(p);
        std::cout << "  [BENCH] " << t.label
                  << " | ok=" << (res.ok ? "true" : "false")
                  << " | elapsed=" << std::fixed << std::setprecision(2) << res.elapsed_ms << " ms"
                  << " | entry=0x" << std::hex << res.entry_pc
                  << " | gp=0x" << res.recovered_gp
                  << " | main=0x" << res.main_pc << std::dec
                  << " | funcs=" << res.functions.size()
                  << " | jump_tables=" << res.total_jump_tables
                  << " | syscalls=" << res.total_syscall_stubs
                  << " | sdk=" << res.total_sdk_matches << "\n";

        CHECK_TRUE(res.ok);
        CHECK_TRUE(res.elapsed_ms < 500.0);
        CHECK_TRUE(res.recovered_gp != 0u);
        if (t.expected_gp != 0u) {
            CHECK_EQ(res.recovered_gp, t.expected_gp);
        }
        CHECK_TRUE(res.functions.size() >= 2500u);
        CHECK_TRUE(res.total_jump_tables >= 25u);
        CHECK_TRUE((res.total_syscall_stubs + res.total_sdk_matches) >= 20u);
    }
}

} // namespace

int main() {
    test_stripped_elf_cfg_jump_tables_and_sdk_db();
    test_r5900_mmi_cop1_vu0_decoder_and_ref_interpreter();
    test_commercial_stripped_elfs_benchmark_if_present();

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_elf_cfg_ssa_tests (Suite #11) — 0 failures.\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_elf_cfg_ssa_tests (Suite #11) — " << g_failures << " failure(s).\n";
    return 1;
}
