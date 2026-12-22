// include/recomp/elf_analyzer.hpp
#pragma once

#include "recomp/r5900_decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ps2::recomp {

struct ElfSegment {
    uint32_t vaddr  = 0;
    uint32_t filesz = 0;
    uint32_t memsz  = 0;
    uint32_t flags  = 0; // PF_X=1, PF_W=2, PF_R=4
};

struct ElfAddrRange {
    uint32_t start = 0; // inclusive
    uint32_t end   = 0; // exclusive
};

struct ElfSymbol {
    uint32_t    addr = 0;
    uint32_t    size = 0;
    std::string name{};
    bool        is_func = false;
};

// ============================================================================
// Compact Segment-Backed ELF32-MIPS R5900 Image (O(1) read32, 32 MiB RDRAM view)
// ============================================================================
class ElfImage {
public:
    static constexpr uint32_t kMaxRdramBytes = 32u * 1024u * 1024u;

    [[nodiscard]] bool load_from_bytes(const uint8_t* data, std::size_t size, std::string& out_error);
    [[nodiscard]] bool load_from_file(const std::filesystem::path& path, std::string& out_error);

    [[nodiscard]] bool read32(uint32_t vaddr, uint32_t& out_word) const noexcept;
    [[nodiscard]] bool is_loaded_addr(uint32_t vaddr) const noexcept;
    [[nodiscard]] bool is_executable_addr(uint32_t vaddr) const noexcept;
    [[nodiscard]] bool is_data_addr(uint32_t vaddr) const noexcept;

    [[nodiscard]] uint32_t entry_pc() const noexcept       { return entry_pc_; }
    [[nodiscard]] uint32_t reginfo_gp() const noexcept     { return reginfo_gp_; }
    [[nodiscard]] uint32_t exec_min_vaddr() const noexcept { return exec_min_vaddr_; }
    [[nodiscard]] uint32_t exec_max_vaddr() const noexcept { return exec_max_vaddr_; }
    [[nodiscard]] bool     has_section_headers() const noexcept { return has_sections_; }
    [[nodiscard]] bool     has_symtab() const noexcept          { return !symbols_.empty(); }

    [[nodiscard]] const std::vector<ElfSegment>&   segments() const noexcept    { return segments_; }
    [[nodiscard]] const std::vector<ElfAddrRange>& exec_ranges() const noexcept { return exec_ranges_; }
    [[nodiscard]] const std::vector<ElfAddrRange>& data_ranges() const noexcept { return data_ranges_; }
    [[nodiscard]] const std::vector<ElfSymbol>&    symbols() const noexcept     { return symbols_; }

private:
    uint32_t entry_pc_         = 0;
    uint32_t reginfo_gp_       = 0;
    uint32_t loaded_min_vaddr_ = 0;
    uint32_t loaded_max_vaddr_ = 0;
    uint32_t exec_min_vaddr_   = 0;
    uint32_t exec_max_vaddr_   = 0;
    bool     has_sections_     = false;

    std::vector<uint8_t>      image_bytes_{};
    std::vector<uint8_t>      page_loaded_{}; // 1 byte per 4 KiB page in [loaded_min_vaddr_, loaded_max_vaddr_)
    std::vector<ElfSegment>   segments_{};
    std::vector<ElfAddrRange> exec_ranges_{};
    std::vector<ElfAddrRange> data_ranges_{};
    std::vector<ElfSymbol>    symbols_{};
};

// ============================================================================
// Multi-Pass CFG, VSA Jump-Table & Sony SDK / Syscall Analysis Structures
// ============================================================================
struct RecoveredJumpTable {
    uint32_t              jr_pc       = 0;
    uint8_t               index_reg   = 0;
    uint32_t              table_vaddr = 0;
    std::vector<uint32_t> targets{};
};

struct BasicBlock {
    uint32_t              start_pc          = 0;
    uint32_t              end_pc            = 0; // exclusive
    std::vector<uint32_t> successors{};
    bool                  is_loop_header    = false;
    uint32_t              superblock_cycles = 0;
};

struct RecoveredFunction {
    uint32_t                        entry_pc        = 0;
    uint32_t                        end_pc          = 0;
    std::string                     name{};
    bool                            is_syscall_stub = false;
    int32_t                         syscall_id      = 0;
    bool                            is_sdk_match    = false;
    bool                            has_tail_call   = false;
    uint32_t                        live_128_gprs   = 0;
    std::vector<BasicBlock>         blocks{};
    std::vector<RecoveredJumpTable> jump_tables{};
};

struct ElfAnalysisOptions {
    bool enable_vtable_scan   = true;
    bool enable_gap_prologues = true;
    bool enable_sdk_matching  = true;
    uint32_t max_jump_table_entries = 1024u;
    std::unordered_map<uint32_t, std::string> symbol_overrides{};

    // Parses optional Ghidra CSV ("address,name" or "name,address", hex with/without 0x)
    bool load_ghidra_csv_text(std::string_view csv_text);
    bool load_ghidra_csv_file(const std::filesystem::path& csv_path);
};

struct ElfAnalysisResult {
    bool                           ok                  = false;
    std::string                    error{};
    uint32_t                       entry_pc            = 0;
    uint32_t                       recovered_gp        = 0;
    uint32_t                       main_pc             = 0;
    double                         elapsed_ms          = 0.0;
    std::vector<RecoveredFunction> functions{};
    std::size_t                    total_jump_tables   = 0;
    std::size_t                    total_syscall_stubs = 0;
    std::size_t                    total_sdk_matches   = 0;

    [[nodiscard]] const RecoveredFunction* find_function(uint32_t entry) const noexcept;
    [[nodiscard]] const RecoveredFunction* find_function_by_name(std::string_view name) const noexcept;
};

// ============================================================================
// High-Speed Zero-Ghidra PS2 ELF32-MIPS R5900 Static Analyzer (< 0.25 s)
// ============================================================================
class ElfAnalyzer {
public:
    [[nodiscard]] static ElfAnalysisResult analyze_image(const ElfImage& image,
                                                         const ElfAnalysisOptions& opts = {});

    [[nodiscard]] static ElfAnalysisResult analyze_bytes(const uint8_t* data,
                                                         std::size_t size,
                                                         const ElfAnalysisOptions& opts = {});

    [[nodiscard]] static ElfAnalysisResult analyze_file(const std::filesystem::path& elf_path,
                                                        const ElfAnalysisOptions& opts = {});

    // Canonical Sony PS2 EE Syscall name lookup (positive & negative i* IDs)
    [[nodiscard]] static const char* lookup_sony_ee_syscall_name(int32_t syscall_id) noexcept;

    // Normalizes an R5900 instruction word for masked Sony PS2SDK signature matching
    [[nodiscard]] static uint32_t normalize_sdk_instruction(uint32_t word) noexcept;
};

} // namespace ps2::recomp
