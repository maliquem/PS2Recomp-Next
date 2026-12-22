// tools/ps2_next_recomp/main.cpp
// Standalone Zero-Ghidra PS2 ELF32-MIPS R5900 Static Analyzer & Multi-Shard C++20 Recompiler CLI.
#include "recomp/elf_analyzer.hpp"
#include "recomp/ssa_lifter_emitter.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --elf <path> --out <dir> [options]\n"
              << "Options:\n"
              << "  --elf <path>                Input PS2 ELF32-MIPS binary (required)\n"
              << "  --out <dir>                 Output directory for C++20 shards & report (required)\n"
              << "  --shards <N>                Target number of C++20 shards\n"
              << "  --functions-per-shard <N>   Functions per shard (default: 256)\n"
              << "  --csv <path>                Optional Ghidra CSV symbol overrides\n"
              << "  --namespace <name>          C++ namespace for emitted code (default: ps2_aot)\n"
              << "  --no-mmio-fold              Disable static constant-base MMIO folding\n"
              << "  --no-scalar-promo           Disable 64-bit scalar GPR promotion\n"
              << "  --no-cycle-acct             Disable superblock consume_cycles emission\n"
              << "  -h, --help                  Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path elf_path;
    std::filesystem::path out_dir;
    std::filesystem::path csv_path;
    uint32_t target_shards = 0u;

    ps2::recomp::ElfAnalysisOptions analysis_opts{};
    ps2::recomp::SsaEmitterConfig   emit_cfg{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next_val = [&](std::string& out_val) -> bool {
            if (i + 1 >= argc) return false;
            out_val = argv[++i];
            return true;
        };

        std::string val;
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--elf") {
            if (!next_val(val)) { std::cerr << "Missing value for --elf\n"; return 2; }
            elf_path = val;
        } else if (arg == "--out") {
            if (!next_val(val)) { std::cerr << "Missing value for --out\n"; return 2; }
            out_dir = val;
        } else if (arg == "--csv") {
            if (!next_val(val)) { std::cerr << "Missing value for --csv\n"; return 2; }
            csv_path = val;
        } else if (arg == "--shards") {
            if (!next_val(val)) { std::cerr << "Missing value for --shards\n"; return 2; }
            const unsigned long parsed = std::strtoul(val.c_str(), nullptr, 10);
            if (parsed == 0ul) { std::cerr << "Invalid --shards value: " << val << "\n"; return 2; }
            target_shards = static_cast<uint32_t>(parsed);
        } else if (arg == "--functions-per-shard") {
            if (!next_val(val)) { std::cerr << "Missing value for --functions-per-shard\n"; return 2; }
            const unsigned long parsed = std::strtoul(val.c_str(), nullptr, 10);
            if (parsed == 0ul) { std::cerr << "Invalid --functions-per-shard value: " << val << "\n"; return 2; }
            emit_cfg.functions_per_shard = static_cast<uint32_t>(parsed);
        } else if (arg == "--namespace") {
            if (!next_val(val)) { std::cerr << "Missing value for --namespace\n"; return 2; }
            emit_cfg.namespace_name = val;
        } else if (arg == "--no-mmio-fold") {
            emit_cfg.fold_static_mmio = false;
        } else if (arg == "--no-scalar-promo") {
            emit_cfg.promote_scalar_64 = false;
        } else if (arg == "--no-cycle-acct") {
            emit_cfg.emit_cycle_accounting = false;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (elf_path.empty() || out_dir.empty()) {
        std::cerr << "Error: --elf and --out are required.\n";
        print_usage(argv[0]);
        return 2;
    }

    if (!csv_path.empty()) {
        if (!analysis_opts.load_ghidra_csv_file(csv_path)) {
            std::cerr << "Warning: failed to load CSV overrides from " << csv_path.string() << "\n";
        }
    }

    ps2::recomp::ElfImage image{};
    std::string err;
    if (!image.load_from_file(elf_path, err)) {
        std::cerr << "Error loading ELF: " << err << "\n";
        return 1;
    }

    const ps2::recomp::ElfAnalysisResult analysis = ps2::recomp::ElfAnalyzer::analyze_image(image, analysis_opts);
    if (!analysis.ok) {
        std::cerr << "Error analyzing ELF: " << analysis.error << "\n";
        return 1;
    }

    if (target_shards > 0u && !analysis.functions.empty()) {
        const std::size_t per = (analysis.functions.size() + target_shards - 1u) / target_shards;
        emit_cfg.functions_per_shard = std::max<uint32_t>(1u, static_cast<uint32_t>(per));
    }

    const ps2::recomp::SsaEmitResult emitted =
        ps2::recomp::SsaLifterEmitter::emit_to_directory(image, analysis, out_dir, emit_cfg);
    if (!emitted.ok) {
        std::cerr << "Error emitting C++20 shards: " << emitted.error << "\n";
        return 1;
    }

    std::cout << "[ps2_next_recomp] OK"
              << " | entry=0x" << std::hex << analysis.entry_pc
              << " | gp=0x" << analysis.recovered_gp
              << " | main=0x" << analysis.main_pc << std::dec
              << " | funcs=" << emitted.emitted_functions
              << " | shards=" << emitted.emitted_shards
              << " | scalar64=" << emitted.scalar_promoted_functions
              << " | simd128=" << emitted.simd_128_functions
              << " | mmio_folded=" << emitted.folded_mmio_ops
              << " | jump_tables=" << emitted.emitted_jump_tables << "/" << analysis.total_jump_tables
              << " | syscalls=" << analysis.total_syscall_stubs
              << " | sdk=" << analysis.total_sdk_matches
              << " | analysis=" << std::fixed << std::setprecision(2) << analysis.elapsed_ms << " ms"
              << " | emit=" << emitted.emit_elapsed_ms << " ms"
              << " | total=" << (analysis.elapsed_ms + emitted.emit_elapsed_ms) << " ms\n";
    return 0;
}
