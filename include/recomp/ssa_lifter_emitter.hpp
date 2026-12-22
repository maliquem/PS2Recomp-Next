// include/recomp/ssa_lifter_emitter.hpp
// R5900 / MMI / COP1 / COP2 (VU0 Macro) SSA Lifter & Multi-Shard C++20 Emitter.
// Features:
//   - Automatic 64-bit scalar uint64_t vs 128-bit __m128i GPR promotion via live_128_gprs
//   - Static constant-base MMIO folding (0x1000xxxx / 0x1200xxxx -> direct MmioBus callbacks, 0 VEH traps)
//   - Zero-branch FastMem loads/stores for dynamic addresses
//   - Native C++ switch emission for recovered VSA jump tables
//   - Direct C++ calls for internal JAL / tail-calls & FlatFnTable batch registration
//   - Superblock cycle accounting on loop headers and call boundaries
//   - Guaranteed-unique C++ symbols (fn_<08X>) and < 1.5 s multi-shard emission on 10k+ functions
#pragma once

#include "recomp/elf_analyzer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ps2::recomp {

struct SsaEmitterConfig {
    uint32_t    functions_per_shard   = 256u;
    bool        promote_scalar_64     = true;  // uses local uint64_t when !(live_128_gprs & bit)
    bool        fold_static_mmio      = true;  // folds 0x1000xxxx/0x1200xxxx to direct MmioBus callbacks
    bool        emit_cycle_accounting = true;  // consume_cycles on loop headers / calls
    std::string namespace_name        = "ps2_aot";
};

struct SsaEmitResult {
    bool                               ok                        = false;
    std::string                        error{};
    double                             emit_elapsed_ms           = 0.0;
    std::size_t                        emitted_functions         = 0u;
    std::size_t                        emitted_shards            = 0u;
    std::size_t                        scalar_promoted_functions = 0u;
    std::size_t                        simd_128_functions        = 0u;
    std::size_t                        scalar_promoted_gprs      = 0u;
    std::size_t                        simd_128_gprs             = 0u;
    std::size_t                        folded_mmio_ops           = 0u;
    std::size_t                        emitted_jump_tables       = 0u;
    std::vector<std::filesystem::path> shard_files{};
    std::filesystem::path              header_file{};
    std::filesystem::path              registry_file{};
    std::filesystem::path              report_json_file{};
};

class SsaLifterEmitter {
public:
    [[nodiscard]] static SsaEmitResult emit_to_directory(
        const ElfImage& image,
        const ElfAnalysisResult& analysis,
        const std::filesystem::path& output_dir,
        const SsaEmitterConfig& cfg = {});
};

} // namespace ps2::recomp
