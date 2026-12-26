// include/iop_hle/irx_loader.hpp
#pragma once

#include "iop_hle/iop_core.hpp"
#include "iop_hle/r3000a_mini_jit.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps2::iop {

struct LoadedIrxModule {
    std::string name{};
    uint64_t    fnv1a_hash        = 0u;
    uint16_t    version           = 0x0101u;
    uint32_t    base_addr         = 0u;
    uint32_t    image_size        = 0u;
    uint32_t    entry_addr        = 0u;
    uint32_t    gp_addr           = 0u;
    uint32_t    text_size         = 0u;
    uint32_t    data_size         = 0u;
    uint32_t    bss_size          = 0u;
    uint32_t    relocs_applied    = 0u;
    uint32_t    exports_linked    = 0u;
    uint32_t    imports_linked    = 0u;
    int32_t     start_return_code = 0; // 0 = MODULE_RESIDENT_END, 1 = MODULE_NO_RESIDENT_END
    bool        resident          = false;
    bool        export_only       = false;
};

struct IrxLoadResult {
    bool            ok = false;
    LoadedIrxModule module{};
    std::string     error{};
};

struct RomDirEntryInfo {
    std::string name{};
    uint32_t    file_offset      = 0u;
    uint32_t    file_size        = 0u;
    uint16_t    ext_info_size    = 0u;
    bool        satisfied_by_hle = false;
    bool        loaded_as_irx    = false;
};

struct IoprpLoadResult {
    bool                         ok = false;
    std::vector<RomDirEntryInfo> entries{};
    std::vector<LoadedIrxModule> loaded_custom_modules{};
    std::vector<std::string>     hle_intercepted_modules{};
    std::string                  error{};
};

// ============================================================================
// IrxLoader: ELF32-MIPS Relocatable .IRX Loader & Sony IOPRP ROMDIR Parser
// ============================================================================
class IrxLoader {
public:
    static constexpr uint16_t kEtRel            = 1u;
    static constexpr uint16_t kEtExec           = 2u;
    static constexpr uint16_t kEtSceIopRelExec  = 0xFF80u;
    static constexpr uint16_t kEtSceIopRelExec2 = 0xFF81u;
    static constexpr uint16_t kEmMips           = 8u;
    static constexpr uint32_t kPtSceIopMod      = 0x70000080u;
    static constexpr uint32_t kShtSceIopMod     = 0x70000080u;
    static constexpr uint32_t kShtSceIopModRel  = 0x700000A0u;

    using PreStartCallback = void (*)(void* user, const LoadedIrxModule& mod);

    // 64-bit FNV-1a hash over raw .IRX ELF bytes (for deterministic module code hooks)
    [[nodiscard]] static uint64_t compute_fnv1a_64(const uint8_t* data, std::size_t size) noexcept;

    // Loads an ELF32-MIPS .IRX binary from memory into IopCore, applies MIPS relocations,
    // scans & links 0x41C00000 export tables and 0x41E00000 import tables, and executes
    // module_start(argc, argv) via R3000aMiniJit (unless entry == 0xFFFFFFFF).
    [[nodiscard]] static IrxLoadResult load_irx(
        IopCore&                        core,
        R3000aMiniJit&                  jit,
        const uint8_t*                  elf_data,
        std::size_t                     elf_size,
        const std::vector<std::string>& args = {},
        bool                            execute_start = true,
        PreStartCallback                on_relocated = nullptr,
        void*                           on_relocated_user = nullptr);

    // Parses a Sony IOPRP*.IMG ROMDIR image: marks standard BIOS drivers as satisfied
    // by native Fast-HLE and automatically extracts & loads any custom embedded .IRX modules.
    [[nodiscard]] static IoprpLoadResult load_ioprp(
        IopCore&         core,
        R3000aMiniJit&   jit,
        const uint8_t*   img_data,
        std::size_t      img_size,
        PreStartCallback on_relocated = nullptr,
        void*            on_relocated_user = nullptr);

    [[nodiscard]] static bool is_standard_bios_hle_module(std::string_view upper_name) noexcept;
};

} // namespace ps2::iop
