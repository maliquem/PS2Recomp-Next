// include/iop_hle/iop_subsystem.hpp
#pragma once

#include "iop_hle/cdvd_vfs.hpp"
#include "iop_hle/iop_async_service.hpp"
#include "iop_hle/iop_core.hpp"
#include "iop_hle/irx_loader.hpp"
#include "iop_hle/mc_pad_hle.hpp"
#include "iop_hle/r3000a_mini_jit.hpp"
#include "iop_hle/spu2_avx2.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ps2::ee {
class EeKernel;
}

namespace ps2::iop {

// Structured McServ SIF RPC command numbers (service_id = SifServiceId::McServ)
namespace mc_rpc {
inline constexpr uint32_t kGetInfo = 0u;
inline constexpr uint32_t kOpen    = 1u;
inline constexpr uint32_t kClose   = 2u;
inline constexpr uint32_t kRead    = 3u;
inline constexpr uint32_t kWrite   = 4u;
inline constexpr uint32_t kMkdir   = 5u;
inline constexpr uint32_t kFormat  = 6u;
inline constexpr uint32_t kRemove  = 7u;
inline constexpr uint32_t kFlush   = 8u;
} // namespace mc_rpc

// Structured PadMan SIF RPC command numbers (service_id = SifServiceId::PadMan)
namespace pad_rpc {
inline constexpr uint32_t kInit         = 0u;
inline constexpr uint32_t kOpen         = 1u;
inline constexpr uint32_t kClose        = 2u;
inline constexpr uint32_t kSetMainMode  = 3u;
inline constexpr uint32_t kSetActDirect = 4u;
inline constexpr uint32_t kSync         = 5u;
} // namespace pad_rpc

// ============================================================================
// IopSubsystem: Unified IOP + SPU2 Facade
// Wires IopCore, R3000aMiniJit, IrxLoader, CdvdVfs, McServHle, PadManHle,
// and Spu2Avx2 over SIF0/SIF1 RPC and DMAC channels 4, 7, 9, 10.
// ============================================================================
class IopSubsystem {
public:
    static constexpr uint32_t kRpcScratchBufAddr = 0x001F8000u; // Reserved kernel scratch above kSysmemEnd
    static constexpr uint32_t kRpcCallStackTop   = 0x001FFE00u; // Dedicated RPC callout stack top

    IopSubsystem();
    ~IopSubsystem() = default;

    IopSubsystem(const IopSubsystem&) = delete;
    IopSubsystem& operator=(const IopSubsystem&) = delete;

    void reset();

    // Host / EE RDRAM & EE Kernel bindings
    void bind_ee_rdram(uint8_t* ee_rdram, std::size_t ee_rdram_bytes) noexcept;
    void bind_ee_kernel(ps2::ee::EeKernel* ee_kernel) noexcept;

    // Module & IOPRP loading
    [[nodiscard]] IrxLoadResult load_irx_memory(const uint8_t*                  elf_data,
                                                std::size_t                     elf_size,
                                                const std::vector<std::string>& args = {},
                                                bool                            execute_start = true);
    [[nodiscard]] IrxLoadResult load_irx_file(const std::filesystem::path&    path,
                                              const std::vector<std::string>& args = {},
                                              bool                            execute_start = true);
    [[nodiscard]] IoprpLoadResult apply_ioprp_image(const uint8_t* img_data, std::size_t img_size);

    // Deterministic FNV-1a module PC code hooks (resolved automatically on load and retroactive to loaded modules)
    void add_code_hook(uint64_t module_fnv1a_hash, uint32_t offset, IopCodeHookFn hook);
    void clear_code_hooks() noexcept;

    // SPU2 4-Bus Audio Routing forwarders
    void set_voice_bus(uint32_t core, uint32_t voice, Spu2AudioBus bus) noexcept { spu2_.set_voice_bus(core, voice, bus); }
    [[nodiscard]] Spu2AudioBus voice_bus(uint32_t core, uint32_t voice) const noexcept { return spu2_.voice_bus(core, voice); }
    void set_input_bus(uint32_t core, Spu2AudioBus bus) noexcept { spu2_.set_input_bus(core, bus); }
    void set_bus_gain(Spu2AudioBus bus, float gain) noexcept { spu2_.set_bus_gain(bus, gain); }
    [[nodiscard]] float bus_gain(Spu2AudioBus bus) const noexcept { return spu2_.bus_gain(bus); }
    [[nodiscard]] uint64_t bus_samples(Spu2AudioBus bus) const noexcept { return spu2_.bus_samples(bus); }

    // Unified SIF RPC dispatcher (guest .IRX registered servers first, Fast-HLE services second)
    [[nodiscard]] SifRpcCompletion dispatch_sif_rpc(const SifRpcRequest& req) noexcept;

    // Steps IOP timers, runs active cooperative IOP threads via JIT, syncs DualShock 2 DMA,
    // signals VBlank, and mixes 48 kHz SPU2 stereo audio (< 0.15 ms/frame combined)
    void run_frame(uint32_t    iop_cycles     = 614400u,
                   std::size_t audio_frames   = 800u,
                   int16_t*    out_pcm16_lr   = nullptr,
                   float*      out_float32_lr = nullptr) noexcept;

    // Cooperatively pumps runnable IOP threads (e.g. newly spawned IRX RPC server threads)
    void step_threads(uint32_t slice_cycles = 65536u, uint32_t max_slices = 8u) noexcept;

    // Subsystem component accessors
    [[nodiscard]] IopCore&       core() noexcept { return core_; }
    [[nodiscard]] const IopCore& core() const noexcept { return core_; }

    [[nodiscard]] R3000aMiniJit&       jit() noexcept { return jit_; }
    [[nodiscard]] const R3000aMiniJit& jit() const noexcept { return jit_; }

    [[nodiscard]] CdvdVfs&       cdvd() noexcept { return cdvd_; }
    [[nodiscard]] const CdvdVfs& cdvd() const noexcept { return cdvd_; }

    [[nodiscard]] McServHle&       mc() noexcept { return mc_; }
    [[nodiscard]] const McServHle& mc() const noexcept { return mc_; }

    [[nodiscard]] PadManHle&       pad() noexcept { return pad_; }
    [[nodiscard]] const PadManHle& pad() const noexcept { return pad_; }

    [[nodiscard]] Spu2Avx2&       spu2() noexcept { return spu2_; }
    [[nodiscard]] const Spu2Avx2& spu2() const noexcept { return spu2_; }

    [[nodiscard]] const std::vector<LoadedIrxModule>& loaded_modules() const noexcept { return loaded_modules_; }

    // PS2S v1.1 IOPM & SPU2 chunk serialization / atomic validation / restore
    void serialize_iopm_chunk(std::vector<uint8_t>& out) const;
    void serialize_spu2_chunk(std::vector<uint8_t>& out) const;
    [[nodiscard]] bool validate_iopm_chunk(const uint8_t* data, std::size_t size) const noexcept;
    [[nodiscard]] bool validate_spu2_chunk(const uint8_t* data, std::size_t size) const noexcept;
    [[nodiscard]] bool deserialize_iopm_chunk(const uint8_t* data, std::size_t size);
    [[nodiscard]] bool deserialize_spu2_chunk(const uint8_t* data, std::size_t size);

private:
    struct PendingCodeHook {
        uint64_t      module_hash = 0u;
        uint32_t      offset      = 0u;
        IopCodeHookFn fn{};
    };

    void wire_callbacks() noexcept;
    void bind_hooks_for_module(const LoadedIrxModule& mod);
    void resolve_all_code_hooks();
    static void on_irx_relocated_trampoline(void* user, const LoadedIrxModule& mod);
    [[nodiscard]] uint32_t find_module_gp(uint32_t func_addr) const noexcept;

    static void on_dmac_channel_start(void* user, IopCore& core, uint32_t channel) noexcept;
    static void on_spu2_irq(void* user, uint32_t core_idx) noexcept;

    IopCore       core_{};
    R3000aMiniJit jit_{JitMode::TieredX64};
    CdvdVfs       cdvd_{};
    McServHle     mc_{};
    PadManHle     pad_{};
    Spu2Avx2      spu2_{};

    uint8_t*           ee_rdram_      = nullptr;
    std::size_t        ee_rdram_size_ = 0u;
    ps2::ee::EeKernel* ee_kernel_     = nullptr;

    R3000aState                  active_state_{};
    std::vector<LoadedIrxModule> loaded_modules_{};
    std::vector<PendingCodeHook> pending_code_hooks_{};
};

} // namespace ps2::iop
