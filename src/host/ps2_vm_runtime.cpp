// src/host/ps2_vm_runtime.cpp
#include "host/ps2_vm_runtime.hpp"

#include "recomp/elf_analyzer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>

namespace ps2::host {

namespace {

// ============================================================================
// Sony SIF System Command & Service Constants
// ============================================================================
inline constexpr uint32_t kSifCmdChangeSaddr = 0x80000000u;
inline constexpr uint32_t kSifCmdSetSreg     = 0x80000001u;
inline constexpr uint32_t kSifCmdInitCmd     = 0x80000002u;
inline constexpr uint32_t kSifCmdRend        = 0x80000008u;
inline constexpr uint32_t kSifCmdBindRpc     = 0x80000009u;
inline constexpr uint32_t kSifCmdCallRpc     = 0x8000000Au;

inline constexpr uint32_t kSifSidFileIo      = 0x80000001u;
inline constexpr uint32_t kSifSidIopHeap     = 0x80000003u;
inline constexpr uint32_t kSifSidLoadFile    = 0x80000006u;
inline constexpr uint32_t kSifSidPadMan      = 0x80000100u;
inline constexpr uint32_t kSifSidPadManAlt1  = 0x80000101u;
inline constexpr uint32_t kSifSidPadManAlt2  = 0x8000010Fu;
inline constexpr uint32_t kSifSidPadManEx0   = 0x80000110u;
inline constexpr uint32_t kSifSidPadManEx1   = 0x80000111u;
inline constexpr uint32_t kSifSidMcServ      = 0x80000400u;
inline constexpr uint32_t kSifSidCdvdInit    = 0x80000592u;
inline constexpr uint32_t kSifSidCdvdRead    = 0x80000593u;
inline constexpr uint32_t kSifSidCdvdNCmd    = 0x80000595u;
inline constexpr uint32_t kSifSidCdvdSearch  = 0x80000597u;
inline constexpr uint32_t kSifSidCdvdDiskRdy = 0x8000059Au;
inline constexpr uint32_t kSifSidLibSd       = 0x80000701u;

inline constexpr uint32_t kSifBootReadyFlags = 0x00070000u; // SIFINIT | CMDINIT | BOOTEND

struct Elf32Ehdr {
    uint8_t  e_ident[16]{};
    uint16_t e_type      = 0u;
    uint16_t e_machine   = 0u;
    uint32_t e_version   = 0u;
    uint32_t e_entry     = 0u;
    uint32_t e_phoff     = 0u;
    uint32_t e_shoff     = 0u;
    uint32_t e_flags     = 0u;
    uint16_t e_ehsize    = 0u;
    uint16_t e_phentsize = 0u;
    uint16_t e_phnum     = 0u;
    uint16_t e_shentsize = 0u;
    uint16_t e_shnum     = 0u;
    uint16_t e_shstrndx  = 0u;
};

struct Elf32Phdr {
    uint32_t p_type   = 0u;
    uint32_t p_offset = 0u;
    uint32_t p_vaddr  = 0u;
    uint32_t p_paddr  = 0u;
    uint32_t p_filesz = 0u;
    uint32_t p_memsz  = 0u;
    uint32_t p_flags  = 0u;
    uint32_t p_align  = 0u;
};

[[nodiscard]] inline uint32_t rd32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[nodiscard]] inline uint64_t rd64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[nodiscard]] inline bool is_valid_ee_rdram(uint32_t guest_addr, std::size_t len) noexcept {
    const uint32_t seg = guest_addr & 0xF0000000u;
    if (seg != 0x00000000u && seg != 0x20000000u && seg != 0x30000000u &&
        seg != 0x80000000u && seg != 0xA0000000u) {
        return false;
    }
    const uint32_t phys = guest_addr & 0x0FFFFFFFu;
    return phys <= ps2::ee::kFastMemRdramBytes && len <= (ps2::ee::kFastMemRdramBytes - phys);
}

enum class ScratchpadClassify : uint8_t {
    NotScratchpad = 0,
    Valid         = 1,
    OutOfBounds   = 2,
};

[[nodiscard]] inline ScratchpadClassify classify_ee_scratchpad_segment(
    uint32_t raw_vaddr, uint32_t memsz, uint32_t& out_spr_offset) noexcept
{
    for (const uint32_t spr_base : ps2::ee::kScratchpadMirrorOffsets) {
        if ((raw_vaddr & 0xF0000000u) == spr_base) {
            const uint64_t ofs = static_cast<uint64_t>(raw_vaddr - spr_base);
            if (ofs <= ps2::ee::kFastMemScratchpadActive &&
                static_cast<uint64_t>(memsz) <= (ps2::ee::kFastMemScratchpadActive - ofs)) {
                out_spr_offset = static_cast<uint32_t>(ofs);
                return ScratchpadClassify::Valid;
            }
            return ScratchpadClassify::OutOfBounds;
        }
    }
    return ScratchpadClassify::NotScratchpad;
}

[[nodiscard]] inline uint8_t* ee_rdram_ptr(ps2::ee::FastMemArena& arena,
                                           uint32_t               guest_addr,
                                           std::size_t            len) noexcept {
    if (!is_valid_ee_rdram(guest_addr, len)) return nullptr;
    uint8_t* const rdram = arena.rdram_ptr();
    if (rdram == nullptr) return nullptr;
    return rdram + static_cast<std::size_t>(guest_addr & 0x01FFFFFFu);
}

[[nodiscard]] inline std::string read_ee_cstr(const uint8_t* rdram, uint32_t guest_addr, std::size_t max_len) {
    if (rdram == nullptr || guest_addr == 0u || max_len == 0u) return {};
    const uint32_t phys = guest_addr & 0x01FFFFFFu;
    if (phys >= ps2::ee::kFastMemRdramBytes) return {};
    const std::size_t avail = std::min<std::size_t>(max_len, ps2::ee::kFastMemRdramBytes - phys);
    std::string out;
    out.reserve(std::min<std::size_t>(avail, 128u));
    for (std::size_t i = 0u; i < avail; ++i) {
        const char ch = static_cast<char>(rdram[phys + i]);
        if (ch == '\0') break;
        out.push_back(ch);
    }
    return out;
}

[[nodiscard]] inline bool is_printable_path_hint(const uint8_t* p, std::size_t max_check) noexcept {
    if (p == nullptr || max_check < 4u) return false;
    std::size_t n = 0u;
    while (n < max_check && p[n] != 0u) {
        if (p[n] < 0x20u || p[n] > 0x7Eu) return false;
        ++n;
    }
    return n >= 3u;
}

[[nodiscard]] inline std::string extract_irx_module_stem_upper(std::string_view path) {
    if (const std::size_t colon = path.find(':'); colon != std::string_view::npos) {
        path.remove_prefix(colon + 1u);
    }
    if (const std::size_t slash = path.find_last_of("/\\"); slash != std::string_view::npos) {
        path.remove_prefix(slash + 1u);
    }
    if (const std::size_t semi = path.find(';'); semi != std::string_view::npos) {
        path = path.substr(0u, semi);
    }
    std::string out;
    out.reserve(path.size());
    for (char c : path) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    if (out.size() > 4u && out.compare(out.size() - 4u, 4u, ".IRX") == 0) {
        out.resize(out.size() - 4u);
    }
    return out;
}

[[nodiscard]] inline bool is_builtin_sony_sid(uint32_t sid) noexcept {
    switch (sid) {
        case kSifSidFileIo:
        case kSifSidIopHeap:
        case kSifSidLoadFile:
        case kSifSidPadMan:
        case kSifSidPadManAlt1:
        case kSifSidPadManAlt2:
        case kSifSidPadManEx0:
        case kSifSidPadManEx1:
        case kSifSidMcServ:
        case kSifSidCdvdInit:
        case kSifSidCdvdRead:
        case kSifSidCdvdNCmd:
        case kSifSidCdvdSearch:
        case kSifSidCdvdDiskRdy:
        case kSifSidLibSd:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] inline std::size_t compute_vram_transfer_bytes(uint32_t rrw, uint32_t rrh, uint32_t dpsm) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(rrw) * static_cast<uint64_t>(rrh);
    if (pixels == 0u) return 0u;
    switch (dpsm & 0x3Fu) {
        case 0x00u: // PSMCT32
        case 0x30u: // PSMZ32
        case 0x31u: // PSMZ24
            return static_cast<std::size_t>(pixels * 4u);
        case 0x01u: // PSMCT24
            return static_cast<std::size_t>(pixels * 3u);
        case 0x02u: // PSMCT16
        case 0x0Au: // PSMCT16S
        case 0x32u: // PSMZ16
        case 0x3Au: // PSMZ16S
            return static_cast<std::size_t>(pixels * 2u);
        case 0x13u: // PSMT8
        case 0x1Bu: // PSMT8H
            return static_cast<std::size_t>(pixels);
        case 0x14u: // PSMT4
        case 0x24u: // PSMT4HL
        case 0x2Cu: // PSMT4HH
            return static_cast<std::size_t>((pixels + 1u) / 2u);
        default:
            return static_cast<std::size_t>(pixels * 4u);
    }
}

[[nodiscard]] inline std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] inline uint32_t compute_widescreen_width(uint32_t base_w, WidescreenMode mode, float custom_aspect) noexcept {
    switch (mode) {
        case WidescreenMode::Aspect4_3:
            return base_w;
        case WidescreenMode::Aspect16_9:
            return std::clamp(static_cast<uint32_t>(std::lround(static_cast<double>(base_w) * (16.0 / 9.0) / (4.0 / 3.0))) & ~1u,
                              64u, 1024u);
        case WidescreenMode::Aspect21_9:
            return std::clamp(static_cast<uint32_t>(std::lround(static_cast<double>(base_w) * (21.0 / 9.0) / (4.0 / 3.0))) & ~1u,
                              64u, 1024u);
        case WidescreenMode::Custom: {
            const float asp = std::clamp(custom_aspect, 4.0f / 3.0f, 3.5f);
            return std::clamp(static_cast<uint32_t>(std::lround(static_cast<double>(base_w) * static_cast<double>(asp) / (4.0 / 3.0))) & ~1u,
                              64u, 1024u);
        }
    }
    return base_w;
}

} // namespace

// ============================================================================
// MpegHleBridge Implementation (Zero-FFmpeg Sony libmpeg / sceIpuRGB32 HLE)
// ============================================================================
void MpegHleBridge::reset() noexcept {
    decoder_.reset();
    es_buffer_.clear();
    video_queue_.clear();
    audio_pcm_f32_.clear();
    audio_read_frame_ = 0u;
    last_width_       = 0u;
    last_height_      = 0u;
}

bool MpegHleBridge::load_pss_memory(const uint8_t* data, std::size_t size, std::string& out_error) {
    reset();
    PssDemuxResult demux{};
    if (!demuxer_.demux_memory(data, size, demux)) {
        out_error = demux.error.empty() ? "PSS demux failed" : demux.error;
        return false;
    }
    if (!demux.pcm_48k_stereo.empty()) {
        audio_pcm_f32_ = std::move(demux.pcm_48k_stereo);
    }
    if (!demux.video_es.empty()) {
        std::vector<DecodedVideoFrame> decoded{};
        if (decoder_.decode_stream(demux.video_es.data(), demux.video_es.size(), decoded)) {
            for (auto& f : decoded) {
                last_width_  = f.width;
                last_height_ = f.height;
                video_queue_.push_back(std::move(f));
            }
        }
    }
    return !video_queue_.empty() || !audio_pcm_f32_.empty();
}

bool MpegHleBridge::load_pss_file(const std::string& path, std::string& out_error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        out_error = "Failed to open PSS file: " + path;
        return false;
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos <= 0) {
        out_error = "Empty PSS file: " + path;
        return false;
    }
    std::vector<uint8_t> bytes(static_cast<std::size_t>(end_pos));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!ifs.good()) {
        out_error = "Failed to read PSS file: " + path;
        return false;
    }
    return load_pss_memory(bytes.data(), bytes.size(), out_error);
}

void MpegHleBridge::push_bs(const uint8_t* es_bytes, std::size_t len) {
    if (es_bytes == nullptr || len == 0u) return;
    es_buffer_.insert(es_buffer_.end(), es_bytes, es_bytes + len);
}

void MpegHleBridge::flush_es_into_queue() {
    if (es_buffer_.empty()) return;
    std::vector<DecodedVideoFrame> decoded{};
    if (decoder_.decode_stream(es_buffer_.data(), es_buffer_.size(), decoded)) {
        for (auto& f : decoded) {
            last_width_  = f.width;
            last_height_ = f.height;
            video_queue_.push_back(std::move(f));
        }
    }
    es_buffer_.clear();
}

bool MpegHleBridge::decode_next_frame(DecodedVideoFrame& out_frame) {
    if (video_queue_.empty()) {
        flush_es_into_queue();
    }
    if (video_queue_.empty()) {
        return false;
    }
    out_frame = std::move(video_queue_.front());
    video_queue_.pop_front();
    return true;
}

bool MpegHleBridge::decode_rgb32_macroblocks(uint8_t*    ee_rdram,
                                             std::size_t rdram_size,
                                             uint32_t    guest_dst_addr,
                                             uint32_t    max_bytes,
                                             uint32_t&   out_width,
                                             uint32_t&   out_height,
                                             uint32_t&   out_mb_count) {
    out_width    = 0u;
    out_height   = 0u;
    out_mb_count = 0u;
    if (ee_rdram == nullptr) return false;

    DecodedVideoFrame frame{};
    if (!decode_next_frame(frame)) return false;
    if (frame.width == 0u || frame.height == 0u ||
        frame.rgba8.size() < static_cast<std::size_t>(frame.width) * frame.height * 4u) {
        return false;
    }

    const uint32_t mb_w      = (frame.width + 15u) / 16u;
    const uint32_t mb_h      = (frame.height + 15u) / 16u;
    const uint32_t total_mbs = mb_w * mb_h;
    const std::size_t req_bytes = static_cast<std::size_t>(total_mbs) * 16u * 16u * 4u;
    const uint32_t dst_phys  = guest_dst_addr & 0x01FFFFFFu;
    if (req_bytes > max_bytes || static_cast<std::size_t>(dst_phys) + req_bytes > rdram_size) {
        return false;
    }

    // Pack in exact Sony sceIpuRGB32 macroblock order: MB(my, mx) = 16 rows x 16 RGBA32 pixels = 1024 bytes
    uint8_t* dst_base = ee_rdram + dst_phys;
    std::size_t mb_idx = 0u;
    for (uint32_t my = 0u; my < mb_h; ++my) {
        for (uint32_t mx = 0u; mx < mb_w; ++mx) {
            uint8_t* mb_dst = dst_base + mb_idx * 1024u;
            for (uint32_t row = 0u; row < 16u; ++row) {
                const uint32_t py = std::min(my * 16u + row, frame.height - 1u);
                for (uint32_t col = 0u; col < 16u; ++col) {
                    const uint32_t px = std::min(mx * 16u + col, frame.width - 1u);
                    const std::size_t si = (static_cast<std::size_t>(py) * frame.width + px) * 4u;
                    const std::size_t di = (static_cast<std::size_t>(row) * 16u + col) * 4u;
                    mb_dst[di + 0u] = frame.rgba8[si + 0u];
                    mb_dst[di + 1u] = frame.rgba8[si + 1u];
                    mb_dst[di + 2u] = frame.rgba8[si + 2u];
                    mb_dst[di + 3u] = 0x80u; // PS2 GS opaque alpha (128 == 1.0)
                }
            }
            ++mb_idx;
        }
    }

    out_width    = frame.width;
    out_height   = frame.height;
    out_mb_count = total_mbs;
    return true;
}

std::size_t MpegHleBridge::pull_audio_f32(float* out_lr, std::size_t max_frames) noexcept {
    if (out_lr == nullptr || max_frames == 0u) return 0u;
    const std::size_t total_frames = audio_pcm_f32_.size() / 2u;
    if (audio_read_frame_ >= total_frames) return 0u;
    const std::size_t avail = std::min(max_frames, total_frames - audio_read_frame_);
    std::memcpy(out_lr, audio_pcm_f32_.data() + audio_read_frame_ * 2u, avail * 2u * sizeof(float));
    audio_read_frame_ += avail;
    return avail;
}

// ============================================================================
// Ps2VmRuntime Lifetime & Initialization
// ============================================================================
Ps2VmRuntime::Ps2VmRuntime()
    : kernel_(arena_, fn_table_) {}

Ps2VmRuntime::~Ps2VmRuntime() noexcept {
    shutdown();
}

void Ps2VmRuntime::wire_runtime_callbacks() noexcept {
    // Wire RecompRuntimeCtx for ps2_next_recomp C++20 SSA shards & HookRegistry callbacks
    recomp_ctx_.user = this;
    recomp_ctx_.fn_l1_pages = fn_table_.l1_pages();
    recomp_ctx_.mmio_read = [](void* u, uint32_t addr, uint8_t width) noexcept -> uint64_t {
        return static_cast<Ps2VmRuntime*>(u)->arena_.mmio().read_sized(addr, width);
    };
    recomp_ctx_.mmio_write = [](void* u, uint32_t addr, uint64_t val, uint8_t width) noexcept {
        auto* self = static_cast<Ps2VmRuntime*>(u);
        self->kernel_.reset_current_spin_streak();
        self->arena_.mmio().write_sized(addr, val, width);
    };
    recomp_ctx_.mmio_read128 = [](void* u, uint32_t addr) noexcept -> __m128i {
        return static_cast<Ps2VmRuntime*>(u)->arena_.mmio().read128(addr);
    };
    recomp_ctx_.mmio_write128 = [](void* u, uint32_t addr, __m128i val) noexcept {
        auto* self = static_cast<Ps2VmRuntime*>(u);
        self->kernel_.reset_current_spin_streak();
        self->arena_.mmio().write128(addr, val);
    };
    recomp_ctx_.dispatch_syscall = [](void* u, ps2::ee::EEContext& ctx) noexcept {
        (void)static_cast<Ps2VmRuntime*>(u)->kernel_.dispatch_syscall(ctx);
    };
    recomp_ctx_.consume_cycles = [](void* u, ps2::ee::EEContext& ctx, uint32_t cycles, uint32_t resume_pc) noexcept -> bool {
        auto* self = static_cast<Ps2VmRuntime*>(u);
        if (self->kernel_.current_tid() != 0) {
            return self->kernel_.consume_cycles(cycles, resume_pc);
        }
        ctx.total_cycles += cycles;
        return false;
    };
    recomp_ctx_.dispatch_indirect = [](void* u, uint32_t target_pc, ps2::ee::EEContext& ctx, void* opaque) noexcept {
        static_cast<Ps2VmRuntime*>(u)->fn_table_.dispatch(target_pc, ctx, opaque);
    };
    recomp_ctx_.exec_vu0_micro = [](void* u, ps2::ee::EEContext& ctx, uint32_t entry_byte_addr) noexcept {
        auto* self = static_cast<Ps2VmRuntime*>(u);
        (void)self->vu1_jit_.execute_vu0_micro(ctx, self->arena_, entry_byte_addr);
    };
    recomp_ctx_.set_interrupts_enabled = [](void* u, bool enabled) noexcept {
        auto* self = static_cast<Ps2VmRuntime*>(u);
        if (enabled) (void)self->kernel_.enable_interrupts();
        else         (void)self->kernel_.disable_interrupts();
    };

    kernel_.set_dispatch_opaque(&recomp_ctx_);
    kernel_.set_dmac_start_callbacks(ps2::ee::EeKernel::DmacStartCallbacks{
        this, &Ps2VmRuntime::on_ee_dmac_start
    });
    kernel_.set_sif_bridge_callbacks(ps2::ee::EeKernel::SifBridgeCallbacks{
        this,
        &Ps2VmRuntime::on_sif_set_dma_trampoline,
        &Ps2VmRuntime::on_sif_set_reg_trampoline,
        &Ps2VmRuntime::on_sif_get_reg_trampoline
    });
    kernel_.set_sif_set_dchain_callback(&Ps2VmRuntime::on_sif_set_dchain_trampoline, this);

    vu1_ctx_.xgkick_user = this;
    vu1_ctx_.on_xgkick   = &Ps2VmRuntime::on_vu1_xgkick;
}

void Ps2VmRuntime::mount_configured_storage() {
    if (!cfg_.disc_root_or_image.empty()) {
        std::error_code ec;
        const std::filesystem::path p(cfg_.disc_root_or_image);
        if (std::filesystem::is_directory(p, ec)) {
            (void)iop_.cdvd().mount_overlay_dir(p);
        } else if (std::filesystem::is_regular_file(p, ec)) {
            const std::string ext = to_lower_ascii(p.extension().string());
            if (ext == ".iso") {
                (void)iop_.cdvd().mount_iso(p);
            } else if (ext == ".bin") {
                (void)iop_.cdvd().mount_bin(p);
            } else if (ext == ".cue") {
                (void)iop_.cdvd().mount_cue(p);
            } else if (ext == ".chd") {
                (void)iop_.cdvd().mount_chd(p);
            }
        }
    }
    if (!cfg_.disc_overlay_dir.empty()) {
        std::error_code ec;
        const std::filesystem::path ov(cfg_.disc_overlay_dir);
        if (std::filesystem::is_directory(ov, ec)) {
            (void)iop_.cdvd().mount_overlay_dir(ov);
        }
    }
    if (!cfg_.mc0_folder_dir.empty()) {
        (void)iop_.mc().mount_folder_card(0u, 0u, std::filesystem::path(cfg_.mc0_folder_dir));
    }
    if (!cfg_.mc1_folder_dir.empty()) {
        (void)iop_.mc().mount_folder_card(1u, 0u, std::filesystem::path(cfg_.mc1_folder_dir));
    }
}

bool Ps2VmRuntime::init(const VmBootConfig& cfg) {
    shutdown();
    cfg_            = cfg;
    quit_requested_ = false;
    frame_index_    = 0u;

    // 1. Initialize 4 GiB FastMem MMU Arena, EeKernel, HookRegistry, and per-frame DMA Arena
    if (!arena_.init()) {
        return false;
    }
    if (!arena_.enable_fault_trap(true)) {
        shutdown();
        return false;
    }

    const std::size_t arena_cap = std::max<std::size_t>(cfg_.dma_arena_bytes, 1024u * 1024u);
    dma_arena_backing_.assign(arena_cap, 0u);
    dma_frame_arena_.init(dma_arena_backing_.data(), dma_arena_backing_.size());

    fn_table_.clear();
    kernel_.reset();
    kernel_.attach_mmio_handlers();

    // Reset SIF registers with IOP boot-ready flags enabled
    sif_regs_.fill(0u);
    sif_regs_[2] = 0x001F0000u;        // SIF_REG_SUBADDR (1-based Sony reg 2 = IOP SIF cmd buffer)
    sif_regs_[4] = kSifBootReadyFlags; // SIF_REG_SMFLAG  (1-based Sony reg 4 = IOP boot/cmd ready)
    sif_sys_regs_.fill(0u);
    sif_sys_regs_[3] = kSifBootReadyFlags; // Compatibility boot-ready flags on 0x80000003
    ee_sif_cmd_buf_addr_  = 0u;
    next_sif_dma_id_      = 1;
    last_sif_data_ee_src_ = 0u;
    last_sif_data_size_   = 0u;
    bound_server_to_sid_.clear();
    bound_client_to_sid_.clear();
    iop_dest_to_ee_src_.clear();
    pending_sif_rend_queue_.clear();

    // Reset VIF1 / VU1 / GS / MPEG state
    vif1_state_ = ps2::vif1::VIF1State{};
    vu1_ctx_.reset();
    vu1_jit_.clear_cache();
    ++vu1_micro_mem_gen_;
    gs_regs_ = ps2::gs_vk::GsRegisterFile{};
    gs_regs_.fb_width_64px[0] = std::max<uint32_t>((cfg_.fb_width + 63u) / 64u, 1u);
    gs_regs_.fb_width_64px[1] = gs_regs_.fb_width_64px[0];
    gs_regs_.ctx[0].clamp_region[2] = ((cfg_.fb_width > 0u ? cfg_.fb_width : 640u) - 1u) << 16u;
    gs_regs_.ctx[0].clamp_region[3] = ((cfg_.fb_height > 0u ? cfg_.fb_height : 448u) - 1u) << 16u;
    gs_regs_.ctx[1].clamp_region[2] = gs_regs_.ctx[0].clamp_region[2];
    gs_regs_.ctx[1].clamp_region[3] = gs_regs_.ctx[0].clamp_region[3];

    gif_cur_s_            = 0.0f;
    gif_cur_t_            = 0.0f;
    gif_cur_q_            = 1.0f;
    gif_cur_rgba_         = 0x80808080u;
    gif_cur_fog_          = 0xFFu;
    gif_use_uv_           = false;
    prim_q_count_         = 0u;
    strip_parity_         = 0u;
    image_accum_.clear();
    image_expected_bytes_    = 0u;
    gif_img_remaining_bytes_ = 0u;
    last_world_fbp_       = 0u;
    last_world_fbw_       = gs_regs_.fb_width_64px[0];
    last_world_psm_       = 0u;
    last_world_w_         = (cfg_.fb_width > 0u) ? cfg_.fb_width : 640u;
    last_world_h_         = (cfg_.fb_height > 0u) ? cfg_.fb_height : 448u;
    world_fb_touched_     = false;
    ui_fb_cleared_this_frame_ = false;
    ui_fb_touched_this_frame_ = false;
    target_is_ui_         = false;
#if PS2_HAS_VULKAN_HEADERS
    last_gs_telemetry_    = ps2::gs_vk::VkGsTelemetry{};
#endif

    mpeg_.reset();

    // 2. Initialize IOP + SPU2 + Storage (CDVD / Overlay / Memory Cards)
    iop_.reset();
    iop_.bind_ee_rdram(arena_.rdram_ptr(), ps2::ee::kFastMemRdramBytes);
    iop_.bind_ee_kernel(&kernel_);
    mount_configured_storage();

    // 3. Attach HookRegistry & Runtime Callbacks
    if (!hooks_.attach(fn_table_, arena_.base())) {
        shutdown();
        return false;
    }
    wire_runtime_callbacks();

    // 4. Optional AudioSink
    if (cfg_.enable_audio_sink) {
        AudioSinkConfig acfg{};
        acfg.sample_rate       = 48000u;
        acfg.ring_frames       = 32768u;
        acfg.preferred_backend = cfg_.audio_backend;
        acfg.enable_qa_tap     = true;
        if (!audio_sink_.initialize(acfg)) {
            acfg.preferred_backend = AudioBackendKind::Null;
            (void)audio_sink_.initialize(acfg);
        }
    }

    cfg_.postfx = sanitize_postfx_config(cfg_.postfx);
    vu1_scene_probe_.reset();
    vu1_scene_probe_.set_enabled(cfg_.postfx.auto_vu1_light_probe);

    // 5. Optional Vulkan 1.3 GS Renderer + FrameGraph + Window / Swapchain
#if PS2_HAS_VULKAN_HEADERS
    if (cfg_.enable_vulkan) {
        const uint32_t base_h    = std::clamp(cfg_.fb_height > 0u ? cfg_.fb_height : 448u, 64u, 1024u);
        const uint32_t base_w_43 = std::clamp(cfg_.fb_width > 0u ? cfg_.fb_width : 640u, 64u, 1024u);
        const uint32_t scene_bw  = compute_widescreen_width(base_w_43, cfg_.widescreen, cfg_.widescreen_aspect);
        const float    sc        = std::clamp(cfg_.upscale_factor, 0.5f, 6.0f);
        const uint32_t out_w     = std::clamp(static_cast<uint32_t>(std::lround(static_cast<double>(scene_bw) * sc)), 64u, 4096u);
        const uint32_t out_h     = std::clamp(static_cast<uint32_t>(std::lround(static_cast<double>(base_h) * sc)), 64u, 4096u);

        last_world_w_ = scene_bw;
        last_world_h_ = base_h;

        VkWindowConfig wcfg{};
        wcfg.title         = cfg_.window_title;
        wcfg.width         = out_w;
        wcfg.height        = out_h;
        wcfg.headless      = cfg_.headless;
        wcfg.hidden_window = cfg_.hidden_window;
        if (!window_host_.init(wcfg)) {
            shutdown();
            return false;
        }

        ps2::gs_vk::VkGsRendererConfig gcfg{};
        gcfg.fb_width                 = scene_bw;
        gcfg.fb_height                = base_h;
        gcfg.upscale_factor           = sc;
        gcfg.widescreen_aspect        = 1.0f;
        gcfg.enable_validation        = cfg_.enable_validation;
        gcfg.headless                 = cfg_.headless;
        gcfg.enable_swapchain         = !cfg_.headless;
        gcfg.enable_fast_rop          = cfg_.enable_fast_rop;
        gcfg.host_instance_extensions = window_host_.required_instance_extensions();
        gcfg.shader_dir               = cfg_.shader_dir;
        gcfg.pipeline_cache_path      = cfg_.pipeline_cache_path;
        gcfg.hd_pack_dir              = cfg_.hd_pack_dir;
        gcfg.hd_pack_sync_load        = cfg_.hd_pack_sync_load;
        if (!gs_renderer_.init(gcfg)) {
            shutdown();
            return false;
        }

        VkFrameGraphConfig fg_cfg{};
        fg_cfg.scene_w           = out_w;
        fg_cfg.scene_h           = out_h;
        fg_cfg.widescreen        = cfg_.widescreen;
        fg_cfg.widescreen_aspect = cfg_.widescreen_aspect;
        fg_cfg.hdr_mode          = cfg_.hdr_mode;
        fg_cfg.paper_white_nits  = cfg_.paper_white_nits;
        fg_cfg.peak_nits         = cfg_.peak_nits;
        fg_cfg.smooth_motion     = cfg_.smooth_motion;
        fg_cfg.postfx            = cfg_.postfx;
        fg_cfg.shader_dir        = cfg_.shader_dir;
        if (!frame_graph_.init(gs_renderer_.vk_device(), gs_renderer_.vk_physical_device(),
                               gs_renderer_.vk_queue(), gs_renderer_.vk_queue_family(),
                               &gs_renderer_.queue_mutex(), fg_cfg)) {
            shutdown();
            return false;
        }

        if (!cfg_.headless) {
            if (!window_host_.create_surface(gs_renderer_.vk_instance(), surface_)) {
                shutdown();
                return false;
            }
            VkSwapchainConfig sc_cfg{};
            sc_cfg.width               = window_host_.width();
            sc_cfg.height              = window_host_.height();
            sc_cfg.preferred_hdr       = cfg_.hdr_mode;
            sc_cfg.paper_white_nits    = cfg_.paper_white_nits;
            sc_cfg.peak_nits           = cfg_.peak_nits;
            sc_cfg.prefer_vrr_uncapped = true;
            if (!swapchain_.init(gs_renderer_.vk_instance(), gs_renderer_.vk_physical_device(),
                                 gs_renderer_.vk_device(), gs_renderer_.vk_queue(),
                                 gs_renderer_.vk_queue_family(), &gs_renderer_.queue_mutex(),
                                 surface_, sc_cfg)) {
                shutdown();
                return false;
            }
        }

        vulkan_initialized_ = true;
        if (cfg_.async_frame_graph_worker) {
            start_async_present_worker();
        }
    }
#endif

    initialized_ = true;
    return true;
}

void Ps2VmRuntime::shutdown() noexcept {
#if PS2_HAS_VULKAN_HEADERS
    stop_async_present_worker();
    last_scene_img_   = VK_NULL_HANDLE;
    last_scene_w_     = 0u;
    last_scene_h_     = 0u;
    last_ui_img_      = VK_NULL_HANDLE;
    last_ui_w_        = 0u;
    last_ui_h_        = 0u;
    last_world_depth_ = ps2::gs_vk::PresentDepthInfo{};
    if (swapchain_.is_initialized()) {
        swapchain_.shutdown();
    }
    if (surface_ != VK_NULL_HANDLE && gs_renderer_.vk_instance() != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(gs_renderer_.vk_instance(), surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (frame_graph_.is_initialized()) {
        frame_graph_.shutdown();
    }
    if (gs_renderer_.is_initialized()) {
        gs_renderer_.shutdown();
    }
    if (window_host_.is_initialized()) {
        window_host_.shutdown();
    }
    vulkan_initialized_ = false;
#endif

    audio_sink_.shutdown();
    hooks_.detach();
    kernel_.set_dmac_start_callbacks({});
    kernel_.set_sif_bridge_callbacks({});
    kernel_.set_sif_set_dchain_callback(nullptr, nullptr);
    kernel_.set_dispatch_opaque(nullptr);
    kernel_.detach_mmio_handlers();
    pending_sif_rend_queue_.clear();
    iop_.bind_ee_rdram(nullptr, 0u);
    iop_.bind_ee_kernel(nullptr);
    arena_.shutdown();
    dma_arena_backing_.clear();
    if (initialized_) {
        ++vu1_micro_mem_gen_;
    }
    initialized_ = false;
}

// ============================================================================
// ELF32-MIPS PT_LOAD Loader + Heap Expansion + $gp Recovery + Root Thread
// ============================================================================
ElfLoadInfo Ps2VmRuntime::load_elf_memory(const uint8_t* elf_bytes, std::size_t elf_size) {
    ElfLoadInfo info{};
    auto fail = [&](const char* msg) {
        info.ok    = false;
        info.error = msg;
        return info;
    };

    if (!initialized_ || !arena_.is_initialized()) return fail("Ps2VmRuntime not initialized");
    if (elf_bytes == nullptr || elf_size < sizeof(Elf32Ehdr)) return fail("ELF buffer too small");
    if (elf_bytes[0] != 0x7Fu || elf_bytes[1] != 'E' || elf_bytes[2] != 'L' || elf_bytes[3] != 'F') {
        return fail("Invalid ELF magic");
    }
    if (elf_bytes[4] != 1u || elf_bytes[5] != 1u) {
        return fail("Expected ELF32 little-endian image");
    }

    Elf32Ehdr eh{};
    std::memcpy(&eh, elf_bytes, sizeof(eh));
    if (eh.e_machine != 8u) return fail("ELF is not EM_MIPS (8)");
    if (eh.e_phnum == 0u || eh.e_phentsize < sizeof(Elf32Phdr)) return fail("ELF has no program headers");

    const std::size_t ph_end = static_cast<std::size_t>(eh.e_phoff) +
                               static_cast<std::size_t>(eh.e_phnum) * eh.e_phentsize;
    if (ph_end > elf_size) return fail("Truncated ELF program header table");

    uint8_t* const rdram      = arena_.rdram_ptr();
    uint8_t* const scratchpad = arena_.scratchpad_ptr();
    uint32_t min_vaddr        = 0xFFFFFFFFu;
    uint32_t max_end          = 0u;
    uint32_t segs_loaded      = 0u;
    uint32_t rdram_segs       = 0u;

    for (uint16_t i = 0u; i < eh.e_phnum; ++i) {
        Elf32Phdr ph{};
        std::memcpy(&ph, elf_bytes + eh.e_phoff + static_cast<std::size_t>(i) * eh.e_phentsize, sizeof(ph));
        if (ph.p_type != 1u || ph.p_memsz == 0u) continue; // PT_LOAD only

        if (ph.p_filesz > ph.p_memsz) {
            return fail("PT_LOAD segment filesz exceeds memsz");
        }
        if (static_cast<uint64_t>(ph.p_offset) + static_cast<uint64_t>(ph.p_filesz) > elf_size) {
            return fail("Truncated PT_LOAD segment payload");
        }

        uint32_t spr_offset = 0u;
        const ScratchpadClassify spr_class = classify_ee_scratchpad_segment(ph.p_vaddr, ph.p_memsz, spr_offset);
        if (spr_class == ScratchpadClassify::OutOfBounds) {
            return fail("PT_LOAD segment exceeds 16 KiB EE Scratchpad");
        }
        if (spr_class == ScratchpadClassify::Valid) {
            if (scratchpad == nullptr) {
                return fail("FastMemArena scratchpad unmapped");
            }
            if (ph.p_filesz > 0u) {
                std::memcpy(scratchpad + spr_offset, elf_bytes + ph.p_offset, ph.p_filesz);
            }
            if (ph.p_memsz > ph.p_filesz) {
                std::memset(scratchpad + spr_offset + ph.p_filesz, 0, ph.p_memsz - ph.p_filesz);
            }
            ++segs_loaded;
            continue;
        }

        if (!is_valid_ee_rdram(ph.p_vaddr, ph.p_memsz)) {
            return fail("PT_LOAD segment exceeds 32 MiB EE RDRAM");
        }
        const uint32_t phys = ph.p_vaddr & 0x01FFFFFFu;
        if (ph.p_filesz > 0u) {
            std::memcpy(rdram + phys, elf_bytes + ph.p_offset, ph.p_filesz);
        }
        if (ph.p_memsz > ph.p_filesz) {
            std::memset(rdram + phys + ph.p_filesz, 0, ph.p_memsz - ph.p_filesz);
        }

        min_vaddr = std::min(min_vaddr, phys);
        max_end   = std::max(max_end, phys + ph.p_memsz);
        ++segs_loaded;
        ++rdram_segs;
    }

    if (rdram_segs == 0u) return fail("ELF contains zero RDRAM PT_LOAD segments");

    const uint32_t aligned_end = (max_end + 63u) & ~63u;
    const uint32_t heap_end = (aligned_end < ps2::ee::EeKernel::kMaxGuestHeapEnd)
                                  ? kernel_.setup_heap(aligned_end, static_cast<int32_t>(ps2::ee::EeKernel::kMaxGuestHeapEnd - aligned_end))
                                  : kernel_.setup_heap(aligned_end, 0);

    // Recover $gp: explicit config override -> ElfImage .reginfo -> ElfAnalyzer
    uint32_t gp = cfg_.initial_gp;
    if (gp == 0u) {
        ps2::recomp::ElfImage img{};
        std::string img_err;
        if (img.load_from_bytes(elf_bytes, elf_size, img_err)) {
            if (img.reginfo_gp() != 0u) {
                gp = img.reginfo_gp();
            } else {
                ps2::recomp::ElfAnalysisOptions aopts{};
                aopts.enable_vtable_scan   = false;
                aopts.enable_gap_prologues = false;
                aopts.enable_sdk_matching  = false;
                const auto ares = ps2::recomp::ElfAnalyzer::analyze_image(img, aopts);
                if (ares.ok && ares.recovered_gp != 0u) {
                    gp = ares.recovered_gp;
                }
            }
        }
    }

    const uint32_t stack_sz   = static_cast<uint32_t>(std::max(cfg_.root_stack_size, 0x4000));
    const uint32_t stack_base = (cfg_.root_stack_top > stack_sz) ? (cfg_.root_stack_top - stack_sz) : 0x01FC0000u;
    (void)kernel_.setup_thread(gp, stack_base, static_cast<int32_t>(stack_sz), 0u, eh.e_entry);

    info.ok              = true;
    info.entry_pc        = eh.e_entry;
    info.initial_gp      = gp;
    info.min_vaddr       = min_vaddr;
    info.max_loaded_end  = aligned_end;
    info.heap_start      = aligned_end;
    info.heap_end        = heap_end;
    info.root_tid        = 1;
    info.segments_loaded = segs_loaded;
    ++vu1_micro_mem_gen_;
    return info;
}

ElfLoadInfo Ps2VmRuntime::load_elf_file(const std::filesystem::path& elf_path) {
    ElfLoadInfo info{};
    std::ifstream ifs(elf_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        info.error = "Unable to open ELF file: " + elf_path.string();
        return info;
    }
    const std::streampos sz = ifs.tellg();
    if (sz <= 0) {
        info.error = "Empty ELF file: " + elf_path.string();
        return info;
    }
    std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ifs.good()) {
        info.error = "Failed reading ELF file: " + elf_path.string();
        return info;
    }
    return load_elf_memory(buf.data(), buf.size());
}

// ============================================================================
// Sony SIFCmd / SIFRPC EE <-> IOP Bridge
// ============================================================================
int32_t Ps2VmRuntime::on_sif_set_dma_trampoline(void* user, ps2::ee::EeKernel&,
                                                ps2::ee::EEContext& ctx,
                                                uint32_t sdd_addr, uint32_t count, bool from_irq) {
    return static_cast<Ps2VmRuntime*>(user)->handle_sif_set_dma(ctx, sdd_addr, count, from_irq);
}

int32_t Ps2VmRuntime::on_sif_set_reg_trampoline(void* user, uint32_t reg, uint32_t val) {
    return static_cast<Ps2VmRuntime*>(user)->handle_sif_set_reg(reg, val);
}

uint32_t Ps2VmRuntime::on_sif_get_reg_trampoline(void* user, uint32_t reg) {
    return static_cast<Ps2VmRuntime*>(user)->handle_sif_get_reg(reg);
}

void Ps2VmRuntime::on_sif_set_dchain_trampoline(void* user) {
    if (user != nullptr) {
        static_cast<Ps2VmRuntime*>(user)->pump_pending_sif_rend();
    }
}

int32_t Ps2VmRuntime::handle_sif_set_reg(uint32_t reg, uint32_t val) noexcept {
    if ((reg & 0x80000000u) != 0u) {
        const uint32_t sys_idx = reg & 0x7FFFFFFFu;
        if (sys_idx < sif_sys_regs_.size()) {
            sif_sys_regs_[sys_idx] = val;
            if (sys_idx == 3u) { // Keep IOP boot-ready bits set
                sif_sys_regs_[3] |= kSifBootReadyFlags;
            }
            return 1;
        }
        return 0;
    }
    if (reg >= sif_regs_.size()) {
        return 0;
    }
    if (reg == 1u) { // SIF_REG_MAINADDR / MSCOM
        sif_regs_[1] = val;
        if (val != 0u && ee_sif_cmd_buf_addr_ == 0u) {
            ee_sif_cmd_buf_addr_ = val;
        }
    } else if (reg == 3u) { // SIF_REG_MSFLAG / MSFLG (W1S)
        sif_regs_[3] |= val;
    } else if (reg == 4u) { // SIF_REG_SMFLAG / SMFLG (W1C from EE preserving boot-ready bits)
        sif_regs_[4] = (sif_regs_[4] & ~val) | kSifBootReadyFlags;
    } else {
        sif_regs_[reg] = val;
    }
    return 1;
}

uint32_t Ps2VmRuntime::handle_sif_get_reg(uint32_t reg) const noexcept {
    if ((reg & 0x80000000u) != 0u) {
        const uint32_t sys_idx = reg & 0x7FFFFFFFu;
        if (sys_idx == 3u) {
            return sif_sys_regs_[3] | kSifBootReadyFlags;
        }
        return (sys_idx < sif_sys_regs_.size()) ? sif_sys_regs_[sys_idx] : 0u;
    }
    if (reg == 2u) {
        return (sif_regs_[2] != 0u) ? sif_regs_[2] : 0x001F0000u;
    }
    if (reg == 4u) {
        return sif_regs_[4] | kSifBootReadyFlags;
    }
    return (reg < sif_regs_.size()) ? sif_regs_[reg] : 0u;
}

int32_t Ps2VmRuntime::handle_sif_set_dma(ps2::ee::EEContext&, uint32_t sdd_addr, uint32_t count, bool) {
    uint8_t* const rdram = arena_.rdram_ptr();
    if (rdram == nullptr || count == 0u) return next_sif_dma_id_++;

    uint32_t prev_data_src  = 0u;
    uint32_t prev_data_size = 0u;

    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t desc_addr = sdd_addr + i * static_cast<uint32_t>(sizeof(ps2::ee::EeSifDmaTransfer));
        const uint8_t* desc_ptr  = ee_rdram_ptr(arena_, desc_addr, sizeof(ps2::ee::EeSifDmaTransfer));
        if (desc_ptr == nullptr) continue;

        ps2::ee::EeSifDmaTransfer xfer{};
        std::memcpy(&xfer, desc_ptr, sizeof(xfer));
        const uint8_t* src_ptr = (xfer.size > 0u) ? ee_rdram_ptr(arena_, xfer.src, xfer.size) : nullptr;
        if (src_ptr == nullptr) continue;

        // Check if this transfer carries a Sony SIF command packet (SifCmdHeader with bit31 cid)
        bool handled_as_cmd = false;
        if (xfer.size >= sizeof(SifCmdHeader)) {
            SifCmdHeader hdr{};
            std::memcpy(&hdr, src_ptr, sizeof(hdr));
            if ((hdr.cid & 0x80000000u) != 0u &&
                (hdr.cid == kSifCmdChangeSaddr || hdr.cid == kSifCmdSetSreg ||
                 hdr.cid == kSifCmdInitCmd || hdr.cid == kSifCmdBindRpc ||
                 hdr.cid == kSifCmdCallRpc)) {
                handle_sif_cmd_packet(src_ptr, xfer.size, prev_data_src, prev_data_size);
                handled_as_cmd = true;
            }
        }

        if (!handled_as_cmd) {
            // Copy EE -> IOP RAM when destination lies in 2 MiB IOP address space
            const uint32_t iop_dst = xfer.dest & 0x1FFFFFFFu;
            if (iop_dst < ps2::iop::IopCore::kRamSize &&
                static_cast<std::size_t>(iop_dst) + xfer.size <= ps2::iop::IopCore::kRamSize) {
                (void)iop_.core().write_bytes(iop_dst, src_ptr, xfer.size);
                iop_dest_to_ee_src_[iop_dst] = {xfer.src, xfer.size};
            }
            prev_data_src         = xfer.src;
            prev_data_size        = xfer.size;
            last_sif_data_ee_src_ = xfer.src;
            last_sif_data_size_   = xfer.size;
        }
    }

    return next_sif_dma_id_++;
}

void Ps2VmRuntime::pump_pending_sif_rend() {
    if (pending_sif_rend_queue_.empty() || ee_sif_cmd_buf_addr_ == 0u) return;
    if (!kernel_.has_dmac_handler(static_cast<int32_t>(ps2::ee::DmaChannelId::SIF0))) return;
    uint8_t* const cmd_buf_ptr = ee_rdram_ptr(arena_, ee_sif_cmd_buf_addr_, sizeof(SifRpcRendPkt));
    if (cmd_buf_ptr == nullptr || cmd_buf_ptr[0] != 0u) return;

    const SifRpcRendPkt pkt = pending_sif_rend_queue_.front();
    pending_sif_rend_queue_.pop_front();
    std::memcpy(cmd_buf_ptr, &pkt, sizeof(pkt));
    kernel_.raise_dmac_irq(static_cast<int32_t>(ps2::ee::DmaChannelId::SIF0));
}

void Ps2VmRuntime::deliver_sif_rend(int32_t  rec_id,
                                    uint32_t pkt_addr,
                                    int32_t  rpc_id,
                                    uint32_t client_cd_addr,
                                    uint32_t orig_cid,
                                    uint32_t server_handle,
                                    uint32_t iop_buff) {
    SifRpcRendPkt rend{};
    rend.hdr.psize_dsize = static_cast<uint32_t>(sizeof(SifRpcRendPkt));
    rend.hdr.dest        = 0u;
    rend.hdr.cid         = kSifCmdRend;
    rend.hdr.opt         = 0u;
    rend.rec_id          = rec_id;
    rend.pkt_addr        = pkt_addr;
    rend.rpc_id          = rpc_id;
    rend.client          = client_cd_addr;
    rend.cid             = orig_cid;
    rend.server          = server_handle;
    rend.buff            = iop_buff;
    rend.cbuff           = 0u;

    uint8_t* const cmd_buf_ptr = (ee_sif_cmd_buf_addr_ != 0u)
                                     ? ee_rdram_ptr(arena_, ee_sif_cmd_buf_addr_, sizeof(rend))
                                     : nullptr;
    const bool has_cmd_buf = (cmd_buf_ptr != nullptr);

    // Native Sony libsifrpc path: if EE installed a DMAC CH5 (SIF0) handler + SIF cmd buffer,
    // enqueue in FIFO order and pump only when cmd_buf[0] == 0 so unconsumed packets are never lost.
    if (has_cmd_buf && kernel_.has_dmac_handler(static_cast<int32_t>(ps2::ee::DmaChannelId::SIF0))) {
        constexpr std::size_t kMaxPendingSifRendQueue = 1024u;
        if (pending_sif_rend_queue_.size() >= kMaxPendingSifRendQueue) {
            pending_sif_rend_queue_.pop_front();
        }
        pending_sif_rend_queue_.push_back(rend);
        pump_pending_sif_rend();
        return;
    }

    if (has_cmd_buf) {
        std::memcpy(cmd_buf_ptr, &rend, sizeof(rend));
    }

    // Direct completion fallback (for clients without a guest DMAC CH5 _sceSifCmdIntrHdlr installed):
    // Update SifRpcClientData_t in EE RDRAM and signal cd->hdr.sema_id.
    if (uint8_t* const cd = (client_cd_addr != 0u) ? ee_rdram_ptr(arena_, client_cd_addr, 0x28u) : nullptr;
        cd != nullptr) {
        const uint32_t zero = 0u;
        std::memcpy(cd + 0x00u, &zero, 4u); // cd->hdr.pkt_addr = nullptr (completed)
        if (orig_cid == kSifCmdBindRpc) {
            std::memcpy(cd + 0x14u, &iop_buff, 4u);      // cd->buff
            std::memcpy(cd + 0x24u, &server_handle, 4u); // cd->server
        }
        int32_t sema_id = 0;
        std::memcpy(&sema_id, cd + 0x08u, 4u);           // cd->hdr.sema_id
        if (sema_id > 0) {
            (void)kernel_.signal_sema(sema_id, true);
        }
    }
}

int32_t Ps2VmRuntime::handle_loadfile_rpc(uint32_t rpc_func_no,
                                          uint32_t ee_send_addr,
                                          uint32_t send_size,
                                          uint32_t ee_recv_addr,
                                          uint32_t recv_size) {
    uint8_t* const rdram = arena_.rdram_ptr();
    auto write_reply = [&](int32_t mod_id, int32_t mod_res) {
        const uint32_t write_len = std::min<uint32_t>(recv_size, 8u);
        if (ee_recv_addr != 0u && write_len > 0u) {
            if (uint8_t* dst = ee_rdram_ptr(arena_, ee_recv_addr, write_len); dst != nullptr) {
                if (recv_size >= 4u) std::memcpy(dst + 0u, &mod_id, 4u);
                if (recv_size >= 8u) std::memcpy(dst + 4u, &mod_res, 4u);
            }
        }
    };

    // LF_F_GET_VERSION (0xFF): return Sony wildcard "...." so all SDK 2.x LoadFile version checks pass.
    if (rpc_func_no == 0xFFu) {
        constexpr uint32_t kWildcardVer = 0x2E2E2E2Eu; // "...."
        if (ee_recv_addr != 0u && recv_size >= 4u) {
            if (uint8_t* dst = ee_rdram_ptr(arena_, ee_recv_addr, 4u); dst != nullptr) {
                std::memcpy(dst, &kWildcardVer, 4u);
            }
        }
        return 0;
    }

    // LF_F_MOD_LOAD (0) / LF_F_MOD_LOAD_FILE (0)
    if (rpc_func_no == 0u) {
        const uint8_t* const sbuf = (ee_send_addr != 0u && send_size >= 4u)
                                        ? ee_rdram_ptr(arena_, ee_send_addr, send_size)
                                        : nullptr;
        if (sbuf == nullptr) {
            write_reply(-1, -1);
            return -1;
        }
        std::string path{};
        std::vector<std::string> args{};

        // Official Sony _lf_module_load_arg layout: +0=arg_len, +4=result, +8=path[252], +260=args[252]
        if (send_size >= 16u && is_printable_path_hint(sbuf + 8u, std::min<std::size_t>(send_size - 8u, 252u))) {
            const uint32_t arg_len = rd32_le(sbuf + 0u);
            path = read_ee_cstr(rdram, ee_send_addr + 8u, std::min<std::size_t>(send_size - 8u, 252u));
            if (arg_len > 0u && send_size > 260u) {
                const std::size_t avail = std::min<std::size_t>(arg_len, send_size - 260u);
                std::size_t pos = 0u;
                while (pos < avail) {
                    const char* aptr = reinterpret_cast<const char*>(sbuf + 260u + pos);
                    std::size_t alen = 0u;
                    while (pos + alen < avail && aptr[alen] != '\0') ++alen;
                    if (alen > 0u) args.emplace_back(aptr, alen);
                    pos += alen + 1u;
                }
            }
        } else {
            path = read_ee_cstr(rdram, ee_send_addr, std::min<std::size_t>(send_size, 256u));
        }

        // Standard Sony BIOS/SDK drivers (SIO2MAN, PADMAN, MCMAN, MCSERV, LIBSD, etc.) are satisfied by Fast-HLE.
        const std::string stem = extract_irx_module_stem_upper(path);
        if (ps2::iop::IrxLoader::is_standard_bios_hle_module(stem)) {
            const int32_t mod_id = static_cast<int32_t>(iop_.loaded_modules().size() + 1u);
            write_reply(mod_id, 0);
            return mod_id;
        }

        ps2::iop::CdFileEntry entry{};
        if (!iop_.cdvd().search_file(path, entry) || entry.size == 0u) {
            write_reply(-1, -1);
            return -1;
        }
        const uint32_t secs = (entry.size + ps2::iop::CdvdVfs::kSectorUserBytes - 1u) / ps2::iop::CdvdVfs::kSectorUserBytes;
        std::vector<uint8_t> raw(static_cast<std::size_t>(secs) * ps2::iop::CdvdVfs::kSectorUserBytes, 0u);
        if (!iop_.cdvd().read_sectors(entry.lba, secs, raw.data())) {
            write_reply(-1, -1);
            return -1;
        }
        raw.resize(entry.size);

        const ps2::iop::IrxLoadResult irx = iop_.load_irx_memory(raw.data(), raw.size(), args, true);
        if (!irx.ok) {
            write_reply(-1, -1);
            return -1;
        }
        // Pump spawned IOP threads (e.g., custom .IRX RPC server worker calling sceSifRegisterRpc)
        iop_.step_threads(65536u, 8u);
        const int32_t mod_id = static_cast<int32_t>(std::max<std::size_t>(iop_.loaded_modules().size(), 1u));
        write_reply(mod_id, irx.module.start_return_code);
        return mod_id;
    }

    // LF_F_MOD_LOAD_BUFFER (6 / 3)
    if (rpc_func_no == 6u || rpc_func_no == 3u) {
        const uint8_t* const sbuf = (ee_send_addr != 0u && send_size >= 8u)
                                        ? ee_rdram_ptr(arena_, ee_send_addr, std::min<uint32_t>(send_size, 12u))
                                        : nullptr;
        if (sbuf == nullptr) {
            write_reply(-1, -1);
            return -1;
        }
        const uint32_t buf_addr = rd32_le(sbuf);
        const uint32_t buf_size = (send_size >= 12u) ? rd32_le(sbuf + 8u) : 0u;
        const uint32_t iop_phys = buf_addr & 0x1FFFFFFFu;
        if (iop_phys < ps2::iop::IopCore::kRamSize) {
            const std::size_t sz = (buf_size > 0u)
                                       ? std::min<std::size_t>(buf_size, ps2::iop::IopCore::kRamSize - iop_phys)
                                       : (ps2::iop::IopCore::kRamSize - iop_phys);
            const auto irx = iop_.load_irx_memory(iop_.core().ram() + iop_phys, sz, {}, true);
            if (irx.ok) {
                iop_.step_threads(65536u, 8u);
                const int32_t mod_id = static_cast<int32_t>(std::max<std::size_t>(iop_.loaded_modules().size(), 1u));
                write_reply(mod_id, irx.module.start_return_code);
                return mod_id;
            }
        }
        write_reply(-1, -1);
        return -1;
    }

    // LF_F_STOP_MOD / LF_F_UNLOAD_MOD / LF_F_SEARCH_MOD_BY_NAME
    write_reply(0, 0);
    return 0;
}

void Ps2VmRuntime::handle_sif_cmd_packet(const uint8_t* pkt_data,
                                         std::size_t    pkt_size,
                                         uint32_t       prev_ee_src,
                                         uint32_t       prev_size) {
    if (pkt_data == nullptr || pkt_size < sizeof(SifCmdHeader)) return;
    SifCmdHeader hdr{};
    std::memcpy(&hdr, pkt_data, sizeof(hdr));

    switch (hdr.cid) {
        case kSifCmdChangeSaddr:
        case kSifCmdInitCmd: {
            if (pkt_size >= 20u) {
                const uint32_t new_addr = rd32_le(pkt_data + 16u);
                if (new_addr != 0u) {
                    ee_sif_cmd_buf_addr_ = new_addr;
                    sif_regs_[1]         = new_addr;
                    if (!pending_sif_rend_queue_.empty()) {
                        pump_pending_sif_rend();
                    }
                }
            }
            break;
        }
        case kSifCmdSetSreg: {
            if (pkt_size >= 24u) {
                const uint32_t idx = rd32_le(pkt_data + 16u);
                const uint32_t val = rd32_le(pkt_data + 20u);
                (void)handle_sif_set_reg(idx, val);
            }
            break;
        }
        case kSifCmdBindRpc: {
            if (pkt_size < 0x24u) break;
            const int32_t  rec_id    = static_cast<int32_t>(rd32_le(pkt_data + 0x10u));
            const uint32_t pkt_addr  = rd32_le(pkt_data + 0x14u);
            const int32_t  rpc_id    = static_cast<int32_t>(rd32_le(pkt_data + 0x18u));
            const uint32_t client_cd = rd32_le(pkt_data + 0x1Cu);
            const uint32_t sid       = rd32_le(pkt_data + 0x20u);

            const auto* guest_srv = iop_.core().find_registered_rpc(sid);
            if (guest_srv == nullptr && !is_builtin_sony_sid(sid) && iop_.core().has_runnable_threads()) {
                iop_.step_threads(65536u, 8u);
                guest_srv = iop_.core().find_registered_rpc(sid);
            }
            const bool  known     = (guest_srv != nullptr) || is_builtin_sony_sid(sid);

            uint32_t server_handle = 0u;
            uint32_t iop_buff      = ps2::iop::IopSubsystem::kRpcScratchBufAddr;
            if (known) {
                server_handle = (sid | 0x40000000u);
                if (server_handle == 0u) server_handle = 0x40000001u;
                if (guest_srv != nullptr && guest_srv->buf_addr != 0u) {
                    iop_buff = guest_srv->buf_addr;
                }
                bound_server_to_sid_[server_handle] = sid;
                if (client_cd != 0u) {
                    bound_client_to_sid_[client_cd & 0x01FFFFFFu] = sid;
                }
            }

            deliver_sif_rend(rec_id, pkt_addr, rpc_id, client_cd, kSifCmdBindRpc, server_handle, iop_buff);
            break;
        }
        case kSifCmdCallRpc: {
            if (pkt_size < 0x38u) break;
            const int32_t  rec_id     = static_cast<int32_t>(rd32_le(pkt_data + 0x10u));
            const uint32_t pkt_addr   = rd32_le(pkt_data + 0x14u);
            const int32_t  rpc_id     = static_cast<int32_t>(rd32_le(pkt_data + 0x18u));
            const uint32_t client_cd  = rd32_le(pkt_data + 0x1Cu);
            const uint32_t rpc_number = rd32_le(pkt_data + 0x20u);
            const uint32_t send_size  = rd32_le(pkt_data + 0x24u);
            const uint32_t recv_addr  = rd32_le(pkt_data + 0x28u);
            const uint32_t recv_size  = rd32_le(pkt_data + 0x2Cu);
            const uint32_t server_h   = rd32_le(pkt_data + 0x34u);

            uint32_t sid = 0u;
            if (auto it = bound_server_to_sid_.find(server_h); it != bound_server_to_sid_.end()) {
                sid = it->second;
            } else if (auto cit = bound_client_to_sid_.find(client_cd & 0x01FFFFFFu);
                       cit != bound_client_to_sid_.end()) {
                sid = cit->second;
            } else if (const uint8_t* cd_ptr = (client_cd != 0u) ? ee_rdram_ptr(arena_, client_cd, 0x28u) : nullptr;
                       cd_ptr != nullptr) {
                const uint32_t cd_srv = rd32_le(cd_ptr + 0x24u);
                if (auto sit = bound_server_to_sid_.find(cd_srv); sit != bound_server_to_sid_.end()) {
                    sid = sit->second;
                }
            }

            // Locate EE send buffer (batched transfer 0, separate transfer to hdr.dest, or direct EE addr)
            uint32_t ee_send_addr = 0u;
            if (send_size > 0u) {
                if (prev_ee_src != 0u && prev_size >= send_size) {
                    ee_send_addr = prev_ee_src;
                } else if (hdr.dest != 0u) {
                    const uint32_t iop_key = hdr.dest & 0x1FFFFFFFu;
                    if (auto dit = iop_dest_to_ee_src_.find(iop_key); dit != iop_dest_to_ee_src_.end()) {
                        ee_send_addr = dit->second.first;
                    } else if (is_valid_ee_rdram(hdr.dest, send_size)) {
                        ee_send_addr = hdr.dest;
                    }
                }
                if (ee_send_addr == 0u && last_sif_data_ee_src_ != 0u && last_sif_data_size_ >= send_size) {
                    ee_send_addr = last_sif_data_ee_src_;
                }
            }

            ++frame_sif_rpcs_;

            if (sid == kSifSidLoadFile) {
                (void)handle_loadfile_rpc(rpc_number, ee_send_addr, send_size, recv_addr, recv_size);
            } else if (sid == kSifSidIopHeap) {
                uint32_t reply = 0u;
                if (rpc_number == 1u) {
                    if (const uint8_t* sp = (ee_send_addr != 0u) ? ee_rdram_ptr(arena_, ee_send_addr, 4u) : nullptr;
                        sp != nullptr) {
                        const uint32_t req_sz = rd32_le(sp);
                        reply = iop_.core().alloc_sys_memory(0, req_sz, 0u);
                    }
                } else if (rpc_number == 2u) {
                    if (const uint8_t* sp = (ee_send_addr != 0u) ? ee_rdram_ptr(arena_, ee_send_addr, 4u) : nullptr;
                        sp != nullptr) {
                        const uint32_t ptr = rd32_le(sp);
                        (void)iop_.core().free_sys_memory(ptr);
                        reply = 0u;
                    }
                }
                if (recv_addr != 0u && recv_size >= 4u) {
                    if (uint8_t* rp = ee_rdram_ptr(arena_, recv_addr, 4u); rp != nullptr) {
                        std::memcpy(rp, &reply, 4u);
                    }
                }
            } else if (sid == kSifSidCdvdDiskRdy) {
                const uint32_t ready = 2u; // SCECdComplete
                if (recv_addr != 0u && recv_size >= 4u) {
                    if (uint8_t* rp = ee_rdram_ptr(arena_, recv_addr, 4u); rp != nullptr) {
                        std::memcpy(rp, &ready, 4u);
                    }
                }
            } else {
                // Route guest .IRX servers and Sony Fast-HLE services (CDVD/PadMan/McServ/LibSd)
                uint32_t canonical_sid = sid;
                if (sid == kSifSidPadManAlt1 || sid == kSifSidPadManAlt2 ||
                    sid == kSifSidPadManEx0 || sid == kSifSidPadManEx1) {
                    canonical_sid = kSifSidPadMan;
                }

                ps2::iop::SifRpcRequest req{};
                req.request_id   = frame_sif_rpcs_;
                req.service_id   = canonical_sid;
                req.rpc_func_no  = rpc_number;
                req.ee_send_addr = (ee_send_addr != 0u) ? (ee_send_addr & 0x01FFFFFFu) : 0u;
                req.send_size    = send_size;
                req.ee_recv_addr = (recv_addr != 0u) ? (recv_addr & 0x01FFFFFFu) : 0u;
                req.recv_size    = recv_size;
                (void)iop_.dispatch_sif_rpc(req);
            }

            deliver_sif_rend(rec_id, pkt_addr, rpc_id, client_cd, kSifCmdCallRpc, server_h, 0u);
            break;
        }
        default:
            break;
    }
}

// ============================================================================
// EE DMAC -> VIF1 / VU1 / GIF / SIF1 / SPR Pipeline
// ============================================================================
bool Ps2VmRuntime::on_ee_dmac_start(void* user, ps2::ee::EeKernel&,
                                    ps2::ee::DmaChannelId ch, ps2::ee::DmaChannelRegs& regs) {
    return static_cast<Ps2VmRuntime*>(user)->handle_ee_dmac_start(ch, regs);
}

bool Ps2VmRuntime::handle_ee_dmac_start(ps2::ee::DmaChannelId ch, ps2::ee::DmaChannelRegs& regs) {
    ps2::ee::EEContext fallback_ctx{};
    ps2::ee::EEContext* ctx_ptr = kernel_.current_context();
    if (ctx_ptr == nullptr) {
        fallback_ctx.init(arena_.rdram_ptr(), ps2::ee::kFastMemRdramBytes);
        fallback_ctx.bind_fastmem(arena_.base());
        fallback_ctx.mfifo.d_ctrl  = kernel_.dmac_ctrl();
        fallback_ctx.mfifo.d_rbsr  = kernel_.dmac_rbsr();
        fallback_ctx.mfifo.d_rbor  = kernel_.dmac_rbor();
        fallback_ctx.mfifo.d_stadr = kernel_.dmac_stadr();
        ctx_ptr = &fallback_ctx;
    }
    ps2::ee::EEContext& ctx = *ctx_ptr;

    const uint32_t mfd        = (kernel_.dmac_ctrl() >> 2u) & 0x3u;
    const uint32_t scoped_tag = ctx.current_recomp_draw_tag;
    const auto resolve_tag    = [scoped_tag](uint32_t dma_tag) noexcept -> uint32_t {
        return (dma_tag != 0u) ? dma_tag : scoped_tag;
    };

    switch (ch) {
        case ps2::ee::DmaChannelId::VIF1: {
            const bool mfifo_en = (mfd == 2u) && (ctx.mfifo.d_rbsr != 0u);
            const auto xfer = ps2::ee::walk_dma_transfer(ctx, ch, regs, dma_frame_arena_, mfifo_en);
            if (xfer.status == ps2::ee::DmaWalkStatus::Ok && xfer.payload_ptr != nullptr && xfer.payload_bytes > 0u) {
                active_vif_draw_tag_ = resolve_tag(xfer.recomp_draw_tag);
                ps2::vif1::Vif1StreamCallbacks vcb{};
                vcb.user      = this;
                vcb.on_mpg    = &Ps2VmRuntime::on_vif1_mpg;
                vcb.on_mscal  = &Ps2VmRuntime::on_vif1_mscal;
                vcb.on_direct = &Ps2VmRuntime::on_vif1_direct;
                if (cfg_.postfx.auto_vu1_light_probe) {
                    vcb.on_unpack = &Ps2VmRuntime::on_vif1_unpack;
                }
                ps2::vif1::execute_vif1_stream(
                    vif1_state_,
                    reinterpret_cast<__m128i*>(vu1_ctx_.vu_mem_ptr()),
                    vu1_ctx_.shadow_mask.data(),
                    xfer.payload_ptr,
                    xfer.payload_bytes,
                    vcb);
            }
            return true;
        }
        case ps2::ee::DmaChannelId::GIF: {
            const bool mfifo_en = (mfd == 3u) && (ctx.mfifo.d_rbsr != 0u);
            const auto xfer = ps2::ee::walk_dma_transfer(ctx, ch, regs, dma_frame_arena_, mfifo_en);
            if (xfer.status == ps2::ee::DmaWalkStatus::Ok && xfer.payload_ptr != nullptr && xfer.payload_bytes > 0u) {
                process_gif_packet(xfer.payload_ptr, xfer.payload_bytes, resolve_tag(xfer.recomp_draw_tag));
            }
            return true;
        }
        case ps2::ee::DmaChannelId::SIF0:
            // Guest SDK arming SIF0 (D5_CHCR STR=1) must pump any queued completion without raising a spurious empty IRQ.
            pump_pending_sif_rend();
            return false;
        case ps2::ee::DmaChannelId::SIF1: {
            const auto xfer = ps2::ee::walk_dma_transfer(ctx, ch, regs, dma_frame_arena_, false);
            if (xfer.status == ps2::ee::DmaWalkStatus::Ok && xfer.payload_ptr != nullptr && xfer.payload_bytes >= 16u) {
                handle_sif_cmd_packet(xfer.payload_ptr, xfer.payload_bytes, 0u, 0u);
            }
            return true;
        }
        case ps2::ee::DmaChannelId::fromSPR: {
            if ((mfd == 2u || mfd == 3u) && ctx.mfifo.d_rbsr != 0u) {
                (void)ps2::ee::execute_from_spr_mfifo_write(ctx, regs);
            } else {
                const uint32_t qwc   = (regs.qwc == 0u) ? 0x10000u : (regs.qwc & 0xFFFFu);
                const uint32_t bytes = qwc * 16u;
                const uint8_t* src   = ctx.translate_read_ptr(regs.sadr, true, bytes);
                uint8_t*       dst   = ctx.translate_write_ptr(regs.madr, false, bytes);
                if (src != nullptr && dst != nullptr) {
                    std::memcpy(dst, src, bytes);
                    regs.madr += bytes;
                    regs.sadr = (regs.sadr + bytes) & ps2::ee::kScratchpadMask;
                }
            }
            return true;
        }
        case ps2::ee::DmaChannelId::toSPR: {
            const uint32_t qwc   = (regs.qwc == 0u) ? 0x10000u : (regs.qwc & 0xFFFFu);
            const uint32_t bytes = qwc * 16u;
            const uint8_t* src   = ctx.translate_read_ptr(regs.madr, false, bytes);
            uint8_t*       dst   = ctx.translate_write_ptr(regs.sadr, true, bytes);
            if (src != nullptr && dst != nullptr) {
                std::memcpy(dst, src, bytes);
                regs.madr += bytes;
                regs.sadr = (regs.sadr + bytes) & ps2::ee::kScratchpadMask;
            }
            return true;
        }
        default:
            return true;
    }
}

void Ps2VmRuntime::on_vif1_mpg(void* user, uint16_t dst_pc, const uint64_t* code64, uint32_t count) {
    if (user == nullptr || code64 == nullptr || count == 0u) return;
    auto* self = static_cast<Ps2VmRuntime*>(user);
    for (uint32_t i = 0u; i < count; ++i) {
        self->vu1_ctx_.micro_mem[(dst_pc + i) & 0x7FFu] = code64[i];
    }
    ++self->vu1_micro_mem_gen_;
}

void Ps2VmRuntime::on_vif1_unpack(void*          user,
                                  uint32_t       vifcode,
                                  uint16_t       dst_addr,
                                  uint32_t       num_qw,
                                  const __m128i* vu_mem_qwords) {
    if (user == nullptr || vu_mem_qwords == nullptr) return;
    auto* self = static_cast<Ps2VmRuntime*>(user);
    self->vu1_scene_probe_.inspect_vif1_unpack(vifcode, dst_addr, num_qw, vu_mem_qwords);
}

void Ps2VmRuntime::on_vif1_mscal(void* user, uint16_t entry_pc, bool is_mscnt, uint16_t vu_top, uint16_t vu_itop) {
    if (user == nullptr) return;
    auto* self = static_cast<Ps2VmRuntime*>(user);
    self->vu1_ctx_.top  = vu_top;
    self->vu1_ctx_.itop = vu_itop;
    self->last_xgkick_addrs_.clear();
    ++self->frame_vu1_kicks_;

    if (self->vu1_kick_cb_ && self->vu1_kick_cb_(*self, entry_pc, is_mscnt, vu_top, vu_itop)) {
        return;
    }
    (void)self->vu1_jit_.execute_or_compile_with_generation(
        self->vu1_ctx_, self->vu1_ctx_.micro_mem.data(), entry_pc, self->vu1_micro_mem_gen_);
}

void Ps2VmRuntime::on_vif1_direct(void* user, const uint8_t* gif_data, uint32_t byte_len, bool) {
    if (user == nullptr || gif_data == nullptr || byte_len == 0u) return;
    auto* self = static_cast<Ps2VmRuntime*>(user);
    self->process_gif_packet(gif_data, byte_len, self->active_vif_draw_tag_);
}

void Ps2VmRuntime::on_vu1_xgkick(void* user, const ps2::vu1::VU1Context& ctx, uint16_t kick_addr) {
    if (user == nullptr) return;
    auto* self = static_cast<Ps2VmRuntime*>(user);
    self->last_xgkick_addrs_.push_back(kick_addr);
    const auto parsed = ps2::vu1::parse_xgkick_stream(ctx, kick_addr);
    self->process_xgkick_packet(parsed, self->active_vif_draw_tag_);
}

// ============================================================================
// GS Register Handling, VRAM Streaming & Complete GIF Primitive Executor
// ============================================================================
void Ps2VmRuntime::handle_gs_reg_write(uint8_t reg_addr, uint64_t val) {
    if (reg_addr == 0x00u) { // PRIM resets vertex assembly queue on GS hardware
        prim_q_count_ = 0u;
        strip_parity_ = 0u;
    }
    if (reg_addr == 0x54u) { // HWREG (8 bytes direct into VRAM image staging)
        const std::size_t old_sz = image_accum_.size();
        image_accum_.resize(old_sz + 8u);
        std::memcpy(image_accum_.data() + old_sz, &val, 8u);
        if (gs_regs_.trxdir == 0u && image_expected_bytes_ > 0u && image_accum_.size() >= image_expected_bytes_) {
            flush_vram_image_upload();
        }
        return;
    }

    gs_regs_.write_reg(reg_addr, val);

    if (reg_addr == 0x60u) { // SIGNAL -> update SIGLBLID.ID & assert GS_CSR.SIGNAL (bit 0)
        auto& gsp          = arena_.mmio().gs_priv();
        const uint32_t id  = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
        const uint32_t msk = static_cast<uint32_t>(val >> 32u);
        const uint32_t cur = static_cast<uint32_t>(gsp.siglblid & 0xFFFFFFFFULL);
        const uint32_t nxt = (cur & ~msk) | (id & msk);
        gsp.siglblid       = (gsp.siglblid & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(nxt);
        gsp.csr           |= (1ULL << 0u);
        if ((gsp.imr & (1ULL << 8u)) == 0u) {
            kernel_.raise_intc(ps2::ee::INTC_GS);
        }
        return;
    }
    if (reg_addr == 0x61u) { // FINISH -> assert GS_CSR.FINISH (bit 1)
        auto& gsp = arena_.mmio().gs_priv();
        gsp.csr  |= (1ULL << 1u);
        if ((gsp.imr & (1ULL << 9u)) == 0u) {
            kernel_.raise_intc(ps2::ee::INTC_GS);
        }
        return;
    }
    if (reg_addr == 0x62u) { // LABEL -> update SIGLBLID.LBLID (upper 32 bits)
        auto& gsp          = arena_.mmio().gs_priv();
        const uint32_t id  = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
        const uint32_t msk = static_cast<uint32_t>(val >> 32u);
        const uint32_t cur = static_cast<uint32_t>(gsp.siglblid >> 32u);
        const uint32_t nxt = (cur & ~msk) | (id & msk);
        gsp.siglblid       = (gsp.siglblid & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(nxt) << 32u);
        return;
    }

    if (reg_addr == 0x53u) { // TRXDIR
        if (gs_regs_.trxdir == 0u) { // Host -> Local
            image_accum_.clear();
            image_expected_bytes_    = compute_vram_transfer_bytes(gs_regs_.rrw, gs_regs_.rrh, gs_regs_.dpsm);
            gif_img_remaining_bytes_ = 0u;
        } else if (gs_regs_.trxdir == 2u) { // Local -> Local
#if PS2_HAS_VULKAN_HEADERS
            if (vulkan_initialized_) {
                const uint32_t sbw = std::max<uint32_t>(gs_regs_.sbw, 1u);
                const uint32_t dbw = std::max<uint32_t>(gs_regs_.dbw, 1u);
                (void)gs_renderer_.copy_vram_local_to_local(
                    gs_regs_.sbp, sbw, gs_regs_.spsm, gs_regs_.ssax, gs_regs_.ssay,
                    gs_regs_.dbp, dbw, gs_regs_.dpsm, gs_regs_.dsax, gs_regs_.dsay,
                    gs_regs_.rrw, gs_regs_.rrh);
            }
#endif
        }
    }
}

void Ps2VmRuntime::flush_vram_image_upload() {
    if (image_accum_.empty() || gs_regs_.rrw == 0u || gs_regs_.rrh == 0u) {
        image_accum_.clear();
        image_expected_bytes_    = 0u;
        gif_img_remaining_bytes_ = 0u;
        gs_regs_.trxdir          = 3u;
        return;
    }
    const std::size_t send_bytes = (image_expected_bytes_ > 0u)
                                       ? std::min(image_accum_.size(), image_expected_bytes_)
                                       : image_accum_.size();
#if PS2_HAS_VULKAN_HEADERS
    if (vulkan_initialized_) {
        const uint32_t dbw = std::max<uint32_t>(gs_regs_.dbw, 1u);
        (void)gs_renderer_.upload_vram_swizzled(
            gs_regs_.dbp, dbw, gs_regs_.dpsm,
            gs_regs_.dsax, gs_regs_.dsay, gs_regs_.rrw, gs_regs_.rrh,
            image_accum_.data(), send_bytes);
    }
#else
    (void)send_bytes;
#endif
    ++frame_uploads_;
    image_accum_.clear();
    image_expected_bytes_    = 0u;
    gif_img_remaining_bytes_ = 0u;
    gs_regs_.trxdir          = 3u;
}

void Ps2VmRuntime::on_lazy_ui_overlay_draw(void* user) {
    if (user != nullptr) {
        static_cast<Ps2VmRuntime*>(user)->ensure_target_selected(true);
    }
}

void Ps2VmRuntime::ensure_target_selected(bool is_ui) {
#if PS2_HAS_VULKAN_HEADERS
    if (!vulkan_initialized_) return;
    if (is_ui) {
        const uint32_t ui_w   = std::clamp(cfg_.fb_width > 0u ? cfg_.fb_width : 640u, 64u, 1024u);
        const uint32_t ui_h   = std::clamp(cfg_.fb_height > 0u ? cfg_.fb_height : 448u, 64u, 1024u);
        const uint32_t ui_fbw = std::max<uint32_t>((ui_w + 63u) / 64u, 1u);
        (void)gs_renderer_.select_framebuffer(kUiVirtualFbp, ui_fbw, 0x00u, kUiVirtualZbp, ui_w, ui_h, 0x31u);
        if (!ui_fb_cleared_this_frame_) {
            (void)gs_renderer_.clear_active_framebuffer(0x00000000u); // Never call begin_batch() after clear!
            ui_fb_cleared_this_frame_ = true;
        }
        ui_fb_touched_this_frame_ = true;
        target_is_ui_             = true;
    } else {
        const uint8_t  c   = gs_regs_.active_ctx & 1u;
        const uint32_t fbp = gs_regs_.fb_base_block[c];
        const uint32_t fbw = std::max<uint32_t>(gs_regs_.fb_width_64px[c], 1u);
        const uint32_t psm = gs_regs_.fb_psm[c];
        const uint32_t zbp = gs_regs_.zb_base_block[c];
        const uint32_t zpm = gs_regs_.zb_psm[c];

        const uint32_t sc_x1 = (gs_regs_.ctx[c].clamp_region[2] >> 16u) & 0x7FFu;
        const uint32_t sc_y1 = (gs_regs_.ctx[c].clamp_region[3] >> 16u) & 0x7FFu;
        const uint32_t w1    = std::clamp((sc_x1 >= 63u) ? (sc_x1 + 1u) : std::max<uint32_t>(last_world_w_, fbw * 64u), 64u, 1024u);
        const uint32_t h1    = std::clamp((sc_y1 >= 63u) ? (sc_y1 + 1u) : last_world_h_, 64u, 1024u);

        (void)gs_renderer_.select_framebuffer(fbp, fbw, psm, zbp, w1, h1, zpm);
        last_world_fbp_   = fbp;
        last_world_fbw_   = fbw;
        last_world_psm_   = psm;
        last_world_w_     = w1;
        last_world_h_     = h1;
        world_fb_touched_ = true;
        target_is_ui_     = false;
    }
#else
    (void)is_ui;
#endif
}

void Ps2VmRuntime::emit_assembled_primitive(uint32_t draw_tag) {
    if (draw_tag == static_cast<uint32_t>(ps2::gif::RecompDrawTag::Skip_Replaced_By_HLE)) {
        return;
    }
    const bool is_ui = (draw_tag == static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D));
    ensure_target_selected(is_ui);

    const uint8_t c = gs_regs_.active_ctx & 1u;
    ps2::gs_vk::GsContextRegs regs = gs_regs_.ctx[c];
    const float xyoff_x = gs_regs_.xyoffset[c][0];
    const float xyoff_y = gs_regs_.xyoffset[c][1];

    uint32_t tex_id = 0u;
    uint32_t tex_w  = std::max<uint32_t>(gs_regs_.tex_w[c], 1u);
    uint32_t tex_h  = std::max<uint32_t>(gs_regs_.tex_h[c], 1u);

#if PS2_HAS_VULKAN_HEADERS
    if (vulkan_initialized_ && regs.tme) {
        const uint32_t tbw = std::max<uint32_t>(gs_regs_.tex_tbw[c], 1u);
        const uint32_t tex_aem_ta =
            static_cast<uint32_t>(gs_regs_.texa_ta0) |
            (static_cast<uint32_t>(gs_regs_.texa_ta1) << 8u) |
            (gs_regs_.texa_aem ? (1u << 16u) : 0u);
        bool is_rtt = false;
        tex_id = gs_renderer_.resolve_texture(
            gs_regs_.tex_tbp0[c], tbw, gs_regs_.tex_psm[c],
            gs_regs_.tex_cbp[c], gs_regs_.tex_cpsm[c], gs_regs_.tex_csm[c], gs_regs_.tex_csa[c],
            tex_aem_ta, tex_w, tex_h, is_rtt);
    }
#endif

    // Ensure untextured UI_2D primitives map PS2 opaque alpha (0x80) cleanly to UNORM 0xFF for VkFrameGraph ui_compose
    auto adjust_ui_vtx = [&](ps2::gs_vk::GsVertexHighRes v) noexcept -> ps2::gs_vk::GsVertexHighRes {
        if (is_ui && !regs.tme) {
            const uint32_t raw_a = (v.rgba >> 24u) & 0xFFu;
            const uint32_t out_a = (raw_a >= 0x80u) ? 0xFFu : std::min<uint32_t>((raw_a * 255u + 64u) / 128u, 255u);
            v.rgba = (v.rgba & 0x00FFFFFFu) | (out_a << 24u);
        }
        return v;
    };

    if (is_ui && !regs.tme && regs.abe_enabled &&
        regs.alpha_a == 0u && regs.alpha_b == 1u && regs.alpha_c == 0u && regs.alpha_d == 1u) {
        const uint32_t ref_a = (prim_q_[prim_q_count_ - 1u].rgba >> 24u) & 0xFFu;
        regs.alpha_c   = 2u; // FIX alpha factor keeps Hardware Fast-ROP active & preserves out_color.a
        regs.alpha_fix = static_cast<uint8_t>(std::min<uint32_t>(ref_a, 0x80u));
    }

    auto submit_tri = [&](const ps2::gs_vk::GsVertexHighRes& a,
                          const ps2::gs_vk::GsVertexHighRes& b,
                          const ps2::gs_vk::GsVertexHighRes& d) {
#if PS2_HAS_VULKAN_HEADERS
        if (vulkan_initialized_) {
            gs_renderer_.submit_triangle(regs, adjust_ui_vtx(a), adjust_ui_vtx(b), adjust_ui_vtx(d),
                                         xyoff_x, xyoff_y, tex_id, 0u, draw_tag, tex_w, tex_h);
        }
#else
        (void)a; (void)b; (void)d;
#endif
        ++frame_prims_;
        if (is_ui) ++frame_ui_prims_;
    };

    auto submit_spr = [&](const ps2::gs_vk::GsVertexHighRes& a,
                          const ps2::gs_vk::GsVertexHighRes& b) {
#if PS2_HAS_VULKAN_HEADERS
        if (vulkan_initialized_) {
            gs_renderer_.submit_sprite(regs, adjust_ui_vtx(a), adjust_ui_vtx(b),
                                       xyoff_x, xyoff_y, tex_id, 0u, draw_tag, tex_w, tex_h);
        }
#else
        (void)a; (void)b;
#endif
        ++frame_prims_;
        if (is_ui) ++frame_ui_prims_;
    };

    auto submit_line = [&](const ps2::gs_vk::GsVertexHighRes& a,
                           const ps2::gs_vk::GsVertexHighRes& b) {
        const float dx  = b.pos_xy[0] - a.pos_xy[0];
        const float dy  = b.pos_xy[1] - a.pos_xy[1];
        const float len = std::sqrt(dx * dx + dy * dy);
        const float nx  = (len > 1e-4f) ? (-dy / len * 0.5f) : 0.5f;
        const float ny  = (len > 1e-4f) ? (dx / len * 0.5f) : 0.0f;
        ps2::gs_vk::GsVertexHighRes a0 = a, a1 = a, b0 = b, b1 = b;
        a0.pos_xy[0] -= nx; a0.pos_xy[1] -= ny;
        a1.pos_xy[0] += nx; a1.pos_xy[1] += ny;
        b0.pos_xy[0] -= nx; b0.pos_xy[1] -= ny;
        b1.pos_xy[0] += nx; b1.pos_xy[1] += ny;
        submit_tri(a0, b0, a1);
        submit_tri(a1, b0, b1);
    };

    switch (gs_regs_.prim_type & 7u) {
        case 0u: { // Point -> 1x1 Sprite
            ps2::gs_vk::GsVertexHighRes v0 = prim_q_[0];
            ps2::gs_vk::GsVertexHighRes v1 = prim_q_[0];
            v1.pos_xy[0] += 1.0f;
            v1.pos_xy[1] += 1.0f;
            submit_spr(v0, v1);
            break;
        }
        case 1u: // Line
        case 2u: // LineStrip
            submit_line(prim_q_[0], prim_q_[1]);
            break;
        case 3u: // Triangle
        case 5u: // TriangleFan
            submit_tri(prim_q_[0], prim_q_[1], prim_q_[2]);
            break;
        case 4u: // TriangleStrip
            if ((strip_parity_ & 1u) == 0u) {
                submit_tri(prim_q_[0], prim_q_[1], prim_q_[2]);
            } else {
                submit_tri(prim_q_[1], prim_q_[0], prim_q_[2]);
            }
            break;
        case 6u: // Sprite
            submit_spr(prim_q_[0], prim_q_[1]);
            break;
        default:
            break;
    }
}

void Ps2VmRuntime::push_gif_vertex(const ps2::gs_vk::GsVertexHighRes& vtx, bool drawing_kick, uint32_t draw_tag) {
    switch (gs_regs_.prim_type & 7u) {
        case 0u: // Point (1 vertex)
            prim_q_[0]    = vtx;
            prim_q_count_ = 1u;
            if (drawing_kick) emit_assembled_primitive(draw_tag);
            prim_q_count_ = 0u;
            break;
        case 1u: // Line (2 vertices, non-overlapping)
        case 6u: // Sprite (2 vertices, non-overlapping)
            prim_q_[prim_q_count_++] = vtx;
            if (prim_q_count_ == 2u) {
                if (drawing_kick) emit_assembled_primitive(draw_tag);
                prim_q_count_ = 0u;
            }
            break;
        case 2u: // LineStrip (sliding pair)
            if (prim_q_count_ < 2u) {
                prim_q_[prim_q_count_++] = vtx;
            } else {
                prim_q_[0] = prim_q_[1];
                prim_q_[1] = vtx;
            }
            if (prim_q_count_ == 2u && drawing_kick) {
                emit_assembled_primitive(draw_tag);
            }
            break;
        case 3u: // Triangle (3 vertices, non-overlapping)
            prim_q_[prim_q_count_++] = vtx;
            if (prim_q_count_ == 3u) {
                if (drawing_kick) emit_assembled_primitive(draw_tag);
                prim_q_count_ = 0u;
            }
            break;
        case 4u: // TriangleStrip (sliding triple)
            if (prim_q_count_ < 3u) {
                prim_q_[prim_q_count_++] = vtx;
                if (prim_q_count_ == 3u) {
                    if (drawing_kick) emit_assembled_primitive(draw_tag);
                    ++strip_parity_;
                }
            } else {
                prim_q_[0] = prim_q_[1];
                prim_q_[1] = prim_q_[2];
                prim_q_[2] = vtx;
                if (drawing_kick) emit_assembled_primitive(draw_tag);
                ++strip_parity_;
            }
            break;
        case 5u: // TriangleFan (anchor prim_q_[0] + sliding [1],[2])
            if (prim_q_count_ < 3u) {
                prim_q_[prim_q_count_++] = vtx;
                if (prim_q_count_ == 3u && drawing_kick) {
                    emit_assembled_primitive(draw_tag);
                }
            } else {
                prim_q_[1] = prim_q_[2];
                prim_q_[2] = vtx;
                if (drawing_kick) emit_assembled_primitive(draw_tag);
            }
            break;
        default:
            break;
    }
}

void Ps2VmRuntime::process_xgkick_packet(const ps2::vu1::XgkickParsedPacket& pkt, uint32_t draw_tag) {
    if (draw_tag == 0u && kernel_.current_context() != nullptr) {
        draw_tag = kernel_.current_context()->current_recomp_draw_tag;
    }
    ++frame_xgk_pkts_;
    ++frame_gif_pkts_;

    for (const ps2::vu1::XgkickRegWrite& rw : pkt.reg_writes) {
        handle_gs_reg_write(rw.reg_addr, rw.value);
    }

    if (!pkt.image_bytes.empty()) {
        image_accum_.insert(image_accum_.end(), pkt.image_bytes.begin(), pkt.image_bytes.end());
        if (gs_regs_.trxdir == 0u && image_expected_bytes_ > 0u && image_accum_.size() >= image_expected_bytes_) {
            flush_vram_image_upload();
        }
    }

    const uint8_t  c   = gs_regs_.active_ctx & 1u;
    const uint32_t iip = gs_regs_.ctx[c].iip ? 1u : 0u;

    for (const ps2::vu1::XgkickVertex& xv : pkt.vertices) {
        ps2::gs_vk::GsVertexHighRes v{};
        v.pos_xy[0] = xv.x;
        v.pos_xy[1] = xv.y;
        v.pos_z     = xv.z;
        v.q         = xv.q;
        v.st[0]     = xv.s;
        v.st[1]     = xv.t;
        v.rgba      = xv.rgba;
        v.fog_flags = (xv.fog & 0xFFu) | (iip << 8u) | (xv.use_uv ? (1u << 9u) : 0u);
        push_gif_vertex(v, xv.drawing_kick, draw_tag);
    }
}

void Ps2VmRuntime::process_gs_reg64(uint8_t reg_addr, uint64_t val, uint32_t draw_tag) {
    switch (reg_addr) {
        case 0x00u:
            handle_gs_reg_write(0x00u, val & 0x7FFu);
            break;
        case 0x01u: {
            gif_cur_rgba_ = static_cast<uint32_t>(val & 0xFFFFFFFFu);
            const uint32_t qb = static_cast<uint32_t>(val >> 32u);
            std::memcpy(&gif_cur_q_, &qb, 4u);
            break;
        }
        case 0x02u: {
            const uint32_t sb = static_cast<uint32_t>(val & 0xFFFFFFFFu);
            const uint32_t tb = static_cast<uint32_t>(val >> 32u);
            std::memcpy(&gif_cur_s_, &sb, 4u);
            std::memcpy(&gif_cur_t_, &tb, 4u);
            gif_use_uv_ = false;
            break;
        }
        case 0x03u:
            gif_cur_s_  = static_cast<float>(val & 0x3FFFu) * (1.0f / 16.0f);
            gif_cur_t_  = static_cast<float>((val >> 16u) & 0x3FFFu) * (1.0f / 16.0f);
            gif_cur_q_  = 1.0f;
            gif_use_uv_ = true;
            break;
        case 0x04u:
        case 0x05u:
        case 0x0Cu:
        case 0x0Du: {
            const bool has_fog = (reg_addr == 0x04u || reg_addr == 0x0Cu);
            const bool kick    = (reg_addr == 0x04u || reg_addr == 0x05u);
            const uint8_t c    = gs_regs_.active_ctx & 1u;
            const uint32_t iip = gs_regs_.ctx[c].iip ? 1u : 0u;
            const uint32_t fog = has_fog ? static_cast<uint32_t>((val >> 56u) & 0xFFu) : gif_cur_fog_;

            ps2::gs_vk::GsVertexHighRes v{};
            v.pos_xy[0] = static_cast<float>(val & 0xFFFFu) * (1.0f / 16.0f);
            v.pos_xy[1] = static_cast<float>((val >> 16u) & 0xFFFFu) * (1.0f / 16.0f);
            v.pos_z     = has_fog ? static_cast<float>((val >> 32u) & 0xFFFFFFu)
                                  : static_cast<float>((val >> 32u) & 0xFFFFFFFFu);
            v.q         = gif_cur_q_;
            v.st[0]     = gif_cur_s_;
            v.st[1]     = gif_cur_t_;
            v.rgba      = gif_cur_rgba_;
            v.fog_flags = (fog & 0xFFu) | (iip << 8u) | (gif_use_uv_ ? (1u << 9u) : 0u);
            push_gif_vertex(v, kick, draw_tag);
            break;
        }
        case 0x0Au:
            gif_cur_fog_ = static_cast<uint32_t>((val >> 56u) & 0xFFu);
            break;
        case 0x0Fu:
        case 0x7Fu:
            break;
        default:
            handle_gs_reg_write(reg_addr, val);
            break;
    }
}

void Ps2VmRuntime::process_gif_packet(const uint8_t* data, std::size_t byte_len, uint32_t draw_tag) {
    if (data == nullptr || byte_len == 0u) return;
    if (draw_tag == 0u && kernel_.current_context() != nullptr) {
        draw_tag = kernel_.current_context()->current_recomp_draw_tag;
    }
    ++frame_gif_pkts_;

    std::size_t pos = 0u;
    if (gif_img_remaining_bytes_ > 0u) {
        if (gs_regs_.trxdir == 0u && image_expected_bytes_ > 0u && image_accum_.size() < image_expected_bytes_) {
            const std::size_t take = std::min(gif_img_remaining_bytes_, byte_len);
            if (take > 0u) {
                image_accum_.insert(image_accum_.end(), data, data + take);
                pos += take;
                gif_img_remaining_bytes_ -= take;
                if (image_accum_.size() >= image_expected_bytes_) {
                    flush_vram_image_upload();
                }
            }
        } else {
            gif_img_remaining_bytes_ = 0u;
        }
    }

    while (pos + 16u <= byte_len) {
        const uint64_t tag_lo = rd64_le(data + pos);
        const uint64_t tag_hi = rd64_le(data + pos + 8u);
        pos += 16u;

        const uint32_t nloop = static_cast<uint32_t>(tag_lo & 0x7FFFu);
        const bool     eop   = ((tag_lo >> 15u) & 1u) != 0u;
        const bool     pre   = ((tag_lo >> 46u) & 1u) != 0u;
        const uint16_t prim  = static_cast<uint16_t>((tag_lo >> 47u) & 0x7FFu);
        const uint8_t  flg   = static_cast<uint8_t>((tag_lo >> 58u) & 0x3u);
        uint32_t       nreg  = static_cast<uint32_t>((tag_lo >> 60u) & 0xFu);
        if (nreg == 0u) nreg = 16u;

        if (pre) {
            handle_gs_reg_write(0x00u, prim);
        }

        if (flg == 0u) { // PACKED
            for (uint32_t loop = 0u; loop < nloop && pos + 16u <= byte_len; ++loop) {
                for (uint32_t r = 0u; r < nreg && pos + 16u <= byte_len; ++r) {
                    const uint8_t reg_desc = static_cast<uint8_t>((tag_hi >> (r * 4u)) & 0xFu);
                    const uint8_t* qw = data + pos;
                    pos += 16u;

                    uint32_t u[4]{};
                    float    f[4]{};
                    std::memcpy(u, qw, 16u);
                    std::memcpy(f, qw, 16u);

                    switch (reg_desc) {
                        case 0x00u: // PRIM
                            handle_gs_reg_write(0x00u, u[0] & 0x7FFu);
                            break;
                        case 0x01u: // RGBAQ
                            gif_cur_rgba_ = (u[0] & 0xFFu) | ((u[1] & 0xFFu) << 8u) |
                                            ((u[2] & 0xFFu) << 16u) | ((u[3] & 0xFFu) << 24u);
                            break;
                        case 0x02u: // ST
                            gif_cur_s_  = f[0];
                            gif_cur_t_  = f[1];
                            gif_cur_q_  = f[2];
                            gif_use_uv_ = false;
                            break;
                        case 0x03u: // UV (10.4)
                            gif_cur_s_  = static_cast<float>(u[0] & 0x3FFFu) * (1.0f / 16.0f);
                            gif_cur_t_  = static_cast<float>(u[1] & 0x3FFFu) * (1.0f / 16.0f);
                            gif_cur_q_  = 1.0f;
                            gif_use_uv_ = true;
                            break;
                        case 0x04u: // XYZF2
                        case 0x05u: // XYZ2
                        case 0x0Cu: // XYZF3
                        case 0x0Du: { // XYZ3
                            const bool is_no_kick = (reg_desc == 0x0Cu || reg_desc == 0x0Du);
                            const bool has_fog    = (reg_desc == 0x04u || reg_desc == 0x0Cu);
                            const bool kick       = !is_no_kick && ((u[3] & 0x8000u) == 0u);
                            const uint8_t c       = gs_regs_.active_ctx & 1u;
                            const uint32_t iip    = gs_regs_.ctx[c].iip ? 1u : 0u;
                            const uint32_t fog    = has_fog ? ((u[3] >> 4u) & 0xFFu) : gif_cur_fog_;

                            ps2::gs_vk::GsVertexHighRes v{};
                            v.pos_xy[0] = static_cast<float>(u[0] & 0xFFFFu) * (1.0f / 16.0f);
                            v.pos_xy[1] = static_cast<float>(u[1] & 0xFFFFu) * (1.0f / 16.0f);
                            v.pos_z     = has_fog ? static_cast<float>((u[2] >> 4u) & 0xFFFFFFu)
                                                  : static_cast<float>(u[2]);
                            v.q         = gif_cur_q_;
                            v.st[0]     = gif_cur_s_;
                            v.st[1]     = gif_cur_t_;
                            v.rgba      = gif_cur_rgba_;
                            v.fog_flags = (fog & 0xFFu) | (iip << 8u) | (gif_use_uv_ ? (1u << 9u) : 0u);
                            push_gif_vertex(v, kick, draw_tag);
                            break;
                        }
                        case 0x06u: // TEX0_1
                        case 0x07u: // TEX0_2
                        case 0x08u: // CLAMP_1
                        case 0x09u: // CLAMP_2
                            handle_gs_reg_write(reg_desc, rd64_le(qw));
                            break;
                        case 0x0Au: // FOG
                            gif_cur_fog_ = (u[3] >> 4u) & 0xFFu;
                            break;
                        case 0x0Eu: { // A+D
                            const uint64_t val  = rd64_le(qw);
                            const uint8_t  addr = static_cast<uint8_t>(rd64_le(qw + 8u) & 0xFFu);
                            process_gs_reg64(addr, val, draw_tag);
                            break;
                        }
                        case 0x0Fu: // NOP
                        default:
                            break;
                    }
                }
            }
        } else if (flg == 1u) { // REGLIST (2 x 64-bit regs per quadword)
            const uint32_t total_regs = nloop * nreg;
            uint32_t emitted = 0u;
            while (emitted < total_regs && pos + 16u <= byte_len) {
                const uint64_t words[2] = {rd64_le(data + pos), rd64_le(data + pos + 8u)};
                pos += 16u;

                for (int half = 0; half < 2 && emitted < total_regs; ++half, ++emitted) {
                    const uint32_t r        = emitted % nreg;
                    const uint8_t  reg_desc = static_cast<uint8_t>((tag_hi >> (r * 4u)) & 0xFu);
                    process_gs_reg64(reg_desc, words[half], draw_tag);
                }
            }
        } else { // IMAGE (flg == 2 or 3)
            const std::size_t img_bytes = static_cast<std::size_t>(nloop) * 16u;
            const std::size_t avail     = std::min(img_bytes, byte_len - pos);
            if (avail > 0u) {
                if (gs_regs_.trxdir == 0u) {
                    image_accum_.insert(image_accum_.end(), data + pos, data + pos + avail);
                    if (image_expected_bytes_ > 0u && image_accum_.size() >= image_expected_bytes_) {
                        flush_vram_image_upload();
                    }
                }
                pos += avail;
            }
            if (avail < img_bytes) {
                if (gs_regs_.trxdir == 0u && image_expected_bytes_ > 0u &&
                    image_accum_.size() < image_expected_bytes_) {
                    gif_img_remaining_bytes_ = img_bytes - avail;
                }
                break;
            }
        }

        if (eop) {
            if (gs_regs_.trxdir == 0u && !image_accum_.empty() &&
                (image_expected_bytes_ == 0u || image_accum_.size() >= image_expected_bytes_)) {
                flush_vram_image_upload();
            }
            const bool awaiting_image = (gs_regs_.trxdir == 0u && image_expected_bytes_ > 0u);
            const bool was_image      = (flg == 2u || flg == 3u);
            if (!awaiting_image && !was_image) {
                break;
            }
        }
    }
}

// ============================================================================
// Deterministic Frame Stepping, Vulkan Presentation & QA Capture
// ============================================================================
VmFrameStats Ps2VmRuntime::step_frame(uint64_t ee_cycles,
                                      bool     run_present,
                                      float    present_alpha,
                                      bool     present_to_swapchain) {
    VmFrameStats stats{};
    stats.vblank_index = frame_index_;
    if (!initialized_) return stats;

    dma_frame_arena_.reset();
    frame_gif_pkts_           = 0u;
    frame_xgk_pkts_           = 0u;
    frame_prims_              = 0u;
    frame_ui_prims_           = 0u;
    frame_uploads_            = 0u;
    frame_sif_rpcs_           = 0u;
    frame_vu1_kicks_          = 0u;
    ui_fb_cleared_this_frame_ = false;
    ui_fb_touched_this_frame_ = false;

#if PS2_HAS_VULKAN_HEADERS
    if (vulkan_initialized_ && !cfg_.headless && window_host_.is_initialized()) {
        bool quit = false, resized = false;
        uint32_t nw = 0u, nh = 0u;
        (void)window_host_.poll_events(quit, resized, nw, nh);
        if (quit) {
            quit_requested_ = true;
        }
        if (resized && nw >= 64u && nh >= 64u && swapchain_.is_initialized()) {
            wait_async_present_idle();
            {
                std::lock_guard<std::mutex> lk(async_present_mtx_);
                async_swapchain_needs_recreate_ = false;
            }
            (void)swapchain_.recreate(nw, nh);
        }
    }
#endif

    // 1. Pump any queued SIF0 completions, run EE Kernel up to next VBlank, then pump again
    if (!pending_sif_rend_queue_.empty()) {
        pump_pending_sif_rend();
    }
    if (ee_cycles >= ps2::ee::kVblankPeriodEeCycles) {
        stats.ee_cycles_ran = kernel_.run_until_vblank(1u, ee_cycles);
    } else if (ee_cycles > 0u) {
        stats.ee_cycles_ran = kernel_.run_cycles(ee_cycles);
    }
    if (!pending_sif_rend_queue_.empty()) {
        pump_pending_sif_rend();
    }

    // 2. Step IOP + SPU2 48 kHz AVX2 audio (800 stereo frames per NTSC VBlank)
    spu2_mix_f32_.fill(0.0f);
    iop_.run_frame(614400u, 800u, nullptr, spu2_mix_f32_.data());
    stats.audio_frames_mixed = 800u;

    // Mix optional .PSS audio from MpegHleBridge
    if (mpeg_.queued_audio_frames() > 0u) {
        std::array<float, 800u * 2u> mpeg_pcm{};
        const std::size_t got = mpeg_.pull_audio_f32(mpeg_pcm.data(), 800u);
        for (std::size_t s = 0u; s < got * 2u; ++s) {
            spu2_mix_f32_[s] += mpeg_pcm[s];
        }
    }

    if (audio_sink_.is_initialized()) {
        (void)audio_sink_.push_stereo_f32(spu2_mix_f32_.data(), 800u);
        if (audio_sink_.active_backend() == AudioBackendKind::Null) {
            std::array<float, 800u * 2u> drain{};
            (void)audio_sink_.pull_render_frames(drain.data(), 800u);
        }
    }

    if (vblank_cb_) {
        vblank_cb_(*this, frame_index_);
    }

#if PS2_HAS_VULKAN_HEADERS
    if (run_present && vulkan_initialized_) {
        const auto& gsp = arena_.mmio().gs_priv();
        uint32_t disp_fbp = last_world_fbp_;
        uint32_t disp_fbw = last_world_fbw_;
        uint32_t disp_psm = last_world_psm_;
        uint32_t disp_w   = last_world_w_;
        uint32_t disp_h   = last_world_h_;

        auto decode_dispfb = [&](uint64_t dfb, uint32_t& out_fbp, uint32_t& out_fbw, uint32_t& out_psm) noexcept {
            out_fbp = static_cast<uint32_t>(dfb & 0x1FFULL) << 5u;
            const uint32_t raw_fbw = static_cast<uint32_t>((dfb >> 9u) & 0x3FULL);
            out_fbw = (raw_fbw > 0u) ? raw_fbw : std::max<uint32_t>(last_world_fbw_, 1u);
            out_psm = static_cast<uint32_t>((dfb >> 15u) & 0x1FULL);
        };

        auto resolve_vram_dims = [&](uint32_t c_fbw, uint64_t display_reg, uint32_t& out_w, uint32_t& out_h) noexcept {
            const uint32_t pitch_w = std::clamp(c_fbw * 64u, 64u, 1024u);
            out_w = pitch_w;
            out_h = std::clamp(cfg_.fb_height > 0u ? cfg_.fb_height : last_world_h_, 64u, 1024u);
            if (display_reg != 0u) {
                const uint32_t magh = static_cast<uint32_t>((display_reg >> 23u) & 0xFULL) + 1u;
                const uint32_t magv = static_cast<uint32_t>((display_reg >> 27u) & 0x3ULL) + 1u;
                const uint32_t dw   = static_cast<uint32_t>((display_reg >> 32u) & 0xFFFULL);
                const uint32_t dh   = static_cast<uint32_t>((display_reg >> 44u) & 0x7FFULL);
                if (dw > 0u) {
                    const uint32_t reg_w = (dw + 1u) / magh;
                    if (reg_w >= 64u && reg_w <= 1024u) {
                        out_w = std::min(reg_w, pitch_w);
                    }
                }
                if (dh > 0u) {
                    uint32_t reg_h = (dh + 1u) / magv;
                    if ((gsp.smode2 & 0x3ULL) == 0x3ULL) { // Interlaced FRAME mode (INT=1, FFMD=1) reads every line from a half-height FB
                        reg_h = std::max(reg_h / 2u, 64u);
                    }
                    if (reg_h >= 64u && reg_h <= 1024u) {
                        out_h = reg_h;
                    }
                }
            }
        };

        auto try_select_dispfb = [&](uint64_t dfb, uint64_t display_reg, bool require_surface) noexcept -> bool {
            uint32_t c_fbp = 0u, c_fbw = 0u, c_psm = 0u;
            decode_dispfb(dfb, c_fbp, c_fbw, c_psm);
            uint32_t vram_w = 0u, vram_h = 0u;
            resolve_vram_dims(c_fbw, display_reg, vram_w, vram_h);
            uint32_t fb_w_1x = 0u, fb_h_1x = 0u;
            const bool valid = gs_renderer_.has_display_surface(
                c_fbp, c_fbw, c_psm, vram_w, vram_h, &fb_w_1x, &fb_h_1x);
            if (require_surface && !valid) {
                return false;
            }
            disp_fbp = c_fbp;
            disp_fbw = c_fbw;
            disp_psm = c_psm;
            if (fb_w_1x > 0u && fb_h_1x > 0u) {
                disp_w = fb_w_1x;
                disp_h = fb_h_1x;
            } else {
                disp_w = vram_w;
                disp_h = vram_h;
            }
            return true;
        };

        // Resolve frontbuffer from active GS privileged display circuit (DISPFB2/DISPFB1) when
        // PMODE bit 1/0 is enabled or DISPFB points to a valid rendered FB/VRAM surface, avoiding
        // presenting a newly cleared backbuffer after sceGsSwapDBuff while preserving single-buffer fallback.
        const bool en2 = (gsp.pmode & 0x2ULL) != 0u;
        const bool en1 = (gsp.pmode & 0x1ULL) != 0u;
        const bool prefer_rc1 = en1 && en2 &&
            (((gsp.pmode & 0x80ULL) != 0u) ||
             (((gsp.pmode & 0x20ULL) != 0u) && (((gsp.pmode >> 8u) & 0xFFULL) >= 0x80u)));
        auto probe_circuit = [&](int circuit, bool require_surface) noexcept -> bool {
            if (circuit == 2) {
                return gsp.dispfb2 != 0u && try_select_dispfb(gsp.dispfb2, gsp.display2, require_surface);
            }
            return gsp.dispfb1 != 0u && try_select_dispfb(gsp.dispfb1, gsp.display1, require_surface);
        };
        if (en2 || en1) {
            const int first_c  = prefer_rc1 ? 1 : (en2 ? 2 : 1);
            const int second_c = (en1 && en2) ? (prefer_rc1 ? 2 : 1) : 0;
            if (probe_circuit(first_c, true)) {
                // Primary enabled display circuit matched a valid rendered FB or VRAM surface
            } else if (second_c != 0 && probe_circuit(second_c, true)) {
                // Secondary enabled display circuit matched a valid rendered FB or VRAM surface
            } else if (!world_fb_touched_) {
                if (!probe_circuit(first_c, false) && second_c != 0) {
                    (void)probe_circuit(second_c, false);
                }
            }
        } else if (gsp.dispfb2 != 0u || gsp.dispfb1 != 0u) {
            if (probe_circuit(2, world_fb_touched_)) {
                // Unmasked DISPFB2 matched a valid surface
            } else if (probe_circuit(1, world_fb_touched_)) {
                // Unmasked DISPFB1 matched a valid surface
            }
        }

        if (!world_fb_touched_ &&
            !gs_renderer_.has_display_surface(disp_fbp, disp_fbw, disp_psm, disp_w, disp_h)) {
            (void)gs_renderer_.select_framebuffer(disp_fbp, disp_fbw, disp_psm, 0x0200u,
                                                  disp_w, disp_h, 0x31u);
            (void)gs_renderer_.clear_active_framebuffer(0xFF000000u);
            world_fb_touched_ = true;
        }

        // Drain any in-flight async FrameGraph/present job from the prior frame BEFORE
        // prepare_present_frame_ex reuses VkGsRenderer's present_img / present_depth_img slots.
        drain_async_present_and_recreate();

        VkImage                      scene_img  = VK_NULL_HANDLE;
        VkImageView                  scene_view = VK_NULL_HANDLE;
        uint32_t                     sw = 0u, sh = 0u;
        ps2::gs_vk::PresentDepthInfo world_depth{};
        const bool world_ok = gs_renderer_.prepare_present_frame_ex(
            disp_fbp, disp_fbw, disp_psm, disp_w, disp_h,
            scene_img, scene_view, sw, sh, &world_depth);
        const ps2::gs_vk::VkGsTelemetry world_tel = gs_renderer_.telemetry();

        if (ui_overlay_cb_) {
            // Lazily activate & clear kUiVirtualFbp only if the callback actually submits overlay draws
            // (or explicitly invokes ensure_ui_target_selected()), avoiding 4K clears & 2nd submits on idle frames.
            struct ScopedPreSubmitHook {
                ps2::gs_vk::VkGsRenderer& renderer;
                ScopedPreSubmitHook(ps2::gs_vk::VkGsRenderer& r,
                                    ps2::gs_vk::VkGsRenderer::PreSubmitHook fn,
                                    void* user) noexcept
                    : renderer(r) {
                    renderer.set_pre_submit_hook(fn, user);
                }
                ~ScopedPreSubmitHook() noexcept {
                    renderer.set_pre_submit_hook(nullptr, nullptr);
                }
                ScopedPreSubmitHook(const ScopedPreSubmitHook&)            = delete;
                ScopedPreSubmitHook& operator=(const ScopedPreSubmitHook&) = delete;
            } hook_guard(gs_renderer_, &Ps2VmRuntime::on_lazy_ui_overlay_draw, this);
            ui_overlay_cb_(*this);
        }

        VkImage     ui_img  = VK_NULL_HANDLE;
        VkImageView ui_view = VK_NULL_HANDLE;
        uint32_t    uw = 0u, uh = 0u;
        if (ui_fb_touched_this_frame_) {
            const uint32_t ui_w_1x = std::clamp(cfg_.fb_width > 0u ? cfg_.fb_width : 640u, 64u, 1024u);
            const uint32_t ui_h_1x = std::clamp(cfg_.fb_height > 0u ? cfg_.fb_height : 448u, 64u, 1024u);
            const uint32_t ui_fbw  = std::max<uint32_t>((ui_w_1x + 63u) / 64u, 1u);
            if (gs_renderer_.prepare_present_frame(
                    kUiVirtualFbp, ui_fbw, 0x00u, ui_w_1x, ui_h_1x,
                    ui_img, ui_view, uw, uh) &&
                world_ok) {
                gs_renderer_.merge_frame_telemetry(world_tel);
            }
        }
        last_gs_telemetry_ = gs_renderer_.telemetry();

        const bool probe_is_2d = world_depth.valid && world_depth.is_2d_only;
        vu1_scene_probe_.end_frame(cfg_.postfx.light_dir, probe_is_2d);
        const bool                 probe_active = vu1_scene_probe_.has_probed_direction();
        const std::array<float, 3> probe_dir    = vu1_scene_probe_.effective_light_dir();

        if (scene_img != VK_NULL_HANDLE) {
            last_scene_img_   = scene_img;
            last_scene_w_     = sw;
            last_scene_h_     = sh;
            last_ui_img_      = ui_img;
            last_ui_w_        = uw;
            last_ui_h_        = uh;
            last_world_depth_ = world_depth;

            const float interp_alpha = (present_alpha >= 0.0f && std::isfinite(present_alpha))
                                           ? std::clamp(present_alpha, 0.0f, 1.0f)
                                           : ((cfg_.smooth_motion != SmoothMotionMode::Off) ? 0.5f : 1.0f);
            const bool do_swapchain_present = present_to_swapchain && !cfg_.headless && swapchain_.is_initialized();
            if (cfg_.async_frame_graph_worker && async_present_thread_.joinable()) {
                AsyncPresentJob job{};
                job.scene_img             = scene_img;
                job.scene_w               = sw;
                job.scene_h               = sh;
                job.ui_img                = ui_img;
                job.ui_w                  = uw;
                job.ui_h                  = uh;
                job.depth_info            = world_depth;
                job.interp_alpha          = interp_alpha;
                job.advance_history       = true;
                job.present_swapchain     = do_swapchain_present;
                job.has_dynamic_light_dir = probe_active;
                job.dynamic_light_dir     = probe_dir;
                submit_async_present_job(job);
            } else {
                frame_graph_.set_dynamic_light_dir(probe_dir.data(), probe_active);
                const VkImageLayout ui_layout =
                    (ui_img != VK_NULL_HANDLE) ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
                (void)frame_graph_.execute_frame_ex(
                    scene_img, sw, sh, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    ui_img, uw, uh, ui_layout,
                    interp_alpha, true, world_depth.valid ? &world_depth : nullptr, false);

                if (do_swapchain_present) {
                    bool needs_recreate = false;
                    (void)swapchain_.present_frame_graph(frame_graph_, needs_recreate);
                    if (needs_recreate && window_host_.width() >= 64u && window_host_.height() >= 64u) {
                        (void)swapchain_.recreate(window_host_.width(), window_host_.height());
                    }
                }
            }
        } else {
            last_scene_img_   = VK_NULL_HANDLE;
            last_scene_w_     = 0u;
            last_scene_h_     = 0u;
            last_ui_img_      = VK_NULL_HANDLE;
            last_ui_w_        = 0u;
            last_ui_h_        = 0u;
            last_world_depth_ = ps2::gs_vk::PresentDepthInfo{};
        }

        stats.scene_w = sw;
        stats.scene_h = sh;
        stats.ui_w    = uw;
        stats.ui_h    = uh;
    } else {
        vu1_scene_probe_.end_frame(cfg_.postfx.light_dir, false);
    }
#else
    (void)run_present;
    (void)present_alpha;
    (void)present_to_swapchain;
    vu1_scene_probe_.end_frame(cfg_.postfx.light_dir, false);
#endif

    stats.gif_packets      = frame_gif_pkts_;
    stats.xgkick_packets   = frame_xgk_pkts_;
    stats.primitives_drawn = frame_prims_;
    stats.ui_primitives    = frame_ui_prims_;
    stats.vram_uploads     = frame_uploads_;
    stats.sif_rpc_calls    = frame_sif_rpcs_;
    stats.vu1_kicks        = frame_vu1_kicks_;
    ++frame_index_;
    return stats;
}

void Ps2VmRuntime::start_async_present_worker() {
#if PS2_HAS_VULKAN_HEADERS
    stop_async_present_worker();
    {
        std::lock_guard<std::mutex> lk(async_present_mtx_);
        async_present_stop_             = false;
        async_present_has_job_          = false;
        async_present_in_flight_        = false;
        async_present_last_ok_          = true;
        async_swapchain_needs_recreate_ = false;
        async_present_completed_        = 0u;
    }
    async_present_thread_ = std::thread(&Ps2VmRuntime::async_present_worker_loop, this);
#endif
}

void Ps2VmRuntime::stop_async_present_worker() noexcept {
#if PS2_HAS_VULKAN_HEADERS
    if (async_present_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(async_present_mtx_);
            async_present_stop_ = true;
        }
        async_present_cv_.notify_all();
        async_present_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lk(async_present_mtx_);
        async_present_stop_             = false;
        async_present_has_job_          = false;
        async_present_in_flight_        = false;
        async_swapchain_needs_recreate_ = false;
    }
#endif
}

void Ps2VmRuntime::wait_async_present_idle() const noexcept {
#if PS2_HAS_VULKAN_HEADERS
    std::unique_lock<std::mutex> lk(async_present_mtx_);
    async_present_idle_cv_.wait(lk, [this]() noexcept {
        return !async_present_has_job_ && !async_present_in_flight_;
    });
#endif
}

void Ps2VmRuntime::drain_async_present_and_recreate() noexcept {
#if PS2_HAS_VULKAN_HEADERS
    wait_async_present_idle();
    bool pending_recreate = false;
    {
        std::lock_guard<std::mutex> lk(async_present_mtx_);
        pending_recreate                = async_swapchain_needs_recreate_;
        async_swapchain_needs_recreate_ = false;
    }
    if (pending_recreate && !cfg_.headless && swapchain_.is_initialized() &&
        window_host_.width() >= 64u && window_host_.height() >= 64u) {
        (void)swapchain_.recreate(window_host_.width(), window_host_.height());
    }
#endif
}

bool Ps2VmRuntime::is_async_frame_graph_worker_active() const noexcept {
#if PS2_HAS_VULKAN_HEADERS
    return cfg_.async_frame_graph_worker && async_present_thread_.joinable();
#else
    return false;
#endif
}

uint64_t Ps2VmRuntime::async_present_jobs_completed() const noexcept {
#if PS2_HAS_VULKAN_HEADERS
    std::lock_guard<std::mutex> lk(async_present_mtx_);
    return async_present_completed_;
#else
    return 0u;
#endif
}

bool Ps2VmRuntime::async_present_last_ok() const noexcept {
#if PS2_HAS_VULKAN_HEADERS
    std::lock_guard<std::mutex> lk(async_present_mtx_);
    return async_present_last_ok_;
#else
    return true;
#endif
}

#if PS2_HAS_VULKAN_HEADERS
void Ps2VmRuntime::submit_async_present_job(const AsyncPresentJob& job) noexcept {
    {
        std::unique_lock<std::mutex> lk(async_present_mtx_);
        async_present_idle_cv_.wait(lk, [this]() noexcept {
            return !async_present_has_job_ && !async_present_in_flight_;
        });
        async_present_job_     = job;
        async_present_has_job_ = true;
    }
    async_present_cv_.notify_one();
}

void Ps2VmRuntime::async_present_worker_loop() noexcept {
    for (;;) {
        AsyncPresentJob job{};
        {
            std::unique_lock<std::mutex> lk(async_present_mtx_);
            async_present_cv_.wait(lk, [this]() noexcept {
                return async_present_stop_ || async_present_has_job_;
            });
            if (async_present_stop_ && !async_present_has_job_) {
                break;
            }
            job                      = async_present_job_;
            async_present_has_job_   = false;
            async_present_in_flight_ = true;
        }

        bool ok             = false;
        bool needs_recreate = false;
        if (job.scene_img != VK_NULL_HANDLE && frame_graph_.is_initialized()) {
            frame_graph_.set_dynamic_light_dir(job.dynamic_light_dir.data(), job.has_dynamic_light_dir);
            const VkImageLayout ui_layout =
                (job.ui_img != VK_NULL_HANDLE) ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
            const ps2::gs_vk::PresentDepthInfo* depth_ptr = job.depth_info.valid ? &job.depth_info : nullptr;
            ok = frame_graph_.execute_frame_ex(
                job.scene_img, job.scene_w, job.scene_h, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                job.ui_img, job.ui_w, job.ui_h, ui_layout,
                job.interp_alpha, job.advance_history, depth_ptr, false);
            if (ok && job.present_swapchain && swapchain_.is_initialized()) {
                ok = swapchain_.present_frame_graph(frame_graph_, needs_recreate);
            }
        }

        {
            std::lock_guard<std::mutex> lk(async_present_mtx_);
            async_present_last_ok_ = ok;
            if (needs_recreate) {
                async_swapchain_needs_recreate_ = true;
            }
            ++async_present_completed_;
            async_present_in_flight_ = false;
        }
        async_present_idle_cv_.notify_all();
    }
}
#endif

void Ps2VmRuntime::set_smooth_motion_mode(SmoothMotionMode mode) noexcept {
    wait_async_present_idle();
    cfg_.smooth_motion = mode;
#if PS2_HAS_VULKAN_HEADERS
    if (vulkan_initialized_ && frame_graph_.is_initialized()) {
        frame_graph_.set_runtime_options(
            cfg_.hdr_mode, cfg_.paper_white_nits, cfg_.peak_nits,
            cfg_.smooth_motion, cfg_.widescreen, cfg_.widescreen_aspect);
    }
#endif
}

bool Ps2VmRuntime::step_interpolated_subframe(float interp_alpha, bool present_to_swapchain) {
#if !PS2_HAS_VULKAN_HEADERS
    (void)interp_alpha;
    (void)present_to_swapchain;
    return false;
#else
    drain_async_present_and_recreate();
    if (!initialized_ || !vulkan_initialized_ || !frame_graph_.is_initialized() ||
        last_scene_img_ == VK_NULL_HANDLE || last_scene_w_ == 0u || last_scene_h_ == 0u) {
        return false;
    }

    const float clamped_alpha = std::isfinite(interp_alpha) ? std::clamp(interp_alpha, 0.0f, 1.0f) : 1.0f;
    if (!frame_graph_.execute_interpolated_subframe(clamped_alpha)) {
        return false;
    }

    if (present_to_swapchain && !cfg_.headless && swapchain_.is_initialized()) {
        bool needs_recreate = false;
        const bool ok = swapchain_.present_frame_graph(frame_graph_, needs_recreate);
        if (needs_recreate && window_host_.width() >= 64u && window_host_.height() >= 64u) {
            (void)swapchain_.recreate(window_host_.width(), window_host_.height());
        }
        return ok;
    }
    return true;
#endif
}

void Ps2VmRuntime::set_postfx_config(const PostFxConfig& postfx) noexcept {
    wait_async_present_idle();
    cfg_.postfx = sanitize_postfx_config(postfx);
    vu1_scene_probe_.set_enabled(cfg_.postfx.auto_vu1_light_probe);
#if PS2_HAS_VULKAN_HEADERS
    if (vulkan_initialized_ && frame_graph_.is_initialized()) {
        frame_graph_.set_postfx_config(cfg_.postfx);
        if (!cfg_.postfx.auto_vu1_light_probe) {
            frame_graph_.set_dynamic_light_dir(nullptr, false);
        }
    }
#endif
}

void Ps2VmRuntime::set_spu2_hifi_audio(bool  hifi_polyphase_sinc,
                                       bool  binaural_crossfeed,
                                       float binaural_strength) noexcept {
    auto& spu2 = iop_.spu2();
    spu2.set_interp_mode(hifi_polyphase_sinc ? ps2::iop::Spu2InterpMode::HiFiPolyphaseSinc
                                             : ps2::iop::Spu2InterpMode::Ps2Gaussian);
    spu2.set_binaural_crossfeed(binaural_crossfeed, binaural_strength);
}

void Ps2VmRuntime::set_pss_deblock_enabled(bool enabled) noexcept {
    mpeg_.set_deblock_enabled(enabled);
}

void Ps2VmRuntime::sync_audio_and_postfx_settings(const PostFxConfig& postfx,
                                                  bool                spu2_hifi_sinc,
                                                  bool                headphone_binaural,
                                                  float               binaural_strength) noexcept {
    set_postfx_config(postfx);
    set_spu2_hifi_audio(spu2_hifi_sinc, headphone_binaural, binaural_strength);
}

bool Ps2VmRuntime::readback_final_sdr_rgba8(std::vector<uint8_t>& out_rgba) const {
#if PS2_HAS_VULKAN_HEADERS
    wait_async_present_idle();
    if (!vulkan_initialized_ || !frame_graph_.is_initialized()) return false;
    return frame_graph_.readback_final_sdr_rgba8(out_rgba);
#else
    (void)out_rgba;
    return false;
#endif
}

bool Ps2VmRuntime::capture_qa_dump(const QaDumpConfig& qcfg, uint32_t num_frames, std::string& out_error) {
#if !PS2_HAS_VULKAN_HEADERS
    (void)qcfg;
    (void)num_frames;
    out_error = "Built without Vulkan 1.3 headers";
    return false;
#else
    drain_async_present_and_recreate();
    if (!vulkan_initialized_ || !frame_graph_.is_initialized()) {
        out_error = "Vulkan FrameGraph not initialized";
        return false;
    }

    QaDumpConfig cfg_copy = qcfg;
    cfg_copy.frame_graph_order = frame_graph_.pass_order();
    QaDumper dumper;
    if (!dumper.begin_dump(cfg_copy, out_error)) {
        return false;
    }

    const uint32_t frames_to_dump = std::max<uint32_t>(num_frames, 1u);
    std::vector<float> dumped_audio{};
    dumped_audio.reserve(static_cast<std::size_t>(frames_to_dump) * 800u * 2u);
    uint64_t total_gif = 0u;

    for (uint32_t f = 0u; f < frames_to_dump; ++f) {
        const VmFrameStats st = step_frame(ps2::ee::kVblankPeriodEeCycles, true);
        wait_async_present_idle();
        total_gif += st.gif_packets;
        dumped_audio.insert(dumped_audio.end(), spu2_mix_f32_.begin(), spu2_mix_f32_.end());

        if (!frame_graph_.dump_frame_to_qa(dumper, f, std::max(cfg_.upscale_factor, 1.0f),
                                           nullptr, 0u, 0u, nullptr, out_error)) {
            return false;
        }
    }

    if (!dumped_audio.empty()) {
        if (!dumper.write_audio_wav("audio.wav", 48000u, dumped_audio.data(),
                                    dumped_audio.size() / 2u, false, out_error)) {
            return false;
        }
    }

    const auto& gtel = gs_renderer_.telemetry();
    QaTelemetry qtel{};
    qtel.validation_errors    = gs_renderer_.validation_error_count();
    qtel.audio_ring_underruns = audio_sink_.underrun_count();

    Ps2Telemetry ptel{};
    ptel.render_passes_per_frame = std::max<uint64_t>(gtel.frame_render_passes, 1u);
    ptel.barriers_per_frame      = std::max<uint64_t>(gtel.frame_segments * 2u + 2u, 2u);
    const uint64_t tot_draws     = gtel.fast_rop_draws + gtel.rov_fallback_draws;
    ptel.hw_rop_ratio            = (tot_draws > 0u) ? (static_cast<double>(gtel.fast_rop_draws) / static_cast<double>(tot_draws)) : 1.0;
    const uint64_t tot_vu1       = vu1_jit_.aot_hits() + vu1_jit_.jit_cache_hits() + vu1_jit_.jit_compiles();
    ptel.vu1_aot_hit_rate        = (tot_vu1 > 0u) ? (static_cast<double>(vu1_jit_.aot_hits()) / static_cast<double>(tot_vu1)) : 1.0;
    ptel.ee_cycles               = kernel_.global_cycles();
    ptel.gif_packets             = total_gif;
    dumper.set_telemetry(qtel, ptel);

    std::string manifest_path;
    return dumper.write_manifest(manifest_path, out_error);
#endif
}

} // namespace ps2::host
