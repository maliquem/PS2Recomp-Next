// src/iop_hle/iop_subsystem.cpp
#include "iop_hle/iop_subsystem.hpp"
#include "ee/ee_kernel.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace ps2::iop {

namespace {

inline constexpr uint32_t kIopmChunkMagic   = 0x53504F49u; // "IOPS"
inline constexpr uint32_t kIopmChunkVersion = 1u;

class SubBinWriter {
public:
    std::vector<uint8_t>& out;
    explicit SubBinWriter(std::vector<uint8_t>& dst) : out(dst) {}

    template <typename T>
    void write(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const std::size_t pos = out.size();
        out.resize(pos + sizeof(T));
        std::memcpy(out.data() + pos, &v, sizeof(T));
    }

    void write_bytes(const void* ptr, std::size_t len) {
        if (len == 0u) return;
        const std::size_t pos = out.size();
        out.resize(pos + len);
        std::memcpy(out.data() + pos, ptr, len);
    }

    void write_str(const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        write(len);
        if (len > 0u) write_bytes(s.data(), len);
    }
};

class SubBinReader {
public:
    SubBinReader(const uint8_t* d, std::size_t n) noexcept : data_(d), size_(n) {}

    template <typename T>
    [[nodiscard]] bool read(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        if (sizeof(T) > size_ - pos_) return false;
        std::memcpy(&out, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    [[nodiscard]] bool read_bytes(void* dst, std::size_t len) noexcept {
        if (len > size_ - pos_) return false;
        if (len > 0u) {
            std::memcpy(dst, data_ + pos_, len);
            pos_ += len;
        }
        return true;
    }

    [[nodiscard]] bool skip_bytes(std::size_t len) noexcept {
        if (len > size_ - pos_) return false;
        pos_ += len;
        return true;
    }

    [[nodiscard]] bool read_str(std::string& s, uint32_t max_len = 256u) {
        uint32_t len = 0u;
        if (!read(len) || len > max_len || len > (size_ - pos_)) return false;
        s.resize(len);
        if (len > 0u && !read_bytes(s.data(), len)) return false;
        return true;
    }

    [[nodiscard]] const uint8_t* cur() const noexcept { return data_ + pos_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return size_ - pos_; }

private:
    const uint8_t* data_ = nullptr;
    std::size_t    size_ = 0u;
    std::size_t    pos_  = 0u;
};

[[nodiscard]] std::string read_ee_cstring(const uint8_t* rdram, std::size_t rdram_size,
                                          uint32_t ee_addr, std::size_t max_len) {
    if (rdram == nullptr || max_len == 0u) return {};
    const uint32_t phys = ee_addr & 0x01FFFFFFu;
    if (phys >= rdram_size) return {};
    const std::size_t avail = std::min<std::size_t>(max_len, rdram_size - phys);
    std::string out;
    out.reserve(std::min<std::size_t>(avail, 128u));
    for (std::size_t i = 0u; i < avail; ++i) {
        const char ch = static_cast<char>(rdram[phys + i]);
        if (ch == '\0') break;
        out.push_back(ch);
    }
    return out;
}

[[nodiscard]] uint32_t read_ee_u32(const uint8_t* rdram, std::size_t rdram_size, uint32_t ee_addr) noexcept {
    if (rdram == nullptr) return 0u;
    const uint32_t phys = ee_addr & 0x01FFFFFFu;
    if (static_cast<std::size_t>(phys) + 4u > rdram_size) return 0u;
    uint32_t v = 0u;
    std::memcpy(&v, rdram + phys, 4u);
    return v;
}

} // namespace

IopSubsystem::IopSubsystem() {
    wire_callbacks();
}

void IopSubsystem::reset() {
    core_.reset();
    jit_.clear_code_hooks();
    jit_.flush_cache();
    jit_.reset_stats();
    spu2_.reset();
    active_state_.reset(0u);
    loaded_modules_.clear();
    wire_callbacks();
}

void IopSubsystem::add_code_hook(uint64_t module_fnv1a_hash, uint32_t offset, IopCodeHookFn hook) {
    if (!hook) return;
    pending_code_hooks_.push_back(PendingCodeHook{module_fnv1a_hash, offset, std::move(hook)});
    resolve_all_code_hooks();
}

void IopSubsystem::clear_code_hooks() noexcept {
    pending_code_hooks_.clear();
    jit_.clear_code_hooks();
}

void IopSubsystem::bind_hooks_for_module(const LoadedIrxModule& mod) {
    if (pending_code_hooks_.empty() || mod.fnv1a_hash == 0u) return;
    for (const PendingCodeHook& h : pending_code_hooks_) {
        if (h.module_hash == mod.fnv1a_hash && h.fn) {
            const uint32_t phys_pc = (mod.base_addr + h.offset) & IopCore::kRamMask;
            jit_.add_resolved_code_hook(phys_pc, ResolvedIopCodeHook{phys_pc, mod.base_addr, mod.fnv1a_hash, this, h.fn});
        }
    }
}

void IopSubsystem::resolve_all_code_hooks() {
    jit_.clear_code_hooks();
    for (const LoadedIrxModule& mod : loaded_modules_) {
        bind_hooks_for_module(mod);
    }
}

void IopSubsystem::on_irx_relocated_trampoline(void* user, const LoadedIrxModule& mod) {
    if (user != nullptr) {
        static_cast<IopSubsystem*>(user)->bind_hooks_for_module(mod);
    }
}

void IopSubsystem::wire_callbacks() noexcept {
    core_.set_spu2_mmio_callbacks(spu2_.make_mmio_callbacks());
    spu2_.set_irq_callback(Spu2IrqCallback{this, &IopSubsystem::on_spu2_irq});
    cdvd_.attach_to_iop(core_);
    core_.set_dmac_callbacks(DmacTransferCallbacks{this, &IopSubsystem::on_dmac_channel_start});
    core_.set_libsd_user(&spu2_);
    core_.register_hle_library("libsd", 0x0105u, &Spu2Avx2::handle_libsd_hle);
}

void IopSubsystem::bind_ee_rdram(uint8_t* ee_rdram, std::size_t ee_rdram_bytes) noexcept {
    ee_rdram_      = ee_rdram;
    ee_rdram_size_ = ee_rdram_bytes;
}

void IopSubsystem::bind_ee_kernel(ps2::ee::EeKernel* ee_kernel) noexcept {
    ee_kernel_ = ee_kernel;
}

void IopSubsystem::on_spu2_irq(void* user, uint32_t /*core_idx*/) noexcept {
    if (user != nullptr) {
        static_cast<IopSubsystem*>(user)->core_.raise_irq(9u); // IOP IRQ 9 = SPU2
    }
}

void IopSubsystem::on_dmac_channel_start(void* user, IopCore& core, uint32_t channel) noexcept {
    if (user == nullptr || channel >= IopCore::kDmacChannels) return;
    auto* self = static_cast<IopSubsystem*>(user);
    auto& ch   = core.dmac_channel(channel);

    const uint32_t blk_words = ch.bcr & 0xFFFFu;
    const uint32_t blk_cnt   = std::max<uint32_t>((ch.bcr >> 16u) & 0xFFFFu, 1u);
    const uint32_t bytes     = blk_words * 4u * blk_cnt;
    if (bytes == 0u) return;

    const uint32_t iop_phys = ch.madr & IopCore::kRamMask;
    const bool     from_iop = (ch.chcr & 1u) != 0u;

    if (channel == 4u || channel == 7u) {
        // DMAC ch 4 = SPU2 Core 0, ch 7 = SPU2 Core 1
        const uint32_t spu_core = (channel == 4u) ? 0u : 1u;
        const std::size_t safe_len = std::min<std::size_t>(bytes, IopCore::kRamSize - iop_phys);
        if (safe_len > 0u) {
            if (from_iop) {
                self->spu2_.dma_write_core(spu_core, core.ram() + iop_phys, safe_len);
            } else {
                self->spu2_.dma_read_core(spu_core, core.ram() + iop_phys, safe_len);
                core.bump_page_generation(iop_phys, safe_len);
            }
            ch.madr = (iop_phys + static_cast<uint32_t>(safe_len)) & IopCore::kRamMask;
        }
    } else if (channel == 9u && self->ee_rdram_ != nullptr) {
        // SIF0: IOP RAM -> EE RDRAM (destination in tadr)
        const uint32_t ee_phys = ch.tadr & 0x01FFFFFFu;
        if (ee_phys < self->ee_rdram_size_) {
            const std::size_t safe_len = std::min<std::size_t>(
                bytes, std::min<std::size_t>(IopCore::kRamSize - iop_phys, self->ee_rdram_size_ - ee_phys));
            if (safe_len > 0u) {
                std::memcpy(self->ee_rdram_ + ee_phys, core.ram() + iop_phys, safe_len);
                ch.madr = (iop_phys + static_cast<uint32_t>(safe_len)) & IopCore::kRamMask;
                ch.tadr = (ee_phys + static_cast<uint32_t>(safe_len)) & 0x01FFFFFFu;
                if (self->ee_kernel_ != nullptr) {
                    self->ee_kernel_->raise_intc(ps2::ee::INTC_SBUS);
                }
            }
        }
    } else if (channel == 10u && self->ee_rdram_ != nullptr) {
        // SIF1: EE RDRAM -> IOP RAM (source in tadr)
        const uint32_t ee_phys = ch.tadr & 0x01FFFFFFu;
        if (ee_phys < self->ee_rdram_size_) {
            const std::size_t safe_len = std::min<std::size_t>(
                bytes, std::min<std::size_t>(IopCore::kRamSize - iop_phys, self->ee_rdram_size_ - ee_phys));
            if (safe_len > 0u) {
                std::memcpy(core.ram() + iop_phys, self->ee_rdram_ + ee_phys, safe_len);
                core.bump_page_generation(iop_phys, safe_len);
                ch.madr = (iop_phys + static_cast<uint32_t>(safe_len)) & IopCore::kRamMask;
                ch.tadr = (ee_phys + static_cast<uint32_t>(safe_len)) & 0x01FFFFFFu;
            }
        }
    }
}

IrxLoadResult IopSubsystem::load_irx_memory(const uint8_t*                  elf_data,
                                            std::size_t                     elf_size,
                                            const std::vector<std::string>& args,
                                            bool                            execute_start) {
    IrxLoadResult res = IrxLoader::load_irx(
        core_, jit_, elf_data, elf_size, args, execute_start,
        &IopSubsystem::on_irx_relocated_trampoline, this);
    if (res.ok && res.module.resident) {
        loaded_modules_.push_back(res.module);
    }
    return res;
}

IrxLoadResult IopSubsystem::load_irx_file(const std::filesystem::path&    path,
                                          const std::vector<std::string>& args,
                                          bool                            execute_start) {
    IrxLoadResult res{};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        res.error = "Unable to open IRX file: " + path.string();
        return res;
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos <= 0) {
        res.error = "Empty IRX file: " + path.string();
        return res;
    }
    std::vector<uint8_t> buf(static_cast<std::size_t>(end_pos));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ifs.good()) {
        res.error = "Failed to read IRX file: " + path.string();
        return res;
    }
    return load_irx_memory(buf.data(), buf.size(), args, execute_start);
}

IoprpLoadResult IopSubsystem::apply_ioprp_image(const uint8_t* img_data, std::size_t img_size) {
    IoprpLoadResult res = IrxLoader::load_ioprp(
        core_, jit_, img_data, img_size,
        &IopSubsystem::on_irx_relocated_trampoline, this);
    if (res.ok) {
        for (const auto& mod : res.loaded_custom_modules) {
            if (mod.resident) {
                loaded_modules_.push_back(mod);
            }
        }
    }
    return res;
}

uint32_t IopSubsystem::find_module_gp(uint32_t func_addr) const noexcept {
    const uint32_t phys = func_addr & IopCore::kRamMask;
    for (const auto& mod : loaded_modules_) {
        if (phys >= mod.base_addr && phys < mod.base_addr + mod.image_size) {
            return mod.gp_addr;
        }
    }
    return 0u;
}

// ============================================================================
// Unified SIF RPC Dispatcher (Guest .IRX Registered Servers + Fast-HLE)
// ============================================================================
SifRpcCompletion IopSubsystem::dispatch_sif_rpc(const SifRpcRequest& req) noexcept {
    SifRpcCompletion comp{};
    comp.request_id  = req.request_id;
    comp.service_id  = req.service_id;
    comp.status_code = 0;

    auto write_recv_bytes = [&](const void* src, std::size_t len) noexcept -> bool {
        if (ee_rdram_ == nullptr || len == 0u) return false;
        const uint32_t phys = req.ee_recv_addr & 0x01FFFFFFu;
        const std::size_t to_write = std::min<std::size_t>(len, req.recv_size);
        if (to_write == 0u || static_cast<std::size_t>(phys) + to_write > ee_rdram_size_) return false;
        std::memcpy(ee_rdram_ + phys, src, to_write);
        comp.bytes_written = static_cast<uint32_t>(to_write);
        return true;
    };

    auto write_recv_u32 = [&](uint32_t val) noexcept {
        if (ee_rdram_ != nullptr && req.recv_size >= 4u) {
            const uint32_t phys = req.ee_recv_addr & 0x01FFFFFCu;
            if (static_cast<std::size_t>(phys) + 4u <= ee_rdram_size_) {
                std::memcpy(ee_rdram_ + phys, &val, 4u);
                comp.bytes_written = 4u;
            }
        }
    };

    // 1. Check guest .IRX registered SIF RPC servers first!
    if (const RegisteredSifRpc* reg = core_.find_registered_rpc(req.service_id)) {
        if (reg->func_addr != 0u) {
            const uint32_t iop_buf = (reg->buf_addr != 0u) ? (reg->buf_addr & IopCore::kRamMask) : kRpcScratchBufAddr;

            if (req.send_size > 0u && ee_rdram_ != nullptr) {
                const uint32_t ee_src = req.ee_send_addr & 0x01FFFFFFu;
                if (static_cast<std::size_t>(ee_src) + req.send_size <= ee_rdram_size_ &&
                    static_cast<std::size_t>(iop_buf) + req.send_size <= IopCore::kRamSize) {
                    (void)core_.write_bytes(iop_buf, ee_rdram_ + ee_src, req.send_size);
                }
            }

            R3000aState call_ctx{};
            const uint32_t gp      = find_module_gp(reg->func_addr);
            const uint32_t ret_buf = jit_.call_guest_function(
                core_, call_ctx, reg->func_addr, kRpcCallStackTop, gp,
                req.rpc_func_no, iop_buf, req.send_size, 0u, 2000000u);

            if (req.recv_size > 0u && ee_rdram_ != nullptr && ret_buf != 0u) {
                const uint32_t ee_dst = req.ee_recv_addr & 0x01FFFFFFu;
                if (static_cast<std::size_t>(ee_dst) + req.recv_size <= ee_rdram_size_) {
                    (void)core_.read_bytes(ret_buf, ee_rdram_ + ee_dst, req.recv_size);
                    comp.bytes_written = req.recv_size;
                }
            }
            comp.status_code = 0;
            return comp;
        }
    }

    // 2. Fast-HLE Sony standard services (full structured commands + send_size==0 legacy compat)
    switch (static_cast<SifServiceId>(req.service_id)) {
        case SifServiceId::CdvdInit:
            if (req.recv_size >= 16u) {
                const uint32_t reply[4] = {1u, 0x00000220u, 0x00000220u, 0u};
                (void)write_recv_bytes(reply, sizeof(reply));
            } else {
                write_recv_u32(1u);
            }
            break;

        case SifServiceId::CdvdSearch: {
            if (req.send_size == 0u || ee_rdram_ == nullptr) {
                write_recv_u32(1u);
                break;
            }
            // Sony native libcdvd sceCdSearchFile sends a 0x128-byte packet:
            //   +0x00..+0x23: sceCdlFILE scratch
            //   +0x24..+0x123: char path[256]
            //   +0x124: uint32_t ee_dest (where IOP writes the 36-byte sceCdlFILE)
            const uint32_t send_phys = req.ee_send_addr & 0x01FFFFFFu;
            const bool is_sony_native_search =
                (req.send_size >= 0x128u) &&
                (static_cast<std::size_t>(send_phys) + 0x128u <= ee_rdram_size_) &&
                (ee_rdram_[send_phys + 0x24u] != 0u);

            const std::string path = is_sony_native_search
                ? read_ee_cstring(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 0x24u, 256u)
                : read_ee_cstring(ee_rdram_, ee_rdram_size_, req.ee_send_addr,
                                  std::min<std::size_t>(req.send_size, 256u));

            CdFileEntry entry{};
            if (cdvd_.search_file(path, entry)) {
                uint8_t reply[36]{};
                std::memcpy(reply + 0u, &entry.lba, 4u);
                std::memcpy(reply + 4u, &entry.size, 4u);
                const std::size_t nlen = std::min<std::size_t>(entry.canonical_path.size(), 15u);
                std::memcpy(reply + 8u, entry.canonical_path.data(), nlen);
                const uint32_t found_flag = 1u;
                std::memcpy(reply + 32u, &found_flag, 4u);

                if (is_sony_native_search) {
                    const uint32_t ee_dest = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 0x124u);
                    const uint32_t dst_phys = ((ee_dest != 0u) ? ee_dest : req.ee_send_addr) & 0x01FFFFFFu;
                    if (static_cast<std::size_t>(dst_phys) + 36u <= ee_rdram_size_) {
                        std::memcpy(ee_rdram_ + dst_phys, reply, 36u);
                    }
                    write_recv_u32(1u);
                } else if (req.recv_size == 4u) {
                    write_recv_u32(1u);
                } else {
                    (void)write_recv_bytes(reply, sizeof(reply));
                }
            } else {
                if (is_sony_native_search) {
                    write_recv_u32(0u);
                } else if (req.recv_size >= 4u) {
                    std::vector<uint8_t> zeros(std::min<std::size_t>(req.recv_size, 36u), 0u);
                    (void)write_recv_bytes(zeros.data(), zeros.size());
                }
                comp.status_code = -1;
            }
            break;
        }

        case SifServiceId::CdvdRead: {
            // Sony CDVD S-Command server (0x80000593), with legacy rpc_func_no==0 direct-read compat.
            if (req.rpc_func_no == 0u && req.send_size >= 12u && ee_rdram_ != nullptr) {
                const uint32_t lba        = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 0u);
                const uint32_t sectors    = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 4u);
                const uint32_t ee_dst_arg = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 8u);

                const uint32_t dst_phys = ((ee_dst_arg != 0u) ? ee_dst_arg : req.ee_recv_addr) & 0x01FFFFFFu;
                const std::size_t byte_len = static_cast<std::size_t>(sectors) * CdvdVfs::kSectorUserBytes;
                bool ok = false;
                if (sectors > 0u && static_cast<std::size_t>(dst_phys) + byte_len <= ee_rdram_size_) {
                    ok = cdvd_.read_sectors(lba, sectors, ee_rdram_ + dst_phys);
                }
                if (ee_dst_arg != 0u && req.recv_size >= 4u) {
                    write_recv_u32(ok ? 1u : 0u);
                } else if (ok) {
                    comp.bytes_written = static_cast<uint32_t>(byte_len);
                }
                comp.status_code = ok ? 0 : -1;
                break;
            }
            switch (req.rpc_func_no) {
                case 0x01u: { // sceCdReadClock
                    const uint8_t clk[8] = {0u, 0u, 0u, 0x12u, 0u, 0x01u, 0x01u, 0x02u};
                    if (req.recv_size >= 8u) (void)write_recv_bytes(clk, sizeof(clk));
                    else write_recv_u32(0u);
                    break;
                }
                case 0x03u: // sceCdGetDiskType -> SCECdPS2DVD (0x14)
                    write_recv_u32(0x14u);
                    break;
                case 0x04u: // sceCdGetError -> SCECdErNO (0)
                    write_recv_u32(0u);
                    break;
                case 0x05u: // sceCdTrayReq
                case 0x22u: {
                    if (req.recv_size >= 8u) {
                        const uint32_t tray[2] = {1u, 0u};
                        (void)write_recv_bytes(tray, sizeof(tray));
                    } else {
                        write_recv_u32(1u);
                    }
                    break;
                }
                case 0x0Bu: // sceCdSyncS -> complete (0)
                    write_recv_u32(0u);
                    break;
                case 0x0Cu: // sceCdStatus -> SCECdStatPause (0x0A, disc present & tray closed)
                    write_recv_u32(0x0Au);
                    break;
                case 0x16u: // sceCdMmode
                default:
                    write_recv_u32(1u);
                    break;
            }
            break;
        }

        case SifServiceId::CdvdNCmd: {
            // Sony CDVD N-Command server (0x80000595): sceCdRead (func 1/2/0xC/0xD), Seek/Standby/Pause.
            const bool is_read_cmd = (req.rpc_func_no == 0x00u || req.rpc_func_no == 0x01u ||
                                      req.rpc_func_no == 0x02u || req.rpc_func_no == 0x0Cu ||
                                      req.rpc_func_no == 0x0Du);
            if (is_read_cmd && req.send_size >= 12u && ee_rdram_ != nullptr) {
                const uint32_t lba        = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 0u);
                const uint32_t sectors    = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 4u);
                const uint32_t ee_dst_arg = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 8u);

                const uint32_t dst_phys = ((ee_dst_arg != 0u) ? ee_dst_arg : req.ee_recv_addr) & 0x01FFFFFFu;
                const std::size_t byte_len = static_cast<std::size_t>(sectors) * CdvdVfs::kSectorUserBytes;
                bool ok = false;
                if (sectors > 0u && static_cast<std::size_t>(dst_phys) + byte_len <= ee_rdram_size_) {
                    ok = cdvd_.read_sectors(lba, sectors, ee_rdram_ + dst_phys);
                }
                // Clear Sony libcdvd head/tail fixup lengths in work1 (+0x10) so _sceCdReadEnd does no stale copies.
                if (req.send_size >= 0x14u) {
                    const uint32_t work1 = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 0x10u);
                    const uint32_t w1_phys = work1 & 0x01FFFFFFu;
                    if (work1 != 0u && static_cast<std::size_t>(w1_phys) + 16u <= ee_rdram_size_) {
                        std::memset(ee_rdram_ + w1_phys, 0, 16u);
                    }
                }
                if (req.recv_size >= 4u) {
                    write_recv_u32(ok ? 1u : 0u);
                }
                comp.status_code = ok ? 0 : -1;
            } else if (req.rpc_func_no == 0x0Eu) {
                // Status/disk-ready query on N-cmd channel (must not equal 6 = reading/busy)
                write_recv_u32(0u);
            } else {
                write_recv_u32(1u);
            }
            break;
        }

        case SifServiceId::PadMan: {
            if (req.send_size == 0u || ee_rdram_ == nullptr) {
                write_recv_u32(1u);
                break;
            }
            const uint32_t port = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 0u);
            const uint32_t slot = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 4u);
            const uint32_t arg2 = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 8u);
            const uint32_t arg3 = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 12u);

            switch (req.rpc_func_no) {
                case pad_rpc::kInit:
                case pad_rpc::kOpen: {
                    const bool ok = pad_.open_port(port, slot, arg2);
                    pad_.vblank_dma_sync(ee_rdram_, ee_rdram_size_);
                    write_recv_u32(ok ? 1u : 0u);
                    comp.status_code = ok ? 0 : -1;
                    break;
                }
                case pad_rpc::kClose:
                    pad_.close_port(port, slot);
                    write_recv_u32(1u);
                    break;
                case pad_rpc::kSetMainMode:
                    pad_.set_main_mode(port, slot, static_cast<uint8_t>(arg2 & 0xFFu), arg3 != 0u);
                    pad_.vblank_dma_sync(ee_rdram_, ee_rdram_size_);
                    write_recv_u32(1u);
                    break;
                case pad_rpc::kSetActDirect:
                    pad_.set_actuators(port, slot, static_cast<uint8_t>(arg2 & 0xFFu), static_cast<uint8_t>(arg3 & 0xFFu));
                    write_recv_u32(1u);
                    break;
                case pad_rpc::kSync:
                    pad_.vblank_dma_sync(ee_rdram_, ee_rdram_size_);
                    write_recv_u32(6u); // PAD_STATE_STABLE
                    break;
                default:
                    pad_.vblank_dma_sync(ee_rdram_, ee_rdram_size_);
                    write_recv_u32(1u);
                    break;
            }
            break;
        }

        case SifServiceId::McServ: {
            if (req.send_size == 0u || ee_rdram_ == nullptr) {
                write_recv_u32(0u);
                break;
            }
            const uint32_t a0 = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 0u);
            const uint32_t a1 = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 4u);
            const uint32_t a2 = read_ee_u32(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 8u);

            switch (req.rpc_func_no) {
                case mc_rpc::kGetInfo: {
                    McCardInfo info{};
                    const bool ok = mc_.getinfo(a0, a1, info);
                    const int32_t reply[4] = { ok ? 0 : -1, info.card_type, info.free_clusters, info.formatted };
                    (void)write_recv_bytes(reply, sizeof(reply));
                    comp.status_code = ok ? 0 : -1;
                    break;
                }
                case mc_rpc::kOpen: {
                    const std::string path = (req.send_size > 12u)
                                                 ? read_ee_cstring(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 12u, req.send_size - 12u)
                                                 : std::string{};
                    const int32_t fd = mc_.open(a0, a1, path, a2);
                    write_recv_u32(static_cast<uint32_t>(fd));
                    comp.status_code = (fd >= 0) ? 0 : fd;
                    break;
                }
                case mc_rpc::kClose: {
                    const int32_t rc = mc_.close(static_cast<int32_t>(a0));
                    write_recv_u32(static_cast<uint32_t>(rc));
                    comp.status_code = rc;
                    break;
                }
                case mc_rpc::kRead: {
                    const int32_t  fd   = static_cast<int32_t>(a0);
                    const uint32_t size = a1;
                    const uint32_t dst  = a2 & 0x01FFFFFFu;
                    int32_t rd = -1;
                    if (size > 0u && static_cast<std::size_t>(dst) + size <= ee_rdram_size_) {
                        rd = mc_.read(fd, ee_rdram_ + dst, size);
                    }
                    write_recv_u32(static_cast<uint32_t>(rd));
                    comp.status_code = (rd >= 0) ? 0 : rd;
                    break;
                }
                case mc_rpc::kWrite: {
                    const int32_t  fd   = static_cast<int32_t>(a0);
                    const uint32_t size = a1;
                    const uint32_t src  = a2 & 0x01FFFFFFu;
                    int32_t wr = -1;
                    if (size > 0u && static_cast<std::size_t>(src) + size <= ee_rdram_size_) {
                        wr = mc_.write(fd, ee_rdram_ + src, size);
                    }
                    write_recv_u32(static_cast<uint32_t>(wr));
                    comp.status_code = (wr >= 0) ? 0 : wr;
                    break;
                }
                case mc_rpc::kMkdir: {
                    const std::string path = (req.send_size > 8u)
                                                 ? read_ee_cstring(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 8u, req.send_size - 8u)
                                                 : std::string{};
                    const int32_t rc = mc_.mkdir(a0, a1, path);
                    write_recv_u32(static_cast<uint32_t>(rc));
                    comp.status_code = rc;
                    break;
                }
                case mc_rpc::kFormat: {
                    const bool ok = mc_.format_card(a0, a1);
                    write_recv_u32(ok ? 0u : static_cast<uint32_t>(-1));
                    comp.status_code = ok ? 0 : -1;
                    break;
                }
                case mc_rpc::kRemove: {
                    const std::string path = (req.send_size > 8u)
                                                 ? read_ee_cstring(ee_rdram_, ee_rdram_size_, req.ee_send_addr + 8u, req.send_size - 8u)
                                                 : std::string{};
                    const int32_t rc = mc_.remove(a0, a1, path);
                    write_recv_u32(static_cast<uint32_t>(rc));
                    comp.status_code = rc;
                    break;
                }
                case mc_rpc::kFlush: {
                    const bool ok = mc_.flush(a0, a1);
                    write_recv_u32(ok ? 0u : static_cast<uint32_t>(-1));
                    comp.status_code = ok ? 0 : -1;
                    break;
                }
                default:
                    write_recv_u32(0u);
                    break;
            }
            break;
        }

        case SifServiceId::LibSd: {
            const uint8_t* send_ptr = nullptr;
            uint32_t       send_len = 0u;
            if (ee_rdram_ != nullptr && req.send_size > 0u) {
                const uint32_t sp = req.ee_send_addr & 0x01FFFFFFu;
                if (static_cast<std::size_t>(sp) + req.send_size <= ee_rdram_size_) {
                    send_ptr = ee_rdram_ + sp;
                    send_len = req.send_size;
                }
            }
            uint8_t* recv_ptr = nullptr;
            uint32_t recv_len = 0u;
            if (ee_rdram_ != nullptr && req.recv_size > 0u) {
                const uint32_t rp = req.ee_recv_addr & 0x01FFFFFFu;
                if (static_cast<std::size_t>(rp) + req.recv_size <= ee_rdram_size_) {
                    recv_ptr = ee_rdram_ + rp;
                    recv_len = req.recv_size;
                }
            }
            uint32_t written = 0u;
            comp.status_code = spu2_.handle_libsd_rpc(req.rpc_func_no, send_ptr, send_len, recv_ptr, recv_len, written);
            comp.bytes_written = written;
            break;
        }

        default:
            comp.status_code = -1;
            break;
    }

    return comp;
}

// ============================================================================
// Unified Per-Frame Tick (< 0.15 ms/frame combined IOP + SPU2 AVX2)
// ============================================================================
void IopSubsystem::step_threads(uint32_t slice_cycles, uint32_t max_slices) noexcept {
    const uint32_t slice = std::min<uint32_t>(slice_cycles, 65536u);
    for (uint32_t s = 0u; s < max_slices && core_.has_runnable_threads(); ++s) {
        if (core_.current_thread_id() == 0) {
            if (!core_.reschedule(active_state_)) break;
        } else if (IopThread* cur = core_.get_thread(core_.current_thread_id())) {
            if (cur->status == IopThreadState::Running || cur->status == IopThreadState::Ready) {
                cur->status = IopThreadState::Running;
                active_state_ = cur->ctx;
                active_state_.halted = 0u;
            } else if (!core_.reschedule(active_state_)) {
                break;
            }
        }
        if (core_.current_thread_id() <= 0 || active_state_.halted) break;
        (void)jit_.run_cycles(core_, active_state_, slice);
        if (IopThread* cur = core_.get_thread(core_.current_thread_id())) {
            if (cur->status == IopThreadState::Running) {
                cur->ctx = active_state_;
            }
        }
    }
}

void IopSubsystem::run_frame(uint32_t    iop_cycles,
                             std::size_t audio_frames,
                             int16_t*    out_pcm16_lr,
                             float*      out_float32_lr) noexcept {
    // 1. Advance IOP hardware timers & wake delayed threads
    core_.step_timers(iop_cycles);

    // 2. Cooperatively step active/ready IOP threads via R3000aMiniJit (zero cost when idle)
    step_threads(iop_cycles, 1u);

    // 3. Sync DualShock 2 DMA state directly into EE RDRAM
    if (ee_rdram_ != nullptr && ee_rdram_size_ > 0u) {
        pad_.vblank_dma_sync(ee_rdram_, ee_rdram_size_);
    }

    // 4. Signal VBlank start + end to wake WaitVblank threads & set INTC flags
    core_.signal_vblank(false);
    core_.signal_vblank(true);

    // 5. Mix 48 kHz stereo audio via SPU2 AVX2
    if (audio_frames > 0u) {
        spu2_.mix_stereo_frames(audio_frames, out_pcm16_lr, out_float32_lr);
    }
}

// ============================================================================
// PS2S v1.1 IOPM & SPU2 Serialization / Atomic Validation / Restore
// ============================================================================
void IopSubsystem::serialize_iopm_chunk(std::vector<uint8_t>& out) const {
    out.clear();
    std::vector<uint8_t> core_blob;
    core_.serialize_state(core_blob);

    out.reserve(core_blob.size() + 4096u);
    SubBinWriter w(out);
    w.write(kIopmChunkMagic);
    w.write(kIopmChunkVersion);
    w.write(static_cast<uint32_t>(core_blob.size()));
    w.write_bytes(core_blob.data(), core_blob.size());
    w.write(active_state_);

    w.write(static_cast<uint32_t>(loaded_modules_.size()));
    for (const auto& mod : loaded_modules_) {
        w.write_str(mod.name);
        w.write(mod.fnv1a_hash);
        w.write(mod.version);
        w.write(mod.base_addr);
        w.write(mod.image_size);
        w.write(mod.entry_addr);
        w.write(mod.gp_addr);
        w.write(mod.text_size);
        w.write(mod.data_size);
        w.write(mod.bss_size);
        w.write(mod.relocs_applied);
        w.write(mod.exports_linked);
        w.write(mod.imports_linked);
        w.write(mod.start_return_code);
        w.write(static_cast<uint8_t>(mod.resident ? 1u : 0u));
        w.write(static_cast<uint8_t>(mod.export_only ? 1u : 0u));
    }
}

void IopSubsystem::serialize_spu2_chunk(std::vector<uint8_t>& out) const {
    spu2_.serialize_state(out);
}

bool IopSubsystem::validate_iopm_chunk(const uint8_t* data, std::size_t size) const noexcept {
    if (data == nullptr || size < 12u) return false;
    SubBinReader r(data, size);
    uint32_t magic = 0u, ver = 0u, core_len = 0u;
    if (!r.read(magic) || !r.read(ver) || !r.read(core_len) ||
        magic != kIopmChunkMagic || ver != kIopmChunkVersion ||
        core_len < IopCore::kRamSize || !r.skip_bytes(core_len)) {
        return false;
    }
    R3000aState st{};
    uint32_t mod_cnt = 0u;
    if (!r.read(st) || !r.read(mod_cnt) || mod_cnt > 1024u) return false;
    for (uint32_t i = 0u; i < mod_cnt; ++i) {
        uint32_t name_len = 0u;
        if (!r.read(name_len) || name_len > 256u || !r.skip_bytes(name_len)) return false;
        // 1*u64 + 1*u16 + 10*u32 + 1*i32 + 2*u8 = 56 bytes
        if (!r.skip_bytes(8u + 2u + 10u * 4u + 4u + 2u)) return false;
    }
    return true;
}

bool IopSubsystem::validate_spu2_chunk(const uint8_t* data, std::size_t size) const noexcept {
    if (data == nullptr || size < (8u + Spu2Avx2::kSoundRamBytes + sizeof(Spu2VoiceBankSoA))) {
        return false;
    }
    uint32_t magic = 0u, ver = 0u;
    std::memcpy(&magic, data, 4u);
    std::memcpy(&ver, data + 4u, 4u);
    return (magic == 0x32555053u && ver == 1u);
}

bool IopSubsystem::deserialize_iopm_chunk(const uint8_t* data, std::size_t size) {
    if (data == nullptr || size < 12u) return false;
    SubBinReader r(data, size);

    uint32_t magic = 0u, ver = 0u, core_len = 0u;
    if (!r.read(magic) || !r.read(ver) || !r.read(core_len) ||
        magic != kIopmChunkMagic || ver != kIopmChunkVersion ||
        core_len > r.remaining()) {
        return false;
    }

    const uint8_t* core_ptr = r.cur();
    if (!r.skip_bytes(core_len)) return false;

    R3000aState staged_state{};
    uint32_t    mod_cnt = 0u;
    if (!r.read(staged_state) || !r.read(mod_cnt) || mod_cnt > 1024u) return false;

    std::vector<LoadedIrxModule> staged_mods(mod_cnt);
    for (uint32_t i = 0u; i < mod_cnt; ++i) {
        auto& mod = staged_mods[i];
        uint8_t res_b = 0u, exp_b = 0u;
        if (!r.read_str(mod.name, 256u) || !r.read(mod.fnv1a_hash) || !r.read(mod.version) || !r.read(mod.base_addr) ||
            !r.read(mod.image_size) || !r.read(mod.entry_addr) || !r.read(mod.gp_addr) ||
            !r.read(mod.text_size) || !r.read(mod.data_size) || !r.read(mod.bss_size) ||
            !r.read(mod.relocs_applied) || !r.read(mod.exports_linked) || !r.read(mod.imports_linked) ||
            !r.read(mod.start_return_code) || !r.read(res_b) || !r.read(exp_b)) {
            return false;
        }
        mod.resident    = (res_b != 0u);
        mod.export_only = (exp_b != 0u);
    }

    if (!core_.deserialize_state(core_ptr, core_len)) {
        return false;
    }

    active_state_   = staged_state;
    loaded_modules_ = std::move(staged_mods);

    // Mandatory post-restore JIT/SMC cache invalidation & code-hook rebinding
    core_.bump_all_page_generations();
    jit_.flush_cache();
    resolve_all_code_hooks();
    wire_callbacks();
    return true;
}

bool IopSubsystem::deserialize_spu2_chunk(const uint8_t* data, std::size_t size) {
    return spu2_.deserialize_state(data, size);
}

} // namespace ps2::iop
