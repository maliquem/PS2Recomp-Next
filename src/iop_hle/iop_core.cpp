// src/iop_hle/iop_core.cpp
#include "iop_hle/iop_core.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2::iop {

namespace {

inline constexpr uint32_t kIopRamPhysMask = 0x1FFFFFFFu;

[[nodiscard]] inline uint32_t align_up(uint32_t v, uint32_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

[[nodiscard]] std::string read_fixed_lib_name(const uint8_t* ram, uint32_t phys) {
    std::string s;
    s.reserve(8u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (phys + i >= IopCore::kRamSize) break;
        const char ch = static_cast<char>(ram[phys + i]);
        if (ch == '\0') break;
        s.push_back(ch);
    }
    while (!s.empty() && s.back() == ' ') {
        s.pop_back();
    }
    return s;
}

[[nodiscard]] uint32_t read_u32_ram(const uint8_t* ram, uint32_t phys) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, ram + phys, sizeof(v));
    return v;
}

[[nodiscard]] uint16_t read_u16_ram(const uint8_t* ram, uint32_t phys) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, ram + phys, sizeof(v));
    return v;
}

// Sony IOP sysclib ctype table flags (standard BSD/PS2 bitmask)
[[nodiscard]] uint8_t iop_ctype_flags(uint8_t c) noexcept {
    uint8_t f = 0u;
    if (c >= '0' && c <= '9') f |= 0x04u; // _N
    if (c >= 'A' && c <= 'Z') f |= 0x01u; // _U
    if (c >= 'a' && c <= 'z') f |= 0x02u; // _L
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') f |= 0x08u; // _S
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f')) f |= 0x40u; // _X
    if (c < 0x20u || c == 0x7Fu) f |= 0x20u; // _C
    if (c >= 0x21u && c <= 0x7Eu && (f & 0x07u) == 0u) f |= 0x10u; // _P
    return f;
}

void hle_thread_exit_thunk(IopCore& core, R3000aState& s, uint16_t /*ord*/) {
    core.exit_current_thread(s, false);
}

} // namespace

IopCore::IopCore()
    : ram_and_gen_((kRamSize / 4u) + kPageCount, 0u),
      stub_thunk_map_(kStubMapEntries, 0u) {
    reset();
}

void IopCore::reset() {
    std::fill(ram_and_gen_.begin(), ram_and_gen_.end(), 0u);
    uint32_t* gen = page_generation_data();
    for (std::size_t i = 0u; i < kPageCount; ++i) {
        gen[i] = 1u;
    }

    scratchpad_.fill(0u);
    spu2_shadow_.fill(0u);
    std::fill(stub_thunk_map_.begin(), stub_thunk_map_.end(), 0u);
    import_thunks_.clear();
    import_thunks_.push_back(ImportThunkEntry{}); // ID 0 sentinel (normal instruction)
    export_tables_.clear();
    hle_libraries_.clear();

    i_stat_  = 0u;
    i_mask_  = 0u;
    i_ctrl_  = 1u;
    dpcr_    = 0x07777777u;
    dicr_    = 0u;
    dpcr2_   = 0x07777777u;
    dicr2_   = 0u;
    dmacen_  = 1u;
    for (auto& ch : dmac_channels_) ch = IopDmacChannel{};
    for (std::size_t i = 0u; i < kHardTimers; ++i) {
        timers_[i] = IopHardTimer{};
        timers_[i].is_32bit = (i >= 3u);
    }
    sif_regs_.fill(0u);
    system_cycles_          = 0u;
    icache_flush_count_     = 0u;
    total_thunk_calls_      = 0u;
    unresolved_thunk_calls_ = 0u;
    in_intr_context_        = false;
    sif_initialized_        = false;
    next_sif_dma_id_        = 1u;
    last_cd_error_          = 0;

    sysmem_free_.clear();
    sysmem_used_.clear();
    sysmem_free_.push_back(MemBlock{kSysmemBase, kSysmemEnd - kSysmemBase});
    heaps_.clear();

    for (auto& t : threads_) t = IopThread{};
    current_thread_id_ = 0;

    semas_.clear();
    semas_.emplace_back(); // 1-based IDs
    evfs_.clear();
    evfs_.emplace_back();
    mbxs_.clear();
    mbxs_.emplace_back();
    fpls_.clear();
    fpls_.emplace_back();
    vpls_.clear();
    vpls_.emplace_back();
    for (auto& ih : intr_handlers_) ih = IntrHandlerSlot{};
    vblank_handlers_.clear();
    ioman_fds_.clear();
    ioman_fds_.resize(3u); // 0=stdin, 1=stdout, 2=stderr
    rpc_queue_threads_.clear();
    rpc_servers_.clear();
    sif_cmd_handlers_.clear();
    kprintf_log_.clear();

    register_builtin_libraries();

    // Install pre-linked thread-exit sentinel thunk at kThreadExitSentinel (0x00000100)
    ImportThunkEntry exit_thunk{};
    exit_thunk.lib_name       = "__exit";
    exit_thunk.import_version = 0x0101u;
    exit_thunk.ordinal        = 0u;
    exit_thunk.stub_phys_addr = kThreadExitSentinel;
    exit_thunk.hle_fn         = &hle_thread_exit_thunk;
    const uint16_t exit_id = static_cast<uint16_t>(import_thunks_.size());
    import_thunks_.push_back(std::move(exit_thunk));
    stub_thunk_map_[kThreadExitSentinel >> 2u] = exit_id;
}

void IopCore::bump_page_generation(uint32_t phys_addr, std::size_t len) noexcept {
    if (len == 0u || phys_addr >= kRamSize) return;
    const uint32_t end_addr = static_cast<uint32_t>(
        std::min<std::size_t>(kRamSize, static_cast<std::size_t>(phys_addr) + len));
    const uint32_t first_page = phys_addr >> 12u;
    const uint32_t last_page  = (end_addr - 1u) >> 12u;
    uint32_t* gen = page_generation_data();
    for (uint32_t p = first_page; p <= last_page; ++p) {
        if (++gen[p] == 0u) {
            gen[p] = 1u;
        }
    }
}

void IopCore::bump_all_page_generations() noexcept {
    uint32_t* gen = page_generation_data();
    for (std::size_t p = 0u; p < kPageCount; ++p) {
        if (++gen[p] == 0u) {
            gen[p] = 1u;
        }
    }
}

// ============================================================================
// Memory & Hardware I/O Bus
// ============================================================================
uint8_t IopCore::read8(uint32_t vaddr) noexcept {
    const uint32_t phys = vaddr & kIopRamPhysMask;
    if (phys < kRamSize) {
        return ram()[phys];
    }
    if (phys >= kScratchpadBase && phys < kScratchpadBase + kScratchpadSize) {
        return scratchpad_[phys - kScratchpadBase];
    }
    const uint32_t w = read32(vaddr & ~3u);
    return static_cast<uint8_t>((w >> ((vaddr & 3u) * 8u)) & 0xFFu);
}

uint16_t IopCore::read16(uint32_t vaddr) noexcept {
    const uint32_t phys = (vaddr & kIopRamPhysMask) & ~1u;
    if (phys < kRamSize) {
        uint16_t v = 0u;
        std::memcpy(&v, ram() + phys, sizeof(v));
        return v;
    }
    if (phys >= kScratchpadBase && phys + 2u <= kScratchpadBase + kScratchpadSize) {
        uint16_t v = 0u;
        std::memcpy(&v, scratchpad_.data() + (phys - kScratchpadBase), sizeof(v));
        return v;
    }
    if (phys >= 0x1F900000u && phys < 0x1F900800u) {
        if (spu2_mmio_cb_.read16 != nullptr) {
            return spu2_mmio_cb_.read16(spu2_mmio_cb_.user, phys);
        }
        return spu2_shadow_[(phys - 0x1F900000u) >> 1u];
    }
    const uint32_t w = read32(vaddr & ~3u);
    return static_cast<uint16_t>((w >> ((vaddr & 2u) * 8u)) & 0xFFFFu);
}

uint32_t IopCore::read32(uint32_t vaddr) noexcept {
    const uint32_t phys = (vaddr & kIopRamPhysMask) & ~3u;
    if (phys < kRamSize) {
        uint32_t v = 0u;
        std::memcpy(&v, ram() + phys, sizeof(v));
        return v;
    }
    if (phys >= kScratchpadBase && phys + 4u <= kScratchpadBase + kScratchpadSize) {
        uint32_t v = 0u;
        std::memcpy(&v, scratchpad_.data() + (phys - kScratchpadBase), sizeof(v));
        return v;
    }
    if (phys >= 0x1F900000u && phys < 0x1F900800u) {
        const uint32_t lo = read16(phys);
        const uint32_t hi = read16(phys + 2u);
        return lo | (hi << 16u);
    }
    // INTC
    if (phys == 0x1F801070u) return i_stat_;
    if (phys == 0x1F801074u) return i_mask_;
    if (phys == 0x1F801078u) {
        const uint32_t prev = i_ctrl_;
        i_ctrl_ = 0u; // IOP hardware atomic read-and-clear
        return prev;
    }
    // DMAC channels 0..6
    if (phys >= 0x1F801080u && phys < 0x1F8010F0u) {
        const std::size_t ch  = (phys - 0x1F801080u) >> 4u;
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) return dmac_channels_[ch].madr;
        if (reg == 0x4u) return dmac_channels_[ch].bcr;
        if (reg == 0x8u) return dmac_channels_[ch].chcr;
        return dmac_channels_[ch].tadr;
    }
    if (phys == 0x1F8010F0u) return dpcr_;
    if (phys == 0x1F8010F4u) return dicr_;
    // DMAC channels 7..13
    if (phys >= 0x1F801500u && phys < 0x1F801570u) {
        const std::size_t ch  = 7u + ((phys - 0x1F801500u) >> 4u);
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) return dmac_channels_[ch].madr;
        if (reg == 0x4u) return dmac_channels_[ch].bcr;
        if (reg == 0x8u) return dmac_channels_[ch].chcr;
        return dmac_channels_[ch].tadr;
    }
    if (phys == 0x1F801570u) return dpcr2_;
    if (phys == 0x1F801574u) return dicr2_;
    if (phys == 0x1F801578u) return dmacen_;
    // Timers 0..2 (16-bit)
    if (phys >= 0x1F801100u && phys < 0x1F801130u) {
        const std::size_t idx = (phys - 0x1F801100u) >> 4u;
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) return timers_[idx].count & 0xFFFFu;
        if (reg == 0x4u) {
            const uint32_t m = timers_[idx].mode;
            timers_[idx].mode &= ~(0x1800u); // Clear compare/overflow flags on read
            return m;
        }
        if (reg == 0x8u) return timers_[idx].target & 0xFFFFu;
    }
    // Timers 3..5 (32-bit)
    if (phys >= 0x1F801480u && phys < 0x1F8014B0u) {
        const std::size_t idx = 3u + ((phys - 0x1F801480u) >> 4u);
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) return timers_[idx].count;
        if (reg == 0x4u) {
            const uint32_t m = timers_[idx].mode;
            timers_[idx].mode &= ~(0x1800u);
            return m;
        }
        if (reg == 0x8u) return timers_[idx].target;
    }
    // SIF Registers (0x1D000000..0x1D00007F)
    if (phys >= 0x1D000000u && phys < 0x1D000080u) {
        const std::size_t idx = (phys - 0x1D000000u) >> 4u;
        if (idx < sif_regs_.size()) return sif_regs_[idx];
    }
    return 0u;
}

void IopCore::write8(uint32_t vaddr, uint8_t val) noexcept {
    const uint32_t phys = vaddr & kIopRamPhysMask;
    if (phys < kRamSize) {
        ram()[phys] = val;
        bump_page_generation(phys, 1u);
        return;
    }
    if (phys >= kScratchpadBase && phys < kScratchpadBase + kScratchpadSize) {
        scratchpad_[phys - kScratchpadBase] = val;
        return;
    }
    const uint32_t aligned = vaddr & ~3u;
    const uint32_t shift   = (vaddr & 3u) * 8u;
    const uint32_t old_w   = read32(aligned);
    write32(aligned, (old_w & ~(0xFFu << shift)) | (static_cast<uint32_t>(val) << shift));
}

void IopCore::write16(uint32_t vaddr, uint16_t val) noexcept {
    const uint32_t phys = (vaddr & kIopRamPhysMask) & ~1u;
    if (phys < kRamSize) {
        std::memcpy(ram() + phys, &val, sizeof(val));
        bump_page_generation(phys, 2u);
        return;
    }
    if (phys >= kScratchpadBase && phys + 2u <= kScratchpadBase + kScratchpadSize) {
        std::memcpy(scratchpad_.data() + (phys - kScratchpadBase), &val, sizeof(val));
        return;
    }
    if (phys >= 0x1F900000u && phys < 0x1F900800u) {
        spu2_shadow_[(phys - 0x1F900000u) >> 1u] = val;
        if (spu2_mmio_cb_.write16 != nullptr) {
            spu2_mmio_cb_.write16(spu2_mmio_cb_.user, phys, val);
        }
        return;
    }
    const uint32_t aligned = vaddr & ~3u;
    const uint32_t shift   = (vaddr & 2u) * 8u;
    const uint32_t old_w   = read32(aligned);
    write32(aligned, (old_w & ~(0xFFFFu << shift)) | (static_cast<uint32_t>(val) << shift));
}

void IopCore::write32(uint32_t vaddr, uint32_t val) noexcept {
    const uint32_t phys = (vaddr & kIopRamPhysMask) & ~3u;
    if (phys < kRamSize) {
        std::memcpy(ram() + phys, &val, sizeof(val));
        bump_page_generation(phys, 4u);
        return;
    }
    if (phys >= kScratchpadBase && phys + 4u <= kScratchpadBase + kScratchpadSize) {
        std::memcpy(scratchpad_.data() + (phys - kScratchpadBase), &val, sizeof(val));
        return;
    }
    if (phys >= 0x1F900000u && phys < 0x1F900800u) {
        write16(phys, static_cast<uint16_t>(val & 0xFFFFu));
        write16(phys + 2u, static_cast<uint16_t>((val >> 16u) & 0xFFFFu));
        return;
    }
    // INTC
    if (phys == 0x1F801070u) {
        i_stat_ &= val; // Authentic PS1/IOP write-AND-acknowledge!
        return;
    }
    if (phys == 0x1F801074u) {
        i_mask_ = val;
        return;
    }
    if (phys == 0x1F801078u) {
        i_ctrl_ = val & 1u;
        return;
    }
    // DMAC channels 0..6
    if (phys >= 0x1F801080u && phys < 0x1F8010F0u) {
        const std::size_t ch  = (phys - 0x1F801080u) >> 4u;
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) {
            dmac_channels_[ch].madr = val & 0x00FFFFFFu;
        } else if (reg == 0x4u) {
            dmac_channels_[ch].bcr = val;
        } else if (reg == 0x8u) {
            dmac_channels_[ch].chcr = val;
            if ((val & (1u << 24u)) != 0u) {
                if (dmac_cb_.on_channel_start != nullptr) {
                    dmac_cb_.on_channel_start(dmac_cb_.user, *this, static_cast<uint32_t>(ch));
                }
                dmac_channels_[ch].chcr &= ~(1u << 24u);
                if ((dicr_ & (1u << (16u + ch))) != 0u) {
                    dicr_ |= (1u << (24u + ch));
                    if ((dicr_ & (1u << 23u)) != 0u) {
                        dicr_ |= (1u << 31u);
                        raise_irq(3u);
                    }
                }
            }
        } else {
            dmac_channels_[ch].tadr = val & 0x00FFFFFFu;
        }
        return;
    }
    if (phys == 0x1F8010F0u) {
        dpcr_ = val;
        return;
    }
    if (phys == 0x1F8010F4u) {
        const uint32_t ack = val & 0x7F000000u;
        dicr_ = (dicr_ & ~ack & 0x7F000000u) | (val & 0x00FFFFFFu);
        if ((dicr_ & (1u << 23u)) != 0u && ((dicr_ >> 24u) & ((dicr_ >> 16u) & 0x7Fu)) != 0u) {
            dicr_ |= (1u << 31u);
        } else {
            dicr_ &= ~(1u << 31u);
        }
        return;
    }
    // DMAC channels 7..13
    if (phys >= 0x1F801500u && phys < 0x1F801570u) {
        const std::size_t ch  = 7u + ((phys - 0x1F801500u) >> 4u);
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) {
            dmac_channels_[ch].madr = val & 0x00FFFFFFu;
        } else if (reg == 0x4u) {
            dmac_channels_[ch].bcr = val;
        } else if (reg == 0x8u) {
            dmac_channels_[ch].chcr = val;
            if ((val & (1u << 24u)) != 0u) {
                if (dmac_cb_.on_channel_start != nullptr) {
                    dmac_cb_.on_channel_start(dmac_cb_.user, *this, static_cast<uint32_t>(ch));
                }
                dmac_channels_[ch].chcr &= ~(1u << 24u);
                const uint32_t sub = static_cast<uint32_t>(ch - 7u);
                if (sub < 6u && (dicr2_ & (1u << (16u + sub))) != 0u) {
                    dicr2_ |= (1u << (24u + sub));
                    raise_irq(3u);
                }
            }
        } else {
            dmac_channels_[ch].tadr = val & 0x00FFFFFFu;
        }
        return;
    }
    if (phys == 0x1F801570u) {
        dpcr2_ = val;
        return;
    }
    if (phys == 0x1F801574u) {
        const uint32_t ack = val & 0x3F000000u;
        dicr2_ = (dicr2_ & ~ack & 0x3F000000u) | (val & 0x00FFFFFFu);
        return;
    }
    if (phys == 0x1F801578u) {
        dmacen_ = val;
        return;
    }
    // Timers 0..2
    if (phys >= 0x1F801100u && phys < 0x1F801130u) {
        const std::size_t idx = (phys - 0x1F801100u) >> 4u;
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) timers_[idx].count = val & 0xFFFFu;
        else if (reg == 0x4u) {
            timers_[idx].mode    = (val & 0x3FFu) | (1u << 10u);
            timers_[idx].count   = 0u;
            timers_[idx].running = true;
            if (idx == 2u && ((val >> 9u) & 1u) != 0u) timers_[idx].prescale = 8u;
            else timers_[idx].prescale = 1u;
        } else if (reg == 0x8u) timers_[idx].target = val & 0xFFFFu;
        return;
    }
    // Timers 3..5
    if (phys >= 0x1F801480u && phys < 0x1F8014B0u) {
        const std::size_t idx = 3u + ((phys - 0x1F801480u) >> 4u);
        const uint32_t    reg = phys & 0x0Fu;
        if (reg == 0x0u) timers_[idx].count = val;
        else if (reg == 0x4u) {
            timers_[idx].mode    = (val & 0x3FFFu) | (1u << 10u);
            timers_[idx].count   = 0u;
            timers_[idx].running = true;
            const uint32_t ps = (val >> 13u) & 3u;
            timers_[idx].prescale = (ps == 1u) ? 8u : (ps == 2u ? 16u : (ps == 3u ? 256u : 1u));
        } else if (reg == 0x8u) timers_[idx].target = val;
        return;
    }
    // SIF Registers
    if (phys >= 0x1D000000u && phys < 0x1D000080u) {
        const std::size_t idx = (phys - 0x1D000000u) >> 4u;
        if (idx < sif_regs_.size()) {
            if (idx == 2u) {
                sif_regs_[2u] &= ~val; // MSFLG clear bits from IOP side
            } else if (idx == 3u) {
                sif_regs_[3u] |= val;  // SMFLG set bits from IOP side
            } else {
                sif_regs_[idx] = val;
            }
        }
    }
}

bool IopCore::read_bytes(uint32_t vaddr, void* dst, std::size_t len) noexcept {
    if (len == 0u) return true;
    if (dst == nullptr) return false;
    const uint32_t phys = vaddr & kIopRamPhysMask;
    if (phys < kRamSize && static_cast<std::size_t>(phys) + len <= kRamSize) {
        std::memcpy(dst, ram() + phys, len);
        return true;
    }
    auto* out = static_cast<uint8_t*>(dst);
    for (std::size_t i = 0u; i < len; ++i) {
        out[i] = read8(vaddr + static_cast<uint32_t>(i));
    }
    return true;
}

bool IopCore::write_bytes(uint32_t vaddr, const void* src, std::size_t len) noexcept {
    if (len == 0u) return true;
    if (src == nullptr) return false;
    const uint32_t phys = vaddr & kIopRamPhysMask;
    if (phys < kRamSize && static_cast<std::size_t>(phys) + len <= kRamSize) {
        std::memcpy(ram() + phys, src, len);
        bump_page_generation(phys, len);
        return true;
    }
    const auto* in = static_cast<const uint8_t*>(src);
    for (std::size_t i = 0u; i < len; ++i) {
        write8(vaddr + static_cast<uint32_t>(i), in[i]);
    }
    return true;
}

std::string IopCore::read_cstring(uint32_t vaddr, std::size_t max_len) const {
    const uint32_t phys = vaddr & kIopRamPhysMask;
    std::string out;
    if (phys >= kRamSize) return out;
    const uint8_t* r = ram();
    for (std::size_t i = 0u; i < max_len && (phys + i) < kRamSize; ++i) {
        const char ch = static_cast<char>(r[phys + i]);
        if (ch == '\0') break;
        out.push_back(ch);
    }
    return out;
}

void IopCore::step_timers(uint32_t iop_cycles) noexcept {
    system_cycles_ += iop_cycles;

    static constexpr uint32_t kTimerIrqBits[kHardTimers] = {4u, 5u, 6u, 14u, 15u, 16u};
    for (std::size_t i = 0u; i < kHardTimers; ++i) {
        auto& t = timers_[i];
        if (!t.running) continue;
        const uint32_t ps = (t.prescale > 0u) ? t.prescale : 1u;
        const uint64_t total_sub = static_cast<uint64_t>(t.sub_acc) + iop_cycles;
        const uint64_t ticks = total_sub / ps;
        t.sub_acc = static_cast<uint32_t>(total_sub % ps);
        if (ticks == 0u) continue;

        const uint64_t prev = t.count;
        const uint64_t next = prev + ticks;
        const uint64_t limit = t.is_32bit ? 0x100000000ULL : 0x10000ULL;

        if (t.target > 0u && prev < t.target && next >= t.target) {
            t.mode |= (1u << 11u); // Compare reached
            if ((t.mode & (1u << 4u)) != 0u) {
                raise_irq(kTimerIrqBits[i]);
            }
            if ((t.mode & (1u << 3u)) != 0u) { // Reset on target
                t.count = static_cast<uint32_t>((next - t.target) % t.target);
                continue;
            }
        }
        if (next >= limit) {
            t.mode |= (1u << 12u); // Overflow reached
            if ((t.mode & (1u << 5u)) != 0u) {
                raise_irq(kTimerIrqBits[i]);
            }
            t.count = static_cast<uint32_t>(next % limit);
        } else {
            t.count = static_cast<uint32_t>(next);
        }
    }

    // Wake any DelayThread waiters whose wake cycle elapsed
    for (auto& th : threads_) {
        if (th.status == IopThreadState::WaitDelay && system_cycles_ >= th.delay_wake_cycle) {
            th.status = IopThreadState::Ready;
        }
    }
}

void IopCore::signal_vblank(bool is_end) noexcept {
    raise_irq(is_end ? 11u : 0u);
    for (auto& th : threads_) {
        if (th.status == IopThreadState::WaitVblank) {
            const bool want_end = (th.wait_obj_id != 0);
            if (want_end == is_end) {
                th.status = IopThreadState::Ready;
            }
        }
    }
}

void IopCore::raise_irq(uint32_t irq_bit) noexcept {
    if (irq_bit < 32u) {
        i_stat_ |= (1u << irq_bit);
    }
}

// ============================================================================
// O(1) Pre-Linked Sony 0x41C00000 / 0x41E00000 Registry
// ============================================================================
void IopCore::register_hle_library(std::string_view name, uint16_t version, HleImportFn fn) {
    for (auto& reg : hle_libraries_) {
        if (reg.name == name && (reg.version >> 8u) == (version >> 8u)) {
            if (version >= reg.version) {
                reg.version = version;
                reg.fn      = fn;
            }
            relink_existing_thunks(name, static_cast<uint16_t>(version >> 8u));
            return;
        }
    }
    hle_libraries_.push_back(HleLibraryReg{std::string(name), version, fn});
    relink_existing_thunks(name, static_cast<uint16_t>(version >> 8u));
}

HleImportFn IopCore::find_hle_library(std::string_view name, uint16_t major_ver) const noexcept {
    const HleLibraryReg* best = nullptr;
    for (const auto& reg : hle_libraries_) {
        if (reg.name == name && (reg.version >> 8u) == major_ver) {
            if (best == nullptr || reg.version > best->version) {
                best = &reg;
            }
        }
    }
    // Fallback: if major version 0 (wildcard) or minor mismatch, allow matching name with highest version
    if (best == nullptr) {
        for (const auto& reg : hle_libraries_) {
            if (reg.name == name) {
                if (best == nullptr || reg.version > best->version) {
                    best = &reg;
                }
            }
        }
    }
    return best != nullptr ? best->fn : nullptr;
}

uint32_t IopCore::query_export_table_phys(std::string_view name, uint16_t major_ver) const noexcept {
    const ExportTableEntry* best = nullptr;
    for (const auto& ex : export_tables_) {
        if (ex.lib_name == name && (major_ver == 0u || (ex.version >> 8u) == major_ver)) {
            if (best == nullptr || ex.version > best->version) {
                best = &ex;
            }
        }
    }
    return best != nullptr ? best->table_phys : 0u;
}

uint32_t IopCore::resolve_export_function(std::string_view name, uint16_t version, uint16_t ordinal) const noexcept {
    const uint16_t major = static_cast<uint16_t>(version >> 8u);
    const ExportTableEntry* best = nullptr;
    for (const auto& ex : export_tables_) {
        if (ex.lib_name == name && (ex.version >> 8u) == major) {
            if (best == nullptr || ex.version > best->version) {
                best = &ex;
            }
        }
    }
    if (best != nullptr && ordinal < best->fptrs.size()) {
        return best->fptrs[ordinal];
    }
    return 0u;
}

void IopCore::relink_existing_thunks(std::string_view lib_name, uint16_t major_ver) {
    for (std::size_t i = 1u; i < import_thunks_.size(); ++i) {
        auto& tk = import_thunks_[i];
        if (tk.lib_name != lib_name) continue;
        if ((tk.import_version >> 8u) != major_ver) continue;
        const uint32_t guest_fn = resolve_export_function(tk.lib_name, tk.import_version, tk.ordinal);
        if (guest_fn != 0u) {
            tk.guest_export_addr = guest_fn;
        } else {
            tk.guest_export_addr = 0u;
            tk.hle_fn = find_hle_library(tk.lib_name, major_ver);
        }
    }
}

bool IopCore::register_export_table(uint32_t table_phys) {
    table_phys &= kIopRamPhysMask;
    if (table_phys + 24u > kRamSize || (table_phys & 3u) != 0u) return false;

    const uint8_t* r = ram();
    if (read_u32_ram(r, table_phys) != kExportMagic) return false;

    const uint16_t version = read_u16_ram(r, table_phys + 8u);
    const std::string name = read_fixed_lib_name(r, table_phys + 12u);
    if (name.empty()) return false;

    std::vector<uint32_t> fptrs{};
    for (uint32_t off = table_phys + 20u; off + 4u <= kRamSize; off += 4u) {
        const uint32_t fp = read_u32_ram(r, off);
        if (fp == 0u) break;
        fptrs.push_back(fp);
        if (fptrs.size() >= 1024u) break;
    }

    // Replace existing entry at same table_phys or add new
    for (auto& ex : export_tables_) {
        if (ex.table_phys == table_phys) {
            ex.lib_name = name;
            ex.version  = version;
            ex.fptrs    = std::move(fptrs);
            relink_existing_thunks(ex.lib_name, static_cast<uint16_t>(version >> 8u));
            return true;
        }
    }

    export_tables_.push_back(ExportTableEntry{name, version, table_phys, std::move(fptrs)});
    relink_existing_thunks(name, static_cast<uint16_t>(version >> 8u));
    return true;
}

bool IopCore::release_export_table(uint32_t table_phys) {
    table_phys &= kIopRamPhysMask;
    for (auto it = export_tables_.begin(); it != export_tables_.end(); ++it) {
        if (it->table_phys == table_phys) {
            const std::string name = it->lib_name;
            const uint16_t major   = static_cast<uint16_t>(it->version >> 8u);
            export_tables_.erase(it);
            relink_existing_thunks(name, major);
            return true;
        }
    }
    return false;
}

bool IopCore::link_import_table(uint32_t table_phys) {
    table_phys &= kIopRamPhysMask;
    if (table_phys + 28u > kRamSize || (table_phys & 3u) != 0u) return false;

    const uint8_t* r = ram();
    if (read_u32_ram(r, table_phys) != kImportMagic) return false;

    const uint16_t version = read_u16_ram(r, table_phys + 8u);
    const std::string name = read_fixed_lib_name(r, table_phys + 12u);
    if (name.empty()) return false;

    const uint16_t major = static_cast<uint16_t>(version >> 8u);
    const HleImportFn hle = find_hle_library(name, major);

    uint32_t linked = 0u;
    for (uint32_t stub = table_phys + 20u; stub + 8u <= kRamSize; stub += 8u) {
        const uint32_t insn0 = read_u32_ram(r, stub);
        const uint32_t insn1 = read_u32_ram(r, stub + 4u);
        if (insn0 == 0u) break;
        // Standard Sony import stub: jr $ra (0x03E00008); addiu $zero, $zero, ordinal (0x2400xxxx)
        if (insn0 != 0x03E00008u || (insn1 & 0xFFFF0000u) != 0x24000000u) {
            break;
        }
        const uint16_t ordinal = static_cast<uint16_t>(insn1 & 0xFFFFu);
        const uint32_t guest_fn = resolve_export_function(name, version, ordinal);

        uint16_t tid = stub_thunk_map_[stub >> 2u];
        if (tid == 0u) {
            if (import_thunks_.size() >= 65535u) return false;
            tid = static_cast<uint16_t>(import_thunks_.size());
            import_thunks_.push_back(ImportThunkEntry{});
        }
        auto& entry = import_thunks_[tid];
        entry.lib_name          = name;
        entry.import_version    = version;
        entry.ordinal           = ordinal;
        entry.stub_phys_addr    = stub;
        entry.hle_fn            = hle;
        entry.guest_export_addr = guest_fn;

        stub_thunk_map_[stub >> 2u] = tid;
        bump_page_generation(stub, 8u);
        ++linked;
    }
    return linked > 0u;
}

bool IopCore::dispatch_stub_thunk(uint16_t thunk_id, R3000aState& state) noexcept {
    const ImportThunkEntry* tk = get_thunk(thunk_id);
    if (tk == nullptr) return true;

    // Commit any pending load-delay slot before crossing a call boundary
    if (state.load_delay_reg != 0u) {
        if (state.load_delay_reg < 32u) {
            state.gpr[state.load_delay_reg] = state.load_delay_val;
        }
        state.load_delay_reg = 0u;
        state.load_delay_val = 0u;
    }
    state.in_branch_delay = 0u;
    ++total_thunk_calls_;

    // Guest-exported library function takes precedence over HLE stub
    if (tk->guest_export_addr != 0u) {
        state.pc      = tk->guest_export_addr;
        state.next_pc = state.pc + 4u;
        return !state.halted;
    }

    const uint32_t saved_pc = state.pc;
    const int32_t  saved_tid = current_thread_id_;

    if (tk->hle_fn != nullptr) {
        tk->hle_fn(*this, state, tk->ordinal);
    } else {
        ++unresolved_thunk_calls_;
        state.gpr[2] = 0u; // $v0 = 0
    }
    state.gpr[0] = 0u;

    // If HLE switched threads or halted the CPU, do not clobber state.pc with old $ra
    if (state.halted || current_thread_id_ != saved_tid || state.pc != saved_pc) {
        return !state.halted;
    }

    // Standard return to $ra (skipping the 2-instruction stub)
    state.pc      = state.gpr[31];
    state.next_pc = state.pc + 4u;
    return !state.halted;
}

// ============================================================================
// Sysmem Free-List Allocator (0x00030000 .. 0x001F0000)
// ============================================================================
uint32_t IopCore::alloc_sys_memory(int32_t mode, uint32_t size, uint32_t addr) {
    const uint32_t aligned_size = align_up(std::max<uint32_t>(size, 16u), 16u);
    if (mode == 0) { // ALLOC_FIRST (low)
        for (std::size_t i = 0u; i < sysmem_free_.size(); ++i) {
            auto& blk = sysmem_free_[i];
            if (blk.size >= aligned_size) {
                const uint32_t ret = blk.addr;
                blk.addr += aligned_size;
                blk.size -= aligned_size;
                if (blk.size == 0u) sysmem_free_.erase(sysmem_free_.begin() + static_cast<std::ptrdiff_t>(i));
                sysmem_used_.push_back(MemBlock{ret, aligned_size});
                return ret;
            }
        }
    } else if (mode == 1) { // ALLOC_LAST (high)
        for (std::size_t i = sysmem_free_.size(); i > 0u; --i) {
            auto& blk = sysmem_free_[i - 1u];
            if (blk.size >= aligned_size) {
                const uint32_t ret = blk.addr + blk.size - aligned_size;
                blk.size -= aligned_size;
                if (blk.size == 0u) sysmem_free_.erase(sysmem_free_.begin() + static_cast<std::ptrdiff_t>(i - 1u));
                sysmem_used_.push_back(MemBlock{ret, aligned_size});
                return ret;
            }
        }
    } else if (mode == 2) { // ALLOC_LATER (specific address)
        const uint32_t req = align_up(addr & kIopRamPhysMask, 16u);
        for (std::size_t i = 0u; i < sysmem_free_.size(); ++i) {
            const auto blk = sysmem_free_[i];
            if (req >= blk.addr && req + aligned_size <= blk.addr + blk.size) {
                sysmem_free_.erase(sysmem_free_.begin() + static_cast<std::ptrdiff_t>(i));
                if (req > blk.addr) {
                    sysmem_free_.push_back(MemBlock{blk.addr, req - blk.addr});
                }
                const uint32_t tail = req + aligned_size;
                if (tail < blk.addr + blk.size) {
                    sysmem_free_.push_back(MemBlock{tail, (blk.addr + blk.size) - tail});
                }
                std::sort(sysmem_free_.begin(), sysmem_free_.end(),
                          [](const MemBlock& a, const MemBlock& b) { return a.addr < b.addr; });
                sysmem_used_.push_back(MemBlock{req, aligned_size});
                return req;
            }
        }
    }
    return 0u;
}

int32_t IopCore::free_sys_memory(uint32_t ptr) {
    const uint32_t phys = ptr & kIopRamPhysMask;
    for (auto it = sysmem_used_.begin(); it != sysmem_used_.end(); ++it) {
        if (it->addr == phys) {
            const MemBlock freed = *it;
            sysmem_used_.erase(it);
            sysmem_free_.push_back(freed);
            std::sort(sysmem_free_.begin(), sysmem_free_.end(),
                      [](const MemBlock& a, const MemBlock& b) { return a.addr < b.addr; });
            // Coalesce adjacent free blocks
            std::vector<MemBlock> merged;
            merged.reserve(sysmem_free_.size());
            for (const auto& b : sysmem_free_) {
                if (!merged.empty() && merged.back().addr + merged.back().size == b.addr) {
                    merged.back().size += b.size;
                } else {
                    merged.push_back(b);
                }
            }
            sysmem_free_ = std::move(merged);
            return 0;
        }
    }
    return -1;
}

uint32_t IopCore::query_max_free_mem_size() const noexcept {
    uint32_t mx = 0u;
    for (const auto& b : sysmem_free_) {
        if (b.size > mx) mx = b.size;
    }
    return mx;
}

uint32_t IopCore::query_total_free_mem_size() const noexcept {
    uint32_t sum = 0u;
    for (const auto& b : sysmem_free_) {
        sum += b.size;
    }
    return sum;
}

// ============================================================================
// Cooperative IOP Multi-Threading
// ============================================================================
int32_t IopCore::create_thread(uint32_t attr, uint32_t option, uint32_t entry_pc, uint32_t stack_size, int32_t priority) {
    const uint32_t real_stack = align_up(std::max<uint32_t>(stack_size, 1024u), 16u);
    for (std::size_t i = 1u; i < kMaxThreads; ++i) {
        if (threads_[i].status == IopThreadState::Free) {
            const uint32_t stk = alloc_sys_memory(0, real_stack, 0u);
            if (stk == 0u) return -400; // KE_NO_MEMORY
            auto& th = threads_[i];
            th                  = IopThread{};
            th.id               = static_cast<int32_t>(i);
            th.status           = IopThreadState::Dormant;
            th.attr             = attr;
            th.option           = option;
            th.entry_pc         = entry_pc;
            th.stack_addr       = stk;
            th.stack_size       = real_stack;
            th.init_priority    = std::clamp(priority, 1, 126);
            th.current_priority = th.init_priority;
            return th.id;
        }
    }
    return -400;
}

int32_t IopCore::start_thread(int32_t thid, uint32_t arg, R3000aState* active_state) {
    if (thid <= 0 || thid >= static_cast<int32_t>(kMaxThreads)) return -407;
    auto& th = threads_[static_cast<std::size_t>(thid)];
    if (th.status != IopThreadState::Dormant) return -407;

    th.ctx.reset(th.entry_pc);
    th.ctx.gpr[4]  = arg;                                     // $a0
    th.ctx.gpr[29] = th.stack_addr + th.stack_size - 16u;     // $sp
    th.ctx.gpr[28] = (active_state != nullptr) ? active_state->gpr[28] : 0u; // $gp
    th.ctx.gpr[31] = kThreadExitSentinel;                     // $ra
    th.status      = IopThreadState::Ready;
    th.wakeup_count = 0;

    if (active_state != nullptr && current_thread_id_ > 0 && current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
        auto& cur = threads_[static_cast<std::size_t>(current_thread_id_)];
        if (th.current_priority < cur.current_priority) {
            // Save caller return state (post-call $v0=0, pc=$ra) before preempting
            active_state->gpr[2]  = 0u;
            active_state->pc      = active_state->gpr[31];
            active_state->next_pc = active_state->pc + 4u;
            cur.ctx               = *active_state;
            cur.status            = IopThreadState::Ready;
            current_thread_id_    = th.id;
            th.status             = IopThreadState::Running;
            *active_state         = th.ctx;
        }
    }
    return 0;
}

void IopCore::exit_current_thread(R3000aState& state, bool delete_self) {
    if (current_thread_id_ > 0 && current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
        auto& cur = threads_[static_cast<std::size_t>(current_thread_id_)];
        if (delete_self) {
            if (cur.stack_addr != 0u) (void)free_sys_memory(cur.stack_addr);
            cur = IopThread{};
        } else {
            cur.status = IopThreadState::Dormant;
        }
        current_thread_id_ = 0;
    }
    if (!reschedule(state)) {
        state.halted = 1u;
    }
}

void IopCore::wake_ready_thread(int32_t thid) noexcept {
    if (thid > 0 && thid < static_cast<int32_t>(kMaxThreads)) {
        threads_[static_cast<std::size_t>(thid)].status = IopThreadState::Ready;
    }
}

bool IopCore::reschedule(R3000aState& state) noexcept {
    int32_t best_id   = 0;
    int32_t best_prio = 999;
    for (std::size_t i = 1u; i < kMaxThreads; ++i) {
        if (threads_[i].status == IopThreadState::Ready && threads_[i].current_priority < best_prio) {
            best_prio = threads_[i].current_priority;
            best_id   = static_cast<int32_t>(i);
        }
    }
    if (best_id == 0) {
        state.halted = 1u;
        return false;
    }
    current_thread_id_ = best_id;
    auto& next = threads_[static_cast<std::size_t>(best_id)];
    next.status = IopThreadState::Running;
    state       = next.ctx;
    state.halted = 0u;
    return true;
}

bool IopCore::check_event_condition(uint32_t cur_bits, uint32_t pat, uint32_t mode, uint32_t& out_res) noexcept {
    const bool is_or = (mode & 0x01u) != 0u;
    const bool matched = is_or ? ((cur_bits & pat) != 0u) : ((cur_bits & pat) == pat);
    if (matched) {
        out_res = cur_bits;
    }
    return matched;
}

void IopCore::try_wake_evf_waiters(int32_t ef_id) noexcept {
    if (ef_id <= 0 || static_cast<std::size_t>(ef_id) >= evfs_.size()) return;
    auto& evf = evfs_[static_cast<std::size_t>(ef_id)];
    if (!evf.in_use) return;

    auto it = evf.waiters.begin();
    while (it != evf.waiters.end()) {
        const int32_t tid = *it;
        if (tid <= 0 || tid >= static_cast<int32_t>(kMaxThreads)) {
            it = evf.waiters.erase(it);
            continue;
        }
        auto& th = threads_[static_cast<std::size_t>(tid)];
        uint32_t res = 0u;
        if (th.status == IopThreadState::WaitEvent &&
            check_event_condition(evf.bits, th.wait_evf_pattern, th.wait_evf_mode, res)) {
            if (th.wait_res_ptr != 0u) write32(th.wait_res_ptr, res);
            if ((th.wait_evf_mode & 0x10u) != 0u) evf.bits = 0u; // WEF_CLEAR
            th.ctx.gpr[2] = 0u;
            th.status = IopThreadState::Ready;
            it = evf.waiters.erase(it);
        } else {
            ++it;
        }
    }
}

const RegisteredSifRpc* IopCore::find_registered_rpc(uint32_t sid) const noexcept {
    const auto it = rpc_servers_.find(sid);
    return (it != rpc_servers_.end()) ? &it->second : nullptr;
}

// ============================================================================
// Guest printf / sprintf Formatter (MIPS O32 ABI: $a0..$a3 then stack)
// ============================================================================
std::string IopCore::format_guest_printf(const R3000aState& s, uint32_t fmt_vaddr, uint32_t first_arg_gpr) const {
    const std::string fmt = read_cstring(fmt_vaddr, 512u);
    std::string out;
    out.reserve(fmt.size() + 32u);

    uint32_t arg_idx = first_arg_gpr; // 4=$a0, 5=$a1, 6=$a2, 7=$a3, >=8 -> stack at sp + (idx-4)*4
    auto next_arg = [&]() -> uint32_t {
        uint32_t v = 0u;
        if (arg_idx < 8u) {
            v = s.gpr[arg_idx];
        } else {
            const uint32_t stack_addr = s.gpr[29] + (arg_idx - 4u) * 4u;
            const uint32_t phys = (stack_addr & kIopRamPhysMask) & ~3u;
            if (phys + 4u <= kRamSize) {
                v = read_u32_ram(ram(), phys);
            }
        }
        ++arg_idx;
        return v;
    };

    for (std::size_t i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] != '%' || i + 1u >= fmt.size()) {
            out.push_back(fmt[i]);
            continue;
        }
        ++i;
        if (fmt[i] == '%') {
            out.push_back('%');
            continue;
        }
        // Skip flags/width/precision/length modifiers
        while (i < fmt.size() && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '#' || fmt[i] == '0')) ++i;
        while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9') ++i;
        if (i < fmt.size() && fmt[i] == '.') {
            ++i;
            while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9') ++i;
        }
        while (i < fmt.size() && (fmt[i] == 'l' || fmt[i] == 'h')) ++i;
        if (i >= fmt.size()) break;

        char buf[64]{};
        switch (fmt[i]) {
            case 'd':
            case 'i':
                std::snprintf(buf, sizeof(buf), "%d", static_cast<int32_t>(next_arg()));
                out.append(buf);
                break;
            case 'u':
                std::snprintf(buf, sizeof(buf), "%u", next_arg());
                out.append(buf);
                break;
            case 'x':
            case 'p':
                std::snprintf(buf, sizeof(buf), "%x", next_arg());
                out.append(buf);
                break;
            case 'X':
                std::snprintf(buf, sizeof(buf), "%X", next_arg());
                out.append(buf);
                break;
            case 'c':
                out.push_back(static_cast<char>(next_arg() & 0xFFu));
                break;
            case 's': {
                const uint32_t ptr = next_arg();
                out.append(ptr != 0u ? read_cstring(ptr, 512u) : "(null)");
                break;
            }
            default:
                out.push_back('%');
                out.push_back(fmt[i]);
                break;
        }
    }
    return out;
}

// ============================================================================
// Built-In 20 Sony IOP HLE Libraries
// ============================================================================
void IopCore::register_builtin_libraries() {
    register_hle_library("sysmem",   0x0101u, &IopCore::hle_sysmem);
    register_hle_library("heaplib",  0x0101u, &IopCore::hle_heaplib);
    register_hle_library("loadcore", 0x0101u, &IopCore::hle_loadcore);
    register_hle_library("intrman",  0x0102u, &IopCore::hle_intrman);
    register_hle_library("thbase",   0x0101u, &IopCore::hle_thbase);
    register_hle_library("thsemap",  0x0101u, &IopCore::hle_thsemap);
    register_hle_library("thevent",  0x0101u, &IopCore::hle_thevent);
    register_hle_library("thmsgbx",  0x0101u, &IopCore::hle_thmsgbx);
    register_hle_library("thfpool",  0x0101u, &IopCore::hle_thfpool);
    register_hle_library("thvpool",  0x0101u, &IopCore::hle_thvpool);
    register_hle_library("timrman",  0x0101u, &IopCore::hle_timrman);
    register_hle_library("vblank",   0x0101u, &IopCore::hle_vblank);
    register_hle_library("sysclib",  0x0101u, &IopCore::hle_sysclib);
    register_hle_library("stdio",    0x0101u, &IopCore::hle_stdio);
    register_hle_library("ioman",    0x0101u, &IopCore::hle_ioman);
    register_hle_library("modload",  0x0101u, &IopCore::hle_modload);
    register_hle_library("sifman",   0x0101u, &IopCore::hle_sifman);
    register_hle_library("sifcmd",   0x0101u, &IopCore::hle_sifcmd);
    register_hle_library("cdvdman",  0x0101u, &IopCore::hle_cdvdman);
    register_hle_library("libsd",    0x0101u, &IopCore::hle_libsd);
}

void IopCore::hle_sysmem(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::sysmem::kAllocSysMemory:
            s.gpr[2] = core.alloc_sys_memory(static_cast<int32_t>(s.gpr[4]), s.gpr[5], s.gpr[6]);
            break;
        case ord::sysmem::kFreeSysMemory:
            s.gpr[2] = static_cast<uint32_t>(core.free_sys_memory(s.gpr[4]));
            break;
        case ord::sysmem::kQueryMemSize:
            s.gpr[2] = core.query_mem_size();
            break;
        case ord::sysmem::kQueryMaxFreeMemSize:
            s.gpr[2] = core.query_max_free_mem_size();
            break;
        case ord::sysmem::kQueryTotalFreeMemSize:
            s.gpr[2] = core.query_total_free_mem_size();
            break;
        case ord::sysmem::kKprintf: {
            const std::string msg = core.format_guest_printf(s, s.gpr[4], 5u);
            core.kprintf_log_.append(msg);
            s.gpr[2] = static_cast<uint32_t>(msg.size());
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_heaplib(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::heaplib::kCreateHeap: {
            const uint32_t sz = align_up(std::max<uint32_t>(s.gpr[4], 256u), 16u);
            const uint32_t base = core.alloc_sys_memory(0, sz, 0u);
            if (base == 0u) {
                s.gpr[2] = 0u;
                return;
            }
            IopHeap h{};
            h.base_addr  = base;
            h.total_size = sz;
            h.free_list.push_back(MemBlock{base, sz});
            core.heaps_[base] = std::move(h);
            s.gpr[2] = base;
            break;
        }
        case ord::heaplib::kDeleteHeap: {
            const auto it = core.heaps_.find(s.gpr[4] & kIopRamPhysMask);
            if (it != core.heaps_.end()) {
                (void)core.free_sys_memory(it->second.base_addr);
                core.heaps_.erase(it);
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::heaplib::kAllocHeapMemory: {
            const auto it = core.heaps_.find(s.gpr[4] & kIopRamPhysMask);
            if (it == core.heaps_.end()) {
                s.gpr[2] = 0u;
                return;
            }
            auto& h = it->second;
            const uint32_t req = align_up(std::max<uint32_t>(s.gpr[5], 16u), 16u);
            s.gpr[2] = 0u;
            for (std::size_t i = 0u; i < h.free_list.size(); ++i) {
                if (h.free_list[i].size >= req) {
                    const uint32_t p = h.free_list[i].addr;
                    h.free_list[i].addr += req;
                    h.free_list[i].size -= req;
                    if (h.free_list[i].size == 0u) {
                        h.free_list.erase(h.free_list.begin() + static_cast<std::ptrdiff_t>(i));
                    }
                    h.used_list.push_back(MemBlock{p, req});
                    s.gpr[2] = p;
                    break;
                }
            }
            break;
        }
        case ord::heaplib::kFreeHeapMemory: {
            const auto it = core.heaps_.find(s.gpr[4] & kIopRamPhysMask);
            if (it == core.heaps_.end()) {
                s.gpr[2] = static_cast<uint32_t>(-1);
                return;
            }
            auto& h = it->second;
            const uint32_t ptr = s.gpr[5] & kIopRamPhysMask;
            s.gpr[2] = static_cast<uint32_t>(-1);
            for (auto ui = h.used_list.begin(); ui != h.used_list.end(); ++ui) {
                if (ui->addr == ptr) {
                    h.free_list.push_back(*ui);
                    h.used_list.erase(ui);
                    std::sort(h.free_list.begin(), h.free_list.end(),
                              [](const MemBlock& a, const MemBlock& b) { return a.addr < b.addr; });
                    std::vector<MemBlock> merged;
                    for (const auto& b : h.free_list) {
                        if (!merged.empty() && merged.back().addr + merged.back().size == b.addr) {
                            merged.back().size += b.size;
                        } else {
                            merged.push_back(b);
                        }
                    }
                    h.free_list = std::move(merged);
                    s.gpr[2] = 0u;
                    break;
                }
            }
            break;
        }
        case ord::heaplib::kHeapTotalFreeSize: {
            const auto it = core.heaps_.find(s.gpr[4] & kIopRamPhysMask);
            uint32_t sum = 0u;
            if (it != core.heaps_.end()) {
                for (const auto& b : it->second.free_list) sum += b.size;
            }
            s.gpr[2] = sum;
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_loadcore(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::loadcore::kFlushIcache:
            ++core.icache_flush_count_;
            core.bump_all_page_generations();
            s.gpr[2] = 0u;
            break;
        case ord::loadcore::kFlushDcache:
            s.gpr[2] = 0u;
            break;
        case ord::loadcore::kRegisterLibraryEntries:
            s.gpr[2] = core.register_export_table(s.gpr[4]) ? 0u : static_cast<uint32_t>(-1);
            break;
        case ord::loadcore::kReleaseLibraryEntries:
            s.gpr[2] = core.release_export_table(s.gpr[4]) ? 0u : static_cast<uint32_t>(-1);
            break;
        case ord::loadcore::kQueryLibraryEntryTable: {
            const uint32_t phys = s.gpr[4] & kIopRamPhysMask;
            if (phys + 20u <= kRamSize) {
                const uint16_t ver = read_u16_ram(core.ram(), phys + 8u);
                const std::string name = read_fixed_lib_name(core.ram(), phys + 12u);
                s.gpr[2] = core.query_export_table_phys(name, static_cast<uint16_t>(ver >> 8u));
            } else {
                s.gpr[2] = 0u;
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_intrman(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::intrman::kRegisterIntrHandler: {
            const uint32_t irq = s.gpr[4];
            if (irq < 32u) {
                core.intr_handlers_[irq] = IntrHandlerSlot{true, false, s.gpr[5], s.gpr[6], s.gpr[7]};
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::intrman::kReleaseIntrHandler: {
            const uint32_t irq = s.gpr[4];
            if (irq < 32u) {
                core.intr_handlers_[irq] = IntrHandlerSlot{};
                core.i_mask_ &= ~(1u << irq);
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::intrman::kEnableIntr: {
            const uint32_t irq = s.gpr[4];
            if (irq < 32u) {
                core.intr_handlers_[irq].enabled = true;
                core.i_mask_ |= (1u << irq);
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::intrman::kDisableIntr: {
            const uint32_t irq = s.gpr[4];
            if (irq < 32u) {
                const uint32_t prev = (core.i_mask_ >> irq) & 1u;
                core.intr_handlers_[irq].enabled = false;
                core.i_mask_ &= ~(1u << irq);
                if (s.gpr[5] != 0u) core.write32(s.gpr[5], prev);
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::intrman::kCpuDisableIntr:
            core.i_ctrl_ = 0u;
            s.gpr[2] = 0u;
            break;
        case ord::intrman::kCpuEnableIntr:
            core.i_ctrl_ = 1u;
            s.gpr[2] = 0u;
            break;
        case ord::intrman::kCpuSuspendIntr:
            if (s.gpr[4] != 0u) core.write32(s.gpr[4], core.i_ctrl_);
            core.i_ctrl_ = 0u;
            s.gpr[2] = 0u;
            break;
        case ord::intrman::kCpuResumeIntr:
            core.i_ctrl_ = s.gpr[4] & 1u;
            s.gpr[2] = 0u;
            break;
        case ord::intrman::kQueryIntrContext:
            s.gpr[2] = core.in_intr_context_ ? 1u : 0u;
            break;
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_thbase(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::thbase::kCreateThread: {
            const uint32_t p = s.gpr[4];
            const uint32_t attr  = core.read32(p + 0u);
            const uint32_t opt   = core.read32(p + 4u);
            const uint32_t entry = core.read32(p + 8u);
            const uint32_t stk   = core.read32(p + 12u);
            const int32_t  prio  = static_cast<int32_t>(core.read32(p + 16u));
            s.gpr[2] = static_cast<uint32_t>(core.create_thread(attr, opt, entry, stk, prio));
            break;
        }
        case ord::thbase::kDeleteThread: {
            const int32_t tid = static_cast<int32_t>(s.gpr[4]);
            if (tid > 0 && tid < static_cast<int32_t>(kMaxThreads) &&
                core.threads_[static_cast<std::size_t>(tid)].status == IopThreadState::Dormant) {
                auto& th = core.threads_[static_cast<std::size_t>(tid)];
                if (th.stack_addr != 0u) (void)core.free_sys_memory(th.stack_addr);
                th = IopThread{};
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-407);
            }
            break;
        }
        case ord::thbase::kStartThread:
            s.gpr[2] = static_cast<uint32_t>(core.start_thread(static_cast<int32_t>(s.gpr[4]), s.gpr[5], &s));
            break;
        case ord::thbase::kStartThreadArgs:
            s.gpr[2] = static_cast<uint32_t>(core.start_thread(static_cast<int32_t>(s.gpr[4]), s.gpr[6], &s));
            break;
        case ord::thbase::kExitThread:
            core.exit_current_thread(s, false);
            break;
        case ord::thbase::kExitDeleteThread:
            core.exit_current_thread(s, true);
            break;
        case ord::thbase::kTerminateThread: {
            const int32_t tid = static_cast<int32_t>(s.gpr[4]);
            if (tid > 0 && tid < static_cast<int32_t>(kMaxThreads) && tid != core.current_thread_id_) {
                core.threads_[static_cast<std::size_t>(tid)].status = IopThreadState::Dormant;
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-407);
            }
            break;
        }
        case ord::thbase::kChangeThreadPriority: {
            int32_t tid = static_cast<int32_t>(s.gpr[4]);
            if (tid == 0) tid = core.current_thread_id_;
            if (tid > 0 && tid < static_cast<int32_t>(kMaxThreads)) {
                core.threads_[static_cast<std::size_t>(tid)].current_priority =
                    std::clamp(static_cast<int32_t>(s.gpr[5]), 1, 126);
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-407);
            }
            break;
        }
        case ord::thbase::kGetThreadId:
            s.gpr[2] = static_cast<uint32_t>(core.current_thread_id_);
            break;
        case ord::thbase::kReferThreadStatus: {
            int32_t tid = static_cast<int32_t>(s.gpr[4]);
            if (tid == 0) tid = core.current_thread_id_;
            const uint32_t info = s.gpr[5];
            if (tid > 0 && tid < static_cast<int32_t>(kMaxThreads) && info != 0u) {
                const auto& th = core.threads_[static_cast<std::size_t>(tid)];
                core.write32(info + 0u, th.attr);
                core.write32(info + 4u, th.option);
                core.write32(info + 8u, static_cast<uint32_t>(th.status));
                core.write32(info + 12u, th.entry_pc);
                core.write32(info + 16u, th.stack_addr);
                core.write32(info + 20u, th.stack_size);
                core.write32(info + 28u, static_cast<uint32_t>(th.init_priority));
                core.write32(info + 32u, static_cast<uint32_t>(th.current_priority));
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-407);
            }
            break;
        }
        case ord::thbase::kSleepThread: {
            if (core.current_thread_id_ > 0 && core.current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
                auto& cur = core.threads_[static_cast<std::size_t>(core.current_thread_id_)];
                if (cur.wakeup_count > 0) {
                    --cur.wakeup_count;
                    s.gpr[2] = 0u;
                    return;
                }
                s.gpr[2]  = 0u;
                s.pc      = s.gpr[31];
                s.next_pc = s.pc + 4u;
                cur.ctx   = s;
                cur.status = IopThreadState::WaitSleep;
                core.current_thread_id_ = 0;
                (void)core.reschedule(s);
            } else {
                s.gpr[2] = 0u;
            }
            break;
        }
        case ord::thbase::kWakeupThread:
        case ord::thbase::kIWakeupThread: {
            const int32_t tid = static_cast<int32_t>(s.gpr[4]);
            if (tid > 0 && tid < static_cast<int32_t>(kMaxThreads)) {
                auto& th = core.threads_[static_cast<std::size_t>(tid)];
                if (th.status == IopThreadState::WaitSleep) {
                    th.status = IopThreadState::Ready;
                } else {
                    ++th.wakeup_count;
                }
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-407);
            }
            break;
        }
        case ord::thbase::kDelayThread: {
            const uint64_t usec = s.gpr[4];
            const uint64_t delta_cycles = (usec * kClockHz) / 1000000ULL;
            if (core.current_thread_id_ > 0 && core.current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
                auto& cur = core.threads_[static_cast<std::size_t>(core.current_thread_id_)];
                s.gpr[2]            = 0u;
                s.pc                = s.gpr[31];
                s.next_pc           = s.pc + 4u;
                cur.ctx             = s;
                cur.delay_wake_cycle = core.system_cycles_ + delta_cycles;
                cur.status          = IopThreadState::WaitDelay;
                core.current_thread_id_ = 0;
                (void)core.reschedule(s);
            } else {
                core.step_timers(static_cast<uint32_t>(std::min<uint64_t>(delta_cycles, 0xFFFFFFFFULL)));
                s.gpr[2] = 0u;
            }
            break;
        }
        case ord::thbase::kGetSystemTime:
            if (s.gpr[4] != 0u) {
                core.write32(s.gpr[4] + 0u, static_cast<uint32_t>(core.system_cycles_ & 0xFFFFFFFFULL));
                core.write32(s.gpr[4] + 4u, static_cast<uint32_t>(core.system_cycles_ >> 32u));
            }
            s.gpr[2] = 0u;
            break;
        case ord::thbase::kUSec2SysClock: {
            const uint64_t ticks = (static_cast<uint64_t>(s.gpr[4]) * kClockHz) / 1000000ULL;
            if (s.gpr[5] != 0u) {
                core.write32(s.gpr[5] + 0u, static_cast<uint32_t>(ticks & 0xFFFFFFFFULL));
                core.write32(s.gpr[5] + 4u, static_cast<uint32_t>(ticks >> 32u));
            }
            s.gpr[2] = 0u;
            break;
        }
        case ord::thbase::kSysClock2USec: {
            const uint64_t lo = core.read32(s.gpr[4] + 0u);
            const uint64_t hi = core.read32(s.gpr[4] + 4u);
            const uint64_t ticks = lo | (hi << 32u);
            const uint64_t total_us = (ticks * 1000000ULL) / kClockHz;
            if (s.gpr[5] != 0u) core.write32(s.gpr[5], static_cast<uint32_t>(total_us / 1000000ULL));
            if (s.gpr[6] != 0u) core.write32(s.gpr[6], static_cast<uint32_t>(total_us % 1000000ULL));
            s.gpr[2] = 0u;
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_thsemap(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::thsemap::kCreateSema: {
            const uint32_t p = s.gpr[4];
            IopSema sem{};
            sem.in_use  = true;
            sem.attr    = core.read32(p + 0u);
            sem.option  = core.read32(p + 4u);
            sem.initial = static_cast<int32_t>(core.read32(p + 8u));
            sem.max     = static_cast<int32_t>(core.read32(p + 12u));
            sem.count   = sem.initial;
            const uint32_t id = static_cast<uint32_t>(core.semas_.size());
            core.semas_.push_back(std::move(sem));
            s.gpr[2] = id;
            break;
        }
        case ord::thsemap::kDeleteSema: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.semas_.size() && core.semas_[id].in_use) {
                for (int32_t tid : core.semas_[id].waiters) core.wake_ready_thread(tid);
                core.semas_[id].in_use = false;
                core.semas_[id].waiters.clear();
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-409);
            }
            break;
        }
        case ord::thsemap::kSignalSema:
        case ord::thsemap::kISignalSema: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.semas_.size() && core.semas_[id].in_use) {
                auto& sem = core.semas_[id];
                if (!sem.waiters.empty()) {
                    const int32_t tid = sem.waiters.front();
                    sem.waiters.erase(sem.waiters.begin());
                    core.wake_ready_thread(tid);
                    s.gpr[2] = 0u;
                } else if (sem.count < sem.max) {
                    ++sem.count;
                    s.gpr[2] = 0u;
                } else {
                    s.gpr[2] = static_cast<uint32_t>(-419); // KE_SEMA_OVF
                }
            } else {
                s.gpr[2] = static_cast<uint32_t>(-409);
            }
            break;
        }
        case ord::thsemap::kWaitSema: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.semas_.size() && core.semas_[id].in_use) {
                auto& sem = core.semas_[id];
                if (sem.count > 0) {
                    --sem.count;
                    s.gpr[2] = 0u;
                } else if (core.current_thread_id_ > 0 && core.current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
                    auto& cur = core.threads_[static_cast<std::size_t>(core.current_thread_id_)];
                    s.gpr[2]    = 0u;
                    s.pc        = s.gpr[31];
                    s.next_pc   = s.pc + 4u;
                    cur.ctx     = s;
                    cur.status  = IopThreadState::WaitSema;
                    cur.wait_obj_id = static_cast<int32_t>(id);
                    sem.waiters.push_back(cur.id);
                    core.current_thread_id_ = 0;
                    (void)core.reschedule(s);
                } else {
                    s.gpr[2] = static_cast<uint32_t>(-419);
                }
            } else {
                s.gpr[2] = static_cast<uint32_t>(-409);
            }
            break;
        }
        case ord::thsemap::kPollSema: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.semas_.size() && core.semas_[id].in_use) {
                if (core.semas_[id].count > 0) {
                    --core.semas_[id].count;
                    s.gpr[2] = 0u;
                } else {
                    s.gpr[2] = static_cast<uint32_t>(-419);
                }
            } else {
                s.gpr[2] = static_cast<uint32_t>(-409);
            }
            break;
        }
        case ord::thsemap::kReferSemaStatus: {
            const uint32_t id   = s.gpr[4];
            const uint32_t info = s.gpr[5];
            if (id > 0u && id < core.semas_.size() && core.semas_[id].in_use && info != 0u) {
                const auto& sem = core.semas_[id];
                core.write32(info + 0u, sem.attr);
                core.write32(info + 4u, sem.option);
                core.write32(info + 8u, static_cast<uint32_t>(sem.initial));
                core.write32(info + 12u, static_cast<uint32_t>(sem.max));
                core.write32(info + 16u, static_cast<uint32_t>(sem.count));
                core.write32(info + 20u, static_cast<uint32_t>(sem.waiters.size()));
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-409);
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_thevent(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::thevent::kCreateEventFlag: {
            const uint32_t p = s.gpr[4];
            IopEventFlag ef{};
            ef.in_use = true;
            ef.attr   = core.read32(p + 0u);
            ef.option = core.read32(p + 4u);
            ef.bits   = core.read32(p + 8u);
            const uint32_t id = static_cast<uint32_t>(core.evfs_.size());
            core.evfs_.push_back(std::move(ef));
            s.gpr[2] = id;
            break;
        }
        case ord::thevent::kDeleteEventFlag: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.evfs_.size() && core.evfs_[id].in_use) {
                for (int32_t tid : core.evfs_[id].waiters) core.wake_ready_thread(tid);
                core.evfs_[id].in_use = false;
                core.evfs_[id].waiters.clear();
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-410);
            }
            break;
        }
        case ord::thevent::kSetEventFlag:
        case ord::thevent::kISetEventFlag: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.evfs_.size() && core.evfs_[id].in_use) {
                core.evfs_[id].bits |= s.gpr[5];
                core.try_wake_evf_waiters(static_cast<int32_t>(id));
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-410);
            }
            break;
        }
        case ord::thevent::kClearEventFlag:
        case ord::thevent::kIClearEventFlag: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.evfs_.size() && core.evfs_[id].in_use) {
                core.evfs_[id].bits &= s.gpr[5];
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-410);
            }
            break;
        }
        case ord::thevent::kWaitEventFlag:
        case ord::thevent::kPollEventFlag: {
            const uint32_t id   = s.gpr[4];
            const uint32_t pat  = s.gpr[5];
            const uint32_t mode = s.gpr[6];
            const uint32_t res_ptr = s.gpr[7];
            if (id > 0u && id < core.evfs_.size() && core.evfs_[id].in_use) {
                auto& ef = core.evfs_[id];
                uint32_t res = 0u;
                if (core.check_event_condition(ef.bits, pat, mode, res)) {
                    if (res_ptr != 0u) core.write32(res_ptr, res);
                    if ((mode & 0x10u) != 0u) ef.bits = 0u;
                    s.gpr[2] = 0u;
                } else if (ord == ord::thevent::kWaitEventFlag &&
                           core.current_thread_id_ > 0 && core.current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
                    auto& cur = core.threads_[static_cast<std::size_t>(core.current_thread_id_)];
                    s.gpr[2]             = 0u;
                    s.pc                 = s.gpr[31];
                    s.next_pc            = s.pc + 4u;
                    cur.ctx              = s;
                    cur.status           = IopThreadState::WaitEvent;
                    cur.wait_obj_id      = static_cast<int32_t>(id);
                    cur.wait_evf_pattern = pat;
                    cur.wait_evf_mode    = mode;
                    cur.wait_res_ptr     = res_ptr;
                    ef.waiters.push_back(cur.id);
                    core.current_thread_id_ = 0;
                    (void)core.reschedule(s);
                } else {
                    s.gpr[2] = static_cast<uint32_t>(-421);
                }
            } else {
                s.gpr[2] = static_cast<uint32_t>(-410);
            }
            break;
        }
        case ord::thevent::kReferEventFlagStatus: {
            const uint32_t id   = s.gpr[4];
            const uint32_t info = s.gpr[5];
            if (id > 0u && id < core.evfs_.size() && core.evfs_[id].in_use && info != 0u) {
                const auto& ef = core.evfs_[id];
                core.write32(info + 0u, ef.attr);
                core.write32(info + 4u, ef.option);
                core.write32(info + 8u, ef.bits);
                core.write32(info + 12u, ef.bits);
                core.write32(info + 16u, static_cast<uint32_t>(ef.waiters.size()));
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-410);
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_thmsgbx(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::thmsgbx::kCreateMbx: {
            const uint32_t p = s.gpr[4];
            IopMbx m{};
            m.in_use = true;
            m.attr   = core.read32(p + 0u);
            m.option = core.read32(p + 4u);
            const uint32_t id = static_cast<uint32_t>(core.mbxs_.size());
            core.mbxs_.push_back(std::move(m));
            s.gpr[2] = id;
            break;
        }
        case ord::thmsgbx::kDeleteMbx: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.mbxs_.size() && core.mbxs_[id].in_use) {
                for (int32_t tid : core.mbxs_[id].waiters) core.wake_ready_thread(tid);
                core.mbxs_[id].in_use = false;
                core.mbxs_[id].waiters.clear();
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-411);
            }
            break;
        }
        case ord::thmsgbx::kSendMbx:
        case ord::thmsgbx::kISendMbx: {
            const uint32_t id  = s.gpr[4];
            const uint32_t msg = s.gpr[5];
            if (id > 0u && id < core.mbxs_.size() && core.mbxs_[id].in_use) {
                auto& mbx = core.mbxs_[id];
                if (!mbx.waiters.empty()) {
                    const int32_t tid = mbx.waiters.front();
                    mbx.waiters.erase(mbx.waiters.begin());
                    if (tid > 0 && tid < static_cast<int32_t>(kMaxThreads)) {
                        auto& th = core.threads_[static_cast<std::size_t>(tid)];
                        if (th.wait_res_ptr != 0u) core.write32(th.wait_res_ptr, msg);
                        th.status = IopThreadState::Ready;
                    }
                } else {
                    mbx.msgs.push_back(msg);
                }
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-411);
            }
            break;
        }
        case ord::thmsgbx::kReceiveMbx:
        case ord::thmsgbx::kPollMbx: {
            const uint32_t msgvar = s.gpr[4];
            const uint32_t id     = s.gpr[5];
            if (id > 0u && id < core.mbxs_.size() && core.mbxs_[id].in_use) {
                auto& mbx = core.mbxs_[id];
                if (!mbx.msgs.empty()) {
                    const uint32_t m = mbx.msgs.front();
                    mbx.msgs.erase(mbx.msgs.begin());
                    if (msgvar != 0u) core.write32(msgvar, m);
                    s.gpr[2] = 0u;
                } else if (ord == ord::thmsgbx::kReceiveMbx &&
                           core.current_thread_id_ > 0 && core.current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
                    auto& cur = core.threads_[static_cast<std::size_t>(core.current_thread_id_)];
                    s.gpr[2]        = 0u;
                    s.pc            = s.gpr[31];
                    s.next_pc       = s.pc + 4u;
                    cur.ctx         = s;
                    cur.status      = IopThreadState::WaitMbx;
                    cur.wait_obj_id = static_cast<int32_t>(id);
                    cur.wait_res_ptr = msgvar;
                    mbx.waiters.push_back(cur.id);
                    core.current_thread_id_ = 0;
                    (void)core.reschedule(s);
                } else {
                    s.gpr[2] = static_cast<uint32_t>(-424);
                }
            } else {
                s.gpr[2] = static_cast<uint32_t>(-411);
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_thfpool(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::thfpool::kCreateFpl: {
            const uint32_t p = s.gpr[4];
            const uint32_t bsz = align_up(std::max<uint32_t>(core.read32(p + 8u), 16u), 16u);
            const uint32_t cnt = std::max<uint32_t>(core.read32(p + 12u), 1u);
            const uint32_t base = core.alloc_sys_memory(0, bsz * cnt, 0u);
            if (base == 0u) {
                s.gpr[2] = static_cast<uint32_t>(-400);
                return;
            }
            IopFpl f{};
            f.in_use     = true;
            f.base_addr  = base;
            f.block_size = bsz;
            f.num_blocks = cnt;
            f.used_mask.assign(cnt, 0u);
            const uint32_t id = static_cast<uint32_t>(core.fpls_.size());
            core.fpls_.push_back(std::move(f));
            s.gpr[2] = id;
            break;
        }
        case ord::thfpool::kDeleteFpl: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.fpls_.size() && core.fpls_[id].in_use) {
                (void)core.free_sys_memory(core.fpls_[id].base_addr);
                core.fpls_[id].in_use = false;
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-412);
            }
            break;
        }
        case ord::thfpool::kAllocateFpl:
        case ord::thfpool::kPAllocateFpl: {
            const uint32_t id = s.gpr[4];
            s.gpr[2] = 0u;
            if (id > 0u && id < core.fpls_.size() && core.fpls_[id].in_use) {
                auto& f = core.fpls_[id];
                for (uint32_t i = 0u; i < f.num_blocks; ++i) {
                    if (f.used_mask[i] == 0u) {
                        f.used_mask[i] = 1u;
                        s.gpr[2] = f.base_addr + i * f.block_size;
                        break;
                    }
                }
            }
            break;
        }
        case ord::thfpool::kFreeFpl: {
            const uint32_t id  = s.gpr[4];
            const uint32_t ptr = s.gpr[5] & kIopRamPhysMask;
            s.gpr[2] = static_cast<uint32_t>(-412);
            if (id > 0u && id < core.fpls_.size() && core.fpls_[id].in_use) {
                auto& f = core.fpls_[id];
                if (ptr >= f.base_addr && (ptr - f.base_addr) % f.block_size == 0u) {
                    const uint32_t idx = (ptr - f.base_addr) / f.block_size;
                    if (idx < f.num_blocks) {
                        f.used_mask[idx] = 0u;
                        s.gpr[2] = 0u;
                    }
                }
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_thvpool(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::thvpool::kCreateVpl: {
            const uint32_t p  = s.gpr[4];
            const uint32_t sz = align_up(std::max<uint32_t>(core.read32(p + 8u), 64u), 16u);
            const uint32_t base = core.alloc_sys_memory(0, sz, 0u);
            if (base == 0u) {
                s.gpr[2] = static_cast<uint32_t>(-400);
                return;
            }
            IopVpl v{};
            v.in_use    = true;
            v.base_addr = base;
            v.size      = sz;
            v.free_list.push_back(MemBlock{base, sz});
            const uint32_t id = static_cast<uint32_t>(core.vpls_.size());
            core.vpls_.push_back(std::move(v));
            s.gpr[2] = id;
            break;
        }
        case ord::thvpool::kDeleteVpl: {
            const uint32_t id = s.gpr[4];
            if (id > 0u && id < core.vpls_.size() && core.vpls_[id].in_use) {
                (void)core.free_sys_memory(core.vpls_[id].base_addr);
                core.vpls_[id].in_use = false;
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-413);
            }
            break;
        }
        case ord::thvpool::kAllocateVpl:
        case ord::thvpool::kPAllocateVpl: {
            const uint32_t id  = s.gpr[4];
            const uint32_t req = align_up(std::max<uint32_t>(s.gpr[5], 16u), 16u);
            s.gpr[2] = 0u;
            if (id > 0u && id < core.vpls_.size() && core.vpls_[id].in_use) {
                auto& v = core.vpls_[id];
                for (std::size_t i = 0u; i < v.free_list.size(); ++i) {
                    if (v.free_list[i].size >= req) {
                        const uint32_t p = v.free_list[i].addr;
                        v.free_list[i].addr += req;
                        v.free_list[i].size -= req;
                        if (v.free_list[i].size == 0u) {
                            v.free_list.erase(v.free_list.begin() + static_cast<std::ptrdiff_t>(i));
                        }
                        v.used_list.push_back(MemBlock{p, req});
                        s.gpr[2] = p;
                        break;
                    }
                }
            }
            break;
        }
        case ord::thvpool::kFreeVpl: {
            const uint32_t id  = s.gpr[4];
            const uint32_t ptr = s.gpr[5] & kIopRamPhysMask;
            s.gpr[2] = static_cast<uint32_t>(-413);
            if (id > 0u && id < core.vpls_.size() && core.vpls_[id].in_use) {
                auto& v = core.vpls_[id];
                for (auto it = v.used_list.begin(); it != v.used_list.end(); ++it) {
                    if (it->addr == ptr) {
                        v.free_list.push_back(*it);
                        v.used_list.erase(it);
                        s.gpr[2] = 0u;
                        break;
                    }
                }
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_timrman(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::timrman::kAllocHardTimer: {
            const uint32_t size = s.gpr[5]; // 16 or 32
            const uint32_t ps   = std::max<uint32_t>(s.gpr[6], 1u);
            const std::size_t start = (size >= 32u) ? 3u : 0u;
            const std::size_t end   = (size >= 32u) ? 6u : 3u;
            s.gpr[2] = static_cast<uint32_t>(-1);
            for (std::size_t i = start; i < end; ++i) {
                if (!core.timers_[i].allocated) {
                    core.timers_[i].allocated = true;
                    core.timers_[i].prescale  = ps;
                    core.timers_[i].count     = 0u;
                    core.timers_[i].running   = true;
                    s.gpr[2] = static_cast<uint32_t>(i + 1u);
                    break;
                }
            }
            break;
        }
        case ord::timrman::kFreeHardTimer: {
            const uint32_t id = s.gpr[4];
            if (id >= 1u && id <= kHardTimers) {
                auto& t = core.timers_[id - 1u];
                t.allocated = false;
                t.running   = false;
                t.cb_addr   = 0u;
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::timrman::kSetTimerMode: {
            const uint32_t id = s.gpr[4];
            if (id >= 1u && id <= kHardTimers) {
                core.timers_[id - 1u].mode = s.gpr[5];
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::timrman::kGetTimerCounter: {
            const uint32_t id = s.gpr[4];
            s.gpr[2] = (id >= 1u && id <= kHardTimers) ? core.timers_[id - 1u].count : 0u;
            break;
        }
        case ord::timrman::kSetTimerCounter: {
            const uint32_t id = s.gpr[4];
            if (id >= 1u && id <= kHardTimers) {
                core.timers_[id - 1u].count = s.gpr[5];
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::timrman::kSetTimerCompare: {
            const uint32_t id = s.gpr[4];
            if (id >= 1u && id <= kHardTimers) {
                core.timers_[id - 1u].target = s.gpr[5];
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::timrman::kGetTimerCompare: {
            const uint32_t id = s.gpr[4];
            s.gpr[2] = (id >= 1u && id <= kHardTimers) ? core.timers_[id - 1u].target : 0u;
            break;
        }
        case ord::timrman::kSetTimerCallback: {
            const uint32_t id = s.gpr[4];
            if (id >= 1u && id <= kHardTimers) {
                auto& t = core.timers_[id - 1u];
                t.target  = s.gpr[5];
                t.cb_addr = s.gpr[6];
                t.cb_arg  = s.gpr[7];
                s.gpr[2]  = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-1);
            }
            break;
        }
        case ord::timrman::kStartHardTimer:
            if (s.gpr[4] >= 1u && s.gpr[4] <= kHardTimers) core.timers_[s.gpr[4] - 1u].running = true;
            s.gpr[2] = 0u;
            break;
        case ord::timrman::kStopHardTimer:
            if (s.gpr[4] >= 1u && s.gpr[4] <= kHardTimers) core.timers_[s.gpr[4] - 1u].running = false;
            s.gpr[2] = 0u;
            break;
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_vblank(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::vblank::kWaitVblankStart:
        case ord::vblank::kWaitVblankEnd: {
            if (core.current_thread_id_ > 0 && core.current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
                auto& cur = core.threads_[static_cast<std::size_t>(core.current_thread_id_)];
                s.gpr[2]        = 0u;
                s.pc            = s.gpr[31];
                s.next_pc       = s.pc + 4u;
                cur.ctx         = s;
                cur.status      = IopThreadState::WaitVblank;
                cur.wait_obj_id = (ord == ord::vblank::kWaitVblankEnd) ? 1 : 0;
                core.current_thread_id_ = 0;
                (void)core.reschedule(s);
            } else {
                s.gpr[2] = 0u;
            }
            break;
        }
        case ord::vblank::kRegisterVblankHandler:
            core.vblank_handlers_.push_back(VblankHandlerSlot{
                static_cast<int32_t>(s.gpr[4]), static_cast<int32_t>(s.gpr[5]), s.gpr[6], s.gpr[7]});
            s.gpr[2] = 0u;
            break;
        case ord::vblank::kReleaseVblankHandler:
            core.vblank_handlers_.erase(
                std::remove_if(core.vblank_handlers_.begin(), core.vblank_handlers_.end(),
                               [&](const VblankHandlerSlot& h) {
                                   return h.startend == static_cast<int32_t>(s.gpr[4]) && h.handler_addr == s.gpr[5];
                               }),
                core.vblank_handlers_.end());
            s.gpr[2] = 0u;
            break;
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_sysclib(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::sysclib::kToupper:
            s.gpr[2] = static_cast<uint32_t>(std::toupper(static_cast<unsigned char>(s.gpr[4] & 0xFFu)));
            break;
        case ord::sysclib::kTolower:
            s.gpr[2] = static_cast<uint32_t>(std::tolower(static_cast<unsigned char>(s.gpr[4] & 0xFFu)));
            break;
        case ord::sysclib::kLookCtypeTable:
            s.gpr[2] = iop_ctype_flags(static_cast<uint8_t>(s.gpr[4] & 0xFFu));
            break;
        case ord::sysclib::kMemcpy: {
            const uint32_t dst = s.gpr[4], src = s.gpr[5], n = s.gpr[6];
            for (uint32_t i = 0u; i < n; ++i) core.write8(dst + i, core.read8(src + i));
            s.gpr[2] = dst;
            break;
        }
        case ord::sysclib::kMemmove: {
            const uint32_t dst = s.gpr[4], src = s.gpr[5], n = s.gpr[6];
            std::vector<uint8_t> tmp(n);
            (void)core.read_bytes(src, tmp.data(), n);
            (void)core.write_bytes(dst, tmp.data(), n);
            s.gpr[2] = dst;
            break;
        }
        case ord::sysclib::kMemset: {
            const uint32_t dst = s.gpr[4], n = s.gpr[6];
            const uint8_t  val = static_cast<uint8_t>(s.gpr[5] & 0xFFu);
            for (uint32_t i = 0u; i < n; ++i) core.write8(dst + i, val);
            s.gpr[2] = dst;
            break;
        }
        case ord::sysclib::kMemcmp:
        case ord::sysclib::kBcmp: {
            const uint32_t a = s.gpr[4], b = s.gpr[5], n = s.gpr[6];
            int32_t diff = 0;
            for (uint32_t i = 0u; i < n; ++i) {
                const int32_t ca = core.read8(a + i);
                const int32_t cb = core.read8(b + i);
                if (ca != cb) {
                    diff = ca - cb;
                    break;
                }
            }
            s.gpr[2] = static_cast<uint32_t>(diff);
            break;
        }
        case ord::sysclib::kBzero: {
            const uint32_t dst = s.gpr[4], n = s.gpr[5];
            for (uint32_t i = 0u; i < n; ++i) core.write8(dst + i, 0u);
            s.gpr[2] = 0u;
            break;
        }
        case ord::sysclib::kBcopy: {
            const uint32_t src = s.gpr[4], dst = s.gpr[5], n = s.gpr[6];
            std::vector<uint8_t> tmp(n);
            (void)core.read_bytes(src, tmp.data(), n);
            (void)core.write_bytes(dst, tmp.data(), n);
            s.gpr[2] = 0u;
            break;
        }
        case ord::sysclib::kSprintf: {
            const uint32_t dst = s.gpr[4];
            const std::string out = core.format_guest_printf(s, s.gpr[5], 6u);
            (void)core.write_bytes(dst, out.c_str(), out.size() + 1u);
            s.gpr[2] = static_cast<uint32_t>(out.size());
            break;
        }
        case ord::sysclib::kStrlen: {
            const std::string str = core.read_cstring(s.gpr[4], 65536u);
            s.gpr[2] = static_cast<uint32_t>(str.size());
            break;
        }
        case ord::sysclib::kStrcpy: {
            const uint32_t dst = s.gpr[4];
            const std::string src = core.read_cstring(s.gpr[5], 65536u);
            (void)core.write_bytes(dst, src.c_str(), src.size() + 1u);
            s.gpr[2] = dst;
            break;
        }
        case ord::sysclib::kStrncpy: {
            const uint32_t dst = s.gpr[4], src = s.gpr[5], n = s.gpr[6];
            bool ended = false;
            for (uint32_t i = 0u; i < n; ++i) {
                const uint8_t ch = ended ? 0u : core.read8(src + i);
                if (ch == 0u) ended = true;
                core.write8(dst + i, ch);
            }
            s.gpr[2] = dst;
            break;
        }
        case ord::sysclib::kStrcmp: {
            const std::string a = core.read_cstring(s.gpr[4], 65536u);
            const std::string b = core.read_cstring(s.gpr[5], 65536u);
            const int cmp = std::strcmp(a.c_str(), b.c_str());
            s.gpr[2] = static_cast<uint32_t>(cmp);
            break;
        }
        case ord::sysclib::kStrncmp: {
            const uint32_t a = s.gpr[4], b = s.gpr[5], n = s.gpr[6];
            int32_t diff = 0;
            for (uint32_t i = 0u; i < n; ++i) {
                const uint8_t ca = core.read8(a + i);
                const uint8_t cb = core.read8(b + i);
                if (ca != cb || ca == 0u) {
                    diff = static_cast<int32_t>(ca) - static_cast<int32_t>(cb);
                    break;
                }
            }
            s.gpr[2] = static_cast<uint32_t>(diff);
            break;
        }
        case ord::sysclib::kStrcat: {
            const uint32_t dst = s.gpr[4];
            const std::string d = core.read_cstring(dst, 65536u);
            const std::string a = core.read_cstring(s.gpr[5], 65536u);
            (void)core.write_bytes(dst + static_cast<uint32_t>(d.size()), a.c_str(), a.size() + 1u);
            s.gpr[2] = dst;
            break;
        }
        case ord::sysclib::kStrchr: {
            const uint32_t p = s.gpr[4];
            const uint8_t  target = static_cast<uint8_t>(s.gpr[5] & 0xFFu);
            s.gpr[2] = 0u;
            for (uint32_t i = 0u; i < 65536u; ++i) {
                const uint8_t c = core.read8(p + i);
                if (c == target) {
                    s.gpr[2] = p + i;
                    break;
                }
                if (c == 0u) break;
            }
            break;
        }
        case ord::sysclib::kStrrchr: {
            const uint32_t p = s.gpr[4];
            const uint8_t  target = static_cast<uint8_t>(s.gpr[5] & 0xFFu);
            uint32_t last = 0u;
            for (uint32_t i = 0u; i < 65536u; ++i) {
                const uint8_t c = core.read8(p + i);
                if (c == target) last = p + i;
                if (c == 0u) break;
            }
            s.gpr[2] = last;
            break;
        }
        case ord::sysclib::kStrstr: {
            const uint32_t hp = s.gpr[4];
            const std::string hay = core.read_cstring(hp, 65536u);
            const std::string ned = core.read_cstring(s.gpr[5], 65536u);
            const std::size_t pos = hay.find(ned);
            s.gpr[2] = (pos == std::string::npos) ? 0u : (hp + static_cast<uint32_t>(pos));
            break;
        }
        case ord::sysclib::kStrtol: {
            const uint32_t sp = s.gpr[4];
            const std::string str = core.read_cstring(sp, 256u);
            char* endp = nullptr;
            const long v = std::strtol(str.c_str(), &endp, static_cast<int>(s.gpr[6]));
            if (s.gpr[5] != 0u && endp != nullptr) {
                core.write32(s.gpr[5], sp + static_cast<uint32_t>(endp - str.c_str()));
            }
            s.gpr[2] = static_cast<uint32_t>(static_cast<int32_t>(v));
            break;
        }
        case ord::sysclib::kStrtoul: {
            const uint32_t sp = s.gpr[4];
            const std::string str = core.read_cstring(sp, 256u);
            char* endp = nullptr;
            const unsigned long v = std::strtoul(str.c_str(), &endp, static_cast<int>(s.gpr[6]));
            if (s.gpr[5] != 0u && endp != nullptr) {
                core.write32(s.gpr[5], sp + static_cast<uint32_t>(endp - str.c_str()));
            }
            s.gpr[2] = static_cast<uint32_t>(v);
            break;
        }
        case ord::sysclib::kAtoi: {
            const std::string str = core.read_cstring(s.gpr[4], 64u);
            s.gpr[2] = static_cast<uint32_t>(std::atoi(str.c_str()));
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_stdio(IopCore& core, R3000aState& s, uint16_t ord) {
    if (ord == ord::stdio::kPrintf) {
        const std::string msg = core.format_guest_printf(s, s.gpr[4], 5u);
        core.kprintf_log_.append(msg);
        s.gpr[2] = static_cast<uint32_t>(msg.size());
    } else {
        s.gpr[2] = 0u;
    }
}

void IopCore::hle_ioman(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::ioman::kOpen: {
            const std::string path = core.read_cstring(s.gpr[4], 512u);
            uint32_t lba = 0u, sz = 0u;
            if (core.cdvd_cb_.search_file != nullptr &&
                core.cdvd_cb_.search_file(core.cdvd_cb_.user, path.c_str(), lba, sz)) {
                const uint32_t fd = static_cast<uint32_t>(core.ioman_fds_.size());
                core.ioman_fds_.push_back(IomanFd{true, lba, sz, 0u});
                s.gpr[2] = fd;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-2); // ENOENT
            }
            break;
        }
        case ord::ioman::kClose: {
            const uint32_t fd = s.gpr[4];
            if (fd >= 3u && fd < core.ioman_fds_.size() && core.ioman_fds_[fd].in_use) {
                core.ioman_fds_[fd].in_use = false;
                s.gpr[2] = 0u;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-9);
            }
            break;
        }
        case ord::ioman::kRead: {
            const uint32_t fd   = s.gpr[4];
            const uint32_t ptr  = s.gpr[5];
            const uint32_t size = s.gpr[6];
            if (fd >= 3u && fd < core.ioman_fds_.size() && core.ioman_fds_[fd].in_use &&
                core.cdvd_cb_.read_sectors != nullptr) {
                auto& f = core.ioman_fds_[fd];
                if (f.pos >= f.size || size == 0u) {
                    s.gpr[2] = 0u;
                    return;
                }
                const uint32_t avail = std::min<uint32_t>(size, f.size - f.pos);
                const uint32_t start_sec = f.lba + (f.pos / 2048u);
                const uint32_t sec_off   = f.pos % 2048u;
                const uint32_t sec_cnt   = (sec_off + avail + 2047u) / 2048u;
                std::vector<uint8_t> tmp(static_cast<std::size_t>(sec_cnt) * 2048u);
                if (!core.cdvd_cb_.read_sectors(core.cdvd_cb_.user, start_sec, sec_cnt, tmp.data())) {
                    s.gpr[2] = static_cast<uint32_t>(-5);
                    return;
                }
                (void)core.write_bytes(ptr, tmp.data() + sec_off, avail);
                f.pos += avail;
                s.gpr[2] = avail;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-9);
            }
            break;
        }
        case ord::ioman::kWrite: {
            const uint32_t fd   = s.gpr[4];
            const uint32_t ptr  = s.gpr[5];
            const uint32_t size = s.gpr[6];
            if (fd == 1u || fd == 2u) {
                std::string buf(size, '\0');
                (void)core.read_bytes(ptr, buf.data(), size);
                core.kprintf_log_.append(buf);
                s.gpr[2] = size;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-9);
            }
            break;
        }
        case ord::ioman::kLseek: {
            const uint32_t fd     = s.gpr[4];
            const int32_t  offset = static_cast<int32_t>(s.gpr[5]);
            const int32_t  whence = static_cast<int32_t>(s.gpr[6]);
            if (fd >= 3u && fd < core.ioman_fds_.size() && core.ioman_fds_[fd].in_use) {
                auto& f = core.ioman_fds_[fd];
                int64_t np = 0;
                if (whence == 0) np = offset;
                else if (whence == 1) np = static_cast<int64_t>(f.pos) + offset;
                else if (whence == 2) np = static_cast<int64_t>(f.size) + offset;
                if (np < 0) np = 0;
                if (np > static_cast<int64_t>(f.size)) np = static_cast<int64_t>(f.size);
                f.pos = static_cast<uint32_t>(np);
                s.gpr[2] = f.pos;
            } else {
                s.gpr[2] = static_cast<uint32_t>(-9);
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_modload(IopCore& /*core*/, R3000aState& s, uint16_t /*ord*/) {
    s.gpr[2] = 0u;
}

void IopCore::hle_sifman(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::sifman::kSceSifInit:
            core.sif_initialized_ = true;
            s.gpr[2] = 0u;
            break;
        case ord::sifman::kSceSifSetDma:
            s.gpr[2] = core.next_sif_dma_id_++;
            break;
        case ord::sifman::kSceSifDmaStat:
            s.gpr[2] = static_cast<uint32_t>(-1); // Completed immediately
            break;
        case ord::sifman::kSceSifCheckInit:
            s.gpr[2] = core.sif_initialized_ ? 1u : 0u;
            break;
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_sifcmd(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case ord::sifcmd::kSceSifInitCmd:
        case ord::sifcmd::kSceSifInitRpc:
            core.sif_initialized_ = true;
            s.gpr[2] = 0u;
            break;
        case ord::sifcmd::kSceSifAddCmdHandler:
            core.sif_cmd_handlers_[s.gpr[4]] = RegisteredSifCmdHandler{s.gpr[4], s.gpr[5], s.gpr[6]};
            s.gpr[2] = 0u;
            break;
        case ord::sifcmd::kSceSifRemoveCmdHandler:
            core.sif_cmd_handlers_.erase(s.gpr[4]);
            s.gpr[2] = 0u;
            break;
        case ord::sifcmd::kSceSifSendCmd:
            s.gpr[2] = core.next_sif_dma_id_++;
            break;
        case ord::sifcmd::kSceSifSetRpcQueue: {
            const uint32_t qd   = s.gpr[4];
            const int32_t  thid = static_cast<int32_t>(s.gpr[5]);
            core.rpc_queue_threads_[qd] = thid;
            if (qd != 0u) {
                core.write32(qd + 0u, static_cast<uint32_t>(thid));
                core.write32(qd + 4u, 0u);
            }
            s.gpr[2] = 0u;
            break;
        }
        case ord::sifcmd::kSceSifRegisterRpc: {
            // MIPS O32 args: a0=sd, a1=sid, a2=func, a3=buf, sp+16=cfunc, sp+20=cbuf, sp+24=qd
            const uint32_t sd    = s.gpr[4];
            const uint32_t sid   = s.gpr[5];
            const uint32_t func  = s.gpr[6];
            const uint32_t buf   = s.gpr[7];
            const uint32_t cfunc = core.read32(s.gpr[29] + 16u);
            const uint32_t cbuf  = core.read32(s.gpr[29] + 20u);
            const uint32_t qd    = core.read32(s.gpr[29] + 24u);

            RegisteredSifRpc reg{};
            reg.sd_addr    = sd;
            reg.sid        = sid;
            reg.func_addr  = func;
            reg.buf_addr   = buf;
            reg.cfunc_addr = cfunc;
            reg.cbuf_addr  = cbuf;
            reg.qd_addr    = qd;
            const auto qit = core.rpc_queue_threads_.find(qd);
            reg.thread_id  = (qit != core.rpc_queue_threads_.end()) ? qit->second : core.current_thread_id_;
            core.rpc_servers_[sid] = reg;

            if (sd != 0u) {
                core.write32(sd + 0u, sid);
                core.write32(sd + 4u, func);
                core.write32(sd + 8u, buf);
                core.write32(sd + 16u, cfunc);
                core.write32(sd + 20u, cbuf);
                core.write32(sd + 40u, qd);
            }
            s.gpr[2] = 0u;
            break;
        }
        case ord::sifcmd::kSceSifBindRpc:
        case ord::sifcmd::kSceSifCallRpc:
        case ord::sifcmd::kSceSifCheckStatRpc:
        case ord::sifcmd::kSceSifGetNextRequest:
        case ord::sifcmd::kSceSifExecRequest:
            s.gpr[2] = 0u;
            break;
        case ord::sifcmd::kSceSifRpcLoop: {
            // Non-blocking cooperative RPC loop: park thread in RpcLoop state and yield!
            const uint32_t qd = s.gpr[4];
            if (core.current_thread_id_ > 0 && core.current_thread_id_ < static_cast<int32_t>(kMaxThreads)) {
                auto& cur = core.threads_[static_cast<std::size_t>(core.current_thread_id_)];
                s.gpr[2]        = 0u;
                s.pc            = s.gpr[31];
                s.next_pc       = s.pc + 4u;
                cur.ctx         = s;
                cur.status      = IopThreadState::RpcLoop;
                cur.wait_obj_id = static_cast<int32_t>(qd);
                core.current_thread_id_ = 0;
                (void)core.reschedule(s);
            } else {
                s.halted = 1u;
            }
            break;
        }
        default:
            s.gpr[2] = 0u;
            break;
    }
}

void IopCore::hle_cdvdman(IopCore& core, R3000aState& s, uint16_t ord) {
    switch (ord) {
        case 4u:  // sceCdInit
        case 11u: // sceCdSync
        case 14u: // sceCdDiskReady
            s.gpr[2] = 1u;
            break;
        case 6u: { // sceCdRead(lba, sectors, buf, mode)
            const uint32_t lba = s.gpr[4], cnt = s.gpr[5], buf = s.gpr[6];
            if (core.cdvd_cb_.read_sectors != nullptr && cnt > 0u) {
                std::vector<uint8_t> tmp(static_cast<std::size_t>(cnt) * 2048u);
                if (core.cdvd_cb_.read_sectors(core.cdvd_cb_.user, lba, cnt, tmp.data())) {
                    (void)core.write_bytes(buf, tmp.data(), tmp.size());
                    core.last_cd_error_ = 0;
                    s.gpr[2] = 1u;
                    return;
                }
            }
            core.last_cd_error_ = 0x30;
            s.gpr[2] = 0u;
            break;
        }
        case 10u: { // sceCdSearchFile(sceCdlFILE* fp, const char* name)
            const uint32_t fp = s.gpr[4];
            const std::string name = core.read_cstring(s.gpr[5], 256u);
            uint32_t lba = 0u, sz = 0u;
            if (core.cdvd_cb_.search_file != nullptr &&
                core.cdvd_cb_.search_file(core.cdvd_cb_.user, name.c_str(), lba, sz)) {
                if (fp != 0u) {
                    core.write32(fp + 0u, lba);
                    core.write32(fp + 4u, sz);
                }
                s.gpr[2] = 1u;
            } else {
                s.gpr[2] = 0u;
            }
            break;
        }
        case 12u: // sceCdGetError
            s.gpr[2] = static_cast<uint32_t>(core.last_cd_error_);
            break;
        case 13u: // sceCdGetDiskType -> PS2 DVD (0x14)
            s.gpr[2] = 0x14u;
            break;
        default:
            s.gpr[2] = 1u;
            break;
    }
}

void IopCore::hle_libsd(IopCore& /*core*/, R3000aState& s, uint16_t /*ord*/) {
    // Default fallback when IopSubsystem has not overridden "libsd" with Spu2Avx2::handle_libsd_hle
    s.gpr[2] = 0u;
}

bool IopCore::has_runnable_threads() const noexcept {
    for (std::size_t i = 1u; i < kMaxThreads; ++i) {
        if (threads_[i].status == IopThreadState::Ready || threads_[i].status == IopThreadState::Running) {
            return true;
        }
    }
    return false;
}

IopThread* IopCore::get_thread(int32_t tid) noexcept {
    if (tid <= 0 || tid >= static_cast<int32_t>(kMaxThreads)) return nullptr;
    return &threads_[static_cast<std::size_t>(tid)];
}

// ============================================================================
// PS2S v1.1 IOPM Binary Serialization (Zero Raw Host Pointers, Staged Load)
// ============================================================================
namespace {

inline constexpr uint32_t kIopCoreStateMagic   = 0x4D504F49u; // "IOPM"
inline constexpr uint32_t kIopCoreStateVersion = 1u;

class IopBinWriter {
public:
    std::vector<uint8_t>& out;
    explicit IopBinWriter(std::vector<uint8_t>& dst) : out(dst) {}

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

    template <typename T>
    void write_vec(const std::vector<T>& v) {
        const uint32_t cnt = static_cast<uint32_t>(v.size());
        write(cnt);
        if (cnt > 0u) write_bytes(v.data(), static_cast<std::size_t>(cnt) * sizeof(T));
    }
};

class IopBinReader {
public:
    IopBinReader(const uint8_t* d, std::size_t n) noexcept : data_(d), size_(n) {}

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

    [[nodiscard]] bool read_str(std::string& s, uint32_t max_len = 1u << 20u) {
        uint32_t len = 0u;
        if (!read(len) || len > max_len || len > (size_ - pos_)) return false;
        s.resize(len);
        if (len > 0u && !read_bytes(s.data(), len)) return false;
        return true;
    }

    template <typename T>
    [[nodiscard]] bool read_vec(std::vector<T>& v, uint32_t max_cnt = 1u << 20u) {
        uint32_t cnt = 0u;
        if (!read(cnt) || cnt > max_cnt) return false;
        const std::size_t bytes = static_cast<std::size_t>(cnt) * sizeof(T);
        if (bytes > (size_ - pos_)) return false;
        v.resize(cnt);
        if (bytes > 0u && !read_bytes(v.data(), bytes)) return false;
        return true;
    }

private:
    const uint8_t* data_ = nullptr;
    std::size_t    size_ = 0u;
    std::size_t    pos_  = 0u;
};

} // namespace

void IopCore::serialize_state(std::vector<uint8_t>& out) const {
    out.clear();
    out.reserve(kRamSize + 65536u);
    IopBinWriter w(out);

    w.write(kIopCoreStateMagic);
    w.write(kIopCoreStateVersion);

    // 2 MiB RAM, 1 KiB Scratchpad, SPU2 Shadow
    w.write_bytes(ram(), kRamSize);
    w.write_bytes(scratchpad_.data(), kScratchpadSize);
    w.write_bytes(spu2_shadow_.data(), spu2_shadow_.size() * sizeof(uint16_t));

    // Sparse stub_thunk_map_
    uint32_t nonzero_stubs = 0u;
    for (uint16_t tid : stub_thunk_map_) {
        if (tid != 0u) ++nonzero_stubs;
    }
    w.write(nonzero_stubs);
    for (uint32_t i = 0u; i < stub_thunk_map_.size(); ++i) {
        if (stub_thunk_map_[i] != 0u) {
            w.write(i);
            w.write(stub_thunk_map_[i]);
        }
    }

    // Import thunks (zero raw hle_fn pointers — reconstructed by lib_name + version on load!)
    const uint32_t thunk_cnt = static_cast<uint32_t>(import_thunks_.size());
    w.write(thunk_cnt);
    for (const auto& tk : import_thunks_) {
        w.write_str(tk.lib_name);
        w.write(tk.import_version);
        w.write(tk.ordinal);
        w.write(tk.stub_phys_addr);
        w.write(tk.guest_export_addr);
    }

    // Export tables
    w.write(static_cast<uint32_t>(export_tables_.size()));
    for (const auto& ex : export_tables_) {
        w.write_str(ex.lib_name);
        w.write(ex.version);
        w.write(ex.table_phys);
        w.write_vec(ex.fptrs);
    }

    // Hardware state
    w.write(i_stat_);
    w.write(i_mask_);
    w.write(i_ctrl_);
    w.write(dpcr_);
    w.write(dicr_);
    w.write(dpcr2_);
    w.write(dicr2_);
    w.write(dmacen_);
    w.write_bytes(dmac_channels_.data(), sizeof(dmac_channels_));
    w.write_bytes(timers_.data(), sizeof(timers_));
    w.write_bytes(sif_regs_.data(), sizeof(sif_regs_));
    w.write(system_cycles_);
    w.write(icache_flush_count_);
    w.write(total_thunk_calls_);
    w.write(unresolved_thunk_calls_);
    w.write(static_cast<uint8_t>(in_intr_context_ ? 1u : 0u));
    w.write(static_cast<uint8_t>(sif_initialized_ ? 1u : 0u));
    w.write(next_sif_dma_id_);
    w.write(last_cd_error_);

    // Sysmem & heaps
    w.write_vec(sysmem_free_);
    w.write_vec(sysmem_used_);
    w.write(static_cast<uint32_t>(heaps_.size()));
    for (const auto& kv : heaps_) {
        w.write(kv.first);
        w.write(kv.second.base_addr);
        w.write(kv.second.total_size);
        w.write_vec(kv.second.free_list);
        w.write_vec(kv.second.used_list);
    }

    // Threads
    w.write_bytes(threads_.data(), sizeof(threads_));
    w.write(current_thread_id_);

    // Kernel sync objects
    w.write(static_cast<uint32_t>(semas_.size()));
    for (const auto& s : semas_) {
        w.write(static_cast<uint8_t>(s.in_use ? 1u : 0u));
        w.write(s.attr);
        w.write(s.option);
        w.write(s.count);
        w.write(s.initial);
        w.write(s.max);
        w.write_vec(s.waiters);
    }
    w.write(static_cast<uint32_t>(evfs_.size()));
    for (const auto& e : evfs_) {
        w.write(static_cast<uint8_t>(e.in_use ? 1u : 0u));
        w.write(e.attr);
        w.write(e.option);
        w.write(e.bits);
        w.write_vec(e.waiters);
    }
    w.write(static_cast<uint32_t>(mbxs_.size()));
    for (const auto& m : mbxs_) {
        w.write(static_cast<uint8_t>(m.in_use ? 1u : 0u));
        w.write(m.attr);
        w.write(m.option);
        w.write_vec(m.msgs);
        w.write_vec(m.waiters);
    }
    w.write(static_cast<uint32_t>(fpls_.size()));
    for (const auto& f : fpls_) {
        w.write(static_cast<uint8_t>(f.in_use ? 1u : 0u));
        w.write(f.base_addr);
        w.write(f.block_size);
        w.write(f.num_blocks);
        w.write_vec(f.used_mask);
    }
    w.write(static_cast<uint32_t>(vpls_.size()));
    for (const auto& vp : vpls_) {
        w.write(static_cast<uint8_t>(vp.in_use ? 1u : 0u));
        w.write(vp.base_addr);
        w.write(vp.size);
        w.write_vec(vp.free_list);
        w.write_vec(vp.used_list);
    }

    w.write_bytes(intr_handlers_.data(), sizeof(intr_handlers_));
    w.write_vec(vblank_handlers_);
    w.write_vec(ioman_fds_);

    w.write(static_cast<uint32_t>(rpc_queue_threads_.size()));
    for (const auto& kv : rpc_queue_threads_) {
        w.write(kv.first);
        w.write(kv.second);
    }
    w.write(static_cast<uint32_t>(rpc_servers_.size()));
    for (const auto& kv : rpc_servers_) {
        w.write(kv.first);
        w.write(kv.second);
    }
    w.write(static_cast<uint32_t>(sif_cmd_handlers_.size()));
    for (const auto& kv : sif_cmd_handlers_) {
        w.write(kv.first);
        w.write(kv.second);
    }
    w.write_str(kprintf_log_);
}

bool IopCore::deserialize_state(const uint8_t* data, std::size_t size) {
    if (data == nullptr || size < 8u) return false;
    IopBinReader r(data, size);

    uint32_t magic = 0u, ver = 0u;
    if (!r.read(magic) || !r.read(ver) || magic != kIopCoreStateMagic || ver != kIopCoreStateVersion) {
        return false;
    }

    std::vector<uint32_t> staged_ram((kRamSize / 4u) + kPageCount, 0u);
    std::array<uint8_t, kScratchpadSize> staged_spr{};
    std::array<uint16_t, 1024u> staged_spu_shadow{};
    if (!r.read_bytes(staged_ram.data(), kRamSize) ||
        !r.read_bytes(staged_spr.data(), kScratchpadSize) ||
        !r.read_bytes(staged_spu_shadow.data(), staged_spu_shadow.size() * sizeof(uint16_t))) {
        return false;
    }

    // Sparse stub_thunk_map_
    uint32_t nonzero_stubs = 0u;
    if (!r.read(nonzero_stubs) || nonzero_stubs > kStubMapEntries) return false;
    std::vector<uint16_t> staged_stub_map(kStubMapEntries, 0u);
    for (uint32_t k = 0u; k < nonzero_stubs; ++k) {
        uint32_t idx = 0u;
        uint16_t tid = 0u;
        if (!r.read(idx) || !r.read(tid) || idx >= kStubMapEntries) return false;
        staged_stub_map[idx] = tid;
    }

    // Import thunks (reconstruct hle_fn safely from live registered HLE table!)
    uint32_t thunk_cnt = 0u;
    if (!r.read(thunk_cnt) || thunk_cnt == 0u || thunk_cnt > 65535u) return false;
    std::vector<ImportThunkEntry> staged_thunks(thunk_cnt);
    for (uint32_t i = 0u; i < thunk_cnt; ++i) {
        auto& tk = staged_thunks[i];
        if (!r.read_str(tk.lib_name, 64u) || !r.read(tk.import_version) || !r.read(tk.ordinal) ||
            !r.read(tk.stub_phys_addr) || !r.read(tk.guest_export_addr)) {
            return false;
        }
        if (i > 0u) {
            if (tk.lib_name == "__exit") {
                tk.hle_fn = &hle_thread_exit_thunk;
            } else {
                tk.hle_fn = find_hle_library(tk.lib_name, static_cast<uint16_t>(tk.import_version >> 8u));
            }
        }
    }
    for (uint32_t i = 0u; i < kStubMapEntries; ++i) {
        if (staged_stub_map[i] >= thunk_cnt) return false;
    }

    uint32_t exp_cnt = 0u;
    if (!r.read(exp_cnt) || exp_cnt > 4096u) return false;
    std::vector<ExportTableEntry> staged_exports(exp_cnt);
    for (uint32_t i = 0u; i < exp_cnt; ++i) {
        auto& ex = staged_exports[i];
        if (!r.read_str(ex.lib_name, 64u) || !r.read(ex.version) ||
            !r.read(ex.table_phys) || !r.read_vec(ex.fptrs, 4096u)) {
            return false;
        }
    }

    uint32_t s_istat = 0u, s_imask = 0u, s_ictrl = 0u;
    uint32_t s_dpcr = 0u, s_dicr = 0u, s_dpcr2 = 0u, s_dicr2 = 0u, s_dmacen = 0u;
    std::array<IopDmacChannel, kDmacChannels> s_dmac{};
    std::array<IopHardTimer, kHardTimers> s_timers{};
    std::array<uint32_t, 8u> s_sif{};
    uint64_t s_cycles = 0u, s_iflush = 0u, s_tcalls = 0u, s_utcalls = 0u;
    uint8_t  s_inintr = 0u, s_sifinit = 0u;
    uint32_t s_nextdma = 1u;
    int32_t  s_cderr = 0;

    if (!r.read(s_istat) || !r.read(s_imask) || !r.read(s_ictrl) ||
        !r.read(s_dpcr) || !r.read(s_dicr) || !r.read(s_dpcr2) || !r.read(s_dicr2) || !r.read(s_dmacen) ||
        !r.read_bytes(s_dmac.data(), sizeof(s_dmac)) ||
        !r.read_bytes(s_timers.data(), sizeof(s_timers)) ||
        !r.read_bytes(s_sif.data(), sizeof(s_sif)) ||
        !r.read(s_cycles) || !r.read(s_iflush) || !r.read(s_tcalls) || !r.read(s_utcalls) ||
        !r.read(s_inintr) || !r.read(s_sifinit) || !r.read(s_nextdma) || !r.read(s_cderr)) {
        return false;
    }

    std::vector<MemBlock> s_free, s_used;
    if (!r.read_vec(s_free, 65536u) || !r.read_vec(s_used, 65536u)) return false;

    uint32_t heap_cnt = 0u;
    if (!r.read(heap_cnt) || heap_cnt > 1024u) return false;
    std::unordered_map<uint32_t, IopHeap> s_heaps;
    for (uint32_t i = 0u; i < heap_cnt; ++i) {
        uint32_t key = 0u;
        IopHeap h{};
        if (!r.read(key) || !r.read(h.base_addr) || !r.read(h.total_size) ||
            !r.read_vec(h.free_list, 65536u) || !r.read_vec(h.used_list, 65536u)) {
            return false;
        }
        s_heaps[key] = std::move(h);
    }

    std::array<IopThread, kMaxThreads> s_threads{};
    int32_t s_cur_tid = 0;
    if (!r.read_bytes(s_threads.data(), sizeof(s_threads)) || !r.read(s_cur_tid)) return false;
    if (s_cur_tid < 0 || s_cur_tid >= static_cast<int32_t>(kMaxThreads)) return false;

    uint32_t sema_cnt = 0u;
    if (!r.read(sema_cnt) || sema_cnt > 4096u) return false;
    std::vector<IopSema> s_semas(sema_cnt);
    for (auto& sm : s_semas) {
        uint8_t u = 0u;
        if (!r.read(u) || !r.read(sm.attr) || !r.read(sm.option) || !r.read(sm.count) ||
            !r.read(sm.initial) || !r.read(sm.max) || !r.read_vec(sm.waiters, 256u)) return false;
        sm.in_use = (u != 0u);
    }

    uint32_t evf_cnt = 0u;
    if (!r.read(evf_cnt) || evf_cnt > 4096u) return false;
    std::vector<IopEventFlag> s_evfs(evf_cnt);
    for (auto& ef : s_evfs) {
        uint8_t u = 0u;
        if (!r.read(u) || !r.read(ef.attr) || !r.read(ef.option) ||
            !r.read(ef.bits) || !r.read_vec(ef.waiters, 256u)) return false;
        ef.in_use = (u != 0u);
    }

    uint32_t mbx_cnt = 0u;
    if (!r.read(mbx_cnt) || mbx_cnt > 4096u) return false;
    std::vector<IopMbx> s_mbxs(mbx_cnt);
    for (auto& m : s_mbxs) {
        uint8_t u = 0u;
        if (!r.read(u) || !r.read(m.attr) || !r.read(m.option) ||
            !r.read_vec(m.msgs, 4096u) || !r.read_vec(m.waiters, 256u)) return false;
        m.in_use = (u != 0u);
    }

    uint32_t fpl_cnt = 0u;
    if (!r.read(fpl_cnt) || fpl_cnt > 4096u) return false;
    std::vector<IopFpl> s_fpls(fpl_cnt);
    for (auto& f : s_fpls) {
        uint8_t u = 0u;
        if (!r.read(u) || !r.read(f.base_addr) || !r.read(f.block_size) ||
            !r.read(f.num_blocks) || !r.read_vec(f.used_mask, 65536u)) return false;
        f.in_use = (u != 0u);
    }

    uint32_t vpl_cnt = 0u;
    if (!r.read(vpl_cnt) || vpl_cnt > 4096u) return false;
    std::vector<IopVpl> s_vpls(vpl_cnt);
    for (auto& vp : s_vpls) {
        uint8_t u = 0u;
        if (!r.read(u) || !r.read(vp.base_addr) || !r.read(vp.size) ||
            !r.read_vec(vp.free_list, 65536u) || !r.read_vec(vp.used_list, 65536u)) return false;
        vp.in_use = (u != 0u);
    }

    std::array<IntrHandlerSlot, 32u> s_intr{};
    std::vector<VblankHandlerSlot> s_vb;
    std::vector<IomanFd> s_fds;
    if (!r.read_bytes(s_intr.data(), sizeof(s_intr)) ||
        !r.read_vec(s_vb, 256u) || !r.read_vec(s_fds, 4096u)) {
        return false;
    }

    uint32_t rq_cnt = 0u;
    if (!r.read(rq_cnt) || rq_cnt > 4096u) return false;
    std::unordered_map<uint32_t, int32_t> s_rqt;
    for (uint32_t i = 0u; i < rq_cnt; ++i) {
        uint32_t k = 0u; int32_t v = 0;
        if (!r.read(k) || !r.read(v)) return false;
        s_rqt[k] = v;
    }

    uint32_t rs_cnt = 0u;
    if (!r.read(rs_cnt) || rs_cnt > 4096u) return false;
    std::unordered_map<uint32_t, RegisteredSifRpc> s_rpcs;
    for (uint32_t i = 0u; i < rs_cnt; ++i) {
        uint32_t k = 0u; RegisteredSifRpc v{};
        if (!r.read(k) || !r.read(v)) return false;
        s_rpcs[k] = v;
    }

    uint32_t sc_cnt = 0u;
    if (!r.read(sc_cnt) || sc_cnt > 4096u) return false;
    std::unordered_map<uint32_t, RegisteredSifCmdHandler> s_cmds;
    for (uint32_t i = 0u; i < sc_cnt; ++i) {
        uint32_t k = 0u; RegisteredSifCmdHandler v{};
        if (!r.read(k) || !r.read(v)) return false;
        s_cmds[k] = v;
    }

    std::string s_log;
    if (!r.read_str(s_log, 4u * 1024u * 1024u)) return false;

    // Preserve previous page generations and bump every page so JIT invalidates cleanly
    const uint32_t* old_gen = page_generation_data();
    uint32_t* new_gen = staged_ram.data() + (kRamSize / 4u);
    for (std::size_t p = 0u; p < kPageCount; ++p) {
        uint32_t g = old_gen[p] + 1u;
        new_gen[p] = (g == 0u) ? 1u : g;
    }

    // Atomic commit after full validation
    ram_and_gen_            = std::move(staged_ram);
    scratchpad_             = staged_spr;
    spu2_shadow_            = staged_spu_shadow;
    stub_thunk_map_         = std::move(staged_stub_map);
    import_thunks_          = std::move(staged_thunks);
    export_tables_          = std::move(staged_exports);
    i_stat_                 = s_istat;
    i_mask_                 = s_imask;
    i_ctrl_                 = s_ictrl;
    dpcr_                   = s_dpcr;
    dicr_                   = s_dicr;
    dpcr2_                  = s_dpcr2;
    dicr2_                  = s_dicr2;
    dmacen_                 = s_dmacen;
    dmac_channels_          = s_dmac;
    timers_                 = s_timers;
    sif_regs_               = s_sif;
    system_cycles_          = s_cycles;
    icache_flush_count_     = s_iflush;
    total_thunk_calls_      = s_tcalls;
    unresolved_thunk_calls_ = s_utcalls;
    in_intr_context_        = (s_inintr != 0u);
    sif_initialized_        = (s_sifinit != 0u);
    next_sif_dma_id_        = s_nextdma;
    last_cd_error_          = s_cderr;
    sysmem_free_            = std::move(s_free);
    sysmem_used_            = std::move(s_used);
    heaps_                  = std::move(s_heaps);
    threads_                = s_threads;
    current_thread_id_      = s_cur_tid;
    semas_                  = std::move(s_semas);
    evfs_                   = std::move(s_evfs);
    mbxs_                   = std::move(s_mbxs);
    fpls_                   = std::move(s_fpls);
    vpls_                   = std::move(s_vpls);
    intr_handlers_          = s_intr;
    vblank_handlers_        = std::move(s_vb);
    ioman_fds_              = std::move(s_fds);
    rpc_queue_threads_      = std::move(s_rqt);
    rpc_servers_            = std::move(s_rpcs);
    sif_cmd_handlers_       = std::move(s_cmds);
    kprintf_log_            = std::move(s_log);
    return true;
}

} // namespace ps2::iop
