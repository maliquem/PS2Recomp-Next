// src/ee/savestate.cpp
#include "ee/savestate.hpp"

#include "common/xxh3_64.hpp"
#include "iop_hle/iop_subsystem.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <memory>

namespace ps2::ee {

// ============================================================================
// Zero-Dependency AVX2-Accelerated LZ4-Style Block Codec
// ============================================================================

namespace {

inline constexpr uint32_t kLz4HashBits   = 14u;
inline constexpr uint32_t kLz4HashSize   = 1u << kLz4HashBits;
inline constexpr uint32_t kLz4MinMatch   = 4u;
inline constexpr uint32_t kLz4MaxDist    = 65535u;
inline constexpr uint32_t kLz4LastLits   = 5u;
inline constexpr uint32_t kLz4MfLimit    = 12u;

[[gnu::always_inline]] inline uint32_t read_u32_unaligned(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[gnu::always_inline]] inline uint64_t read_u64_unaligned(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[gnu::always_inline]] inline uint32_t lz4_hash4(uint32_t v) noexcept {
    return (v * 2654435761u) >> (32u - kLz4HashBits);
}

inline void emit_lz4_length(std::vector<uint8_t>& out, std::size_t extra_len) {
    while (extra_len >= 255u) {
        out.push_back(255u);
        extra_len -= 255u;
    }
    out.push_back(static_cast<uint8_t>(extra_len));
}

[[nodiscard]] inline std::size_t extend_match_avx2(const uint8_t* a, const uint8_t* b,
                                                   std::size_t max_len) noexcept {
    std::size_t len = 0u;
#if defined(__AVX2__)
    while (len + 32u <= max_len) {
        const __m256i va   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + len));
        const __m256i vb   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + len));
        const uint32_t eq  = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
        if (eq != 0xFFFFFFFFu) {
            return len + static_cast<std::size_t>(std::countr_zero(~eq));
        }
        len += 32u;
    }
#endif
    while (len + 8u <= max_len) {
        const uint64_t diff = read_u64_unaligned(a + len) ^ read_u64_unaligned(b + len);
        if (diff != 0u) {
            return len + static_cast<std::size_t>(std::countr_zero(diff) >> 3u);
        }
        len += 8u;
    }
    while (len < max_len && a[len] == b[len]) {
        ++len;
    }
    return len;
}

// ============================================================================
// Bounds-Checked Binary Writer & Reader (Explicit Little-Endian, Zero Raw Ptr Dumps)
// ============================================================================

class BinWriter {
public:
    std::vector<uint8_t> buf{};

    template <typename T>
    void write(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const std::size_t pos = buf.size();
        buf.resize(pos + sizeof(T));
        std::memcpy(buf.data() + pos, &v, sizeof(T));
    }

    void write_bytes(const void* data, std::size_t len) {
        if (len == 0u) return;
        const std::size_t pos = buf.size();
        buf.resize(pos + len);
        std::memcpy(buf.data() + pos, data, len);
    }
};

class BinReader {
public:
    BinReader(const uint8_t* data, std::size_t size) noexcept
        : data_(data), size_(size) {}

    template <typename T>
    [[nodiscard]] bool read(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        if (sizeof(T) > (size_ - pos_)) return false;
        std::memcpy(&out, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    [[nodiscard]] bool read_bytes(void* dst, std::size_t len) noexcept {
        if (len > (size_ - pos_)) return false;
        if (len > 0u) {
            std::memcpy(dst, data_ + pos_, len);
            pos_ += len;
        }
        return true;
    }

    [[nodiscard]] std::size_t remaining() const noexcept { return size_ - pos_; }

private:
    const uint8_t* data_ = nullptr;
    std::size_t    size_ = 0;
    std::size_t    pos_  = 0;
};

constexpr uint16_t kChunkSchemaV1 = 1u;

uint64_t compute_ps2s_file_hash(const uint8_t* data, std::size_t size) noexcept {
    // Hash header[0..24) (before file_xxh3_64 at offset 24) + header[32..48) + all remaining bytes
    ps2::common::Xxh3State st;
    st.update(data, offsetof(Ps2sHeader, file_xxh3_64));
    constexpr std::size_t kAfterHash = offsetof(Ps2sHeader, file_xxh3_64) + sizeof(uint64_t);
    st.update(data + kAfterHash, size - kAfterHash);
    return st.digest();
}

} // namespace

std::vector<uint8_t> lz4_compress_block(const uint8_t* src, std::size_t src_size) {
    std::vector<uint8_t> out;
    if (src == nullptr || src_size == 0u) {
        return out;
    }

    out.reserve(std::min<std::size_t>(src_size + (src_size / 255u) + 16u, src_size + 65536u));

    if (src_size < kLz4MfLimit) {
        const uint8_t token = static_cast<uint8_t>((std::min<std::size_t>(src_size, 15u)) << 4u);
        out.push_back(token);
        if (src_size >= 15u) emit_lz4_length(out, src_size - 15u);
        out.insert(out.end(), src, src + src_size);
        return out;
    }

    std::vector<uint32_t> hash_table(kLz4HashSize, 0u);
    const std::size_t mf_limit    = src_size - kLz4MfLimit;
    const std::size_t match_limit = src_size - kLz4LastLits;

    std::size_t anchor = 0u;
    std::size_t ip     = 0u;

    // Seed hash entry 0 and start searching from byte 1
    hash_table[lz4_hash4(read_u32_unaligned(src))] = 0u;
    ip = 1u;

    while (ip <= mf_limit) {
        std::size_t match_pos  = 0u;
        bool        found      = false;
        std::size_t find_step  = 1u;
        std::size_t search_ctr = 1u << 6u;

        while (ip <= mf_limit) {
            const uint32_t h    = lz4_hash4(read_u32_unaligned(src + ip));
            const uint32_t cand = hash_table[h];
            hash_table[h]       = static_cast<uint32_t>(ip);

            if (ip > cand && (ip - cand) <= kLz4MaxDist &&
                read_u32_unaligned(src + cand) == read_u32_unaligned(src + ip)) {
                match_pos = cand;
                found     = true;
                break;
            }
            ip += find_step;
            ++search_ctr;
            find_step = search_ctr >> 6u;
        }

        if (!found) {
            break;
        }

        // Extend match backwards where possible without crossing anchor
        while (ip > anchor && match_pos > 0u && src[ip - 1u] == src[match_pos - 1u]) {
            --ip;
            --match_pos;
        }

        const std::size_t lit_len  = ip - anchor;
        const uint16_t    distance = static_cast<uint16_t>(ip - match_pos);

        // Extend match forwards using AVX2 32-byte vector comparisons
        const std::size_t max_ext   = match_limit - (ip + kLz4MinMatch);
        const std::size_t ext_len   = extend_match_avx2(src + match_pos + kLz4MinMatch,
                                                        src + ip + kLz4MinMatch, max_ext);
        const std::size_t match_len = kLz4MinMatch + ext_len;
        const std::size_t ml_code   = match_len - kLz4MinMatch;

        const uint8_t token = static_cast<uint8_t>(
            (std::min<std::size_t>(lit_len, 15u) << 4u) | std::min<std::size_t>(ml_code, 15u));
        out.push_back(token);

        if (lit_len >= 15u) {
            emit_lz4_length(out, lit_len - 15u);
        }
        if (lit_len > 0u) {
            out.insert(out.end(), src + anchor, src + anchor + lit_len);
        }

        out.push_back(static_cast<uint8_t>(distance & 0xFFu));
        out.push_back(static_cast<uint8_t>((distance >> 8u) & 0xFFu));

        if (ml_code >= 15u) {
            emit_lz4_length(out, ml_code - 15u);
        }

        ip += match_len;
        anchor = ip;

        if (ip <= mf_limit) {
            hash_table[lz4_hash4(read_u32_unaligned(src + ip - 2u))] = static_cast<uint32_t>(ip - 2u);
        }
    }

    // Emit final literal-only sequence
    const std::size_t tail_lits = src_size - anchor;
    const uint8_t token = static_cast<uint8_t>(std::min<std::size_t>(tail_lits, 15u) << 4u);
    out.push_back(token);
    if (tail_lits >= 15u) {
        emit_lz4_length(out, tail_lits - 15u);
    }
    if (tail_lits > 0u) {
        out.insert(out.end(), src + anchor, src + src_size);
    }
    return out;
}

bool lz4_decompress_block(const uint8_t* src, std::size_t src_size,
                          uint8_t* dst, std::size_t expected_dst_size) noexcept {
    if (expected_dst_size == 0u) {
        return src_size == 0u;
    }
    if (src == nullptr || dst == nullptr || src_size == 0u) {
        return false;
    }

    std::size_t sp = 0u;
    std::size_t dp = 0u;

    while (sp < src_size) {
        const uint8_t token = src[sp++];
        std::size_t lit_len = static_cast<std::size_t>(token >> 4u);

        if (lit_len == 15u) {
            uint8_t extra = 0u;
            do {
                if (sp >= src_size) return false;
                extra = src[sp++];
                if (extra > (expected_dst_size - dp) || lit_len > (expected_dst_size - dp) - extra) {
                    return false;
                }
                lit_len += extra;
            } while (extra == 255u);
        }

        if (lit_len > (src_size - sp) || lit_len > (expected_dst_size - dp)) {
            return false;
        }
        if (lit_len > 0u) {
            std::memcpy(dst + dp, src + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        }

        if (sp == src_size) {
            break; // Last sequence has no match section
        }

        if ((src_size - sp) < 2u) {
            return false;
        }
        const uint16_t offset = static_cast<uint16_t>(
            static_cast<uint16_t>(src[sp]) | (static_cast<uint16_t>(src[sp + 1u]) << 8u));
        sp += 2u;

        if (offset == 0u || offset > dp) {
            return false;
        }

        std::size_t match_len = static_cast<std::size_t>(token & 0x0Fu) + kLz4MinMatch;
        if ((token & 0x0Fu) == 15u) {
            uint8_t extra = 0u;
            do {
                if (sp >= src_size) return false;
                extra = src[sp++];
                if (extra > (expected_dst_size - dp) || match_len > (expected_dst_size - dp) - extra) {
                    return false;
                }
                match_len += extra;
            } while (extra == 255u);
        }

        if (match_len > (expected_dst_size - dp)) {
            return false;
        }

        if (offset == 1u) {
            std::memset(dst + dp, dst[dp - 1u], match_len);
            dp += match_len;
        } else if (offset >= 32u) {
            std::size_t rem = match_len;
#if defined(__AVX2__)
            while (rem >= 32u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + dp - offset));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + dp), v);
                dp += 32u;
                rem -= 32u;
            }
#endif
            while (rem > 0u) {
                const std::size_t chunk = std::min<std::size_t>(rem, offset);
                std::memcpy(dst + dp, dst + dp - offset, chunk);
                dp += chunk;
                rem -= chunk;
            }
        } else if (offset >= 8u) {
            std::size_t rem = match_len;
            while (rem >= 8u) {
                std::memcpy(dst + dp, dst + dp - offset, 8u);
                dp += 8u;
                rem -= 8u;
            }
            for (std::size_t k = 0u; k < rem; ++k) {
                dst[dp] = dst[dp - offset];
                ++dp;
            }
        } else {
            for (std::size_t k = 0u; k < match_len; ++k) {
                dst[dp] = dst[dp - offset];
                ++dp;
            }
        }
    }

    return (dp == expected_dst_size && sp == src_size);
}

// ============================================================================
// PS2S Chunk Serializers (Zero Raw Host Stack Pointers)
// ============================================================================

struct SaveStateManager::Serializer {
static std::vector<uint8_t> serialize_kernel_chunk(const EeKernel& k) {
    BinWriter w;
    w.write(k.global_cycles_);
    w.write(k.next_hw_event_cycle_);
    w.write(k.next_vblank_start_cycle_);
    w.write(k.next_vblank_end_cycle_);
    w.write(static_cast<uint8_t>(k.in_vblank_ ? 1u : 0u));
    w.write(static_cast<uint8_t>(k.dispatch_enabled_ ? 1u : 0u));
    w.write(static_cast<uint8_t>(k.ee_ie_enabled_ ? 1u : 0u));
    w.write(static_cast<uint8_t>(k.halted_ ? 1u : 0u));
    w.write(k.vblank_count_);
    w.write(k.current_tid_);
    w.write(k.exit_status_);
    w.write(k.default_timeslice_cycles_);
    w.write(k.ready_mask_lo_);
    w.write(k.ready_mask_hi_);
    w.write(k.ready_head_);
    w.write(k.ready_tail_);
    w.write(k.heap_base_);
    w.write(k.heap_end_);
    w.write(k.vsync_counter_addr_);
    w.write(k.vsync_flag_addr_);
    w.write(k.next_sif_dma_id_);
    w.write(k.sif_regs_);
    w.write(k.osd_config_param_);
    w.write(k.syscall_overrides_);
    return w.buf;
}

static std::vector<uint8_t> serialize_threads_chunk(const EeKernel& k) {
    BinWriter w;
    uint32_t active_count = 0u;
    for (const auto& t : k.threads_) {
        if (t != nullptr && t->used) ++active_count;
    }
    w.write(active_count);

    for (const auto& slot : k.threads_) {
        if (slot == nullptr || !slot->used) continue;
        const auto& t = *slot;
        w.write(t.id);
        w.write(t.status);
        w.write(t.entry_pc);
        w.write(t.stack);
        w.write(t.stack_size);
        w.write(t.gp_reg);
        w.write(t.initial_priority);
        w.write(t.current_priority);
        w.write(t.attr);
        w.write(t.option);
        w.write(t.wait_type);
        w.write(t.wait_id);
        w.write(t.wait_result);
        w.write(t.wait_evf_pattern);
        w.write(t.wait_evf_mode);
        w.write(t.wait_evf_res_addr);
        w.write(t.wakeup_count);
        w.write(t.suspend_count);
        w.write(static_cast<uint8_t>(t.pending_syscall_result_apply ? 1u : 0u));
        w.write(static_cast<uint8_t>(t.has_saved_budget ? 1u : 0u));
        w.write(t.next_in_queue);
        w.write(t.prev_in_queue);

        // Architectural EEContext state ONLY — zero host pointers (rdram/fastmem_base/scratchpad_ptr/fiber)!
        const EEContext& c = t.ctx;
        w.write_bytes(c.gpr.data(), sizeof(c.gpr));
        w.write(c.hi[0]);
        w.write(c.hi[1]);
        w.write(c.lo[0]);
        w.write(c.lo[1]);
        w.write(c.sa);
        w.write(c.pc);
        w.write_bytes(c.fpr.data(), sizeof(c.fpr));
        w.write(c.fpu_acc);
        w.write(c.fcr0);
        w.write(c.fcr31);
        w.write_bytes(c.vu0_vf.data(), sizeof(c.vu0_vf));
        w.write_bytes(c.vu0_vi.data(), sizeof(c.vu0_vi));
        w.write_bytes(&c.vu0_acc, sizeof(c.vu0_acc));
        w.write(c.vu0_q);
        w.write(c.vu0_p);
        w.write(c.vu0_i);
        w.write(c.vu0_clip);
        w.write(c.vu0_mac);
        w.write(c.vu0_status);
        w.write(c.cycle_budget);
        w.write(c.total_cycles);
        w.write(c.cop0_status);
        w.write(c.cop0_cause);
        w.write(c.cop0_epc);
        w.write(c.cop0_count);
        w.write(c.cop0_compare);
        w.write(c.current_recomp_draw_tag);
        w.write(c.mfifo.d_ctrl);
        w.write(c.mfifo.d_rbor);
        w.write(c.mfifo.d_rbsr);
        w.write(c.mfifo.d_stadr);
        w.write(c.mfifo.d1_tadr.load(std::memory_order_relaxed));
        w.write(c.mfifo.d2_tadr.load(std::memory_order_relaxed));
        w.write(c.mfifo.d8_madr.load(std::memory_order_relaxed));
        w.write(c.causal_seq_counter.load(std::memory_order_relaxed));
    }
    return w.buf;
}

static std::vector<uint8_t> serialize_semas_chunk(const EeKernel& k) {
    BinWriter w;
    uint32_t count = 0u;
    for (const auto& s : k.semas_) {
        if (s.used) ++count;
    }
    w.write(count);
    for (const auto& s : k.semas_) {
        if (!s.used) continue;
        w.write(s.id);
        w.write(s.count);
        w.write(s.max_count);
        w.write(s.init_count);
        w.write(s.attr);
        w.write(s.option);
        w.write(s.wait_head);
        w.write(s.wait_tail);
        w.write(s.wait_threads);
    }
    return w.buf;
}

static std::vector<uint8_t> serialize_evfs_chunk(const EeKernel& k) {
    BinWriter w;
    uint32_t count = 0u;
    for (const auto& e : k.evfs_) {
        if (e.used) ++count;
    }
    w.write(count);
    for (const auto& e : k.evfs_) {
        if (!e.used) continue;
        w.write(e.id);
        w.write(e.attr);
        w.write(e.option);
        w.write(e.init_bits);
        w.write(e.current_bits);
        w.write(e.wait_head);
        w.write(e.wait_tail);
        w.write(e.wait_threads);
    }
    return w.buf;
}

static std::vector<uint8_t> serialize_alarms_chunk(const EeKernel& k) {
    BinWriter w;
    w.write(k.next_alarm_id_);
    uint32_t count = 0u;
    for (const auto& a : k.alarms_) {
        if (a.active && a.handler_pc != 0u) ++count;
    }
    w.write(count);
    for (const auto& a : k.alarms_) {
        if (!a.active || a.handler_pc == 0u) continue;
        w.write(a.id);
        w.write(a.hsync_ticks);
        w.write(a.fire_cycle);
        w.write(a.handler_pc);
        w.write(a.gp);
        w.write(a.common_arg);
    }
    return w.buf;
}

static std::vector<uint8_t> serialize_timers_chunk(const EeKernel& k) {
    BinWriter w;
    for (const auto& t : k.timers_) {
        w.write(t.count);
        w.write(t.comp);
        w.write(t.hold);
        w.write(t.mode);
        w.write(t.last_sync_cycle);
        w.write(t.sub_cycle_rem);
    }
    return w.buf;
}

static std::vector<uint8_t> serialize_irqs_chunk(const EeKernel& k) {
    BinWriter w;
    w.write(k.i_stat_);
    w.write(k.i_mask_);
    w.write(k.d_stat_);
    w.write(k.d_ctrl_);
    w.write(k.next_irq_handler_id_);

    uint32_t intc_count = 0u;
    for (const auto& vec : k.intc_handlers_) {
        for (const auto& h : vec) {
            if (h.active && h.handler_pc != 0u) ++intc_count;
        }
    }
    w.write(intc_count);
    for (const auto& vec : k.intc_handlers_) {
        for (const auto& h : vec) {
            if (!h.active || h.handler_pc == 0u) continue;
            w.write(h.id);
            w.write(h.cause);
            w.write(h.handler_pc);
            w.write(h.gp);
            w.write(h.arg);
            w.write(static_cast<uint8_t>(h.enabled ? 1u : 0u));
        }
    }

    uint32_t dmac_count = 0u;
    for (const auto& vec : k.dmac_handlers_) {
        for (const auto& h : vec) {
            if (h.active && h.handler_pc != 0u) ++dmac_count;
        }
    }
    w.write(dmac_count);
    for (const auto& vec : k.dmac_handlers_) {
        for (const auto& h : vec) {
            if (!h.active || h.handler_pc == 0u) continue;
            w.write(h.id);
            w.write(h.cause);
            w.write(h.handler_pc);
            w.write(h.gp);
            w.write(h.arg);
            w.write(static_cast<uint8_t>(h.enabled ? 1u : 0u));
        }
    }
    return w.buf;
}

static std::vector<uint8_t> serialize_gs_priv_chunk(const EeKernel& k) {
    BinWriter w;
    const GsPrivRegs& g = k.arena_.mmio().gs_priv();
    w.write(g.pmode);
    w.write(g.smode1);
    w.write(g.smode2);
    w.write(g.srfsh);
    w.write(g.synch1);
    w.write(g.synch2);
    w.write(g.syncv);
    w.write(g.dispfb1);
    w.write(g.display1);
    w.write(g.dispfb2);
    w.write(g.display2);
    w.write(g.extbuf);
    w.write(g.extdata);
    w.write(g.extwrite);
    w.write(g.bgcolor);
    w.write(g.csr);
    w.write(g.imr);
    w.write(g.busdir);
    w.write(g.siglblid);
    return w.buf;
}
}; // struct SaveStateManager::Serializer

// ============================================================================
// SaveStateManager Implementation
// ============================================================================

SaveStateStatus SaveStateManager::save_to_buffer(const EeKernel& kernel,
                                                 std::vector<uint8_t>& out_buffer,
                                                 SaveOptions options) {
    return save_to_buffer(kernel, nullptr, out_buffer, options);
}

SaveStateStatus SaveStateManager::save_to_buffer(const EeKernel& kernel,
                                                 const ps2::iop::IopSubsystem* iop,
                                                 std::vector<uint8_t>& out_buffer,
                                                 SaveOptions options) {
    if (!kernel.arena_.is_initialized()) {
        return SaveStateStatus::ArenaNotInitialized;
    }

    struct RawChunk {
        uint32_t             tag;
        uint16_t             schema_version;
        const uint8_t*       external_ptr;
        std::size_t          external_size;
        std::vector<uint8_t> owned_data;
    };

    std::vector<RawChunk> chunks;
    chunks.reserve((iop != nullptr) ? 13u : 11u);

    chunks.push_back(RawChunk{kChunkRdram, kChunkSchemaV1, kernel.arena_.rdram_ptr(), kFastMemRdramBytes, {}});
    chunks.push_back(RawChunk{kChunkSpram, kChunkSchemaV1, kernel.arena_.scratchpad_ptr(), kFastMemScratchpadActive, {}});
    chunks.push_back(RawChunk{kChunkVuMem, kChunkSchemaV1, kernel.arena_.vu_mem_ptr(), kFastMemVuMemBytes, {}});
    chunks.push_back(RawChunk{kChunkKernel,  kChunkSchemaV1, nullptr, 0u, Serializer::serialize_kernel_chunk(kernel)});
    chunks.push_back(RawChunk{kChunkThreads, kChunkSchemaV1, nullptr, 0u, Serializer::serialize_threads_chunk(kernel)});
    chunks.push_back(RawChunk{kChunkSemas,   kChunkSchemaV1, nullptr, 0u, Serializer::serialize_semas_chunk(kernel)});
    chunks.push_back(RawChunk{kChunkEvfs,    kChunkSchemaV1, nullptr, 0u, Serializer::serialize_evfs_chunk(kernel)});
    chunks.push_back(RawChunk{kChunkAlarms,  kChunkSchemaV1, nullptr, 0u, Serializer::serialize_alarms_chunk(kernel)});
    chunks.push_back(RawChunk{kChunkTimers,  kChunkSchemaV1, nullptr, 0u, Serializer::serialize_timers_chunk(kernel)});
    chunks.push_back(RawChunk{kChunkIrqs,    kChunkSchemaV1, nullptr, 0u, Serializer::serialize_irqs_chunk(kernel)});
    chunks.push_back(RawChunk{kChunkGsPriv,  kChunkSchemaV1, nullptr, 0u, Serializer::serialize_gs_priv_chunk(kernel)});

    if (iop != nullptr) {
        std::vector<uint8_t> iopm_blob;
        std::vector<uint8_t> spu2_blob;
        iop->serialize_iopm_chunk(iopm_blob);
        iop->serialize_spu2_chunk(spu2_blob);
        chunks.push_back(RawChunk{kChunkIopm, kChunkSchemaV1, nullptr, 0u, std::move(iopm_blob)});
        chunks.push_back(RawChunk{kChunkSpu2, kChunkSchemaV1, nullptr, 0u, std::move(spu2_blob)});
    }

    out_buffer.clear();
    out_buffer.resize(sizeof(Ps2sHeader), 0u);

    std::vector<Ps2sChunkDirEntry> directory;
    directory.reserve(chunks.size());

    for (const RawChunk& rc : chunks) {
        const uint8_t* raw_ptr = (rc.external_ptr != nullptr) ? rc.external_ptr : rc.owned_data.data();
        const std::size_t raw_len = (rc.external_ptr != nullptr) ? rc.external_size : rc.owned_data.size();

        Ps2sChunkDirEntry entry{};
        entry.tag                  = rc.tag;
        entry.schema_version       = rc.schema_version;
        entry.offset               = static_cast<uint64_t>(out_buffer.size());
        entry.uncompressed_size    = static_cast<uint32_t>(raw_len);
        entry.uncompressed_xxh3_64 = ps2::common::xxh3_64(raw_ptr, raw_len);

        if (options.enable_compression && raw_len >= 32u) {
            std::vector<uint8_t> comp = lz4_compress_block(raw_ptr, raw_len);
            if (!comp.empty() && comp.size() < raw_len) {
                entry.compression     = kPs2sCompLz4Block;
                entry.compressed_size = static_cast<uint32_t>(comp.size());
                out_buffer.insert(out_buffer.end(), comp.begin(), comp.end());
            } else {
                entry.compression     = kPs2sCompNone;
                entry.compressed_size = static_cast<uint32_t>(raw_len);
                out_buffer.insert(out_buffer.end(), raw_ptr, raw_ptr + raw_len);
            }
        } else {
            entry.compression     = kPs2sCompNone;
            entry.compressed_size = static_cast<uint32_t>(raw_len);
            if (raw_len > 0u) {
                out_buffer.insert(out_buffer.end(), raw_ptr, raw_ptr + raw_len);
            }
        }

        // Pad chunk to 8-byte alignment
        while ((out_buffer.size() & 7u) != 0u) {
            out_buffer.push_back(0u);
        }
        directory.push_back(entry);
    }

    const uint64_t dir_offset = static_cast<uint64_t>(out_buffer.size());
    const std::size_t dir_bytes = directory.size() * sizeof(Ps2sChunkDirEntry);
    out_buffer.resize(out_buffer.size() + dir_bytes);
    std::memcpy(out_buffer.data() + dir_offset, directory.data(), dir_bytes);

    Ps2sHeader hdr{};
    hdr.magic            = kPs2sMagic;
    hdr.format_major     = kPs2sFormatMajor;
    hdr.format_minor     = (iop != nullptr) ? kPs2sFormatMinorV11 : kPs2sFormatMinorV10;
    hdr.flags            = options.enable_compression ? 1u : 0u;
    hdr.chunk_count      = static_cast<uint32_t>(directory.size());
    hdr.directory_offset = dir_offset;
    hdr.file_xxh3_64     = 0u;
    hdr.timestamp_cycles = kernel.global_cycles_;
    hdr.reserved         = 0u;

    std::memcpy(out_buffer.data(), &hdr, sizeof(hdr));
    hdr.file_xxh3_64 = compute_ps2s_file_hash(out_buffer.data(), out_buffer.size());
    std::memcpy(out_buffer.data(), &hdr, sizeof(hdr));
    return SaveStateStatus::Ok;
}

SaveStateStatus SaveStateManager::inspect_buffer(const uint8_t* data, std::size_t size,
                                                 SaveStateSummary& out_summary) {
    out_summary = SaveStateSummary{};
    if (data == nullptr || size < sizeof(Ps2sHeader)) {
        return SaveStateStatus::TruncatedBuffer;
    }

    Ps2sHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.magic != kPs2sMagic) {
        return SaveStateStatus::InvalidMagic;
    }
    if (hdr.format_major != kPs2sFormatMajor || hdr.format_minor > kPs2sFormatMinorV11) {
        return SaveStateStatus::UnsupportedVersion;
    }

    const uint64_t computed_hash = compute_ps2s_file_hash(data, size);
    if (computed_hash != hdr.file_xxh3_64) {
        return SaveStateStatus::ChecksumMismatch;
    }

    if (hdr.chunk_count > 1024u || hdr.directory_offset < sizeof(Ps2sHeader) || hdr.directory_offset > size) {
        return SaveStateStatus::CorruptDirectory;
    }
    const std::size_t dir_bytes = static_cast<std::size_t>(hdr.chunk_count) * sizeof(Ps2sChunkDirEntry);
    if (dir_bytes > (size - static_cast<std::size_t>(hdr.directory_offset))) {
        return SaveStateStatus::CorruptDirectory;
    }

    out_summary.header      = hdr;
    out_summary.total_bytes = size;
    out_summary.directory.resize(hdr.chunk_count);
    if (dir_bytes > 0u) {
        std::memcpy(out_summary.directory.data(), data + hdr.directory_offset, dir_bytes);
    }

    for (const Ps2sChunkDirEntry& e : out_summary.directory) {
        if (e.offset < sizeof(Ps2sHeader) || e.offset > hdr.directory_offset ||
            e.compressed_size > (hdr.directory_offset - e.offset)) {
            return SaveStateStatus::CorruptDirectory;
        }
        out_summary.uncompressed_bytes += e.uncompressed_size;
    }
    return SaveStateStatus::Ok;
}

SaveStateStatus SaveStateManager::load_from_buffer(EeKernel& kernel, const uint8_t* data, std::size_t size) {
    return load_from_buffer(kernel, nullptr, data, size);
}

SaveStateStatus SaveStateManager::load_from_buffer(EeKernel& kernel,
                                                   ps2::iop::IopSubsystem* iop,
                                                   const uint8_t* data,
                                                   std::size_t size) {
    if (!kernel.arena_.is_initialized()) {
        return SaveStateStatus::ArenaNotInitialized;
    }

    SaveStateSummary summary{};
    const SaveStateStatus inspect_rc = inspect_buffer(data, size, summary);
    if (inspect_rc != SaveStateStatus::Ok) {
        return inspect_rc;
    }

    // Phase 1: Atomically extract, decompress & verify XXH3-64 for EVERY chunk before mutating live state!
    // Uses std::make_unique_for_overwrite (C++20) to avoid redundant 32 MiB zero-fill prior to decompression.
    struct DecodedChunk {
        uint32_t                   tag            = 0;
        uint16_t                   schema_version = 0;
        std::size_t                size           = 0;
        std::unique_ptr<uint8_t[]> payload{};
    };
    std::vector<DecodedChunk> decoded;
    decoded.reserve(summary.directory.size());

    auto find_chunk = [&](uint32_t tag) -> const DecodedChunk* {
        for (const auto& dc : decoded) {
            if (dc.tag == tag) return &dc;
        }
        return nullptr;
    };

    for (const Ps2sChunkDirEntry& e : summary.directory) {
        DecodedChunk dc{};
        dc.tag            = e.tag;
        dc.schema_version = e.schema_version;
        dc.size           = e.uncompressed_size;

        if (e.uncompressed_size > (64u * 1024u * 1024u)) {
            return SaveStateStatus::CorruptChunkPayload;
        }

        const uint8_t* comp_ptr = data + e.offset;
        if (e.uncompressed_size > 0u) {
            dc.payload = std::make_unique_for_overwrite<uint8_t[]>(e.uncompressed_size);
        }

        if (e.compression == kPs2sCompNone) {
            if (e.compressed_size != e.uncompressed_size) {
                return SaveStateStatus::CorruptChunkPayload;
            }
            if (e.uncompressed_size > 0u) {
                std::memcpy(dc.payload.get(), comp_ptr, e.uncompressed_size);
            }
        } else if (e.compression == kPs2sCompLz4Block) {
            if (!lz4_decompress_block(comp_ptr, e.compressed_size, dc.payload.get(), e.uncompressed_size)) {
                return SaveStateStatus::DecompressionFailed;
            }
        } else {
            return SaveStateStatus::UnsupportedVersion;
        }

        const uint64_t chunk_hash = ps2::common::xxh3_64(dc.payload.get(), dc.size);
        if (chunk_hash != e.uncompressed_xxh3_64) {
            return SaveStateStatus::ChecksumMismatch;
        }
        decoded.push_back(std::move(dc));
    }

    // Verify presence and schema versions of all required chunks
    const std::array<uint32_t, 11> required_tags = {
        kChunkRdram, kChunkSpram, kChunkVuMem, kChunkKernel, kChunkThreads,
        kChunkSemas, kChunkEvfs,  kChunkAlarms, kChunkTimers, kChunkIrqs, kChunkGsPriv
    };
    for (uint32_t tag : required_tags) {
        const DecodedChunk* c = find_chunk(tag);
        if (c == nullptr) return SaveStateStatus::MissingRequiredChunk;
        if (c->schema_version != kChunkSchemaV1) return SaveStateStatus::UnsupportedChunkSchema;
    }

    const DecodedChunk* c_rdram   = find_chunk(kChunkRdram);
    const DecodedChunk* c_spram   = find_chunk(kChunkSpram);
    const DecodedChunk* c_vumem   = find_chunk(kChunkVuMem);
    const DecodedChunk* c_kernel  = find_chunk(kChunkKernel);
    const DecodedChunk* c_threads = find_chunk(kChunkThreads);
    const DecodedChunk* c_semas   = find_chunk(kChunkSemas);
    const DecodedChunk* c_evfs    = find_chunk(kChunkEvfs);
    const DecodedChunk* c_alarms  = find_chunk(kChunkAlarms);
    const DecodedChunk* c_timers  = find_chunk(kChunkTimers);
    const DecodedChunk* c_irqs    = find_chunk(kChunkIrqs);
    const DecodedChunk* c_gspriv  = find_chunk(kChunkGsPriv);
    const DecodedChunk* c_iopm    = find_chunk(kChunkIopm);
    const DecodedChunk* c_spu2    = find_chunk(kChunkSpu2);

    if (c_iopm != nullptr && c_iopm->schema_version != kChunkSchemaV1) {
        return SaveStateStatus::UnsupportedChunkSchema;
    }
    if (c_spu2 != nullptr && c_spu2->schema_version != kChunkSchemaV1) {
        return SaveStateStatus::UnsupportedChunkSchema;
    }

    if (c_rdram->size != kFastMemRdramBytes ||
        c_spram->size != kFastMemScratchpadActive ||
        c_vumem->size != kFastMemVuMemBytes) {
        return SaveStateStatus::CorruptChunkPayload;
    }

    // Phase 2: Parse all structured chunks into staging variables before touching live kernel
    struct StagedKernel {
        uint64_t global_cycles           = 0;
        uint64_t next_hw_event_cycle     = 0;
        uint64_t next_vblank_start_cycle = 0;
        uint64_t next_vblank_end_cycle   = 0;
        uint8_t  in_vblank               = 0;
        uint8_t  dispatch_enabled        = 1;
        uint8_t  ee_ie_enabled           = 1;
        uint8_t  halted                  = 0;
        uint64_t vblank_count            = 0;
        int32_t  current_tid             = 0;
        int32_t  exit_status             = 0;
        uint64_t default_timeslice       = 0;
        uint64_t ready_mask_lo           = 0;
        uint64_t ready_mask_hi           = 0;
        std::array<int32_t, EeKernel::kMaxPriorities> ready_head{};
        std::array<int32_t, EeKernel::kMaxPriorities> ready_tail{};
        uint32_t heap_base               = 0;
        uint32_t heap_end                = 0;
        uint32_t vsync_counter_addr      = 0;
        uint32_t vsync_flag_addr         = 0;
        int32_t  next_sif_dma_id         = 1;
        std::array<uint32_t, 32>  sif_regs{};
        uint32_t                  osd_config_param = 0;
        std::array<uint32_t, 512> syscall_overrides{};
    } sk{};
    {
        BinReader r(c_kernel->payload.get(), c_kernel->size);
        if (!r.read(sk.global_cycles) || !r.read(sk.next_hw_event_cycle) ||
            !r.read(sk.next_vblank_start_cycle) || !r.read(sk.next_vblank_end_cycle) ||
            !r.read(sk.in_vblank) || !r.read(sk.dispatch_enabled) ||
            !r.read(sk.ee_ie_enabled) || !r.read(sk.halted) ||
            !r.read(sk.vblank_count) || !r.read(sk.current_tid) ||
            !r.read(sk.exit_status) || !r.read(sk.default_timeslice) ||
            !r.read(sk.ready_mask_lo) || !r.read(sk.ready_mask_hi) ||
            !r.read(sk.ready_head) || !r.read(sk.ready_tail) ||
            !r.read(sk.heap_base) || !r.read(sk.heap_end) ||
            !r.read(sk.vsync_counter_addr) || !r.read(sk.vsync_flag_addr) ||
            !r.read(sk.next_sif_dma_id) || !r.read(sk.sif_regs) ||
            !r.read(sk.osd_config_param) || !r.read(sk.syscall_overrides)) {
            return SaveStateStatus::CorruptChunkPayload;
        }
        if (sk.current_tid < 0 || sk.current_tid >= static_cast<int32_t>(EeKernel::kMaxThreads)) {
            return SaveStateStatus::CorruptChunkPayload;
        }
        for (std::size_t p = 0u; p < EeKernel::kMaxPriorities; ++p) {
            if (sk.ready_head[p] < 0 || sk.ready_head[p] >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                sk.ready_tail[p] < 0 || sk.ready_tail[p] >= static_cast<int32_t>(EeKernel::kMaxThreads)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
    }

    struct StagedThread {
        int32_t  id               = 0;
        int32_t  status           = THS_DORMANT;
        uint32_t entry_pc         = 0;
        uint32_t stack            = 0;
        int32_t  stack_size       = 0;
        uint32_t gp_reg           = 0;
        int32_t  initial_priority = 64;
        int32_t  current_priority = 64;
        uint32_t attr             = 0;
        uint32_t option           = 0;
        uint32_t wait_type        = TSW_NONE;
        uint32_t wait_id          = 0;
        int32_t  wait_result      = KE_OK;
        uint32_t wait_evf_pattern = 0;
        uint32_t wait_evf_mode    = 0;
        uint32_t wait_evf_res_addr = 0;
        uint32_t wakeup_count     = 0;
        uint32_t suspend_count    = 0;
        uint8_t  pending_syscall_result_apply = 0;
        uint8_t  has_saved_budget = 0;
        int32_t  next_in_queue    = 0;
        int32_t  prev_in_queue    = 0;
        alignas(16) std::array<__m128i, 32> gpr{};
        uint64_t hi[2]{0, 0};
        uint64_t lo[2]{0, 0};
        uint32_t sa               = 0;
        uint32_t pc               = 0;
        alignas(16) std::array<float, 32> fpr{};
        float    fpu_acc          = 0.0f;
        uint32_t fcr0             = 0;
        uint32_t fcr31            = 0;
        alignas(16) std::array<__m128, 32> vu0_vf{};
        std::array<uint16_t, 16>  vu0_vi{};
        alignas(16) __m128        vu0_acc{};
        float    vu0_q            = 1.0f;
        float    vu0_p            = 0.0f;
        float    vu0_i            = 0.0f;
        uint32_t vu0_clip         = 0;
        uint32_t vu0_mac          = 0;
        uint32_t vu0_status       = 0;
        int64_t  cycle_budget     = 0;
        uint64_t total_cycles     = 0;
        uint32_t cop0_status      = 0;
        uint32_t cop0_cause       = 0;
        uint32_t cop0_epc         = 0;
        uint32_t cop0_count       = 0;
        uint32_t cop0_compare     = 0;
        uint32_t draw_tag         = 0;
        uint32_t d_ctrl           = 0;
        uint32_t d_rbor           = 0;
        uint32_t d_rbsr           = 0;
        uint32_t d_stadr          = 0;
        uint32_t d1_tadr          = 0;
        uint32_t d2_tadr          = 0;
        uint32_t d8_madr          = 0;
        uint64_t causal_seq       = 1;
    };
    std::vector<StagedThread> staged_threads;
    {
        BinReader r(c_threads->payload.get(), c_threads->size);
        uint32_t cnt = 0u;
        if (!r.read(cnt) || cnt >= EeKernel::kMaxThreads) {
            return SaveStateStatus::CorruptChunkPayload;
        }
        staged_threads.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            StagedThread& st = staged_threads[i];
            if (!r.read(st.id) || st.id <= 0 || st.id >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                !r.read(st.status) || !r.read(st.entry_pc) || !r.read(st.stack) ||
                !r.read(st.stack_size) || !r.read(st.gp_reg) || !r.read(st.initial_priority) ||
                !r.read(st.current_priority) || !r.read(st.attr) || !r.read(st.option) ||
                !r.read(st.wait_type) || !r.read(st.wait_id) || !r.read(st.wait_result) ||
                !r.read(st.wait_evf_pattern) || !r.read(st.wait_evf_mode) ||
                !r.read(st.wait_evf_res_addr) || !r.read(st.wakeup_count) ||
                !r.read(st.suspend_count) || !r.read(st.pending_syscall_result_apply) ||
                !r.read(st.has_saved_budget) || !r.read(st.next_in_queue) ||
                !r.read(st.prev_in_queue) ||
                st.initial_priority < 1 || st.initial_priority >= static_cast<int32_t>(EeKernel::kMaxPriorities) ||
                st.current_priority < 1 || st.current_priority >= static_cast<int32_t>(EeKernel::kMaxPriorities) ||
                st.next_in_queue < 0 || st.next_in_queue >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                st.prev_in_queue < 0 || st.prev_in_queue >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                !r.read_bytes(st.gpr.data(), sizeof(st.gpr)) ||
                !r.read(st.hi[0]) || !r.read(st.hi[1]) || !r.read(st.lo[0]) || !r.read(st.lo[1]) ||
                !r.read(st.sa) || !r.read(st.pc) ||
                !r.read_bytes(st.fpr.data(), sizeof(st.fpr)) ||
                !r.read(st.fpu_acc) || !r.read(st.fcr0) || !r.read(st.fcr31) ||
                !r.read_bytes(st.vu0_vf.data(), sizeof(st.vu0_vf)) ||
                !r.read_bytes(st.vu0_vi.data(), sizeof(st.vu0_vi)) ||
                !r.read_bytes(&st.vu0_acc, sizeof(st.vu0_acc)) ||
                !r.read(st.vu0_q) || !r.read(st.vu0_p) || !r.read(st.vu0_i) ||
                !r.read(st.vu0_clip) || !r.read(st.vu0_mac) || !r.read(st.vu0_status) ||
                !r.read(st.cycle_budget) || !r.read(st.total_cycles) ||
                !r.read(st.cop0_status) || !r.read(st.cop0_cause) || !r.read(st.cop0_epc) ||
                !r.read(st.cop0_count) || !r.read(st.cop0_compare) || !r.read(st.draw_tag) ||
                !r.read(st.d_ctrl) || !r.read(st.d_rbor) || !r.read(st.d_rbsr) || !r.read(st.d_stadr) ||
                !r.read(st.d1_tadr) || !r.read(st.d2_tadr) || !r.read(st.d8_madr) ||
                !r.read(st.causal_seq)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
    }

    std::vector<EeKernel::EeSema> staged_semas;
    {
        BinReader r(c_semas->payload.get(), c_semas->size);
        uint32_t cnt = 0u;
        if (!r.read(cnt) || cnt >= EeKernel::kMaxSemas) return SaveStateStatus::CorruptChunkPayload;
        staged_semas.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            auto& s = staged_semas[i];
            s.used  = true;
            if (!r.read(s.id) || s.id <= 0 || s.id >= static_cast<int32_t>(EeKernel::kMaxSemas) ||
                !r.read(s.count) || !r.read(s.max_count) || !r.read(s.init_count) ||
                !r.read(s.attr) || !r.read(s.option) || !r.read(s.wait_head) ||
                !r.read(s.wait_tail) || !r.read(s.wait_threads) ||
                s.wait_head < 0 || s.wait_head >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                s.wait_tail < 0 || s.wait_tail >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                s.wait_threads < 0) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
    }

    std::vector<EeKernel::EeEventFlag> staged_evfs;
    {
        BinReader r(c_evfs->payload.get(), c_evfs->size);
        uint32_t cnt = 0u;
        if (!r.read(cnt) || cnt >= EeKernel::kMaxEventFlags) return SaveStateStatus::CorruptChunkPayload;
        staged_evfs.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            auto& e = staged_evfs[i];
            e.used  = true;
            if (!r.read(e.id) || e.id <= 0 || e.id >= static_cast<int32_t>(EeKernel::kMaxEventFlags) ||
                !r.read(e.attr) || !r.read(e.option) || !r.read(e.init_bits) ||
                !r.read(e.current_bits) || !r.read(e.wait_head) ||
                !r.read(e.wait_tail) || !r.read(e.wait_threads) ||
                e.wait_head < 0 || e.wait_head >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                e.wait_tail < 0 || e.wait_tail >= static_cast<int32_t>(EeKernel::kMaxThreads) ||
                e.wait_threads < 0) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
    }

    int32_t staged_next_alarm_id = 1;
    std::vector<EeKernel::AlarmEntry> staged_alarms;
    {
        BinReader r(c_alarms->payload.get(), c_alarms->size);
        uint32_t cnt = 0u;
        if (!r.read(staged_next_alarm_id) || !r.read(cnt) || cnt > EeKernel::kMaxAlarms) {
            return SaveStateStatus::CorruptChunkPayload;
        }
        staged_alarms.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            auto& a  = staged_alarms[i];
            a.active = true;
            if (!r.read(a.id) || !r.read(a.hsync_ticks) || !r.read(a.fire_cycle) ||
                !r.read(a.handler_pc) || !r.read(a.gp) || !r.read(a.common_arg)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
    }

    std::array<EeKernel::HwTimer, EeKernel::kNumHwTimers> staged_timers{};
    {
        BinReader r(c_timers->payload.get(), c_timers->size);
        for (auto& t : staged_timers) {
            if (!r.read(t.count) || !r.read(t.comp) || !r.read(t.hold) ||
                !r.read(t.mode) || !r.read(t.last_sync_cycle) || !r.read(t.sub_cycle_rem)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
    }

    uint32_t staged_istat = 0u, staged_imask = 0u, staged_dstat = 0u, staged_dctrl = 0u;
    int32_t staged_next_irq_id = 1;
    std::vector<EeKernel::IrqHandlerEntry> staged_intc;
    std::vector<EeKernel::IrqHandlerEntry> staged_dmac;
    {
        BinReader r(c_irqs->payload.get(), c_irqs->size);
        uint32_t intc_cnt = 0u, dmac_cnt = 0u;
        if (!r.read(staged_istat) || !r.read(staged_imask) || !r.read(staged_dstat) ||
            !r.read(staged_dctrl) || !r.read(staged_next_irq_id) || !r.read(intc_cnt) ||
            intc_cnt > 1024u) {
            return SaveStateStatus::CorruptChunkPayload;
        }
        staged_intc.resize(intc_cnt);
        for (uint32_t i = 0u; i < intc_cnt; ++i) {
            auto& h              = staged_intc[i];
            h.active             = true;
            uint8_t enabled_flag = 1u;
            if (!r.read(h.id) || !r.read(h.cause) || h.cause < 0 ||
                h.cause >= static_cast<int32_t>(EeKernel::kNumIntcCauses) ||
                !r.read(h.handler_pc) || !r.read(h.gp) || !r.read(h.arg) ||
                !r.read(enabled_flag)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
            h.enabled = (enabled_flag != 0u);
        }
        if (!r.read(dmac_cnt) || dmac_cnt > 1024u) return SaveStateStatus::CorruptChunkPayload;
        staged_dmac.resize(dmac_cnt);
        for (uint32_t i = 0u; i < dmac_cnt; ++i) {
            auto& h              = staged_dmac[i];
            h.active             = true;
            uint8_t enabled_flag = 1u;
            if (!r.read(h.id) || !r.read(h.cause) || h.cause < 0 ||
                h.cause >= static_cast<int32_t>(EeKernel::kNumDmacChannels) ||
                !r.read(h.handler_pc) || !r.read(h.gp) || !r.read(h.arg) ||
                !r.read(enabled_flag)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
            h.enabled = (enabled_flag != 0u);
        }
    }

    GsPrivRegs staged_gs{};
    {
        BinReader r(c_gspriv->payload.get(), c_gspriv->size);
        if (!r.read(staged_gs.pmode) || !r.read(staged_gs.smode1) || !r.read(staged_gs.smode2) ||
            !r.read(staged_gs.srfsh) || !r.read(staged_gs.synch1) || !r.read(staged_gs.synch2) ||
            !r.read(staged_gs.syncv) || !r.read(staged_gs.dispfb1) || !r.read(staged_gs.display1) ||
            !r.read(staged_gs.dispfb2) || !r.read(staged_gs.display2) || !r.read(staged_gs.extbuf) ||
            !r.read(staged_gs.extdata) || !r.read(staged_gs.extwrite) || !r.read(staged_gs.bgcolor) ||
            !r.read(staged_gs.csr) || !r.read(staged_gs.imr) || !r.read(staged_gs.busdir) ||
            !r.read(staged_gs.siglblid)) {
            return SaveStateStatus::CorruptChunkPayload;
        }
    }

    // Validate optional PS2S v1.1 IOPM & SPU2 payloads BEFORE mutating live kernel or IOP!
    if (iop != nullptr) {
        if (c_iopm != nullptr && !iop->validate_iopm_chunk(c_iopm->payload.get(), c_iopm->size)) {
            return SaveStateStatus::CorruptChunkPayload;
        }
        if (c_spu2 != nullptr && !iop->validate_spu2_chunk(c_spu2->payload.get(), c_spu2->size)) {
            return SaveStateStatus::CorruptChunkPayload;
        }
    }

    // Phase 3: Commit validated snapshot atomically into FastMemArena + EeKernel!
    std::memcpy(kernel.arena_.rdram_ptr(), c_rdram->payload.get(), kFastMemRdramBytes);
    std::memcpy(kernel.arena_.scratchpad_ptr(), c_spram->payload.get(), kFastMemScratchpadActive);
    std::memcpy(kernel.arena_.vu_mem_ptr(), c_vumem->payload.get(), kFastMemVuMemBytes);

    kernel.reset();

    kernel.global_cycles_            = sk.global_cycles;
    kernel.next_hw_event_cycle_      = sk.next_hw_event_cycle;
    kernel.next_vblank_start_cycle_  = sk.next_vblank_start_cycle;
    kernel.next_vblank_end_cycle_    = sk.next_vblank_end_cycle;
    kernel.in_vblank_                = (sk.in_vblank != 0u);
    kernel.dispatch_enabled_         = (sk.dispatch_enabled != 0u);
    kernel.ee_ie_enabled_            = (sk.ee_ie_enabled != 0u);
    kernel.halted_                   = (sk.halted != 0u);
    kernel.vblank_count_             = sk.vblank_count;
    kernel.current_tid_              = 0; // Fresh fiber driver resumes cleanly via ready queue
    kernel.exit_status_              = sk.exit_status;
    kernel.default_timeslice_cycles_ = (sk.default_timeslice > 0u) ? sk.default_timeslice : EeKernel::kDefaultTimesliceCycles;
    kernel.ready_mask_lo_            = sk.ready_mask_lo;
    kernel.ready_mask_hi_            = sk.ready_mask_hi;
    kernel.ready_head_               = sk.ready_head;
    kernel.ready_tail_               = sk.ready_tail;
    kernel.heap_base_                = sk.heap_base;
    kernel.heap_end_                 = sk.heap_end;
    kernel.vsync_counter_addr_       = sk.vsync_counter_addr;
    kernel.vsync_flag_addr_          = sk.vsync_flag_addr;
    kernel.next_sif_dma_id_          = sk.next_sif_dma_id;
    kernel.sif_regs_                 = sk.sif_regs;
    kernel.osd_config_param_         = sk.osd_config_param;
    kernel.syscall_overrides_        = sk.syscall_overrides;

    for (const StagedThread& st : staged_threads) {
        EeKernel::EeThread* t = kernel.ensure_thread_slot(st.id);
        if (t == nullptr) return SaveStateStatus::IoError;

        t->used                         = true;
        t->status                       = st.status;
        t->entry_pc                     = st.entry_pc;
        t->stack                        = st.stack;
        t->stack_size                   = st.stack_size;
        t->gp_reg                       = st.gp_reg;
        t->initial_priority             = st.initial_priority;
        t->current_priority             = st.current_priority;
        t->attr                         = st.attr;
        t->option                       = st.option;
        t->wait_type                    = st.wait_type;
        t->wait_id                      = st.wait_id;
        t->wait_result                  = st.wait_result;
        t->wait_evf_pattern             = st.wait_evf_pattern;
        t->wait_evf_mode                = st.wait_evf_mode;
        t->wait_evf_res_addr            = st.wait_evf_res_addr;
        t->wait_evf_res_host            = nullptr;
        t->wakeup_count                 = st.wakeup_count;
        t->suspend_count                = st.suspend_count;
        t->pending_syscall_result_apply = (st.pending_syscall_result_apply != 0u);
        t->has_saved_budget             = (st.has_saved_budget != 0u);
        t->next_in_queue                = st.next_in_queue;
        t->prev_in_queue                = st.prev_in_queue;

        t->ctx.init(kernel.arena_.base(), kFastMemRdramBytes);
        t->ctx.bind_fastmem(kernel.arena_.base());
        t->ctx.gpr                     = st.gpr;
        t->ctx.hi[0]                   = st.hi[0];
        t->ctx.hi[1]                   = st.hi[1];
        t->ctx.lo[0]                   = st.lo[0];
        t->ctx.lo[1]                   = st.lo[1];
        t->ctx.sa                      = st.sa;
        t->ctx.pc                      = st.pc;
        t->ctx.fpr                     = st.fpr;
        t->ctx.fpu_acc                 = st.fpu_acc;
        t->ctx.fcr0                    = st.fcr0;
        t->ctx.fcr31                   = st.fcr31;
        t->ctx.vu0_vf                  = st.vu0_vf;
        t->ctx.vu0_vi                  = st.vu0_vi;
        t->ctx.vu0_acc                 = st.vu0_acc;
        t->ctx.vu0_q                   = st.vu0_q;
        t->ctx.vu0_p                   = st.vu0_p;
        t->ctx.vu0_i                   = st.vu0_i;
        t->ctx.vu0_clip                = st.vu0_clip;
        t->ctx.vu0_mac                 = st.vu0_mac;
        t->ctx.vu0_status              = st.vu0_status;
        t->ctx.cycle_budget            = st.cycle_budget;
        t->ctx.total_cycles            = st.total_cycles;
        t->ctx.cop0_status             = st.cop0_status;
        t->ctx.cop0_cause              = st.cop0_cause;
        t->ctx.cop0_epc                = st.cop0_epc;
        t->ctx.cop0_count              = st.cop0_count;
        t->ctx.cop0_compare            = st.cop0_compare;
        t->ctx.current_recomp_draw_tag = st.draw_tag;
        t->ctx.mfifo.d_ctrl            = st.d_ctrl;
        t->ctx.mfifo.d_rbor            = st.d_rbor;
        t->ctx.mfifo.d_rbsr            = st.d_rbsr;
        t->ctx.mfifo.d_stadr           = st.d_stadr;
        t->ctx.mfifo.d1_tadr.store(st.d1_tadr, std::memory_order_relaxed);
        t->ctx.mfifo.d2_tadr.store(st.d2_tadr, std::memory_order_relaxed);
        t->ctx.mfifo.d8_madr.store(st.d8_madr, std::memory_order_relaxed);
        t->ctx.causal_seq_counter.store(st.causal_seq, std::memory_order_relaxed);

        // Freshly arm each live thread's MicroFiber from its architectural continuation PC!
        // Zero raw host stack pointers ever serialized or dereferenced.
        if (t->status != THS_DORMANT) {
            t->fiber.reset(&EeKernel::fiber_entry_trampoline, &t->trampoline_arg);
        }
    }

    // If a thread was THS_RUN when saved, re-insert it at the FRONT of its ready queue so it resumes first
    if (sk.current_tid > 0) {
        if (EeKernel::EeThread* running = kernel.get_thread(sk.current_tid)) {
            if (running->status == THS_RUN) {
                running->status           = THS_READY;
                running->has_saved_budget = (running->ctx.cycle_budget > 0);
                kernel.enqueue_ready_front(sk.current_tid);
            }
        }
    }

    for (const auto& s : staged_semas) {
        kernel.semas_[static_cast<std::size_t>(s.id)] = s;
    }
    for (const auto& e : staged_evfs) {
        kernel.evfs_[static_cast<std::size_t>(e.id)] = e;
    }

    kernel.next_alarm_id_ = staged_next_alarm_id;
    for (std::size_t i = 0u; i < staged_alarms.size(); ++i) {
        kernel.alarms_[i] = staged_alarms[i];
    }

    kernel.timers_              = staged_timers;
    kernel.i_stat_              = staged_istat;
    kernel.i_mask_              = staged_imask;
    kernel.d_stat_              = staged_dstat;
    kernel.d_ctrl_              = staged_dctrl;
    kernel.next_irq_handler_id_ = staged_next_irq_id;

    for (const auto& h : staged_intc) {
        kernel.intc_handlers_[static_cast<std::size_t>(h.cause)].push_back(h);
    }
    for (const auto& h : staged_dmac) {
        kernel.dmac_handlers_[static_cast<std::size_t>(h.cause)].push_back(h);
    }

    kernel.arena_.mmio().gs_priv() = staged_gs;
    kernel.recompute_next_hw_event();

    // Commit validated PS2S v1.1 IOPM & SPU2 chunks (if present & iop bound)
    if (iop != nullptr) {
        if (c_iopm != nullptr) {
            if (!iop->deserialize_iopm_chunk(c_iopm->payload.get(), c_iopm->size)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
        if (c_spu2 != nullptr) {
            if (!iop->deserialize_spu2_chunk(c_spu2->payload.get(), c_spu2->size)) {
                return SaveStateStatus::CorruptChunkPayload;
            }
        }
    }
    return SaveStateStatus::Ok;
}

SaveStateStatus SaveStateManager::save_to_file(const EeKernel& kernel, const std::string& path,
                                               SaveOptions options) {
    std::vector<uint8_t> buf;
    const SaveStateStatus rc = save_to_buffer(kernel, buf, options);
    if (rc != SaveStateStatus::Ok) return rc;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return SaveStateStatus::IoError;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ofs.good()) return SaveStateStatus::IoError;
    return SaveStateStatus::Ok;
}

SaveStateStatus SaveStateManager::load_from_file(EeKernel& kernel, const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return SaveStateStatus::IoError;
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < 0) return SaveStateStatus::IoError;
    const std::size_t size = static_cast<std::size_t>(end_pos);
    ifs.seekg(0, std::ios::beg);

    std::vector<uint8_t> buf(size);
    if (size > 0u) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(size));
        if (!ifs.good()) return SaveStateStatus::IoError;
    }
    return load_from_buffer(kernel, buf.data(), buf.size());
}

} // namespace ps2::ee
