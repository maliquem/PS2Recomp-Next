// src/recomp/elf_analyzer.cpp
#include "recomp/elf_analyzer.hpp"

#include "ee/fastmem_arena.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>

namespace ps2::recomp {

namespace {

[[nodiscard]] inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

[[nodiscard]] inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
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

[[nodiscard]] bool addr_in_ranges(const std::vector<ElfAddrRange>& ranges, uint32_t vaddr) noexcept {
    for (const auto& r : ranges) {
        if (vaddr >= r.start && vaddr < r.end) {
            return true;
        }
    }
    return false;
}

void merge_ranges(std::vector<ElfAddrRange>& ranges) {
    if (ranges.empty()) return;
    std::sort(ranges.begin(), ranges.end(), [](const ElfAddrRange& a, const ElfAddrRange& b) {
        return a.start < b.start;
    });
    std::vector<ElfAddrRange> merged;
    merged.reserve(ranges.size());
    for (const auto& r : ranges) {
        if (r.end <= r.start) continue;
        if (!merged.empty() && r.start <= merged.back().end) {
            merged.back().end = std::max(merged.back().end, r.end);
        } else {
            merged.push_back(r);
        }
    }
    ranges = std::move(merged);
}

[[nodiscard]] std::string trim_sv(std::string_view sv) {
    std::size_t b = 0u;
    std::size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1u]))) --e;
    return std::string(sv.substr(b, e - b));
}

[[nodiscard]] bool parse_hex_u32(std::string_view sv, uint32_t& out) noexcept {
    std::size_t i = 0u;
    while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
    if (i + 2u <= sv.size() && sv[i] == '0' && (sv[i + 1u] == 'x' || sv[i + 1u] == 'X')) {
        i += 2u;
    }
    if (i >= sv.size()) return false;
    uint64_t val = 0u;
    std::size_t digits = 0u;
    while (i < sv.size()) {
        const char c = sv[i];
        uint32_t d = 0u;
        if (c >= '0' && c <= '9')      d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(10 + (c - 'A'));
        else if (std::isspace(static_cast<unsigned char>(c))) break;
        else return false;
        val = (val << 4u) | d;
        if (val > 0xFFFFFFFFULL) return false;
        ++digits;
        ++i;
    }
    if (digits == 0u) return false;
    out = static_cast<uint32_t>(val);
    return true;
}

[[nodiscard]] std::string format_sub_name(uint32_t pc) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "sub_%08X", pc);
    return std::string(buf);
}

// ============================================================================
// Sony EE Syscall Stub Recognizer (positive & negative i* syscall IDs)
// ============================================================================
[[nodiscard]] bool detect_syscall_stub(const ElfImage& image, uint32_t entry_pc, int32_t& out_id) noexcept {
    bool saw_syscall = false;
    bool saw_jr_ra   = false;
    bool has_v1      = false;
    uint32_t v1_hi   = 0u;
    bool has_v1_hi   = false;
    int32_t v1_val   = 0;

    for (uint32_t i = 0u; i < 6u; ++i) {
        uint32_t w = 0u;
        if (!image.read32(entry_pc + i * 4u, w)) break;
        const R5900DecodedInsn d = R5900Decoder::decode(w, entry_pc + i * 4u);
        if (!d.is_valid()) return false;

        // A valid syscall stub entry never begins with NOP, JR, or bare SYSCALL when preceded by $v1 setup
        if (i == 0u && (d.op == R5900Op::Nop || d.is_return)) {
            return false;
        }

        if (d.op == R5900Op::SYSCALL) {
            saw_syscall = true;
        } else if (d.is_return) {
            saw_jr_ra = true;
        } else if (d.op == R5900Op::ADDIU || d.op == R5900Op::ADDI || d.op == R5900Op::DADDIU) {
            if (d.rt == 3u && d.rs == 0u) {
                v1_val = static_cast<int32_t>(d.imm_s16);
                has_v1 = true;
            } else if (d.rt == 3u && d.rs == 3u && has_v1_hi) {
                v1_val = static_cast<int32_t>(v1_hi + static_cast<uint32_t>(static_cast<int32_t>(d.imm_s16)));
                has_v1 = true;
            }
        } else if (d.op == R5900Op::ORI) {
            if (d.rt == 3u && d.rs == 0u) {
                v1_val = static_cast<int32_t>(static_cast<uint32_t>(d.imm_u16));
                has_v1 = true;
            } else if (d.rt == 3u && d.rs == 3u && has_v1_hi) {
                v1_val = static_cast<int32_t>(v1_hi | static_cast<uint32_t>(d.imm_u16));
                has_v1 = true;
            }
        } else if (d.op == R5900Op::LUI && d.rt == 3u) {
            v1_hi     = static_cast<uint32_t>(d.imm_u16) << 16u;
            has_v1_hi = true;
        } else if (d.op == R5900Op::Nop) {
            // delay slot nop
        } else if (d.is_jump || d.is_branch) {
            return false;
        }

        if (saw_syscall && saw_jr_ra && has_v1) {
            if (v1_val >= 0xFF00 && v1_val <= 0xFFFF) {
                v1_val = static_cast<int32_t>(static_cast<int16_t>(v1_val));
            }
            out_id = v1_val;
            return true;
        }

        // Never scan past JR $ra + its 1 delay slot into an adjacent function!
        if (saw_jr_ra) {
            if (i + 1u < 6u) {
                uint32_t dsw = 0u;
                if (image.read32(entry_pc + (i + 1u) * 4u, dsw)) {
                    const R5900DecodedInsn ds = R5900Decoder::decode(dsw, entry_pc + (i + 1u) * 4u);
                    if (ds.op == R5900Op::SYSCALL) saw_syscall = true;
                    else if ((ds.op == R5900Op::ADDIU || ds.op == R5900Op::ADDI || ds.op == R5900Op::DADDIU) &&
                             ds.rt == 3u && ds.rs == 0u) {
                        v1_val = static_cast<int32_t>(ds.imm_s16);
                        has_v1 = true;
                    } else if (ds.op == R5900Op::ORI && ds.rt == 3u && ds.rs == 0u) {
                        v1_val = static_cast<int32_t>(static_cast<uint32_t>(ds.imm_u16));
                        has_v1 = true;
                    }
                    if (saw_syscall && has_v1) {
                        if (v1_val >= 0xFF00 && v1_val <= 0xFFFF) {
                            v1_val = static_cast<int32_t>(static_cast<int16_t>(v1_val));
                        }
                        out_id = v1_val;
                        return true;
                    }
                }
            }
            return false;
        }
    }
    return false;
}

// ============================================================================
// Automatic $gp Recovery from _start / crt0
// ============================================================================
[[nodiscard]] uint32_t discover_gp(const ElfImage& image) noexcept {
    if (image.reginfo_gp() != 0u) {
        return image.reginfo_gp();
    }

    auto scan_window_for_gp = [&](uint32_t start_pc, uint32_t max_insns, uint32_t& out_gp) noexcept -> bool {
        uint32_t reg_val[32]{};
        bool     has_val[32]{};
        uint32_t pc = start_pc;
        bool followed_jump = false;

        auto apply_insn = [&](const R5900DecodedInsn& d) noexcept -> bool {
            if (d.op == R5900Op::LUI) {
                reg_val[d.rt] = static_cast<uint32_t>(d.imm_u16) << 16u;
                has_val[d.rt] = true;
            } else if ((d.op == R5900Op::ADDIU || d.op == R5900Op::DADDIU) && has_val[d.rs]) {
                reg_val[d.rt] = reg_val[d.rs] + static_cast<uint32_t>(static_cast<int32_t>(d.imm_s16));
                has_val[d.rt] = true;
            } else if (d.op == R5900Op::ORI && has_val[d.rs]) {
                reg_val[d.rt] = reg_val[d.rs] | static_cast<uint32_t>(d.imm_u16);
                has_val[d.rt] = true;
            } else if (d.op == R5900Op::ADDU || d.op == R5900Op::DADDU || d.op == R5900Op::OR) {
                if (d.rt == 0u && d.rs != 0u && has_val[d.rs]) {
                    reg_val[d.rd] = reg_val[d.rs];
                    has_val[d.rd] = true;
                } else if (d.rs == 0u && d.rt != 0u && has_val[d.rt]) {
                    reg_val[d.rd] = reg_val[d.rt];
                    has_val[d.rd] = true;
                }
            }
            if (has_val[28u] && reg_val[28u] >= 0x00100000u && reg_val[28u] < 0x02000000u) {
                // Only finalize once low half is applied (either via ADDIU/ORI/move into $gp, not bare LUI)
                if (d.op != R5900Op::LUI) {
                    out_gp = reg_val[28u];
                    return true;
                }
            }
            return false;
        };

        for (uint32_t step = 0u; step < max_insns; ++step) {
            uint32_t w = 0u;
            if (!image.read32(pc, w)) break;
            const R5900DecodedInsn d = R5900Decoder::decode(w, pc);
            if (!d.is_valid()) break;

            if (apply_insn(d)) return true;

            if (d.op == R5900Op::J && !followed_jump && image.is_executable_addr(d.jump_target())) {
                uint32_t ds_w = 0u;
                if (image.read32(pc + 4u, ds_w)) {
                    const R5900DecodedInsn ds = R5900Decoder::decode(ds_w, pc + 4u);
                    if (ds.is_valid() && apply_insn(ds)) return true;
                }
                followed_jump = true;
                pc = d.jump_target();
                continue;
            }
            pc += 4u;
        }
        return false;
    };

    uint32_t gp = 0u;
    if (image.entry_pc() != 0u && scan_window_for_gp(image.entry_pc(), 256u, gp)) {
        return gp;
    }

    // Fallback: scan executable ranges for the most frequently materialized $gp constant
    std::unordered_map<uint32_t, uint32_t> gp_votes;
    for (const auto& r : image.exec_ranges()) {
        uint32_t last_lui_gp = 0u;
        uint32_t last_lui_pc = 0u;
        bool have_lui = false;
        for (uint32_t pc = r.start; pc + 4u <= r.end; pc += 4u) {
            uint32_t w = 0u;
            if (!image.read32(pc, w)) continue;
            const uint32_t op = w >> 26u;
            const uint32_t rt = (w >> 16u) & 0x1Fu;
            if (op == 0x0Fu && rt == 28u) { // LUI $gp, hi
                last_lui_gp = (w & 0xFFFFu) << 16u;
                last_lui_pc = pc;
                have_lui    = true;
            } else if (have_lui && (pc - last_lui_pc) <= 32u && rt == 28u && (((w >> 21u) & 0x1Fu) == 28u)) {
                if (op == 0x09u || op == 0x19u) { // ADDIU/DADDIU $gp, $gp, lo
                    const uint32_t cand = last_lui_gp + static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(w & 0xFFFFu)));
                    if (cand >= 0x00100000u && cand < 0x02000000u) ++gp_votes[cand];
                    have_lui = false;
                } else if (op == 0x0Du) { // ORI $gp, $gp, lo
                    const uint32_t cand = last_lui_gp | (w & 0xFFFFu);
                    if (cand >= 0x00100000u && cand < 0x02000000u) ++gp_votes[cand];
                    have_lui = false;
                }
            }
        }
    }

    uint32_t best_gp = 0u;
    uint32_t best_votes = 0u;
    for (const auto& kv : gp_votes) {
        if (kv.second > best_votes) {
            best_votes = kv.second;
            best_gp    = kv.first;
        }
    }
    return best_gp;
}

// ============================================================================
// Code Plausibility & Prologue Checks (for Vtable & Gap Scanners)
// ============================================================================
[[nodiscard]] bool is_stack_alloc_prologue(const R5900DecodedInsn& d) noexcept {
    if ((d.op == R5900Op::ADDIU || d.op == R5900Op::DADDIU) && d.rs == 29u && d.rt == 29u) {
        const int32_t delta = static_cast<int32_t>(d.imm_s16);
        return delta < 0 && delta >= -16384 && ((-delta) & 7) == 0;
    }
    return false;
}

[[nodiscard]] bool is_plausible_code_entry(const ElfImage& image, uint32_t addr, bool require_strong_prologue) noexcept {
    if ((addr & 3u) != 0u || !image.is_executable_addr(addr)) return false;

    uint32_t w0 = 0u;
    if (!image.read32(addr, w0) || w0 == 0u) return false;
    const R5900DecodedInsn d0 = R5900Decoder::decode(w0, addr);
    if (!d0.is_valid()) return false;

    bool has_sp_alloc = is_stack_alloc_prologue(d0);
    bool has_ra_save  = false;
    bool has_s_save   = false;
    bool saw_return   = d0.is_return;

    const uint32_t max_check = require_strong_prologue ? 24u : 6u;
    for (uint32_t i = 0u; i < max_check; ++i) {
        uint32_t w = 0u;
        if (!image.read32(addr + i * 4u, w)) return false;
        const R5900DecodedInsn d = R5900Decoder::decode(w, addr + i * 4u);
        if (!d.is_valid()) return false;

        if (i < 6u) {
            if (is_stack_alloc_prologue(d)) has_sp_alloc = true;
            if ((d.op == R5900Op::SD || d.op == R5900Op::SW || d.op == R5900Op::SQ) && d.rs == 29u) {
                if (d.rt == 31u) has_ra_save = true;
                else if ((d.rt >= 16u && d.rt <= 23u) || d.rt == 30u || d.rt == 28u) has_s_save = true;
            }
        }
        if (d.is_return) {
            saw_return = true;
            // Verify delay slot decodes cleanly
            uint32_t ds = 0u;
            if (!image.read32(addr + (i + 1u) * 4u, ds)) return false;
            return R5900Decoder::decode(ds, addr + (i + 1u) * 4u).is_valid();
        }
        if (i >= 5u && !require_strong_prologue) {
            return true;
        }
        if (has_sp_alloc && (has_ra_save || has_s_save) && i >= 3u) {
            return true;
        }
    }

    if (require_strong_prologue) {
        return (has_sp_alloc && (has_ra_save || has_s_save)) || saw_return;
    }
    return true;
}

// ============================================================================
// Backward-Slice Value-Set Analysis (VSA) for JR $reg Switch Jump Tables
// ============================================================================
struct BlockSliceInfo {
    uint32_t start_pc = 0;
    uint32_t end_pc   = 0; // exclusive
    uint32_t pred_pc  = 0; // 0 if none
};

[[nodiscard]] bool recover_jump_table_vsa(
    const ElfImage& image,
    uint32_t func_entry,
    uint32_t jr_pc,
    uint8_t target_reg,
    uint32_t recovered_gp,
    uint32_t max_entries,
    const std::unordered_map<uint32_t, BlockSliceInfo>& block_slices,
    uint32_t cur_block_start,
    RecoveredJumpTable& out_jt)
{
    if (target_reg == 0u || target_reg == 31u) return false;

    // Collect up to 40 instructions backwards across current block and up to 2 predecessor blocks
    std::vector<R5900DecodedInsn> trace;
    trace.reserve(40u);

    auto append_range_rev = [&](uint32_t from_pc, uint32_t to_pc_inclusive) {
        if (to_pc_inclusive < from_pc) return;
        for (uint32_t pc = to_pc_inclusive; ; pc -= 4u) {
            uint32_t w = 0u;
            if (!image.read32(pc, w)) break;
            trace.push_back(R5900Decoder::decode(w, pc));
            if (trace.size() >= 40u || pc <= from_pc) break;
        }
    };

    if (jr_pc >= cur_block_start + 4u) {
        append_range_rev(cur_block_start, jr_pc - 4u);
    }

    uint32_t walk_blk = cur_block_start;
    for (int depth = 0; depth < 2 && trace.size() < 40u; ++depth) {
        const auto it = block_slices.find(walk_blk);
        if (it == block_slices.end() || it->second.pred_pc == 0u || it->second.pred_pc == walk_blk) {
            break;
        }
        const uint32_t pred_start = it->second.pred_pc;
        const auto pit = block_slices.find(pred_start);
        if (pit == block_slices.end() || pit->second.end_pc <= pit->second.start_pc) break;
        append_range_rev(pit->second.start_pc, pit->second.end_pc - 4u);
        walk_blk = pred_start;
    }

    if (trace.empty()) return false;

    // Step 1: Find LW/LWU $target_reg, lw_disp($ptr_reg), chasing register copies
    uint8_t cur_reg   = target_reg;
    uint8_t ptr_reg   = 0u;
    int32_t lw_disp   = 0;
    std::size_t lw_idx = trace.size();

    for (std::size_t i = 0u; i < trace.size(); ++i) {
        const auto& d = trace[i];
        if ((d.op == R5900Op::ADDU || d.op == R5900Op::DADDU || d.op == R5900Op::OR) && d.rd == cur_reg) {
            if (d.rt == 0u && d.rs != 0u) { cur_reg = d.rs; continue; }
            if (d.rs == 0u && d.rt != 0u) { cur_reg = d.rt; continue; }
        }
        if ((d.op == R5900Op::LW || d.op == R5900Op::LWU) && d.rt == cur_reg) {
            ptr_reg = d.rs;
            lw_disp = static_cast<int32_t>(d.imm_s16);
            lw_idx  = i;
            break;
        }
        // If cur_reg was clobbered by something else before LW, abort
        if ((d.gpr_write_mask & (1u << cur_reg)) != 0u) {
            return false;
        }
    }

    if (lw_idx >= trace.size() || ptr_reg == 0u) return false;

    // Step 2: Trace ptr_reg backwards to extract base_vaddr + index_reg (scaled by << 2)
    int64_t  accum_disp   = lw_disp;
    uint8_t  base_reg     = 0u;
    uint8_t  scaled_reg   = 0u;
    uint8_t  index_reg    = 0u;
    bool     found_base   = false;
    bool     found_scaled = false;
    uint32_t base_vaddr   = 0u;
    bool     found_add    = false;

    // Helper: resolve a register's constant value (LUI+ADDIU/ORI or $gp+off) starting from scan_pos
    auto resolve_const_reg = [&](uint8_t reg, std::size_t start_pos, uint32_t& out_val) noexcept -> bool {
        if (reg == 28u && recovered_gp != 0u) {
            out_val = recovered_gp;
            return true;
        }
        int64_t lo_add = 0;
        uint32_t lo_or = 0u;
        bool has_or    = false;
        uint8_t r      = reg;
        for (std::size_t k = start_pos; k < trace.size(); ++k) {
            const auto& d = trace[k];
            if ((d.op == R5900Op::ADDU || d.op == R5900Op::DADDU || d.op == R5900Op::OR) && d.rd == r) {
                if (d.rt == 0u && d.rs != 0u) { r = d.rs; continue; }
                if (d.rs == 0u && d.rt != 0u) { r = d.rt; continue; }
            }
            if ((d.op == R5900Op::ADDIU || d.op == R5900Op::DADDIU) && d.rt == r) {
                if (d.rs == 28u && recovered_gp != 0u) {
                    out_val = static_cast<uint32_t>(static_cast<int64_t>(recovered_gp) + static_cast<int64_t>(d.imm_s16) + lo_add);
                    return true;
                }
                lo_add += static_cast<int64_t>(d.imm_s16);
                r = d.rs;
                continue;
            }
            if (d.op == R5900Op::ORI && d.rt == r) {
                lo_or  |= static_cast<uint32_t>(d.imm_u16);
                has_or  = true;
                r       = d.rs;
                continue;
            }
            if (d.op == R5900Op::LUI && d.rt == r) {
                const uint32_t hi = static_cast<uint32_t>(d.imm_u16) << 16u;
                const uint32_t combined = has_or ? (hi | lo_or) : hi;
                out_val = static_cast<uint32_t>(static_cast<int64_t>(combined) + lo_add);
                return true;
            }
            if ((d.gpr_write_mask & (1u << r)) != 0u) {
                return false;
            }
        }
        return false;
    };

    // Helper: check if reg comes from SLL/DSLL by 2 (returning unscaled index reg)
    auto resolve_scaled_idx = [&](uint8_t reg, std::size_t start_pos, uint8_t& out_idx, std::size_t& out_sll_pos) noexcept -> bool {
        uint8_t r = reg;
        for (std::size_t k = start_pos; k < trace.size(); ++k) {
            const auto& d = trace[k];
            if ((d.op == R5900Op::ADDU || d.op == R5900Op::DADDU || d.op == R5900Op::OR) && d.rd == r) {
                if (d.rt == 0u && d.rs != 0u) { r = d.rs; continue; }
                if (d.rs == 0u && d.rt != 0u) { r = d.rt; continue; }
            }
            if ((d.op == R5900Op::SLL || d.op == R5900Op::DSLL) && d.rd == r && d.sa == 2u) {
                out_idx     = d.rt;
                out_sll_pos = k;
                return true;
            }
            if ((d.gpr_write_mask & (1u << r)) != 0u) {
                return false;
            }
        }
        return false;
    };

    std::size_t sll_pos = lw_idx;
    uint8_t cur_ptr = ptr_reg;
    for (std::size_t i = lw_idx + 1u; i < trace.size(); ++i) {
        const auto& d = trace[i];
        if ((d.op == R5900Op::ADDIU || d.op == R5900Op::DADDIU) && d.rt == cur_ptr) {
            accum_disp += static_cast<int64_t>(d.imm_s16);
            cur_ptr     = d.rs;
            continue;
        }
        if ((d.op == R5900Op::ADDU || d.op == R5900Op::DADDU) && d.rd == cur_ptr) {
            if (d.rt == 0u && d.rs != 0u) { cur_ptr = d.rs; continue; }
            if (d.rs == 0u && d.rt != 0u) { cur_ptr = d.rt; continue; }

            uint32_t c_val = 0u;
            uint8_t  i_reg = 0u;
            std::size_t sp = i;
            if (resolve_const_reg(d.rs, i + 1u, c_val) && resolve_scaled_idx(d.rt, i + 1u, i_reg, sp)) {
                base_reg     = d.rs;
                scaled_reg   = d.rt;
                base_vaddr   = c_val;
                index_reg    = i_reg;
                sll_pos      = sp;
                found_base   = true;
                found_scaled = true;
                found_add    = true;
                break;
            }
            if (resolve_const_reg(d.rt, i + 1u, c_val) && resolve_scaled_idx(d.rs, i + 1u, i_reg, sp)) {
                base_reg     = d.rt;
                scaled_reg   = d.rs;
                base_vaddr   = c_val;
                index_reg    = i_reg;
                sll_pos      = sp;
                found_base   = true;
                found_scaled = true;
                found_add    = true;
                break;
            }
            // Fallback: base_vaddr resolved even if index wasn't SLL 2 (e.g. pre-scaled in loop)
            if (resolve_const_reg(d.rs, i + 1u, c_val)) {
                base_reg   = d.rs;
                scaled_reg = d.rt;
                base_vaddr = c_val;
                index_reg  = d.rt;
                sll_pos    = i;
                found_base = true;
                found_add  = true;
                break;
            }
            if (resolve_const_reg(d.rt, i + 1u, c_val)) {
                base_reg   = d.rt;
                scaled_reg = d.rs;
                base_vaddr = c_val;
                index_reg  = d.rs;
                sll_pos    = i;
                found_base = true;
                found_add  = true;
                break;
            }
            return false;
        }
        if ((d.gpr_write_mask & (1u << cur_ptr)) != 0u) {
            return false;
        }
    }

    (void)base_reg;
    (void)scaled_reg;
    if (!found_add || !found_base) return false;

    const uint32_t table_vaddr = static_cast<uint32_t>(static_cast<int64_t>(base_vaddr) + accum_disp);
    if ((table_vaddr & 3u) != 0u || !image.is_loaded_addr(table_vaddr)) {
        return false;
    }

    // Step 3: Search backwards for bounds check on index_reg (SLTIU / SLTI / ANDI / SLTU)
    uint32_t bounded_count = 0u;
    uint8_t  tracked_idx   = index_reg;
    for (std::size_t k = sll_pos; k < trace.size(); ++k) {
        const auto& d = trace[k];
        if ((d.op == R5900Op::SLTIU || d.op == R5900Op::SLTI) && d.rs == tracked_idx) {
            const int32_t n = static_cast<int32_t>(d.imm_s16);
            if (n >= 2 && static_cast<uint32_t>(n) <= max_entries) {
                bounded_count = static_cast<uint32_t>(n);
                break;
            }
        }
        if (d.op == R5900Op::ANDI && d.rt == tracked_idx) {
            const uint32_t mask = d.imm_u16;
            // Check power-of-two mask (2^k - 1)
            if (mask >= 1u && ((mask + 1u) & mask) == 0u && (mask + 1u) <= 256u) {
                bounded_count = mask + 1u;
                break;
            }
        }
        if ((d.op == R5900Op::ADDU || d.op == R5900Op::DADDU || d.op == R5900Op::OR) && d.rd == tracked_idx) {
            if (d.rt == 0u && d.rs != 0u) { tracked_idx = d.rs; continue; }
            if (d.rs == 0u && d.rt != 0u) { tracked_idx = d.rt; continue; }
        }
        if (d.op == R5900Op::SLTU && d.rs == tracked_idx) {
            uint32_t lim = 0u;
            // Check if d.rt was loaded with a small immediate
            for (std::size_t m = k + 1u; m < trace.size() && m <= k + 6u; ++m) {
                const auto& dm = trace[m];
                if ((dm.op == R5900Op::ADDIU || dm.op == R5900Op::ORI) && dm.rt == d.rt && dm.rs == 0u) {
                    lim = (dm.op == R5900Op::ORI) ? dm.imm_u16 : static_cast<uint32_t>(static_cast<int32_t>(dm.imm_s16));
                    break;
                }
            }
            if (lim >= 2u && lim <= max_entries) {
                bounded_count = lim;
                break;
            }
        }
    }

    // Require at least a scaled index (<< 2) OR an explicit range bound to avoid vtable false positives
    if (!found_scaled && bounded_count < 2u) {
        return false;
    }

    // Step 4: Read and validate jump-table target addresses
    std::vector<uint32_t> targets;
    if (bounded_count >= 2u) {
        targets.reserve(bounded_count);
        for (uint32_t i = 0u; i < bounded_count; ++i) {
            uint32_t t = 0u;
            if (!image.read32(table_vaddr + i * 4u, t)) break;
            if ((t & 3u) != 0u || !image.is_executable_addr(t)) break;
            uint32_t tw = 0u;
            if (!image.read32(t, tw) || !R5900Decoder::decode(tw, t).is_valid()) break;
            targets.push_back(t);
        }
    } else {
        // Unbounded fallback: scan contiguous valid intra-function executable targets
        const uint32_t scan_cap = std::min<uint32_t>(max_entries, 256u);
        for (uint32_t i = 0u; i < scan_cap; ++i) {
            uint32_t t = 0u;
            if (!image.read32(table_vaddr + i * 4u, t)) break;
            if ((t & 3u) != 0u || !image.is_executable_addr(t)) break;
            if (t < func_entry || t >= func_entry + 0x20000u) break;
            uint32_t tw = 0u;
            if (!image.read32(t, tw)) break;
            const R5900DecodedInsn td = R5900Decoder::decode(tw, t);
            if (!td.is_valid()) break;
            // Stop if we appear to hit another function's stack prologue (other than func_entry)
            if (t != func_entry && is_stack_alloc_prologue(td)) break;
            targets.push_back(t);
        }
    }

    if (targets.size() < 2u) return false;

    out_jt.jr_pc       = jr_pc;
    out_jt.index_reg   = index_reg;
    out_jt.table_vaddr = table_vaddr;
    out_jt.targets     = std::move(targets);
    return true;
}

// ============================================================================
// Masked Sony PS2SDK & libc Signature Recognizer
// ============================================================================
[[nodiscard]] const char* match_sony_sdk_function(const ElfImage& image, const RecoveredFunction& fn) noexcept {
    if (fn.blocks.empty() || fn.is_syscall_stub) return nullptr;

    uint32_t total_insns = 0u;
    for (const auto& b : fn.blocks) {
        if (b.end_pc > b.start_pc) total_insns += (b.end_pc - b.start_pc) >> 2u;
    }
    if (total_insns < 3u || total_insns > 160u) return nullptr;

    bool has_mmio_gs_csr   = false; // 0x12001000
    bool has_mmio_vif_gif  = false; // 0x10003xxx
    bool has_mmio_dmac_ch  = false; // 0x10008000..0x1000D400
    bool has_mmio_dmac_ctl = false; // 0x1000E000
    uint32_t cnt_lqc2      = 0u;
    uint32_t cnt_sqc2      = 0u;
    uint32_t cnt_vmula     = 0u;
    uint32_t cnt_vmadda    = 0u;
    uint32_t cnt_vmadd     = 0u;
    uint32_t cnt_vmul      = 0u;
    uint32_t cnt_vadd_bc   = 0u;
    uint32_t cnt_vopmula   = 0u;
    uint32_t cnt_vopmsub   = 0u;
    uint32_t cnt_vdiv      = 0u;
    uint32_t cnt_vmr32     = 0u;
    uint32_t cnt_qmfc2     = 0u;
    uint32_t cnt_zero_st   = 0u;
    uint32_t cnt_byte_ld   = 0u;
    uint32_t cnt_byte_st   = 0u;
    uint32_t cnt_any_ld    = 0u;
    uint32_t cnt_any_st    = 0u;
    uint32_t cnt_calls     = 0u;
    bool has_back_edge     = false;

    uint32_t lui_hi[32]{};
    bool     has_lui[32]{};

    for (const auto& b : fn.blocks) {
        if (b.is_loop_header) has_back_edge = true;
        for (uint32_t pc = b.start_pc; pc < b.end_pc; pc += 4u) {
            uint32_t raw = 0u;
            if (!image.read32(pc, raw)) continue;
            // Exercise normalized masked encoding for MMIO & structural invariants
            const uint32_t norm = ElfAnalyzer::normalize_sdk_instruction(raw);
            const R5900DecodedInsn d = R5900Decoder::decode(norm, pc);
            if (d.is_call) ++cnt_calls;

            if (d.op == R5900Op::LUI) {
                lui_hi[d.rt] = static_cast<uint32_t>(d.imm_u16) << 16u;
                has_lui[d.rt] = true;
                if (d.imm_u16 == 0x1200u) has_mmio_gs_csr = true;
            } else if (d.op == R5900Op::ORI || d.op == R5900Op::ADDIU) {
                if (has_lui[d.rs]) {
                    const uint32_t full = (d.op == R5900Op::ORI)
                        ? (lui_hi[d.rs] | static_cast<uint32_t>(d.imm_u16))
                        : (lui_hi[d.rs] + static_cast<uint32_t>(static_cast<int32_t>(d.imm_s16)));
                    if (full >= 0x10003000u && full < 0x10004000u) has_mmio_vif_gif  = true;
                    if (full >= 0x10008000u && full < 0x1000E000u) has_mmio_dmac_ch  = true;
                    if (full >= 0x1000E000u && full < 0x1000F000u) has_mmio_dmac_ctl = true;
                    if (full == 0x12001000u)                       has_mmio_gs_csr   = true;
                }
            } else if (d.op == R5900Op::SW || d.op == R5900Op::SD) {
                if (has_lui[d.rs]) {
                    const uint32_t full = lui_hi[d.rs] + static_cast<uint32_t>(static_cast<int32_t>(d.imm_s16));
                    if (full >= 0x10003000u && full < 0x10004000u) has_mmio_vif_gif  = true;
                    if (full >= 0x10008000u && full < 0x1000E000u) has_mmio_dmac_ch  = true;
                    if (full >= 0x1000E000u && full < 0x1000F000u) has_mmio_dmac_ctl = true;
                    if (full == 0x12001000u)                       has_mmio_gs_csr   = true;
                }
            }

            switch (d.op) {
                case R5900Op::LQC2: ++cnt_lqc2; break;
                case R5900Op::SQC2: ++cnt_sqc2; break;
                case R5900Op::VMULA_BC: ++cnt_vmula; break;
                case R5900Op::VMADDA_BC: ++cnt_vmadda; break;
                case R5900Op::VMADD_BC: ++cnt_vmadd; break;
                case R5900Op::VMUL: ++cnt_vmul; break;
                case R5900Op::VADD_BC: ++cnt_vadd_bc; break;
                case R5900Op::VOPMULA: ++cnt_vopmula; break;
                case R5900Op::VOPMSUB: ++cnt_vopmsub; break;
                case R5900Op::VDIV: ++cnt_vdiv; break;
                case R5900Op::VMR32: ++cnt_vmr32; break;
                case R5900Op::QMFC2: ++cnt_qmfc2; break;
                case R5900Op::SB:
                    ++cnt_byte_st;
                    ++cnt_any_st;
                    if (d.rt == 0u) ++cnt_zero_st;
                    break;
                case R5900Op::SH: case R5900Op::SW: case R5900Op::SD: case R5900Op::SQ:
                    ++cnt_any_st;
                    if (d.rt == 0u) ++cnt_zero_st;
                    break;
                case R5900Op::LB: case R5900Op::LBU:
                    ++cnt_byte_ld;
                    ++cnt_any_ld;
                    break;
                case R5900Op::LH: case R5900Op::LHU: case R5900Op::LW: case R5900Op::LWU:
                case R5900Op::LD: case R5900Op::LQ:
                    ++cnt_any_ld;
                    break;
                default: break;
            }
        }
    }

    // 1. Hardware GS / DMAC Sony SDK routines (distinctive MMIO signatures)
    if (has_mmio_gs_csr && has_mmio_vif_gif && total_insns <= 64u) {
        return "sceGsResetPath";
    }
    if (has_mmio_dmac_ctl && cnt_any_st >= 3u && total_insns <= 64u && cnt_calls == 0u) {
        return "sceDmaReset";
    }
    if (has_mmio_dmac_ch && total_insns <= 48u && cnt_calls == 0u && cnt_any_st == 0u) {
        return "sceDmaGetChan";
    }

    // 2. Sony libvu0 vector/matrix library routines (leaf VU0 Macro sequences)
    if (cnt_calls == 0u && total_insns <= 64u) {
        if (cnt_vopmula >= 1u && cnt_vopmsub >= 1u && cnt_vdiv >= 1u && cnt_sqc2 >= 3u) {
            return "sceVu0InversMatrix";
        }
        if (cnt_lqc2 >= 5u && cnt_sqc2 >= 4u && cnt_vmula >= 4u && cnt_vmadda >= 8u && cnt_vmadd >= 4u) {
            return "sceVu0MulMatrix";
        }
        if (cnt_lqc2 >= 4u && cnt_sqc2 == 1u && cnt_vmula >= 1u && cnt_vmadda >= 2u && cnt_vmadd >= 1u) {
            return "sceVu0ApplyMatrix";
        }
        if (cnt_lqc2 == 0u && cnt_sqc2 == 4u && cnt_vmr32 >= 2u && total_insns <= 24u) {
            return "sceVu0UnitMatrix";
        }
        if (cnt_lqc2 >= 2u && cnt_vmul >= 1u && cnt_vadd_bc >= 2u && (cnt_qmfc2 >= 1u || cnt_sqc2 == 1u) && total_insns <= 20u) {
            return "sceVu0InnerProduct";
        }
    }

    // 3. Compact leaf libc routines (memclr / memset / memcpy / strlen / strcmp)
    if (cnt_calls == 0u && has_back_edge && total_insns <= 36u && cnt_lqc2 == 0u && cnt_sqc2 == 0u) {
        if (cnt_any_ld == 0u && cnt_zero_st >= 1u && cnt_zero_st == cnt_any_st && total_insns <= 24u) {
            return "memclr";
        }
        if (cnt_byte_ld == 1u && cnt_any_ld == 1u && cnt_any_st == 0u && total_insns <= 16u) {
            return "strlen";
        }
        if (cnt_byte_ld == 2u && cnt_any_ld == 2u && cnt_any_st == 0u && total_insns <= 20u) {
            return "strcmp";
        }
        if (cnt_any_ld == 0u && cnt_byte_st >= 1u && cnt_zero_st == 0u && total_insns <= 24u) {
            return "memset";
        }
        if (cnt_byte_ld >= 1u && cnt_byte_st >= 1u && cnt_zero_st == 0u && total_insns <= 28u) {
            return "memcpy";
        }
    }

    return nullptr;
}

} // namespace

// ============================================================================
// ElfImage Implementation
// ============================================================================
bool ElfImage::load_from_bytes(const uint8_t* data, std::size_t size, std::string& out_error) {
    entry_pc_         = 0u;
    reginfo_gp_       = 0u;
    loaded_min_vaddr_ = 0u;
    loaded_max_vaddr_ = 0u;
    exec_min_vaddr_   = 0u;
    exec_max_vaddr_   = 0u;
    has_sections_     = false;
    image_bytes_.clear();
    page_loaded_.clear();
    segments_.clear();
    exec_ranges_.clear();
    data_ranges_.clear();
    symbols_.clear();

    if (data == nullptr || size < 52u) {
        out_error = "ELF buffer too small (< 52 bytes)";
        return false;
    }

    if (data[0] != 0x7Fu || data[1] != 'E' || data[2] != 'L' || data[3] != 'F') {
        out_error = "Invalid ELF magic";
        return false;
    }
    if (data[4] != 1u || data[5] != 1u) {
        out_error = "Unsupported ELF class/endianness (expected ELF32 little-endian)";
        return false;
    }
    const uint16_t e_machine = read_le16(data + 18u);
    if (e_machine != 8u) { // EM_MIPS
        out_error = "Unsupported ELF e_machine (expected EM_MIPS=8)";
        return false;
    }

    entry_pc_ = read_le32(data + 24u);
    const uint32_t e_phoff     = read_le32(data + 28u);
    const uint32_t e_shoff     = read_le32(data + 32u);
    const uint16_t e_phentsize = read_le16(data + 42u);
    const uint16_t e_phnum     = read_le16(data + 44u);
    const uint16_t e_shentsize = read_le16(data + 46u);
    const uint16_t e_shnum     = read_le16(data + 48u);
    const uint16_t e_shstrndx  = read_le16(data + 50u);

    if (e_phnum == 0u || e_phentsize < 32u) {
        out_error = "ELF has no program headers";
        return false;
    }
    if (static_cast<uint64_t>(e_phoff) + static_cast<uint64_t>(e_phentsize) * e_phnum > size) {
        out_error = "ELF program headers out of bounds";
        return false;
    }

    uint32_t min_vaddr = std::numeric_limits<uint32_t>::max();
    uint32_t max_vaddr = 0u;

    struct RawPhdr {
        uint32_t offset = 0;
        uint32_t vaddr  = 0;
        uint32_t filesz = 0;
        uint32_t memsz  = 0;
        uint32_t flags  = 0;
    };
    std::vector<RawPhdr> load_phdrs;
    load_phdrs.reserve(e_phnum);

    for (uint16_t i = 0u; i < e_phnum; ++i) {
        const uint8_t* ph = data + e_phoff + static_cast<std::size_t>(i) * e_phentsize;
        const uint32_t p_type = read_le32(ph + 0u);
        if (p_type != 1u) continue; // PT_LOAD

        const uint32_t raw_vaddr = read_le32(ph + 8u);
        RawPhdr rp{};
        rp.offset = read_le32(ph + 4u);
        rp.filesz = read_le32(ph + 16u);
        rp.memsz  = read_le32(ph + 20u);
        rp.flags  = read_le32(ph + 24u);

        if (rp.memsz == 0u) continue;
        if (rp.filesz > rp.memsz) {
            out_error = "PT_LOAD segment filesz exceeds memsz";
            return false;
        }
        if (static_cast<uint64_t>(rp.offset) + rp.filesz > size) {
            out_error = "PT_LOAD segment exceeds ELF file size";
            return false;
        }

        uint32_t spr_offset = 0u;
        const ScratchpadClassify spr_class = classify_ee_scratchpad_segment(raw_vaddr, rp.memsz, spr_offset);
        if (spr_class == ScratchpadClassify::OutOfBounds) {
            out_error = "PT_LOAD segment exceeds 16 KiB EE Scratchpad bounds";
            return false;
        }
        if (spr_class == ScratchpadClassify::Valid) {
            // Valid 16 KiB EE Scratchpad PT_LOAD (e.g., Metrowerks CodeWarrior ELFs):
            // do not merge into the 32 MiB RDRAM image_bytes_ span or loaded_min/max_vaddr_.
            continue;
        }

        rp.vaddr = raw_vaddr & 0x1FFFFFFFu; // canonical physical RDRAM address
        if (static_cast<uint64_t>(rp.vaddr) + rp.memsz > kMaxRdramBytes) {
            out_error = "PT_LOAD segment exceeds 32 MiB PS2 RDRAM bounds";
            return false;
        }

        min_vaddr = std::min(min_vaddr, rp.vaddr);
        max_vaddr = std::max(max_vaddr, rp.vaddr + rp.memsz);
        load_phdrs.push_back(rp);
        segments_.push_back(ElfSegment{rp.vaddr, rp.filesz, rp.memsz, rp.flags});
    }

    if (load_phdrs.empty() || max_vaddr <= min_vaddr) {
        out_error = "ELF contains no loadable PT_LOAD segments";
        return false;
    }

    loaded_min_vaddr_ = min_vaddr & ~0xFFFu;
    loaded_max_vaddr_ = (max_vaddr + 0xFFFu) & ~0xFFFu;
    if (loaded_max_vaddr_ > kMaxRdramBytes) loaded_max_vaddr_ = kMaxRdramBytes;

    const std::size_t span_bytes = static_cast<std::size_t>(loaded_max_vaddr_ - loaded_min_vaddr_);
    image_bytes_.assign(span_bytes, 0u);
    page_loaded_.assign(span_bytes >> 12u, 0u);

    for (const auto& rp : load_phdrs) {
        const std::size_t dst_ofs = static_cast<std::size_t>(rp.vaddr - loaded_min_vaddr_);
        if (rp.filesz > 0u) {
            std::memcpy(image_bytes_.data() + dst_ofs, data + rp.offset, rp.filesz);
        }
        const uint32_t first_pg = (rp.vaddr - loaded_min_vaddr_) >> 12u;
        const uint32_t last_pg  = (rp.vaddr + rp.memsz - 1u - loaded_min_vaddr_) >> 12u;
        for (uint32_t pg = first_pg; pg <= last_pg && pg < page_loaded_.size(); ++pg) {
            page_loaded_[pg] = 1u;
        }
    }

    // Parse optional section headers (.text/.rodata/.data, .reginfo, .symtab/.strtab)
    if (e_shoff != 0u && e_shnum > 0u && e_shentsize >= 40u &&
        static_cast<uint64_t>(e_shoff) + static_cast<uint64_t>(e_shentsize) * e_shnum <= size)
    {
        has_sections_ = true;
        uint32_t shstr_off = 0u, shstr_size = 0u;
        if (e_shstrndx < e_shnum) {
            const uint8_t* shstr = data + e_shoff + static_cast<std::size_t>(e_shstrndx) * e_shentsize;
            shstr_off  = read_le32(shstr + 16u);
            shstr_size = read_le32(shstr + 20u);
            if (static_cast<uint64_t>(shstr_off) + shstr_size > size) {
                shstr_off = 0u;
                shstr_size = 0u;
            }
        }
        auto section_name_sv = [&](uint32_t name_off) noexcept -> std::string_view {
            if (shstr_size == 0u || name_off >= shstr_size) return {};
            const char* p = reinterpret_cast<const char*>(data + shstr_off + name_off);
            const std::size_t max_l = shstr_size - name_off;
            std::size_t l = 0u;
            while (l < max_l && p[l] != '\0') ++l;
            return std::string_view(p, l);
        };

        for (uint16_t i = 0u; i < e_shnum; ++i) {
            const uint8_t* sh       = data + e_shoff + static_cast<std::size_t>(i) * e_shentsize;
            const uint32_t sh_name  = read_le32(sh + 0u);
            const uint32_t sh_type  = read_le32(sh + 4u);
            const uint32_t sh_flags = read_le32(sh + 8u);
            const uint32_t sh_addr  = read_le32(sh + 12u) & 0x1FFFFFFFu;
            const uint32_t sh_off   = read_le32(sh + 16u);
            const uint32_t sh_size  = read_le32(sh + 20u);
            const uint32_t sh_link  = read_le32(sh + 24u);
            const uint32_t sh_entsz = read_le32(sh + 36u);

            if (sh_type == 0x70000006u && sh_size >= 24u && static_cast<uint64_t>(sh_off) + 24u <= size) {
                // SHT_MIPS_REGINFO: ri_gp_value at offset +20
                reginfo_gp_ = read_le32(data + sh_off + 20u);
            }

            if ((sh_flags & 0x2u) != 0u && sh_size > 0u && sh_addr >= loaded_min_vaddr_ && sh_addr + sh_size <= loaded_max_vaddr_) {
                const std::string_view sname = section_name_sv(sh_name);
                const bool is_vu_microcode = (sname.find(".vu") != std::string_view::npos);
                if ((sh_flags & 0x4u) != 0u && sh_type == 1u && !is_vu_microcode) { // SHF_EXECINSTR + SHT_PROGBITS (EE R5900 code)
                    exec_ranges_.push_back(ElfAddrRange{sh_addr, sh_addr + sh_size});
                } else if (sh_type == 1u && !is_vu_microcode) { // non-exec PROGBITS (.rodata, .data, .sdata, .lit4, etc.)
                    data_ranges_.push_back(ElfAddrRange{sh_addr, sh_addr + sh_size});
                }
            }

            if (sh_type == 2u && sh_entsz >= 16u && sh_link < e_shnum &&
                static_cast<uint64_t>(sh_off) + sh_size <= size)
            {
                const uint8_t* str_sh   = data + e_shoff + static_cast<std::size_t>(sh_link) * e_shentsize;
                const uint32_t str_off  = read_le32(str_sh + 16u);
                const uint32_t str_size = read_le32(str_sh + 20u);
                if (static_cast<uint64_t>(str_off) + str_size <= size) {
                    const uint32_t count = sh_size / sh_entsz;
                    for (uint32_t s = 0u; s < count; ++s) {
                        const uint8_t* sym = data + sh_off + static_cast<std::size_t>(s) * sh_entsz;
                        const uint32_t st_name  = read_le32(sym + 0u);
                        const uint32_t st_value = read_le32(sym + 4u) & 0x1FFFFFFFu;
                        const uint32_t st_size  = read_le32(sym + 8u);
                        const uint8_t  st_info  = sym[12u];
                        const uint8_t  st_type  = st_info & 0xFu;
                        if (st_name >= str_size || st_value == 0u) continue;
                        const char* raw_name = reinterpret_cast<const char*>(data + str_off + st_name);
                        const std::size_t max_len = str_size - st_name;
                        std::size_t len = 0u;
                        while (len < max_len && raw_name[len] != '\0') ++len;
                        if (len == 0u) continue;
                        symbols_.push_back(ElfSymbol{st_value, st_size, std::string(raw_name, len), st_type == 2u});
                    }
                }
            }
        }
    }

    // Fallback to PT_LOAD flags if section headers were absent or had no exec ranges
    if (exec_ranges_.empty()) {
        for (const auto& rp : load_phdrs) {
            if ((rp.flags & 0x1u) != 0u && rp.filesz > 0u) { // PF_X
                exec_ranges_.push_back(ElfAddrRange{rp.vaddr, rp.vaddr + rp.filesz});
            }
        }
    }
    if (data_ranges_.empty()) {
        for (const auto& rp : load_phdrs) {
            if ((rp.flags & 0x1u) == 0u && rp.filesz > 0u) {
                data_ranges_.push_back(ElfAddrRange{rp.vaddr, rp.vaddr + rp.filesz});
            }
        }
    }

    merge_ranges(exec_ranges_);
    merge_ranges(data_ranges_);

    if (!exec_ranges_.empty()) {
        exec_min_vaddr_ = exec_ranges_.front().start;
        exec_max_vaddr_ = exec_ranges_.back().end;
    }

    return true;
}

bool ElfImage::load_from_file(const std::filesystem::path& path, std::string& out_error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        out_error = "Failed to open ELF file: " + path.string();
        return false;
    }
    const std::streamoff fsize = ifs.tellg();
    if (fsize <= 0) {
        out_error = "ELF file is empty: " + path.string();
        return false;
    }
    std::vector<uint8_t> buf(static_cast<std::size_t>(fsize));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        out_error = "Failed to read ELF file: " + path.string();
        return false;
    }
    return load_from_bytes(buf.data(), buf.size(), out_error);
}

bool ElfImage::read32(uint32_t vaddr, uint32_t& out_word) const noexcept {
    if ((vaddr & 3u) != 0u || vaddr < loaded_min_vaddr_ || vaddr + 4u > loaded_max_vaddr_) {
        return false;
    }
    const uint32_t ofs = vaddr - loaded_min_vaddr_;
    const uint32_t pg  = ofs >> 12u;
    if (pg >= page_loaded_.size() || page_loaded_[pg] == 0u) {
        return false;
    }
    std::memcpy(&out_word, image_bytes_.data() + ofs, 4u);
    return true;
}

bool ElfImage::is_loaded_addr(uint32_t vaddr) const noexcept {
    if (vaddr < loaded_min_vaddr_ || vaddr >= loaded_max_vaddr_) return false;
    const uint32_t pg = (vaddr - loaded_min_vaddr_) >> 12u;
    return pg < page_loaded_.size() && page_loaded_[pg] != 0u;
}

bool ElfImage::is_executable_addr(uint32_t vaddr) const noexcept {
    return addr_in_ranges(exec_ranges_, vaddr);
}

bool ElfImage::is_data_addr(uint32_t vaddr) const noexcept {
    return addr_in_ranges(data_ranges_, vaddr);
}

// ============================================================================
// ElfAnalysisOptions CSV Parser & ElfAnalysisResult Lookups
// ============================================================================
bool ElfAnalysisOptions::load_ghidra_csv_text(std::string_view csv_text) {
    std::size_t pos = 0u;
    std::size_t added = 0u;
    while (pos < csv_text.size()) {
        std::size_t eol = csv_text.find('\n', pos);
        if (eol == std::string_view::npos) eol = csv_text.size();
        std::string_view line = csv_text.substr(pos, eol - pos);
        pos = (eol < csv_text.size()) ? (eol + 1u) : csv_text.size();

        if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
        const std::string trimmed = trim_sv(line);
        if (trimmed.empty() || trimmed[0] == '#') continue;

        const std::size_t comma = trimmed.find(',');
        if (comma == std::string::npos) continue;

        const std::string col0 = trim_sv(std::string_view(trimmed).substr(0u, comma));
        const std::string col1 = trim_sv(std::string_view(trimmed).substr(comma + 1u));
        if (col0.empty() || col1.empty()) continue;

        uint32_t addr = 0u;
        if (parse_hex_u32(col0, addr)) {
            symbol_overrides[addr] = col1;
            ++added;
        } else if (parse_hex_u32(col1, addr)) {
            symbol_overrides[addr] = col0;
            ++added;
        }
    }
    return added > 0u;
}

bool ElfAnalysisOptions::load_ghidra_csv_file(const std::filesystem::path& csv_path) {
    std::ifstream ifs(csv_path);
    if (!ifs) return false;
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return load_ghidra_csv_text(content);
}

const RecoveredFunction* ElfAnalysisResult::find_function(uint32_t entry) const noexcept {
    const auto it = std::lower_bound(functions.begin(), functions.end(), entry,
        [](const RecoveredFunction& f, uint32_t key) { return f.entry_pc < key; });
    if (it != functions.end() && it->entry_pc == entry) {
        return &(*it);
    }
    return nullptr;
}

const RecoveredFunction* ElfAnalysisResult::find_function_by_name(std::string_view name) const noexcept {
    for (const auto& f : functions) {
        if (f.name == name) return &f;
    }
    return nullptr;
}

// ============================================================================
// Sony EE Syscall Name Database & Masked SDK Instruction Normalizer
// ============================================================================
const char* ElfAnalyzer::lookup_sony_ee_syscall_name(int32_t syscall_id) noexcept {
    switch (syscall_id) {
        case  0x01: return "ps2_sys_ResetEE";
        case  0x02: return "ps2_sys_SetGsCrt";
        case  0x04: return "ps2_sys_Exit";
        case  0x06: return "ps2_sys_LoadExecPS2";
        case  0x07: return "ps2_sys_ExecPS2";
        case  0x10: return "ps2_sys_AddIntcHandler";
        case -0x10: return "ps2_sys_iAddIntcHandler";
        case  0x11: return "ps2_sys_RemoveIntcHandler";
        case -0x11: return "ps2_sys_iRemoveIntcHandler";
        case  0x12: return "ps2_sys_AddDmacHandler";
        case -0x12: return "ps2_sys_iAddDmacHandler";
        case  0x13: return "ps2_sys_RemoveDmacHandler";
        case -0x13: return "ps2_sys_iRemoveDmacHandler";
        case  0x14: return "ps2_sys_EnableIntc";
        case  0x15: return "ps2_sys_DisableIntc";
        case  0x16: return "ps2_sys_EnableDmac";
        case  0x17: return "ps2_sys_DisableDmac";
        case  0x18: case  0xFC: return "ps2_sys_SetAlarm";
        case  0x19: case  0xFE: return "ps2_sys_ReleaseAlarm";
        case  0x1A: case -0x1A: return "ps2_sys_iEnableIntc";
        case  0x1B: case -0x1B: return "ps2_sys_iDisableIntc";
        case  0x1C: case -0x1C: return "ps2_sys_iEnableDmac";
        case  0x1D: case -0x1D: return "ps2_sys_iDisableDmac";
        case -0x1E: case -0xFD: return "ps2_sys_iSetAlarm";
        case -0x1F: case -0xFF: return "ps2_sys_iReleaseAlarm";
        case  0x20: return "ps2_sys_CreateThread";
        case  0x21: return "ps2_sys_DeleteThread";
        case  0x22: return "ps2_sys_StartThread";
        case  0x23: return "ps2_sys_ExitThread";
        case  0x24: return "ps2_sys_ExitDeleteThread";
        case  0x25: return "ps2_sys_TerminateThread";
        case  0x26: case -0x26: return "ps2_sys_iTerminateThread";
        case  0x27: return "ps2_sys_DisableDispatchThread";
        case  0x28: return "ps2_sys_EnableDispatchThread";
        case  0x29: return "ps2_sys_ChangeThreadPriority";
        case  0x2A: case -0x2A: return "ps2_sys_iChangeThreadPriority";
        case  0x2B: return "ps2_sys_RotateThreadReadyQueue";
        case  0x2C: case -0x2C: return "ps2_sys_iRotateThreadReadyQueue";
        case  0x2D: return "ps2_sys_ReleaseWaitThread";
        case  0x2E: case -0x2E: return "ps2_sys_iReleaseWaitThread";
        case  0x2F: return "ps2_sys_GetThreadId";
        case -0x2F: return "ps2_sys_iGetThreadId";
        case  0x30: return "ps2_sys_ReferThreadStatus";
        case  0x31: case -0x31: return "ps2_sys_iReferThreadStatus";
        case  0x32: return "ps2_sys_SleepThread";
        case  0x33: return "ps2_sys_WakeupThread";
        case  0x34: case -0x34: return "ps2_sys_iWakeupThread";
        case  0x35: return "ps2_sys_CancelWakeupThread";
        case  0x36: case -0x36: return "ps2_sys_iCancelWakeupThread";
        case  0x37: return "ps2_sys_SuspendThread";
        case  0x38: case -0x38: return "ps2_sys_iSuspendThread";
        case  0x39: return "ps2_sys_ResumeThread";
        case  0x3A: case -0x3A: return "ps2_sys_iResumeThread";
        case  0x3B: return "ps2_sys_JoinThread";
        case  0x3C: return "ps2_sys_SetupThread";
        case  0x3D: return "ps2_sys_SetupHeap";
        case  0x3E: return "ps2_sys_EndOfHeap";
        case  0x40: return "ps2_sys_CreateSema";
        case  0x41: return "ps2_sys_DeleteSema";
        case  0x42: return "ps2_sys_SignalSema";
        case  0x43: case -0x43: return "ps2_sys_iSignalSema";
        case  0x44: return "ps2_sys_WaitSema";
        case  0x45: return "ps2_sys_PollSema";
        case  0x46: case -0x46: return "ps2_sys_iPollSema";
        case  0x47: return "ps2_sys_ReferSemaStatus";
        case  0x48: case -0x48: return "ps2_sys_iReferSemaStatus";
        case  0x49: case -0x49: return "ps2_sys_iDeleteSema";
        case  0x4A: case  0x6E: return "ps2_sys_SetOsdConfigParam";
        case  0x4B: case  0x6F: return "ps2_sys_GetOsdConfigParam";
        case  0x50: return "ps2_sys_CreateEventFlag";
        case  0x51: return "ps2_sys_DeleteEventFlag";
        case -0x51: return "ps2_sys_iDeleteEventFlag";
        case  0x52: return "ps2_sys_SetEventFlag";
        case  0x53: case -0x53: return "ps2_sys_iSetEventFlag";
        case  0x54: return "ps2_sys_ClearEventFlag";
        case  0x55: case -0x55: return "ps2_sys_iClearEventFlag";
        case  0x56: return "ps2_sys_WaitEventFlag";
        case  0x57: return "ps2_sys_PollEventFlag";
        case  0x58: case -0x58: return "ps2_sys_iPollEventFlag";
        case  0x59: return "ps2_sys_ReferEventFlagStatus";
        case  0x5A: case -0x5A: return "ps2_sys_iReferEventFlagStatus";
        case  0x5C: return "ps2_sys_EnableIntcHandler";
        case -0x5C: return "ps2_sys_iEnableIntcHandler";
        case  0x5D: return "ps2_sys_DisableIntcHandler";
        case -0x5D: return "ps2_sys_iDisableIntcHandler";
        case  0x5E: return "ps2_sys_EnableDmacHandler";
        case -0x5E: return "ps2_sys_iEnableDmacHandler";
        case  0x5F: return "ps2_sys_DisableDmacHandler";
        case -0x5F: return "ps2_sys_iDisableDmacHandler";
        case  0x61: return "ps2_sys_EnableCache";
        case  0x62: return "ps2_sys_DisableCache";
        case  0x64: return "ps2_sys_FlushCache";
        case  0x68: case -0x68: return "ps2_sys_iFlushCache";
        case  0x70: return "ps2_sys_GsGetIMR";
        case -0x70: return "ps2_sys_iGsGetIMR";
        case  0x71: return "ps2_sys_GsPutIMR";
        case -0x71: return "ps2_sys_iGsPutIMR";
        case  0x73: return "ps2_sys_SetVSyncFlag";
        case  0x74: return "ps2_sys_SetSyscall";
        case  0x76: return "ps2_sys_SifDmaStat";
        case -0x76: return "ps2_sys_iSifDmaStat";
        case  0x77: return "ps2_sys_SifSetDma";
        case -0x77: return "ps2_sys_iSifSetDma";
        case  0x78: return "ps2_sys_SifSetDChain";
        case  0x79: return "ps2_sys_SifSetReg";
        case -0x79: return "ps2_sys_iSifSetReg";
        case  0x7A: return "ps2_sys_SifGetReg";
        case -0x7A: return "ps2_sys_iSifGetReg";
        case  0x7B: return "ps2_sys_ExecOSD";
        case  0x7C: return "ps2_sys_Deci2Call";
        case  0x7E: return "ps2_sys_MachineType";
        case  0x7F: return "ps2_sys_GetMemorySize";
        case  0x80: return "ps2_sys_SifWriteBackDCache";
        case  0x83: return "ps2_sys_GetSystemTime";
        case  0x84: return "ps2_sys_EnableInterrupts";
        case  0x85: return "ps2_sys_DisableInterrupts";
        default:    return nullptr;
    }
}

uint32_t ElfAnalyzer::normalize_sdk_instruction(uint32_t word) noexcept {
    const uint32_t op  = (word >> 26u) & 0x3Fu;
    const uint32_t rs  = (word >> 21u) & 0x1Fu;
    const uint32_t imm = word & 0xFFFFu;

    if (op == 0x02u || op == 0x03u) { // J / JAL: zero 26-bit global target
        return word & 0xFC000000u;
    }
    if (op == 0x0Fu) { // LUI: preserve hardware MMIO upper halves (0x1000, 0x1100, 0x1200)
        if (imm == 0x1000u || imm == 0x1100u || imm == 0x1200u) {
            return word;
        }
        return word & 0xFFFF0000u;
    }
    if (op == 0x09u || op == 0x0Du || op == 0x19u || // ADDIU / ORI / DADDIU
        op == 0x23u || op == 0x2Bu || op == 0x37u || op == 0x3Fu) // LW / SW / LD / SD
    {
        if (rs == 28u) { // $gp-relative global relocation -> mask offset
            return word & 0xFFFF0000u;
        }
    }
    return word;
}

// ============================================================================
// ElfAnalyzer::analyze_image — Multi-Pass CFG + VSA Jump Tables + Sony SDK DB
// ============================================================================
ElfAnalysisResult ElfAnalyzer::analyze_image(const ElfImage& image, const ElfAnalysisOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    ElfAnalysisResult res{};

    if (image.exec_ranges().empty() || image.exec_max_vaddr() <= image.exec_min_vaddr()) {
        res.ok    = false;
        res.error = "ELF image contains no executable address ranges";
        return res;
    }

    res.entry_pc     = image.entry_pc();
    res.recovered_gp = discover_gp(image);

    const uint32_t exec_base  = image.exec_min_vaddr();
    const uint32_t exec_words = (image.exec_max_vaddr() - exec_base) >> 2u;

    // Flat O(1) flags indexed by (pc - exec_base) >> 2
    constexpr uint8_t kFlagFuncSeed    = 1u << 0u;
    constexpr uint8_t kFlagCoveredCode = 1u << 1u;
    constexpr uint8_t kFlagSyscallStub = 1u << 2u;
    std::vector<uint8_t> exec_flags(exec_words, 0u);

    auto word_index = [&](uint32_t pc) noexcept -> std::size_t {
        if ((pc & 3u) != 0u || pc < exec_base) return std::numeric_limits<std::size_t>::max();
        const std::size_t idx = static_cast<std::size_t>((pc - exec_base) >> 2u);
        return (idx < exec_words) ? idx : std::numeric_limits<std::size_t>::max();
    };

    std::vector<uint32_t> seed_queue;
    seed_queue.reserve(8192u);
    std::unordered_map<uint32_t, int32_t>     syscall_stub_ids;
    std::unordered_map<uint32_t, std::string> symtab_names;

    auto add_seed = [&](uint32_t pc) {
        if (!image.is_executable_addr(pc)) return;
        const std::size_t idx = word_index(pc);
        if (idx >= exec_words) return;
        if ((exec_flags[idx] & kFlagFuncSeed) != 0u) return;
        uint32_t w = 0u;
        if (!image.read32(pc, w)) return;
        if (!R5900Decoder::decode(w, pc).is_valid()) return;
        exec_flags[idx] |= kFlagFuncSeed;
        seed_queue.push_back(pc);
    };

    // ------------------------------------------------------------------------
    // PASS 1: Entry, .symtab, CSV overrides, direct JAL/BLTZAL/BGEZAL & syscall stubs
    // ------------------------------------------------------------------------
    if (image.entry_pc() != 0u) {
        add_seed(image.entry_pc());
    }
    for (const auto& sym : image.symbols()) {
        if (sym.is_func && image.is_executable_addr(sym.addr)) {
            symtab_names[sym.addr] = sym.name;
            add_seed(sym.addr);
        }
    }
    for (const auto& ovr : opts.symbol_overrides) {
        if (image.is_executable_addr(ovr.first)) {
            add_seed(ovr.first);
        }
    }

    // Linear scan of executable ranges for JAL / *AL targets & syscall trampolines
    for (const auto& r : image.exec_ranges()) {
        for (uint32_t pc = r.start; pc + 4u <= r.end; pc += 4u) {
            uint32_t w = 0u;
            if (!image.read32(pc, w) || w == 0u) continue;
            const uint32_t op = w >> 26u;
            if (op == 0x03u) { // JAL
                const uint32_t target = ((pc + 4u) & 0xF0000000u) | ((w & 0x03FFFFFFu) << 2u);
                add_seed(target);
            } else if (op == 0x01u) { // REGIMM: BLTZAL/BGEZAL/BLTZALL/BGEZALL
                const uint32_t rt = (w >> 16u) & 0x1Fu;
                if (rt >= 0x10u && rt <= 0x13u) {
                    const int32_t imm = static_cast<int32_t>(static_cast<int16_t>(w & 0xFFFFu));
                    const uint32_t target = pc + 4u + static_cast<uint32_t>(imm << 2);
                    if (target != pc + 8u) {
                        add_seed(target);
                    }
                }
            } else if (op == 0x00u && (w & 0x3Fu) == 0x0Cu) { // SYSCALL
                // Prefer the earliest valid syscall stub start (LUI at pc-8 or ADDIU/ORI at pc-4, then pc)
                for (int back = 8; back >= 0; back -= 4) {
                    const uint32_t uback = static_cast<uint32_t>(back);
                    if (pc < r.start + uback) continue;
                    const uint32_t stub_pc = pc - uback;
                    int32_t sid = 0;
                    if (detect_syscall_stub(image, stub_pc, sid)) {
                        const std::size_t idx = word_index(stub_pc);
                        if (idx < exec_words) {
                            exec_flags[idx] |= kFlagSyscallStub;
                            syscall_stub_ids[stub_pc] = sid;
                            add_seed(stub_pc);
                        }
                        break;
                    }
                }
            }
        }
    }

    // Pass 1b: Discover callback seeds passed to CreateThread / AddIntcHandler / AddDmacHandler / SetAlarm
    if (!syscall_stub_ids.empty()) {
        for (const auto& r : image.exec_ranges()) {
            uint32_t reg_hi[32]{};
            uint32_t reg_val[32]{};
            bool     has_hi[32]{};
            bool     has_val[32]{};

            for (uint32_t pc = r.start; pc + 4u <= r.end; pc += 4u) {
                uint32_t w = 0u;
                if (!image.read32(pc, w)) continue;
                const R5900DecodedInsn d = R5900Decoder::decode(w, pc);
                if (d.op == R5900Op::LUI) {
                    reg_hi[d.rt]  = static_cast<uint32_t>(d.imm_u16) << 16u;
                    has_hi[d.rt]  = true;
                    has_val[d.rt] = false;
                } else if ((d.op == R5900Op::ADDIU || d.op == R5900Op::DADDIU) && has_hi[d.rs]) {
                    reg_val[d.rt] = reg_hi[d.rs] + static_cast<uint32_t>(static_cast<int32_t>(d.imm_s16));
                    has_val[d.rt] = true;
                } else if (d.op == R5900Op::ORI && has_hi[d.rs]) {
                    reg_val[d.rt] = reg_hi[d.rs] | static_cast<uint32_t>(d.imm_u16);
                    has_val[d.rt] = true;
                } else if (d.op == R5900Op::JAL) {
                    const uint32_t target = d.jump_target();
                    const auto sit = syscall_stub_ids.find(target);
                    if (sit != syscall_stub_ids.end()) {
                        // Also evaluate delay slot (often sets $a0/$a1)
                        uint32_t dsw = 0u;
                        if (image.read32(pc + 4u, dsw)) {
                            const R5900DecodedInsn ds = R5900Decoder::decode(dsw, pc + 4u);
                            if ((ds.op == R5900Op::ADDIU || ds.op == R5900Op::DADDIU) && has_hi[ds.rs]) {
                                reg_val[ds.rt] = reg_hi[ds.rs] + static_cast<uint32_t>(static_cast<int32_t>(ds.imm_s16));
                                has_val[ds.rt] = true;
                            } else if (ds.op == R5900Op::ORI && has_hi[ds.rs]) {
                                reg_val[ds.rt] = reg_hi[ds.rs] | static_cast<uint32_t>(ds.imm_u16);
                                has_val[ds.rt] = true;
                            }
                        }
                        const int32_t sid = sit->second;
                        if ((sid == 0x10 || sid == -0x10 || sid == 0x12 || sid == -0x12 ||
                             sid == 0x18 || sid == 0xFC || sid == -0x1E || sid == -0xFD) && has_val[5u])
                        {
                            if (is_plausible_code_entry(image, reg_val[5u], false)) {
                                add_seed(reg_val[5u]);
                            }
                        } else if (sid == 0x20 && has_val[4u]) { // CreateThread(&param) -> param.func at +4
                            uint32_t thread_fn = 0u;
                            if (image.read32(reg_val[4u] + 4u, thread_fn) &&
                                is_plausible_code_entry(image, thread_fn, false))
                            {
                                add_seed(thread_fn);
                            }
                        }
                    }
                    std::fill(std::begin(has_hi), std::end(has_hi), false);
                    std::fill(std::begin(has_val), std::end(has_val), false);
                } else if (d.is_return) {
                    std::fill(std::begin(has_hi), std::end(has_hi), false);
                    std::fill(std::begin(has_val), std::end(has_val), false);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // PASS 2: .rodata / .data Function-Pointer & Vtable Scanner
    // ------------------------------------------------------------------------
    auto scan_data_range = [&](const ElfAddrRange& dr, bool skip_covered_code) {
        std::vector<uint32_t> run;
        run.reserve(32u);

        auto flush_run = [&]() {
            if (run.size() >= 2u) {
                for (uint32_t target : run) {
                    add_seed(target);
                }
            } else if (run.size() == 1u && !skip_covered_code) {
                if (is_plausible_code_entry(image, run[0], true)) {
                    add_seed(run[0]);
                }
            }
            run.clear();
        };

        for (uint32_t addr = dr.start; addr + 4u <= dr.end; addr += 4u) {
            if (skip_covered_code) {
                const std::size_t idx = word_index(addr);
                if (idx < exec_words && (exec_flags[idx] & kFlagCoveredCode) != 0u) {
                    flush_run();
                    continue;
                }
            }
            uint32_t w = 0u;
            if (!image.read32(addr, w)) {
                flush_run();
                continue;
            }
            if ((w & 3u) == 0u && image.is_executable_addr(w) &&
                is_plausible_code_entry(image, w, false))
            {
                run.push_back(w);
            } else {
                flush_run();
            }
        }
        flush_run();
    };

    if (opts.enable_vtable_scan && !image.data_ranges().empty()) {
        for (const auto& dr : image.data_ranges()) {
            scan_data_range(dr, false);
        }
    }

    // ------------------------------------------------------------------------
    // PASS 3 & PASS 4 Fixpoint: Recursive CFG + VSA Jump Tables + Gap Prologues
    // ------------------------------------------------------------------------
    std::vector<uint32_t> sorted_seeds;

    auto rebuild_sorted_seeds = [&]() {
        sorted_seeds.clear();
        sorted_seeds.reserve(seed_queue.size());
        for (std::size_t i = 0u; i < exec_words; ++i) {
            if ((exec_flags[i] & kFlagFuncSeed) != 0u) {
                sorted_seeds.push_back(exec_base + static_cast<uint32_t>(i << 2u));
            }
        }
    };

    auto is_other_func_entry = [&](uint32_t target, uint32_t cur_entry) noexcept -> bool {
        if (target == cur_entry) return false;
        const std::size_t idx = word_index(target);
        return idx < exec_words && (exec_flags[idx] & kFlagFuncSeed) != 0u;
    };

    // Reusable per-function scratch containers (eliminates ~100k heap hash-table allocs on 15k-func ELFs)
    struct RawBlock {
        uint32_t start_pc = 0;
        uint32_t end_pc   = 0;
        std::vector<uint32_t> succs{};
        uint32_t cycles   = 0;
    };
    std::unordered_set<uint32_t>                  scratch_visited;
    std::unordered_map<uint32_t, BlockSliceInfo>  scratch_slices;
    std::unordered_map<uint32_t, RawBlock>        scratch_blocks;
    std::vector<uint32_t>                         scratch_worklist;
    std::vector<uint32_t>                         scratch_leaders;
    std::unordered_set<uint32_t>                  scratch_loops;
    scratch_visited.reserve(64u);
    scratch_slices.reserve(64u);
    scratch_blocks.reserve(64u);
    scratch_worklist.reserve(64u);
    scratch_leaders.reserve(64u);
    scratch_loops.reserve(16u);

    // Pass 3a: Trace all seeds (discovering VSA jump tables & marking covered code)
    auto trace_function_cfg = [&](uint32_t entry_pc, RecoveredFunction* out_fn) {
        scratch_visited.clear();
        scratch_slices.clear();
        scratch_blocks.clear();
        scratch_worklist.clear();
        scratch_worklist.push_back(entry_pc);
        scratch_visited.insert(entry_pc);

        std::vector<RecoveredJumpTable> jts;
        uint32_t live_128 = 0u;
        bool has_tail     = false;

        constexpr uint32_t kMaxBlocksPerFunc = 2048u;
        constexpr uint32_t kMaxInsnsPerBlock = 2048u;

        std::size_t wl_head = 0u;
        while (wl_head < scratch_worklist.size() && scratch_blocks.size() < kMaxBlocksPerFunc) {
            const uint32_t bstart = scratch_worklist[wl_head++];
            if (scratch_blocks.find(bstart) != scratch_blocks.end()) continue;

            RawBlock rb{};
            rb.start_pc = bstart;

            uint32_t pc = bstart;
            uint32_t insns = 0u;
            bool ended = false;

            while (insns < kMaxInsnsPerBlock && image.is_executable_addr(pc)) {
                // Stop if we fell through into another known function entry (unless at block start)
                if (pc != bstart && is_other_func_entry(pc, entry_pc)) {
                    rb.succs.push_back(pc);
                    has_tail = true;
                    ended = true;
                    break;
                }

                uint32_t w = 0u;
                if (!image.read32(pc, w)) {
                    ended = true;
                    break;
                }
                const R5900DecodedInsn d = R5900Decoder::decode(w, pc);
                if (!d.is_valid()) {
                    ended = true;
                    break;
                }

                const std::size_t cidx = word_index(pc);
                if (cidx < exec_words) exec_flags[cidx] |= kFlagCoveredCode;
                live_128 |= (d.reads_128_mask | d.writes_128_mask);
                rb.cycles += d.cycle_cost;
                ++insns;

                if (d.has_delay_slot()) {
                    // Include delay slot in this basic block
                    uint32_t dsw = 0u;
                    if (image.read32(pc + 4u, dsw)) {
                        const R5900DecodedInsn ds = R5900Decoder::decode(dsw, pc + 4u);
                        if (ds.is_valid()) {
                            const std::size_t dsidx = word_index(pc + 4u);
                            if (dsidx < exec_words) exec_flags[dsidx] |= kFlagCoveredCode;
                            live_128 |= (ds.reads_128_mask | ds.writes_128_mask);
                            rb.cycles += ds.cycle_cost;
                        }
                    }
                    const uint32_t next_fallthrough = pc + 8u;
                    pc += 8u;
                    scratch_slices[bstart].start_pc = bstart;
                    scratch_slices[bstart].end_pc   = pc;

                    auto enqueue_target = [&](uint32_t t) {
                        if (!image.is_executable_addr(t)) return;
                        rb.succs.push_back(t);
                        if (scratch_visited.insert(t).second) {
                            scratch_slices[t].pred_pc = bstart;
                            scratch_worklist.push_back(t);
                        }
                    };

                    if (d.is_return) {
                        // JR $ra / ERET ends function path
                    } else if (d.is_call) {
                        // JAL / JALR / BLTZAL / BGEZAL: return continues at pc + 8
                        if (d.is_branch) {
                            const uint32_t bt = d.branch_target();
                            if (bt != next_fallthrough && !is_other_func_entry(bt, entry_pc)) {
                                enqueue_target(bt);
                            }
                        }
                        if (!is_other_func_entry(next_fallthrough, entry_pc)) {
                            enqueue_target(next_fallthrough);
                        }
                    } else if (d.is_branch) {
                        const uint32_t bt = d.branch_target();
                        if (!is_other_func_entry(bt, entry_pc)) {
                            enqueue_target(bt);
                        } else {
                            has_tail = true;
                        }
                        if (!is_other_func_entry(next_fallthrough, entry_pc)) {
                            enqueue_target(next_fallthrough);
                        }
                    } else if (d.op == R5900Op::J) {
                        const uint32_t jt = d.jump_target();
                        if (is_other_func_entry(jt, entry_pc)) {
                            has_tail = true;
                        } else if (image.is_executable_addr(jt)) {
                            // Heuristic: far backward/forward jump to a stack prologue is also a tail-call
                            uint32_t tw = 0u;
                            bool looks_tail = false;
                            if (image.read32(jt, tw) && jt != entry_pc) {
                                const R5900DecodedInsn td = R5900Decoder::decode(tw, jt);
                                if (is_stack_alloc_prologue(td) ||
                                    (jt < entry_pc && (entry_pc - jt) > 0x4000u) ||
                                    (jt > entry_pc && (jt - entry_pc) > 0x20000u))
                                {
                                    looks_tail = true;
                                }
                            }
                            if (looks_tail) {
                                has_tail = true;
                                add_seed(jt);
                            } else {
                                enqueue_target(jt);
                            }
                        }
                    } else if (d.op == R5900Op::JR && d.rs != 31u && d.rs != 0u) {
                        // Indirect jump: run backward-slice VSA jump-table recoverer
                        RecoveredJumpTable jt{};
                        if (recover_jump_table_vsa(image, entry_pc, d.pc, d.rs, res.recovered_gp,
                                                   opts.max_jump_table_entries, scratch_slices, bstart, jt))
                        {
                            for (uint32_t tgt : jt.targets) {
                                if (!is_other_func_entry(tgt, entry_pc)) {
                                    enqueue_target(tgt);
                                }
                            }
                            jts.push_back(std::move(jt));
                        }
                    }
                    ended = true;
                    break;
                }

                if (d.op == R5900Op::ERET) {
                    pc += 4u;
                    ended = true;
                    break;
                }

                pc += 4u;
            }

            (void)ended;
            rb.end_pc = pc;
            scratch_slices[bstart].start_pc = bstart;
            scratch_slices[bstart].end_pc   = pc;
            scratch_blocks.emplace(bstart, std::move(rb));
        }

        if (out_fn == nullptr) {
            return;
        }

        // Split overlapping blocks cleanly at every block leader boundary
        scratch_leaders.clear();
        for (const auto& kv : scratch_blocks) scratch_leaders.push_back(kv.first);
        std::sort(scratch_leaders.begin(), scratch_leaders.end());

        scratch_loops.clear();
        out_fn->blocks.reserve(scratch_leaders.size());

        uint32_t max_end = entry_pc;
        for (std::size_t i = 0u; i < scratch_leaders.size(); ++i) {
            const uint32_t st = scratch_leaders[i];
            auto& rb          = scratch_blocks[st];
            uint32_t en       = rb.end_pc;
            std::vector<uint32_t> succs = std::move(rb.succs);
            uint32_t cycles = rb.cycles;

            if (i + 1u < scratch_leaders.size() && scratch_leaders[i + 1u] < en) {
                // Split fallthrough into next leader
                en = scratch_leaders[i + 1u];
                succs.clear();
                succs.push_back(en);
                cycles = 0u;
                for (uint32_t p = st; p < en; p += 4u) {
                    uint32_t w = 0u;
                    if (image.read32(p, w)) cycles += R5900Decoder::decode(w, p).cycle_cost;
                }
            }

            // Deduplicate successors and record back-edges
            std::sort(succs.begin(), succs.end());
            succs.erase(std::unique(succs.begin(), succs.end()), succs.end());
            for (uint32_t s : succs) {
                if (s <= st) scratch_loops.insert(s);
            }

            BasicBlock bb{};
            bb.start_pc          = st;
            bb.end_pc            = en;
            bb.successors        = std::move(succs);
            bb.superblock_cycles = cycles;
            out_fn->blocks.push_back(std::move(bb));
            max_end = std::max(max_end, en);
        }

        for (auto& bb : out_fn->blocks) {
            bb.is_loop_header = (scratch_loops.find(bb.start_pc) != scratch_loops.end());
        }

        out_fn->entry_pc      = entry_pc;
        out_fn->end_pc        = max_end;
        out_fn->has_tail_call = has_tail;
        out_fn->live_128_gprs = live_128;
        out_fn->jump_tables   = std::move(jts);
    };

    // First trace pass to mark covered code from Pass 1 + Pass 2 seeds
    rebuild_sorted_seeds();
    for (uint32_t s : sorted_seeds) {
        trace_function_cfg(s, nullptr);
    }

    // Single-segment RWX stripped ELF fallback: scan non-code portions for vtable pointer runs
    if (opts.enable_vtable_scan && image.data_ranges().empty()) {
        const std::size_t before = seed_queue.size();
        for (const auto& seg : image.segments()) {
            if (seg.filesz > 0u) {
                scan_data_range(ElfAddrRange{seg.vaddr, seg.vaddr + seg.filesz}, true);
            }
        }
        for (std::size_t k = before; k < seed_queue.size(); ++k) {
            trace_function_cfg(seed_queue[k], nullptr);
        }
    }

    // Pass 4a: Prologue gap discovery (iterative up to 2 rounds)
    if (opts.enable_gap_prologues) {
        for (int round = 0; round < 2; ++round) {
            std::vector<uint32_t> gap_seeds;
            for (const auto& r : image.exec_ranges()) {
                for (uint32_t pc = r.start; pc + 4u <= r.end; pc += 4u) {
                    const std::size_t idx = word_index(pc);
                    if (idx >= exec_words || (exec_flags[idx] & (kFlagCoveredCode | kFlagFuncSeed)) != 0u) {
                        continue;
                    }
                    uint32_t w = 0u;
                    if (!image.read32(pc, w) || w == 0u) continue;
                    const R5900DecodedInsn d = R5900Decoder::decode(w, pc);
                    if (!d.is_valid()) continue;

                    if (is_stack_alloc_prologue(d)) {
                        // Require callee-saved / $ra store within next 8 instructions
                        bool confirmed = false;
                        for (uint32_t k = 1u; k <= 8u; ++k) {
                            uint32_t wk = 0u;
                            if (!image.read32(pc + k * 4u, wk)) break;
                            const R5900DecodedInsn dk = R5900Decoder::decode(wk, pc + k * 4u);
                            if (!dk.is_valid()) break;
                            if ((dk.op == R5900Op::SD || dk.op == R5900Op::SW || dk.op == R5900Op::SQ) && dk.rs == 29u) {
                                if (dk.rt == 31u || (dk.rt >= 16u && dk.rt <= 23u) || dk.rt == 30u) {
                                    confirmed = true;
                                    break;
                                }
                            }
                            if (dk.is_return) {
                                confirmed = true;
                                break;
                            }
                        }
                        if (confirmed) {
                            add_seed(pc);
                            gap_seeds.push_back(pc);
                        }
                    }
                }
            }
            if (gap_seeds.empty()) break;
            for (uint32_t gs : gap_seeds) {
                trace_function_cfg(gs, nullptr);
            }
        }
    }

    // Final Pass: Materialize sorted RecoveredFunction table, jump tables, syscall & SDK DB names
    rebuild_sorted_seeds();
    res.functions.reserve(sorted_seeds.size());

    for (uint32_t entry : sorted_seeds) {
        RecoveredFunction fn{};
        trace_function_cfg(entry, &fn);

        // Identify Sony EE syscall trampoline
        int32_t sid = 0;
        const std::size_t idx = word_index(entry);
        if ((idx < exec_words && (exec_flags[idx] & kFlagSyscallStub) != 0u) ||
            detect_syscall_stub(image, entry, sid))
        {
            const auto sit = syscall_stub_ids.find(entry);
            fn.is_syscall_stub = true;
            fn.syscall_id      = (sit != syscall_stub_ids.end()) ? sit->second : sid;
            ++res.total_syscall_stubs;
        }

        // Naming priority: CSV override > .symtab > Sony EE syscall > _start > Sony SDK match > sub_<HEX>
        if (const auto oit = opts.symbol_overrides.find(entry); oit != opts.symbol_overrides.end()) {
            fn.name = oit->second;
        } else if (const auto sym_it = symtab_names.find(entry); sym_it != symtab_names.end()) {
            fn.name = sym_it->second;
        } else if (fn.is_syscall_stub) {
            const char* sys_name = lookup_sony_ee_syscall_name(fn.syscall_id);
            if (sys_name != nullptr) {
                fn.name = sys_name;
            } else {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "ps2_sys_%d", fn.syscall_id);
                fn.name = buf;
            }
        } else if (entry == image.entry_pc()) {
            fn.name = "_start";
        } else if (opts.enable_sdk_matching) {
            if (const char* sdk_name = match_sony_sdk_function(image, fn); sdk_name != nullptr) {
                fn.name         = sdk_name;
                fn.is_sdk_match = true;
                ++res.total_sdk_matches;
            } else {
                fn.name = format_sub_name(entry);
            }
        } else {
            fn.name = format_sub_name(entry);
        }

        res.total_jump_tables += fn.jump_tables.size();
        res.functions.push_back(std::move(fn));
    }

    // Identify main_pc: prefer symbol named "main", else first non-syscall function called by _start after setup
    if (const auto* main_fn = res.find_function_by_name("main"); main_fn != nullptr) {
        res.main_pc = main_fn->entry_pc;
    } else if (const auto* start_fn = res.find_function(image.entry_pc()); start_fn != nullptr) {
        uint32_t last_user_call = 0u;
        for (const auto& b : start_fn->blocks) {
            for (uint32_t pc = b.start_pc; pc < b.end_pc; pc += 4u) {
                uint32_t w = 0u;
                if (!image.read32(pc, w)) continue;
                const R5900DecodedInsn d = R5900Decoder::decode(w, pc);
                if (d.op == R5900Op::JAL) {
                    const uint32_t tgt = d.jump_target();
                    const auto* callee = res.find_function(tgt);
                    if (callee != nullptr && !callee->is_syscall_stub && !callee->is_sdk_match && tgt != image.entry_pc()) {
                        last_user_call = tgt;
                    }
                }
            }
        }
        res.main_pc = last_user_call;
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.ok = true;
    return res;
}

ElfAnalysisResult ElfAnalyzer::analyze_bytes(const uint8_t* data,
                                             std::size_t size,
                                             const ElfAnalysisOptions& opts)
{
    ElfImage image{};
    std::string err;
    if (!image.load_from_bytes(data, size, err)) {
        ElfAnalysisResult res{};
        res.ok    = false;
        res.error = std::move(err);
        return res;
    }
    return analyze_image(image, opts);
}

ElfAnalysisResult ElfAnalyzer::analyze_file(const std::filesystem::path& elf_path,
                                            const ElfAnalysisOptions& opts)
{
    ElfImage image{};
    std::string err;
    if (!image.load_from_file(elf_path, err)) {
        ElfAnalysisResult res{};
        res.ok    = false;
        res.error = std::move(err);
        return res;
    }
    return analyze_image(image, opts);
}

} // namespace ps2::recomp
