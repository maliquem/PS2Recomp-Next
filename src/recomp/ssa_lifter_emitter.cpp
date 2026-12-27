// src/recomp/ssa_lifter_emitter.cpp
#include "recomp/ssa_lifter_emitter.hpp"

#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ps2::recomp {

namespace {

constexpr char kHexDigits[17] = "0123456789ABCDEF";

// Pre-reserved high-throughput string builder (avoids ostringstream/to_string overhead)
class FastBuf {
public:
    explicit FastBuf(std::size_t initial_cap = 262144u) {
        buf_.reserve(initial_cap);
    }

    void clear() noexcept { buf_.clear(); }
    [[nodiscard]] const std::string& str() const noexcept { return buf_; }
    [[nodiscard]] std::size_t size() const noexcept { return buf_.size(); }

    void ch(char c) { buf_.push_back(c); }

    void s(std::string_view sv) { buf_.append(sv.data(), sv.size()); }

    void sanitized_comment(std::string_view sv) {
        for (char c : sv) {
            if (c == '\r' || c == '\n') {
                buf_.push_back(' ');
            } else {
                buf_.push_back(c);
            }
        }
    }

    void json_escaped(std::string_view sv) {
        for (char c : sv) {
            if (c == '\\') { s("\\\\"); }
            else if (c == '"') { s("\\\""); }
            else if (c == '\n') { s("\\n"); }
            else if (c == '\r') { s("\\r"); }
            else if (c == '\t') { s("\\t"); }
            else if (static_cast<unsigned char>(c) >= 0x20u) { buf_.push_back(c); }
        }
    }

    void u32(uint32_t v) {
        char tmp[12];
        int n = 0;
        do {
            tmp[n++] = static_cast<char>('0' + (v % 10u));
            v /= 10u;
        } while (v != 0u);
        while (n > 0) buf_.push_back(tmp[--n]);
    }

    void u64(uint64_t v) {
        char tmp[24];
        int n = 0;
        do {
            tmp[n++] = static_cast<char>('0' + (v % 10u));
            v /= 10u;
        } while (v != 0u);
        while (n > 0) buf_.push_back(tmp[--n]);
    }

    void i32(int32_t v) {
        if (v < 0) {
            buf_.push_back('-');
            u32(static_cast<uint32_t>(-static_cast<int64_t>(v)));
        } else {
            u32(static_cast<uint32_t>(v));
        }
    }

    void hex8(uint32_t v) {
        char tmp[8];
        for (int i = 7; i >= 0; --i) {
            tmp[i] = kHexDigits[v & 0xFu];
            v >>= 4u;
        }
        buf_.append(tmp, 8u);
    }

    void hex_u32(uint32_t v) {
        s("0x");
        hex8(v);
        ch('u');
    }

    void hex_u64(uint64_t v) {
        s("0x");
        hex8(static_cast<uint32_t>(v >> 32u));
        hex8(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
        s("ULL");
    }

    void fn_sym(uint32_t pc) {
        s("fn_");
        hex8(pc);
    }

    void bb_label(uint32_t pc) {
        s("bb_");
        hex8(pc);
    }

    void dbl2(double v) {
        char tmp[32];
        const int n = std::snprintf(tmp, sizeof(tmp), "%.2f", v);
        if (n > 0) buf_.append(tmp, static_cast<std::size_t>(n));
    }

private:
    std::string buf_{};
};

bool write_file_bytes(const std::filesystem::path& path, const std::string& data, std::string& out_err) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        out_err = "Failed to open output file for writing: " + path.string();
        return false;
    }
    if (!data.empty()) {
        ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    if (!ofs) {
        out_err = "Failed while writing output file: " + path.string();
        return false;
    }
    return true;
}

std::string sanitize_namespace(std::string_view ns) {
    if (ns.empty()) return "ps2_aot";
    std::string out;
    out.reserve(ns.size());
    for (std::size_t i = 0u; i < ns.size(); ++i) {
        const char c = ns[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c == '_') || (i > 0u && c >= '0' && c <= '9') || (c == ':');
        out.push_back(ok ? c : '_');
    }
    if (out.empty() || out[0] == ':') return "ps2_aot";
    return out;
}

struct ConstTracker {
    uint32_t vals[32]{};
    uint32_t known_mask = 1u; // bit 0 ($zero) is always known == 0

    void reset() noexcept {
        known_mask = 1u;
        vals[0]    = 0u;
    }

    [[nodiscard]] bool is_known(uint8_t r) const noexcept {
        return (known_mask & (1u << (r & 31u))) != 0u;
    }

    void set_known(uint8_t r, uint32_t v) noexcept {
        const uint8_t idx = static_cast<uint8_t>(r & 31u);
        if (idx == 0u) return;
        vals[idx] = v;
        known_mask |= (1u << idx);
    }

    void kill_mask(uint32_t mask) noexcept {
        known_mask &= ~mask;
        known_mask |= 1u;
    }

    void step(const R5900DecodedInsn& d) noexcept {
        switch (d.op) {
            case R5900Op::LUI:
                set_known(d.rt, static_cast<uint32_t>(d.imm_u16) << 16u);
                return;
            case R5900Op::ORI:
                if (is_known(d.rs)) set_known(d.rt, vals[d.rs] | static_cast<uint32_t>(d.imm_u16));
                else kill_mask(d.gpr_write_mask);
                return;
            case R5900Op::ADDIU:
            case R5900Op::ADDI:
            case R5900Op::DADDIU:
            case R5900Op::DADDI:
                if (is_known(d.rs)) {
                    set_known(d.rt, vals[d.rs] + static_cast<uint32_t>(static_cast<int32_t>(d.imm_s16)));
                } else {
                    kill_mask(d.gpr_write_mask);
                }
                return;
            case R5900Op::ADDU:
            case R5900Op::ADD:
            case R5900Op::DADDU:
            case R5900Op::DADD:
                if (is_known(d.rs) && is_known(d.rt)) set_known(d.rd, vals[d.rs] + vals[d.rt]);
                else kill_mask(d.gpr_write_mask);
                return;
            case R5900Op::OR:
                if (is_known(d.rs) && is_known(d.rt)) set_known(d.rd, vals[d.rs] | vals[d.rt]);
                else kill_mask(d.gpr_write_mask);
                return;
            case R5900Op::SYSCALL:
            case R5900Op::JAL:
            case R5900Op::JALR:
                reset();
                return;
            default:
                kill_mask(d.gpr_write_mask);
                return;
        }
    }
};

struct FuncEmitCtx {
    const ElfImage&              image;
    const SsaEmitterConfig&      cfg;
    const std::vector<uint32_t>& all_func_entries;
    const RecoveredFunction&     fn;
    FastBuf&                     out;
    SsaEmitResult&               res;

    uint32_t used_gprs     = 0u;
    uint32_t written_gprs  = 0u;
    uint32_t wide_128_gprs = 0u;
    uint32_t scalar_gprs   = 0u;
    bool     needs_sync_in = false;
    bool     uses_rctx     = false;

    std::vector<uint32_t>                         local_blocks{};
    std::unordered_map<uint32_t, std::size_t>     jt_by_jr_pc{};

    [[nodiscard]] bool is_local_block(uint32_t pc) const noexcept {
        return std::binary_search(local_blocks.begin(), local_blocks.end(), pc);
    }

    [[nodiscard]] bool is_known_func(uint32_t pc) const noexcept {
        return std::binary_search(all_func_entries.begin(), all_func_entries.end(), pc);
    }

    [[nodiscard]] bool is_wide(uint8_t r) const noexcept {
        return (wide_128_gprs & (1u << r)) != 0u;
    }

    void emit_read_u64(uint8_t r) {
        if (r == 0u) {
            out.s("0ULL");
        } else if (is_wide(r)) {
            out.s("static_cast<uint64_t>(_mm_cvtsi128_si64(q");
            out.u32(r);
            out.s("))");
        } else {
            out.ch('r');
            out.u32(r);
        }
    }

    void emit_read_u32(uint8_t r) {
        if (r == 0u) {
            out.s("0u");
        } else {
            out.s("static_cast<uint32_t>(");
            emit_read_u64(r);
            out.ch(')');
        }
    }

    void emit_read_s64(uint8_t r) {
        if (r == 0u) {
            out.s("0LL");
        } else {
            out.s("static_cast<int64_t>(");
            emit_read_u64(r);
            out.ch(')');
        }
    }

    void emit_read_128(uint8_t r) {
        if (r == 0u) {
            out.s("_mm_setzero_si128()");
        } else if (is_wide(r)) {
            out.ch('q');
            out.u32(r);
        } else {
            out.s("_mm_cvtsi64_si128(static_cast<long long>(r");
            out.u32(r);
            out.s("))");
        }
    }

    void emit_write_u64_prefix(uint8_t r, const char* ind) {
        out.s(ind);
        if (r == 0u) {
            out.s("(void)(");
        } else if (is_wide(r)) {
            out.ch('q');
            out.u32(r);
            out.s(" = _mm_cvtsi64_si128(static_cast<long long>(");
        } else {
            out.ch('r');
            out.u32(r);
            out.s(" = (");
        }
    }

    void emit_write_u64_suffix(uint8_t r) {
        if (r == 0u) {
            out.s(");\n");
        } else if (is_wide(r)) {
            out.s("));\n");
        } else {
            out.s(");\n");
        }
    }

    void emit_write_128_prefix(uint8_t r, const char* ind) {
        out.s(ind);
        if (r == 0u) {
            out.s("(void)(");
        } else if (is_wide(r)) {
            out.ch('q');
            out.u32(r);
            out.s(" = (");
        } else {
            out.ch('r');
            out.u32(r);
            out.s(" = static_cast<uint64_t>(_mm_cvtsi128_si64(");
        }
    }

    void emit_write_128_suffix(uint8_t r) {
        if (r == 0u) {
            out.s(");\n");
        } else if (is_wide(r)) {
            out.s(");\n");
        } else {
            out.s("));\n");
        }
    }

    void emit_ea_expr(uint8_t rs, int16_t imm_s16, uint32_t align_mask) {
        if (align_mask != 0xFFFFFFFFu) {
            out.ch('(');
        }
        out.ch('(');
        emit_read_u32(rs);
        const uint32_t disp = static_cast<uint32_t>(static_cast<int32_t>(imm_s16));
        if (disp != 0u) {
            out.s(" + ");
            out.hex_u32(disp);
        }
        out.ch(')');
        if (align_mask != 0xFFFFFFFFu) {
            out.s(" & ");
            out.hex_u32(align_mask);
            out.ch(')');
        }
    }

    [[nodiscard]] bool check_static_mmio(const ConstTracker& ct, uint8_t rs, int16_t imm_s16,
                                         uint32_t align_mask, uint32_t& out_ea) const noexcept
    {
        if (!cfg.fold_static_mmio || !ct.is_known(rs)) return false;
        const uint32_t ea = (ct.vals[rs] + static_cast<uint32_t>(static_cast<int32_t>(imm_s16))) & align_mask;
        if (!ps2::ee::MmioBus::is_mmio_guest_addr(ea)) return false;
        out_ea = ea;
        return true;
    }

    void emit_jump_to(uint32_t target, const char* ind) {
        if (is_local_block(target)) {
            out.s(ind);
            out.s("goto ");
            out.bb_label(target);
            out.s(";\n");
        } else if (is_known_func(target)) {
            uses_rctx = true;
            const uint32_t phys = target & ps2::ee::FlatFnTable::kRdramCodeMask;
            const uint32_t page = phys >> 16u;
            const uint32_t slot = (phys >> 2u) & 0x3FFFu;
            out.s(ind);
            out.s("ctx.pc = ");
            out.hex_u32(target);
            out.s("; _sync_out(); if (rctx != nullptr && rctx->fn_l1_pages != nullptr) rctx->fn_l1_pages[");
            out.hex_u32(page);
            out.s("][");
            out.hex_u32(slot);
            out.s("](ctx, runtime_opaque); else ");
            out.fn_sym(target);
            out.s("(ctx, runtime_opaque); return;\n");
        } else {
            uses_rctx = true;
            out.s(ind);
            out.s("ctx.pc = ");
            out.hex_u32(target);
            out.s("; _sync_out(); if (rctx != nullptr && rctx->dispatch_indirect != nullptr) rctx->dispatch_indirect(rctx->user, ");
            out.hex_u32(target);
            out.s(", ctx, runtime_opaque); return;\n");
        }
    }

    void emit_call_to(uint32_t target, const char* ind) {
        if (is_known_func(target)) {
            uses_rctx = true;
            const uint32_t phys = target & ps2::ee::FlatFnTable::kRdramCodeMask;
            const uint32_t page = phys >> 16u;
            const uint32_t slot = (phys >> 2u) & 0x3FFFu;
            out.s(ind);
            out.s("ctx.pc = ");
            out.hex_u32(target);
            out.s("; _sync_out(); if (rctx != nullptr && rctx->fn_l1_pages != nullptr) rctx->fn_l1_pages[");
            out.hex_u32(page);
            out.s("][");
            out.hex_u32(slot);
            out.s("](ctx, runtime_opaque); else ");
            out.fn_sym(target);
            out.s("(ctx, runtime_opaque); _sync_in();\n");
        } else {
            uses_rctx = true;
            out.s(ind);
            out.s("_sync_out(); if (rctx != nullptr && rctx->dispatch_indirect != nullptr) rctx->dispatch_indirect(rctx->user, ");
            out.hex_u32(target);
            out.s(", ctx, runtime_opaque); _sync_in();\n");
        }
    }

    void emit_non_branch_insn(const R5900DecodedInsn& d, ConstTracker& ct, const char* ind) {
        using namespace ps2::ee;
        const uint32_t imm_s32_u = static_cast<uint32_t>(static_cast<int32_t>(d.imm_s16));
        const uint64_t imm_s64_u = static_cast<uint64_t>(static_cast<int64_t>(d.imm_s16));

        switch (d.op) {
            case R5900Op::Invalid:
            case R5900Op::Nop:
            case R5900Op::SYNC:
            case R5900Op::PREF:
            case R5900Op::CACHE:
            case R5900Op::VNOP:
            case R5900Op::VWAITQ:
            case R5900Op::BREAK:
            case R5900Op::TGE: case R5900Op::TGEU: case R5900Op::TLT: case R5900Op::TLTU:
            case R5900Op::TEQ: case R5900Op::TNE:
            case R5900Op::TGEI: case R5900Op::TGEIU: case R5900Op::TLTI: case R5900Op::TLTIU:
            case R5900Op::TEQI: case R5900Op::TNEI:
            case R5900Op::TLBR: case R5900Op::TLBWI: case R5900Op::TLBWR: case R5900Op::TLBP:
                break;

            // ---- 32/64-bit Shifts ----
            case R5900Op::SLL:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sext32_u64("); emit_read_u32(d.rt); out.s(" << "); out.u32(d.sa); out.s("u)");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SRL:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sext32_u64("); emit_read_u32(d.rt); out.s(" >> "); out.u32(d.sa); out.s("u)");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SRA:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sra32("); emit_read_u32(d.rt); out.s(", "); out.u32(d.sa); out.s("u)");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SLLV:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sext32_u64("); emit_read_u32(d.rt); out.s(" << ("); emit_read_u32(d.rs); out.s(" & 31u))");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SRLV:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sext32_u64("); emit_read_u32(d.rt); out.s(" >> ("); emit_read_u32(d.rs); out.s(" & 31u))");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SRAV:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sra32("); emit_read_u32(d.rt); out.s(", "); emit_read_u32(d.rs); out.ch(')');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSLL:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rt); out.s(" << "); out.u32(d.sa); out.ch('u');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSRL:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rt); out.s(" >> "); out.u32(d.sa); out.ch('u');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSRA:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::dsra64("); emit_read_u64(d.rt); out.s(", "); out.u32(d.sa); out.s("u)");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSLL32:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rt); out.s(" << "); out.u32(static_cast<uint32_t>(d.sa) + 32u); out.ch('u');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSRL32:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rt); out.s(" >> "); out.u32(static_cast<uint32_t>(d.sa) + 32u); out.ch('u');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSRA32:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::dsra64("); emit_read_u64(d.rt); out.s(", "); out.u32(static_cast<uint32_t>(d.sa) + 32u); out.s("u)");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSLLV:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rt); out.s(" << ("); emit_read_u32(d.rs); out.s(" & 63u)");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSRLV:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rt); out.s(" >> ("); emit_read_u32(d.rs); out.s(" & 63u)");
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSRAV:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::dsra64("); emit_read_u64(d.rt); out.s(", "); emit_read_u32(d.rs); out.ch(')');
                    emit_write_u64_suffix(d.rd);
                }
                break;

            // ---- Integer ALU ----
            case R5900Op::ADD:
            case R5900Op::ADDU:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sext32_u64("); emit_read_u32(d.rs); out.s(" + "); emit_read_u32(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SUB:
            case R5900Op::SUBU:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::sext32_u64("); emit_read_u32(d.rs); out.s(" - "); emit_read_u32(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DADD:
            case R5900Op::DADDU:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rs); out.s(" + "); emit_read_u64(d.rt);
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::DSUB:
            case R5900Op::DSUBU:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rs); out.s(" - "); emit_read_u64(d.rt);
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::ADDI:
            case R5900Op::ADDIU:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext32_u64("); emit_read_u32(d.rs); out.s(" + "); out.hex_u32(imm_s32_u); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::DADDI:
            case R5900Op::DADDIU:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    emit_read_u64(d.rs); out.s(" + "); out.hex_u64(imm_s64_u);
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::AND:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rs); out.s(" & "); emit_read_u64(d.rt);
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::OR:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rs); out.s(" | "); emit_read_u64(d.rt);
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::XOR:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    emit_read_u64(d.rs); out.s(" ^ "); emit_read_u64(d.rt);
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::NOR:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("~("); emit_read_u64(d.rs); out.s(" | "); emit_read_u64(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::ANDI:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    emit_read_u64(d.rs); out.s(" & "); out.hex_u64(d.imm_u16);
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::ORI:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    emit_read_u64(d.rs); out.s(" | "); out.hex_u64(d.imm_u16);
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::XORI:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    emit_read_u64(d.rs); out.s(" ^ "); out.hex_u64(d.imm_u16);
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::LUI:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.hex_u64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(d.imm_u16) << 16u))));
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::SLT:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    if (d.rs == d.rt) {
                        out.s("0ULL");
                    } else {
                        out.ch('('); emit_read_s64(d.rs); out.s(" < "); emit_read_s64(d.rt); out.s(") ? 1ULL : 0ULL");
                    }
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SLTU:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    if (d.rs == d.rt) {
                        out.s("0ULL");
                    } else {
                        out.ch('('); emit_read_u64(d.rs); out.s(" < "); emit_read_u64(d.rt); out.s(") ? 1ULL : 0ULL");
                    }
                    emit_write_u64_suffix(d.rd);
                }
                break;
            case R5900Op::SLTI:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    if (d.rs == 0u) {
                        out.s(0 < d.imm_s16 ? "1ULL" : "0ULL");
                    } else {
                        out.ch('('); emit_read_s64(d.rs); out.s(" < "); out.i32(d.imm_s16); out.s("LL) ? 1ULL : 0ULL");
                    }
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::SLTIU:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    if (d.rs == 0u) {
                        out.s(0ULL < imm_s64_u ? "1ULL" : "0ULL");
                    } else {
                        out.ch('('); emit_read_u64(d.rs); out.s(" < "); out.hex_u64(imm_s64_u); out.s(") ? 1ULL : 0ULL");
                    }
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::MOVZ:
                if (d.rd != 0u) {
                    if (d.rt == 0u) {
                        emit_write_u64_prefix(d.rd, ind); emit_read_u64(d.rs); emit_write_u64_suffix(d.rd);
                    } else {
                        out.s(ind); out.s("if ("); emit_read_u64(d.rt); out.s(" == 0ULL) {\n");
                        emit_write_u64_prefix(d.rd, ind); emit_read_u64(d.rs); emit_write_u64_suffix(d.rd);
                        out.s(ind); out.s("}\n");
                    }
                }
                break;
            case R5900Op::MOVN:
                if (d.rd != 0u && d.rt != 0u) {
                    out.s(ind); out.s("if ("); emit_read_u64(d.rt); out.s(" != 0ULL) {\n");
                    emit_write_u64_prefix(d.rd, ind); emit_read_u64(d.rs); emit_write_u64_suffix(d.rd);
                    out.s(ind); out.s("}\n");
                }
                break;

            // ---- Loads & Stores (with Static Constant-Base MMIO Folding) ----
            case R5900Op::LB: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext8_u64(static_cast<uint8_t>(ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 1u)))");
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext8_u64(ps2::ee::fastmem_read<uint8_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s("))");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LBU: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("static_cast<uint8_t>(ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 1u))");
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("static_cast<uint64_t>(ps2::ee::fastmem_read<uint8_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s("))");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LH: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~1u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext16_u64(static_cast<uint16_t>(ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 2u)))");
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext16_u64(ps2::ee::fastmem_read<uint16_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~1u); out.s("))");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LHU: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~1u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("static_cast<uint16_t>(ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 2u))");
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("static_cast<uint64_t>(ps2::ee::fastmem_read<uint16_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~1u); out.s("))");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LW: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~3u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext32_u64(static_cast<uint32_t>(ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 4u)))");
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext32_u64(ps2::ee::fastmem_read<uint32_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~3u); out.s("))");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LWU: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~3u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("static_cast<uint32_t>(ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 4u))");
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("static_cast<uint64_t>(ps2::ee::fastmem_read<uint32_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~3u); out.s("))");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LD: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~7u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 8u)");
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::fastmem_read<uint64_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~7u); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LQ: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~15u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_128_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::mmio_read128_safe(rctx, "); out.hex_u32(mmio_ea); out.ch(')');
                    emit_write_128_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_128_prefix(d.rt, ind);
                    out.s("ps2::ee::fastmem_lq(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.ch(')');
                    emit_write_128_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LWL: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::lwl_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u32(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::lwl(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u32(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LWR: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::lwr_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u32(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::lwr(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u32(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LDL: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::ldl_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u64(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::ldl(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u64(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::LDR: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::ldr_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u64(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                } else if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::ldr(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u64(d.rt); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                }
                break;
            }
            case R5900Op::SB: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::mmio_write_safe(rctx, "); out.hex_u32(mmio_ea);
                    out.s(", static_cast<uint8_t>("); emit_read_u32(d.rt); out.s("), 1u);\n");
                } else {
                    out.s(ind); out.s("ps2::ee::fastmem_write<uint8_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", static_cast<uint8_t>("); emit_read_u32(d.rt); out.s("));\n");
                }
                break;
            }
            case R5900Op::SH: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~1u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::mmio_write_safe(rctx, "); out.hex_u32(mmio_ea);
                    out.s(", static_cast<uint16_t>("); emit_read_u32(d.rt); out.s("), 2u);\n");
                } else {
                    out.s(ind); out.s("ps2::ee::fastmem_write<uint16_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~1u); out.s(", static_cast<uint16_t>("); emit_read_u32(d.rt); out.s("));\n");
                }
                break;
            }
            case R5900Op::SW: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~3u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::mmio_write_safe(rctx, "); out.hex_u32(mmio_ea);
                    out.s(", "); emit_read_u32(d.rt); out.s(", 4u);\n");
                } else {
                    out.s(ind); out.s("ps2::ee::fastmem_write<uint32_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~3u); out.s(", "); emit_read_u32(d.rt); out.s(");\n");
                }
                break;
            }
            case R5900Op::SD: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~7u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::mmio_write_safe(rctx, "); out.hex_u32(mmio_ea);
                    out.s(", "); emit_read_u64(d.rt); out.s(", 8u);\n");
                } else {
                    out.s(ind); out.s("ps2::ee::fastmem_write<uint64_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~7u); out.s(", "); emit_read_u64(d.rt); out.s(");\n");
                }
                break;
            }
            case R5900Op::SQ: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~15u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::mmio_write128_safe(rctx, "); out.hex_u32(mmio_ea);
                    out.s(", "); emit_read_128(d.rt); out.s(");\n");
                } else {
                    out.s(ind); out.s("ps2::ee::fastmem_sq(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_128(d.rt); out.s(");\n");
                }
                break;
            }
            case R5900Op::SWL: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::swl_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u32(d.rt); out.s(");\n");
                } else {
                    out.s(ind); out.s("ps2::ee::aot::swl(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u32(d.rt); out.s(");\n");
                }
                break;
            }
            case R5900Op::SWR: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::swr_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u32(d.rt); out.s(");\n");
                } else {
                    out.s(ind); out.s("ps2::ee::aot::swr(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u32(d.rt); out.s(");\n");
                }
                break;
            }
            case R5900Op::SDL: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::sdl_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u64(d.rt); out.s(");\n");
                } else {
                    out.s(ind); out.s("ps2::ee::aot::sdl(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u64(d.rt); out.s(");\n");
                }
                break;
            }
            case R5900Op::SDR: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, 0xFFFFFFFFu, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::sdr_mmio(rctx, "); out.hex_u32(mmio_ea); out.s(", "); emit_read_u64(d.rt); out.s(");\n");
                } else {
                    out.s(ind); out.s("ps2::ee::aot::sdr(ctx.fastmem_base, "); emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", "); emit_read_u64(d.rt); out.s(");\n");
                }
                break;
            }

            // ---- SYSCALL ----
            case R5900Op::SYSCALL:
                uses_rctx = true;
                out.s(ind); out.s("_sync_out(); if (rctx != nullptr && rctx->dispatch_syscall != nullptr) rctx->dispatch_syscall(rctx->user, ctx); _sync_in();\n");
                break;

            // ---- Dual-Pipeline Multiply/Divide & SA ----
            case R5900Op::MULT:   emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::mult_p0(ctx, ");  emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::MULTU:  emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::multu_p0(ctx, "); emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::MULT1:  emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::mult_p1(ctx, ");  emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::MULTU1: emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::multu_p1(ctx, "); emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::MADD:   emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::madd_p0(ctx, ");  emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::MADDU:  emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::maddu_p0(ctx, "); emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::MADD1:  emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::madd_p1(ctx, ");  emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::MADDU1: emit_write_u64_prefix(d.rd, ind); out.s("ps2::ee::aot::maddu_p1(ctx, "); emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.ch(')'); emit_write_u64_suffix(d.rd); break;
            case R5900Op::DIV:    out.s(ind); out.s("ps2::ee::aot::div_p0(ctx, ");  emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.s(");\n"); break;
            case R5900Op::DIV1:   out.s(ind); out.s("ps2::ee::aot::div_p1(ctx, ");  emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.s(");\n"); break;
            case R5900Op::DIVU:   out.s(ind); out.s("ps2::ee::aot::divu_p0(ctx, "); emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.s(");\n"); break;
            case R5900Op::DIVU1:  out.s(ind); out.s("ps2::ee::aot::divu_p1(ctx, "); emit_read_u32(d.rs); out.s(", "); emit_read_u32(d.rt); out.s(");\n"); break;
            case R5900Op::MFHI:   if (d.rd != 0u) { emit_write_u64_prefix(d.rd, ind); out.s("ctx.hi[0]"); emit_write_u64_suffix(d.rd); } break;
            case R5900Op::MTHI:   out.s(ind); out.s("ctx.hi[0] = "); emit_read_u64(d.rs); out.s(";\n"); break;
            case R5900Op::MFLO:   if (d.rd != 0u) { emit_write_u64_prefix(d.rd, ind); out.s("ctx.lo[0]"); emit_write_u64_suffix(d.rd); } break;
            case R5900Op::MTLO:   out.s(ind); out.s("ctx.lo[0] = "); emit_read_u64(d.rs); out.s(";\n"); break;
            case R5900Op::MFHI1:  if (d.rd != 0u) { emit_write_u64_prefix(d.rd, ind); out.s("ctx.hi[1]"); emit_write_u64_suffix(d.rd); } break;
            case R5900Op::MTHI1:  out.s(ind); out.s("ctx.hi[1] = "); emit_read_u64(d.rs); out.s(";\n"); break;
            case R5900Op::MFLO1:  if (d.rd != 0u) { emit_write_u64_prefix(d.rd, ind); out.s("ctx.lo[1]"); emit_write_u64_suffix(d.rd); } break;
            case R5900Op::MTLO1:  out.s(ind); out.s("ctx.lo[1] = "); emit_read_u64(d.rs); out.s(";\n"); break;
            case R5900Op::MFSA:   if (d.rd != 0u) { emit_write_u64_prefix(d.rd, ind); out.s("static_cast<uint64_t>(ctx.sa)"); emit_write_u64_suffix(d.rd); } break;
            case R5900Op::MTSA:   out.s(ind); out.s("ctx.sa = "); emit_read_u32(d.rs); out.s(" & 0x7Fu;\n"); break;
            case R5900Op::MTSAB:  out.s(ind); out.s("ps2::ee::aot::mtsab(ctx, "); emit_read_u32(d.rs); out.s(", "); out.u32(d.imm_u16); out.s("u);\n"); break;
            case R5900Op::MTSAH:  out.s(ind); out.s("ps2::ee::aot::mtsah(ctx, "); emit_read_u32(d.rs); out.s(", "); out.u32(d.imm_u16); out.s("u);\n"); break;
            case R5900Op::PLZCW:
                if (d.rd != 0u) {
                    emit_write_u64_prefix(d.rd, ind);
                    out.s("ps2::ee::aot::plzcw("); emit_read_u64(d.rs); out.ch(')');
                    emit_write_u64_suffix(d.rd);
                }
                break;

            // ---- 128-bit MMI0..3 SIMD ----
            #define EMIT_MMI_BIN(OP_ENUM, FN_NAME) \
                case R5900Op::OP_ENUM: \
                    if (d.rd != 0u) { \
                        emit_write_128_prefix(d.rd, ind); \
                        out.s("ps2::ee::aot::" #FN_NAME "("); emit_read_128(d.rs); out.s(", "); emit_read_128(d.rt); out.ch(')'); \
                        emit_write_128_suffix(d.rd); \
                    } \
                    break
            #define EMIT_MMI_UN_RT(OP_ENUM, FN_NAME) \
                case R5900Op::OP_ENUM: \
                    if (d.rd != 0u) { \
                        emit_write_128_prefix(d.rd, ind); \
                        out.s("ps2::ee::aot::" #FN_NAME "("); emit_read_128(d.rt); out.ch(')'); \
                        emit_write_128_suffix(d.rd); \
                    } \
                    break
            #define EMIT_MMI_CTX_BIN(OP_ENUM, FN_NAME) \
                case R5900Op::OP_ENUM: \
                    emit_write_128_prefix(d.rd, ind); \
                    out.s("ps2::ee::aot::" #FN_NAME "(ctx, "); emit_read_128(d.rs); out.s(", "); emit_read_128(d.rt); out.ch(')'); \
                    emit_write_128_suffix(d.rd); \
                    break

            EMIT_MMI_BIN(PADDB, paddb);   EMIT_MMI_BIN(PADDH, paddh);   EMIT_MMI_BIN(PADDW, paddw);
            EMIT_MMI_BIN(PSUBB, psubb);   EMIT_MMI_BIN(PSUBH, psubh);   EMIT_MMI_BIN(PSUBW, psubw);
            EMIT_MMI_BIN(PADDSB, paddsb); EMIT_MMI_BIN(PADDSH, paddsh); EMIT_MMI_BIN(PADDSW, paddsw);
            EMIT_MMI_BIN(PSUBSB, psubsb); EMIT_MMI_BIN(PSUBSH, psubsh); EMIT_MMI_BIN(PSUBSW, psubsw);
            EMIT_MMI_BIN(PADDUB, paddub); EMIT_MMI_BIN(PADDUH, padduh); EMIT_MMI_BIN(PADDUW, padduw);
            EMIT_MMI_BIN(PSUBUB, psubub); EMIT_MMI_BIN(PSUBUH, psubuh); EMIT_MMI_BIN(PSUBUW, psubuw);
            EMIT_MMI_BIN(PMAXH, pmaxh);   EMIT_MMI_BIN(PMAXW, pmaxw);
            EMIT_MMI_BIN(PMINH, pminh);   EMIT_MMI_BIN(PMINW, pminw);
            EMIT_MMI_UN_RT(PABSH, pabsh); EMIT_MMI_UN_RT(PABSW, pabsw);
            EMIT_MMI_BIN(PADSBH, padsbh);
            EMIT_MMI_BIN(PCEQB, pceqb);   EMIT_MMI_BIN(PCEQH, pceqh);   EMIT_MMI_BIN(PCEQW, pceqw);
            EMIT_MMI_BIN(PCGTB, pcgtb);   EMIT_MMI_BIN(PCGTH, pcgth);   EMIT_MMI_BIN(PCGTW, pcgtw);
            EMIT_MMI_BIN(PEXTLB, pextlb); EMIT_MMI_BIN(PEXTLH, pextlh); EMIT_MMI_BIN(PEXTLW, pextlw);
            EMIT_MMI_BIN(PEXTUB, pextub); EMIT_MMI_BIN(PEXTUH, pextuh); EMIT_MMI_BIN(PEXTUW, pextuw);
            EMIT_MMI_BIN(PPACB, ppacb);   EMIT_MMI_BIN(PPACH, ppach);   EMIT_MMI_BIN(PPACW, ppacw);
            EMIT_MMI_UN_RT(PPAC5, ppac5); EMIT_MMI_UN_RT(PEXT5, pext5);
            EMIT_MMI_BIN(PINTH, pinth);   EMIT_MMI_BIN(PINTEH, pinteh);
            EMIT_MMI_UN_RT(PEXEH, pexeh); EMIT_MMI_UN_RT(PEXEW, pexew);
            EMIT_MMI_UN_RT(PEXCH, pexch); EMIT_MMI_UN_RT(PEXCW, pexcw);
            EMIT_MMI_UN_RT(PREVH, prevh); EMIT_MMI_UN_RT(PROT3W, prot3w);
            EMIT_MMI_BIN(PCPYLD, pcpyld); EMIT_MMI_BIN(PCPYUD, pcpyud); EMIT_MMI_UN_RT(PCPYH, pcpyh);
            EMIT_MMI_BIN(PAND, pand);     EMIT_MMI_BIN(POR, por);
            EMIT_MMI_BIN(PXOR, pxor);     EMIT_MMI_BIN(PNOR, pnor);
            EMIT_MMI_BIN(PSLLVW, psllvw); EMIT_MMI_BIN(PSRLVW, psrlvw); EMIT_MMI_BIN(PSRAVW, psravw);

            EMIT_MMI_CTX_BIN(PMULTW, pmultw);   EMIT_MMI_CTX_BIN(PMULTUW, pmultuw);
            EMIT_MMI_CTX_BIN(PMADDW, pmaddw);   EMIT_MMI_CTX_BIN(PMADDUW, pmadduw);
            EMIT_MMI_CTX_BIN(PMSUBW, pmsubw);
            EMIT_MMI_CTX_BIN(PMULTH, pmulth);   EMIT_MMI_CTX_BIN(PMADDH, pmaddh);
            EMIT_MMI_CTX_BIN(PMSUBH, pmsubh);   EMIT_MMI_CTX_BIN(PHMADH, phmadh);
            EMIT_MMI_CTX_BIN(PHMSBH, phmsbh);
            EMIT_MMI_CTX_BIN(QFSRV, qfsrv);

            #undef EMIT_MMI_BIN
            #undef EMIT_MMI_UN_RT
            #undef EMIT_MMI_CTX_BIN

            case R5900Op::PSLLH: if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::psllh<"); out.u32(d.sa & 0xFu); out.s(">("); emit_read_128(d.rt); out.ch(')'); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PSRLH: if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::psrlh<"); out.u32(d.sa & 0xFu); out.s(">("); emit_read_128(d.rt); out.ch(')'); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PSRAH: if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::psrah<"); out.u32(d.sa & 0xFu); out.s(">("); emit_read_128(d.rt); out.ch(')'); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PSLLW: if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::psllw<"); out.u32(d.sa & 0x1Fu); out.s(">("); emit_read_128(d.rt); out.ch(')'); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PSRLW: if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::psrlw<"); out.u32(d.sa & 0x1Fu); out.s(">("); emit_read_128(d.rt); out.ch(')'); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PSRAW: if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::psraw<"); out.u32(d.sa & 0x1Fu); out.s(">("); emit_read_128(d.rt); out.ch(')'); emit_write_128_suffix(d.rd); } break;

            case R5900Op::PDIVW:  out.s(ind); out.s("ps2::ee::aot::pdivw(ctx, ");  emit_read_128(d.rs); out.s(", "); emit_read_128(d.rt); out.s(");\n"); break;
            case R5900Op::PDIVUW: out.s(ind); out.s("ps2::ee::aot::pdivuw(ctx, "); emit_read_128(d.rs); out.s(", "); emit_read_128(d.rt); out.s(");\n"); break;
            case R5900Op::PDIVBW: out.s(ind); out.s("ps2::ee::aot::pdivbw(ctx, "); emit_read_128(d.rs); out.s(", "); emit_read_u32(d.rt); out.s(");\n"); break;
            case R5900Op::PMFHI:  if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::pmfhi(ctx)"); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PMFLO:  if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::pmflo(ctx)"); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PMTHI:  out.s(ind); out.s("ps2::ee::aot::pmthi(ctx, "); emit_read_128(d.rs); out.s(");\n"); break;
            case R5900Op::PMTLO:  out.s(ind); out.s("ps2::ee::aot::pmtlo(ctx, "); emit_read_128(d.rs); out.s(");\n"); break;
            case R5900Op::PMFHL:  if (d.rd != 0u) { emit_write_128_prefix(d.rd, ind); out.s("ps2::ee::aot::pmfhl(ctx, "); out.u32(d.sa); out.s("u)"); emit_write_128_suffix(d.rd); } break;
            case R5900Op::PMTHL:  out.s(ind); out.s("ps2::ee::aot::pmthl(ctx, "); emit_read_128(d.rs); out.s(");\n"); break;

            // ---- COP0 ----
            case R5900Op::MFC0:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::cop0_mfc0(ctx, "); out.u32(d.rd); out.s("u)");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::MTC0:
                out.s(ind); out.s("ps2::ee::aot::cop0_mtc0(ctx, "); out.u32(d.rd); out.s("u, "); emit_read_u32(d.rt); out.s(");\n");
                break;
            case R5900Op::EI:
                uses_rctx = true;
                out.s(ind); out.s("ctx.cop0_status |= 0x00010000u; if (rctx != nullptr && rctx->set_interrupts_enabled != nullptr) rctx->set_interrupts_enabled(rctx->user, true);\n");
                break;
            case R5900Op::DI:
                uses_rctx = true;
                out.s(ind); out.s("ctx.cop0_status &= ~0x00010000u; if (rctx != nullptr && rctx->set_interrupts_enabled != nullptr) rctx->set_interrupts_enabled(rctx->user, false);\n");
                break;

            // ---- COP1 (Non-IEEE 754 FPU) ----
            case R5900Op::LWC1: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~3u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ctx.fpr["); out.u32(d.rt); out.s("] = std::bit_cast<float>(static_cast<uint32_t>(ps2::ee::aot::mmio_read_safe(rctx, ");
                    out.hex_u32(mmio_ea); out.s(", 4u)));\n");
                } else {
                    out.s(ind); out.s("ctx.fpr["); out.u32(d.rt); out.s("] = std::bit_cast<float>(ps2::ee::fastmem_read<uint32_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~3u); out.s("));\n");
                }
                break;
            }
            case R5900Op::SWC1: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~3u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::mmio_write_safe(rctx, "); out.hex_u32(mmio_ea);
                    out.s(", std::bit_cast<uint32_t>(ctx.fpr["); out.u32(d.rt); out.s("]), 4u);\n");
                } else {
                    out.s(ind); out.s("ps2::ee::fastmem_write<uint32_t>(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, ~3u); out.s(", std::bit_cast<uint32_t>(ctx.fpr["); out.u32(d.rt); out.s("]));\n");
                }
                break;
            }
            case R5900Op::MFC1:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext32_u64(std::bit_cast<uint32_t>(ctx.fpr["); out.u32(d.rd); out.s("]))");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::MTC1:
                out.s(ind); out.s("ctx.fpr["); out.u32(d.rd); out.s("] = std::bit_cast<float>("); emit_read_u32(d.rt); out.s(");\n");
                break;
            case R5900Op::CFC1:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::sext32_u64("); out.s(d.rd == 0u ? "ctx.fcr0" : "ctx.fcr31"); out.ch(')');
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::CTC1:
                if (d.rd == 31u) {
                    out.s(ind); out.s("ctx.fcr31 = "); emit_read_u32(d.rt); out.s(";\n");
                }
                break;
            case R5900Op::ADD_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_add(ctx.fpr[");   out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::SUB_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_sub(ctx.fpr[");   out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::MUL_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_mul(ctx.fpr[");   out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::DIV_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_div(ctx.fpr[");   out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::SQRT_S:  out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_sqrt(ctx.fpr[");  out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::RSQRT_S: out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_rsqrt(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::ABS_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_abs(ctx.fpr[");   out.u32(d.rd); out.s("]);\n"); break;
            case R5900Op::MOV_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ctx.fpr["); out.u32(d.rd); out.s("];\n"); break;
            case R5900Op::NEG_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_neg(ctx.fpr[");   out.u32(d.rd); out.s("]);\n"); break;
            case R5900Op::ADDA_S:  out.s(ind); out.s("ctx.fpu_acc = ps2::ee::aot::fpu_add(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::SUBA_S:  out.s(ind); out.s("ctx.fpu_acc = ps2::ee::aot::fpu_sub(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::MULA_S:  out.s(ind); out.s("ctx.fpu_acc = ps2::ee::aot::fpu_mul(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::MADD_S:  out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_add(ctx.fpu_acc, ps2::ee::aot::fpu_mul(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]));\n"); break;
            case R5900Op::MSUB_S:  out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_sub(ctx.fpu_acc, ps2::ee::aot::fpu_mul(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]));\n"); break;
            case R5900Op::MADDA_S: out.s(ind); out.s("ctx.fpu_acc = ps2::ee::aot::fpu_add(ctx.fpu_acc, ps2::ee::aot::fpu_mul(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]));\n"); break;
            case R5900Op::MSUBA_S: out.s(ind); out.s("ctx.fpu_acc = ps2::ee::aot::fpu_sub(ctx.fpu_acc, ps2::ee::aot::fpu_mul(ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]));\n"); break;
            case R5900Op::MAX_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_max(ctx.fpr[");   out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::MIN_S:   out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_min(ctx.fpr[");   out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::CVT_S_W: out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_cvt_s_w(ctx.fpr["); out.u32(d.rd); out.s("]);\n"); break;
            case R5900Op::CVT_W_S: out.s(ind); out.s("ctx.fpr["); out.u32(d.sa); out.s("] = ps2::ee::aot::fpu_cvt_w_s(ctx.fpr["); out.u32(d.rd); out.s("]);\n"); break;
            case R5900Op::C_F_S:   out.s(ind); out.s("ctx.fcr31 &= ~0x00800000u;\n"); break;
            case R5900Op::C_EQ_S:  out.s(ind); out.s("ps2::ee::aot::fpu_c_eq(ctx, ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::C_LT_S:  out.s(ind); out.s("ps2::ee::aot::fpu_c_lt(ctx, ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;
            case R5900Op::C_LE_S:  out.s(ind); out.s("ps2::ee::aot::fpu_c_le(ctx, ctx.fpr["); out.u32(d.rd); out.s("], ctx.fpr["); out.u32(d.rt); out.s("]);\n"); break;

            // ---- COP2 (VU0 Macro Mode) ----
            case R5900Op::LQC2: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~15u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind);
                    if (d.rt != 0u) { out.s("ctx.vu0_vf["); out.u32(d.rt); out.s("] = _mm_castsi128_ps("); }
                    else            { out.s("(void)("); }
                    out.s("ps2::ee::aot::mmio_read128_safe(rctx, "); out.hex_u32(mmio_ea); out.s("));\n");
                } else if (d.rt != 0u) {
                    out.s(ind); out.s("ctx.vu0_vf["); out.u32(d.rt); out.s("] = _mm_castsi128_ps(ps2::ee::fastmem_lq(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s("));\n");
                }
                break;
            }
            case R5900Op::SQC2: {
                uint32_t mmio_ea = 0u;
                if (check_static_mmio(ct, d.rs, d.imm_s16, ~15u, mmio_ea)) {
                    ++res.folded_mmio_ops; uses_rctx = true;
                    out.s(ind); out.s("ps2::ee::aot::mmio_write128_safe(rctx, "); out.hex_u32(mmio_ea);
                    out.s(", _mm_castps_si128(ctx.vu0_vf["); out.u32(d.rt); out.s("]));\n");
                } else {
                    out.s(ind); out.s("ps2::ee::fastmem_sq(ctx.fastmem_base, ");
                    emit_ea_expr(d.rs, d.imm_s16, 0xFFFFFFFFu); out.s(", _mm_castps_si128(ctx.vu0_vf["); out.u32(d.rt); out.s("]));\n");
                }
                break;
            }
            case R5900Op::QMFC2:
                if (d.rt != 0u) {
                    emit_write_128_prefix(d.rt, ind);
                    out.s("_mm_castps_si128(ctx.vu0_vf["); out.u32(d.rd); out.s("])");
                    emit_write_128_suffix(d.rt);
                }
                break;
            case R5900Op::QMTC2:
                if (d.rd != 0u) {
                    out.s(ind); out.s("ctx.vu0_vf["); out.u32(d.rd); out.s("] = _mm_castsi128_ps("); emit_read_128(d.rt); out.s(");\n");
                }
                break;
            case R5900Op::CFC2:
                if (d.rt != 0u) {
                    emit_write_u64_prefix(d.rt, ind);
                    out.s("ps2::ee::aot::vu0_cfc2(ctx, "); out.u32(d.rd); out.s("u)");
                    emit_write_u64_suffix(d.rt);
                }
                break;
            case R5900Op::CTC2:
                out.s(ind); out.s("ps2::ee::aot::vu0_ctc2(ctx, "); out.u32(d.rd); out.s("u, "); emit_read_u32(d.rt); out.s(");\n");
                break;

            #define EMIT_VU0_VF_OP(FN_NAME, FT_EXPR) \
                out.s(ind); out.s("ps2::ee::aot::" #FN_NAME "<"); out.u32(d.vu_dest_mask & 0xFu); \
                out.s("u>(ctx, "); out.u32(d.sa); out.s("u, "); out.u32(d.rd); out.s("u, "); \
                FT_EXPR; out.s(");\n")
            #define EMIT_VU0_ACC_OP(FN_NAME, FT_EXPR) \
                out.s(ind); out.s("ps2::ee::aot::" #FN_NAME "<"); out.u32(d.vu_dest_mask & 0xFu); \
                out.s("u>(ctx, "); out.u32(d.rd); out.s("u, "); \
                FT_EXPR; out.s(");\n")

            #define FT_VEC   do { out.s("ctx.vu0_vf["); out.u32(d.rt); out.ch(']'); } while (0)
            #define FT_BCAST do { out.s("ps2::ee::aot::vu0_bcast<"); out.u32(d.bc & 3u); out.s("u>(ctx.vu0_vf["); out.u32(d.rt); out.s("])"); } while (0)
            #define FT_Q     do { out.s("_mm_set1_ps(ctx.vu0_q)"); } while (0)
            #define FT_I     do { out.s("_mm_set1_ps(ctx.vu0_i)"); } while (0)

            case R5900Op::VADD:     EMIT_VU0_VF_OP(vu0_add,  FT_VEC);   break;
            case R5900Op::VADD_BC:  EMIT_VU0_VF_OP(vu0_add,  FT_BCAST); break;
            case R5900Op::VADDq:    EMIT_VU0_VF_OP(vu0_add,  FT_Q);     break;
            case R5900Op::VADDi:    EMIT_VU0_VF_OP(vu0_add,  FT_I);     break;
            case R5900Op::VSUB:     EMIT_VU0_VF_OP(vu0_sub,  FT_VEC);   break;
            case R5900Op::VSUB_BC:  EMIT_VU0_VF_OP(vu0_sub,  FT_BCAST); break;
            case R5900Op::VSUBq:    EMIT_VU0_VF_OP(vu0_sub,  FT_Q);     break;
            case R5900Op::VSUBi:    EMIT_VU0_VF_OP(vu0_sub,  FT_I);     break;
            case R5900Op::VMUL:     EMIT_VU0_VF_OP(vu0_mul,  FT_VEC);   break;
            case R5900Op::VMUL_BC:  EMIT_VU0_VF_OP(vu0_mul,  FT_BCAST); break;
            case R5900Op::VMULq:    EMIT_VU0_VF_OP(vu0_mul,  FT_Q);     break;
            case R5900Op::VMULi:    EMIT_VU0_VF_OP(vu0_mul,  FT_I);     break;
            case R5900Op::VMADD:    EMIT_VU0_VF_OP(vu0_madd, FT_VEC);   break;
            case R5900Op::VMADD_BC: EMIT_VU0_VF_OP(vu0_madd, FT_BCAST); break;
            case R5900Op::VMADDq:   EMIT_VU0_VF_OP(vu0_madd, FT_Q);     break;
            case R5900Op::VMADDi:   EMIT_VU0_VF_OP(vu0_madd, FT_I);     break;
            case R5900Op::VMSUB:    EMIT_VU0_VF_OP(vu0_msub, FT_VEC);   break;
            case R5900Op::VMSUB_BC: EMIT_VU0_VF_OP(vu0_msub, FT_BCAST); break;
            case R5900Op::VMSUBq:   EMIT_VU0_VF_OP(vu0_msub, FT_Q);     break;
            case R5900Op::VMSUBi:   EMIT_VU0_VF_OP(vu0_msub, FT_I);     break;
            case R5900Op::VMAX:     EMIT_VU0_VF_OP(vu0_max,  FT_VEC);   break;
            case R5900Op::VMAX_BC:  EMIT_VU0_VF_OP(vu0_max,  FT_BCAST); break;
            case R5900Op::VMAXi:    EMIT_VU0_VF_OP(vu0_max,  FT_I);     break;
            case R5900Op::VMINI:    EMIT_VU0_VF_OP(vu0_mini, FT_VEC);   break;
            case R5900Op::VMINI_BC: EMIT_VU0_VF_OP(vu0_mini, FT_BCAST); break;
            case R5900Op::VMINIi:   EMIT_VU0_VF_OP(vu0_mini, FT_I);     break;

            case R5900Op::VADDA:     EMIT_VU0_ACC_OP(vu0_vadda,  FT_VEC);   break;
            case R5900Op::VADDA_BC:  EMIT_VU0_ACC_OP(vu0_vadda,  FT_BCAST); break;
            case R5900Op::VADDAq:    EMIT_VU0_ACC_OP(vu0_vadda,  FT_Q);     break;
            case R5900Op::VADDAi:    EMIT_VU0_ACC_OP(vu0_vadda,  FT_I);     break;
            case R5900Op::VSUBA:     EMIT_VU0_ACC_OP(vu0_vsuba,  FT_VEC);   break;
            case R5900Op::VSUBA_BC:  EMIT_VU0_ACC_OP(vu0_vsuba,  FT_BCAST); break;
            case R5900Op::VSUBAq:    EMIT_VU0_ACC_OP(vu0_vsuba,  FT_Q);     break;
            case R5900Op::VSUBAi:    EMIT_VU0_ACC_OP(vu0_vsuba,  FT_I);     break;
            case R5900Op::VMULA:     EMIT_VU0_ACC_OP(vu0_vmula,  FT_VEC);   break;
            case R5900Op::VMULA_BC:  EMIT_VU0_ACC_OP(vu0_vmula,  FT_BCAST); break;
            case R5900Op::VMULAq:    EMIT_VU0_ACC_OP(vu0_vmula,  FT_Q);     break;
            case R5900Op::VMULAi:    EMIT_VU0_ACC_OP(vu0_vmula,  FT_I);     break;
            case R5900Op::VMADDA:    EMIT_VU0_ACC_OP(vu0_vmadda, FT_VEC);   break;
            case R5900Op::VMADDA_BC: EMIT_VU0_ACC_OP(vu0_vmadda, FT_BCAST); break;
            case R5900Op::VMADDAq:   EMIT_VU0_ACC_OP(vu0_vmadda, FT_Q);     break;
            case R5900Op::VMADDAi:   EMIT_VU0_ACC_OP(vu0_vmadda, FT_I);     break;
            case R5900Op::VMSUBA:    EMIT_VU0_ACC_OP(vu0_vmsuba, FT_VEC);   break;
            case R5900Op::VMSUBA_BC: EMIT_VU0_ACC_OP(vu0_vmsuba, FT_BCAST); break;
            case R5900Op::VMSUBAq:   EMIT_VU0_ACC_OP(vu0_vmsuba, FT_Q);     break;
            case R5900Op::VMSUBAi:   EMIT_VU0_ACC_OP(vu0_vmsuba, FT_I);     break;

            #undef EMIT_VU0_VF_OP
            #undef EMIT_VU0_ACC_OP
            #undef FT_VEC
            #undef FT_BCAST
            #undef FT_Q
            #undef FT_I

            case R5900Op::VOPMULA: out.s(ind); out.s("ps2::ee::aot::vu0_opmula(ctx, "); out.u32(d.rd); out.s("u, "); out.u32(d.rt); out.s("u);\n"); break;
            case R5900Op::VOPMSUB: out.s(ind); out.s("ps2::ee::aot::vu0_opmsub(ctx, "); out.u32(d.sa); out.s("u, "); out.u32(d.rd); out.s("u, "); out.u32(d.rt); out.s("u);\n"); break;

            #define EMIT_VU0_UNARY(OP_ENUM, FN_NAME) \
                case R5900Op::OP_ENUM: \
                    out.s(ind); out.s("ps2::ee::aot::" #FN_NAME "<"); out.u32(d.vu_dest_mask & 0xFu); \
                    out.s("u>(ctx, "); out.u32(d.rt); out.s("u, "); out.u32(d.rd); out.s("u);\n"); \
                    break

            EMIT_VU0_UNARY(VABS,    vu0_abs);
            EMIT_VU0_UNARY(VFTOI0,  vu0_ftoi0);
            EMIT_VU0_UNARY(VFTOI4,  vu0_ftoi4);
            EMIT_VU0_UNARY(VFTOI12, vu0_ftoi12);
            EMIT_VU0_UNARY(VFTOI15, vu0_ftoi15);
            EMIT_VU0_UNARY(VITOF0,  vu0_itof0);
            EMIT_VU0_UNARY(VITOF4,  vu0_itof4);
            EMIT_VU0_UNARY(VITOF12, vu0_itof12);
            EMIT_VU0_UNARY(VITOF15, vu0_itof15);
            EMIT_VU0_UNARY(VMOVE,   vu0_move);
            EMIT_VU0_UNARY(VMR32,   vu0_mr32);
            EMIT_VU0_UNARY(VLQI,    vu0_lqi);
            EMIT_VU0_UNARY(VLQD,    vu0_lqd);
            EMIT_VU0_UNARY(VMFIR,   vu0_mfir);
            EMIT_VU0_UNARY(VILWR,   vu0_ilwr);
            EMIT_VU0_UNARY(VISWR,   vu0_iswr);
            #undef EMIT_VU0_UNARY

            case R5900Op::VSQI:
                out.s(ind); out.s("ps2::ee::aot::vu0_sqi<"); out.u32(d.vu_dest_mask & 0xFu);
                out.s("u>(ctx, "); out.u32(d.rd); out.s("u, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VSQD:
                out.s(ind); out.s("ps2::ee::aot::vu0_sqd<"); out.u32(d.vu_dest_mask & 0xFu);
                out.s("u>(ctx, "); out.u32(d.rd); out.s("u, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VCLIPw:
                out.s(ind); out.s("ps2::ee::aot::vu0_clipw(ctx, "); out.u32(d.rd); out.s("u, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VDIV:
                out.s(ind); out.s("ps2::ee::aot::vu0_div<"); out.u32((d.raw >> 21u) & 3u); out.s("u, ");
                out.u32((d.raw >> 23u) & 3u); out.s("u>(ctx, "); out.u32(d.rd); out.s("u, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VSQRT:
                out.s(ind); out.s("ps2::ee::aot::vu0_sqrt<"); out.u32((d.raw >> 23u) & 3u);
                out.s("u>(ctx, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VRSQRT:
                out.s(ind); out.s("ps2::ee::aot::vu0_rsqrt<"); out.u32((d.raw >> 21u) & 3u); out.s("u, ");
                out.u32((d.raw >> 23u) & 3u); out.s("u>(ctx, "); out.u32(d.rd); out.s("u, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VIADD:
                if ((d.sa & 0xFu) != 0u) {
                    out.s(ind); out.s("ctx.vu0_vi["); out.u32(d.sa & 0xFu); out.s("] = static_cast<uint16_t>(ctx.vu0_vi[");
                    out.u32(d.rd & 0xFu); out.s("] + ctx.vu0_vi["); out.u32(d.rt & 0xFu); out.s("]);\n");
                }
                break;
            case R5900Op::VISUB:
                if ((d.sa & 0xFu) != 0u) {
                    out.s(ind); out.s("ctx.vu0_vi["); out.u32(d.sa & 0xFu); out.s("] = static_cast<uint16_t>(ctx.vu0_vi[");
                    out.u32(d.rd & 0xFu); out.s("] - ctx.vu0_vi["); out.u32(d.rt & 0xFu); out.s("]);\n");
                }
                break;
            case R5900Op::VIADDI:
                if ((d.rt & 0xFu) != 0u) {
                    int16_t imm5 = static_cast<int16_t>(d.sa & 0x1Fu);
                    if ((imm5 & 0x10) != 0) imm5 = static_cast<int16_t>(imm5 | ~0x1F);
                    out.s(ind); out.s("ctx.vu0_vi["); out.u32(d.rt & 0xFu);
                    out.s("] = static_cast<uint16_t>(static_cast<int32_t>(static_cast<int16_t>(ctx.vu0_vi[");
                    out.u32(d.rd & 0xFu); out.s("])) + ("); out.i32(imm5); out.s("));\n");
                }
                break;
            case R5900Op::VIAND:
                if ((d.sa & 0xFu) != 0u) {
                    out.s(ind); out.s("ctx.vu0_vi["); out.u32(d.sa & 0xFu); out.s("] = static_cast<uint16_t>(ctx.vu0_vi[");
                    out.u32(d.rd & 0xFu); out.s("] & ctx.vu0_vi["); out.u32(d.rt & 0xFu); out.s("]);\n");
                }
                break;
            case R5900Op::VIOR:
                if ((d.sa & 0xFu) != 0u) {
                    out.s(ind); out.s("ctx.vu0_vi["); out.u32(d.sa & 0xFu); out.s("] = static_cast<uint16_t>(ctx.vu0_vi[");
                    out.u32(d.rd & 0xFu); out.s("] | ctx.vu0_vi["); out.u32(d.rt & 0xFu); out.s("]);\n");
                }
                break;
            case R5900Op::VMTIR:
                out.s(ind); out.s("ps2::ee::aot::vu0_mtir<"); out.u32((d.raw >> 21u) & 3u);
                out.s("u>(ctx, "); out.u32(d.rt); out.s("u, "); out.u32(d.rd); out.s("u);\n");
                break;
            case R5900Op::VRINIT:
                out.s(ind); out.s("ps2::ee::aot::vu0_rinit<"); out.u32((d.raw >> 21u) & 3u);
                out.s("u>(ctx, "); out.u32(d.rd); out.s("u);\n");
                break;
            case R5900Op::VRGET:
                out.s(ind); out.s("ps2::ee::aot::vu0_rget<"); out.u32(d.vu_dest_mask & 0xFu);
                out.s("u>(ctx, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VRNEXT:
                out.s(ind); out.s("ps2::ee::aot::vu0_rnext<"); out.u32(d.vu_dest_mask & 0xFu);
                out.s("u>(ctx, "); out.u32(d.rt); out.s("u);\n");
                break;
            case R5900Op::VRXOR:
                out.s(ind); out.s("ps2::ee::aot::vu0_rxor<"); out.u32((d.raw >> 21u) & 3u);
                out.s("u>(ctx, "); out.u32(d.rd); out.s("u);\n");
                break;
            case R5900Op::VCALLMS: {
                uses_rctx = true;
                const uint32_t entry_bytes = ((d.raw >> 6u) & 0x7FFFu) << 3u;
                out.s(ind); out.s("_sync_out(); if (rctx != nullptr && rctx->exec_vu0_micro != nullptr) rctx->exec_vu0_micro(rctx->user, ctx, ");
                out.hex_u32(entry_bytes); out.s("); _sync_in();\n");
                break;
            }
            case R5900Op::VCALLMSR:
                uses_rctx = true;
                out.s(ind); out.s("_sync_out(); if (rctx != nullptr && rctx->exec_vu0_micro != nullptr) rctx->exec_vu0_micro(rctx->user, ctx, (static_cast<uint32_t>(ctx.vu0_vi[15]) << 3u) & 0xFF8u); _sync_in();\n");
                break;

            default:
                break;
        }

        ct.step(d);
    }

    void emit_branch_cond_expr(const R5900DecodedInsn& d) {
        switch (d.op) {
            case R5900Op::BEQ:   case R5900Op::BEQL:
                if (d.rs == d.rt) { out.s("true"); }
                else { out.ch('('); emit_read_u64(d.rs); out.s(" == "); emit_read_u64(d.rt); out.ch(')'); }
                break;
            case R5900Op::BNE:   case R5900Op::BNEL:
                if (d.rs == d.rt) { out.s("false"); }
                else { out.ch('('); emit_read_u64(d.rs); out.s(" != "); emit_read_u64(d.rt); out.ch(')'); }
                break;
            case R5900Op::BLEZ:  case R5900Op::BLEZL:
                if (d.rs == 0u) { out.s("true"); }
                else { out.ch('('); emit_read_s64(d.rs); out.s(" <= 0LL)"); }
                break;
            case R5900Op::BGTZ:  case R5900Op::BGTZL:
                if (d.rs == 0u) { out.s("false"); }
                else { out.ch('('); emit_read_s64(d.rs); out.s(" > 0LL)"); }
                break;
            case R5900Op::BLTZ:  case R5900Op::BLTZL:
            case R5900Op::BLTZAL: case R5900Op::BLTZALL:
                if (d.rs == 0u) { out.s("false"); }
                else { out.ch('('); emit_read_s64(d.rs); out.s(" < 0LL)"); }
                break;
            case R5900Op::BGEZ:  case R5900Op::BGEZL:
            case R5900Op::BGEZAL: case R5900Op::BGEZALL:
                if (d.rs == 0u) { out.s("true"); }
                else { out.ch('('); emit_read_s64(d.rs); out.s(" >= 0LL)"); }
                break;
            case R5900Op::BC0F:  case R5900Op::BC0FL: out.s("true"); break;
            case R5900Op::BC0T:  case R5900Op::BC0TL: out.s("false"); break;
            case R5900Op::BC1F:  case R5900Op::BC1FL: out.s("((ctx.fcr31 & 0x00800000u) == 0u)"); break;
            case R5900Op::BC1T:  case R5900Op::BC1TL: out.s("((ctx.fcr31 & 0x00800000u) != 0u)"); break;
            case R5900Op::BC2F:  case R5900Op::BC2FL: out.s("true"); break;
            case R5900Op::BC2T:  case R5900Op::BC2TL: out.s("false"); break;
            default: out.s("false"); break;
        }
    }

    void emit_delay_slot(uint32_t ds_pc, ConstTracker& ct, const char* ind) {
        uint32_t dsw = 0u;
        if (!image.read32(ds_pc, dsw) || dsw == 0u) return;
        const R5900DecodedInsn ds = R5900Decoder::decode(dsw, ds_pc);
        if (!ds.is_valid() || ds.op == R5900Op::Nop) return;
        emit_non_branch_insn(ds, ct, ind);
    }

    void emit_cycle_check(uint32_t cycles, uint32_t resume_pc, const char* ind) {
        if (!cfg.emit_cycle_accounting || cycles == 0u) return;
        uses_rctx = true;
        out.s(ind);
        out.s("if (rctx != nullptr && rctx->consume_cycles != nullptr) rctx->consume_cycles(rctx->user, ctx, ");
        out.u32(cycles); out.s("u, "); out.hex_u32(resume_pc); out.s(");\n");
    }

    void emit_function() {
        // Pre-scan all blocks to determine exact GPR usage, 128-bit promotion & jump-table map
        local_blocks.reserve(fn.blocks.size());
        for (const auto& bb : fn.blocks) {
            local_blocks.push_back(bb.start_pc);
        }
        std::sort(local_blocks.begin(), local_blocks.end());
        local_blocks.erase(std::unique(local_blocks.begin(), local_blocks.end()), local_blocks.end());

        for (std::size_t i = 0u; i < fn.jump_tables.size(); ++i) {
            jt_by_jr_pc[fn.jump_tables[i].jr_pc] = i;
        }

        uint32_t scan_wide = fn.live_128_gprs;
        for (const auto& bb : fn.blocks) {
            for (uint32_t pc = bb.start_pc; pc < bb.end_pc; pc += 4u) {
                uint32_t w = 0u;
                if (!image.read32(pc, w)) break;
                const R5900DecodedInsn d = R5900Decoder::decode(w, pc);
                used_gprs    |= (d.gpr_read_mask | d.gpr_write_mask);
                written_gprs |= d.gpr_write_mask;
                scan_wide    |= (d.reads_128_mask | d.writes_128_mask);
                if (d.is_call || d.is_syscall || d.op == R5900Op::VCALLMS || d.op == R5900Op::VCALLMSR) {
                    needs_sync_in = true;
                }
                if (d.has_delay_slot()) {
                    uint32_t dsw = 0u;
                    if (image.read32(pc + 4u, dsw)) {
                        const R5900DecodedInsn ds = R5900Decoder::decode(dsw, pc + 4u);
                        used_gprs    |= (ds.gpr_read_mask | ds.gpr_write_mask);
                        written_gprs |= ds.gpr_write_mask;
                        scan_wide    |= (ds.reads_128_mask | ds.writes_128_mask);
                        if (ds.is_syscall || ds.op == R5900Op::VCALLMS || ds.op == R5900Op::VCALLMSR) {
                            needs_sync_in = true;
                        }
                    }
                    break;
                }
                if (d.op == R5900Op::ERET) break;
            }
        }

        // $zero is never materialized as a local
        used_gprs    &= ~1u;
        written_gprs &= ~1u;
        scan_wide    &= ~1u;

        if (cfg.promote_scalar_64) {
            wide_128_gprs = scan_wide & used_gprs;
            scalar_gprs   = used_gprs & ~wide_128_gprs;
        } else {
            wide_128_gprs = used_gprs;
            scalar_gprs   = 0u;
        }

        res.scalar_promoted_gprs += static_cast<std::size_t>(std::popcount(scalar_gprs));
        res.simd_128_gprs        += static_cast<std::size_t>(std::popcount(wide_128_gprs));

        if (wide_128_gprs == 0u) {
            ++res.scalar_promoted_functions;
        } else {
            ++res.simd_128_functions;
        }

        // Emit function signature & unique symbol
        out.s("// ");
        out.sanitized_comment(fn.name);
        out.s(" @ ");
        out.hex_u32(fn.entry_pc);
        out.s(wide_128_gprs == 0u ? " [scalar-64]\n" : " [simd-128]\n");
        out.s("void ");
        out.fn_sym(fn.entry_pc);
        out.s("(ps2::ee::EEContext& ctx, void* runtime_opaque) {\n");
        out.s("    const auto* rctx = static_cast<const ps2::ee::aot::RecompRuntimeCtx*>(runtime_opaque);\n");
        out.s("    (void)ctx; (void)runtime_opaque; (void)rctx;\n");

        // Local promoted register declarations
        for (uint8_t r = 1u; r < 32u; ++r) {
            const uint32_t bit = 1u << r;
            if ((scalar_gprs & bit) != 0u) {
                out.s("    uint64_t r"); out.u32(r); out.s(" = ctx.gpr_u64("); out.u32(r); out.s("u);\n");
            } else if ((wide_128_gprs & bit) != 0u) {
                out.s("    __m128i q"); out.u32(r); out.s(" = ctx.gpr["); out.u32(r); out.s("u];\n");
            }
        }

        // Compact write-back & reload lambdas (only syncs written_gprs to avoid clobbering upper 64 bits of untouched regs!)
        out.s("    auto _sync_out = [&]() noexcept {\n");
        for (uint8_t r = 1u; r < 32u; ++r) {
            const uint32_t bit = 1u << r;
            if ((written_gprs & bit) == 0u) continue;
            if ((scalar_gprs & bit) != 0u) {
                out.s("        ctx.set_gpr_u64("); out.u32(r); out.s("u, r"); out.u32(r); out.s(");\n");
            } else if ((wide_128_gprs & bit) != 0u) {
                out.s("        ctx.gpr["); out.u32(r); out.s("u] = q"); out.u32(r); out.s(";\n");
            }
        }
        out.s("    };\n");
        out.s("    (void)_sync_out;\n");

        if (needs_sync_in) {
            out.s("    auto _sync_in = [&]() noexcept {\n");
            for (uint8_t r = 1u; r < 32u; ++r) {
                const uint32_t bit = 1u << r;
                if ((scalar_gprs & bit) != 0u) {
                    out.s("        r"); out.u32(r); out.s(" = ctx.gpr_u64("); out.u32(r); out.s("u);\n");
                } else if ((wide_128_gprs & bit) != 0u) {
                    out.s("        q"); out.u32(r); out.s(" = ctx.gpr["); out.u32(r); out.s("u];\n");
                }
            }
            out.s("    };\n");
            out.s("    (void)_sync_in;\n");
        }

        if (fn.blocks.empty()) {
            out.s("    _sync_out();\n    return;\n}\n\n");
            return;
        }

        if (fn.blocks.front().start_pc != fn.entry_pc && is_local_block(fn.entry_pc)) {
            out.s("    goto "); out.bb_label(fn.entry_pc); out.s(";\n");
        }

        for (const auto& bb : fn.blocks) {
            out.bb_label(bb.start_pc);
            out.s(":\n");

            if (bb.is_loop_header) {
                emit_cycle_check(bb.superblock_cycles, bb.start_pc, "    ");
            }

            ConstTracker ct{};
            bool terminated = false;

            for (uint32_t pc = bb.start_pc; pc < bb.end_pc; pc += 4u) {
                uint32_t w = 0u;
                if (!image.read32(pc, w)) break;
                const R5900DecodedInsn d = R5900Decoder::decode(w, pc);
                if (!d.is_valid()) break;

                if (d.op == R5900Op::ERET) {
                    out.s("    ctx.pc = ctx.cop0_epc; _sync_out(); return;\n");
                    terminated = true;
                    break;
                }

                if (!d.has_delay_slot()) {
                    emit_non_branch_insn(d, ct, "    ");
                    continue;
                }

                // ---- Control Flow with Delay Slot ----
                terminated = true;
                const uint32_t ds_pc   = pc + 4u;
                const uint32_t fall_pc = pc + 8u;

                if (d.op == R5900Op::J) {
                    emit_delay_slot(ds_pc, ct, "    ");
                    emit_jump_to(d.jump_target(), "    ");
                } else if (d.op == R5900Op::JAL) {
                    // MIPS sets $ra = pc + 8 BEFORE executing the delay slot
                    emit_write_u64_prefix(31u, "    ");
                    out.hex_u64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(fall_pc))));
                    emit_write_u64_suffix(31u);
                    ct.kill_mask(1u << 31u);
                    emit_delay_slot(ds_pc, ct, "    ");
                    if (!bb.is_loop_header) {
                        emit_cycle_check(bb.superblock_cycles, pc, "    ");
                    }
                    emit_call_to(d.jump_target(), "    ");
                    emit_jump_to(fall_pc, "    ");
                } else if (d.op == R5900Op::JALR) {
                    out.s("    {\n        const uint32_t _target = "); emit_read_u32(d.rs); out.s(";\n");
                    if (d.rd != 0u) {
                        emit_write_u64_prefix(d.rd, "        ");
                        out.hex_u64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(fall_pc))));
                        emit_write_u64_suffix(d.rd);
                        ct.kill_mask(1u << d.rd);
                    }
                    emit_delay_slot(ds_pc, ct, "        ");
                    if (!bb.is_loop_header) {
                        emit_cycle_check(bb.superblock_cycles, pc, "        ");
                    }
                    uses_rctx = true;
                    out.s("        ctx.pc = _target; _sync_out();\n");
                    out.s("        if (rctx != nullptr && rctx->dispatch_indirect != nullptr) rctx->dispatch_indirect(rctx->user, _target, ctx, runtime_opaque);\n");
                    out.s("        _sync_in();\n    }\n");
                    emit_jump_to(fall_pc, "    ");
                } else if (d.op == R5900Op::JR) {
                    out.s("    {\n        const uint32_t _target = "); emit_read_u32(d.rs); out.s(";\n");
                    emit_delay_slot(ds_pc, ct, "        ");
                    if (d.rs == 31u) {
                        out.s("        ctx.pc = _target; _sync_out(); return;\n    }\n");
                    } else if (const auto jit = jt_by_jr_pc.find(d.pc); jit != jt_by_jr_pc.end()) {
                        const auto& jt = fn.jump_tables[jit->second];
                        ++res.emitted_jump_tables;
                        // Deduplicate case target addresses to avoid duplicate-case compile errors
                        std::vector<uint32_t> uniq_targets = jt.targets;
                        std::sort(uniq_targets.begin(), uniq_targets.end());
                        uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

                        uses_rctx = true;
                        out.s("        switch (_target) {\n");
                        for (uint32_t tgt : uniq_targets) {
                            out.s("            case "); out.hex_u32(tgt); out.s(":\n");
                            emit_jump_to(tgt, "                ");
                        }
                        out.s("            default:\n");
                        out.s("                ctx.pc = _target; _sync_out();\n");
                        out.s("                if (_target != 0xFFFFFFFCu && rctx != nullptr && rctx->dispatch_indirect != nullptr) rctx->dispatch_indirect(rctx->user, _target, ctx, runtime_opaque);\n");
                        out.s("                return;\n");
                        out.s("        }\n    }\n");
                    } else {
                        uses_rctx = true;
                        out.s("        ctx.pc = _target; _sync_out();\n");
                        out.s("        if (_target != 0xFFFFFFFCu && rctx != nullptr && rctx->dispatch_indirect != nullptr) rctx->dispatch_indirect(rctx->user, _target, ctx, runtime_opaque);\n");
                        out.s("        return;\n    }\n");
                    }
                } else if (d.is_branch) {
                    const uint32_t bt = d.branch_target();
                    out.s("    {\n        const bool _cond = "); emit_branch_cond_expr(d); out.s(";\n");
                    if (d.is_call) {
                        // BLTZAL/BGEZAL/BLTZALL/BGEZALL always link $ra = pc + 8
                        emit_write_u64_prefix(31u, "        ");
                        out.hex_u64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(fall_pc))));
                        emit_write_u64_suffix(31u);
                        ct.kill_mask(1u << 31u);
                    }
                    if (d.is_branch_likely) {
                        // Branch-likely executes delay slot ONLY when branch is taken!
                        out.s("        if (_cond) {\n");
                        ConstTracker ct_taken = ct;
                        emit_delay_slot(ds_pc, ct_taken, "            ");
                        if (d.is_call && !is_local_block(bt)) {
                            emit_call_to(bt, "            ");
                        } else {
                            emit_jump_to(bt, "            ");
                        }
                        out.s("        }\n");
                    } else {
                        emit_delay_slot(ds_pc, ct, "        ");
                        out.s("        if (_cond) {\n");
                        if (d.is_call && !is_local_block(bt)) {
                            emit_call_to(bt, "            ");
                        } else {
                            emit_jump_to(bt, "            ");
                        }
                        out.s("        }\n");
                    }
                    out.s("    }\n");
                    emit_jump_to(fall_pc, "    ");
                }
                break;
            }

            if (!terminated) {
                emit_jump_to(bb.end_pc, "    ");
            }
        }

        out.s("}\n\n");
    }
};

} // namespace

SsaEmitResult SsaLifterEmitter::emit_to_directory(
    const ElfImage& image,
    const ElfAnalysisResult& analysis,
    const std::filesystem::path& output_dir,
    const SsaEmitterConfig& cfg)
{
    const auto t0 = std::chrono::steady_clock::now();
    SsaEmitResult res{};

    if (!analysis.ok) {
        res.error = "Cannot emit from failed ElfAnalysisResult: " + analysis.error;
        return res;
    }

    std::error_code ec;
    std::filesystem::create_directories(output_dir, ec);
    if (ec) {
        res.error = "Failed to create output directory '" + output_dir.string() + "': " + ec.message();
        return res;
    }

    const std::string ns_name = sanitize_namespace(cfg.namespace_name);
    const uint32_t per_shard  = (cfg.functions_per_shard > 0u) ? cfg.functions_per_shard : 256u;

    std::vector<uint32_t> all_func_entries;
    all_func_entries.reserve(analysis.functions.size());
    for (const auto& fn : analysis.functions) {
        all_func_entries.push_back(fn.entry_pc);
    }
    std::sort(all_func_entries.begin(), all_func_entries.end());
    all_func_entries.erase(std::unique(all_func_entries.begin(), all_func_entries.end()), all_func_entries.end());

    // 1. Emit recomp_functions.hpp
    {
        FastBuf hdr(std::max<std::size_t>(4096u, analysis.functions.size() * 96u));
        hdr.s("// Auto-generated by PS2Recomp-Next SsaLifterEmitter\n");
        hdr.s("#pragma once\n\n");
        hdr.s("#include \"ee/ee_context.hpp\"\n");
        hdr.s("#include \"ee/flat_fn_table.hpp\"\n\n");
        hdr.s("namespace "); hdr.s(ns_name); hdr.s(" {\n\n");
        for (const auto& fn : analysis.functions) {
            hdr.s("void "); hdr.fn_sym(fn.entry_pc);
            hdr.s("(ps2::ee::EEContext& ctx, void* runtime_opaque); // ");
            hdr.sanitized_comment(fn.name);
            hdr.ch('\n');
        }
        hdr.s("\nvoid register_all(ps2::ee::FlatFnTable& table);\n\n");
        hdr.s("} // namespace "); hdr.s(ns_name); hdr.s("\n");

        res.header_file = output_dir / "recomp_functions.hpp";
        if (!write_file_bytes(res.header_file, hdr.str(), res.error)) {
            return res;
        }
    }

    // 2. Emit multi-shard C++20 translation units (recomp_shard_000.cpp .. recomp_shard_NNN.cpp)
    const std::size_t total_funcs = analysis.functions.size();
    const std::size_t num_shards  = (total_funcs == 0u) ? 1u : ((total_funcs + per_shard - 1u) / per_shard);
    res.shard_files.reserve(num_shards);

    FastBuf shard_buf(2u * 1024u * 1024u);
    for (std::size_t sh = 0u; sh < num_shards; ++sh) {
        shard_buf.clear();
        shard_buf.s("// Auto-generated by PS2Recomp-Next SsaLifterEmitter (Shard ");
        shard_buf.u32(static_cast<uint32_t>(sh));
        shard_buf.s(")\n");
        shard_buf.s("#if defined(__clang__) || defined(__GNUC__)\n");
        shard_buf.s("#pragma STDC FP_CONTRACT OFF\n");
        shard_buf.s("#pragma GCC diagnostic push\n");
        shard_buf.s("#pragma GCC diagnostic ignored \"-Wunused-label\"\n");
        shard_buf.s("#pragma GCC diagnostic ignored \"-Wunused-variable\"\n");
        shard_buf.s("#pragma GCC diagnostic ignored \"-Wunused-parameter\"\n");
        shard_buf.s("#pragma GCC diagnostic ignored \"-Wconversion\"\n");
        shard_buf.s("#if defined(__clang__)\n");
        shard_buf.s("#pragma GCC diagnostic ignored \"-Wself-assign\"\n");
        shard_buf.s("#endif\n");
        shard_buf.s("#elif defined(_MSC_VER)\n");
        shard_buf.s("#pragma warning(push)\n");
        shard_buf.s("#pragma warning(disable : 4100 4101 4102)\n");
        shard_buf.s("#endif\n");
        shard_buf.s("#include \"recomp_functions.hpp\"\n");
        shard_buf.s("#include \"ee/r5900_runtime_ops.hpp\"\n\n");
        shard_buf.s("namespace "); shard_buf.s(ns_name); shard_buf.s(" {\n\n");

        const std::size_t start_i = sh * per_shard;
        const std::size_t end_i   = std::min<std::size_t>(total_funcs, start_i + per_shard);

        for (std::size_t i = start_i; i < end_i; ++i) {
            FuncEmitCtx fctx{image, cfg, all_func_entries, analysis.functions[i], shard_buf, res};
            fctx.emit_function();
            ++res.emitted_functions;
        }

        shard_buf.s("} // namespace "); shard_buf.s(ns_name); shard_buf.s("\n");
        shard_buf.s("#if defined(__clang__) || defined(__GNUC__)\n");
        shard_buf.s("#pragma GCC diagnostic pop\n");
        shard_buf.s("#elif defined(_MSC_VER)\n");
        shard_buf.s("#pragma warning(pop)\n");
        shard_buf.s("#endif\n");

        char fname[64];
        std::snprintf(fname, sizeof(fname), "recomp_shard_%03zu.cpp", sh);
        const std::filesystem::path spath = output_dir / fname;
        if (!write_file_bytes(spath, shard_buf.str(), res.error)) {
            return res;
        }
        res.shard_files.push_back(spath);
    }
    res.emitted_shards = res.shard_files.size();

    // 3. Emit recomp_registry.cpp (O(1) FlatFnTable batch registration + DLL export entry)
    {
        FastBuf reg(std::max<std::size_t>(4096u, total_funcs * 48u));
        reg.s("// Auto-generated by PS2Recomp-Next SsaLifterEmitter\n");
        reg.s("#include \"recomp_functions.hpp\"\n");
        reg.s("#include <span>\n\n");
        reg.s("namespace "); reg.s(ns_name); reg.s(" {\n\n");
        if (total_funcs > 0u) {
            reg.s("static constexpr ps2::ee::FlatFnTable::FnRegistration kAllFunctions[] = {\n");
            for (const auto& fn : analysis.functions) {
                reg.s("    { "); reg.hex_u32(fn.entry_pc); reg.s(", &"); reg.fn_sym(fn.entry_pc); reg.s(" },\n");
            }
            reg.s("};\n\n");
            reg.s("void register_all(ps2::ee::FlatFnTable& table) {\n");
            reg.s("    table.register_batch(std::span<const ps2::ee::FlatFnTable::FnRegistration>(kAllFunctions));\n");
            reg.s("}\n\n");
        } else {
            reg.s("void register_all(ps2::ee::FlatFnTable&) {}\n\n");
        }
        reg.s("} // namespace "); reg.s(ns_name); reg.s("\n\n");
        reg.s("#if defined(_WIN32)\n");
        reg.s("#define PS2_AOT_EXPORT extern \"C\" __declspec(dllexport)\n");
        reg.s("#else\n");
        reg.s("#define PS2_AOT_EXPORT extern \"C\" __attribute__((visibility(\"default\")))\n");
        reg.s("#endif\n\n");
        reg.s("PS2_AOT_EXPORT void ps2_aot_register_all(ps2::ee::FlatFnTable* table) {\n");
        reg.s("    if (table != nullptr) {\n");
        reg.s("        "); reg.s(ns_name); reg.s("::register_all(*table);\n");
        reg.s("    }\n");
        reg.s("}\n");

        res.registry_file = output_dir / "recomp_registry.cpp";
        if (!write_file_bytes(res.registry_file, reg.str(), res.error)) {
            return res;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.emit_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 4. Emit recomp_report.json
    {
        FastBuf js(4096u + res.shard_files.size() * 48u);
        js.s("{\n");
        js.s("  \"namespace\": \""); js.json_escaped(ns_name); js.s("\",\n");
        js.s("  \"entry_pc\": \"0x"); js.hex8(analysis.entry_pc); js.s("\",\n");
        js.s("  \"recovered_gp\": \"0x"); js.hex8(analysis.recovered_gp); js.s("\",\n");
        js.s("  \"main_pc\": \"0x"); js.hex8(analysis.main_pc); js.s("\",\n");
        js.s("  \"analysis_elapsed_ms\": "); js.dbl2(analysis.elapsed_ms); js.s(",\n");
        js.s("  \"emit_elapsed_ms\": "); js.dbl2(res.emit_elapsed_ms); js.s(",\n");
        js.s("  \"total_elapsed_ms\": "); js.dbl2(analysis.elapsed_ms + res.emit_elapsed_ms); js.s(",\n");
        js.s("  \"emitted_functions\": "); js.u64(res.emitted_functions); js.s(",\n");
        js.s("  \"emitted_shards\": "); js.u64(res.emitted_shards); js.s(",\n");
        js.s("  \"scalar_promoted_functions\": "); js.u64(res.scalar_promoted_functions); js.s(",\n");
        js.s("  \"simd_128_functions\": "); js.u64(res.simd_128_functions); js.s(",\n");
        js.s("  \"scalar_promoted_gprs\": "); js.u64(res.scalar_promoted_gprs); js.s(",\n");
        js.s("  \"simd_128_gprs\": "); js.u64(res.simd_128_gprs); js.s(",\n");
        js.s("  \"folded_mmio_ops\": "); js.u64(res.folded_mmio_ops); js.s(",\n");
        js.s("  \"emitted_jump_tables\": "); js.u64(res.emitted_jump_tables); js.s(",\n");
        js.s("  \"total_jump_tables\": "); js.u64(analysis.total_jump_tables); js.s(",\n");
        js.s("  \"total_syscall_stubs\": "); js.u64(analysis.total_syscall_stubs); js.s(",\n");
        js.s("  \"total_sdk_matches\": "); js.u64(analysis.total_sdk_matches); js.s(",\n");
        js.s("  \"shards\": [");
        for (std::size_t i = 0u; i < res.shard_files.size(); ++i) {
            if (i > 0u) js.s(", ");
            js.ch('"');
            js.json_escaped(res.shard_files[i].filename().string());
            js.ch('"');
        }
        js.s("]\n}\n");

        res.report_json_file = output_dir / "recomp_report.json";
        if (!write_file_bytes(res.report_json_file, js.str(), res.error)) {
            return res;
        }
    }

    res.ok = true;
    return res;
}

} // namespace ps2::recomp
