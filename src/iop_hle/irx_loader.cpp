// src/iop_hle/irx_loader.cpp
#include "iop_hle/irx_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace ps2::iop {

namespace {

[[nodiscard]] inline uint16_t rd16(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[nodiscard]] inline uint32_t rd32(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[nodiscard]] inline uint32_t align_up(uint32_t v, uint32_t a) noexcept {
    return (a <= 1u) ? v : ((v + (a - 1u)) & ~(a - 1u));
}

[[nodiscard]] std::string to_upper_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    return out;
}

[[nodiscard]] bool is_printable_lib_name(const uint8_t* p) noexcept {
    bool saw_char = false;
    for (std::size_t i = 0u; i < 8u; ++i) {
        const uint8_t c = p[i];
        if (c == 0u) break;
        if (c < 0x20u || c > 0x7Eu) return false;
        saw_char = true;
    }
    return saw_char;
}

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

struct Elf32Shdr {
    uint32_t sh_name      = 0u;
    uint32_t sh_type      = 0u;
    uint32_t sh_flags     = 0u;
    uint32_t sh_addr      = 0u;
    uint32_t sh_offset    = 0u;
    uint32_t sh_size      = 0u;
    uint32_t sh_link      = 0u;
    uint32_t sh_info      = 0u;
    uint32_t sh_addralign = 0u;
    uint32_t sh_entsize   = 0u;
};

struct Elf32Sym {
    uint32_t st_name  = 0u;
    uint32_t st_value = 0u;
    uint32_t st_size  = 0u;
    uint8_t  st_info  = 0u;
    uint8_t  st_other = 0u;
    uint16_t st_shndx = 0u;
};

struct PendingHi16 {
    uint32_t loc_phys = 0u;
    uint32_t sym_val  = 0u;
};

inline constexpr uint32_t kPtLoad     = 1u;
inline constexpr uint32_t kShtSymtab  = 2u;
inline constexpr uint32_t kShtNobits  = 8u;
inline constexpr uint32_t kShtRel     = 9u;
inline constexpr uint32_t kShfAlloc   = 0x02u;
inline constexpr uint16_t kShnUndef   = 0u;
inline constexpr uint16_t kShnAbs     = 0xFFF1u;

inline constexpr uint32_t kRMipsNone   = 0u;
inline constexpr uint32_t kRMips16     = 1u;
inline constexpr uint32_t kRMips32     = 2u;
inline constexpr uint32_t kRMipsRel32  = 3u;
inline constexpr uint32_t kRMips26     = 4u;
inline constexpr uint32_t kRMipsHi16   = 5u;
inline constexpr uint32_t kRMipsLo16   = 6u;
inline constexpr uint32_t kRMipsGpRel16 = 7u;
inline constexpr uint32_t kRMipsPc16   = 10u;

} // namespace

bool IrxLoader::is_standard_bios_hle_module(std::string_view upper_name) noexcept {
    static constexpr std::string_view kHleModules[] = {
        "CDVDMAN", "CDVDFSV", "MCMAN", "MCSERV", "PADMAN", "MTAPMAN", "SIO2MAN",
        "XMCMAN", "XMCSERV", "XPADMAN", "XSIO2MAN", "XMTAPMAN", "SECRMAN",
        "IOPBOOT", "SYSMEM", "LOADCORE", "EXCEPMAN", "INTRMANP", "INTRMANI",
        "DMACMAN", "TIMEMAN", "SYSCLIB", "HEAP", "THREADMAN", "VBLANK",
        "IOMAN", "IOMANX", "MODLOAD", "STDIO", "SIFMAN", "SIFCMD", "LIBSD",
        "SSBUSC", "SIO2D", "FILEIO", "EESYNC", "UDNL", "IGREETING"
    };
    for (std::string_view m : kHleModules) {
        if (upper_name == m) return true;
    }
    return false;
}

uint64_t IrxLoader::compute_fnv1a_64(const uint8_t* data, std::size_t size) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    if (data == nullptr) return h;
    for (std::size_t i = 0u; i < size; ++i) {
        h = (h ^ static_cast<uint64_t>(data[i])) * 0x100000001b3ULL;
    }
    return h;
}

IrxLoadResult IrxLoader::load_irx(
    IopCore&                        core,
    R3000aMiniJit&                  jit,
    const uint8_t*                  elf_data,
    std::size_t                     elf_size,
    const std::vector<std::string>& args,
    bool                            execute_start,
    PreStartCallback                on_relocated,
    void*                           on_relocated_user)
{
    IrxLoadResult res{};
    auto fail = [&](const char* msg) {
        res.ok    = false;
        res.error = msg;
        return res;
    };

    if (elf_data == nullptr || elf_size < 52u) return fail("IRX buffer too small for ELF32 header");
    if (elf_data[0] != 0x7Fu || elf_data[1] != 'E' || elf_data[2] != 'L' || elf_data[3] != 'F') {
        return fail("Invalid ELF magic");
    }
    if (elf_data[4] != 1u || elf_data[5] != 1u) {
        return fail("Expected 32-bit little-endian ELF");
    }

    Elf32Ehdr eh{};
    std::memcpy(&eh, elf_data, sizeof(eh));
    if (eh.e_machine != kEmMips) return fail("ELF is not EM_MIPS (8)");
    if (eh.e_type != kEtRel && eh.e_type != kEtExec &&
        eh.e_type != kEtSceIopRelExec && eh.e_type != kEtSceIopRelExec2) {
        return fail("Unsupported ELF e_type for IRX");
    }

    // Parse program headers & section headers
    std::vector<Elf32Phdr> phdrs{};
    if (eh.e_phnum > 0u && eh.e_phentsize >= sizeof(Elf32Phdr)) {
        const std::size_t end_ph = static_cast<std::size_t>(eh.e_phoff) +
                                   static_cast<std::size_t>(eh.e_phnum) * eh.e_phentsize;
        if (end_ph > elf_size) return fail("Truncated ELF program header table");
        phdrs.resize(eh.e_phnum);
        for (uint16_t i = 0u; i < eh.e_phnum; ++i) {
            std::memcpy(&phdrs[i], elf_data + eh.e_phoff + static_cast<std::size_t>(i) * eh.e_phentsize, sizeof(Elf32Phdr));
        }
    }

    std::vector<Elf32Shdr> shdrs{};
    if (eh.e_shnum > 0u && eh.e_shentsize >= sizeof(Elf32Shdr)) {
        const std::size_t end_sh = static_cast<std::size_t>(eh.e_shoff) +
                                   static_cast<std::size_t>(eh.e_shnum) * eh.e_shentsize;
        if (end_sh > elf_size) return fail("Truncated ELF section header table");
        shdrs.resize(eh.e_shnum);
        for (uint16_t i = 0u; i < eh.e_shnum; ++i) {
            std::memcpy(&shdrs[i], elf_data + eh.e_shoff + static_cast<std::size_t>(i) * eh.e_shentsize, sizeof(Elf32Shdr));
        }
    }

    // 1. Parse .iopmod metadata (PT_SCE_IOPMOD or SHT_SCE_IOPMOD)
    uint32_t iopmod_modinfo_off = 0xFFFFFFFFu;
    uint32_t iopmod_entry       = eh.e_entry;
    uint32_t iopmod_gp          = 0u;
    uint32_t iopmod_text_size   = 0u;
    uint32_t iopmod_data_size   = 0u;
    uint32_t iopmod_bss_size    = 0u;
    uint16_t iopmod_ver         = 0x0101u;
    std::string iopmod_name{};
    bool has_iopmod = false;

    auto parse_iopmod_blob = [&](const uint8_t* blob, std::size_t sz) {
        if (sz < 24u) return;
        has_iopmod         = true;
        iopmod_modinfo_off = rd32(blob + 0u);
        iopmod_entry       = rd32(blob + 4u);
        iopmod_gp          = rd32(blob + 8u);
        iopmod_text_size   = rd32(blob + 12u);
        iopmod_data_size   = rd32(blob + 16u);
        iopmod_bss_size    = rd32(blob + 20u);
        if (sz >= 26u) {
            iopmod_ver = rd16(blob + 24u);
            for (std::size_t i = 26u; i < sz; ++i) {
                if (blob[i] == 0u) break;
                iopmod_name.push_back(static_cast<char>(blob[i]));
            }
        }
    };

    for (const auto& ph : phdrs) {
        if (ph.p_type == kPtSceIopMod && ph.p_filesz >= 24u &&
            static_cast<std::size_t>(ph.p_offset) + ph.p_filesz <= elf_size) {
            parse_iopmod_blob(elf_data + ph.p_offset, ph.p_filesz);
            break;
        }
    }
    if (!has_iopmod) {
        for (const auto& sh : shdrs) {
            if (sh.sh_type == kShtSceIopMod && sh.sh_size >= 24u &&
                static_cast<std::size_t>(sh.sh_offset) + sh.sh_size <= elf_size) {
                parse_iopmod_blob(elf_data + sh.sh_offset, sh.sh_size);
                break;
            }
        }
    }

    // 2. Lay out & load PT_LOAD segments or SHF_ALLOC sections into IOP sysmem
    bool use_phdrs = false;
    uint32_t min_vaddr = 0xFFFFFFFFu;
    uint32_t max_vaddr = 0u;
    if (eh.e_type != kEtRel) {
        for (const auto& ph : phdrs) {
            if (ph.p_type == kPtLoad && ph.p_memsz > 0u) {
                use_phdrs = true;
                min_vaddr = std::min(min_vaddr, ph.p_vaddr);
                max_vaddr = std::max(max_vaddr, ph.p_vaddr + ph.p_memsz);
            }
        }
    }

    uint32_t base_addr  = 0u;
    uint32_t image_size = 0u;
    std::vector<uint32_t> sec_load_addr(shdrs.size(), 0u);

    if (use_phdrs) {
        image_size = align_up(max_vaddr - min_vaddr, 16u);
        base_addr  = core.alloc_sys_memory(0, image_size, 0u);
        if (base_addr == 0u) return fail("Out of IOP sysmem for PT_LOAD image");

        std::vector<uint8_t> zeros(image_size, 0u);
        (void)core.write_bytes(base_addr, zeros.data(), zeros.size());

        for (const auto& ph : phdrs) {
            if (ph.p_type != kPtLoad || ph.p_memsz == 0u) continue;
            if (static_cast<std::size_t>(ph.p_offset) + ph.p_filesz > elf_size) {
                (void)core.free_sys_memory(base_addr);
                return fail("Truncated PT_LOAD segment");
            }
            const uint32_t dst = base_addr + (ph.p_vaddr - min_vaddr);
            if (ph.p_filesz > 0u) {
                (void)core.write_bytes(dst, elf_data + ph.p_offset, ph.p_filesz);
            }
        }

        for (std::size_t i = 0u; i < shdrs.size(); ++i) {
            if ((shdrs[i].sh_flags & kShfAlloc) != 0u && shdrs[i].sh_addr >= min_vaddr) {
                sec_load_addr[i] = base_addr + (shdrs[i].sh_addr - min_vaddr);
            }
        }
    } else {
        // Relocatable section layout (ET_REL)
        min_vaddr = 0u;
        uint32_t cursor = 0u;
        std::vector<uint32_t> rel_off(shdrs.size(), 0u);
        for (std::size_t i = 0u; i < shdrs.size(); ++i) {
            const auto& sh = shdrs[i];
            if ((sh.sh_flags & kShfAlloc) == 0u || sh.sh_size == 0u) continue;
            const uint32_t al = std::max<uint32_t>(sh.sh_addralign, 4u);
            cursor = align_up(cursor, al);
            rel_off[i] = cursor;
            cursor += sh.sh_size;
        }
        if (cursor == 0u) return fail("IRX has no allocatable sections");
        image_size = align_up(cursor, 16u);
        base_addr  = core.alloc_sys_memory(0, image_size, 0u);
        if (base_addr == 0u) return fail("Out of IOP sysmem for ET_REL image");

        std::vector<uint8_t> zeros(image_size, 0u);
        (void)core.write_bytes(base_addr, zeros.data(), zeros.size());

        for (std::size_t i = 0u; i < shdrs.size(); ++i) {
            const auto& sh = shdrs[i];
            if ((sh.sh_flags & kShfAlloc) == 0u || sh.sh_size == 0u) continue;
            sec_load_addr[i] = base_addr + rel_off[i];
            if (sh.sh_type != kShtNobits) {
                if (static_cast<std::size_t>(sh.sh_offset) + sh.sh_size > elf_size) {
                    (void)core.free_sys_memory(base_addr);
                    return fail("Truncated allocatable section payload");
                }
                (void)core.write_bytes(sec_load_addr[i], elf_data + sh.sh_offset, sh.sh_size);
            }
        }
    }

    const uint32_t load_delta = base_addr - min_vaddr;
    const uint32_t gp_runtime = (iopmod_gp != 0u) ? (iopmod_gp + load_delta) : (base_addr + image_size);

    // Resolve optional moduleinfo name/version if not present inline in .iopmod
    if (iopmod_name.empty() && iopmod_modinfo_off != 0xFFFFFFFFu && iopmod_modinfo_off + 8u <= image_size) {
        const uint32_t name_off = core.read32(base_addr + iopmod_modinfo_off);
        iopmod_ver              = core.read16(base_addr + iopmod_modinfo_off + 4u);
        if (name_off < image_size) {
            iopmod_name = core.read_cstring(base_addr + name_off, 64u);
        }
    }
    if (iopmod_name.empty()) iopmod_name = "unnamed_irx";

    // 3. Apply MIPS Relocations (SHT_REL / SHT_SCE_IOPMOD_REL)
    uint32_t total_relocs = 0u;
    for (std::size_t si = 0u; si < shdrs.size(); ++si) {
        const auto& rsh = shdrs[si];
        if (rsh.sh_type != kShtRel && rsh.sh_type != kShtSceIopModRel) continue;
        if (static_cast<std::size_t>(rsh.sh_offset) + rsh.sh_size > elf_size) {
            (void)core.free_sys_memory(base_addr);
            return fail("Truncated relocation section");
        }

        const uint32_t ent_sz = (rsh.sh_entsize >= 8u) ? rsh.sh_entsize : 8u;
        const std::size_t rel_count = rsh.sh_size / ent_sz;

        const bool has_symtab = (rsh.sh_link < shdrs.size() && shdrs[rsh.sh_link].sh_type == kShtSymtab);
        const Elf32Shdr* sym_sh = has_symtab ? &shdrs[rsh.sh_link] : nullptr;
        const uint32_t sym_ent_sz = (sym_sh != nullptr && sym_sh->sh_entsize >= 16u) ? sym_sh->sh_entsize : 16u;
        const std::size_t sym_count = (sym_sh != nullptr) ? (sym_sh->sh_size / sym_ent_sz) : 0u;

        // Target base address for r_offset
        uint32_t target_base = load_delta;
        if (rsh.sh_info != 0u && rsh.sh_info < shdrs.size() && sec_load_addr[rsh.sh_info] != 0u) {
            target_base = (eh.e_type == kEtRel) ? sec_load_addr[rsh.sh_info] : load_delta;
        }

        std::vector<PendingHi16> pending_hi16{};

        for (std::size_t ri = 0u; ri < rel_count; ++ri) {
            const uint8_t* rp   = elf_data + rsh.sh_offset + ri * ent_sz;
            const uint32_t r_off  = rd32(rp + 0u);
            const uint32_t r_info = rd32(rp + 4u);
            const uint32_t r_sym  = r_info >> 8u;
            const uint32_t r_type = r_info & 0xFFu;

            const uint32_t P = target_base + r_off;
            if (P < base_addr || P + 4u > base_addr + image_size) {
                (void)core.free_sys_memory(base_addr);
                return fail("Relocation target offset outside loaded IRX image");
            }

            uint32_t S = load_delta;
            if (r_sym != 0u) {
                if (sym_sh == nullptr || r_sym >= sym_count) {
                    (void)core.free_sys_memory(base_addr);
                    return fail("Invalid relocation symbol index");
                }
                const std::size_t soff = static_cast<std::size_t>(sym_sh->sh_offset) + static_cast<std::size_t>(r_sym) * sym_ent_sz;
                if (soff + sizeof(Elf32Sym) > elf_size) {
                    (void)core.free_sys_memory(base_addr);
                    return fail("Truncated symbol table entry");
                }
                Elf32Sym sym{};
                std::memcpy(&sym, elf_data + soff, sizeof(sym));
                if (sym.st_shndx == kShnAbs) {
                    S = sym.st_value;
                } else if (sym.st_shndx != kShnUndef && sym.st_shndx < shdrs.size()) {
                    S = (eh.e_type == kEtRel) ? (sec_load_addr[sym.st_shndx] + sym.st_value)
                                              : (sym.st_value + load_delta);
                } else {
                    S = 0u;
                }
            }

            switch (r_type) {
                case kRMipsNone:
                    break;
                case kRMips16: {
                    const uint16_t a = core.read16(P);
                    const int32_t  v = static_cast<int32_t>(static_cast<int16_t>(a)) + static_cast<int32_t>(S);
                    core.write16(P, static_cast<uint16_t>(v & 0xFFFF));
                    break;
                }
                case kRMips32: {
                    const uint32_t a = core.read32(P);
                    core.write32(P, a + S);
                    break;
                }
                case kRMipsRel32: {
                    const uint32_t a = core.read32(P);
                    core.write32(P, a + S - P);
                    break;
                }
                case kRMips26: {
                    const uint32_t insn   = core.read32(P);
                    const uint32_t addend = (insn & 0x03FFFFFFu) << 2u;
                    const uint32_t target = addend + S;
                    core.write32(P, (insn & 0xFC000000u) | ((target >> 2u) & 0x03FFFFFFu));
                    break;
                }
                case kRMipsHi16: {
                    pending_hi16.push_back(PendingHi16{P, S});
                    break;
                }
                case kRMipsLo16: {
                    const uint32_t insn_lo = core.read32(P);
                    const int32_t  ahl_lo  = static_cast<int16_t>(insn_lo & 0xFFFFu);
                    for (const auto& hi : pending_hi16) {
                        const uint32_t insn_hi = core.read32(hi.loc_phys);
                        const int32_t  ahl     = (static_cast<int32_t>(insn_hi & 0xFFFFu) << 16) + ahl_lo;
                        const uint32_t full    = static_cast<uint32_t>(ahl + static_cast<int32_t>(hi.sym_val));
                        const uint32_t hi16    = ((full + 0x8000u) >> 16u) & 0xFFFFu;
                        core.write32(hi.loc_phys, (insn_hi & 0xFFFF0000u) | hi16);
                    }
                    pending_hi16.clear();
                    const uint32_t full_lo = static_cast<uint32_t>(ahl_lo + static_cast<int32_t>(S));
                    core.write32(P, (insn_lo & 0xFFFF0000u) | (full_lo & 0xFFFFu));
                    break;
                }
                case kRMipsGpRel16: {
                    const uint32_t insn = core.read32(P);
                    const int32_t  a    = static_cast<int16_t>(insn & 0xFFFFu);
                    const int32_t  v    = static_cast<int32_t>(S) + a - static_cast<int32_t>(gp_runtime);
                    core.write32(P, (insn & 0xFFFF0000u) | (static_cast<uint32_t>(v) & 0xFFFFu));
                    break;
                }
                case kRMipsPc16: {
                    const uint32_t insn = core.read32(P);
                    const int32_t  a    = static_cast<int16_t>(insn & 0xFFFFu) << 2;
                    const int32_t  rel  = (static_cast<int32_t>(S) + a - static_cast<int32_t>(P + 4u)) >> 2;
                    core.write32(P, (insn & 0xFFFF0000u) | (static_cast<uint32_t>(rel) & 0xFFFFu));
                    break;
                }
                default:
                    (void)core.free_sys_memory(base_addr);
                    return fail("Unsupported MIPS relocation type");
            }
            ++total_relocs;
        }
    }

    // 4. Auto-scan loaded image for Sony 0x41C00000 export tables & 0x41E00000 import tables
    uint32_t exports_linked = 0u;
    uint32_t imports_linked = 0u;
    const uint8_t* const ram = core.ram();
    for (uint32_t off = 0u; off + 24u <= image_size; off += 4u) {
        const uint32_t addr = base_addr + off;
        const uint32_t w    = rd32(ram + addr);
        if (w == IopCore::kExportMagic && rd32(ram + addr + 4u) == 0u &&
            is_printable_lib_name(ram + addr + 12u)) {
            if (core.register_export_table(addr)) {
                ++exports_linked;
            }
        } else if (w == IopCore::kImportMagic && rd32(ram + addr + 4u) == 0u &&
                   is_printable_lib_name(ram + addr + 12u) &&
                   off + 28u <= image_size &&
                   rd32(ram + addr + 20u) == 0x03E00008u) {
            if (core.link_import_table(addr)) {
                ++imports_linked;
            }
        }
    }

    // 5. Populate module descriptor & optionally execute module_start(argc, argv)
    auto& mod          = res.module;
    mod.name           = iopmod_name;
    mod.fnv1a_hash     = compute_fnv1a_64(elf_data, elf_size);
    mod.version        = iopmod_ver;
    mod.base_addr      = base_addr;
    mod.image_size     = image_size;
    mod.gp_addr        = gp_runtime;
    mod.text_size      = iopmod_text_size;
    mod.data_size      = iopmod_data_size;
    mod.bss_size       = iopmod_bss_size;
    mod.relocs_applied = total_relocs;
    mod.exports_linked = exports_linked;
    mod.imports_linked = imports_linked;

    if (on_relocated != nullptr) {
        on_relocated(on_relocated_user, mod);
    }

    if (iopmod_entry == 0xFFFFFFFFu) {
        mod.export_only = true;
        mod.entry_addr  = 0xFFFFFFFFu;
        mod.resident    = true;
        res.ok          = true;
        return res;
    }

    mod.entry_addr = iopmod_entry + load_delta;
    if (execute_start) {
        const uint32_t temp_stack = core.alloc_sys_memory(0, 8192u, 0u);
        if (temp_stack == 0u) {
            (void)core.free_sys_memory(base_addr);
            return fail("Out of IOP sysmem for module_start stack");
        }

        // Pack argc / argv into the top of temporary stack area
        uint32_t sp = temp_stack + 8192u - 64u;
        uint32_t argv_ptr = 0u;
        const uint32_t argc = static_cast<uint32_t>(args.size());
        if (argc > 0u) {
            std::vector<uint32_t> str_ptrs(argc, 0u);
            uint32_t cursor = temp_stack + 256u;
            for (std::size_t i = 0u; i < args.size(); ++i) {
                str_ptrs[i] = cursor;
                const std::size_t len = args[i].size() + 1u;
                (void)core.write_bytes(cursor, args[i].c_str(), len);
                cursor = align_up(cursor + static_cast<uint32_t>(len), 4u);
            }
            argv_ptr = cursor;
            for (std::size_t i = 0u; i < args.size(); ++i) {
                core.write32(argv_ptr + static_cast<uint32_t>(i * 4u), str_ptrs[i]);
            }
            core.write32(argv_ptr + static_cast<uint32_t>(args.size() * 4u), 0u);
        }

        R3000aState start_state{};
        const uint32_t rc = jit.call_guest_function(
            core, start_state, mod.entry_addr, sp, gp_runtime, argc, argv_ptr);
        (void)core.free_sys_memory(temp_stack);

        mod.start_return_code = static_cast<int32_t>(rc);
        mod.resident          = ((rc & 3u) == 0u); // MODULE_RESIDENT_END (0) vs MODULE_NO_RESIDENT_END (1)
    } else {
        mod.resident = true;
    }

    res.ok = true;
    return res;
}

IoprpLoadResult IrxLoader::load_ioprp(
    IopCore&         core,
    R3000aMiniJit&   jit,
    const uint8_t*   img_data,
    std::size_t      img_size,
    PreStartCallback on_relocated,
    void*            on_relocated_user)
{
    IoprpLoadResult res{};
    if (img_data == nullptr || img_size < 32u) {
        res.error = "IOPRP image too small";
        return res;
    }

    // Locate ROMDIR by scanning 16-byte aligned boundaries for "RESET\0\0\0\0\0"
    std::size_t romdir_off = std::string::npos;
    for (std::size_t off = 0u; off + 16u <= img_size; off += 16u) {
        if (std::memcmp(img_data + off, "RESET\0\0\0\0\0", 10u) == 0) {
            romdir_off = off;
            break;
        }
    }
    if (romdir_off == std::string::npos) {
        res.error = "ROMDIR RESET entry not found in IOPRP image";
        return res;
    }

    // Parse 16-byte RomDirEntry records: char name[10]; uint16_t ext_info_size; uint32_t file_size;
    uint32_t data_cursor = 0u;
    for (std::size_t pos = romdir_off; pos + 16u <= img_size; pos += 16u) {
        const uint8_t* rec = img_data + pos;
        if (rec[0] == 0u) break;

        std::string name;
        for (std::size_t i = 0u; i < 10u && rec[i] != 0u; ++i) {
            name.push_back(static_cast<char>(rec[i]));
        }
        const uint16_t ext_sz  = rd16(rec + 10u);
        const uint32_t file_sz = rd32(rec + 12u);

        RomDirEntryInfo info{};
        info.name          = name;
        info.file_offset   = data_cursor;
        info.file_size     = file_sz;
        info.ext_info_size = ext_sz;

        const std::string upper = to_upper_ascii(name);
        if (upper != "RESET" && upper != "ROMDIR" && upper != "EXTINFO") {
            if (is_standard_bios_hle_module(upper)) {
                info.satisfied_by_hle = true;
                res.hle_intercepted_modules.push_back(upper);
            } else if (file_sz >= 52u && static_cast<std::size_t>(data_cursor) + file_sz <= img_size &&
                       img_data[data_cursor] == 0x7Fu && img_data[data_cursor + 1u] == 'E' &&
                       img_data[data_cursor + 2u] == 'L' && img_data[data_cursor + 3u] == 'F') {
                IrxLoadResult loaded = load_irx(core, jit, img_data + data_cursor, file_sz,
                                                {}, true, on_relocated, on_relocated_user);
                if (!loaded.ok) {
                    res.error = "Failed loading custom IRX '" + name + "': " + loaded.error;
                    return res;
                }
                info.loaded_as_irx = true;
                res.loaded_custom_modules.push_back(std::move(loaded.module));
            }
        }

        res.entries.push_back(std::move(info));
        data_cursor += align_up(file_sz, 16u);
    }

    res.ok = true;
    return res;
}

} // namespace ps2::iop
