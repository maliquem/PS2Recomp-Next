// src/iop_hle/mc_pad_hle.cpp
#include "iop_hle/mc_pad_hle.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstring>
#include <fstream>

namespace ps2::iop {

namespace {

inline constexpr uint32_t kFatFree      = 0x7FFFFFFFu;
inline constexpr uint32_t kFatEof       = 0xFFFFFFFFu;
inline constexpr uint32_t kFatAllocBit  = 0x80000000u;
inline constexpr uint32_t kFatNextMask  = 0x7FFFFFFFu;

inline constexpr uint16_t kDirModeFile  = 0x8417u; // EXISTS | FILE | R/W/X
inline constexpr uint16_t kDirModeDir   = 0x8427u; // EXISTS | DIR  | R/W/X
inline constexpr uint16_t kDirModeExists = 0x8000u;
inline constexpr uint16_t kDirModeIsDir  = 0x0020u;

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
inline void wr16(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}
inline void wr32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

[[nodiscard]] inline std::size_t cstr_len_bounded(const char* s, std::size_t max_len) noexcept {
    std::size_t n = 0u;
    while (n < max_len && s[n] != '\0') ++n;
    return n;
}

[[nodiscard]] std::vector<std::string> split_mc_path(std::string_view path) {
    std::vector<std::string> parts;
    std::size_t i = 0u;
    while (i < path.size()) {
        while (i < path.size() && (path[i] == '/' || path[i] == '\\')) ++i;
        if (i >= path.size()) break;
        const std::size_t start = i;
        while (i < path.size() && path[i] != '/' && path[i] != '\\') ++i;
        parts.emplace_back(path.substr(start, i - start));
    }
    return parts;
}

[[nodiscard]] bool sanitize_host_relpath(std::string_view path, std::filesystem::path& out_rel) {
    out_rel.clear();
    for (const auto& seg : split_mc_path(path)) {
        if (seg == "." || seg == "..") return false;
        out_rel /= seg;
    }
    return true;
}

void make_mc_dir_entry(uint8_t out[512], uint16_t mode, uint32_t length, uint32_t cluster, std::string_view name) noexcept {
    std::memset(out, 0, 512u);
    wr16(out + 0u, mode);
    wr32(out + 4u, length);
    wr32(out + 16u, cluster);
    const std::size_t n = std::min<std::size_t>(name.size(), 31u);
    if (n > 0u) std::memcpy(out + 64u, name.data(), n);
    out[64u + n] = '\0';
}

} // namespace

// ============================================================================
// Authentic Sony PS2 128-Byte Hamming ECC (SEC-DED)
// ============================================================================
void McServHle::compute_ecc_128(const uint8_t* data128, uint8_t out_ecc3[3]) noexcept {
    uint8_t cp = 0u;
    uint8_t lp_odd  = 0u;
    uint8_t lp_even = 0u;

    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint8_t b = data128[i];
        // Intra-byte column parities (CP0..CP5)
        if ((std::popcount(static_cast<unsigned>(b & 0xAAu)) & 1) != 0) cp ^= 0x01u;
        if ((std::popcount(static_cast<unsigned>(b & 0x55u)) & 1) != 0) cp ^= 0x02u;
        if ((std::popcount(static_cast<unsigned>(b & 0xCCu)) & 1) != 0) cp ^= 0x04u;
        if ((std::popcount(static_cast<unsigned>(b & 0x33u)) & 1) != 0) cp ^= 0x08u;
        if ((std::popcount(static_cast<unsigned>(b & 0xF0u)) & 1) != 0) cp ^= 0x10u;
        if ((std::popcount(static_cast<unsigned>(b & 0x0Fu)) & 1) != 0) cp ^= 0x20u;

        // Inter-byte line parities (LP0..LP6 odd & even)
        if ((std::popcount(static_cast<unsigned>(b)) & 1) != 0) {
            lp_odd  ^= static_cast<uint8_t>(i & 0x7Fu);
            lp_even ^= static_cast<uint8_t>((~i) & 0x7Fu);
        }
    }

    out_ecc3[0] = cp;
    out_ecc3[1] = lp_odd & 0x7Fu;
    out_ecc3[2] = lp_even & 0x7Fu;
}

McEccStatus McServHle::verify_and_correct_ecc_128(uint8_t* data128, uint8_t ecc3[3]) noexcept {
    uint8_t calc[3]{};
    compute_ecc_128(data128, calc);

    const uint8_t d0 = static_cast<uint8_t>(ecc3[0] ^ calc[0]);
    const uint8_t d1 = static_cast<uint8_t>(ecc3[1] ^ calc[1]);
    const uint8_t d2 = static_cast<uint8_t>(ecc3[2] ^ calc[2]);

    if ((d0 | d1 | d2) == 0u) {
        return McEccStatus::Ok;
    }

    // Check single-bit error in 128-byte data payload:
    // Each complementary parity pair (CP0^CP1, CP2^CP3, CP4^CP5, LP_odd^LP_even) must be all 1s!
    const bool col_single = (((d0 & 0x01u) ^ ((d0 >> 1u) & 0x01u)) == 1u) &&
                            ((((d0 >> 2u) & 0x01u) ^ ((d0 >> 3u) & 0x01u)) == 1u) &&
                            ((((d0 >> 4u) & 0x01u) ^ ((d0 >> 5u) & 0x01u)) == 1u);
    if (col_single && ((d1 ^ d2) & 0x7Fu) == 0x7Fu) {
        const uint32_t byte_idx = d1 & 0x7Fu;
        const uint32_t bit_idx  = ((d0 & 0x01u) ? 1u : 0u) |
                                  ((d0 & 0x04u) ? 2u : 0u) |
                                  ((d0 & 0x10u) ? 4u : 0u);
        data128[byte_idx] ^= static_cast<uint8_t>(1u << bit_idx);
        return McEccStatus::CorrectedSingleBit;
    }

    // Single-bit error in the 3-byte ECC itself
    const int total_diff_bits = std::popcount(static_cast<unsigned>(d0)) +
                                std::popcount(static_cast<unsigned>(d1)) +
                                std::popcount(static_cast<unsigned>(d2));
    if (total_diff_bits == 1) {
        ecc3[0] = calc[0];
        ecc3[1] = calc[1];
        ecc3[2] = calc[2];
        return McEccStatus::CorrectedEccBit;
    }

    return McEccStatus::Uncorrectable;
}

void McServHle::compute_page_ecc(uint8_t* page528) noexcept {
    uint8_t* spare = page528 + kPageDataBytes;
    for (uint32_t q = 0u; q < 4u; ++q) {
        compute_ecc_128(page528 + q * 128u, spare + q * 3u);
    }
    spare[12] = 0xFFu;
    spare[13] = 0xFFu;
    spare[14] = 0xFFu;
    spare[15] = 0xFFu;
}

McEccStatus McServHle::verify_page_ecc(uint8_t* page528) noexcept {
    uint8_t* spare = page528 + kPageDataBytes;
    McEccStatus worst = McEccStatus::Ok;
    for (uint32_t q = 0u; q < 4u; ++q) {
        const McEccStatus st = verify_and_correct_ecc_128(page528 + q * 128u, spare + q * 3u);
        if (st == McEccStatus::Uncorrectable) return McEccStatus::Uncorrectable;
        if (st != McEccStatus::Ok && worst == McEccStatus::Ok) worst = st;
    }
    return worst;
}

// ============================================================================
// Card Mount / Format / Low-Level Page & FAT Operations
// ============================================================================
McServHle::CardSlot* McServHle::get_card(uint32_t port, uint32_t slot) noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return nullptr;
    return &cards_[port][slot];
}

const McServHle::CardSlot* McServHle::get_card(uint32_t port, uint32_t slot) const noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return nullptr;
    return &cards_[port][slot];
}

void McServHle::write_page_data(CardSlot& c, uint32_t page_idx, const uint8_t* data512) noexcept {
    if (page_idx >= kTotalPages || c.image.size() < kCardImageBytes) return;
    uint8_t* p = c.image.data() + static_cast<std::size_t>(page_idx) * kPageTotalBytes;
    std::memcpy(p, data512, kPageDataBytes);
    compute_page_ecc(p);
    c.dirty = true;
}

void McServHle::read_page_data(const CardSlot& c, uint32_t page_idx, uint8_t* out512) const noexcept {
    if (page_idx >= kTotalPages || c.image.size() < kCardImageBytes) {
        std::memset(out512, 0, kPageDataBytes);
        return;
    }
    const uint8_t* p = c.image.data() + static_cast<std::size_t>(page_idx) * kPageTotalBytes;
    std::memcpy(out512, p, kPageDataBytes);
}

uint32_t McServHle::fat_get(const CardSlot& c, uint32_t alloc_cluster) const noexcept {
    if (alloc_cluster >= kAllocEnd) return kFatEof;
    const uint32_t fat_cluster_idx = alloc_cluster / 256u;
    const uint32_t entry_in_cluster = alloc_cluster % 256u;
    const uint32_t abs_page = (kFatStartCluster + fat_cluster_idx) * kPagesPerCluster + (entry_in_cluster / 128u);
    const uint32_t byte_off = (entry_in_cluster % 128u) * 4u;
    uint8_t page[kPageDataBytes]{};
    read_page_data(c, abs_page, page);
    return rd32(page + byte_off);
}

void McServHle::fat_set(CardSlot& c, uint32_t alloc_cluster, uint32_t val) noexcept {
    if (alloc_cluster >= kAllocEnd) return;
    const uint32_t fat_cluster_idx = alloc_cluster / 256u;
    const uint32_t entry_in_cluster = alloc_cluster % 256u;
    const uint32_t abs_page = (kFatStartCluster + fat_cluster_idx) * kPagesPerCluster + (entry_in_cluster / 128u);
    const uint32_t byte_off = (entry_in_cluster % 128u) * 4u;
    uint8_t page[kPageDataBytes]{};
    read_page_data(c, abs_page, page);
    wr32(page + byte_off, val);
    write_page_data(c, abs_page, page);
}

uint32_t McServHle::fat_alloc_cluster(CardSlot& c) noexcept {
    for (uint32_t cl = 1u; cl < kAllocEnd; ++cl) {
        if (fat_get(c, cl) == kFatFree) {
            fat_set(c, cl, kFatEof);
            uint8_t zero[kPageDataBytes]{};
            const uint32_t abs_p = (kAllocOffset + cl) * kPagesPerCluster;
            write_page_data(c, abs_p, zero);
            write_page_data(c, abs_p + 1u, zero);
            return cl;
        }
    }
    return 0xFFFFFFFFu;
}

void McServHle::fat_free_chain(CardSlot& c, uint32_t start_cluster) noexcept {
    uint32_t cur = start_cluster;
    uint32_t guard = 0u;
    while (cur < kAllocEnd && guard++ < kAllocEnd) {
        const uint32_t val = fat_get(c, cur);
        fat_set(c, cur, kFatFree);
        if (val == kFatEof || (val & kFatAllocBit) == 0u) break;
        cur = val & kFatNextMask;
    }
}

uint32_t McServHle::count_free_clusters(const CardSlot& c) const noexcept {
    uint32_t free_cnt = 0u;
    for (uint32_t cl = 0u; cl < kAllocEnd; ++cl) {
        if (fat_get(c, cl) == kFatFree) ++free_cnt;
    }
    return free_cnt;
}

bool McServHle::format_card(uint32_t port, uint32_t slot) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr) return false;

    c->mode = McCardMode::Ps2Image;
    c->image.assign(kCardImageBytes, 0xFFu);

    // Initialize every page with valid ECC over erased 0xFF data
    for (uint32_t p = 0u; p < kTotalPages; ++p) {
        compute_page_ecc(c->image.data() + static_cast<std::size_t>(p) * kPageTotalBytes);
    }

    // 1. Write Sony PS2 Superblock (Page 0)
    uint8_t sb[kPageDataBytes]{};
    static constexpr char kMagic[] = "Sony PS2 Memory Card Format 1.2.0.0";
    std::memcpy(sb, kMagic, sizeof(kMagic) - 1u);
    wr16(sb + 40u, static_cast<uint16_t>(kPageDataBytes));    // page_len = 512
    wr16(sb + 42u, static_cast<uint16_t>(kPagesPerCluster));  // pages_per_cluster = 2
    wr16(sb + 44u, static_cast<uint16_t>(kPagesPerBlock));    // pages_per_block = 16
    wr16(sb + 46u, 0xFF00u);
    wr32(sb + 48u, kTotalClusters);                           // clusters_per_card = 8192
    wr32(sb + 52u, kAllocOffset);                             // alloc_offset = 41
    wr32(sb + 56u, kAllocEnd);                                // alloc_end = 8135
    wr32(sb + 60u, 0u);                                       // rootdir_cluster = 0
    wr32(sb + 64u, 1023u);                                    // backup_block1
    wr32(sb + 68u, 1022u);                                    // backup_block2
    wr32(sb + 80u, kIndirectFatCluster);                      // ifc_list[0] = 8
    for (uint32_t i = 1u; i < 32u; ++i) wr32(sb + 80u + i * 4u, 0xFFFFFFFFu);
    for (uint32_t i = 0u; i < 32u; ++i) wr32(sb + 208u + i * 4u, 0xFFFFFFFFu); // bad_block_list
    sb[336] = 2u;     // card_type = PS2
    sb[337] = 0x2Bu;  // card_flags = ECC | NO_BAD_BLOCK | ERASED_FF
    write_page_data(*c, 0u, sb);

    // 2. Write Indirect FAT cluster (cluster 8) pointing to FAT clusters 9..40
    uint8_t ifc_p0[kPageDataBytes]{};
    uint8_t ifc_p1[kPageDataBytes]{};
    std::memset(ifc_p0, 0xFF, sizeof(ifc_p0));
    std::memset(ifc_p1, 0xFF, sizeof(ifc_p1));
    for (uint32_t i = 0u; i < kFatClusterCount; ++i) {
        wr32(ifc_p0 + i * 4u, kFatStartCluster + i);
    }
    write_page_data(*c, kIndirectFatCluster * kPagesPerCluster + 0u, ifc_p0);
    write_page_data(*c, kIndirectFatCluster * kPagesPerCluster + 1u, ifc_p1);

    // 3. Initialize FAT clusters (9..40): cluster 0 = EOF (root dir), clusters 1..8134 = FREE
    uint8_t fat_page[kPageDataBytes]{};
    for (uint32_t fc = 0u; fc < kFatClusterCount; ++fc) {
        for (uint32_t sub = 0u; sub < kPagesPerCluster; ++sub) {
            for (uint32_t e = 0u; e < 128u; ++e) {
                const uint32_t cl = fc * 256u + sub * 128u + e;
                const uint32_t v = (cl == 0u) ? kFatEof : ((cl < kAllocEnd) ? kFatFree : 0xFFFFFFFFu);
                wr32(fat_page + e * 4u, v);
            }
            write_page_data(*c, (kFatStartCluster + fc) * kPagesPerCluster + sub, fat_page);
        }
    }

    // 4. Initialize Root Directory (alloc cluster 0 -> pages 82, 83): "." and ".."
    uint8_t dot[kPageDataBytes]{};
    uint8_t dotdot[kPageDataBytes]{};
    make_mc_dir_entry(dot,    kDirModeDir, 2u, 0u, ".");
    make_mc_dir_entry(dotdot, kDirModeDir, 0u, 0u, "..");
    write_page_data(*c, kAllocOffset * kPagesPerCluster + 0u, dot);
    write_page_data(*c, kAllocOffset * kPagesPerCluster + 1u, dotdot);

    c->formatted = true;
    c->dirty     = true;
    return true;
}

bool McServHle::mount_ps2_card(uint32_t port, uint32_t slot, const std::filesystem::path& image_path, bool create_if_missing) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr) return false;
    c->backing_path = image_path;

    std::error_code ec;
    if (std::filesystem::exists(image_path, ec) && std::filesystem::file_size(image_path, ec) == kCardImageBytes) {
        std::ifstream f(image_path, std::ios::binary);
        if (!f.is_open()) return false;
        c->image.resize(kCardImageBytes);
        f.read(reinterpret_cast<char*>(c->image.data()), static_cast<std::streamsize>(kCardImageBytes));
        if (static_cast<std::size_t>(f.gcount()) != kCardImageBytes) return false;
        c->mode      = McCardMode::Ps2Image;
        c->formatted = (std::memcmp(c->image.data(), "Sony PS2 Memory Card Format", 27u) == 0);
        c->dirty     = false;
        return true;
    }

    if (!create_if_missing) return false;
    if (!format_card(port, slot)) return false;
    return flush(port, slot);
}

bool McServHle::mount_folder_card(uint32_t port, uint32_t slot, const std::filesystem::path& host_folder) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr) return false;
    std::error_code ec;
    std::filesystem::create_directories(host_folder, ec);
    if (ec) return false;
    c->mode         = McCardMode::VirtualFolder;
    c->backing_path = host_folder;
    c->image.clear();
    c->formatted    = true;
    c->dirty        = false;
    return true;
}

void McServHle::unmount_card(uint32_t port, uint32_t slot) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr) return;
    if (c->mode == McCardMode::Ps2Image && c->dirty && !c->backing_path.empty()) {
        (void)flush(port, slot);
    }
    *c = CardSlot{};
}

bool McServHle::flush(uint32_t port, uint32_t slot) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr) return false;
    if (c->mode != McCardMode::Ps2Image || c->backing_path.empty()) return true;
    std::ofstream f(c->backing_path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f.write(reinterpret_cast<const char*>(c->image.data()), static_cast<std::streamsize>(c->image.size()));
    if (!f.good()) return false;
    c->dirty = false;
    return true;
}

uint8_t* McServHle::raw_page_ptr(uint32_t port, uint32_t slot, uint32_t page_idx) noexcept {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr || c->mode != McCardMode::Ps2Image || page_idx >= kTotalPages) return nullptr;
    return c->image.data() + static_cast<std::size_t>(page_idx) * kPageTotalBytes;
}

const uint8_t* McServHle::raw_card_data(uint32_t port, uint32_t slot) const noexcept {
    const CardSlot* c = get_card(port, slot);
    return (c != nullptr && c->mode == McCardMode::Ps2Image) ? c->image.data() : nullptr;
}

std::size_t McServHle::raw_card_size(uint32_t port, uint32_t slot) const noexcept {
    const CardSlot* c = get_card(port, slot);
    return (c != nullptr && c->mode == McCardMode::Ps2Image) ? c->image.size() : 0u;
}

// ============================================================================
// .ps2 Image Directory Traversal & Allocation
// ============================================================================
bool McServHle::find_dir_entry_in_dir(
    const CardSlot& c, uint32_t dir_cluster, std::string_view name,
    uint32_t& out_entry_page, uint8_t out_entry512[512]) const noexcept
{
    uint32_t cur = dir_cluster;
    uint32_t total_entries = 0u;
    uint32_t seen = 0u;
    uint32_t guard = 0u;
    while (cur < kAllocEnd && guard++ < kAllocEnd) {
        const uint32_t base_p = (kAllocOffset + cur) * kPagesPerCluster;
        for (uint32_t sub = 0u; sub < kPagesPerCluster; ++sub) {
            uint8_t ent[kPageDataBytes]{};
            read_page_data(c, base_p + sub, ent);
            if (seen == 0u) {
                total_entries = rd32(ent + 4u);
            }
            if (seen >= total_entries) return false;
            const uint16_t mode = rd16(ent + 0u);
            if ((mode & kDirModeExists) != 0u) {
                const char* ename = reinterpret_cast<const char*>(ent + 64u);
                if (std::string_view(ename, cstr_len_bounded(ename, 32u)) == name) {
                    out_entry_page = base_p + sub;
                    std::memcpy(out_entry512, ent, kPageDataBytes);
                    return true;
                }
            }
            ++seen;
        }
        const uint32_t fv = fat_get(c, cur);
        if (fv == kFatEof || (fv & kFatAllocBit) == 0u) break;
        cur = fv & kFatNextMask;
    }
    return false;
}

bool McServHle::resolve_parent_dir(
    const CardSlot& c, std::string_view path,
    uint32_t& out_parent_cluster, uint32_t& out_parent_entry_page, std::string& out_leaf) const
{
    const auto parts = split_mc_path(path);
    if (parts.empty()) return false;
    out_leaf = parts.back();

    uint32_t cur_cluster = 0u;
    uint32_t cur_header_page = kAllocOffset * kPagesPerCluster;
    for (std::size_t i = 0u; i + 1u < parts.size(); ++i) {
        uint32_t ep = 0u;
        uint8_t ent[kPageDataBytes]{};
        if (!find_dir_entry_in_dir(c, cur_cluster, parts[i], ep, ent)) return false;
        if ((rd16(ent + 0u) & kDirModeIsDir) == 0u) return false;
        cur_cluster     = rd32(ent + 16u);
        cur_header_page = (kAllocOffset + cur_cluster) * kPagesPerCluster;
    }
    out_parent_cluster    = cur_cluster;
    out_parent_entry_page = cur_header_page;
    return true;
}

bool McServHle::append_dir_entry(
    CardSlot& c, uint32_t dir_cluster, uint32_t dir_header_page,
    const uint8_t entry512[512], uint32_t& out_entry_page) noexcept
{
    uint8_t hdr[kPageDataBytes]{};
    read_page_data(c, dir_header_page, hdr);
    const uint32_t total_entries = rd32(hdr + 4u);

    // Check for a deleted slot inside existing directory chain first
    uint32_t cur = dir_cluster;
    uint32_t last_cluster = dir_cluster;
    uint32_t idx = 0u;
    uint32_t guard = 0u;
    while (cur < kAllocEnd && guard++ < kAllocEnd) {
        last_cluster = cur;
        const uint32_t base_p = (kAllocOffset + cur) * kPagesPerCluster;
        for (uint32_t sub = 0u; sub < kPagesPerCluster; ++sub) {
            if (idx < total_entries) {
                uint8_t ent[kPageDataBytes]{};
                read_page_data(c, base_p + sub, ent);
                if ((rd16(ent + 0u) & kDirModeExists) == 0u) {
                    write_page_data(c, base_p + sub, entry512);
                    out_entry_page = base_p + sub;
                    return true;
                }
            } else {
                // Free page at end of current cluster!
                write_page_data(c, base_p + sub, entry512);
                wr32(hdr + 4u, total_entries + 1u);
                write_page_data(c, dir_header_page, hdr);
                out_entry_page = base_p + sub;
                return true;
            }
            ++idx;
        }
        const uint32_t fv = fat_get(c, cur);
        if (fv == kFatEof || (fv & kFatAllocBit) == 0u) break;
        cur = fv & kFatNextMask;
    }

    // Allocate a new cluster for this directory
    const uint32_t new_cl = fat_alloc_cluster(c);
    if (new_cl == 0xFFFFFFFFu) return false;
    fat_set(c, last_cluster, kFatAllocBit | new_cl);

    const uint32_t new_page = (kAllocOffset + new_cl) * kPagesPerCluster;
    write_page_data(c, new_page, entry512);
    wr32(hdr + 4u, total_entries + 1u);
    write_page_data(c, dir_header_page, hdr);
    out_entry_page = new_page;
    return true;
}

// ============================================================================
// High-Level McServ Operations (Both .ps2 Image & Virtual Folder Modes)
// ============================================================================
bool McServHle::wildcard_match(std::string_view pattern, std::string_view text) noexcept {
    std::size_t p = 0u, t = 0u;
    std::size_t star_p = std::string_view::npos, star_t = 0u;
    while (t < text.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
            ++p; ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star_p = p++;
            star_t = t;
        } else if (star_p != std::string_view::npos) {
            p = star_p + 1u;
            t = ++star_t;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

int32_t McServHle::mkdir(uint32_t port, uint32_t slot, std::string_view path) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr || c->mode == McCardMode::Unmounted || !c->formatted) return -2;

    if (c->mode == McCardMode::VirtualFolder) {
        std::filesystem::path rel;
        if (!sanitize_host_relpath(path, rel) || rel.empty()) return -4;
        std::error_code ec;
        const auto target = c->backing_path / rel;
        if (std::filesystem::exists(target, ec)) return -4; // EEXIST
        return std::filesystem::create_directories(target, ec) ? 0 : -5;
    }

    uint32_t parent_cl = 0u, parent_hdr = 0u;
    std::string leaf;
    if (!resolve_parent_dir(*c, path, parent_cl, parent_hdr, leaf)) return -4;

    uint32_t dummy_p = 0u;
    uint8_t dummy_e[kPageDataBytes]{};
    if (find_dir_entry_in_dir(*c, parent_cl, leaf, dummy_p, dummy_e)) return -4;

    const uint32_t new_cl = fat_alloc_cluster(*c);
    if (new_cl == 0xFFFFFFFFu) return -3; // Full

    // Initialize "." and ".." in new directory cluster
    uint8_t dot[kPageDataBytes]{};
    uint8_t dotdot[kPageDataBytes]{};
    make_mc_dir_entry(dot,    kDirModeDir, 2u, new_cl, ".");
    make_mc_dir_entry(dotdot, kDirModeDir, 0u, parent_cl, "..");
    write_page_data(*c, (kAllocOffset + new_cl) * kPagesPerCluster + 0u, dot);
    write_page_data(*c, (kAllocOffset + new_cl) * kPagesPerCluster + 1u, dotdot);

    uint8_t new_ent[kPageDataBytes]{};
    make_mc_dir_entry(new_ent, kDirModeDir, 2u, new_cl, leaf);
    uint32_t out_ep = 0u;
    return append_dir_entry(*c, parent_cl, parent_hdr, new_ent, out_ep) ? 0 : -3;
}

int32_t McServHle::open(uint32_t port, uint32_t slot, std::string_view path, uint32_t flags) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr || c->mode == McCardMode::Unmounted || !c->formatted) return -2;

    auto alloc_handle = [&](OpenHandle&& h) -> int32_t {
        for (std::size_t i = 0u; i < handles_.size(); ++i) {
            if (!handles_[i].in_use) {
                handles_[i] = std::move(h);
                return static_cast<int32_t>(i);
            }
        }
        const int32_t fd = static_cast<int32_t>(handles_.size());
        handles_.push_back(std::move(h));
        return fd;
    };

    if (c->mode == McCardMode::VirtualFolder) {
        std::filesystem::path rel;
        if (!sanitize_host_relpath(path, rel) || rel.empty()) return -4;
        const auto target = c->backing_path / rel;
        std::error_code ec;
        const bool exists = std::filesystem::exists(target, ec);
        if (!exists) {
            if ((flags & kFlagCreate) == 0u) return -4;
            std::filesystem::create_directories(target.parent_path(), ec);
            std::ofstream create_f(target, std::ios::binary | std::ios::trunc);
            if (!create_f.is_open()) return -5;
        } else if ((flags & kFlagTrunc) != 0u) {
            std::ofstream trunc_f(target, std::ios::binary | std::ios::trunc);
            if (!trunc_f.is_open()) return -5;
        }
        OpenHandle h{};
        h.in_use         = true;
        h.port           = port;
        h.slot           = slot;
        h.flags          = flags;
        h.pos            = 0u;
        h.file_size      = static_cast<uint32_t>(std::filesystem::file_size(target, ec));
        h.host_file_path = target;
        return alloc_handle(std::move(h));
    }

    uint32_t parent_cl = 0u, parent_hdr = 0u;
    std::string leaf;
    if (!resolve_parent_dir(*c, path, parent_cl, parent_hdr, leaf)) return -4;

    uint32_t entry_page = 0u;
    uint8_t  ent[kPageDataBytes]{};
    const bool exists = find_dir_entry_in_dir(*c, parent_cl, leaf, entry_page, ent);

    if (!exists) {
        if ((flags & kFlagCreate) == 0u) return -4;
        make_mc_dir_entry(ent, kDirModeFile, 0u, 0xFFFFFFFFu, leaf);
        if (!append_dir_entry(*c, parent_cl, parent_hdr, ent, entry_page)) return -3;
    } else {
        if ((rd16(ent + 0u) & kDirModeIsDir) != 0u) return -4;
        if ((flags & kFlagTrunc) != 0u) {
            const uint32_t old_cl = rd32(ent + 16u);
            if (old_cl < kAllocEnd) fat_free_chain(*c, old_cl);
            wr32(ent + 4u, 0u);
            wr32(ent + 16u, 0xFFFFFFFFu);
            write_page_data(*c, entry_page, ent);
        }
    }

    OpenHandle h{};
    h.in_use         = true;
    h.port           = port;
    h.slot           = slot;
    h.flags          = flags;
    h.pos            = 0u;
    h.dir_entry_page = entry_page;
    h.file_size      = rd32(ent + 4u);
    h.start_cluster  = rd32(ent + 16u);
    return alloc_handle(std::move(h));
}

int32_t McServHle::close(int32_t fd) {
    if (fd < 0 || static_cast<std::size_t>(fd) >= handles_.size() || !handles_[static_cast<std::size_t>(fd)].in_use) {
        return -9;
    }
    handles_[static_cast<std::size_t>(fd)].in_use = false;
    return 0;
}

int32_t McServHle::seek(int32_t fd, int32_t offset, int32_t origin) {
    if (fd < 0 || static_cast<std::size_t>(fd) >= handles_.size() || !handles_[static_cast<std::size_t>(fd)].in_use) {
        return -9;
    }
    auto& h = handles_[static_cast<std::size_t>(fd)];
    int64_t np = 0;
    if (origin == 0) np = offset;
    else if (origin == 1) np = static_cast<int64_t>(h.pos) + offset;
    else if (origin == 2) np = static_cast<int64_t>(h.file_size) + offset;
    if (np < 0) np = 0;
    if (np > static_cast<int64_t>(h.file_size)) np = static_cast<int64_t>(h.file_size);
    h.pos = static_cast<uint32_t>(np);
    return static_cast<int32_t>(h.pos);
}

int32_t McServHle::read(int32_t fd, void* dst, uint32_t size) {
    if (fd < 0 || static_cast<std::size_t>(fd) >= handles_.size() || !handles_[static_cast<std::size_t>(fd)].in_use) {
        return -9;
    }
    if (size == 0u) return 0;
    if (dst == nullptr) return -5;

    auto& h = handles_[static_cast<std::size_t>(fd)];
    CardSlot* c = get_card(h.port, h.slot);
    if (c == nullptr) return -2;

    if (c->mode == McCardMode::VirtualFolder) {
        std::ifstream f(h.host_file_path, std::ios::binary);
        if (!f.is_open()) return -5;
        f.seekg(static_cast<std::streamoff>(h.pos), std::ios::beg);
        f.read(static_cast<char*>(dst), static_cast<std::streamsize>(size));
        const int32_t got = static_cast<int32_t>(f.gcount());
        h.pos += static_cast<uint32_t>(got);
        return got;
    }

    if (h.pos >= h.file_size || h.start_cluster >= kAllocEnd) return 0;
    const uint32_t to_read = std::min<uint32_t>(size, h.file_size - h.pos);
    const uint32_t cluster_bytes = kPagesPerCluster * kPageDataBytes; // 1024

    // Walk FAT chain to starting cluster
    uint32_t cl_skip = h.pos / cluster_bytes;
    uint32_t cur_cl  = h.start_cluster;
    while (cl_skip > 0u && cur_cl < kAllocEnd) {
        const uint32_t fv = fat_get(*c, cur_cl);
        if (fv == kFatEof || (fv & kFatAllocBit) == 0u) return 0;
        cur_cl = fv & kFatNextMask;
        --cl_skip;
    }

    auto* out = static_cast<uint8_t*>(dst);
    uint32_t remaining = to_read;
    uint32_t off_in_cl = h.pos % cluster_bytes;

    while (remaining > 0u && cur_cl < kAllocEnd) {
        uint8_t cl_buf[kPagesPerCluster * kPageDataBytes]{};
        const uint32_t base_p = (kAllocOffset + cur_cl) * kPagesPerCluster;
        read_page_data(*c, base_p + 0u, cl_buf);
        read_page_data(*c, base_p + 1u, cl_buf + kPageDataBytes);

        const uint32_t chunk = std::min<uint32_t>(remaining, cluster_bytes - off_in_cl);
        std::memcpy(out, cl_buf + off_in_cl, chunk);
        out       += chunk;
        remaining -= chunk;
        h.pos     += chunk;
        off_in_cl  = 0u;

        if (remaining > 0u) {
            const uint32_t fv = fat_get(*c, cur_cl);
            if (fv == kFatEof || (fv & kFatAllocBit) == 0u) break;
            cur_cl = fv & kFatNextMask;
        }
    }
    return static_cast<int32_t>(to_read - remaining);
}

int32_t McServHle::write(int32_t fd, const void* src, uint32_t size) {
    if (fd < 0 || static_cast<std::size_t>(fd) >= handles_.size() || !handles_[static_cast<std::size_t>(fd)].in_use) {
        return -9;
    }
    if (size == 0u) return 0;
    if (src == nullptr) return -5;

    auto& h = handles_[static_cast<std::size_t>(fd)];
    CardSlot* c = get_card(h.port, h.slot);
    if (c == nullptr) return -2;

    if (c->mode == McCardMode::VirtualFolder) {
        std::fstream f(h.host_file_path, std::ios::binary | std::ios::in | std::ios::out);
        if (!f.is_open()) return -5;
        f.seekp(static_cast<std::streamoff>(h.pos), std::ios::beg);
        f.write(static_cast<const char*>(src), static_cast<std::streamsize>(size));
        if (!f.good()) return -5;
        h.pos += size;
        if (h.pos > h.file_size) h.file_size = h.pos;
        return static_cast<int32_t>(size);
    }

    const uint32_t cluster_bytes = kPagesPerCluster * kPageDataBytes; // 1024
    if (h.start_cluster >= kAllocEnd) {
        const uint32_t first = fat_alloc_cluster(*c);
        if (first == 0xFFFFFFFFu) return -3;
        h.start_cluster = first;
    }

    // Walk/grow FAT chain to target cluster for h.pos
    uint32_t target_cl_idx = h.pos / cluster_bytes;
    uint32_t cur_cl = h.start_cluster;
    for (uint32_t i = 0u; i < target_cl_idx; ++i) {
        const uint32_t fv = fat_get(*c, cur_cl);
        if (fv == kFatEof || (fv & kFatAllocBit) == 0u) {
            const uint32_t next = fat_alloc_cluster(*c);
            if (next == 0xFFFFFFFFu) return -3;
            fat_set(*c, cur_cl, kFatAllocBit | next);
            cur_cl = next;
        } else {
            cur_cl = fv & kFatNextMask;
        }
    }

    const auto* in = static_cast<const uint8_t*>(src);
    uint32_t remaining = size;
    uint32_t off_in_cl = h.pos % cluster_bytes;

    while (remaining > 0u) {
        uint8_t cl_buf[kPagesPerCluster * kPageDataBytes]{};
        const uint32_t base_p = (kAllocOffset + cur_cl) * kPagesPerCluster;
        read_page_data(*c, base_p + 0u, cl_buf);
        read_page_data(*c, base_p + 1u, cl_buf + kPageDataBytes);

        const uint32_t chunk = std::min<uint32_t>(remaining, cluster_bytes - off_in_cl);
        std::memcpy(cl_buf + off_in_cl, in, chunk);
        write_page_data(*c, base_p + 0u, cl_buf);
        write_page_data(*c, base_p + 1u, cl_buf + kPageDataBytes);

        in        += chunk;
        remaining -= chunk;
        h.pos     += chunk;
        off_in_cl  = 0u;

        if (remaining > 0u) {
            const uint32_t fv = fat_get(*c, cur_cl);
            if (fv == kFatEof || (fv & kFatAllocBit) == 0u) {
                const uint32_t next = fat_alloc_cluster(*c);
                if (next == 0xFFFFFFFFu) break;
                fat_set(*c, cur_cl, kFatAllocBit | next);
                cur_cl = next;
            } else {
                cur_cl = fv & kFatNextMask;
            }
        }
    }

    if (h.pos > h.file_size) h.file_size = h.pos;
    // Update directory entry metadata (size & start cluster)
    uint8_t ent[kPageDataBytes]{};
    read_page_data(*c, h.dir_entry_page, ent);
    wr32(ent + 4u, h.file_size);
    wr32(ent + 16u, h.start_cluster);
    write_page_data(*c, h.dir_entry_page, ent);

    return static_cast<int32_t>(size - remaining);
}

int32_t McServHle::getdir(
    uint32_t port, uint32_t slot, std::string_view pattern,
    std::vector<McDirEntry>& out_entries, int32_t max_entries)
{
    out_entries.clear();
    const CardSlot* c = get_card(port, slot);
    if (c == nullptr || c->mode == McCardMode::Unmounted || !c->formatted) return -2;

    const auto parts = split_mc_path(pattern);
    std::string leaf_pat = parts.empty() ? "*" : parts.back();
    std::vector<std::string> dir_parts{};
    if (parts.size() > 1u) {
        dir_parts.assign(parts.begin(), parts.end() - 1);
    }

    if (c->mode == McCardMode::VirtualFolder) {
        std::filesystem::path dir = c->backing_path;
        for (const auto& seg : dir_parts) {
            if (seg == "." || seg == "..") return -4;
            dir /= seg;
        }
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) return -4;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            if (ec || static_cast<int32_t>(out_entries.size()) >= max_entries) break;
            const std::string name = de.path().filename().string();
            if (!wildcard_match(leaf_pat, name)) continue;
            McDirEntry entry{};
            entry.name   = name;
            entry.is_dir = de.is_directory(ec);
            entry.attr   = entry.is_dir ? 0x0020u : 0x0010u;
            entry.size   = entry.is_dir ? 0u : static_cast<uint32_t>(de.file_size(ec));
            out_entries.push_back(std::move(entry));
        }
        std::sort(out_entries.begin(), out_entries.end(),
                  [](const McDirEntry& a, const McDirEntry& b) { return a.name < b.name; });
        return static_cast<int32_t>(out_entries.size());
    }

    uint32_t cur_cl = 0u;
    for (const auto& seg : dir_parts) {
        uint32_t ep = 0u;
        uint8_t ent[kPageDataBytes]{};
        if (!find_dir_entry_in_dir(*c, cur_cl, seg, ep, ent)) return -4;
        if ((rd16(ent + 0u) & kDirModeIsDir) == 0u) return -4;
        cur_cl = rd32(ent + 16u);
    }

    uint32_t cur = cur_cl;
    uint32_t total_entries = 0u;
    uint32_t seen = 0u;
    uint32_t guard = 0u;
    while (cur < kAllocEnd && guard++ < kAllocEnd) {
        const uint32_t base_p = (kAllocOffset + cur) * kPagesPerCluster;
        for (uint32_t sub = 0u; sub < kPagesPerCluster; ++sub) {
            uint8_t ent[kPageDataBytes]{};
            read_page_data(*c, base_p + sub, ent);
            if (seen == 0u) total_entries = rd32(ent + 4u);
            if (seen >= total_entries) return static_cast<int32_t>(out_entries.size());
            const uint16_t mode = rd16(ent + 0u);
            if ((mode & kDirModeExists) != 0u) {
                const char* ename = reinterpret_cast<const char*>(ent + 64u);
                const std::string name(ename, cstr_len_bounded(ename, 32u));
                if (name != "." && name != ".." && wildcard_match(leaf_pat, name)) {
                    if (static_cast<int32_t>(out_entries.size()) < max_entries) {
                        McDirEntry de{};
                        de.name   = name;
                        de.size   = rd32(ent + 4u);
                        de.is_dir = (mode & kDirModeIsDir) != 0u;
                        de.attr   = de.is_dir ? 0x0020u : 0x0010u;
                        out_entries.push_back(std::move(de));
                    }
                }
            }
            ++seen;
        }
        const uint32_t fv = fat_get(*c, cur);
        if (fv == kFatEof || (fv & kFatAllocBit) == 0u) break;
        cur = fv & kFatNextMask;
    }
    return static_cast<int32_t>(out_entries.size());
}

int32_t McServHle::remove(uint32_t port, uint32_t slot, std::string_view path) {
    CardSlot* c = get_card(port, slot);
    if (c == nullptr || c->mode == McCardMode::Unmounted || !c->formatted) return -2;

    if (c->mode == McCardMode::VirtualFolder) {
        std::filesystem::path rel;
        if (!sanitize_host_relpath(path, rel) || rel.empty()) return -4;
        std::error_code ec;
        return std::filesystem::remove(c->backing_path / rel, ec) ? 0 : -4;
    }

    uint32_t parent_cl = 0u, parent_hdr = 0u;
    std::string leaf;
    if (!resolve_parent_dir(*c, path, parent_cl, parent_hdr, leaf)) return -4;

    uint32_t entry_page = 0u;
    uint8_t  ent[kPageDataBytes]{};
    if (!find_dir_entry_in_dir(*c, parent_cl, leaf, entry_page, ent)) return -4;

    const uint32_t start_cl = rd32(ent + 16u);
    if (start_cl < kAllocEnd) fat_free_chain(*c, start_cl);
    wr16(ent + 0u, static_cast<uint16_t>(rd16(ent + 0u) & ~kDirModeExists));
    write_page_data(*c, entry_page, ent);
    return 0;
}

bool McServHle::getinfo(uint32_t port, uint32_t slot, McCardInfo& out_info) const {
    out_info = McCardInfo{};
    const CardSlot* c = get_card(port, slot);
    if (c == nullptr || c->mode == McCardMode::Unmounted) return false;
    out_info.card_type = 2; // PS2 Memory Card
    out_info.formatted = c->formatted ? 1 : 0;
    if (c->mode == McCardMode::VirtualFolder) {
        out_info.free_clusters = static_cast<int32_t>(kAllocEnd);
    } else {
        out_info.free_clusters = static_cast<int32_t>(count_free_clusters(*c));
    }
    return true;
}

// ============================================================================
// PadManHle: Lock-Free Seq-Lock DualShock 2 State & VBlank DMA Sync
// ============================================================================
bool PadManHle::open_port(uint32_t port, uint32_t slot, uint32_t ee_dma_buf_phys) noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return false;
    auto& ch = channels_[port][slot];
    ch.ee_dma_buf_phys.store(ee_dma_buf_phys & 0x01FFFFFFu, std::memory_order_release);
    ch.port_open.store(true, std::memory_order_release);
    return true;
}

void PadManHle::close_port(uint32_t port, uint32_t slot) noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return;
    channels_[port][slot].port_open.store(false, std::memory_order_release);
}

void PadManHle::set_host_input(uint32_t port, uint32_t slot, const DualShock2PadState& state) noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return;
    auto& ch = channels_[port][slot];
    const uint32_t s = ch.seq.load(std::memory_order_relaxed);
    ch.seq.store(s + 1u, std::memory_order_release); // odd = write in progress
    std::atomic_thread_fence(std::memory_order_release);
    ch.state = state;
    std::atomic_thread_fence(std::memory_order_release);
    ch.seq.store(s + 2u, std::memory_order_release); // even = stable snapshot
}

DualShock2PadState PadManHle::read_host_input(uint32_t port, uint32_t slot) const noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return DualShock2PadState{};
    const auto& ch = channels_[port][slot];
    DualShock2PadState copy{};
    for (;;) {
        const uint32_t s0 = ch.seq.load(std::memory_order_acquire);
        if ((s0 & 1u) != 0u) continue;
        std::atomic_thread_fence(std::memory_order_acquire);
        copy = ch.state;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t s1 = ch.seq.load(std::memory_order_acquire);
        if (s0 == s1) break;
    }
    return copy;
}

void PadManHle::set_main_mode(uint32_t port, uint32_t slot, uint8_t mode_id, bool lock) noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return;
    auto& ch = channels_[port][slot];
    ch.mode_override.store(mode_id, std::memory_order_release);
    ch.mode_locked.store(lock, std::memory_order_release);
}

void PadManHle::set_actuators(uint32_t port, uint32_t slot, uint8_t small_motor, uint8_t large_motor) noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) return;
    const uint16_t packed = static_cast<uint16_t>(small_motor | (static_cast<uint16_t>(large_motor) << 8u));
    channels_[port][slot].actuators.store(packed, std::memory_order_release);
}

void PadManHle::get_actuators(uint32_t port, uint32_t slot, uint8_t& small_motor, uint8_t& large_motor) const noexcept {
    if (port >= kMaxPorts || slot >= kMaxSlots) {
        small_motor = 0u;
        large_motor = 0u;
        return;
    }
    const uint16_t packed = channels_[port][slot].actuators.load(std::memory_order_acquire);
    small_motor = static_cast<uint8_t>(packed & 0xFFu);
    large_motor = static_cast<uint8_t>((packed >> 8u) & 0xFFu);
}

void PadManHle::vblank_dma_sync(uint8_t* ee_rdram, std::size_t rdram_bytes) const noexcept {
    if (ee_rdram == nullptr || rdram_bytes < kPadPacketSize) return;

    for (uint32_t port = 0u; port < kMaxPorts; ++port) {
        for (uint32_t slot = 0u; slot < kMaxSlots; ++slot) {
            const auto& ch = channels_[port][slot];
            if (!ch.port_open.load(std::memory_order_acquire)) continue;

            const uint32_t phys = ch.ee_dma_buf_phys.load(std::memory_order_acquire);
            if (static_cast<std::size_t>(phys) + kPadPacketSize > rdram_bytes) continue;

            const DualShock2PadState st = read_host_input(port, slot);
            uint8_t pkt[kPadPacketSize]{};

            if (!st.connected) {
                pkt[kOffStatus] = 0xFFu;
            } else {
                const uint8_t override_mode = ch.mode_override.load(std::memory_order_acquire);
                const uint8_t mode = (override_mode != 0u) ? override_mode : st.mode_id;

                pkt[kOffStatus]    = 0x00u;
                pkt[kOffModeId]    = mode;
                pkt[kOffMarker]    = kReadyMarker; // 0x5A
                pkt[kOffButtonsLo] = static_cast<uint8_t>(st.buttons & 0xFFu);
                pkt[kOffButtonsHi] = static_cast<uint8_t>((st.buttons >> 8u) & 0xFFu);

                if (mode == kModeAnalog || mode == kModeDualShock2) {
                    pkt[kOffRx] = st.rx;
                    pkt[kOffRy] = st.ry;
                    pkt[kOffLx] = st.lx;
                    pkt[kOffLy] = st.ly;
                }
                if (mode == kModeDualShock2) {
                    std::memcpy(pkt + kOffPressure, st.pressure.data(), st.pressure.size());
                }
            }

            std::memcpy(ee_rdram + phys, pkt, kPadPacketSize);
        }
    }
}

} // namespace ps2::iop
