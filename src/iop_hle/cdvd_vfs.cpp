// src/iop_hle/cdvd_vfs.cpp
#include "iop_hle/cdvd_vfs.hpp"
#include "common/deflate_codec.hpp"
#include "common/xxh3_64.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>

namespace ps2::iop {

namespace {

inline constexpr uint32_t kFourCcCdzl = 0x63647A6Cu; // 'cdzl'
inline constexpr uint32_t kFourCcZlib = 0x7A6C6962u; // 'zlib'
inline constexpr uint32_t kFourCcDefl = 0x6465666Cu; // 'defl'

inline constexpr uint8_t kCdSyncHeader[12] = {
    0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u
};

[[nodiscard]] inline uint16_t rd16_be(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8u) | p[1]);
}

[[nodiscard]] inline uint32_t rd32_be(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u)  |
           static_cast<uint32_t>(p[3]);
}

[[nodiscard]] inline uint64_t rd48_be(const uint8_t* p) noexcept {
    return (static_cast<uint64_t>(p[0]) << 40u) |
           (static_cast<uint64_t>(p[1]) << 32u) |
           (static_cast<uint64_t>(p[2]) << 24u) |
           (static_cast<uint64_t>(p[3]) << 16u) |
           (static_cast<uint64_t>(p[4]) << 8u)  |
           static_cast<uint64_t>(p[5]);
}

[[nodiscard]] inline uint64_t rd64_be(const uint8_t* p) noexcept {
    return (static_cast<uint64_t>(rd32_be(p)) << 32u) | rd32_be(p + 4u);
}

[[nodiscard]] inline uint32_t rd32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void wr16_be(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[1] = static_cast<uint8_t>(v & 0xFFu);
}

inline void wr32_be(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void wr48_be(uint8_t* p, uint64_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 40u) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 32u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[4] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[5] = static_cast<uint8_t>(v & 0xFFu);
}

inline void wr64_be(uint8_t* p, uint64_t v) noexcept {
    wr32_be(p, static_cast<uint32_t>(v >> 32u));
    wr32_be(p + 4u, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
}

[[nodiscard]] uint16_t compute_crc16_ccitt(const uint8_t* data, std::size_t len) noexcept {
    uint16_t crc = 0xFFFFu;
    for (std::size_t i = 0u; i < len; ++i) {
        crc ^= static_cast<uint16_t>(static_cast<uint16_t>(data[i]) << 8u);
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1u);
        }
    }
    return crc;
}

// MSB-first bitstream reader/writer for MAME CHD v5 compressed map
struct MsbBitReader {
    const uint8_t* data = nullptr;
    std::size_t    size = 0u;
    std::size_t    pos  = 0u;
    uint64_t       buf  = 0u;
    uint32_t       cnt  = 0u;

    inline void fill() noexcept {
        while (cnt <= 56u && pos < size) {
            buf = (buf << 8u) | data[pos++];
            cnt += 8u;
        }
    }

    [[nodiscard]] inline bool read(uint32_t n, uint32_t& out) noexcept {
        if (n == 0u) { out = 0u; return true; }
        if (cnt < n) {
            fill();
            if (cnt < n) return false;
        }
        cnt -= n;
        out = static_cast<uint32_t>((buf >> cnt) & ((1ULL << n) - 1ULL));
        return true;
    }
};

struct MsbBitWriter {
    std::vector<uint8_t> out{};
    uint64_t             buf = 0u;
    uint32_t             cnt = 0u;

    inline void write(uint32_t val, uint32_t n) {
        if (n == 0u) return;
        const uint64_t masked = static_cast<uint64_t>(val) & ((n == 32u) ? 0xFFFFFFFFULL : ((1ULL << n) - 1ULL));
        buf = (buf << n) | masked;
        cnt += n;
        while (cnt >= 8u) {
            cnt -= 8u;
            out.push_back(static_cast<uint8_t>((buf >> cnt) & 0xFFu));
        }
    }

    inline void flush() {
        if (cnt > 0u) {
            out.push_back(static_cast<uint8_t>((buf << (8u - cnt)) & 0xFFu));
            buf = 0u;
            cnt = 0u;
        }
    }
};

// Canonical MSB-first Huffman tree for CHD v5 compression map (16 symbols, max 8 bits)
struct ChdMapHuffman {
    static constexpr std::size_t kMaxSyms = 16u;
    static constexpr uint32_t    kMaxBits = 8u;
    std::array<uint16_t, kMaxBits + 1u> counts{};
    std::array<uint8_t,  kMaxSyms>      symbols{};
    uint32_t                            max_bits = 0u;

    [[nodiscard]] bool build(const uint8_t* lens, std::size_t count) noexcept {
        counts.fill(0u);
        max_bits = 0u;
        std::size_t nz = 0u;
        for (std::size_t i = 0u; i < count; ++i) {
            if (lens[i] > kMaxBits) return false;
            if (lens[i] > 0u) {
                ++counts[lens[i]];
                if (lens[i] > max_bits) max_bits = lens[i];
                ++nz;
            }
        }
        if (nz == 0u) return false;
        std::array<uint16_t, kMaxBits + 1u> off{};
        uint16_t s = 0u;
        for (uint32_t l = 1u; l <= kMaxBits; ++l) {
            off[l] = s;
            s = static_cast<uint16_t>(s + counts[l]);
        }
        for (std::size_t sym = 0u; sym < count; ++sym) {
            if (lens[sym] > 0u) symbols[off[lens[sym]]++] = static_cast<uint8_t>(sym);
        }
        return true;
    }

    [[nodiscard]] bool decode(MsbBitReader& br, uint8_t& out_sym) const noexcept {
        int32_t code = 0, first = 0, index = 0;
        for (uint32_t l = 1u; l <= max_bits; ++l) {
            uint32_t bit = 0u;
            if (!br.read(1u, bit)) return false;
            code |= static_cast<int32_t>(bit);
            const int32_t c = static_cast<int32_t>(counts[l]);
            if (code - c < first) {
                out_sym = symbols[static_cast<std::size_t>(index + (code - first))];
                return true;
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        return false;
    }
};

} // namespace

void CdvdVfs::unmount() {
    format_ = DiscFormat::None;
    in_memory_ = false;
    mem_buf_.clear();
    if (file_.is_open()) file_.close();
    backing_size_  = 0u;
    total_sectors_ = 0u;
    chd_map_.clear();
    chd_lru_map_.clear();
    chd_lru_head_ = -1;
    chd_lru_tail_ = -1;
    chd_cache_hits_   = 0u;
    chd_cache_misses_ = 0u;
    file_index_.clear();
    base_iso_index_.clear();
    overlay_extents_.clear();
    next_overlay_lba_ = kOverlayBaseLba;
}

std::string CdvdVfs::canonicalize_ps2_path(std::string_view raw_path) {
    // Strip optional device prefix (cdrom0:, cdrom:, cdrom1:, host0:, host:)
    const std::size_t colon = raw_path.find(':');
    if (colon != std::string_view::npos) {
        raw_path = raw_path.substr(colon + 1u);
    }

    std::string out;
    out.reserve(raw_path.size());
    bool prev_slash = false;
    for (char c : raw_path) {
        if (c == '\\' || c == '/') {
            if (!out.empty() && !prev_slash) {
                out.push_back('/');
                prev_slash = true;
            }
            continue;
        }
        prev_slash = false;
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }

    // Strip trailing slash
    while (!out.empty() && out.back() == '/') {
        out.pop_back();
    }

    // Strip ISO-9660 ";1" version suffix
    const std::size_t semi = out.rfind(';');
    if (semi != std::string::npos) {
        out.resize(semi);
    }
    return out;
}

bool CdvdVfs::read_backing_bytes(uint64_t offset, void* dst, std::size_t len) {
    if (len == 0u) return true;
    if (offset > backing_size_ || len > backing_size_ - offset) return false;
    if (in_memory_) {
        std::memcpy(dst, mem_buf_.data() + offset, len);
        return true;
    }
    if (!file_.is_open()) return false;
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(len));
    return static_cast<std::size_t>(file_.gcount()) == len;
}

bool CdvdVfs::mount_iso(const std::filesystem::path& path) {
    unmount();
    file_.open(path, std::ios::binary | std::ios::ate);
    if (!file_.is_open()) return false;
    const auto sz = file_.tellg();
    if (sz < static_cast<std::streamoff>(kSectorUserBytes)) { unmount(); return false; }
    backing_size_  = static_cast<uint64_t>(sz);
    total_sectors_ = static_cast<uint32_t>(backing_size_ / kSectorUserBytes);
    in_memory_     = false;
    format_        = DiscFormat::Iso2048;
    (void)parse_iso9660_index();
    return true;
}

bool CdvdVfs::mount_bin(const std::filesystem::path& path) {
    unmount();
    file_.open(path, std::ios::binary | std::ios::ate);
    if (!file_.is_open()) return false;
    const auto sz = file_.tellg();
    if (sz < static_cast<std::streamoff>(kSectorRawBytes)) { unmount(); return false; }
    backing_size_  = static_cast<uint64_t>(sz);
    total_sectors_ = static_cast<uint32_t>(backing_size_ / kSectorRawBytes);
    in_memory_     = false;
    format_        = DiscFormat::BinRaw2352;
    (void)parse_iso9660_index();
    return true;
}

bool CdvdVfs::mount_cue(const std::filesystem::path& cue_path) {
    std::ifstream cf(cue_path);
    if (!cf.is_open()) return false;
    std::string line;
    std::filesystem::path bin_path;
    bool is_2048 = false;
    while (std::getline(cf, line)) {
        const std::size_t fpos = line.find("FILE");
        if (fpos != std::string::npos && bin_path.empty()) {
            const std::size_t q1 = line.find('"', fpos);
            const std::size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1u) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1u) {
                bin_path = cue_path.parent_path() / line.substr(q1 + 1u, q2 - q1 - 1u);
            }
        }
        if (line.find("MODE1/2048") != std::string::npos) {
            is_2048 = true;
        }
    }
    if (bin_path.empty()) return false;
    return is_2048 ? mount_iso(bin_path) : mount_bin(bin_path);
}

bool CdvdVfs::mount_chd(const std::filesystem::path& path) {
    unmount();
    file_.open(path, std::ios::binary | std::ios::ate);
    if (!file_.is_open()) return false;
    const auto sz = file_.tellg();
    if (sz < 124) { unmount(); return false; }
    backing_size_ = static_cast<uint64_t>(sz);
    in_memory_    = false;
    format_       = DiscFormat::ChdV5;
    if (!parse_chd_v5()) { unmount(); return false; }
    (void)parse_iso9660_index();
    return true;
}

bool CdvdVfs::mount_iso_memory(std::vector<uint8_t> data) {
    unmount();
    if (data.size() < kSectorUserBytes) return false;
    mem_buf_       = std::move(data);
    backing_size_  = mem_buf_.size();
    total_sectors_ = static_cast<uint32_t>(backing_size_ / kSectorUserBytes);
    in_memory_     = true;
    format_        = DiscFormat::Iso2048;
    (void)parse_iso9660_index();
    return true;
}

bool CdvdVfs::mount_bin_memory(std::vector<uint8_t> data) {
    unmount();
    if (data.size() < kSectorRawBytes) return false;
    mem_buf_       = std::move(data);
    backing_size_  = mem_buf_.size();
    total_sectors_ = static_cast<uint32_t>(backing_size_ / kSectorRawBytes);
    in_memory_     = true;
    format_        = DiscFormat::BinRaw2352;
    (void)parse_iso9660_index();
    return true;
}

bool CdvdVfs::mount_chd_memory(std::vector<uint8_t> data) {
    unmount();
    if (data.size() < 124u) return false;
    mem_buf_      = std::move(data);
    backing_size_ = mem_buf_.size();
    in_memory_    = true;
    format_       = DiscFormat::ChdV5;
    if (!parse_chd_v5()) { unmount(); return false; }
    (void)parse_iso9660_index();
    return true;
}

// ============================================================================
// MAME CHD v5 Parser & O(1) 64-Hunk LRU Cache
// ============================================================================
void CdvdVfs::init_chd_lru(uint32_t hunk_bytes) {
    chd_lru_map_.clear();
    chd_lru_map_.reserve(kChdLruSlots * 2u);
    for (std::size_t i = 0u; i < kChdLruSlots; ++i) {
        chd_lru_[i].hunk_idx = 0xFFFFFFFFu;
        chd_lru_[i].prev     = (i > 0u) ? static_cast<int32_t>(i - 1u) : -1;
        chd_lru_[i].next     = (i + 1u < kChdLruSlots) ? static_cast<int32_t>(i + 1u) : -1;
        chd_lru_[i].data.assign(hunk_bytes, 0u);
    }
    chd_lru_head_ = 0;
    chd_lru_tail_ = static_cast<int32_t>(kChdLruSlots - 1u);
    chd_comp_scratch_.resize(hunk_bytes + 4096u);
    chd_base_scratch_.resize(hunk_bytes);
    chd_sub_scratch_.resize(hunk_bytes);
}

void CdvdVfs::lru_move_to_front(int32_t slot) noexcept {
    if (slot == chd_lru_head_ || slot < 0) return;
    auto& s = chd_lru_[static_cast<std::size_t>(slot)];
    if (s.prev >= 0) chd_lru_[static_cast<std::size_t>(s.prev)].next = s.next;
    if (s.next >= 0) chd_lru_[static_cast<std::size_t>(s.next)].prev = s.prev;
    if (slot == chd_lru_tail_) chd_lru_tail_ = s.prev;

    s.prev = -1;
    s.next = chd_lru_head_;
    if (chd_lru_head_ >= 0) chd_lru_[static_cast<std::size_t>(chd_lru_head_)].prev = slot;
    chd_lru_head_ = slot;
    if (chd_lru_tail_ < 0) chd_lru_tail_ = slot;
}

bool CdvdVfs::parse_chd_v5() {
    uint8_t hdr[124]{};
    if (!read_backing_bytes(0u, hdr, sizeof(hdr))) return false;
    if (std::memcmp(hdr, "MComprHD", 8u) != 0) return false;
    if (rd32_be(hdr + 8u) != 124u || rd32_be(hdr + 12u) != 5u) return false;

    for (int i = 0; i < 4; ++i) {
        chd_compressors_[i] = rd32_be(hdr + 16u + static_cast<std::size_t>(i) * 4u);
    }
    chd_logical_bytes_ = rd64_be(hdr + 32u);
    chd_map_offset_    = rd64_be(hdr + 40u);
    chd_hunk_bytes_    = rd32_be(hdr + 56u);
    chd_unit_bytes_    = rd32_be(hdr + 60u);

    if (chd_hunk_bytes_ == 0u || chd_unit_bytes_ == 0u || (chd_hunk_bytes_ % chd_unit_bytes_) != 0u) {
        return false;
    }
    if (chd_hunk_bytes_ > 4u * 1024u * 1024u) return false;

    chd_total_hunks_ = static_cast<uint32_t>((chd_logical_bytes_ + chd_hunk_bytes_ - 1u) / chd_hunk_bytes_);
    total_sectors_   = static_cast<uint32_t>(chd_logical_bytes_ / chd_unit_bytes_);
    chd_map_.assign(chd_total_hunks_, ChdMapEntry{});

    if (chd_compressors_[0] == 0u) {
        // Uncompressed v5 map: total_hunks big-endian uint32 block indices
        std::vector<uint8_t> raw_map(static_cast<std::size_t>(chd_total_hunks_) * 4u);
        if (!read_backing_bytes(chd_map_offset_, raw_map.data(), raw_map.size())) return false;
        for (uint32_t h = 0u; h < chd_total_hunks_; ++h) {
            const uint32_t blk = rd32_be(raw_map.data() + static_cast<std::size_t>(h) * 4u);
            if (blk == 0u) {
                chd_map_[h].type = 0xFFu;
            } else {
                chd_map_[h].type   = 4u; // NONE (raw)
                chd_map_[h].offset = static_cast<uint64_t>(blk) * chd_hunk_bytes_;
                chd_map_[h].length = chd_hunk_bytes_;
            }
        }
    } else {
        // Official MAME CHD v5 compressed map (16-byte header + MSB-first Huffman-coded map)
        uint8_t mhdr[16]{};
        if (!read_backing_bytes(chd_map_offset_, mhdr, sizeof(mhdr))) return false;
        const uint32_t map_bytes        = rd32_be(mhdr + 0u);
        const uint64_t first_offset     = rd48_be(mhdr + 4u);
        const uint8_t  length_bits      = mhdr[12];
        const uint8_t  hunk_bits        = mhdr[13];
        const uint8_t  parent_unit_bits = mhdr[14];
        if (map_bytes == 0u || length_bits > 32u || hunk_bits > 32u || parent_unit_bits > 32u) return false;

        std::vector<uint8_t> map_stream(map_bytes);
        if (!read_backing_bytes(chd_map_offset_ + 16u, map_stream.data(), map_bytes)) return false;

        MsbBitReader br{map_stream.data(), map_stream.size(), 0u, 0u, 0u};

        // Import MAME RLE Huffman tree (16 symbols, 4-bit entries, escape=1)
        std::array<uint8_t, 16u> lens{};
        std::size_t cur = 0u;
        while (cur < 16u) {
            uint32_t v = 0u;
            if (!br.read(4u, v)) return false;
            if (v != 1u) {
                lens[cur++] = static_cast<uint8_t>(v);
            } else {
                uint32_t v2 = 0u;
                if (!br.read(4u, v2)) return false;
                if (v2 == 1u) {
                    lens[cur++] = 1u;
                } else {
                    uint32_t rep = 0u;
                    if (!br.read(4u, rep)) return false;
                    rep += 3u;
                    if (cur + rep > 16u) return false;
                    for (uint32_t r = 0u; r < rep; ++r) lens[cur++] = static_cast<uint8_t>(v2);
                }
            }
        }
        ChdMapHuffman tree{};
        if (!tree.build(lens.data(), lens.size())) return false;

        // Pass 1: decode compression type per hunk
        uint8_t last_comp = 0u;
        uint32_t h = 0u;
        while (h < chd_total_hunks_) {
            uint8_t sym = 0u;
            if (!tree.decode(br, sym)) return false;
            if (sym == 7u || sym == 8u) { // RLE_SMALL / RLE_LARGE
                uint32_t extra = 0u;
                if (!br.read(sym == 7u ? 4u : 8u, extra)) return false;
                const uint32_t rep = (sym == 7u) ? (3u + extra) : (3u + 16u + extra);
                if (h + rep > chd_total_hunks_) return false;
                for (uint32_t r = 0u; r < rep; ++r) {
                    chd_map_[h++].type = last_comp;
                }
            } else {
                chd_map_[h++].type = sym;
                last_comp          = sym;
            }
        }

        // Pass 2: decode lengths, offsets & CRC-16
        uint64_t cur_offset  = first_offset;
        uint32_t last_self   = 0u;
        for (uint32_t i = 0u; i < chd_total_hunks_; ++i) {
            auto& e = chd_map_[i];
            if (e.type <= 3u) {
                uint32_t len = 0u, crc = 0u;
                if (!br.read(length_bits, len) || !br.read(16u, crc)) return false;
                e.offset = cur_offset;
                e.length = len;
                e.crc16  = static_cast<uint16_t>(crc);
                cur_offset += len;
            } else if (e.type == 4u) { // COMPRESSION_NONE
                uint32_t crc = 0u;
                if (!br.read(16u, crc)) return false;
                e.offset = cur_offset;
                e.length = chd_hunk_bytes_;
                e.crc16  = static_cast<uint16_t>(crc);
                cur_offset += chd_hunk_bytes_;
            } else if (e.type == 5u) { // COMPRESSION_SELF
                uint32_t self_idx = 0u;
                if (!br.read(hunk_bits, self_idx)) return false;
                last_self = self_idx;
                e.offset  = self_idx;
                e.length  = 0u;
            } else if (e.type == 9u) { // COMPRESSION_SELF_0
                e.type   = 5u;
                e.offset = last_self;
                e.length = 0u;
            } else if (e.type == 10u) { // COMPRESSION_SELF_1
                e.type   = 5u;
                e.offset = ++last_self;
                e.length = 0u;
            } else if (e.type == 6u) { // COMPRESSION_PARENT (skip parent offset bits)
                uint32_t dummy = 0u;
                if (!br.read(parent_unit_bits, dummy)) return false;
                e.type = 0xFFu;
            } else {
                e.type = 0xFFu;
            }
        }
    }

    init_chd_lru(chd_hunk_bytes_);
    return true;
}

bool CdvdVfs::decode_chd_hunk_into(uint32_t hunk_idx, uint8_t* dst, uint32_t depth) {
    if (hunk_idx >= chd_total_hunks_ || depth > 8u) return false;
    const auto& e = chd_map_[hunk_idx];

    if (e.type == 0xFFu) {
        std::memset(dst, 0, chd_hunk_bytes_);
        return true;
    }
    if (e.type == 5u) { // SELF reference
        return decode_chd_hunk_into(static_cast<uint32_t>(e.offset), dst, depth + 1u);
    }
    if (e.type == 4u) { // Raw uncompressed hunk
        return read_backing_bytes(e.offset, dst, chd_hunk_bytes_);
    }
    if (e.type > 3u) return false;

    const uint32_t comp_id = chd_compressors_[e.type];
    if (e.length > chd_comp_scratch_.size()) {
        chd_comp_scratch_.resize(e.length);
    }
    if (!read_backing_bytes(e.offset, chd_comp_scratch_.data(), e.length)) return false;

    if (comp_id == kFourCcZlib || comp_id == kFourCcDefl) {
        std::size_t written = 0u;
        return ps2::common::inflate_raw_deflate_into(
            chd_comp_scratch_.data(), e.length, dst, chd_hunk_bytes_, written) &&
               written == chd_hunk_bytes_;
    }

    if (comp_id == kFourCcCdzl) {
        if ((chd_hunk_bytes_ % kChdCdFrameBytes) != 0u) return false;
        const uint32_t frames      = chd_hunk_bytes_ / kChdCdFrameBytes;
        const uint32_t ecc_bytes   = (frames + 7u) / 8u;
        const uint32_t len_field   = (chd_hunk_bytes_ < 65536u) ? 2u : 3u;
        const uint32_t hdr_bytes   = ecc_bytes + len_field;
        if (e.length < hdr_bytes) return false;

        const uint8_t* const ecc_bitmap = chd_comp_scratch_.data();
        uint32_t base_comp_len = 0u;
        if (len_field == 2u) {
            base_comp_len = rd16_be(chd_comp_scratch_.data() + ecc_bytes);
        } else {
            base_comp_len = (static_cast<uint32_t>(chd_comp_scratch_[ecc_bytes]) << 16u) |
                            (static_cast<uint32_t>(chd_comp_scratch_[ecc_bytes + 1u]) << 8u) |
                            static_cast<uint32_t>(chd_comp_scratch_[ecc_bytes + 2u]);
        }
        if (hdr_bytes + base_comp_len > e.length) return false;

        const std::size_t base_out_expected = static_cast<std::size_t>(frames) * kSectorRawBytes;
        const std::size_t sub_out_expected  = static_cast<std::size_t>(frames) * 96u;
        std::size_t base_written = 0u;
        if (!ps2::common::inflate_raw_deflate_into(
                chd_comp_scratch_.data() + hdr_bytes, base_comp_len,
                chd_base_scratch_.data(), base_out_expected, base_written) ||
            base_written != base_out_expected) {
            return false;
        }

        const uint32_t sub_comp_len = e.length - hdr_bytes - base_comp_len;
        if (sub_comp_len > 0u) {
            std::size_t sub_written = 0u;
            if (!ps2::common::inflate_raw_deflate_into(
                    chd_comp_scratch_.data() + hdr_bytes + base_comp_len, sub_comp_len,
                    chd_sub_scratch_.data(), sub_out_expected, sub_written) ||
                sub_written != sub_out_expected) {
                return false;
            }
        } else {
            std::memset(chd_sub_scratch_.data(), 0, sub_out_expected);
        }

        // Re-interleave frames (2352 raw + 96 subcode) and restore stripped CD sync headers
        for (uint32_t f = 0u; f < frames; ++f) {
            uint8_t* frame_dst = dst + static_cast<std::size_t>(f) * kChdCdFrameBytes;
            std::memcpy(frame_dst, chd_base_scratch_.data() + static_cast<std::size_t>(f) * kSectorRawBytes, kSectorRawBytes);
            if ((ecc_bitmap[f >> 3u] & (1u << (f & 7u))) != 0u) {
                std::memcpy(frame_dst, kCdSyncHeader, sizeof(kCdSyncHeader));
            }
            std::memcpy(frame_dst + kSectorRawBytes, chd_sub_scratch_.data() + static_cast<std::size_t>(f) * 96u, 96u);
        }
        return true;
    }

    return false;
}

const uint8_t* CdvdVfs::fetch_chd_hunk(uint32_t hunk_idx) {
    if (hunk_idx >= chd_total_hunks_) return nullptr;
    const auto it = chd_lru_map_.find(hunk_idx);
    if (it != chd_lru_map_.end()) {
        ++chd_cache_hits_;
        lru_move_to_front(it->second);
        return chd_lru_[static_cast<std::size_t>(it->second)].data.data();
    }

    ++chd_cache_misses_;
    const int32_t victim = chd_lru_tail_;
    auto& slot = chd_lru_[static_cast<std::size_t>(victim)];
    if (slot.hunk_idx != 0xFFFFFFFFu) {
        chd_lru_map_.erase(slot.hunk_idx);
    }
    if (!decode_chd_hunk_into(hunk_idx, slot.data.data())) {
        slot.hunk_idx = 0xFFFFFFFFu;
        return nullptr;
    }
    slot.hunk_idx = hunk_idx;
    chd_lru_map_[hunk_idx] = victim;
    lru_move_to_front(victim);
    return slot.data.data();
}

// ============================================================================
// Sector Decoding & Overlay Reads
// ============================================================================
bool CdvdVfs::extract_user_sector_from_raw2352(const uint8_t* raw, uint8_t* out2048) const noexcept {
    if (std::memcmp(raw, kCdSyncHeader, sizeof(kCdSyncHeader)) == 0) {
        const uint8_t mode = raw[15];
        if (mode == 1u) {
            std::memcpy(out2048, raw + 16u, kSectorUserBytes);
            return true;
        }
        if (mode == 2u) {
            // Mode 2 XA Form 1 (2048 B at +24) and Form 2 (2324 B at +24, first 2048 B for user-data view)
            std::memcpy(out2048, raw + 24u, kSectorUserBytes);
            return true;
        }
    }
    // Fallback: treat +16 as Mode 1 payload
    std::memcpy(out2048, raw + 16u, kSectorUserBytes);
    return true;
}

bool CdvdVfs::read_raw_sector(uint32_t lba, uint8_t* dst, uint32_t& out_bytes) {
    out_bytes = 0u;
    if (dst == nullptr) return false;
    if (lba >= kOverlayBaseLba) {
        if (!read_overlay_sector_2048(lba, dst)) return false;
        out_bytes = kSectorUserBytes;
        return true;
    }
    if (lba >= total_sectors_) return false;
    if (format_ == DiscFormat::Iso2048) {
        if (!read_backing_bytes(static_cast<uint64_t>(lba) * kSectorUserBytes, dst, kSectorUserBytes)) return false;
        out_bytes = kSectorUserBytes;
        return true;
    }
    if (format_ == DiscFormat::BinRaw2352) {
        if (!read_backing_bytes(static_cast<uint64_t>(lba) * kSectorRawBytes, dst, kSectorRawBytes)) return false;
        out_bytes = kSectorRawBytes;
        return true;
    }
    if (format_ == DiscFormat::ChdV5) {
        const uint32_t units_per_hunk = chd_hunk_bytes_ / chd_unit_bytes_;
        const uint32_t hunk_idx       = lba / units_per_hunk;
        const uint32_t unit_in_hunk   = lba % units_per_hunk;
        const uint8_t* hunk           = fetch_chd_hunk(hunk_idx);
        if (hunk == nullptr) return false;
        const uint8_t* unit_ptr = hunk + static_cast<std::size_t>(unit_in_hunk) * chd_unit_bytes_;
        const uint32_t copy_sz  = (chd_unit_bytes_ == kChdCdFrameBytes) ? kSectorRawBytes : chd_unit_bytes_;
        std::memcpy(dst, unit_ptr, copy_sz);
        out_bytes = copy_sz;
        return true;
    }
    return false;
}

bool CdvdVfs::read_disc_sector_2048(uint32_t lba, uint8_t* out2048) {
    if (lba >= total_sectors_) return false;
    if (format_ == DiscFormat::Iso2048) {
        return read_backing_bytes(static_cast<uint64_t>(lba) * kSectorUserBytes, out2048, kSectorUserBytes);
    }
    if (format_ == DiscFormat::BinRaw2352) {
        uint8_t raw[kSectorRawBytes]{};
        if (!read_backing_bytes(static_cast<uint64_t>(lba) * kSectorRawBytes, raw, sizeof(raw))) return false;
        return extract_user_sector_from_raw2352(raw, out2048);
    }
    if (format_ == DiscFormat::ChdV5) {
        const uint32_t units_per_hunk = chd_hunk_bytes_ / chd_unit_bytes_;
        const uint32_t hunk_idx       = lba / units_per_hunk;
        const uint32_t unit_in_hunk   = lba % units_per_hunk;
        const uint8_t* hunk           = fetch_chd_hunk(hunk_idx);
        if (hunk == nullptr) return false;
        const uint8_t* unit_ptr = hunk + static_cast<std::size_t>(unit_in_hunk) * chd_unit_bytes_;
        if (chd_unit_bytes_ == kSectorUserBytes) {
            std::memcpy(out2048, unit_ptr, kSectorUserBytes);
            return true;
        }
        return extract_user_sector_from_raw2352(unit_ptr, out2048);
    }
    return false;
}

bool CdvdVfs::read_overlay_sector_2048(uint32_t lba, uint8_t* out2048) {
    // Binary search sorted overlay_extents_
    auto it = std::upper_bound(
        overlay_extents_.begin(), overlay_extents_.end(), lba,
        [](uint32_t key, const OverlayExtent& ext) { return key < ext.start_lba; });
    if (it == overlay_extents_.begin()) return false;
    --it;
    if (lba < it->start_lba || lba >= it->start_lba + it->sector_cnt) return false;

    const uint64_t file_off = static_cast<uint64_t>(lba - it->start_lba) * kSectorUserBytes;
    std::memset(out2048, 0, kSectorUserBytes);
    if (file_off >= it->byte_size) return true;

    std::ifstream ov(it->host_path, std::ios::binary);
    if (!ov.is_open()) return false;
    ov.seekg(static_cast<std::streamoff>(file_off), std::ios::beg);
    const std::size_t to_read = static_cast<std::size_t>(
        std::min<uint64_t>(kSectorUserBytes, it->byte_size - file_off));
    ov.read(reinterpret_cast<char*>(out2048), static_cast<std::streamsize>(to_read));
    return static_cast<std::size_t>(ov.gcount()) == to_read;
}

bool CdvdVfs::read_sectors(uint32_t lba, uint32_t count, uint8_t* dst) {
    if (count == 0u) return true;
    if (dst == nullptr) return false;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t cur_lba = lba + i;
        uint8_t* const out = dst + static_cast<std::size_t>(i) * kSectorUserBytes;
        const bool ok = (cur_lba >= kOverlayBaseLba)
                            ? read_overlay_sector_2048(cur_lba, out)
                            : read_disc_sector_2048(cur_lba, out);
        if (!ok) return false;
    }
    return true;
}

// ============================================================================
// ISO-9660 Parser & O(1) XXH3-64 File Index + Host Overlay VFS
// ============================================================================
bool CdvdVfs::parse_iso9660_index() {
    file_index_.clear();
    base_iso_index_.clear();
    if (total_sectors_ <= 16u) return false;

    uint8_t pvd[kSectorUserBytes]{};
    if (!read_disc_sector_2048(16u, pvd)) return false;
    if (pvd[0] != 1u || std::memcmp(pvd + 1u, "CD001", 5u) != 0) return false;

    // Root directory record at offset 156
    const uint8_t* root_rec = pvd + 156u;
    if (root_rec[0] < 34u) return false;
    const uint32_t root_lba  = rd32_le(root_rec + 2u);
    const uint32_t root_size = rd32_le(root_rec + 10u);
    index_iso9660_directory(root_lba, root_size, "", 0u);
    base_iso_index_ = file_index_;
    return true;
}

void CdvdVfs::index_iso9660_directory(uint32_t dir_lba, uint32_t dir_size, const std::string& prefix, uint32_t depth) {
    if (dir_size == 0u || depth > 16u || dir_lba >= total_sectors_) return;
    const uint32_t sectors = (dir_size + kSectorUserBytes - 1u) / kSectorUserBytes;
    std::vector<uint8_t> buf(static_cast<std::size_t>(sectors) * kSectorUserBytes);
    for (uint32_t s = 0u; s < sectors; ++s) {
        if (!read_disc_sector_2048(dir_lba + s, buf.data() + static_cast<std::size_t>(s) * kSectorUserBytes)) {
            return;
        }
    }

    std::size_t pos = 0u;
    while (pos < dir_size && pos < buf.size()) {
        const uint8_t rec_len = buf[pos];
        if (rec_len == 0u) {
            // Advance to next 2048-byte sector boundary
            pos = ((pos / kSectorUserBytes) + 1u) * kSectorUserBytes;
            continue;
        }
        if (pos + rec_len > buf.size() || rec_len < 34u) break;

        const uint8_t* rec = buf.data() + pos;
        const uint32_t ext_lba  = rd32_le(rec + 2u);
        const uint32_t data_len = rd32_le(rec + 10u);
        const uint8_t  flags    = rec[25];
        const uint8_t  id_len   = rec[32];

        if (id_len > 0u && static_cast<std::size_t>(33u + id_len) <= rec_len) {
            const uint8_t first_id = rec[33];
            // Skip "." (0x00) and ".." (0x01)
            if (!(id_len == 1u && (first_id == 0x00u || first_id == 0x01u))) {
                std::string raw_name(reinterpret_cast<const char*>(rec + 33u), id_len);
                const std::string full = prefix.empty() ? raw_name : (prefix + "/" + raw_name);
                const std::string canon = canonicalize_ps2_path(full);
                const bool is_dir = (flags & 0x02u) != 0u;

                CdFileEntry entry{};
                entry.canonical_path = canon;
                entry.lba            = ext_lba;
                entry.size           = data_len;
                entry.is_dir         = is_dir;
                entry.is_overlay     = false;

                const uint64_t h = ps2::common::xxh3_64(canon.data(), canon.size());
                file_index_[h].push_back(entry);

                if (is_dir && ext_lba != dir_lba) {
                    index_iso9660_directory(ext_lba, data_len, canon, depth + 1u);
                }
            }
        }
        pos += rec_len;
    }
}

bool CdvdVfs::mount_overlay_dir(const std::filesystem::path& overlay_dir) {
    std::error_code ec;
    if (!std::filesystem::exists(overlay_dir, ec) || !std::filesystem::is_directory(overlay_dir, ec)) {
        return false;
    }

    clear_overlay();
    std::vector<std::filesystem::path> files;
    for (const auto& dir_ent : std::filesystem::recursive_directory_iterator(overlay_dir, ec)) {
        if (ec) break;
        if (dir_ent.is_regular_file(ec)) {
            files.push_back(dir_ent.path());
        }
    }
    std::sort(files.begin(), files.end());

    for (const auto& fpath : files) {
        const auto rel = std::filesystem::relative(fpath, overlay_dir, ec);
        if (ec) continue;
        const uint64_t fsize = std::filesystem::file_size(fpath, ec);
        if (ec || fsize > 0xFFFFFFFFULL) continue;

        const std::string canon = canonicalize_ps2_path(rel.generic_string());
        if (canon.empty()) continue;

        const uint32_t bsz      = static_cast<uint32_t>(fsize);
        const uint32_t sec_cnt  = std::max<uint32_t>(1u, (bsz + kSectorUserBytes - 1u) / kSectorUserBytes);
        const uint32_t virt_lba = next_overlay_lba_;
        next_overlay_lba_ += sec_cnt;

        overlay_extents_.push_back(OverlayExtent{virt_lba, sec_cnt, bsz, fpath});

        CdFileEntry ov_entry{};
        ov_entry.canonical_path    = canon;
        ov_entry.lba               = virt_lba;
        ov_entry.size              = bsz;
        ov_entry.is_dir            = false;
        ov_entry.is_overlay        = true;
        ov_entry.overlay_host_path = fpath;

        const uint64_t h = ps2::common::xxh3_64(canon.data(), canon.size());
        auto& bucket = file_index_[h];
        bool replaced = false;
        for (auto& existing : bucket) {
            if (existing.canonical_path == canon) {
                existing = ov_entry;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            bucket.push_back(std::move(ov_entry));
        }
    }

    return true;
}

void CdvdVfs::clear_overlay() {
    overlay_extents_.clear();
    next_overlay_lba_ = kOverlayBaseLba;
    file_index_       = base_iso_index_;
}

bool CdvdVfs::search_file(std::string_view path, CdFileEntry& out_entry) const {
    const std::string canon = canonicalize_ps2_path(path);
    const uint64_t h = ps2::common::xxh3_64(canon.data(), canon.size());
    const auto it = file_index_.find(h);
    if (it == file_index_.end()) return false;
    for (const auto& ent : it->second) {
        if (ent.canonical_path == canon) {
            out_entry = ent;
            return true;
        }
    }
    return false;
}

void CdvdVfs::attach_to_iop(IopCore& core) noexcept {
    CdvdHostCallbacks cb{};
    cb.user = this;
    cb.search_file = [](void* u, const char* path, uint32_t& out_lba, uint32_t& out_size) -> bool {
        auto* self = static_cast<CdvdVfs*>(u);
        CdFileEntry e{};
        if (!self->search_file(path ? path : "", e)) return false;
        out_lba  = e.lba;
        out_size = e.size;
        return true;
    };
    cb.read_sectors = [](void* u, uint32_t lba, uint32_t count, uint8_t* dst) -> bool {
        auto* self = static_cast<CdvdVfs*>(u);
        return self->read_sectors(lba, count, dst);
    };
    core.set_cdvd_callbacks(cb);
}

// ============================================================================
// Spec-Compliant MAME CHD v5 (cdzl) Builder for Zero-Dependency Verification
// ============================================================================
std::vector<uint8_t> CdvdVfs::build_chd_v5_cdzl_from_bin(
    const uint8_t* raw2352_data,
    std::size_t    raw2352_size,
    uint32_t       frames_per_hunk)
{
    if (raw2352_data == nullptr || raw2352_size < kSectorRawBytes || frames_per_hunk == 0u) {
        return {};
    }

    const uint32_t total_frames = static_cast<uint32_t>(raw2352_size / kSectorRawBytes);
    const uint32_t hunk_bytes   = frames_per_hunk * kChdCdFrameBytes;
    const uint32_t total_hunks  = (total_frames + frames_per_hunk - 1u) / frames_per_hunk;
    const uint64_t logical_bytes = static_cast<uint64_t>(total_frames) * kChdCdFrameBytes;

    struct BuiltHunk {
        std::vector<uint8_t> payload{};
        uint16_t             crc16 = 0u;
    };
    std::vector<BuiltHunk> hunks(total_hunks);

    const uint32_t ecc_bytes = (frames_per_hunk + 7u) / 8u;
    const uint32_t len_field = (hunk_bytes < 65536u) ? 2u : 3u;
    std::vector<uint8_t> raw_uncomp(hunk_bytes);
    std::vector<uint8_t> base_buf(static_cast<std::size_t>(frames_per_hunk) * kSectorRawBytes);
    std::vector<uint8_t> sub_buf(static_cast<std::size_t>(frames_per_hunk) * 96u, 0u);

    uint32_t max_comp_len = 0u;
    for (uint32_t h = 0u; h < total_hunks; ++h) {
        std::vector<uint8_t> ecc_bitmap(ecc_bytes, 0u);
        std::memset(base_buf.data(), 0, base_buf.size());
        std::memset(raw_uncomp.data(), 0, raw_uncomp.size());

        for (uint32_t f = 0u; f < frames_per_hunk; ++f) {
            const uint32_t global_f = h * frames_per_hunk + f;
            uint8_t* bdst = base_buf.data() + static_cast<std::size_t>(f) * kSectorRawBytes;
            uint8_t* udst = raw_uncomp.data() + static_cast<std::size_t>(f) * kChdCdFrameBytes;
            if (global_f < total_frames) {
                const uint8_t* src = raw2352_data + static_cast<std::size_t>(global_f) * kSectorRawBytes;
                std::memcpy(udst, src, kSectorRawBytes);
                std::memcpy(bdst, src, kSectorRawBytes);
                if (std::memcmp(bdst, kCdSyncHeader, sizeof(kCdSyncHeader)) == 0) {
                    // Strip sync header and set ECC bitmap bit (tested reconstruction path!)
                    std::memset(bdst, 0, sizeof(kCdSyncHeader));
                    ecc_bitmap[f >> 3u] |= static_cast<uint8_t>(1u << (f & 7u));
                }
            }
        }

        const std::vector<uint8_t> base_comp = ps2::common::deflate_compress_raw(base_buf.data(), base_buf.size());
        const std::vector<uint8_t> sub_comp  = ps2::common::deflate_compress_raw(sub_buf.data(), sub_buf.size());

        auto& out_p = hunks[h].payload;
        out_p.reserve(ecc_bytes + len_field + base_comp.size() + sub_comp.size());
        out_p.insert(out_p.end(), ecc_bitmap.begin(), ecc_bitmap.end());
        const uint32_t blen = static_cast<uint32_t>(base_comp.size());
        if (len_field == 2u) {
            out_p.push_back(static_cast<uint8_t>((blen >> 8u) & 0xFFu));
            out_p.push_back(static_cast<uint8_t>(blen & 0xFFu));
        } else {
            out_p.push_back(static_cast<uint8_t>((blen >> 16u) & 0xFFu));
            out_p.push_back(static_cast<uint8_t>((blen >> 8u) & 0xFFu));
            out_p.push_back(static_cast<uint8_t>(blen & 0xFFu));
        }
        out_p.insert(out_p.end(), base_comp.begin(), base_comp.end());
        out_p.insert(out_p.end(), sub_comp.begin(), sub_comp.end());

        hunks[h].crc16 = compute_crc16_ccitt(raw_uncomp.data(), raw_uncomp.size());
        max_comp_len   = std::max<uint32_t>(max_comp_len, static_cast<uint32_t>(out_p.size()));
    }

    // Encode compressed v5 map (single-symbol Huffman tree: symbol 0 -> 1-bit code '0')
    uint8_t length_bits = 1u;
    while ((1u << length_bits) <= max_comp_len && length_bits < 24u) ++length_bits;
    uint8_t hunk_bits = 1u;
    while ((1u << hunk_bits) <= total_hunks && hunk_bits < 24u) ++hunk_bits;

    MsbBitWriter bw{};
    // Tree RLE for 16 symbols: sym 0 has bitlen 1 (encoded as 1, 1), syms 1..15 have bitlen 0 (encoded as 1, 0, 12 -> 15 zeros)
    bw.write(1u, 4u); bw.write(1u, 4u);             // sym 0 -> len 1
    bw.write(1u, 4u); bw.write(0u, 4u); bw.write(12u, 4u); // syms 1..15 -> 15 zeros (3 + 12)
    // Pass 1: total_hunks symbols of type 0 (each 1 bit '0')
    for (uint32_t h = 0u; h < total_hunks; ++h) {
        bw.write(0u, 1u);
    }
    // Pass 2: length + crc16 per hunk
    for (uint32_t h = 0u; h < total_hunks; ++h) {
        bw.write(static_cast<uint32_t>(hunks[h].payload.size()), length_bits);
        bw.write(hunks[h].crc16, 16u);
    }
    bw.flush();

    const uint64_t map_offset   = 128u; // 16-byte aligned after 124-byte header
    const uint64_t first_offset = (map_offset + 16u + bw.out.size() + 15u) & ~15ULL;

    std::size_t total_size = static_cast<std::size_t>(first_offset);
    for (const auto& hk : hunks) total_size += hk.payload.size();

    std::vector<uint8_t> chd(total_size, 0u);
    // 124-byte CHD v5 Header
    std::memcpy(chd.data(), "MComprHD", 8u);
    wr32_be(chd.data() + 8u,  124u);
    wr32_be(chd.data() + 12u, 5u);
    wr32_be(chd.data() + 16u, kFourCcCdzl);
    wr64_be(chd.data() + 32u, logical_bytes);
    wr64_be(chd.data() + 40u, map_offset);
    wr64_be(chd.data() + 48u, 0u);
    wr32_be(chd.data() + 56u, hunk_bytes);
    wr32_be(chd.data() + 60u, kChdCdFrameBytes);

    // 16-byte Compressed Map Header
    uint8_t* mh = chd.data() + map_offset;
    wr32_be(mh + 0u, static_cast<uint32_t>(bw.out.size()));
    wr48_be(mh + 4u, first_offset);
    wr16_be(mh + 10u, compute_crc16_ccitt(bw.out.data(), bw.out.size()));
    mh[12] = length_bits;
    mh[13] = hunk_bits;
    mh[14] = 0u;
    mh[15] = 0u;
    std::memcpy(mh + 16u, bw.out.data(), bw.out.size());

    // Write compressed hunk payloads
    std::size_t cursor = static_cast<std::size_t>(first_offset);
    for (const auto& hk : hunks) {
        std::memcpy(chd.data() + cursor, hk.payload.data(), hk.payload.size());
        cursor += hk.payload.size();
    }
    return chd;
}

} // namespace ps2::iop
