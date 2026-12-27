// src/host/pss_ipu_decoder.cpp
#include "host/pss_ipu_decoder.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>

namespace ps2::host {

namespace {

// ============================================================================
// Standard ISO/IEC 13818-2 Tables
// ============================================================================
constexpr std::array<uint8_t, 64> kDefaultIntraQuantMatrix = {
     8, 16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
};

constexpr std::array<uint8_t, 64> kZigZagScan = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

constexpr std::array<uint8_t, 64> kAlternateScan = {
     0,  8, 16, 24,  1,  9,  2, 10,
    17, 25, 32, 40, 48, 56, 57, 49,
    41, 33, 26, 18,  3, 11,  4, 12,
    19, 27, 34, 42, 50, 58, 35, 43,
    51, 59, 20, 28,  5, 13,  6, 14,
    21, 29, 36, 44, 52, 60, 37, 45,
    53, 61, 22, 30,  7, 15, 23, 31,
    38, 46, 54, 62, 39, 47, 55, 63,
};

constexpr std::array<uint8_t, 32> kNonLinearQuantScale = {
     0,  1,  2,  3,  4,  5,  6,  7,
     8, 10, 12, 14, 16, 18, 20, 22,
    24, 28, 32, 36, 40, 44, 48, 52,
    56, 64, 72, 80, 88, 96, 104, 112,
};

// ============================================================================
// MSB-First BitReader & BitWriter
// ============================================================================
class BitReader {
public:
    BitReader(const uint8_t* data, std::size_t size_bytes, std::size_t start_bit = 0u) noexcept
        : data_(data), total_bits_(size_bytes * 8u), bit_pos_(start_bit) {}

    [[nodiscard]] std::size_t bits_remaining() const noexcept {
        return (bit_pos_ < total_bits_) ? (total_bits_ - bit_pos_) : 0u;
    }

    [[nodiscard]] std::size_t bit_position() const noexcept { return bit_pos_; }

    [[nodiscard]] uint32_t peek_bits(int n) const noexcept {
        if (n <= 0 || n > 24) return 0u;
        uint32_t val = 0u;
        for (int i = 0; i < n; ++i) {
            const std::size_t p = bit_pos_ + static_cast<std::size_t>(i);
            val <<= 1u;
            if (p < total_bits_) {
                val |= static_cast<uint32_t>((data_[p >> 3u] >> (7u - (p & 7u))) & 1u);
            }
        }
        return val;
    }

    void skip_bits(int n) noexcept {
        if (n > 0) {
            bit_pos_ = std::min(total_bits_, bit_pos_ + static_cast<std::size_t>(n));
        }
    }

    [[nodiscard]] uint32_t read_bits(int n) noexcept {
        const uint32_t v = peek_bits(n);
        skip_bits(n);
        return v;
    }

    [[nodiscard]] bool next_bits_eq(uint32_t code, int len) const noexcept {
        if (bits_remaining() < static_cast<std::size_t>(len)) return false;
        return peek_bits(len) == code;
    }

    void byte_align() noexcept {
        const std::size_t rem = bit_pos_ & 7u;
        if (rem != 0u) {
            bit_pos_ = std::min(total_bits_, bit_pos_ + (8u - rem));
        }
    }

private:
    const uint8_t* data_       = nullptr;
    std::size_t    total_bits_ = 0u;
    std::size_t    bit_pos_    = 0u;
};

class BitWriter {
public:
    void write_bits(uint32_t val, int n) {
        for (int i = n - 1; i >= 0; --i) {
            cur_byte_ = static_cast<uint8_t>((cur_byte_ << 1u) | ((val >> i) & 1u));
            ++cur_bits_;
            if (cur_bits_ == 8) {
                bytes_.push_back(cur_byte_);
                cur_byte_ = 0u;
                cur_bits_ = 0;
            }
        }
    }

    void align_byte() {
        if (cur_bits_ > 0) {
            cur_byte_ = static_cast<uint8_t>(cur_byte_ << (8 - cur_bits_));
            bytes_.push_back(cur_byte_);
            cur_byte_ = 0u;
            cur_bits_ = 0;
        }
    }

    void write_bytes(const void* p, std::size_t n) {
        align_byte();
        const auto* b = static_cast<const uint8_t*>(p);
        bytes_.insert(bytes_.end(), b, b + n);
    }

    void write_u32_be(uint32_t v) {
        align_byte();
        bytes_.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        bytes_.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        bytes_.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        bytes_.push_back(static_cast<uint8_t>(v & 0xFFu));
    }

    [[nodiscard]] std::vector<uint8_t> take() {
        align_byte();
        return std::move(bytes_);
    }

private:
    std::vector<uint8_t> bytes_{};
    uint8_t              cur_byte_ = 0u;
    int                  cur_bits_ = 0;
};

// ============================================================================
// ISO/IEC 13818-2 VLC Tables (B.1, B.2, B.3, B.9, B.10, B.12, B.13, B.14, B.15)
// ============================================================================
struct VlcEntry {
    uint16_t code;
    uint8_t  len;
    int16_t  val;
};

// Table B.1: macroblock_address_increment (1..33, 34=escape, 35=stuffing)
constexpr std::array<VlcEntry, 35> kTableB1_MbaInc = {{
    {0x01, 1, 1},   {0x03, 3, 2},   {0x02, 3, 3},   {0x03, 4, 4},   {0x02, 4, 5},
    {0x03, 5, 6},   {0x02, 5, 7},   {0x07, 7, 8},   {0x06, 7, 9},   {0x0B, 8, 10},
    {0x0A, 8, 11},  {0x09, 8, 12},  {0x08, 8, 13},  {0x07, 8, 14},  {0x06, 8, 15},
    {0x17, 10, 16}, {0x16, 10, 17}, {0x15, 10, 18}, {0x14, 10, 19}, {0x13, 10, 20},
    {0x12, 10, 21}, {0x23, 11, 22}, {0x22, 11, 23}, {0x21, 11, 24}, {0x20, 11, 25},
    {0x1F, 11, 26}, {0x1E, 11, 27}, {0x1D, 11, 28}, {0x1C, 11, 29}, {0x1B, 11, 30},
    {0x1A, 11, 31}, {0x19, 11, 32}, {0x18, 11, 33}, {0x0F, 11, 35}, {0x08, 11, 34},
}};

enum MbFlags : uint8_t {
    kMbQuant         = 1u << 0,
    kMbMotionForward = 1u << 1,
    kMbMotionBack    = 1u << 2,
    kMbPattern       = 1u << 3,
    kMbIntra         = 1u << 4,
};

// Table B.9: coded_block_pattern (6-bit CBP)
constexpr std::array<VlcEntry, 63> kTableB9_Cbp = {{
    {0x07, 3, 60}, {0x0D, 4, 4},  {0x0C, 4, 8},  {0x0B, 4, 16}, {0x0A, 4, 32},
    {0x13, 5, 12}, {0x12, 5, 48}, {0x11, 5, 20}, {0x10, 5, 40}, {0x0F, 5, 28},
    {0x0E, 5, 44}, {0x0D, 5, 52}, {0x0C, 5, 56}, {0x0B, 5, 1},  {0x0A, 5, 61},
    {0x09, 5, 2},  {0x08, 5, 62}, {0x0F, 6, 24}, {0x0E, 6, 36}, {0x0D, 6, 3},
    {0x0C, 6, 63}, {0x17, 7, 5},  {0x16, 7, 9},  {0x15, 7, 17}, {0x14, 7, 33},
    {0x13, 7, 6},  {0x12, 7, 10}, {0x11, 7, 18}, {0x10, 7, 34}, {0x1F, 8, 7},
    {0x1E, 8, 11}, {0x1D, 8, 19}, {0x1C, 8, 35}, {0x1B, 8, 13}, {0x1A, 8, 49},
    {0x19, 8, 21}, {0x18, 8, 41}, {0x17, 8, 14}, {0x16, 8, 50}, {0x15, 8, 22},
    {0x14, 8, 42}, {0x13, 8, 15}, {0x12, 8, 51}, {0x11, 8, 23}, {0x10, 8, 43},
    {0x0F, 8, 25}, {0x0E, 8, 37}, {0x0D, 8, 26}, {0x0C, 8, 38}, {0x0B, 8, 29},
    {0x0A, 8, 45}, {0x09, 8, 53}, {0x08, 8, 57}, {0x07, 8, 30}, {0x06, 8, 46},
    {0x05, 8, 54}, {0x04, 8, 58}, {0x07, 9, 31}, {0x06, 9, 47}, {0x05, 9, 55},
    {0x04, 9, 59}, {0x03, 9, 27}, {0x02, 9, 39},
}};

// Table B.10: motion_code (-16..+16)
constexpr std::array<VlcEntry, 33> kTableB10_MotionCode = {{
    {0x01,  1,  0},
    {0x02,  3,  1}, {0x03,  3, -1},
    {0x02,  4,  2}, {0x03,  4, -2},
    {0x02,  5,  3}, {0x03,  5, -3},
    {0x06,  7,  4}, {0x07,  7, -4},
    {0x0A,  8,  5}, {0x0B,  8, -5},
    {0x08,  8,  6}, {0x09,  8, -6},
    {0x06,  8,  7}, {0x07,  8, -7},
    {0x16, 10,  8}, {0x17, 10, -8},
    {0x14, 10,  9}, {0x15, 10, -9},
    {0x12, 10, 10}, {0x13, 10, -10},
    {0x10, 10, 11}, {0x11, 10, -11},
    {0x0E, 10, 12}, {0x0F, 10, -12},
    {0x0C, 10, 13}, {0x0D, 10, -13},
    {0x0A, 10, 14}, {0x0B, 10, -14},
    {0x08, 10, 15}, {0x09, 10, -15},
    {0x06, 10, 16}, {0x07, 10, -16},
}};

// Table B.12: dct_dc_size_luminance
constexpr std::array<VlcEntry, 12> kTableB12_DcLum = {{
    {0x04, 3, 0}, {0x00, 2, 1}, {0x01, 2, 2}, {0x05, 3, 3},
    {0x06, 3, 4}, {0x0E, 4, 5}, {0x1E, 5, 6}, {0x3E, 6, 7},
    {0x7E, 7, 8}, {0xFE, 8, 9}, {0x1FE, 9, 10}, {0x1FF, 9, 11},
}};

// Table B.13: dct_dc_size_chrominance
constexpr std::array<VlcEntry, 12> kTableB13_DcChroma = {{
    {0x00, 2, 0},   {0x01, 2, 1},   {0x02, 2, 2},   {0x06, 3, 3},
    {0x0E, 4, 4},   {0x1E, 5, 5},   {0x3E, 6, 6},   {0x7E, 7, 7},
    {0xFE, 8, 8},   {0x1FE, 9, 9},  {0x3FE, 10, 10}, {0x3FF, 10, 11},
}};

struct DctVlcEntry {
    uint16_t code;  // code bits WITHOUT sign bit (except Escape/EOB)
    uint8_t  len;   // bit length WITHOUT sign bit
    uint8_t  run;
    int16_t  level; // >0 magnitude; 0 = EOB; -1 = Escape
};

// Complete ISO/IEC 13818-2 Table B.14 (DCT coefficients table zero)
constexpr std::array<DctVlcEntry, 113> kTableB14_DctZero = {{
    // Note: EOB (0x02, len 2) and First-Coeff (0,1) handled explicitly; subsequent (0,1) is 0x03, len 2 + sign
    {0x02, 2, 0,  0}, // EOB (when not first coeff of non-intra)
    {0x03, 2, 0,  1}, // 11s
    {0x03, 3, 1,  1}, // 011s
    {0x04, 4, 0,  2}, // 0100s
    {0x05, 4, 2,  1}, // 0101s
    {0x05, 5, 0,  3}, // 00101s
    {0x07, 5, 3,  1}, // 00111s
    {0x06, 5, 4,  1}, // 00110s
    {0x04, 6, 1,  2}, // 000100s
    {0x06, 6, 5,  1}, // 000110s
    {0x07, 6, 6,  1}, // 000111s
    {0x05, 6, 7,  1}, // 000101s
    {0x01, 6, 0, -1}, // Escape 000001
    {0x06, 7, 0,  4}, {0x04, 7, 2,  2}, {0x07, 7, 8,  1}, {0x05, 7, 9,  1},
    {0x26, 8, 0,  5}, {0x21, 8, 0,  6}, {0x25, 8, 1,  3}, {0x24, 8, 3,  2},
    {0x27, 8, 10, 1}, {0x23, 8, 11, 1}, {0x22, 8, 12, 1}, {0x20, 8, 13, 1},
    {0x0A, 10, 0, 7}, {0x0C, 10, 1, 4}, {0x0B, 10, 2, 3}, {0x09, 10, 4, 2},
    {0x08, 10, 5, 2}, {0x0F, 10, 14, 1}, {0x0E, 10, 15, 1}, {0x0D, 10, 16, 1},
    {0x1D, 12, 0, 8}, {0x18, 12, 0, 9}, {0x13, 12, 0, 10}, {0x10, 12, 0, 11},
    {0x1B, 12, 1, 5}, {0x14, 12, 2, 4}, {0x1C, 12, 3, 3}, {0x12, 12, 4, 3},
    {0x1E, 12, 6, 2}, {0x15, 12, 7, 2}, {0x11, 12, 8, 2}, {0x1F, 12, 17, 1},
    {0x1A, 12, 18, 1}, {0x19, 12, 19, 1}, {0x17, 12, 20, 1}, {0x16, 12, 21, 1},
    {0x1A, 13, 0, 12}, {0x19, 13, 0, 13}, {0x18, 13, 0, 14}, {0x17, 13, 0, 15},
    {0x16, 13, 1, 6}, {0x15, 13, 1, 7}, {0x14, 13, 2, 5}, {0x13, 13, 3, 4},
    {0x12, 13, 5, 3}, {0x11, 13, 9, 2}, {0x10, 13, 10, 2}, {0x1F, 13, 22, 1},
    {0x1E, 13, 23, 1}, {0x1D, 13, 24, 1}, {0x1C, 13, 25, 1}, {0x1B, 13, 26, 1},
    {0x1F, 14, 0, 16}, {0x1E, 14, 0, 17}, {0x1D, 14, 0, 18}, {0x1C, 14, 0, 19},
    {0x1B, 14, 0, 20}, {0x1A, 14, 0, 21}, {0x19, 14, 0, 22}, {0x18, 14, 0, 23},
    {0x17, 14, 0, 24}, {0x16, 14, 0, 25}, {0x15, 14, 0, 26}, {0x14, 14, 0, 27},
    {0x13, 14, 0, 28}, {0x12, 14, 0, 29}, {0x11, 14, 0, 30}, {0x10, 14, 0, 31},
    {0x1F, 15, 0, 32}, {0x1E, 15, 0, 33}, {0x1D, 15, 0, 34}, {0x1C, 15, 0, 35},
    {0x1B, 15, 0, 36}, {0x1A, 15, 0, 37}, {0x19, 15, 0, 38}, {0x18, 15, 0, 39},
    {0x17, 15, 0, 40}, {0x16, 15, 1, 8},  {0x15, 15, 1, 9},  {0x14, 15, 1, 10},
    {0x13, 15, 1, 11}, {0x12, 15, 1, 12}, {0x11, 15, 1, 13}, {0x10, 15, 1, 14},
    {0x1F, 16, 1, 15}, {0x1E, 16, 1, 16}, {0x1D, 16, 1, 17}, {0x1C, 16, 1, 18},
    {0x1B, 16, 6, 3},  {0x1A, 16, 11, 2}, {0x19, 16, 12, 2}, {0x18, 16, 13, 2},
    {0x17, 16, 14, 2}, {0x16, 16, 15, 2}, {0x15, 16, 16, 2}, {0x14, 16, 27, 1},
    {0x13, 16, 28, 1}, {0x12, 16, 29, 1}, {0x11, 16, 30, 1}, {0x10, 16, 31, 1},
}};

// Complete ISO/IEC 13818-2 Table B.15 (DCT coefficients table one - intra_vlc_format==1)
constexpr std::array<DctVlcEntry, 113> kTableB15_Exact = {{
    {0x02, 2, 0,  1}, // 10 s
    {0x06, 3, 0,  2}, // 110 s
    {0x02, 3, 1,  1}, // 010 s
    {0x06, 4, 0,  0}, // 0110 (EOB)
    {0x0E, 4, 0,  3}, // 1110 s
    {0x02, 4, 2,  1}, // 0010 s
    {0x03, 4, 3,  1}, // 0011 s
    {0x1E, 5, 0,  4}, // 11110 s
    {0x0E, 5, 1,  2}, // 01110 s
    {0x0F, 5, 4,  1}, // 01111 s
    {0x3E, 6, 0,  5}, // 111110 s
    {0x01, 6, 0, -1}, // 000001 (Escape)
    {0x06, 6, 5,  1}, // 000110 s
    {0x07, 6, 6,  1}, // 000111 s
    {0x05, 6, 7,  1}, // 000101 s
    {0x7E, 7, 0,  6}, // 1111110 s
    {0x07, 7, 0,  7}, // 0000111 s
    {0x06, 7, 1,  3}, // 0000110 s
    {0x08, 7, 2,  2}, // 0001000 s
    {0x09, 7, 8,  1}, // 0001001 s
    {0xFE, 8, 0,  8}, // 11111110 s
    {0x0B, 8, 3,  2}, // 00001011 s
    {0x0A, 8, 9,  1}, // 00001010 s
    {0x09, 8, 10, 1}, // 00001001 s
    {0x08, 8, 11, 1}, // 00001000 s
    {0x1FE, 9, 0,  9},
    {0x1FF, 9, 0, 10},
    {0x0F, 10, 0, 11}, {0x0E, 10, 1, 4},  {0x0D, 10, 2, 3}, {0x0C, 10, 4, 2},
    {0x0B, 10, 5, 2},  {0x0A, 10, 12, 1}, {0x09, 10, 13, 1}, {0x08, 10, 14, 1},
    {0x1F, 12, 0, 12}, {0x1E, 12, 0, 13}, {0x1D, 12, 0, 14}, {0x1C, 12, 0, 15},
    {0x1B, 12, 1, 5},  {0x1A, 12, 1, 6},  {0x19, 12, 2, 4},  {0x18, 12, 3, 3},
    {0x17, 12, 6, 2},  {0x16, 12, 7, 2},  {0x15, 12, 8, 2},  {0x14, 12, 15, 1},
    {0x13, 12, 16, 1}, {0x12, 12, 17, 1}, {0x11, 12, 18, 1}, {0x10, 12, 19, 1},
    {0x1F, 13, 0, 16}, {0x1E, 13, 0, 17}, {0x1D, 13, 0, 18}, {0x1C, 13, 0, 19},
    {0x1B, 13, 0, 20}, {0x1A, 13, 0, 21}, {0x19, 13, 1, 7},  {0x18, 13, 1, 8},
    {0x17, 13, 2, 5},  {0x16, 13, 3, 4},  {0x15, 13, 4, 3},  {0x14, 13, 9, 2},
    {0x13, 13, 10, 2}, {0x12, 13, 20, 1}, {0x11, 13, 21, 1}, {0x10, 13, 22, 1},
    {0x1F, 14, 0, 22}, {0x1E, 14, 0, 23}, {0x1D, 14, 0, 24}, {0x1C, 14, 0, 25},
    {0x1B, 14, 0, 26}, {0x1A, 14, 0, 27}, {0x19, 14, 0, 28}, {0x18, 14, 0, 29},
    {0x17, 14, 0, 30}, {0x16, 14, 0, 31}, {0x15, 14, 0, 32}, {0x14, 14, 1, 9},
    {0x13, 14, 1, 10}, {0x12, 14, 2, 6},  {0x11, 14, 11, 2}, {0x10, 14, 23, 1},
    {0x1F, 15, 0, 33}, {0x1E, 15, 0, 34}, {0x1D, 15, 0, 35}, {0x1C, 15, 0, 36},
    {0x1B, 15, 0, 37}, {0x1A, 15, 0, 38}, {0x19, 15, 0, 39}, {0x18, 15, 0, 40},
    {0x17, 15, 1, 11}, {0x16, 15, 1, 12}, {0x15, 15, 2, 7},  {0x14, 15, 3, 5},
    {0x13, 15, 5, 3},  {0x12, 15, 12, 2}, {0x11, 15, 24, 1}, {0x10, 15, 25, 1},
    {0x1F, 16, 1, 13}, {0x1E, 16, 1, 14}, {0x1D, 16, 1, 15}, {0x1C, 16, 1, 16},
    {0x1B, 16, 1, 17}, {0x1A, 16, 1, 18}, {0x19, 16, 6, 3},  {0x18, 16, 13, 2},
    {0x17, 16, 14, 2}, {0x16, 16, 15, 2}, {0x15, 16, 16, 2}, {0x14, 16, 26, 1},
    {0x13, 16, 27, 1}, {0x12, 16, 28, 1},
}};

template <std::size_t N>
[[nodiscard]] bool decode_vlc(BitReader& br, const std::array<VlcEntry, N>& tbl, int16_t& out_val) noexcept {
    const uint32_t peek = br.peek_bits(12);
    for (const auto& e : tbl) {
        if (br.bits_remaining() < e.len) continue;
        const uint32_t top = peek >> (12 - e.len);
        if (top == e.code) {
            br.skip_bits(e.len);
            out_val = e.val;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool decode_mb_type_i(BitReader& br, uint8_t& out_flags) noexcept {
    if (br.bits_remaining() < 1u) return false;
    if (br.peek_bits(1) == 1u) {
        br.skip_bits(1);
        out_flags = kMbIntra;
        return true;
    }
    if (br.bits_remaining() >= 2u && br.peek_bits(2) == 1u) {
        br.skip_bits(2);
        out_flags = kMbIntra | kMbQuant;
        return true;
    }
    return false;
}

[[nodiscard]] bool decode_mb_type_p(BitReader& br, uint8_t& out_flags) noexcept {
    if (br.bits_remaining() < 1u) return false;
    const uint32_t p6 = br.peek_bits(6);
    if ((p6 >> 5u) == 1u) {
        br.skip_bits(1);
        out_flags = kMbMotionForward | kMbPattern;
        return true;
    }
    if ((p6 >> 4u) == 1u) {
        br.skip_bits(2);
        out_flags = kMbPattern;
        return true;
    }
    if ((p6 >> 3u) == 1u) {
        br.skip_bits(3);
        out_flags = kMbMotionForward;
        return true;
    }
    if ((p6 >> 1u) == 3u) {
        br.skip_bits(5);
        out_flags = kMbIntra;
        return true;
    }
    if ((p6 >> 1u) == 2u) {
        br.skip_bits(5);
        out_flags = kMbMotionForward | kMbPattern | kMbQuant;
        return true;
    }
    if ((p6 >> 1u) == 1u) {
        br.skip_bits(5);
        out_flags = kMbPattern | kMbQuant;
        return true;
    }
    if (p6 == 1u) {
        br.skip_bits(6);
        out_flags = kMbIntra | kMbQuant;
        return true;
    }
    return false;
}

[[nodiscard]] bool decode_dct_coeff(BitReader& br,
                                    bool       use_table_one,
                                    bool       first_non_intra,
                                    bool&      out_eob,
                                    uint8_t&   out_run,
                                    int16_t&   out_level) noexcept {
    out_eob   = false;
    out_run   = 0u;
    out_level = 0;

    if (first_non_intra && !use_table_one) {
        // Table B.14 rule: first coefficient of non-intra block uses '1s' for (0, +-1)
        if (br.bits_remaining() >= 2u && (br.peek_bits(2) >> 1u) == 1u) {
            const uint32_t sign = br.read_bits(2) & 1u;
            out_run   = 0u;
            out_level = sign ? -1 : 1;
            return true;
        }
    }

    const uint32_t peek16 = br.peek_bits(16);
    if (use_table_one) {
        for (const auto& e : kTableB15_Exact) {
            if (e.len == 0u || br.bits_remaining() < e.len) continue;
            const uint32_t top = peek16 >> (16 - e.len);
            if (top == e.code) {
                br.skip_bits(e.len);
                if (e.level == 0) {
                    out_eob = true;
                    return true;
                }
                if (e.level < 0) {
                    if (br.bits_remaining() < 18u) return false;
                    out_run = static_cast<uint8_t>(br.read_bits(6));
                    int32_t lvl = static_cast<int32_t>(br.read_bits(12));
                    if (lvl >= 2048) lvl -= 4096;
                    out_level = static_cast<int16_t>(lvl);
                    return true;
                }
                if (br.bits_remaining() < 1u) return false;
                const uint32_t sign = br.read_bits(1);
                out_run   = e.run;
                out_level = sign ? static_cast<int16_t>(-e.level) : e.level;
                return true;
            }
        }
    } else {
        for (const auto& e : kTableB14_DctZero) {
            if (e.len == 0u || br.bits_remaining() < e.len) continue;
            const uint32_t top = peek16 >> (16 - e.len);
            if (top == e.code) {
                br.skip_bits(e.len);
                if (e.level == 0) {
                    out_eob = true;
                    return true;
                }
                if (e.level < 0) {
                    if (br.bits_remaining() < 18u) return false;
                    out_run = static_cast<uint8_t>(br.read_bits(6));
                    int32_t lvl = static_cast<int32_t>(br.read_bits(12));
                    if (lvl >= 2048) lvl -= 4096;
                    out_level = static_cast<int16_t>(lvl);
                    return true;
                }
                if (br.bits_remaining() < 1u) return false;
                const uint32_t sign = br.read_bits(1);
                out_run   = e.run;
                out_level = sign ? static_cast<int16_t>(-e.level) : e.level;
                return true;
            }
        }
    }
    return false;
}

void encode_dct_coeff_b14(BitWriter& bw, uint8_t run, int16_t level, bool first_non_intra) {
    if (level == 0) {
        bw.write_bits(0x02u, 2); // EOB
        return;
    }
    const uint32_t sign = (level < 0) ? 1u : 0u;
    const int16_t  mag  = static_cast<int16_t>(std::abs(level));

    if (first_non_intra && run == 0u && mag == 1) {
        bw.write_bits((1u << 1u) | sign, 2);
        return;
    }

    for (const auto& e : kTableB14_DctZero) {
        if (e.level > 0 && e.run == run && e.level == mag) {
            bw.write_bits(e.code, e.len);
            bw.write_bits(sign, 1);
            return;
        }
    }

    // 24-bit Escape: 000001 (6b) + run (6b) + level (12b signed)
    bw.write_bits(0x01u, 6);
    bw.write_bits(run & 0x3Fu, 6);
    bw.write_bits(static_cast<uint32_t>(level) & 0xFFFu, 12);
}

void encode_dc_diff_lum(BitWriter& bw, int32_t diff) {
    if (diff == 0) {
        bw.write_bits(kTableB12_DcLum[0].code, kTableB12_DcLum[0].len);
        return;
    }
    const int32_t abs_d = std::abs(diff);
    int size = 1;
    while ((1 << size) <= abs_d && size < 11) {
        ++size;
    }
    bw.write_bits(kTableB12_DcLum[static_cast<std::size_t>(size)].code,
                  kTableB12_DcLum[static_cast<std::size_t>(size)].len);
    const uint32_t bits = (diff > 0)
                              ? static_cast<uint32_t>(diff)
                              : static_cast<uint32_t>(diff + ((1 << size) - 1));
    bw.write_bits(bits, size);
}

void encode_dc_diff_chroma(BitWriter& bw, int32_t diff) {
    if (diff == 0) {
        bw.write_bits(kTableB13_DcChroma[0].code, kTableB13_DcChroma[0].len);
        return;
    }
    const int32_t abs_d = std::abs(diff);
    int size = 1;
    while ((1 << size) <= abs_d && size < 11) {
        ++size;
    }
    bw.write_bits(kTableB13_DcChroma[static_cast<std::size_t>(size)].code,
                  kTableB13_DcChroma[static_cast<std::size_t>(size)].len);
    const uint32_t bits = (diff > 0)
                              ? static_cast<uint32_t>(diff)
                              : static_cast<uint32_t>(diff + ((1 << size) - 1));
    bw.write_bits(bits, size);
}

void encode_motion_code(BitWriter& bw, int32_t mv_delta, int r_size) {
    if (mv_delta == 0) {
        bw.write_bits(1u, 1);
        return;
    }
    const int32_t abs_d = std::abs(mv_delta);
    const int32_t code_mag = ((abs_d - 1) >> r_size) + 1;
    const int32_t residual = (abs_d - 1) & ((1 << r_size) - 1);
    const int32_t signed_code = (mv_delta < 0) ? -code_mag : code_mag;
    for (const auto& e : kTableB10_MotionCode) {
        if (e.val == signed_code) {
            bw.write_bits(e.code, e.len);
            if (r_size > 0) {
                bw.write_bits(static_cast<uint32_t>(residual), r_size);
            }
            return;
        }
    }
}

[[nodiscard]] inline uint8_t clamp_u8(int32_t v) noexcept {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return static_cast<uint8_t>(v);
}

[[nodiscard]] inline int32_t clamp_i16_signed(int32_t v, int32_t lo, int32_t hi) noexcept {
    return std::max(lo, std::min(hi, v));
}

[[nodiscard]] inline uint16_t read_u16_be(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8u) | p[1]);
}

[[nodiscard]] inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline int16_t read_i16_le(const uint8_t* p) noexcept {
    return static_cast<int16_t>(static_cast<uint16_t>(p[0]) |
                                (static_cast<uint16_t>(p[1]) << 8u));
}

[[nodiscard]] inline int16_t read_i16_be(const uint8_t* p) noexcept {
    return static_cast<int16_t>((static_cast<uint16_t>(p[0]) << 8u) |
                                static_cast<uint16_t>(p[1]));
}

[[nodiscard]] uint64_t parse_pes_pts(const uint8_t* p) noexcept {
    return ((static_cast<uint64_t>(p[0] >> 1u) & 0x07ULL) << 30u) |
           (static_cast<uint64_t>(p[1]) << 22u) |
           ((static_cast<uint64_t>(p[2] >> 1u) & 0x7FULL) << 15u) |
           (static_cast<uint64_t>(p[3]) << 7u) |
           (static_cast<uint64_t>(p[4] >> 1u) & 0x7FULL);
}

void resample_to_48k(const std::vector<float>& in_lr,
                     uint32_t                  src_rate,
                     std::vector<float>&       out_lr) {
    if (in_lr.empty() || src_rate == 0u || src_rate == 48000u) {
        out_lr = in_lr;
        return;
    }
    const std::size_t in_frames = in_lr.size() / 2u;
    const double      ratio     = static_cast<double>(src_rate) / 48000.0;
    const std::size_t out_frames = std::max<std::size_t>(
        1u, static_cast<std::size_t>(std::llround(static_cast<double>(in_frames) / ratio)));
    out_lr.resize(out_frames * 2u);
    for (std::size_t i = 0u; i < out_frames; ++i) {
        const double      src_pos = static_cast<double>(i) * ratio;
        const std::size_t idx0    = std::min(in_frames - 1u, static_cast<std::size_t>(src_pos));
        const std::size_t idx1    = std::min(in_frames - 1u, idx0 + 1u);
        const float       frac    = static_cast<float>(src_pos - static_cast<double>(idx0));
        out_lr[i * 2u]      = in_lr[idx0 * 2u]      * (1.0f - frac) + in_lr[idx1 * 2u]      * frac;
        out_lr[i * 2u + 1u] = in_lr[idx0 * 2u + 1u] * (1.0f - frac) + in_lr[idx1 * 2u + 1u] * frac;
    }
}

void motion_compensate_plane(const uint8_t* ref,
                             uint32_t       stride,
                             uint32_t       plane_w,
                             uint32_t       plane_h,
                             int32_t        dst_x,
                             int32_t        dst_y,
                             int32_t        bw,
                             int32_t        bh,
                             int32_t        mv_x_halfpel,
                             int32_t        mv_y_halfpel,
                             uint8_t*       dst) noexcept {
    const int32_t dx_int  = (mv_x_halfpel >= 0) ? (mv_x_halfpel / 2) : -((-mv_x_halfpel) / 2);
    const int32_t dy_int  = (mv_y_halfpel >= 0) ? (mv_y_halfpel / 2) : -((-mv_y_halfpel) / 2);
    const int32_t hx      = (std::abs(mv_x_halfpel) & 1);
    const int32_t hy      = (std::abs(mv_y_halfpel) & 1);
    const int32_t step_x  = (mv_x_halfpel < 0 && hx != 0) ? -1 : 1;
    const int32_t step_y  = (mv_y_halfpel < 0 && hy != 0) ? -1 : 1;
    const int32_t max_x   = static_cast<int32_t>(plane_w) - 1;
    const int32_t max_y   = static_cast<int32_t>(plane_h) - 1;

    for (int32_t r = 0; r < bh; ++r) {
        const int32_t py0 = clamp_i16_signed(dst_y + r + dy_int, 0, max_y);
        const int32_t py1 = clamp_i16_signed(py0 + (hy ? step_y : 0), 0, max_y);
        for (int32_t c = 0; c < bw; ++c) {
            const int32_t px0 = clamp_i16_signed(dst_x + c + dx_int, 0, max_x);
            const int32_t px1 = clamp_i16_signed(px0 + (hx ? step_x : 0), 0, max_x);

            const int32_t p00 = ref[static_cast<uint32_t>(py0) * stride + static_cast<uint32_t>(px0)];
            int32_t pred = p00;
            if (hx && hy) {
                const int32_t p01 = ref[static_cast<uint32_t>(py0) * stride + static_cast<uint32_t>(px1)];
                const int32_t p10 = ref[static_cast<uint32_t>(py1) * stride + static_cast<uint32_t>(px0)];
                const int32_t p11 = ref[static_cast<uint32_t>(py1) * stride + static_cast<uint32_t>(px1)];
                pred = (p00 + p01 + p10 + p11 + 2) >> 2;
            } else if (hx) {
                const int32_t p01 = ref[static_cast<uint32_t>(py0) * stride + static_cast<uint32_t>(px1)];
                pred = (p00 + p01 + 1) >> 1;
            } else if (hy) {
                const int32_t p10 = ref[static_cast<uint32_t>(py1) * stride + static_cast<uint32_t>(px0)];
                pred = (p00 + p10 + 1) >> 1;
            }
            dst[static_cast<uint32_t>(dst_y + r) * stride + static_cast<uint32_t>(dst_x + c)] =
                static_cast<uint8_t>(pred);
        }
    }
}

void fdct_8x8_scalar(const int16_t in_block[64], int16_t out_coeff[64]) {
    constexpr double kPi = 3.14159265358979323846;
    double tmp[64]{};
    for (int y = 0; y < 8; ++y) {
        for (int u = 0; u < 8; ++u) {
            const double alpha = (u == 0) ? (1.0 / std::sqrt(8.0)) : 0.5;
            double sum = 0.0;
            for (int x = 0; x < 8; ++x) {
                sum += static_cast<double>(in_block[y * 8 + x]) *
                       std::cos((2.0 * x + 1.0) * u * kPi / 16.0);
            }
            tmp[y * 8 + u] = alpha * sum;
        }
    }
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            const double alpha = (v == 0) ? (1.0 / std::sqrt(8.0)) : 0.5;
            double sum = 0.0;
            for (int y = 0; y < 8; ++y) {
                sum += tmp[y * 8 + u] * std::cos((2.0 * y + 1.0) * v * kPi / 16.0);
            }
            out_coeff[v * 8 + u] = static_cast<int16_t>(std::llround(alpha * sum));
        }
    }
}

// AVX2 8-point 1D IDCT across 8 simultaneous lanes (1 row or 1 column per __m256 register)
[[gnu::always_inline]] inline void idct_1d_avx2(__m256& v0, __m256& v1, __m256& v2, __m256& v3,
                                                __m256& v4, __m256& v5, __m256& v6, __m256& v7) noexcept {
    const __m256 a0 = _mm256_set1_ps(0.3535533905932738f); // 1 / sqrt(8)
    const __m256 h  = _mm256_set1_ps(0.5f);
    const __m256 c1 = _mm256_set1_ps(0.9807852804032304f); // cos(1*pi/16)
    const __m256 c2 = _mm256_set1_ps(0.9238795325112867f); // cos(2*pi/16)
    const __m256 c3 = _mm256_set1_ps(0.8314696123025452f); // cos(3*pi/16)
    const __m256 c5 = _mm256_set1_ps(0.5555702330196022f); // cos(5*pi/16)
    const __m256 c6 = _mm256_set1_ps(0.3826834323650898f); // cos(6*pi/16)
    const __m256 c7 = _mm256_set1_ps(0.1950903220161283f); // cos(7*pi/16)

    const __m256 e0 = _mm256_mul_ps(v0, a0);
    const __m256 e4 = _mm256_mul_ps(v4, a0);

    const __m256 x2h = _mm256_mul_ps(v2, h);
    const __m256 x6h = _mm256_mul_ps(v6, h);

    const __m256 t_04_p = _mm256_add_ps(e0, e4);
    const __m256 t_04_m = _mm256_sub_ps(e0, e4);
    const __m256 t_26_a = _mm256_fmadd_ps(x2h, c2, _mm256_mul_ps(x6h, c6));
    const __m256 t_26_b = _mm256_fmsub_ps(x2h, c6, _mm256_mul_ps(x6h, c2));

    const __m256 even0 = _mm256_add_ps(t_04_p, t_26_a);
    const __m256 even3 = _mm256_sub_ps(t_04_p, t_26_a);
    const __m256 even1 = _mm256_add_ps(t_04_m, t_26_b);
    const __m256 even2 = _mm256_sub_ps(t_04_m, t_26_b);

    const __m256 x1h = _mm256_mul_ps(v1, h);
    const __m256 x3h = _mm256_mul_ps(v3, h);
    const __m256 x5h = _mm256_mul_ps(v5, h);
    const __m256 x7h = _mm256_mul_ps(v7, h);

    const __m256 odd0 = _mm256_fmadd_ps(x1h, c1, _mm256_fmadd_ps(x3h, c3, _mm256_fmadd_ps(x5h, c5, _mm256_mul_ps(x7h, c7))));
    const __m256 odd1 = _mm256_fmsub_ps(x1h, c3, _mm256_fmadd_ps(x3h, c7, _mm256_fmadd_ps(x5h, c1, _mm256_mul_ps(x7h, c5))));
    const __m256 odd2 = _mm256_add_ps(_mm256_fmsub_ps(x1h, c5, _mm256_mul_ps(x3h, c1)),
                                      _mm256_fmadd_ps(x5h, c7, _mm256_mul_ps(x7h, c3)));
    const __m256 odd3 = _mm256_add_ps(_mm256_fmsub_ps(x1h, c7, _mm256_mul_ps(x3h, c5)),
                                      _mm256_fmsub_ps(x5h, c3, _mm256_mul_ps(x7h, c1)));

    v0 = _mm256_add_ps(even0, odd0);
    v7 = _mm256_sub_ps(even0, odd0);
    v1 = _mm256_add_ps(even1, odd1);
    v6 = _mm256_sub_ps(even1, odd1);
    v2 = _mm256_add_ps(even2, odd2);
    v5 = _mm256_sub_ps(even2, odd2);
    v3 = _mm256_add_ps(even3, odd3);
    v4 = _mm256_sub_ps(even3, odd3);
}

[[gnu::always_inline]] inline void transpose8_ps(__m256& r0, __m256& r1, __m256& r2, __m256& r3,
                                                 __m256& r4, __m256& r5, __m256& r6, __m256& r7) noexcept {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

void encode_ps_adpcm_block_f32(const float* samples28, uint8_t flags, uint8_t out_block[16]) {
    int16_t pcm[28]{};
    int32_t max_abs = 0;
    for (int i = 0; i < 28; ++i) {
        const float clamped = std::max(-1.0f, std::min(1.0f, samples28[i]));
        const int32_t s = static_cast<int32_t>(std::lrintf(clamped * 32767.0f));
        pcm[i] = static_cast<int16_t>(clamp_i16_signed(s, -32768, 32767));
        max_abs = std::max(max_abs, std::abs(static_cast<int32_t>(pcm[i])));
    }
    uint8_t shift = 12u;
    while (shift > 0u) {
        const int32_t shifted_max = (max_abs + (1 << (12 - shift)) - 1) >> (12 - shift);
        if (shifted_max <= 7) break;
        --shift;
    }
    out_block[0] = shift & 0x0Fu; // filter 0
    out_block[1] = flags;
    const int32_t rshift = 12 - static_cast<int32_t>(shift);
    for (int k = 0; k < 14; ++k) {
        const int32_t s0 = pcm[k * 2];
        const int32_t s1 = pcm[k * 2 + 1];
        const int32_t n0 = clamp_i16_signed((rshift > 0) ? (s0 >> rshift) : s0, -8, 7) & 0x0F;
        const int32_t n1 = clamp_i16_signed((rshift > 0) ? (s1 >> rshift) : s1, -8, 7) & 0x0F;
        out_block[2 + k] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
}

} // namespace

// ============================================================================
// PssDemuxer Implementation
// ============================================================================
void PssDemuxer::decode_ps_adpcm_block(const uint8_t block[16],
                                       int32_t&      hist1,
                                       int32_t&      hist2,
                                       int16_t       out_pcm[28]) noexcept {
    static constexpr int32_t kPosCoef[5] = {0, 60, 115, 98, 122};
    static constexpr int32_t kNegCoef[5] = {0, 0, -52, -55, -60};

    uint8_t shift  = static_cast<uint8_t>(block[0] & 0x0Fu);
    uint8_t filter = static_cast<uint8_t>((block[0] >> 4u) & 0x0Fu);
    if (shift > 12u) shift = 9u;
    if (filter > 4u) filter = 0u;

    const int32_t f_pos = kPosCoef[filter];
    const int32_t f_neg = kNegCoef[filter];

    for (int i = 0; i < 14; ++i) {
        const uint8_t packed = block[2 + i];
        for (int nib = 0; nib < 2; ++nib) {
            const int32_t raw4 = (nib == 0) ? static_cast<int32_t>(packed & 0x0Fu)
                                            : static_cast<int32_t>((packed >> 4u) & 0x0Fu);
            const int32_t signed4 = (raw4 >= 8) ? (raw4 - 16) : raw4;
            const int32_t pred    = (hist1 * f_pos + hist2 * f_neg + 32) >> 6;
            const int32_t sample  = clamp_i16_signed(((signed4 << 12) >> shift) + pred, -32768, 32767);
            hist2 = hist1;
            hist1 = sample;
            out_pcm[i * 2 + nib] = static_cast<int16_t>(sample);
        }
    }
}

bool PssDemuxer::demux_memory(const uint8_t* data, std::size_t size, PssDemuxResult& out) const {
    out = PssDemuxResult{};
    if (data == nullptr || size < 4u) {
        out.error = "Empty PSS buffer";
        return false;
    }

    struct AudioState {
        uint32_t codec           = 0x10u; // 0x10=ADPCM, 1=PCM_LE, 2=PCM_BE
        uint32_t sample_rate     = 48000u;
        uint32_t channels        = 2u;
        uint32_t interleave_size = 16u;
        int32_t  hist1[2]{0, 0};
        int32_t  hist2[2]{0, 0};
        bool     has_sshd        = false;
    } audio_state;

    std::size_t pos = 0u;
    while (pos + 4u <= size) {
        if (data[pos] != 0x00u || data[pos + 1u] != 0x00u || data[pos + 2u] != 0x01u) {
            ++pos;
            continue;
        }
        const uint8_t stream_id = data[pos + 3u];
        if (stream_id == 0xB9u) {
            break; // Program End
        }
        if (stream_id == 0xBAu) {
            if (pos + 12u > size) break;
            if ((data[pos + 4u] & 0xC0u) == 0x40u) {
                if (pos + 14u > size) break;
                const uint8_t stuff = static_cast<uint8_t>(data[pos + 13u] & 0x07u);
                pos += 14u + stuff;
            } else {
                pos += 12u;
            }
            continue;
        }
        if (stream_id < 0xBBu) {
            ++pos;
            continue;
        }
        if (pos + 6u > size) break;
        const uint16_t pes_len = read_u16_be(data + pos + 4u);
        if (stream_id == 0xBBu || stream_id == 0xBCu || stream_id == 0xBEu || stream_id == 0xBFu ||
            stream_id >= 0xF0u) {
            pos = std::min(size, pos + 6u + static_cast<std::size_t>(pes_len));
            continue;
        }

        const std::size_t pes_end = (pes_len == 0u)
                                        ? size
                                        : std::min(size, pos + 6u + static_cast<std::size_t>(pes_len));
        std::size_t hdr_off = pos + 6u;
        bool        has_pts = false;
        uint64_t    pts     = 0u;
        if (hdr_off + 3u <= pes_end && (data[hdr_off] & 0xC0u) == 0x80u) {
            const uint8_t pts_dts_flags = static_cast<uint8_t>((data[hdr_off + 1u] >> 6u) & 0x03u);
            const uint8_t hdr_data_len  = data[hdr_off + 2u];
            if ((pts_dts_flags & 0x02u) != 0u && hdr_data_len >= 5u && hdr_off + 8u <= pes_end) {
                pts     = parse_pes_pts(data + hdr_off + 3u);
                has_pts = true;
            }
            hdr_off = std::min(pes_end, hdr_off + 3u + static_cast<std::size_t>(hdr_data_len));
        }

        if (stream_id >= 0xE0u && stream_id <= 0xEFu) {
            if (hdr_off < pes_end) {
                PssVideoPacket pkt{};
                pkt.has_pts   = has_pts;
                pkt.pts_90khz = pts;
                pkt.data.assign(data + hdr_off, data + pes_end);
                out.video_es.insert(out.video_es.end(), pkt.data.begin(), pkt.data.end());
                out.video_packets.push_back(std::move(pkt));
            }
        } else if (stream_id == 0xBDu && hdr_off < pes_end) {
            const uint8_t* p   = data + hdr_off;
            std::size_t    rem = pes_end - hdr_off;

            // Optional 4-byte PS2 sub-stream ID prefix before SShd/SSbd or raw audio
            bool is_lpcm_sub  = false;
            bool lpcm_big_end = false;
            if (rem >= 4u && !(rem >= 4u && std::memcmp(p, "SShd", 4u) == 0) &&
                !(rem >= 4u && std::memcmp(p, "SSbd", 4u) == 0)) {
                const uint8_t sub_id = p[0];
                if (sub_id >= 0xA0u && sub_id <= 0xAFu) {
                    is_lpcm_sub  = true;
                    lpcm_big_end = (p[1] & 1u) != 0u;
                    if (p[2] == 1u) audio_state.sample_rate = 44100u;
                    audio_state.channels = (p[1] & 2u) ? 1u : 2u;
                    p += 4u;
                    rem -= 4u;
                } else if (sub_id >= 0x20u && sub_id <= 0x3Fu) {
                    audio_state.codec = 0x10u;
                    if ((p[1] & 0x03u) == 1u) audio_state.channels = 1u;
                    else if ((p[1] & 0x03u) == 2u) audio_state.channels = 2u;
                    if (p[2] == 1u) audio_state.sample_rate = 44100u;
                    else if (p[2] == 2u) audio_state.sample_rate = 32000u;
                    if (p[3] > 0u) audio_state.interleave_size = static_cast<uint32_t>(p[3]) * 16u;
                    p += 4u;
                    rem -= 4u;
                }
            }

            if (rem >= 8u && std::memcmp(p, "SShd", 4u) == 0) {
                const uint32_t sshd_size = read_u32_le(p + 4u);
                if (8u + sshd_size <= rem && sshd_size >= 16u) {
                    audio_state.codec           = read_u32_le(p + 8u);
                    audio_state.sample_rate     = std::max(8000u, read_u32_le(p + 12u));
                    audio_state.channels        = std::clamp(read_u32_le(p + 16u), 1u, 2u);
                    audio_state.interleave_size = std::max(16u, read_u32_le(p + 20u));
                    audio_state.has_sshd        = true;
                    p += 8u + sshd_size;
                    rem -= 8u + sshd_size;
                }
            }
            if (rem >= 8u && std::memcmp(p, "SSbd", 4u) == 0) {
                const uint32_t ssbd_size = read_u32_le(p + 4u);
                p += 8u;
                rem = std::min<std::size_t>(rem - 8u, ssbd_size);
            }

            std::vector<float> src_lr;
            constexpr float kInvS16 = 1.0f / 32768.0f;

            if (is_lpcm_sub || (audio_state.has_sshd && audio_state.codec <= 2u)) {
                const bool be = lpcm_big_end || (audio_state.codec == 2u);
                if (audio_state.channels == 1u) {
                    const std::size_t samples = rem / 2u;
                    src_lr.reserve(samples * 2u);
                    for (std::size_t i = 0u; i < samples; ++i) {
                        const int16_t s = be ? read_i16_be(p + i * 2u) : read_i16_le(p + i * 2u);
                        const float   f = static_cast<float>(s) * kInvS16;
                        src_lr.push_back(f);
                        src_lr.push_back(f);
                    }
                } else {
                    const std::size_t frames = rem / 4u;
                    src_lr.reserve(frames * 2u);
                    for (std::size_t i = 0u; i < frames; ++i) {
                        const int16_t l = be ? read_i16_be(p + i * 4u)      : read_i16_le(p + i * 4u);
                        const int16_t r = be ? read_i16_be(p + i * 4u + 2u) : read_i16_le(p + i * 4u + 2u);
                        src_lr.push_back(static_cast<float>(l) * kInvS16);
                        src_lr.push_back(static_cast<float>(r) * kInvS16);
                    }
                }
            } else {
                // Sony PS-ADPCM (16-byte blocks -> 28 samples per block)
                if (audio_state.channels == 1u) {
                    const std::size_t blocks = rem / 16u;
                    src_lr.reserve(blocks * 28u * 2u);
                    int16_t pcm28[28]{};
                    for (std::size_t b = 0u; b < blocks; ++b) {
                        decode_ps_adpcm_block(p + b * 16u, audio_state.hist1[0], audio_state.hist2[0], pcm28);
                        for (int s = 0; s < 28; ++s) {
                            const float f = static_cast<float>(pcm28[s]) * kInvS16;
                            src_lr.push_back(f);
                            src_lr.push_back(f);
                        }
                    }
                } else {
                    const std::size_t interleave_bytes =
                        std::max<std::size_t>(16u, (audio_state.interleave_size / 16u) * 16u);
                    const std::size_t pair_bytes  = interleave_bytes * 2u;
                    const std::size_t blocks_per  = interleave_bytes / 16u;
                    const std::size_t pair_chunks = rem / pair_bytes;
                    src_lr.reserve(pair_chunks * blocks_per * 28u * 2u);

                    int16_t pcm_l[28]{};
                    int16_t pcm_r[28]{};
                    for (std::size_t c = 0u; c < pair_chunks; ++c) {
                        const uint8_t* ch_l = p + c * pair_bytes;
                        const uint8_t* ch_r = ch_l + interleave_bytes;
                        for (std::size_t b = 0u; b < blocks_per; ++b) {
                            decode_ps_adpcm_block(ch_l + b * 16u, audio_state.hist1[0], audio_state.hist2[0], pcm_l);
                            decode_ps_adpcm_block(ch_r + b * 16u, audio_state.hist1[1], audio_state.hist2[1], pcm_r);
                            for (int s = 0; s < 28; ++s) {
                                src_lr.push_back(static_cast<float>(pcm_l[s]) * kInvS16);
                                src_lr.push_back(static_cast<float>(pcm_r[s]) * kInvS16);
                            }
                        }
                    }
                }
            }

            if (!src_lr.empty()) {
                PssAudioBlock blk{};
                blk.has_pts     = has_pts;
                blk.pts_90khz   = pts;
                blk.sample_rate = 48000u;
                blk.channels    = 2u;
                resample_to_48k(src_lr, audio_state.sample_rate, blk.interleaved_lr_48k);
                out.pcm_48k_stereo.insert(out.pcm_48k_stereo.end(),
                                          blk.interleaved_lr_48k.begin(),
                                          blk.interleaved_lr_48k.end());
                out.audio_blocks.push_back(std::move(blk));
            }
        }

        pos = pes_end;
    }

    if (out.video_es.empty() && out.pcm_48k_stereo.empty()) {
        out.error = "No MPEG-2 video or PS2 audio streams found in PSS";
        return false;
    }
    out.ok = true;
    return true;
}

bool PssDemuxer::demux_file(const std::string& path, PssDemuxResult& out) const {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        out       = PssDemuxResult{};
        out.error = "Failed to open PSS file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<std::size_t>(std::max<std::streamsize>(0, sz)));
    if (!buf.empty()) {
        ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    }
    return demux_memory(buf.data(), buf.size(), out);
}

// ============================================================================
// Mpeg2IpuDecoder AVX2 Primitives
// ============================================================================
Mpeg2IpuDecoder::Mpeg2IpuDecoder() {
    reset();
}

void Mpeg2IpuDecoder::reset() noexcept {
    seq_ = Mpeg2SequenceInfo{};
    seq_.intra_quant_matrix = kDefaultIntraQuantMatrix;
    seq_.non_intra_quant_matrix.fill(16u);
    has_seq_hdr_ = false;
    ref_y_.clear();
    ref_cb_.clear();
    ref_cr_.clear();
    cur_y_.clear();
    cur_cb_.clear();
    cur_cr_.clear();
    deblock_y_.clear();
    deblock_cb_.clear();
    deblock_cr_.clear();
}

namespace {

inline void deblock_edge_1d(uint8_t& s_p3, uint8_t& s_p2, uint8_t& s_p1, uint8_t& s_p0,
                            uint8_t& s_q0, uint8_t& s_q1, uint8_t& s_q2, uint8_t& s_q3,
                            int32_t thr_edge, int32_t thr_flat, int32_t thr_strong_flat) noexcept {
    const int32_t p3 = static_cast<int32_t>(s_p3);
    const int32_t p2 = static_cast<int32_t>(s_p2);
    const int32_t p1 = static_cast<int32_t>(s_p1);
    const int32_t p0 = static_cast<int32_t>(s_p0);
    const int32_t q0 = static_cast<int32_t>(s_q0);
    const int32_t q1 = static_cast<int32_t>(s_q1);
    const int32_t q2 = static_cast<int32_t>(s_q2);
    const int32_t q3 = static_cast<int32_t>(s_q3);

    const int32_t d0  = q0 - p0;
    const int32_t ad0 = (d0 < 0) ? -d0 : d0;
    if (ad0 == 0 || ad0 >= thr_edge) {
        return; // Flat zero diff or true high-contrast edge: preserve bit-exact
    }

    const int32_t dp01 = std::abs(p1 - p0);
    const int32_t dp12 = std::abs(p2 - p1);
    const int32_t dq01 = std::abs(q1 - q0);
    const int32_t dq12 = std::abs(q2 - q1);
    const int32_t ap   = std::max(dp01, dp12);
    const int32_t aq   = std::max(dq01, dq12);
    if (ap >= thr_flat || aq >= thr_flat) {
        return; // High-frequency interior texture: do not blur
    }

    if (ap <= thr_strong_flat && aq <= thr_strong_flat) {
        // Strong flat-block adaptive deblocking ramp (MPEG-4 Annex F / ISO 13818-2 DC-step smoothing)
        const int32_t np0 = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
        const int32_t nq0 = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3;
        const int32_t np1 = (2 * p2 + 3 * p1 + 2 * p0 + q0 + 4) >> 3;
        const int32_t nq1 = (p0 + 2 * q0 + 3 * q1 + 2 * q2 + 4) >> 3;
        const int32_t np2 = (2 * p3 + 3 * p2 + 2 * p1 + p0 + 4) >> 3;
        const int32_t nq2 = (q0 + 2 * q1 + 3 * q2 + 2 * q3 + 4) >> 3;
        s_p2 = clamp_u8(np2);
        s_p1 = clamp_u8(np1);
        s_p0 = clamp_u8(np0);
        s_q0 = clamp_u8(nq0);
        s_q1 = clamp_u8(nq1);
        s_q2 = clamp_u8(nq2);
    } else {
        // Weak sloped-block adaptive boundary filter
        const int32_t tc    = std::max<int32_t>(1, thr_edge / 4);
        const int32_t raw_d = (4 * d0 + (p1 - q1) + 4) >> 3;
        const int32_t delta = std::clamp(raw_d, -tc, tc);
        const int32_t d1    = delta / 2;
        s_p0 = clamp_u8(p0 + delta);
        s_q0 = clamp_u8(q0 - delta);
        s_p1 = clamp_u8(p1 + d1);
        s_q1 = clamp_u8(q1 - d1);
    }
}

void deblock_plane_8x8(uint8_t* plane,
                       uint32_t stride,
                       uint32_t width,
                       uint32_t height,
                       uint32_t avg_qscale,
                       bool     is_chroma) noexcept {
    if (plane == nullptr || width < 16u || height < 16u || stride < width) return;

    const int32_t qp = static_cast<int32_t>(std::clamp(avg_qscale, 2u, 112u));
    const int32_t thr_edge = is_chroma
                                 ? std::clamp(qp * 2, 8, 42)
                                 : std::clamp(qp * 3, 12, 56);
    const int32_t thr_flat        = std::clamp(qp + 2, 5, 22);
    const int32_t thr_strong_flat = std::clamp(qp / 2 + 2, 3, 12);

    // 1. Vertical 8x8 block boundaries (filter horizontally across x = 8, 16, ...)
    for (uint32_t y = 0u; y < height; ++y) {
        uint8_t* row = plane + static_cast<std::size_t>(y) * stride;
        for (uint32_t bx = 8u; bx + 4u <= width; bx += 8u) {
            deblock_edge_1d(row[bx - 4u], row[bx - 3u], row[bx - 2u], row[bx - 1u],
                            row[bx + 0u], row[bx + 1u], row[bx + 2u], row[bx + 3u],
                            thr_edge, thr_flat, thr_strong_flat);
        }
    }

    // 2. Horizontal 8x8 block boundaries (filter vertically across y = 8, 16, ...)
    for (uint32_t by = 8u; by + 4u <= height; by += 8u) {
        uint8_t* r_p3 = plane + static_cast<std::size_t>(by - 4u) * stride;
        uint8_t* r_p2 = plane + static_cast<std::size_t>(by - 3u) * stride;
        uint8_t* r_p1 = plane + static_cast<std::size_t>(by - 2u) * stride;
        uint8_t* r_p0 = plane + static_cast<std::size_t>(by - 1u) * stride;
        uint8_t* r_q0 = plane + static_cast<std::size_t>(by + 0u) * stride;
        uint8_t* r_q1 = plane + static_cast<std::size_t>(by + 1u) * stride;
        uint8_t* r_q2 = plane + static_cast<std::size_t>(by + 2u) * stride;
        uint8_t* r_q3 = plane + static_cast<std::size_t>(by + 3u) * stride;
        for (uint32_t x = 0u; x < width; ++x) {
            deblock_edge_1d(r_p3[x], r_p2[x], r_p1[x], r_p0[x],
                            r_q0[x], r_q1[x], r_q2[x], r_q3[x],
                            thr_edge, thr_flat, thr_strong_flat);
        }
    }
}

} // namespace

void Mpeg2IpuDecoder::deblock_ycbcr420_8x8(uint8_t* y_plane,
                                           uint32_t y_stride,
                                           uint8_t* cb_plane,
                                           uint8_t* cr_plane,
                                           uint32_t c_stride,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t avg_qscale) noexcept {
    if (width == 0u || height == 0u) return;
    deblock_plane_8x8(y_plane, y_stride, width, height, avg_qscale, false);
    const uint32_t cw = width >> 1u;
    const uint32_t ch = height >> 1u;
    if (cw >= 16u && ch >= 16u) {
        deblock_plane_8x8(cb_plane, c_stride, cw, ch, avg_qscale, true);
        deblock_plane_8x8(cr_plane, c_stride, cw, ch, avg_qscale, true);
    }
}

void Mpeg2IpuDecoder::idct_8x8_avx2(int16_t block[64]) noexcept {
    auto load_row = [&](int r) noexcept -> __m256 {
        const __m128i row16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + r * 8));
        const __m256i row32 = _mm256_cvtepi16_epi32(row16);
        return _mm256_cvtepi32_ps(row32);
    };

    __m256 r0 = load_row(0);
    __m256 r1 = load_row(1);
    __m256 r2 = load_row(2);
    __m256 r3 = load_row(3);
    __m256 r4 = load_row(4);
    __m256 r5 = load_row(5);
    __m256 r6 = load_row(6);
    __m256 r7 = load_row(7);

    // Transpose so columns become lanes -> 1D IDCT on rows
    transpose8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
    idct_1d_avx2(r0, r1, r2, r3, r4, r5, r6, r7);
    transpose8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
    idct_1d_avx2(r0, r1, r2, r3, r4, r5, r6, r7);

    // Note: transpose8_ps + idct_1d(columns) + transpose8_ps + idct_1d(rows) yields rows in r0..r7
    //Wait: verify orientation! After first transpose, r0 holds col0..7 of row0..7, Wait:
    // r0_after_T = {X[0,0], X[1,0], X[2,0], ... X[7,0]} (column 0).
    //Wait: idct_1d_avx2 operates ACROSS vectors (r0..r7) at the same lane index!
    // So BEFORE transpose: r0[u] = X[0, u], r1[u] = X[1, u], ..., r7[u] = X[7, u].
    // Calling idct_1d_avx2(r0..r7) computes 1D IDCT along vertical index y for all 8 u lanes!
    // Wait: let's re-verify! In our 1D IDCT call above:
    // Step 1: transpose -> r_k[y] = X[y, k] -> idct_1d computes horizontal IDCT for all 8 y!
    // Step 2: transpose -> r_y[x] = temp[y, x] -> idct_1d computes vertical IDCT for all 8 x!
    // Result: r_y[x] = spatial[y, x]! That IS exact row-major output!
    auto store_row = [&](int r, __m256 v) noexcept {
        const __m256i i32 = _mm256_cvtps_epi32(v);
        const __m128i lo  = _mm256_castsi256_si128(i32);
        const __m128i hi  = _mm256_extracti128_si256(i32, 1);
        const __m128i i16 = _mm_packs_epi32(lo, hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(block + r * 8), i16);
    };

    store_row(0, r0);
    store_row(1, r1);
    store_row(2, r2);
    store_row(3, r3);
    store_row(4, r4);
    store_row(5, r5);
    store_row(6, r6);
    store_row(7, r7);
}

void Mpeg2IpuDecoder::csc_ycbcr420_to_rgba8_avx2(const uint8_t* y_plane,
                                                 uint32_t       y_stride,
                                                 const uint8_t* cb_plane,
                                                 const uint8_t* cr_plane,
                                                 uint32_t       c_stride,
                                                 uint32_t       width,
                                                 uint32_t       height,
                                                 uint8_t*       out_rgba8,
                                                 uint32_t       out_stride_bytes) noexcept {
    const __m256i v_16    = _mm256_set1_epi16(16);
    const __m256i v_128   = _mm256_set1_epi16(128);
    const __m256i v_298   = _mm256_set1_epi16(298);
    const __m256i v_409   = _mm256_set1_epi16(409);
    const __m256i v_100   = _mm256_set1_epi16(-100);
    const __m256i v_208   = _mm256_set1_epi16(-208);
    const __m256i v_516   = _mm256_set1_epi16(516);
    const __m256i v_zero  = _mm256_setzero_si256();
    const __m256i v_255   = _mm256_set1_epi16(255);
    const __m128i v_alpha = _mm_set1_epi8(static_cast<char>(0xFFu));

    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t* y_row  = y_plane + y * y_stride;
        const uint8_t* cb_row = cb_plane + (y >> 1u) * c_stride;
        const uint8_t* cr_row = cr_plane + (y >> 1u) * c_stride;
        uint8_t*       dst    = out_rgba8 + y * out_stride_bytes;

        uint32_t x = 0u;
        for (; x + 16u <= width; x += 16u) {
            const __m128i y8   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y_row + x));
            const __m128i cb8  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb_row + (x >> 1u)));
            const __m128i cr8  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cr_row + (x >> 1u)));
            const __m128i cb16 = _mm_unpacklo_epi8(cb8, cb8); // duplicate each chroma sample x2
            const __m128i cr16 = _mm_unpacklo_epi8(cr8, cr8);

            const __m256i C = _mm256_sub_epi16(_mm256_cvtepu8_epi16(y8), v_16);
            const __m256i D = _mm256_sub_epi16(_mm256_cvtepu8_epi16(cb16), v_128);
            const __m256i E = _mm256_sub_epi16(_mm256_cvtepu8_epi16(cr16), v_128);

            const __m256i y_scaled = _mm256_add_epi16(_mm256_mullo_epi16(C, v_298), v_128);
            // Compute in 32-bit for exact 409*E and 516*D without 16-bit overflow!
            const __m256i y32_lo = _mm256_srai_epi32(_mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(C)), _mm256_set1_epi32(298)),
                _mm256_set1_epi32(128)), 0);
            const __m256i y32_hi = _mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(C, 1)), _mm256_set1_epi32(298)),
                _mm256_set1_epi32(128));
            const __m256i d32_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(D));
            const __m256i d32_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(D, 1));
            const __m256i e32_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(E));
            const __m256i e32_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(E, 1));
            (void)y_scaled; (void)v_409; (void)v_100; (void)v_208; (void)v_516; (void)v_zero; (void)v_255;

            const __m256i r32_lo = _mm256_srai_epi32(_mm256_add_epi32(y32_lo, _mm256_mullo_epi32(e32_lo, _mm256_set1_epi32(409))), 8);
            const __m256i r32_hi = _mm256_srai_epi32(_mm256_add_epi32(y32_hi, _mm256_mullo_epi32(e32_hi, _mm256_set1_epi32(409))), 8);
            const __m256i g32_lo = _mm256_srai_epi32(_mm256_sub_epi32(_mm256_sub_epi32(y32_lo, _mm256_mullo_epi32(d32_lo, _mm256_set1_epi32(100))), _mm256_mullo_epi32(e32_lo, _mm256_set1_epi32(208))), 8);
            const __m256i g32_hi = _mm256_srai_epi32(_mm256_sub_epi32(_mm256_sub_epi32(y32_hi, _mm256_mullo_epi32(d32_hi, _mm256_set1_epi32(100))), _mm256_mullo_epi32(e32_hi, _mm256_set1_epi32(208))), 8);
            const __m256i b32_lo = _mm256_srai_epi32(_mm256_add_epi32(y32_lo, _mm256_mullo_epi32(d32_lo, _mm256_set1_epi32(516))), 8);
            const __m256i b32_hi = _mm256_srai_epi32(_mm256_add_epi32(y32_hi, _mm256_mullo_epi32(d32_hi, _mm256_set1_epi32(516))), 8);

            auto pack_u8_16 = [](__m256i lo32, __m256i hi32) noexcept -> __m128i {
                const __m128i lo0 = _mm256_castsi256_si128(lo32);
                const __m128i lo1 = _mm256_extracti128_si256(lo32, 1);
                const __m128i hi0 = _mm256_castsi256_si128(hi32);
                const __m128i hi1 = _mm256_extracti128_si256(hi32, 1);
                return _mm_packus_epi16(_mm_packs_epi32(lo0, lo1), _mm_packs_epi32(hi0, hi1));
            };

            const __m128i r8 = pack_u8_16(r32_lo, r32_hi);
            const __m128i g8 = pack_u8_16(g32_lo, g32_hi);
            const __m128i b8 = pack_u8_16(b32_lo, b32_hi);

            const __m128i rg_lo = _mm_unpacklo_epi8(r8, g8);
            const __m128i rg_hi = _mm_unpackhi_epi8(r8, g8);
            const __m128i ba_lo = _mm_unpacklo_epi8(b8, v_alpha);
            const __m128i ba_hi = _mm_unpackhi_epi8(b8, v_alpha);

            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x * 4u +  0u), _mm_unpacklo_epi16(rg_lo, ba_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x * 4u + 16u), _mm_unpackhi_epi16(rg_lo, ba_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x * 4u + 32u), _mm_unpacklo_epi16(rg_hi, ba_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x * 4u + 48u), _mm_unpackhi_epi16(rg_hi, ba_hi));
        }

        for (; x < width; ++x) {
            const int32_t C = static_cast<int32_t>(y_row[x]) - 16;
            const int32_t D = static_cast<int32_t>(cb_row[x >> 1u]) - 128;
            const int32_t E = static_cast<int32_t>(cr_row[x >> 1u]) - 128;
            const int32_t base = 298 * C + 128;
            dst[x * 4u + 0u] = clamp_u8((base + 409 * E) >> 8);
            dst[x * 4u + 1u] = clamp_u8((base - 100 * D - 208 * E) >> 8);
            dst[x * 4u + 2u] = clamp_u8((base + 516 * D) >> 8);
            dst[x * 4u + 3u] = 255u;
        }
    }
}

// ============================================================================
// Mpeg2IpuDecoder: Slice / Macroblock / PS2 IPU Decoder
// ============================================================================
namespace {

bool decode_mpeg2_block_coeffs(BitReader&               br,
                               bool                     is_intra,
                               bool                     intra_vlc_format,
                               bool                     alternate_scan,
                               uint8_t                  intra_dc_precision,
                               int32_t                  quant_scale,
                               const std::array<uint8_t, 64>& qmat,
                               int32_t&                 dc_pred,
                               bool                     is_chroma,
                               int16_t                  out_spatial[64]) noexcept {
    int16_t qf[64]{};
    const auto& scan = alternate_scan ? kAlternateScan : kZigZagScan;

    int k = 0;
    if (is_intra) {
        int16_t dc_size = 0;
        const bool ok_dc = is_chroma ? decode_vlc(br, kTableB13_DcChroma, dc_size)
                                     : decode_vlc(br, kTableB12_DcLum, dc_size);
        if (!ok_dc) return false;
        int32_t dc_diff = 0;
        if (dc_size > 0) {
            if (br.bits_remaining() < static_cast<std::size_t>(dc_size)) return false;
            const uint32_t raw = br.read_bits(dc_size);
            const uint32_t half = 1u << (dc_size - 1);
            dc_diff = (raw >= half) ? static_cast<int32_t>(raw)
                                    : (static_cast<int32_t>(raw) - ((1 << dc_size) - 1));
        }
        dc_pred += dc_diff;
        qf[0] = static_cast<int16_t>(dc_pred);
        k = 1;
    }

    while (k < 64) {
        bool    eob   = false;
        uint8_t run   = 0u;
        int16_t level = 0;
        const bool first_non_intra = (!is_intra && k == 0);
        if (!decode_dct_coeff(br, is_intra && intra_vlc_format, first_non_intra, eob, run, level)) {
            return false;
        }
        if (eob) break;
        k += static_cast<int>(run);
        if (k >= 64) break;
        qf[scan[static_cast<std::size_t>(k)]] = level;
        ++k;
    }

    int16_t dequant[64]{};
    int32_t sum = 0;
    if (is_intra) {
        const int32_t dc_mult = 8 >> intra_dc_precision;
        dequant[0] = static_cast<int16_t>(clamp_i16_signed(static_cast<int32_t>(qf[0]) * dc_mult, -2048, 2047));
        sum += dequant[0];
        for (int p = 1; p < 64; ++p) {
            if (qf[p] == 0) continue;
            const int32_t val = (2 * static_cast<int32_t>(qf[p]) * quant_scale * static_cast<int32_t>(qmat[static_cast<std::size_t>(p)])) / 32;
            dequant[p] = static_cast<int16_t>(clamp_i16_signed(val, -2048, 2047));
            sum += dequant[p];
        }
    } else {
        for (int p = 0; p < 64; ++p) {
            if (qf[p] == 0) continue;
            const int32_t sign = (qf[p] > 0) ? 1 : -1;
            const int32_t mag  = std::abs(static_cast<int32_t>(qf[p]));
            const int32_t val  = sign * (((2 * mag + 1) * quant_scale * static_cast<int32_t>(qmat[static_cast<std::size_t>(p)])) / 32);
            dequant[p] = static_cast<int16_t>(clamp_i16_signed(val, -2048, 2047));
            sum += dequant[p];
        }
    }
    // ISO/IEC 13818-2 Section 7.4.4 mismatch control
    if ((sum & 1) == 0) {
        dequant[63] = static_cast<int16_t>(dequant[63] ^ 1);
    }

    Mpeg2IpuDecoder::idct_8x8_avx2(dequant);
    std::memcpy(out_spatial, dequant, sizeof(dequant));
    return true;
}

[[nodiscard]] std::size_t find_next_start_code(const uint8_t* data,
                                               std::size_t    size,
                                               std::size_t    start) noexcept {
    std::size_t p = start;
    while (p + 3u <= size) {
        if (data[p] == 0x00u && data[p + 1u] == 0x00u && data[p + 2u] == 0x01u) {
            return p;
        }
        ++p;
    }
    return size;
}

} // namespace

bool Mpeg2IpuDecoder::decode_ipu_idec_block(const uint8_t*                   bitstream,
                                            std::size_t                      bit_offset,
                                            std::size_t                      total_bits,
                                            uint32_t                         qsc,
                                            uint8_t                          dtd,
                                            uint8_t                          sgn,
                                            uint8_t                          dte,
                                            uint8_t                          ofm,
                                            std::size_t&                     out_bits_consumed,
                                            std::array<uint8_t, 16 * 16 * 4>& out_rgba8) {
    (void)dtd;
    (void)dte;
    (void)ofm;
    if (bitstream == nullptr || bit_offset >= total_bits) {
        out_bits_consumed = 0u;
        return false;
    }

    BitReader br(bitstream, (total_bits + 7u) / 8u, bit_offset);
    int32_t dc_pred[3]{128, 128, 128};
    const int32_t qscale = static_cast<int32_t>(std::max(1u, qsc) * 2u);

    std::array<uint8_t, 16 * 16> mb_y{};
    std::array<uint8_t, 8 * 8>   mb_cb{};
    std::array<uint8_t, 8 * 8>   mb_cr{};
    const int32_t bias = sgn ? 128 : 0;

    for (int b = 0; b < 6; ++b) {
        int16_t block[64]{};
        const int cc = (b < 4) ? 0 : (b - 3);
        if (!decode_mpeg2_block_coeffs(br, true, false, false, 0u, qscale,
                                       seq_.intra_quant_matrix, dc_pred[cc], b >= 4, block)) {
            return false;
        }
        if (b < 4) {
            const int bx = (b & 1) * 8;
            const int by = (b >> 1) * 8;
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) {
                    mb_y[static_cast<std::size_t>((by + r) * 16 + (bx + c))] =
                        clamp_u8(static_cast<int32_t>(block[r * 8 + c]) + bias);
                }
            }
        } else {
            auto& dst_c = (b == 4) ? mb_cb : mb_cr;
            for (int i = 0; i < 64; ++i) {
                dst_c[static_cast<std::size_t>(i)] =
                    clamp_u8(static_cast<int32_t>(block[i]) + bias);
            }
        }
    }

    out_bits_consumed = br.bit_position() - bit_offset;
    csc_ycbcr420_to_rgba8_avx2(mb_y.data(), 16u, mb_cb.data(), mb_cr.data(), 8u,
                               16u, 16u, out_rgba8.data(), 16u * 4u);
    return true;
}

bool Mpeg2IpuDecoder::decode_single_picture(const uint8_t*     pic_data,
                                            std::size_t        pic_size,
                                            DecodedVideoFrame& out_frame,
                                            uint64_t           pts_90khz) {
    if (!has_seq_hdr_ || seq_.width == 0u || seq_.height == 0u) {
        return false;
    }

    const uint32_t stride_y  = seq_.mb_width * 16u;
    const uint32_t stride_c  = seq_.mb_width * 8u;
    const uint32_t plane_h_y = seq_.mb_height * 16u;
    const uint32_t plane_h_c = seq_.mb_height * 8u;

    cur_y_.assign(static_cast<std::size_t>(stride_y) * plane_h_y, 16u);
    cur_cb_.assign(static_cast<std::size_t>(stride_c) * plane_h_c, 128u);
    cur_cr_.assign(static_cast<std::size_t>(stride_c) * plane_h_c, 128u);
    if (ref_y_.size() != cur_y_.size()) {
        ref_y_.assign(cur_y_.size(), 16u);
        ref_cb_.assign(cur_cb_.size(), 128u);
        ref_cr_.assign(cur_cr_.size(), 128u);
    }

    uint8_t  pic_coding_type = 1u;
    uint64_t qscale_sum      = 0u;
    uint32_t qscale_cnt      = 0u;
    // Scan picture header (0x00), optional picture coding ext (0xB5 ext=8), and slices (0x01..0xAF)
    std::size_t pos = 0u;
    while (pos + 4u <= pic_size) {
        if (pic_data[pos] != 0x00u || pic_data[pos + 1u] != 0x00u || pic_data[pos + 2u] != 0x01u) {
            ++pos;
            continue;
        }
        const uint8_t code = pic_data[pos + 3u];
        const std::size_t next = find_next_start_code(pic_data, pic_size, pos + 4u);
        const std::size_t chunk_len = next - (pos + 4u);
        BitReader br(pic_data + pos + 4u, chunk_len);

        if (code == 0x00u) {
            br.skip_bits(10); // temporal_reference
            pic_coding_type = static_cast<uint8_t>(br.read_bits(3));
            br.skip_bits(16); // vbv_delay
            if (pic_coding_type == 2u || pic_coding_type == 3u) {
                seq_.full_pel_forward = static_cast<uint8_t>(br.read_bits(1));
                const uint8_t f_code  = static_cast<uint8_t>(br.read_bits(3));
                seq_.f_code[0][0] = f_code;
                seq_.f_code[0][1] = f_code;
            }
        } else if (code == 0xB5u) {
            const uint8_t ext_id = static_cast<uint8_t>(br.read_bits(4));
            if (ext_id == 8u) {
                seq_.f_code[0][0]         = static_cast<uint8_t>(br.read_bits(4));
                seq_.f_code[0][1]         = static_cast<uint8_t>(br.read_bits(4));
                seq_.f_code[1][0]         = static_cast<uint8_t>(br.read_bits(4));
                seq_.f_code[1][1]         = static_cast<uint8_t>(br.read_bits(4));
                seq_.intra_dc_precision   = static_cast<uint8_t>(br.read_bits(2));
                br.skip_bits(3); // picture_structure + top_field_first
                seq_.frame_pred_frame_dct = static_cast<uint8_t>(br.read_bits(1));
                seq_.concealment_mv       = static_cast<uint8_t>(br.read_bits(1));
                seq_.q_scale_type         = static_cast<uint8_t>(br.read_bits(1));
                seq_.intra_vlc_format     = static_cast<uint8_t>(br.read_bits(1));
                seq_.alternate_scan       = static_cast<uint8_t>(br.read_bits(1));
            }
        } else if (code >= 0x01u && code <= 0xAFu) {
            const uint32_t mb_row = static_cast<uint32_t>(code - 1u);
            if (mb_row >= seq_.mb_height) {
                pos = next;
                continue;
            }

            uint32_t q_code = br.read_bits(5);
            int32_t  qscale = seq_.q_scale_type ? kNonLinearQuantScale[q_code] : static_cast<int32_t>(q_code * 2u);
            while (br.bits_remaining() >= 1u && br.read_bits(1) == 1u) {
                br.skip_bits(8);
            }

            const int32_t dc_reset = 1 << (7 + seq_.intra_dc_precision);
            int32_t dc_pred[3]{dc_reset, dc_reset, dc_reset};
            int32_t pmv_x = 0;
            int32_t pmv_y = 0;
            int32_t mb_col = -1;

            while (br.bits_remaining() >= 1u) {
                // Stop before trailing zero byte stuffing at end of slice
                if (br.bits_remaining() <= 24u && br.peek_bits(static_cast<int>(br.bits_remaining())) == 0u) {
                    break;
                }
                int32_t mba_inc = 0;
                for (;;) {
                    int16_t inc_v = 0;
                    if (!decode_vlc(br, kTableB1_MbaInc, inc_v)) {
                        mba_inc = -1;
                        break;
                    }
                    if (inc_v == 34) {
                        mba_inc += 33;
                    } else if (inc_v == 35) {
                        continue;
                    } else {
                        mba_inc += inc_v;
                        break;
                    }
                }
                if (mba_inc <= 0) break;

                // Handle skipped macroblocks in P-pictures (MC (0, 0), reset PMV)
                for (int32_t s = 1; s < mba_inc; ++s) {
                    ++mb_col;
                    if (mb_col >= static_cast<int32_t>(seq_.mb_width)) break;
                    pmv_x = 0;
                    pmv_y = 0;
                    dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_reset;
                    motion_compensate_plane(ref_y_.data(), stride_y, stride_y, plane_h_y,
                                            mb_col * 16, static_cast<int32_t>(mb_row) * 16,
                                            16, 16, 0, 0, cur_y_.data());
                    motion_compensate_plane(ref_cb_.data(), stride_c, stride_c, plane_h_c,
                                            mb_col * 8, static_cast<int32_t>(mb_row) * 8,
                                            8, 8, 0, 0, cur_cb_.data());
                    motion_compensate_plane(ref_cr_.data(), stride_c, stride_c, plane_h_c,
                                            mb_col * 8, static_cast<int32_t>(mb_row) * 8,
                                            8, 8, 0, 0, cur_cr_.data());
                }

                ++mb_col;
                if (mb_col >= static_cast<int32_t>(seq_.mb_width)) break;

                uint8_t mb_flags = 0u;
                const bool ok_type = (pic_coding_type == 1u)
                                         ? decode_mb_type_i(br, mb_flags)
                                         : decode_mb_type_p(br, mb_flags);
                if (!ok_type) break;

                if ((mb_flags & kMbMotionForward) != 0u && seq_.frame_pred_frame_dct == 0u) {
                    br.skip_bits(2); // frame_motion_type
                }
                if (((mb_flags & kMbIntra) != 0u || (mb_flags & kMbPattern) != 0u) &&
                    seq_.frame_pred_frame_dct == 0u) {
                    br.skip_bits(1); // dct_type
                }
                if ((mb_flags & kMbQuant) != 0u) {
                    q_code = br.read_bits(5);
                    qscale = seq_.q_scale_type ? kNonLinearQuantScale[q_code] : static_cast<int32_t>(q_code * 2u);
                }
                qscale_sum += static_cast<uint64_t>(std::max<int32_t>(qscale, 1));
                ++qscale_cnt;

                int32_t mv_x = 0;
                int32_t mv_y = 0;
                if ((mb_flags & kMbMotionForward) != 0u) {
                    auto decode_mv_comp = [&](uint8_t f_code, int32_t& pmv) -> int32_t {
                        int16_t mcode = 0;
                        if (!decode_vlc(br, kTableB10_MotionCode, mcode)) return 0;
                        const int32_t r_size = std::max(0, static_cast<int32_t>(f_code) - 1);
                        int32_t delta = 0;
                        if (mcode != 0) {
                            const int32_t res = (r_size > 0) ? static_cast<int32_t>(br.read_bits(r_size)) : 0;
                            delta = ((std::abs(static_cast<int32_t>(mcode)) - 1) << r_size) + res + 1;
                            if (mcode < 0) delta = -delta;
                        }
                        const int32_t high  = (16 << r_size) - 1;
                        const int32_t low   = -(16 << r_size);
                        const int32_t range = 32 << r_size;
                        int32_t vec = pmv + delta;
                        if (vec < low)  vec += range;
                        if (vec > high) vec -= range;
                        pmv = vec;
                        return seq_.full_pel_forward ? (vec * 2) : vec;
                    };
                    mv_x = decode_mv_comp(seq_.f_code[0][0], pmv_x);
                    mv_y = decode_mv_comp(seq_.f_code[0][1], pmv_y);
                } else if ((mb_flags & kMbIntra) == 0u || seq_.concealment_mv == 0u) {
                    pmv_x = 0;
                    pmv_y = 0;
                }

                const bool is_intra = (mb_flags & kMbIntra) != 0u;
                if (!is_intra) {
                    dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_reset;
                    motion_compensate_plane(ref_y_.data(), stride_y, stride_y, plane_h_y,
                                            mb_col * 16, static_cast<int32_t>(mb_row) * 16,
                                            16, 16, mv_x, mv_y, cur_y_.data());
                    motion_compensate_plane(ref_cb_.data(), stride_c, stride_c, plane_h_c,
                                            mb_col * 8, static_cast<int32_t>(mb_row) * 8,
                                            8, 8, mv_x / 2, mv_y / 2, cur_cb_.data());
                    motion_compensate_plane(ref_cr_.data(), stride_c, stride_c, plane_h_c,
                                            mb_col * 8, static_cast<int32_t>(mb_row) * 8,
                                            8, 8, mv_x / 2, mv_y / 2, cur_cr_.data());
                }

                uint8_t cbp = is_intra ? 0x3Fu : 0u;
                if (!is_intra && (mb_flags & kMbPattern) != 0u) {
                    int16_t cbp_v = 0;
                    if (!decode_vlc(br, kTableB9_Cbp, cbp_v)) break;
                    cbp = static_cast<uint8_t>(cbp_v);
                }

                const auto& qmat = is_intra ? seq_.intra_quant_matrix : seq_.non_intra_quant_matrix;
                for (int b = 0; b < 6; ++b) {
                    if ((cbp & (1u << (5 - b))) == 0u) continue;
                    int16_t block[64]{};
                    const int cc = (b < 4) ? 0 : (b - 3);
                    if (!decode_mpeg2_block_coeffs(br, is_intra, seq_.intra_vlc_format != 0u,
                                                   seq_.alternate_scan != 0u, seq_.intra_dc_precision,
                                                   qscale, qmat, dc_pred[cc], b >= 4, block)) {
                        return false;
                    }
                    if (b < 4) {
                        const int px0 = mb_col * 16 + (b & 1) * 8;
                        const int py0 = static_cast<int32_t>(mb_row) * 16 + (b >> 1) * 8;
                        for (int r = 0; r < 8; ++r) {
                            uint8_t* dst = cur_y_.data() + static_cast<uint32_t>(py0 + r) * stride_y + px0;
                            for (int c = 0; c < 8; ++c) {
                                const int32_t base = is_intra ? 0 : static_cast<int32_t>(dst[c]);
                                dst[c] = clamp_u8(base + static_cast<int32_t>(block[r * 8 + c]));
                            }
                        }
                    } else {
                        const int px0 = mb_col * 8;
                        const int py0 = static_cast<int32_t>(mb_row) * 8;
                        auto& plane   = (b == 4) ? cur_cb_ : cur_cr_;
                        for (int r = 0; r < 8; ++r) {
                            uint8_t* dst = plane.data() + static_cast<uint32_t>(py0 + r) * stride_c + px0;
                            for (int c = 0; c < 8; ++c) {
                                const int32_t base = is_intra ? 0 : static_cast<int32_t>(dst[c]);
                                dst[c] = clamp_u8(base + static_cast<int32_t>(block[r * 8 + c]));
                            }
                        }
                    }
                }
            }
        }
        pos = next;
    }

    out_frame.width               = seq_.width;
    out_frame.height              = seq_.height;
    out_frame.pts_90khz           = pts_90khz;
    out_frame.picture_coding_type = pic_coding_type;
    out_frame.is_keyframe         = (pic_coding_type == 1u);
    out_frame.rgba8.resize(static_cast<std::size_t>(seq_.width) * seq_.height * 4u);

    if (deblock_enabled_) {
        // Out-of-loop deblocking into reusable scratch planes so ref_* stays pristine for P-frame MC
        deblock_y_  = cur_y_;
        deblock_cb_ = cur_cb_;
        deblock_cr_ = cur_cr_;
        const uint32_t avg_qscale = (qscale_cnt > 0u)
                                        ? static_cast<uint32_t>(qscale_sum / qscale_cnt)
                                        : 16u;
        deblock_ycbcr420_8x8(deblock_y_.data(), stride_y,
                             deblock_cb_.data(), deblock_cr_.data(), stride_c,
                             seq_.width, seq_.height, avg_qscale);
        csc_ycbcr420_to_rgba8_avx2(deblock_y_.data(), stride_y,
                                   deblock_cb_.data(), deblock_cr_.data(), stride_c,
                                   seq_.width, seq_.height, out_frame.rgba8.data(), seq_.width * 4u);
    } else {
        csc_ycbcr420_to_rgba8_avx2(cur_y_.data(), stride_y, cur_cb_.data(), cur_cr_.data(), stride_c,
                                   seq_.width, seq_.height, out_frame.rgba8.data(), seq_.width * 4u);
    }

    // Promote unfiltered decoded picture as reference for upcoming P-frames
    ref_y_.swap(cur_y_);
    ref_cb_.swap(cur_cb_);
    ref_cr_.swap(cur_cr_);
    return true;
}

bool Mpeg2IpuDecoder::decode_stream(const uint8_t*                  es_data,
                                    std::size_t                     es_size,
                                    std::vector<DecodedVideoFrame>& out_frames,
                                    uint64_t                        default_pts_90khz) {
    out_frames.clear();
    if (es_data == nullptr || es_size < 4u) {
        return false;
    }

    std::vector<std::size_t> pic_offsets;
    std::size_t              pos = 0u;

    while (pos + 4u <= es_size) {
        if (es_data[pos] != 0x00u || es_data[pos + 1u] != 0x00u || es_data[pos + 2u] != 0x01u) {
            ++pos;
            continue;
        }
        const uint8_t code = es_data[pos + 3u];
        if (code == 0xB3u) {
            const std::size_t next = find_next_start_code(es_data, es_size, pos + 4u);
            BitReader br(es_data + pos + 4u, next - (pos + 4u));
            if (br.bits_remaining() >= 64u) {
                seq_.width              = br.read_bits(12);
                seq_.height             = br.read_bits(12);
                seq_.aspect_ratio_code  = static_cast<uint8_t>(br.read_bits(4));
                seq_.frame_rate_code    = static_cast<uint8_t>(br.read_bits(4));
                br.skip_bits(18 + 1 + 10 + 1);
                if (br.read_bits(1) == 1u) {
                    for (int i = 0; i < 64; ++i) {
                        seq_.intra_quant_matrix[kZigZagScan[static_cast<std::size_t>(i)]] =
                            static_cast<uint8_t>(br.read_bits(8));
                    }
                } else {
                    seq_.intra_quant_matrix = kDefaultIntraQuantMatrix;
                }
                if (br.bits_remaining() >= 1u && br.read_bits(1) == 1u) {
                    for (int i = 0; i < 64; ++i) {
                        seq_.non_intra_quant_matrix[kZigZagScan[static_cast<std::size_t>(i)]] =
                            static_cast<uint8_t>(br.read_bits(8));
                    }
                } else {
                    seq_.non_intra_quant_matrix.fill(16u);
                }
                seq_.mb_width  = (seq_.width + 15u) / 16u;
                seq_.mb_height = (seq_.height + 15u) / 16u;
                has_seq_hdr_   = (seq_.width > 0u && seq_.height > 0u);
            }
            pos = next;
            continue;
        }
        if (code == 0xB5u) {
            const std::size_t next = find_next_start_code(es_data, es_size, pos + 4u);
            BitReader br(es_data + pos + 4u, next - (pos + 4u));
            if (br.bits_remaining() >= 4u && br.peek_bits(4) == 1u) {
                br.skip_bits(4 + 8 + 1 + 2);
                const uint32_t w_ext = br.read_bits(2);
                const uint32_t h_ext = br.read_bits(2);
                seq_.width     |= (w_ext << 12u);
                seq_.height    |= (h_ext << 12u);
                seq_.mb_width   = (seq_.width + 15u) / 16u;
                seq_.mb_height  = (seq_.height + 15u) / 16u;
            }
            pos = next;
            continue;
        }
        if (code == 0x00u) {
            pic_offsets.push_back(pos);
        }
        ++pos;
    }

    for (std::size_t i = 0u; i < pic_offsets.size(); ++i) {
        const std::size_t start = pic_offsets[i];
        const std::size_t end   = (i + 1u < pic_offsets.size()) ? pic_offsets[i + 1u] : es_size;
        DecodedVideoFrame frame{};
        if (decode_single_picture(es_data + start, end - start, frame,
                                  default_pts_90khz + static_cast<uint64_t>(i) * 3000u)) {
            out_frames.push_back(std::move(frame));
        }
    }

    return !out_frames.empty();
}

// ============================================================================
// Self-Contained Test MPEG-2 (I-frame + Motion-Compensated P-frame) + .PSS Encoder
// ============================================================================
bool Mpeg2IpuDecoder::encode_test_mpeg2_pss(uint32_t                                 width,
                                            uint32_t                                 height,
                                            const std::vector<std::vector<uint8_t>>& frames_rgba8,
                                            int32_t                                  p_frame_mv_x_halfpel,
                                            int32_t                                  p_frame_mv_y_halfpel,
                                            const std::vector<float>&                pcm_48k_stereo,
                                            std::vector<uint8_t>&                    out_pss) {
    out_pss.clear();
    if (width == 0u || height == 0u || (width % 16u) != 0u || (height % 16u) != 0u || frames_rgba8.empty()) {
        return false;
    }

    const uint32_t mb_w = width / 16u;
    const uint32_t mb_h = height / 16u;

    BitWriter es;
    // Sequence Header (0xB3)
    es.write_u32_be(0x000001B3u);
    es.write_bits(width, 12);
    es.write_bits(height, 12);
    es.write_bits(1u, 4);     // 1:1 SAR
    es.write_bits(5u, 4);     // 30 fps
    es.write_bits(0x3FFFFu, 18);
    es.write_bits(1u, 1);
    es.write_bits(112u, 10);
    es.write_bits(0u, 1);
    es.write_bits(0u, 1);     // default intra quant
    es.write_bits(0u, 1);     // default non-intra quant

    // Sequence Extension (0xB5 ext=1)
    es.write_u32_be(0x000001B5u);
    es.write_bits(1u, 4);     // ext_id=1
    es.write_bits(0x48u, 8);  // MP@ML
    es.write_bits(1u, 1);     // progressive
    es.write_bits(1u, 2);     // 4:2:0
    es.write_bits(0u, 2);
    es.write_bits(0u, 2);
    es.write_bits(0u, 12);
    es.write_bits(1u, 1);
    es.write_bits(0u, 8);
    es.write_bits(1u, 1);
    es.write_bits(0u, 2);
    es.write_bits(0u, 5);

    auto rgba_to_ycbcr420 = [&](const std::vector<uint8_t>& rgba,
                                std::vector<uint8_t>&       y_out,
                                std::vector<uint8_t>&       cb_out,
                                std::vector<uint8_t>&       cr_out) {
        y_out.resize(static_cast<std::size_t>(width) * height);
        cb_out.resize(static_cast<std::size_t>(width / 2u) * (height / 2u));
        cr_out.resize(static_cast<std::size_t>(width / 2u) * (height / 2u));
        for (uint32_t y = 0u; y < height; ++y) {
            for (uint32_t x = 0u; x < width; ++x) {
                const std::size_t p = (static_cast<std::size_t>(y) * width + x) * 4u;
                const double r = rgba[p + 0u];
                const double g = rgba[p + 1u];
                const double b = rgba[p + 2u];
                y_out[y * width + x] = clamp_u8(static_cast<int32_t>(std::llround(16.0 + (65.738 * r + 129.057 * g + 25.064 * b) / 256.0)));
                if ((y & 1u) == 0u && (x & 1u) == 0u) {
                    const std::size_t cidx = (y >> 1u) * (width >> 1u) + (x >> 1u);
                    cb_out[cidx] = clamp_u8(static_cast<int32_t>(std::llround(128.0 + (-37.945 * r - 74.494 * g + 112.439 * b) / 256.0)));
                    cr_out[cidx] = clamp_u8(static_cast<int32_t>(std::llround(128.0 + (112.439 * r - 94.154 * g - 18.285 * b) / 256.0)));
                }
            }
        }
    };

    const uint32_t q_code = 4u; // qscale = 8 for crisp quality
    const int32_t  qscale = static_cast<int32_t>(q_code * 2u);

    std::vector<uint8_t> ref_y, ref_cb, ref_cr;

    for (std::size_t fidx = 0u; fidx < frames_rgba8.size(); ++fidx) {
        if (frames_rgba8[fidx].size() < static_cast<std::size_t>(width) * height * 4u) {
            return false;
        }
        const bool is_i = (fidx == 0u);
        std::vector<uint8_t> y_plane, cb_plane, cr_plane;
        rgba_to_ycbcr420(frames_rgba8[fidx], y_plane, cb_plane, cr_plane);

        // Picture Header (0x00)
        es.write_u32_be(0x00000100u);
        es.write_bits(static_cast<uint32_t>(fidx), 10);
        es.write_bits(is_i ? 1u : 2u, 3);
        es.write_bits(0xFFFFu, 16);
        if (!is_i) {
            es.write_bits(0u, 1); // half-pel forward MV
            es.write_bits(2u, 3); // f_code = 2 -> r_size = 1 (supports -32..+31 half-pel)
        }

        // Picture Coding Extension (0xB5 ext=8)
        es.write_u32_be(0x000001B5u);
        es.write_bits(8u, 4);
        es.write_bits(2u, 4); // f_code[0][0] = 2
        es.write_bits(2u, 4); // f_code[0][1] = 2
        es.write_bits(15u, 4);
        es.write_bits(15u, 4);
        es.write_bits(0u, 2); // intra_dc_precision = 8-bit
        es.write_bits(3u, 2); // frame picture
        es.write_bits(1u, 1);
        es.write_bits(1u, 1); // frame_pred_frame_dct = 1
        es.write_bits(0u, 1);
        es.write_bits(0u, 1); // q_scale_type = 0
        es.write_bits(0u, 1); // intra_vlc_format = 0 (Table B.14)
        es.write_bits(0u, 1); // alternate_scan = 0 (ZigZag)
        es.write_bits(0u, 1);
        es.write_bits(1u, 1);
        es.write_bits(1u, 1);
        es.write_bits(0u, 1);

        if (is_i) {
            ref_y  = y_plane;
            ref_cb = cb_plane;
            ref_cr = cr_plane;
        }

        for (uint32_t mb_row = 0u; mb_row < mb_h; ++mb_row) {
            es.write_u32_be(0x00000100u + (mb_row + 1u));
            es.write_bits(q_code, 5);
            es.write_bits(0u, 1); // extra_bit_slice

            int32_t dc_pred[3]{128, 128, 128};
            int32_t pmv_x = 0;
            int32_t pmv_y = 0;

            for (uint32_t mb_col = 0u; mb_col < mb_w; ++mb_col) {
                es.write_bits(1u, 1); // MBA increment = 1
                if (is_i) {
                    es.write_bits(1u, 1); // MB_INTRA
                    for (int b = 0; b < 6; ++b) {
                        int16_t spatial[64]{};
                        if (b < 4) {
                            const uint32_t bx = mb_col * 16u + static_cast<uint32_t>((b & 1) * 8);
                            const uint32_t by = mb_row * 16u + static_cast<uint32_t>((b >> 1) * 8);
                            for (uint32_t r = 0u; r < 8u; ++r) {
                                for (uint32_t c = 0u; c < 8u; ++c) {
                                    spatial[r * 8u + c] = y_plane[(by + r) * width + (bx + c)];
                                }
                            }
                        } else {
                            const auto& cp = (b == 4) ? cb_plane : cr_plane;
                            const uint32_t bx = mb_col * 8u;
                            const uint32_t by = mb_row * 8u;
                            for (uint32_t r = 0u; r < 8u; ++r) {
                                for (uint32_t c = 0u; c < 8u; ++c) {
                                    spatial[r * 8u + c] = cp[(by + r) * (width / 2u) + (bx + c)];
                                }
                            }
                        }

                        int16_t dct[64]{};
                        fdct_8x8_scalar(spatial, dct);

                        const int cc = (b < 4) ? 0 : (b - 3);
                        const int32_t qdc = static_cast<int32_t>(std::llround(static_cast<double>(dct[0]) / 8.0));
                        const int32_t diff = qdc - dc_pred[cc];
                        dc_pred[cc] = qdc;
                        if (b < 4) encode_dc_diff_lum(es, diff);
                        else       encode_dc_diff_chroma(es, diff);

                        uint8_t run = 0u;
                        for (int k = 1; k < 64; ++k) {
                            const std::size_t p = kZigZagScan[static_cast<std::size_t>(k)];
                            const int32_t denom = 2 * qscale * static_cast<int32_t>(kDefaultIntraQuantMatrix[p]);
                            const int32_t qval  = (32 * static_cast<int32_t>(dct[p]) +
                                                   ((dct[p] >= 0) ? (denom / 2) : -(denom / 2))) / denom;
                            if (qval == 0) {
                                ++run;
                            } else {
                                encode_dct_coeff_b14(es, run, static_cast<int16_t>(qval), false);
                                run = 0u;
                            }
                        }
                        encode_dct_coeff_b14(es, 0u, 0, false); // EOB
                    }
                } else {
                    // P-frame: MC + NotCoded (`001`) with forward half-pel MV
                    es.write_bits(0x01u, 3);
                    encode_motion_code(es, p_frame_mv_x_halfpel - pmv_x, 1);
                    pmv_x = p_frame_mv_x_halfpel;
                    encode_motion_code(es, p_frame_mv_y_halfpel - pmv_y, 1);
                    pmv_y = p_frame_mv_y_halfpel;
                }
            }
        }
    }
    es.write_u32_be(0x000001B7u); // Sequence End
    const std::vector<uint8_t> video_es = es.take();

    // Mux into Sony PS2 .PSS Program Stream
    auto append_be16 = [&](uint16_t v) {
        out_pss.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        out_pss.push_back(static_cast<uint8_t>(v & 0xFFu));
    };

    // Pack Header (0x000001BA, 14 bytes)
    const uint8_t pack_hdr[14] = {
        0x00u, 0x00u, 0x01u, 0xBAu,
        0x44u, 0x00u, 0x04u, 0x00u, 0x04u, 0x01u,
        0x01u, 0x89u, 0xC3u, 0xF8u,
    };
    out_pss.insert(out_pss.end(), pack_hdr, pack_hdr + sizeof(pack_hdr));

    // Video PES (0x000001E0)
    {
        const std::size_t pes_payload = 8u + video_es.size(); // 3b PES + 5b PTS + ES
        out_pss.push_back(0x00u); out_pss.push_back(0x00u); out_pss.push_back(0x01u); out_pss.push_back(0xE0u);
        append_be16(static_cast<uint16_t>(pes_payload));
        out_pss.push_back(0x80u);
        out_pss.push_back(0x80u); // PTS flag
        out_pss.push_back(5u);
        out_pss.push_back(0x21u); out_pss.push_back(0x00u); out_pss.push_back(0x01u); out_pss.push_back(0x00u); out_pss.push_back(0x01u);
        out_pss.insert(out_pss.end(), video_es.begin(), video_es.end());
    }

    // Audio Private Stream 1 PES (0x000001BD, Sony PS-ADPCM sub-stream 0x20, 16-byte L/R block interleave)
    if (!pcm_48k_stereo.empty()) {
        const std::size_t total_frames = pcm_48k_stereo.size() / 2u;
        const std::size_t num_blocks   = (total_frames + 27u) / 28u;
        std::vector<uint8_t> adpcm_payload;
        adpcm_payload.reserve(4u + num_blocks * 32u);
        adpcm_payload.push_back(0x20u); // PS-ADPCM sub-stream 0
        adpcm_payload.push_back(0x02u); // 2 channels
        adpcm_payload.push_back(0x00u); // 48 kHz
        adpcm_payload.push_back(0x01u); // 1 block (16 B) interleave

        std::array<float, 28> l28{};
        std::array<float, 28> r28{};
        uint8_t blk_l[16]{};
        uint8_t blk_r[16]{};

        for (std::size_t b = 0u; b < num_blocks; ++b) {
            l28.fill(0.0f);
            r28.fill(0.0f);
            for (std::size_t s = 0u; s < 28u; ++s) {
                const std::size_t f = b * 28u + s;
                if (f < total_frames) {
                    l28[s] = pcm_48k_stereo[f * 2u];
                    r28[s] = pcm_48k_stereo[f * 2u + 1u];
                }
            }
            encode_ps_adpcm_block_f32(l28.data(), 0u, blk_l);
            encode_ps_adpcm_block_f32(r28.data(), 0u, blk_r);
            adpcm_payload.insert(adpcm_payload.end(), blk_l, blk_l + 16u);
            adpcm_payload.insert(adpcm_payload.end(), blk_r, blk_r + 16u);
        }

        const std::size_t pes_payload = 8u + adpcm_payload.size();
        out_pss.push_back(0x00u); out_pss.push_back(0x00u); out_pss.push_back(0x01u); out_pss.push_back(0xBDu);
        append_be16(static_cast<uint16_t>(pes_payload));
        out_pss.push_back(0x80u);
        out_pss.push_back(0x80u);
        out_pss.push_back(5u);
        out_pss.push_back(0x21u); out_pss.push_back(0x00u); out_pss.push_back(0x01u); out_pss.push_back(0x00u); out_pss.push_back(0x01u);
        out_pss.insert(out_pss.end(), adpcm_payload.begin(), adpcm_payload.end());
    }

    // Program End (0x000001B9)
    out_pss.push_back(0x00u); out_pss.push_back(0x00u); out_pss.push_back(0x01u); out_pss.push_back(0xB9u);
    return true;
}

[[nodiscard]] std::size_t find_next_start_code(const uint8_t* data,
                                               std::size_t    size,
                                               std::size_t    start) noexcept {
    std::size_t p = start;
    while (p + 3u <= size) {
        if (data[p] == 0x00u && data[p + 1u] == 0x00u && data[p + 2u] == 0x01u) {
            return p;
        }
        ++p;
    }
    return size;
}

} // namespace ps2::host
