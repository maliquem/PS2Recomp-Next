// src/host/qa_dump.cpp
#include "host/qa_dump.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ps2::host {

namespace {

// ============================================================================
// Pure C++20 Official BLAKE3 Implementation (O'Connor et al., 2020)
// ============================================================================
constexpr std::size_t kBlake3OutLen   = 32u;
constexpr std::size_t kBlake3BlockLen = 64u;
constexpr std::size_t kBlake3ChunkLen = 1024u;

constexpr uint32_t kFlagChunkStart = 1u << 0;
constexpr uint32_t kFlagChunkEnd   = 1u << 1;
constexpr uint32_t kFlagParent     = 1u << 2;
constexpr uint32_t kFlagRoot       = 1u << 3;

constexpr std::array<uint32_t, 8> kBlake3Iv = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

constexpr std::array<uint8_t, 16> kMsgPerm = {
    2u, 6u, 3u, 10u, 7u, 0u, 4u, 13u,
    1u, 11u, 12u, 5u, 9u, 14u, 15u, 8u,
};

[[nodiscard]] inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline void store_le16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void store_le32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void store_le64(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline void store_f32_le(uint8_t* dst, float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    store_le32(dst, bits);
}

inline void blake3_g(std::array<uint32_t, 16>& s,
                     std::size_t               a,
                     std::size_t               b,
                     std::size_t               c,
                     std::size_t               d,
                     uint32_t                  mx,
                     uint32_t                  my) noexcept {
    s[a] = s[a] + s[b] + mx;
    s[d] = std::rotr(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = std::rotr(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = std::rotr(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = std::rotr(s[b] ^ s[c], 7);
}

inline void blake3_round(std::array<uint32_t, 16>& state, const std::array<uint32_t, 16>& m) noexcept {
    // Columns
    blake3_g(state, 0u, 4u, 8u, 12u, m[0], m[1]);
    blake3_g(state, 1u, 5u, 9u, 13u, m[2], m[3]);
    blake3_g(state, 2u, 6u, 10u, 14u, m[4], m[5]);
    blake3_g(state, 3u, 7u, 11u, 15u, m[6], m[7]);
    // Diagonals
    blake3_g(state, 0u, 5u, 10u, 15u, m[8], m[9]);
    blake3_g(state, 1u, 6u, 11u, 12u, m[10], m[11]);
    blake3_g(state, 2u, 7u, 8u, 13u, m[12], m[13]);
    blake3_g(state, 3u, 4u, 9u, 14u, m[14], m[15]);
}

inline void blake3_permute(std::array<uint32_t, 16>& m) noexcept {
    std::array<uint32_t, 16> next{};
    for (std::size_t i = 0u; i < 16u; ++i) {
        next[i] = m[kMsgPerm[i]];
    }
    m = next;
}

void blake3_compress(const std::array<uint32_t, 8>&  cv,
                     const uint8_t                   block[kBlake3BlockLen],
                     uint64_t                        counter,
                     uint32_t                        block_len,
                     uint32_t                        flags,
                     std::array<uint32_t, 16>&       out_words) noexcept {
    std::array<uint32_t, 16> m{};
    for (std::size_t i = 0u; i < 16u; ++i) {
        m[i] = load_le32(block + i * 4u);
    }

    std::array<uint32_t, 16> state = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        kBlake3Iv[0], kBlake3Iv[1], kBlake3Iv[2], kBlake3Iv[3],
        static_cast<uint32_t>(counter & 0xFFFFFFFFu),
        static_cast<uint32_t>(counter >> 32u),
        block_len,
        flags,
    };

    blake3_round(state, m);
    blake3_permute(m);
    blake3_round(state, m);
    blake3_permute(m);
    blake3_round(state, m);
    blake3_permute(m);
    blake3_round(state, m);
    blake3_permute(m);
    blake3_round(state, m);
    blake3_permute(m);
    blake3_round(state, m);
    blake3_permute(m);
    blake3_round(state, m);

    for (std::size_t i = 0u; i < 8u; ++i) {
        state[i] ^= state[i + 8u];
        state[i + 8u] ^= cv[i];
    }
    out_words = state;
}

struct Blake3Output {
    std::array<uint32_t, 8>  input_cv{};
    std::array<uint8_t, 64>  block{};
    uint64_t                 counter   = 0u;
    uint32_t                 block_len = 0u;
    uint32_t                 flags     = 0u;

    [[nodiscard]] std::array<uint32_t, 8> chaining_value() const noexcept {
        std::array<uint32_t, 16> out{};
        blake3_compress(input_cv, block.data(), counter, block_len, flags, out);
        std::array<uint32_t, 8> cv{};
        std::copy_n(out.begin(), 8u, cv.begin());
        return cv;
    }

    void root_output_bytes(uint8_t out[kBlake3OutLen]) const noexcept {
        std::array<uint32_t, 16> words{};
        blake3_compress(input_cv, block.data(), 0u, block_len, flags | kFlagRoot, words);
        for (std::size_t i = 0u; i < 8u; ++i) {
            store_le32(out + i * 4u, words[i]);
        }
    }
};

struct Blake3ChunkState {
    std::array<uint32_t, 8> cv = kBlake3Iv;
    uint64_t                chunk_counter     = 0u;
    std::array<uint8_t, 64> buf{};
    uint8_t                 buf_len           = 0u;
    uint8_t                 blocks_compressed = 0u;

    void reset(uint64_t counter) noexcept {
        cv                = kBlake3Iv;
        chunk_counter     = counter;
        buf.fill(0u);
        buf_len           = 0u;
        blocks_compressed = 0u;
    }

    [[nodiscard]] std::size_t len() const noexcept {
        return static_cast<std::size_t>(blocks_compressed) * kBlake3BlockLen +
               static_cast<std::size_t>(buf_len);
    }

    [[nodiscard]] uint32_t start_flag() const noexcept {
        return (blocks_compressed == 0u) ? kFlagChunkStart : 0u;
    }

    void update(const uint8_t* input, std::size_t input_len) noexcept {
        std::size_t off = 0u;
        while (off < input_len) {
            if (buf_len == kBlake3BlockLen) {
                std::array<uint32_t, 16> out{};
                blake3_compress(cv, buf.data(), chunk_counter, kBlake3BlockLen, start_flag(), out);
                std::copy_n(out.begin(), 8u, cv.begin());
                ++blocks_compressed;
                buf.fill(0u);
                buf_len = 0u;
            }

            const std::size_t want = kBlake3BlockLen - static_cast<std::size_t>(buf_len);
            const std::size_t take = std::min(want, input_len - off);
            std::memcpy(buf.data() + buf_len, input + off, take);
            buf_len = static_cast<uint8_t>(buf_len + take);
            off += take;
        }
    }

    [[nodiscard]] Blake3Output output() const noexcept {
        Blake3Output out{};
        out.input_cv  = cv;
        out.block     = buf;
        out.counter   = chunk_counter;
        out.block_len = buf_len;
        out.flags     = start_flag() | kFlagChunkEnd;
        return out;
    }
};

[[nodiscard]] Blake3Output make_parent_output(const std::array<uint32_t, 8>& left_cv,
                                              const std::array<uint32_t, 8>& right_cv) noexcept {
    Blake3Output out{};
    out.input_cv  = kBlake3Iv;
    out.counter   = 0u;
    out.block_len = kBlake3BlockLen;
    out.flags     = kFlagParent;
    for (std::size_t i = 0u; i < 8u; ++i) {
        store_le32(out.block.data() + i * 4u, left_cv[i]);
        store_le32(out.block.data() + 32u + i * 4u, right_cv[i]);
    }
    return out;
}

class Blake3Hasher {
public:
    Blake3Hasher() noexcept { chunk_.reset(0u); }

    void update(const uint8_t* input, std::size_t input_len) noexcept {
        std::size_t off = 0u;
        while (off < input_len) {
            if (chunk_.len() == kBlake3ChunkLen) {
                const auto chunk_cv = chunk_.output().chaining_value();
                const uint64_t total_chunks = chunk_.chunk_counter + 1u;
                add_chunk_cv(chunk_cv, total_chunks);
                chunk_.reset(total_chunks);
            }

            const std::size_t want = kBlake3ChunkLen - chunk_.len();
            const std::size_t take = std::min(want, input_len - off);
            chunk_.update(input + off, take);
            off += take;
        }
    }

    void finalize(uint8_t out_digest[kBlake3OutLen]) const noexcept {
        Blake3Output current = chunk_.output();
        std::size_t  parent_nodes = cv_stack_len_;
        while (parent_nodes > 0u) {
            --parent_nodes;
            current = make_parent_output(cv_stack_[parent_nodes], current.chaining_value());
        }
        current.root_output_bytes(out_digest);
    }

private:
    void add_chunk_cv(std::array<uint32_t, 8> new_cv, uint64_t total_chunks) noexcept {
        while ((total_chunks & 1u) == 0u) {
            --cv_stack_len_;
            new_cv = make_parent_output(cv_stack_[cv_stack_len_], new_cv).chaining_value();
            total_chunks >>= 1u;
        }
        cv_stack_[cv_stack_len_++] = new_cv;
    }

    Blake3ChunkState                    chunk_{};
    std::array<std::array<uint32_t, 8>, 54> cv_stack_{};
    std::size_t                         cv_stack_len_ = 0u;
};

[[nodiscard]] std::string format_hex_lower(const uint8_t digest[kBlake3OutLen]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (std::size_t i = 0u; i < kBlake3OutLen; ++i) {
        out[i * 2u]      = kHex[(digest[i] >> 4u) & 0x0Fu];
        out[i * 2u + 1u] = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

[[nodiscard]] std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

[[nodiscard]] bool parse_u32_strict(const char* s, uint32_t& out) noexcept {
    if (s == nullptr || s[0] < '0' || s[0] > '9') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

[[nodiscard]] bool parse_f32_strict(const char* s, float& out) noexcept {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

[[nodiscard]] bool match_value_opt(int                argc,
                                   const char* const* argv,
                                   int&               index,
                                   const char*        flag,
                                   const char*&       out_val,
                                   std::string&       out_error) {
    const char* arg = argv[index];
    const std::size_t len = std::strlen(flag);
    if (std::strcmp(arg, flag) == 0) {
        if (index + 1 >= argc || argv[index + 1] == nullptr || argv[index + 1][0] == '\0') {
            out_error = std::string("Missing value for option ") + flag;
            return true;
        }
        ++index;
        out_val = argv[index];
        return true;
    }
    if (std::strncmp(arg, flag, len) == 0 && arg[len] == '=') {
        if (arg[len + 1u] == '\0') {
            out_error = std::string("Empty value for option ") + flag;
            return true;
        }
        out_val = arg + len + 1u;
        return true;
    }
    return false;
}

[[nodiscard]] std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

[[nodiscard]] double compute_sorted_percentile(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1u) return sorted.front();
    const double idx = p * static_cast<double>(sorted.size() - 1u);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(lo + 1u, sorted.size() - 1u);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

} // namespace

// ============================================================================
// Public BLAKE3 API
// ============================================================================
std::string blake3_hash_bytes(const void* data, std::size_t size) {
    Blake3Hasher hasher;
    if (data != nullptr && size > 0u) {
        hasher.update(static_cast<const uint8_t*>(data), size);
    }
    uint8_t digest[kBlake3OutLen]{};
    hasher.finalize(digest);
    return format_hex_lower(digest);
}

bool blake3_hash_file(const std::string& path, std::string& out_hex) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    Blake3Hasher hasher;
    std::array<uint8_t, 65536> buf{};
    while (ifs.good()) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            hasher.update(buf.data(), static_cast<std::size_t>(got));
        }
    }
    if (ifs.bad()) {
        return false;
    }
    uint8_t digest[kBlake3OutLen]{};
    hasher.finalize(digest);
    out_hex = format_hex_lower(digest);
    return true;
}

// ============================================================================
// RQABUF01 Helpers
// ============================================================================
const char* rqa_semantic_name(RqaSemantic sem) noexcept {
    switch (sem) {
        case RqaSemantic::SceneRaw:    return "scene_raw";
        case RqaSemantic::Depth:       return "depth";
        case RqaSemantic::FogTrans:    return "fog_trans";
        case RqaSemantic::AoRaw:       return "ao_raw";
        case RqaSemantic::ScenePostFx: return "scene_postfx";
        case RqaSemantic::UiPlane:     return "ui_plane";
        case RqaSemantic::Final:       return "final";
        case RqaSemantic::Native1x:    return "native_1x";
    }
    return "unknown";
}

// ============================================================================
// Host CLI Parser
// ============================================================================
bool parse_host_cli(int                argc,
                    const char* const* argv,
                    HostCliOptions&    out_opts,
                    std::string&       out_error) {
    out_opts  = HostCliOptions{};
    out_error.clear();

    if (argc < 0 || (argc > 0 && argv == nullptr)) {
        out_error = "Invalid argv";
        return false;
    }

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            continue;
        }
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            out_opts.show_help = true;
            continue;
        }
        if (std::strcmp(arg, "--headless") == 0) {
            out_opts.headless = true;
            continue;
        }
        if (std::strcmp(arg, "--qa-headless") == 0) {
            out_opts.qa_headless = true;
            out_opts.headless    = true;
            continue;
        }
        if (std::strcmp(arg, "--hidden-window") == 0) {
            out_opts.hidden_window = true;
            continue;
        }
        if (std::strcmp(arg, "--qa-static") == 0) {
            if (i + 1 < argc && argv[i + 1] != nullptr) {
                const std::string nxt = to_lower_ascii(argv[i + 1]);
                if (nxt == "false" || nxt == "0") {
                    out_opts.qa_static = false;
                    ++i;
                    continue;
                }
                if (nxt == "true" || nxt == "1") {
                    out_opts.qa_static = true;
                    ++i;
                    continue;
                }
            }
            out_opts.qa_static = true;
            continue;
        }

        const char* val = nullptr;
        std::string opt_err;

        if (match_value_opt(argc, argv, i, "--qa-dump", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.qa_dump_dir = val;
            continue;
        }
        if (match_value_opt(argc, argv, i, "--qa-warmup", val, opt_err)) {
            if (!opt_err.empty() || !parse_u32_strict(val, out_opts.qa_warmup)) {
                out_error = opt_err.empty() ? "Invalid --qa-warmup integer" : opt_err;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--qa-frames", val, opt_err)) {
            if (!opt_err.empty() || !parse_u32_strict(val, out_opts.qa_frames)) {
                out_error = opt_err.empty() ? "Invalid --qa-frames integer" : opt_err;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--qa-audio-ms", val, opt_err)) {
            if (!opt_err.empty() || !parse_u32_strict(val, out_opts.qa_audio_ms)) {
                out_error = opt_err.empty() ? "Invalid --qa-audio-ms integer" : opt_err;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--qa-scene", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.qa_scene = val;
            continue;
        }
        if (match_value_opt(argc, argv, i, "--qa-project", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.qa_project = val;
            continue;
        }
        if (match_value_opt(argc, argv, i, "--state", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.state_path = val;
            continue;
        }
        if (match_value_opt(argc, argv, i, "--bench-vblanks", val, opt_err)) {
            if (!opt_err.empty() || !parse_u32_strict(val, out_opts.bench_vblanks)) {
                out_error = opt_err.empty() ? "Invalid --bench-vblanks integer" : opt_err;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--bench-out", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.bench_out = val;
            continue;
        }
        if (match_value_opt(argc, argv, i, "--upscale", val, opt_err)) {
            if (!opt_err.empty() || !parse_f32_strict(val, out_opts.upscale) || out_opts.upscale <= 0.0f) {
                out_error = opt_err.empty() ? "Invalid --upscale value" : opt_err;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--widescreen", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            const std::string low = to_lower_ascii(val);
            if (low == "4:3" || low == "off") {
                out_opts.widescreen        = WidescreenMode::Aspect4_3;
                out_opts.widescreen_aspect = 4.0f / 3.0f;
            } else if (low == "16:9" || low == "on") {
                out_opts.widescreen        = WidescreenMode::Aspect16_9;
                out_opts.widescreen_aspect = 16.0f / 9.0f;
            } else if (low == "21:9") {
                out_opts.widescreen        = WidescreenMode::Aspect21_9;
                out_opts.widescreen_aspect = 21.0f / 9.0f;
            } else {
                float custom_aspect = 0.0f;
                if (!parse_f32_strict(val, custom_aspect) || custom_aspect <= 0.5f) {
                    out_error = std::string("Invalid --widescreen mode: ") + val;
                    return false;
                }
                out_opts.widescreen        = WidescreenMode::Custom;
                out_opts.widescreen_aspect = custom_aspect;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--hdr", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            const std::string low = to_lower_ascii(val);
            if (low == "sdr" || low == "off") {
                out_opts.hdr = HdrOutputMode::Sdr;
            } else if (low == "hdr10" || low == "st2084") {
                out_opts.hdr = HdrOutputMode::Hdr10;
            } else if (low == "scrgb" || low == "extended_srgb") {
                out_opts.hdr = HdrOutputMode::ScRgb;
            } else {
                out_error = std::string("Invalid --hdr mode: ") + val;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--paper-white", val, opt_err)) {
            if (!opt_err.empty() || !parse_f32_strict(val, out_opts.paper_white_nits) ||
                out_opts.paper_white_nits <= 0.0f) {
                out_error = opt_err.empty() ? "Invalid --paper-white value" : opt_err;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--peak-nits", val, opt_err)) {
            if (!opt_err.empty() || !parse_f32_strict(val, out_opts.peak_nits) ||
                out_opts.peak_nits <= 0.0f) {
                out_error = opt_err.empty() ? "Invalid --peak-nits value" : opt_err;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--smooth-motion", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            const std::string low = to_lower_ascii(val);
            if (low == "off" || low == "0" || low == "false") {
                out_opts.smooth_motion = SmoothMotionMode::Off;
            } else if (low == "on" || low == "1" || low == "true") {
                out_opts.smooth_motion = SmoothMotionMode::On;
            } else if (low == "auto") {
                out_opts.smooth_motion = SmoothMotionMode::Auto;
            } else {
                out_error = std::string("Invalid --smooth-motion mode: ") + val;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--postfx", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            const std::string low = to_lower_ascii(val);
            if (low == "cinematic") {
                out_opts.postfx_preset = PostFxPreset::OutdoorCinematic;
            } else if (!parse_postfx_preset(low, out_opts.postfx_preset)) {
                out_error = std::string("Invalid --postfx preset: ") + val;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--hd-pack", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.hd_pack_dir = val;
            continue;
        }
        if (match_value_opt(argc, argv, i, "--dump-textures", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.dump_textures_dir = val;
            continue;
        }
        if (std::strcmp(arg, "--bake-hd-pack") == 0) {
            if (i + 2 >= argc || argv[i + 1] == nullptr || argv[i + 2] == nullptr ||
                argv[i + 1][0] == '\0' || argv[i + 2][0] == '\0') {
                out_error = "Missing <src_dir> <dst_dir> for --bake-hd-pack";
                return false;
            }
            out_opts.bake_hd_pack_src = argv[++i];
            out_opts.bake_hd_pack_dst = argv[++i];
            continue;
        }
        if (match_value_opt(argc, argv, i, "--pss", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            out_opts.pss_path = val;
            continue;
        }
        if (match_value_opt(argc, argv, i, "--audio-backend", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            const std::string low = to_lower_ascii(val);
            if (low == "auto") {
                out_opts.audio_backend = AudioBackendKind::Auto;
            } else if (low == "sdl3") {
                out_opts.audio_backend = AudioBackendKind::Sdl3Dynamic;
            } else if (low == "wasapi") {
                out_opts.audio_backend = AudioBackendKind::WasapiLowLatency;
            } else if (low == "null") {
                out_opts.audio_backend = AudioBackendKind::Null;
            } else {
                out_error = std::string("Invalid --audio-backend: ") + val;
                return false;
            }
            continue;
        }
        if (match_value_opt(argc, argv, i, "--qa-static", val, opt_err)) {
            if (!opt_err.empty()) { out_error = opt_err; return false; }
            const std::string low = to_lower_ascii(val);
            if (low == "true" || low == "1") {
                out_opts.qa_static = true;
            } else if (low == "false" || low == "0") {
                out_opts.qa_static = false;
            } else {
                out_error = std::string("Invalid --qa-static boolean: ") + val;
                return false;
            }
            continue;
        }

        out_error = std::string("Unknown option: ") + arg;
        return false;
    }

    return true;
}

// ============================================================================
// QaDumper
// ============================================================================
bool QaDumper::write_rqabuf_file(const std::string&  path,
                                 const RqaBufHeader& hdr,
                                 const void*         payload,
                                 std::size_t         payload_bytes,
                                 std::string&        out_error) {
    if (hdr.width == 0u || hdr.height == 0u) {
        out_error = "RQABUF width and height must be non-zero";
        return false;
    }
    const uint32_t bpp = rqa_pixel_format_bpp(static_cast<RqaPixelFormat>(hdr.pixel_format));
    if (bpp == 0u) {
        out_error = "Invalid RQABUF pixel_format";
        return false;
    }
    if (hdr.semantic < static_cast<uint16_t>(RqaSemantic::SceneRaw) ||
        hdr.semantic > static_cast<uint16_t>(RqaSemantic::Native1x)) {
        out_error = "Invalid RQABUF semantic";
        return false;
    }
    const uint64_t min_pitch = static_cast<uint64_t>(hdr.width) * static_cast<uint64_t>(bpp);
    const uint32_t pitch     = (hdr.row_pitch_bytes == 0u) ? static_cast<uint32_t>(min_pitch) : hdr.row_pitch_bytes;
    if (static_cast<uint64_t>(pitch) < min_pitch) {
        out_error = "RQABUF row_pitch_bytes smaller than width * bpp";
        return false;
    }
    const uint64_t expected_bytes = static_cast<uint64_t>(pitch) * static_cast<uint64_t>(hdr.height);
    if (payload == nullptr || payload_bytes < expected_bytes) {
        out_error = "RQABUF payload buffer too small";
        return false;
    }

    uint8_t raw[64]{};
    std::memcpy(raw + 0u, "RQABUF01", 8u);
    store_le32(raw + 8u,  hdr.width);
    store_le32(raw + 12u, hdr.height);
    store_le32(raw + 16u, pitch);
    store_le16(raw + 20u, hdr.pixel_format);
    store_le16(raw + 22u, hdr.semantic);
    store_le32(raw + 24u, hdr.frame_index);
    store_f32_le(raw + 28u, hdr.scale_factor);
    store_f32_le(raw + 32u, hdr.depth_near);
    store_f32_le(raw + 36u, hdr.depth_far);
    store_le32(raw + 40u, hdr.flags);
    store_le32(raw + 44u, 0u);
    store_le64(raw + 48u, expected_bytes);
    store_le64(raw + 56u, hdr.reserved_hash);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        out_error = "Failed to open RQABUF file for writing: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(raw), 64);
    ofs.write(static_cast<const char*>(payload), static_cast<std::streamsize>(expected_bytes));
    if (!ofs.good()) {
        out_error = "Failed writing RQABUF file: " + path;
        return false;
    }
    return true;
}

bool QaDumper::write_wav_f32_stereo(const std::string& path,
                                    uint32_t           sample_rate,
                                    const float*       interleaved_lr,
                                    std::size_t        frame_count,
                                    std::string&       out_error) {
    if (sample_rate == 0u || (frame_count > 0u && interleaved_lr == nullptr)) {
        out_error = "Invalid WAV parameters";
        return false;
    }

    constexpr uint16_t kChannels      = 2u;
    constexpr uint16_t kBitsPerSample = 32u;
    constexpr uint16_t kBlockAlign    = kChannels * (kBitsPerSample / 8u); // 8
    const uint32_t     byte_rate      = sample_rate * static_cast<uint32_t>(kBlockAlign);
    const uint64_t     data_bytes_64  = static_cast<uint64_t>(frame_count) * static_cast<uint64_t>(kBlockAlign);
    const uint64_t     riff_size_64   = 4u + 26u + 12u + 8u + data_bytes_64;
    if (data_bytes_64 > std::numeric_limits<uint32_t>::max() ||
        riff_size_64 > std::numeric_limits<uint32_t>::max()) {
        out_error = "WAV size exceeds RIFF 32-bit limit";
        return false;
    }

    uint8_t hdr[58]{};
    std::memcpy(hdr + 0u,  "RIFF", 4u);
    store_le32(hdr + 4u,   static_cast<uint32_t>(riff_size_64));
    std::memcpy(hdr + 8u,  "WAVE", 4u);
    std::memcpy(hdr + 12u, "fmt ", 4u);
    store_le32(hdr + 16u,  18u);
    store_le16(hdr + 20u,  3u); // WAVE_FORMAT_IEEE_FLOAT
    store_le16(hdr + 22u,  kChannels);
    store_le32(hdr + 24u,  sample_rate);
    store_le32(hdr + 28u,  byte_rate);
    store_le16(hdr + 32u,  kBlockAlign);
    store_le16(hdr + 34u,  kBitsPerSample);
    store_le16(hdr + 36u,  0u);
    std::memcpy(hdr + 38u, "fact", 4u);
    store_le32(hdr + 42u,  4u);
    store_le32(hdr + 46u,  static_cast<uint32_t>(frame_count));
    std::memcpy(hdr + 50u, "data", 4u);
    store_le32(hdr + 54u,  static_cast<uint32_t>(data_bytes_64));

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        out_error = "Failed to open WAV file for writing: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));

    std::array<uint8_t, 256u * 8u> chunk{};
    std::size_t written = 0u;
    while (written < frame_count) {
        const std::size_t batch = std::min<std::size_t>(256u, frame_count - written);
        for (std::size_t i = 0u; i < batch; ++i) {
            const std::size_t src = (written + i) * 2u;
            store_f32_le(chunk.data() + i * 8u,      interleaved_lr[src]);
            store_f32_le(chunk.data() + i * 8u + 4u, interleaved_lr[src + 1u]);
        }
        ofs.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(batch * 8u));
        written += batch;
    }

    if (!ofs.good()) {
        out_error = "Failed writing WAV file: " + path;
        return false;
    }
    return true;
}

bool QaDumper::begin_dump(const QaDumpConfig& cfg, std::string& out_error) {
    out_error.clear();
    if (cfg.dump_dir.empty() || cfg.project_id.empty() || cfg.scene_id.empty()) {
        out_error = "QaDumpConfig requires dump_dir, project_id, and scene_id";
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg.dump_dir, ec);
    if (ec) {
        out_error = "Failed to create dump directory: " + ec.message();
        return false;
    }

    config_ = cfg;
    if (config_.binary_blake3.empty() && !config_.binary_path.empty()) {
        std::string computed;
        if (blake3_hash_file(config_.binary_path, computed)) {
            config_.binary_blake3 = std::move(computed);
        }
    }

    frames_.clear();
    wav_rel_path_.clear();
    ref_wav_rel_path_.clear();
    begun_ = true;
    return true;
}

bool QaDumper::write_buffer(uint32_t       frame_index,
                            RqaSemantic    semantic,
                            RqaPixelFormat format,
                            uint32_t       width,
                            uint32_t       height,
                            uint32_t       row_pitch_bytes,
                            float          scale_factor,
                            float          depth_near,
                            float          depth_far,
                            uint32_t       flags,
                            const void*    payload,
                            std::size_t    payload_bytes,
                            std::string&   out_error) {
    if (!begun_) {
        out_error = "QaDumper::begin_dump must be called before write_buffer";
        return false;
    }

    const char* sem_name = rqa_semantic_name(semantic);
    char fname[64];
    std::snprintf(fname, sizeof(fname), "frame_%04u_%s.rqabuf", frame_index, sem_name);

    const std::filesystem::path full_path = std::filesystem::path(config_.dump_dir) / fname;
    RqaBufHeader hdr{};
    hdr.width           = width;
    hdr.height          = height;
    hdr.row_pitch_bytes = (row_pitch_bytes == 0u) ? (width * rqa_pixel_format_bpp(format)) : row_pitch_bytes;
    hdr.pixel_format    = static_cast<uint16_t>(format);
    hdr.semantic        = static_cast<uint16_t>(semantic);
    hdr.frame_index     = frame_index;
    hdr.scale_factor    = scale_factor;
    hdr.depth_near      = depth_near;
    hdr.depth_far       = depth_far;
    hdr.flags           = flags;
    hdr.reserved_pad    = 0u;
    hdr.payload_bytes   = static_cast<uint64_t>(hdr.row_pitch_bytes) * static_cast<uint64_t>(height);
    hdr.reserved_hash   = 0u;

    if (!write_rqabuf_file(full_path.string(), hdr, payload, payload_bytes, out_error)) {
        return false;
    }

    auto it = std::find_if(frames_.begin(), frames_.end(),
                           [frame_index](const FrameRecord& fr) { return fr.frame_index == frame_index; });
    if (it == frames_.end()) {
        frames_.push_back(FrameRecord{frame_index, {}});
        it = std::prev(frames_.end());
    }
    it->buffers.emplace_back(sem_name, fname);
    return true;
}

bool QaDumper::write_audio_wav(const std::string& rel_filename,
                               uint32_t           sample_rate,
                               const float*       interleaved_lr,
                               std::size_t        frame_count,
                               bool               is_reference,
                               std::string&       out_error) {
    if (!begun_) {
        out_error = "QaDumper::begin_dump must be called before write_audio_wav";
        return false;
    }
    const std::filesystem::path full_path = std::filesystem::path(config_.dump_dir) / rel_filename;
    if (!write_wav_f32_stereo(full_path.string(), sample_rate, interleaved_lr, frame_count, out_error)) {
        return false;
    }
    if (is_reference) {
        ref_wav_rel_path_ = rel_filename;
    } else {
        wav_rel_path_ = rel_filename;
    }
    return true;
}

void QaDumper::set_telemetry(const QaTelemetry& telemetry, const Ps2Telemetry& ps2_telemetry) noexcept {
    config_.telemetry     = telemetry;
    config_.ps2_telemetry = ps2_telemetry;
}

bool QaDumper::write_manifest(std::string& out_manifest_path, std::string& out_error) {
    if (!begun_) {
        out_error = "QaDumper::begin_dump must be called before write_manifest";
        return false;
    }

    std::sort(frames_.begin(), frames_.end(),
              [](const FrameRecord& a, const FrameRecord& b) { return a.frame_index < b.frame_index; });

    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{\n";
    os << "  \"schema_version\": 1,\n";
    os << "  \"project_id\": \"" << json_escape(config_.project_id) << "\",\n";
    if (!config_.binary_path.empty()) {
        os << "  \"binary_path\": \"" << json_escape(config_.binary_path) << "\",\n";
    }
    if (!config_.binary_blake3.empty()) {
        os << "  \"binary_blake3\": \"" << json_escape(config_.binary_blake3) << "\",\n";
    }
    os << "  \"scene_id\": \"" << json_escape(config_.scene_id) << "\",\n";
    os << "  \"scene_static\": " << (config_.scene_static ? "true" : "false") << ",\n";
    os << "  \"backend\": \"" << json_escape(config_.backend) << "\",\n";
    os << "  \"frame_graph_order\": [";
    for (std::size_t i = 0u; i < config_.frame_graph_order.size(); ++i) {
        if (i > 0u) os << ", ";
        os << "\"" << json_escape(config_.frame_graph_order[i]) << "\"";
    }
    os << "],\n";

    os << "  \"telemetry\": {\n";
    os << "    \"validation_errors\": " << config_.telemetry.validation_errors << ",\n";
    os << "    \"nan_vertex_rejections\": " << config_.telemetry.nan_vertex_rejections << ",\n";
    os << "    \"audio_ring_underruns\": " << config_.telemetry.audio_ring_underruns << "\n";
    os << "  },\n";

    os << "  \"ps2_telemetry\": {\n";
    os << "    \"render_passes_per_frame\": " << config_.ps2_telemetry.render_passes_per_frame << ",\n";
    os << "    \"barriers_per_frame\": " << config_.ps2_telemetry.barriers_per_frame << ",\n";
    os << "    \"hw_rop_ratio\": " << config_.ps2_telemetry.hw_rop_ratio << ",\n";
    os << "    \"vu1_aot_hit_rate\": " << config_.ps2_telemetry.vu1_aot_hit_rate << ",\n";
    os << "    \"ee_cycles\": " << config_.ps2_telemetry.ee_cycles << ",\n";
    os << "    \"gif_packets\": " << config_.ps2_telemetry.gif_packets << "\n";
    os << "  },\n";

    os << "  \"frames\": [\n";
    for (std::size_t fi = 0u; fi < frames_.size(); ++fi) {
        const auto& fr = frames_[fi];
        os << "    {\n";
        os << "      \"frame_index\": " << fr.frame_index << ",\n";
        os << "      \"buffers\": {";
        for (std::size_t bi = 0u; bi < fr.buffers.size(); ++bi) {
            if (bi > 0u) os << ",";
            os << "\n        \"" << json_escape(fr.buffers[bi].first) << "\": \""
               << json_escape(fr.buffers[bi].second) << "\"";
        }
        if (!fr.buffers.empty()) os << "\n      ";
        os << "}\n";
        os << "    }" << ((fi + 1u < frames_.size()) ? "," : "") << "\n";
    }
    os << "  ]";

    if (!wav_rel_path_.empty()) {
        os << ",\n  \"audio\": {\n";
        os << "    \"wav_path\": \"" << json_escape(wav_rel_path_) << "\"";
        if (!ref_wav_rel_path_.empty()) {
            os << ",\n    \"reference_wav_path\": \"" << json_escape(ref_wav_rel_path_) << "\"";
        }
        os << "\n  }\n";
    } else {
        os << "\n";
    }
    os << "}\n";

    const std::filesystem::path manifest_path = std::filesystem::path(config_.dump_dir) / "manifest.json";
    std::ofstream ofs(manifest_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        out_error = "Failed to open manifest.json for writing";
        return false;
    }
    const std::string text = os.str();
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        out_error = "Failed writing manifest.json";
        return false;
    }

    out_manifest_path = manifest_path.string();
    return true;
}

// ============================================================================
// BenchHarness
// ============================================================================
void BenchHarness::reserve(std::size_t count) {
    samples_ms_.reserve(count);
}

void BenchHarness::clear() noexcept {
    samples_ms_.clear();
}

void BenchHarness::start_frame() noexcept {
    frame_start_ = std::chrono::steady_clock::now();
}

void BenchHarness::end_frame() {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - frame_start_).count();
    record_frame_ms(ms);
}

void BenchHarness::record_frame_ms(double frame_ms) {
    if (std::isfinite(frame_ms) && frame_ms >= 0.0) {
        samples_ms_.push_back(frame_ms);
    }
}

BenchStats BenchHarness::compute_summary() const {
    BenchStats stats{};
    if (samples_ms_.empty()) {
        return stats;
    }

    std::vector<double> sorted = samples_ms_;
    std::sort(sorted.begin(), sorted.end());

    double sum = 0.0;
    for (double v : sorted) {
        sum += v;
    }

    stats.sample_count = sorted.size();
    stats.mean_ms      = sum / static_cast<double>(sorted.size());
    stats.min_ms       = sorted.front();
    stats.max_ms       = sorted.back();
    stats.p50_ms       = compute_sorted_percentile(sorted, 0.50);
    stats.p95_ms       = compute_sorted_percentile(sorted, 0.95);
    stats.p99_ms       = compute_sorted_percentile(sorted, 0.99);
    stats.fps_p50      = (stats.p50_ms > 0.0) ? (1000.0 / stats.p50_ms) : 0.0;
    return stats;
}

bool BenchHarness::export_json(const std::string& path, const std::string& label) const {
    const BenchStats s = compute_summary();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n";
    ofs << "  \"label\": \"" << json_escape(label) << "\",\n";
    ofs << "  \"sample_count\": " << s.sample_count << ",\n";
    ofs << "  \"mean_ms\": " << s.mean_ms << ",\n";
    ofs << "  \"min_ms\": " << s.min_ms << ",\n";
    ofs << "  \"max_ms\": " << s.max_ms << ",\n";
    ofs << "  \"p50_ms\": " << s.p50_ms << ",\n";
    ofs << "  \"p95_ms\": " << s.p95_ms << ",\n";
    ofs << "  \"p99_ms\": " << s.p99_ms << ",\n";
    ofs << "  \"fps_p50\": " << s.fps_p50 << ",\n";
    ofs << "  \"frame_times_ms\": [";
    for (std::size_t i = 0u; i < samples_ms_.size(); ++i) {
        if (i > 0u) ofs << ", ";
        ofs << samples_ms_[i];
    }
    ofs << "]\n}\n";
    return ofs.good();
}

bool BenchHarness::export_csv(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs << "frame_index,frame_ms\n";
    ofs << std::fixed << std::setprecision(4);
    for (std::size_t i = 0u; i < samples_ms_.size(); ++i) {
        ofs << i << "," << samples_ms_[i] << "\n";
    }
    return ofs.good();
}

} // namespace ps2::host
