// include/iop_hle/spu2_avx2.hpp
#pragma once

#include "iop_hle/iop_core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps2::iop {

// ============================================================================
// Official PS2SDK libsd Entry / Parameter / Switch / Address / Attr Constants
// ============================================================================
namespace sd {
// Voice parameters (SD_VP_*) — OR with (core & 1) | ((voice & 0x1F) << 1)
inline constexpr uint16_t kVpVoll   = 0x0000u;
inline constexpr uint16_t kVpVolr   = 0x0100u;
inline constexpr uint16_t kVpPitch  = 0x0200u;
inline constexpr uint16_t kVpAdsr1  = 0x0300u;
inline constexpr uint16_t kVpAdsr2  = 0x0400u;
inline constexpr uint16_t kVpEnvx   = 0x0500u;
inline constexpr uint16_t kVpVolxl  = 0x0600u;
inline constexpr uint16_t kVpVolxr  = 0x0700u;

// Core parameters (SD_P_*) — OR with (core & 1)
inline constexpr uint16_t kPMmix    = 0x0800u;
inline constexpr uint16_t kPMvoll   = 0x0900u;
inline constexpr uint16_t kPMvolr   = 0x0A00u;
inline constexpr uint16_t kPEvoll   = 0x0B00u;
inline constexpr uint16_t kPEvolr   = 0x0C00u;
inline constexpr uint16_t kPAvoll   = 0x0D00u;
inline constexpr uint16_t kPAvolr   = 0x0E00u;
inline constexpr uint16_t kPBvoll   = 0x0F00u;
inline constexpr uint16_t kPBvolr   = 0x1000u;
inline constexpr uint16_t kPMvolxl  = 0x1100u;
inline constexpr uint16_t kPMvolxr  = 0x1200u;

// Switches (SD_S_*) — OR with (core & 1)
inline constexpr uint16_t kSPmon    = 0x1300u;
inline constexpr uint16_t kSNon     = 0x1400u;
inline constexpr uint16_t kSKon     = 0x1500u;
inline constexpr uint16_t kSKoff    = 0x1600u;
inline constexpr uint16_t kSEndx    = 0x1700u;
inline constexpr uint16_t kSVmixl   = 0x1800u;
inline constexpr uint16_t kSVmixel  = 0x1900u;
inline constexpr uint16_t kSVmixr   = 0x1A00u;
inline constexpr uint16_t kSVmixer  = 0x1B00u;

// Addresses (SD_A_* / SD_VA_*)
inline constexpr uint16_t kAEsa     = 0x1C00u;
inline constexpr uint16_t kAEea     = 0x1D00u;
inline constexpr uint16_t kATsa     = 0x1E00u;
inline constexpr uint16_t kAIrqa    = 0x1F00u;
inline constexpr uint16_t kVaSsa    = 0x2000u;
inline constexpr uint16_t kVaLsax   = 0x2100u;
inline constexpr uint16_t kVaNax    = 0x2200u;

// Core attributes (SD_C_*) — OR with (core & 1)
inline constexpr uint16_t kCEffectEnable = 0x02u;
inline constexpr uint16_t kCIrqEnable    = 0x04u;
inline constexpr uint16_t kCMuteEnable   = 0x06u;
inline constexpr uint16_t kCNoiseClk     = 0x08u;
inline constexpr uint16_t kCSpdifMode    = 0x0Au;

// Sony PS2SDK libsd import ordinals
inline constexpr uint16_t kOrdInit                  = 4u;
inline constexpr uint16_t kOrdSetParam              = 5u;
inline constexpr uint16_t kOrdGetParam              = 6u;
inline constexpr uint16_t kOrdSetSwitch             = 7u;
inline constexpr uint16_t kOrdGetSwitch             = 8u;
inline constexpr uint16_t kOrdSetAddr               = 9u;
inline constexpr uint16_t kOrdGetAddr               = 10u;
inline constexpr uint16_t kOrdSetCoreAttr           = 11u;
inline constexpr uint16_t kOrdGetCoreAttr           = 12u;
inline constexpr uint16_t kOrdVoiceTrans            = 17u;
inline constexpr uint16_t kOrdBlockTrans            = 18u;
inline constexpr uint16_t kOrdVoiceTransStatus      = 19u;
inline constexpr uint16_t kOrdBlockTransStatus      = 20u;
inline constexpr uint16_t kOrdSetTransCallback      = 21u;
inline constexpr uint16_t kOrdSetIrqCallback        = 22u;
inline constexpr uint16_t kOrdClearEffectWorkArea   = 25u;

[[nodiscard]] constexpr uint16_t make_voice_entry(uint16_t reg, uint32_t core, uint32_t voice) noexcept {
    return static_cast<uint16_t>(reg | ((voice & 0x1Fu) << 1u) | (core & 1u));
}

[[nodiscard]] constexpr uint16_t make_core_entry(uint16_t reg, uint32_t core) noexcept {
    return static_cast<uint16_t>(reg | (core & 1u));
}
} // namespace sd

// ============================================================================
// Official 512-Entry PS1/PS2 SPU/SPU2 4-Tap Gaussian Interpolation Table
// Strictly monotonic, quartet-sum == 0x7F80 (zero 16-bit overflow at +/-32768)
// ============================================================================
inline constexpr std::array<int16_t, 512> kPs2GaussTable = {
        0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     0,     1,     1,     1,     1,
        1,     2,     2,     2,     3,     3,     3,     4,     4,     5,     6,     6,     7,     8,     9,    10,
       11,    12,    13,    14,    15,    16,    18,    19,    21,    22,    24,    26,    28,    30,    32,    34,
       36,    39,    41,    44,    46,    49,    52,    55,    58,    62,    65,    69,    72,    76,    80,    84,
       88,    93,    97,   102,   107,   112,   117,   122,   127,   133,   139,   145,   151,   157,   163,   170,
      177,   184,   191,   198,   206,   214,   222,   230,   238,   247,   255,   264,   274,   283,   293,   302,
      312,   323,   333,   344,   355,   366,   378,   389,   401,   413,   426,   439,   451,   465,   478,   492,
      506,   520,   535,   549,   564,   580,   595,   611,   627,   644,   660,   677,   695,   712,   730,   748,
      767,   786,   805,   824,   844,   864,   884,   905,   926,   947,   969,   991,  1013,  1035,  1058,  1082,
     1105,  1129,  1153,  1178,  1203,  1228,  1253,  1279,  1306,  1332,  1359,  1386,  1414,  1442,  1470,  1499,
     1528,  1557,  1587,  1617,  1648,  1679,  1710,  1741,  1773,  1806,  1838,  1871,  1905,  1939,  1973,  2007,
     2042,  2077,  2113,  2149,  2185,  2222,  2259,  2297,  2335,  2373,  2412,  2451,  2490,  2530,  2570,  2611,
     2652,  2693,  2734,  2777,  2819,  2862,  2905,  2949,  2993,  3037,  3082,  3127,  3172,  3218,  3265,  3311,
     3358,  3406,  3453,  3502,  3550,  3599,  3648,  3698,  3748,  3799,  3849,  3901,  3952,  4004,  4056,  4109,
     4162,  4215,  4269,  4323,  4378,  4433,  4488,  4544,  4600,  4656,  4713,  4770,  4827,  4885,  4943,  5002,
     5060,  5120,  5179,  5239,  5299,  5360,  5421,  5482,  5544,  5606,  5668,  5731,  5794,  5857,  5921,  5985,
     6049,  6114,  6179,  6244,  6309,  6375,  6442,  6508,  6575,  6642,  6710,  6777,  6845,  6914,  6982,  7051,
     7120,  7190,  7260,  7330,  7400,  7471,  7541,  7613,  7684,  7755,  7827,  7899,  7972,  8044,  8117,  8190,
     8263,  8337,  8411,  8485,  8559,  8633,  8708,  8782,  8857,  8932,  9008,  9083,  9159,  9235,  9311,  9387,
     9463,  9539,  9616,  9693,  9770,  9847,  9924, 10001, 10078, 10156, 10233, 10311, 10389, 10467, 10545, 10623,
    10701, 10779, 10857, 10936, 11014, 11092, 11171, 11249, 11328, 11407, 11485, 11564, 11642, 11721, 11800, 11878,
    11957, 12035, 12114, 12192, 12271, 12349, 12428, 12506, 12584, 12662, 12741, 12819, 12897, 12974, 13052, 13130,
    13208, 13285, 13362, 13440, 13517, 13594, 13670, 13747, 13824, 13900, 13976, 14052, 14128, 14204, 14279, 14354,
    14429, 14504, 14579, 14653, 14727, 14801, 14875, 14949, 15022, 15095, 15167, 15240, 15312, 15384, 15456, 15527,
    15598, 15668, 15739, 15809, 15879, 15949, 16017, 16086, 16154, 16223, 16290, 16358, 16425, 16491, 16558, 16623,
    16689, 16754, 16818, 16883, 16946, 17010, 17074, 17136, 17198, 17260, 17321, 17382, 17442, 17503, 17562, 17621,
    17680, 17738, 17796, 17852, 17909, 17965, 18021, 18077, 18131, 18184, 18239, 18292, 18345, 18396, 18448, 18499,
    18550, 18600, 18649, 18698, 18746, 18794, 18841, 18888, 18934, 18979, 19024, 19068, 19112, 19156, 19198, 19240,
    19281, 19322, 19363, 19402, 19441, 19480, 19517, 19555, 19591, 19627, 19662, 19697, 19731, 19765, 19797, 19830,
    19861, 19891, 19922, 19951, 19981, 20009, 20038, 20064, 20091, 20115, 20142, 20165, 20189, 20212, 20235, 20257,
    20278, 20299, 20319, 20338, 20357, 20374, 20392, 20408, 20423, 20440, 20453, 20467, 20481, 20493, 20505, 20517,
    20528, 20537, 20546, 20555, 20564, 20570, 20577, 20583, 20588, 20592, 20597, 20600, 20602, 20604, 20605, 20606,
};

enum class AdsrStage : uint8_t {
    Off     = 0,
    Attack  = 1,
    Decay   = 2,
    Sustain = 3,
    Release = 4
};

// 4-Bus Logical Audio Routing for Per-Voice / Per-Core-ADMA Mixing & MusicTickGate Pacing
enum class Spu2AudioBus : uint8_t {
    Master  = 0,
    Music   = 1,
    Effects = 2,
    Voice   = 3,
    Count   = 4
};

// SPU2 Pitch-Resampler Interpolation Mode
enum class Spu2InterpMode : uint8_t {
    Ps2Gaussian       = 0, // Authentic Sony 4-tap PS1/PS2 hardware Gaussian table
    HiFiPolyphaseSinc = 1, // Studio-grade 256-phase x 4-tap Kaiser-windowed polyphase sinc
};

// ============================================================================
// Spu2VoiceBankSoA: 32-Byte-Aligned Structure-of-Arrays for 48 SPU2 Voices
// (Core 0: voices 0..23, Core 1: voices 24..47)
// ============================================================================
struct alignas(32) Spu2VoiceBankSoA {
    static constexpr std::size_t kTotalVoices   = 48u;
    static constexpr std::size_t kVoicesPerCore = 24u;

    // Exact Section 7.2.4 contract fields
    alignas(32) uint32_t pitch_step[kTotalVoices]{}; // 4.12 fixed-point (0x1000 == 48 kHz, clamped <= 0x3FFF)
    alignas(32) uint32_t phase_fp[kTotalVoices]{};   // 12-bit fractional phase (0..0x0FFF)
    alignas(32) int32_t  env_level[kTotalVoices]{};  // 15-bit hardware ADSR (0..0x7FFF)
    alignas(32) float    vol_l[kTotalVoices]{};
    alignas(32) float    vol_r[kTotalVoices]{};
    alignas(32) uint32_t active_mask[2]{};           // 24-bit per-Core active masks for O(1) 8-voice early-skip

    // Full hardware playback SoA state
    alignas(32) uint32_t start_addr[kTotalVoices]{};         // SSA byte offset in 2 MiB Sound RAM
    alignas(32) uint32_t loop_addr[kTotalVoices]{};          // LSAX byte offset
    alignas(32) uint32_t cur_addr[kTotalVoices]{};           // NAX current ADPCM block byte offset
    alignas(32) uint8_t  loop_addr_user_set[kTotalVoices]{}; // 1 if LSAX explicitly written
    alignas(32) int32_t  adpcm_hist1[kTotalVoices]{};
    alignas(32) int32_t  adpcm_hist2[kTotalVoices]{};
    alignas(32) int16_t  decoded_window[kTotalVoices][32]{}; // [0..3]=prev 4 samples, [4..31]=28 current samples
    alignas(32) uint8_t  sample_cursor[kTotalVoices]{};      // 0..27 inside decoded_window
    alignas(32) uint8_t  block_flags[kTotalVoices]{};        // current ADPCM block[1] flags
    alignas(32) uint16_t adsr1[kTotalVoices]{};
    alignas(32) uint16_t adsr2[kTotalVoices]{};
    alignas(32) uint8_t  adsr_stage[kTotalVoices]{};         // AdsrStage (0..4)
    alignas(32) uint32_t adsr_ticks[kTotalVoices]{};
    alignas(32) int16_t  last_voice_out[kTotalVoices]{};     // post-ADSR output for PMON of voice v+1
    alignas(32) uint16_t reg_voll[kTotalVoices]{};
    alignas(32) uint16_t reg_volr[kTotalVoices]{};
    alignas(32) int16_t  volx_l[kTotalVoices]{};
    alignas(32) int16_t  volx_r[kTotalVoices]{};
};

// ============================================================================
// Pre-Limiter 48 kHz IEEE Float32 Audio QA Metrics (agy-vision AUD_* ready)
// ============================================================================
struct AudQaMetrics {
    std::size_t frame_count      = 0u;
    float       rms_l            = 0.0f;
    float       rms_r            = 0.0f;
    float       peak_abs         = 0.0f;
    float       dc_offset_l      = 0.0f;
    float       dc_offset_r      = 0.0f;
    uint32_t    clipped_samples  = 0u;
    uint32_t    nan_inf_count    = 0u;
    uint32_t    zero_crossings_l = 0u;
};

struct Spu2IrqCallback {
    void* user = nullptr;
    void (*on_irq)(void* user, uint32_t core_idx) noexcept = nullptr;
};

// ============================================================================
// Spu2Avx2: Sony PlayStation 2 Dual-Core 48-Voice AVX2 Hardware DSP
// ============================================================================
class alignas(32) Spu2Avx2 {
public:
    static constexpr std::size_t kSoundRamBytes  = 2u * 1024u * 1024u; // 2 MiB
    static constexpr uint32_t    kSoundRamMask   = 0x001FFFFFu;
    static constexpr uint32_t    kSampleRateHz   = 48000u;
    static constexpr std::size_t kNtscFrameAudio = 800u;               // 48 kHz / 60 Hz
    static constexpr std::size_t kQaTapMaxFrames = 48000u;             // 1 second pre-limiter ring
    static constexpr std::size_t kAdmaRingFrames = 8192u;              // Power-of-2 stereo ADMA ring

    Spu2Avx2();

    void reset() noexcept;

    // ------------------------------------------------------------------------
    // Static DSP Primitives (100% Bit-Exact Scalar vs. AVX2 Parity)
    // ------------------------------------------------------------------------
    static void decode_adpcm_block(const uint8_t block[16],
                                   int32_t&      hist1,
                                   int32_t&      hist2,
                                   int16_t       out_pcm[28]) noexcept;

    [[nodiscard]] static int16_t interpolate_gaussian_scalar(int16_t  sm3,
                                                             int16_t  sm2,
                                                             int16_t  sm1,
                                                             int16_t  s0,
                                                             uint32_t phase_12bit) noexcept;

    static void interpolate_gaussian_avx2_8(const int16_t*  sm3,
                                            const int16_t*  sm2,
                                            const int16_t*  sm1,
                                            const int16_t*  s0,
                                            const uint32_t* phase_12bit,
                                            int16_t*        out8) noexcept;

    [[nodiscard]] static int16_t interpolate_polyphase_sinc_scalar(int16_t  sm3,
                                                                   int16_t  sm2,
                                                                   int16_t  sm1,
                                                                   int16_t  s0,
                                                                   uint32_t phase_12bit) noexcept;

    static void interpolate_polyphase_sinc_avx2_8(const int16_t*  sm3,
                                                  const int16_t*  sm2,
                                                  const int16_t*  sm1,
                                                  const int16_t*  s0,
                                                  const uint32_t* phase_12bit,
                                                  int16_t*        out8) noexcept;

    void set_interp_mode(Spu2InterpMode mode) noexcept { interp_mode_ = mode; }
    [[nodiscard]] Spu2InterpMode interp_mode() const noexcept { return interp_mode_; }

    // Energy-preserving ~700 Hz one-pole low-passed delayed headphone binaural crossfeed
    void set_binaural_crossfeed(bool enabled, float strength = 0.18f) noexcept;
    [[nodiscard]] bool  binaural_crossfeed_enabled() const noexcept { return crossfeed_enabled_; }
    [[nodiscard]] float binaural_crossfeed_strength() const noexcept { return crossfeed_strength_; }

    // ------------------------------------------------------------------------
    // 2 MiB Sound RAM, DMA & ADMA Helpers
    // ------------------------------------------------------------------------
    [[nodiscard]] uint8_t*       sound_ram() noexcept { return sound_ram_.data(); }
    [[nodiscard]] const uint8_t* sound_ram() const noexcept { return sound_ram_.data(); }

    void write_ram(uint32_t byte_addr, const void* src, std::size_t bytes) noexcept;
    void read_ram(uint32_t byte_addr, void* dst, std::size_t bytes) const noexcept;

    // DMAC ch 4 (Core 0) / ch 7 (Core 1) Sound RAM transfers using Core TSA register
    void dma_write_core(uint32_t core_idx, const uint8_t* src, std::size_t bytes) noexcept;
    void dma_read_core(uint32_t core_idx, uint8_t* dst, std::size_t bytes) noexcept;

    // ADMA 48 kHz stereo PCM auto-DMA ring feed (interleaved int16 L, R pairs)
    void push_adma_pcm(uint32_t core_idx, const int16_t* stereo_lr, std::size_t frames) noexcept;

    void set_irq_callback(Spu2IrqCallback cb) noexcept { irq_cb_ = cb; }
    [[nodiscard]] uint64_t irq_count() const noexcept { return irq_count_; }

    // ------------------------------------------------------------------------
    // Sony SPU2 Reverb Preset & Register Helpers
    // ------------------------------------------------------------------------
    // Configures Sony canonical Studio/Hall stereo IIR reverb on core_idx.
    // esa_word_hi / eea_word_hi accept either 5-bit page indices (<= 0x1F -> byte = hi << 17)
    // or full 20-bit word addresses (> 0x1F -> byte = word << 1).
    void configure_studio_reverb_preset(uint32_t core_idx,
                                        uint32_t esa_word_hi = 0x0Eu,
                                        uint32_t eea_word_hi = 0x0Fu) noexcept;

    // ------------------------------------------------------------------------
    // MMIO Bus (0x1F900000..0x1F9007FF) & LIBSD HLE
    // ------------------------------------------------------------------------
    [[nodiscard]] uint16_t read_mmio16(uint32_t addr) noexcept;
    void write_mmio16(uint32_t addr, uint16_t val) noexcept;
    [[nodiscard]] Spu2MmioCallbacks make_mmio_callbacks() noexcept;

    // Sony PS2SDK libsd direct APIs
    int32_t  sd_init(int32_t flag) noexcept;
    void     sd_set_param(uint16_t entry, uint16_t value) noexcept;
    uint16_t sd_get_param(uint16_t entry) const noexcept;
    void     sd_set_switch(uint16_t entry, uint32_t value) noexcept;
    uint32_t sd_get_switch(uint16_t entry) const noexcept;
    void     sd_set_addr(uint16_t entry, uint32_t byte_addr) noexcept;
    uint32_t sd_get_addr(uint16_t entry) const noexcept;
    void     sd_set_core_attr(uint16_t entry, uint16_t value) noexcept;
    uint16_t sd_get_core_attr(uint16_t entry) const noexcept;

    // Registered via IopCore::register_hle_library("libsd", 0x0105, &Spu2Avx2::handle_libsd_hle)
    static void handle_libsd_hle(IopCore& core, R3000aState& s, uint16_t ordinal);

    // Structured SIF RPC handler for SifServiceId::LibSd (0x80000701)
    int32_t handle_libsd_rpc(uint32_t       rpc_func_no,
                             const uint8_t* send_buf,
                             uint32_t       send_size,
                             uint8_t*       recv_buf,
                             uint32_t       recv_size,
                             uint32_t&      out_written) noexcept;

    // ------------------------------------------------------------------------
    // AVX2 48-Voice + Stereo IIR Reverb Mixer & Pre-Limiter 48 kHz QA Tap
    // ------------------------------------------------------------------------
    void mix_stereo_frames(std::size_t num_frames,
                           int16_t*    out_pcm16_lr,
                           float*      out_float32_lr = nullptr) noexcept;

    [[nodiscard]] bool has_active_audio() const noexcept;

    // 4-Bus Per-Voice & Per-Core ADMA Audio Routing + Per-Bus Gain & Sample Counters
    void set_voice_bus(uint32_t core, uint32_t voice, Spu2AudioBus bus) noexcept;
    [[nodiscard]] Spu2AudioBus voice_bus(uint32_t core, uint32_t voice) const noexcept;
    void set_input_bus(uint32_t core, Spu2AudioBus bus) noexcept;
    [[nodiscard]] Spu2AudioBus input_bus(uint32_t core) const noexcept;
    void set_bus_gain(Spu2AudioBus bus, float gain) noexcept;
    [[nodiscard]] float bus_gain(Spu2AudioBus bus) const noexcept;
    [[nodiscard]] uint64_t bus_samples(Spu2AudioBus bus) const noexcept;

    void set_qa_tap_enabled(bool enabled) noexcept;
    [[nodiscard]] bool qa_tap_enabled() const noexcept { return qa_tap_enabled_; }
    void clear_qa_tap() noexcept;
    std::size_t read_qa_tap_frames(float* dst_lr, std::size_t max_frames) noexcept;
    [[nodiscard]] AudQaMetrics compute_qa_metrics() const noexcept;

    // Voice Bank & Core Diagnostics
    [[nodiscard]] const Spu2VoiceBankSoA& voices() const noexcept { return voices_; }
    [[nodiscard]] Spu2VoiceBankSoA&       voices() noexcept { return voices_; }
    [[nodiscard]] uint32_t core_endx(uint32_t core_idx) const noexcept {
        return (core_idx < 2u) ? cores_[core_idx].endx : 0u;
    }
    [[nodiscard]] uint32_t core_esa_byte(uint32_t core_idx) const noexcept {
        return (core_idx < 2u) ? cores_[core_idx].esa_byte : 0u;
    }
    [[nodiscard]] uint32_t core_eea_byte(uint32_t core_idx) const noexcept {
        return (core_idx < 2u) ? cores_[core_idx].eea_byte : 0u;
    }

    // PS2S v1.1 Binary State Serialization (zero raw host pointers, staged atomic load)
    void serialize_state(std::vector<uint8_t>& out) const;
    [[nodiscard]] bool deserialize_state(const uint8_t* data, std::size_t size);

private:
    struct CoreState {
        // Core 24-bit voice masks
        uint32_t pmon    = 0u;
        uint32_t non     = 0u;
        uint32_t vmix_l  = 0x00FFFFFFu;
        uint32_t vmix_r  = 0x00FFFFFFu;
        uint32_t vmixe_l = 0u;
        uint32_t vmixe_r = 0u;
        uint32_t endx    = 0u;

        // Control & Transfer registers
        uint16_t mmix        = 0x0FFFu;
        uint16_t attr        = 0x8000u; // SPU enabled
        uint32_t irqa_byte   = 0u;
        uint32_t tsa_byte    = 0u;
        uint16_t admas       = 0u;
        uint8_t  irq_pending = 0u;

        // Master / Effect / External volumes
        uint16_t reg_mvoll = 0x3FFFu;
        uint16_t reg_mvolr = 0x3FFFu;
        float    mvol_l    = 1.0f;
        float    mvol_r    = 1.0f;
        int16_t  mvolx_l   = 0x7FFEu;
        int16_t  mvolx_r   = 0x7FFEu;
        int16_t  evoll     = 0;
        int16_t  evolr     = 0;
        int16_t  avoll     = 0;
        int16_t  avolr     = 0;
        int16_t  bvoll     = 0;
        int16_t  bvolr     = 0;

        // Sony SPU2 Hardware Reverb Address Registers (stored as byte offsets)
        uint32_t esa_byte    = 0x001C0000u;
        uint32_t eea_byte    = 0x001FFFFEu;
        uint32_t fb_src_a    = 0u;
        uint32_t fb_src_b    = 0u;
        uint32_t iir_dest_a0 = 0u;
        uint32_t iir_dest_a1 = 0u;
        uint32_t acc_src_a0  = 0u;
        uint32_t acc_src_a1  = 0u;
        uint32_t acc_src_b0  = 0u;
        uint32_t acc_src_b1  = 0u;
        uint32_t iir_src_a0  = 0u;
        uint32_t iir_src_a1  = 0u;
        uint32_t iir_dest_b0 = 0u;
        uint32_t iir_dest_b1 = 0u;
        uint32_t acc_src_c0  = 0u;
        uint32_t acc_src_c1  = 0u;
        uint32_t acc_src_d0  = 0u;
        uint32_t acc_src_d1  = 0u;
        uint32_t iir_src_b1  = 0u;
        uint32_t iir_src_b0  = 0u;
        uint32_t mix_dest_a0 = 0u;
        uint32_t mix_dest_a1 = 0u;
        uint32_t mix_dest_b0 = 0u;
        uint32_t mix_dest_b1 = 0u;

        // Sony SPU2 Hardware Reverb Coefficients (Q15 signed 16-bit)
        int16_t iir_alpha  = 0;
        int16_t acc_coef_a = 0;
        int16_t acc_coef_b = 0;
        int16_t acc_coef_c = 0;
        int16_t acc_coef_d = 0;
        int16_t iir_coef   = 0;
        int16_t fb_alpha   = 0;
        int16_t fb_x       = 0;
        int16_t in_coef_l  = 0;
        int16_t in_coef_r  = 0;

        // Internal Reverb 24 kHz DSP State
        uint32_t revb_cur        = 0u; // byte offset relative to esa_byte
        uint8_t  revb_tick       = 0u; // toggles 0/1 at 48 kHz (runs IIR at 24 kHz)
        float    revb_prev_in_l  = 0.0f;
        float    revb_prev_in_r  = 0.0f;
        float    revb_prev_out_l = 0.0f;
        float    revb_prev_out_r = 0.0f;
        float    revb_cur_out_l  = 0.0f;
        float    revb_cur_out_r  = 0.0f;

        // Hardware LFSR Noise State
        int16_t  noise_level = 1;
        uint32_t noise_acc   = 0u;

        // ADMA Stereo Ring State (interleaved L, R)
        uint32_t adma_read_pos  = 0u;
        uint32_t adma_write_pos = 0u;
        uint32_t adma_count     = 0u;
        std::array<int16_t, kAdmaRingFrames * 2u> adma_ring{};

        // Trans callback guest address (libsd HLE tracking)
        uint32_t trans_cb_addr = 0u;
    };

    static float   decode_vol15_to_float(uint16_t raw, int16_t& out_volx) noexcept;
    void           key_on_voice(uint32_t core_idx, uint32_t local_voice) noexcept;
    void           key_off_voice(uint32_t core_idx, uint32_t local_voice) noexcept;
    void           decode_current_block(uint32_t core_idx, uint32_t v) noexcept;
    void           advance_block_if_needed(uint32_t core_idx, uint32_t v) noexcept;
    void           step_voice_adsr(uint32_t core_idx, uint32_t v) noexcept;
    [[nodiscard]] bool adsr_is_steady_for_8(uint32_t v) const noexcept;
    void           step_core_noise(CoreState& c) noexcept;
    void           step_core_reverb_24khz(CoreState& c, float in_l, float in_r) noexcept;
    void           check_irqa_range(uint32_t start_byte, uint32_t len_bytes) noexcept;
    void           push_qa_tap_frames(const float* inter_lr, std::size_t frames) noexcept;

    uint32_t* reverb_addr_ptr(CoreState& c, uint32_t pair_idx) noexcept;
    int16_t*  reverb_coef_ptr(CoreState& c, uint32_t coef_idx) noexcept;

    static uint16_t mmio_read_trampoline(void* user, uint32_t addr) noexcept;
    static void     mmio_write_trampoline(void* user, uint32_t addr, uint16_t val) noexcept;

    Spu2VoiceBankSoA     voices_{};
    CoreState            cores_[2]{};
    std::vector<uint8_t> sound_ram_{}; // 2 MiB

    uint16_t spdif_out_   = 0u;
    uint16_t spdif_mode_  = 0x0100u;
    uint16_t spdif_media_ = 0u;
    uint16_t irq_info_    = 0u;
    uint8_t  irq_enabled_mask_ = 0u;
    uint32_t irq_cb_guest_addr_ = 0u;

    Spu2IrqCallback irq_cb_{};
    uint64_t        irq_count_ = 0u;

    // 4-Bus Per-Voice / Per-Core ADMA Routing, Linear Gain & Active Sample Counters
    std::array<uint8_t, Spu2VoiceBankSoA::kTotalVoices> voice_bus_{};
    std::array<uint8_t, 2u>                             input_bus_{};
    std::array<float, 4u>                               bus_gain_{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<uint64_t, 4u>                            bus_samples_{0u, 0u, 0u, 0u};

    // Pre-limiter 48 kHz IEEE Float32 stereo QA tap ring
    bool               qa_tap_enabled_   = false;
    std::size_t        qa_tap_write_pos_ = 0u;
    std::size_t        qa_tap_read_pos_  = 0u;
    std::size_t        qa_tap_count_     = 0u;
    std::vector<float> qa_tap_ring_{};

    // Hi-Fi Studio Mode (Polyphase Sinc) & Headphone Binaural Crossfeed (~250 us ITD + ~700 Hz LPF)
    static constexpr std::size_t kCrossfeedDelaySamples = 12u;
    Spu2InterpMode interp_mode_         = Spu2InterpMode::Ps2Gaussian;
    bool           crossfeed_enabled_   = false;
    float          crossfeed_strength_  = 0.18f;
    float          crossfeed_lpf_l_     = 0.0f;
    float          crossfeed_lpf_r_     = 0.0f;
    uint32_t       crossfeed_delay_idx_ = 0u;
    std::array<float, kCrossfeedDelaySamples> crossfeed_delay_l_{};
    std::array<float, kCrossfeedDelaySamples> crossfeed_delay_r_{};
};

} // namespace ps2::iop
