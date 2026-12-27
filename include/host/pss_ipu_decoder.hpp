// include/host/pss_ipu_decoder.hpp
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps2::host {

struct PssVideoPacket {
    uint64_t             pts_90khz = 0u;
    bool                 has_pts   = false;
    std::vector<uint8_t> data{};
};

struct PssAudioBlock {
    uint64_t           pts_90khz   = 0u;
    bool               has_pts     = false;
    uint32_t           sample_rate = 48000u;
    uint8_t            channels    = 2u;
    std::vector<float> interleaved_lr_48k{};
};

struct PssDemuxResult {
    bool                        ok = false;
    std::string                 error{};
    std::vector<uint8_t>        video_es{};
    std::vector<PssVideoPacket> video_packets{};
    std::vector<PssAudioBlock>  audio_blocks{};
    std::vector<float>          pcm_48k_stereo{};
};

// Zero-FFmpeg Sony PlayStation 2 .PSS MPEG-2 Program Stream demuxer:
// - Parses Pack Header (0xBA), System Header (0xBB), Program End (0xB9), Padding/Private2 (0xBE/0xBF)
// - Extracts Video PES (0xE0..0xEF) with 33-bit 90 kHz PTS
// - Decodes Private Stream 1 (0xBD) Sony SShd+SSbd, 16-bit PCM (0xA0..0xAF), and Sony PS-ADPCM
//   (0x20..0x3F / codec 0x10) into 48 kHz stereo IEEE Float32
class PssDemuxer {
public:
    bool demux_memory(const uint8_t* data, std::size_t size, PssDemuxResult& out) const;
    bool demux_file(const std::string& path, PssDemuxResult& out) const;

    // Exposed exact Sony 5-filter PS-ADPCM 16-byte block decoder -> 28 Float32 or int16 samples
    static void decode_ps_adpcm_block(const uint8_t block[16],
                                      int32_t&      hist1,
                                      int32_t&      hist2,
                                      int16_t       out_pcm[28]) noexcept;
};

struct DecodedVideoFrame {
    uint32_t             width               = 0u;
    uint32_t             height              = 0u;
    uint64_t             pts_90khz           = 0u;
    bool                 is_keyframe         = false;
    uint8_t              picture_coding_type = 1u; // 1=I, 2=P
    std::vector<uint8_t> rgba8{};
};

struct Mpeg2SequenceInfo {
    uint32_t width               = 0u;
    uint32_t height              = 0u;
    uint32_t mb_width            = 0u;
    uint32_t mb_height           = 0u;
    uint8_t  aspect_ratio_code   = 1u;
    uint8_t  frame_rate_code     = 4u;
    uint8_t  intra_dc_precision  = 0u;
    uint8_t  q_scale_type        = 0u;
    uint8_t  intra_vlc_format    = 0u;
    uint8_t  alternate_scan      = 0u;
    uint8_t  frame_pred_frame_dct = 1u;
    uint8_t  concealment_mv      = 0u;
    uint8_t  full_pel_forward    = 0u;
    uint8_t  f_code[2][2]        = {{1u, 1u}, {1u, 1u}};
    std::array<uint8_t, 64> intra_quant_matrix{};
    std::array<uint8_t, 64> non_intra_quant_matrix{};
};

// Self-contained ISO/IEC 13818-2 MPEG-2 (I/P-frames, 4:2:0) + PS2 IPU (0x10002000) HLE decoder
class Mpeg2IpuDecoder {
public:
    Mpeg2IpuDecoder();

    void reset() noexcept;

    void set_deblock_enabled(bool enabled) noexcept { deblock_enabled_ = enabled; }
    [[nodiscard]] bool deblock_enabled() const noexcept { return deblock_enabled_; }

    [[nodiscard]] const Mpeg2SequenceInfo& sequence_info() const noexcept { return seq_; }

    bool decode_stream(const uint8_t*                  es_data,
                       std::size_t                     es_size,
                       std::vector<DecodedVideoFrame>& out_frames,
                       uint64_t                        default_pts_90khz = 0u);

    // Decodes a single PS2 IPU IDEC macroblock (4Y + 1Cb + 1Cr) into 16x16 RGBA8
    bool decode_ipu_idec_block(const uint8_t*                  bitstream,
                               std::size_t                     bit_offset,
                               std::size_t                     total_bits,
                               uint32_t                        qsc,
                               uint8_t                         dtd,
                               uint8_t                         sgn,
                               uint8_t                         dte,
                               uint8_t                         ofm,
                               std::size_t&                    out_bits_consumed,
                               std::array<uint8_t, 16 * 16 * 4>& out_rgba8);

    // AVX2 separable 8x8 IDCT (IEEE 1180 precision) & BT.601 YCbCr 4:2:0 -> RGBA8 CSC
    static void idct_8x8_avx2(int16_t block[64]) noexcept;

    // Adaptive ISO/IEC 13818-2 8x8 block-boundary deblocking filter across Y, Cb, Cr planes
    // (smooths quantization step artifacts while preserving true high-contrast edges)
    static void deblock_ycbcr420_8x8(uint8_t* y_plane,
                                     uint32_t y_stride,
                                     uint8_t* cb_plane,
                                     uint8_t* cr_plane,
                                     uint32_t c_stride,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t avg_qscale = 16u) noexcept;

    static void csc_ycbcr420_to_rgba8_avx2(const uint8_t* y_plane,
                                           uint32_t       y_stride,
                                           const uint8_t* cb_plane,
                                           const uint8_t* cr_plane,
                                           uint32_t       c_stride,
                                           uint32_t       width,
                                           uint32_t       height,
                                           uint8_t*       out_rgba8,
                                           uint32_t       out_stride_bytes) noexcept;

    // Compact self-contained MPEG-2 (I-frame + motion-compensated P-frame) + PS2 .PSS encoder
    // for deterministic roundtrip tests & synthetic FMV generation
    static bool encode_test_mpeg2_pss(uint32_t                                width,
                                      uint32_t                                height,
                                      const std::vector<std::vector<uint8_t>>& frames_rgba8,
                                      int32_t                                 p_frame_mv_x_halfpel,
                                      int32_t                                 p_frame_mv_y_halfpel,
                                      const std::vector<float>&               pcm_48k_stereo,
                                      std::vector<uint8_t>&                   out_pss);

private:
    bool decode_single_picture(const uint8_t*     pic_data,
                               std::size_t        pic_size,
                               DecodedVideoFrame& out_frame,
                               uint64_t           pts_90khz);

    Mpeg2SequenceInfo    seq_{};
    bool                 has_seq_hdr_     = false;
    bool                 deblock_enabled_ = false;
    std::vector<uint8_t> ref_y_{};
    std::vector<uint8_t> ref_cb_{};
    std::vector<uint8_t> ref_cr_{};
    std::vector<uint8_t> cur_y_{};
    std::vector<uint8_t> cur_cb_{};
    std::vector<uint8_t> cur_cr_{};
    std::vector<uint8_t> deblock_y_{};
    std::vector<uint8_t> deblock_cb_{};
    std::vector<uint8_t> deblock_cr_{};
};

} // namespace ps2::host
