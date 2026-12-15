// include/gif/gif_arbitrator.hpp
#pragma once

#include "common/spsc_queue.hpp"
#include "gif/semantic_tags.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace ps2::gif {

enum class GifPath : uint8_t {
    Path1 = 1, // VU1 XGKICK (maior prioridade)
    Path2 = 2, // VIF1 DIRECT / DIRECTHL
    Path3 = 3  // DMAC CH2 GIF (menor prioridade, sujeito a MSKPATH3)
};

enum class GifEventKind : uint8_t {
    Packet = 0,
    SetPath3Mask,
    HlePostProcessShader,
    EndOfFrame
};

// Evento trivialmente copiável trafegado exclusivamente via filas SPSC lock-free (Hard Invariant #1)
struct alignas(64) GifSubmission {
    uint64_t           causal_seq_id   = 0;
    GifEventKind       kind            = GifEventKind::Packet;
    GifPath            path            = GifPath::Path1;
    bool               eop             = true;
    bool               is_image_mode   = false; // FLG == IMAGE (permite IMT se GIF_MODE.IMT == 1)
    bool               is_direct_hl    = false; // DIRECTHL não interrompe PATH 3 no meio de IMAGE
    bool               path3_mask_val  = false;
    uint32_t           recomp_draw_tag = 0;
    uint32_t           payload_tag     = 0;     // Identificador de diagnóstico / payload
    const uint8_t*     data_ptr        = nullptr;
    uint32_t           data_bytes      = 0;
    HlePostProcessDesc hle_postfx{};
};

// Arbitrador determinístico do GIF:
// - Prioridade estrita: PATH 1 > PATH 2 > PATH 3
// - Ordenação causal por causal_seq_id quando eventos chegam de threads concorrentes
// - Respeita MSKPATH3 nas fronteiras de EOP (ou fatias IMAGE quando IMT == true)
class GifArbitrator {
    ps2::runtime::SpscRingQueue<GifSubmission, 1024> p1_ingress_{};
    ps2::runtime::SpscRingQueue<GifSubmission, 1024> p2_ingress_{};
    ps2::runtime::SpscRingQueue<GifSubmission, 1024> p3_ingress_{};

    std::deque<GifSubmission> p1_pending_{};
    std::deque<GifSubmission> p2_pending_{};
    std::deque<GifSubmission> p3_pending_{};

    bool path3_masked_            = false;
    bool imt_enabled_             = false; // GIF_MODE.IMT (Intermittent Mode)
    bool path3_active_mid_packet_ = false;
    uint64_t last_dispatched_seq_ = 0;

    void pull_ingress() noexcept;

public:
    void set_imt_mode(bool enabled) noexcept { imt_enabled_ = enabled; }
    void set_path3_masked(bool masked) noexcept { path3_masked_ = masked; }

    [[nodiscard]] bool is_path3_masked() const noexcept { return path3_masked_; }
    [[nodiscard]] bool is_imt_enabled() const noexcept { return imt_enabled_; }

    // Produtores lock-free (Thread VU1/Pool -> P1, Thread VIF1 -> P2, Thread EE -> P3)
    [[nodiscard]] bool submit_path1(const GifSubmission& sub) noexcept { return p1_ingress_.try_push(sub); }
    [[nodiscard]] bool submit_path2(const GifSubmission& sub) noexcept { return p2_ingress_.try_push(sub); }
    [[nodiscard]] bool submit_path3(const GifSubmission& sub) noexcept { return p3_ingress_.try_push(sub); }

    // Drena todos os eventos prontos respeitando prioridade PATH1 > PATH2 > PATH3, causal_seq_id e MSKPATH3
    [[nodiscard]] std::vector<GifSubmission> drain_ready();

    [[nodiscard]] std::size_t pending_path3_count() const noexcept { return p3_pending_.size(); }
    [[nodiscard]] uint64_t last_dispatched_seq() const noexcept { return last_dispatched_seq_; }
};

} // namespace ps2::gif
