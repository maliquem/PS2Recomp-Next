// src/gif/gif_arbitrator.cpp
#include "gif/gif_arbitrator.hpp"

#include <algorithm>

namespace ps2::gif {

void GifArbitrator::pull_ingress() noexcept {
    GifSubmission item{};
    while (p1_ingress_.try_pop(item)) {
        p1_pending_.push_back(item);
    }
    while (p2_ingress_.try_pop(item)) {
        p2_pending_.push_back(item);
    }
    while (p3_ingress_.try_pop(item)) {
        p3_pending_.push_back(item);
    }

    auto by_seq = [](const GifSubmission& a, const GifSubmission& b) noexcept {
        return a.causal_seq_id < b.causal_seq_id;
    };
    if (p1_pending_.size() > 1u) std::stable_sort(p1_pending_.begin(), p1_pending_.end(), by_seq);
    if (p2_pending_.size() > 1u) std::stable_sort(p2_pending_.begin(), p2_pending_.end(), by_seq);
    if (p3_pending_.size() > 1u) std::stable_sort(p3_pending_.begin(), p3_pending_.end(), by_seq);
}

std::vector<GifSubmission> GifArbitrator::drain_ready() {
    pull_ingress();
    std::vector<GifSubmission> dispatched;

    while (true) {
        // 1) Processa comandos de controle de máscara MSKPATH3 vindos do VIF1 (PATH 2) quando
        //    causais ou precedendo dados PATH 3
        if (!p2_pending_.empty() && p2_pending_.front().kind == GifEventKind::SetPath3Mask) {
            const GifSubmission ctrl = p2_pending_.front();
            // Aplica máscara imediatamente na fronteira de pacote PATH 3 (ou se PATH 3 não está no meio de um pacote)
            if (!path3_active_mid_packet_) {
                path3_masked_ = ctrl.path3_mask_val;
                last_dispatched_seq_ = std::max(last_dispatched_seq_, ctrl.causal_seq_id);
                p2_pending_.pop_front();
                continue;
            }
        }

        // 2) Se PATH 3 está no meio de um pacote multi-tag sem EOP e IMT está desligado,
        //    precisa concluir até EOP antes de PATH 2 DIRECTHL assumir (PATH 1 pode preemptar em IMT)
        const bool can_preempt_p3 = !path3_active_mid_packet_ || imt_enabled_;

        // Prioridade 1: PATH 1 (XGKICK da VU1)
        if (!p1_pending_.empty() && can_preempt_p3) {
            const GifSubmission pkt = p1_pending_.front();
            p1_pending_.pop_front();
            last_dispatched_seq_ = std::max(last_dispatched_seq_, pkt.causal_seq_id);
            dispatched.push_back(pkt);
            continue;
        }

        // Prioridade 2: PATH 2 (VIF1 DIRECT / DIRECTHL e eventos HLE PostFX)
        if (!p2_pending_.empty()) {
            const GifSubmission& front = p2_pending_.front();
            const bool blocked_by_p3_image = front.is_direct_hl && path3_active_mid_packet_;
            if (!blocked_by_p3_image && can_preempt_p3) {
                const GifSubmission pkt = front;
                p2_pending_.pop_front();
                if (pkt.kind == GifEventKind::SetPath3Mask) {
                    path3_masked_ = pkt.path3_mask_val;
                } else {
                    dispatched.push_back(pkt);
                }
                last_dispatched_seq_ = std::max(last_dispatched_seq_, pkt.causal_seq_id);
                continue;
            }
        }

        // Prioridade 3: PATH 3 (CH2 GIF) — somente se não mascarado por MSKPATH3 (ou se completando pacote já aberto)
        if (!p3_pending_.empty() && (!path3_masked_ || path3_active_mid_packet_)) {
            const GifSubmission pkt = p3_pending_.front();
            p3_pending_.pop_front();
            path3_active_mid_packet_ = !pkt.eop;
            last_dispatched_seq_ = std::max(last_dispatched_seq_, pkt.causal_seq_id);
            dispatched.push_back(pkt);
            continue;
        }

        break;
    }

    return dispatched;
}

} // namespace ps2::gif
