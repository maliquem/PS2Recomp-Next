// tests/ps2_vulkan_headless_smoke_test.cpp
// Teste de Fumaça Vulkan 1.3 Headless + Integração End-to-End (Fases 1 a 5):
// - Valida DMAC Walker (todos os IDs, TTE, snapshot de Scratchpad 0x70000000 e wrap MFIFO)
// - Valida XGKICK (PACKED + shadow_f32/ADC, REGLIST, IMAGE) e Vu1WorkerPool multi-core
// - Valida GifArbitrator (PATH 1 > PATH 2 > PATH 3 + MSKPATH3) e IopAsyncService + SPU2 AVX2
// - Valida GPU Vulkan 1.3 (VK_LAYER_KHRONOS_validation = 0 erros):
//     1) Compute gs_swizzle_upload.comp + gs_unswizzle_clut.comp (PSMT8 + CLUT CSM1 8..15 <-> 16..23)
//     2) Graphics ROV gs_uber.vert + gs_interlock_rov.frag contra o oráculo bit-exato da Fase 5:
//        - Sequência multi-primitiva ordenada (FBA -> DATE rejeitado -> ATE+AFAIL=ZB_ONLY -> ZTST=GEQUAL)
//        - Blending overbright com COLCLAMP=0 (wrapping modular 8-bit: R=3, G=196)
//        - PABE condicional + FBA (OR 0x80)
//        - FBMSK sub-canal (0xFF0F0F0F)

#include "common/simd_ps2_math.hpp"
#include "common/spsc_queue.hpp"
#include "common/xxhash64.hpp"
#include "ee/dmac_walker.hpp"
#include "ee/ee_context.hpp"
#include "gif/gif_arbitrator.hpp"
#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "iop_hle/iop_async_service.hpp"
#include "vif_vu1/vif1_unpack.hpp"
#include "vif_vu1/vu1_aot_registry.hpp"
#include "vif_vu1/vu1_context.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_EQ(a, b)                                                                      \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = static_cast<decltype(_va)>(b);                                     \
        if (!(_va == _vb)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL " #a " (" << +_va           \
                      << ") != " #b " (" << +_vb << ")\n";                                  \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_TRUE(c)                                                                       \
    do {                                                                                    \
        if (!(c)) {                                                                         \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL condition " #c "\n";        \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

constexpr uint64_t make_dmatag_lo(uint16_t qwc, ps2::ee::DmaTagId id, uint32_t addr, bool spr = false, bool irq = false) noexcept {
    return static_cast<uint64_t>(qwc) |
           (static_cast<uint64_t>(id) << 28) |
           (irq ? (1ULL << 31) : 0ULL) |
           (static_cast<uint64_t>(addr & 0x7FFFFFF0u) << 32) |
           (spr ? (1ULL << 63) : 0ULL);
}

void test_dmac_walker_spr_snapshot_tte_call_ret_and_mfifo() {
    std::vector<uint8_t> rdram(4u * 1024u * 1024u, 0u);
    ps2::ee::EEContext ee{};
    ee.init(rdram.data(), rdram.size());

    ps2::runtime::TripleBufferedFrameArena arenas(256u * 1024u);

    // 1) Cadeia: CNT (TTE + 1 qword) -> CALL sub-rotina -> REF Scratchpad (0x70000100) -> RET -> END
    // Sub-rotina em 0x2000: REF para SPRAM 0x70000100 (1 qword) + RET (0 qwords)
    const uint32_t main_chain = 0x1000u;
    const uint32_t sub_chain  = 0x2000u;

    // Preenche Scratchpad em 0x70000100 com padrão 0xCAFEBABE
    const uint32_t spr_pattern[4]{0xCAFEBABEu, 0x11223344u, 0x55667788u, 0x99AABBCCu};
    std::memcpy(ee.scratchpad.data() + 0x100u, spr_pattern, 16u);

    // Tag 0 @ 0x1000: CALL sub_chain, qwc=1, upper64=0x0102030405060708
    {
        uint64_t lo = make_dmatag_lo(1u, ps2::ee::DmaTagId::CALL, sub_chain);
        uint64_t hi = 0x0102030405060708ULL;
        std::memcpy(rdram.data() + main_chain + 0, &lo, 8u);
        std::memcpy(rdram.data() + main_chain + 8, &hi, 8u);
        const uint32_t payload0[4]{1u, 2u, 3u, 4u};
        std::memcpy(rdram.data() + main_chain + 16, payload0, 16u);
    }
    // Retorno de CALL em 0x1020: END, qwc=0
    {
        uint64_t lo = make_dmatag_lo(0u, ps2::ee::DmaTagId::END, 0u);
        uint64_t hi = 0xAAAABBBBCCCCDDDDULL;
        std::memcpy(rdram.data() + main_chain + 32, &lo, 8u);
        std::memcpy(rdram.data() + main_chain + 40, &hi, 8u);
    }
    // Sub-rotina @ 0x2000: REF 0x70000100 (SPR=1), qwc=1
    {
        uint64_t lo = make_dmatag_lo(1u, ps2::ee::DmaTagId::REF, 0x00000100u, true);
        uint64_t hi = 0x1020304050607080ULL;
        std::memcpy(rdram.data() + sub_chain + 0, &lo, 8u);
        std::memcpy(rdram.data() + sub_chain + 8, &hi, 8u);
    }
    // @ 0x2010: RET, qwc=0
    {
        uint64_t lo = make_dmatag_lo(0u, ps2::ee::DmaTagId::RET, 0u);
        uint64_t hi = 0x5555666677778888ULL;
        std::memcpy(rdram.data() + sub_chain + 16, &lo, 8u);
        std::memcpy(rdram.data() + sub_chain + 24, &hi, 8u);
    }

    ps2::ee::DmaChannelRegs ch1{};
    ch1.chcr = (1u << 2) | (1u << 6) | (1u << 8); // MOD=Chain, TTE=1, STR=1
    ch1.tadr = main_chain;
    ee.current_recomp_draw_tag = static_cast<uint32_t>(ps2::gif::RecompDrawTag::World_3D_Widescreen);

    const auto xfer = ps2::ee::walk_dma_transfer(ee, ps2::ee::DmaChannelId::VIF1, ch1, arenas.current(), false);

    // Sobrescreve imediatamente a Scratchpad (simulando o jogo reutilizando SPRAM no ciclo seguinte!)
    std::memset(ee.scratchpad.data() + 0x100u, 0xFF, 16u);

    CHECK_EQ(static_cast<int>(xfer.status), static_cast<int>(ps2::ee::DmaWalkStatus::Ok));
    CHECK_EQ(xfer.tags_visited, 4u);
    CHECK_EQ(xfer.spr_bytes_copied, 16u);
    CHECK_EQ(xfer.recomp_draw_tag, 2u);
    // 4 tags * 8 B (TTE) + 2 payloads * 16 B = 64 bytes
    CHECK_EQ(xfer.payload_bytes, 64u);
    CHECK_TRUE(xfer.payload_ptr != nullptr);

    // Verifica que o snapshot da SPRAM permanece intacto após a sobrescrita da Scratchpad!
    // Offset: TTE0(8) + payload0(16) + TTE1(8) = 32
    uint32_t snap_spr[4]{};
    std::memcpy(snap_spr, xfer.payload_ptr + 32, 16u);
    CHECK_EQ(snap_spr[0], 0xCAFEBABEu);
    CHECK_EQ(snap_spr[3], 0x99AABBCCu);

    // 2) Teste de anel MFIFO (CH8 fromSPR -> wrap na borda do ring -> walk_dma_transfer com mfifo=true)
    ee.mfifo.d_rbor = 0x10000u;
    ee.mfifo.d_rbsr = 0x00FF0u; // Anel de 4096 bytes [0x10000 .. 0x10FFF]
    // Escreve 2 qwords no final do anel (0x10FF0 e wrap p/ 0x10000): Tag END (qwc=1) em 0x10FF0 + dado em 0x10000
    {
        uint64_t lo = make_dmatag_lo(1u, ps2::ee::DmaTagId::END, 0u);
        uint64_t hi = 0ULL;
        std::memcpy(ee.scratchpad.data() + 0x200u, &lo, 8u);
        std::memcpy(ee.scratchpad.data() + 0x208u, &hi, 8u);
        const uint32_t mfifo_data[4]{0xDEAD0001u, 0xDEAD0002u, 0xDEAD0003u, 0xDEAD0004u};
        std::memcpy(ee.scratchpad.data() + 0x210u, mfifo_data, 16u);
    }
    ps2::ee::DmaChannelRegs ch8{};
    ch8.sadr = 0x200u;
    ch8.madr = 0x10FF0u;
    ch8.qwc  = 2u;
    CHECK_EQ(static_cast<int>(ps2::ee::execute_from_spr_mfifo_write(ee, ch8)),
             static_cast<int>(ps2::ee::DmaWalkStatus::Ok));
    CHECK_EQ(ch8.madr, 0x10010u);

    ps2::ee::DmaChannelRegs ch1_mfifo{};
    ch1_mfifo.chcr = (1u << 2) | (1u << 8); // MOD=Chain, TTE=0, STR=1
    ch1_mfifo.tadr = 0x10FF0u;
    const auto mfifo_xfer = ps2::ee::walk_dma_transfer(ee, ps2::ee::DmaChannelId::VIF1, ch1_mfifo, arenas.current(), true);
    CHECK_EQ(static_cast<int>(mfifo_xfer.status), static_cast<int>(ps2::ee::DmaWalkStatus::Ok));
    CHECK_EQ(mfifo_xfer.payload_bytes, 16u);
    uint32_t out_mfifo[4]{};
    std::memcpy(out_mfifo, mfifo_xfer.payload_ptr, 16u);
    CHECK_EQ(out_mfifo[0], 0xDEAD0001u);
    CHECK_EQ(out_mfifo[3], 0xDEAD0004u);
    CHECK_EQ(ee.mfifo.d1_tadr.load(std::memory_order_acquire), 0x10010u);
}

void test_xgkick_reglist_image_and_vu1_worker_pool() {
    ps2::vu1::VU1Context ctx{};
    ctx.reset();

    // Testa GIFtag REGLIST (flg=1, nloop=1, nreg=2: RGBAQ=0x1, XYZ2=0x5)
    const uint64_t rl_lo = 1ULL | (1ULL << 15) | (1ULL << 58) | (2ULL << 60);
    const uint64_t rl_hi = 0x51ULL;
    uint64_t tag[2]{rl_lo, rl_hi};
    std::memcpy(&ctx.vu_mem[0], tag, 16u);
    uint64_t regs[2]{
        0x3F80000080112233ULL,                         // RGBA=0x80112233, Q=1.0f
        (uint64_t(1600u) << 0) | (uint64_t(3200u) << 16) | (uint64_t(777u) << 32)
    };
    std::memcpy(&ctx.vu_mem[1], regs, 16u);

    const auto pkt = ps2::vu1::parse_xgkick_stream(ctx, 0u);
    CHECK_EQ(pkt.flg, 1u);
    CHECK_EQ(pkt.vertices.size(), 1u);
    if (!pkt.vertices.empty()) {
        CHECK_EQ(pkt.vertices[0].rgba, 0x80112233u);
        CHECK_EQ(static_cast<int>(pkt.vertices[0].x), 100);
        CHECK_EQ(static_cast<int>(pkt.vertices[0].y), 200);
        CHECK_EQ(static_cast<int>(pkt.vertices[0].z), 777);
    }

    // Testa despacho multi-core no Vu1WorkerPool
    ps2::vu1::Vu1WorkerPool pool(2);
    std::atomic<bool> done{false};
    auto kernel = [](ps2::vu1::VU1Context& c) noexcept {
        c.store_shadow_ftoi4(5u, ps2::vu1::vu_ftoi4(_mm_setr_ps(123.75f, 456.25f, 999.5f, 1.0f)),
                             _mm_setr_ps(123.75f, 456.25f, 999.5f, 1.0f));
    };
    CHECK_TRUE(pool.try_dispatch(ps2::vu1::Vu1BatchJob{1u, kernel, &ctx, &done}));
    while (!done.load(std::memory_order_acquire)) {
        _mm_pause();
    }
    CHECK_TRUE(ctx.has_shadow(5u));
}

void test_gif_arbitrator_and_iop_async_service() {
    ps2::gif::GifArbitrator arb;
    // Enfileira máscara MSKPATH3=true, PATH 3, PATH 2 e PATH 1
    ps2::gif::GifSubmission m_on{};
    m_on.causal_seq_id  = 1;
    m_on.kind           = ps2::gif::GifEventKind::SetPath3Mask;
    m_on.path           = ps2::gif::GifPath::Path2;
    m_on.path3_mask_val = true;
    CHECK_TRUE(arb.submit_path2(m_on));

    ps2::gif::GifSubmission p3{};
    p3.causal_seq_id = 2; p3.path = ps2::gif::GifPath::Path3; p3.payload_tag = 0x33u; p3.eop = true;
    CHECK_TRUE(arb.submit_path3(p3));

    ps2::gif::GifSubmission p1{};
    p1.causal_seq_id = 3; p1.path = ps2::gif::GifPath::Path1; p1.payload_tag = 0x11u; p1.eop = true;
    CHECK_TRUE(arb.submit_path1(p1));

    const auto d1 = arb.drain_ready();
    CHECK_EQ(d1.size(), 1u);
    if (!d1.empty()) CHECK_EQ(d1[0].payload_tag, 0x11u);
    CHECK_EQ(arb.pending_path3_count(), 1u);

    arb.set_path3_masked(false);
    const auto d2 = arb.drain_ready();
    CHECK_EQ(d2.size(), 1u);
    if (!d2.empty()) CHECK_EQ(d2[0].payload_tag, 0x33u);

    // IOP Async Service + SPU2 AVX2 Mixer
    std::vector<uint8_t> rdram(64u * 1024u, 0u);
    ps2::iop::IopAsyncService iop;
    iop.start(rdram.data(), rdram.size());

    ps2::iop::SifRpcRequest req{};
    req.request_id   = 42u;
    req.service_id   = static_cast<uint32_t>(ps2::iop::SifServiceId::CdvdInit);
    req.ee_recv_addr = 0x100u;
    req.recv_size    = 4u;
    CHECK_TRUE(iop.submit_rpc(req));

    ps2::iop::SifRpcCompletion comp{};
    while (!iop.poll_completion(comp)) {
        _mm_pause();
    }
    CHECK_EQ(comp.request_id, 42u);
    CHECK_EQ(comp.status_code, 0);
    uint32_t recv_val = 0;
    std::memcpy(&recv_val, rdram.data() + 0x100u, 4u);
    CHECK_EQ(recv_val, 1u);

    const std::array<int16_t, 16> wave{1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                                       1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000};
    ps2::iop::Spu2Voice v{};
    v.active       = true;
    v.vol_l        = 0.5f;
    v.vol_r        = 0.25f;
    v.pcm_samples  = wave.data();
    v.sample_count = static_cast<uint32_t>(wave.size());
    iop.set_voice(0u, v);

    std::array<int16_t, 32> stereo{};
    iop.mix_spu2_stereo_frame(stereo.data(), 16u);
    CHECK_EQ(stereo[0], 500);
    CHECK_EQ(stereo[1], 250);
    iop.stop();
}

#if PS2_HAS_VULKAN_HEADERS
void test_vulkan_headless_compute_swizzle_and_rov_interlock() {
    ps2::gs_vk::VkGsRendererConfig cfg{};
    cfg.fb_width          = 64u;
    cfg.fb_height         = 64u;
    cfg.upscale_factor    = 1.0f;
    cfg.widescreen_aspect = 1.0f;
    cfg.enable_validation = true;
    cfg.headless          = true;

    ps2::gs_vk::VkGsRenderer renderer;
    CHECK_TRUE(renderer.init(cfg));
    if (!renderer.is_initialized()) {
        std::cerr << "[VulkanSmoke] Renderer init failed.\n";
        return;
    }

    // 1) Teste GPU Compute: gs_swizzle_upload.comp + gs_unswizzle_clut.comp (PSMT8 128x64 + CLUT CSM1 16x16)
    auto expected_palette = [](uint8_t idx) -> uint32_t {
        return 0x80000000u | (uint32_t(idx) * 197u) |
               ((uint32_t(255u - idx) & 0xFFu) << 8) |
               (uint32_t(idx ^ 0x5Au) << 16);
    };
    auto csm1_swz = [](uint8_t idx) -> uint8_t {
        const uint8_t bank = idx & 0x18u;
        return (bank == 0x08u || bank == 0x10u) ? static_cast<uint8_t>(idx ^ 0x18u) : idx;
    };

    std::vector<uint32_t> clut_src(256u, 0u);
    for (uint32_t logical = 0; logical < 256u; ++logical) {
        const uint8_t pos = csm1_swz(static_cast<uint8_t>(logical));
        clut_src[pos] = expected_palette(static_cast<uint8_t>(logical));
    }
    CHECK_TRUE(renderer.upload_vram_swizzled(512u, 1u, 0x00u, 0u, 0u, 16u, 16u,
                                             clut_src.data(), clut_src.size() * sizeof(uint32_t)));

    std::vector<uint8_t> tex_src(128u * 64u, 0u);
    for (uint32_t y = 0; y < 64u; ++y) {
        for (uint32_t x = 0; x < 128u; ++x) {
            tex_src[y * 128u + x] = static_cast<uint8_t>((x * 3u + y * 17u) & 0xFFu);
        }
    }
    CHECK_TRUE(renderer.upload_vram_swizzled(64u, 2u, 0x13u, 0u, 0u, 128u, 64u,
                                             tex_src.data(), tex_src.size()));

    std::vector<uint32_t> decoded_rgba;
    CHECK_TRUE(renderer.unswizzle_vram_to_rgba8(64u, 2u, 0x13u, 512u, 0x00u, 0u, 0u, 0u, 128u, 64u, decoded_rgba));
    CHECK_EQ(decoded_rgba.size(), 128u * 64u);
    if (decoded_rgba.size() == 128u * 64u) {
        int mismatches = 0;
        for (uint32_t y = 0; y < 64u; ++y) {
            for (uint32_t x = 0; x < 128u; ++x) {
                const uint8_t idx = tex_src[y * 128u + x];
                if (decoded_rgba[y * 128u + x] != expected_palette(idx)) {
                    ++mismatches;
                }
            }
        }
        CHECK_EQ(mismatches, 0);
    }

    // 2) Teste GPU Graphics ROV Interlock (VK_EXT_fragment_shader_interlock):
    //    Compara readback direto da GPU contra os resultados exatos do oráculo de ps2_phase5_tests.cpp!
    if (renderer.supports_fragment_interlock()) {
        auto make_v = [](float x, float y, float z, uint32_t rgba) -> ps2::gs_vk::GsVertexHighRes {
            return ps2::gs_vk::GsVertexHighRes{{x, y}, z, 1.0f, {0.0f, 0.0f}, rgba, 0xFFu};
        };

        // Cenário A: Sequência de 4 passadas sobrepostas no mesmo pixel (FBA -> DATE -> AFAIL=ZB_ONLY -> ZTST=GEQUAL)
        CHECK_TRUE(renderer.clear_targets(0x00000000u, 100u));
        renderer.begin_batch();

        ps2::gs_vk::GsContextRegs p1{};
        p1.fba_enabled = true;
        renderer.submit_sprite(p1, make_v(0.0f, 0.0f, 500.0f, 0x00282828u),
                               make_v(64.0f, 64.0f, 500.0f, 0x00282828u), 0.0f, 0.0f);

        ps2::gs_vk::GsContextRegs p2{};
        p2.date_enabled = true;
        p2.datm         = 0;
        renderer.submit_sprite(p2, make_v(0.0f, 0.0f, 9999.0f, 0x800000FFu),
                               make_v(64.0f, 64.0f, 9999.0f, 0x800000FFu), 0.0f, 0.0f);

        ps2::gs_vk::GsContextRegs p3{};
        p3.date_enabled = true;
        p3.datm         = 1;
        p3.ate_enabled  = true;
        p3.atst         = 0; // NEVER
        p3.afail        = 2; // ZB_ONLY
        renderer.submit_sprite(p3, make_v(0.0f, 0.0f, 2000.0f, 0x80FFFFFFu),
                               make_v(64.0f, 64.0f, 2000.0f, 0x80FFFFFFu), 0.0f, 0.0f);

        ps2::gs_vk::GsContextRegs p4{};
        p4.fba_enabled = true; // Mantém no pipeline Interlock na mesma passada ordenada
        p4.ztst        = 2;    // GEQUAL (1500 < 2000 -> deve ser bloqueado pelo Z=2000 de p3!)
        renderer.submit_sprite(p4, make_v(0.0f, 0.0f, 1500.0f, 0x8000FF00u),
                               make_v(64.0f, 64.0f, 1500.0f, 0x8000FF00u), 0.0f, 0.0f);

        CHECK_TRUE(renderer.flush_and_wait());
        std::vector<uint32_t> col_a, dep_a;
        CHECK_TRUE(renderer.readback_targets(col_a, dep_a));
        if (!col_a.empty()) {
            const std::size_t center = 32u * 64u + 32u;
            CHECK_EQ(col_a[center], 0x80282828u); // RGB={40,40,40}, A=0x80
            CHECK_EQ(dep_a[center], 2000u);       // Z gravado por AFAIL=ZB_ONLY
        }

        // Cenário B: Blending overbright com COLCLAMP=0 (Wrapping modular 8-bit: R=3, G=196)
        // Cd = {100, 100, 50, 0x80}, Cs = {180, 20, 90, 0xFF}
        CHECK_TRUE(renderer.clear_targets(0x80326464u, 10u));
        renderer.begin_batch();
        ps2::gs_vk::GsContextRegs wrap{};
        wrap.abe_enabled      = true;
        wrap.colclamp_enabled = false;
        wrap.alpha_a = 0; wrap.alpha_b = 1; wrap.alpha_c = 0; wrap.alpha_d = 1;
        renderer.submit_sprite(wrap, make_v(0.0f, 0.0f, 20.0f, 0xFF5A14B4u),
                               make_v(64.0f, 64.0f, 20.0f, 0xFF5A14B4u), 0.0f, 0.0f);
        CHECK_TRUE(renderer.flush_and_wait());
        std::vector<uint32_t> col_b, dep_b;
        CHECK_TRUE(renderer.readback_targets(col_b, dep_b));
        if (!col_b.empty()) {
            const uint32_t px = col_b[32u * 64u + 32u];
            CHECK_EQ(px & 0xFFu, 3u);
            CHECK_EQ((px >> 8) & 0xFFu, 196u);
        }

        // Cenário C: FBMSK sub-canal (0xFF0F0F0F) preservando Alpha e nibbles baixos
        CHECK_TRUE(renderer.clear_targets(0xCC152A3Fu, 100u));
        renderer.begin_batch();
        ps2::gs_vk::GsContextRegs mask_r{};
        mask_r.fb_mask = 0xFF0F0F0Fu;
        // Cs = {R=0xE0, G=0xD0, B=0xB0, A=0x11} -> 0x11B0D0E0
        renderer.submit_sprite(mask_r, make_v(0.0f, 0.0f, 200.0f, 0x11B0D0E0u),
                               make_v(64.0f, 64.0f, 200.0f, 0x11B0D0E0u), 0.0f, 0.0f);
        CHECK_TRUE(renderer.flush_and_wait());
        std::vector<uint32_t> col_c, dep_c;
        CHECK_TRUE(renderer.readback_targets(col_c, dep_c));
        if (!col_c.empty()) {
            CHECK_EQ(col_c[32u * 64u + 32u], 0xCCB5DAEFu);
        }

        // Cenário D: PSMT4 (128x64) + CLUT PSMCT16 com tbp0/cbp NÃO alinhados em página (carry de bloco!)
        {
            std::vector<uint16_t> clut16(16u * 2u, 0u);
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint16_t r5 = static_cast<uint16_t>((i * 2u) & 0x1Fu);
                const uint16_t g5 = static_cast<uint16_t>((31u - i) & 0x1Fu);
                const uint16_t b5 = static_cast<uint16_t>((i + 7u) & 0x1Fu);
                const uint16_t a1 = static_cast<uint16_t>(i & 1u);
                const uint32_t cx = i & 7u;
                const uint32_t cy = (i >> 3) & 1u;
                clut16[cy * 16u + cx] = static_cast<uint16_t>(r5 | (g5 << 5) | (b5 << 10) | (a1 << 15));
            }
            CHECK_TRUE(renderer.upload_vram_swizzled(0x0123u, 1u, 0x02u, 0u, 0u, 16u, 2u,
                                                     clut16.data(), clut16.size() * sizeof(uint16_t)));

            std::vector<uint8_t> tex4((128u * 64u) / 2u, 0u);
            for (uint32_t y = 0; y < 64u; ++y) {
                for (uint32_t x = 0; x < 128u; x += 2u) {
                    const uint8_t n0 = static_cast<uint8_t>((x + y * 3u) & 0xFu);
                    const uint8_t n1 = static_cast<uint8_t>((x + 1u + y * 3u) & 0xFu);
                    tex4[(y * 128u + x) >> 1] = static_cast<uint8_t>(n0 | (n1 << 4));
                }
            }
            CHECK_TRUE(renderer.upload_vram_swizzled(0x0045u, 2u, 0x14u, 0u, 0u, 128u, 64u,
                                                     tex4.data(), tex4.size()));

            std::vector<uint32_t> dec4;
            const uint32_t texa = 0x40u | (0x80u << 8); // TA0=0x40, TA1=0x80, AEM=0
            CHECK_TRUE(renderer.unswizzle_vram_to_rgba8(0x0045u, 2u, 0x14u, 0x0123u, 0x02u, 0u, 0u,
                                                        texa, 128u, 64u, dec4));
            CHECK_EQ(dec4.size(), 128u * 64u);
            uint32_t mismatches4 = 0;
            for (uint32_t y = 0; y < 64u && dec4.size() == 128u * 64u; ++y) {
                for (uint32_t x = 0; x < 128u; ++x) {
                    const uint32_t idx = (x + y * 3u) & 0xFu;
                    const uint32_t r8  = ((idx * 2u) & 0x1Fu) << 3;
                    const uint32_t g8  = ((31u - idx) & 0x1Fu) << 3;
                    const uint32_t b8  = ((idx + 7u) & 0x1Fu) << 3;
                    const uint32_t a8  = (idx & 1u) ? 0x80u : 0x40u;
                    const uint32_t exp = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);
                    if (dec4[y * 128u + x] != exp) ++mismatches4;
                }
            }
            CHECK_EQ(mismatches4, 0u);
        }

        // Cenário E: Sincronia de Z-Buffer Fast-Path <-> Interlock-Path (ROV) + SCISSOR
        {
            CHECK_TRUE(renderer.clear_targets(0x00000000u, 0u));
            renderer.begin_batch();

            // 1) Fast-Path (Z=5000, verde): deve gravar cor + u_DepthZB=5000
            ps2::gs_vk::GsContextRegs fp1{};
            renderer.submit_sprite(fp1, make_v(0.0f, 0.0f, 5000.0f, 0x4000AA00u),
                                   make_v(64.0f, 64.0f, 5000.0f, 0x4000AA00u), 0.0f, 0.0f);

            // 2) ROV (Z=3000 < 5000, vermelho, FBA=1): deve ser bloqueado pelo Z=5000 do Fast-Path!
            ps2::gs_vk::GsContextRegs rov1{};
            rov1.fba_enabled = true;
            renderer.submit_sprite(rov1, make_v(0.0f, 0.0f, 3000.0f, 0x400000FFu),
                                   make_v(64.0f, 64.0f, 3000.0f, 0x400000FFu), 0.0f, 0.0f);

            // 3) ROV (Z=8000 >= 5000, azul, FBA=1): deve vencer -> cor=0xC0FF0000, Z=8000
            renderer.submit_sprite(rov1, make_v(0.0f, 0.0f, 8000.0f, 0x40FF0000u),
                                   make_v(64.0f, 64.0f, 8000.0f, 0x40FF0000u), 0.0f, 0.0f);

            // 4) Fast-Path (Z=6000 < 8000, amarelo): deve ser bloqueado pelo Z=8000 do ROV!
            renderer.submit_sprite(fp1, make_v(0.0f, 0.0f, 6000.0f, 0x4000FFFFu),
                                   make_v(64.0f, 64.0f, 6000.0f, 0x4000FFFFu), 0.0f, 0.0f);

            // 5) Fast-Path (Z=9000, ciano) com SCISSOR na metade esquerda (x=0..31)
            ps2::gs_vk::GsContextRegs fp_sc{};
            fp_sc.clamp_region[2] = 0u | (31u << 16);
            fp_sc.clamp_region[3] = 0u | (63u << 16);
            renderer.submit_sprite(fp_sc, make_v(0.0f, 0.0f, 9000.0f, 0x40FFFF00u),
                                   make_v(64.0f, 64.0f, 9000.0f, 0x40FFFF00u), 0.0f, 0.0f);

            CHECK_TRUE(renderer.flush_and_wait());
            std::vector<uint32_t> col_e, dep_e;
            CHECK_TRUE(renderer.readback_targets(col_e, dep_e));
            if (!col_e.empty()) {
                const std::size_t left_px  = 32u * 64u + 16u;
                const std::size_t right_px = 32u * 64u + 48u;
                CHECK_EQ(col_e[left_px],  0x40FFFF00u); // Dentro do scissor: ciano (Z=9000)
                CHECK_EQ(dep_e[left_px],  9000u);
                CHECK_EQ(col_e[right_px], 0xC0FF0000u); // Fora do scissor: azul+FBA do ROV (Z=8000)
                CHECK_EQ(dep_e[right_px], 8000u);
            }
        }

        // Cenário F: VramBlockTracker REGION_CLAMP (Busin 0: fbp=64, tbp0=0x3000 1024x1024 clamped 512x448)
        {
            ps2::gs::VramBlockTracker trk;
            const auto rt_range  = ps2::gs::VramBlockTracker::compute_surface_range(64u * 32u, 8u, 0x00u, 512u, 448u);
            const auto tex_clamp = ps2::gs::VramBlockTracker::compute_surface_range(0x3000u, 8u, 0x00u, 1024u, 1024u, 511u, 447u);
            trk.record_draw({}, {}, rt_range);
            CHECK_TRUE(!trk.check_draw_hazard(tex_clamp, {}, rt_range));
        }

        // Cenário G: Etapa 5.1 Fast-Path Hardware ROP (Dual-Source Blend + D32_SFLOAT <-> R32_UINT Z-sync + FBMSK)
        if (renderer.supports_dual_src_blend()) {
            const uint64_t fast_before = renderer.telemetry().fast_rop_draws;
            const uint64_t trans_before = renderer.telemetry().fast_rov_transitions;
            CHECK_TRUE(renderer.clear_targets(0x00000000u, 0u));
            renderer.begin_batch();

            // 1) Fast-Path opaco (Z=12345678 < 2^24, bit-exact em D32_SFLOAT exp2(-24), FBA=1)
            ps2::gs_vk::GsContextRegs base{};
            base.fba_enabled = true;
            renderer.submit_sprite(base, make_v(0.0f, 0.0f, 12345678.0f, 0x20646464u),
                                   make_v(64.0f, 64.0f, 12345678.0f, 0x20646464u), 0.0f, 0.0f);

            // 2) Fast-Path Dual-Source Alpha padrao (A=0,B=1,C=As=0x40,D=1) com FBMSK=0xFF000000 (preserva alpha 0xA0)
            //    Cs=200, Cd=100, C=64 -> 150
            ps2::gs_vk::GsContextRegs alpha_std{};
            alpha_std.abe_enabled = true;
            alpha_std.alpha_a = 0; alpha_std.alpha_b = 1; alpha_std.alpha_c = 0; alpha_std.alpha_d = 1;
            alpha_std.fb_mask = 0xFF000000u;
            alpha_std.zmsk = true;
            renderer.submit_sprite(alpha_std, make_v(0.0f, 0.0f, 12345678.0f, 0x40C8C8C8u),
                                   make_v(64.0f, 64.0f, 12345678.0f, 0x40C8C8C8u), 0.0f, 0.0f);

            // 3) Fast-Path Aditivo com C=0xFF (overbright 1.992x): Cs=100, C=255 -> (25500>>7)=199; 150+199=349->255
            ps2::gs_vk::GsContextRegs add_ob{};
            add_ob.abe_enabled = true;
            add_ob.alpha_a = 0; add_ob.alpha_b = 2; add_ob.alpha_c = 2; add_ob.alpha_d = 1; add_ob.alpha_fix = 0xFFu;
            add_ob.fb_mask = 0xFF000000u;
            add_ob.zmsk = true;
            renderer.submit_sprite(add_ob, make_v(0.0f, 0.0f, 12345678.0f, 0x80000064u),
                                   make_v(64.0f, 64.0f, 12345678.0f, 0x80000064u), 0.0f, 0.0f);

            // 4) Fast-Path Subtrativo com C=0xFF: Cs=50, (-12750>>7)=-100; G=150-100=50
            ps2::gs_vk::GsContextRegs sub_ob{};
            sub_ob.abe_enabled = true;
            sub_ob.alpha_a = 2; sub_ob.alpha_b = 0; sub_ob.alpha_c = 2; sub_ob.alpha_d = 1; sub_ob.alpha_fix = 0xFFu;
            sub_ob.fb_mask = 0xFF000000u;
            sub_ob.zmsk = true;
            renderer.submit_sprite(sub_ob, make_v(0.0f, 0.0f, 12345678.0f, 0x80003200u),
                                   make_v(64.0f, 64.0f, 12345678.0f, 0x80003200u), 0.0f, 0.0f);

            // 5) Transicao real Fast->ROV (DATE=1, DATM=1): testa Z=12345677 (1 unidade menor -> rejeitado!)
            ps2::gs_vk::GsContextRegs rov_date{};
            rov_date.date_enabled = true;
            rov_date.datm = 1;
            renderer.submit_sprite(rov_date, make_v(0.0f, 0.0f, 12345677.0f, 0x80FFFFFFu),
                                   make_v(64.0f, 64.0f, 12345677.0f, 0x80FFFFFFu), 0.0f, 0.0f);

            // 6) ROV AFAIL=ZB_ONLY grava Z=15000000 sem alterar cor
            ps2::gs_vk::GsContextRegs rov_zb{};
            rov_zb.ate_enabled = true;
            rov_zb.atst = 0; // NEVER
            rov_zb.afail = 2; // ZB_ONLY
            renderer.submit_sprite(rov_zb, make_v(0.0f, 0.0f, 15000000.0f, 0x80FFFFFFu),
                                   make_v(64.0f, 64.0f, 15000000.0f, 0x80FFFFFFu), 0.0f, 0.0f);

            // 7) Transicao real ROV->Fast: Z=14999999 (< 15000000 -> bloqueado pelo Z restaurado de R32->D32!)
            renderer.submit_sprite(base, make_v(0.0f, 0.0f, 14999999.0f, 0x80112233u),
                                   make_v(64.0f, 64.0f, 14999999.0f, 0x80112233u), 0.0f, 0.0f);

            CHECK_TRUE(renderer.flush_and_wait());
            std::vector<uint32_t> col_g, dep_g;
            CHECK_TRUE(renderer.readback_targets(col_g, dep_g));
            if (!col_g.empty()) {
                const uint32_t px = col_g[32u * 64u + 32u];
                CHECK_EQ(px & 0xFFu, 255u);        // R: 150 + 199 clamped
                CHECK_EQ((px >> 8) & 0xFFu, 50u);  // G: 150 - 100 exact
                CHECK_EQ((px >> 16) & 0xFFu, 150u);// B: 150
                CHECK_EQ((px >> 24) & 0xFFu, 0xA0u);// A: 0x20 | 0x80 (preservado por FBMSK)
                CHECK_EQ(dep_g[32u * 64u + 32u], 15000000u);
            }
            CHECK_TRUE(renderer.telemetry().fast_rop_draws > fast_before);
            CHECK_TRUE(renderer.telemetry().fast_rov_transitions >= trans_before + 2u);

            // Regressao /analise 5.1: limites de can_use_hardware_rop_fast_path, 2 flushes Fast-Path, toggle e flat v0.a != v2.a
            {
                using namespace ps2::gs_vk;
                FastRopKey k{};
                GsContextRegs r{};
                CHECK_TRUE(can_use_hardware_rop_fast_path(r, 0x31u, true, false, k) && k.early_z == 1u);
                CHECK_TRUE(can_use_hardware_rop_fast_path(r, 0x32u, true, false, k));
                CHECK_TRUE(can_use_hardware_rop_fast_path(r, 0x3Au, true, false, k));
                CHECK_TRUE(!can_use_hardware_rop_fast_path(r, 0x30u, true, false, k)); // PSMZ32 -> ROV
                r.fb_mask = 0x00FFFFFFu; CHECK_TRUE(can_use_hardware_rop_fast_path(r, 0x31u, true, false, k) && k.write_mask == 2u);
                r.fb_mask = 0xFFFFFFFFu; CHECK_TRUE(can_use_hardware_rop_fast_path(r, 0x31u, true, false, k) && k.write_mask == 3u);
                r.fb_mask = 0x00808080u; CHECK_TRUE(!can_use_hardware_rop_fast_path(r, 0x31u, true, false, k));
                r.fb_mask = 0u;
                r.abe_enabled = true; r.alpha_a = 0; r.alpha_b = 1; r.alpha_c = 1; r.alpha_d = 1;
                CHECK_TRUE(!can_use_hardware_rop_fast_path(r, 0x31u, true, true, k)); // Ad -> ROV
                r.alpha_c = 2; r.alpha_fix = 0x81u;
                CHECK_TRUE(!can_use_hardware_rop_fast_path(r, 0x31u, true, true, k)); // FIX > 0x80 -> ROV
                r.alpha_fix = 0x80u;
                CHECK_TRUE(can_use_hardware_rop_fast_path(r, 0x31u, true, false, k));
                r.alpha_c = 0; r.ate_enabled = true; r.atst = 3; r.aref = 0x80u; r.afail = 0; // LEQUAL 0x80 caps As
                CHECK_TRUE(can_use_hardware_rop_fast_path(r, 0x31u, true, false, k) && k.early_z == 0u);
                r.afail = 1; // FB_ONLY -> ROV
                CHECK_TRUE(!can_use_hardware_rop_fast_path(r, 0x31u, true, true, k));

                // 2 flushes Fast-Path consecutivos no mesmo color/depth (sem mudanca de layout)
                CHECK_TRUE(renderer.clear_targets(0x80000000u, 0u));
                renderer.begin_batch();
                GsContextRegs op{};
                renderer.submit_sprite(op, make_v(0, 0, 100, 0x80102030u), make_v(64, 64, 100, 0x80102030u), 0, 0);
                CHECK_TRUE(renderer.flush_and_wait());
                renderer.begin_batch();
                renderer.submit_sprite(op, make_v(0, 0, 200, 0x80405060u), make_v(64, 64, 200, 0x80405060u), 0, 0);
                CHECK_TRUE(renderer.flush_and_wait());

                // Triangulo flat com v0.a=0xFF != v2.a=0x40 deve ir para ROV (provoking vertex Vulkan = v0)
                const uint64_t rov_before = renderer.telemetry().rov_fallback_draws;
                GsContextRegs flat_ab{};
                flat_ab.iip = false; flat_ab.abe_enabled = true;
                flat_ab.alpha_a = 0; flat_ab.alpha_b = 1; flat_ab.alpha_c = 0; flat_ab.alpha_d = 1;
                renderer.begin_batch();
                renderer.submit_triangle(flat_ab, make_v(0, 0, 300, 0xFF808080u),
                                         make_v(64, 0, 300, 0x40808080u), make_v(0, 64, 300, 0x40808080u), 0, 0);
                CHECK_TRUE(renderer.flush_and_wait());
                CHECK_TRUE(renderer.telemetry().rov_fallback_draws > rov_before);

                // Toggle PS2X_GS_FAST_ROP=0 forca ROV mesmo em opaco
                const uint64_t f_b = renderer.telemetry().fast_rop_draws;
                const uint64_t r_b = renderer.telemetry().rov_fallback_draws;
                renderer.set_fast_rop_enabled(false);
                renderer.begin_batch();
                renderer.submit_sprite(op, make_v(0, 0, 400, 0x80111111u), make_v(64, 64, 400, 0x80111111u), 0, 0);
                CHECK_TRUE(renderer.flush_and_wait());
                renderer.set_fast_rop_enabled(true);
                CHECK_EQ(renderer.telemetry().fast_rop_draws, f_b);
                CHECK_TRUE(renderer.telemetry().rov_fallback_draws > r_b);
            }
        }

        // Cenário H: Etapa 5.2 Command Tape + Pre-Batching Compute + Versionamento de CLUT no mesmo CBP
        {
            renderer.reset_hd_caches();
            CHECK_TRUE(renderer.select_framebuffer(64u * 32u, 1u, 0x00u, 0u, 64u, 64u, 0x31u));
            CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));

            // Textura PSMT8 16x16 cheia de indice 0 em tbp0=0x1000
            std::vector<uint8_t> idx_tex(16u * 16u, 0u);
            CHECK_TRUE(renderer.upload_vram_swizzled(0x1000u, 2u, 0x13u, 0u, 0u, 16u, 16u, idx_tex.data(), idx_tex.size()));

            // CLUT v1 em cbp=0x2000 (vermelho 0x800000FF)
            std::vector<uint32_t> clut1(256u, 0x800000FFu);
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2000u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut1.data(), clut1.size() * 4u));
            bool is_rtt = false;
            const uint32_t slot1 = renderer.resolve_texture(0x1000u, 2u, 0x13u, 0x2000u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt);
            CHECK_TRUE(!is_rtt && slot1 != 0u);

            ps2::gs_vk::GsContextRegs tr{};
            tr.tme = true; tr.tfx = 1; // DECAL
            renderer.submit_sprite(tr, make_v(0, 0, 100, 0x80808080u), make_v(32, 64, 100, 0x80808080u), 0, 0, slot1, 0, 0, 16, 16);

            // Upload em pagina disjunta (0x2800) NAO deve invalidar slot1!
            const uint64_t hits_before = renderer.telemetry().tex_cache_hits;
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2800u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut1.data(), clut1.size() * 4u));
            const uint32_t slot1_again = renderer.resolve_texture(0x1000u, 2u, 0x13u, 0x2000u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt);
            CHECK_EQ(slot1_again, slot1);
            CHECK_TRUE(renderer.telemetry().tex_cache_hits > hits_before);

            // Sobrescreve CLUT v2 no MESMO cbp=0x2000 (verde 0x8000FF00) mid-frame -> deve versionar para slot2 != slot1 em 1 unico RP!
            std::vector<uint32_t> clut2(256u, 0x8000FF00u);
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2000u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut2.data(), clut2.size() * 4u));
            const uint32_t slot2 = renderer.resolve_texture(0x1000u, 2u, 0x13u, 0x2000u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt);
            CHECK_TRUE(slot2 != 0u && slot2 != slot1);
            renderer.submit_sprite(tr, make_v(32, 0, 100, 0x80808080u), make_v(64, 64, 100, 0x80808080u), 0, 0, slot2, 0, 0, 16, 16);

            VkImage p_img = VK_NULL_HANDLE;
            VkImageView p_view = VK_NULL_HANDLE;
            uint32_t pw = 0u, ph = 0u;
            CHECK_TRUE(renderer.prepare_present_frame(64u * 32u, 1u, 0x00u, 64u, 64u, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_segments, 1u);
            CHECK_EQ(renderer.telemetry().frame_render_passes, 1u);

            // Quadro 2: upload pre-draw logo apos prepare_present_frame (slot.recording == false) deve ir ao preamble unico
            std::vector<uint32_t> clut3(256u, 0x80FF0000u);
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2000u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut3.data(), clut3.size() * 4u));
            CHECK_TRUE(renderer.select_framebuffer(64u * 32u, 1u, 0x00u, 0u, 64u, 64u, 0x31u));
            const uint32_t slot3 = renderer.resolve_texture(0x1000u, 2u, 0x13u, 0x2000u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt);
            CHECK_TRUE(slot3 != 0u);
            renderer.submit_sprite(tr, make_v(0, 0, 100, 0x80808080u), make_v(64, 64, 100, 0x80808080u), 0, 0, slot3, 0, 0, 16, 16);
            CHECK_TRUE(renderer.prepare_present_frame(64u * 32u, 1u, 0x00u, 64u, 64u, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_segments, 1u);
            CHECK_EQ(renderer.telemetry().frame_render_passes, 1u);
            renderer.wait_idle();

            // Readback real nos alvos padrao: confirma que slot1 saiu vermelho (clut1) e slot2 verde (clut2) no mesmo segmento
            renderer.reset_hd_caches();
            CHECK_TRUE(renderer.clear_targets(0x80000000u, 0u));
            renderer.begin_batch();
            CHECK_TRUE(renderer.upload_vram_swizzled(0x1000u, 2u, 0x13u, 0u, 0u, 16u, 16u, idx_tex.data(), idx_tex.size()));
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2000u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut1.data(), clut1.size() * 4u));
            const uint32_t r_slot1 = renderer.resolve_texture(0x1000u, 2u, 0x13u, 0x2000u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt);
            renderer.submit_sprite(tr, make_v(0, 0, 100, 0x80808080u), make_v(32, 64, 100, 0x80808080u), 0, 0, r_slot1, 0, 0, 16, 16);
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2000u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut2.data(), clut2.size() * 4u));
            const uint32_t r_slot2 = renderer.resolve_texture(0x1000u, 2u, 0x13u, 0x2000u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt);
            CHECK_TRUE(r_slot2 != 0u && r_slot2 != r_slot1);
            renderer.submit_sprite(tr, make_v(32, 0, 100, 0x80808080u), make_v(64, 64, 100, 0x80808080u), 0, 0, r_slot2, 0, 0, 16, 16);
            const uint64_t seg_before = renderer.telemetry().frame_segments;
            const uint64_t rp_before  = renderer.telemetry().frame_render_passes;
            CHECK_TRUE(renderer.flush_and_wait());
            CHECK_EQ(renderer.telemetry().frame_segments - seg_before, 1u);
            CHECK_EQ(renderer.telemetry().frame_render_passes - rp_before, 1u);
            std::vector<uint32_t> col_h, dep_h;
            CHECK_TRUE(renderer.readback_targets(col_h, dep_h));
            CHECK_EQ(col_h[32u * 64u + 16u], 0x800000FFu);
            CHECK_EQ(col_h[32u * 64u + 48u], 0x8000FF00u);
        }

        // Cenário I: Etapa 5.3 download_vram_raw + copy_vram_local_to_local linear page-stream (com wrap 511 -> 0)
        {
            renderer.wait_idle();
            renderer.reset_hd_caches();
            std::vector<uint8_t> zeros(4u * 1024u * 1024u, 0u);
            CHECK_TRUE(renderer.upload_vram_raw(zeros.data(), zeros.size()));

            std::vector<uint32_t> src_px(64u * 64u);
            for (uint32_t i = 0u; i < 64u * 64u; ++i) src_px[i] = 0x80000000u | (i * 0x010101u & 0x00FFFFFFu);
            // Upload 2 paginas PSMCT32 (64x64, dbw=1) começando na pagina 511 (wrap para pagina 0)
            CHECK_TRUE(renderer.upload_vram_swizzled(511u * 32u, 1u, 0x00u, 0u, 0u, 64u, 64u, src_px.data(), src_px.size() * 4u));
            // Copia linear page-stream de (511, 0) para (2, 3) no mesmo segmento
            CHECK_TRUE(renderer.copy_vram_local_to_local(511u * 32u, 1u, 0x00u, 0u, 0u, 2u * 32u, 1u, 0x00u, 0u, 0u, 64u, 64u));

            std::vector<uint8_t> rb(4u * 1024u * 1024u, 0x5Au);
            CHECK_TRUE(renderer.download_vram_raw(rb.data(), rb.size()));
            CHECK_TRUE(std::memcmp(rb.data() + 2u * 8192u, rb.data() + 511u * 8192u, 8192u) == 0);
            CHECK_TRUE(std::memcmp(rb.data() + 3u * 8192u, rb.data() + 0u * 8192u, 8192u) == 0);
            CHECK_TRUE(std::memcmp(rb.data() + 4u * 8192u, zeros.data(), 8192u) == 0);

            std::vector<uint32_t> dec_dst;
            CHECK_TRUE(renderer.unswizzle_vram_to_rgba8(2u * 32u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 64u, 64u, dec_dst));
            CHECK_EQ(dec_dst.size(), 64u * 64u);
            CHECK_EQ(dec_dst[0], src_px[0]);
            CHECK_EQ(dec_dst[32u * 64u + 17u], src_px[32u * 64u + 17u]);
            CHECK_EQ(dec_dst[63u * 64u + 63u], src_px[63u * 64u + 63u]);

            // upload_vram_pages atualiza apenas pagina 5 sem corromper pagina 2 nem invalidar textura disjunta
            bool is_rtt_i = false;
            (void)renderer.resolve_texture(2u * 32u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 64u, 32u, is_rtt_i);
            const uint64_t hits_i = renderer.telemetry().tex_cache_hits;
            std::vector<uint8_t> staged(4u * 1024u * 1024u, 0xAAu);
            std::memset(staged.data() + 5u * 8192u, 0x3Cu, 8192u);
            ps2::gs_vk::VkGsRenderer::PageMask pm5{};
            pm5.set(5u);
            CHECK_TRUE(renderer.upload_vram_pages(staged.data(), staged.size(), pm5));
            (void)renderer.resolve_texture(2u * 32u, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, 64u, 32u, is_rtt_i);
            CHECK_TRUE(renderer.telemetry().tex_cache_hits > hits_i);
            std::vector<uint8_t> rb2(4u * 1024u * 1024u, 0u);
            CHECK_TRUE(renderer.download_vram_raw(rb2.data(), rb2.size()));
            CHECK_EQ(rb2[5u * 8192u], 0x3Cu);
            CHECK_TRUE(std::memcmp(rb2.data() + 2u * 8192u, rb.data() + 2u * 8192u, 8192u) == 0);
        }

        // Cenário J: Etapa 6.1 RTT != active_fb (1024 quads -> 0 copies, 1 RP) + Self-RTT disjunto (1024 quads -> 1 copy, 1 RP) + overlap regional
        {
            renderer.wait_idle();
            renderer.reset_hd_caches();

            constexpr uint32_t kBgFbp = 64u * 32u;
            constexpr uint32_t kUiFbp = 128u * 32u;
            constexpr uint32_t kW = 64u, kH = 64u;
            CHECK_TRUE(renderer.select_framebuffer(kBgFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            CHECK_TRUE(renderer.clear_active_framebuffer(0x80204060u));

            // 1) 1024 quads no kUiFbp amostrando kBgFbp (RT != active_fb): deve reutilizar 1 PrepareRtt (0 self_rtt_cp, 1 RP)
            CHECK_TRUE(renderer.select_framebuffer(kUiFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));
            ps2::gs_vk::GsContextRegs rtt_r{};
            rtt_r.tme = true; rtt_r.tfx = 1; // DECAL
            auto make_uv = [](float x, float y, float u, float v, uint32_t rgba) {
                ps2::gs_vk::GsVertexHighRes vert{};
                vert.pos_xy[0] = x; vert.pos_xy[1] = y; vert.pos_z = 100.0f; vert.q = 1.0f;
                vert.st[0] = u; vert.st[1] = v; vert.rgba = rgba; vert.fog_flags = 0x200u; // UseUV
                return vert;
            };
            bool is_rtt = false;
            for (uint32_t i = 0u; i < 1024u; ++i) {
                const uint32_t slot = renderer.resolve_texture(kBgFbp, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW, kH, is_rtt);
                CHECK_TRUE(is_rtt && slot != 0u);
                const float x = static_cast<float>((i & 31u) * 2u);
                const float y = static_cast<float>((i >> 5u) * 2u);
                renderer.submit_sprite(rtt_r, make_uv(x, y, x, y, 0x80808080u),
                                       make_uv(x + 2.0f, y + 2.0f, x + 2.0f, y + 2.0f, 0x80808080u),
                                       0.0f, 0.0f, slot, 0u, 0u, kW, kH);
            }
            VkImage p_img = VK_NULL_HANDLE; VkImageView p_view = VK_NULL_HANDLE; uint32_t pw = 0u, ph = 0u;
            CHECK_TRUE(renderer.prepare_present_frame(kUiFbp, 1u, 0x00u, kW, kH, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_self_rtt_copies, 0u);
            CHECK_EQ(renderer.telemetry().frame_hd_copies, 0u);
            CHECK_EQ(renderer.telemetry().frame_render_passes, 1u);

            // 2) 1024 quads Self-RTT disjuntos em kUiFbp (grade 32x32 de 2x2): exatamente 1 snapshot e 1 RP!
            CHECK_TRUE(renderer.select_framebuffer(kUiFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            for (uint32_t i = 0u; i < 1024u; ++i) {
                const uint32_t slot = renderer.resolve_texture(kUiFbp, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW, kH, is_rtt);
                CHECK_TRUE(is_rtt && slot != 0u);
                const float x = static_cast<float>((i & 31u) * 2u);
                const float y = static_cast<float>((i >> 5u) * 2u);
                renderer.submit_sprite(rtt_r, make_uv(x, y, x, y, 0x80808080u),
                                       make_uv(x + 2.0f, y + 2.0f, x + 2.0f, y + 2.0f, 0x80808080u),
                                       0.0f, 0.0f, slot, 0u, 0u, kW, kH);
            }
            CHECK_TRUE(renderer.prepare_present_frame(kUiFbp, 1u, 0x00u, kW, kH, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_self_rtt_copies, 1u);
            CHECK_EQ(renderer.telemetry().frame_render_passes, 1u);

            // 3) Self-RTT com overlap real parcial: limpa com fundo, captura snapshot inicial em [56,64),
            //    grava verde em [0,8), le [0,8) -> [16,24) (copia regional SO de [0,8)) e le [40,48) -> [40,48) (preservado!)
            CHECK_TRUE(renderer.select_framebuffer(kUiFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            CHECK_TRUE(renderer.clear_active_framebuffer(0x80204060u));
            const uint32_t sslot = renderer.resolve_texture(kUiFbp, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW, kH, is_rtt);
            CHECK_TRUE(is_rtt && sslot != 0u);
            renderer.submit_sprite(rtt_r, make_uv(56.0f, 56.0f, 56.0f, 56.0f, 0x80808080u),
                                   make_uv(64.0f, 64.0f, 64.0f, 64.0f, 0x80808080u), 0.0f, 0.0f, sslot, 0u, 0u, kW, kH);
            CHECK_TRUE(renderer.prepare_present_frame(kUiFbp, 1u, 0x00u, kW, kH, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_self_rtt_copies, 1u);
            // Novo frame: limpa [0,8) com verde e amostra [0,8) + [40,48) (agora dirty=[0,8) U [56,64) -> copia parcial!)
            CHECK_TRUE(renderer.select_framebuffer(kUiFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            ps2::gs_vk::GsContextRegs solid{};
            renderer.submit_sprite(solid, make_v(0.0f, 0.0f, 200.0f, 0x8000FF00u), make_v(8.0f, 8.0f, 200.0f, 0x8000FF00u), 0.0f, 0.0f);
            renderer.submit_sprite(rtt_r, make_uv(16.0f, 16.0f, 0.0f, 0.0f, 0x80808080u),
                                   make_uv(24.0f, 24.0f, 8.0f, 8.0f, 0x80808080u), 0.0f, 0.0f, sslot, 0u, 0u, kW, kH);
            renderer.submit_sprite(rtt_r, make_uv(40.0f, 40.0f, 40.0f, 40.0f, 0x80808080u),
                                   make_uv(48.0f, 48.0f, 48.0f, 48.0f, 0x80808080u), 0.0f, 0.0f, sslot, 0u, 0u, kW, kH);
            CHECK_TRUE(renderer.prepare_present_frame(kUiFbp, 1u, 0x00u, kW, kH, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_self_rtt_copies, 1u);
            CHECK_EQ(renderer.telemetry().frame_render_passes, 2u);
            renderer.wait_idle();

            // Readback de p_img (TRANSFER_SRC_OPTIMAL) para confirmar copia regional verde em (20,20) e fundo preservado em (40,40)
            VkDevice dev = renderer.vk_device();
            VkPhysicalDevice pdev = renderer.vk_physical_device();
            const VkDeviceSize bsz = static_cast<VkDeviceSize>(pw) * ph * 4u;
            VkBuffer sb = VK_NULL_HANDLE; VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            CHECK_TRUE(vkCreateBuffer(dev, &bci, nullptr, &sb) == VK_SUCCESS);
            VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, sb, &mr);
            VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
            uint32_t mi = 0u;
            for (; mi < mp.memoryTypeCount; ++mi) {
                if ((mr.memoryTypeBits & (1u << mi)) && (mp.memoryTypes[mi].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) break;
            }
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mi};
            CHECK_TRUE(vkAllocateMemory(dev, &mai, nullptr, &sm) == VK_SUCCESS);
            CHECK_TRUE(vkBindBufferMemory(dev, sb, sm, 0) == VK_SUCCESS);
            VkCommandPool cp = VK_NULL_HANDLE; VkCommandBuffer cb = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, renderer.vk_queue_family()};
            CHECK_TRUE(vkCreateCommandPool(dev, &cpci, nullptr, &cp) == VK_SUCCESS);
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
            CHECK_TRUE(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vkBeginCommandBuffer(cb, &cbbi);
            VkBufferImageCopy bic{}; bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}; bic.imageExtent = {pw, ph, 1u};
            vkCmdCopyImageToBuffer(cb, p_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sb, 1u, &bic);
            vkEndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1u, &cb, 0, nullptr};
            { std::scoped_lock lk(renderer.queue_mutex()); CHECK_TRUE(vkQueueSubmit(renderer.vk_queue(), 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS); CHECK_TRUE(vkQueueWaitIdle(renderer.vk_queue()) == VK_SUCCESS); }
            void* mapped = nullptr; vkMapMemory(dev, sm, 0, bsz, 0, &mapped);
            const auto* px = static_cast<const uint32_t*>(mapped);
            CHECK_EQ(px[20u * pw + 20u], 0x8000FF00u); // copiado da sub-regiao regional suja
            CHECK_EQ(px[40u * pw + 40u], 0x80204060u); // preservado do kBgFbp
            vkUnmapMemory(dev, sm);
            vkDestroyCommandPool(dev, cp, nullptr); vkDestroyBuffer(dev, sb, nullptr); vkFreeMemory(dev, sm, nullptr);

            // 4) Blur diagonal 4-passes em tiles 8x8 (offset (-2,-2), (+2,-2), (-2,+2), (+2,+2)) com 2px overlap:
            //    exatamente 4 SelfRttCopy e 4 RenderPasses (1 por passe, nao 1 por tile!)
            CHECK_TRUE(renderer.select_framebuffer(kUiFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            CHECK_TRUE(renderer.clear_active_framebuffer(0x80404040u));
            ps2::gs_vk::GsContextRegs blur_r{};
            blur_r.tme = true; blur_r.tfx = 0; blur_r.abe_enabled = true;
            blur_r.alpha_a = 0; blur_r.alpha_b = 1; blur_r.alpha_c = 0; blur_r.alpha_d = 1;
            blur_r.clamp_region[2] = 0u | ((kW - 1u) << 16);
            blur_r.clamp_region[3] = 0u | ((kH - 1u) << 16);
            const float offs[4][2]{{-2.0f, -2.0f}, {2.0f, -2.0f}, {-2.0f, 2.0f}, {2.0f, 2.0f}};
            for (int pass = 0; pass < 4; ++pass) {
                for (uint32_t cx = 0u; cx < 8u; ++cx) {
                    for (uint32_t cy = 0u; cy < 9u; ++cy) { // cy=8 fora de scissor, nao deve quebrar o passe!
                        const uint32_t bslot = renderer.resolve_texture(kUiFbp, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW, kH, is_rtt);
                        const float x = static_cast<float>(cx * 8u);
                        const float y = static_cast<float>(cy * 8u);
                        renderer.submit_sprite(blur_r,
                            make_uv(x + offs[pass][0], y + offs[pass][1], x + 0.5f, y + 0.5f, 0x40808080u),
                            make_uv(x + 8.0f + offs[pass][0], y + 8.0f + offs[pass][1], x + 8.5f, y + 8.5f, 0x40808080u),
                            0.0f, 0.0f, bslot, 1u, 0u, kW, kH);
                    }
                }
            }
            CHECK_TRUE(renderer.prepare_present_frame(kUiFbp, 1u, 0x00u, kW, kH, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_self_rtt_copies, 4u);
            CHECK_EQ(renderer.telemetry().frame_render_passes, 4u);

            // 5) Copia em cascata (|dx| == tile_w >= 0.5*tile_w) NAO e agrupada como blur: dispara 2 copias!
            CHECK_TRUE(renderer.select_framebuffer(kUiFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            CHECK_TRUE(renderer.clear_active_framebuffer(0x80102030u));
            const uint32_t cslot = renderer.resolve_texture(kUiFbp, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW, kH, is_rtt);
            renderer.submit_sprite(rtt_r, make_uv(8.0f, 0.0f, 0.5f, 0.5f, 0x80808080u),
                                   make_uv(16.0f, 8.0f, 8.5f, 8.5f, 0x80808080u), 0.0f, 0.0f, cslot, 0u, 0u, kW, kH);
            renderer.submit_sprite(rtt_r, make_uv(16.0f, 0.0f, 8.5f, 0.5f, 0x80808080u),
                                   make_uv(24.0f, 8.0f, 16.5f, 8.5f, 0x80808080u), 0.0f, 0.0f, cslot, 0u, 0u, kW, kH);
            CHECK_TRUE(renderer.prepare_present_frame(kUiFbp, 1u, 0x00u, kW, kH, p_img, p_view, pw, ph));
            CHECK_EQ(renderer.telemetry().frame_self_rtt_copies, 2u);

            // 6) Regressao /analise 6.1: Z-only Fast-Path (fb_mask=0xFFFFFFFF) antes de sample cross-FB (0 validation errors),
            //    CLAMP_TO_EDGE em u >= fb_w (borda fb_w-1 suja dispara copia), e STQ Self-RTT
            CHECK_TRUE(renderer.select_framebuffer(kBgFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            ps2::gs_vk::GsContextRegs zonly{};
            zonly.fb_mask = 0xFFFFFFFFu;
            renderer.submit_sprite(zonly, make_v(0.0f, 0.0f, 300.0f, 0x80FFFFFFu), make_v(16.0f, 16.0f, 300.0f, 0x80FFFFFFu), 0.0f, 0.0f);
            CHECK_TRUE(renderer.select_framebuffer(kUiFbp, 1u, 0x00u, 0u, kW, kH, 0x31u));
            const uint32_t bg_slot = renderer.resolve_texture(kBgFbp, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW, kH, is_rtt);
            renderer.submit_sprite(rtt_r, make_uv(0.0f, 0.0f, 0.0f, 0.0f, 0x80808080u),
                                   make_uv(16.0f, 16.0f, 16.0f, 16.0f, 0x80808080u), 0.0f, 0.0f, bg_slot, 0u, 0u, kW, kH);
            CHECK_TRUE(renderer.clear_active_framebuffer(0x80102030u));
            const uint32_t eslot = renderer.resolve_texture(kUiFbp, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW, kH, is_rtt);
            renderer.submit_sprite(rtt_r, make_uv(0.0f, 0.0f, 0.0f, 0.0f, 0x80808080u),
                                   make_uv(4.0f, 4.0f, 4.0f, 4.0f, 0x80808080u), 0.0f, 0.0f, eslot, 0u, 0u, kW, kH);
            renderer.submit_sprite(solid, make_v(static_cast<float>(kW - 1u), 0.0f, 200.0f, 0x800000FFu),
                                   make_v(static_cast<float>(kW), 8.0f, 200.0f, 0x800000FFu), 0.0f, 0.0f);
            // u = kW + 10 (>= fb_w) com CLAMP_TO_EDGE -> amostra borda kW-1 -> deve disparar 2a copia!
            renderer.submit_sprite(rtt_r, make_uv(16.0f, 0.0f, static_cast<float>(kW + 10u), 0.5f, 0x80808080u),
                                   make_uv(20.0f, 4.0f, static_cast<float>(kW + 14u), 4.5f, 0x80808080u), 0.0f, 0.0f, eslot, 0u, 0u, kW, kH);
            // STQ (UseUV=0) lendo [0, 0.25] com triangulo gigante (sem UB de overflow float->int32)
            auto make_stq = [](float x, float y, float s, float t, float q) {
                ps2::gs_vk::GsVertexHighRes v{};
                v.pos_xy[0] = x; v.pos_xy[1] = y; v.pos_z = 200.0f; v.q = q;
                v.st[0] = s; v.st[1] = t; v.rgba = 0x80808080u; v.fog_flags = 0u;
                return v;
            };
            renderer.submit_triangle(rtt_r, make_stq(32.0f, 32.0f, 0.0f, 0.0f, 1.0f),
                                     make_stq(1e20f, 32.0f, 0.0625f, 0.0f, 1.0f),
                                     make_stq(32.0f, 48.0f, 0.0f, 0.0625f, 1e-20f), 0.0f, 0.0f, eslot, 0u, 0u, kW, kH);
            CHECK_TRUE(renderer.prepare_present_frame(kUiFbp, 1u, 0x00u, kW, kH, p_img, p_view, pw, ph));
            CHECK_TRUE(renderer.telemetry().frame_self_rtt_copies >= 2u);
            renderer.wait_idle();
            renderer.reset_hd_caches();
        }

        // Cenário K: Etapa 6.2 AFAIL=FB_ONLY e RGB_ONLY no Hardware ROP (1-pass ZMSK=1, 1-pass opaco Early-Z,
        //            2-pass misto bit-exact contra ROV, RGB_ONLY e guarda As > 0x80)
        if (renderer.supports_dual_src_blend() && renderer.supports_fragment_interlock()) {
            using namespace ps2::gs_vk;
            // Textura PSMT8 16x16: metade esquerda indice 0, metade direita indice 1
            std::vector<uint8_t> split_idx(16u * 16u, 0u);
            for (uint32_t y = 0u; y < 16u; ++y) {
                for (uint32_t x = 8u; x < 16u; ++x) split_idx[y * 16u + x] = 1u;
            }
            CHECK_TRUE(renderer.upload_vram_swizzled(0x1400u, 2u, 0x13u, 0u, 0u, 16u, 16u, split_idx.data(), split_idx.size()));
            // CLUT opaca (a=0x80 em todas as entradas) e CLUT mista (idx 0 = 0x80 vermelho, idx 1 = 0x40 azul)
            std::vector<uint32_t> clut_opq(256u, 0x8000FF00u);
            std::vector<uint32_t> clut_mix(256u, 0x800000FFu);
            clut_mix[1] = 0x40FF0000u;
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2200u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut_opq.data(), clut_opq.size() * 4u));
            CHECK_TRUE(renderer.upload_vram_swizzled(0x2300u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut_mix.data(), clut_mix.size() * 4u));
            bool is_rtt_k = false;
            const uint32_t slot_opq = renderer.resolve_texture(0x1400u, 2u, 0x13u, 0x2200u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt_k);
            const uint32_t slot_mix = renderer.resolve_texture(0x1400u, 2u, 0x13u, 0x2300u, 0x00u, 0u, 0u, 0u, 16u, 16u, is_rtt_k);
            CHECK_TRUE(!is_rtt_k && slot_opq != 0u && slot_mix != 0u);
            CHECK_TRUE(renderer.flush_and_wait());

            auto make_uv_z = [](float x, float y, float z, float u, float v, uint32_t rgba) {
                GsVertexHighRes vert{};
                vert.pos_xy[0] = x; vert.pos_xy[1] = y; vert.pos_z = z; vert.q = 1.0f;
                vert.st[0] = u; vert.st[1] = v; vert.rgba = rgba; vert.fog_flags = 0x200u;
                return vert;
            };
            auto run_compare = [&](const GsContextRegs& r, uint32_t slot, uint64_t expected_fast_passes) {
                std::vector<uint32_t> c_rov, z_rov, c_fast, z_fast;
                renderer.set_fast_rop_enabled(false);
                CHECK_TRUE(renderer.clear_targets(0x55112233u, 500u));
                renderer.begin_batch();
                renderer.submit_sprite(r, make_uv_z(0, 0, 1000, 0, 0, 0x80808080u),
                                       make_uv_z(64, 64, 1000, 16, 16, 0x80808080u), 0, 0, slot, 0u, 0u, 16u, 16u);
                CHECK_TRUE(renderer.flush_and_wait());
                CHECK_TRUE(renderer.readback_targets(c_rov, z_rov));

                renderer.set_fast_rop_enabled(true);
                CHECK_TRUE(renderer.clear_targets(0x55112233u, 500u));
                const uint64_t f0 = renderer.telemetry().fast_rop_draws;
                const uint64_t r0 = renderer.telemetry().rov_fallback_draws;
                const uint64_t rp0 = renderer.telemetry().frame_render_passes;
                renderer.begin_batch();
                renderer.submit_sprite(r, make_uv_z(0, 0, 1000, 0, 0, 0x80808080u),
                                       make_uv_z(64, 64, 1000, 16, 16, 0x80808080u), 0, 0, slot, 0u, 0u, 16u, 16u);
                CHECK_TRUE(renderer.flush_and_wait());
                CHECK_EQ(renderer.telemetry().fast_rop_draws - f0, expected_fast_passes);
                CHECK_EQ(renderer.telemetry().rov_fallback_draws, r0);
                CHECK_EQ(renderer.telemetry().frame_render_passes - rp0, 1u);
                CHECK_TRUE(renderer.readback_targets(c_fast, z_fast));
                // Confere ambos os lados (x=16 -> idx 0 a=0x80, x=48 -> idx 1 a=0x40) bit-exact contra ROV!
                CHECK_EQ(c_fast[32u * 64u + 16u], c_rov[32u * 64u + 16u]);
                CHECK_EQ(z_fast[32u * 64u + 16u], z_rov[32u * 64u + 16u]);
                CHECK_EQ(c_fast[32u * 64u + 48u], c_rov[32u * 64u + 48u]);
                CHECK_EQ(z_fast[32u * 64u + 48u], z_rov[32u * 64u + 48u]);
            };

            // 1) AFAIL=FB_ONLY + ZMSK=1 + textura mista -> 1 passada Early-Z, bit-exact vs ROV
            GsContextRegs k1{};
            k1.tme = true; k1.tfx = 1; k1.ate_enabled = true; k1.atst = 5; k1.aref = 127; k1.afail = 1; k1.zmsk = true;
            run_compare(k1, slot_mix, 1u);

            // 2) AFAIL=FB_ONLY + ZMSK=0 + textura opaca (a=0x80 >= 127) -> 1 passada Early-Z, bit-exact vs ROV
            GsContextRegs k2 = k1; k2.zmsk = false;
            run_compare(k2, slot_opq, 1u);

            // 3) AFAIL=FB_ONLY + ZMSK=0 + textura mista -> 2 passadas no mesmo RP (Cor+Z na esq, so Cor na dir), bit-exact vs ROV
            run_compare(k2, slot_mix, 2u);

            // 4) AFAIL=RGB_ONLY + ZMSK=0 + textura mista (FBMSK=0) -> 2 passadas (preserva A=0x55 e Z=500 na dir), bit-exact vs ROV
            GsContextRegs k4 = k2; k4.afail = 3;
            run_compare(k4, slot_mix, 2u);

            // 5) Guarda: AFAIL=FB_ONLY com ABE=1 Alpha e As > 0x80 mesmo com ATST=LEQUAL 0x80 deve ficar no ROV
            GsContextRegs k5{};
            k5.abe_enabled = true; k5.alpha_a = 0; k5.alpha_b = 1; k5.alpha_c = 0; k5.alpha_d = 1;
            k5.ate_enabled = true; k5.atst = 3; k5.aref = 0x80u; k5.afail = 1;
            const auto pl = plan_hardware_rop_fast_path(k5, 0x31u, true, 0x00u, 0xC0u);
            CHECK_TRUE(!pl.supported);
            // Mesmo caso com As <= 0x80 e LEQUAL 0x80 e AlwaysPass (1-pass Early-Z); com aref=0x40 e 2-pass!
            const auto pl_ap = plan_hardware_rop_fast_path(k5, 0x31u, true, 0x00u, 0x80u);
            CHECK_TRUE(pl_ap.supported && pl_ap.pass_count == 1u && pl_ap.pass[0].key.early_z == 1u);
            k5.aref = 0x40u;
            const auto pl_2p = plan_hardware_rop_fast_path(k5, 0x31u, true, 0x00u, 0x80u);
            CHECK_TRUE(pl_2p.supported && pl_2p.pass_count == 2u);
            // Caso 1-pass opaco com AlwaysPass tem early_z == 1
            const auto pl_ez = plan_hardware_rop_fast_path(k2, 0x31u, true, 0x80u, 0x80u);
            CHECK_TRUE(pl_ez.supported && pl_ez.pass_count == 1u && pl_ez.pass[0].key.early_z == 1u);

            // 6) Compensa round() do ROP UNORM8 vs >> 7 (floor) do GS (Cs==Cd exato p/ todo C; C=8 sem vies +0.5)
            {
                const uint32_t cases[][4]{
                    // {C, Cs, Cd, max_err}
                    {64u, 100u, 100u, 0u}, {64u, 101u, 101u, 0u}, {64u, 200u, 100u, 0u}, {64u, 100u, 200u, 0u},
                    {64u, 100u, 101u, 1u}, {64u, 101u, 100u, 1u},
                    { 1u, 100u, 100u, 0u}, { 2u, 100u, 100u, 0u}, { 8u, 100u, 100u, 0u}, {32u, 100u, 100u, 0u},
                    {63u, 100u, 100u, 0u}, {84u, 100u, 100u, 0u}, {95u, 100u, 100u, 0u},
                    { 8u, 210u, 100u, 0u}, { 8u, 100u, 210u, 1u}, {48u, 200u, 100u, 0u}, {84u, 200u, 100u, 0u},
                };
                GsContextRegs ab{};
                ab.abe_enabled = true; ab.alpha_a = 0; ab.alpha_b = 1; ab.alpha_c = 0; ab.alpha_d = 1;
                ab.zmsk = true;
                for (const auto& tc : cases) {
                    const uint32_t c = tc[0], cs = tc[1], cd = tc[2], tol = tc[3];
                    const int expected = ((static_cast<int>(cs) - static_cast<int>(cd)) * static_cast<int>(c) >> 7) + static_cast<int>(cd);
                    CHECK_TRUE(renderer.clear_targets(0x80000000u | cd, 0u));
                    renderer.begin_batch();
                    renderer.submit_sprite(ab, make_v(0, 0, 100, (c << 24) | cs),
                                           make_v(16, 16, 100, (c << 24) | cs), 0, 0);
                    CHECK_TRUE(renderer.flush_and_wait());
                    std::vector<uint32_t> cf, zf;
                    CHECK_TRUE(renderer.readback_targets(cf, zf));
                    const int got = static_cast<int>(cf[8u * 64u + 8u] & 0xFFu);
                    CHECK_TRUE(std::abs(got - expected) <= static_cast<int>(tol));
                }
            }

            // 7) Isolamento bloco-a-bloco na mesma pagina de 8 KiB (0x2400..0x241F):
            //    CLUT PSMCT32 opaca em 0x2408..0x240B nao pode ser envenenada por PSMT8/PSMT4/PSMCT16/PSMCT32 desalinhado em 0x2400..0x2402
            {
                CHECK_TRUE(renderer.upload_vram_swizzled(0x2408u, 1u, 0x00u, 0u, 0u, 16u, 16u, clut_opq.data(), clut_opq.size() * 4u));
                std::vector<uint8_t> ff256(256u, 0xFFu);
                CHECK_TRUE(renderer.upload_vram_swizzled(0x2400u, 2u, 0x13u, 0u, 0u, 16u, 16u, ff256.data(), ff256.size()));       // bloco 0
                CHECK_TRUE(renderer.upload_vram_swizzled(0x2400u, 2u, 0x14u, 0u, 16u, 32u, 16u, ff256.data(), ff256.size()));      // bloco 1
                CHECK_TRUE(renderer.upload_vram_swizzled(0x2400u, 1u, 0x02u, 16u, 0u, 16u, 8u, ff256.data(), ff256.size()));       // bloco 2
                CHECK_TRUE(renderer.upload_vram_swizzled(0x2400u, 1u, 0x00u, 1u, 0u, 4u, 2u, ff256.data(), 32u));                  // bloco 0 desalinhado
                bool rtt_iso = false;
                const uint32_t slot_iso = renderer.resolve_texture(0x2400u, 2u, 0x13u, 0x2408u, 0x00u, 0u, 0u, 0u, 16u, 16u, rtt_iso);
                CHECK_TRUE(!rtt_iso && slot_iso != 0u);
                GsContextRegs ki = k2;
                ki.abe_enabled = true; ki.alpha_a = 0; ki.alpha_b = 1; ki.alpha_c = 0; ki.alpha_d = 1;
                const uint64_t f0 = renderer.telemetry().fast_rop_draws;
                const uint64_t r0 = renderer.telemetry().rov_fallback_draws;
                renderer.begin_batch();
                renderer.submit_sprite(ki, make_uv_z(0, 0, 900, 0, 0, 0x80808080u),
                                       make_uv_z(16, 16, 900, 16, 16, 0x80808080u), 0, 0, slot_iso, 0u, 0u, 16u, 16u);
                CHECK_TRUE(renderer.flush_and_wait());
                CHECK_EQ(renderer.telemetry().fast_rop_draws - f0, 1u);
                CHECK_EQ(renderer.telemetry().rov_fallback_draws, r0);
            }

            // 8) ABE=1 2-pass AFAIL=FB_ONLY e RGB_ONLY readback GPU vs ROV + skip 0-pass no-op
            {
                auto check_ab_2p = [&](uint8_t afail) {
                    GsContextRegs ka = k2;
                    ka.afail = afail;
                    ka.abe_enabled = true; ka.alpha_a = 0; ka.alpha_b = 1; ka.alpha_c = 0; ka.alpha_d = 1;
                    std::vector<uint32_t> cr, zr, cf, zf;
                    renderer.set_fast_rop_enabled(false);
                    CHECK_TRUE(renderer.clear_targets(0x55204060u, 500u));
                    renderer.begin_batch();
                    renderer.submit_sprite(ka, make_uv_z(0, 0, 1000, 0, 0, 0x80808080u),
                                           make_uv_z(64, 64, 1000, 16, 16, 0x80808080u), 0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    CHECK_TRUE(renderer.flush_and_wait() && renderer.readback_targets(cr, zr));

                    renderer.set_fast_rop_enabled(true);
                    CHECK_TRUE(renderer.clear_targets(0x55204060u, 500u));
                    const uint64_t f0 = renderer.telemetry().fast_rop_draws;
                    renderer.begin_batch();
                    renderer.submit_sprite(ka, make_uv_z(0, 0, 1000, 0, 0, 0x80808080u),
                                           make_uv_z(64, 64, 1000, 16, 16, 0x80808080u), 0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    CHECK_TRUE(renderer.flush_and_wait() && renderer.readback_targets(cf, zf));
                    CHECK_EQ(renderer.telemetry().fast_rop_draws - f0, 2u);
                    CHECK_EQ(cf[32u * 64u + 16u], cr[32u * 64u + 16u]);
                    CHECK_EQ(zf[32u * 64u + 16u], zr[32u * 64u + 16u]);
                    CHECK_EQ(zf[32u * 64u + 48u], 500u);
                    CHECK_EQ((cf[32u * 64u + 48u] >> 24) & 0xFFu, (cr[32u * 64u + 48u] >> 24) & 0xFFu);
                    for (uint32_t sh = 0u; sh < 24u; sh += 8u) {
                        const int df = static_cast<int>((cf[32u * 64u + 48u] >> sh) & 0xFFu) -
                                       static_cast<int>((cr[32u * 64u + 48u] >> sh) & 0xFFu);
                        CHECK_TRUE(std::abs(df) <= 1);
                    }
                };
                check_ab_2p(1u); // FB_ONLY
                check_ab_2p(3u); // RGB_ONLY

                CHECK_TRUE(renderer.clear_targets(0x33112233u, 777u));
                const uint64_t f0 = renderer.telemetry().fast_rop_draws;
                const uint64_t r0 = renderer.telemetry().rov_fallback_draws;
                const uint64_t rp0 = renderer.telemetry().frame_render_passes;
                GsContextRegs kn1{}; kn1.ate_enabled = true; kn1.atst = 0; kn1.afail = 0; // NEVER + KEEP
                GsContextRegs kn2{}; kn2.fb_mask = 0xFFFFFFFFu; kn2.zmsk = true;
                renderer.begin_batch();
                renderer.submit_sprite(kn1, make_v(0, 0, 999, 0x80FFFFFFu), make_v(32, 32, 999, 0x80FFFFFFu), 0, 0);
                renderer.submit_triangle(kn2, make_v(0, 0, 999, 0x80FFFFFFu), make_v(32, 0, 999, 0x80FFFFFFu), make_v(0, 32, 999, 0x80FFFFFFu), 0, 0);
                CHECK_TRUE(renderer.flush_and_wait());
                CHECK_EQ(renderer.telemetry().fast_rop_draws, f0);
                CHECK_EQ(renderer.telemetry().rov_fallback_draws, r0);
                CHECK_EQ(renderer.telemetry().frame_render_passes, rp0);
                std::vector<uint32_t> cn, zn;
                CHECK_TRUE(renderer.readback_targets(cn, zn));
                CHECK_EQ(cn[8u * 64u + 8u], 0x33112233u);
                CHECK_EQ(zn[8u * 64u + 8u], 777u);
            }

            // Cenário L: Etapa 7.1 Coalescência 2-Pass Disjunta em AFAIL=FB_ONLY (malha/grid disjunto + sobreposição)
            {
                GsContextRegs rl{};
                rl.tme         = true;
                rl.tfx         = 1;
                rl.ate_enabled = true;
                rl.atst        = 5;   // GEQUAL
                rl.aref        = 127;
                rl.afail       = 1;   // FB_ONLY
                rl.zmsk        = false;
                rl.zte_enabled = true;
                rl.ztst        = 2;   // GEQUAL
                rl.abe_enabled = true;
                rl.alpha_a     = 0;
                rl.alpha_b     = 1;
                rl.alpha_c     = 0;
                rl.alpha_d     = 1;

                auto check_fb_parity = [](const std::vector<uint32_t>& cf, const std::vector<uint32_t>& zf,
                                          const std::vector<uint32_t>& cr, const std::vector<uint32_t>& zr) {
                    CHECK_EQ(cf.size(), cr.size());
                    CHECK_EQ(zf.size(), zr.size());
                    int color_err = 0, alpha_err = 0, depth_err = 0;
                    for (std::size_t i = 0; i < cf.size(); ++i) {
                        if (zf[i] != zr[i]) ++depth_err;
                        if (((cf[i] >> 24) & 0xFFu) != ((cr[i] >> 24) & 0xFFu)) ++alpha_err;
                        for (uint32_t sh = 0u; sh < 24u; sh += 8u) {
                            const int df = static_cast<int>((cf[i] >> sh) & 0xFFu) -
                                           static_cast<int>((cr[i] >> sh) & 0xFFu);
                            if (std::abs(df) > 1) ++color_err;
                        }
                    }
                    CHECK_EQ(depth_err, 0);
                    CHECK_EQ(alpha_err, 0);
                    CHECK_EQ(color_err, 0);
                };

                // L.1: Grid 8x8 de 64 sprites disjuntos (y=[0,32)) + tristrip continua de 32 triangulos (y=[32,64))
                auto submit_l1 = [&]() {
                    for (uint32_t gy = 0u; gy < 8u; ++gy) {
                        for (uint32_t gx = 0u; gx < 8u; ++gx) {
                            const float x0 = static_cast<float>(gx * 8u);
                            const float y0 = static_cast<float>(gy * 4u);
                            const float z  = 1000.0f + static_cast<float>(gy * 8u + gx);
                            renderer.submit_sprite(
                                rl,
                                make_uv_z(x0, y0, z, 0.0f, 0.0f, 0x80808080u),
                                make_uv_z(x0 + 8.0f, y0 + 4.0f, z, 16.0f, 16.0f, 0x80808080u),
                                0.0f, 0.0f, slot_mix, 0u, 0u, 16u, 16u);
                        }
                    }
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float x0 = static_cast<float>(k * 4u);
                        const float x1 = static_cast<float>((k + 1u) * 4u);
                        const float z  = 1200.0f + static_cast<float>(k);
                        const auto t0 = make_uv_z(x0, 32.0f, z, 0.0f,  0.0f,  0x80808080u);
                        const auto b0 = make_uv_z(x0, 64.0f, z, 0.0f,  16.0f, 0x80808080u);
                        const auto t1 = make_uv_z(x1, 32.0f, z, 16.0f, 0.0f,  0x80808080u);
                        const auto b1 = make_uv_z(x1, 64.0f, z, 16.0f, 16.0f, 0x80808080u);
                        renderer.submit_triangle(rl, t0, b0, t1, 0.0f, 0.0f, slot_mix, 0u, 0u, 16u, 16u);
                        renderer.submit_triangle(rl, t1, b0, b1, 0.0f, 0.0f, slot_mix, 0u, 0u, 16u, 16u);
                    }
                };

                std::vector<uint32_t> l1_cr, l1_zr, l1_cf, l1_zf;
                renderer.set_fast_rop_enabled(false);
                CHECK_TRUE(renderer.clear_targets(0x55203040u, 500u));
                renderer.begin_batch();
                submit_l1();
                CHECK_TRUE(renderer.flush_and_wait() && renderer.readback_targets(l1_cr, l1_zr));

                renderer.set_fast_rop_enabled(true);
                CHECK_TRUE(renderer.clear_targets(0x55203040u, 500u));
                const uint64_t l1_f0  = renderer.telemetry().fast_rop_draws;
                const uint64_t l1_r0  = renderer.telemetry().rov_fallback_draws;
                const uint64_t l1_rp0 = renderer.telemetry().frame_render_passes;
                renderer.begin_batch();
                submit_l1();
                CHECK_TRUE(renderer.flush_and_wait() && renderer.readback_targets(l1_cf, l1_zf));
                // 64 sprites + 32 triangulos (192 sub-passes sem coalescencia) devem colapsar em 2 draws indiretos e 1 RP!
                CHECK_EQ(renderer.telemetry().fast_rop_draws - l1_f0, 2u);
                CHECK_EQ(renderer.telemetry().rov_fallback_draws, l1_r0);
                CHECK_EQ(renderer.telemetry().frame_render_passes - l1_rp0, 1u);
                check_fb_parity(l1_cf, l1_zf, l1_cr, l1_zr);

                // L.2: Sobreposicao Near-then-Far e Far-then-Near (sprites e triangulos AFAIL=FB_ONLY)
                auto submit_l2 = [&]() {
                    // Quadrante superior esquerdo: Sprite Near (z=2000) com borda fail ATST, depois Far (z=1000) opaco
                    renderer.submit_sprite(rl, make_uv_z(2, 2, 2000, 0, 0, 0x80808080u),
                                           make_uv_z(30, 30, 2000, 16, 16, 0x80808080u), 0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    renderer.submit_sprite(rl, make_uv_z(2, 2, 1000, 0, 0, 0x80808080u),
                                           make_uv_z(30, 30, 1000, 7, 16, 0x80808080u), 0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    // Quadrante superior direito: Sprite Far (z=1000) depois Near (z=2000)
                    renderer.submit_sprite(rl, make_uv_z(34, 2, 1000, 0, 0, 0x80808080u),
                                           make_uv_z(62, 30, 1000, 16, 16, 0x80808080u), 0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    renderer.submit_sprite(rl, make_uv_z(34, 2, 2000, 16, 0, 0x80808080u),
                                           make_uv_z(62, 30, 2000, 0, 16, 0x80808080u), 0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    // Metade inferior: Triangulos sobrepostos Near-then-Far (esq) e Far-then-Near (dir)
                    renderer.submit_triangle(rl,
                                             make_uv_z(4, 36, 2000, 0, 0, 0x80808080u),
                                             make_uv_z(30, 36, 2000, 16, 0, 0x80808080u),
                                             make_uv_z(17, 62, 2000, 16, 16, 0x80808080u),
                                             0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    renderer.submit_triangle(rl,
                                             make_uv_z(4, 62, 1000, 0, 0, 0x80808080u),
                                             make_uv_z(30, 62, 1000, 7, 0, 0x80808080u),
                                             make_uv_z(17, 36, 1000, 7, 16, 0x80808080u),
                                             0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    renderer.submit_triangle(rl,
                                             make_uv_z(36, 36, 1000, 0, 0, 0x80808080u),
                                             make_uv_z(62, 36, 1000, 16, 0, 0x80808080u),
                                             make_uv_z(49, 62, 1000, 16, 16, 0x80808080u),
                                             0, 0, slot_mix, 0u, 0u, 16u, 16u);
                    renderer.submit_triangle(rl,
                                             make_uv_z(36, 62, 2000, 16, 0, 0x80808080u),
                                             make_uv_z(62, 62, 2000, 0, 0, 0x80808080u),
                                             make_uv_z(49, 36, 2000, 0, 16, 0x80808080u),
                                             0, 0, slot_mix, 0u, 0u, 16u, 16u);
                };

                std::vector<uint32_t> l2_cr, l2_zr, l2_cf, l2_zf;
                renderer.set_fast_rop_enabled(false);
                CHECK_TRUE(renderer.clear_targets(0x55203040u, 500u));
                renderer.begin_batch();
                submit_l2();
                CHECK_TRUE(renderer.flush_and_wait() && renderer.readback_targets(l2_cr, l2_zr));

                renderer.set_fast_rop_enabled(true);
                CHECK_TRUE(renderer.clear_targets(0x55203040u, 500u));
                const uint64_t l2_f0  = renderer.telemetry().fast_rop_draws;
                const uint64_t l2_r0  = renderer.telemetry().rov_fallback_draws;
                const uint64_t l2_rp0 = renderer.telemetry().frame_render_passes;
                renderer.begin_batch();
                submit_l2();
                CHECK_TRUE(renderer.flush_and_wait() && renderer.readback_targets(l2_cf, l2_zf));
                // Cada par sobreposto deve forcar flush entre si (>= 8 draws, todos em 1 RP, 0 ROV fallback)
                CHECK_TRUE((renderer.telemetry().fast_rop_draws - l2_f0) >= 8u);
                CHECK_EQ(renderer.telemetry().rov_fallback_draws, l2_r0);
                CHECK_EQ(renderer.telemetry().frame_render_passes - l2_rp0, 1u);
                check_fb_parity(l2_cf, l2_zf, l2_cr, l2_zr);
            }

            // Cenário M: Etapa 8.1 Poda Lossless na Command Tape (M.1: 4 quadros FBP_A/FBP_B com tiras 64px + 2-pass + HdCopy + Self-RTT; M.2: cross-FB)
            {
                auto readback_present_img = [&](VkImage img, uint32_t w, uint32_t h) -> std::vector<uint32_t> {
                    renderer.wait_idle();
                    VkDevice dev = renderer.vk_device();
                    VkPhysicalDevice pdev = renderer.vk_physical_device();
                    const VkDeviceSize bsz = static_cast<VkDeviceSize>(w) * h * 4u;
                    VkBuffer sb = VK_NULL_HANDLE;
                    VkDeviceMemory sm = VK_NULL_HANDLE;
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                    CHECK_TRUE(vkCreateBuffer(dev, &bci, nullptr, &sb) == VK_SUCCESS);
                    VkMemoryRequirements mr{};
                    vkGetBufferMemoryRequirements(dev, sb, &mr);
                    VkPhysicalDeviceMemoryProperties mp{};
                    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
                    uint32_t mi = 0u;
                    for (; mi < mp.memoryTypeCount; ++mi) {
                        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                        if ((mr.memoryTypeBits & (1u << mi)) && (mp.memoryTypes[mi].propertyFlags & want) == want) break;
                    }
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mi};
                    CHECK_TRUE(vkAllocateMemory(dev, &mai, nullptr, &sm) == VK_SUCCESS);
                    CHECK_TRUE(vkBindBufferMemory(dev, sb, sm, 0) == VK_SUCCESS);
                    VkCommandPool cp = VK_NULL_HANDLE;
                    VkCommandBuffer cb = VK_NULL_HANDLE;
                    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, renderer.vk_queue_family()};
                    CHECK_TRUE(vkCreateCommandPool(dev, &cpci, nullptr, &cp) == VK_SUCCESS);
                    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
                    CHECK_TRUE(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);
                    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    vkBeginCommandBuffer(cb, &cbbi);
                    VkBufferImageCopy bic{};
                    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                    bic.imageExtent      = {w, h, 1u};
                    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sb, 1u, &bic);
                    vkEndCommandBuffer(cb);
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1u, &cb, 0, nullptr};
                    {
                        std::scoped_lock lk(renderer.queue_mutex());
                        CHECK_TRUE(vkQueueSubmit(renderer.vk_queue(), 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS);
                        CHECK_TRUE(vkQueueWaitIdle(renderer.vk_queue()) == VK_SUCCESS);
                    }
                    std::vector<uint32_t> out(static_cast<std::size_t>(w) * h, 0u);
                    void* mapped = nullptr;
                    vkMapMemory(dev, sm, 0, bsz, 0, &mapped);
                    std::memcpy(out.data(), mapped, static_cast<std::size_t>(bsz));
                    vkUnmapMemory(dev, sm);
                    vkDestroyCommandPool(dev, cp, nullptr);
                    vkDestroyBuffer(dev, sb, nullptr);
                    vkFreeMemory(dev, sm, nullptr);
                    return out;
                };

                // M.1: 4 quadros alternando FBP_A e FBP_B (tiras verticais 64px + 2-pass AFAIL=FB_ONLY + HdCopy + Self-RTT)
                constexpr uint32_t kFbpA   = 0u;
                constexpr uint32_t kFbpB   = 32u * 32u;
                constexpr uint32_t kFbpTmp = 64u * 32u;
                constexpr uint32_t kZbpM   = 96u * 32u;
                constexpr uint32_t kWm = 256u, kHm = 64u, kFbwM = 4u;

                GsContextRegs clr_r{};
                clr_r.tme         = false;
                clr_r.abe_enabled = false;
                clr_r.fb_mask     = 0u;
                clr_r.zte_enabled = true;
                clr_r.ztst        = 1u; // ALWAYS
                clr_r.zmsk        = false;
                clr_r.clamp_region[2] = 0u | ((kWm - 1u) << 16);
                clr_r.clamp_region[3] = 0u | ((kHm - 1u) << 16);

                GsContextRegs geom_r{};
                geom_r.tme             = true;
                geom_r.tfx             = 1; // DECAL
                geom_r.ate_enabled     = true;
                geom_r.atst            = 5; // GEQUAL
                geom_r.aref            = 127;
                geom_r.afail           = 1; // FB_ONLY (ativa Fast ROP 2-pass)
                geom_r.zte_enabled     = true;
                geom_r.ztst            = 2; // GEQUAL
                geom_r.zmsk            = false;
                geom_r.abe_enabled     = true;
                geom_r.alpha_a         = 0;
                geom_r.alpha_b         = 1;
                geom_r.alpha_c         = 0;
                geom_r.alpha_d         = 1;
                geom_r.clamp_region[2] = clr_r.clamp_region[2];
                geom_r.clamp_region[3] = clr_r.clamp_region[3];

                GsContextRegs post_r{};
                post_r.tme         = true;
                post_r.tfx         = 0; // MODULATE
                post_r.abe_enabled = true;
                post_r.alpha_a     = 0;
                post_r.alpha_b     = 1;
                post_r.alpha_c     = 2; // FIX
                post_r.alpha_d     = 1;
                post_r.alpha_fix   = 0x40u;
                post_r.zte_enabled = false;
                post_r.zmsk        = true;
                post_r.clamp_region[2] = clr_r.clamp_region[2];
                post_r.clamp_region[3] = clr_r.clamp_region[3];

                auto submit_m1_frame = [&](uint32_t fbp, uint32_t fid) {
                    CHECK_TRUE(renderer.select_framebuffer(fbp, kFbwM, 0x00u, kZbpM, kWm, kHm, 0x31u));
                    // 4 tiras verticais de 64px (padrao libgraph cobrindo 100% de 256x64) limpando cor + Z
                    const uint32_t bg = 0x80000000u | ((fid * 45u) & 0xFFu) |
                                        (((fid * 30u + 20u) & 0xFFu) << 8) | (((fid * 50u + 10u) & 0xFFu) << 16);
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const float x0 = static_cast<float>(s * 64u);
                        renderer.submit_sprite(clr_r, make_v(x0, 0.0f, 100.0f, bg),
                                               make_v(x0 + 64.0f, static_cast<float>(kHm), 100.0f, bg), 0.0f, 0.0f);
                    }
                    // Geometria 3D 2-pass AFAIL=FB_ONLY dependente de fid
                    bool mix_rtt = false;
                    const uint32_t m_slot = renderer.resolve_texture(0x1400u, 2u, 0x13u, 0x2300u, 0x00u, 0u, 0u, 0u, 16u, 16u, mix_rtt);
                    CHECK_TRUE(!mix_rtt && m_slot != 0u);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const float gx = static_cast<float>(16u + k * 56u + fid * 4u);
                        const float z  = 500.0f + static_cast<float>(fid * 100u + k * 10u);
                        renderer.submit_sprite(geom_r,
                                               make_uv_z(gx, 8.0f, z, 0.0f, 0.0f, 0x80808080u),
                                               make_uv_z(gx + 32.0f, 52.0f, z, 16.0f, 16.0f, 0x80808080u),
                                               0.0f, 0.0f, m_slot, 0u, 0u, 16u, 16u);
                    }
                    // HdCopy linear stream fbp -> kFbpTmp (8 paginas 64x32 = 256x64) + amostra kFbpTmp em fbp
                    bool handled_hd = false;
                    CHECK_TRUE(renderer.copy_vram_local_to_local(fbp, 1u, 0x00u, 0u, 0u,
                                                                 kFbpTmp, 1u, 0x00u, 0u, 0u,
                                                                 64u, 8u * 32u, &handled_hd));
                    CHECK_TRUE(handled_hd);
                    bool tmp_rtt = false;
                    const uint32_t tmp_slot = renderer.resolve_texture(kFbpTmp, kFbwM, 0x00u, 0u, 0u, 0u, 0u, 0u, kWm, kHm, tmp_rtt);
                    CHECK_TRUE(tmp_rtt && tmp_slot != 0u);
                    renderer.submit_sprite(post_r,
                                           make_uv_z(0.0f, 0.0f, 200.0f, 2.0f, 2.0f, 0x80808080u),
                                           make_uv_z(static_cast<float>(kWm), static_cast<float>(kHm), 200.0f,
                                                     static_cast<float>(kWm) - 2.0f, static_cast<float>(kHm) - 2.0f, 0x80808080u),
                                           0.0f, 0.0f, tmp_slot, 0u, 0u, kWm, kHm);
                    // Self-RTT intra-quadro em fbp
                    bool self_rtt = false;
                    const uint32_t srtt_slot = renderer.resolve_texture(fbp, kFbwM, 0x00u, 0u, 0u, 0u, 0u, 0u, kWm, kHm, self_rtt);
                    CHECK_TRUE(self_rtt && srtt_slot != 0u);
                    renderer.submit_sprite(post_r,
                                           make_uv_z(4.0f, 4.0f, 200.0f, 0.0f, 0.0f, 0x80808080u),
                                           make_uv_z(static_cast<float>(kWm) - 4.0f, static_cast<float>(kHm) - 4.0f, 200.0f,
                                                     static_cast<float>(kWm) - 8.0f, static_cast<float>(kHm) - 8.0f, 0x80808080u),
                                           0.0f, 0.0f, srtt_slot, 0u, 0u, kWm, kHm);
                };

                // Referencia: submete quadro a quadro
                renderer.reset_hd_caches();
                VkImage p_img = VK_NULL_HANDLE;
                VkImageView p_view = VK_NULL_HANDLE;
                uint32_t pw = 0u, ph = 0u;
                uint64_t ref_rp = 0u, ref_cmds = 0u;
                const uint32_t seq_fbps[4]{kFbpA, kFbpB, kFbpA, kFbpB};
                for (uint32_t fi = 0u; fi < 4u; ++fi) {
                    submit_m1_frame(seq_fbps[fi], fi + 1u);
                    CHECK_TRUE(renderer.prepare_present_frame(seq_fbps[fi], kFbwM, 0x00u, kWm, kHm, p_img, p_view, pw, ph));
                    ref_rp   += renderer.telemetry().frame_render_passes;
                    ref_cmds += renderer.telemetry().frame_indirect_cmds;
                }
                const auto ref_b = readback_present_img(p_img, pw, ph);
                CHECK_TRUE(renderer.prepare_present_frame(kFbpA, kFbwM, 0x00u, kWm, kHm, p_img, p_view, pw, ph));
                const auto ref_a = readback_present_img(p_img, pw, ph);

                // Segmento unico com os 4 quadros acumulados: quadros 1 e 2 devem ser 100% podados!
                renderer.reset_hd_caches();
                for (uint32_t fi = 0u; fi < 4u; ++fi) {
                    submit_m1_frame(seq_fbps[fi], fi + 1u);
                }
                CHECK_TRUE(renderer.prepare_present_frame(kFbpB, kFbwM, 0x00u, kWm, kHm, p_img, p_view, pw, ph));
                const uint64_t pruned_rp   = renderer.telemetry().frame_render_passes;
                const uint64_t pruned_cmds = renderer.telemetry().frame_indirect_cmds;
                const uint64_t pruned_hd   = renderer.telemetry().frame_hd_copies;
                const uint64_t pruned_srtt = renderer.telemetry().frame_self_rtt_copies;
                CHECK_TRUE(pruned_rp * 2u <= ref_rp + 1u);
                CHECK_TRUE(pruned_cmds * 2u <= ref_cmds + 1u);
                CHECK_TRUE(pruned_hd <= 2u);
                CHECK_TRUE(pruned_srtt <= 2u);
                const auto pruned_b = readback_present_img(p_img, pw, ph);
                CHECK_TRUE(renderer.prepare_present_frame(kFbpA, kFbwM, 0x00u, kWm, kHm, p_img, p_view, pw, ph));
                const auto pruned_a = readback_present_img(p_img, pw, ph);
                CHECK_TRUE(pruned_a == ref_a);
                CHECK_TRUE(pruned_b == ref_b);

                // M.2: Alvo offscreen FBP_OFF desenhado no Q1, amostrado por FBP_A vivo no Q2 e sobrescrito no Q3 NAO pode perder Q1!
                renderer.reset_hd_caches();
                constexpr uint32_t kFbpOff = 128u * 32u;
                constexpr uint32_t kW2 = 64u, kH2 = 64u;
                GsContextRegs copy_r{};
                copy_r.tme = true; copy_r.tfx = 1; // DECAL
                copy_r.zte_enabled = false; copy_r.zmsk = true;
                copy_r.clamp_region[2] = 0u | ((kW2 - 1u) << 16);
                copy_r.clamp_region[3] = 0u | ((kH2 - 1u) << 16);
                GsContextRegs solid_r{};
                solid_r.zte_enabled = false; solid_r.zmsk = true;
                solid_r.clamp_region[2] = copy_r.clamp_region[2];
                solid_r.clamp_region[3] = copy_r.clamp_region[3];

                // Q1: desenha magenta + retangulo verde em kFbpOff
                CHECK_TRUE(renderer.select_framebuffer(kFbpOff, 1u, 0x00u, kZbpM, kW2, kH2, 0x31u));
                CHECK_TRUE(renderer.clear_active_framebuffer(0x80FF00FFu));
                renderer.submit_sprite(solid_r, make_v(16.0f, 16.0f, 100.0f, 0x8000FF00u),
                                       make_v(48.0f, 48.0f, 100.0f, 0x8000FF00u), 0.0f, 0.0f);
                // Q2: kFbpA amostra kFbpOff
                CHECK_TRUE(renderer.select_framebuffer(kFbpA, 1u, 0x00u, kZbpM, kW2, kH2, 0x31u));
                CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));
                bool off_rtt = false;
                const uint32_t off_slot = renderer.resolve_texture(kFbpOff, 1u, 0x00u, 0u, 0u, 0u, 0u, 0u, kW2, kH2, off_rtt);
                CHECK_TRUE(off_rtt && off_slot != 0u);
                renderer.submit_sprite(copy_r,
                                       make_uv_z(0.0f, 0.0f, 100.0f, 0.0f, 0.0f, 0x80808080u),
                                       make_uv_z(static_cast<float>(kW2), static_cast<float>(kH2), 100.0f,
                                                 static_cast<float>(kW2), static_cast<float>(kH2), 0x80808080u),
                                       0.0f, 0.0f, off_slot, 0u, 0u, kW2, kH2);
                // Q3: kFbpOff e limpo/sobrescrito com ciano
                CHECK_TRUE(renderer.select_framebuffer(kFbpOff, 1u, 0x00u, kZbpM, kW2, kH2, 0x31u));
                CHECK_TRUE(renderer.clear_active_framebuffer(0x80FFFF00u));

                CHECK_TRUE(renderer.prepare_present_frame(kFbpA, 1u, 0x00u, kW2, kH2, p_img, p_view, pw, ph));
                const auto m2_a = readback_present_img(p_img, pw, ph);
                CHECK_TRUE(renderer.prepare_present_frame(kFbpOff, 1u, 0x00u, kW2, kH2, p_img, p_view, pw, ph));
                const auto m2_off = readback_present_img(p_img, pw, ph);
                CHECK_EQ(m2_a[4u * kW2 + 4u], 0x80FF00FFu);   // Q1 magenta preservado em FBP_A
                CHECK_EQ(m2_a[32u * kW2 + 32u], 0x8000FF00u); // Q1 verde preservado em FBP_A
                CHECK_EQ(m2_off[32u * kW2 + 32u], 0x80FFFF00u); // Q3 ciano no FBP_OFF final
            }
        }
    }

    CHECK_EQ(renderer.validation_error_count(), 0u);
    renderer.shutdown();
}

void test_update_alpha_range_avx2_parity() {
    using namespace ps2::gs_vk;
    constexpr uint32_t kSwiz32[32] = {
         0u,  1u,  4u,  5u, 16u, 17u, 20u, 21u,
         2u,  3u,  6u,  7u, 18u, 19u, 22u, 23u,
         8u,  9u, 12u, 13u, 24u, 25u, 28u, 29u,
        10u, 11u, 14u, 15u, 26u, 27u, 30u, 31u,
    };
    auto col_idx = [&](uint32_t base_block, uint32_t bw, uint32_t x, uint32_t y) noexcept {
        const uint32_t pitch = std::max<uint32_t>(bw, 1u);
        const uint32_t page  = (y >> 5u) * pitch + (x >> 6u);
        const uint32_t blk   = (base_block + (page << 5u) + kSwiz32[((y >> 3u) & 3u) * 8u + ((x >> 3u) & 7u)]) & 0x3FFFu;
        return (blk << 2u) | ((y >> 1u) & 3u);
    };

    VkGsRenderer r;

    // 1) Constantes 0x00, 0x80, 0xFF em bloco 8x2
    for (uint8_t c : {uint8_t{0x00u}, uint8_t{0x80u}, uint8_t{0xFFu}}) {
        std::array<uint32_t, 16> px{};
        for (std::size_t i = 0; i < px.size(); ++i) {
            px[i] = (static_cast<uint32_t>(c) << 24u) | (static_cast<uint32_t>(i * 17u) & 0x00FFFFFFu);
        }
        r.update_alpha_range_on_upload(0x100u, 1u, 0x00u, 0u, 0u, 8u, 2u, px.data(), px.size() * 4u);
        uint8_t lo = 1u, hi = 2u;
        r.col_alpha_range(col_idx(0x100u, 1u, 0u, 0u), lo, hi);
        CHECK_EQ(lo, c);
        CHECK_EQ(hi, c);
    }

    // 2) Extremo unico (min e max) em cada uma das 16 lanes (0..15) do bloco 8x2
    for (std::size_t lane = 0u; lane < 16u; ++lane) {
        std::array<uint32_t, 16> px_min{};
        std::array<uint32_t, 16> px_max{};
        for (std::size_t i = 0u; i < 16u; ++i) {
            const uint32_t rgb = 0x00ABCDEFu ^ static_cast<uint32_t>(i * 0x010305u);
            px_min[i] = (0x80u << 24u) | (rgb & 0x00FFFFFFu);
            px_max[i] = (0x80u << 24u) | (rgb & 0x00FFFFFFu);
        }
        px_min[lane] = (0x13u << 24u) | 0x00FFFFFFu; // RGB alto nao pode contaminar min alpha
        px_max[lane] = (0xE7u << 24u) | 0x00000000u; // RGB zero nao pode contaminar max alpha

        r.update_alpha_range_on_upload(0x120u, 1u, 0x00u, 0u, 0u, 8u, 2u, px_min.data(), px_min.size() * 4u);
        uint8_t lo = 0u, hi = 0u;
        r.col_alpha_range(col_idx(0x120u, 1u, 0u, 0u), lo, hi);
        CHECK_EQ(lo, uint8_t{0x13u});
        CHECK_EQ(hi, uint8_t{0x80u});

        r.update_alpha_range_on_upload(0x120u, 1u, 0x00u, 0u, 0u, 8u, 2u, px_max.data(), px_max.size() * 4u);
        r.col_alpha_range(col_idx(0x120u, 1u, 0u, 0u), lo, hi);
        CHECK_EQ(lo, uint8_t{0x80u});
        CHECK_EQ(hi, uint8_t{0xE7u});
    }

    // 3) Upload multi-pagina e multi-CLUT alinhado (72x34 @ dbp=0x400, dbw=2, dsax=8, dsay=2) vs oraculo escalar
    {
        constexpr uint32_t dbp = 0x400u, dbw = 2u, dsax = 8u, dsay = 2u, rrw = 72u, rrh = 34u;
        std::vector<uint32_t> img(static_cast<std::size_t>(rrw) * rrh, 0u);
        uint32_t state = 0x12345678u;
        for (std::size_t i = 0; i < img.size(); ++i) {
            state = state * 1664525u + 1013904223u;
            const uint8_t a = static_cast<uint8_t>((state >> 24u) & 0xFFu);
            img[i] = (static_cast<uint32_t>(a) << 24u) | (state & 0x00FFFFFFu);
        }
        r.update_alpha_range_on_upload(dbp, dbw, 0x00u, dsax, dsay, rrw, rrh, img.data(), img.size() * 4u);
        for (uint32_t cy = 0u; cy < rrh; cy += 2u) {
            for (uint32_t cx = 0u; cx < rrw; cx += 8u) {
                uint8_t exp_lo = 255u, exp_hi = 0u;
                for (uint32_t ry = 0u; ry < 2u; ++ry) {
                    for (uint32_t rx = 0u; rx < 8u; ++rx) {
                        const uint8_t a = static_cast<uint8_t>(img[(cy + ry) * rrw + (cx + rx)] >> 24u);
                        if (a < exp_lo) exp_lo = a;
                        if (a > exp_hi) exp_hi = a;
                    }
                }
                uint8_t got_lo = 0u, got_hi = 0u;
                r.col_alpha_range(col_idx(dbp, dbw, dsax + cx, dsay + cy), got_lo, got_hi);
                CHECK_EQ(got_lo, exp_lo);
                CHECK_EQ(got_hi, exp_hi);
            }
        }
    }

    // 4) Caminho desalinhado complete (SIMD 8-px + tail escalar) com extremos em cada posicao
    for (uint32_t len : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 23u}) {
        for (uint32_t pos = 0u; pos < len; ++pos) {
            // Semeia bloco 8x8 em 0x600 com alpha=0x80 via upload alinhado
            std::vector<uint32_t> seed(8u * 8u, 0x80112233u);
            r.update_alpha_range_on_upload(0x600u, 1u, 0x00u, 0u, 0u, 8u, 8u, seed.data(), seed.size() * 4u);

            // Upload desalinhado (rrw=len, rrh=1) com minimo=0x22 e maximo=0xCC em pos
            std::vector<uint32_t> strip(len, 0x80445566u);
            strip[pos] = 0x22FFFFFFu;
            r.update_alpha_range_on_upload(0x600u, 1u, 0x00u, 1u, 1u, len, 1u, strip.data(), strip.size() * 4u);
            uint8_t lo = 0u, hi = 0u;
            r.col_alpha_range(col_idx(0x600u, 1u, 0u, 0u), lo, hi);
            CHECK_EQ(lo, uint8_t{0x22u});
            CHECK_EQ(hi, uint8_t{0x80u});

            strip[pos] = 0xCC000000u;
            r.update_alpha_range_on_upload(0x600u, 1u, 0x00u, 1u, 1u, len, 1u, strip.data(), strip.size() * 4u);
            r.col_alpha_range(col_idx(0x600u, 1u, 0u, 0u), lo, hi);
            CHECK_EQ(lo, uint8_t{0x22u});
            CHECK_EQ(hi, uint8_t{0xCCu});
        }
    }

    // 5) PSMCT24 (0x01) preserva alpha e byte_len truncado cai em [0, 255]
    {
        std::array<uint32_t, 16> px{};
        px.fill(0x77112233u);
        r.update_alpha_range_on_upload(0x700u, 1u, 0x00u, 0u, 0u, 8u, 2u, px.data(), px.size() * 4u);
        r.update_alpha_range_on_upload(0x700u, 1u, 0x01u, 0u, 0u, 8u, 2u, px.data(), 0u);
        uint8_t lo = 0u, hi = 0u;
        r.col_alpha_range(col_idx(0x700u, 1u, 0u, 0u), lo, hi);
        CHECK_EQ(lo, uint8_t{0x77u});
        CHECK_EQ(hi, uint8_t{0x77u});

        r.update_alpha_range_on_upload(0x700u, 1u, 0x00u, 0u, 0u, 8u, 2u, px.data(), 12u);
        r.col_alpha_range(col_idx(0x700u, 1u, 0u, 0u), lo, hi);
        CHECK_EQ(lo, uint8_t{0x00u});
        CHECK_EQ(hi, uint8_t{0xFFu});
    }
}
#endif

} // namespace

int main() {
    ps2::vu1::init_thread_fp_mode();
    std::printf("[==========] Running PS2 Engine End-to-End & Vulkan 1.3 Headless Smoke Tests.\n");

    std::printf("[ RUN      ] Integration.DmacWalkerSprSnapshotTteCallRetAndMfifo\n");
    test_dmac_walker_spr_snapshot_tte_call_ret_and_mfifo();

    std::printf("[ RUN      ] Integration.XgkickReglistImageAndVu1WorkerPool\n");
    test_xgkick_reglist_image_and_vu1_worker_pool();

    std::printf("[ RUN      ] Integration.GifArbitratorAndIopAsyncService\n");
    test_gif_arbitrator_and_iop_async_service();

    std::printf("[ RUN      ] Integration.SpscRingQueueBatchPublishAndSleepFlag\n");
    {
        ps2::runtime::SpscRingQueue<uint32_t, 8u> q;
        CHECK_TRUE(!q.consumer_sleeping());
        q.set_consumer_sleeping(true);
        CHECK_TRUE(q.consumer_sleeping());
        q.set_consumer_sleeping(false);
        CHECK_TRUE(!q.consumer_sleeping());
        for (uint32_t i = 1u; i <= 8u; ++i) CHECK_TRUE(q.try_push_staged(i));
        CHECK_TRUE(!q.try_push_staged(9u));
        CHECK_TRUE(q.empty());
        CHECK_EQ(q.pending_staged(), 8u);
        CHECK_EQ(q.publish(), 8u);
        CHECK_EQ(q.pending_staged(), 0u);
        CHECK_EQ(q.size_approx(), 8u);
        CHECK_EQ(q.publish(), 0u);
        for (uint32_t i = 1u; i <= 8u; ++i) {
            uint32_t out = 0u;
            CHECK_TRUE(q.try_pop(out));
            CHECK_EQ(out, i);
        }
        CHECK_TRUE(q.empty());
        // Mistura try_push_staged + try_push publica ambos em ordem FIFO
        CHECK_TRUE(q.try_push_staged(100u));
        CHECK_TRUE(q.try_push(200u));
        CHECK_EQ(q.size_approx(), 2u);
        uint32_t a = 0u, b = 0u;
        CHECK_TRUE(q.try_pop(a) && q.try_pop(b));
        CHECK_EQ(a, 100u);
        CHECK_EQ(b, 200u);

        // Stress multi-thread de wakeup Dekker (zero lost wakeups) com rajadas 1..17
        ps2::runtime::SpscRingQueue<uint32_t, 256u> mq;
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        constexpr uint32_t kTotal = 20000u;
        uint64_t sum = 0u;
        uint32_t count = 0u;
        std::thread consumer([&] {
            for (;;) {
                uint32_t v = 0u;
                while (mq.try_pop(v)) { sum += v; ++count; }
                if (done.load(std::memory_order_acquire) && mq.empty()) break;
                std::unique_lock<std::mutex> lk(mtx);
                mq.set_consumer_sleeping(true);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (mq.empty() && !done.load(std::memory_order_acquire)) {
                    cv.wait(lk, [&] { return !mq.empty() || done.load(std::memory_order_acquire); });
                }
                mq.set_consumer_sleeping(false);
            }
        });
        auto wake = [&] {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (mq.consumer_sleeping()) { std::lock_guard<std::mutex> lk(mtx); cv.notify_one(); }
        };
        uint32_t next = 1u;
        while (next <= kTotal) {
            const uint32_t burst = std::min<uint32_t>((next % 17u) + 1u, kTotal - next + 1u);
            for (uint32_t i = 0u; i < burst; ++i) {
                while (!mq.try_push_staged(next)) {
                    if (mq.publish() > 0u) wake();
                    std::this_thread::yield();
                }
                ++next;
            }
            if (mq.publish() > 0u) wake();
        }
        done.store(true, std::memory_order_release);
        wake();
        consumer.join();
        CHECK_EQ(count, kTotal);
        CHECK_EQ(sum, static_cast<uint64_t>(kTotal) * (kTotal + 1u) / 2u);
    }

#if PS2_HAS_VULKAN_HEADERS
    std::printf("[ RUN      ] VulkanHeadless.AlphaRangeAvx2Parity\n");
    test_update_alpha_range_avx2_parity();

    std::printf("[ RUN      ] VulkanHeadless.ComputeSwizzleClutAndRovInterlockOracle\n");
    test_vulkan_headless_compute_swizzle_and_rov_interlock();
#else
    std::printf("[ SKIPPED  ] VulkanHeadless (Vulkan headers unavailable)\n");
#endif

    std::printf("[==========] End-to-End & Vulkan Smoke finished with %d failure(s).\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
