// tests/ps2_phase9a_perf_splitrate_tests.cpp
// Phase 9A Test Suite (#18):
//  1. O(1) VU1 Microcode Generation Counter (MPG increments, ELF load, init/reset, invariant across MSCAL kicks)
//  2. SplitRateCameraInterpolator (shortest-arc [-pi, pi] wrap-around, teleport/angle cut-snap, mouse-look preview,
//     and Sony 12-bit 4096 / 16-bit 65536 fixed-point angle interpolation)
//  3. 2D Fade Dual-Source Hardware ROP Promotion (RevAlpha, DstAttenuate, SrcModulate) & Z-disabled PSMZ32 promotion:
//     headless Vulkan pixel-exact parity <= 1/255 ULP vs ROV Interlock, 0 ROV fallbacks, 32-bit PSMZ32 Z preservation
//  4. Live 120-240 Hz VRR Smooth Motion Toggle & step_interpolated_subframe() monotonic sub-frame warp without
//     advancing guest EE/IOP VBlank state or smearing UI_2D
//  5. Async Multicore FrameGraph Worker multi-frame bit-exact parity, deterministic wait_async_present_idle()
//     synchronization across readbacks, live config mutations, QA dumps, and shutdown with 0 Vulkan validation errors.

#include "ee/dmac_walker.hpp"
#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "host/postfx_profile.hpp"
#include "host/ps2_vm_runtime.hpp"
#include "host/qa_dump.hpp"
#include "host/vk_frame_graph.hpp"
#include "sdk/pc_input_kit.hpp"
#include "vif_vu1/vif1_unpack.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace {

int g_failures = 0;

template <typename T>
auto fmt_val(const T& v) {
    if constexpr (std::is_enum_v<T>) {
        return static_cast<int>(v);
    } else if constexpr (std::is_arithmetic_v<T>) {
        return +v;
    } else {
        return v;
    }
}

#define CHECK_EQ(a, b)                                                                      \
    do {                                                                                    \
        const auto _va = (a);                                                               \
        const auto _vb = static_cast<decltype(_va)>(b);                                     \
        if (!(_va == _vb)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL " #a " (" << fmt_val(_va)   \
                      << ") != " #b " (" << fmt_val(_vb) << ")\n";                          \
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

#define CHECK_NEAR(a, b, eps)                                                               \
    do {                                                                                    \
        const double _da = static_cast<double>(a);                                          \
        const double _db = static_cast<double>(b);                                          \
        if (!(std::fabs(_da - _db) <= static_cast<double>(eps))) {                          \
            std::cerr << __FILE__ << ":" << __LINE__ << ": FAIL |" #a " (" << _da           \
                      << ") - " #b " (" << _db << ")| > " << (eps) << "\n";                 \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(stamp));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

constexpr uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 0x80u) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

ps2::gs_vk::GsVertexHighRes make_vtx(float x, float y, float z, uint32_t rgba) noexcept {
    ps2::gs_vk::GsVertexHighRes v{};
    v.pos_xy[0] = x;
    v.pos_xy[1] = y;
    v.pos_z     = z;
    v.q         = 1.0f;
    v.rgba      = rgba;
    v.fog_flags = 0xFFu;
    return v;
}

void append_u16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8u) & 0xFFu));
}

void append_u32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8u) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 16u) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 24u) & 0xFFu));
}

void append_u64(std::vector<uint8_t>& v, uint64_t x) {
    append_u32(v, static_cast<uint32_t>(x & 0xFFFFFFFFULL));
    append_u32(v, static_cast<uint32_t>(x >> 32u));
}

std::vector<uint8_t> build_minimal_mips_elf(uint32_t load_vaddr, uint32_t entry_pc) {
    std::vector<uint8_t> elf;
    // ELF32 header (52 bytes)
    elf.insert(elf.end(), {0x7Fu, 'E', 'L', 'F', 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
    append_u16(elf, 2u);       // ET_EXEC
    append_u16(elf, 8u);       // EM_MIPS
    append_u32(elf, 1u);       // EV_CURRENT
    append_u32(elf, entry_pc); // e_entry
    append_u32(elf, 52u);      // e_phoff
    append_u32(elf, 0u);       // e_shoff
    append_u32(elf, 0u);       // e_flags
    append_u16(elf, 52u);      // e_ehsize
    append_u16(elf, 32u);      // e_phentsize
    append_u16(elf, 1u);       // e_phnum
    append_u16(elf, 0u);       // e_shentsize
    append_u16(elf, 0u);       // e_shnum
    append_u16(elf, 0u);       // e_shstrndx

    // 1 PT_LOAD program header (32 bytes), payload starts at offset 128
    append_u32(elf, 1u);         // PT_LOAD
    append_u32(elf, 128u);       // p_offset
    append_u32(elf, load_vaddr); // p_vaddr
    append_u32(elf, load_vaddr); // p_paddr
    append_u32(elf, 16u);        // p_filesz
    append_u32(elf, 64u);        // p_memsz
    append_u32(elf, 5u);         // PF_R | PF_X
    append_u32(elf, 16u);        // p_align

    while (elf.size() < 128u) elf.push_back(0u);
    // 4 MIPS NOPs
    for (int i = 0; i < 4; ++i) append_u32(elf, 0u);
    return elf;
}

// Builds a single PACKED A+D GIF packet from (reg_addr, value) pairs
std::vector<uint8_t> build_gif_ad_packet(const std::vector<std::pair<uint8_t, uint64_t>>& regs) {
    std::vector<uint8_t> pkt;
    pkt.reserve(16u + regs.size() * 16u);
    const uint64_t nloop  = static_cast<uint64_t>(regs.size()) & 0x7FFFu;
    const uint64_t tag_lo = nloop | (1ULL << 15u) | (1ULL << 60u); // EOP=1, FLG=PACKED, NREG=1
    const uint64_t tag_hi = 0x0EULL;                                // A+D
    append_u64(pkt, tag_lo);
    append_u64(pkt, tag_hi);
    for (const auto& [addr, val] : regs) {
        append_u64(pkt, val);
        append_u64(pkt, static_cast<uint64_t>(addr));
    }
    return pkt;
}

uint64_t make_xyz2(float x, float y, uint32_t z) noexcept {
    const uint64_t fx = static_cast<uint64_t>(static_cast<uint32_t>(std::lround(x * 16.0f)) & 0xFFFFu);
    const uint64_t fy = static_cast<uint64_t>(static_cast<uint32_t>(std::lround(y * 16.0f)) & 0xFFFFu);
    return fx | (fy << 16u) | (static_cast<uint64_t>(z) << 32u);
}

void submit_gif_sprite(ps2::host::Ps2VmRuntime& vm,
                       float                    x0,
                       float                    y0,
                       float                    x1,
                       float                    y1,
                       uint32_t                 z,
                       uint32_t                 rgba,
                       uint32_t                 draw_tag,
                       bool                     enable_z_write = true) {
    // TEST_1: ZTE=1, ZTST=ALWAYS(1) when z-writing, or ZTE=0 when 2D
    const uint64_t test_1 = enable_z_write ? ((1ULL << 16u) | (1ULL << 17u)) : 0ULL;
    const uint64_t zbuf_1 = 0x0080ULL | (0x01ULL << 24u) | (enable_z_write ? 0ULL : (1ULL << 32u));
    const uint64_t rgbaq  = static_cast<uint64_t>(rgba) | (0x3F800000ULL << 32u); // q = 1.0f
    const auto pkt = build_gif_ad_packet({
        {0x47u, test_1},
        {0x4Eu, zbuf_1},
        {0x00u, 0x06ULL}, // PRIM = SPRITE (flat, untextured, opaque)
        {0x01u, rgbaq},
        {0x05u, make_xyz2(x0, y0, z)},
        {0x05u, make_xyz2(x1, y1, z)},
    });
    vm.process_gif_packet(pkt.data(), pkt.size(), draw_tag);
}

// ============================================================================
// Test 1: O(1) VU1 Microcode Generation Counter
// ============================================================================
void test_vu1_microcode_generation_counter() {
    std::cout << "[Test 1] O(1) VU1 Microcode Generation Counter...\n";

    auto vm_ptr = std::make_unique<ps2::host::Ps2VmRuntime>();
    auto& vm    = *vm_ptr;
    const uint64_t gen_ctor = vm.vu1_micro_mem_generation();
    CHECK_EQ(gen_ctor, 1u);

    ps2::host::VmBootConfig cfg{};
    cfg.headless          = true;
    cfg.enable_vulkan     = false;
    cfg.enable_audio_sink = false;
    CHECK_TRUE(vm.init(cfg));

    const uint64_t gen_after_init = vm.vu1_micro_mem_generation();
    CHECK_TRUE(gen_after_init > gen_ctor);

    // Load ELF -> must increment generation
    const auto elf = build_minimal_mips_elf(0x00100000u, 0x00100000u);
    const auto load_info = vm.load_elf_memory(elf.data(), elf.size());
    CHECK_TRUE(load_info.ok);
    const uint64_t gen_after_elf = vm.vu1_micro_mem_generation();
    CHECK_TRUE(gen_after_elf > gen_after_init);

    // Track MSCAL kicks without running JIT on dummy opcodes
    uint32_t mscal_hits = 0u;
    uint16_t last_pc    = 0xFFFFu;
    vm.set_vu1_kick_callback([&](ps2::host::Ps2VmRuntime&, uint16_t entry_pc, bool, uint16_t, uint16_t) -> bool {
        ++mscal_hits;
        last_pc = entry_pc;
        return true;
    });

    // Helper: kick VIF1 Normal-mode DMA from EE RDRAM
    auto kick_vif1_words = [&](const std::vector<uint32_t>& words) {
        std::vector<uint32_t> aligned = words;
        while ((aligned.size() & 3u) != 0u) aligned.push_back(0u); // VIF NOP pad to 16-byte QWC
        constexpr uint32_t kDmaAddr = 0x00200000u;
        std::memcpy(vm.arena().rdram_ptr() + kDmaAddr, aligned.data(), aligned.size() * 4u);
        const uint32_t qwc = static_cast<uint32_t>(aligned.size() / 4u);
        vm.arena().mmio().write_sized(0x10009010u, kDmaAddr, 4u); // D1_MADR
        vm.arena().mmio().write_sized(0x10009020u, qwc, 4u);      // D1_QWC
        vm.arena().mmio().write_sized(0x10009000u, 0x00000101u, 4u); // D1_CHCR: DIR=1, MOD=Normal(0), STR=1
    };

    // Pure MSCAL kicks MUST NOT increment vu1_micro_mem_generation()
    kick_vif1_words({
        (0x14u << 24u) | 0x0004u, // MSCAL 0x0004
        (0x17u << 24u),           // MSCNT
        (0x15u << 24u) | 0x0008u, // MSCALF 0x0008
        0u,
    });
    CHECK_EQ(mscal_hits, 3u);
    CHECK_EQ(last_pc, 0x0008u);
    CHECK_EQ(vm.vu1_micro_mem_generation(), gen_after_elf);

    // VIF1 MPG uploading 2 x 64-bit instructions at dst_pc = 0x0010 -> MUST increment generation by 1
    const uint64_t insn0 = 0x1122334455667788ULL;
    const uint64_t insn1 = 0x99AABBCCDDEEFF00ULL;
    kick_vif1_words({
        (0x4Au << 24u) | (2u << 16u) | 0x0010u, // MPG num=2, imm=0x0010
        static_cast<uint32_t>(insn0 & 0xFFFFFFFFULL),
        static_cast<uint32_t>(insn0 >> 32u),
        static_cast<uint32_t>(insn1 & 0xFFFFFFFFULL),
        static_cast<uint32_t>(insn1 >> 32u),
    });
    const uint64_t gen_after_mpg1 = vm.vu1_micro_mem_generation();
    CHECK_EQ(gen_after_mpg1, gen_after_elf + 1u);
    CHECK_EQ(vm.vu1_ctx().micro_mem[0x10u], insn0);
    CHECK_EQ(vm.vu1_ctx().micro_mem[0x11u], insn1);

    // Additional pure MSCAL kicks remain at exact gen_after_mpg1
    kick_vif1_words({
        (0x14u << 24u) | 0x0010u,
        (0x14u << 24u) | 0x0010u,
    });
    CHECK_EQ(mscal_hits, 5u);
    CHECK_EQ(vm.vu1_micro_mem_generation(), gen_after_mpg1);

    // Second MPG increments again
    kick_vif1_words({
        (0x4Au << 24u) | (1u << 16u) | 0x0020u,
        0xCAFEBABEu,
        0xDEADBEEFu,
    });
    const uint64_t gen_after_mpg2 = vm.vu1_micro_mem_generation();
    CHECK_EQ(gen_after_mpg2, gen_after_mpg1 + 1u);
    CHECK_EQ(vm.vu1_ctx().micro_mem[0x20u], 0xDEADBEEFCAFEBABEULL);

    // Reset / re-init increments monotonically
    CHECK_TRUE(vm.init(cfg));
    CHECK_TRUE(vm.vu1_micro_mem_generation() > gen_after_mpg2);

    // Verify default Vu1MicroJit O(1) generation cache on real VU1 microprogram (NOP + E-bit exit)
    const uint64_t vu1_nop_end = (1ULL << 62u) | (0x000002FFULL << 32u) | 0x8000033CULL; // Upper NOP + E-bit, Lower NOP
    const uint64_t vu1_nop     = (0x000002FFULL << 32u) | 0x8000033CULL;
    vm.set_vu1_kick_callback({});
    kick_vif1_words({
        (0x4Au << 24u) | (2u << 16u) | 0x0000u,
        static_cast<uint32_t>(vu1_nop_end & 0xFFFFFFFFULL),
        static_cast<uint32_t>(vu1_nop_end >> 32u),
        static_cast<uint32_t>(vu1_nop & 0xFFFFFFFFULL),
        static_cast<uint32_t>(vu1_nop >> 32u),
    });
    const uint64_t comp0 = vm.vu1_jit().jit_compiles();
    const uint64_t hit0  = vm.vu1_jit().jit_cache_hits();
    kick_vif1_words({
        (0x14u << 24u) | 0x0000u,
        (0x14u << 24u) | 0x0000u,
        (0x14u << 24u) | 0x0000u,
    });
    CHECK_EQ(vm.vu1_jit().jit_compiles(), comp0 + 1u);
    CHECK_EQ(vm.vu1_jit().jit_cache_hits(), hit0 + 2u);
    vm.shutdown();
}

// ============================================================================
// Test 2: SplitRateCameraInterpolator Wrap-Around, Cut-Snap & Fixed-Point Angles
// ============================================================================
void test_split_rate_camera_interpolator() {
    std::cout << "[Test 2] SplitRateCameraInterpolator Wrap-Around, Cut-Snap & Fixed-Point...\n";

    using ps2::sdk::SplitRateCameraInterpolator;
    using ps2::sdk::SplitRateCameraPose;

    constexpr float kPi = 3.14159265358979323846f;

    SplitRateCameraInterpolator interp(25.0f, 1.0f);
    CHECK_TRUE(!interp.has_pose());

    // Push initial pose near +pi (+3.00 rad)
    SplitRateCameraPose p0{};
    p0.pos[0] = 0.0f; p0.pos[1] = 10.0f; p0.pos[2] = -20.0f;
    p0.yaw_rad   = 3.00f;
    p0.pitch_rad = 0.10f;
    p0.roll_rad  = 3.10f;
    p0.fov_y_deg = 60.0f;
    interp.push_guest_pose(p0);
    CHECK_TRUE(interp.has_pose());
    CHECK_TRUE(interp.last_push_was_cut());

    // Push pose crossing +pi / -pi seam (-3.00 rad): shortest arc is +0.283185 rad, NOT -6.0 rad!
    SplitRateCameraPose p1{};
    p1.pos[0] = 4.0f; p1.pos[1] = 14.0f; p1.pos[2] = -12.0f;
    p1.yaw_rad   = -3.00f;
    p1.pitch_rad = 0.30f;
    p1.roll_rad  = -3.10f;
    p1.fov_y_deg = 70.0f;
    interp.push_guest_pose(p1);
    CHECK_TRUE(!interp.last_push_was_cut());

    const SplitRateCameraPose s00 = interp.sample(0.0f);
    const SplitRateCameraPose s25 = interp.sample(0.25f);
    const SplitRateCameraPose s50 = interp.sample(0.50f);
    const SplitRateCameraPose s75 = interp.sample(0.75f);
    const SplitRateCameraPose s10 = interp.sample(1.0f);

    CHECK_NEAR(s00.pos[0], 0.0f, 1e-4f);
    CHECK_NEAR(s50.pos[0], 2.0f, 1e-4f);
    CHECK_NEAR(s50.pos[1], 12.0f, 1e-4f);
    CHECK_NEAR(s50.pos[2], -16.0f, 1e-4f);
    CHECK_NEAR(s50.fov_y_deg, 65.0f, 1e-4f);
    CHECK_NEAR(s50.pitch_rad, 0.20f, 1e-4f);
    // Midpoint across +3.00 -> -3.00 MUST be at +/-pi (never 0.0!)
    CHECK_NEAR(std::fabs(s50.yaw_rad), kPi, 1e-3f);
    CHECK_NEAR(std::fabs(s50.roll_rad), kPi, 1e-3f);
    CHECK_NEAR(s25.yaw_rad, 3.00f + 0.25f * (2.0f * kPi - 6.00f), 1e-3f);
    CHECK_NEAR(s75.yaw_rad, -3.00f - 0.25f * (2.0f * kPi - 6.00f), 1e-3f);
    CHECK_NEAR(s10.pos[0], 4.0f, 1e-4f);

    // Sub-frame mouse-look preview adds extra_yaw_rad / extra_pitch_rad and wraps cleanly into [-pi, pi]
    const SplitRateCameraPose mouse_preview = interp.sample(0.50f, 0.20f, -0.05f);
    CHECK_TRUE(mouse_preview.yaw_rad >= -kPi && mouse_preview.yaw_rad <= kPi);
    CHECK_NEAR(mouse_preview.yaw_rad, -kPi + 0.20f, 1e-3f);
    CHECK_NEAR(mouse_preview.pitch_rad, 0.15f, 1e-4f);

    // Distance teleport cut-snap (>= 25.0 units)
    SplitRateCameraPose p_tele = p1;
    p_tele.pos[0] += 100.0f;
    interp.push_guest_pose(p_tele);
    CHECK_TRUE(interp.last_push_was_cut());
    const SplitRateCameraPose snap_dist = interp.sample(0.25f);
    CHECK_NEAR(snap_dist.pos[0], p_tele.pos[0], 1e-4f);

    // Angular cut-snap (>= 1.0 rad)
    SplitRateCameraPose p_ang = p_tele;
    p_ang.yaw_rad = SplitRateCameraInterpolator::wrap_angle_rad(p_tele.yaw_rad + 1.5f);
    interp.push_guest_pose(p_ang);
    CHECK_TRUE(interp.last_push_was_cut());
    const SplitRateCameraPose snap_ang = interp.sample(0.25f);
    CHECK_NEAR(snap_ang.yaw_rad, p_ang.yaw_rad, 1e-4f);

    // NaN / out-of-range alpha guard & non-finite pose rejection (must NOT poison valid history!)
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const SplitRateCameraPose s_nan = interp.sample(qnan);
    CHECK_TRUE(std::isfinite(s_nan.yaw_rad) && std::isfinite(s_nan.pitch_rad));
    CHECK_NEAR(SplitRateCameraInterpolator::lerp_angle_rad(qnan, 1.0f, 1.0f), 1.0f, 1e-4f);

    SplitRateCameraPose poisoned = p_ang;
    poisoned.pos[0] = qnan;
    interp.push_guest_pose(poisoned);
    CHECK_TRUE(interp.last_push_was_cut());
    const SplitRateCameraPose after_poison = interp.sample(0.5f);
    CHECK_TRUE(std::isfinite(after_poison.pos[0]) && std::isfinite(after_poison.yaw_rad));
    CHECK_NEAR(after_poison.pos[0], p_ang.pos[0], 1e-4f);

    // Non-finite initial pose is sanitized cleanly on first push
    SplitRateCameraInterpolator fresh_interp;
    SplitRateCameraPose init_nan{};
    init_nan.pos[1]    = qnan;
    init_nan.fov_y_deg = std::numeric_limits<float>::infinity();
    fresh_interp.push_guest_pose(init_nan);
    const SplitRateCameraPose init_sampled = fresh_interp.sample(0.5f);
    CHECK_TRUE(std::isfinite(init_sampled.pos[1]) && std::isfinite(init_sampled.fov_y_deg));
    CHECK_NEAR(init_sampled.fov_y_deg, 60.0f, 1e-4f);

    // Sony 12-bit (4096), 16-bit (65536), and odd non-power-of-2 modulus shortest-arc interpolation
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(4080, 16, 4096, 0.5f), 0);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(16, 4080, 4096, 0.25f), 8);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(4080, 16, 4096, 0.0f), 4080);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(4080, 16, 4096, 1.0f), 16);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(65500, 40, 65536, 0.5f), 2);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(40, 65500, 65536, 0.5f), 2);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(100, 200, 65536, 0.25f), 125);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(100, 200, 65536, -0.5f), 100);
    CHECK_EQ(SplitRateCameraInterpolator::lerp_angle_fixed(100, 200, 65536, 2.0f), 200);
    CHECK_TRUE(SplitRateCameraInterpolator::lerp_angle_fixed(0, 1, 3, 0.5f) != 2); // Odd modulus shortest arc (+1, not -2)
}

#if PS2_HAS_VULKAN_HEADERS
// ============================================================================
// Test 3: 2D Fade Fast-ROP Modes (RevAlpha, DstAttenuate, SrcModulate) & PSMZ32
// ============================================================================
void test_fast_rop_2d_fade_and_psmz32_parity() {
    std::cout << "[Test 3] 2D Fade Dual-Source Fast-ROP & PSMZ32 Parity vs ROV Interlock...\n";
    using namespace ps2::gs_vk;

    // 3A. Pure planner contract unit assertions
    {
        GsContextRegs r{};
        r.abe_enabled      = true;
        r.colclamp_enabled = true;
        r.zte_enabled      = false;
        r.zmsk             = true;

        // RevAlpha (A=1, B=0, D=0)
        r.alpha_a = 1u; r.alpha_b = 0u; r.alpha_c = 2u; r.alpha_d = 0u; r.alpha_fix = 0x80u;
        auto plan = plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0xFFu);
        CHECK_TRUE(plan.supported && plan.pass_count == 1u);
        CHECK_EQ(plan.pass[0].key.blend_mode, static_cast<uint8_t>(FastRopBlendMode::RevAlpha));
        r.alpha_fix = 0x81u;
        CHECK_TRUE(!plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0x80u).supported);
        r.alpha_c = 0u;
        CHECK_TRUE(plan_hardware_rop_fast_path(r, 0x31u, true, 0x20u, 0x80u).supported);
        CHECK_TRUE(!plan_hardware_rop_fast_path(r, 0x31u, true, 0x20u, 0x81u).supported);

        // DstAttenuate (A=2, B=1, D=1)
        r.alpha_a = 2u; r.alpha_b = 1u; r.alpha_c = 2u; r.alpha_d = 1u; r.alpha_fix = 0x40u;
        plan = plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0xFFu);
        CHECK_TRUE(plan.supported && plan.pass_count == 1u);
        CHECK_EQ(plan.pass[0].key.blend_mode, static_cast<uint8_t>(FastRopBlendMode::DstAttenuate));
        r.alpha_fix = 0x81u;
        CHECK_TRUE(!plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0x80u).supported);
        r.alpha_c = 0u;
        CHECK_TRUE(plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0x80u).supported);
        CHECK_TRUE(!plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0x81u).supported);

        // SrcModulate (A=0, B=2, D=2)
        r.alpha_a = 0u; r.alpha_b = 2u; r.alpha_c = 2u; r.alpha_d = 2u; r.alpha_fix = 0x60u;
        plan = plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0xFFu);
        CHECK_TRUE(plan.supported && plan.pass_count == 1u);
        CHECK_EQ(plan.pass[0].key.blend_mode, static_cast<uint8_t>(FastRopBlendMode::SrcModulate));
        r.alpha_fix = 0xC0u;
        CHECK_TRUE(plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0xFFu).supported);
        r.colclamp_enabled = false;
        CHECK_TRUE(!plan_hardware_rop_fast_path(r, 0x31u, true, 0u, 0x80u).supported);
        r.colclamp_enabled = true;

        // PSMZ32 (0x30u) promotion ONLY when neither reading nor writing Z
        r.alpha_a = 2u; r.alpha_b = 1u; r.alpha_c = 2u; r.alpha_d = 1u; r.alpha_fix = 0x40u;
        r.zte_enabled = false; r.ztst = 2u; r.zmsk = true;
        CHECK_TRUE(plan_hardware_rop_fast_path(r, 0x30u, true, 0u, 0x80u).supported);
        r.zte_enabled = true; r.ztst = 1u; r.zmsk = true; // ALWAYS + ZMSK -> promoted!
        CHECK_TRUE(plan_hardware_rop_fast_path(r, 0x30u, true, 0u, 0x80u).supported);
        r.zte_enabled = false; r.zmsk = false; // writes Z -> MUST stay in ROV!
        CHECK_TRUE(!plan_hardware_rop_fast_path(r, 0x30u, true, 0u, 0x80u).supported);
        r.zte_enabled = true; r.ztst = 2u; r.zmsk = true; // reads Z -> MUST stay in ROV!
        CHECK_TRUE(!plan_hardware_rop_fast_path(r, 0x30u, true, 0u, 0x80u).supported);
    }

    // 3B. Live Headless Vulkan Hardware Parity Test (Fast-ROP vs ROV Interlock)
    constexpr uint32_t W = 256u;
    constexpr uint32_t H = 128u;

    VkGsRendererConfig gcfg{};
    gcfg.fb_width          = W;
    gcfg.fb_height         = H;
    gcfg.upscale_factor    = 1.0f;
    gcfg.headless          = true;
    gcfg.enable_validation = true;
    gcfg.enable_fast_rop   = true;
    gcfg.shader_dir        = PS2_SHADER_BIN_DIR;

    auto renderer_ptr = std::make_unique<VkGsRenderer>();
    auto& renderer    = *renderer_ptr;
    CHECK_TRUE(renderer.init(gcfg));
    CHECK_TRUE(renderer.supports_fragment_interlock());

    ps2::host::VkFrameGraph fg;
    ps2::host::VkFrameGraphConfig fg_cfg{};
    fg_cfg.scene_w    = W;
    fg_cfg.scene_h    = H;
    fg_cfg.shader_dir = PS2_SHADER_BIN_DIR;
    CHECK_TRUE(fg.init(renderer.vk_device(), renderer.vk_physical_device(),
                       renderer.vk_queue(), renderer.vk_queue_family(),
                       &renderer.queue_mutex(), fg_cfg));

    auto submit_fade_draws = [&]() {
        // 4 rich vertical background stripes (Z-disabled 2D opaque fill)
        GsContextRegs bg{};
        bg.zte_enabled = false;
        bg.zmsk        = true;
        const uint32_t stripe_cols[4] = {
            pack_rgba(24u, 96u, 224u, 0x80u),
            pack_rgba(242u, 138u, 32u, 0x80u),
            pack_rgba(128u, 128u, 128u, 0x80u),
            pack_rgba(255u, 16u, 196u, 0x80u),
        };
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float x0 = static_cast<float>(i * 64u);
            renderer.submit_sprite(bg, make_vtx(x0, 0.0f, 100.0f, stripe_cols[i]),
                                   make_vtx(x0 + 64.0f, static_cast<float>(H), 100.0f, stripe_cols[i]), 0.0f, 0.0f);
        }

        // Row 0 (y=0..32): RevAlpha (A=1, B=0, D=0), early_z=1 (ATE=0) & early_z=0 (ATE=GEQUAL)
        const uint8_t fix_vals[4] = {0x00u, 0x20u, 0x55u, 0x80u};
        for (uint32_t i = 0u; i < 4u; ++i) {
            GsContextRegs r{};
            r.zte_enabled      = (i & 1u) != 0u;
            r.ztst             = 1u; // ALWAYS
            r.zmsk             = true;
            r.abe_enabled      = true;
            r.colclamp_enabled = true;
            r.alpha_a          = 1u;
            r.alpha_b          = 0u;
            r.alpha_c          = (i == 2u) ? 0u : 2u; // Mix FIX and Cs.a paths
            r.alpha_d          = 0u;
            r.alpha_fix        = fix_vals[i];
            if (i == 3u) { // Exercise gs_fast.frag (non-early-z) as well as gs_fast_earlyz.frag
                r.ate_enabled = true;
                r.atst        = 5u; // GEQUAL
                r.aref        = 0x20u;
                r.afail       = 0u;
            }
            const uint32_t src_col = pack_rgba(200u, 45u, 90u, (i == 2u) ? 0x60u : 0x70u);
            const float x0 = static_cast<float>(i * 64u);
            renderer.submit_sprite(r, make_vtx(x0, 0.0f, 50.0f, src_col),
                                   make_vtx(x0 + 64.0f, 32.0f, 50.0f, src_col), 0.0f, 0.0f);
        }

        // Row 1 (y=32..64): DstAttenuate (A=2, B=1, D=1) fade-to-black
        for (uint32_t i = 0u; i < 4u; ++i) {
            GsContextRegs r{};
            r.zte_enabled      = false;
            r.zmsk             = true;
            r.abe_enabled      = true;
            r.colclamp_enabled = true;
            r.alpha_a          = 2u;
            r.alpha_b          = 1u;
            r.alpha_c          = (i == 1u) ? 0u : 2u;
            r.alpha_d          = 1u;
            r.alpha_fix        = fix_vals[i];
            if (i == 1u) {
                r.ate_enabled = true;
                r.atst        = 3u; // LEQUAL
                r.aref        = 0x80u;
                r.afail       = 0u;
            }
            const uint32_t src_col = pack_rgba(250u, 250u, 250u, (i == 1u) ? 0x40u : 0x80u);
            const float x0 = static_cast<float>(i * 64u);
            renderer.submit_sprite(r, make_vtx(x0, 32.0f, 50.0f, src_col),
                                   make_vtx(x0 + 64.0f, 64.0f, 50.0f, src_col), 0.0f, 0.0f);
        }

        // Row 2 (y=64..96): SrcModulate (A=0, B=2, D=2) with FIX <= 0x80 AND FIX > 0x80 (0xC0)
        const uint8_t mod_vals[4] = {0x00u, 0x40u, 0x80u, 0xC0u};
        for (uint32_t i = 0u; i < 4u; ++i) {
            GsContextRegs r{};
            r.zte_enabled      = true;
            r.ztst             = 1u; // ALWAYS
            r.zmsk             = true;
            r.abe_enabled      = true;
            r.colclamp_enabled = true;
            r.alpha_a          = 0u;
            r.alpha_b          = 2u;
            r.alpha_c          = (i == 1u) ? 0u : 2u;
            r.alpha_d          = 2u;
            r.alpha_fix        = mod_vals[i];
            const uint32_t src_col = pack_rgba(180u, 92u, 210u, (i == 1u) ? 0x50u : 0x80u);
            const float x0 = static_cast<float>(i * 64u);
            renderer.submit_sprite(r, make_vtx(x0, 64.0f, 50.0f, src_col),
                                   make_vtx(x0 + 64.0f, 96.0f, 50.0f, src_col), 0.0f, 0.0f);
        }

        // Row 3 (y=96..128): Standard Alpha (A=0, B=1, D=1) under Z-disabled
        {
            GsContextRegs r{};
            r.zte_enabled      = false;
            r.zmsk             = true;
            r.abe_enabled      = true;
            r.colclamp_enabled = true;
            r.alpha_a          = 0u;
            r.alpha_b          = 1u;
            r.alpha_c          = 2u;
            r.alpha_d          = 1u;
            r.alpha_fix        = 0x40u;
            renderer.submit_sprite(r, make_vtx(0.0f, 96.0f, 50.0f, pack_rgba(30u, 230u, 110u, 0x80u)),
                                   make_vtx(static_cast<float>(W), 128.0f, 50.0f, pack_rgba(30u, 230u, 110u, 0x80u)),
                                   0.0f, 0.0f);
        }
    };

    // 3B-1. Default target full RGBA8 (all 4 channels including Alpha!) parity check on PSMZ24
    {
        auto run_default_target = [&](bool use_fast_rop, std::vector<uint32_t>& out_col,
                                      uint64_t& out_fast, uint64_t& out_rov) {
            renderer.set_fast_rop_enabled(use_fast_rop);
            CHECK_TRUE(renderer.clear_targets(0x80102030u, 0u));
            const uint64_t f0 = renderer.telemetry().fast_rop_draws;
            const uint64_t r0 = renderer.telemetry().rov_fallback_draws;
            renderer.begin_batch();
            submit_fade_draws();
            CHECK_TRUE(renderer.flush_and_wait());
            out_fast = renderer.telemetry().fast_rop_draws - f0;
            out_rov  = renderer.telemetry().rov_fallback_draws - r0;
            std::vector<uint32_t> depth_u32;
            CHECK_TRUE(renderer.readback_targets(out_col, depth_u32));
        };

        std::vector<uint32_t> fast_u32, rov_u32;
        uint64_t ff = 0u, fr = 0u, rf = 0u, rr = 0u;
        run_default_target(true, fast_u32, ff, fr);
        run_default_target(false, rov_u32, rf, rr);
        CHECK_TRUE(ff > 0u);
        CHECK_EQ(fr, 0u);
        CHECK_EQ(rf, 0u);
        CHECK_TRUE(rr > 0u);
        CHECK_EQ(fast_u32.size(), static_cast<std::size_t>(W) * H);

        int max_diff_rgba = 0;
        int max_diff_mod  = 0;
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) {
                const uint32_t a = fast_u32[static_cast<std::size_t>(y) * W + x];
                const uint32_t b = rov_u32[static_cast<std::size_t>(y) * W + x];
                for (uint32_t sh = 0u; sh < 32u; sh += 8u) {
                    const int d = std::abs(static_cast<int>((a >> sh) & 0xFFu) -
                                           static_cast<int>((b >> sh) & 0xFFu));
                    max_diff_rgba = std::max(max_diff_rgba, d);
                    if (y >= 64u && y < 96u) {
                        max_diff_mod = std::max(max_diff_mod, d);
                    }
                }
            }
        }
        CHECK_TRUE(max_diff_rgba <= 1);
        CHECK_EQ(max_diff_mod, 0); // SrcModulate + Alpha channel are 0-ULP bit-exact!
    }

    // 3B-2. Multi-FB HD target with PSMZ32 (0x30u) Z-disabled draws -> 0 ROV fallbacks & <= 1 ULP parity
    auto render_psmz32_scene = [&](bool use_fast_rop, std::vector<uint8_t>& out_rgba,
                                   uint64_t& out_fast_draws, uint64_t& out_rov_draws) {
        renderer.set_fast_rop_enabled(use_fast_rop);
        renderer.reset_hd_caches();
        CHECK_TRUE(renderer.select_framebuffer(0u, 4u, 0x00u, 0x0200u, W, H, 0x30u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80102030u));
        submit_fade_draws();

        VkImage     img  = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t    pw = 0u, ph = 0u;
        CHECK_TRUE(renderer.prepare_present_frame(0u, 4u, 0x00u, W, H, img, view, pw, ph));
        out_fast_draws = renderer.telemetry().fast_rop_draws;
        out_rov_draws  = renderer.telemetry().rov_fallback_draws;

        CHECK_TRUE(fg.execute_frame(img, pw, ph, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 1.0f, true));
        CHECK_TRUE(fg.readback_final_sdr_rgba8(out_rgba));
    };

    {
        std::vector<uint8_t> fast_rgba, rov_rgba;
        uint64_t f_fast = 0u, f_rov = 0u, r_fast = 0u, r_rov = 0u;
        render_psmz32_scene(true, fast_rgba, f_fast, f_rov);
        render_psmz32_scene(false, rov_rgba, r_fast, r_rov);

        CHECK_TRUE(f_fast > 0u);
        CHECK_EQ(f_rov, 0u); // ZERO ROV fallbacks on PSMZ32 Z-disabled 2D fade draws!
        CHECK_EQ(r_fast, 0u);
        CHECK_TRUE(r_rov > 0u);
        CHECK_EQ(fast_rgba.size(), static_cast<std::size_t>(W) * H * 4u);
        CHECK_EQ(rov_rgba.size(), fast_rgba.size());

        int max_diff_all = 0;
        int max_diff_mod = 0;
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4u;
                for (std::size_t c = 0u; c < 3u; ++c) {
                    const int d = std::abs(static_cast<int>(fast_rgba[idx + c]) -
                                           static_cast<int>(rov_rgba[idx + c]));
                    max_diff_all = std::max(max_diff_all, d);
                    if (y >= 64u && y < 96u) {
                        max_diff_mod = std::max(max_diff_mod, d);
                    }
                }
            }
        }
        CHECK_TRUE(max_diff_all <= 1);
        CHECK_EQ(max_diff_mod, 0);
    }

    // 3C. PSMZ32 Mixed 3D (ROV) -> 2D Fade (Fast-ROP Z-disabled) -> 3D (ROV) Z-buffer preservation check
    {
        renderer.set_fast_rop_enabled(true);
        renderer.reset_hd_caches();
        CHECK_TRUE(renderer.select_framebuffer(0u, 4u, 0x00u, 0x0200u, W, H, 0x30u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));

        // 3D draw 1 writes Z = 100000 (goes to ROV because PSMZ32 + writes Z)
        GsContextRegs z3d{};
        z3d.zte_enabled = true;
        z3d.ztst        = 2u; // GEQUAL
        z3d.zmsk        = false;
        renderer.submit_sprite(z3d, make_vtx(0.0f, 0.0f, 100000.0f, pack_rgba(200u, 40u, 40u, 0x80u)),
                               make_vtx(128.0f, 128.0f, 100000.0f, pack_rgba(200u, 40u, 40u, 0x80u)), 0.0f, 0.0f);

        // Interleaved 2D DstAttenuate fade on PSMZ32 (Z-disabled -> promoted to Fast-ROP!)
        GsContextRegs fade2d{};
        fade2d.zte_enabled      = false;
        fade2d.zmsk             = true;
        fade2d.abe_enabled      = true;
        fade2d.colclamp_enabled = true;
        fade2d.alpha_a          = 2u;
        fade2d.alpha_b          = 1u;
        fade2d.alpha_c          = 2u;
        fade2d.alpha_d          = 1u;
        fade2d.alpha_fix        = 0x40u; // 50% attenuation -> R ~ 100
        renderer.submit_sprite(fade2d, make_vtx(0.0f, 0.0f, 0.0f, pack_rgba(0u, 0u, 0u, 0x80u)),
                               make_vtx(128.0f, 128.0f, 0.0f, pack_rgba(0u, 0u, 0u, 0x80u)), 0.0f, 0.0f);

        // 3D draw 2 at Z = 50000 (< 100000) MUST be rejected by preserved ROV Z-buffer!
        renderer.submit_sprite(z3d, make_vtx(0.0f, 0.0f, 50000.0f, pack_rgba(0u, 255u, 0u, 0x80u)),
                               make_vtx(128.0f, 128.0f, 50000.0f, pack_rgba(0u, 255u, 0u, 0x80u)), 0.0f, 0.0f);

        VkImage     img  = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t    pw = 0u, ph = 0u;
        CHECK_TRUE(renderer.prepare_present_frame(0u, 4u, 0x00u, W, H, img, view, pw, ph));
        CHECK_TRUE(renderer.telemetry().fast_rop_draws >= 1u);
        CHECK_TRUE(renderer.telemetry().rov_fallback_draws >= 2u);

        CHECK_TRUE(fg.execute_frame(img, pw, ph, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 1.0f, true));
        std::vector<uint8_t> out;
        CHECK_TRUE(fg.readback_final_sdr_rgba8(out));
        const std::size_t px = (64u * W + 64u) * 4u;
        // Must be attenuated red (~100, ~20, ~20), NOT green (0, 255, 0)!
        CHECK_TRUE(out[px + 0u] >= 95u && out[px + 0u] <= 105u);
        CHECK_TRUE(out[px + 1u] < 35u);
    }

    // 3D. Regression (/analise Must #3): ROV Z-write -> Z-disabled Fast-ROP -> clean RTT texture bind -> Z-enabled Fast-ROP
    //     on PSMZ24 MUST still execute z_r32_to_d32 restore before the Z-enabled Fast-ROP draw!
    {
        renderer.set_fast_rop_enabled(true);
        renderer.reset_hd_caches();
        // Prepare a secondary clean RTT FB B at fbp=64
        CHECK_TRUE(renderer.select_framebuffer(64u, 4u, 0x00u, 0x0300u, 64u, 64u, 0x31u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80404040u));
        CHECK_TRUE(renderer.flush_and_wait());

        CHECK_TRUE(renderer.select_framebuffer(0u, 4u, 0x00u, 0x0200u, W, H, 0x31u));
        CHECK_TRUE(renderer.clear_active_framebuffer(0x80000000u));

        // Draw 1 (ROV forced via pabe=true): writes high Z = 200000 and bright blue (40, 80, 220)
        GsContextRegs rov_z{};
        rov_z.zte_enabled = true;
        rov_z.ztst        = 2u; // GEQUAL
        rov_z.zmsk        = false;
        rov_z.pabe_enabled = true;
        renderer.submit_sprite(rov_z, make_vtx(0.0f, 0.0f, 200000.0f, pack_rgba(40u, 80u, 220u, 0x80u)),
                               make_vtx(128.0f, 128.0f, 200000.0f, pack_rgba(40u, 80u, 220u, 0x80u)), 0.0f, 0.0f);

        // Draw 2 (Fast-ROP Z-disabled): DstAttenuate 0% (FIX=0, preserves color, does not use Z)
        GsContextRegs noop_fade{};
        noop_fade.zte_enabled      = false;
        noop_fade.zmsk             = true;
        noop_fade.abe_enabled      = true;
        noop_fade.colclamp_enabled = true;
        noop_fade.alpha_a          = 2u;
        noop_fade.alpha_b          = 1u;
        noop_fade.alpha_c          = 2u;
        noop_fade.alpha_d          = 1u;
        noop_fade.alpha_fix        = 0u;
        renderer.submit_sprite(noop_fade, make_vtx(0.0f, 0.0f, 0.0f, pack_rgba(0u, 0u, 0u, 0x80u)),
                               make_vtx(128.0f, 128.0f, 0.0f, pack_rgba(0u, 0u, 0u, 0x80u)), 0.0f, 0.0f);

        // Bind clean RTT FB B (may emit no-op PrepareRtt between Draw 2 and Draw 3)
        bool is_rtt = false;
        const uint32_t rtt_slot = renderer.resolve_texture(64u, 4u, 0x00u, 0u, 0u, 0u, 0u, 0x80u, 64u, 64u, is_rtt);
        CHECK_TRUE(is_rtt);

        // Draw 3 (Fast-ROP Z-enabled at LOWER Z = 100000 < 200000): MUST FAIL Z-test against restored ROV Z!
        GsContextRegs fast_z{};
        fast_z.zte_enabled = true;
        fast_z.ztst        = 2u; // GEQUAL
        fast_z.zmsk        = false;
        fast_z.tme         = true;
        fast_z.tfx         = 0u;
        renderer.submit_sprite(fast_z, make_vtx(0.0f, 0.0f, 100000.0f, pack_rgba(255u, 0u, 0u, 0x80u)),
                               make_vtx(128.0f, 128.0f, 100000.0f, pack_rgba(255u, 0u, 0u, 0x80u)),
                               0.0f, 0.0f, rtt_slot, 0u, 0u, 64u, 64u);

        VkImage     img  = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t    pw = 0u, ph = 0u;
        CHECK_TRUE(renderer.prepare_present_frame(0u, 4u, 0x00u, W, H, img, view, pw, ph));
        CHECK_TRUE(fg.execute_frame(img, pw, ph, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 1.0f, true));
        std::vector<uint8_t> out;
        CHECK_TRUE(fg.readback_final_sdr_rgba8(out));
        const std::size_t px = (64u * W + 64u) * 4u;
        // Must remain blue (40, 80, 220) from Draw 1, proving ROV Z=200000 was restored before Draw 3!
        CHECK_TRUE(out[px + 2u] > 180u && out[px + 0u] < 80u);
    }

    CHECK_EQ(renderer.validation_error_count(), 0u);
    fg.shutdown();
    renderer.shutdown();
}

// ============================================================================
// Test 4: Live Smooth Motion Toggle & 120-240 Hz Sub-Frame Presentation
// ============================================================================
void test_live_smooth_motion_and_subframes() {
    std::cout << "[Test 4] Live Smooth Motion Toggle & 120-240 Hz Sub-Frame Interpolation...\n";
    using namespace ps2::host;

    constexpr uint32_t W = 256u;
    constexpr uint32_t H = 128u;

    VmBootConfig cfg{};
    cfg.fb_width          = W;
    cfg.fb_height         = H;
    cfg.upscale_factor    = 1.0f;
    cfg.widescreen        = WidescreenMode::Aspect4_3;
    cfg.smooth_motion     = SmoothMotionMode::Off;
    cfg.headless          = true;
    cfg.enable_vulkan     = true;
    cfg.enable_validation = true;
    cfg.enable_audio_sink = false;
    cfg.shader_dir        = PS2_SHADER_BIN_DIR;

    auto vm_ptr = std::make_unique<Ps2VmRuntime>();
    auto& vm    = *vm_ptr;
    CHECK_TRUE(vm.init(cfg));
    CHECK_EQ(vm.smooth_motion_mode(), SmoothMotionMode::Off);
    // Before any frame is presented, step_interpolated_subframe safely returns false
    CHECK_TRUE(!vm.step_interpolated_subframe(0.5f, false));

    // Live runtime toggle OFF -> ON without rebooting
    vm.set_smooth_motion_mode(SmoothMotionMode::On);
    CHECK_EQ(vm.smooth_motion_mode(), SmoothMotionMode::On);
    CHECK_EQ(vm.frame_graph().config().smooth_motion, SmoothMotionMode::On);

    float current_box_x = 64.0f;
    vm.set_vblank_callback([&](Ps2VmRuntime& rt, uint64_t) {
        // Dark background + featured 32x32 moving object (orange outer + cyan inner, +8 px/frame) + stationary white UI_2D
        submit_gif_sprite(rt, 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                          1000u, pack_rgba(18u, 22u, 34u, 0x80u),
                          static_cast<uint32_t>(ps2::gif::RecompDrawTag::Default), true);
        submit_gif_sprite(rt, current_box_x, 40.0f, current_box_x + 32.0f, 72.0f,
                          2000u, pack_rgba(240u, 90u, 40u, 0x80u),
                          static_cast<uint32_t>(ps2::gif::RecompDrawTag::Default), true);
        submit_gif_sprite(rt, current_box_x + 8.0f, 48.0f, current_box_x + 24.0f, 64.0f,
                          3000u, pack_rgba(40u, 235u, 240u, 0x80u),
                          static_cast<uint32_t>(ps2::gif::RecompDrawTag::Default), true);
        submit_gif_sprite(rt, 8.0f, 8.0f, 32.0f, 32.0f,
                          100u, pack_rgba(255u, 255u, 255u, 0x80u),
                          static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D), false);
    });

    // Frame 0: outer box x = 64..96, inner cyan x = 72..88 (center 80.0)
    current_box_x = 64.0f;
    (void)vm.step_frame(0u, true);
    CHECK_EQ(vm.frame_index(), 1u);

    // Frame 1: outer box moved +8 px right to x = 72..104, inner cyan x = 80..96 (center 88.0)
    current_box_x = 72.0f;
    (void)vm.step_frame(0u, true);
    CHECK_EQ(vm.frame_index(), 2u);

    const uint64_t ee_cycles_before = vm.kernel().global_cycles();

    auto measure_box_centroid_x = [&](const std::vector<uint8_t>& rgba) -> double {
        double sum_wx = 0.0;
        double sum_w  = 0.0;
        for (uint32_t y = 48u; y < 64u; ++y) {
            for (uint32_t x = 64u; x < 108u; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4u;
                // Vivid inner cyan box weight (high G & B, low R)
                const double r = static_cast<double>(rgba[idx + 0u]);
                const double g = static_cast<double>(rgba[idx + 1u]);
                const double b = static_cast<double>(rgba[idx + 2u]);
                if (g > 150.0 && b > 150.0 && r < 120.0) {
                    const double w = g + b;
                    sum_wx += (static_cast<double>(x) + 0.5) * w;
                    sum_w  += w;
                }
            }
        }
        return (sum_w > 0.0) ? (sum_wx / sum_w) : 0.0;
    };

    // 240 Hz VRR sub-frame sequence: alpha = 0.0, 0.25, 0.50, 0.75, 1.0
    const float alphas[5] = {0.0f, 0.25f, 0.50f, 0.75f, 1.0f};
    double centroids[5]{};
    for (int i = 0; i < 5; ++i) {
        CHECK_TRUE(vm.step_interpolated_subframe(alphas[i], false));
        // Guest EE/VBlank MUST NOT advance on sub-frame presentation!
        CHECK_EQ(vm.frame_index(), 2u);
        CHECK_EQ(vm.kernel().global_cycles(), ee_cycles_before);

        std::vector<uint8_t> sdr;
        CHECK_TRUE(vm.readback_final_sdr_rgba8(sdr));
        CHECK_EQ(sdr.size(), static_cast<std::size_t>(W) * H * 4u);

        centroids[i] = measure_box_centroid_x(sdr);
        // Stationary UI_2D white square at (20, 20) MUST remain pure crisp white
        const std::size_t ui_px = (20u * W + 20u) * 4u;
        CHECK_EQ(sdr[ui_px + 0u], 255u);
        CHECK_EQ(sdr[ui_px + 1u], 255u);
        CHECK_EQ(sdr[ui_px + 2u], 255u);
    }

    // Verify strictly monotonic sub-frame motion from ~80.0 (t=0.0) -> ~88.0 (t=1.0)
    CHECK_NEAR(centroids[0], 80.0, 1.0);
    CHECK_NEAR(centroids[1], 82.0, 1.2);
    CHECK_NEAR(centroids[2], 84.0, 1.2);
    CHECK_NEAR(centroids[3], 86.0, 1.2);
    CHECK_NEAR(centroids[4], 88.0, 1.0);
    for (int i = 0; i < 4; ++i) {
        CHECK_TRUE(centroids[i] + 1.0 < centroids[i + 1]);
    }

    // Verify Next-Gen Post-FX (AuthenticPlus: GTAO + Bloom + DLAA) + VRR explicit present_alpha pacing
    // produces strictly repeatable, zero-history-corruption sub-frames across 3+ guest frames!
    vm.set_postfx_config(make_postfx_preset(PostFxPreset::AuthenticPlus));
    current_box_x = 80.0f; // Frame 2: +8 px from Frame 1 (72 -> 80, inner cyan 88 -> 96)
    (void)vm.step_frame(0u, true, 0.25f, false);
    CHECK_EQ(vm.frame_index(), 3u);

    std::vector<uint8_t> sub_50_first, sub_50_second, sub_75;
    CHECK_TRUE(vm.step_interpolated_subframe(0.50f, false));
    CHECK_TRUE(vm.readback_final_sdr_rgba8(sub_50_first));
    CHECK_TRUE(vm.step_interpolated_subframe(0.75f, false));
    CHECK_TRUE(vm.readback_final_sdr_rgba8(sub_75));
    // Replaying alpha=0.50f MUST be bit-identical (zero GI double-EMA & zero DLAA history mutation!)
    CHECK_TRUE(vm.step_interpolated_subframe(0.50f, false));
    CHECK_TRUE(vm.readback_final_sdr_rgba8(sub_50_second));
    CHECK_TRUE(sub_50_first == sub_50_second);
    // And centroid at 0.75 must lie strictly right of 0.50 within [Frame 1 (88) .. Frame 2 (96)]
    const double c_pfx_50 = measure_box_centroid_x(sub_50_first);
    const double c_pfx_75 = measure_box_centroid_x(sub_75);
    CHECK_NEAR(c_pfx_50, 92.0, 1.5);
    CHECK_NEAR(c_pfx_75, 94.0, 1.5);
    CHECK_TRUE(c_pfx_50 + 1.0 < c_pfx_75);

    // Regression (/analise Must #1): 3-frame VkFrameGraph execute_frame(..., advance_history=false -> true)
    // must interpolate Frame 2 across [Frame 1, Frame 2] (1-frame gap, NOT 2-frame gap [Frame 0, Frame 2])!
    {
        auto& fg = vm.frame_graph();
        auto& gs = vm.gs_renderer();
        fg.set_postfx_config(make_postfx_preset(PostFxPreset::Off));
        fg.set_runtime_options(HdrOutputMode::Sdr, 200.0f, 1000.0f, SmoothMotionMode::On,
                               WidescreenMode::Aspect4_3, 4.0f / 3.0f);
        fg.reset_history();

        auto render_frame_img = [&](float bx, VkImage& out_img) {
            CHECK_TRUE(gs.select_framebuffer(0u, 4u, 0x00u, 0x0200u, W, H, 0x31u));
            CHECK_TRUE(gs.clear_active_framebuffer(0x80221612u));
            ps2::gs_vk::GsContextRegs r{};
            r.zte_enabled = false;
            r.zmsk        = true;
            gs.submit_sprite(r, make_vtx(bx, 40.0f, 100.0f, pack_rgba(240u, 90u, 40u, 0x80u)),
                             make_vtx(bx + 32.0f, 72.0f, 100.0f, pack_rgba(240u, 90u, 40u, 0x80u)), 0.0f, 0.0f);
            gs.submit_sprite(r, make_vtx(bx + 8.0f, 48.0f, 100.0f, pack_rgba(40u, 235u, 240u, 0x80u)),
                             make_vtx(bx + 24.0f, 64.0f, 100.0f, pack_rgba(40u, 235u, 240u, 0x80u)), 0.0f, 0.0f);
            VkImageView iv = VK_NULL_HANDLE;
            uint32_t pw = 0u, ph = 0u;
            CHECK_TRUE(gs.prepare_present_frame(0u, 4u, 0x00u, W, H, out_img, iv, pw, ph));
        };

        VkImage f0 = VK_NULL_HANDLE, f1 = VK_NULL_HANDLE, f2 = VK_NULL_HANDLE;
        render_frame_img(60.0f, f0); // inner cyan center = 76
        CHECK_TRUE(fg.execute_frame(f0, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 1.0f, true));
        render_frame_img(68.0f, f1); // inner cyan center = 84
        CHECK_TRUE(fg.execute_frame(f1, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 1.0f, true));
        render_frame_img(76.0f, f2); // inner cyan center = 92
        // Frame 2 sub-frame (advance_history=false) MUST interpolate [f1=84, f2=92] -> midpoint 88 (NOT [f0=76, f2=92] -> 84!)
        CHECK_TRUE(fg.execute_frame(f2, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 0.5f, false));
        std::vector<uint8_t> f2_mid;
        CHECK_TRUE(fg.readback_final_sdr_rgba8(f2_mid));
        CHECK_NEAR(measure_box_centroid_x(f2_mid), 88.0, 1.5);
        // Second Frame 2 sub-frame + commit (advance_history=true) still interpolates [f1=84, f2=92] -> 90 at alpha=0.75!
        CHECK_TRUE(fg.execute_frame(f2, W, H, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_NULL_HANDLE, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED, 0.75f, true));
        std::vector<uint8_t> f2_75;
        CHECK_TRUE(fg.readback_final_sdr_rgba8(f2_75));
        CHECK_NEAR(measure_box_centroid_x(f2_75), 90.0, 1.5);
    }

    // Live runtime toggle back to Off + clamp out-of-range alpha cleanly
    vm.set_smooth_motion_mode(SmoothMotionMode::Off);
    CHECK_EQ(vm.smooth_motion_mode(), SmoothMotionMode::Off);
    CHECK_TRUE(vm.step_interpolated_subframe(2.5f, false));
    CHECK_EQ(vm.frame_index(), 3u);

    CHECK_EQ(vm.gs_renderer().validation_error_count(), 0u);
    vm.shutdown();
}

// ============================================================================
// Test 5: Async Multicore FrameGraph Worker Multi-Frame Parity & QA Dump
// ============================================================================
void test_async_frame_graph_worker_parity() {
    std::cout << "[Test 5] Async Multicore FrameGraph Worker Parity, Sync & QA Dump...\n";
    using namespace ps2::host;

    constexpr uint32_t W = 256u;
    constexpr uint32_t H = 128u;

    auto make_cfg = [&](bool async_worker) {
        VmBootConfig cfg{};
        cfg.fb_width                 = W;
        cfg.fb_height                = H;
        cfg.upscale_factor           = 1.0f;
        cfg.widescreen               = WidescreenMode::Aspect4_3;
        cfg.smooth_motion            = SmoothMotionMode::On;
        cfg.postfx                   = make_postfx_preset(PostFxPreset::AuthenticPlus);
        cfg.headless                 = true;
        cfg.enable_vulkan            = true;
        cfg.enable_validation        = true;
        cfg.async_frame_graph_worker = async_worker;
        cfg.enable_audio_sink        = false;
        cfg.shader_dir               = PS2_SHADER_BIN_DIR;
        return cfg;
    };

    auto vm_sync_ptr  = std::make_unique<Ps2VmRuntime>();
    auto vm_async_ptr = std::make_unique<Ps2VmRuntime>();
    auto& vm_sync     = *vm_sync_ptr;
    auto& vm_async    = *vm_async_ptr;
    CHECK_TRUE(vm_sync.init(make_cfg(false)));
    CHECK_TRUE(vm_async.init(make_cfg(true)));
    CHECK_TRUE(!vm_sync.is_async_frame_graph_worker_active());
    CHECK_TRUE(vm_async.is_async_frame_graph_worker_active());

    auto attach_scene_cb = [&](Ps2VmRuntime& vm) {
        vm.set_vblank_callback([&](Ps2VmRuntime& rt, uint64_t frame_i) {
            const float bx = 48.0f + static_cast<float>(frame_i % 6u) * 8.0f;
            submit_gif_sprite(rt, 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                              1000u, pack_rgba(24u, 28u, 42u, 0x80u),
                              static_cast<uint32_t>(ps2::gif::RecompDrawTag::Default), true);
            submit_gif_sprite(rt, bx, 36.0f, bx + 36.0f, 92.0f,
                              500000u, pack_rgba(235u, 110u, 40u, 0x80u),
                              static_cast<uint32_t>(ps2::gif::RecompDrawTag::Default), true);
            submit_gif_sprite(rt, 12.0f, 12.0f, 36.0f, 36.0f,
                              100u, pack_rgba(240u, 240u, 240u, 0x80u),
                              static_cast<uint32_t>(ps2::gif::RecompDrawTag::UI_2D), false);
        });
    };
    attach_scene_cb(vm_sync);
    attach_scene_cb(vm_async);

    for (uint32_t f = 0u; f < 6u; ++f) {
        (void)vm_sync.step_frame(0u, true);
        (void)vm_async.step_frame(0u, true);

        if (f == 2u) {
            // Exercise deterministic drain before live Post-FX mutation + readback
            std::vector<uint8_t> s3, a3;
            CHECK_TRUE(vm_sync.readback_final_sdr_rgba8(s3));
            CHECK_TRUE(vm_async.readback_final_sdr_rgba8(a3));
            CHECK_TRUE(s3 == a3);

            PostFxConfig pfx = make_postfx_preset(PostFxPreset::UltraNextGen);
            vm_sync.set_postfx_config(pfx);
            vm_async.set_postfx_config(pfx);
        }
    }

    vm_async.wait_async_present_idle();
    CHECK_EQ(vm_async.async_present_jobs_completed(), 6u);
    CHECK_TRUE(vm_async.async_present_last_ok());

    std::vector<uint8_t> sync_final, async_final;
    CHECK_TRUE(vm_sync.readback_final_sdr_rgba8(sync_final));
    CHECK_TRUE(vm_async.readback_final_sdr_rgba8(async_final));
    CHECK_EQ(sync_final.size(), static_cast<std::size_t>(W) * H * 4u);
    CHECK_TRUE(sync_final == async_final);

    // Sub-frame interpolation after async worker completion also matches bit-for-bit
    CHECK_TRUE(vm_sync.step_interpolated_subframe(0.25f, false));
    CHECK_TRUE(vm_async.step_interpolated_subframe(0.25f, false));
    std::vector<uint8_t> sync_sub, async_sub;
    CHECK_TRUE(vm_sync.readback_final_sdr_rgba8(sync_sub));
    CHECK_TRUE(vm_async.readback_final_sdr_rgba8(async_sub));
    CHECK_TRUE(sync_sub == async_sub);

    // QA dump under async_frame_graph_worker = true must synchronize cleanly without validation errors
    TempDirGuard tmp("ps2_phase9a_async_qa");
    QaDumpConfig qcfg{};
    qcfg.dump_dir     = tmp.dir.string();
    qcfg.scene_id     = "phase9a_async_smoke";
    qcfg.scene_static = false;
    std::string qa_err;
    CHECK_TRUE(vm_async.capture_qa_dump(qcfg, 2u, qa_err));
    CHECK_TRUE(std::filesystem::exists(tmp.dir / "manifest.json"));

    CHECK_EQ(vm_sync.gs_renderer().validation_error_count(), 0u);
    CHECK_EQ(vm_async.gs_renderer().validation_error_count(), 0u);

    vm_sync.shutdown();
    vm_async.shutdown();
    // Idempotent second shutdown must not deadlock or crash
    vm_async.shutdown();
}
#endif

} // namespace

int main() {
    test_vu1_microcode_generation_counter();
    test_split_rate_camera_interpolator();
#if PS2_HAS_VULKAN_HEADERS
    test_fast_rop_2d_fade_and_psmz32_parity();
    test_live_smooth_motion_and_subframes();
    test_async_frame_graph_worker_parity();
#endif

    if (g_failures == 0) {
        std::cout << "[PASS] ps2_phase9a_perf_splitrate_tests: ALL TESTS PASSED.\n";
        return 0;
    }
    std::cerr << "[FAIL] ps2_phase9a_perf_splitrate_tests: " << g_failures << " failure(s).\n";
    return 1;
}
