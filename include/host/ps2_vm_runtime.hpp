// include/host/ps2_vm_runtime.hpp
// Unified Commercial-ELF PlayStation 2 Virtual Machine Runtime for PS2Recomp-Next.
// Connects FastMemArena (4 GiB MMU), FlatFnTable, EeKernel (10-ch DMAC + SIF bridge),
// IopSubsystem (HLE + .IRX + R3000aMiniJit + CdvdVfs + McServ + PadMan + Spu2Avx2 4-bus),
// VIF1 AVX2 -> VU1 AOT / Vu1MicroJit -> XGKICK PATH1 / DIRECT PATH2 / GIF PATH3 ->
// GsRegisterFile + VkGsRenderer (isolated transparent UI_2D plane) -> VkFrameGraph ->
// VkWindowHost / VkSwapchainPresenter / AudioSink / QaDumper / BenchHarness +
// zero-FFmpeg MpegHleBridge (PssDemuxer + Mpeg2IpuDecoder AVX2) + HookRegistry.
#pragma once

#include "common/spsc_queue.hpp"
#include "ee/dmac_walker.hpp"
#include "ee/ee_kernel.hpp"
#include "ee/fastmem_arena.hpp"
#include "ee/flat_fn_table.hpp"
#include "ee/r5900_runtime_ops.hpp"
#include "gif/semantic_tags.hpp"
#include "gs_vk/gs_state.hpp"
#include "gs_vk/vk_gs_renderer.hpp"
#include "host/audio_sink.hpp"
#include "host/pss_ipu_decoder.hpp"
#include "host/qa_dump.hpp"
#include "host/vk_frame_graph.hpp"
#include "host/vk_swapchain_host.hpp"
#include "iop_hle/iop_subsystem.hpp"
#include "sdk/hook_registry.hpp"
#include "vif_vu1/vif1_unpack.hpp"
#include "vif_vu1/vu1_context.hpp"
#include "vif_vu1/vu1_micro_jit.hpp"
#include "vif_vu1/vu1_scene_probe.hpp"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ps2::host {

// ============================================================================
// MpegHleBridge: Zero-FFmpeg Sony libmpeg / IPU HLE over PssDemuxer + Mpeg2IpuDecoder
// Outputs Sony sceIpuRGB32 16x16 RGBA32 macroblocks directly into EE RDRAM.
// ============================================================================
class MpegHleBridge {
public:
    MpegHleBridge() = default;

    void reset() noexcept;

    [[nodiscard]] bool load_pss_memory(const uint8_t* data, std::size_t size, std::string& out_error);
    [[nodiscard]] bool load_pss_file(const std::string& path, std::string& out_error);

    // Appends raw MPEG-2 Video Elementary Stream bytes (Sony sceMpegAddBs)
    void push_bs(const uint8_t* es_bytes, std::size_t len);

    // Decodes next RGBA8 frame in linear scanline order
    [[nodiscard]] bool decode_next_frame(DecodedVideoFrame& out_frame);

    // Decodes next video frame and packs Sony sceIpuRGB32 16x16 RGBA32 macroblocks into EE RDRAM
    [[nodiscard]] bool decode_rgb32_macroblocks(uint8_t*    ee_rdram,
                                                std::size_t rdram_size,
                                                uint32_t    guest_dst_addr,
                                                uint32_t    max_bytes,
                                                uint32_t&   out_width,
                                                uint32_t&   out_height,
                                                uint32_t&   out_mb_count);

    // Drains decoded .PSS 48 kHz stereo IEEE Float32 audio into out_lr
    std::size_t pull_audio_f32(float* out_lr, std::size_t max_frames) noexcept;

    [[nodiscard]] std::size_t queued_video_frames() const noexcept { return video_queue_.size(); }
    [[nodiscard]] std::size_t queued_audio_frames() const noexcept {
        return (audio_pcm_f32_.size() / 2u) - audio_read_frame_;
    }
    [[nodiscard]] uint32_t video_width() const noexcept  { return last_width_; }
    [[nodiscard]] uint32_t video_height() const noexcept { return last_height_; }

    void set_deblock_enabled(bool enabled) noexcept { decoder_.set_deblock_enabled(enabled); }
    [[nodiscard]] bool deblock_enabled() const noexcept { return decoder_.deblock_enabled(); }

private:
    void flush_es_into_queue();

    PssDemuxer                     demuxer_{};
    Mpeg2IpuDecoder                decoder_{};
    std::vector<uint8_t>           es_buffer_{};
    std::deque<DecodedVideoFrame>  video_queue_{};
    std::vector<float>             audio_pcm_f32_{};
    std::size_t                    audio_read_frame_ = 0u;
    uint32_t                       last_width_       = 0u;
    uint32_t                       last_height_      = 0u;
};

// ============================================================================
// Ps2VmRuntime Configuration, Load Metadata & Frame Telemetry
// ============================================================================
struct VmBootConfig {
    std::string      window_title      = "PS2Recomp-Next";
    uint32_t         fb_width          = 640u;
    uint32_t         fb_height         = 448u;
    float            upscale_factor    = 1.0f;
    WidescreenMode   widescreen        = WidescreenMode::Aspect4_3;
    float            widescreen_aspect = 4.0f / 3.0f;
    HdrOutputMode    hdr_mode          = HdrOutputMode::Sdr;
    float            paper_white_nits  = 200.0f;
    float            peak_nits         = 1000.0f;
    SmoothMotionMode smooth_motion     = SmoothMotionMode::Off;
    PostFxConfig     postfx{};
    bool             headless          = true;
    bool             hidden_window     = false;
    bool             enable_vulkan     = true;
    bool             enable_validation        = false;
    bool             enable_fast_rop          = true;
    bool             async_frame_graph_worker = false;
    bool             enable_audio_sink        = true;
    AudioBackendKind audio_backend     = AudioBackendKind::Null;
    std::string      shader_dir{};
    std::string      pipeline_cache_path{};
    std::string      hd_pack_dir{};
    bool             hd_pack_sync_load = false;
    std::string      disc_root_or_image{}; // Host extracted dir (overlay VFS) or .iso/.bin/.cue/.chd
    std::string      disc_overlay_dir{};   // Optional mod/L10N overlay dir on top of disc image
    std::string      mc0_folder_dir{};     // Optional shared virtual folder Memory Card 0 (e.g. mc0/)
    std::string      mc1_folder_dir{};     // Optional virtual folder Memory Card 1
    uint32_t         initial_gp        = 0u; // 0 = auto-recover via ElfAnalyzer
    uint32_t         root_stack_top    = 0x01FFF000u;
    int32_t          root_stack_size   = 0x00020000;
    std::size_t      dma_arena_bytes   = 16u * 1024u * 1024u; // 16 MiB per-frame DMA snapshot arena
};

struct ElfLoadInfo {
    bool        ok              = false;
    std::string error{};
    uint32_t    entry_pc        = 0u;
    uint32_t    initial_gp      = 0u;
    uint32_t    min_vaddr       = 0u;
    uint32_t    max_loaded_end  = 0u;
    uint32_t    heap_start      = 0u;
    uint32_t    heap_end        = 0u;
    int32_t     root_tid        = 0;
    uint32_t    segments_loaded = 0u;
};

struct VmFrameStats {
    uint64_t vblank_index       = 0u;
    uint64_t ee_cycles_ran      = 0u;
    uint64_t gif_packets        = 0u;
    uint64_t xgkick_packets     = 0u;
    uint64_t primitives_drawn   = 0u;
    uint64_t ui_primitives      = 0u;
    uint64_t vram_uploads       = 0u;
    uint64_t sif_rpc_calls      = 0u;
    uint64_t vu1_kicks          = 0u;
    uint64_t audio_frames_mixed = 0u;
    uint32_t scene_w            = 0u;
    uint32_t scene_h            = 0u;
    uint32_t ui_w               = 0u;
    uint32_t ui_h               = 0u;
};

struct SifCmdHeader {
    uint32_t psize_dsize = 0u;
    uint32_t dest        = 0u;
    uint32_t cid         = 0u;
    uint32_t opt         = 0u;
};
static_assert(sizeof(SifCmdHeader) == 16u);

struct SifRpcRendPkt {
    SifCmdHeader hdr{};
    int32_t      rec_id   = 0;
    uint32_t     pkt_addr = 0u;
    int32_t      rpc_id   = 0;
    uint32_t     client   = 0u;
    uint32_t     cid      = 0u;
    uint32_t     server   = 0u;
    uint32_t     buff     = 0u;
    uint32_t     cbuff    = 0u;
    uint32_t     pad[4]{};
};
static_assert(sizeof(SifRpcRendPkt) == 64u);

// ============================================================================
// Ps2VmRuntime: Unified Commercial-ELF Execution Engine for PS2Recomp-Next
// ============================================================================
class Ps2VmRuntime {
public:
    // Isolated transparent UI_2D virtual framebuffer block pointer (>= 0x4000u, strictly outside 4 MiB guest GS VRAM)
    static constexpr uint32_t kUiVirtualFbp = 0x8000u;
    static constexpr uint32_t kUiVirtualZbp = 0x9800u;

    using Vu1KickCallback        = std::function<bool(Ps2VmRuntime& vm, uint16_t entry_pc, bool is_mscnt, uint16_t vu_top, uint16_t vu_itop)>;
    using FrameUiOverlayCallback = std::function<void(Ps2VmRuntime& vm)>;
    using VblankCallback         = std::function<void(Ps2VmRuntime& vm, uint64_t vblank_idx)>;

    Ps2VmRuntime();
    ~Ps2VmRuntime() noexcept;

    Ps2VmRuntime(const Ps2VmRuntime&)            = delete;
    Ps2VmRuntime& operator=(const Ps2VmRuntime&) = delete;

    [[nodiscard]] bool init(const VmBootConfig& cfg);
    void               shutdown() noexcept;
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool is_vulkan_initialized() const noexcept { return vulkan_initialized_; }
    [[nodiscard]] bool quit_requested() const noexcept { return quit_requested_; }

    // ELF32-MIPS PT_LOAD loader into FastMemArena + heap setup + $gp recovery + root EE thread creation
    [[nodiscard]] ElfLoadInfo load_elf_memory(const uint8_t* elf_bytes, std::size_t elf_size);
    [[nodiscard]] ElfLoadInfo load_elf_file(const std::filesystem::path& elf_path);

    // Executes 1 deterministic NTSC VBlank (EE Kernel + IOP/SPU2 + AudioSink + Vulkan FrameGraph / Swapchain).
    // Optional `present_alpha >= 0` overrides Smooth Motion interpolation alpha for monotonic 120-240 Hz VRR pacing,
    // and `present_to_swapchain = false` prepares FrameGraph state without presenting yet.
    [[nodiscard]] VmFrameStats step_frame(uint64_t ee_cycles            = ps2::ee::kVblankPeriodEeCycles,
                                          bool     run_present          = true,
                                          float    present_alpha        = -1.0f,
                                          bool     present_to_swapchain = true);

    // 120-240 Hz VRR sub-frame presentation: replays lightweight FrameGraph interp+compose without advancing guest VBlanks
    [[nodiscard]] bool step_interpolated_subframe(float interp_alpha, bool present_to_swapchain = true);

    // Live runtime Smooth Motion toggle (propagates immediately to VkFrameGraph without rebooting)
    void set_smooth_motion_mode(SmoothMotionMode mode) noexcept;
    [[nodiscard]] SmoothMotionMode smooth_motion_mode() const noexcept { return cfg_.smooth_motion; }

    // Async FrameGraph/present worker synchronization & telemetry
    void wait_async_present_idle() const noexcept;
    [[nodiscard]] bool     is_async_frame_graph_worker_active() const noexcept;
    [[nodiscard]] uint64_t async_present_jobs_completed() const noexcept;
    [[nodiscard]] bool     async_present_last_ok() const noexcept;

    // O(1) VU1 microcode generation counter (incremented on VIF1 MPG writes, ELF load, and VM init/reset)
    [[nodiscard]] uint64_t vu1_micro_mem_generation() const noexcept { return vu1_micro_mem_gen_; }

    // Direct graphics packet submission (callable from DMAC callbacks, hooks, or tests)
    void process_gif_packet(const uint8_t* data, std::size_t byte_len, uint32_t draw_tag);
    void process_xgkick_packet(const ps2::vu1::XgkickParsedPacket& pkt, uint32_t draw_tag);

    // Callbacks for game-specific VU1 AOT dispatch, NativeMenuKit UI_2D overlays, and per-VBlank hooks
    void set_vu1_kick_callback(Vu1KickCallback cb) { vu1_kick_cb_ = std::move(cb); }
    void set_ui_overlay_callback(FrameUiOverlayCallback cb) { ui_overlay_cb_ = std::move(cb); }
    void set_vblank_callback(VblankCallback cb) { vblank_cb_ = std::move(cb); }

    // Lazily activates and clears (once per VBlank) the isolated transparent UI_2D virtual framebuffer
    void ensure_ui_target_selected() { ensure_target_selected(true); }

    // Runtime opaque helper: extracts Ps2VmRuntime* from RecompRuntimeCtx* passed to AOT shards & HookRegistry
    [[nodiscard]] static Ps2VmRuntime* from_runtime_opaque(void* runtime_opaque) noexcept {
        if (runtime_opaque == nullptr) return nullptr;
        auto* rctx = static_cast<ps2::ee::aot::RecompRuntimeCtx*>(runtime_opaque);
        return static_cast<Ps2VmRuntime*>(rctx->user);
    }
    [[nodiscard]] ps2::ee::aot::RecompRuntimeCtx* recomp_runtime_ctx() noexcept { return &recomp_ctx_; }

    // QA dump capture & final SDR readback helpers
    [[nodiscard]] bool capture_qa_dump(const QaDumpConfig& qcfg, uint32_t num_frames, std::string& out_error);
    [[nodiscard]] bool readback_final_sdr_rgba8(std::vector<uint8_t>& out_rgba) const;

    // Runtime Next-Gen Post-FX configuration (propagates immediately to VkFrameGraph)
    void set_postfx_config(const PostFxConfig& postfx) noexcept;
    [[nodiscard]] const PostFxConfig& postfx_config() const noexcept { return cfg_.postfx; }

    // Runtime Hi-Fi SPU2 Audio & .PSS Deblock synchronization helpers
    void set_spu2_hifi_audio(bool  hifi_polyphase_sinc,
                             bool  binaural_crossfeed,
                             float binaural_strength = 0.18f) noexcept;
    void set_pss_deblock_enabled(bool enabled) noexcept;
    void sync_audio_and_postfx_settings(const PostFxConfig& postfx,
                                        bool                spu2_hifi_sinc,
                                        bool                headphone_binaural,
                                        float               binaural_strength = 0.18f) noexcept;

    // Subsystem accessors
    [[nodiscard]] ps2::ee::FastMemArena&           arena() noexcept { return arena_; }
    [[nodiscard]] const ps2::ee::FastMemArena&     arena() const noexcept { return arena_; }
    [[nodiscard]] ps2::ee::FlatFnTable&            fn_table() noexcept { return fn_table_; }
    [[nodiscard]] const ps2::ee::FlatFnTable&      fn_table() const noexcept { return fn_table_; }
    [[nodiscard]] ps2::ee::EeKernel&               kernel() noexcept { return kernel_; }
    [[nodiscard]] const ps2::ee::EeKernel&         kernel() const noexcept { return kernel_; }
    [[nodiscard]] ps2::iop::IopSubsystem&          iop() noexcept { return iop_; }
    [[nodiscard]] const ps2::iop::IopSubsystem&    iop() const noexcept { return iop_; }
    [[nodiscard]] ps2::sdk::HookRegistry&          hooks() noexcept { return hooks_; }
    [[nodiscard]] const ps2::sdk::HookRegistry&    hooks() const noexcept { return hooks_; }
    [[nodiscard]] ps2::vif1::VIF1State&            vif1_state() noexcept { return vif1_state_; }
    [[nodiscard]] ps2::vif1::Vu1SceneProbe&        vu1_scene_probe() noexcept { return vu1_scene_probe_; }
    [[nodiscard]] const ps2::vif1::Vu1SceneProbe&  vu1_scene_probe() const noexcept { return vu1_scene_probe_; }
    [[nodiscard]] ps2::vu1::VU1Context&            vu1_ctx() noexcept { return vu1_ctx_; }
    [[nodiscard]] ps2::vu1::Vu1MicroJit&           vu1_jit() noexcept { return vu1_jit_; }
    [[nodiscard]] ps2::gs_vk::GsRegisterFile&      gs_regs() noexcept { return gs_regs_; }
    [[nodiscard]] const ps2::gs_vk::GsRegisterFile& gs_regs() const noexcept { return gs_regs_; }
    [[nodiscard]] AudioSink&                       audio_sink() noexcept { return audio_sink_; }
    [[nodiscard]] MpegHleBridge&                   mpeg() noexcept { return mpeg_; }
    [[nodiscard]] const MpegHleBridge&             mpeg() const noexcept { return mpeg_; }
    [[nodiscard]] BenchHarness&                    bench() noexcept { return bench_; }
    [[nodiscard]] const VmBootConfig&              config() const noexcept { return cfg_; }
    [[nodiscard]] uint64_t                         frame_index() const noexcept { return frame_index_; }
    [[nodiscard]] const std::vector<uint16_t>&     last_xgkick_addrs() const noexcept { return last_xgkick_addrs_; }

#if PS2_HAS_VULKAN_HEADERS
    [[nodiscard]] ps2::gs_vk::VkGsRenderer&          gs_renderer() noexcept { return gs_renderer_; }
    [[nodiscard]] const ps2::gs_vk::VkGsRenderer&    gs_renderer() const noexcept { return gs_renderer_; }
    [[nodiscard]] const ps2::gs_vk::VkGsTelemetry&   last_gs_telemetry() const noexcept { return last_gs_telemetry_; }
    [[nodiscard]] VkFrameGraph&                      frame_graph() noexcept { return frame_graph_; }
    [[nodiscard]] const VkFrameGraph&                frame_graph() const noexcept { return frame_graph_; }
    [[nodiscard]] VkWindowHost&                      window_host() noexcept { return window_host_; }
    [[nodiscard]] VkSwapchainPresenter&              swapchain() noexcept { return swapchain_; }
#endif

private:
    void wire_runtime_callbacks() noexcept;
    void mount_configured_storage();
    void start_async_present_worker();
    void stop_async_present_worker() noexcept;
    void drain_async_present_and_recreate() noexcept;

    // EE DMAC channel handler trampoline (VIF1 / GIF / SIF1 / fromSPR / toSPR)
    static bool on_ee_dmac_start(void* user, ps2::ee::EeKernel& kernel,
                                 ps2::ee::DmaChannelId ch, ps2::ee::DmaChannelRegs& regs);
    bool handle_ee_dmac_start(ps2::ee::DmaChannelId ch, ps2::ee::DmaChannelRegs& regs);

    // Sony SIFCmd / SIFRPC bridge callbacks from EeKernel
    static int32_t  on_sif_set_dma_trampoline(void* user, ps2::ee::EeKernel& kernel,
                                              ps2::ee::EEContext& ctx, uint32_t sdd_addr,
                                              uint32_t count, bool from_irq);
    static int32_t  on_sif_set_reg_trampoline(void* user, uint32_t reg, uint32_t val);
    static uint32_t on_sif_get_reg_trampoline(void* user, uint32_t reg);
    static void     on_sif_set_dchain_trampoline(void* user);

    int32_t  handle_sif_set_dma(ps2::ee::EEContext& ctx, uint32_t sdd_addr, uint32_t count, bool from_irq);
    int32_t  handle_sif_set_reg(uint32_t reg, uint32_t val) noexcept;
    uint32_t handle_sif_get_reg(uint32_t reg) const noexcept;
    void     handle_sif_cmd_packet(const uint8_t* pkt_data, std::size_t pkt_size,
                                   uint32_t prev_ee_src, uint32_t prev_size);
    void     deliver_sif_rend(int32_t rec_id, uint32_t pkt_addr, int32_t rpc_id,
                              uint32_t client_cd_addr, uint32_t orig_cid,
                              uint32_t server_handle, uint32_t iop_buff);
    void     pump_pending_sif_rend();
    int32_t  handle_loadfile_rpc(uint32_t rpc_func_no, uint32_t ee_send_addr, uint32_t send_size,
                                 uint32_t ee_recv_addr, uint32_t recv_size);

    // VIF1 / VU1 / XGKICK trampolines
    static void on_vif1_mpg(void* user, uint16_t dst_pc, const uint64_t* code64, uint32_t count);
    static void on_vif1_mscal(void* user, uint16_t entry_pc, bool is_mscnt, uint16_t vu_top, uint16_t vu_itop);
    static void on_vif1_direct(void* user, const uint8_t* gif_data, uint32_t byte_len, bool is_hl);
    static void on_vif1_unpack(void* user, uint32_t vifcode, uint16_t dst_addr, uint32_t num_qw, const __m128i* vu_mem_qwords);
    static void on_vu1_xgkick(void* user, const ps2::vu1::VU1Context& ctx, uint16_t kick_addr);

    // GIF register, VRAM upload & 7-primitive assembly helpers
    void handle_gs_reg_write(uint8_t reg_addr, uint64_t val);
    void process_gs_reg64(uint8_t reg_addr, uint64_t val, uint32_t draw_tag);
    void flush_vram_image_upload();
    void push_gif_vertex(const ps2::gs_vk::GsVertexHighRes& vtx, bool drawing_kick, uint32_t draw_tag);
    void emit_assembled_primitive(uint32_t draw_tag);
    void ensure_target_selected(bool is_ui);
    static void on_lazy_ui_overlay_draw(void* user);

    VmBootConfig cfg_{};
    bool         initialized_        = false;
    bool         vulkan_initialized_ = false;
    bool         quit_requested_     = false;

    // Core EE + IOP + SDK Subsystems
    ps2::ee::FastMemArena        arena_{};
    ps2::ee::FlatFnTable         fn_table_{};
    ps2::ee::EeKernel            kernel_;
    ps2::iop::IopSubsystem       iop_{};
    ps2::sdk::HookRegistry       hooks_{};
    ps2::ee::aot::RecompRuntimeCtx recomp_ctx_{};

    // VIF1 + VU1 + Per-Frame Linear DMA Snapshot Arena
    ps2::vif1::VIF1State           vif1_state_{};
    ps2::vif1::Vu1SceneProbe       vu1_scene_probe_{};
    ps2::vu1::VU1Context           vu1_ctx_{};
    ps2::vu1::Vu1MicroJit          vu1_jit_{};
    std::vector<uint8_t>           dma_arena_backing_{};
    ps2::runtime::FrameLinearArena dma_frame_arena_{};
    std::vector<uint16_t>          last_xgkick_addrs_{};
    uint32_t                       active_vif_draw_tag_ = 0u;
    uint64_t                       vu1_micro_mem_gen_   = 1u;

    // GS Register State + Persistent GIF Streaming / Primitive Assembly State
    ps2::gs_vk::GsRegisterFile            gs_regs_{};
    float                                 gif_cur_s_    = 0.0f;
    float                                 gif_cur_t_    = 0.0f;
    float                                 gif_cur_q_    = 1.0f;
    uint32_t                              gif_cur_rgba_ = 0x80808080u;
    uint32_t                              gif_cur_fog_  = 0xFFu;
    bool                                  gif_use_uv_   = false;
    std::array<ps2::gs_vk::GsVertexHighRes, 4u> prim_q_{};
    uint32_t                              prim_q_count_ = 0u;
    uint32_t                              strip_parity_ = 0u;
    std::vector<uint8_t>                  image_accum_{};
    std::size_t                           image_expected_bytes_    = 0u;
    std::size_t                           gif_img_remaining_bytes_ = 0u;

    // World vs UI_2D Framebuffer Tracking
    uint32_t last_world_fbp_          = 0u;
    uint32_t last_world_fbw_          = 10u;
    uint32_t last_world_psm_          = 0u;
    uint32_t last_world_w_            = 640u;
    uint32_t last_world_h_            = 448u;
    bool     world_fb_touched_        = false;
    bool     ui_fb_cleared_this_frame_ = false;
    bool     ui_fb_touched_this_frame_ = false;
    bool     target_is_ui_            = false;

    // SIFCmd / SIFRPC Bridge State
    std::array<uint32_t, 32u> sif_regs_{};
    std::array<uint32_t, 32u> sif_sys_regs_{};
    uint32_t                  ee_sif_cmd_buf_addr_  = 0u;
    int32_t                   next_sif_dma_id_      = 1;
    uint32_t                  last_sif_data_ee_src_ = 0u;
    uint32_t                  last_sif_data_size_   = 0u;
    std::unordered_map<uint32_t, uint32_t>                        bound_server_to_sid_{};
    std::unordered_map<uint32_t, uint32_t>                        bound_client_to_sid_{};
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>>   iop_dest_to_ee_src_{};
    std::deque<SifRpcRendPkt>                                     pending_sif_rend_queue_{};

    // Host Graphics, Window, Audio, FMV & Bench
    AudioSink     audio_sink_{};
    MpegHleBridge mpeg_{};
    BenchHarness  bench_{};
    std::array<float, 800u * 2u> spu2_mix_f32_{};

#if PS2_HAS_VULKAN_HEADERS
    struct AsyncPresentJob {
        VkImage                      scene_img         = VK_NULL_HANDLE;
        uint32_t                     scene_w           = 0u;
        uint32_t                     scene_h           = 0u;
        VkImage                      ui_img            = VK_NULL_HANDLE;
        uint32_t                     ui_w              = 0u;
        uint32_t                     ui_h              = 0u;
        ps2::gs_vk::PresentDepthInfo depth_info{};
        float                        interp_alpha          = 1.0f;
        bool                         advance_history       = true;
        bool                         present_swapchain     = false;
        bool                         has_dynamic_light_dir = false;
        std::array<float, 3>         dynamic_light_dir     = {0.420956f, 0.821867f, 0.390888f};
    };

    void async_present_worker_loop() noexcept;
    void submit_async_present_job(const AsyncPresentJob& job) noexcept;

    ps2::gs_vk::VkGsRenderer     gs_renderer_{};
    ps2::gs_vk::VkGsTelemetry    last_gs_telemetry_{};
    VkFrameGraph                 frame_graph_{};
    VkWindowHost                 window_host_{};
    VkSwapchainPresenter         swapchain_{};
    VkSurfaceKHR                 surface_          = VK_NULL_HANDLE;
    VkImage                      last_scene_img_   = VK_NULL_HANDLE;
    uint32_t                     last_scene_w_     = 0u;
    uint32_t                     last_scene_h_     = 0u;
    VkImage                      last_ui_img_      = VK_NULL_HANDLE;
    uint32_t                     last_ui_w_        = 0u;
    uint32_t                     last_ui_h_        = 0u;
    ps2::gs_vk::PresentDepthInfo last_world_depth_{};

    std::thread                     async_present_thread_{};
    mutable std::mutex              async_present_mtx_{};
    mutable std::condition_variable async_present_cv_{};
    mutable std::condition_variable async_present_idle_cv_{};
    bool                            async_present_stop_             = false;
    bool                            async_present_has_job_          = false;
    bool                            async_present_in_flight_        = false;
    bool                            async_present_last_ok_          = true;
    bool                            async_swapchain_needs_recreate_ = false;
    uint64_t                        async_present_completed_        = 0u;
    AsyncPresentJob                 async_present_job_{};
#endif

    // Callbacks & Per-Frame Counters
    Vu1KickCallback        vu1_kick_cb_{};
    FrameUiOverlayCallback ui_overlay_cb_{};
    VblankCallback         vblank_cb_{};

    uint64_t frame_index_      = 0u;
    uint64_t frame_gif_pkts_   = 0u;
    uint64_t frame_xgk_pkts_   = 0u;
    uint64_t frame_prims_      = 0u;
    uint64_t frame_ui_prims_   = 0u;
    uint64_t frame_uploads_    = 0u;
    uint64_t frame_sif_rpcs_   = 0u;
    uint64_t frame_vu1_kicks_  = 0u;
};

} // namespace ps2::host
