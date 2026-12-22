// include/host/vk_swapchain_host.hpp
#pragma once

#include "gs_vk/vk_bindless_table.hpp"
#include "host/qa_dump.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ps2::host {

class VkFrameGraph;

enum class WindowBackendKind : uint8_t {
    Headless    = 0,
    Win32Native = 1,
    Sdl3Dynamic = 2,
};

struct VkWindowConfig {
    std::string title         = "PS2Recomp-Next";
    uint32_t    width         = 1280u;
    uint32_t    height        = 720u;
    bool        headless      = false;
    bool        hidden_window = false;
    bool        prefer_sdl3   = true;
    bool        resizable     = true;
};

// Cross-mode host window abstraction:
// - Headless: zero OS window / zero surface extensions
// - Hidden Window: real Win32 HWND created WITHOUT WS_VISIBLE / SW_SHOW (zero desktop focus theft!)
// - Visible Window: dynamic SDL3.dll probing when available, else native Win32 HWND
class VkWindowHost {
public:
    VkWindowHost();
    ~VkWindowHost();

    VkWindowHost(const VkWindowHost&)            = delete;
    VkWindowHost& operator=(const VkWindowHost&) = delete;

    [[nodiscard]] bool init(const VkWindowConfig& cfg);
    void shutdown() noexcept;

    [[nodiscard]] bool poll_events(bool&     out_quit,
                                   bool&     out_resized,
                                   uint32_t& out_w,
                                   uint32_t& out_h) noexcept;

    [[nodiscard]] bool resize_window(uint32_t new_w, uint32_t new_h) noexcept;

    [[nodiscard]] std::vector<std::string> required_instance_extensions() const;

#if PS2_HAS_VULKAN_HEADERS
    [[nodiscard]] bool create_surface(VkInstance instance, VkSurfaceKHR& out_surface) const;
#endif

    [[nodiscard]] bool              is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool              is_headless() const noexcept { return cfg_.headless; }
    [[nodiscard]] bool              is_hidden() const noexcept { return cfg_.hidden_window; }
    [[nodiscard]] WindowBackendKind backend() const noexcept { return backend_; }
    [[nodiscard]] uint32_t          width() const noexcept { return width_; }
    [[nodiscard]] uint32_t          height() const noexcept { return height_; }
    [[nodiscard]] void*             native_hwnd() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_{};

    VkWindowConfig    cfg_{};
    WindowBackendKind backend_     = WindowBackendKind::Headless;
    uint32_t          width_       = 0u;
    uint32_t          height_      = 0u;
    bool              initialized_ = false;
};

#if PS2_HAS_VULKAN_HEADERS

struct VkSwapchainConfig {
    uint32_t      width               = 1280u;
    uint32_t      height              = 720u;
    HdrOutputMode preferred_hdr       = HdrOutputMode::Sdr;
    float         paper_white_nits    = 200.0f;
    float         peak_nits           = 1000.0f;
    bool          prefer_vrr_uncapped = true;
};

struct VkSwapchainInfo {
    VkFormat         format               = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR  color_space          = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkPresentModeKHR present_mode         = VK_PRESENT_MODE_FIFO_KHR;
    HdrOutputMode    active_hdr           = HdrOutputMode::Sdr;
    VkExtent2D       extent{0u, 0u};
    uint32_t         image_count          = 0u;
    bool             hdr_metadata_applied = false;
    uint64_t         recreation_count     = 0u;
};

// Vulkan 1.3 Swapchain presenter with VRR present-mode negotiation, HDR10/scRGB/SDR surface
// format negotiation, optional VK_EXT_hdr_metadata application, and safe resize recreation.
class VkSwapchainPresenter {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    VkSwapchainPresenter() = default;
    ~VkSwapchainPresenter();

    VkSwapchainPresenter(const VkSwapchainPresenter&)            = delete;
    VkSwapchainPresenter& operator=(const VkSwapchainPresenter&) = delete;

    [[nodiscard]] bool init(VkInstance               instance,
                            VkPhysicalDevice         phys_dev,
                            VkDevice                 device,
                            VkQueue                  queue,
                            uint32_t                 queue_family,
                            std::mutex*              queue_mutex,
                            VkSurfaceKHR             surface,
                            const VkSwapchainConfig& cfg);

    void shutdown() noexcept;

    [[nodiscard]] bool recreate(uint32_t new_w, uint32_t new_h);

    [[nodiscard]] bool present_frame(VkImage       src_img,
                                     uint32_t      src_w,
                                     uint32_t      src_h,
                                     VkImageLayout src_layout,
                                     bool&         out_needs_recreate);

    [[nodiscard]] bool present_frame_graph(const VkFrameGraph& fg, bool& out_needs_recreate);

    [[nodiscard]] bool                   is_initialized() const noexcept { return swapchain_ != VK_NULL_HANDLE; }
    [[nodiscard]] const VkSwapchainInfo& info() const noexcept { return info_; }

private:
    struct FrameSync {
        VkSemaphore     image_available = VK_NULL_HANDLE;
        VkFence         in_flight       = VK_NULL_HANDLE;
        VkCommandPool   cmd_pool        = VK_NULL_HANDLE;
        VkCommandBuffer cmd_buf         = VK_NULL_HANDLE;
    };

    [[nodiscard]] bool create_swapchain_objects(uint32_t req_w, uint32_t req_h, VkSwapchainKHR old_sc);
    void destroy_swapchain_views_and_sems() noexcept;
    void apply_hdr_metadata_if_available() noexcept;

    VkInstance        instance_     = VK_NULL_HANDLE;
    VkPhysicalDevice  phys_dev_     = VK_NULL_HANDLE;
    VkDevice          device_       = VK_NULL_HANDLE;
    VkQueue           queue_        = VK_NULL_HANDLE;
    uint32_t          queue_family_ = 0u;
    std::mutex*       queue_mutex_  = nullptr;
    VkSurfaceKHR      surface_      = VK_NULL_HANDLE;
    VkSwapchainConfig cfg_{};
    VkSwapchainInfo   info_{};

    VkSwapchainKHR           swapchain_ = VK_NULL_HANDLE;
    std::vector<VkImage>     images_{};
    std::vector<VkImageView> image_views_{};
    std::vector<VkSemaphore> render_finished_sems_{}; // Indexed by acquired swapchain image index
    std::vector<VkFence>     images_in_flight_{};     // Per-image fence tracking to avoid hazard on reuse
    bool                     supports_blit_dst_ = true;

    std::array<FrameSync, kMaxFramesInFlight> frames_{};
    uint32_t                                  cur_frame_ = 0u;
};

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::host
