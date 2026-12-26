// src/host/vk_swapchain_host.cpp
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#endif

#include "host/vk_frame_graph.hpp"
#include "host/vk_swapchain_host.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <string>

namespace ps2::host {

namespace {

#ifdef _WIN32
constexpr wchar_t kWin32HostClassName[] = L"Ps2RecompNextVkWindowHostClass";

// Dynamic SDL3 ABI definitions (zero compile-time dependency)
constexpr uint32_t kSdlInitVideo             = 0x00000020u;
constexpr uint64_t kSdlWindowVulkan          = 0x0000000010000000ULL;
constexpr uint64_t kSdlWindowResizable       = 0x0000000000000020ULL;
constexpr uint32_t kSdlEventQuit             = 0x100u;
constexpr uint32_t kSdlEventWindowResized    = 0x206u;
constexpr uint32_t kSdlEventWindowPixelSize  = 0x207u;
constexpr uint32_t kSdlEventWindowCloseReq   = 0x210u;

struct SdlEventRaw {
    uint32_t type;
    uint32_t reserved;
    uint64_t timestamp;
    uint32_t window_id;
    int32_t  data1;
    int32_t  data2;
    uint8_t  padding[100];
};

using PfnSdlInitSubSystem               = bool (*)(uint32_t flags);
using PfnSdlQuitSubSystem               = void (*)(uint32_t flags);
using PfnSdlCreateWindow                = void* (*)(const char* title, int w, int h, uint64_t flags);
using PfnSdlDestroyWindow               = void (*)(void* window);
using PfnSdlPollEvent                   = bool (*)(SdlEventRaw* event);
using PfnSdlSetWindowSize               = bool (*)(void* window, int w, int h);
using PfnSdlGetWindowSizeInPixels       = bool (*)(void* window, int* w, int* h);
using PfnSdlVulkanGetInstanceExtensions = const char* const* (*)(uint32_t* count);
using PfnSdlVulkanCreateSurface         = bool (*)(void* window, VkInstance instance, const void* allocator, VkSurfaceKHR* surface);

[[nodiscard]] std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return L"PS2Recomp-Next";
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) return L"PS2Recomp-Next";
    std::wstring wide(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), wide.data(), needed);
    return wide;
}
#endif

#if PS2_HAS_VULKAN_HEADERS
void cmd_swapchain_barrier2(VkCommandBuffer       cmd,
                            VkImage               image,
                            VkPipelineStageFlags2 src_stage,
                            VkAccessFlags2        src_access,
                            VkPipelineStageFlags2 dst_stage,
                            VkAccessFlags2        dst_access,
                            VkImageLayout         old_layout,
                            VkImageLayout         new_layout) noexcept {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask        = src_stage;
    barrier.srcAccessMask       = src_access;
    barrier.dstStageMask        = dst_stage;
    barrier.dstAccessMask       = dst_access;
    barrier.oldLayout           = old_layout;
    barrier.newLayout           = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = image;
    barrier.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1u;
    dep.pImageMemoryBarriers    = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}
#endif

} // namespace

// ============================================================================
// VkWindowHost Implementation
// ============================================================================
struct VkWindowHost::Impl {
#ifdef _WIN32
    HINSTANCE hinstance      = nullptr;
    HWND      hwnd           = nullptr;
    bool      hidden         = false;
    bool      quit_requested = false;
    bool      resized        = false;
    uint32_t  client_w       = 0u;
    uint32_t  client_h       = 0u;

    // Optional dynamically loaded SDL3.dll handles
    HMODULE                           sdl_module        = nullptr;
    void*                             sdl_window        = nullptr;
    bool                              sdl_video_inited  = false;
    PfnSdlQuitSubSystem               sdl_quit_sub      = nullptr;
    PfnSdlDestroyWindow               sdl_destroy_win   = nullptr;
    PfnSdlPollEvent                   sdl_poll_event    = nullptr;
    PfnSdlSetWindowSize               sdl_set_win_size  = nullptr;
    PfnSdlGetWindowSizeInPixels       sdl_get_px_size   = nullptr;
    PfnSdlVulkanGetInstanceExtensions sdl_vk_exts       = nullptr;
    PfnSdlVulkanCreateSurface         sdl_vk_surface    = nullptr;

    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) noexcept {
        Impl* self = nullptr;
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lp);
            self = static_cast<Impl*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }

        if (self != nullptr) {
            switch (msg) {
                case WM_CLOSE:
                    self->quit_requested = true;
                    return 0;
                case WM_DESTROY:
                    self->quit_requested = true;
                    return 0;
                case WM_SIZE: {
                    const uint32_t nw = static_cast<uint32_t>(LOWORD(lp));
                    const uint32_t nh = static_cast<uint32_t>(HIWORD(lp));
                    if (nw > 0u && nh > 0u && (nw != self->client_w || nh != self->client_h)) {
                        self->client_w = nw;
                        self->client_h = nh;
                        self->resized  = true;
                    }
                    return 0;
                }
                case WM_MOUSEACTIVATE:
                    if (self->hidden) {
                        return MA_NOACTIVATE;
                    }
                    break;
                default:
                    break;
            }
        }
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
#endif
};

VkWindowHost::VkWindowHost() = default;

VkWindowHost::~VkWindowHost() {
    shutdown();
}

bool VkWindowHost::init(const VkWindowConfig& cfg) {
    shutdown();

    cfg_    = cfg;
    width_  = std::max(cfg.width, 64u);
    height_ = std::max(cfg.height, 64u);

    if (cfg.headless) {
        backend_     = WindowBackendKind::Headless;
        initialized_ = true;
        return true;
    }

#ifdef _WIN32
    impl_           = std::make_unique<Impl>();
    impl_->hinstance = GetModuleHandleW(nullptr);
    impl_->hidden    = cfg.hidden_window;
    impl_->client_w  = width_;
    impl_->client_h  = height_;

    // For visible interactive windows, opportunistically probe SDL3.dll when requested.
    // For --hidden-window, ALWAYS use native Win32 (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_POPUP)
    // without WS_VISIBLE/SW_SHOW to guarantee strictly zero desktop focus theft.
    if (!cfg.hidden_window && cfg.prefer_sdl3) {
        HMODULE sdl = LoadLibraryW(L"SDL3.dll");
        if (sdl != nullptr) {
            auto p_init    = reinterpret_cast<PfnSdlInitSubSystem>(GetProcAddress(sdl, "SDL_InitSubSystem"));
            auto p_quit    = reinterpret_cast<PfnSdlQuitSubSystem>(GetProcAddress(sdl, "SDL_QuitSubSystem"));
            auto p_create  = reinterpret_cast<PfnSdlCreateWindow>(GetProcAddress(sdl, "SDL_CreateWindow"));
            auto p_destroy = reinterpret_cast<PfnSdlDestroyWindow>(GetProcAddress(sdl, "SDL_DestroyWindow"));
            auto p_poll    = reinterpret_cast<PfnSdlPollEvent>(GetProcAddress(sdl, "SDL_PollEvent"));
            auto p_set_sz  = reinterpret_cast<PfnSdlSetWindowSize>(GetProcAddress(sdl, "SDL_SetWindowSize"));
            auto p_get_px  = reinterpret_cast<PfnSdlGetWindowSizeInPixels>(GetProcAddress(sdl, "SDL_GetWindowSizeInPixels"));
            auto p_vk_exts = reinterpret_cast<PfnSdlVulkanGetInstanceExtensions>(GetProcAddress(sdl, "SDL_Vulkan_GetInstanceExtensions"));
            auto p_vk_surf = reinterpret_cast<PfnSdlVulkanCreateSurface>(GetProcAddress(sdl, "SDL_Vulkan_CreateSurface"));

            if (p_init && p_quit && p_create && p_destroy && p_poll && p_vk_exts && p_vk_surf) {
                if (p_init(kSdlInitVideo)) {
                    const uint64_t flags = kSdlWindowVulkan | (cfg.resizable ? kSdlWindowResizable : 0ULL);
                    void* win = p_create(cfg.title.c_str(), static_cast<int>(width_), static_cast<int>(height_), flags);
                    if (win != nullptr) {
                        impl_->sdl_module       = sdl;
                        impl_->sdl_window       = win;
                        impl_->sdl_video_inited = true;
                        impl_->sdl_quit_sub     = p_quit;
                        impl_->sdl_destroy_win  = p_destroy;
                        impl_->sdl_poll_event   = p_poll;
                        impl_->sdl_set_win_size = p_set_sz;
                        impl_->sdl_get_px_size  = p_get_px;
                        impl_->sdl_vk_exts      = p_vk_exts;
                        impl_->sdl_vk_surface   = p_vk_surf;
                        if (p_get_px != nullptr) {
                            int pw = 0, ph = 0;
                            if (p_get_px(win, &pw, &ph) && pw > 0 && ph > 0) {
                                width_  = static_cast<uint32_t>(pw);
                                height_ = static_cast<uint32_t>(ph);
                            }
                        }
                        backend_     = WindowBackendKind::Sdl3Dynamic;
                        initialized_ = true;
                        return true;
                    }
                    p_quit(kSdlInitVideo);
                }
            }
            FreeLibrary(sdl);
        }
    }

    WNDCLASSEXW existing{};
    if (!GetClassInfoExW(impl_->hinstance, kWin32HostClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize        = sizeof(WNDCLASSEXW);
        wc.style         = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
        wc.lpfnWndProc   = Impl::wnd_proc;
        wc.hInstance     = impl_->hinstance;
        wc.hCursor       = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
        wc.lpszClassName = kWin32HostClassName;
        if (RegisterClassExW(&wc) == 0 && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
            shutdown();
            return false;
        }
    }

    const std::wstring wtitle = utf8_to_wide(cfg.title);
    DWORD dw_ex_style = 0u;
    DWORD dw_style    = 0u;
    int   win_w       = static_cast<int>(width_);
    int   win_h       = static_cast<int>(height_);
    int   pos_x       = CW_USEDEFAULT;
    int   pos_y       = CW_USEDEFAULT;

    if (cfg.hidden_window) {
        // Strictly hidden Win32 HWND: NO WS_VISIBLE, NO ShowWindow, NO activation
        dw_ex_style = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
        dw_style    = WS_POPUP;
        pos_x       = 0;
        pos_y       = 0;
    } else {
        dw_ex_style = WS_EX_APPWINDOW;
        dw_style    = cfg.resizable ? WS_OVERLAPPEDWINDOW : (WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX);
        RECT rc{0, 0, static_cast<LONG>(width_), static_cast<LONG>(height_)};
        AdjustWindowRectEx(&rc, dw_style, FALSE, dw_ex_style);
        win_w = static_cast<int>(rc.right - rc.left);
        win_h = static_cast<int>(rc.bottom - rc.top);
    }

    impl_->hwnd = CreateWindowExW(
        dw_ex_style, kWin32HostClassName, wtitle.c_str(), dw_style,
        pos_x, pos_y, win_w, win_h, nullptr, nullptr, impl_->hinstance, impl_.get());
    if (impl_->hwnd == nullptr) {
        shutdown();
        return false;
    }

    if (!cfg.hidden_window) {
        ShowWindow(impl_->hwnd, SW_SHOWDEFAULT);
    }

    RECT client_rc{};
    if (GetClientRect(impl_->hwnd, &client_rc)) {
        const uint32_t cw = static_cast<uint32_t>(std::max<LONG>(client_rc.right - client_rc.left, 1L));
        const uint32_t ch = static_cast<uint32_t>(std::max<LONG>(client_rc.bottom - client_rc.top, 1L));
        width_          = cw;
        height_         = ch;
        impl_->client_w = cw;
        impl_->client_h = ch;
    }

    backend_     = WindowBackendKind::Win32Native;
    initialized_ = true;
    return true;
#else
    return false;
#endif
}

void VkWindowHost::shutdown() noexcept {
#ifdef _WIN32
    if (impl_) {
        if (impl_->sdl_window != nullptr && impl_->sdl_destroy_win != nullptr) {
            impl_->sdl_destroy_win(impl_->sdl_window);
            impl_->sdl_window = nullptr;
        }
        if (impl_->sdl_video_inited && impl_->sdl_quit_sub != nullptr) {
            impl_->sdl_quit_sub(kSdlInitVideo);
            impl_->sdl_video_inited = false;
        }
        if (impl_->sdl_module != nullptr) {
            FreeLibrary(impl_->sdl_module);
            impl_->sdl_module = nullptr;
        }
        if (impl_->hwnd != nullptr) {
            DestroyWindow(impl_->hwnd);
            impl_->hwnd = nullptr;
        }
        impl_.reset();
    }
#endif
    backend_     = WindowBackendKind::Headless;
    width_       = 0u;
    height_      = 0u;
    initialized_ = false;
}

bool VkWindowHost::poll_events(bool&     out_quit,
                               bool&     out_resized,
                               uint32_t& out_w,
                               uint32_t& out_h) noexcept {
    out_quit    = false;
    out_resized = false;
    out_w       = width_;
    out_h       = height_;
    if (!initialized_) return false;
    if (backend_ == WindowBackendKind::Headless) return true;

#ifdef _WIN32
    if (!impl_) return false;

    if (backend_ == WindowBackendKind::Sdl3Dynamic && impl_->sdl_poll_event != nullptr) {
        SdlEventRaw ev{};
        while (impl_->sdl_poll_event(&ev)) {
            if (ev.type == kSdlEventQuit || ev.type == kSdlEventWindowCloseReq) {
                impl_->quit_requested = true;
            } else if (ev.type == kSdlEventWindowResized || ev.type == kSdlEventWindowPixelSize) {
                if (ev.data1 > 0 && ev.data2 > 0) {
                    impl_->client_w = static_cast<uint32_t>(ev.data1);
                    impl_->client_h = static_cast<uint32_t>(ev.data2);
                    impl_->resized  = true;
                }
            }
        }
    } else if (impl_->hwnd != nullptr) {
        MSG msg{};
        while (PeekMessageW(&msg, impl_->hwnd, 0u, 0u, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                impl_->quit_requested = true;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    out_quit = impl_->quit_requested;
    if (impl_->resized) {
        out_resized   = true;
        width_        = impl_->client_w;
        height_       = impl_->client_h;
        impl_->resized = false;
    }
    out_w = width_;
    out_h = height_;
    return true;
#else
    return false;
#endif
}

bool VkWindowHost::resize_window(uint32_t new_w, uint32_t new_h) noexcept {
    if (!initialized_ || new_w < 64u || new_h < 64u) return false;
    if (backend_ == WindowBackendKind::Headless) {
        width_  = new_w;
        height_ = new_h;
        return true;
    }

#ifdef _WIN32
    if (!impl_) return false;
    if (backend_ == WindowBackendKind::Sdl3Dynamic && impl_->sdl_set_win_size != nullptr) {
        if (!impl_->sdl_set_win_size(impl_->sdl_window, static_cast<int>(new_w), static_cast<int>(new_h))) {
            return false;
        }
        width_          = new_w;
        height_         = new_h;
        impl_->client_w = new_w;
        impl_->client_h = new_h;
        impl_->resized  = true;
        return true;
    }

    if (impl_->hwnd == nullptr) return false;
    int target_w = static_cast<int>(new_w);
    int target_h = static_cast<int>(new_h);
    if (!impl_->hidden) {
        const DWORD style    = static_cast<DWORD>(GetWindowLongPtrW(impl_->hwnd, GWL_STYLE));
        const DWORD ex_style = static_cast<DWORD>(GetWindowLongPtrW(impl_->hwnd, GWL_EXSTYLE));
        RECT rc{0, 0, target_w, target_h};
        AdjustWindowRectEx(&rc, style, FALSE, ex_style);
        target_w = static_cast<int>(rc.right - rc.left);
        target_h = static_cast<int>(rc.bottom - rc.top);
    }

    // SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOMOVE | SWP_NOOWNERZORDER: zero focus theft
    if (!SetWindowPos(impl_->hwnd, nullptr, 0, 0, target_w, target_h,
                      SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOMOVE | SWP_NOOWNERZORDER)) {
        return false;
    }

    RECT client_rc{};
    if (GetClientRect(impl_->hwnd, &client_rc)) {
        width_          = static_cast<uint32_t>(std::max<LONG>(client_rc.right - client_rc.left, 1L));
        height_         = static_cast<uint32_t>(std::max<LONG>(client_rc.bottom - client_rc.top, 1L));
        impl_->client_w = width_;
        impl_->client_h = height_;
    } else {
        width_          = new_w;
        height_         = new_h;
        impl_->client_w = new_w;
        impl_->client_h = new_h;
    }
    impl_->resized = true;
    return true;
#else
    return false;
#endif
}

std::vector<std::string> VkWindowHost::required_instance_extensions() const {
    if (!initialized_ || backend_ == WindowBackendKind::Headless) {
        return {};
    }

#ifdef _WIN32
    if (backend_ == WindowBackendKind::Sdl3Dynamic && impl_ && impl_->sdl_vk_exts != nullptr) {
        uint32_t count = 0u;
        const char* const* exts = impl_->sdl_vk_exts(&count);
        if (exts != nullptr && count > 0u) {
            std::vector<std::string> out;
            out.reserve(count);
            for (uint32_t i = 0u; i < count; ++i) {
                if (exts[i] != nullptr) {
                    out.emplace_back(exts[i]);
                }
            }
            return out;
        }
    }
    return {"VK_KHR_surface", "VK_KHR_win32_surface"};
#else
    return {"VK_KHR_surface"};
#endif
}

void* VkWindowHost::native_hwnd() const noexcept {
#ifdef _WIN32
    return impl_ ? static_cast<void*>(impl_->hwnd) : nullptr;
#else
    return nullptr;
#endif
}

#if PS2_HAS_VULKAN_HEADERS

bool VkWindowHost::create_surface(VkInstance instance, VkSurfaceKHR& out_surface) const {
    out_surface = VK_NULL_HANDLE;
    if (!initialized_ || instance == VK_NULL_HANDLE || backend_ == WindowBackendKind::Headless) {
        return false;
    }

#ifdef _WIN32
    if (!impl_) return false;
    if (backend_ == WindowBackendKind::Sdl3Dynamic && impl_->sdl_vk_surface != nullptr) {
        return impl_->sdl_vk_surface(impl_->sdl_window, instance, nullptr, &out_surface) &&
               out_surface != VK_NULL_HANDLE;
    }
    if (impl_->hwnd == nullptr) return false;

    auto create_fn = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
        vkGetInstanceProcAddr(instance, "vkCreateWin32SurfaceKHR"));
    if (create_fn == nullptr) {
        return false;
    }

    VkWin32SurfaceCreateInfoKHR sci{};
    sci.sType     = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
    sci.hinstance = impl_->hinstance;
    sci.hwnd      = impl_->hwnd;
    return create_fn(instance, &sci, nullptr, &out_surface) == VK_SUCCESS && out_surface != VK_NULL_HANDLE;
#else
    (void)instance;
    return false;
#endif
}

// ============================================================================
// VkSwapchainPresenter Implementation
// ============================================================================
VkSwapchainPresenter::~VkSwapchainPresenter() {
    shutdown();
}

void VkSwapchainPresenter::destroy_swapchain_views_and_sems() noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    for (VkImageView v : image_views_) {
        if (v != VK_NULL_HANDLE) vkDestroyImageView(device_, v, nullptr);
    }
    image_views_.clear();

    for (VkSemaphore s : render_finished_sems_) {
        if (s != VK_NULL_HANDLE) vkDestroySemaphore(device_, s, nullptr);
    }
    render_finished_sems_.clear();
    images_in_flight_.clear();
    images_.clear();
}

void VkSwapchainPresenter::apply_hdr_metadata_if_available() noexcept {
    info_.hdr_metadata_applied = false;
    if (device_ == VK_NULL_HANDLE || swapchain_ == VK_NULL_HANDLE || info_.active_hdr == HdrOutputMode::Sdr) {
        return;
    }

    auto set_hdr_fn = reinterpret_cast<PFN_vkSetHdrMetadataEXT>(
        vkGetDeviceProcAddr(device_, "vkSetHdrMetadataEXT"));
    if (set_hdr_fn == nullptr) {
        return;
    }

    VkHdrMetadataEXT meta{};
    meta.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
    if (info_.active_hdr == HdrOutputMode::Hdr10) {
        // ITU-R BT.2020 primaries + D65 white point
        meta.displayPrimaryRed   = {0.708f, 0.292f};
        meta.displayPrimaryGreen = {0.170f, 0.797f};
        meta.displayPrimaryBlue  = {0.131f, 0.046f};
        meta.whitePoint          = {0.3127f, 0.3290f};
    } else {
        // ITU-R BT.709 / scRGB primaries + D65 white point
        meta.displayPrimaryRed   = {0.640f, 0.330f};
        meta.displayPrimaryGreen = {0.300f, 0.600f};
        meta.displayPrimaryBlue  = {0.150f, 0.060f};
        meta.whitePoint          = {0.3127f, 0.3290f};
    }
    meta.maxLuminance              = std::max(cfg_.peak_nits, cfg_.paper_white_nits);
    meta.minLuminance              = 0.001f;
    meta.maxContentLightLevel      = meta.maxLuminance;
    meta.maxFrameAverageLightLevel = std::max(cfg_.paper_white_nits, 80.0f);

    set_hdr_fn(device_, 1u, &swapchain_, &meta);
    info_.hdr_metadata_applied = true;
}

bool VkSwapchainPresenter::create_swapchain_objects(uint32_t req_w, uint32_t req_h, VkSwapchainKHR old_sc) {
    VkBool32 supported = VK_FALSE;
    if (vkGetPhysicalDeviceSurfaceSupportKHR(phys_dev_, queue_family_, surface_, &supported) != VK_SUCCESS ||
        supported != VK_TRUE) {
        return false;
    }

    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys_dev_, surface_, &caps) != VK_SUCCESS) {
        return false;
    }

    uint32_t fmt_cnt = 0u;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys_dev_, surface_, &fmt_cnt, nullptr);
    if (fmt_cnt == 0u) return false;
    std::vector<VkSurfaceFormatKHR> formats(fmt_cnt);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys_dev_, surface_, &fmt_cnt, formats.data());

    uint32_t pm_cnt = 0u;
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys_dev_, surface_, &pm_cnt, nullptr);
    if (pm_cnt == 0u) return false;
    std::vector<VkPresentModeKHR> modes(pm_cnt);
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys_dev_, surface_, &pm_cnt, modes.data());

    auto find_fmt = [&](VkFormat f, VkColorSpaceKHR cs, VkSurfaceFormatKHR& out) -> bool {
        for (const auto& sf : formats) {
            if (sf.format == f && sf.colorSpace == cs) {
                out = sf;
                return true;
            }
        }
        return false;
    };

    // Negotiate surface format + colorspace (HDR10 / scRGB / SDR graceful fallback)
    VkSurfaceFormatKHR chosen_fmt = formats[0];
    HdrOutputMode      active_hdr = HdrOutputMode::Sdr;
    bool               matched    = false;

    if (cfg_.preferred_hdr == HdrOutputMode::Hdr10) {
        if (find_fmt(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT, chosen_fmt)) {
            active_hdr = HdrOutputMode::Hdr10;
            matched    = true;
        } else if (find_fmt(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT, chosen_fmt)) {
            active_hdr = HdrOutputMode::ScRgb;
            matched    = true;
        }
    } else if (cfg_.preferred_hdr == HdrOutputMode::ScRgb) {
        if (find_fmt(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT, chosen_fmt)) {
            active_hdr = HdrOutputMode::ScRgb;
            matched    = true;
        } else if (find_fmt(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT, chosen_fmt)) {
            active_hdr = HdrOutputMode::Hdr10;
            matched    = true;
        }
    }

    if (!matched) {
        if (!find_fmt(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, chosen_fmt) &&
            !find_fmt(VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, chosen_fmt)) {
            chosen_fmt = formats[0];
        }
        active_hdr = HdrOutputMode::Sdr;
    }

    // Negotiate VRR / low-latency present mode
    auto has_mode = [&](VkPresentModeKHR m) -> bool {
        return std::find(modes.begin(), modes.end(), m) != modes.end();
    };
    VkPresentModeKHR chosen_pm = VK_PRESENT_MODE_FIFO_KHR;
    if (cfg_.prefer_vrr_uncapped) {
        if (has_mode(VK_PRESENT_MODE_MAILBOX_KHR))           chosen_pm = VK_PRESENT_MODE_MAILBOX_KHR;
        else if (has_mode(VK_PRESENT_MODE_IMMEDIATE_KHR))    chosen_pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
        else if (has_mode(VK_PRESENT_MODE_FIFO_RELAXED_KHR)) chosen_pm = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    } else {
        if (has_mode(VK_PRESENT_MODE_MAILBOX_KHR))           chosen_pm = VK_PRESENT_MODE_MAILBOX_KHR;
        else if (has_mode(VK_PRESENT_MODE_FIFO_RELAXED_KHR)) chosen_pm = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        else if (has_mode(VK_PRESENT_MODE_FIFO_KHR))         chosen_pm = VK_PRESENT_MODE_FIFO_KHR;
        else if (has_mode(VK_PRESENT_MODE_IMMEDIATE_KHR))    chosen_pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
    }

    VkExtent2D extent{};
    if (caps.currentExtent.width != std::numeric_limits<uint32_t>::max() &&
        caps.currentExtent.width > 0u && caps.currentExtent.height > 0u) {
        extent = caps.currentExtent;
    } else {
        extent.width  = std::clamp(req_w, std::max(caps.minImageExtent.width, 1u), std::max(caps.maxImageExtent.width, 1u));
        extent.height = std::clamp(req_h, std::max(caps.minImageExtent.height, 1u), std::max(caps.maxImageExtent.height, 1u));
    }
    if (extent.width == 0u || extent.height == 0u) {
        return false;
    }

    uint32_t img_count = caps.minImageCount + 1u;
    if (caps.maxImageCount > 0u && img_count > caps.maxImageCount) {
        img_count = caps.maxImageCount;
    }

    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if ((caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0u) {
        usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }

    VkCompositeAlphaFlagBitsKHR comp_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) == 0u) {
        if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
            comp_alpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
        } else if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR) {
            comp_alpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
        } else {
            comp_alpha = VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;
        }
    }

    VkSwapchainCreateInfoKHR sc_ci{};
    sc_ci.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_ci.surface          = surface_;
    sc_ci.minImageCount    = img_count;
    sc_ci.imageFormat      = chosen_fmt.format;
    sc_ci.imageColorSpace  = chosen_fmt.colorSpace;
    sc_ci.imageExtent      = extent;
    sc_ci.imageArrayLayers = 1u;
    sc_ci.imageUsage       = usage;
    sc_ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc_ci.preTransform     = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                                 ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                                 : caps.currentTransform;
    sc_ci.compositeAlpha   = comp_alpha;
    sc_ci.presentMode      = chosen_pm;
    sc_ci.clipped          = VK_TRUE;
    sc_ci.oldSwapchain     = old_sc;

    VkSwapchainKHR new_sc = VK_NULL_HANDLE;
    if (vkCreateSwapchainKHR(device_, &sc_ci, nullptr, &new_sc) != VK_SUCCESS) {
        return false;
    }

    // Destroy old views/sems and old swapchain cleanly after creating new_sc
    destroy_swapchain_views_and_sems();
    if (old_sc != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_, old_sc, nullptr);
    }
    swapchain_ = new_sc;

    uint32_t actual_cnt = 0u;
    vkGetSwapchainImagesKHR(device_, swapchain_, &actual_cnt, nullptr);
    images_.resize(actual_cnt);
    vkGetSwapchainImagesKHR(device_, swapchain_, &actual_cnt, images_.data());

    image_views_.resize(actual_cnt, VK_NULL_HANDLE);
    render_finished_sems_.resize(actual_cnt, VK_NULL_HANDLE);
    images_in_flight_.assign(actual_cnt, VK_NULL_HANDLE);

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (uint32_t i = 0u; i < actual_cnt; ++i) {
        VkImageViewCreateInfo ivci{};
        ivci.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image            = images_[i];
        ivci.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format           = chosen_fmt.format;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        if (vkCreateImageView(device_, &ivci, nullptr, &image_views_[i]) != VK_SUCCESS ||
            vkCreateSemaphore(device_, &sci, nullptr, &render_finished_sems_[i]) != VK_SUCCESS) {
            return false;
        }
    }

    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(phys_dev_, chosen_fmt.format, &fp);
    supports_blit_dst_ = ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0u) &&
                         ((usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0u);

    info_.format       = chosen_fmt.format;
    info_.color_space  = chosen_fmt.colorSpace;
    info_.present_mode = chosen_pm;
    info_.active_hdr   = active_hdr;
    info_.extent       = extent;
    info_.image_count  = actual_cnt;

    apply_hdr_metadata_if_available();
    return true;
}

bool VkSwapchainPresenter::init(VkInstance               instance,
                                VkPhysicalDevice         phys_dev,
                                VkDevice                 device,
                                VkQueue                  queue,
                                uint32_t                 queue_family,
                                std::mutex*              queue_mutex,
                                VkSurfaceKHR             surface,
                                const VkSwapchainConfig& cfg) {
    shutdown();

    if (instance == VK_NULL_HANDLE || phys_dev == VK_NULL_HANDLE || device == VK_NULL_HANDLE ||
        queue == VK_NULL_HANDLE || surface == VK_NULL_HANDLE) {
        return false;
    }

    instance_     = instance;
    phys_dev_     = phys_dev;
    device_       = device;
    queue_        = queue;
    queue_family_ = queue_family;
    queue_mutex_  = queue_mutex;
    surface_      = surface;
    cfg_          = cfg;
    info_         = VkSwapchainInfo{};
    cur_frame_    = 0u;

    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0u};
    VkFenceCreateInfo     fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
    VkCommandPoolCreateInfo cpci{};
    cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;

    for (auto& fs : frames_) {
        if (vkCreateSemaphore(device_, &sci, nullptr, &fs.image_available) != VK_SUCCESS ||
            vkCreateFence(device_, &fci, nullptr, &fs.in_flight) != VK_SUCCESS ||
            vkCreateCommandPool(device_, &cpci, nullptr, &fs.cmd_pool) != VK_SUCCESS) {
            shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = fs.cmd_pool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(device_, &cbai, &fs.cmd_buf) != VK_SUCCESS) {
            shutdown();
            return false;
        }
    }

    if (!create_swapchain_objects(cfg_.width, cfg_.height, VK_NULL_HANDLE)) {
        shutdown();
        return false;
    }
    return true;
}

void VkSwapchainPresenter::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (queue_mutex_ != nullptr) {
            std::scoped_lock lk(*queue_mutex_);
            vkQueueWaitIdle(queue_);
        } else if (queue_ != VK_NULL_HANDLE) {
            vkQueueWaitIdle(queue_);
        }

        destroy_swapchain_views_and_sems();
        if (swapchain_ != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device_, swapchain_, nullptr);
            swapchain_ = VK_NULL_HANDLE;
        }
        for (auto& fs : frames_) {
            if (fs.image_available != VK_NULL_HANDLE) vkDestroySemaphore(device_, fs.image_available, nullptr);
            if (fs.in_flight != VK_NULL_HANDLE)       vkDestroyFence(device_, fs.in_flight, nullptr);
            if (fs.cmd_pool != VK_NULL_HANDLE)        vkDestroyCommandPool(device_, fs.cmd_pool, nullptr);
            fs = FrameSync{};
        }
    }
    instance_     = VK_NULL_HANDLE;
    phys_dev_     = VK_NULL_HANDLE;
    device_       = VK_NULL_HANDLE;
    queue_        = VK_NULL_HANDLE;
    queue_mutex_  = nullptr;
    surface_      = VK_NULL_HANDLE;
    info_         = VkSwapchainInfo{};
    cur_frame_    = 0u;
}

bool VkSwapchainPresenter::recreate(uint32_t new_w, uint32_t new_h) {
    if (device_ == VK_NULL_HANDLE || surface_ == VK_NULL_HANDLE || new_w == 0u || new_h == 0u) {
        return false;
    }
    if (queue_mutex_ != nullptr) {
        std::scoped_lock lk(*queue_mutex_);
        vkQueueWaitIdle(queue_);
    } else {
        vkQueueWaitIdle(queue_);
    }

    cfg_.width  = new_w;
    cfg_.height = new_h;
    const uint64_t prev_recreations = info_.recreation_count;
    if (!create_swapchain_objects(new_w, new_h, swapchain_)) {
        return false;
    }
    info_.recreation_count = prev_recreations + 1u;
    return true;
}

bool VkSwapchainPresenter::present_frame(VkImage       src_img,
                                         uint32_t      src_w,
                                         uint32_t      src_h,
                                         VkImageLayout src_layout,
                                         bool&         out_needs_recreate) {
    out_needs_recreate = false;
    if (swapchain_ == VK_NULL_HANDLE || src_img == VK_NULL_HANDLE || src_w == 0u || src_h == 0u) {
        return false;
    }

    FrameSync& fs = frames_[cur_frame_];
    if (vkWaitForFences(device_, 1u, &fs.in_flight, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return false;
    }

    uint32_t img_idx = 0u;
    const VkResult acq = vkAcquireNextImageKHR(
        device_, swapchain_, UINT64_MAX, fs.image_available, VK_NULL_HANDLE, &img_idx);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        out_needs_recreate = true;
        return true;
    }
    if (acq == VK_SUBOPTIMAL_KHR) {
        out_needs_recreate = true;
    } else if (acq != VK_SUCCESS) {
        return false;
    }

    if (img_idx >= images_.size()) {
        return false;
    }
    if (images_in_flight_[img_idx] != VK_NULL_HANDLE && images_in_flight_[img_idx] != fs.in_flight) {
        if (vkWaitForFences(device_, 1u, &images_in_flight_[img_idx], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            return false;
        }
    }
    images_in_flight_[img_idx] = fs.in_flight;

    if (vkResetFences(device_, 1u, &fs.in_flight) != VK_SUCCESS) return false;
    if (vkResetCommandPool(device_, fs.cmd_pool, 0u) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(fs.cmd_buf, &cbi) != VK_SUCCESS) return false;

    cmd_swapchain_barrier2(fs.cmd_buf, src_img,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           src_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    cmd_swapchain_barrier2(fs.cmd_buf, images_[img_idx],
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           0u,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    if (supports_blit_dst_) {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.srcOffsets[0]  = {0, 0, 0};
        blit.srcOffsets[1]  = {static_cast<int32_t>(src_w), static_cast<int32_t>(src_h), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        blit.dstOffsets[0]  = {0, 0, 0};
        blit.dstOffsets[1]  = {static_cast<int32_t>(info_.extent.width), static_cast<int32_t>(info_.extent.height), 1};
        vkCmdBlitImage(fs.cmd_buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       images_[img_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &blit, VK_FILTER_LINEAR);
    } else {
        VkImageCopy copy{};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        copy.extent         = {std::min(src_w, info_.extent.width), std::min(src_h, info_.extent.height), 1u};
        vkCmdCopyImage(fs.cmd_buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       images_[img_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);
    }

    if (src_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        cmd_swapchain_barrier2(fs.cmd_buf, src_img,
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src_layout);
    }

    cmd_swapchain_barrier2(fs.cmd_buf, images_[img_idx],
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0u,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    if (vkEndCommandBuffer(fs.cmd_buf) != VK_SUCCESS) return false;

    VkSemaphoreSubmitInfo wait_sem{};
    wait_sem.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    wait_sem.semaphore = fs.image_available;
    wait_sem.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = fs.cmd_buf;

    VkSemaphoreSubmitInfo sig_sem{};
    sig_sem.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sig_sem.semaphore = render_finished_sems_[img_idx];
    sig_sem.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

    VkSubmitInfo2 si{};
    si.sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.waitSemaphoreInfoCount   = 1u;
    si.pWaitSemaphoreInfos      = &wait_sem;
    si.commandBufferInfoCount   = 1u;
    si.pCommandBufferInfos      = &cbsi;
    si.signalSemaphoreInfoCount = 1u;
    si.pSignalSemaphoreInfos    = &sig_sem;

    VkPresentInfoKHR pi{};
    pi.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1u;
    pi.pWaitSemaphores    = &render_finished_sems_[img_idx];
    pi.swapchainCount     = 1u;
    pi.pSwapchains        = &swapchain_;
    pi.pImageIndices      = &img_idx;

    VkResult pres = VK_SUCCESS;
    {
        std::unique_lock<std::mutex> lk;
        if (queue_mutex_ != nullptr) {
            lk = std::unique_lock<std::mutex>(*queue_mutex_);
        }
        if (vkQueueSubmit2(queue_, 1u, &si, fs.in_flight) != VK_SUCCESS) {
            return false;
        }
        pres = vkQueuePresentKHR(queue_, &pi);
    }

    cur_frame_ = (cur_frame_ + 1u) % kMaxFramesInFlight;

    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
        out_needs_recreate = true;
        return true;
    }
    return pres == VK_SUCCESS;
}

bool VkSwapchainPresenter::present_frame_graph(const VkFrameGraph& fg, bool& out_needs_recreate) {
    if (!fg.is_initialized()) return false;
    if (info_.active_hdr != HdrOutputMode::Sdr) {
        if (!fg.ensure_final_hdr_ready()) return false;
    } else {
        if (!fg.ensure_final_sdr_ready()) return false;
    }
    const VkImage src = (info_.active_hdr != HdrOutputMode::Sdr) ? fg.final_hdr_image() : fg.final_sdr_image();
    return present_frame(src, fg.width(), fg.height(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out_needs_recreate);
}

#endif // PS2_HAS_VULKAN_HEADERS

} // namespace ps2::host
