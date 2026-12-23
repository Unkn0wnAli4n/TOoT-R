#include <filesystem>
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <cmath>
#include "../../addresses.h"
#include "upscale.h"
#include "overlay.h"
#include <cstring>
#include "../graphics_settings.h"
#include "../input_settings.h"
extern "C" volatile int oot_fixed_resolution, oot_dynres_runs;
extern "C" volatile unsigned oot_fixed_scale_bits;
extern "C" volatile unsigned long long oot_dynres_context;
#include <atomic>
#include <algorithm>
// Presentation: the window's textures are drawn into the SDL window's swapchain.

#include <thread>
#include <chrono>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <string>
#include <vector>

#include "../../kernel.h"
#include "present.h"
#include "report.h"
#include "commands.h"
#include "texture.h"
#include <condition_variable>
#include <thread>
#include "batch.h"
#include "output.h"
#include "latency.h"
#include "longshot_upscale.h"
#include "../../logfile.h"
#include "pipeline_list.h"

std::atomic<int> profile_present_tid{0}; // (profiler.cpp: OOT_PROFILE_WALL=present)
namespace cheats { void Tick(); } // (cheats.cpp)
void LogLoadingStretch(); // (fs.cpp)
void WaitForGameWrites(); // (fs.cpp)
namespace nvn {
namespace {

struct Swapchain {
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D extent{1920, 1080};
    std::vector<VkImage> images;
    VkSemaphore acquired = VK_NULL_HANDLE;
    std::vector<VkSemaphore> rendered; // reused only after its swapchain image is acquired again
    VkFence fence = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::shared_ptr<Texture> frame;
    u64 frames = 0;
};

Swapchain sc;
int built_vsync = -1; // (the Graphics screen's VSync the swapchain was built with)
int built_output = -1; // (and what output.cpp asked of it: HDR)

// OOT_PRESENT_DUMP=<dir>: every 300th presented image is written to <dir>/frame-<n>.ppm (and the next one
// after <dir>/snap appears).
struct Dump {
    const char* dir = std::getenv("OOT_PRESENT_DUMP");
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    u8* mapped = nullptr;
    VkDeviceSize size = 0;
} dump;

void EnsureDumpBuffer(VkDeviceSize size) {
    auto& vk = Vk();
    if (dump.size >= size) return;
    if (dump.buffer) {
        vkDestroyBuffer(vk.device, dump.buffer, nullptr);
        vkFreeMemory(vk.device, dump.memory, nullptr);
    }
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK_CHECK(TracedCreateBuffer(&bi,&dump.buffer,__FILE__,__LINE__));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk.device, dump.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkAllocateMemory(vk.device, &ai, nullptr, &dump.memory));
    VK_CHECK(vkBindBufferMemory(vk.device, dump.buffer, dump.memory, 0));
    VK_CHECK(vkMapMemory(vk.device, dump.memory, 0, size, 0, reinterpret_cast<void**>(&dump.mapped)));
    dump.size = size;
}

// F12: a screenshot of the presented picture (the HUD in, the settings window and the FPS counter out when they are
// hidden), written as a PNG to <data>/screenshots by a thread of its own, so the game does not wait for the file.
std::atomic<bool> screenshot_asked{false};
void WritePng(std::string path, u32 w, u32 h, std::vector<u8> bgra) {
    // (uncompressed: zlib's stored blocks - a 1080p picture is 6 MiB - written as the image is, no library needed)
    static u32 table[256]; static std::once_flag once;
    std::call_once(once, [] { for (u32 n = 0; n < 256; ++n) { u32 c = n; for (int k = 0; k < 8; ++k) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1; table[n] = c; } });
    const auto crc = [&](const u8* d, size_t n, u32 c) { for (size_t i = 0; i < n; ++i) c = table[(c ^ d[i]) & 0xff] ^ (c >> 8); return c; };
    std::vector<u8> raw; raw.reserve((size_t)(w * 3 + 1) * h);
    for (u32 y = 0; y < h; ++y) { raw.push_back(0); const u8* in = bgra.data() + (size_t)y * w * 4;
        for (u32 x = 0; x < w; ++x) { raw.push_back(in[x * 4 + 2]); raw.push_back(in[x * 4 + 1]); raw.push_back(in[x * 4]); } }
    std::vector<u8> z{0x78, 0x01}; u32 a = 1, b = 0;
    for (u8 v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
    for (size_t at = 0; at < raw.size() || at == 0;) { const size_t n = std::min<size_t>(65535, raw.size() - at); const bool last = at + n >= raw.size();
        z.push_back(last ? 1 : 0); z.push_back(n & 0xff); z.push_back(n >> 8); z.push_back(~n & 0xff); z.push_back((~n >> 8) & 0xff);
        z.insert(z.end(), raw.begin() + at, raw.begin() + at + n); at += n; if (last) break; }
    const u32 adler = b << 16 | a; for (int k = 3; k >= 0; --k) z.push_back((adler >> (k * 8)) & 0xff);
    FILE* f = std::fopen((path + ".part").c_str(), "wb"); if (!f) return;
    const auto u32be = [&](u32 v) { const u8 o[4] = {u8(v >> 24), u8(v >> 16), u8(v >> 8), u8(v)}; std::fwrite(o, 1, 4, f); };
    const auto chunk = [&](const char* type, const u8* d, size_t n) { u32be((u32)n); std::fwrite(type, 1, 4, f); if (n) std::fwrite(d, 1, n, f);
        u32 c = crc(reinterpret_cast<const u8*>(type), 4, 0xffffffffu); c = crc(d, n, c); u32be(c ^ 0xffffffffu); };
    static const u8 sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}; std::fwrite(sig, 1, 8, f);
    const u8 ihdr[13] = {u8(w >> 24), u8(w >> 16), u8(w >> 8), u8(w), u8(h >> 24), u8(h >> 16), u8(h >> 8), u8(h), 8, 2, 0, 0, 0};
    chunk("IHDR", ihdr, 13); chunk("IDAT", z.data(), z.size()); chunk("IEND", nullptr, 0);
    std::fclose(f); std::rename((path + ".part").c_str(), path.c_str());
    RT_LOG("screenshot: %s", path.c_str()); // (the log line puts ~ for the home folder)
}
void WriteDump(u64 frame) {
    const std::string path = std::string(dump.dir) + "/frame-" + std::to_string(frame) + ".ppm", partial = path + ".part";
    FILE* f = std::fopen(partial.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "P6\n%u %u\n255\n", sc.extent.width, sc.extent.height);
    std::vector<u8> row(sc.extent.width * 3);
    for (u32 y = 0; y < sc.extent.height; ++y) {
        const u8* in = dump.mapped + (u64)y * sc.extent.width * 4;
        for (u32 x = 0; x < sc.extent.width; ++x) { // B8G8R8A8
            row[x * 3] = in[x * 4 + 2];
            row[x * 3 + 1] = in[x * 4 + 1];
            row[x * 3 + 2] = in[x * 4];
        }
        std::fwrite(row.data(), 1, row.size(), f);
    }
    std::fclose(f);
    std::rename(partial.c_str(), path.c_str()); // (complete images only)
}

void Build() {
    auto& vk = Vk();
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk.physical, vk.surface, &caps);
    if (caps.currentExtent.width != 0xffffffffu) sc.extent = caps.currentExtent;
    else { // (Wayland: the application picks the size; the window's size in real pixels)
        int w = 0, h = 0; SDL_GetWindowSizeInPixels(Vk().window, &w, &h);
        if (w > 0 && h > 0) sc.extent = {std::clamp((u32)w, caps.minImageExtent.width, caps.maxImageExtent.width),
                                          std::clamp((u32)h, caps.minImageExtent.height, caps.maxImageExtent.height)};
    }
    if (sc.extent.width == 0 || sc.extent.height == 0) return;
    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = vk.surface;
    info.minImageCount = std::max(3u, caps.minImageCount);
    if (caps.maxImageCount) info.minImageCount = std::min(info.minImageCount, caps.maxImageCount);
    const output::Surface surface = output::Choose(sc.format); // (an HDR surface where the HDR row asks and the system offers)
    built_output = output::Signature();
    info.imageFormat = surface.format;
    info.imageColorSpace = surface.space;
    info.imageExtent = sc.extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    // MAILBOX never blocks the game on the compositor (frame pacing comes from the emulated
    // vsync); FIFO, always available, is the fallback.
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    {
        u32 count = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(vk.physical, vk.surface, &count, nullptr);
        std::vector<VkPresentModeKHR> modes(count);
        vkGetPhysicalDeviceSurfacePresentModesKHR(vk.physical, vk.surface, &count, modes.data());
        // No vsync: IMMEDIATE when available (OOT_VSYNC=1: MAILBOX/FIFO).
        const bool vsync = std::getenv("OOT_VSYNC") != nullptr || gfx::Current().vsync;
        built_vsync = gfx::Current().vsync;
        for (VkPresentModeKHR m : modes) if (m == VK_PRESENT_MODE_MAILBOX_KHR) info.presentMode = m;
        if (!vsync) for (VkPresentModeKHR m : modes) if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) info.presentMode = m;
        // (Adaptive: every frame shown whole, each as soon as it is ready - FIFO; a late one right away where the
        // system has that mode. With the cap under the refresh rate the queue never fills, so nothing waits.)
        if (gfx::Current().vsync == 2) { info.presentMode = VK_PRESENT_MODE_FIFO_KHR; for (VkPresentModeKHR m : modes) if (m == VK_PRESENT_MODE_FIFO_RELAXED_KHR) info.presentMode = m; }
        if (const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(Vk().window)); mode && mode->refresh_rate > 1) gfx::display_refresh.store(mode->refresh_rate);
        static int said = -1; if (said != (int)info.presentMode) { said = (int)info.presentMode; RT_LOG("present mode %d (0 immediate, 1 mailbox, 2 fifo, 3 fifo relaxed), display %.1f Hz", said, gfx::display_refresh.load()); }
    }
    info.clipped = VK_TRUE;
    info.oldSwapchain = sc.swapchain;
    VkSwapchainKHR next = VK_NULL_HANDLE;
    info.pNext = latency::SwapchainInfo(info.pNext);
    const VkResult created = vkCreateSwapchainKHR(vk.device, &info, nullptr, &next);
    // ported from Hookshot 3e73435: a non-null oldSwapchain is retired even when creation fails, so it cannot be
    // used again. Let it go either way; with no swapchain the next present builds one again.
    if (sc.swapchain) { overlay::ReleaseSwapchainViews(); vkDestroySwapchainKHR(vk.device, sc.swapchain, nullptr); sc.swapchain = VK_NULL_HANDLE; sc.images.clear(); }
    if (created != VK_SUCCESS) { RT_LOG("swapchain creation failed (%d): retrying at the next present", (int)created); return; }
    sc.swapchain = next;
    latency::SwapchainBuilt(next);
    u32 count = 0;
    vkGetSwapchainImagesKHR(vk.device, sc.swapchain, &count, nullptr);
    sc.images.resize(count);
    vkGetSwapchainImagesKHR(vk.device, sc.swapchain, &count, sc.images.data());
    for(auto semaphore:sc.rendered)vkDestroySemaphore(vk.device,semaphore,nullptr);
    sc.rendered.resize(count);
    VkSemaphoreCreateInfo semaphore_info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for(auto& semaphore:sc.rendered)VK_CHECK(vkCreateSemaphore(vk.device,&semaphore_info,nullptr,&semaphore));
}

} // namespace

void CreateSwapchain() {
    auto& vk = Vk();
    if (sc.swapchain) return;
    Build();
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(vk.device, &si, nullptr, &sc.acquired));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK_CHECK(vkCreateFence(vk.device, &fi, nullptr, &sc.fence));
    // The executor records graphics batches concurrently with presentation.
    // Recording or resetting either command buffer also accesses its pool, so
    // allocation locks alone cannot make a shared pool safe here.
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = vk.queue_family;
    VK_CHECK(vkCreateCommandPool(vk.device, &pool, nullptr, &sc.pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = sc.pool;
    ai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(vk.device, &ai, &sc.cmd));
}

// Blits the actual game window texture to the desktop swapchain.
void PrepareWindowTexture(u64 window, s32 index, std::shared_ptr<Texture>& frame);

void ReportDrawStats(u64 window_texture);
void NextFrame();
void ReportCompileTime();
void ReportPredicateStats();

double frame_worst_ms = 0;
// (the frame times since the last report, for its 99th percentile: an average says nothing of how even the frames are)
float frame_times_ms[300]; u32 frame_times_count = 0;
u32 frames_over_25 = 0, frames_over_50 = 0;
// The game's thread: window events and frame pacing (the blit follows in queue order).
std::atomic<u64> graphics_module{0};
// The frame rate cap in effect: one of gfx::FrameCaps, 0 for none (the Graphics window; OOT_UNCAPPED=1 overrides, benchmarks).
// Loading: no cap, whatever the setting (the game's loader advances with its frames). A frame counts as loading when it drew
// next to nothing (a loading screen: at most 8 render passes; the title's scene has 16, play near 200), the game read files
// in the last 300 ms, and no movie is playing (a movie reads its file too). Held for 250 ms. OOT_NO_LOAD_UNCAP=1: off.
std::atomic<s64> last_file_read_ns{0}, last_movie_ns{0}; // (fs.cpp, video.cpp: steady clock)
std::atomic<u64> passes_begun{0};                        // (batch.cpp)
std::atomic<bool> loading{false};
static s64 LoadClockNs() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void NoteFrameForLoading() { // (the game's thread, once a frame)
    static const bool off = std::getenv("OOT_NO_LOAD_UNCAP") != nullptr;
    if (off) return;
    static u64 passes_before = 0; static s64 held_until = 0;
    const u64 passes = passes_begun.load(std::memory_order_relaxed); const u64 drawn = passes - passes_before; passes_before = passes;
    const s64 now = LoadClockNs();
    if (drawn <= 8 && now - last_file_read_ns.load(std::memory_order_relaxed) < 300'000'000 && now - last_movie_ns.load(std::memory_order_relaxed) > 500'000'000) held_until = now + 250'000'000;
    const bool is = now < held_until;
    if (is != loading.exchange(is)) { static int told = 0; if (told++ < 8) RT_LOG("frame cap: %s", is ? "off while the game loads" : "back after loading"); }
}
// Frame Generation at Dynamic with a frame cap: the cap is what is to be shown. Generated frames come in whole multiples,
// so the game's own frames are held to cap / k and k - 1 frames made between each two, the least k with which the game
// keeps up (its cost per frame, the time not spent waiting for the cap, decides; it changes after a while, not frame to
// frame). Without a cap Dynamic fills up to the display's refresh rate, as before. dynamic_frames: k (0: not in use).
std::atomic<int> dynamic_frames{0};
double achievable_ms = 0, cap_slept_ms = 0; // (the game thread's)
int DynamicTarget() { // (the rate to be shown, or 0)
    const gfx::Settings& g = gfx::Current();
    static const char* forced = std::getenv("OOT_FRAME_GEN");
    if (forced || g.frame_gen != 7 || g.frame_cap <= 0) return 0;
    static const bool whole = std::getenv("OOT_DYNAMIC_MULTIPLIER") != nullptr; (void)whole;
    int target = g.frame_cap;
    if (const double hz = gfx::display_refresh.load(std::memory_order_relaxed); hz > 30 && target > hz * 1.04) target = (int)(hz + 0.5);
    return target;
}
void UpdateDynamicFrames() {
    // (the whole-multiplier Dynamic, the game held to cap / k: OOT_DYNAMIC_MULTIPLIER=1. Otherwise the game runs at its own
    // rate and only the frames it misses are made: PresentWindowTexture)
    static const bool whole = std::getenv("OOT_DYNAMIC_MULTIPLIER") != nullptr;
    if (!whole) { dynamic_frames.store(0, std::memory_order_relaxed); return; }
    const int target = DynamicTarget();
    if (!target || achievable_ms <= 0) { dynamic_frames.store(0, std::memory_order_relaxed); return; }
    static int k = 1, pending = 0, held = 0;
    static int since_raise = 0, since_lower = 1 << 30, cooldown = 600; // (frames; see below)
    ++since_raise; ++since_lower;
    const double fps = 1000.0 / achievable_ms;
    int need = std::clamp((int)std::ceil(target / (fps * 0.97)), 1, 6); // (3% to spare: a game just at the cap stutters)
    // (fewer made frames only with 15% to spare: held lower, the game's frames cost less - the GPU has time over - and
    // they flipped between 30 and 60 every few seconds)
    if (need < k) need = std::max(need, std::clamp((int)std::ceil(target * 1.15 / (fps * 0.97)), 1, 6));
    if (need == k) held = 0;
    else { if (need != pending) { pending = need; held = 0; }
        // (up soon; down only when it holds, and not within `cooldown` frames of going up - a drop that has to be undone
        // within 300 frames doubles it: held lower, a frame costs the game less, and it flipped back and forth)
        const bool down = need < k;
        if (down && since_raise < cooldown) held = 0;
        if (++held >= (down ? 120 : 30)) {
            if (!down) { if (since_lower < 300) cooldown = std::min(cooldown * 2, 1 << 16); since_raise = 0; }
            else since_lower = 0;
            k = need; held = 0; static int told = 0;
            if (told++ < 20) RT_LOG("frame generation: Dynamic shows %d: the game's frames held to %d, %d made for each", target, target / k, k - 1); } }
    dynamic_frames.store(k, std::memory_order_relaxed);
}
int DynamicFrames() { return DynamicTarget() ? dynamic_frames.load(std::memory_order_relaxed) : 0; }
int EffectiveFrameCap() {
    static const bool uncapped = std::getenv("OOT_UNCAPPED") != nullptr;
    if (loading.load(std::memory_order_relaxed)) return 0;
    // (a game version in which the engine's frame rate was not found - time.cpp takes its graphics module at a place
    // tools/signatures.py looks for - steps a 60th of a second every frame whatever the rate: held to 60, or the game
    // would run fast)
    if (!OOT_AT(0x346c770)) { static bool told = false; if (!told) { told = true; RT_LOG("frame rate: this game version's engine rate was not found: the game is held to 60 frames a second"); }
        const int cap = gfx::Current().frame_cap; return cap && cap < 60 ? cap : 60; }
    if (uncapped) return 0;
    int cap = gfx::Current().frame_cap;
    { static const bool whole = std::getenv("OOT_DYNAMIC_MULTIPLIER") != nullptr;
      if (whole) { if (const int k = DynamicFrames(); k > 1) cap = std::max(1, DynamicTarget() / k); }
      else if (const int target = DynamicTarget()) cap = target; } // (Dynamic: the game up to the cap; the frames it misses are made)
    // (with generated frames a cap is on the game's own frames - 30 shows as 60 - but menus and movies have no 3D scene
    // to make frames from and were shown at the bare cap: a title movie at 30. They get 60. OOT_CAP_MOVIES=1: the cap.)
    {static const bool keep = std::getenv("OOT_CAP_MOVIES") != nullptr;
     if (!keep && cap > 0 && cap < 60 && gfx::Current().frame_gen > 1 && ls::FramesHeld()) cap = 60;}
    // (VSync at Adaptive: a variable refresh rate display follows the game only below its own top rate - past it the
    // display falls back to waiting for it, with the delay of plain vsync. Frames are held 3% under it.)
    if (gfx::Current().vsync == 2) if (const double hz = gfx::display_refresh.load(std::memory_order_relaxed); hz > 30) {
        const int under = (int)(hz * 0.97);
        if (!cap || cap > under) cap = under;
    }
    return cap;
}
// The game may run above 60 frames per second: its engine takes such rates only with a variable refresh rate display.
bool AboveSixty() {
    static const bool off = std::getenv("OOT_NO_VRR") != nullptr; // (diagnostic: the engine holds its rate to 60, as before)
    const int cap = EffectiveFrameCap();
    return !off && (cap == 0 || cap > 60);
}
namespace {
// Real-time game speed (from Hookshot, host/nn_vi.c realtime_step). The engine advances each frame
// by 60 / <its graphics module's nominal frame rate, an int at +0x2c8>, so below 60 fps the game
// ran slow (frame skip compensated by rendering only every other frame: half the frames shown).
// Each present now writes the rate of the last 5 frame intervals there (15-60), carrying the
// rounding error to the next frame so no time is lost. OOT_REALTIME=0: off (frame skip instead).
bool RealtimeOn() { static const bool on = !std::getenv("OOT_REALTIME") || std::atoi(std::getenv("OOT_REALTIME")) != 0; return on; }
void RealtimeStep() {
    if (!RealtimeOn()) return;
    const u64 module = graphics_module.load(std::memory_order_relaxed);
    if (!module) return;
    int* slot = reinterpret_cast<int*>(module + 0x2c8);
    if (*slot < 15 || *slot > 1000) { static bool told = false; if (!told) { told = true; RT_LOG("real-time step: the graphics module's frame rate reads %d; left alone", *slot); } return; }
    static auto last = std::chrono::steady_clock::now();
    static double samples[5], carry = 0; static unsigned count = 0, next = 0; static u64 steps = 0;
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - last).count(); last = now;
    if (dt <= 0 || dt > 0.25) { count = next = 0; carry = 0; return; } // (a load: start again)
    samples[next++ % 5] = dt; if (count < 5) ++count;
    double sum = 0; for (unsigned i = 0; i < count; ++i) sum += samples[i];
    // (the engine takes any rate: it steps by 60 / rate, so 90 or 120 give steps of 2/3 and 1/2 of a 60 Hz frame)
    const int cap = EffectiveFrameCap();
    const int max_fps = cap ? cap : 1000;
    // (the Hacks tab's Game Speed: the step the engine takes for the time that passed, scaled)
    double ratio = std::clamp((sum / count * 60.0 + carry) * gfx::Current().game_speed / 100.0, 60.0 / max_fps, 4.0);
    const int fps = std::clamp((int)(60.0 / ratio + 0.5), 15, max_fps);
    carry = std::clamp(ratio - 60.0 / fps, -0.5, 0.5);
    // OOT_SPEED_TRACE=1: the game's speed, from the step the engine took (its global, 60 / the rate it accepted) against the clock.
    {
        static const bool trace = std::getenv("OOT_SPEED_TRACE") != nullptr;
        static double game = 0, wall = 0; static int kept = 0, frames = 0, wrote = 0;
        if (trace) {
            float step = 1.0f; if (OOT_AT(0x4d41fc8)) std::memcpy(&step, reinterpret_cast<const void*>(OOT_AT(0x4d41fc8)), 4);
            game += step / 60.0; wall += dt; ++frames; kept += *slot == wrote;
            if (wall >= 4.0) { RT_LOG("game speed %.3f (%.1f fps; the engine kept the rate in %d of %d frames, step now %.3f)", game / wall, frames / wall, kept, frames, step); game = wall = 0; kept = frames = 0; }
            wrote = fps;
        }
    }
    *slot = fps;
    // Above 60 the engine keeps a rate only on a display with a variable refresh rate (vi.cpp answers that it has one), and
    // then sets its own frame limiter (+0xfc, which sleeps below 60) to the rate: held at the cap, it never waits.
    // (ported from Hookshot, host/nn_vi.c realtime_step)
    if (max_fps > 60) { int* limit = reinterpret_cast<int*>(module + 0xfc); if (*limit > 0 && *limit < 60) *limit = 60; }
    if (steps++ % 3000 == 0) RT_LOG("real-time step: ratio %.3f, game frame rate %d", ratio, fps);
}
}
// Window events that are the player's input: the mouse for the camera and its bound buttons, and the window's own keys
// (Escape lets the mouse go, F11 or Alt+Enter switch fullscreen).
static void InputEvent(const SDL_Event& e) {
    switch (e.type) {
    case SDL_EVENT_MOUSE_MOTION:
        if (input::captured.load(std::memory_order_relaxed)) input::MouseMoved(e.motion.xrel, e.motion.yrel);
        else { const float d = SDL_GetWindowPixelDensity(Vk().window); input::PointerAt(e.motion.x * d, e.motion.y * d, !nvn::overlay::Shown()); } // (the game's menus: a pointer)
        break;
    case SDL_EVENT_WINDOW_MOUSE_LEAVE: input::PointerAt(0, 0, false); break;
    case SDL_EVENT_MOUSE_WHEEL:
        if (!input::captured.load() && input::MenuPointerLive() && !nvn::overlay::Shown()) input::PointerWheel(e.wheel.y);
        else input::MouseWheel(e.wheel.y);
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (input::captured.load()) input::MouseButton(e.button.button, true);
        else if (nvn::overlay::Shown()) {}
        else if (input::MenuPointerLive()) { const float d = SDL_GetWindowPixelDensity(Vk().window); input::PointerAt(e.button.x * d, e.button.y * d, true); input::PointerPress(e.button.button); }
        else input::release_asked = false;
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP: input::MouseButton(e.button.button, false); break;
    case SDL_EVENT_KEY_DOWN:
        if (e.key.repeat) break;
        if (e.key.scancode == SDL_SCANCODE_ESCAPE && input::captured.load()) input::release_asked = true;
        if (e.key.scancode == SDL_SCANCODE_F12) screenshot_asked = true;
        if (e.key.scancode == SDL_SCANCODE_PAUSE) { const bool now = !gfx::pause_toggled.load(); gfx::pause_toggled.store(now); RT_LOG("Pause key: the game %s", now ? "holds" : "goes on"); }
        if (e.key.scancode == SDL_SCANCODE_F11 || (e.key.scancode == SDL_SCANCODE_RETURN && (e.key.mod & SDL_KMOD_ALT))) {
            gfx::Settings g = gfx::Current(); g.display_mode = g.display_mode ? 0 : 1; gfx::Set(g);
        }
        break;
    default: break;
    }
}

std::atomic<bool> game_held{false}; // (the game held by a pause: the freeze watch waits)
void PresentPacing() {
    ::LogLoadingStretch();
    {   // Pause: the Pause key, or Pause in Background with another window in front. The game's main thread holds here, at
        // the start of its frame: its workers wait for it, nothing is drawn or presented (the last picture stays), the GPU
        // idles, and the sound is silent (audio.cpp). Going on, the real-time step starts again (a gap over 0.25 s), so the
        // game does not catch up on the time it held.
        static const bool hidden = std::getenv("OOT_WINDOW_HIDDEN") != nullptr; // (hidden test sessions never have the focus)
        const auto held = [] { return gfx::pause_toggled.load(std::memory_order_relaxed) ||
                                      (!hidden && gfx::Current().pause_background && !gfx::window_focused.load(std::memory_order_relaxed)); };
        if (held()) {
            {
                RT_LOG("pause: the game holds"); game_held.store(true);
                const auto from = std::chrono::steady_clock::now();
                while (held() && !nvn::overlay::leave_request.load(std::memory_order_relaxed)) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                game_held.store(false);
                RT_LOG("pause: the game goes on after %.1f s", std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count());
            }
        }
    }
    // (game thread time per frame: its own work since the last call, and the waits in here)
    static auto left = std::chrono::steady_clock::now(); static double work_ms = 0, wait_ms = 0; static u32 calls = 0;
    const auto entered = std::chrono::steady_clock::now();
    work_ms += std::chrono::duration<double, std::milli>(entered - left).count();
    struct Leave { std::chrono::steady_clock::time_point entered; ~Leave() {
        left = std::chrono::steady_clock::now(); wait_ms += std::chrono::duration<double, std::milli>(left - entered).count();
        if (++calls % 300 == 0) { RT_LOG("game thread per frame: %.2f ms own work, %.2f ms waiting in present pacing", work_ms / 300, wait_ms / 300); work_ms = wait_ms = 0; } } } leave{entered};
    rt::CoreRelease release; // waits on the GPU
    if (nvn::TimelineOn()) RT_LOG("T %.2f pacing enter", nvn::TimelineMs());
    struct TlLeave { ~TlLeave() { if (nvn::TimelineOn()) RT_LOG("T %.2f pacing leave", nvn::TimelineMs()); } } tl_leave;
    { static const char* t = std::getenv("OOT_THROTTLE_MS"); if (t) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(t))); } // diagnostic
    if (!nvn::BackgroundGpuThreads()) nvn::Submit();
    // Frame pacing as on the console: the GPU may still run this frame while the game prepares
    // the next, but no further. The game double-buffers per-frame data on that assumption;
    // running further ahead overwrites buffers the GPU still reads.
    {
        static u64 previous_frame = 0;
        const u64 this_frame = SubmittedBatches();
        static const bool sync_frames = std::getenv("OOT_SYNC_FRAMES") != nullptr; // diagnostic: no overlap
        WaitForBatches(sync_frames ? this_frame : previous_frame);
        previous_frame = this_frame;
    }
    // The cap (30/60/90/120, or none): with the real-time step the game's speed follows the clock at any rate; without it
    // (OOT_REALTIME=0, frame skip) the game advances one fixed step per frame, so frames are held to 60 at most.
    {
        static auto next = std::chrono::steady_clock::now();
        NoteFrameForLoading();
        int cap = EffectiveFrameCap();
        static const bool benchmark = std::getenv("OOT_UNCAPPED") != nullptr; // (never limited, as before)
        if (!benchmark && !RealtimeOn() && (cap > 60 || !cap)) cap = 60;
        if (cap) {
            const auto period = std::chrono::nanoseconds(1000000000LL / cap);
            auto now = std::chrono::steady_clock::now();
            cap_slept_ms = next > now ? std::chrono::duration<double, std::milli>(next - now).count() : 0.0;
            if (next > now) {
                // (precise: sleep to just short of the time, then spin; a plain sleep overshoots by a scheduler tick)
                // (Linux: the pacing thread's sleeps with 1 us of timer slack, not 50, wake ~8 us late at the median and
                // ~300 us at the 99th percentile, so 0.4 ms of spin covers them: measured 2026-12-21 at a 60 fps cap in
                // the Market, the same frame intervals (p99 16.67 ms, none over 20) for ~3% of a core less. Windows
                // keeps 1.2 ms. OOT_PACING_SPIN_US sets the spin, OOT_PACING_SLACK_NS the slack)
                static const auto spin = std::chrono::microseconds([] {
#ifdef __linux__
                    const char* slack = std::getenv("OOT_PACING_SLACK_NS");
                    prctl(PR_SET_TIMERSLACK, slack ? std::strtoul(slack, nullptr, 10) : 1000ul, 0, 0, 0);
                    const long fallback = 400;
#else
                    const long fallback = 1200;
#endif
                    const char* e = std::getenv("OOT_PACING_SPIN_US");
                    return e ? std::atol(e) : fallback;
                }());
                if (next - now > spin) rt::SleepUntilNs(std::chrono::duration_cast<std::chrono::nanoseconds>((next - spin).time_since_epoch()).count());
                while (std::chrono::steady_clock::now() < next) { }
                now = std::chrono::steady_clock::now();
            }
            next = std::max(next, now - std::chrono::milliseconds(50)) + period;
        } else next = std::chrono::steady_clock::now();
    }
    RealtimeStep();
    cheats::Tick();
    {   // Frame intervals (smoothness): median, 99th percentile, worst, and how many missed a 60 Hz refresh.
        static auto last = std::chrono::steady_clock::now();
        static std::vector<float> intervals; intervals.reserve(600);
        const auto now = std::chrono::steady_clock::now();
        const float ms = std::chrono::duration<float, std::milli>(now - last).count(); last = now;
        if (ms < 1000) intervals.push_back(ms);
        if (ms < 250 && !loading.load(std::memory_order_relaxed)) { // (Dynamic: what a frame costs the game, without the cap's wait)
            const double cost = std::max(1.0, ms - cap_slept_ms);
            achievable_ms = achievable_ms > 0 ? achievable_ms + (cost - achievable_ms) * 0.05 : cost;
        }
        cap_slept_ms = 0;
        UpdateDynamicFrames();
        if (intervals.size() >= 600) {
            std::vector<float> v = intervals; std::sort(v.begin(), v.end());
            const size_t over20 = v.end() - std::upper_bound(v.begin(), v.end(), 20.0f), over33 = v.end() - std::upper_bound(v.begin(), v.end(), 33.4f);
            RT_LOG("frame intervals (600): median %.2f ms, p99 %.2f ms, worst %.1f ms; %zu over 20 ms, %zu over 33 ms",
                   v[v.size() / 2], v[v.size() * 99 / 100], v.back(), over20, over33);
            intervals.clear();
        }
    }
    {   // Render scale: the engine's fixed-resolution path at the chosen scale (after its dynamic path ran
        // a few frames, which fills fields the 3D reads); 0 keeps the game's own dynamic resolution.
        const int scale = gfx::EffectiveRenderScale(); // (the Render Resolution row's, or the Upscaler Quality's with DLSS / FSR)
        const float v = scale / 100.0f; unsigned bits; std::memcpy(&bits, &v, 4);
        if (scale) oot_fixed_scale_bits = bits;
        oot_fixed_resolution = scale > 0 && oot_dynres_runs >= 30;
        // OOT_RENDER_HEIGHT=<pixels> (experiment): the engine's current render height (three copies, +0x78 +0xdc +0x140 of
        // the dynamic-resolution context: 810 handheld, 1080 docked as shipped), written each frame.
        static const float height = std::getenv("OOT_RENDER_HEIGHT") ? (float)std::atof(std::getenv("OOT_RENDER_HEIGHT")) : 0.0f;
        if (height > 0 && oot_dynres_context) for (u32 at : {0x78u, 0xdcu, 0x140u}) std::memcpy(reinterpret_cast<void*>(oot_dynres_context + at), &height, 4);
        if (std::getenv("OOT_DYNRES_DUMP") && oot_dynres_context) { static u64 m = 0; if (m++ % 600 == 300) {
            const u32* w = reinterpret_cast<const u32*>(oot_dynres_context); std::string t;
            for (u32 i = 0; i < 0x200 / 4; ++i) { char b[24]; std::snprintf(b, sizeof b, " %03x:%08x", i * 4, w[i]); t += b; }
            RT_LOG("dynres context %#llx:%s", (unsigned long long)oot_dynres_context, t.c_str()); } }
        { static u64 n = 0; if (n++ % 600 == 0) RT_LOG("render scale: %s (%d%%), engine dynamic-resolution frames %d", oot_fixed_resolution ? "fixed" : "game's dynamic", scale, oot_dynres_runs); }
    }
    {   // The Graphics screen's window size and display mode (on the thread that handles window events).
        static u64 applied = 0;
        if (applied != gfx::Generation()) {
            applied = gfx::Generation();
            const auto& g = gfx::Current();
            static const int sizes[][2] = {{0, 0}, {1280, 720}, {1600, 900}, {1920, 1080}, {2560, 1440}, {3840, 2160}, {1280, 800}, {1920, 1200}, {2560, 1600}, {3440, 1440}};
            SDL_SetWindowFullscreen(Vk().window, g.display_mode == 1);
            // (sizes are real pixels; SDL takes window coordinates, which a scaled desktop divides)
            const float density = std::max(0.25f, SDL_GetWindowPixelDensity(Vk().window));
            if (g.display_mode == 0 && g.resolution > 0) SDL_SetWindowSize(Vk().window, (int)std::lround(sizes[g.resolution][0] / density), (int)std::lround(sizes[g.resolution][1] / density));
        }
    }
    // (the settings window's Quit Game and Restart Game; OOT_TEST_LEAVE=<1|2>: asked for after 600 frames, for tests)
    {static const int test_leave = std::getenv("OOT_TEST_LEAVE") ? std::atoi(std::getenv("OOT_TEST_LEAVE")) : 0; static int frames = 0;
     if (test_leave && ++frames == 600 && !std::getenv("OOT_LEFT_ONCE")) { 
#ifdef _WIN32
        _putenv_s("OOT_LEFT_ONCE", "1");
#else
        setenv("OOT_LEFT_ONCE", "1", 1);
#endif
        nvn::overlay::leave_request.store(test_leave); }
     if (const int leave = nvn::overlay::leave_request.exchange(0)) {
        RT_LOG("%s from the settings window", leave == 2 ? "restart" : "quit");
        ::WaitForGameWrites(); // (fs.cpp: a save being written is finished first)
        SavePipelineCacheBlocking(); plist::Save(true);
        if (leave == 2) rt::RestartProcess();
        std::_Exit(0); } }
    SDL_Event e;
    while (NextWindowEvent(&e)) {
        if (e.type == SDL_EVENT_QUIT) { ::WaitForGameWrites(); SavePipelineCacheBlocking(); plist::Save(true); std::_Exit(0); }
        InputEvent(e);
        nvn::overlay::Event(e);
    }
    // The mouse is the game's (hidden, its motion the camera's) while the window has the focus, the settings window is
    // closed, a mouse camera is chosen and Escape has not let it go; a click in the window takes it again.
    {
        static const bool hidden = std::getenv("OOT_WINDOW_HIDDEN") != nullptr;
        const bool focused = (SDL_GetWindowFlags(Vk().window) & SDL_WINDOW_INPUT_FOCUS) != 0;
        // (and no menu of the game's has the pointer: over those the mouse points and clicks, engine_hooks.cpp)
        const bool menu = input::Current().mouse_menus && input::MenuPointerLive();
        const bool want = !hidden && focused && input::Current().mouse_camera != 0 && !nvn::overlay::Shown() && !input::release_asked.load() && !menu;
        if (want != input::captured.load()) {
            if (SDL_SetWindowRelativeMouseMode(Vk().window, want) || !want) {
                input::captured = want;
                if (!want) for (int b = 1; b <= 5; ++b) input::MouseButton(b, false);
                float dx, dy; input::TakeMotion(dx, dy); // (nothing from before counts)
            }
        }
    }
}
// One frame of the pre-game progress screen (prewarm.cpp), on the thread that polls events: the window cleared and the
// ImGui screen over it. True when its Skip button was clicked.
bool PresentProgress(const overlay::Progress& progress) {
    auto& vk = Vk();
    CreateSwapchain();
    if (!sc.swapchain) return false;
    vkWaitForFences(vk.device, 1, &sc.fence, VK_TRUE, UINT64_MAX);
    {
        int pw = 0, ph = 0; SDL_GetWindowSizeInPixels(vk.window, &pw, &ph);
        const bool resized = pw > 0 && ph > 0 && ((u32)pw != sc.extent.width || (u32)ph != sc.extent.height);
        if (built_vsync != gfx::Current().vsync || built_output != output::Signature() || latency::SwapchainStale() || resized) { std::lock_guard lock{vk.queue_mutex}; std::lock_guard copy{vk.copy_mutex}; vkDeviceWaitIdle(vk.device); Build(); }
    }
    u32 image_index;
    VkResult r = vkAcquireNextImageKHR(vk.device, sc.swapchain, 100'000'000, sc.acquired, VK_NULL_HANDLE, &image_index);
    if (r == VK_TIMEOUT || r == VK_NOT_READY) return false;
    std::lock_guard lock{vk.queue_mutex};
    if (r == VK_ERROR_OUT_OF_DATE_KHR) { std::lock_guard copy{vk.copy_mutex}; vkDeviceWaitIdle(vk.device); Build(); return false; }
    vkResetFences(vk.device, 1, &sc.fence);
    vkResetCommandBuffer(sc.cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(sc.cmd, &bi);
    // (composed into the swapchain's image, or into output.cpp's on its way to an HDR one)
    const VkImage swap_image = sc.images[image_index];
    const VkImage dst = output::Intermediate() ? output::Target(sc.extent, sc.format) : swap_image;
    VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_dst.image = dst; to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
    VkClearColorValue black{{0, 0, 0, 1.0f}};
    vkCmdClearColorImage(sc.cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &to_dst.subresourceRange);
    VkMemoryBarrier cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    cleared.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; cleared.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cleared, 0, nullptr, 0, nullptr);
    const bool skip = nvn::overlay::RecordProgress(sc.cmd, dst, sc.format, sc.extent, progress);
    // (a file named "snap" in the OOT_PRESENT_DUMP directory takes this image, as in the game's frames)
    const bool dumping = dump.dir && std::remove((std::string(dump.dir) + "/snap").c_str()) == 0;
    VkImageLayout last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    if (dumping) {
        EnsureDumpBuffer((VkDeviceSize)sc.extent.width * sc.extent.height * 4);
        VkImageMemoryBarrier to_src = to_dst;
        to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; copy.imageExtent = {sc.extent.width, sc.extent.height, 1};
        vkCmdCopyImageToBuffer(sc.cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dump.buffer, 1, &copy);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    if (dst != swap_image) { output::ToSwapchain(sc.cmd, last, swap_image, sc.extent); last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; }
    VkImageMemoryBarrier to_present = to_dst;
    to_present.image = swap_image;
    to_present.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT; to_present.dstAccessMask = 0;
    to_present.oldLayout = last; to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_present);
    vkEndCommandBuffer(sc.cmd);
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1; submit.pWaitSemaphores = &sc.acquired; submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1; submit.pCommandBuffers = &sc.cmd;
    submit.signalSemaphoreCount = 1; submit.pSignalSemaphores = &sc.rendered[image_index];
    VK_CHECK(vkQueueSubmit(vk.queue, 1, &submit, sc.fence));
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1; present.pWaitSemaphores = &sc.rendered[image_index];
    present.swapchainCount = 1; present.pSwapchains = &sc.swapchain; present.pImageIndices = &image_index;
    r = vkQueuePresentKHR(vk.queue, &present);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) { std::lock_guard copy{vk.copy_mutex}; vkDeviceWaitIdle(vk.device); Build(); }
    static u64 shots = 0;
    if (dumping) { vkWaitForFences(vk.device, 1, &sc.fence, VK_TRUE, UINT64_MAX); WriteDump(1000000 + shots++); }
    return skip;
}

// In the presenting queue's order: after the frame's rendering was recorded.
std::atomic<s32> window_crop[4]{};
void SetWindowCrop(s32 x, s32 y, s32 w, s32 h) { window_crop[0] = x; window_crop[1] = y; window_crop[2] = w; window_crop[3] = h; }
void GetWindowCrop(s32* out) {
    for (int i = 0; i < 4; ++i) out[i] = window_crop[i].load(std::memory_order_relaxed);
    if (out[2] <= 0 || out[3] <= 0) { out[0] = out[1] = 0; out[2] = 1920; out[3] = 1080; } // (never set: as answered before)
}
namespace {
// ---- frame generation's presenting thread (output.h fg) ----------------------------------------------------------------
// With Frame Generation on, the thread that finishes the game's frames (PresentWindowTexture) composes each one, has
// the frames between it and the one before made (output::fg::Generate: NVIDIA DLSS Frame Generation or AMD FSR 3.1's,
// the vendored engines) and posts the set here. This thread shows the made frames one after another, evenly spaced over
// the game's frame time, and the game's own frame last - so the game's thread never waits for the display, at the price
// of one frame's time of delay. The swapchain and fg's pictures are this thread's while a set is shown (swap_mutex): the
// other thread takes it before it records the next set. OOT_FRAME_GEN=<n> forces the multiplier.
std::mutex swap_mutex;
struct FgPresenter {
    std::mutex m; std::condition_variable cv;
    int slot = -1, made = 0; double interval = 1.0 / 30; std::chrono::steady_clock::time_point posted_at; bool pending = false;
    // (Dynamic: each picture's own time - the made ones, then the game's own if `own` - on the display's even clock)
    bool placed = false, own = true; std::chrono::steady_clock::time_point at[output::fg::MostMade + 1];
    std::atomic<bool> rebuild_wanted{false};
    std::once_flag started;
    std::atomic<u64> shown{0};
    std::atomic<float> shown_fps{0};
} fgp;
bool FgWanted() {
    static const char* forced = std::getenv("OOT_FRAME_GEN");
    return forced ? std::atoi(forced) > 1 : gfx::Current().frame_gen > 1;
}
void FgLoop() {
    rt::SetThreadName("frame-gen");
    auto& vk = Vk();
    constexpr int Steps = output::fg::MostMade + 1;
    VkCommandPool pool; VkCommandBuffer cmds[Steps]; VkFence fences[Steps]; VkSemaphore acquired[Steps]; int used = 0;
    {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pi.queueFamilyIndex = vk.queue_family;
        VK_CHECK(vkCreateCommandPool(vk.device, &pi, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = pool; ai.commandBufferCount = Steps; VK_CHECK(vkAllocateCommandBuffers(vk.device, &ai, cmds));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (int i = 0; i < Steps; ++i) { VK_CHECK(vkCreateFence(vk.device, &fi, nullptr, &fences[i])); VK_CHECK(vkCreateSemaphore(vk.device, &si, nullptr, &acquired[i])); }
    }
    u64 cycles = 0, shown_before = 0, made_total = 0; auto report_at = std::chrono::steady_clock::now(), rate_at = report_at; u64 rate_before = 0; int said = -1;
    for (;;) {
        int slot, made; double interval; std::chrono::steady_clock::time_point at; bool placed, own; std::chrono::steady_clock::time_point times[output::fg::MostMade + 1];
        { std::unique_lock lock{fgp.m}; fgp.cv.wait(lock, [] { return fgp.pending; }); fgp.pending = false; slot = fgp.slot; made = fgp.made; interval = fgp.interval; at = fgp.posted_at;
          placed = fgp.placed; own = fgp.own; std::copy(std::begin(fgp.at), std::end(fgp.at), times); }
        { static const bool trace = std::getenv("OOT_FG_TRACE") != nullptr; static int shown = 0;
          if (trace && (shown++ < 10 || shown % 100 == 0)) RT_LOG("fg set: made %d placed %d own %d, first at %+.2f ms", made, (int)placed, (int)own, std::chrono::duration<double, std::milli>(times[0] - std::chrono::steady_clock::now()).count()); }
        std::lock_guard swap{swap_mutex};
        // (only the fences of what was submitted: a set a newer one overtook skips its made frames, and waiting on their
        // fences - never submitted - stopped this thread for good while the game ran on: the picture froze)
        if (used) { VkFence wait[Steps]; int n = 0; for (int i = 0; i < Steps; ++i) if (used & (1 << i)) wait[n++] = fences[i];
            VK_CHECK(vkWaitForFences(vk.device, (u32)n, wait, VK_TRUE, UINT64_MAX)); VK_CHECK(vkResetFences(vk.device, (u32)n, wait)); used = 0; }
        if (!sc.swapchain || fgp.rebuild_wanted.load()) continue;
        if (made != said) { said = made; if (made) RT_LOG("frame generation: %d made for each of the game's frames by %s (%.0f fps of the game's)", made, ls::FrameMaker(), 1.0 / interval); }
        const int steps = made + (placed && !own ? 0 : 1);
        bool failed = false;
        for (int i = 0; i < steps && !failed; ++i) {
            // (a newer set is waiting: the rest of this one is too late to show. Its own frame is shown in place of the
            // made ones left, so the game's frames always reach the display)
            bool overtaken; { std::lock_guard lock{fgp.m}; overtaken = fgp.pending; }
            if (overtaken && i < made) i = made;
            const VkCommandBuffer cmd = cmds[i];
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            u32 image_index = 0;
            const VkResult got = vkAcquireNextImageKHR(vk.device, sc.swapchain, 100'000'000, acquired[i], VK_NULL_HANDLE, &image_index);
            if (got == VK_ERROR_OUT_OF_DATE_KHR) { fgp.rebuild_wanted = true; break; }
            if (got != VK_SUCCESS && got != VK_SUBOPTIMAL_KHR) break; // (a hidden window: nothing shown)
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            if (i < made) output::fg::ShowMade(cmd, i, sc.images[image_index], sc.extent);
            else output::fg::ShowSlot(cmd, slot, sc.images[image_index], sc.extent);
            VkImageMemoryBarrier to_present{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            to_present.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; to_present.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            to_present.srcQueueFamilyIndex = to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; to_present.image = sc.images[image_index]; to_present.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_present);
            VK_CHECK(vkEndCommandBuffer(cmd));
            const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.waitSemaphoreCount = 1; submit.pWaitSemaphores = &acquired[i]; submit.pWaitDstStageMask = &wait_stage;
            submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd; submit.signalSemaphoreCount = 1; submit.pSignalSemaphores = &sc.rendered[image_index];
            { std::lock_guard queue{vk.queue_mutex}; VK_CHECK(vkQueueSubmit(vk.queue, 1, &submit, fences[i])); }
            used |= 1 << i;
            // (its time: the set's pictures a frame time apart in all, the first at once)
            if (placed) rt::SleepUntilNs(std::chrono::duration_cast<std::chrono::nanoseconds>(times[i].time_since_epoch()).count());
            else if (i > 0) rt::SleepUntilNs(std::chrono::duration_cast<std::chrono::nanoseconds>((at + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(interval * i / steps))).time_since_epoch()).count());
            VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR}; present.waitSemaphoreCount = 1; present.pWaitSemaphores = &sc.rendered[image_index];
            present.swapchainCount = 1; present.pSwapchains = &sc.swapchain; present.pImageIndices = &image_index;
            VkResult shown;
            { std::lock_guard queue{vk.queue_mutex}; shown = vkQueuePresentKHR(vk.queue, &present); }
            if (shown == VK_ERROR_OUT_OF_DATE_KHR || shown == VK_SUBOPTIMAL_KHR) fgp.rebuild_wanted = true;
            else if (shown != VK_SUCCESS) failed = true;
            fgp.shown.fetch_add(1, std::memory_order_relaxed);
        }
        { static const bool trace = std::getenv("OOT_FG_TRACE") != nullptr; static int n = 0; if (trace && ++n % 100 == 0) RT_LOG("fg set done: %d shown, failed %d", steps, (int)failed); }
        made_total += made;
        const auto now = std::chrono::steady_clock::now();
        if (const double secs = std::chrono::duration<double>(now - rate_at).count(); secs >= 0.5) { // (the counter's rate)
            const u64 total = fgp.shown.load(); fgp.shown_fps = made_total ? (float)((total - rate_before) / secs) : 0.0f; rate_before = total; rate_at = now; made_total = 0; }
        if (++cycles % 300 == 0) {
            const double secs = std::chrono::duration<double>(now - report_at).count(); report_at = now;
            const u64 total = fgp.shown.load(); RT_LOG("frame generation: %.1f pictures a second shown from %.1f of the game's", (total - shown_before) / secs, 300 / secs); shown_before = total;
        }
    }
}
void FgPost(int slot, int made, double interval, bool placed = false, bool own = true, const std::chrono::steady_clock::time_point* at = nullptr) {
    std::call_once(fgp.started, [] { std::thread(FgLoop).detach(); });
    { std::lock_guard lock{fgp.m}; fgp.slot = slot; fgp.made = made; fgp.interval = interval; fgp.posted_at = std::chrono::steady_clock::now(); fgp.pending = true;
      fgp.placed = placed; fgp.own = own; if (at) std::copy(at, at + made + (own ? 1 : 0), fgp.at); }
    fgp.cv.notify_one();
}
} // namespace

float ShownFps() { return fgp.shown_fps.load(std::memory_order_relaxed); }
std::atomic<float> cost_gpu{0}, cost_record{0}, cost_submits{0};
FrameCosts LastFrameCosts() { return {cost_gpu.load(std::memory_order_relaxed), cost_record.load(std::memory_order_relaxed), cost_submits.load(std::memory_order_relaxed)}; }
// A freeze: no picture for 10 s while the game runs (a hang after a load, seen with Frame Generation and without) left a
// log that ended mid-sentence. A watchdog now writes every thread's call chain to the log when that happens (three
// times at most in a run, again only after pictures came back), so the log sent after a freeze says where each one
// waits. OOT_NO_FREEZE_WATCH=1: off; OOT_FREEZE_WATCH_SECS=<s>: another time (10).
std::atomic<u64> pictures_presented{0};
void StartFreezeWatch() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (std::getenv("OOT_NO_FREEZE_WATCH")) return;
        std::thread([] {
            rt::SetThreadName("freeze-watch");
            static const int after = std::getenv("OOT_FREEZE_WATCH_SECS") ? std::max(1, std::atoi(std::getenv("OOT_FREEZE_WATCH_SECS"))) : 10;
            u64 seen = pictures_presented.load(); int still = 0, told = 0; bool armed = true;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const u64 now = pictures_presented.load();
                if (now != seen) { seen = now; still = 0; armed = true; continue; }
                if (game_held.load(std::memory_order_relaxed)) { still = 0; continue; } // (paused: no picture is expected)
                if (++still >= after && armed && told < 3) {
                    armed = false; ++told;
                    char why[96]; std::snprintf(why, sizeof why, "no picture shown for %d s (after %llu)", still, (unsigned long long)now);
                    rt::DumpThreadStacks(why);
                }
            }
        }).detach();
    });
}
void PresentWindowTexture(u64 window, s32 index) {
    rt::CoreRelease release; // waits on the swapchain
    { const u64 n = pictures_presented.fetch_add(1, std::memory_order_relaxed) + 1; StartFreezeWatch();
      static const u64 test_at = std::getenv("OOT_TEST_STACKS_AT") ? std::strtoull(std::getenv("OOT_TEST_STACKS_AT"), nullptr, 10) : 0; // (test: the dump at that picture)
      if (test_at && n == test_at) std::thread([] { rt::DumpThreadStacks("a test (OOT_TEST_STACKS_AT)"); }).detach(); }
    if (nvn::TimelineOn()) RT_LOG("T %.2f present", nvn::TimelineMs());
    { 
#ifdef __linux__
      static thread_local const int tid = (int)syscall(SYS_gettid);
#else
      const int tid = 0;
#endif
      ::profile_present_tid.store(tid, std::memory_order_relaxed); }
    nvn::last_present_ns = nvn::GuestTimestampNs();
    if (CurrentFrameSkipped()) { nvn::Submit(); NextFrame(); return; } // (frame skip: nothing rendered, nothing shown)
    auto& vk = Vk();
    // (the swapchain is the frame generation thread's while one of its cycles runs: taken here to build it again, and
    // for the whole of this function when this thread shows the frame itself)
    std::unique_lock<std::mutex> swap_lock{swap_mutex, std::defer_lock};
    if (!sc.swapchain) { // (a failed replacement: build again)
        swap_lock.lock();
        std::lock_guard lock{vk.queue_mutex}; std::lock_guard copy{vk.copy_mutex}; vkDeviceWaitIdle(vk.device); Build();
    }
    if (!sc.swapchain) { nvn::Submit(); return; }
    auto _pt=std::chrono::steady_clock::now();
    VK_CHECK(vkWaitForFences(vk.device, 1, &sc.fence, VK_TRUE, UINT64_MAX));
    PrepareWindowTexture(window,index,sc.frame);
    nvn::Submit(); // includes the private frame copy, before its presentation in queue order
    {   // Rebuild for a new VSync choice or window size (Wayland reports no out-of-date swapchain on resize).
        int pw = 0, ph = 0; SDL_GetWindowSizeInPixels(vk.window, &pw, &ph);
        const bool resized = pw > 0 && ph > 0 && ((u32)pw != sc.extent.width || (u32)ph != sc.extent.height);
        if (built_vsync != gfx::Current().vsync || built_output != output::Signature() || latency::SwapchainStale() || resized || fgp.rebuild_wanted.load()) {
            if (!swap_lock.owns_lock()) swap_lock.lock();
            fgp.rebuild_wanted = false;
            std::lock_guard lock{vk.queue_mutex}; std::lock_guard copy{vk.copy_mutex}; vkDeviceWaitIdle(vk.device); Build(); }
    }
    if (!sc.swapchain) return; // (the rebuild failed: again at the next present)
    // Frame generation: this frame goes into the next image of its ring and to its thread, not to the swapchain.
    static VkExtent2D fg_extent{}; static bool fg_ok = false; static u32 fg_next = 0; static bool fg_have_before = false; static u64 fg_sequence = 0;
    bool fg = FgWanted();
    if (fg && (fg_extent.width != sc.extent.width || fg_extent.height != sc.extent.height)) {
        if (!swap_lock.owns_lock()) swap_lock.lock(); // (the set being shown ends first: its pictures are made again)
        std::lock_guard lock{vk.queue_mutex}; std::lock_guard copy{vk.copy_mutex}; vkDeviceWaitIdle(vk.device);
        fg_ok = output::fg::Size(sc.extent, sc.format); fg_extent = sc.extent; fg_have_before = false;
    }
    fg = fg && fg_ok;
    // With frame generation this thread never waits for the one that shows the frames: it records the next set while
    // the last is still on its way to the display, and that thread drops what a newer set overtakes (FgLoop). Waiting
    // here tied the game to the display: where the made frames came faster than the display took them (2x of 90 fps on
    // a 144 Hz screen) the game was held to half the display's rate - "halved, then doubled". Without frame generation
    // the swapchain is this thread's: a set still being shown ends first.
    if (!fg) {
        if (!swap_lock.owns_lock()) swap_lock.lock();
        fg_have_before = false; { std::lock_guard lock{fgp.m}; fgp.pending = false; fgp.shown_fps = 0.0f; } // (nothing posted before is shown after this frame)
        // (frame generation off for 120 presents: its pictures - ten at the window's size, 150 MiB at 1440p, 330 at 4K -
        // let go; made again if it comes back on)
        static u32 off_for = 0;
        if (fg_extent.width && ++off_for >= 120) {
            { std::lock_guard lock{vk.queue_mutex}; std::lock_guard copy{vk.copy_mutex}; vkDeviceWaitIdle(vk.device); }
            const u64 freed = output::fg::Release(); fg_extent = {}; fg_ok = false; off_for = 0;
            RT_LOG("frame generation: off - its pictures let go (%.0f MiB)", freed / 1048576.0);
        }
        if (fg_extent.width == 0) off_for = 0;
    } else if (swap_lock.owns_lock()) swap_lock.unlock();
    const int fg_slot = fg ? (int)(fg_next++ % output::fg::Slots) : -1;
    { const double _ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-_pt).count(); if(_ms>30)RT_LOG("present step previous blit fence: %.1f ms",_ms); _pt=std::chrono::steady_clock::now(); }
    u32 image_index = 0;
    // A hidden or occluded window may not return images for a long time: never block the game
    // (and never hold the queue lock) on that; this frame is simply not shown.
    VkResult r = fg ? VK_SUCCESS : vkAcquireNextImageKHR(vk.device, sc.swapchain, 100'000'000, sc.acquired, VK_NULL_HANDLE, &image_index);
    { const double _ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-_pt).count(); if(_ms>30)RT_LOG("present step acquire: %.1f ms",_ms); _pt=std::chrono::steady_clock::now(); }
    if (r == VK_TIMEOUT || r == VK_NOT_READY) return;
    std::lock_guard lock{vk.queue_mutex};
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        std::lock_guard copy{vk.copy_mutex};
        VK_CHECK(vkDeviceWaitIdle(vk.device));
        Build();
        return;
    }
    const bool acquired_suboptimal = r == VK_SUBOPTIMAL_KHR;
    if (!acquired_suboptimal) VK_CHECK(r);
    // SUBOPTIMAL still acquired an image and scheduled the semaphore signal.
    // Submit/present that image before replacing its swapchain and semaphores.
    VK_CHECK(vkResetFences(vk.device, 1, &sc.fence));
    VK_CHECK(vkResetCommandBuffer(sc.cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(sc.cmd, &bi));
    if(vk.checkpoint)vk.checkpoint(sc.cmd,reinterpret_cast<void*>(3));
    // (composed into the swapchain's image, or into output.cpp's on its way to an HDR one)
    const VkImage swap_image = fg ? VK_NULL_HANDLE : sc.images[image_index];
    const VkImage dst = fg ? output::fg::Compose() : output::Intermediate() ? output::Target(sc.extent, sc.format) : swap_image;
    VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_dst.srcAccessMask = 0;
    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_dst.image = dst;
    to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &to_dst);
    // (the game's crop when it starts at the texture's corner and lies inside it: the handheld profile's 1920x1080)
    VkExtent2D src_extent{sc.frame->width,sc.frame->height};
    { const s32 cw = window_crop[2].load(std::memory_order_relaxed), ch = window_crop[3].load(std::memory_order_relaxed);
      if (!window_crop[0].load(std::memory_order_relaxed) && !window_crop[1].load(std::memory_order_relaxed) && cw >= 16 && ch >= 16 && (u32)cw <= src_extent.width && (u32)ch <= src_extent.height) src_extent = {(u32)cw, (u32)ch}; }
    { static VkExtent2D told{};
      if (src_extent.width != told.width || src_extent.height != told.height) { told = src_extent; RT_LOG("present: the picture is %u x %u of %u x %u", told.width, told.height, sc.frame->width, sc.frame->height); } }
    const VkImage src = sc.frame->image;
    if (src) {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {(s32)src_extent.width, (s32)src_extent.height, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        // Fit the picture into the window at its own aspect ratio (black bars elsewhere).
        s32 w = (s32)sc.extent.width, h = (s32)sc.extent.height;
        if (gfx::Current().aspect == 1) {} // (the Aspect Ratio row at Stretched: the whole window)
        else if ((u64)w * src_extent.height > (u64)h * src_extent.width) w = (s32)((u64)h * src_extent.width / src_extent.height);
        else h = (s32)((u64)w * src_extent.height / src_extent.width);
        gfx::window_focused.store((SDL_GetWindowFlags(Vk().window) & SDL_WINDOW_INPUT_FOCUS) != 0, std::memory_order_relaxed);
        const s32 x0 = ((s32)sc.extent.width - w) / 2, y0 = ((s32)sc.extent.height - h) / 2;
        input::picture_rect[0] = x0; input::picture_rect[1] = y0; input::picture_rect[2] = w; input::picture_rect[3] = h;
        blit.dstOffsets[0] = {x0, y0, 0};
        blit.dstOffsets[1] = {x0 + w, y0 + h, 1};
        if (WindowOriginLowerLeft()) std::swap(blit.dstOffsets[0].y, blit.dstOffsets[1].y); // row 0 is the bottom
        VkClearColorValue black{{0, 0, 0, 1.0f}};
        vkCmdClearColorImage(sc.cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &to_dst.subresourceRange);
        VkMemoryBarrier cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        cleared.srcAccessMask = cleared.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cleared, 0, nullptr, 0, nullptr);
        if (!nvn::UpscaleToWindow(sc.cmd, src, src_extent, WindowOriginLowerLeft(), dst, VkRect2D{{x0, y0}, {(u32)w, (u32)h}}))
            vkCmdBlitImage(sc.cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &blit, VK_FILTER_LINEAR);
        {   // The Graphics screen over the game's picture (overlay.cpp).
            VkMemoryBarrier blitted{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            blitted.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; blitted.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &blitted, 0, nullptr, 0, nullptr);
            nvn::overlay::Record(sc.cmd, dst, sc.format, sc.extent, VkRect2D{{x0, y0}, {(u32)w, (u32)h}});
        }
    } else {
        VkClearColorValue color{{0, 0, 0, 1.0f}};
        vkCmdClearColorImage(sc.cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &to_dst.subresourceRange);
    }
    // (also on request: a file named "snap" in the directory takes the next image and is removed)
    // (every 300th image only with OOT_PRESENT_DUMP_EVERY=1: writing one takes ~0.5 s, a hitch)
    static const bool every = std::getenv("OOT_PRESENT_DUMP_EVERY") != nullptr;
    // OOT_PRESENT_WATCH=x0,y0,x1,y1[,limit] (diagnostic, in 1920x1080 coordinates): every presented image is read back and
    // its pure-white pixels in that box counted and logged; images with more than `limit` are also written (16 at most).
    // For one-frame flashes, which a snapshot now and then does not catch.
    struct Watch { bool on = false; int box[4]{}; int limit = 1 << 30; int after = 0; };
    static const Watch watch = [] { Watch w; if (const char* e = std::getenv("OOT_PRESENT_WATCH")) w.on = std::sscanf(e, "%d,%d,%d,%d,%d,%d", &w.box[0], &w.box[1], &w.box[2], &w.box[3], &w.limit, &w.after) >= 4; return w; }();
    const bool snap = dump.dir && ((every && (sc.frames + 1) % 300 == 0) || std::remove((std::string(dump.dir) + "/snap").c_str()) == 0);
    const bool hdr_picture = sc.format != VK_FORMAT_B8G8R8A8_UNORM && sc.format != VK_FORMAT_B8G8R8A8_SRGB;
    { static const char* pause_test = std::getenv("OOT_TEST_PAUSE_AT"); // (test: "<picture>,<seconds>": the Pause key held that long)
      if (pause_test) { static const u64 at = std::strtoull(pause_test, nullptr, 10); static const double secs = std::strchr(pause_test, ',') ? std::atof(std::strchr(pause_test, ',') + 1) : 3;
          if (sc.frames == at) { gfx::pause_toggled.store(true); std::thread([] { std::this_thread::sleep_for(std::chrono::milliseconds((long long)(secs * 1000))); gfx::pause_toggled.store(false); }).detach(); } } }
    { static const u64 report_at = std::getenv("OOT_TEST_REPORT_AT") ? std::strtoull(std::getenv("OOT_TEST_REPORT_AT"), nullptr, 10) : 0; // (test: Problem Report at that picture)
      if (report_at && sc.frames == report_at) { std::string error; if (report::Make(&error).empty()) RT_LOG("problem report failed: %s", error.c_str()); } }
    { static const u64 test_at = std::getenv("OOT_TEST_SCREENSHOT_AT") ? std::strtoull(std::getenv("OOT_TEST_SCREENSHOT_AT"), nullptr, 10) : 0; // (test: F12 at that picture)
      if (test_at && sc.frames == test_at) screenshot_asked = true; }
    bool shot = screenshot_asked.exchange(false);
    if (shot && hdr_picture) { shot = false; RT_LOG("screenshot: not taken - the picture is in HDR"); }
    // OOT_PRESENT_SPIKES=<cells>[,<after frame>[,<level>]] (diagnostic): one-frame faults of any kind. Every presented image
    // is read back and reduced to a 160x90 grid; a frame is a spike where a cell differs by more than `level` (default 48
    // of 255) from BOTH its neighbours in time while those two agree (within level/3). Spikes of at least `cells` cells
    // are logged with their box, and written with the frame before (16 at most).
    struct Spikes { bool on = false; int cells = 6, after = 0, level = 48; };
    static const Spikes spikes = [] { Spikes w; if (const char* e = std::getenv("OOT_PRESENT_SPIKES")) w.on = std::sscanf(e, "%d,%d,%d", &w.cells, &w.after, &w.level) >= 1; return w; }();
    const bool dumping = snap || shot || watch.on || spikes.on;
    if (snap && !every) RT_LOG("present: snapshot taken");
    VkImageLayout last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    if (dumping) {
        EnsureDumpBuffer((VkDeviceSize)sc.extent.width * sc.extent.height * 4);
        VkImageMemoryBarrier to_src = to_dst;
        to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &to_src);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {sc.extent.width, sc.extent.height, 1};
        vkCmdCopyImageToBuffer(sc.cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dump.buffer, 1, &copy);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    if (!fg && dst != swap_image) { output::ToSwapchain(sc.cmd, last, swap_image, sc.extent); last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; }
    int fg_made = 0; double fg_interval = 1.0 / 30; bool fg_placed = false, fg_own = true; std::chrono::steady_clock::time_point fg_at[output::fg::MostMade + 1];
    if (fg) { // the frame into fg's ring, and the frames between it and the one before
        static auto before = std::chrono::steady_clock::now(); static double interval = 1.0 / 30;
        const auto now = std::chrono::steady_clock::now(); const double dt = std::chrono::duration<double>(now - before).count(); before = now;
        const bool gap = !(dt > 0.002 && dt < 0.25); // (a load's hitch: nothing to blend across)
        if (!gap) interval += (dt - interval) * 0.25;
        fg_interval = interval;
        output::fg::Stored(sc.cmd, fg_slot, last);
        static const bool whole_dynamic = std::getenv("OOT_DYNAMIC_MULTIPLIER") != nullptr;
        if (const int target = whole_dynamic ? 0 : DynamicTarget(); target > 0) {
            // Dynamic: the game runs at its own rate up to the cap, and the pictures go out on an even clock at the cap's
            // rate. Each picture is the game's motion at its own moment - shown one game frame late, as with any frame
            // generation - so the clock's ticks before the next game frame are made between this frame and the one
            // before, at their places (AMD FSR 3.1's frame interpolation takes any place; NVIDIA's spaces them evenly
            // and sits this out), and a tick at the end of the span is the game's own frame. A game at the cap makes
            // none: only the frames the game misses are made, 15 a second for a game at 45 with a cap of 60.
            const double period = 1.0 / target; static auto grid = now;
            const auto tick = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(period));
            const auto span = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(interval));
            // (never more than one of the game's frames ahead: a clock left running through a menu or a load - nothing made
            // there - put the pictures 0.8 s late, and the display all but stopped)
            if (grid < now || grid > now + span + tick) grid = now;
            // (the ticks in this frame's span; the last shows the game's own frame - every one of them is shown - and the
            // ones before it are made at their places: 45 of the game's and 15 made a second for a game at 45, cap 60)
            std::chrono::steady_clock::time_point at[output::fg::MostMade + 1]; float places[output::fg::MostMade]; int ticks = 0;
            const auto end = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(interval));
            while (grid <= end && ticks <= output::fg::MostMade) { at[ticks] = grid; places[std::min(ticks, output::fg::MostMade - 1)] = (float)std::clamp(std::chrono::duration<double>(grid - now).count() / interval, 0.02, 0.98); ++ticks; grid += tick; }
            if (!ticks) { at[0] = grid; ticks = 1; grid += tick; } // (no tick in the span: the frame at the next one)
            const bool at_cap = interval <= period * 1.05; // (a game at the cap within its jitter: nothing to make)
            int made = gap || !fg_have_before || at_cap ? 0 : ticks - 1; bool own = true;
            if (!made) { at[0] = now; ticks = 1; grid = now + tick; } // (nothing to make: the frame at once, the clock from here)
            // (a made frame's place: the game's motion as long before this frame as its tick is before the last one)
            for (int i = 0; i < made; ++i) places[i] = (float)std::clamp(1.0 - std::chrono::duration<double>(at[ticks - 1] - at[i]).count() / interval, 0.02, 0.98);
            if (made) { ls::NextFramesAt(places, made); const int got = output::fg::Generate(sc.cmd, fg_slot, made, fg_have_before && !gap, ++fg_sequence);
                if (got != made) { at[0] = now; made = 0; own = true; grid = now + tick; } } // (none made: as above)
            fg_made = made; fg_own = own; std::copy(at, at + made + (own ? 1 : 0), fg_at); fg_placed = true;
            { static u64 n = 0, made_sum = 0; made_sum += made; if (++n % 600 == 0) { static int told = 0; if (told++ < 20) RT_LOG("frame generation: Dynamic shows %d: %.1f made for each of the game's frames (%.0f fps of the game's)", target, made_sum / 600.0, 1.0 / interval); made_sum = 0; } }
        } else {
        const int n = output::fg::Multiplier(1.0 / interval);
        fg_made = output::fg::Generate(sc.cmd, fg_slot, n - 1, fg_have_before && !gap, ++fg_sequence);
        }
        fg_have_before = true;
    } else {
        VkImageMemoryBarrier to_present = to_dst;
        to_present.image = swap_image;
        to_present.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        to_present.dstAccessMask = 0;
        to_present.oldLayout = last;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        vkCmdPipelineBarrier(sc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_present);
    }
    VK_CHECK(vkEndCommandBuffer(sc.cmd));
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = fg ? 0 : 1;
    submit.pWaitSemaphores = &sc.acquired;
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &sc.cmd;
    submit.signalSemaphoreCount = fg ? 0 : 1;
    submit.pSignalSemaphores = fg ? nullptr : &sc.rendered[image_index];
    if (!fg) latency::FrameSubmitting();
    VK_CHECK(vkQueueSubmit(vk.queue, 1, &submit, sc.fence));
    if (!fg) latency::Submitted();
    if (fg) FgPost(fg_slot, fg_made, fg_interval, fg_placed, fg_own, fg_at); // (shown by its thread, in the queue's order after this frame's recording)
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &sc.rendered[image_index];
    present.swapchainCount = 1;
    present.pSwapchains = &sc.swapchain;
    present.pImageIndices = &image_index;
    if (!fg) { present.pNext = latency::PresentInfo(nullptr); latency::Presenting(true); }
    r = fg ? VK_SUCCESS : vkQueuePresentKHR(vk.queue, &present);
    if (!fg) latency::Presenting(false);
    { const double _ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-_pt).count(); if(_ms>30)RT_LOG("present step submit+present: %.1f ms",_ms); _pt=std::chrono::steady_clock::now(); }

    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR || (r == VK_SUCCESS && acquired_suboptimal)) {
        std::lock_guard copy{vk.copy_mutex};
        VK_CHECK(vkDeviceWaitIdle(vk.device));
        Build();
    } else VK_CHECK(r);
    static auto last_report = std::chrono::steady_clock::now();
    static u64 last_flushes = FlushCount();
    ++sc.frames;
    NextFrame();
    {   // frame pacing: worst frame and stutters per report window
        static auto previous = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - previous).count();
        previous = now;
        frame_worst_ms = std::max(frame_worst_ms, ms);
        if (frame_times_count < 300) frame_times_ms[frame_times_count++] = (float)ms;
        ReportSlowFrame(ms);
        if (ms > 25) ++frames_over_25;
        if (ms > 50) ++frames_over_50;
    }
    if (dumping) {
        vkWaitForFences(vk.device, 1, &sc.fence, VK_TRUE, UINT64_MAX);
        if (shot) {
            const u32 w = sc.extent.width, h = sc.extent.height;
            std::vector<u8> pixels(dump.mapped, dump.mapped + (size_t)w * h * 4);
            const auto now = std::time(nullptr); char stamp[32]; std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&now));
            std::error_code ec; std::filesystem::create_directories(rt::DataDir() + "/screenshots", ec);
            std::thread(WritePng, rt::DataDir() + "/screenshots/TOoT-R-" + stamp + ".png", w, h, std::move(pixels)).detach();
        }
        bool write = snap && dump.dir;
        if (watch.on) {
            const double sx = sc.extent.width / 1920.0, sy = sc.extent.height / 1080.0; u32 white = 0;
            const u32 x0 = (u32)(watch.box[0] * sx), x1 = std::min<u32>(sc.extent.width, (u32)(watch.box[2] * sx)), y0 = (u32)(watch.box[1] * sy), y1 = std::min<u32>(sc.extent.height, (u32)(watch.box[3] * sy));
            for (u32 y = y0; y < y1; ++y) { const u8* row = dump.mapped + ((size_t)y * sc.extent.width + x0) * 4;
                for (u32 x = x0; x < x1; ++x, row += 4) white += row[0] >= 250 && row[1] >= 250 && row[2] >= 250; }
            static u32 written = 0;
            RT_LOG("watch frame %llu: %u white", (unsigned long long)sc.frames, white);
            if ((int)white > watch.limit && (int)sc.frames > watch.after && dump.dir && written < 16) { ++written; write = true; }
        }
        if (spikes.on) {
            constexpr u32 GW = 160, GH = 90;
            static std::vector<u8> grid[2]; static std::vector<u8> cur, kept; static u32 written = 0; // grid[0] oldest; kept: the middle frame (BGRA)
            static u32 kw = 0, kh = 0;
            // (one copy out of the mapped memory, which is slow to read in pieces)
            const u32 W = sc.extent.width, H = sc.extent.height; cur.resize((size_t)W * H * 4); std::memcpy(cur.data(), dump.mapped, cur.size());
            std::vector<u8> now(GW * GH * 3);
            for (u32 gy = 0; gy < GH; ++gy) for (u32 gx = 0; gx < GW; ++gx) {
                u32 sum[3]{}; u32 n = 0;
                const u32 x0 = gx * W / GW, x1 = (gx + 1) * W / GW, y0 = gy * H / GH, y1 = (gy + 1) * H / GH;
                for (u32 y = y0; y < y1; y += 3) { const u8* row = cur.data() + ((size_t)y * W + x0) * 4;
                    for (u32 x = x0; x < x1; x += 3, row += 12) { sum[0] += row[0]; sum[1] += row[1]; sum[2] += row[2]; ++n; } }
                for (int k = 0; k < 3; ++k) now[(gy * GW + gx) * 3 + k] = (u8)(n ? sum[k] / n : 0);
            }
            {static const bool luma = std::getenv("OOT_PRESENT_LUMA") != nullptr; // (diagnostic: mean brightness of every frame: centre and the corners)
             if (luma) { u64 all = 0, centre = 0, corner = 0; u32 nc = 0, nk = 0;
                for (u32 gy = 0; gy < GH; ++gy) for (u32 gx = 0; gx < GW; ++gx) { const u8* c = &now[(gy * GW + gx) * 3]; const u32 v = c[0] + c[1] + c[2]; all += v;
                    if (gx > GW / 3 && gx < 2 * GW / 3 && gy > GH / 3 && gy < 2 * GH / 3) { centre += v; ++nc; }
                    if ((gx < GW / 8 || gx > 7 * GW / 8) && (gy < GH / 8 || gy > 7 * GH / 8)) { corner += v; ++nk; } }
                RT_LOG("luma %llu: %.2f centre %.2f corners %.2f", (unsigned long long)sc.frames, all / (3.0 * GW * GH), centre / (3.0 * nc), corner / (3.0 * nk)); }}
            {static const struct BoxLog { bool on = false; int x0, y0, x1, y1; } bl = [] { BoxLog b; if (const char* e = std::getenv("OOT_PRESENT_BOXLOG")) b.on = std::sscanf(e, "%d,%d,%d,%d", &b.x0, &b.y0, &b.x1, &b.y1) == 4; return b; }();
             // (OOT_PRESENT_BOXLOG=x0,y0,x1,y1 in 1920x1080 coordinates: mean colour and bright-pixel count of that box in every frame)
             if (bl.on) { u64 sum = 0, n = 0, bright = 0, dark = 0;
                for (u32 y = bl.y0 * H / 1080; y < (u32)bl.y1 * H / 1080 && y < H; ++y) for (u32 x = bl.x0 * W / 1920; x < (u32)bl.x1 * W / 1920 && x < W; ++x) {
                    const u8* c = cur.data() + ((size_t)y * W + x) * 4; const u32 v = c[0] + c[1] + c[2]; sum += v; ++n; bright += v > 600; dark += v < 60; }
                RT_LOG("box %llu: mean %.1f bright %llu dark %llu", (unsigned long long)sc.frames, n ? sum / (3.0 * n) : 0.0, (unsigned long long)bright, (unsigned long long)dark); }}
            if (!grid[1].empty() && !grid[0].empty()) { // (the middle frame, grid[1], against grid[0] and `now`)
                u32 count = 0, bx0 = GW, by0 = GH, bx1 = 0, by1 = 0;
                // (OOT_PRESENT_SPIKE_BOX=x0,y0,x1,y1 in 1920x1080 coordinates: only cells inside count, e.g. a menu over a movie)
                static const struct Box { int x0 = 0, y0 = 0, x1 = 1920, y1 = 1080; } box = [] { Box b; if (const char* e = std::getenv("OOT_PRESENT_SPIKE_BOX")) std::sscanf(e, "%d,%d,%d,%d", &b.x0, &b.y0, &b.x1, &b.y1); return b; }();
                for (u32 i = 0; i < GW * GH; ++i) { int far = 0, near = 0;
                    {const int cx = (int)(i % GW) * 12, cy = (int)(i / GW) * 12; if (cx < box.x0 || cx >= box.x1 || cy < box.y0 || cy >= box.y1) continue;}
                    for (int k = 0; k < 3; ++k) { const int a = grid[0][i * 3 + k], m = grid[1][i * 3 + k], b = now[i * 3 + k];
                        far = std::max(far, std::min(std::abs(m - a), std::abs(m - b))); near = std::max(near, std::abs(a - b)); }
                    if (far > spikes.level && near < spikes.level / 3) { ++count; const u32 x = i % GW, y = i / GW; bx0 = std::min(bx0, x); bx1 = std::max(bx1, x); by0 = std::min(by0, y); by1 = std::max(by1, y); } }
                // (counted while <dump dir>/spikes-on exists, looked for every 30 frames: the tool makes it once the save is loaded)
                static bool armed = false; if (sc.frames % 30 == 0) armed = dump.dir && std::filesystem::exists(std::string(dump.dir) + "/spikes-on");
                if ((int)count >= spikes.cells && (int)sc.frames > spikes.after && armed) {
                    RT_LOG("spike frame %llu: %u cells, box %u,%u-%u,%u (1920x1080)", (unsigned long long)sc.frames - 1, count, bx0 * 12, by0 * 12, (bx1 + 1) * 12, (by1 + 1) * 12);
                    if (dump.dir && written < 16 && kept.size() == (size_t)kw * kh * 4) { ++written;
                        const std::string path = std::string(dump.dir) + "/spike-" + std::to_string(sc.frames - 1) + ".ppm";
                        if (FILE* f = std::fopen(path.c_str(), "wb")) { std::fprintf(f, "P6\n%u %u\n255\n", kw, kh);
                            std::vector<u8> row(kw * 3);
                            for (u32 y = 0; y < kh; ++y) { const u8* in = kept.data() + (size_t)y * kw * 4; for (u32 x = 0; x < kw; ++x) { row[x * 3] = in[x * 4 + 2]; row[x * 3 + 1] = in[x * 4 + 1]; row[x * 3 + 2] = in[x * 4]; } std::fwrite(row.data(), 1, row.size(), f); }
                            std::fclose(f); } }
                }
            }
            {static const struct Range { bool on = false; int a = 0, b = 0, x0 = 0, y0 = 0, x1 = 1920, y1 = 1080; } rg = [] { Range r; if (const char* e = std::getenv("OOT_PRESENT_RANGE")) r.on = std::sscanf(e, "%d,%d,%d,%d,%d,%d", &r.a, &r.b, &r.x0, &r.y0, &r.x1, &r.y1) >= 2; return r; }();
             // (OOT_PRESENT_RANGE=first,last[,x0,y0,x1,y1] (box in 1920x1080 coordinates): every frame of that range written as range-<frame>.ppm)
             // (first = 0: the `last` frames after <dump dir>/range-on appears)
             static int left = 0; if (rg.on && rg.a == 0 && dump.dir) { if (left > 0) --left; else if (std::filesystem::exists(std::string(dump.dir) + "/range-on")) { std::filesystem::remove(std::string(dump.dir) + "/range-on"); left = rg.b; } }
             if (rg.on && dump.dir && (rg.a == 0 ? left > 0 : ((int)sc.frames >= rg.a && (int)sc.frames <= rg.b))) {
                const u32 px0 = rg.x0 * W / 1920, px1 = std::min<u32>(W, rg.x1 * W / 1920), py0 = rg.y0 * H / 1080, py1 = std::min<u32>(H, rg.y1 * H / 1080);
                const std::string path = std::string(dump.dir) + "/range-" + std::to_string(sc.frames) + ".ppm";
                if (FILE* f = std::fopen(path.c_str(), "wb")) { std::fprintf(f, "P6\n%u %u\n255\n", px1 - px0, py1 - py0); std::vector<u8> row((px1 - px0) * 3);
                    for (u32 y = py0; y < py1; ++y) { const u8* in = cur.data() + ((size_t)y * W + px0) * 4; for (u32 x = 0; x < px1 - px0; ++x) { row[x * 3] = in[x * 4 + 2]; row[x * 3 + 1] = in[x * 4 + 1]; row[x * 3 + 2] = in[x * 4]; } std::fwrite(row.data(), 1, row.size(), f); }
                    std::fclose(f); } }}
            kw = W; kh = H; kept.swap(cur); // (the frame just read becomes the middle one)
            grid[0] = std::move(grid[1]); grid[1] = std::move(now);
        }
        if (write) WriteDump(sc.frames);
    }
    if (sc.frames % 300 == 0) ReportDrawStats((*reinterpret_cast<std::vector<u64>**>(window + 0x78))->at(index));
    if (sc.frames % 300 == 0) {
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - last_report).count();
        const u64 flushes = FlushCount();
        static u64 last_gpu = GpuBusyNanoseconds(), last_wait = FenceWaitNanoseconds();
        const u64 gpu = GpuBusyNanoseconds(), wait = FenceWaitNanoseconds();
        extern std::atomic<u64> executor_busy_ns;
        const double record_ms = executor_busy_ns.exchange(0) / 300e6;
        cost_gpu = (float)((gpu - last_gpu) / 300e6); cost_record = (float)record_ms; cost_submits = (float)((flushes - last_flushes) / 300.0);
        // (99 frames in 100 took `p99` or less; `low` is the rate of the slowest hundredth, the "1% low")
        double p99 = 0, low = 0;
        if (frame_times_count >= 100) { std::sort(frame_times_ms, frame_times_ms + frame_times_count);
            p99 = frame_times_ms[(frame_times_count * 99) / 100 - 1];
            const u32 slow = std::max<u32>(1, frame_times_count / 100); double sum = 0; for (u32 i = 0; i < slow; ++i) sum += frame_times_ms[frame_times_count - 1 - i];
            low = sum > 0 ? 1000.0 * slow / sum : 0; }
        frame_times_count = 0;
        RT_LOG("presented %llu frames (%.1f fps, %.1f GPU submissions, %.2f ms GPU busy, %.2f ms waiting, %.2f ms recording per frame; worst %.0f ms, %u over 25 ms, %u over 50 ms; 99%% within %.1f ms, 1%% low %.1f fps)", (unsigned long long)sc.frames,
               300.0 / seconds, (flushes - last_flushes) / 300.0, (gpu - last_gpu) / 300e6, (wait - last_wait) / 300e6, record_ms, frame_worst_ms, frames_over_25, frames_over_50, p99, low);
        frame_worst_ms = 0; frames_over_25 = frames_over_50 = 0;
        last_gpu = gpu; last_wait = wait;
        last_report = now;
        last_flushes = flushes;
        SavePipelineCache(); // persists pipelines built since the last save
        std::thread([] { plist::Save(false); }).detach(); // (the list of pipelines to make before the next start: use counts)
        ReportCompileTime();
        ReportPredicateStats();
        ReportBatchStats();
        ReportUniformOverlays();
        { static u64 last_wb = WritebackNanoseconds(); const u64 wb = WritebackNanoseconds(); RT_LOG("GPU write-back copies: %.2f ms per frame", (wb - last_wb) / 300e6); last_wb = wb; }
        RT_LOG("texture uploads: %llu (%.1f MiB)", (unsigned long long)upload_stats.count, upload_stats.bytes / 1048576.0);
        ReportImageCache();
        upload_stats = {};
    }
}

} // namespace nvn
