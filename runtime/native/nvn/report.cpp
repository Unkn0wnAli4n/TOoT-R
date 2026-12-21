// A problem report in one press (the settings window's Problem Report button): one zip in <data>/reports with what a
// report of a problem needs - the logs of the last runs, the settings, and this PC's details - and nothing private:
// no saves, and the user's home folder and name taken out of every file. Nothing is sent anywhere.
#include "report.h"
#include "vk.h"
#include "../../platform.h"
#include "../graphics_settings.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace nvn::report {
namespace {
namespace fs = std::filesystem;

u32 Crc32(const std::string& data) {
    static const std::array<u32, 256> table = [] { std::array<u32, 256> t{}; for (u32 i = 0; i < 256; ++i) { u32 c = i; for (int k = 0; k < 8; ++k) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1; t[i] = c; } return t; }();
    u32 c = 0xffffffffu;
    for (unsigned char b : data) c = table[(c ^ b) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}
// A zip of stored (uncompressed) files: every unzipper reads it, and logs are small.
struct Zip {
    std::string out, central; u16 count = 0;
    void put16(std::string& s, u16 v) { s += (char)(v & 0xff); s += (char)(v >> 8); }
    void put32(std::string& s, u32 v) { put16(s, (u16)(v & 0xffff)); put16(s, (u16)(v >> 16)); }
    void Add(const std::string& name, const std::string& data) {
        const u32 crc = Crc32(data), offset = (u32)out.size();
        std::time_t t = std::time(nullptr); std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        const u16 dtime = (u16)(tm.tm_hour << 11 | tm.tm_min << 5 | tm.tm_sec / 2), ddate = (u16)((tm.tm_year - 80) << 9 | (tm.tm_mon + 1) << 5 | tm.tm_mday);
        std::string h;
        put32(h, 0x04034b50); put16(h, 20); put16(h, 0x0800); put16(h, 0); put16(h, dtime); put16(h, ddate);
        put32(h, crc); put32(h, (u32)data.size()); put32(h, (u32)data.size()); put16(h, (u16)name.size()); put16(h, 0);
        out += h; out += name; out += data;
        std::string c;
        put32(c, 0x02014b50); put16(c, 20); put16(c, 20); put16(c, 0x0800); put16(c, 0); put16(c, dtime); put16(c, ddate);
        put32(c, crc); put32(c, (u32)data.size()); put32(c, (u32)data.size()); put16(c, (u16)name.size()); put16(c, 0); put16(c, 0);
        put16(c, 0); put16(c, 0); put32(c, 0); put32(c, offset);
        central += c; central += name; ++count;
    }
    std::string Finish() {
        std::string e; const u32 at = (u32)out.size();
        put32(e, 0x06054b50); put16(e, 0); put16(e, 0); put16(e, count); put16(e, count); put32(e, (u32)central.size()); put32(e, at); put16(e, 0);
        return out + central + e;
    }
};

// The user's home folder (both slash styles) and name, as they could appear in a file: replaced by ~ and "user".
std::string Private(std::string text) {
    std::vector<std::string> homes;
    for (const char* var : {"HOME", "USERPROFILE"}) if (const char* h = std::getenv(var); h && std::strlen(h) > 2) {
        std::string a = h, b = h; for (char& ch : b) if (ch == '\\') ch = '/'; for (char& ch : a) if (ch == '/') ch = '\\';
        homes.push_back(h); homes.push_back(a); homes.push_back(b);
    }
    for (const auto& home : homes) for (size_t at; (at = text.find(home)) != std::string::npos;) text.replace(at, home.size(), "~");
    for (const char* var : {"USER", "USERNAME", "LOGNAME"}) if (const char* u = std::getenv(var); u && std::strlen(u) >= 3)
        for (size_t at; (at = text.find(u)) != std::string::npos;) text.replace(at, std::strlen(u), "user");
    return text;
}
std::string ReadFile(const fs::path& path, size_t most = 32u << 20) {
    std::ifstream f(path, std::ios::binary); if (!f) return {};
    std::string s((std::istreambuf_iterator<char>(f)), {});
    if (s.size() > most) s = "[... the first " + std::to_string(s.size() - most) + " bytes left out ...]\n" + s.substr(s.size() - most);
    return s;
}
std::string SystemDetails() {
    std::ostringstream o;
    auto& vk = Vk();
    o << "TOoT:R problem report\n";
    { std::time_t t = std::time(nullptr); char b[64]; std::strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S", std::localtime(&t)); o << "made: " << b << "\n"; }
#ifdef _WIN32
    o << "system: Windows";
    { using Fn = LONG(WINAPI*)(OSVERSIONINFOW*); if (auto fn = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleA("ntdll.dll"), "RtlGetVersion"))) {
        OSVERSIONINFOW v{}; v.dwOSVersionInfoSize = sizeof v; if (!fn(&v)) o << " " << v.dwMajorVersion << "." << v.dwMinorVersion << " build " << v.dwBuildNumber; } }
    o << "\n";
    { HKEY key; char name[256] = {}; DWORD size = sizeof name;
      if (!RegOpenKeyExA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0, KEY_READ, &key)) {
          if (!RegQueryValueExA(key, "ProcessorNameString", nullptr, nullptr, reinterpret_cast<LPBYTE>(name), &size)) o << "CPU: " << name << "\n";
          RegCloseKey(key); } }
    { MEMORYSTATUSEX m{}; m.dwLength = sizeof m; if (GlobalMemoryStatusEx(&m)) o << "RAM: " << (m.ullTotalPhys >> 20) << " MiB, " << (m.ullAvailPhys >> 20) << " MiB free\n"; }
#else
    { utsname u{}; if (!uname(&u)) o << "system: " << u.sysname << " " << u.release << " " << u.machine << "\n"; }
    { const std::string os = ReadFile("/etc/os-release"); const size_t at = os.find("PRETTY_NAME="); if (at != std::string::npos) o << "distribution: " << os.substr(at + 12, os.find('\n', at) - at - 12) << "\n"; }
    { const std::string cpu = ReadFile("/proc/cpuinfo"); const size_t at = cpu.find("model name"); if (at != std::string::npos) { const size_t c = cpu.find(':', at); o << "CPU:" << cpu.substr(c + 1, cpu.find('\n', c) - c - 1) << "\n"; } }
    { const std::string mem = ReadFile("/proc/meminfo"); o << "memory: " << mem.substr(0, mem.find('\n', mem.find("MemAvailable"))) << "\n"; }
#endif
    o << "CPU threads: " << std::thread::hardware_concurrency() << "\n";
    o << "GPU: " << vk.properties.deviceName << " (vendor " << std::hex << vk.properties.vendorID << ", device " << vk.properties.deviceID << std::dec << ")\n";
    { VkPhysicalDeviceDriverProperties d{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES}; VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; p.pNext = &d;
      vkGetPhysicalDeviceProperties2(vk.physical, &p); o << "driver: " << d.driverName << " " << d.driverInfo << " (Vulkan " << VK_API_VERSION_MAJOR(p.properties.apiVersion) << "." << VK_API_VERSION_MINOR(p.properties.apiVersion) << "." << VK_API_VERSION_PATCH(p.properties.apiVersion) << ")\n"; }
    { u64 local = 0; for (u32 h = 0; h < vk.memory_properties.memoryHeapCount; ++h) if (vk.memory_properties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) local = std::max<u64>(local, vk.memory_properties.memoryHeaps[h].size);
      o << "video memory: " << (local >> 20) << " MiB\n"; }
    { int w = 0, h = 0; if (vk.window) SDL_GetWindowSizeInPixels(vk.window, &w, &h); o << "window: " << w << "x" << h << "\n"; }
    return Private(o.str());
}
} // namespace

std::string Make(std::string* error) {
    const fs::path data = rt::DataDir();
    Zip zip;
    zip.Add("system.txt", SystemDetails());
    std::error_code ec;
    for (const char* name : {"tootr.log", "tootr.1.log", "tootr.2.log", "tootr.3.log", "launcher.log", "build.log", "build.1.log"})
        if (fs::exists(data / "logs" / name, ec)) zip.Add(std::string("logs/") + name, Private(ReadFile(data / "logs" / name)));
    for (const char* name : {"graphics.ini", "input.ini", "addresses.txt"})
        if (fs::exists(data / name, ec)) zip.Add(std::string("settings/") + name, Private(ReadFile(data / name)));
    // (the mods the game read, by name only)
    if (fs::is_directory(data / "mods", ec)) { std::string list; for (auto& e : fs::directory_iterator(data / "mods", ec)) list += e.path().filename().string() + "\n"; zip.Add("mods.txt", Private(list)); }
    fs::create_directories(data / "reports", ec);
    std::time_t t = std::time(nullptr); char stamp[32]; std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&t));
    const fs::path path = data / "reports" / (std::string("TOoT-R-report-") + stamp + ".zip");
    std::ofstream f(path, std::ios::binary);
    const std::string bytes = zip.Finish();
    if (!f || !f.write(bytes.data(), (std::streamsize)bytes.size())) { if (error) *error = "could not write " + Private(path.string()); return {}; }
    RT_LOG("problem report: %s (%zu files, %.1f MiB)", Private(path.string()).c_str(), (size_t)zip.count, bytes.size() / 1048576.0);
    return path.string();
}
} // namespace nvn::report
