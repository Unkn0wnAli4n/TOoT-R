// OOT_KNOBS=<file> (development): numbers that tests change while the game runs. The file holds "name=value" lines
// and is read again a few times a second; code asks for a number by name once and reads it as often as it likes.
// Without the variable every number keeps the value its place in the code gives it.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "platform.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#endif
#include "rt.h"

namespace rt {
namespace {
std::mutex knob_mutex;
std::map<std::string, std::atomic<long>*>& Knobs() { static auto* m = new std::map<std::string, std::atomic<long>*>; return *m; }
void Watch(std::string path) {
    SetThreadName("knobs");
    std::map<std::string, long> seen;
    for (;;) {
        if (FILE* f = std::fopen(path.c_str(), "r")) {
            char line[160];
            while (std::fgets(line, sizeof line, f)) {
                char* eq = std::strchr(line, '=');
                if (!eq) continue;
                *eq = 0;
                const long value = std::strtol(eq + 1, nullptr, 0);
                std::lock_guard lock{knob_mutex};
                auto it = Knobs().find(line);
                if (it == Knobs().end()) continue;
                auto s = seen.find(line);
                if (s != seen.end() && s->second == value) continue;
                seen[line] = value;
                it->second->store(value, std::memory_order_relaxed);
                RT_LOG("knob %s = %ld", line, value);
            }
            std::fclose(f);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
}
} // namespace

std::atomic<long>& Knob(const char* name, long value) {
    static const char* path = std::getenv("OOT_KNOBS");
    std::lock_guard lock{knob_mutex};
    auto& slot = Knobs()[name];
    if (!slot) slot = new std::atomic<long>(value);
    static bool started = false;
    if (path && !started) { started = true; std::thread(Watch, std::string(path)).detach(); }
    return *slot;
}
} // namespace rt

namespace rt {
unsigned CpuThreads() {
    static const unsigned n = [] {
        if (const char* e = std::getenv("OOT_CPU_THREADS")) { const int v = std::atoi(e); if (v > 0) return (unsigned)v; }
        unsigned allowed = 0;
#ifdef _WIN32
        DWORD_PTR process = 0, system = 0;
        if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) for (; process; process &= process - 1) ++allowed;
#else
        cpu_set_t set;
        if (sched_getaffinity(0, sizeof set, &set) == 0) allowed = (unsigned)CPU_COUNT(&set);
#endif
        const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
        return allowed ? std::min(allowed, hardware) : hardware;
    }();
    return n;
}
} // namespace rt
