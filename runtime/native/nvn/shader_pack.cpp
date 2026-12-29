#include "shader_pack.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>

#include <zstd.h>

#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#include <windows.h>
#endif

#include "prewarm.h"
#include "shader_compiler.h"
#include "vk.h"

bool ReadRomFile(const std::string& path, std::vector<unsigned char>& out); // fs.cpp

namespace nvn::spack {

u64 Hash(const u8* data, size_t size) {
    u64 h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < size; ++i) h = (h ^ data[i]) * 0x100000001b3ull;
    return h;
}

namespace {

using Bytes = std::vector<u8>;
constexpr u32 Magic = 0x50535454; // "TTSP"
constexpr u32 Format = 1;

std::string PackPath() { if (const char* e = std::getenv("OOT_SHADER_PACK")) return e; return rt::DataDir() + "/shader_pack.bin"; }
std::string StampPath() { return rt::DataDir() + "/shader_pack.state"; }

bool ReadFile(const std::string& path, Bytes& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    u8 buf[65536]; size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.insert(out.end(), buf, buf + n);
    std::fclose(f);
    return true;
}

struct Reader {
    const u8* p; const u8* end; bool ok = true;
    template <typename T> T get() { T v{}; if ((size_t)(end - p) < sizeof v) { ok = false; return v; } std::memcpy(&v, p, sizeof v); p += sizeof v; return v; }
    bool bytes(void* out, size_t n) { if ((size_t)(end - p) < n) { ok = false; return false; } std::memcpy(out, p, n); p += n; return true; }
};

// The list: zstd-packed; inside, the header then files, programs, translations and pipelines (tools/shader_pack.py writes it).
bool Load(const Bytes& packed, Pack& pack) {
    const u64 size = ZSTD_getFrameContentSize(packed.data(), packed.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN || size > (512u << 20)) return false;
    Bytes data(size);
    if (ZSTD_isError(ZSTD_decompress(data.data(), data.size(), packed.data(), packed.size()))) return false;
    Reader r{data.data(), data.data() + data.size()};
    if (r.get<u32>() != Magic || r.get<u32>() != Format) return false;
    r.get<u32>(); // (the translator version it was recorded with: another version translates the same programs anew, checked by what they read)
    r.get<u32>();
    const u32 files = r.get<u32>();
    if (!r.ok || files > 65536) return false;
    for (u32 i = 0; i < files; ++i) { const u16 n = r.get<u16>(); std::string s(n, 0); if (!r.bytes(s.data(), n)) return false; pack.files.push_back(std::move(s)); }
    const u32 codes = r.get<u32>();
    if (!r.ok || codes > (1u << 22)) return false;
    pack.codes.resize(codes);
    for (auto& c : pack.codes) {
        c.file = r.get<u32>(); c.stage = r.get<u32>(); c.code_offset = r.get<u32>(); c.code_size = r.get<u32>(); c.control_offset = r.get<u32>(); c.control_size = r.get<u32>();
        c.code_hash = r.get<u64>(); c.control_hash = r.get<u64>();
        if (!r.ok || c.file >= files || c.stage > 7) return false;
    }
    const u32 translations = r.get<u32>();
    if (!r.ok || translations > (1u << 22)) return false;
    pack.translations.resize(translations);
    for (auto& t : pack.translations) {
        t.code = r.get<u32>(); t.key = r.get<u64>(); t.identity = r.get<u64>(); t.asked = r.get<Asked>();
        const u32 n = r.get<u32>();
        if (!r.ok || t.code >= codes || n > 65536) return false;
        t.reads.resize(n);
        if (n && !r.bytes(t.reads.data(), n * sizeof(Read))) return false;
    }
    const u32 pipelines = r.get<u32>();
    if (!r.ok || pipelines > (1u << 22)) return false;
    pack.pipelines.resize(pipelines);
    for (auto& p : pack.pipelines) {
        const u8 kind = r.get<u8>(), count = r.get<u8>();
        if (!r.ok || kind > 2 || count > 8) return false;
        p.kind = (plist::Kind)kind;
        for (u8 i = 0; i < count; ++i) { const u32 stage = r.get<u32>(), index = r.get<u32>(); if (!r.ok || index >= translations) return false; p.shaders.emplace_back(stage, index); }
        const u32 state = r.get<u32>();
        if (!r.ok || state > 65536) return false;
        p.state.resize(state);
        if (state && !r.bytes(p.state.data(), state)) return false;
    }
    return r.ok;
}

// The game's .zs files are zstd frames, most packed with one of the dictionaries in Pack/ZsDic.pack.zs (a zstd-packed SARC).
std::vector<Bytes> Dictionaries() {
    std::vector<Bytes> out;
    Bytes packed;
    if (!ReadRomFile("/Pack/ZsDic.pack.zs", packed)) return out;
    const u64 size = ZSTD_getFrameContentSize(packed.data(), packed.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN || size > (64u << 20)) return out;
    Bytes sarc(size);
    if (ZSTD_isError(ZSTD_decompress(sarc.data(), sarc.size(), packed.data(), packed.size()))) return out;
    if (sarc.size() < 0x20 || std::memcmp(sarc.data(), "SARC", 4) != 0 || std::memcmp(sarc.data() + 0x14, "SFAT", 4) != 0) return out;
    const auto le32 = [&](u64 at) { u32 v; std::memcpy(&v, sarc.data() + at, 4); return v; };
    const auto le16 = [&](u64 at) { u16 v; std::memcpy(&v, sarc.data() + at, 2); return v; };
    const u32 data = le32(0x0c), count = le16(0x1a);
    for (u32 i = 0; i < count; ++i) {
        const u64 node = 0x20 + 16ull * i;
        if (node + 16 > sarc.size()) break;
        const u32 begin = le32(node + 8), end = le32(node + 12);
        if ((u64)data + end > sarc.size() || begin > end) break;
        out.emplace_back(sarc.begin() + data + begin, sarc.begin() + data + end);
    }
    return out;
}
bool ReadGameFile(const std::string& path, const std::vector<Bytes>& dictionaries, Bytes& out) {
    Bytes raw;
    if (!ReadRomFile(path, raw)) return false;
    if (path.size() < 3 || path.compare(path.size() - 3, 3, ".zs") != 0) { out = std::move(raw); return true; }
    const u64 size = ZSTD_getFrameContentSize(raw.data(), raw.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN || size > (1ull << 30)) return false;
    out.resize(size);
    const unsigned wanted = ZSTD_getDictID_fromFrame(raw.data(), raw.size());
    const Bytes* dictionary = nullptr;
    for (const Bytes& d : dictionaries) if (wanted && ZSTD_getDictID_fromDict(d.data(), d.size()) == wanted) dictionary = &d;
    ZSTD_DCtx* ctx = ZSTD_createDCtx();
    const size_t got = dictionary ? ZSTD_decompress_usingDict(ctx, out.data(), out.size(), raw.data(), raw.size(), dictionary->data(), dictionary->size())
                                  : ZSTD_decompressDCtx(ctx, out.data(), out.size(), raw.data(), raw.size());
    ZSTD_freeDCtx(ctx);
    return !ZSTD_isError(got) && got == out.size();
}

// What decides a translation on this machine besides the list: a preparation is for one such set.
u64 MachineHash(u64 pack_hash) {
    auto& vk = Vk();
    const u64 words[] = {pack_hash, ShaderCacheVersionValue(), vk.properties.vendorID, vk.properties.limits.minStorageBufferOffsetAlignment, vk.buffer_float32_atomic_add,
                         vk.subgroup_max, vk.pin_stages, vk.pin_subgroup, vk.mesh_fallback, nvshader::NativeMatrixMultiply()};
    return Hash(reinterpret_cast<const u8*>(words), sizeof words);
}
// The state file: "<machine hash> <T|P|B>" - translated; (P) the pass that makes every pipeline once is running;
// (B) that pass is over. A start that finds P follows one that ended inside the pass (a driver that fails on one of the
// pipelines closed the game there at every start): the pass is not tried again.
bool ReadStamp(u64& hash, char& state) {
    FILE* f = std::fopen(StampPath().c_str(), "rb");
    if (!f) return false;
    unsigned long long h = 0; char s = 0;
    const bool ok = std::fscanf(f, "%llx %c", &h, &s) == 2;
    std::fclose(f);
    hash = h; state = s;
    return ok;
}
void WriteStamp(u64 hash, char state) {
    if (FILE* f = std::fopen(StampPath().c_str(), "wb")) { std::fprintf(f, "%016llx %c\n", (unsigned long long)hash, state); std::fclose(f); }
}

struct Work {
    Pack pack;
    u64 machine = 0;
    std::vector<Bytes> code, control;          // by program; empty: not in this game file
    struct Made { u64 key = 0, identity = 0; bool ok = false; };
    std::vector<Made> made;                    // by translation
    std::atomic<size_t> next{0};
    std::atomic<u32> allowed{0}, running{0}, translated{0}, failed{0};
    std::atomic<bool> background{false};
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
std::shared_ptr<Work> work;
Progress progress;
std::atomic<bool> first_build{false};
u64 first_build_machine = 0;

void LowerPriority() {
#ifdef __linux__
    setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 12);
#endif
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#endif
}

void Finish(Work& w) {
    u32 entered = 0, listed = 0;
    for (const auto& p : w.pack.pipelines) {
        plist::Record r; r.kind = p.kind; r.state = p.state;
        bool whole = true;
        for (const auto& [stage, index] : p.shaders) { const auto& m = w.made[index]; if (!m.ok) { whole = false; break; } r.shaders.push_back({stage, m.key, m.identity}); }
        if (!whole) continue;
        ++listed;
        if (plist::Add(std::move(r))) ++entered;
    }
    plist::Save(true);
    WriteStamp(w.machine, 'T');
    first_build_machine = w.machine; first_build = true;
    RT_LOG("shader list: %u of %zu translations prepared (%u not: not in this game file, or not what was recorded) in %.1f s; %u of %zu pipelines listed, %u of them new to this machine",
           w.translated.load(), w.pack.translations.size(), w.failed.load(), std::chrono::duration<double>(std::chrono::steady_clock::now() - w.start).count(),
           listed, w.pack.pipelines.size(), entered);
    progress.finished = true;
}

void Worker(std::shared_ptr<Work> w, u32 index) {
    bool lowered = false;
    for (;;) {
        if (index >= w->allowed.load(std::memory_order_relaxed)) break;
        if (w->background.load(std::memory_order_relaxed) && !lowered) { LowerPriority(); lowered = true; }
        const size_t i = w->next.fetch_add(1);
        if (i >= w->pack.translations.size()) break;
        const auto& t = w->pack.translations[i];
        auto& m = w->made[i];
        if (!w->code[t.code].empty()) m.ok = PackTranslate(t, w->pack.codes[t.code].stage, w->code[t.code], w->control[t.code], m.key, m.identity);
        if (m.ok) ++w->translated; else ++w->failed;
        ++progress.done;
        if (w->background.load(std::memory_order_relaxed)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    // (threads let go by Background() leave the work to the ones that stay; the last one out with nothing left finishes)
    if (--w->running == 0 && w->next.load() >= w->pack.translations.size()) Finish(*w);
}

} // namespace

bool Start() {
    if (const char* e = std::getenv("OOT_NO_SHADER_PACK"); e && std::atoi(e)) return false;
    if (!plist::Enabled()) return false;
    auto w = std::make_shared<Work>();
    {
        Bytes packed;
        if (!ReadFile(PackPath(), packed) || packed.size() < 16) return false;
        Vk();
        w->machine = MachineHash(Hash(packed.data(), packed.size()));
        u64 stamped = 0; char state = 0;
        if (ReadStamp(stamped, state) && stamped == w->machine) { // (prepared in an earlier start: nothing to read)
            if (state == 'T') { first_build_machine = w->machine; first_build = true; } // (... that ended before the pipelines were made)
            else if (state == 'P') {
                RT_LOG("shader list: the last start ended while every listed pipeline was made once for the driver's cache; that is not tried again (the game makes them as it needs them)");
                WriteStamp(w->machine, 'B');
            }
            return false;
        }
        if (!Load(packed, w->pack)) { RT_LOG("shader list: %s is not a list this build reads", PackPath().c_str()); return false; }
    }
    // The programs, out of the game's files.
    const auto t0 = std::chrono::steady_clock::now();
    w->code.resize(w->pack.codes.size()); w->control.resize(w->pack.codes.size());
    const std::vector<Bytes> dictionaries = Dictionaries();
    std::vector<std::vector<u32>> by_file(w->pack.files.size());
    for (u32 i = 0; i < w->pack.codes.size(); ++i) by_file[w->pack.codes[i].file].push_back(i);
    u32 found = 0, files_read = 0;
    for (u32 f = 0; f < by_file.size(); ++f) {
        if (by_file[f].empty()) continue;
        Bytes data;
        if (!ReadGameFile(w->pack.files[f], dictionaries, data)) continue;
        ++files_read;
        for (u32 i : by_file[f]) {
            const Code& c = w->pack.codes[i];
            if ((u64)c.code_offset + c.code_size > data.size() || (u64)c.control_offset + c.control_size > data.size()) continue;
            if (Hash(data.data() + c.code_offset, c.code_size) != c.code_hash || Hash(data.data() + c.control_offset, c.control_size) != c.control_hash) continue; // (another game version's file)
            w->code[i].assign(data.begin() + c.code_offset, data.begin() + c.code_offset + c.code_size);
            w->control[i].assign(data.begin() + c.control_offset, data.begin() + c.control_offset + c.control_size);
            ++found;
        }
    }
    RT_LOG("shader list: %zu translations of %zu programs, %zu pipelines; %u programs found in %u of the game's files (%.1f s)", w->pack.translations.size(), w->pack.codes.size(),
           w->pack.pipelines.size(), found, files_read, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (!found) return false;
    w->made.resize(w->pack.translations.size());
    progress.total = (u32)w->pack.translations.size();
    const u32 hardware = std::max(1u, rt::CpuThreads());
    const u32 threads = std::max(1u, hardware > 3 ? hardware - 2 : hardware - 1);
    w->allowed = threads; w->running = threads; w->start = std::chrono::steady_clock::now();
    work = w;
    for (u32 i = 0; i < threads; ++i) std::thread(Worker, w, i).detach();
    return true;
}

const Progress& State() { return progress; }

void Background() {
    if (!work) return;
    work->background = true;
    const u32 hardware = std::max(1u, rt::CpuThreads());
    work->allowed = std::max(1u, hardware / 4);
}

namespace { std::atomic<bool> first_pass_running{false}; }
bool FirstBuild() {
    if (!first_build.exchange(false)) return false;
    if (first_build_machine) { WriteStamp(first_build_machine, 'P'); first_pass_running = true; }
    return true;
}
void FirstBuildDone() { if (first_build_machine) { first_pass_running = false; WriteStamp(first_build_machine, 'B'); } }
void FirstBuildLater() { if (first_build_machine && first_pass_running.exchange(false)) WriteStamp(first_build_machine, 'T'); }

} // namespace nvn::spack
