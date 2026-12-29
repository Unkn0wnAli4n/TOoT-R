// The shader list shipped with the project (<data>/shader_pack.bin): which of the game's shader programs are translated how, and the
// pipelines made from them, so the first start can prepare them from the player's own game file before play instead of in the middle
// of it. The list holds no game code: a program is named by the game file it is in, its place there and a hash of its bytes, a
// translation by the settings it was asked with and the constants it read, a pipeline by its fixed-function state.
//   Recording (development, OOT_SHADER_RECORD=<dir>): every translation the game uses is written to <dir>/records.bin with the
//   program's bytes beside it; tools/shader_pack.py finds those bytes in the game's files and writes the list.
//   Preparing (prewarm.cpp): the listed programs are read from the game file and translated into the shader cache with this
//   machine's own settings, and the pipelines are entered in the pipeline list. OOT_NO_SHADER_PACK=1 leaves it out.
#pragma once
#include <atomic>
#include <string>
#include <vector>

#include "../../rt.h"
#include "pipeline_list.h"

namespace nvn::spack {

// What a translation was asked with besides the program's bytes and the machine (render.cpp CompileShader).
#pragma pack(push, 1)
struct Asked {
    u32 binding_base;
    u8 input_types[32];
    u8 color_types[8];
    u64 previous_stores[8];
    u8 have_previous_stores, convert_depth, negate_y, force_early_depth, dual_source, mesh_fallback, mesh_fallback_task, previous_mesh, previous_points;
    u32 topology;
    u32 point_size; // (float bits)
    u32 mesh_registers[3];
    u32 mesh_fallback_task_threads, previous_per_primitive;
};
// A constant the translation read. Texture: `handle` is the word read and `answer` what its texture was (type | format << 16).
struct Read { u32 bank, offset, value, kind, indirect, handle, answer; };
#pragma pack(pop)

struct Translation {
    u32 code = 0;             // index of its program
    u64 key = 0, identity = 0; // as recorded (on the recording machine)
    Asked asked{};
    std::vector<Read> reads;
};
struct Code { u32 file, stage, code_offset, code_size, control_offset, control_size; u64 code_hash, control_hash; };
struct Pipeline { plist::Kind kind; std::vector<std::pair<u32, u32>> shaders; /* (stage, translation index) */ std::vector<u8> state; };
struct Pack {
    std::vector<std::string> files;
    std::vector<Code> codes;
    std::vector<Translation> translations;
    std::vector<Pipeline> pipelines;
};

u64 Hash(const u8* data, size_t size);

// The preparation, on threads of its own. Start() returns false when there is nothing to do (no list, already prepared for this
// machine, switched off). Progress counts translations then pipelines entered; Background() lowers it to a few low-priority threads.
struct Progress { std::atomic<u32> done{0}, total{0}; std::atomic<bool> finished{false}; };
bool Start();
const Progress& State();
void Background();
bool FirstBuild();     // true once after a preparation finished: prewarm.cpp makes every listed pipeline once, to fill the driver's cache
void FirstBuildDone(); // ... and says so when it has
void FirstBuildLater(); // the pass was left on purpose (skipped, the window closed): the next start makes it

} // namespace nvn::spack

namespace nvn {
// render.cpp: one translation of the list on this machine. False: not translatable here or not what was recorded.
bool PackTranslate(const spack::Translation& t, u32 stage, const std::vector<u8>& code, const std::vector<u8>& control, u64& key, u64& identity);
} // namespace nvn
