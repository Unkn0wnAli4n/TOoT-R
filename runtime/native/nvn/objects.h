// Host state of NVN objects.
#pragma once

#include <type_traits>
#include <vector>
#include <memory>

#include "vk.h"

namespace nvn {

constexpr size_t BufferBuilderSize = 0x28;
constexpr size_t SamplerBuilderSize = 0x30;
constexpr size_t TextureBuilderSize = 0x68;

// NVNtextureView fields the renderer uses (0 = take the texture's own value).
// (Compared and cached byte for byte, so it must have no padding: `present` was a bool, and the three bytes after it
// held whatever the stack did where the view was read. Two reads of one view then compared unequal whenever those
// bytes differed: Texture::views got a new image view each time and grew without end, every lookup walked all of it,
// and how often it happened changed with the stack's contents, so with how the game's code had been compiled. One
// build of the game's code, itself 8% lighter on its threads, ran 8% slower for it: the renderer's threads spent
// a tenth to a quarter of their time making views.)
struct TextureView {
    u32 present = 0;
    u32 levels_base = 0, levels_count = 0;
    u32 layers_base = 0, layers_count = 0;
    u32 format = 0;
    u32 swizzle[4] = {};
    u32 depth_stencil_mode = 0;
    u32 target = 0;
};
static_assert(std::has_unique_object_representations_v<TextureView>, "TextureView is compared byte for byte: no padding");
TextureView ReadView(u64 view_object);

struct Texture;
struct TextureBinding {
    u64 texture = 0; // guest NVNtexture
    TextureView view;
    bool image = false;
    std::shared_ptr<Texture> host; // descriptor snapshot survives guest object finalization/reuse
};

struct TexturePool {
    std::vector<TextureBinding> entries;
};

struct SamplerEntry {
    u8 state[SamplerBuilderSize] = {};
    bool valid = false;
    VkSampler sampler = VK_NULL_HANDLE;
    uint64_t settings_generation = 0; // (gfx::Generation() it was made for)
};

struct SamplerPool {
    std::vector<SamplerEntry> entries;
};

TexturePool* HostTexturePool(u64 object);
SamplerPool* HostSamplerPool(u64 object);

} // namespace nvn
