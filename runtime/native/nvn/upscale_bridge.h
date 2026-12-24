// The vendored upscalers' renderer side (upscale_bridge.cpp).
#pragma once
#include <cstdint>
#include <vulkan/vulkan.h>
namespace mkwvk { struct Texture; }
namespace nvn { struct Texture; }
namespace nvn::ls {
void Start();                               // once the device exists: the upscalers' `dev` filled in
mkwvk::Texture* Texture(nvn::Texture& t);   // the chain's view of one of this renderer's textures (as it is now)
void TextureGone(const nvn::Texture* t);    // (texture.cpp, when one is destroyed)
void SceneDepth(const nvn::Texture* depth); // the depth texture the chain now holds (the last scene draw's)
void SyncOptions();
// Frames between the picture before and this one (color: RGBA8, GENERAL, w x h) into out[0..count): NVIDIA DLSS Frame
// Generation where it runs, AMD FSR 3.1's frame interpolation otherwise. How many were made (0: none).
int MakeFrames(VkCommandBuffer cmd, VkImage color, VkImageView view, uint32_t w, uint32_t h, int count, const VkImage* out, const VkImageView* out_views, bool blend, uint64_t sequence);
// The next MakeFrames' positions between the two pictures (0..1, ascending), for count frames: AMD FSR 3.1 makes them
// there (Frame Generation at Dynamic); NVIDIA's spaces its frames evenly, so it sits these out. Cleared by MakeFrames.
void NextFramesAt(const float* times, int count);
bool FramesHeld(); // frame generation is on and has made nothing for some frames: a menu or a movie
const char* FrameMaker(); // who made the last frames: "DLSS FG", "FSR 3.1 FG" or ""                         // the settings window's rows into the upscalers' `opts`
}
