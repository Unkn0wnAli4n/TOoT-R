// Host textures for NVN textures.
#pragma once
#include <atomic>

#include "objects.h"
#include "vk.h"

namespace nvn {
u64 CurrentFrameNumber(); // render.cpp
// Bumped by every texture/sampler registration and texture object change (descriptor caching).
inline std::atomic<u64> binding_generation{0};

enum class Target : u32 { T1D, T2D, T3D, T1DArray, T2DArray, T2DMultisample, T2DMultisampleArray, Rectangle, Cube, CubeArray, Buffer };

struct FormatInfo {
    VkFormat vk = VK_FORMAT_UNDEFINED;
    u32 block_w = 1, block_h = 1, bytes = 4;
    bool depth = false, stencil = false;
};
FormatInfo GetFormat(u32 nvn_format);

struct Texture : std::enable_shared_from_this<Texture> {
    Texture() = default;
    Texture(const Texture&) = default;
    ~Texture(); // (texture.cpp: forgets it as its image's holder)
    u64 object = 0; // guest NVNtexture
    u32 format = 0;
    Target target = Target::T2D;
    u32 width = 1, height = 1, depth = 1, levels = 1, layers = 1, samples = 1;
    u32 flags = 0;
    u32 swizzle[4]{2,3,4,5}, depth_stencil_mode=0;
    u64 storage = 0; // guest address of the texture memory
    FormatInfo info;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    u64 allocation_size=0;
    void* block = nullptr; u64 memory_offset = 0; // (memory: part of a shared block, texture.cpp ImageBlocks)
    bool owner_finalized=false,gpu_retirement_pending=false;
    VkImageView view = VK_NULL_HANDLE; // full view with the texture's own format and swizzle
    std::vector<std::pair<TextureView, VkImageView>> views;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    u8 reupload_reason = 0; bool stats_uploaded = false; u64 stats_hash = 0; // (OOT_REUPLOAD_STATS diagnostic: texture_data.cpp)
    VkImageUsageFlags usage = 0;
    bool gpu_written = false; // rendered to: contents live on the host GPU
    bool uploaded = false;
    bool cleared_only = false; // (a render target nothing has drawn yet: its image only holds the clear it was given)
    bool lost_gpu_image = false; // (its image, drawn by the GPU, was let go while idle: a new one has nothing to upload)
    bool ahead_queued = false; // (texture_data.cpp: queued once for an upload ahead of its first draw)
    u64 registered_frame = 0;  // (when the game registered it for sampling)
    u64 upload_frame = 0; // (OOT_REUPLOAD_TEXTURES diagnostic)
    u64 used_frame = 0; // (the frame EnsureImage last ran for it)
    // The last frame a draw went into it as a target, and the last one before that frame (render.cpp: a target the
    // game draws into every frame, against one it draws once and keeps).
    u64 drawn_frame = 0, drawn_before = 0; // (read and written with relaxed atomic builtins: resolve threads)
    u32 upload_sequence = 0, checked_sequence = 0; // CPU-write tracking (ArmTextureMemory)
    u64 content_hash = 0, hash_frame = 0;          // (where pages cannot be protected: the contents' hash at upload)
    bool decoded_astc = false;
    // The host image leaves out the texture's first `skip` levels (CreateImage, MipSkipWanted): its level 0 is the
    // texture's level `skip`. Only textures the game fills from its memory and samples; anything else done to one
    // (a copy, a readback, a target) brings the full image back first (WantFullImage).
    u32 skip = 0; bool full_wanted = false;
    bool bc3 = false; // decoded ASTC kept as BC3 (re-encoded on the GPU: a quarter of RGBA8's memory)
    bool decoded_rgb9e5 = false; // RGB9E5 (no host storage-image support) kept as RGBA16F
    struct Mip {
        u32 width, height, depth, block_height, block_depth;
        u64 offset, storage_size;
    };
    std::vector<Mip> mips;
    u64 storage_size = 0, layer_stride = 0;
    u32 block_width = 0, stride = 0;
};

Texture* HostTexture(u64 object);
void InstallTexture(u64 object,Texture* texture); // transfers ownership to the guest object
std::shared_ptr<Texture> TextureReference(u64 object);
void QueueUploadAhead(const std::shared_ptr<Texture>& t); // (texture_data.cpp) a texture the game registered for sampling
void UploadTexturesAhead();                              // (the executor, after each present)
void FinalizeTexture(u64 object);
VkImageAspectFlags AspectOf(const Texture& t);
// Records a layout transition of the whole texture.
void Transition(VkCommandBuffer cmd, Texture& t, VkImageLayout layout);
// Texture uploads from guest memory since the last report (diagnostics).
struct UploadStats { u64 count = 0, bytes = 0; };
extern UploadStats upload_stats;
void EnsureImage(Texture& t);
void WantFullImage(Texture& t); // (before anything but sampling: a reduced image is let go, the next is whole)
void EnsureUploaded(Texture& t);
bool TextureReadyNow(Texture& t);
void AdoptCachedImage(Texture& t);
void ReportImageCache(); // (diagnostics, every 300 frames)
void TrimImageCache(u64 keep_bytes, bool small_too = true); // releases cached GPU-written images beyond keep_bytes
VkResult AllocateOutputMemory(VkMemoryAllocateInfo& ai, u32 type_bits, VkDeviceMemory* memory);
void TargetsResized();
void TargetsResizedFrame(); // (each frame)
void RetireTexture(Texture* t); // takes ownership; destruction waits for pending GPU work
struct TextureCopy;
std::vector<u8> ReadTexels(Texture& t);
void CopyTextureToGuest(Texture& t, const TextureCopy& region, u64 address, u64 row_stride, u64 image_stride);
void CopyTexture(Texture& source, const TextureCopy& source_region,
                 Texture& destination, const TextureCopy& destination_region, u32 flags);
VkImageView ImageView(Texture& t, const TextureView& view = {});
VkImageView AttachmentView(Texture& t, const TextureView& view = {});
// The byte offset within one block-linear mip, using the Switch 2 GOB permutation.
u64 TexelStorageOffset(const Texture& t, u32 level, u32 x_byte, u32 y_block, u32 z);

} // namespace nvn
