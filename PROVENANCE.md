# Provenance

TOoT:R is GPL-3.0-or-later. Code in this tree that comes from, or was adapted from, other projects is listed here.
Vendored libraries keep their own PROVENANCE and LICENSE files under `third_party/`.

| Here | From | Licence |
| --- | --- | --- |
| `runtime/native/audio_hookshot.inc`, `runtime/native/video_hookshot.inc` | Hookshot, `host/nn_audio.c`, `host/nn_video.c` (github.com/NotRexed/Hookshot), adapted; the video input limit from Longshot | GPL-3.0-or-later |
| `runtime/native/video.cpp` (sync points), `runtime/native/audio_stubs.inc` | Hookshot, `host/nn_syncpt.c`; its answers for unimplemented audio imports | GPL-3.0-or-later |
| `runtime/native/nvn/present.cpp` (real-time step, swapchain retirement) | Hookshot, `host/nn_vi.c` | GPL-3.0-or-later |
| `runtime/native/nvn/render.cpp` (uniform update overlays, mesh register rules, handle and storage-range rules, the neural network stand-in, unoptimised first builds) | Hookshot, `vk_replay.cpp`, `vk_shader.cpp`; Longshot, `vk_replay.cpp`, `vk_draw.cpp` | GPL-3.0-or-later |
| `runtime/native/nvn/texture.cpp`, `texture_data.cpp` (large ASTC kept as BC3) | Hookshot, `vk_texture.cpp` | GPL-3.0-or-later |
| `runtime/native/nvn/oot_ir_passes.h` | Hookshot, `oot_visual_workaround.h`; its fog matcher from Orchid (MythosOfs/Orchid) | GPL-3.0-or-later |
| `runtime/native/nvn/upscale.comp` | Hookshot, `fg_scale.comp` | GPL-3.0-or-later |
| `runtime/native/nvn/astc_gpu.comp`, `bc_encoder_spv.h` | Eden Emulator Project | GPL-3.0-or-later |
| `runtime/native/nvn/shader_compiler_ls.cpp` (cooperative matrices, per-vendor settings) | Longshot, `vk_coopmat.cpp`, `vk_vendor.h` | GPL-3.0-or-later |
| `tools/ngx_sdk.py` | Longshot, `scripts/ngx_sdk.py` | GPL-3.0-or-later |
| `tools/oot_patches.py`, `runtime/native/engine_hooks.cpp` (where the hooks go and what the game does there) | Longshot, `nx2/oot_*.py`, `host/`; the widescreen sites from NX2navi's list, credited there to Ivan0xFF (MIT), and ozwaldorf's HUD work for Hookshot; Rekarina, Project ReLink and Red Tunic for the detail, cutscene, shadow and high frame rate sites | GPL-3.0-or-later |
| `runtime/native/cheats.cpp`, `debug_tools.cpp`, `hid.cpp` (game data layouts, vibration answers) | Longshot, `host/`, `oot_cheat_items.h` | GPL-3.0-or-later |
