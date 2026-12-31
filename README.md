# TOoT:R (The Ocarina of Time: Recomp)

A native PC port of **The Legend of Zelda: Ocarina of Time** (Nintendo Switch 2 release) for Linux
and Windows. No emulator runs: the game's own code is translated ahead of time into a program for
your PC, and the console's system and graphics are reimplemented on SDL3, Vulkan and FFmpeg.

**This repository contains no game code or assets.** The installer builds the port on your machine
from your own legally obtained dump of the game.

[Download the latest release](https://github.com/Unkn0wnAli4n/TOoT-R/releases/latest) ·
[Discord](https://discord.gg/6j7FJ282np) ·
[Report a problem](https://github.com/Unkn0wnAli4n/TOoT-R/issues)

## Contents

- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Features](#features)
- [How it's built](#how-its-built)
- [Playing](#playing)
- [Mods](#mods)
- [Updates](#updates)
- [Troubleshooting](#troubleshooting)
- [Steam Deck](#steam-deck)
- [Building from source](#building-from-source)
- [License](#license)

## Quick start

1. Have your dump of the game ready as a single **`.nup`** file (title ID `0400486024DEC000`).
2. Download the installer from the
   [latest release](https://github.com/Unkn0wnAli4n/TOoT-R/releases/latest):
   - **Linux:** `TOoT-R-Installer-x86_64.AppImage`. Make it executable (`chmod +x`, or
     Properties → Permissions) and open it.
   - **Windows:** `TOoT-R-Installer.exe`.
3. Point the installer at your game file and pick a folder. It shows each step with its progress
   and the time left. The first build compiles the whole game: 10 to 40 minutes, depending on the
   processor.
4. Start **TOoT:R** from the menu (or run `tootr`). Press **F1** in the game for the settings.

The installer adds a `tootr` command and a menu entry on Linux, and Start menu and desktop shortcuts
on Windows. The game, its saves and its settings all live in the folder you chose
(`~/.local/share/tootr` on Linux and `%LOCALAPPDATA%\tootr` on Windows by default).

**Linux needs nothing installed.** The AppImage carries its own build environment and builds inside
the install folder, with no packages and no password, so it also works on systems whose own files
are read-only (SteamOS, Bazzite and other immutable distributions). Only where a system allows no
unprivileged sandboxes does it fall back to the distribution's packages (pacman, apt, dnf or
zypper, after asking for your password). On Windows the build tools are MSYS2, set up automatically.

## Requirements

| | |
| --- | --- |
| **System** | Linux, or Windows 10 1809+ / Windows 11, on an x86-64 processor |
| **Graphics** | Vulkan 1.3 with `VK_EXT_external_memory_host` (current NVIDIA and AMD drivers have it) |
| **Video memory** | 6 GB or more recommended; 4 GB runs with limits (below) |
| **Memory** | 16 GB recommended for the build |
| **Disk** | About 10 GB while building (16 GB on Windows, with MSYS2), about 3 GB afterwards |
| **Game** | Your own `.nup` dump; update **v131072** is the tested version |

**4 GB graphics cards** run the game at Texture Detail Lowest, chosen automatically. Busy areas such
as Hyrule Field and the Market can still fill the card: expect lower frame rates and, after a while,
the odd graphical glitch (HUD pieces or the minimap drawn wrong) until the next area change. The
480p to 900p output resolutions help most there.

**Other game updates** are not refused. The build finds what it needs in the game's code by what
that code looks like, and leaves out the options whose code a version does not have (the build's log
names them). An untested update may still not run.

## Features

### Picture

- **Upscalers.** One setting chooses what makes the picture: the game's own neural network,
  **NVIDIA DLSS** (DLAA at the Native step, with a choice of DLSS model), **AMD FSR 3.1** on any
  graphics card, **AMD FSR 4** (experimental, where your PC has AMD's FSR 4 library for Vulkan), or
  none, with or without FXAA. Render Resolution carries the quality steps, and there is a sharpness
  control.
- **Output resolution** from 480p to **4K**, with the game's own 1440p in between.
- **Aspect ratios.** The game's 16:9 picture, or one drawn for 4:3, 16:10, 21:9, 32:9 or your
  display's own shape, with the HUD at the screen's edges or kept in the middle.
- **Frame generation**, 2x and more: NVIDIA DLSS Frame Generation where it runs, AMD FSR 3.1's
  everywhere else. It never makes more frames than your display shows.
- **High frame rates.** Caps from 15 to 240, or uncapped, with the game at the right speed. Logic
  that counts whole 60 Hz frames (sound, the day's clock, water, songs, physics) stays right at
  every rate. VSync on, off or adaptive.
- **HDR** output (experimental) with peak brightness, paper white and highlight controls.
- **Detail settings.** Presets from Low to Ultra and the original look, plus shadows, foliage,
  grass, draw distances, object detail, texture filtering and texture detail, each explained in the
  settings window. A first start picks a preset for your graphics card.
- **Low latency** with NVIDIA Reflex, or AMD Anti-Lag 2 where the driver has it.

### Settings that apply while you play

Resolution, aspect ratio, upscaler, quality profile, detail, sound output and mods change at once,
without leaving the game. Three settings need a restart, which the settings window offers with one
button: the graphics card, the game's language and the button icons.

### Shaders prepared before you play

The first start translates the game's shader programs from your own game file and builds the
graphics pipelines for the game's areas before the title screen, so areas do not stutter the first
time you walk into them. It is done once and takes a few minutes (about two on an 8-core CPU), with
a progress screen. You can skip it: the rest is then prepared in the background while you play.
Later starts take seconds. The list covers the game's areas as a child and as an adult; what it does
not know yet (some cutscenes, enemies and effects) is still built the first time it is seen.

### Controls

- **Controllers:** any SDL gamepad, with rumble and **gyro aiming**, Nintendo or Xbox button layout,
  dead zone and camera inversion.
- **Keyboard and mouse:** a direct mouse camera, the **mouse as a pointer in the game's menus**, and
  keys for the ocarina's notes.
- Every control can be rebound.

### Game options

Field of view, camera speed, text speed and size (up to 175%), skipping the opening and cutscenes,
a tap of R or L to cycle the item on ZR, a pause key, pausing in the background, and the game's
16 languages.

### Cheats and tools

Infinite health, rupees and magic; damage taken from none to quadruple; game speed and movement
speed; autosave off. In play there is also **teleport** to 31 places, **time of day**, **Link's
age**, an **inventory editor**, **flight** (no clip), a **free camera**, and mark / return to a
place.

Flight moves Link past the game's own collision. After turning it off he can stumble on steps until
the next area change; Teleport is the better way to travel.

### Extras

- An **FPS counter** with a frame time graph and details (GPU and renderer time, video memory).
- A choice of graphics card and sound output on PCs with several.
- Compressed `.nup` packages are read as well as uncompressed ones.

### About NVIDIA DLSS

DLSS is not part of this project and is not distributed with it. When you tick the DLSS option, the
installer downloads NVIDIA's DLSS files from NVIDIA's own repository onto your PC, under NVIDIA's
licence, which you accept there. Without it everything else works the same. On Windows DLSS has not
been tried on many PCs yet.

## How it's built

TOoT:R is its own project with its own codebase, not a fork of another port. These parts were
written for it:

- **The recompiler pipeline.** The game's AArch64 code is translated to C++ ahead of time and
  compiled for your processor, so nothing is interpreted or translated while you play. The build
  finds the places it needs in the game's code by what that code looks like, which is why other
  game updates can work without new address lists.
- **The runtime.** The console's threads, memory, files, saves, input and system calls are
  reimplemented natively, with a mod loader that can swap mods while the game runs.
- **The renderer.** The game's graphics calls are turned into Vulkan by a renderer written for this
  game: draws are prepared on several threads ahead of the one that records them, render passes and
  barriers are batched, and textures, pipelines and decoded data are cached in memory and on disk.
- **Settings that apply in play.** Resolution, aspect ratio, quality profile, sound output and mods
  change without a restart, by telling the game what a console would tell it.
- **Installers that need nothing installed.** The Linux installer carries its whole build
  environment and works on read-only systems; both installers build from your own game file and
  keep the result up to date by themselves.
- **Fast rebuilds.** Compiled parts of the game are kept by what they were made from, so an update
  compiles only what changed.
- **Diagnostics.** A log that says what every part of the game was waiting on when the picture
  stops, a fault report that names the draw being recorded, a one-click Problem Report, and
  built-in profilers for the game's threads and the GPU.

It also stands on other people's work, used as components: the shader translator, the DLSS and FSR
upscaler chain, the ASTC decoder, the audio renderer and the video decoder, and what the community
has learned about where this game can be hooked for widescreen and high frame rates. They are
listed with their licences in `PROVENANCE.md` and under `third_party/`.

## Playing

**F1** or **Insert** opens the settings window (**Select + Start** on a controller). Its tabs cover
graphics, game, cheats, hacks, controller, keyboard and mouse, and mods.

Default keyboard and mouse controls:

| Action | Key |
| --- | --- |
| Move | W A S D (Caps Lock walks) |
| Camera | Mouse (Escape frees the mouse, a click takes it back) |
| Attack (Y) | Left click |
| Target (ZL) | Right click |
| A / B / X | E / Shift / Space |
| ZR | F |
| L / R | Q / R |
| + / − | Enter / M |
| D-pad | 1 to 4 |
| Ocarina notes | 1 to 5 while the ocarina is out |
| Fullscreen | F11 or Alt+Enter |

## Mods

RomFS mods in the layout emulators use work as they are. Put a mod in
`<install folder>/mods/<name>/romfs/...` and its files replace or add to the game's.

- Turn mods on and off in the settings window's Mods tab while you play; **Reload Mods** picks up a
  mod you copied in or changed. The game takes a mod's files the next time it loads them (the next
  area, or a menu opened again).
- Folders whose names start with `-` or `_` are off. Where two mods have the same file, the one
  whose name sorts last wins.
- Code patches (`exefs`: `.ips` and `.pchtxt`) are built into the game, which takes a rebuild.

## Updates

Each start checks this repository for a newer version. When there is one, the launcher downloads it
and rebuilds before starting. Usually only the runtime is rebuilt, which takes a minute or two; the
game's code is compiled again only when the recompiler changes, and then only the parts that came
out different. If an update fails to build, the installed version keeps running.

- `OOT_RECOMP_NO_UPDATE=1` skips the check.
- `python3 ~/.local/share/tootr/source/installer/launcher.py update` updates by hand.
- `launcher.py set-game` points the install at a different copy of the game.

### Uninstalling

- **Windows:** *Settings → Apps → Installed apps → TOoT:R → Uninstall*.
- **Linux:** `tootr --uninstall`, or right-click TOoT:R in the application menu and choose
  *Uninstall TOoT:R*.

It asks first, and whether to keep your saves and screenshots. The installation, its caches and its
shortcuts are removed; your copy of the game is never touched. An installation made before this was
added gets the entry the next time the game is started. On Windows the build tools (MSYS2) are a
separate program and stay until you remove them yourself.

## Troubleshooting

Every run writes a log to `logs/tootr.log` in the install folder. The three runs before it are kept
beside it, with the launcher's and the last build's output. A fatal error shows a message with the
reason, and if the picture stops for ten seconds the log records what each part of the game was
waiting on.

When you report a problem, attach `tootr.log`, or the zip the settings window's **Problem Report**
button makes (logs and settings, nothing private), and say which graphics card you have.

## Steam Deck

The Steam Deck build starts and plays, but it is **a work in progress**: the frame rate is not yet
stable in the heavier areas, and long sessions can still stutter or stop. PC is the supported way to
play for now.

To try it, run the AppImage in Desktop Mode. Afterwards open Steam, choose *Games → Add a Non-Steam
Game* and tick TOoT:R, and it appears in Gaming Mode. A first start on a Deck picks the Steam Deck
graphics preset.

## Building from source

From a clone, the same installation runs in a terminal: `./install.sh` on Linux (`--nup FILE`,
`--dir FOLDER`, `--no-deps`) or `install.cmd` on Windows.

For development:

```sh
tools/dev.sh            # run the last build (builds first if there is none)
tools/dev.sh build      # (re)build from this working tree into .dev/
tools/dev.sh build-run  # (re)build, then run
```

`tools/build_game.py --help` describes the pipeline. Compiled objects of the game's code are kept
between builds, so a change that leaves most of it as it was takes a few minutes instead of the
full compile.

The installers are built with `tools/package/appimage.sh` (Linux) and `tools/package/windows.sh`
(Windows, cross-compiled with clang; `MINGW_SYSROOT` names a MinGW-w64 sysroot such as MSYS2's
`clang64`).

## License

GPL-3.0-or-later (see `LICENSE`). Third-party code under `third_party/` keeps its own license and
notices; see the PROVENANCE and LICENSE files there, and `PROVENANCE.md` for code adapted from other
projects.
