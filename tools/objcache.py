#!/usr/bin/env python3
"""A compiler launcher for the game code (tools/build_game.py): an object file is kept under the hash of what it was
made from, and a later build that asks for the same takes the copy instead of compiling.

The game's code is some 420 generated files and most of an hour of compiling. Nearly every change to this project
(a new hook, a fix in the patch tool, another game update with the same code in most places) leaves most of those
files byte for byte as they were, and only the rest needs the compiler.

    python objcache.py <compiler> <its arguments>      (CMAKE_CXX_COMPILER_LAUNCHER)
    OOT_OBJCACHE      the folder of kept objects
    OOT_OBJCACHE_KEY  hash of what the sources include and of the compiler (build_game.py object_key)

Named by: that key, the source's bytes, and the arguments other than paths (the output, the dependency file, the
source's own name, include folders). Anything that is not a plain compile of one source runs as given.
"""
import hashlib
import os
import shutil
import subprocess
import sys


def main():
    args = sys.argv[1:]
    cache, key = os.environ.get("OOT_OBJCACHE"), os.environ.get("OOT_OBJCACHE_KEY")
    out = src = dep = None
    kept = []
    i = 1
    while i < len(args):
        a = args[i]
        if a in ("-o", "-MF", "-MT", "-MQ") and i + 1 < len(args):
            if a == "-o":
                out = args[i + 1]
            elif a == "-MF":
                dep = args[i + 1]
            i += 2
            continue
        if a in ("-I", "-isystem") and i + 1 < len(args):
            i += 2
            continue
        if a.startswith("-I") or a in ("-MD", "-MMD"):
            i += 1
            continue
        if not a.startswith("-") and a.endswith((".cpp", ".cc", ".c")):
            if src:  # (more than one source: not ours to keep)
                src = out = None
                break
            src = a
            i += 1
            continue
        kept.append(a)
        i += 1
    if not (cache and key and out and src and "-c" in args):
        sys.exit(subprocess.call(args))
    h = hashlib.sha256()
    h.update(key.encode())
    h.update("\0".join(kept).encode())
    h.update(b"\0")
    with open(src, "rb") as f:
        h.update(f.read())
    held = os.path.join(cache, h.hexdigest()[:2], h.hexdigest()[2:40] + ".o")
    if os.path.exists(held):
        try:
            if os.path.exists(out):
                os.remove(out)
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            shutil.copyfile(held, out)
            os.utime(held, None)  # (used now: build_game.py drops what no build has asked for in a while)
            if dep:
                with open(dep, "w") as f:
                    f.write("%s: %s\n" % (out.replace(" ", "\\ "), src.replace(" ", "\\ ")))
            sys.exit(0)
        except OSError:
            pass  # (a copy that could not be taken: compile)
    code = subprocess.call(args)
    if code == 0:
        try:
            os.makedirs(os.path.dirname(held), exist_ok=True)
            part = "%s.%d.part" % (held, os.getpid())
            shutil.copyfile(out, part)
            os.replace(part, held)
        except OSError:
            pass
    sys.exit(code)


if __name__ == "__main__":
    main()
