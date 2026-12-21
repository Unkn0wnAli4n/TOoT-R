#!/usr/bin/env python3
"""Development: the game code's PGO profile (data/pgo/game.profdata.xz) from training runs.

A training build (tools/build_game.py --pgo-generate) writes <data>/pgo/game-<pid>.profraw while the game runs. This
merges those into one sparse profile (functions the training never ran are left out, so they are built as without a
profile rather than as cold) and compresses it:

    tools/pgo_merge.py [--llvm-profdata <tool>] <profraw>...

llvm-profdata must read the raw format of the clang that built the training game. An llvm-profdata one version older
(raw format 10, LLVM 19-21) is used through a conversion of clang 23's format 11: an older tool also writes an indexed
profile more clangs can read.
"""
import argparse, glob, lzma, os, shutil, subprocess, tempfile
import struct, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def convert(src, dst):
    data = open(src, "rb").read()
    h = struct.unpack_from("<19Q", data, 0)
    (magic, version, binids, ndata, pad_before, ncounters, pad_after, nbitmap, pad_bitmap,
     nuniform, pad_uniform, uniform_delta, names, counters_delta, bitmap_delta, names_delta,
     nvtables, vnames, value_kind_last) = h
    if version & 0xffffffff != 11:
        sys.exit(f"{src}: raw profile version {version & 0xffffffff}, expected 11")
    if nuniform or pad_uniform:
        sys.exit(f"{src}: has uniform counters, which format 10 cannot hold")
    out = bytearray(struct.pack("<16Q", magic, (version & ~0xffffffff) | 10, binids, ndata, pad_before,
                                ncounters, pad_after, nbitmap, pad_bitmap, names, counters_delta,
                                bitmap_delta, names_delta, nvtables, vnames, value_kind_last))
    pos = 19 * 8
    out += data[pos:pos + binids]
    pos += binids
    for i in range(ndata):
        name, fhash, cptr, _uptr, bptr, fptr, values = struct.unpack_from("<7Q", data, pos)
        ncnt, = struct.unpack_from("<I", data, pos + 56)
        sites = data[pos + 60:pos + 66]
        nbits, = struct.unpack_from("<I", data, pos + 68)
        shift = 8 * i
        out += struct.pack("<6QI", name, fhash, (cptr + shift) % 2**64, (bptr + shift) % 2**64, fptr,
                           values, ncnt) + sites + struct.pack("<I", nbits) + b"\0\0"
        pos += 72
    # (counters, bitmap bytes, names, vtables and value data: the same in both formats)
    out += data[pos:]
    open(dst, "wb").write(out)

def tool_raw_version(tool):
    out = subprocess.run([tool, "--version"], capture_output=True, text=True).stdout
    major = next((int(w.split(".")[0]) for w in out.split() if w[:1].isdigit()), 0)
    return 11 if major >= 22 else 10


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llvm-profdata", default=shutil.which("llvm-profdata") or "llvm-profdata")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "pgo", "game.profdata.xz"))
    ap.add_argument("raw", nargs="+")
    a = ap.parse_args()
    want = tool_raw_version(a.llvm_profdata)
    with tempfile.TemporaryDirectory() as tmp:
        inputs = []
        for i, src in enumerate(f for pattern in a.raw for f in sorted(glob.glob(pattern))):
            with open(src, "rb") as f:
                version = struct.unpack("<QQ", f.read(16))[1] & 0xffffffff
            if version == 11 and want == 10:
                dst = os.path.join(tmp, f"{i}.profraw")
                convert(src, dst)
                inputs.append(dst)
            else:
                inputs.append(src)
        merged = os.path.join(tmp, "game.profdata")
        subprocess.run([a.llvm_profdata, "merge", "--sparse", "-o", merged] + inputs, check=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(merged, "rb") as f, lzma.open(a.out, "wb", preset=9) as out:
            shutil.copyfileobj(f, out)
        print(f"{len(inputs)} runs: {os.path.getsize(merged) >> 20} MiB profile, "
              f"{os.path.getsize(a.out) >> 20} MiB compressed: {a.out}")


if __name__ == "__main__":
    main()
