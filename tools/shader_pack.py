#!/usr/bin/env python3
"""Makes the shader list the project ships (data/shaders/shader_pack.bin; runtime/native/nvn/shader_pack.h) from recordings.

A recording is a play session with these set (development):
    OOT_SHADER_RECORD=<rec>      each translation's settings and constants, and the programs' bytes
    OOT_FS_DUMP=<files> OOT_FS_DUMP_MATCH=Nin_Ounce_NVN2    copies of the game files that hold shader programs
    OOT_FS_TRACE=1               the log then names the files opened (the copies' names have lost their folders)
and the pipeline list the sessions left (<data>/pipeline_list.bin).

    shader_pack.py --records <rec> --files <files> --trace <log> [<log> ...] --zsdic <ZsDic.pack.zs> --pipelines <pipeline_list.bin> --out <pack>

The list holds no program bytes: where each program is in the game's files, a hash of it, and what its translations were asked.
"""
import argparse
import collections
import ctypes
import ctypes.util
import glob
import os
import struct
import sys

import numpy as np

ASKED = 145   # spack::Asked
READ = 28     # spack::Read
FNV, PRIME, MASK = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1

zstd = ctypes.CDLL(ctypes.util.find_library("zstd") or "libzstd.so.1")
zstd.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
zstd.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
zstd.ZSTD_createDCtx.restype = ctypes.c_void_p
zstd.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
zstd.ZSTD_decompress_usingDict.restype = ctypes.c_size_t
zstd.ZSTD_decompress_usingDict.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
zstd.ZSTD_isError.argtypes = [ctypes.c_size_t]
zstd.ZSTD_compress.restype = ctypes.c_size_t
zstd.ZSTD_compress.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
zstd.ZSTD_compressBound.restype = ctypes.c_size_t
zstd.ZSTD_compressBound.argtypes = [ctypes.c_size_t]


def unpack(data, dictionaries):
    size = zstd.ZSTD_getFrameContentSize(data, len(data))
    if size > (1 << 31):
        return None
    out = ctypes.create_string_buffer(size)
    ctx = zstd.ZSTD_createDCtx()
    try:
        for d in [b""] + dictionaries:
            got = zstd.ZSTD_decompress_usingDict(ctx, out, size, data, len(data), d, len(d))
            if not zstd.ZSTD_isError(got):
                return out.raw[:got]
    finally:
        zstd.ZSTD_freeDCtx(ctx)
    return None


def dictionaries_of(path):
    sarc = unpack(open(path, "rb").read(), [])
    assert sarc and sarc[:4] == b"SARC" and sarc[0x14:0x18] == b"SFAT", "not the game's dictionary file"
    data, = struct.unpack_from("<I", sarc, 0x0c)
    count, = struct.unpack_from("<H", sarc, 0x1a)
    return [sarc[data + b:data + e] for b, e in (struct.unpack_from("<II", sarc, 0x20 + 16 * i + 8) for i in range(count))]


def fnv(data):  # (the runtime's spack::Hash)
    h = FNV
    for b in data:
        h = ((h ^ b) * PRIME) & MASK
    return h


def read_records(folder):
    """{body: record} of a recording's translations."""
    data = open(os.path.join(folder, "records.bin"), "rb").read()
    out, at = {}, 0
    while at + 4 <= len(data):
        size, = struct.unpack_from("<I", data, at)
        body = data[at + 4:at + 4 + size]
        at += 4 + size
        if len(body) != size or size < 44 + ASKED + 4:
            break
        key, identity, stage, code_hash, code_size, control_hash, control_size = struct.unpack_from("<QQIQIQI", body, 0)
        asked = body[44:44 + ASKED]
        count, = struct.unpack_from("<I", body, 44 + ASKED)
        reads = body[48 + ASKED:]
        if len(reads) != count * READ:
            continue
        out[body] = dict(key=key, identity=identity, stage=stage, code=(code_hash, code_size), control=(control_hash, control_size), asked=asked, reads=reads, count=count)
    return out


def read_pipelines(path):
    data = open(path, "rb").read()
    magic, fmt, version, _ = struct.unpack_from("<IIII", data, 0)
    assert magic == 0x4c505454 and fmt == 1, "not a pipeline list"
    out, at = [], 16
    while at + 4 <= len(data):
        size, = struct.unpack_from("<I", data, at)
        body = data[at + 4:at + 4 + size]
        at += 4 + size
        if len(body) != size:
            break
        _, uses, last, kind, count = struct.unpack_from("<QIQBB", body, 0)
        shaders = [struct.unpack_from("<IQQ", body, 22 + 20 * i) for i in range(count)]
        state_size, = struct.unpack_from("<I", body, 22 + 20 * count)
        out.append(dict(uses=uses, last=last, kind=kind, shaders=shaders, state=body[26 + 20 * count:26 + 20 * count + state_size]))
    return version, out


K = np.uint64(0x9E3779B97F4A7C15)


def keys_of(words):
    with np.errstate(over="ignore"):
        return (words[:-1] * K) ^ words[1:]


def key_of(blob):
    return int(keys_of(np.frombuffer(blob[:16], dtype="<u8"))[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", action="append", required=True)
    ap.add_argument("--files", required=True)
    ap.add_argument("--trace", nargs="+", required=True)
    ap.add_argument("--zsdic", required=True)
    ap.add_argument("--pipelines", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    records, blobs = {}, {}
    for folder in args.records:
        records.update(read_records(folder))
        for r in records.values():
            for (h, size), ext in ((r["code"], "code"), (r["control"], "ctl")):
                if (h, ext) not in blobs:
                    path = os.path.join(folder, "%016x.%s" % (h, ext))
                    if os.path.exists(path):
                        blobs[(h, ext)] = open(path, "rb").read()
    records = list(records.values())
    print("%d translations recorded, %d programs" % (len(records), len({(r["code"], r["control"]) for r in records})))

    # The game's own paths of the copied files.
    real = {}
    for log in args.trace:
        for line in open(log, errors="replace"):
            at = line.find("fs open ")
            if at >= 0:
                path = line[at + 8:].strip()
                path = path[path.index(":") + 1:] if ":" in path else path
                real[path.replace("/", "_")] = path

    # Where each program's bytes are: an index of every 8-byte step of each file against the first 16 bytes of what is looked for.
    wanted = collections.defaultdict(list)
    for (h, ext), blob in blobs.items():
        if len(blob) >= 16:
            wanted[key_of(blob)].append((h, ext))
    wanted_keys = np.array(list(wanted), dtype=np.uint64)
    dictionaries = dictionaries_of(args.zsdic)
    place = {}  # (hash, ext) -> [(path, offset)]
    for name in sorted(os.listdir(args.files)):
        if name not in real:
            continue
        data = open(os.path.join(args.files, name), "rb").read()
        if name.endswith(".zs"):
            data = unpack(data, dictionaries)
            if data is None:
                print("  not unpacked: %s" % name)
                continue
        usable = len(data) // 8 * 8
        if usable < 16:
            continue
        keys = keys_of(np.frombuffer(data[:usable], dtype="<u8"))
        for i in np.nonzero(np.isin(keys, wanted_keys))[0]:
            offset = int(i) * 8
            for which in wanted[int(keys[i])]:
                blob = blobs[which]
                if data[offset:offset + len(blob)] == blob:
                    place.setdefault(which, []).append((real[name], offset))
    print("%d of %d program parts found in the game's files" % (len(place), len(blobs)))

    # A program: its code and its control in the same file.
    files, file_index, codes, code_index = [], {}, [], {}
    def program(r):
        ident = (r["code"], r["control"], r["stage"])
        if ident in code_index:
            return code_index[ident]
        result = None
        code_places = place.get((r["code"][0], "code"), [])
        control_places = dict(place.get((r["control"][0], "ctl"), []))
        for path, offset in code_places:
            if path in control_places:
                if path not in file_index:
                    file_index[path] = len(files)
                    files.append(path)
                result = len(codes)
                codes.append((file_index[path], r["stage"], offset, r["code"][1], control_places[path], r["control"][1], r["code"][0], r["control"][0]))
                break
        code_index[ident] = result
        return result

    translations, by_ref, lost = [], {}, 0
    for r in records:
        c = program(r)
        if c is None:
            lost += 1
            continue
        by_ref.setdefault((r["key"], r["identity"]), len(translations))
        translations.append((c, r))
    if lost:
        print("%d translations left out: their program is not in the copied files" % lost)

    version, pipelines, seen = None, [], set()
    for path in args.pipelines:
        v, listed = read_pipelines(path)
        assert version in (None, v), "pipeline lists of different translator versions"
        version = v
        for p in sorted(listed, key=lambda p: (-p["uses"], -p["last"])):
            refs = [by_ref.get((key, identity)) for _, key, identity in p["shaders"]]
            ident = (p["kind"], tuple(p["shaders"]), p["state"])
            if None in refs or ident in seen:
                continue
            seen.add(ident)
            pipelines.append((p["kind"], [(s[0], ref) for s, ref in zip(p["shaders"], refs)], p["state"]))
    print("%d pipelines whose translations are all recorded (of %d listed)" % (len(pipelines), len(listed)))

    out = bytearray(struct.pack("<IIII", 0x50535454, 1, version, 0))
    out += struct.pack("<I", len(files))
    for path in files:
        raw = path.encode()
        out += struct.pack("<H", len(raw)) + raw
    out += struct.pack("<I", len(codes))
    for c in codes:
        out += struct.pack("<IIIIIIQQ", *c)
    out += struct.pack("<I", len(translations))
    for c, r in translations:
        out += struct.pack("<IQQ", c, r["key"], r["identity"]) + r["asked"] + struct.pack("<I", r["count"]) + r["reads"]
    out += struct.pack("<I", len(pipelines))
    for kind, shaders, state in pipelines:
        out += struct.pack("<BB", kind, len(shaders))
        for stage, ref in shaders:
            out += struct.pack("<II", stage, ref)
        out += struct.pack("<I", len(state)) + state
    raw = bytes(out)
    bound = zstd.ZSTD_compressBound(len(raw))
    packed = ctypes.create_string_buffer(bound)
    size = zstd.ZSTD_compress(packed, bound, raw, len(raw), 19)
    assert not zstd.ZSTD_isError(size)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(packed.raw[:size])
    print("%s: %d files, %d programs, %d translations, %d pipelines; %d bytes (%d unpacked)" % (args.out, len(files), len(codes), len(translations), len(pipelines), size, len(raw)))


if __name__ == "__main__":
    sys.exit(main())
