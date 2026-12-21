#!/usr/bin/env python3
"""Code patches from mods (the build applies them to a copy of the game's main before translating it).

Mods sit in <data>/mods in the layout emulators use; any folder named exefs is a mod's code patches (it may sit deeper,
mods/contents/<title id>/<name>/exefs; folders whose names start with '-' or '_' are off; where two patches write the same
bytes the one whose path sorts last wins). Two formats, as emulators read them:
  <build id>.ips     IPS ("PATCH" ... "EOF") or IPS32 ("IPS32" ... "EEOF") for the module with that build id
  *.pchtxt           text patches: "@nsobid-<build id>", "@flag offset_shift <n>", "@enabled" / "@disabled", "@stop",
                     lines "<offset> <hex bytes>" or "<offset> \"text\"", comments after "//"
Offsets are the NSO file's, whose header is 0x100 bytes (IPS, and pchtxt with its offset_shift added), as emulators apply
them. Only patches for this game version's main (its build id, from the image's GNU build-id note) apply; the rest are
listed and left out. Changing, adding or removing one rebuilds the game code (its digest is part of the build's key).

  exefs_mods.py digest <data dir> <main.img>        prints the applicable patches' digest ("" when none)
  exefs_mods.py apply <data dir> <main.img in/out>  patches the image in place, writes <data>/exefs_mods.txt
"""
import hashlib
import os
import re
import sys

NSO_HEADER = 0x100


def build_id(image):
    """The module's build id (hex, upper case) from its GNU build-id note, or None."""
    at = image.find(b"\x04\x00\x00\x00\x14\x00\x00\x00\x03\x00\x00\x00GNU\x00")
    return image[at + 16:at + 36].hex().upper() if at >= 0 else None


def mod_folders(data):
    root = os.environ.get("OOT_MODS") or os.path.join(data, "mods")
    found = []

    def walk(d, depth):
        try:
            subs = sorted(e for e in os.listdir(d) if os.path.isdir(os.path.join(d, e)))
        except OSError:
            return
        for name in subs:
            if not name or name[0] in "-_":
                continue
            path = os.path.join(d, name)
            if name.lower() == "exefs":
                found.append(path)
            elif depth < 5:
                walk(path, depth + 1)
    walk(root, 0)
    return found


def patch_files(data):
    files = []
    for folder in mod_folders(data):
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and name.lower().endswith((".ips", ".pchtxt")):
                files.append(path)
    return files


def same_id(name, bid):
    """Whether a build id as a file or pchtxt names it is this one (emulators pad it with zeros to 64 digits)."""
    name = name.upper().rstrip("0")
    return bool(name) and bid.rstrip("0").startswith(name[:40].rstrip("0")) and len(name) >= 8


def parse_ips(blob):
    """[(offset, bytes)] of an IPS or IPS32 patch."""
    if blob.startswith(b"IPS32"):
        at, width, end = 5, 4, b"EEOF"
    elif blob.startswith(b"PATCH"):
        at, width, end = 5, 3, b"EOF"
    else:
        raise ValueError("not an IPS patch")
    out = []
    while at + width <= len(blob):
        if blob[at:at + len(end)] == end and at + len(end) >= len(blob) - 3:
            return out
        offset = int.from_bytes(blob[at:at + width], "big")
        size = int.from_bytes(blob[at + width:at + width + 2], "big")
        at += width + 2
        if size == 0:  # (a run: two bytes of count, one of value)
            count = int.from_bytes(blob[at:at + 2], "big")
            out.append((offset, bytes([blob[at + 2]]) * count))
            at += 3
        else:
            out.append((offset, blob[at:at + size]))
            at += size
    raise ValueError("an IPS patch without its end marker")


def parse_pchtxt(text, bid):
    """(this module's?, [(offset, bytes)]) of a text patch."""
    shift, enabled, mine, out = 0, True, False, []
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("@nsobid-"):
            mine = same_id(line[8:].strip(), bid)
        elif line.startswith("@flag"):
            words = line.split()
            if len(words) >= 3 and words[1] == "offset_shift":
                shift = int(words[2], 0)
            elif len(words) >= 2 and words[1] == "be":
                raise ValueError("@flag be (big-endian values) is not supported")
        elif line == "@enabled":
            enabled = True
        elif line == "@disabled":
            enabled = False
        elif line == "@stop":
            break
        elif enabled and re.match(r"^[0-9A-Fa-f]+\s", line):
            offset_text, value = line.split(None, 1)
            value = value.strip()
            if value.startswith('"'):
                data = value[1:value.rindex('"')].encode().decode("unicode_escape").encode("latin-1") + b"\x00"
            else:
                data = bytes.fromhex(value.replace(" ", ""))
            out.append((int(offset_text, 16) + shift, data))
    return mine, out


def applicable(data, image):
    """[(path, [(image offset, bytes)])] of the patches for this main, and [(path, why)] of the ones left out."""
    bid = build_id(image)
    taken, left = [], []
    for path in patch_files(data):
        try:
            name = os.path.basename(path)
            if name.lower().endswith(".ips"):
                if not bid or not same_id(os.path.splitext(name)[0], bid):
                    left.append((path, "for another module or game version")); continue
                writes = parse_ips(open(path, "rb").read())
            else:
                mine, writes = parse_pchtxt(open(path, encoding="utf-8", errors="replace").read(), bid or "")
                if not mine:
                    left.append((path, "for another module or game version")); continue
            writes = [(off - NSO_HEADER, b) for off, b in writes]
            bad = [off for off, b in writes if off < 0 or off + len(b) > len(image)]
            if bad:
                left.append((path, "writes outside the code (at 0x%x)" % (bad[0] + NSO_HEADER))); continue
            taken.append((path, writes))
        except (ValueError, OSError, UnicodeError) as e:
            left.append((path, str(e)))
    return taken, left


def digest(data, image_path):
    taken, _ = applicable(data, open(image_path, "rb").read())
    if not taken:
        return ""
    h = hashlib.sha256()
    for path, writes in taken:
        h.update(os.path.basename(path).encode())
        for off, b in writes:
            h.update(off.to_bytes(8, "little") + len(b).to_bytes(4, "little") + b)
    return h.hexdigest()[:16]


def apply(data, image_path):
    image = bytearray(open(image_path, "rb").read())
    taken, left = applicable(data, bytes(image))
    lines = ["code patches (exefs) for main %s:" % (build_id(bytes(image)) or "?")]
    for path, writes in taken:
        for off, b in writes:
            image[off:off + len(b)] = b
        lines.append("  applied  %s (%d writes, %d bytes)" % (os.path.relpath(path, data), len(writes), sum(len(b) for _, b in writes)))
    for path, why in left:
        lines.append("  left out %s: %s" % (os.path.relpath(path, data), why))
    if taken:
        open(image_path, "wb").write(image)
    if taken or left:
        open(os.path.join(data, "exefs_mods.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
    elif os.path.exists(os.path.join(data, "exefs_mods.txt")):
        os.remove(os.path.join(data, "exefs_mods.txt"))
    return len(taken)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "digest":
        print(digest(sys.argv[2], sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "apply":
        apply(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
