"""Refuses a 64-bit program for Windows that has 32-bit relocations: it breaks as soon as Windows moves it."""
import struct
import sys

bad = False
for p in sys.argv[1:]:
    b = open(p, "rb").read()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    n, opt = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    o = pe + 24
    if b[pe:pe + 4] != b"PE\0\0" or struct.unpack_from("<H", b, o)[0] != 0x20B:
        sys.exit(f"{p}: not a 64-bit program for Windows")
    parts = [struct.unpack_from("<IIII", b, o + opt + 40 * i + 8) for i in range(n)]
    va, size = struct.unpack_from("<II", b, o + 112 + 8 * 5)
    pos = next(ra + va - v for vs, v, rs, ra in parts if v <= va < v + max(vs, rs)) if size else 0
    end, wrong = pos + size, 0
    while pos + 8 <= end:
        block = struct.unpack_from("<I", b, pos + 4)[0]
        if block < 8:
            break
        wrong += sum(e >> 12 not in (0, 10) for e in struct.unpack_from(f"<{(block - 8) // 2}H", b, pos + 8))
        pos += block
    if wrong or not size:
        print(f"{p}: {wrong} wrong relocations, table of {size} bytes", file=sys.stderr)
        bad = True
sys.exit(bad)
