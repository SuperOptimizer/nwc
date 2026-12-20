"""phslab.py PHASE.i16.zst D H W Z0 NZ OUT.npy: slices Z0 .. Z0+NZ-1 of a zstd'd int16 C-order phase volume (uw sync --i16), streamed."""
import sys, numpy as np, zstandard
f, D, H, W, z0, nz, out = sys.argv[1], *map(int, sys.argv[2:7]), sys.argv[7]
pl = H * W * 2
r = zstandard.ZstdDecompressor().stream_reader(open(f, "rb"), read_size=1 << 24)
skip = z0 * pl
while skip > 0:
    b = r.read(min(skip, 1 << 26))
    if not b: raise SystemExit("short")
    skip -= len(b)
buf = bytearray()
while len(buf) < nz * pl:
    b = r.read(min(nz * pl - len(buf), 1 << 26))
    if not b: raise SystemExit("short")
    buf += b
np.save(out, np.frombuffer(bytes(buf), np.int16).reshape(nz, H, W))
