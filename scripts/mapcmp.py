#!/usr/bin/env python3
"""mapcmp.py BASE TEST... H W: inksdk --out maps compared (the accept check for a low-precision ink inference line): per map
present in both (forward.f32, reverse.f32, mean.f32; [H][W] probabilities), over the pixels valid in both (valid.u8) where either
map is nonzero, the Pearson correlation and the max / p99.9 / mean |dp|; the ink mask at 0.5: % of pixels that flip, Dice. AGREE: r >= 0.999 and max |dp| <= 0.05 on every map.
Compare float maps (inksdk run --float): the SDK's 8-bit write makes a near-constant map's r one LSB's noise."""
import sys, os, numpy as np
if len(sys.argv) < 5: sys.exit(__doc__)
H, W = int(sys.argv[-2]), int(sys.argv[-1]); base = sys.argv[1]
def ld(d, f, dt=np.float32):
    p = f'{d}/{f}'
    return np.fromfile(p, dt).reshape(H, W) if os.path.exists(p) else None
vb = ld(base, 'valid.u8', np.uint8)
for t in sys.argv[2:-2]:
    vt = ld(t, 'valid.u8', np.uint8); ok = True; out = []
    for f in ('forward.f32', 'reverse.f32', 'mean.f32'):
        a, b = ld(base, f), ld(t, f)
        if a is None or b is None: continue
        m = (vb > 0) & (vt > 0) & ((a != 0) | (b != 0))
        x, y = a[m].astype(np.float64), b[m].astype(np.float64)
        r = np.corrcoef(x, y)[0, 1] if m.sum() > 1 else float('nan')
        d = np.abs(x - y)
        good = r >= 0.999 and d.max() <= 0.05
        ok &= bool(good)
        ma, mb = x >= 0.5, y >= 0.5   # the ink mask at 0.5: pixels that flip, Dice against the base's mask
        fl = 100.0 * np.mean(ma != mb); den = ma.sum() + mb.sum(); dice = 2.0 * (ma & mb).sum() / den if den else 1.0
        out.append(f'{f[:-4]}: r {r:.5f}, |dp| max {d.max():.4f} p99.9 {np.percentile(d, 99.9):.4f} mean {d.mean():.5f}, '
                   f'mask@0.5 flips {fl:.4f}% dice {dice:.5f} ({ma.sum()} ink px of {m.sum()})')
    print(f'{t} vs {base}: ' + '; '.join(out) + f': {"AGREE" if ok else "DIFFER"}')
