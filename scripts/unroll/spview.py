"""spview.py ORIG.pgm OUT.pgm SPIRAL.txt UY UX OUT.png: the scan slice and its spiral-target image side by side (crops of the box),
and both unrolled to polar (theta from the cut along x, R along y): in the target every sheet is a straight line of slope PITCH."""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
o = np.array(Image.open(sys.argv[1])).astype(np.float32); s = np.array(Image.open(sys.argv[2])).astype(np.float32)
t = open(sys.argv[3]).read().split(); oz, oy, ox = map(int, t[1:4]); pitch, r0, cut = float(t[7]), float(t[9]), float(t[11])
uy, ux = float(sys.argv[4]), float(sys.argv[5])
H, W = s.shape
o = o[oy:oy + H, ox:ox + W]
cy, cx = uy - oy, ux - ox
th = np.radians(cut) + np.linspace(0, 2 * np.pi, 1440, endpoint=False); R = np.arange(30, 680, 0.5)
Y = cy + R[:, None] * np.sin(th[None]); X = cx + R[:, None] * np.cos(th[None])
po = map_coordinates(o, [Y, X], order=1); ps = map_coordinates(s, [Y, X], order=1)
def n8(a): lo, hi = np.percentile(a[a > 0], [1, 99.5]) if (a > 0).any() else (0, 1); return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
top = np.concatenate([n8(o), np.full((H, 20), 255, np.uint8), n8(s)], 1)
bot = np.concatenate([n8(po[::-1]), np.full((po.shape[0], 20), 255, np.uint8), n8(ps[::-1])], 1)
bot = np.array(Image.fromarray(bot).resize((top.shape[1], int(bot.shape[0] * top.shape[1] / bot.shape[1]))))
Image.fromarray(np.concatenate([top, np.full((20, top.shape[1]), 255, np.uint8), bot], 0)).save(sys.argv[6])
