"""Re-focus a tile with the zero-padded (linear) range compression.

Writes a parallel tile prefix <site>p_<pol>_<n> whose raw array is a hard link to
the original, so nothing is duplicated on disk, and whose image and focus
parameters come from the patched focuser. Autofocus is re-run on the
uncompressed data, because the old parameters were fitted to wrapped data.
usage: python3 refocus.py EE95_hh_1
"""
import json, os, subprocess, sys, time
import numpy as np
import focus as F

src = sys.argv[1]
site, rest = src.split("_", 1)
dst = site + "p_" + rest
D = "data/uncompressed/"
t0 = time.time()
raw = np.load(D + src + "_raw.npy")
p = json.load(open(D + src + "_params.json"))
img, info = F.focus(raw, p, col0=p["col0"])          # fdc, ka_scale, sign all re-estimated
print("old focus: fdc %.0f, ka_scale %.3f, sign %+d" % (p["fdc"], p["ka_scale"], p["sign"]))
print("new focus: fdc %.0f, ka_scale %.3f, sign %+d" % (info["fdc"], info["ka_scale"], info["sign"]))
np.save(D + dst + "_img.npy", img)
json.dump(dict(p, **info), open(D + dst + "_params.json", "w"))
if not os.path.exists(D + dst + "_raw.npy"):
    os.symlink(src + "_raw.npy", D + dst + "_raw.npy")   # the mount refuses hard links
old = np.load(D + src + "_img.npy", mmap_mode="r")
for a, b in ((0, 2400), (2400, 5795), (5795, 8192)):
    o = float((np.abs(old[:, a:b]) ** 2).mean()); n = float((np.abs(img[:, a:b]) ** 2).mean())
    print("  columns %4d-%4d: mean power %+6.2f dB against the old image" % (a, b, 10 * np.log10(n / o)))
print("wrote %s_img.npy, _params.json, _raw.npy (hard link); %.0f s" % (D + dst, time.time() - t0))
