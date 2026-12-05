"""Does each vessel's LOCAL error level (A's error in its footprint vs the tile mean) predict its A-minus-B excess?
numpy only. usage: python3 errfactor_test.py EE95_hh_1"""
import csv, sys
import numpy as np
from real_test import compress
tile = sys.argv[1]
raw = np.load("data/uncompressed/%s_raw.npy" % tile)
rec, sq, _ = compress(raw, 0, 1.0)
e = (np.abs(raw - rec).astype(np.float64) ** 2).reshape(raw.shape[0], -1, 256).sum(2)   # (lines, blocks)
mean = e.mean()
prof = 10 * np.log10(e.mean(0) / mean)
print("A's error energy per range block, dB against the tile mean (block 0 = near range ... 31 = far):")
print(" ".join("%+.1f" % v for v in prof))
print("spread across range blocks: std %.2f dB; spread across lines (per-line mean): std %.2f dB\n"
      % (prof.std(), (10 * np.log10(e.mean(1) / mean)).std()))
rows = list(csv.DictReader(open("data/uncompressed/%s_real.csv" % tile)))
nl, nb = e.shape
def local(r, c):
    l0, l1 = max(0, int(r) - 450), min(nl, int(r) + 450)
    b0, b1 = int(c) // 256, min(nb - 1, (int(c) + 2397) // 256)
    return 10 * np.log10(e[l0:l1, b0:b1 + 1].mean() / mean), b1 - b0 + 1
loc = {}
for x in rows:
    loc[(round(float(x["row"]), 1), round(float(x["col"]), 1))] = local(float(x["row"]), float(x["col"]))
b = {}
for x in csv.DictReader(open("data/uncompressed/%s_bridge.csv" % tile)):
    if x["setting"] == "BRC0":
        b.setdefault((round(float(x["row"]), 1), round(float(x["col"]), 1)), []).append((float(x["found_a"]), float(x["found_b"])))
keys = [k for k in b if k in loc]
la = np.array([1 - np.mean([t[0] for t in b[k]]) for k in keys])
lb = np.array([1 - np.mean([t[1] for t in b[k]]) for k in keys])
f = np.array([loc[k][0] for k in keys]); nblk = np.array([loc[k][1] for k in keys])
print("%d vessels. local error factor = A's error in the vessel's footprint, dB against the tile mean" % len(keys))
q = np.quantile(f, [0, .25, .5, .75, 1])
for i in range(4):
    m = (f >= q[i]) & ((f <= q[i + 1]) if i == 3 else (f < q[i + 1]))
    print("  local error %+5.1f to %+5.1f dB (n=%3d): lost A %5.1f%%  B %5.1f%%  A-B %+5.1f pts"
          % (q[i], q[i + 1], m.sum(), 100 * la[m].mean(), 100 * lb[m].mean(), 100 * (la[m] - lb[m]).mean()))
print("  vessels whose footprint is cut by the tile edge (under 9 range blocks): %d of %d; A-B there %+.1f pts, elsewhere %+.1f pts"
      % ((nblk < 9).sum(), len(keys), 100 * (la - lb)[nblk < 9].mean(), 100 * (la - lb)[nblk >= 9].mean()))
