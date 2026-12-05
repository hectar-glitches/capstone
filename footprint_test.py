"""Do vessels sit in brighter raw blocks, and are those blocks in simple mode?

Looks at the raw blocks under each vessel's echo footprint (lines row+-LINES,
range blocks from col to col+SPAN) and compares them with random positions.
Also splits the bridge A-minus-B loss by footprint brightness.
usage: python footprint_test.py EE95_hh_1
"""
import csv, sys
import numpy as np
import fdbaq as f

BLK, SPAN, LINES = 256, 2397, 450
tile = sys.argv[1]
raw = np.load("data/uncompressed/%s_raw.npy" % tile)
sig = f.joint_sigma(raw.real.astype(np.float64), raw.imag.astype(np.float64), BLK)
nl, nb = sig.shape
pw = sig ** 2
med = np.median(pw)
thid = {b: f.choose_thidx(sig.ravel(), 1.0).reshape(sig.shape) for b in (0, 4)}
simple = {b: thid[b] <= f.SIMPLE_THIDX_MAX[b] for b in (0, 4)}

def foot(r, c):
    l0, l1 = max(0, int(r) - LINES), min(nl, int(r) + LINES)
    b0, b1 = int(c) // BLK, min(nb - 1, (int(c) + SPAN) // BLK)
    return slice(l0, l1), slice(b0, b1 + 1)

def stats(r, c):
    s = foot(r, c)
    return (10 * np.log10(pw[s].mean() / med),
            simple[0][s].mean(), simple[4][s].mean())

rows = list(csv.DictReader(open("data/uncompressed/%s_real.csv" % tile)))
V = np.array([stats(float(x["row"]), float(x["col"])) for x in rows])
rng = np.random.default_rng(0)
N = np.array([stats(rng.uniform(0, nl), rng.uniform(0, 8192 - 100)) for _ in range(3000)])

print("%s: %d vessels, tile median block power = 1.0 (0 dB)" % (tile, len(rows)))
print("                         vessels    random")
print("footprint power, dB   median %6.2f   %6.2f" % (np.median(V[:, 0]), np.median(N[:, 0])))
print("                      mean   %6.2f   %6.2f" % (V[:, 0].mean(), N[:, 0].mean()))
print("simple-mode share, BRC0      %5.1f%%   %5.1f%%" % (100 * V[:, 1].mean(), 100 * N[:, 1].mean()))
print("simple-mode share, BRC4      %5.1f%%   %5.1f%%" % (100 * V[:, 2].mean(), 100 * N[:, 2].mean()))
print("tile-wide simple share: BRC0 %.1f%%  BRC4 %.1f%%" % (100 * simple[0].mean(), 100 * simple[4].mean()))
print("vessels with any simple-mode block in footprint, BRC0: %.1f%%" %
      (100 * np.mean([simple[0][foot(float(x['row']), float(x['col']))].any() for x in rows])))

# ship's own contribution to its block: focused contrast C ~ per-sample SNR * N
con = np.array([float(x["contrast_db"]) for x in rows])
N_eff = SPAN * 2 * LINES / 2
print("\nship's own power vs its block, per raw sample: median contrast %.1f dB -> %.1e of block power"
      % (np.median(con), 10 ** (np.median(con) / 10) / N_eff))

# bridge: A minus B loss by footprint brightness
b = {}
for x in csv.DictReader(open("data/uncompressed/%s_bridge.csv" % tile)):
    if x["setting"] == "BRC0":
        k = (round(float(x["row"]), 1), round(float(x["col"]), 1))
        b.setdefault(k, []).append((float(x["found_a"]), float(x["found_b"])))
la, lb, fp = [], [], []
for x, v in zip(rows, V):
    k = (round(float(x["row"]), 1), round(float(x["col"]), 1))
    if k in b and x["BRC4"] == "1":
        a = np.mean([t[0] for t in b[k]]); bb = np.mean([t[1] for t in b[k]])
        la.append(1 - a); lb.append(1 - bb); fp.append(v[0])
la, lb, fp = map(np.array, (la, lb, fp))
print("\nBRC0 bridge, %d vessels found at BRC4; loss in A (real FDBAQ error) vs B (white noise):" % len(fp))
qs = np.quantile(fp, [0, 1/3, 2/3, 1])
for i in range(3):
    m = (fp >= qs[i]) & (fp <= qs[i + 1]) if i == 2 else (fp >= qs[i]) & (fp < qs[i + 1])
    print("  footprint %5.1f to %5.1f dB (n=%3d): lost A %5.1f%%  B %5.1f%%  A-B %+5.1f pts"
          % (qs[i], qs[i + 1], m.sum(), 100 * la[m].mean(), 100 * lb[m].mean(), 100 * (la[m] - lb[m]).mean()))

# extra splits for the A-B excess
ks, anys, thm, cols, cons = [], [], [], [], []
for x in rows:
    k = (round(float(x["row"]), 1), round(float(x["col"]), 1))
    if k in b and x["BRC4"] == "1":
        s = foot(float(x["row"]), float(x["col"]))
        anys.append(simple[0][s].any()); thm.append(thid[0][s].mean())
        cols.append(float(x["col"])); cons.append(float(x["contrast_db"]))
anys, thm, cols, cons = map(np.array, (anys, thm, cols, cons))
d = la - lb
print("\nA-B excess split other ways (BRC0):")
for name, m in (("footprint has a simple-mode block", anys), ("footprint has none", ~anys)):
    print("  %-34s n=%3d  A %5.1f%%  B %5.1f%%  A-B %+5.1f pts" % (name, m.sum(), 100*la[m].mean(), 100*lb[m].mean(), 100*d[m].mean()))
for name, v in (("mean THIDX in footprint", thm), ("range column", cols), ("contrast dB", cons)):
    q = np.quantile(v, [0, 1/3, 2/3, 1])
    for i in range(3):
        m = (v >= q[i]) & ((v <= q[i+1]) if i == 2 else (v < q[i+1]))
        print("  %-24s %7.1f..%7.1f n=%3d  A %5.1f%%  B %5.1f%%  A-B %+5.1f pts" % (name, q[i], q[i+1], m.sum(), 100*la[m].mean(), 100*lb[m].mean(), 100*d[m].mean()))
print("  correlation of A-B with footprint dB: %.2f, with contrast: %.2f, with column: %.2f" % (np.corrcoef(d, fp)[0,1], np.corrcoef(d, cons)[0,1], np.corrcoef(d, cols)[0,1]))
