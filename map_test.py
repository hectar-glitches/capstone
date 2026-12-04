#!/usr/bin/env python3
"""Map test: is the A-over-B excess just the unevenness of where the error energy lands?

Paths, all focused the same way and judged by the same detector and vessel list:
  A        real FDBAQ on the raw data
  B        white noise, A's total error energy, spread evenly
  M        white noise whose energy in EVERY 256-sample block equals A's error in that block
  M-range  white noise with A's error energy per range block, averaged over lines
           (varies across range only, flat along azimuth)
  M-line   white noise with A's error energy per line, averaged over blocks
           (varies along azimuth only, flat across range)

A ~ M and both above B   -> the excess is the spatial unevenness of the error
M-range or M-line alone reproduces it -> it is unevenness along that axis
A above M                -> something inside the blocks matters too

Run on the Mac (needs scipy):
    ~/s1dec_env/bin/python map_test.py data/uncompressed/EE95_hh_1
"""
import argparse, json, time
import numpy as np
import focus as F
from real_test import SETTINGS, compress
from bridge_test import white, energy


def shaped(shape, eb, rng):
    """White noise whose energy in each 256-sample block of each line equals eb[line, block]."""
    n = white(shape, 1.0, rng)
    nb = (np.abs(n).astype(np.float64) ** 2).reshape(shape[0], -1, 256).sum(2)
    g = np.sqrt(eb / nb).astype(np.float32)
    return (n.reshape(shape[0], -1, 256) * g[:, :, None]).reshape(shape).astype(np.complex64)


def main():
    from noise_test import objects, match, contrast_db
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix")
    ap.add_argument("--setting", default="BRC0")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--faint", type=float, default=15.8)
    a = ap.parse_args()
    name, brc, scale = next(s for s in SETTINGS if s[0] == a.setting)
    raw = np.load(a.prefix + "_raw.npy")
    p = json.load(open(a.prefix + "_params.json"))
    ref_img = np.load(a.prefix + "_img.npy")
    foc = lambda x: F.focus(x, p, col0=p["col0"], fdc=p["fdc"], ka_scale=p["ka_scale"],
                            sign=p["sign"], verbose=False)[0]
    det = lambda img: objects(np.abs(img), 6, 12, 13.0, 12, 2)
    ref = det(ref_img)
    faint = np.array([contrast_db(ref_img, o["row"], o["col"], 3, 6, 12) for o in ref]) < a.faint
    print("tile %s, %d vessels (%d faint), setting %s" % (raw.shape, len(ref), faint.sum(), name))

    rec, sq, _ = compress(raw, brc, scale)
    err = (raw - rec).astype(np.complex64)
    eb = (np.abs(err).astype(np.float64) ** 2).reshape(raw.shape[0], -1, 256).sum(2)
    cols = eb.mean(0, keepdims=True) * np.ones_like(eb)      # per range block, flat along lines
    lines = eb.mean(1, keepdims=True) * np.ones_like(eb)     # per line, flat across blocks
    rng = np.random.default_rng(0)

    def go(label, build, n):
        hit = np.zeros(len(ref))
        for _ in range(n):
            img = foc(build())
            hit += np.array(match(ref, det(img), 12.0)[0], float)
            del img
        h = hit / n
        print("  %-8s lost %5.1f%%   faint %5.1f%%   brighter %5.1f%%"
              % (label, 100 * (1 - h.mean()), 100 * (1 - h[faint].mean()), 100 * (1 - h[~faint].mean())), flush=True)

    t0 = time.time()
    go("A", lambda: rec, 1)
    go("B", lambda: raw + white(raw.shape, eb.sum(), rng), a.trials)
    go("M", lambda: raw + shaped(raw.shape, eb, rng), a.trials)
    go("M-range", lambda: raw + shaped(raw.shape, cols, rng), a.trials)
    go("M-line", lambda: raw + shaped(raw.shape, lines, rng), a.trials)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
