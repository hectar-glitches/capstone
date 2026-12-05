#!/usr/bin/env python3
"""Split test: does the A-over-B excess come from the low-THIDX blocks?

Hypothesis: where the encoder picks THIDX 3 to 4 (dark, far-range blocks just
above the simple-mode cutoff) the real quantizer leaves structured error that
white noise of the same energy does not imitate.

One tile, one setting (default BRC0), two halves:
  LOW   real FDBAQ error kept only in blocks with THIDX <= --cut; every other
        block is left as the original raw samples
  HIGH  real FDBAQ error kept only in blocks with THIDX >  --cut

For each half, three paths, all focused with the same settings and judged by
the same detector against the same reference vessels:
  A         the half's real error
  B-spread  white noise with the same total error energy, spread over the tile
  B-placed  white noise with the same total error energy, only inside the
            same blocks as A's error

Reading it:
  A loses more than B-placed       -> the SHAPE of the error matters
  A ~ B-placed, both > B-spread    -> only WHERE the error lands matters
  A ~ B-placed ~ B-spread          -> nothing special about that half
  LOW holds the whole excess       -> the hypothesis holds; HIGH should look like B

Run on the Mac (needs scipy):
    ~/s1dec_env/bin/python split_test.py data/uncompressed/EE95_hh_1
"""
import argparse
import csv
import json
import time

import numpy as np

import fdbaq as fq
import focus as F
from real_test import SETTINGS, compress
from bridge_test import white, energy, db


def white_placed(shape, power, mask, rng):
    """White noise with exactly `power` total, nonzero only where mask is True."""
    n = white(shape, 1.0, rng) * mask
    got = energy(n)
    return (n * np.sqrt(power / got)).astype(np.complex64)


def main():
    from noise_test import objects, match, contrast_db

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix")
    ap.add_argument("--setting", default="BRC0", help="BRC4..BRC0 (scale 1.0), default BRC0")
    ap.add_argument("--cut", type=int, default=4, help="LOW = THIDX <= cut")
    ap.add_argument("--guard", type=int, default=6)
    ap.add_argument("--train", type=int, default=12)
    ap.add_argument("--threshold-db", type=float, default=13.0)
    ap.add_argument("--merge", type=int, default=12)
    ap.add_argument("--min-pixels", type=int, default=2)
    ap.add_argument("--tol", type=float, default=12.0)
    ap.add_argument("--trials", type=int, default=3, help="noise realizations per B path")
    ap.add_argument("--faint", type=float, default=15.8, help="contrast (dB) below which a vessel is faint")
    ap.add_argument("--out")
    a = ap.parse_args()

    name, brc, scale = next(s for s in SETTINGS if s[0] == a.setting)
    raw = np.load(a.prefix + "_raw.npy")
    p = json.load(open(a.prefix + "_params.json"))
    ref_img = np.load(a.prefix + "_img.npy")
    foc = lambda x: F.focus(x, p, col0=p["col0"], fdc=p["fdc"], ka_scale=p["ka_scale"],
                            sign=p["sign"], verbose=False)[0]
    det = lambda img: objects(np.abs(img), a.guard, a.train, a.threshold_db,
                              a.merge, a.min_pixels)
    ref = det(ref_img)
    contrast = np.array([contrast_db(ref_img, o["row"], o["col"], 3, a.guard, a.train) for o in ref])
    faint = contrast < a.faint
    print("tile %s, %d reference vessels (%d faint, contrast < %.1f dB), setting %s, cut THIDX <= %d"
          % (raw.shape, len(ref), faint.sum(), a.faint, name, a.cut))

    # which blocks are LOW
    i, q = raw.real.astype(np.float64), raw.imag.astype(np.float64)
    sig = fq.joint_sigma(i, q, 256)
    th = fq.choose_thidx(sig.ravel(), scale).reshape(sig.shape)
    del i, q
    low_b = th <= a.cut
    low = np.repeat(low_b, 256, axis=1)[:, :raw.shape[1]]
    print("blocks with THIDX <= %d: %.1f%% of the tile\n" % (a.cut, 100 * low_b.mean()))

    rec, sqnr_full, _ = compress(raw, brc, scale)
    e_full = energy(raw - rec)
    e_low = energy((raw - rec) * low)
    e_high = e_full - e_low
    print("error energy: LOW blocks %.1f%%, HIGH blocks %.1f%% of the total (LOW is %.1f%% of samples)\n"
          % (100 * e_low / e_full, 100 * e_high / e_full, 100 * low.mean()))

    rng = np.random.default_rng(0)
    results, rows = [], []

    def loss(hit, label, extra=""):
        h = np.asarray(hit, float)
        res = (label, 100 * (1 - h.mean()), 100 * (1 - h[faint].mean()) if faint.any() else float("nan"),
               100 * (1 - h[~faint].mean()) if (~faint).any() else float("nan"))
        results.append(res)
        print("  %-30s lost %5.1f%%   faint %5.1f%%   brighter %5.1f%%  %s" % (res + (extra,)), flush=True)
        for k in range(len(ref)):
            rows.append([label, round(ref[k]["row"], 1), round(ref[k]["col"], 1),
                         round(float(contrast[k]), 1), round(float(h[k]), 3)])

    def one(label, build):
        """build() returns a raw-domain array to focus; averaged over trials if noisy."""
        hit = np.zeros(len(ref))
        for _ in range(a.trials if label.startswith("B") else 1):
            img = foc(build())
            hit += np.array(match(ref, det(img), a.tol)[0], float)
            del img
        loss(hit / (a.trials if label.startswith("B") else 1), label)

    t0 = time.time()
    print("full tile (the earlier bridge result, for reference)")
    one("A  full", lambda: rec)
    one("B  full, spread", lambda: raw + white(raw.shape, e_full, rng))

    for half, mask, e, tag in (("LOW", low, e_low, "LOW"), ("HIGH", ~low, e_high, "HIGH")):
        print("\n%s blocks: real error kept only here (%.1f%% of the error energy)" % (tag, 100 * e / e_full))
        part = np.where(mask, rec, raw).astype(np.complex64)
        one("A  %s" % tag, lambda: part)
        del part
        one("B-placed  %s" % tag, lambda: raw + white_placed(raw.shape, e, mask, rng))
        one("B-spread  %s" % tag, lambda: raw + white(raw.shape, e, rng))
    print("\ndone in %.0f s" % (time.time() - t0))

    out = a.out or a.prefix + "_split.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "row", "col", "contrast_db", "found"])
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
