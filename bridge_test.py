#!/usr/bin/env python3
"""Bridge experiment: does the loss come from how MUCH error there is, or from
what the error LOOKS like and where it is injected?

Three paths over one tile, one reference image, one detector, one vessel list:

  A  real FDBAQ on the raw data, then focused
       blocky, signal-dependent error, passed through the focuser
  B  white noise on the raw data carrying exactly A's error power, then focused
       white error, passed through the focuser
  C  white noise added to the already-focused uncompressed image, carrying
     exactly A's error power measured in the image
       white error, never focused -- this is the earlier SARFish-style shortcut

  A vs B  isolates the structure of the error (blocky and signal-dependent
          against white) with everything else held fixed.
  B vs C  isolates the focusing step: does error injected before focusing do
          different damage from the same amount injected after?
  A vs C  is the whole gap between this project's raw-data measurement and the
          simulation, which is what we are trying to explain.

Error power is matched exactly, not through a dB figure, so no reference-power
convention can creep in between the paths.

Also logs, per setting, how much of A's error lands near the vessels rather
than on open sea. If a vessel raises the scale factor of its own 256-sample
block, it pays for its own brightness with a coarser quantizer, and that would
show up here as error concentrated on the ships.

Run after focus.py has saved the tile (needs numpy and scipy):
    ~/s1dec_env/bin/python bridge_test.py data/uncompressed/EE95_hh_1
"""
import argparse
import csv
import json
import time

import numpy as np

import focus as F
from real_test import SETTINGS, compress


def white(shape, total_power, rng):
    """Complex white noise carrying exactly total_power, summed over the array."""
    n = (rng.standard_normal(shape, dtype=np.float32)
         + 1j * rng.standard_normal(shape, dtype=np.float32))
    got = float((n.real.astype(np.float64) ** 2 + n.imag.astype(np.float64) ** 2).sum())
    return (n * np.sqrt(total_power / got)).astype(np.complex64)


def energy(a):
    return float((np.abs(a.astype(np.complex64)) ** 2).astype(np.float64).sum())


def db(sig, err):
    return 10 * np.log10(sig / err) if err > 0 else np.inf


def near_ships_db(err_img, ref, half=8):
    """Median error power within half pixels of a vessel, against the tile median, in dB."""
    e = np.abs(err_img) ** 2
    med = float(np.median(e))
    vals = []
    for o in ref:
        r, c = int(round(o["row"])), int(round(o["col"]))
        r0, r1 = max(0, r - half), min(e.shape[0], r + half + 1)
        c0, c1 = max(0, c - half), min(e.shape[1], c + half + 1)
        if r1 > r0 and c1 > c0:
            vals.append(float(np.median(e[r0:r1, c0:c1])))
    if not vals or med <= 0:
        return float("nan")
    return 10 * np.log10(float(np.median(vals)) / med)


def main():
    from noise_test import objects, match, contrast_db

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", help="tile prefix written by focus.py")
    ap.add_argument("--guard", type=int, default=6)
    ap.add_argument("--train", type=int, default=12)
    ap.add_argument("--threshold-db", type=float, default=13.0)
    ap.add_argument("--merge", type=int, default=12)
    ap.add_argument("--min-pixels", type=int, default=2)
    ap.add_argument("--tol", type=float, default=12.0)
    ap.add_argument("--trials", type=int, default=2, help="noise realizations for paths B and C")
    ap.add_argument("--settings", help="comma-separated subset, e.g. 'BRC4,BRC0,BRC0 x3'")
    ap.add_argument("--out", help="per-vessel CSV (default <prefix>_bridge.csv)")
    a = ap.parse_args()

    chosen = SETTINGS
    if a.settings:
        want = [s.strip() for s in a.settings.split(",")]
        chosen = [s for s in SETTINGS if s[0] in want]

    raw = np.load(a.prefix + "_raw.npy")
    p = json.load(open(a.prefix + "_params.json"))
    ref_img = np.load(a.prefix + "_img.npy")
    foc = lambda x: F.focus(x, p, col0=p["col0"], fdc=p["fdc"], ka_scale=p["ka_scale"],
                            sign=p["sign"], verbose=False)[0]
    det = lambda img: objects(np.abs(img), a.guard, a.train, a.threshold_db,
                              a.merge, a.min_pixels)

    ref = det(ref_img)
    contrast = [contrast_db(ref_img, o["row"], o["col"], 3, a.guard, a.train) for o in ref]
    sig_raw, sig_img = energy(raw), energy(ref_img)
    print("tile %s, %d reference vessels, median contrast %.1f dB over sea"
          % (raw.shape, len(ref), np.nanmedian(contrast)))
    print("paths: A real FDBAQ on raw | B white noise on raw, same error power "
          "| C white noise on the focused image\n"
          "C* is matched to A in the image domain by construction, so its column repeats A's\n")
    print("%-10s %8s %9s %9s %9s %8s %8s %8s %9s"
          % ("setting", "raw dB", "img dB A", "img dB B", "img dB C*",
             "A lost", "B lost", "C lost", "near ship"))

    rng = np.random.default_rng(0)
    rows = []
    for name, brc, scale in chosen:
        t0 = time.time()

        # ---- path A: the real thing
        rec, sqnr_raw, bits = compress(raw, brc, scale)
        err_raw = energy(raw - rec)
        img_a = foc(rec)
        del rec
        err_a = img_a - ref_img
        err_img_a = energy(err_a)
        near = near_ships_db(err_a, ref)
        del err_a
        hit_a, false_a = match(ref, det(img_a), a.tol)
        del img_a

        # ---- path B: white noise in the raw domain, same error power, then focused
        hit_b, q_b = np.zeros(len(ref)), []
        for _ in range(a.trials):
            img_b = foc(raw + white(raw.shape, err_raw, rng))
            q_b.append(db(sig_img, energy(img_b - ref_img)))
            hit_b += np.array(match(ref, det(img_b), a.tol)[0], float)
            del img_b
        hit_b /= a.trials

        # ---- path C: white noise on the focused image, same image error power
        hit_c = np.zeros(len(ref))
        for _ in range(a.trials):
            img_c = ref_img + white(ref_img.shape, err_img_a, rng)
            hit_c += np.array(match(ref, det(img_c), a.tol)[0], float)
            del img_c
        hit_c /= a.trials

        q_a, q_c = db(sig_img, err_img_a), db(sig_img, err_img_a)
        la, lb, lc = 1 - np.mean(hit_a), 1 - hit_b.mean(), 1 - hit_c.mean()
        print("%-10s %8.1f %9.1f %9.1f %9.1f %7.1f%% %7.1f%% %7.1f%% %8.1f dB   (%.0f s)"
              % (name, sqnr_raw, q_a, np.mean(q_b), q_c,
                 100 * la, 100 * lb, 100 * lc, near, time.time() - t0), flush=True)
        for k, o in enumerate(ref):
            rows.append([name, round(o["row"], 1), round(o["col"], 1), round(contrast[k], 1),
                         round(sqnr_raw, 2), round(q_a, 2), round(float(np.mean(q_b)), 2),
                         int(hit_a[k]), round(float(hit_b[k]), 3), round(float(hit_c[k]), 3)])

    out = a.out or a.prefix + "_bridge.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "row", "col", "contrast_db", "sqnr_raw_db",
                    "sqnr_img_a_db", "sqnr_img_b_db", "found_a", "found_b", "found_c"])
        w.writerows(rows)
    print("\nsaved", out)
    print("Read it like this: A vs B at the same raw error power is the structure of the")
    print("error. B vs C is the focusing step. A vs C is the gap we are explaining.")


if __name__ == "__main__":
    main()
