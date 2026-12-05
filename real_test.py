#!/usr/bin/env python3
"""
Real-data vessel test. Compress a tile of uncompressed Sentinel-1 raw data with
the FDBAQ quantizer at several settings, focus each result the same way, and
count how many of the vessels found in the uncompressed image are still found.

For every setting it also runs the earlier shortcut (add noise to the focused
image at the same quality) so the two can be compared.

Run after focus.py has saved a tile (needs numpy, scipy):
    ~/s1dec_env/bin/python real_test.py data/uncompressed/tile_hh
"""
import argparse
import csv
import json
import time

import numpy as np

import fdbaq as f
import focus as F

# (name, bit-rate code, scale on the block sigma). Scale above 1 widens the
# quantizer range, which lowers quality and reaches the quality levels in the proposal.
SETTINGS = [("BRC4", 4, 1.0), ("BRC3", 3, 1.0), ("BRC2", 2, 1.0), ("BRC1", 1, 1.0), ("BRC0", 0, 1.0),
            ("BRC0 x1.5", 0, 1.5), ("BRC0 x2", 0, 2.0), ("BRC0 x3", 0, 3.0)]


def compress(raw: np.ndarray, brc: int, scale: float, block: int = 256):
    """Quantize and rebuild the raw tile. Returns (rebuilt, SQNR dB, bits per complex sample)."""
    i, q = raw.real.astype(np.float64), raw.imag.astype(np.float64)
    sig = f.joint_sigma(i, q, block)      # one scale factor per block, shared by I and Q
    im, isg, it = f.encode_plane(i, brc, block, scale, sigma=sig)
    qm, qsg, qt = f.encode_plane(q, brc, block, scale, sigma=sig)
    rec = (f.decode_plane(im, isg, it, brc, block) + 1j * f.decode_plane(qm, qsg, qt, brc, block)).astype(np.complex64)
    err = float((np.abs(raw - rec) ** 2).sum())
    sqnr = 10 * np.log10(float((np.abs(raw) ** 2).sum()) / err) if err > 0 else np.inf
    return rec, sqnr, f.huffman_bits_per_complex_sample(im, qm, brc, block)


def main():
    from noise_test import objects, match, contrast_db, add_noise   # needs scipy, so imported here

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", help="tile prefix written by focus.py, e.g. data/uncompressed/tile_hh")
    ap.add_argument("--guard", type=int, default=6)
    ap.add_argument("--train", type=int, default=12)
    ap.add_argument("--threshold-db", type=float, default=13.0)
    ap.add_argument("--merge", type=int, default=12)
    ap.add_argument("--min-pixels", type=int, default=2)
    ap.add_argument("--tol", type=float, default=12.0, help="pixels within which a detection counts as the same vessel")
    ap.add_argument("--trials", type=int, default=5, help="noise realizations for the shortcut")
    ap.add_argument("--out", help="per-vessel CSV (default <prefix>_real.csv)")
    ap.add_argument("--min-vessels", type=int, default=0, help="stop early if the uncompressed image has fewer vessels than this")
    ap.add_argument("--max-vessels", type=int, default=0, help="stop early if there are more than this (0 = no limit), a sign the tile is land")
    args = ap.parse_args()

    raw = np.load(args.prefix + "_raw.npy")
    p = json.load(open(args.prefix + "_params.json"))
    ref_img = np.load(args.prefix + "_img.npy")
    det = lambda img: objects(np.abs(img), args.guard, args.train, args.threshold_db, args.merge, args.min_pixels)

    ref = det(ref_img)
    contrast = [contrast_db(ref_img, o["row"], o["col"], 3, args.guard, args.train) for o in ref]
    sea_power = float(np.median(np.abs(ref_img) ** 2) / np.log(2))
    print(f"tile {raw.shape}, vessels in the uncompressed image: {len(ref)}, "
          f"median contrast {np.nanmedian(contrast):.1f} dB over sea")
    if args.max_vessels and len(ref) > args.max_vessels:
        print(f"{len(ref)} vessels, more than {args.max_vessels}; this tile is probably land, skipping it")
        return
    if len(ref) < args.min_vessels:
        print(f"only {len(ref)} vessels, fewer than {args.min_vessels}; skipping this tile")
        return
    print(f"{'setting':10s} {'SQNR':>6s} {'bits':>6s} {'real: lost':>11s} {'false':>6s} {'shortcut: lost':>15s}")

    rng = np.random.default_rng(0)
    hits_by = {}
    for name, brc, scale in SETTINGS:
        t0 = time.time()
        rec, sqnr, bits = compress(raw, brc, scale)
        img, _ = F.focus(rec, p, col0=p["col0"], fdc=p["fdc"], ka_scale=p["ka_scale"], sign=p["sign"], verbose=False)
        hit, false_ = match(ref, det(img), args.tol)
        hits_by[name] = hit
        sim = []
        for _ in range(args.trials):
            if np.isfinite(sqnr):
                h, _ = match(ref, det(add_noise(ref_img, sqnr, sea_power, rng)), args.tol)
                sim.append(1 - np.mean(h))
        sim_txt = f"{np.mean(sim):6.1%}" if sim else "    -"
        print(f"{name:10s} {sqnr:6.1f} {bits:6.2f} {1 - np.mean(hit):10.1%} {false_:6d} {sim_txt:>15s}   ({time.time() - t0:.0f} s)", flush=True)

    out = args.out or args.prefix + "_real.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "col", "contrast_db"] + [n for n, _, _ in SETTINGS])
        for k, o in enumerate(ref):
            w.writerow([round(o["row"], 1), round(o["col"], 1), round(contrast[k], 1)] + [int(hits_by[n][k]) for n, _, _ in SETTINGS])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
