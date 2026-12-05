#!/usr/bin/env python3
"""Fit required quality on the rebuilt (zero-padded focus) corpus.

Reads data/clean/*_ladder.json, which carries each setting's measured SQNR and
each vessel's survival, so nothing has to be parsed back out of run logs.

Reports, for a 5% vessel-loss target:
  - the pooled required quality Q5, with a bootstrap over whole tiles
  - Q5 per site, three ways: over each site's own vessels, over the pooled
    contrast population (vessels held fixed, isolating the scene), and with one
    pooled response curve (response held fixed, isolating the vessels)
  - Q5 per tile for tiles with at least 40 vessels

usage: python3 fit_clean.py [--target 0.05] [--boot 1000]
"""
import argparse, glob, json, os
import numpy as np

CLEAN, RESULTS = "data/clean", "data/results"
SETTINGS = ["BRC4", "BRC3", "BRC2", "BRC1", "BRC0", "BRC0 x1.5", "BRC0 x2", "BRC0 x3"]


def fit(X, y, ridge=1e-6, iters=300):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        w = np.clip(p * (1 - p), 1e-9, None)
        s = np.linalg.solve(X.T @ (w[:, None] * X) + ridge * np.eye(X.shape[1]),
                            X.T @ (y - p) - ridge * b)
        b = b + s
        if np.abs(s).max() < 1e-11:
            break
    return b


def required(b, con, target, lo=0.0, hi=60.0):
    f = lambda Q: float(np.mean(1 / (1 + np.exp(-np.clip(b[0] + b[1] * Q + b[2] * con, -30, 30)))))
    if f(hi) > target or f(lo) <= target:
        return float("nan")
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(m) > target else (lo, m)
    return 0.5 * (lo + hi)


def load():
    tiles = []
    for fn in sorted(glob.glob(os.path.join(CLEAN, "*_ladder.json"))):
        tile = os.path.basename(fn)[:-12]
        st = json.load(open(fn))
        if "ref" not in st or not all(s in st for s in SETTINGS):
            print("  incomplete ladder, skipping %s" % tile)
            continue
        con = np.array([x[2] for x in st["ref"]], float)
        ok = np.isfinite(con)
        q, c, y = [], [], []
        for s in SETTINGS:
            sq = float(st[s]["sqnr"])
            if not np.isfinite(sq):
                continue          # lossless setting: quality is undefined, not 60 dB
            f = np.array(st[s]["found"], float)
            q += [sq] * int(ok.sum())
            c += list(con[ok]); y += list(1.0 - f[ok])
        site = "5361" if tile.startswith("tile") else tile.split("_")[0]
        tiles.append(dict(tile=tile, site=site, con=con[ok],
                          X=np.column_stack([np.ones(len(y)), q, c]), y=np.array(y)))
    return tiles


def group(ts):
    return (np.vstack([t["X"] for t in ts]), np.concatenate([t["y"] for t in ts]),
            np.concatenate([t["con"] for t in ts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.05)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = []
    ts = load()
    if not ts:
        print("no complete ladders in %s" % CLEAN); return
    X, y, con = group(ts)
    b = fit(X, y)
    out.append("%d tiles, %d vessels, %d vessel-by-setting tests"
               % (len(ts), sum(len(t["con"]) for t in ts), len(y)))
    out.append("pooled Q%.0f = %.1f dB" % (a.target * 100, required(b, con, a.target)))
    boot = []
    for _ in range(a.boot):
        pick = [ts[i] for i in rng.integers(0, len(ts), len(ts))]
        bx, by, bc = group(pick)
        v = required(fit(bx, by), bc, a.target)
        if np.isfinite(v):
            boot.append(v)
    if boot:
        out.append("  bootstrap over whole tiles: 95%% %.1f to %.1f dB"
                   % tuple(np.percentile(boot, [2.5, 97.5])))
    out.append("  odds of loss x%.2f per +10 dB quality, x%.2f per +3 dB contrast"
               % (np.exp(10 * b[1]), np.exp(3 * b[2])))

    f = lambda v: ("%.1f" % v) if np.isfinite(v) else "  --"
    for label, groups in (("site", sorted({t["site"] for t in ts})), ("tile", None)):
        rows = []
        out.append("\n%-12s %8s %9s %8s %8s %8s"
                   % (label, "vessels", "med con", "own", "common", "pooled"))
        keys = groups if groups else [t["tile"] for t in ts if len(t["con"]) >= 40]
        for k in keys:
            mine = [t for t in ts if (t["site"] == k if groups else t["tile"] == k)]
            gx, gy, gc = group(mine)
            bb = fit(gx, gy)
            r = (required(bb, gc, a.target), required(bb, con, a.target), required(b, gc, a.target))
            rows.append(r)
            out.append("%-12s %8d %9.1f %8s %8s %8s"
                       % (k, len(gc), np.median(gc), f(r[0]), f(r[1]), f(r[2])))
        A = np.array(rows, float)
        out.append("%-12s %8s %9s %8s %8s %8s" % ("spread", "", "",
                   *["%.1f" % (np.nanmax(A[:, i]) - np.nanmin(A[:, i])) for i in range(3)]))

    text = "\n".join(out) + "\n"
    print(text)
    os.makedirs(RESULTS, exist_ok=True)
    open(os.path.join(RESULTS, "clean_regress.txt"), "w").write(text)
    print("wrote %s/clean_regress.txt" % RESULTS)


if __name__ == "__main__":
    main()
