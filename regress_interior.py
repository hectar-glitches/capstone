"""Fit vessel loss against measured compression quality and ship contrast.

Reads every finished tile (data/uncompressed/*_real.csv) together with the
quality measured on that tile (saved in data/results/real_<tile>.txt) and fits

    logit P(vessel lost) = b0 + b1 * quality_dB + b2 * contrast_dB

then reports the quality a setting must reach to keep loss at or below a
target. Confidence intervals come from a bootstrap that resamples whole
tiles, because vessels in one tile share a scene, a sea state and one
focusing pass, so they are not independent draws.

Usage:  python regress.py [--target 0.05] [--boot 1000] [--figure out.png]
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

DATA = "data/uncompressed"
RESULTS = "data/results"
SETTINGS = ["BRC4", "BRC3", "BRC2", "BRC1", "BRC0", "BRC0 x1.5", "BRC0 x2", "BRC0 x3"]


def tile_quality(tile):
    """Measured quality (dB) and bits per complex sample per setting, from the run log."""
    fn = os.path.join(RESULTS, "real_%s.txt" % tile)
    out = {}
    if os.path.exists(fn):
        for line in open(fn):
            g = re.match(r"\s*(BRC\S*(?: x[\d.]+)?)\s+(inf|[\d.]+)\s+([\d.]+)\s+([\d.]+)%", line)
            if g:
                q = float("inf") if g.group(2) == "inf" else float(g.group(2))
                out[g.group(1)] = (q, float(g.group(3)))
    return out


def load():
    """Every finished tile, plus the ones dropped for having no saved quality."""
    tiles, dropped = [], []
    for fn in sorted(glob.glob(os.path.join(DATA, "*_real.csv"))):
        tile = os.path.basename(fn)[:-9]
        m = re.search(r"_(hh|hv|vv|vh)(?:_|$)", tile)
        if not m:
            continue
        site = "5361" if tile.startswith("tile") else tile.split("_")[0]
        rows = list(csv.DictReader(open(fn)))
        pj = os.path.join(DATA, tile + "_params.json")
        span = int(round(json.load(open(pj))["tp"] * json.load(open(pj))["fs"])) if os.path.exists(pj) else 2400
        rows = [r for r in rows if float(r["col"]) < 8192 - span - 300]
        q = tile_quality(tile)
        if not q:
            dropped.append((tile, len(rows)))
            continue
        tiles.append(dict(tile=tile, site=site, pol=m.group(1), rows=rows, q=q))
    return tiles, dropped


def arrays(tile, brc4_only):
    """One (quality, contrast, lost) row per vessel per setting with finite quality."""
    q, con, lost = [], [], []
    for r in tile["rows"]:
        if brc4_only and r.get("BRC4") == "0":
            continue
        c = float(r["contrast_db"])
        for st in SETTINGS:
            if st not in tile["q"] or not np.isfinite(tile["q"][st][0]):
                continue
            if r.get(st) not in ("0", "1"):
                continue
            q.append(tile["q"][st][0])
            con.append(c)
            lost.append(1.0 if r[st] == "0" else 0.0)
    return np.array(q), np.array(con), np.array(lost)


def pack(tiles, brc4_only=False, extra=False):
    """Per-tile design blocks, so the bootstrap can resample whole tiles cheaply."""
    blocks = []
    for t in tiles:
        q, con, y = arrays(t, brc4_only)
        if len(y) == 0:
            continue
        cols = [np.ones(len(y)), q, con]
        if extra:
            cols.append(np.full(len(y), 1.0 if t["pol"] in ("hv", "vh") else 0.0))
            cols.append(np.full(len(y), 1.0 if t["pol"] in ("vv", "vh") else 0.0))
        blocks.append((np.column_stack(cols), y, t))
    return blocks


def fit(X, y, ridge=1e-6, iters=80):
    """Logistic regression by iteratively reweighted least squares."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
        w = np.clip(p * (1.0 - p), 1e-9, None)
        H = X.T @ (w[:, None] * X) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def predicted_loss(b, quality, contrasts):
    """Mean predicted loss over a vessel population at one quality."""
    eta = b[0] + b[1] * quality + b[2] * contrasts
    return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))))


def floor_quality(b, contrasts, target, lo=0.0, hi=60.0):
    """Quality at which mean predicted loss crosses the target. nan if never crossed."""
    if predicted_loss(b, hi, contrasts) > target:
        return float("nan")
    if predicted_loss(b, lo, contrasts) <= target:
        return float("nan")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if predicted_loss(b, mid, contrasts) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def population(tiles, brc4_only=False):
    """One contrast value per vessel: the population the floor is averaged over."""
    con = []
    for t in tiles:
        for r in t["rows"]:
            if brc4_only and r.get("BRC4") == "0":
                continue
            con.append(float(r["contrast_db"]))
    return np.array(con)


def bootstrap_floor(blocks, contrasts, target, draws, rng):
    """Resample whole tiles, refit, recompute the floor."""
    out = []
    n = len(blocks)
    for _ in range(draws):
        pick = rng.integers(0, n, n)
        X = np.vstack([blocks[i][0] for i in pick])
        y = np.concatenate([blocks[i][1] for i in pick])
        f = floor_quality(fit(X, y), contrasts, target)
        if np.isfinite(f):
            out.append(f)
    return np.array(out)


def bootstrap_coefs(blocks, draws, rng):
    out = []
    n = len(blocks)
    for _ in range(draws):
        pick = rng.integers(0, n, n)
        X = np.vstack([blocks[i][0] for i in pick])
        y = np.concatenate([blocks[i][1] for i in pick])
        out.append(fit(X, y))
    return np.array(out)


def ci(v, lo=2.5, hi=97.5):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def observed(tiles, brc4_only=False):
    """Measured loss per setting, pooled over tiles, for the figure and the table."""
    out = []
    for st in SETTINGS:
        qs, lost, n = [], 0, 0
        for t in tiles:
            if st not in t["q"] or not np.isfinite(t["q"][st][0]):
                continue
            qs.append(t["q"][st][0])
            for r in t["rows"]:
                if brc4_only and r.get("BRC4") == "0":
                    continue
                if r.get(st) not in ("0", "1"):
                    continue
                n += 1
                lost += r[st] == "0"
        if n:
            out.append(dict(setting=st, quality=float(np.median(qs)), n=n,
                            lost=int(lost), rate=lost / n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.05)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--figure")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    tiles, dropped = load()
    out = []
    out.append("%d tiles, %d vessels, %d vessel-by-setting tests"
               % (len(tiles), sum(len(t["rows"]) for t in tiles),
                  sum(len(arrays(t, False)[2]) for t in tiles)))
    for tile, n in dropped:
        out.append("dropped %s (%d vessels): no saved quality for that tile" % (tile, n))

    report = {}
    for brc4_only in (False, True):
        tag = "vessels also found at the best setting" if brc4_only else "all reference vessels"
        blocks = pack(tiles, brc4_only)
        X = np.vstack([b[0] for b in blocks])
        y = np.concatenate([b[1] for b in blocks])
        b = fit(X, y)
        con = population(tiles, brc4_only)
        bc = bootstrap_coefs(blocks, a.boot, rng)

        out.append("\n=== %s: n = %d vessel-tests ===" % (tag, len(y)))
        out.append("  odds of loss x%.2f per +10 dB quality   (95%% %.2f to %.2f)"
                   % tuple([np.exp(10 * b[1])] + list(np.exp(10 * np.array(ci(bc[:, 1]))))))
        out.append("  odds of loss x%.2f per +3 dB contrast   (95%% %.2f to %.2f)"
                   % tuple([np.exp(3 * b[2])] + list(np.exp(3 * np.array(ci(bc[:, 2]))))))
        for target in (a.target, 0.10):
            f = floor_quality(b, con, target)
            bf = bootstrap_floor(blocks, con, target, a.boot, rng)
            lo, hi = ci(bf)
            out.append("  quality floor for <= %.0f%% loss: %.1f dB  (95%% %.1f to %.1f)"
                       % (target * 100, f, lo, hi))
            if target == a.target:
                report["floor_%s" % ("brc4" if brc4_only else "all")] = dict(
                    target=target, floor=f, lo=lo, hi=hi)
        report["coef_%s" % ("brc4" if brc4_only else "all")] = list(b)
        if not brc4_only:
            report["observed"] = observed(tiles)
            report["contrasts"] = [float(c) for c in con]

    # does polarization add anything once quality and contrast are in?
    blocks = pack(tiles, False, extra=True)
    X = np.vstack([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    b = fit(X, y)
    bc = bootstrap_coefs(blocks, a.boot, rng)
    out.append("\n=== polarization, added to the same model ===")
    out.append("  cross-pol vs co-pol: odds x%.2f  (95%% %.2f to %.2f)"
               % tuple([np.exp(b[3])] + list(np.exp(np.array(ci(bc[:, 3]))))))
    out.append("  V vs H transmit:     odds x%.2f  (95%% %.2f to %.2f)"
               % tuple([np.exp(b[4])] + list(np.exp(np.array(ci(bc[:, 4]))))))

    # one floor per site, to show how much the floor moves between scenes
    out.append("\n=== quality floor for <= %.0f%% loss, one site at a time ===" % (a.target * 100))
    per_site = {}
    for site in sorted({t["site"] for t in tiles}):
        mine = [t for t in tiles if t["site"] == site]
        bl = pack(mine, False)
        X = np.vstack([q[0] for q in bl])
        y = np.concatenate([q[1] for q in bl])
        con = population(mine)
        f = floor_quality(fit(X, y), con, a.target)
        per_site[site] = f
        out.append("  site %s: %d vessels, floor %s"
                   % (site, sum(len(t["rows"]) for t in mine),
                      "%.1f dB" % f if np.isfinite(f) else "not crossed in 0 to 60 dB"))
    report["per_site"] = per_site

    text = "\n".join(out) + "\n"
    print(text)
    os.makedirs(RESULTS, exist_ok=True)
    open(os.path.join(RESULTS, "regress_interior.txt"), "w").write(text)
    json.dump(report, open(os.path.join(RESULTS, "regress_interior.json"), "w"), indent=1)
    print("wrote %s/regress_interior.txt" % RESULTS)


if __name__ == "__main__":
    main()
