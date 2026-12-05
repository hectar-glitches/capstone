"""Figure: vessel detection loss against the compression quality actually measured.

Points are measured loss, pooled into quality bins and split by ship contrast.
Curves are the fitted model from regress.py. The vertical band is the quality a
setting must reach to hold loss at or below 5%, with its bootstrap interval.

Usage:  python plot_loss.py [--out data/results/loss_vs_quality.png]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import regress

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = {"all": "#2a78d6", "faint": "#eb6834", "brighter": "#1baf7a"}
EDGES = [0, 5, 8, 11, 14, 17, 20, 26, 60]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def binned(tiles, pick):
    """Measured loss per quality bin for the vessels pick() accepts."""
    q, lost = [], []
    for t in tiles:
        for r in t["rows"]:
            if not pick(float(r["contrast_db"])):
                continue
            for st in regress.SETTINGS:
                if st not in t["q"] or not np.isfinite(t["q"][st][0]):
                    continue
                if r.get(st) not in ("0", "1"):
                    continue
                q.append(t["q"][st][0])
                lost.append(r[st] == "0")
    q, lost = np.array(q), np.array(lost)
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (q >= lo) & (q < hi)
        if m.sum() < 25:
            continue
        k, n = int(lost[m].sum()), int(m.sum())
        clo, chi = wilson(k, n)
        out.append((float(q[m].mean()), k / n, clo, chi, n))
    return np.array(out)


def curve(b, contrasts, xs):
    return np.array([regress.predicted_loss(b, x, contrasts) for x in xs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/results/loss_vs_quality.png")
    a = ap.parse_args()

    tiles, _ = regress.load()
    rep = json.load(open(os.path.join(regress.RESULTS, "regress.json")))
    b = np.array(rep["coef_all"])
    con = regress.population(tiles)
    floor, flo, fhi = rep["floor_all"]["floor"], rep["floor_all"]["lo"], rep["floor_all"]["hi"]

    groups = [
        ("all", "all vessels", lambda c: True, con),
        ("faint", "faint (contrast < 16 dB)", lambda c: c < 16, con[con < 16]),
        ("brighter", "brighter (\u2265 16 dB)", lambda c: c >= 16, con[con >= 16]),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.axvspan(flo, fhi, color=SERIES["all"], alpha=0.07, lw=0, zorder=0)
    ax.axvline(floor, color=SERIES["all"], lw=1.4, ls=(0, (5, 3)), zorder=1)
    ax.axhline(5, color=MUTED, lw=1.2, ls=(0, (2, 3)), zorder=1)

    xs = np.linspace(2, 40, 300)
    for key, label, pick, pop in groups:
        c = SERIES[key]
        ax.plot(xs, 100 * curve(b, pop, xs), color=c, lw=2, zorder=3, label=label)
        pts = binned(tiles, pick)
        if len(pts) == 0:
            continue
        ax.errorbar(pts[:, 0], 100 * pts[:, 1],
                    yerr=[100 * (pts[:, 1] - pts[:, 2]), 100 * (pts[:, 3] - pts[:, 1])],
                    fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.2, capsize=0,
                    markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=4, alpha=0.95)

    ax.set_xlim(2, 40)
    ax.set_ylim(-2, 80)
    ax.set_xlabel("quality measured on the tile (dB)", color=INK2, fontsize=10)
    ax.set_ylabel("reference vessels lost (%)", color=INK2, fontsize=10)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)

    ax.annotate("5% loss", xy=(39.5, 5), xytext=(39.5, 8.0), ha="right",
                color=MUTED, fontsize=9)
    ax.annotate("%.1f dB needed\nto hold 5%%" % floor, xy=(floor, 46),
                xytext=(floor + 1.4, 50), color=SERIES["all"], fontsize=9.5,
                ha="left", va="center")

    # today's lowest setting already straddles the floor: show its measured spread
    lo_q = min(t["q"]["BRC0"][0] for t in tiles if "BRC0" in t["q"])
    hi_q = max(t["q"]["BRC0"][0] for t in tiles if "BRC0" in t["q"])
    ax.annotate("", xy=(lo_q, 70), xytext=(hi_q, 70),
                arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3",
                                color=INK2, lw=1))
    ax.annotate("today's lowest setting\nmeasures %.0f to %.0f dB" % (lo_q, hi_q),
                xy=(lo_q - 0.8, 70), color=INK2, fontsize=9, ha="right", va="center")

    # direct labels where the curves are furthest apart, so identity is never colour alone
    for key, y in (("faint", 57.0), ("all", 39.0), ("brighter", 24.0)):
        ax.annotate(key, xy=(2.4, y), color=SERIES[key], fontsize=9.5,
                    ha="left", va="bottom", fontweight="medium")

    leg = ax.legend(loc="upper right", frameon=False, fontsize=9.5,
                    labelcolor=INK2, handlelength=1.8, borderpad=0.2)
    leg.set_zorder(5)
    ax.set_title("Lower compression quality costs vessel detections",
                 color=INK, fontsize=12, loc="left", pad=12)

    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, facecolor=SURFACE)
    print("wrote", a.out)
    for key, label, pick, pop in groups:
        pts = binned(tiles, pick)
        print("  %-26s %d bins, %d tests" % (label, len(pts), int(pts[:, 4].sum())))


if __name__ == "__main__":
    main()
