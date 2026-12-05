"""Figure: share of reference vessels lost at BRC 0, by vessel contrast."""
import json, glob, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
con, lost = [], []
for f in sorted(glob.glob("data/clean/*_ladder.json")):
    d = json.load(open(f))
    c = np.array([x[2] for x in d["ref"]], float)
    l = 1 - np.array(d["BRC0"]["found"], float)
    ok = np.isfinite(c); con += list(c[ok]); lost += list(l[ok])
con, lost = np.array(con), np.array(lost)
edges = [-99, 15, 16, 17, 19, 22, 99]
labels = ["below 15", "15 to 16", "16 to 17", "17 to 19", "19 to 22", "22 and up"]
n = []; k = []
for a, b in zip(edges[:-1], edges[1:]):
    m = (con >= a) & (con < b); n.append(int(m.sum())); k.append(int(lost[m].sum()))
n, k = np.array(n), np.array(k); pct = 100 * k / n
print(list(zip(labels, n, k, np.round(pct, 1))), "total", n.sum(), k.sum())
fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=300)
x = np.arange(len(labels))
ax.bar(x, pct, width=0.66, color="#4a4a4a")
for i in range(len(x)):
    ax.text(x[i], pct[i] + 0.6, "%.1f%%\n%d of %d" % (pct[i], k[i], n[i]), ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_xlabel("vessel contrast over local sea (dB)", fontsize=8.5)
ax.set_ylabel("vessels lost at BRC 0 (%)", fontsize=8.5)
ax.set_ylim(0, max(pct) * 1.32); ax.tick_params(axis="y", labelsize=7.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig("data/results/fig_contrast." + ext, dpi=300, bbox_inches="tight")
