"""Is the between-scene spread in required quality really about the scene, or just
about how faint each scene's vessels are?

Three ways of computing each site's required quality for 5% loss:
  own      per-site coefficients, averaged over that site's own vessel contrasts
           (what regress.py reports)
  common   per-site coefficients, averaged over the pooled contrast population
           (removes the contrast-distribution difference, keeps the response difference)
  pooled   one set of coefficients for all sites, averaged over each site's own contrasts
           (removes the response difference, keeps the contrast distribution)

If the spread collapses under `common`, the scene claim is really a contrast claim.
If it collapses under `pooled`, the scenes differ in how they respond, not in their vessels.
"""
import numpy as np
import regress as R

tiles, dropped = R.load()
tiles = [t for t in tiles if not t["tile"].startswith("EE95p")]   # clean-focus tile is a different processor
print("%d tiles, %d vessels" % (len(tiles), sum(len(t["rows"]) for t in tiles)))
for tile, n in dropped:
    print("  dropped %s (%d vessels): no saved quality" % (tile, n))

pooled_con = R.population(tiles)
Xall = np.vstack([b[0] for b in R.pack(tiles, False)])
yall = np.concatenate([b[1] for b in R.pack(tiles, False)])
b_pooled = R.fit(Xall, yall)
print("pooled contrast population: n = %d, median %.1f dB\n" % (len(pooled_con), np.median(pooled_con)))

def req(group, coefs, con):
    return R.floor_quality(coefs, con, 0.05)

def table(label, groups):
    rows = []
    print("%-8s %7s %8s  %8s %8s %8s" % (label, "vessels", "med con", "own", "common", "pooled"))
    for name, mine in groups:
        bl = R.pack(mine, False)
        X = np.vstack([q[0] for q in bl]); y = np.concatenate([q[1] for q in bl])
        b = R.fit(X, y)
        con = R.population(mine)
        own, common, pool = req(name, b, con), req(name, b, pooled_con), req(name, b_pooled, con)
        rows.append((own, common, pool))
        f = lambda v: ("%.1f" % v) if np.isfinite(v) else "  --"
        print("%-8s %7d %8.1f  %8s %8s %8s"
              % (name, sum(len(t["rows"]) for t in mine), np.median(con), f(own), f(common), f(pool)))
    a = np.array(rows, float)
    print("%-8s %7s %8s  %8s %8s %8s" % ("spread", "", "", *["%.1f" % (np.nanmax(a[:, k]) - np.nanmin(a[:, k])) for k in range(3)]))
    print()

sites = sorted({t["site"] for t in tiles})
table("site", [(s, [t for t in tiles if t["site"] == s]) for s in sites])

big = [t for t in tiles if len(t["rows"]) >= 40]
table("tile", [(t["tile"], [t]) for t in big])
