#!/usr/bin/env python3
"""Rebuild the whole corpus with the zero-padded (linear) range compression.

The old range_compress used a circular FFT, which wrapped the first ~2,400
samples of every echo line into the last ~2,400 output columns. That inflated
reference vessel counts by roughly half (EE95 tile 1: 197 against 97 clean) and
contaminated every tile. focus.py is fixed; this rebuilds the measurements.

For each tile already measured, the original line0 and col0 are read back from
its saved _params.json, so the SAME patches of ocean are re-cut rather than
re-picked. Autofocus is re-run per tile, because the wrap also biased the
Doppler centroid estimate (-15 to +52 Hz on EE95 tile 1).

Output goes to data/clean/, leaving the old data/uncompressed results intact for
comparison. Resumable: a tile whose data/clean/<tile>_real.csv exists is skipped,
so an interrupted run costs at most one tile. Each tile's raw and focused arrays
are deleted once its ladder is done, and each scene is deleted once its tiles are,
so peak disk is about one scene (4.6 GB) plus one tile pair (540 MB).

Needs the environment that has sentinel1decoder and scipy, and AWS credentials
for the Copernicus endpoint in this shell:

    ~/s1dec_env/bin/python reprocess.py                 # everything still to do
    ~/s1dec_env/bin/python reprocess.py --sites F846    # one site
    ~/s1dec_env/bin/python reprocess.py --keep-scenes   # don't delete the .dat files
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

import focus as F
import run_sites as RS

DATA = "data/uncompressed"
CLEAN = "data/clean"
RESULTS = "data/results"
POL = re.compile(r"_(hh|hv|vv|vh)(?:_|$)")


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    open(os.path.join(RESULTS, "reprocess.log"), "a").write(line + "\n")


def plan():
    """Every tile that was measured before: its site, polarization and cut position."""
    out = []
    for fn in sorted(glob.glob(os.path.join(DATA, "*_params.json"))):
        tile = os.path.basename(fn)[:-12]
        if tile.endswith("p") or "p_" in tile:            # the EE95p_* clean tiles
            continue
        if not os.path.exists(os.path.join(DATA, tile + "_real.csv")):
            continue                                       # skipped or land tile
        m = POL.search(tile)
        if not m:
            continue
        p = json.load(open(fn))
        if "line0" not in p or "col0" not in p:
            log("  skipping %s: no line0/col0 saved" % tile)
            continue
        site = "5361" if tile.startswith("tile") else tile.split("_")[0]
        out.append(dict(tile=tile, site=site, pol=m.group(1),
                        line0=int(p["line0"]), col0=int(p["col0"])))
    return out


def products():
    """site id -> the product path in the release, from the cached listing."""
    out = {}
    for line in open(os.path.join(DATA, "products.txt")):
        line = line.strip()
        if line:
            out[line.split("_")[-1].replace(".SAFE", "")] = line
    return out


def scene_file(site, pol):
    d = os.path.join(DATA, site)
    hits = [f for f in glob.glob(os.path.join(d, "*.dat"))
            if ("-%s-" % pol) in os.path.basename(f)
            and not f.endswith(("-annot.dat", "-index.dat"))]
    return hits[0] if hits else None


def do_tile(t, dat):
    pre = os.path.join(CLEAN, t["tile"])
    log("  TILE %s  line0=%d col0=%d" % (t["tile"], t["line0"], t["col0"]))
    raw, p = F.read_tile(dat, t["line0"], 4096, t["col0"], 8192)
    img, info = F.focus(raw, p, col0=t["col0"])            # fresh autofocus
    np.save(pre + "_raw.npy", raw)
    np.save(pre + "_img.npy", img)
    json.dump(dict(p, **info, line0=t["line0"], col0=t["col0"]),
              open(pre + "_params.json", "w"))
    del raw, img
    r = subprocess.run([sys.executable, "ladder_resume.py", pre, "--max", "8"])
    for suffix in ("_raw.npy", "_img.npy"):
        if os.path.exists(pre + suffix):
            os.remove(pre + suffix)                        # keep only the measurements
    return r.returncode == 0 and os.path.exists(pre + "_real.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", help="comma-separated site ids, default all")
    ap.add_argument("--keep-scenes", action="store_true", help="don't delete downloaded .dat files")
    a = ap.parse_args()

    os.makedirs(CLEAN, exist_ok=True)
    tiles = plan()
    if a.sites:
        want = [s.strip() for s in a.sites.split(",")]
        tiles = [t for t in tiles if t["site"] in want]
    todo = [t for t in tiles if not os.path.exists(os.path.join(CLEAN, t["tile"] + "_real.csv"))]
    done = len(tiles) - len(todo)
    log("%d tiles in the corpus, %d already rebuilt, %d to do" % (len(tiles), done, len(todo)))
    if not todo:
        log("nothing to do; run fit_clean.py")
        return

    prods = products()
    for site in sorted({t["site"] for t in todo}):
        mine = [t for t in todo if t["site"] == site]
        log("SITE %s: %d tiles (%s)" % (site, len(mine), ", ".join(t["tile"] for t in mine)))
        if site not in prods:
            log("  no product for %s in products.txt, skipping" % site)
            continue
        fetched = []
        for pol in sorted({t["pol"] for t in mine}):
            if scene_file(site, pol) is None:
                log("  fetching %s %s" % (site, pol))
                RS.fetch(prods[site], pol, os.path.join(DATA, site))
                fetched.append(pol)
        for t in mine:
            dat = scene_file(site, t["pol"])
            if dat is None:
                log("  no %s file for %s, skipping tile" % (t["pol"], t["tile"]))
                continue
            try:
                ok = do_tile(t, dat)
                log("  %s %s" % (t["tile"], "done" if ok else "FAILED"))
            except Exception as e:
                log("  %s raised %s: %s" % (t["tile"], type(e).__name__, e))
        if fetched and not a.keep_scenes:
            d = os.path.join(DATA, site)
            log("  deleting %s to free space" % d)
            shutil.rmtree(d, ignore_errors=True)
    log("done; run fit_clean.py")


if __name__ == "__main__":
    main()
