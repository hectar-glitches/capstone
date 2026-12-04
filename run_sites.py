#!/usr/bin/env python3
"""
Run the real-data vessel test on more sites, unattended, then pool everything.

For each candidate stripmap product in ESA's uncompressed release it:
  1. downloads the co-polarization data (HH or VV) and makes a coarse overview,
  2. picks sea tiles with many bright specks (skips the product if none),
  3. focuses each tile and runs real_test.py (skips tiles with fewer than 15 vessels),
  4. for tiles that pass, downloads the cross-polarization data (HV or VH) and
     repeats the test on the same tiles with the same focus settings,
  5. deletes the downloaded data and tile arrays, keeping the result files.
It can be stopped and restarted. Steps with finished results are skipped.

Run with the Python that has sentinel1decoder and scipy, from the capstone folder:
    ~/s1dec_env/bin/python run_sites.py
    ~/s1dec_env/bin/python run_sites.py --summary     # only pool the results already saved
"""
import argparse
import csv
import glob
import os
import math
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np

B = "s3://eodata/Sentinel-1/SAR/S1CD_Uncompressed"
E = "https://eodata.dataspace.copernicus.eu"
DATA = "data/uncompressed"
SCREEN_ONLY = False
SMOOTH_DB = 2.2          # a window this smooth in dB is sea; land ridges are rougher
RESULTS = "data/results"
PROD = re.compile(r"^S1[CD]_S[1-6]_RAW__0S([DS])([HV])_(\d{8})T\d{6}_")
ALREADY = ("_5361.SAFE", "_AF1E.SAFE")
SETTINGS = ["BRC4", "BRC3", "BRC2", "BRC1", "BRC0", "BRC0 x1.5", "BRC0 x2", "BRC0 x3"]
SQNR = [23.5, 19.9, 17.4, 14.9, 13.4, 10.0, 7.5, 3.9]
BITS = [8.53, 7.32, 6.54, 5.72, 5.28, 4.66, 4.34, 4.10]
MIN_FREE_GIB = 6.0
MIN_TILE_GIB = 0.8       # one tile needs two 268 MB arrays plus room to spare


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "run_sites.log"), "a") as fh:
        fh.write(line + "\n")


def sh(cmd, save=None):
    log("RUN " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    for line in p.stdout:
        print(line, end="", flush=True)
        out.append(line)
    p.wait()
    if save:
        open(save, "w").write("".join(out))
    return p.returncode


def free_gib():
    return shutil.disk_usage(DATA).free / 2 ** 30


# ------------------------------------------------------------------ products

def aws_ls(path):
    r = subprocess.run(["aws", "s3", "ls", "--endpoint-url", E, path], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"aws could not list {path}. Check your S3 keys in this terminal.\n{r.stderr.strip()}")
    return [l.split()[-1] for l in r.stdout.splitlines() if l.strip().startswith("PRE")]


def list_products():
    cache = os.path.join(DATA, "products.txt")
    if os.path.exists(cache):
        cached = [l.strip() for l in open(cache) if l.strip()]
        if cached:
            return cached
    prods = []
    for y in aws_ls(B + "/"):
        for m in aws_ls(f"{B}/{y}"):
            for d in aws_ls(f"{B}/{y}{m}"):
                for p in aws_ls(f"{B}/{y}{m}{d}"):
                    prods.append(f"{y}{m}{d}{p}".rstrip("/"))
    if not prods:
        sys.exit("the S3 listing came back empty, so nothing was saved. Check your S3 keys and try again.")
    open(cache, "w").write("\n".join(prods) + "\n")
    return prods


def candidates(products, seed=1):
    out = [p for p in products if PROD.match(p.split("/")[-1]) and not p.endswith(ALREADY)]
    random.Random(seed).shuffle(out)
    return sorted(out, key=lambda p: 0 if PROD.match(p.split("/")[-1]).group(1) == "D" else 1)


def site_id(name):
    return name.replace(".SAFE", "").split("_")[-1]


def pols(name):
    m = PROD.match(name)
    co = "hh" if m.group(2) == "H" else "vv"
    cross = ("hv" if co == "hh" else "vh") if m.group(1) == "D" else None
    return co, cross


def data_file(name, pol):
    p = name.replace(".SAFE", "").split("_")
    return f"{p[0].lower()}-{p[1].lower()}-raw-s-{pol}-{p[5].lower()}-{p[6].lower()}-{p[7]}-{p[8].lower()}.dat"


def footprint(path):
    """Centre and corners of a product's footprint, read from its 17 KB manifest."""
    r = subprocess.run(["aws", "s3", "cp", "--endpoint-url", E, f"{B}/{path}/manifest.safe", "-"],
                       capture_output=True, text=True)
    m = re.search(r"<coordinates[^>]*>([^<]+)</coordinates>", r.stdout) if r.returncode == 0 else None
    if not m:
        return None
    pts = [tuple(float(v) for v in q.split(",")) for q in m.group(1).split()][:4]
    lat = sum(a for a, b in pts) / len(pts)
    lon = sum(b for a, b in pts) / len(pts)
    return round(lat, 2), round(lon, 2), pts


def footprints(paths):
    """Where each product is. Cached, because every lookup costs one tiny download."""
    cache = os.path.join(DATA, "footprints.txt")
    known = {}
    if os.path.exists(cache):
        for line in open(cache):
            k, la, lo = line.split()[:3]
            known[k] = (float(la), float(lo))
    for path in paths:
        if path in known:
            continue
        f = footprint(path)
        if f:
            known[path] = (f[0], f[1])
            with open(cache, "a") as fh:
                fh.write(f"{path} {f[0]} {f[1]}\n")
        log(f"  {site_id(path.split('/')[-1])}  {known.get(path, ('?', '?'))}")
    return known


def fetch(path, pol, dest):
    os.makedirs(dest, exist_ok=True)
    return sh(["aws", "s3", "sync", "--endpoint-url", E, "--exclude", "*", "--include", f"*-{pol}-*",
               f"{B}/{path}/", dest + "/"])


def km_apart(a, b):
    p = math.pi / 180
    c = (math.sin(a[0] * p) * math.sin(b[0] * p)
         + math.cos(a[0] * p) * math.cos(b[0] * p) * math.cos((b[1] - a[1]) * p))
    return 6371 * math.acos(max(-1.0, min(1.0, c)))


# --------------------------------------------------------------------- tiles

def sea_spread(ov, tiles=None):
    """Smoothness in dB of the chosen tiles, or of the smoothest window if none are given."""
    L = 10 * np.log10(ov.astype(np.float64) + 1e-9)
    if tiles:
        return [round(L[l // 64:l // 64 + 64, c // 8:c // 8 + 1024].std(), 2) for l, c, _ in tiles]
    w = [L[r:r + 64, c:c + 1024].std() for r in range(0, L.shape[0] - 63, 32)
         for c in range(0, L.shape[1] - 1023, 64)]
    return [round(min(w), 2)] if w else []


def pick_tiles(ov, n=3, min_specks=50):
    """Sea tiles (4096 lines x 8192 samples) with the most bright specks in the overview."""
    TR, TC = 64, 1024
    a = ov.astype(np.float64)

    def box_mean(x, h, w):
        p = np.pad(x, ((h // 2 + 1, h // 2), (w // 2 + 1, w // 2)), mode="edge")
        c = p.cumsum(0).cumsum(1)
        return (c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]) / (h * w)

    bg = np.maximum(box_mean(np.minimum(a, 3 * np.median(a)), 9, 15), 1e-6)
    sea = bg < 2.0 * np.median(bg)       # within about 3 dB of the typical background
    spk = (a / bg > 2.2) & sea
    logdb = 10 * np.log10(a + 1e-9)       # sea is smooth in dB (spread about 1 to 2), land is not (3 or more)
    cands = []
    for r0 in range(0, a.shape[0] - TR + 1, 8):
        for c0 in range(0, a.shape[1] - TC + 1, 32):
            w = (slice(r0, r0 + TR), slice(c0, c0 + TC))
            if sea[w].mean() > 0.9 and logdb[w].std() < SMOOTH_DB:
                cands.append((int(spk[w].sum()), r0, c0))
    cands.sort(reverse=True)
    picks = []
    for s, r0, c0 in cands:
        if s < min_specks or len(picks) == n:
            break
        if all(max(0, TR - abs(r0 - p[1])) * max(0, TC - abs(c0 - p[2])) / (TR * TC) < 0.1 for p in picks):
            picks.append((s, r0, c0))
    return [(r0 * 64, c0 * 8, s) for s, r0, c0 in picks]


def drop_arrays(prefix):
    for suf in ("_raw.npy", "_img.npy"):
        if os.path.exists(prefix + suf):
            os.remove(prefix + suf)


def run_tile(dat, prefix, line0, col0, like=None, min_vessels=15):
    if tile_state(prefix) != "todo":
        return tile_state(prefix) == "done"
    cmd = [sys.executable, "focus.py", dat, "--line0", str(line0), "--lines", "4096", "--col0", str(col0),
           "--cols", "8192", "--out", prefix]
    if like:
        cmd += ["--like", like]
    if sh(cmd) != 0:
        drop_arrays(prefix)          # a part-written array is worse than none
        return False
    rc = sh([sys.executable, "real_test.py", prefix, "--trials", "2", "--min-vessels", str(min_vessels),
                 "--max-vessels", "300"],
            save=os.path.join(RESULTS, "real_" + os.path.basename(prefix) + ".txt"))
    if rc != 0:
        return False                      # a crash, so keep the arrays and let a rerun try again
    drop_arrays(prefix)
    if not os.path.exists(prefix + "_real.csv"):
        open(prefix + "_skip.txt", "w").write("too few vessels or a failed run\n")
        return False
    return True


def tile_state(prefix):
    if os.path.exists(prefix + "_real.csv"):
        return "done"
    if os.path.exists(prefix + "_skip.txt"):
        return "skip"
    return "todo"


def process_site(path):
    name = path.split("/")[-1]
    sid, (co, cross) = site_id(name), pols(name)
    d = os.path.join(DATA, sid)
    log(f"SITE {sid}: {name}  co-pol {co}, cross-pol {cross}")
    ov = os.path.join(DATA, f"{sid}_overview.npy")
    try:
        co_pref = lambda k: os.path.join(DATA, f"{sid}_{co}_{k}")
        # the overview needs the co-pol file, and so does any co-pol tile still to do
        known = pick_tiles(np.load(ov)) if os.path.exists(ov) else None
        need_co = known is None or any(tile_state(co_pref(k)) == "todo" for k in range(1, len(known) + 1))
        dat = os.path.join(d, data_file(name, co))
        if need_co:
            if fetch(path, co, d) != 0 or not os.path.exists(dat):
                log("  download failed, moving on")
                return False
            if not os.path.exists(ov):
                sh([sys.executable, "focus.py", dat, "--overview", ov])
        if not os.path.exists(ov):
            log("  no overview, moving on")
            return False
        ovd = np.load(ov)
        tiles = pick_tiles(ovd)
        log(f"  tiles with many specks (line0, col0, specks): {tiles}")
        log(f"  smoothness of those tiles {sea_spread(ovd, tiles)} dB, smoothest in the scene {sea_spread(ovd)} dB")
        if not tiles:
            log("  no sea tiles, moving on")
            return False
        if SCREEN_ONLY:
            log("  screening only, stopping before the slow part")
            return bool(tiles)
        good = []
        for k, (l0, c0, s) in enumerate(tiles, 1):
            run_tile(dat, co_pref(k), l0, c0)
            if tile_state(co_pref(k)) == "done":
                good.append((k, l0, c0))
            elif free_gib() < MIN_TILE_GIB:
                log(f"  only {free_gib():.1f} GiB free, not enough to build a tile. Stopping this site.")
                break
        log(f"  tiles with enough vessels: {len(good)}")
        if cross and any(tile_state(os.path.join(DATA, f"{sid}_{cross}_{k}")) == "todo" for k, _, _ in good):
            shutil.rmtree(d, ignore_errors=True)         # free the co-pol file before the cross-pol download
            xdat = os.path.join(d, data_file(name, cross))
            if fetch(path, cross, d) != 0 or not os.path.exists(xdat):
                log("  cross-pol download failed, keeping the co-pol results")
            else:
                for k, l0, c0 in good:
                    run_tile(xdat, os.path.join(DATA, f"{sid}_{cross}_{k}"), l0, c0,
                             like=co_pref(k), min_vessels=5)
        return bool(good)
    finally:
        shutil.rmtree(d, ignore_errors=True)       # the downloaded product, results are kept


# ------------------------------------------------------------------- results

def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def tile_quality(tile):
    """Measured quality and bits per setting, read back from the saved run log."""
    fn = os.path.join(RESULTS, f"real_{tile}.txt")
    out = {}
    if os.path.exists(fn):
        for line in open(fn):
            g = re.match(r"\s*(BRC\S*(?: x[\d.]+)?)\s+(inf|[\d.]+)\s+([\d.]+)\s+([\d.]+)%", line)
            if g:
                q = float("inf") if g.group(2) == "inf" else float(g.group(2))
                out[g.group(1)] = (q, float(g.group(3)))
    return out


def load_tiles():
    """Every finished tile as (site, pol, rows, measured quality per setting)."""
    out = []
    for fn in sorted(glob.glob(os.path.join(DATA, "*_real.csv"))):
        tile = os.path.basename(fn)[:-9]
        m = re.search(r"_(hh|hv|vv|vh)(?:_|$)", tile)
        if not m:
            continue
        site = "5361" if tile.startswith("tile") else tile.split("_")[0]
        out.append((site, m.group(1), list(csv.DictReader(open(fn))), tile_quality(tile)))
    return out


def summary():
    tiles = load_tiles()
    lines = []
    for pol in sorted({t[1] for t in tiles}):
        mine = [t for t in tiles if t[1] == pol]
        rows = [r for t in mine for r in t[2]]
        con = np.array([float(r["contrast_db"]) for r in rows])
        sites = sorted({t[0] for t in mine})
        lines.append(f"\n{pol.upper()}: {len(rows)} vessels from sites {', '.join(sites)}; "
                     f"median contrast {np.median(con):.1f} dB")
        for label, mask in (("all vessels", np.ones(len(rows), bool)),
                            ("faint (contrast < 16 dB)", con < 16), ("brighter (>= 16 dB)", con >= 16)):
            nn = int(mask.sum())
            lines.append(f"  {label}: n = {nn}")
            if nn == 0:
                continue
            lines.append("    setting     quality  bits   lost   95% interval")
            for st in SETTINGS:
                lost = sum(1 for r, mk in zip(rows, mask) if mk and r.get(st) == "0")
                qs = [t[3][st][0] for t in mine if st in t[3] and np.isfinite(t[3][st][0])]
                bs = [t[3][st][1] for t in mine if st in t[3]]
                q = f"{np.median(qs):5.1f}" if qs else "  inf"
                b = f"{np.median(bs):5.2f}" if bs else "    -"
                lo, hi = wilson(lost, nn)
                lines.append(f"    {st:10s} {q} dB {b}  {lost / nn:6.1%}  {lo:5.1%} to {hi:5.1%}")
    text = "\n".join(lines) + "\n\nQuality and bits are measured on these tiles, not the nominal setting.\n"
    print(text)
    os.makedirs(RESULTS, exist_ok=True)
    open(os.path.join(RESULTS, "summary.txt"), "w").write(text)


def compare():
    """Co-polarization against cross-polarization at matched measured quality, within each scene."""
    tiles = load_tiles()
    pairs = []
    for site in sorted({t[0] for t in tiles}):
        pols = {t[1] for t in tiles if t[0] == site}
        for co, cr in (("hh", "hv"), ("vv", "vh")):
            if co in pols and cr in pols:
                pairs.append((site, co, cr))
    bands = [(3, 6), (6, 9), (9, 13), (13, 17), (17, 23), (23, 45)]
    lines = ["Share of vessels lost at matched measured quality, within each scene",
             "(a scene's two channels see the same ships, sea and wind, so only the channel differs)", ""]
    lines.append(f"{'band':13s}" + "".join(f"{s + ' ' + a.upper() + '/' + b.upper():>20s}" for s, a, b in pairs))
    for lo, hi in bands:
        row = f"{lo:2d} to {hi:2d} dB  "
        for site, co, cr in pairs:
            cell = []
            for pol in (co, cr):
                n = k = 0
                for t in tiles:
                    if t[0] != site or t[1] != pol:
                        continue
                    for st in SETTINGS:
                        if st in t[3] and lo <= t[3][st][0] < hi:
                            n += len(t[2]); k += sum(1 for r in t[2] if r.get(st) == "0")
                cell.append(f"{k / n * 100:.0f}%" if n else "-")
            row += f"{cell[0] + ' / ' + cell[1]:>20s}"
        lines.append(row)
    lines += ["", "Median vessel contrast over the sea, and bits used at the lowest standard code"]
    for site, co, cr in pairs:
        bit = []
        for pol in (co, cr):
            mine = [t for t in tiles if t[0] == site and t[1] == pol]
            c = np.median([float(r["contrast_db"]) for t in mine for r in t[2]])
            b = np.median([t[3]["BRC0"][1] for t in mine if "BRC0" in t[3]])
            bit.append(f"{pol.upper()} {c:.1f} dB, {b:.2f} bits")
        lines.append(f"  {site}: " + "   ".join(bit))
    text = "\n".join(lines)
    print(text)
    os.makedirs(RESULTS, exist_ok=True)
    open(os.path.join(RESULTS, "compare.txt"), "w").write(text + "\n")


def main():
    global SCREEN_ONLY, SMOOTH_DB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-sites", type=int, default=2, help="stop after this many products give usable tiles")
    ap.add_argument("--max-screen", type=int, default=8, help="give up after screening this many products")
    ap.add_argument("--min-free", type=float, default=MIN_FREE_GIB,
                    help="GiB of free disk needed before starting a product (one product peaks near 3 GiB)")
    ap.add_argument("--summary", action="store_true", help="only pool the saved results")
    ap.add_argument("--compare", action="store_true", help="co-pol against cross-pol at matched quality, then stop")
    ap.add_argument("--dry-run", action="store_true", help="list the products that would be screened and stop")
    ap.add_argument("--where", action="store_true", help="print where each product is, from its manifest, and stop")
    ap.add_argument("--screen", action="store_true", help="stop after the overview and tile pick, before any focusing")
    ap.add_argument("--only", help="comma-separated site ids to use, such as D294,5E7D")
    ap.add_argument("--smooth-db", type=float, default=SMOOTH_DB, help="how smooth a window must be to count as sea")
    ap.add_argument("--apart-km", type=float, default=200.0, help="keep chosen sites at least this far apart")
    args = ap.parse_args()
    if args.compare:
        return compare()
    if args.summary:
        return summary()

    for fn in glob.glob(os.path.join(DATA, "*_real.csv")):       # finished tiles no longer need their arrays
        drop_arrays(fn[:-9])
    SCREEN_ONLY, SMOOTH_DB = args.screen, args.smooth_db
    prods = candidates(list_products())
    if args.only:
        want = {w.strip().upper() for w in args.only.split(",")}
        prods = [p for p in prods if site_id(p.split("/")[-1]).upper() in want]
    if args.where:
        log(f"looking up {len(prods)} footprints")
        footprints(prods)
        return
    log(f"{len(prods)} stripmap products to choose from, free space {free_gib():.1f} GiB")
    if args.dry_run:
        for p in prods[:args.max_screen]:
            print("  would screen", p)
        return
    log(f"looking up {len(prods)} footprints (one tiny file each)")
    pos = footprints(prods)
    used = screened = 0
    taken = []
    for path in prods:
        if (used >= args.max_sites and not args.screen) or screened >= args.max_screen:
            break
        if free_gib() < args.min_free:
            log(f"only {free_gib():.1f} GiB free, need {args.min_free}. Free some space or lower --min-free.")
            break
        here = pos.get(path)
        if here and any(km_apart(here, t) < args.apart_km for t in taken):
            log(f"  {site_id(path.split('/')[-1])} is close to a site already screened, skipping it")
            continue
        if here:
            taken.append(here)
        screened += 1
        try:
            used += bool(process_site(path))
        except Exception as e:      # keep going with the next product
            log(f"  failed: {e}")
    log(f"done: screened {screened}, usable {used}")
    summary()


if __name__ == "__main__":
    main()
