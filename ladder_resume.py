"""Resumable eight-setting ladder: one setting per invocation, state in JSON.

The cloud container recycles every ~40 minutes, which kills a 45-minute run.
This saves the reference vessel list and each finished setting to disk, so a
restart costs one setting. Drops real_test's noise shortcut, because the bridge
measures that comparison better.
usage: python3 ladder_resume.py data/uncompressed/EE95p_hv_1 [--max 2]
"""
import argparse, csv, json, os, time
import numpy as np
import focus as F
from real_test import SETTINGS, compress

ap = argparse.ArgumentParser()
ap.add_argument("prefix"); ap.add_argument("--max", type=int, default=2)
a = ap.parse_args()
state_fn = a.prefix + "_ladder.json"
state = json.load(open(state_fn)) if os.path.exists(state_fn) else {}

p = json.load(open(a.prefix + "_params.json"))
ref_img = np.load(a.prefix + "_img.npy")
det = lambda img: objects(np.abs(img), 6, 12, 13.0, 12, 2)
from noise_test import objects, match, contrast_db

if "ref" not in state:
    t = time.time()
    ref = det(ref_img)
    con = [contrast_db(ref_img, o["row"], o["col"], 3, 6, 12) for o in ref]
    state["ref"] = [[float(o["row"]), float(o["col"]), float(c)] for o, c in zip(ref, con)]
    json.dump(state, open(state_fn, "w"))
    print("reference: %d vessels, median contrast %.1f dB (%.0f s)"
          % (len(ref), np.nanmedian(con), time.time() - t), flush=True)
ref = [dict(row=r, col=c) for r, c, _ in state["ref"]]
con = np.array([x[2] for x in state["ref"]])
print("%s: %d reference vessels, %d of 8 settings done" % (a.prefix, len(ref), len(state) - 1), flush=True)

raw = np.load(a.prefix + "_raw.npy")
done = 0
for name, brc, scale in SETTINGS:
    if name in state or done >= a.max:
        continue
    t = time.time()
    rec, sqnr, bits = compress(raw, brc, scale)
    img = foc = F.focus(rec, p, col0=p["col0"], fdc=p["fdc"], ka_scale=p["ka_scale"],
                        sign=p["sign"], verbose=False)[0]
    del rec
    hit, false_ = match(ref, det(img), 12.0)
    del img
    state[name] = dict(sqnr=round(sqnr, 2), bits=round(bits, 2), false=int(false_),
                       found=[int(h) for h in hit])
    json.dump(state, open(state_fn, "w"))
    print("  %-10s SQNR %5.1f  bits %4.2f  lost %5.1f%%  false %2d   (%.0f s)"
          % (name, sqnr, bits, 100 * (1 - np.mean(hit)), false_, time.time() - t), flush=True)
    done += 1
left = [s[0] for s in SETTINGS if s[0] not in state]
print("remaining: %s" % (", ".join(left) if left else "none, ladder complete"), flush=True)
if not left:
    with open(a.prefix + "_real.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row", "col", "contrast_db"] + [s[0] for s in SETTINGS])
        for k, o in enumerate(ref):
            w.writerow([round(o["row"], 1), round(o["col"], 1), round(float(con[k]), 1)]
                       + [state[s[0]]["found"][k] for s in SETTINGS])
    print("wrote %s_real.csv" % a.prefix)
