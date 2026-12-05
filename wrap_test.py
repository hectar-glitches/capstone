"""Where does A lose contrast: the vessel gets weaker, or the background gets louder?

One tile, BRC0. Focus the reference (uncompressed), A (real FDBAQ) and B (white
noise with A's raw error energy). At every reference vessel measure peak power
and background power (CFAR-style ring) and report the change against the
reference, in dB. numpy only.
usage: python3 contrast_split.py EE95_hh_1 [BRC0]
"""
import csv, json, sys, time
import numpy as np
import focus as F
from real_test import SETTINGS, compress
from bridge_test import white, energy

tile = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "BRC0"
_, brc, scale = next(s for s in SETTINGS if s[0] == name)
pre = "data/uncompressed/" + tile
raw = np.load(pre + "_raw.npy")
p = json.load(open(pre + "_params.json"))
ref = np.abs(np.load(pre + "_img.npy")) ** 2
foc = lambda x: F.focus(x, p, col0=p["col0"], fdc=p["fdc"], ka_scale=p["ka_scale"],
                        sign=p["sign"], verbose=False)[0]
V = [(float(r["row"]), float(r["col"])) for r in csv.DictReader(open(pre + "_real.csv"))]

def measure(pw):
    pk, bg = [], []
    H, W = pw.shape
    for r, c in V:
        r, c = int(round(r)), int(round(c))
        pk.append(pw[max(0, r - 4):r + 5, max(0, c - 4):c + 5].max())
        r0, r1, c0, c1 = max(0, r - 18), min(H, r + 19), max(0, c - 18), min(W, c + 19)
        ring = pw[r0:r1, c0:c1].copy()
        ring[max(0, r - 6 - r0):r + 7 - r0, max(0, c - 6 - c0):c + 7 - c0] = np.nan
        bg.append(np.nanmean(ring))
    return np.array(pk), np.array(bg)

t0 = time.time()
rk, rb = measure(ref)
rcon = 10 * np.log10(rk / rb)
faint = rcon < 15.8
sea_ref = float(np.median(ref))
rec, sq, _ = compress(raw, brc, scale)
err = energy(raw - rec)
alpha = float((rec.real.astype(np.float64) * raw.real + rec.imag.astype(np.float64) * raw.imag).sum()
              / (np.abs(raw).astype(np.float64) ** 2).sum())
print("%s %s: %d vessels (%d faint), raw SQNR %.1f dB, raw gain alpha = <rec,raw>/<raw,raw> = %.3f (%.2f dB)"
      % (tile, name, len(V), faint.sum(), sq, alpha, 20 * np.log10(alpha)), flush=True)

def report(label, img):
    pw = np.abs(img) ** 2
    pk, bg = measure(pw)
    d = lambda x, y: 10 * np.log10(x / y)
    print("%-3s tile median power %+5.2f dB | vessel peak %+5.2f dB | background %+5.2f dB | contrast %+5.2f dB"
          "   (faint: peak %+5.2f, bg %+5.2f, contrast %+5.2f)"
          % (label, d(np.median(pw), sea_ref), np.median(d(pk, rk)), np.median(d(bg, rb)),
             np.median(d(pk / bg, rk / rb)), np.median(d(pk, rk)[faint]),
             np.median(d(bg, rb)[faint]), np.median(d(pk / bg, rk / rb)[faint])), flush=True)

STORE = {}

def spread(label, img):
    pw = np.abs(img) ** 2
    pk, bg = measure(pw)
    d = lambda x, y: 10 * np.log10(x / y)
    for nm, v in (("peak", d(pk, rk)), ("background", d(bg, rb)), ("contrast", d(pk / bg, rk / rb))):
        print("   %-3s %-10s std %.2f dB  5th %+.2f  25th %+.2f  75th %+.2f  95th %+.2f" % (label, nm, v.std(), *np.percentile(v, [5, 25, 75, 95])))
    c = d(pk / bg, rk / rb)
    STORE[label] = (d(bg, rb), c, d(pk, rk))
    print("   %-3s vessels whose contrast fell by more than 1 dB: %d, more than 2 dB: %d, more than 3 dB: %d"
          % (label, (c < -1).sum(), (c < -2).sum(), (c < -3).sum()), flush=True)

errmap = (raw - rec).astype(np.complex64)
NEAR = 2400
nearmask = np.zeros(raw.shape, bool); nearmask[:, :NEAR] = True
rng = np.random.default_rng(0)
errv = (raw - rec).astype(np.complex64)
paths = {"A (all error)": rec,
         "A, near-range error removed": (raw + errv * ~nearmask).astype(np.complex64),
         "A, ONLY near-range error": (raw + errv * nearmask).astype(np.complex64)}
for lab, x in paths.items():
    img = foc(x); pw = np.abs(img) ** 2; pk, bg = measure(pw); del img
    STORE[lab] = (10*np.log10(bg/rb), 10*np.log10(pk/bg/(rk/rb)), 10*np.log10(pk/rk))
imB = foc(raw + white(raw.shape, energy(errv), rng)); pk, bg = measure(np.abs(imB)**2); del imB
STORE["B (white, same total)"] = (10*np.log10(bg/rb), 10*np.log10(pk/bg/(rk/rb)), 10*np.log10(pk/rk))
cols = np.array([v[1] for v in V])
zones = (("interior (col < 5795)", cols < 5795), ("edge zone (col >= 5795)", cols >= 5795))
print("mean change vs uncompressed image, dB: background / contrast; 5th percentile contrast")
for zn, m in zones:
    print(zn, "n =", m.sum())
    for lab, (bgv, cv, pkv) in STORE.items():
        print("   %-30s bg %+5.2f  contrast %+5.2f   5th pct %+5.2f" % (lab, bgv[m].mean(), cv[m].mean(), np.percentile(cv[m], 5)))
