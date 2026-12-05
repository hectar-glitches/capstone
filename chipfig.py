"""Figure: the same patch of sea at four compression settings, with reference
vessels marked as retained or lost. Shows what the loss percentages mean."""
import csv, json, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import focus as F
from real_test import SETTINGS, compress

PRE="data/uncompressed/EE95p_hh_1"
R0,C0,W = 128, 104, 560           # chip origin and size, chosen for mixed outcomes
PANELS=["BRC4","BRC0","BRC0 x2"]
LAB={"BRC4":"highest rate tested, BRC 4","BRC0":"matches today, BRC 0","BRC0 x2":"coarser, BRC 0 scaled"}

raw=np.load(PRE+"_raw.npy"); p=json.load(open(PRE+"_params.json"))
ref=np.load(PRE+"_img.npy")
rows=list(csv.DictReader(open(PRE+"_real.csv")))
ves=[r for r in rows if R0<=float(r["row"])<R0+W and C0<=float(r["col"])<C0+W and r["BRC4"]=="1"]
print("%d reference vessels in the chip"%len(ves))

foc=lambda x: F.focus(x,p,col0=p["col0"],fdc=p["fdc"],ka_scale=p["ka_scale"],sign=p["sign"],verbose=False)[0]
def chip(img): return np.abs(img[R0:R0+W, C0:C0+W])

imgs=[("uncompressed", chip(ref), None)]
for name,brc,scale in SETTINGS:
    if name not in PANELS: continue
    rec,sq,bits=compress(raw,brc,scale)
    imgs.append((name, chip(foc(rec)), sq)); del rec
    print("  %s focused, %.1f dB"%(name,sq))

base=chip(ref); lo,hi=np.percentile(20*np.log10(np.clip(base,1e-3,None)),[20,99.6])
fig,axes=plt.subplots(1,len(imgs),figsize=(2.45*len(imgs),2.95),dpi=300)
for k,(ax,(name,c,sq)) in enumerate(zip(axes,imgs)):
    ax.imshow(20*np.log10(np.clip(c,1e-3,None)),cmap="gray",vmin=lo,vmax=hi,interpolation="nearest")
    kept=lost=0
    for v in ves:
        y,x=float(v["row"])-R0, float(v["col"])-C0
        ok = True if name=="uncompressed" else v[name]=="1"
        kept+=ok; lost+=not ok
        ax.add_patch(Circle((x,y),16,fill=False,lw=1.2,
                            ec=("#2a9d4a" if ok else "#d1322c"),ls=("-" if ok else "--")))
        if not ok:
            ax.plot([x-11,x+11],[y-11,y+11],color="#d1322c",lw=1.2)
            ax.plot([x-11,x+11],[y+11,y-11],color="#d1322c",lw=1.2)
    t = "uncompressed reference" if sq is None else "%s, %.1f dB"%(LAB[name], sq)
    ax.set_title("(%s) %s\n%d of %d vessels found"%("abcd"[k],t,kept,kept+lost),fontsize=8.5)
    ax.set_xticks([]); ax.set_yticks([])
    # 1 km scale bar: range sample 3.2 m
    npx=1000/3.2
    ax.plot([W*0.06,W*0.06+npx],[W*0.95,W*0.95],color="w",lw=2.2)
    ax.text(W*0.06+npx/2,W*0.925,"1 km slant range",color="w",fontsize=6.5,ha="center",va="bottom")
fig.tight_layout()
for ext in ("png","pdf"): fig.savefig("data/results/fig_chips."+ext,dpi=300,bbox_inches="tight")
print("wrote data/results/fig_chips.png and .pdf")
