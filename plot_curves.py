#!/usr/bin/env python3
"""Vessels lost against measured compression quality, one curve per scene.
Reads data/clean/*_ladder.json. usage: python3 plot_curves.py"""
import glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SET=["BRC4","BRC3","BRC2","BRC1","BRC0","BRC0 x1.5","BRC0 x2","BRC0 x3"]
tiles=[]
for fn in sorted(glob.glob("data/clean/*_ladder.json")):
    t=os.path.basename(fn)[:-12]
    tiles.append(("5361" if t.startswith("tile") else t.split("_")[0], json.load(open(fn))))
sites=sorted({s for s,_ in tiles})
curves={}
for site in sites:
    xs,ys=[],[]
    for s in SET:
        q=[];lost=0;n=0
        for st_site,st in tiles:
            if st_site!=site or s not in st: continue
            v=float(st[s]["sqnr"])
            if not np.isfinite(v): continue
            f=st[s]["found"]; q.append(v); n+=len(f); lost+=len(f)-sum(f)
        if n and q: xs.append(np.median(q)); ys.append(100*lost/n)
    o=np.argsort(xs); curves[site]=(np.array(xs)[o],np.array(ys)[o])

TODAY="#c2410c"      # the setting in use now
NEED ="#15803d"      # the requirement this paper measures
DATA ="#4a4a4a"
style={"F846":(DATA,"-",2.1,1.0),"5361":(DATA,"-",1.6,0.55),
       "7662":(DATA,"--",1.6,0.65),"EE95":(DATA,":",1.9,0.75)}
fig,ax=plt.subplots(figsize=(7.0,4.2),dpi=300)

# what the paper measures as necessary: 19.8 dB, bootstrap 17.0 to 21.9
ax.axvspan(17.0,21.9,color=NEED,alpha=0.10,lw=0)
ax.axvline(19.8,color=NEED,lw=1.8)
ax.text(22.5,48.8,"required for 5% loss\n19.8 dB (95% 17.0-21.9)",color=NEED,
        fontsize=8.5,ha="left",va="top",linespacing=1.35)

# where Sentinel-1 operates now
ax.axvspan(14.2,15.2,color=TODAY,alpha=0.18,lw=0)
ax.text(13.5,48.8,"in use today\nBRC 0",color=TODAY,fontsize=8.5,
        ha="right",va="top",linespacing=1.35)

ax.axhline(5,color="#555555",ls=(0,(5,4)),lw=1.1)
ax.text(35.6,5.8,"5% loss target",fontsize=8.5,color="#555555",ha="right")

for site in ["5361","7662","EE95","F846"]:
    x,y=curves[site]; c,ls,lw,al=style[site]
    ax.plot(x,y,ls,color=c,lw=lw,alpha=al,marker="o",ms=3.2,mew=0)
    ax.annotate(site,(x[0],y[0]),textcoords="offset points",xytext=(-8,1),
                ha="right",fontsize=9.5,color=c,alpha=al,weight="bold")
# mark each scene's loss at the setting in use
for site in ["5361","7662","EE95","F846"]:
    x,y=curves[site]; i=int(np.argmin(np.abs(x-14.7)))
    ax.plot(x[i],y[i],"o",ms=6.0,mfc="none",mec=TODAY,mew=1.6)
    dy = -11 if site=="5361" else 5
    ax.annotate("%.1f%%"%y[i],(x[i],y[i]),textcoords="offset points",
                xytext=(8,dy),fontsize=8,color=TODAY,weight="bold")

ax.set_xlim(0,36); ax.set_ylim(0,50)
ax.set_xlabel("Measured quality on the raw samples (dB)")
ax.set_ylabel("Reference vessels lost (%)")
ax.grid(axis="y",color="#e2e2e2",lw=0.8); ax.set_axisbelow(True)
for sp in ("top","right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
for e in ("pdf","png"): fig.savefig("data/results/fig_curves."+e,dpi=300,bbox_inches="tight")
print("wrote data/results/fig_curves.pdf and .png")
for s in ["5361","7662","EE95","F846"]:
    x,y=curves[s]; print("  %-5s %s"%(s," ".join("%.1f/%.1f"%(a,b) for a,b in zip(x,y))))
