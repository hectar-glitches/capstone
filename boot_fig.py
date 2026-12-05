"""Figure: how the tile bootstrap builds the interval on the required quality."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
d=json.load(open("data/results/boot_dump.json"))
TODAY,NEED,DATA="#c2410c","#15803d","#4a4a4a"
SC={"5361":"#2563eb","7662":"#7c3aed","EE95":"#475569","F846":"#be185d"}
tiles,sites,boot=d["tiles"],d["sites"],np.array(d["boot"])
order=sorted(range(len(tiles)),key=lambda i:(sites[i],tiles[i]))
lo,hi=np.percentile(boot,[2.5,97.5]); q5=d["q5"]
fig=plt.figure(figsize=(7.2,5.0),dpi=300)
gs=fig.add_gridspec(2,1,height_ratios=[1.05,1.25],hspace=.42)
a=fig.add_subplot(gs[0]); b=fig.add_subplot(gs[1])
# (a) resamples
rows=[("your 26 tiles",[1]*len(tiles),None)]
for k,p in enumerate(d["picks"]):
    cnt=np.bincount(p,minlength=len(tiles)); rows.append(("resample %d"%(k+1),cnt.tolist(),boot[k]))
for r,(lab,cnt,q) in enumerate(rows):
    y=-r*1.25
    a.text(-.6,y+.4,lab,ha="right",va="center",fontsize=8)
    for j,i in enumerate(order):
        c=cnt[i]; col=SC[sites[i]]
        a.add_patch(Rectangle((j,y),.86,.8,fc=col if c else "none",ec=col,lw=.8,alpha=1 if c else .45))
        if c>1: a.text(j+.43,y+.4,"×%d"%c,ha="center",va="center",fontsize=6.3,color="w",fontweight="bold")
    if q is not None: a.text(len(tiles)+.5,y+.4,"%.1f dB"%q,ha="left",va="center",fontsize=8,color=NEED)
    else: a.text(len(tiles)+.5,y+.4,"%.1f dB"%q5,ha="left",va="center",fontsize=8,color=NEED,fontweight="bold")
# scene labels under first row
start=0
for s in sorted(SC):
    n=sum(1 for i in order if sites[i]==s)
    a.text(start+n*.43,.95,s,ha="center",va="bottom",fontsize=7.5,color=SC[s])
    start+=n
a.text(len(tiles)+.5,1.0,"required\nquality",ha="left",va="bottom",fontsize=7,color="#666")
a.text(len(tiles)/2,-len(rows)*1.25+.25,"… 2,000 resamples in all. Empty boxes are tiles not picked, ×2 and ×3 are tiles picked more than once.",
       ha="center",va="center",fontsize=7.3,color="#555")
a.set_xlim(-.3,len(tiles)+4.2); a.set_ylim(-len(rows)*1.25-.1,1.6); a.axis("off")
a.set_title("(a) each resample draws 26 whole tiles at random, repeats allowed",fontsize=9,loc="left")
# (b) distribution
b.hist(boot,bins=np.arange(12,25.01,.25),color=DATA,alpha=.55,edgecolor="white",lw=.4)
ym=b.get_ylim()[1]*1.28; b.set_ylim(0,ym)
b.axvspan(lo,hi,color=NEED,alpha=.10,lw=0); b.axvline(q5,color=NEED,lw=1.6)
b.axvspan(13.2,13.4,color=TODAY,alpha=.35,lw=0)
b.text(13.6,ym*.93,"delivered today\n13.2 to 13.4 dB",color=TODAY,fontsize=7.5,ha="left",va="top")
b.text(q5+.15,ym*.93,"middle 95%%\n%.1f to %.1f dB"%(lo,hi),color=NEED,fontsize=7.5,ha="left",va="top")
for s,v in d["site_q5"].items():
    b.plot([v],[ym*.04],marker="v",ms=6,color=SC[s],clip_on=False,zorder=5)
    b.text(v,ym*.075,s,color=SC[s],fontsize=7,ha="center",va="bottom")
b.set_xlim(12,25); b.set_xlabel("required quality for 5% loss (dB)",fontsize=8.5); b.set_ylabel("resamples",fontsize=8.5)
b.tick_params(labelsize=7.5); [b.spines[k].set_visible(False) for k in("top","right")]
b.set_title("(b) the 2,000 answers, with each scene fitted on its own (triangles)",fontsize=9,loc="left")
for ext in("png","pdf"): fig.savefig("data/results/fig_boot."+ext,dpi=300,bbox_inches="tight")
print("ok",lo,hi)
