"""Figure: how the detector decides, on one real vessel from EE95 tile 1 (HH)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
d=np.load("data/results/cfar_crop.npz"); S0=int(d["S"]); S=22; o=S0-S
cut=lambda a:a[o:o+2*S+1,o:o+2*S+1]
ref,cmp_,bgR,bgC=[cut(d[k]) for k in("ref","cmp","bgR","bgC")]
G,T,TH,TOL=6,12,13.0,12
dB=lambda a:20*np.log10(np.clip(a,1e-6,None))
lo,hi=np.percentile(dB(ref),[5,99.8])
mR=dB(ref)-dB(bgR)>TH; mC=dB(cmp_)-dB(bgC)>TH
print("pixels over threshold near centre: ref",mR[S-4:S+5,S-4:S+5].sum(),"brc0",mC[S-4:S+5,S-4:S+5].sum())
fig,ax=plt.subplots(1,2,figsize=(7.2,3.75),dpi=300)
for a,img,m,title in((ax[0],ref,mR,"(a) uncompressed"),(ax[1],cmp_,mC,"(b) BRC 0, %.1f dB"%float(d["sq"]))):
    a.imshow(dB(img),cmap="gray",vmin=lo,vmax=hi,interpolation="nearest")
    for r,c in zip(*np.nonzero(m)):
        a.add_patch(Rectangle((c-.5,r-.5),1,1,fill=False,ec="#22c55e" if a is ax[0] else "#ef4444",lw=1.4,zorder=3))
    a.set_xticks([]); a.set_yticks([]); a.set_title(title,fontsize=9)
# detector window on (a)
a=ax[0]
a.add_patch(Rectangle((S-1,S-1),2,2,fill=False,ec="#facc15",lw=1.2,zorder=1))
a.add_patch(Rectangle((S-G-.5,S-G-.5),2*G+1,2*G+1,fill=False,ec="w",lw=1,ls="--"))
a.add_patch(Rectangle((S-G-T-.5,S-G-T-.5),2*(G+T)+1,2*(G+T)+1,fill=False,ec="w",lw=1.2))
kw=dict(color="w",fontsize=7.5,ha="left",va="bottom",bbox=dict(boxstyle="round,pad=.2",fc="#000",ec="none",alpha=.55))
a.text(S-G-T+.3,S-G-T-.8,"training ring, 12 px",**kw)
a.text(S-G+.3,S-G-.8,"guard, 6 px",**kw)
a.annotate("pixel under test",xy=(S+1,S+.6),xytext=(S+3,S+G+3),color="#facc15",fontsize=7.5,va="top",
           bbox=kw["bbox"],arrowprops=dict(arrowstyle="-",color="#facc15",lw=.9))
foot=dict(fontsize=7.5,ha="left",va="bottom",bbox=dict(boxstyle="round,pad=.25",fc="#000",ec="none",alpha=.7))
a.text(.6,2*S-.4,"2 pixels over 13 dB: a vessel",color="#22c55e",**foot)
ax[1].text(.6,2*S-.4,"1 pixel left: too small, so lost",color="#ef4444",**foot)
# match radius on (b)
b=ax[1]
b.add_patch(Circle((S,S),TOL,fill=False,ec="#facc15",lw=1.2,ls=(0,(4,3))))
b.text(S,S-TOL-.8,"12 px match radius",**{**kw,"ha":"center","color":"#facc15"})
fig.tight_layout(w_pad=.8)
for ext in("png","pdf"): fig.savefig("data/results/fig_cfar."+ext,dpi=300,bbox_inches="tight")
print("ok")
