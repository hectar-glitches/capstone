"""Pick one vessel that the detector finds on the uncompressed image and loses at BRC 0,
and save small crops of both focused images plus the detector's background maps."""
import json, numpy as np
import focus as F
from real_test import compress
from noise_test import objects, match
from cfar import cfar_detect
G,T,TH,MERGE,MINPX,TOL=6,12,13.0,12,2,12.0
pre="data/uncompressed/EE95_hh_1"
raw=np.load(pre+"_raw.npy"); p=json.load(open(pre+"_params.json"))
foc=lambda x: np.abs(F.focus(x,p,col0=p["col0"],fdc=p["fdc"],ka_scale=p["ka_scale"],sign=p["sign"],verbose=False)[0])
ref=foc(raw); rec,sq,bits=compress(raw,0,1.0); del raw; cmp_=foc(rec); del rec
print("BRC0 SQNR %.2f dB, %.2f bits"%(sq,bits))
ro=objects(ref,G,T,TH,MERGE,MINPX); co=objects(cmp_,G,T,TH,MERGE,MINPX)
hit,_=match(ro,co,TOL); print(len(ro),"ref vessels,",sum(hit),"kept at BRC0")
_,bgR=cfar_detect(ref,G,T,TH); _,bgC=cfar_detect(cmp_,G,T,TH)
H,W=ref.shape; cand=[]
for i,o in enumerate(ro):
    if hit[i]: continue
    r,c=int(round(o["row"])),int(round(o["col"]))
    if not(60<r<H-60 and 60<c<W-60): continue
    if min([np.hypot(o["row"]-q["row"],o["col"]-q["col"]) for j,q in enumerate(ro) if j!=i] or [999])<60: continue
    w=ref[r-4:r+5,c-4:c+5]; pr,pc=np.unravel_index(np.argmax(w),w.shape); pr+=r-4; pc+=c-4
    eR=20*np.log10(ref[pr,pc]/bgR[pr,pc]); eC=20*np.log10(cmp_[pr,pc]/bgC[pr,pc])
    cand.append((eR,eC,pr,pc,o["pixels"]))
cand.sort(key=lambda t:-(t[0]-13)*(13-t[1]) if t[1]<13 else 0)
for t in cand[:8]: print("excess ref %.1f  brc0 %.1f  at %d,%d  px %d"%t)
eR,eC,pr,pc,_=cand[0]; S=45
sl=np.s_[pr-S:pr+S+1,pc-S:pc+S+1]
dets=[o for o in co if abs(o["row"]-pr)<=S and abs(o["col"]-pc)<=S]
np.savez("data/results/cfar_crop.npz",ref=ref[sl],cmp=cmp_[sl],bgR=bgR[sl],bgC=bgC[sl],pr=pr,pc=pc,S=S,sq=sq,
         cdet=np.array([[o["row"]-pr+S,o["col"]-pc+S] for o in dets]).reshape(-1,2))
print("saved, chosen", pr, pc, "excess %.1f -> %.1f"%(eR,eC))
