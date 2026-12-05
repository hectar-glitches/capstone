"""Re-run fit_clean's bootstrap and keep every resample, for the figure."""
import numpy as np, json
import fit_clean as fc
ts=fc.load(); X,y,con=fc.group(ts); b=fc.fit(X,y); q5=fc.required(b,con,.05)
out={}
for nb in (1000,2000):
    rng=np.random.default_rng(0); boot=[]; picks=[]
    for _ in range(nb):
        idx=rng.integers(0,len(ts),len(ts)); pick=[ts[i] for i in idx]
        bx,by,bc=fc.group(pick); v=fc.required(fc.fit(bx,by),bc,.05)
        if np.isfinite(v): boot.append(v); picks.append(idx.tolist())
    out[nb]=dict(boot=boot,picks=picks[:3])
    print(nb, len(boot), "q5 %.2f"%q5, "CI %.2f %.2f"%tuple(np.percentile(boot,[2.5,97.5])))
site={}
for s in sorted({t["site"] for t in ts}):
    mine=[t for t in ts if t["site"]==s]; gx,gy,gc=fc.group(mine); site[s]=fc.required(fc.fit(gx,gy),gc,.05)
print(site)
json.dump(dict(q5=q5,boot=out[2000]["boot"],picks=out[2000]["picks"],tiles=[t["tile"] for t in ts],
     sites=[t["site"] for t in ts],nves=[len(t["con"]) for t in ts],site_q5=site),open("data/results/boot_dump.json","w"))
