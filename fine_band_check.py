"""Does the excess over independence in the 116/117 further cracks survive the finer division of the shortest band?"""
import json,numpy as np,pandas as pd
import general_dynamics_test as g, convair_test as c
from size_dependent_test import fit
F=[.02,.035,.05,.065,.08,.10,.13,.16,.18,.21,.30]; o={}
for n,f in (('1974',g.frame),('1973',c.frame)):
    for s in ('all','without X-ray'):
        d=f(F); d=d if s=='all' else d[~d.seq.str.contains(' X ')].reset_index(drop=True)
        u,p=np.unique(d.panel,return_inverse=True)
        for t,q in (('known',g.known),('one value',lambda d,w:fit(d,False,w)),('by length',lambda d,w:fit(d,True,w))):
            r=q(d,np.ones(len(d))); T=pd.DataFrame(r.T).groupby(d.seq.to_numpy()).sum(); R=np.random.default_rng(2026)
            B=np.array([q(d,R.exponential(size=len(u))[p]).sum(1) for _ in range(1000)]); e=T[0]-T[3]
            k=f'{n}, {s}, {t}'; o[k]=dict(totals=r.sum(1).round(1).tolist(),excess=np.percentile(B[:,0]-B[:,1],[2.5,97.5]).round(1).tolist(),above_upper=int((e>1e-9).sum()),cases=len(T)); print(k,o[k])
json.dump(o,open('results/fine_band_check.json','w'),indent=1)
