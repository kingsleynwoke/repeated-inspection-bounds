"""Check on cracks that did not suggest the change: 116 General Dynamics cracks (1974 report, Tables 16 and 17). Same rules and bands as before.
Cases: four methods times two panel series (A thin, B thick). Panels held out."""
import json,numpy as np,pandas as pd
from loo.check import bounds
from size_dependent_test import fit
T=pd.read_csv('data_1974/hits_gd.csv')
def frame(edges):
    return pd.DataFrame([(sum(getattr(r,m+str(j)) for j in(1,2,3)),r.panel,f'GD {m} {r.panel[0]}',int(np.digitize(r.length,edges))) for m in'XPUE' for r in T.itertuples()],columns=['K','panel','seq','band'])
def known(d,w):
    K=d.K.to_numpy(float); q=lambda *k:d.groupby(list(k)).ngroup().to_numpy(); c,pc=q('seq','band'),q('seq','band','panel'); s=lambda v,i:np.bincount(i,v)[i]
    n=s(w,c)-s(w,pc); m=lambda v:np.where(n>1e-12,(s(w*v,c)-s(w*v,pc))/np.where(n>1e-12,n,1),s(w*v,c)/s(w,c))
    b=m(K/3).clip(0,1); lo,hi=bounds(b,np.clip(m(K*(K-1)/6),b*b,b)); return np.array([w*(K==0),w*(1-b)**3,w*lo,w*hi])
if __name__=='__main__':
    out={}
    for name,e in (('panel bands',[.10,.13,.16,.18,.21,.30]),('weld bands',[.08,.13,.25,.45])):
        d=frame(e); u,p=np.unique(d.panel,return_inverse=True); g=d.seq.to_numpy()
        for test,F in (('known',known),('one value',lambda d,w:fit(d,False,w)),('by length',lambda d,w:fit(d,True,w))):
            r=F(d,np.ones(len(d))); t=pd.DataFrame(r.T,columns=['observed','independent','lower','upper']).groupby(g).sum(); R=np.random.default_rng(2026)
            B=np.array([F(d,R.exponential(size=len(u))[p]).sum(1) for _ in range(1000)]); c=lambda x:np.percentile(x,[2.5,97.5]).round(1).tolist()
            ok=int(((t.lower<=t.observed+1e-9)&(t.observed<=t.upper+1e-9)).sum())
            out[f'{name}, {test}']=dict(totals=r.sum(1).round(1).tolist(),inside=ok,cases=len(t),observed_minus_independent=c(B[:,0]-B[:,1]),observed_minus_lower=c(B[:,0]-B[:,2]),upper_minus_observed=c(B[:,3]-B[:,0]))
            print(name,test,out[f'{name}, {test}']); print(t.round(2).to_string())
    json.dump(out,open('results/general_dynamics.json','w'),indent=1)
