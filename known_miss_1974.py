"""Known-miss test on the 1974 records (panel groups held out, bands of the paper) with panel reweighting, and nu2 below and above 0.10 in."""
import json,numpy as np
from loo.check import bounds
from size_dependent_test import frame74
d=frame74([.10,.13,.16,.18,.21,.30]); K=d.K.to_numpy(float); f=lambda *k:d.groupby(list(k)).ngroup().to_numpy()
cell,pc=f('seq','band'),f('seq','band','panel'); u,p=np.unique(d.panel,return_inverse=True); s=lambda v,q:np.bincount(q,v)[q]
def fit(w):
    n=s(w,cell)-s(w,pc); m=lambda v:np.where(n>1e-12,(s(w*v,cell)-s(w*v,pc))/np.where(n>1e-12,n,1),s(w*v,cell)/s(w,cell))
    b=m(K/3).clip(0,1); q=m(K*(K-1)/6); q=np.clip(q,b*b,b); lo,hi=bounds(b,q); return np.array([w*(K==0),w*(1-b)**3,w*lo,w*hi])
r=fit(np.ones(len(d))); R=np.random.default_rng(2026); W=[R.exponential(size=len(u))[p] for _ in range(int(__import__("os").environ.get("REPS","4000")))]
B=np.array([fit(w).sum(1) for w in W]); c=lambda x:np.percentile(x,[2.5,97.5]).round(1).tolist()
seq=d.seq.to_numpy(); t={k:r[:,seq==k].sum(1).round(1).tolist() for k in np.unique(seq)}
out=dict(observations=len(d),panels=len(u),totals=r.sum(1).round(1).tolist(),observed_minus_independent=c(B[:,0]-B[:,1]),observed_minus_lower=c(B[:,0]-B[:,2]),upper_minus_observed=c(B[:,3]-B[:,0]),sequences=t,inside=sum(v[2]<=v[0]<=v[3] for v in t.values()))
short=d.band.to_numpy()==0
def nu(w,m):
    g=np.unique(seq,return_inverse=True)[1]; a=np.bincount(g,w*m*K/3)/np.bincount(g,w*m); e=np.bincount(g,w*m*K*(K-1)/6)/np.bincount(g,w*m); return e/a**2
out['nu2_short']=dict(zip(np.unique(seq),nu(np.ones(len(d)),short).round(3).tolist())); out['nu2_long']=dict(zip(np.unique(seq),nu(np.ones(len(d)),~short).round(3).tolist()))
D=np.array([nu(w,short)-nu(w,~short) for w in W]); out['short_minus_long_95']={k:np.percentile(D[:,i],[2.5,97.5]).round(3).tolist() for i,k in enumerate(np.unique(seq))}
out['misses_short']=int(((K==0)&short).sum()); out['short_records']=int(short.sum())
json.dump(out,open('results/known_miss_1974.json','w'),indent=1); print(json.dumps(out,indent=1))
print('without X-ray',r[:,~np.char.startswith(seq.astype(str),'1974 X')].sum(1).round(1))
