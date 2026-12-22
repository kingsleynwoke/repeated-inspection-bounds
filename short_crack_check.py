"""Is the dependence of short cracks (<0.10 in, 1974) only a mixture of lengths? nu2 inside narrow length bands; share of detected pairs by length; 1975 sequences outside."""
import sys,numpy as np,pandas as pd
import size_dependent_test as z
from size_dependent_test import frame74,frame75,fit
E=[.10,.13,.16,.18,.21,.30]; d=frame74(E); K=d.K; pr=K*(K-1)/6; sh=d.band==0
print('records short',sh.mean().round(3),'| detected pairs short',round(pr[sh].sum()/pr.sum(),3),'| pairs short, no X-ray',round(pr[sh&~d.seq.str.contains(' X')].sum()/pr[~d.seq.str.contains(' X')].sum(),3),'| complete misses short',int(((K==0)&sh).sum()))
for name,ed in (('six bands below 0.10',[.02,.035,.05,.065,.08,.10]),('nine bands below 0.10',[.02,.03,.04,.05,.06,.07,.08,.09,.10])):
    f=frame74(ed); f=f[f.band<len(ed)]; tot=[]
    for s,g in f.groupby('seq'):
        p=g.groupby('band').K.transform('mean')/3; k=g.K; tot.append((s,(k*(k-1)/6).mean()/(k.mean()/3)**2,(k*(k-1)/6).sum()/(p*p).sum(),(k==0).sum(),((1-p)**3).sum()))
    print(name,'cracks per band',f[f.seq=='1974 P1'].band.value_counts().sort_index().tolist()); print(pd.DataFrame(tot,columns=['seq','nu2 raw','nu2 within bands','observed','independent']).round(3).to_string())
e2=[.02,.035,.05,.065,.08]+E
for bb in (False,True):
    g=frame74(e2); r=fit(g,bb,np.ones(len(g))); t=pd.DataFrame(r.T).groupby(g.seq.to_numpy()).sum(); print('hidden, fine bands, by length' if bb else 'hidden, fine bands, one value',r.sum(1).round(1),'inside',int(((t[2]<=t[0])&(t[0]<=t[3])).sum()))
g=frame74(e2); from loo.check import bounds
K=g.K.to_numpy(float); q=lambda *k:g.groupby(list(k)).ngroup().to_numpy(); c,pc=q('seq','band'),q('seq','band','panel'); u,p=np.unique(g.panel,return_inverse=True); s=lambda v,i:np.bincount(i,v)[i]
def known(w):
    n=s(w,c)-s(w,pc); m=lambda v:np.where(n>1e-12,(s(w*v,c)-s(w*v,pc))/np.where(n>1e-12,n,1),s(w*v,c)/s(w,c))
    b=m(K/3).clip(0,1); lo,hi=bounds(b,np.clip(m(K*(K-1)/6),b*b,b)); return np.array([w*(K==0),w*(1-b)**3,w*lo,w*hi])
r=known(np.ones(len(g))); t=pd.DataFrame(r.T).groupby(g.seq.to_numpy()).sum(); R=np.random.default_rng(2026); x=[]
for _ in range(4000):
    v=known(R.exponential(size=len(u))[p]).sum(1); x.append(v[0]-v[1])
print('known misses, fine bands',r.sum(1).round(1),'inside',int(((t[2]<=t[0])&(t[0]<=t[3])).sum()),'observed-independent 95%',np.percentile(x,[2.5,97.5]).round(1)); print(t.round(1).to_string())
