"""Do pairs of inspections in ONE laboratory predict which share of cracks is missed in SIX inspections by two laboratories?
Moments per method, series (A, B) and length band from one laboratory only, panels held out; bounds of Theorem 2 with two moments, n = 6."""
import io,json,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import two_laboratories as t
M=t.M
def b6(p,s,n=6):
    q=1-p; u=1-2*p+s; lo=np.where(q>1e-12,u*(u/np.where(q>1e-12,q,1))**(n-2),0) if n>2 else u
    r=np.where(s>1e-12,p*p/np.where(s>1e-12,s,1),0); hi=np.where(p>1e-12,1-r+r*(1-s/np.where(p>1e-12,p,1))**n,1); return lo,hi
# check of the closed forms against n=3 formulas of the paper
from loo.check import bounds
P=np.array([.7,.4]);Q=np.array([.55,.25]); assert np.allclose(b6(P,Q,3),bounds(P,Q))
pan=np.unique([m[0] for m in M],return_inverse=True)[1]; L=np.array([m[1] for m in M]); th=np.array([m[0][0]=='B' for m in M]); R={}
def run(ed,k,src,w):
    K1=np.array([[sum(m[2][k]),sum(m[3][k])] for m in M],float); K=K1[:,src]; cell=np.unique(np.digitize(L,ed)*2+th,return_inverse=True)[1]; pc=np.unique(cell*1000+pan,return_inverse=True)[1]
    S=lambda v,i:np.bincount(i,v)[i]; n=S(w,cell)-S(w,pc); m=lambda v:np.where(n>1e-9,(S(w*v,cell)-S(w*v,pc))/np.where(n>1e-9,n,1),S(w*v,cell)/S(w,cell))
    p=m(K/3).clip(0,1); s=np.clip(m(K*(K-1)/6),p*p,p); lo,hi=b6(p,s); return np.array([w*(K1.sum(1)==0),w*(1-p)**6,w*lo,w*hi])
for nm,ed in (('panel bands',t.E),('fine bands',t.F)):
    for src,l in ((0,'from 1974'),(1,'from 1973')):
        tot=np.zeros(4); rng=np.random.default_rng(2026); W=rng.exponential(size=(1000,pan.max()+1)); B=np.zeros((1000,4))
        for k in 'PUE':
            r=run(ed,k,src,np.ones(len(M))).sum(1); tot+=r; print(nm,l,k,r.round(2)); R[f'{nm}, {l}, {k}']=r.round(2).tolist()
            B+=np.array([run(ed,k,src,v[pan]).sum(1) for v in W])
        c=np.percentile(B[:,0]-B[:,1],[2.5,97.5]).round(1).tolist(); print(nm,l,'ALL observed, independent, lower, upper',tot.round(2),'95% obs-ind',c); R[f'{nm}, {l}, all']=tot.round(2).tolist()+c
json.dump(R,open('results/six_inspections.json','w'),indent=1)
