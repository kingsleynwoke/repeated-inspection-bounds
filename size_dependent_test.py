"""Hidden-miss test of the paper (truncated_uncertainty.py) with the dependence estimated per sequence (paper) or per sequence and length band.
The change was suggested by the 1974 data; the 1975 data of the paper are the check that did not suggest it."""
import sys,numpy as np,pandas as pd
from loo.check import bounds
from panel_analysis import observations, reconcile
def frame75(wide):
    d=observations(reconcile(),wide=wide,drop=()).reset_index(drop=True)
    return pd.DataFrame(dict(K=3-d.misses,panel=d.panel.astype(str),seq=d.group+' '+d.method_sequence,band=d.band))
def frame74(edges):
    D='data_1974/'; sys.path.insert(0,D); from cracks import S,P
    T=pd.read_csv(D+'hits.csv'); L={i+1:s[0]/1000 for i,s in enumerate(S)}; o=[]
    for m in 'XPUE':
        for r in T.itertuples():
            if L[r.crack]==0 or (r.round==3 and r.crack in(193,247,248,254,259)): continue
            o.append((sum(getattr(r,f'{m}{j}') for j in(1,2,3)),str(P[r.crack]),f'1974 {m}{r.round}',int(np.digitize(L[r.crack],edges))))
    return pd.DataFrame(o,columns=['K','panel','seq','band'])
def fit(d,byband,w):
    K=d.K.to_numpy(float); f=lambda *k:d.groupby(list(k)).ngroup().to_numpy()
    cell=f('seq','band'); pc=f('seq','band','panel'); g=cell if byband else f('seq'); s=lambda v,q:np.bincount(q,v)[q]
    n=s(w,cell)-s(w,pc); b=np.where(n>0,(s(w*K,cell)-s(w*K,pc))/3/np.where(n>0,n,1),np.nan)
    b=np.where(np.isnan(b),s(w*K,cell)/3/s(w,cell),b).clip(0,1)
    den=s(w*K/3*b,g); nu=np.where(den>0,s(w*K*(K-1)/6,g)/np.where(den>0,den,1),1)
    lo,hi=bounds(b,np.clip(nu*b*b,b*b,b)); return np.array([w*(K==0),w*(1-b)**3,w*lo,w*hi])
if __name__=='__main__':
    rng=np.random.default_rng(2026)
    for name,d in(('1975 paper bands',frame75(False)),('1975 wide bands',frame75(True)),('1974 panel bands',frame74([.10,.13,.16,.18,.21,.30])),('1974 weld bands',frame74([.08,.13,.25,.45]))):
        for bb in(False,True):
            r=fit(d,bb,np.ones(len(d))); t=pd.DataFrame(r.T).groupby(d.seq.to_numpy()).sum(); ok=(t[2]<=t[0])&(t[0]<=t[3])
            u,p=np.unique(d.panel,return_inverse=True); B=np.array([fit(d,bb,rng.exponential(size=len(u))[p]).sum(1) for _ in range(4000)])
            c=lambda x:np.percentile(x,[2.5,97.5]).round(1)
            print(name,'| by crack length' if bb else '| one value (paper)','| observed, independent, lower, upper',r.sum(1).round(1),'| inside',int(ok.sum()),'of',len(ok),'| observed-lower',c(B[:,0]-B[:,2]),'upper-observed',c(B[:,3]-B[:,0]))
            if bb and 'paper' in name or (bb and 'panel' in name): print(t.round(2).assign(ok=ok).to_string())
