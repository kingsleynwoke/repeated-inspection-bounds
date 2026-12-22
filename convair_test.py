"""Check in another laboratory: 117 cracks inspected three times by General Dynamics Convair (NASA CR-128946, Table 5.3-2). Rules, bands and cases as in general_dynamics_test.py. Panels held out."""
import sys,json,numpy as np,pandas as pd
from size_dependent_test import fit
from general_dynamics_test import known
sys.path.insert(0,'data_1973'); from convair import ROWS
def frame(edges):
    o=[]
    for name,mm,inch,h in ROWS:
        h=[int(c) for c in h.replace(' ','')]; s,p,_=name.split('-')
        for m,M in enumerate('EPXU'): o.append((sum(h[m::4]),s+p,f'CV {M} {s}',int(np.digitize(float(inch),edges))))
    return pd.DataFrame(o,columns=['K','panel','seq','band'])
if __name__=='__main__':
    out={}
    for name,e in (('panel bands',[.10,.13,.16,.18,.21,.30]),('weld bands',[.08,.13,.25,.45])):
        d=frame(e); u,p=np.unique(d.panel,return_inverse=True); g=d.seq.to_numpy()
        for test,F in (('known',known),('one value',lambda d,w:fit(d,False,w)),('by length',lambda d,w:fit(d,True,w))):
            r=F(d,np.ones(len(d))); t=pd.DataFrame(r.T,columns=['observed','independent','lower','upper']).groupby(g).sum(); R=np.random.default_rng(2026)
            B=np.array([F(d,R.exponential(size=len(u))[p]).sum(1) for _ in range(1000)]); c=lambda x:np.percentile(x,[2.5,97.5]).round(1).tolist()
            ok=int(((t.lower<=t.observed+1e-9)&(t.observed<=t.upper+1e-9)).sum())
            n=~t.index.str.contains(' X '); v=t[n]; ok3=int(((v.lower<=v.observed+1e-9)&(v.observed<=v.upper+1e-9)).sum())
            out[f'{name}, {test}']=dict(without_xray=v.sum().round(2).tolist(),inside_without_xray=ok3,totals=r.sum(1).round(1).tolist(),inside=ok,cases=len(t),above_upper=int((t.observed>t.upper+1e-9).sum()),observed_minus_independent=c(B[:,0]-B[:,1]))
            print(name,test,out[f'{name}, {test}'],len(u),'panels'); print(t.round(2).to_string())
    json.dump(out,open('results/convair.json','w'),indent=1)
