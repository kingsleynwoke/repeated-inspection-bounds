"""From code/ in the unpacked Paper 1 archive run python /path/to/check.py.
Reads CSV and saved results. Does not execute any supplied code or modify the input files.
"""
import numpy as np, pandas as pd, json
from scipy.special import ndtr
from pathlib import Path
rd=Path('realdata')
def read(name): return json.loads(Path(name).read_text())
s=pd.read_csv(rd/'table_III4.csv')
w=pd.read_csv(rd/'table_V6_V9_penetrant.csv')
total=0
for d,cols,res in [(s,'P1 P2 P3 U1 U2 E1 E2',read(rd/'rummel_bounds.json')['within_total']),(w,'P1 P2 P3',read(rd/'weld_results.json')['total'])]:
    assert d.crack.is_unique and d[cols.split()].isin([0,1,2,3]).all().all()
    misses=d[cols.split()].eq(3)
    print(len(d),'cracks, opportunities, all-three misses, distinct affected, missed in every included cell, fitted expectation:',misses.size,misses.sum().sum(),misses.any(axis=1).sum(),misses.all(axis=1).sum(),res[1])
    print('frequency of number of all-three misses per crack:',misses.sum(axis=1).value_counts().sort_index().to_dict())
    total+=res[1]
print('Fitted total and observed/fitted',total,138/total)
for d,cols,edges in [(s,'P1 P2 P3 U1 U2 E1 E2',[0,.1,.13,.16,.18,.21,.3,.7]),(w,'P1 P2 P3',[0,.08,.13,.25,.45,2])]:
    ct=bad=0;worst=0
    for ds in ([d] if d is s else [d[d.config==c] for c in ('crown','flush')]):
        for col in cols.split():
            for left,right in zip(edges,edges[1:]):
                k=3-ds.loc[ds.length_in.between(left,right,inclusive='left'),col].to_numpy()
                if not len(k):continue
                m1=k.mean()/3;m2=(k*(k-1)).mean()/6
                ct+=1;bad+=int(m2<m1*m1-1.e-12);worst=max(worst,m1*m1-m2)
    print('nonempty bands, below feasible second moment, worst deficit',ct,bad,worst)
def p(x):return ndtr(np.log(x/1.91)/.4)
def experiment(seed,atoms,weights,n=322):
    rng=np.random.default_rng(seed)
    a=np.exp(np.log(2)+.5*rng.standard_normal(n))
    m=rng.choice(atoms,size=n,p=weights)
    x=np.stack((a,a*1.25),axis=1)
    h=rng.uniform(size=x.shape)<m[:,None]*p(x);a=np.maximum(.1,x)
    mu=np.dot(atoms,weights)
    return h.any(axis=1).sum(),2*h.all(axis=1).sum()/(mu*(p(1.25*a[h[:,0],0]).sum()+p(a[h[:,1],1]/1.25).sum()))
for atoms,weights in [([1.],[1.]),([.79],[1.]),([1.,.3],[.7,.3])]:
    a,r=np.array([experiment(i,atoms,weights) for i in range(2000)]).T
    print(atoms,'mean seen, mean R, SD, count R>1, proportion, 95% quantile',a.mean(),r.mean(),r.std(),sum(r>1),(r>1).mean(),np.quantile(r,.95))
# Population ratios by Gaussian quadrature, no sizing error. True growth = 1.25.
from scipy.special import roots_hermitenorm
z,g=roots_hermitenorm(100);g/=g.sum()
a=2*np.exp(.5*z);b=1.25*a
for growth in [1,1.15,1.25,1.4]:
    hit=.727*g.dot(p(a)*p(b))
    f=.79**2*g.dot(p(a)*p(a*growth))
    r=.79**2*g.dot(p(b)*p(b/growth))
    print('growth, forward, symmetric',growth,hit/f,2*hit/(f+r))
curves=read('app/app_curves.json')
for k,c in curves['curves'].items():
    print('spacing, peak per thousand and cumulative per thousand, independent/scenario',k,*( (max(c[j])*1e3,sum(c[j])*1e3) for j in ('independent','truth')), 'ratio',sum(c['truth'])/sum(c['independent']))
for side,(v,w) in curves['reps']['2'].items():
    print(side,'support',v,'masses',w,'moments',np.array(w)@np.array(v)[:,None]**np.arange(1,4))
