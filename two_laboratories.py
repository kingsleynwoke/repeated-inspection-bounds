"""The same cracks inspected by two laboratories: Convair (1973, three rounds) and Martin Marietta (1974, three operators).
Cracks are matched by panel (set of lengths) and length. Question: does one laboratory miss the cracks that the other misses?"""
import sys,json,itertools,numpy as np,pandas as pd
sys.path.insert(0,'data_1973'); from convair import ROWS
T=pd.read_csv('data_1974/hits_gd.csv')
a,b={},{}
for r in T.itertuples(): a.setdefault(r.panel,[]).append((round(r.length*1000),{m:[getattr(r,m+str(j)) for j in(1,2,3)] for m in'XPUE'}))
for n,mm,i,h in ROWS:
    s,p,_=n.split('-'); h=[int(c) for c in h.replace(' ','')]; b.setdefault(s+p,[]).append((round(float(i)*1000),{M:h[m::4] for m,M in enumerate('EPXU')}))
key=lambda k,v:(k[0],tuple(sorted(x[0] for x in v)))
cand={k:[q for q in b if key(q,b[q])==key(k,a[k])] for k in a}
# four panels whose lengths differ in one or two entries between the reports; only cracks of equal length are used there
near={(22,111):(22,111,340),(36,81,91,326,372):(55,81,123,326,372),(90,173):(73,90),(444,465,506):(444,466,506)}
for k in a:
    t=key(k,a[k])[1]
    if t in near: cand[k]=[q for q in b if key(q,b[q])[1]==near[t]]
print('panels with one candidate',sum(len(v)==1 for v in cand.values()),'more',{k:v for k,v in cand.items() if len(v)!=1})
M=[]; amb=0
for k,v in cand.items():
    if len(v)!=1: continue
    q=v[0]
    for L in sorted({x[0] for x in a[k]}):
        x=[c for c in a[k] if c[0]==L]; y=[c for c in b[q] if c[0]==L]
        if not y: continue
        if len(x)>1 or len(y)>1:
            same=all(c[1]==x[0][1] for c in x) or all(c[1]==y[0][1] for c in y)
            if not same: amb+=len(x); continue
        M+= [(k,L,i[1],j[1]) for i,j in zip(x,y)]
print('matched cracks',len(M),'left out because two cracks of a panel have equal length',amb)
E=np.array([.10,.13,.16,.18,.21,.30])*1000; F=np.array([20,35,50,65,80,100,130,160,180,210,300])
out={'matched':len(M)}
rng=np.random.default_rng(2026)
for nm,ed in (('panel bands',E),('fine bands',F)):
    band=np.digitize([m[1] for m in M],ed); th=np.array([m[0][0]=='B' for m in M]); cell=band*2+th
    for m in ('P','U','E','X','PUE'):
        ms=list(m); mm=np.array([[sum(r[2][k])==0 for k in ms] for r in M]).astype(float); cv=np.array([[sum(r[3][k])==0 for k in ms] for r in M]).astype(float)
        ex=0
        for c in np.unique(cell):
            i=cell==c; ex+=(mm[i].sum(0)*cv[i].sum(0)/i.sum()).sum()
        obs=(mm*cv).sum(); cnt=0; N=20000
        for _ in range(N):
            p=np.lexsort((rng.random(len(M)),cell)); o=np.argsort(cell,kind='stable'); z=np.empty(len(M),int); z[o]=p; cnt+=(mm*cv[z]).sum()>=obs-1e-9
        # six looks as separate chances: rate of each look within its length band and thickness
        six=0
        for k in ms:
            q=np.array([[1-x for x in r[2][k]+r[3][k]] for r in M],float)
            for c in np.unique(cell): i=cell==c; six+=i.sum()*np.prod(q[i].mean(0))
        out[f'{nm} {m}']=dict(missed_1974=int(mm.sum()),missed_1973=int(cv.sum()),both=int(obs),both_if_unrelated=round(float(ex),2),p=round(float(cnt+1)/(N+1),5),six_independent=round(float(six),3)); print(nm,m,out[f'{nm} {m}'])
for k in 'PUE': print(k,'missed by 1974 only/both/1973 only', [(r[0],r[1]) for r in M if sum(r[2][k])==0 and sum(r[3][k])], [(r[0],r[1]) for r in M if sum(r[2][k])==0==sum(r[3][k])],[(r[0],r[1]) for r in M if sum(r[2][k]) and sum(r[3][k])==0])
json.dump(out,open('results/two_laboratories.json','w'),indent=1)
