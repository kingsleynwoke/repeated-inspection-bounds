"""How often do the complete misses exceed the upper limit? All 41 cases, hidden-miss test, original and finer bands."""
import json,numpy as np,pandas as pd
from size_dependent_test import frame74,frame75,fit
from general_dynamics_test import frame
import convair_test
E=[.10,.13,.16,.18,.21,.30]; F=[.02,.035,.05,.065,.08]+E; o={}
for n,G in (('',E),(', finer bands',F)):
    for q,bb in (('one value',False),('by length',True)):
        x=pd.concat([pd.DataFrame(fit(d,bb,np.ones(len(d))).T).groupby(d.seq.to_numpy()).sum() for d in (frame75(False),frame74(G),frame(G),convair_test.frame(G))])
        e=x[0]-x[3]; o[q+n]=dict(cases=len(x),exceeded=int((e>1e-9).sum()),largest=round(float(e.max()),2))
json.dump(o,open('results/upper_limit_count.json','w'),indent=1); print(o)
