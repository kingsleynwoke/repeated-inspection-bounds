"""Run from inside the original extracted code/app folder. Uses the supplied growth equations.
Only run with a trusted copy of the Paper 1 Python source. Writes no input files.
Limits the storage grid to the half-year times used in the paper. Air paths are not used.
"""
from pathlib import Path
import numpy as np, json, os
from concurrent.futures import ProcessPoolExecutor
if 'PF_XCS' in os.environ or 'PF_NOPRESS' in os.environ: raise RuntimeError('Remove growth-law overrides first')
lib={'__name__':'audit'}
exec(Path('d6_deliverable_inspection_interval.py').read_text().split('deltas = np.array')[0],lib)
lib['A0SHIFT']=0.
times=np.arange(0.,40.,.5)
def simulate(u):
    return lib['paths'](u,'H2',times*lib['CPY'])
if __name__=='__main__':
    n=150000
    u=np.random.default_rng(61).standard_normal((n,6))
    with ProcessPoolExecutor(max_workers=3) as pool:
        tf,a,c=(np.concatenate(x) for x in zip(*pool.map(simulate,np.split(u,6))))
    def aggregate(x):
        return np.bincount(np.minimum(np.floor(tf).astype(int),40),weights=x,minlength=41)[:40]/n
    original=json.load(open('app_curves.json'))
    uninspected=aggregate(np.ones(n))
    print('Uninspected 40-y probability, max absolute annual difference from archive',sum(uninspected),max(abs(uninspected-json.load(open('app_noinsp.json'))['curve'])))
    err=0
    for d,curves in original['curves'].items():
        interval=float(d)
        def weights(m):
            # One fixed multiplier at a time, then average the survival weights over the population.
            if m==0:return np.ones(n)
            spec=dict(lib['TOOLS']['EMAT (gas line)'])
            cols=np.arange(0,len(times),int(2*interval))
            pa=lib['Phi'](np.log(a[:,cols].astype(float)/spec['a90'])/.4+1.2816)
            pl=lib['Phi'](np.log(2*c[:,cols].astype(float)/spec['l90'])/.4+1.2816)
            return np.prod(1-m*np.nan_to_num(pa*pl),axis=1)
        w={'independent':weights(.9),'truth':.68*weights(1)+.24*weights(.9)+.08*weights(.05)}
        for r,rep in original['reps'].items():
            for side,(nodes,probs) in rep.items():
                w[side[:2]+r]=sum(p*weights(m) for m,p in zip(nodes,probs))
        for key,x in w.items():
            years=aggregate(x)
            err=max(err,max(abs(years-curves[key])))
            j=years.argmax()
            values=x*((tf>=j)&(tf<j+1))
            mean=values.mean(); se=values.std(ddof=1)/np.sqrt(n)
            print(d,key,'year',j+1,'peak, MCSE, pointwise normal limits, cumulative (all x1000)',np.round(np.array([mean,se,mean-1.96*se,mean+1.96*se,years.sum()])*1000,6),flush=True)
    print('Maximum absolute difference from archived annual curves',err)
