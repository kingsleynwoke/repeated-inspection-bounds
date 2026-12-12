"""Illustrative independent calibration and power check. Known POD, known growth,
no measurement error, no repairs, exactly 200 seen flaws per replicate.
This experiment is conditional on the specified simulated depth distribution.
"""
import numpy as np
from scipy.special import ndtr
def simulate(seed,hetero):
    rng=np.random.default_rng(seed)
    ans=[]
    for i in range(50):
        a=2*np.exp(.5*rng.standard_normal(80000))
        m=np.where(rng.random(len(a))<.7,1.,.3) if hetero else .79
        p=ndtr(np.log(a/1.91)/.4);q=ndtr(np.log(1.25*a/1.91)/.4)
        h=rng.random(len(a))<m*p;k=rng.random(len(a))<m*q
        idx=np.flatnonzero(h|k)[:40000];assert len(idx)==40000
        def sums(x):return x[idx].reshape(200,200).sum(axis=1)
        ans.extend(2*sums(h&k)/(.79*sums(h*q+k*p)))
    return np.array(ans)
if __name__ == '__main__':
    null=simulate(711,False)
    cut=np.quantile(null,.95)
    print('Calibration null threshold, 10000 replicates',cut)
    for name,r in [('independent',simulate(712,False)),('population A',simulate(713,True))]:
        print(name,len(r),'mean, SD, fraction >1, fraction > threshold',r.mean(),r.std(),np.mean(r>1),np.mean(r>cut))
