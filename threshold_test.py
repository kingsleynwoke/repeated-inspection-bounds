"""Conditional test for retained first-pass hits in a specified two-stratum design."""
from pathlib import Path
import numpy as np
from scipy.stats import binom
import pandas as pd
ROOT=Path(__file__).resolve().parent
cross=float((ROOT/'original/app/replication.txt').read_text().split('keeping mu1 fixed ')[1].split()[0])
alt=.8746/.81

def upper_tail(n,nu):
    assert n%2==0 and 1<=nu<=1/.9
    x=np.arange(n//2+1)
    a=binom.pmf(x,n//2,.6*nu)
    b=binom.pmf(x,n//2,.8*nu)
    p=np.convolve(a,b)
    assert abs(p.sum()-1)<1e-10
    assert abs(p@np.arange(n+1)-n*.7*nu)<1e-8
    return np.r_[np.cumsum(p[::-1])[::-1],0]

def compute():
    records=[]
    for n in (200,2000,10000):
        for null in (1,cross):
            tail=upper_tail(n,null)
            k=int(np.flatnonzero(tail<=.05)[0])
            assert tail[k-1]>.05>=tail[k]
            power=upper_tail(n,alt)[k]
            # Independent verification by conditioning on the first stratum.
            for nu,prob in [(null,tail[k]),(alt,power)]:
                x=np.arange(n//2+1)
                check=binom.pmf(x,n//2,.6*nu)@binom.sf(k-x-1,n//2,.8*nu)
                assert abs(prob-check)<1e-10
            records.append([n,null,k,tail[k],power])
    return pd.DataFrame(records,columns=['retained','null','critical_count','size','power'])

if __name__=='__main__':
    d=compute()
    print(d.to_string(index=False))
    d.to_csv(ROOT/'source/test_design.csv',index=False,float_format='%.12g')
