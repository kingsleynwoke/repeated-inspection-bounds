"""Smooth-POD check for Section 6: does crack length alone explain the joint misses? Uses the source digit files only.
Held-out panel groups; one logistic curve per configuration, method and sequence (log length, then its square)."""
import json
import numpy as np
from scipy.optimize import minimize
R=np.random.default_rng(1)
# ---- B. rebuild data from digit files
pan={}
for line in open('source/panels.txt'):
    t,*bl=line.split()
    for q in bl:
        l,i=q.split('='); i=list(map(int,i.split('-')))
        for k in range(i[0],i[-1]+1): pan[t,k]=t+l
pg={105:'V6',106:'V6',107:'V7',108:'V7',109:'V8',110:'V8',111:'V8',112:'V9'}
rec=[]
for fn in('III4','weld'):
    for line in open(f'source/{fn}.txt'):
        s=line.split()
        if len(s)==1: page=int(s[0]);continue
        if s[2]=='---':continue
        t='III4' if fn=='III4' else pg[page]; cfg={'III4':'stiff','V6':'crown','V7':'crown'}.get(t,'flush')
        for c,x in zip(['P1','P2','P3','U1','U2','E1','E2'],s[2]): rec.append((cfg,c,pan[t,int(s[0])],int(s[1])/1000,int(x)))
cfg,seq,pn,L,x=map(np.array,zip(*rec)); print('B rows',len(x),'complete misses',(x==3).sum())
E={'stiff':[.10,.13,.16,.18,.21,.30]}; I=lo=hi=0
smooth=np.zeros(len(x)); smooth2=np.zeros(len(x)); band=np.zeros(len(x)); BL=np.zeros(len(x));BU=np.zeros(len(x))
def fit(X,k):
    nl=lambda b:np.sum(3*np.logaddexp(0,X@b)-k*(X@b))+.005*np.sum(b[1:]**2)
    gr=lambda b:X.T@(3/(1+np.exp(-X@b))-k)+np.r_[0,.01*b[1:]]
    return minimize(nl,np.zeros(X.shape[1]),jac=gr,method='BFGS').x
for c in np.unique(cfg):
  for s in np.unique(seq[cfg==c]):
    J=np.where((cfg==c)&(seq==s))[0]; b=np.searchsorted(E.get(c,[.08,.13,.25,.45]),L[J],side='right')
    z=np.log(L[J]); z=(z-z.mean())/z.std(); X2=np.c_[np.ones(len(J)),z]; X3=np.c_[X2,z**2]
    for p in np.unique(pn[J]):
        te=pn[J]==p; tr=~te
        smooth[J[te]]=(1/(1+np.exp(np.clip(X2[te]@fit(X2[tr],3-x[J][tr]),-50,50))))**3
        smooth2[J[te]]=(1/(1+np.exp(np.clip(X3[te]@fit(X3[tr],3-x[J][tr]),-50,50))))**3
        for i in np.where(te)[0]:
            m=x[J][tr&(b==b[i])]; q=m.mean()/3; t=np.clip((m*(m-1)).mean()/6,q*q,q)
            band[J[i]]=q**3; BL[J[i]]=t*t/q if q else 0; BU[J[i]]=t-(q-t)**2/(1-q) if q<1 else 1
print('B held-out: indep %.2f lower %.2f upper %.2f'%(band.sum(),BL.sum(),BU.sum()))
print('C independence with a smooth POD curve in crack length, held out: log-linear %.2f, quadratic %.2f'%(smooth.sum(),smooth2.sum()))
y=(x==3)
for n,v in(('band indep',band),('smooth indep',smooth),('smooth quad',smooth2),('midpoint',(BL+BU)/2),('lower',BL),('upper',BU)):print('  Brier %-13s %.5f'%(n,((y-v)**2).mean()))
u=np.unique(pn); G=np.array([[y[pn==p].sum(),band[pn==p].sum(),smooth[pn==p].sum(),BL[pn==p].sum(),BU[pn==p].sum(),smooth2[pn==p].sum()] for p in u])
B=G[R.integers(0,len(u),(10000,len(u)))].sum(1)
for n,k in(('obs-band',1),('obs-smooth',2),('obs-lower',3)): print('  panel bootstrap 95%% %s'%n,np.percentile(B[:,0]-B[:,k],[2.5,97.5]).round(1))
print('  upper-obs',np.percentile(B[:,4]-B[:,0],[2.5,97.5]).round(1))
q=lambda k:np.percentile(B[:,0]-B[:,k],[2.5,97.5]).round(2).tolist()
json.dump({"observed":int(y.sum()),"banded_independent":band.sum(),"smooth_linear":smooth.sum(),"smooth_quadratic":smooth2.sum(),
 "excess_ci95":{"banded":q(1),"smooth_linear":q(2),"smooth_quadratic":q(5)},
 "brier":{"banded":((y-band)**2).mean(),"smooth_linear":((y-smooth)**2).mean(),"smooth_quadratic":((y-smooth2)**2).mean(),"midpoint":((y-(BL+BU)/2)**2).mean()}},
 open("results/smooth_pod.json","w"),indent=1)
