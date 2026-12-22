"""Independent check written from the paper text and the source digit files only (imports none of the authors' code)."""
import re,numpy as np
from scipy.optimize import linprog,minimize
R=np.random.default_rng(1)
# ---- A. Theorem 2 by LP, r=1..3, general unequal p_k
g=np.linspace(0,1,2001)
def form(mu,r):
    m1=mu[0]
    if r==1: return ([m1],[1.]),([0,1],[1-m1,m1])
    m2=mu[1]
    if r==2:
        y=(m1-m2)/(1-m1); w=(m1-y)/(1-y); return ([y,1],[1-w,w]),([0,m2/m1],[1-m1**2/m2,m1**2/m2])
    m3=mu[2]; c=np.polynomial.polynomial.polyroots([m1*m3-m2**2, -(m3-m1*m2), m2-m1**2]) 
    t=np.sort(c.real); w=(m1-t[0])/(t[1]-t[0]); xi=(m2-m3)/(m1-m2); wx=(m1-m2)/(xi*(1-xi)); w1=m1-wx*xi
    return (list(t),[1-w,w]),([0,xi,1],[1-wx-w1,wx,w1])
worst={1:0,2:0,3:0}; viol=0
for _ in range(150):
    r=int(R.integers(1,4)); at=R.integers(0,2001,5); w=R.dirichlet(np.ones(5)); mu=[(g[at]**k@w) for k in range(1,r+1)]
    P=R.random((4,int(R.integers(2,12)))); a=R.random(4)
    f=lambda x:(a[:,None]*np.prod(1-P[:,:,None]*np.asarray(x,float)[None,None,:],axis=1)).sum(0)
    A=np.vstack([g**k for k in range(r+1)]); b=[1]+mu
    lo=linprog(f(g),A_eq=A,b_eq=b,method='highs').fun; hi=-linprog(-f(g),A_eq=A,b_eq=b,method='highs').fun
    (xl,wl),(xu,wu)=form(mu,r); l=f(xl)@np.array(wl); u=f(xu)@np.array(wu)
    worst[r]=max(worst[r],abs(l-lo),abs(u-hi)); viol+= not(l-1e-9<=f(g[at])@w<=u+1e-9)
print('A LP vs closed form, worst abs diff',worst,'truth outside bounds',viol)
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
u=np.unique(pn); G=np.array([[y[pn==p].sum(),band[pn==p].sum(),smooth[pn==p].sum(),BL[pn==p].sum(),BU[pn==p].sum()] for p in u])
B=G[R.integers(0,len(u),(10000,len(u)))].sum(1)
for n,k in(('obs-band',1),('obs-smooth',2),('obs-lower',3)): print('  panel bootstrap 95%% %s'%n,np.percentile(B[:,0]-B[:,k],[2.5,97.5]).round(1))
print('  upper-obs',np.percentile(B[:,4]-B[:,0],[2.5,97.5]).round(1))
