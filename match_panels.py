"""Match the 1974 panels (Martin's numbers) to the specimens in Convair's table (other numbers) by side, position and length.
Hits and misses are NOT used. Each panel may be turned over or rotated. Writes data_1973/matches.csv."""
import sys,itertools,numpy as np,csv
from scipy.optimize import linear_sum_assignment as lsa
sys.path[:0]=['data_1973','data_1974']
from martin_panels import FLAWS; from positions_xy import XY; from cracks import S,P
CAP=12.
sp={}
for f in FLAWS: sp.setdefault(f[0],[]).append(f)
pn={}
for i,s in enumerate(S):
    if s[0]: pn.setdefault(P[i+1],[]).append((i+1,XY[i][0],XY[i][1],XY[i][2],s[0]))
def cost(a,b):
    """a: 1974 cracks, b: Convair flaws -> best (cost, pairs) over the orientations"""
    best=(1e9,None)
    L=np.array([[((x[4]-f[5])/(8+.06*x[4]))**2 for f in b] for x in a])
    for sw,fy in itertools.product((0,1),(0,1)):
        C=np.full((len(a),len(b)),1e3)
        for fxA,fxB in itertools.product((0,1),(0,1)):
            for i,x in enumerate(a):
                for j,f in enumerate(b):
                    if (x[1]=='A')!=((f[2]=='F')!=bool(sw)): C[i,j]=1e3; continue
                    y=.5*f[3]-.25; y=10-y if fy else y; c=L[i,j]+((x[3]-y)/.3)**2
                    if f[4] is not None: X=.5*f[4]-.25; X=3.5-X if (fxA if x[1]=='A' else fxB) else X; c+=((x[2]-X)/.35)**2
                    C[i,j]=c
            D=np.minimum(C,CAP); D=np.hstack([D,np.full((len(a),len(a)),CAP)]); r,q=lsa(D); t=D[r,q].sum()
            if t<best[0]-1e-9: best=(t,[(a[i][0],b[j][0],b[j][1],D[i,j]) if j<len(b) and D[i,j]<CAP else (a[i][0],None,None,CAP) for i,j in zip(r,q)])
    return best
if __name__=='__main__':
    out=[]
    for lo,hi in((1,55),(56,118)):
        A=[p for p in pn if lo<=p<=hi]; Q=[s for s in sp if lo<=s<=hi]; print(len(A),'panels',len(Q),'specimens')
        R={(p,s):cost(pn[p],sp[s]) for p in A for s in Q}; big=lambda p,s:R[p,s][0]
        M=np.array([[big(p,s) for s in Q]+[CAP*len(pn[p])]*len(A) for p in A]); r,q=lsa(M)
        for i,j in zip(r,q):
            p=A[i]; n=len(pn[p]); row=sorted((M[i,k],Q[k]) for k in range(len(Q))); col=sorted((M[k,j],A[k]) for k in range(len(A))) if j<len(Q) else []
            s=Q[j] if j<len(Q) else None; t=M[i,j]; alt=min([v for v,k in row if k!=s][0],[v for v,k in col if k!=p][0] if len(col)>1 else 1e9)
            res=R[p,s][1] if s else []; k=sum(x[1] is not None for x in res); ok=s is not None and k>=1 and M[i,j]<=CAP*n and (row[0][1]==s) and row[1][0]-t>=6
            print(p,'->',s,'cost',round(t,1),'cracks',n,'paired',k,'next',round(row[1][0],1),row[1][1],'OK' if ok else '--')
            for x in res: out.append((x[0],p,s,x[2],round(x[3],2),int(ok)))
    w=csv.writer(open('data_1973/matches.csv','w',newline='')); w.writerow('crack panel specimen flaw cost accepted'.split()); w.writerows(sorted(out))
    print('accepted panels',len({o[1] for o in out if o[5]}),'cracks in them',sum(o[5] for o in out),'paired',sum(o[5] and o[3] is not None for o in out))
