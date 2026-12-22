import sys,json,numpy as np
sys.path.insert(0,sys.argv[2])
import extract as X
from PIL import Image,ImageDraw
Y0={71:310,78:350,85:350,79:130,86:130}
D=sys.argv[1]; H={}; flags=[]
src=open(sys.argv[2]+'/extract.py').read()
def cols(p,n):
    E=X.comps(X.clean(p)); hit=E[(E[:,4]>43)&(E[:,4]<64)]
    sh=max(range(-40,41,2),key=lambda s:sum((np.abs(hit[:,1]-t-s)<8).sum() for t in X.T0)); out=[]
    for j,t in enumerate(X.T0+sh):
        q=hit[np.abs(hit[:,1]-t)<22]; c=np.median(q[:,1]) if len(q)>4 else t
        S=E[(E[:,1]>c-72)&(E[:,0]>c-85)&(E[:,1]<c+16)&(E[:,2]>Y0.get(p,180))]; S=S[np.argsort(S[:,2])]; R=[]
        for e in S:
            if R and e[2]-R[-1][0]<9: r=R[-1]; r[1]=max(r[1],e[1]); r[2]+=e[5]; r[3]=min(r[3],e[0])
            else: R.append([e[2],e[1],e[5],e[0]])
        out.append((c,R))
    return out
XY={}; CL={}; FILL=[]
for s in X.P:
    A=np.full((329,15),-1)
    for p,(a,b) in X.P[s].items():
        n=b-a+1; CL[p]=X.clean(p); o=cols(p,n); im=Image.open(f'{D}/page{p}.png').convert('L')
        good=[k for k,(c,R) in enumerate(o) if len(R)==n]
        for j,(c,R) in enumerate(o):
            if len(R)!=n:
                # align with nearest complete column, offset estimated by medians of nearest matches
                g=min(good,key=lambda k:abs(k-j)); ref=np.array([r[0] for r in o[g][1]]); y=np.array([r[0] for r in R])
                best=None
                for off in np.arange(-22,22.5,.5):
                    d=np.abs(y[:,None]-(ref+off)[None]).min(1); v=np.minimum(d,8).sum()
                    if best is None or v<best[0]-1e-9 or (abs(v-best[0])<1e-9 and abs(off)<abs(best[1])): best=(v,off)
                ref=ref+best[1]; idx=[int(np.abs(ref-v).argmin()) for v in y]; N=[None]*n
                for i,r in zip(idx,R):
                    if N[i] is None or r[2]>N[i][2]: N[i]=r
                miss=[i for i in range(n) if N[i] is None]; ex=[i for i in set(idx) if idx.count(i)>1]
                for i in miss+ex: flags.append((s,p,j,a+i,'missing' if i in miss else 'double',float(ref[i]),float(c)))
                R=N
            for i,r in enumerate(R):
                if r is None:
                    y=float(ref[i]); d=CL[p][max(0,int(y)-8):int(y)+9,int(c)-34:int(c)+14]; k=int(d.sum()); A[a+i,j]=1 if k>110 else 0; FILL.append((s,p,j,a+i,k)); XY[(s,a+i,j)]=(y,float(c)); continue
                XY[(s,a+i,j)]=(float(r[0]),float(c))
                e=r[1]-c; w=r[1]-r[3]
                A[a+i,j]=1 if w>=33 else 0
                if A[a+i,j]==2 or (w<=22 and e>-13): flags.append((s,p,j,a+i,f'odd end {e:.0f} w {w} ink {r[2]:.0f}',float(r[0]),float(c)))
    for i in range(1,329):
        for j in (6,7,8):
            if (A[i,j]>0)!=(A[i,j+3]>0): flags+=[(s,0,j,i,'length and depth differ')]
    H[s]=A[1:]
    print('seq',s,'unread',(A[1:]==-1).sum(),'unsure',(A[1:]==2).sum())
    for k,m in enumerate(('X-ray','penetrant','US length','US depth','eddy')):
        B=(A[1:,3*k:3*k+3]>0); print('  ',m,'at least one',B.any(1).sum(),'all three',B.all(1).sum(),'each',B.sum(0))
np.savez(sys.argv[2]+'/raw.npz',**{f's{k}':v for k,v in H.items()}); json.dump(flags,open(sys.argv[2]+'/flags.json','w'))
print(len(flags)); print('filled',FILL); print([f[:5] for f in flags if f[4] in('double','length and depth differ')])

json.dump([[*k,*v] for k,v in XY.items()],open(sys.argv[2]+'/positions.json','w'))
