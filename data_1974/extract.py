import sys,json,numpy as np
sys.path.insert(0,sys.argv[2])
from PIL import Image
from scipy import ndimage as nd
D=sys.argv[1]
T0=np.array([478,564,652,742,832,920,1010,1096,1186,1278,1366,1455,1548,1632,1722])
PG={71:(1,46),72:(47,96),73:(97,141),74:(142,191),75:(192,241),76:(242,291),77:(292,328)}
P={1:PG,2:{78:(1,41),79:(42,96),80:(97,141),81:(142,191),82:(192,241),83:(242,291),84:(292,328)},3:{85:(1,41),86:(42,96),87:(97,141),88:(142,191),89:(192,241),90:(242,291),91:(292,328)}}
def clean(p):
    g=np.array(Image.open(f'{D}/page{p}.png').convert('L')); a=g<170
    run=nd.binary_opening(a,np.ones((45,1))); a&=~nd.binary_dilation(run,np.ones((3,5)))
    lab,n=nd.label(a,np.ones((3,3))); sz=nd.sum(a,lab,range(1,n+1)); a&=~np.isin(lab,np.where(sz<6)[0]+1); return a
def comps(a):
    b=nd.binary_dilation(a,np.ones((3,17))); lab,n=nd.label(b); E=[]
    for i,s in enumerate(nd.find_objects(lab),1):
        m=a[s]&(lab[s]==i)
        if m.sum()<18: continue
        y,x=np.where(m); h=np.ptp(y)+1; w=np.ptp(x)+1
        if h>45 or h<6 or w>75: continue
        E.append((s[1].start+x.min(),s[1].start+x.max(),s[0].start+y.mean(),h,w,m.sum()))
    return np.array(E,float)
def page(p,n):
    E=comps(clean(p)); out=[]
    hit=E[(E[:,4]>43)&(E[:,4]<64)]
    sh=max(range(-40,41,2),key=lambda s:sum((np.abs(hit[:,1]-t-s)<8).sum() for t in T0)); T=T0+sh
    # vertical range from crack-number column
    y0=180 if p not in(71,78,85) else 300
    for t in T:
        q=hit[np.abs(hit[:,1]-t)<22]; c=np.median(q[:,1]) if len(q)>4 else t
        S=E[(E[:,1]>c-72)&(E[:,0]>c-85)&(E[:,1]<c+16)&(E[:,2]>y0)]; S=S[np.argsort(S[:,2])]
        rows=[]
        for e in S:
            if rows and e[2]-rows[-1][0]<9: r=rows[-1]; r[1]=max(r[1],e[1]); r[2]+=e[5]; r[3]=min(r[3],e[0])
            else: rows.append([e[2],e[1],e[5],e[0]])
        out.append((c,rows))
    return out
if __name__=='__main__':
    for s in P:
        for p,(a,b) in P[s].items():
            o=page(p,b-a+1); print(s,p,b-a+1,[len(r) for c,r in o])
