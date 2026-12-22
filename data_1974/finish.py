"""Corrections made by eye against the scan, then hits.csv (1 = found, 0 = missed)."""
import numpy as np,sys
z=np.load('raw.npz'); A={s:z[f's{s}'].copy() for s in(1,2,3)}
def setcol(s,j,a,b,hits): A[s][a-1:b,j]=0; A[s][np.array(sorted(hits))-1,j]=1
R=lambda a,b:set(range(a,b+1))
setcol(1,13,242,291,R(242,291)-{243,250,251,256,270,276,278,279,280,286,288})
setcol(3,0,192,241,{192,195,208,212,214,218,219,223,230,236,239}|R(200,205))
setcol(3,1,192,241,{192,195,199,206,207,208,212,217,218,219,222,223,232,238,239}|R(200,205))
setcol(3,2,192,241,{192,208,209,217,218,219,225,233,235,238,239,241}|R(200,205))
for s,j,i in((1,7,197),(1,10,197),(2,6,133),(2,9,133),(3,7,41),(3,10,41)): A[s][i-1,j]=0
# second reading, every cell looked at on the marked scans (second_reading.py)
for q,j,i in((1,4,282),(2,4,73),(2,5,188),(3,2,99),(3,1,245)): A[q][i-1,j]=0
setcol(2,0,317,328,{318,323,326})
N='X1 X2 X3 P1 P2 P3 U1 U2 U3 D1 D2 D3 E1 E2 E3'.split()
P={1:(51,20,262,143,280,236,259,154),2:(197,113,295,240,302,220,284,199),3:(207,137,293,254,298,240,287,241)}
for s in A:
    B=A[s]>0; r=[]
    for k in(0,1,2,4): b=B[:,3*k:3*k+3]; r+=[int(b.any(1).sum()),int(b.all(1).sum())]
    print('round',s,'read   ',r,'\n        printed',list(P[s]),' length/depth disagree',int((B[:,6:9]!=B[:,9:12]).sum()))
with open('hits.csv','w') as f:
    f.write('round,crack,'+','.join(N)+'\n')
    for s in A:
        for i in range(328): f.write(f'{s},{i+1},'+','.join(str(int(v)) for v in A[s][i])+'\n')
