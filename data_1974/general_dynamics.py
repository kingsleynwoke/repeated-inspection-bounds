"""Tables 16 and 17 of NASA CR-2369 (116 General Dynamics cracks): sizes typed from the scan, hits read from the scan by ink at the last digit of each cell.
python general_dynamics.py <folder with page94.png, page95.png, page96.png, 1875 px wide> [folder for marked pages]. Writes hits_gd.csv (1 = found)."""
import sys,numpy as np
A="""A1 22 111|A2 34 288 290|A3 68|A5 352 362 98 86|A4 90 173|A6 84 104 64 352 334|A7 59|A8 48 69 372 89|A9 75 362 78|A10 80|A11 85 356 69|A12 85|A14 27 318|A15 75 85 94 384|A16 81 91 36 372 326|A18 96 65 64 89|A20 197|A21 129 370 81 370 67|A23 342|A24 62 340 69 296"""
B="""B1 478 510 116|B2 118 109 472 504 512|B3 512 134 458 458 498|B4 444 465 506|B5 522|B6 426 474 123 143|B7 490 149|B9 534 190 470 157|B10 460 478|B11 520|B12 478|B13 144 526|B14 124 508 492 474 524|B15 145|B17 121 482 442 506|B18 530 512 496 144|B20 534 478 530 143 124|B21 534 140 520|B22 135 550 137|B24 538 144"""
S={}
for t,n0 in ((A,401),(B,501)):
    n=n0
    for g in t.split('|'):
        p,*l=g.split()
        for v in l: S[n]=(p,int(v)); n+=1
    assert n-n0==(56 if n0==401 else 60),n
L94,R94=(529,600,672,848,918,988),(1262,1333,1404,1580,1650,1721)
L95,R95=(445,516,587,763,833,904),(1167,1238,1310,1486,1557,1627)
L96,R96=(468,540,611,787,858,929),(1196,1266,1338,1513,1585,1656)
Q=[('X',401,94,L94,225,756),('P',401,94,L94,794,1323),('U',401,94,R94,225,757),('D',401,94,R94,796,1325),('E',401,95,L95,425,955),
   ('X',501,95,R95,429,996),('P',501,96,L96,135,709),('U',501,96,L96,748,1320),('D',501,96,R96,133,708),('E',501,96,R96,746,1318)]
if __name__=='__main__':
    from PIL import Image,ImageDraw
    H={c:{} for c in S}; low=[]; im={p:Image.open(f'{sys.argv[1]}/page{p}.png').convert('L') for p in(94,95,96)}; mk={p:im[p].convert('RGB') for p in im}
    for m,n0,p,R,y0,y1 in Q:
        a=np.array(im[p])<150; n=28 if n0==401 else 30
        for i in range(n):
            y=y0+(y1-y0)*i/(n-1)
            for j,x in enumerate(R):
                k=int(a[int(y-6):int(y+7),x-21:x+2].sum()); h=int(k>=22); H[n0+2*i+j//3][m,j%3]=h
                if 8<=k<45: low.append((m,n0+2*i+j//3,j%3+1,k))
                ImageDraw.Draw(mk[p]).rectangle((x-62,y-9,x+4,y+9),outline=(0,90,255) if h else (255,0,0),width=1 if h else 2)
    print('doubtful ink:',low)
    H[456]['X',1]=0; H[455]['U',1]=0  # by eye: the table border touches these two zeros
    P={('X',4):(25,10),('U',4):(51,48),('E',4):(52,38),('P',4):(53,39),('X',5):(36,21),('U',5):(60,57),('E',5):(59,46),('P',5):(60,43)}
    for s in(4,5):
        for m in'XPUDE':
            v=np.array([[H[c][m,k] for k in range(3)] for c in S if c//100==s]); print(s,m,'any',v.any(1).sum(),'all',v.all(1).sum(),'printed',P.get((m,s)))
    print('length/depth differ',[(c,k+1) for c in S for k in range(3) if H[c]['U',k]!=H[c]['D',k]])
    with open('hits_gd.csv','w') as f:
        f.write('crack,panel,length,'+','.join(m+str(k) for m in'XPUE' for k in(1,2,3))+'\n')
        for c in S: f.write(f'{c},{S[c][0]},{S[c][1]/1000},'+','.join(str(H[c][m,k]) for m in'XPUE' for k in range(3))+'\n')
    if len(sys.argv)>2:
        for p in mk: mk[p].save(f'{sys.argv[2]}/gd{p}.png')
