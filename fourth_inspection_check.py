"""Checks of fourth_inspection.py: printed totals, and three choices of panels."""
import io,json,contextlib,numpy as np,pandas as pd,csv
import match_panels as mp, fourth_inspection as f
M=[(*x[:6],f.LOST.get((x[0],x[1]),x[6])) for x in mp.FLAWS]
PRINT={(1,55):[((15,65),142,(103,135,5,38)),((70,150),64,(64,64,27,61)),((235,340),28,(28,28,24,28))],(56,118):[((18,95),54,(36,53,0,43)),((100,185),49,(46,49,1,49)),((220,395),36,(36,36,8,36)),((460,970),34,(34,34,30,34))]}
same=0; dif=[]
for (a,b),g in PRINT.items():
    for (lo,hi),n,t in g:
        r=[x for x in M if a<=x[0]<=b and lo<=x[5]<=hi]
        for i,k in enumerate('PUXE'):
            c=sum(x[6][i]=='1' for x in r); same+=c==t[i]
            if c!=t[i]: dif.append((a,lo,k,c,t[i]))
        if len(r)!=n: print('number of flaws',a,lo,len(r),n)
print('totals equal',same,'different',dif)
H={r.crack:r for r in pd.read_csv('data_1974/hits.csv').itertuples() if r.round==2}
ok={int(r['panel']) for r in csv.DictReader(open('data_1973/matches.csv')) if r['accepted']=='1'}
MM={(x[0],x[1]):x[6] for x in M}; rows=[]
for p in mp.pn:
    for c,_,fl,d in mp.cost(mp.pn[p],mp.sp[f.rule(p)])[1]: rows.append((c,p,mp.S[c-1][0]/1000,*[int(MM[f.rule(p),fl][i]) if fl else 0 for i in (0,1,3)],fl is not None))
A=pd.DataFrame(rows,columns='crack panel length P U E linked'.split()); D=f.link()[0]
R=dict(totals_equal=int(same),totals_different=len(dif)); F=[.02,.035,.05,.065,.08,.10,.13,.16,.18,.21,.30]
for nm,d in (('main',A[A.panel.isin(D.panel)]),('uniquely linked panels',A[A.panel.isin(set(D.panel)&ok)]),('all panels, linked cracks',A[A.linked]),('all panels, unlinked counted as missed',A)):
    o=[]
    for k in 'PUE':
        a=np.array([sum(getattr(H[c],k+str(j)) for j in(1,2,3))==0 for c in d.crack]); b=(d[k]==0).to_numpy(); L=[]
        for ed in (F[5:],F):
            g=np.unique(np.digitize(d.length,ed)*2+(d.panel>55),return_inverse=True)[1]; L.append((np.bincount(g,a)*np.bincount(g,b)/np.bincount(g)).sum())
        o.append((a.sum(),(a&b).sum(),(~a&b).sum(),(~a).sum(),*L))
    o=np.array(o).sum(0); R[nm]=dict(cracks=len(d),missed_by_three=int(o[0]),also_by_convair=int(o[1]),rest_missed=int(o[2]),rest=int(o[3]),unrelated=o[4].round(1),unrelated_fine=o[5].round(1)); print(nm,R[nm])
json.dump(R,open('results/fourth_inspection_check.json','w'),indent=1)
