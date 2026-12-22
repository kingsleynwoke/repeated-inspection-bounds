"""The main 1974 cracks: three Martin Marietta operators (sequence 2, after chemical milling), then one inspection at General Dynamics Convair.
CR-2369 states that the panels went to General Dynamics right after sequence 2, so sequence 2 is the comparison.
Panels are linked by side, position and length only (match_panels.py), never by hits or misses. The links show a renumbering rule
that 102 of 104 panels follow; the other two are a swapped pair (103, 113), identified by position and length.
Panels that keep both an unlinked crack and an unlinked listed flaw are left out, since the link may have failed there.
A crack on a remaining panel that Convair's table does not list counts as missed there."""
import json,csv,numpy as np,pandas as pd
import match_panels as mp
from match_panels import sp,pn,cost
def rule(p):
    if p in(103,113): return {103:100,113:95}[p]
    if p<=28: return (p+1)//2 if p%2 else p//2+14
    if p<=55: return p//2+14 if p%2==0 else (p-29)//2+42
    if p<=86: return p//2+43 if p%2==0 else (p+55)//2
    return p//2+59 if p%2==0 else (p+87)//2
LOST={(108,3):'1101',(108,4):'0101',(109,1):'1101'} # print lost; penetrant total of Table 4.4-2 leaves these
def b_n(p,s,n):
    """Theorem 2, two moments, n inspections"""
    q=1-p; u=1-2*p+s; lo=np.where(q>1e-12,u*(u/np.where(q>1e-12,q,1))**(n-2),0)
    r=np.where(s>1e-12,p*p/np.where(s>1e-12,s,1),0); hi=np.where(p>1e-12,1-r+r*(1-s/np.where(p>1e-12,p,1))**n,1); return lo,hi
def link():
    M={(f[0],f[1]):LOST.get((f[0],f[1]),f[6]) for f in mp.FLAWS}; R=[]; out=[]
    for p in pn:
        s=rule(p); t,res=cost(pn[p],sp[s]); used={r[2] for r in res if r[1]}; left=len(sp[s])-len(used); un=sum(r[1] is None for r in res)
        if un and left: out.append(p); continue
        for c,_,f,d in res: R.append(dict(crack=c,panel=p,specimen=s,flaw=f or 0,length=mp.S[c-1][0]/1000,**{k:(int(M[s,f][i]) if f else 0) for i,k in enumerate('PUXE')}))
    return pd.DataFrame(R).sort_values('crack'),out
if __name__=='__main__':
    D,out=link(); D.to_csv('data_1973/martin_linked.csv',index=False)
    print('panels left out',out,'| panels',D.panel.nunique(),'cracks',len(D),'not listed by Convair',D[D.flaw==0].crack.tolist())
    H={(r.round,r.crack):r for r in pd.read_csv('data_1974/hits.csv').itertuples()}
    F=[.02,.035,.05,.065,.08,.10,.13,.16,.18,.21,.30]; G=F[5:]; res={'panels_left_out':out,'cracks':len(D)}; rng=np.random.default_rng(2026)
    pan=np.unique(D.panel,return_inverse=True)[1]; W=rng.exponential(size=(2000,pan.max()+1)); th=(D.panel>55).to_numpy(); L=D.length.to_numpy()
    for nm,ed in (('original bands',G),('finer bands',F)):
        g=np.unique(np.digitize(L,ed)*2+th,return_inverse=True)[1]; pc=np.unique(g*1000+pan,return_inverse=True)[1]; tot=np.zeros(6); Bt=0; Bu=0
        for k in 'PUEX':
            h=np.array([[getattr(H[2,c],k+str(j)) for j in(1,2,3)] for c in D.crack]); K=h.sum(1).astype(float); a=(K==0)*1.; b=1-D[k].to_numpy(float)
            def run(w):
                S=lambda v,i:np.bincount(i,v)[i]; n=S(w,g)-S(w,pc); m=lambda v:np.where(n>1e-9,(S(w*v,g)-S(w*v,pc))/np.where(n>1e-9,n,1),S(w*v,g)/np.maximum(S(w,g),1e-12))
                p=m(K/3).clip(0,1); s=np.clip(m(K*(K-1)/6),p*p,p); lo,hi=b_n(p,s,4); return np.array([(w*a*b).sum(),(w*(1-p)**4).sum(),(w*lo).sum(),(w*hi).sum()]),(w*a*S(w*b,g)/S(w,g)).sum()
            r,un=run(np.ones(len(D))); bo=[run(v[pan]) for v in W]; e=np.array([x[0][0]-x[0][1] for x in bo]); u=np.array([x[0][0]-x[1] for x in bo])
            d=dict(missed_by_all_three=int(a.sum()),missed_by_convair=int(b.sum()),missed_by_all_four=int((a*b).sum()),convair_misses_of_those=round((a*b).sum()/a.sum(),3),convair_misses_of_rest=round(((1-a)*b).sum()/(1-a).sum(),3),expected_if_unrelated_within_band=round(un,1),excess_ci=np.percentile(u,[2.5,97.5]).round(1).tolist(),independent_four=round(r[1],1),lower_four=round(r[2],1),upper_four=round(r[3],1))
            res[f'{nm}, {k}']=d; print(nm,k,d)
            if k!='X': tot+=[*r,un,a.sum()]; Bt=Bt+e; Bu=Bu+u
        d=dict(zip(('missed_by_all_four','independent_four','lower_four','upper_four','expected_if_unrelated_within_band','missed_by_all_three'),tot.round(1).tolist())); d['excess_over_independent_ci']=np.percentile(Bt,[2.5,97.5]).round(1).tolist(); d['excess_over_unrelated_ci']=np.percentile(Bu,[2.5,97.5]).round(1).tolist()
        res[f'{nm}, P+U+E']=d; print(nm,'P+U+E',d)
    json.dump(res,open('results/fourth_inspection.json','w'),indent=1)
