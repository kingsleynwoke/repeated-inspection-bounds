"""Reconcile observations with the source and hold out all cracks with a common panel label."""
from pathlib import Path
import numpy as np
import pandas as pd
from loo.check import bounds

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'source'
METHODS = ['P1','P2','P3','U1','U2','E1','E2']
TABLE = {45:'III4',46:'III4',47:'III4',105:'V6',106:'V6',107:'V7',108:'V7',
         109:'V8',110:'V8',111:'V8',112:'V9'}
FINE = {'stiffened':[100,130,160,180,210,300], 'weld':[80,130,250,450]}
WIDE = {'stiffened':[130,210], 'weld':[130,450]}

def reconcile():
    panel = {}
    for line in (SRC/'panels.txt').read_text().splitlines():
        table,*blocks = line.split()
        for block in blocks:
            label,ids=block.split('=')
            ids=list(map(int,ids.split('-')))
            for i in range(ids[0],ids[-1]+1):
                assert (table,i) not in panel
                panel[table,i]=table+'-'+label
    dimensions={i for t,i in panel if t=='III4'}
    assert set(range(1,147))-dimensions=={45,96,134}
    data=[]
    for name,file in [('III4','III4'),('weld','V6_V9_penetrant')]:
        old=pd.read_csv(ROOT/f'loo/data/table_{file}.csv').set_index('crack')
        found=set()
        for line in (SRC/(name+'.txt')).read_text().splitlines():
            if len(line.split())==1:
                page=int(line)
                continue
            key,inch,code=line.split()
            i=int(key)
            assert i not in found
            found.add(i)
            t=TABLE[page]
            cfg='stiffened' if t=='III4' else ('crown' if t in ['V6','V7'] else 'flush')
            if code=='---':
                assert i not in old.index and name=='weld'
                data.append([page,t,cfg,i,int(inch),None,code])
                continue
            assert len(code)==(7 if name=='III4' else 3)
            assert (name=='III4' or old.loc[i,'table']==t)
            assert round(old.loc[i,'length_in']*1000)==int(inch)
            assert all(old.loc[i,c]==int(z) for c,z in zip(METHODS,code))
            data.append([page,t,cfg,i,int(inch),panel[t,i],code])
        assert set(old.index)<=found
        if name=='III4':
            assert dimensions-found=={39,64,72,116} and not found-dimensions
        else:
            assert found-set(old.index)==set(range(201,227))|set(range(252,263))|set(range(264,275))|set(range(701,709))
    d=pd.DataFrame(data,columns=['page','table','group','crack','mils','panel','codes'])
    assert len(d)==433 and d.panel.notna().sum()==377
    print(d.groupby('table').agg(rows=('crack','size'),analysed=('panel','count'),blocks=('panel','nunique')))
    d.to_csv(SRC/'inventory.csv',index=False)
    return d.dropna().copy()

def observations(data,wide=False,drop=()):
    rows=[]
    for r in data.itertuples():
        edges=(WIDE if wide else FINE)['stiffened' if r.table=='III4' else 'weld']
        band=np.searchsorted(edges,r.mils,side='right')
        for c,x in zip(METHODS,r.codes):
            if (r.table,r.crack,c) not in drop:
                rows.append([r.group,r.panel,r.crack,c,band,int(x)])
    return pd.DataFrame(rows,columns=['group','panel','crack','method_sequence','band','misses'])

def predict(d,draws=0):
    # Shared random weight for all records of a given panel, across bands and sequences.
    labels,ix=np.unique(d.panel,return_inverse=True)
    wt=np.random.default_rng(12837).exponential(size=(draws+1,len(labels)))
    wt[0]=1.
    stats=np.zeros((draws+1,4))
    records=[]
    for (cfg,c,b),sub in d.groupby(['group','method_sequence','band']):
        x=sub.misses.to_numpy()
        w=wt[:,ix[sub.index]]
        y=(x==3).astype(float)
        for label,g in sub.groupby('panel'):
            test=(sub.panel==label).to_numpy()
            train=~test
            assert train.sum()>0
            den=w[:,train].sum(1)
            def avg(v):
                return np.sum(w[:,train]*v[train],axis=1)/den
            p=np.clip(avg((3.-x)/3),0,1)
            s=avg((3.-x)*(2.-x)/6)
            lo,hi=bounds(p,s)
            ind=(1-p)**3
            # Verify against the miss-moment expression separately, with explicit removal.
            q=x[train].mean()/3
            t=np.clip(np.mean(x[train]*(x[train]-1))/6,q*q,q)
            low=t*t/q if q else 0
            high=t-(q-t)**2/(1-q) if q<1 else 1
            np.testing.assert_allclose([ind[0],lo[0],hi[0]],[q**3,low,high],atol=1e-12)
            scores=(ind[:,None]-y[test])**2-(((lo+hi)/2)[:,None]-y[test])**2
            stats[:,0]+=w[:,test].sum(1)
            stats[:,1]+=(scores*w[:,test]).sum(1)
            stats[:,2]+=(w[:,test]*(y[test]-ind[:,None])).sum(1)
            stats[:,3]+=(w[:,test]*y[test]).sum(1)
            for r in g.itertuples():
                influence=sum(1/(len(sub)-k) * k for other,k in sub.panel.value_counts().items() if other!=label)
                records.append([cfg,r.crack,c,label,b,train.sum(),int(r.misses==3),ind[0],lo[0],hi[0],
                                int(s[0]<p[0]**2-1e-12),influence])
    result=pd.DataFrame(records,columns=['group','crack','method_sequence','panel','band','training_cracks',
                    'all_missed','independent','lower','upper','projected','influence'])
    assert len(result)==len(d) and stats[0,0]==len(d)
    if draws:
        print('Weighted gain percentiles',np.percentile(stats[1:,1]/stats[1:,0],[2.5,97.5]))
        np.savetxt(SRC/'weighted_gain.csv',stats[1:,1]/stats[1:,0],header='gain',comments='',fmt='%.12g')
    return result

def run():
    data=reconcile()
    totals=[]
    for tag,wide,omit in [('panel',False,()),('merged',True,()),('omit136',False,[('III4',136,'P3')]),
                          ('omit_both',False,[('III4',136,'P3'),('III4',93,'P2')]),
                          ('omit_four',False,[('III4',136,'P3'),('III4',93,'P2'),('V8',538,'P2'),('V6',38,'P2')])]:
        z=predict(observations(data,wide,omit),4000 if tag=='panel' else 0)
        cols=['all_missed','independent','lower','upper','projected']
        if tag=='panel':
            print(z.groupby('group')[cols].sum())
            print(z.groupby(['group','method_sequence'])[cols].sum().to_string())
            print('Training size',z.training_cracks.min(),z.training_cracks.max())
            print('Four largest influences, welded',z[z.group!='stiffened'].influence.nlargest(4).to_list())
        err1=(z.all_missed-z.independent)**2
        err2=(z.all_missed-(z.lower+z.upper)/2)**2
        totals.append([tag,len(z),*z[cols].sum(),err1.mean(),err2.mean(),(err1-err2).mean()])
        if tag in ['panel','merged']:
            z.to_csv(SRC/(tag+'_predictions.csv'),index=False,float_format='%.12g')
    frame=pd.DataFrame(totals,columns=['variant','n',*cols,'ind_brier','mid_brier','gain'])
    print(frame.to_string(index=False))
    frame.to_csv(SRC/'summary.csv',index=False,float_format='%.12g')

if __name__=='__main__':
    run()
