"""Audit the archived tables, projections and held-out predictions without new simulations."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from loo.check import bounds

root=Path(__file__).resolve().parent
for f in (root/'loo/data').glob('*.csv'):
    assert f.read_bytes()==(root/'original/realdata'/f.name).read_bytes()
for scheme, expected in [('original',[52.638005,124.128980,156.910915,380]),('merged',[41.795903,119.280791,158.191619,220])]:
    d=pd.read_csv(root/f'loo/{scheme}_predictions.csv')
    assert len(d)==1687 and d.all_missed.sum()==138
    assert not d.duplicated(['group','crack','method_sequence']).any()
    assert d.groupby(['group','crack']).all_missed.max().sum()==70
    assert len(d.groupby(['group','crack']))==377
    assert np.all(d.lower<=d.upper+1e-10)
    np.testing.assert_allclose(d[['independent','lower','upper','projected']].sum(),expected,atol=1e-5)
    tab=pd.read_csv(root/f'loo/{scheme}_summary.csv')
    data=tab[tab.group=='pooled'].set_index('metric').estimate
    diff=(d.all_missed-d.independent)**2-(d.all_missed-(d.lower+d.upper)/2)**2
    assert abs(diff.mean()-data['brier_gain'])<1e-9
    if scheme=='original':
        g=d.groupby(['group','method_sequence']).sum(numeric_only=True)
        assert len(g)==13 and sum(g.all_missed<g.lower)==3 and sum(g.all_missed>g.upper)==0
        assert d.training_cracks.min()==6 and d.training_cracks.max()==36
# Random finite populations should satisfy the analytic bounds, including endpoints.
rng=np.random.default_rng(7464)
m=rng.random((1000,6))
m[0]=0
m[1]=1
w=rng.dirichlet(np.ones(6),len(m))
lower,upper=bounds((m*w).sum(1),(m**2*w).sum(1))
actual=((1-m)**3*w).sum(1)
assert np.all((actual>=lower-1e-10)&(actual<=upper+1e-10))
curves=json.loads((root/'results/x52_curves.json').read_text())
assert sum(len(x) for g in curves['curves'].values() for x in g.values())==2240
for g in curves['curves'].values():
    lo1, lo2, lo3 = np.array(g['lo1']), np.array(g['lo2']), np.array(g['lo3'])
    up1, up2, up3 = np.array(g['up1']), np.array(g['up2']), np.array(g['up3'])
    truth = np.array(g['truth'])
    assert np.all(lo1 <= lo2 + 1e-11) and np.all(lo2 <= lo3 + 1e-11)
    assert np.all(lo3 <= truth + 1e-11) and np.all(truth <= up3 + 1e-11)
    assert np.all(up3 <= up2 + 1e-11) and np.all(up2 <= up1 + 1e-11)
app=pd.read_csv(root/'results/x52_sensitivity.csv')
baseline=app[app.setting.str.startswith('Baseline')].iloc[0]
c2=curves['curves']['2']
for col,key in [('ind_peak','independent'),('lo2_peak','lo2'),('scen_peak','truth'),('up2_peak','up2')]:
    assert abs(baseline[col]-1000*max(c2[key]))<1e-10
rep=json.loads((root/'results/x52_replication.json').read_text())
assert np.all(np.diff(rep['lo_peak'])>=-1e-11) and np.all(np.diff(rep['up_peak'])>=-1e-11)
assert 1.0 < rep['nu2_cross'] < rep['nu2_scenario']
print('OK. Two prediction tables, 1,000 moment checks, all 2,240 X52 annual probabilities, nested bounds and sensitivity.')

# Reconcile table counts and independently reconstruct all panel-omission predictions.
from threshold_test import compute
from panel_analysis import observations
src=root/'source'
inv=pd.read_csv(src/'inventory.csv',dtype={'codes':str})
a=inv.groupby('table').agg(n=('crack','size'),analysed=('panel','count'),blocks=('panel','nunique'))
assert a.values.tolist()==[[139,139,43],[90,54,33],[70,58,29],[116,108,31],[18,18,3]]
assert (inv.codes.eq('---')==inv.panel.isna()).all()
for tag,expected in [('panel',[51.96010674,123.98008065,156.59466197,373]),
                     ('merged',[41.52796126,119.23102874,158.00345862,228])]:
    z=pd.read_csv(src/(tag+'_predictions.csv'))
    obs=observations(inv.dropna(),wide=(tag=='merged'))
    idx=['group','panel','crack','method_sequence','band']
    v=z.merge(obs,on=idx,validate='1:1')
    assert len(v)==len(obs)==len(z)==1687
    assert (v.misses.eq(3)==v.all_missed).all() and v.all_missed.sum()==138
    assert v.groupby(['group','crack']).all_missed.max().sum()==70
    block=['group','method_sequence','band']
    def leave_panel_sum(vec):
        return vec.groupby([v[i] for i in block]).transform('sum')-vec.groupby([v[i] for i in block+['panel']]).transform('sum')
    n=leave_panel_sum(pd.Series(np.ones(len(v))))
    assert np.array_equal(n,v.training_cracks)
    q=leave_panel_sum(v.misses)/(3*n)
    t=np.maximum(q**2,leave_panel_sum(v.misses*(v.misses-1))/(6*n))
    np.testing.assert_allclose(q**3,v.independent,atol=1e-10)
    np.testing.assert_allclose((t*t/q).fillna(0),v.lower,atol=1e-10)
    np.testing.assert_allclose((t-(q-t)**2/(1-q)).fillna(1),v.upper,atol=1e-10)
    np.testing.assert_allclose(v[['independent','lower','upper','projected']].sum(),expected,atol=1e-7)
    if tag=='panel':
        influence=leave_panel_sum(1/n)
        np.testing.assert_allclose(v.influence,influence)
        assert abs(influence[v.group!='stiffened'].max()-13/11)<1e-12
        h=v.groupby(['group','method_sequence'])[['lower','upper','all_missed']].sum()
        assert list(h.index[h.all_missed<h.lower])==[('flush','P1'),('flush','P2')]
        assert (h.all_missed<=h.upper).all()
        assert abs(((v.all_missed-v.independent)**2).mean()-.06571572)<1e-8
        assert abs(((v.all_missed-(v.lower+v.upper)/2)**2).mean()-.06277488)<1e-8
gains=pd.read_csv(src/'weighted_gain.csv').gain
assert len(gains)==4000
np.testing.assert_allclose(np.percentile(gains,[2.5,97.5]),[-.00332402,.00459403],atol=1e-8)
test=compute(__import__("json").load(open(src.parent/"results"/"asme_curves.json"))["nu2_cross_5y"])
np.testing.assert_allclose(test,pd.read_csv(src/'test_design.csv'),atol=1e-10)
assert list(test.critical_count[::2])==[151,1434,7074]
assert all(test.critical_count[1::2].to_numpy() > test.critical_count[::2].to_numpy())
# Verify monotonicity of the two extremal expectations for variable second moments.
for mean in (.02,.33,.79,.9,.98):
    second=np.linspace(mean**2,mean,201)
    left=(mean-second)/(1-mean)
    right=second/mean
    for _ in range(10):
        p=rng.random(8)
        def risk(m):
            return np.prod(1-np.asarray(m)[...,None]*p,axis=-1)
        low=((1-mean)*risk(left)+(mean-left)*risk(1))/(1-left)
        high=1+(risk(right)-1)*mean/right
        assert (low<=high+1e-11).all()
        assert min(np.diff(low).min(),np.diff(high).min())>=-1e-11
print('OK. Row inventory, holdouts, sensitivity, moment monotonicity and two-stratum tests.')
