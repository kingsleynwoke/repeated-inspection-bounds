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
curves=json.loads((root/'original/app/app_curves.json').read_text())
assert sum(len(x) for g in curves['curves'].values() for x in g.values())==2240
for g in curves['curves'].values():
    for k in '123':
        assert np.all(np.array(g['lo'+k])<=np.array(g['truth'])+1e-11)
        assert np.all(np.array(g['up'+k])>=np.array(g['truth'])-1e-11)
app=pd.read_csv(root/'original/app/sensitivity.csv')
baseline=app[(app.setting=='default')&(app.marginal_at_nominal==.9)].iloc[0]
for k,raw in [('year1','truth'),('year2_ind','independent'),('year2_scenario','truth')]:
    assert abs(baseline[k]-1000*curves['curves']['1'][raw][0 if k=='year1' else 1])<1e-11
print('OK. Two prediction tables, 1,000 moment checks, all 2,240 annual probabilities and baseline sensitivity.')
