"""Crack-level leave-one-out predictions. Uses the supplied Rummel transcriptions."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 51071
REPS = 4000
METRICS = ['events', 'all_missed', 'independent', 'lower', 'upper', 'projection_count',
           'brier_ind', 'brier_mid', 'brier_gain', 'excess', 'obs_minus_lower', 'upper_minus_obs']


def bounds(p, second):
    # p and second refer to hit probabilities. Work with miss probability X = 1-h.
    # Jensen and 0 <= h <= 1 imply p*p <= second <= p.
    adjusted = np.clip(second, p*p, p)
    q = 1 - p
    second_miss = 1 - 2*p + adjusted
    lower = np.divide(second_miss**2, q, out=np.zeros_like(q), where=q > 1e-14)
    upper = second_miss - np.divide((p-adjusted)**2, p, out=np.zeros_like(q), where=p > 1e-14)
    assert np.all(lower <= upper+1e-10) and np.all(lower >= -1e-10) and np.all(upper <= 1+1e-10)
    return lower, upper


def evaluate(hits, weights):
    # One row per distinct crack. All repetitions of its records have the same weight.
    w = weights[..., None]
    den = w.sum(axis=1, keepdims=True)-w
    assert np.all(den > 0)
    def training_mean(values):
        terms = w*values[None, :, :]
        return (terms.sum(axis=1, keepdims=True)-terms)/den
    p = np.clip(training_mean(hits)/3, 0, 1)
    second = training_mean(hits*(hits-1))/6
    lower, upper = bounds(p, second)
    y = (hits[None, :, :]==0)*np.ones_like(p)
    independent = (1-p)**3
    return y, independent, lower, upper, second < p*p-1e-12


def run(coarse=False):
    rng = np.random.default_rng(SEED)
    panels = pd.read_csv(ROOT/'data/table_III4.csv')
    welds = pd.read_csv(ROOT/'data/table_V6_V9_penetrant.csv')
    assert panels.crack.is_unique and welds.crack.is_unique
    groups = {'stiffened': panels, 'crown': welds[welds.config=='crown'], 'flush': welds[welds.config=='flush']}
    records, samples = [], {}
    for cfg, g in groups.items():
        cols = ['P1','P2','P3']
        if cfg == 'stiffened':
            cols += ['U1','U2','E1','E2']
            edges = [.13,.21] if coarse else [.10,.13,.16,.18,.21,.30]
        else:
            edges = [.13,.45] if coarse else [.08,.13,.25,.45]
        bands = np.searchsorted(edges, g.length_in, side='right')
        # Shared exponential multipliers per crack, normalised within each stratum.
        draws = rng.exponential(size=(REPS+1,len(g)))
        draws[0] = 1
        stats = np.zeros((REPS+1,len(METRICS)))
        for b in range(len(edges)+1):
            sel = bands==b
            sub = g.loc[sel]
            hits = 3-sub[cols].to_numpy(dtype=float)
            assert len(sub)>=4 and np.isin(hits,[0,1,2,3]).all()
            weights = draws[:,sel]
            weights /= weights.mean(axis=1,keepdims=True)
            y, ind, lo, hi, project = evaluate(hits,weights)
            # Verify analytic leave-one-out subtraction against explicit removal.
            for i, row in enumerate(sub.itertuples()):
                train = np.delete(hits,i,axis=0)
                ph = train.mean(axis=0)/3
                ref = bounds(ph,(train*(train-1)).mean(axis=0)/6)
                np.testing.assert_allclose([ind[0,i],lo[0,i],hi[0,i]],[(1-ph)**3,*ref],atol=1e-10)
                for j,cell in enumerate(cols):
                    records.append([cfg,row.crack,row.length_in,cell,b,len(train),int(y[0,i,j]),ind[0,i,j],lo[0,i,j],hi[0,i,j],int(project[0,i,j])])
            si=(ind-y)**2
            sm=((lo+hi)/2-y)**2
            for j, field in enumerate([np.ones_like(y),y,ind,lo,hi,project,si,sm,si-sm,y-ind,y-lo,hi-y]):
                stats[:,j] += (field*weights[:,:,None]).sum(axis=(1,2))
        samples[cfg] = stats
    samples['welded'] = samples['crown']+samples['flush']
    samples['pooled'] = samples['stiffened']+samples['welded']
    assert np.allclose(samples['pooled'][0,:2],[1687,138])
    rows = []
    for group, raw in samples.items():
        raw[:,6:9] /= raw[:,[0]]
        for j,key in enumerate(METRICS):
            rows.append([group,key,raw[0,j],*np.percentile(raw[1:,j],[2.5,97.5])])
    table=pd.DataFrame(rows,columns=['group','metric','estimate','weight_p025','weight_p975'])
    details=pd.DataFrame(records,columns=['group','crack','length_in','method_sequence','band_index','training_cracks','all_missed','independent','lower','upper','projected'])
    label='merged' if coarse else 'original'
    table.to_csv(ROOT/f'{label}_summary.csv',index=False,float_format='%.10g')
    details.to_csv(ROOT/f'{label}_predictions.csv',index=False,float_format='%.10g')
    print(label,table.query("group=='pooled'").round(6).to_string(index=False))
    print(details.groupby('group')[['all_missed','independent','lower','upper','projected']].sum())


if __name__ == '__main__':
    run()
    run(coarse=True)
