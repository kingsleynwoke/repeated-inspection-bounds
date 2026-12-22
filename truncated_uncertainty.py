"""Panel-reweighting uncertainty for the truncated-record test (Section 6.4), refitting everything in each replicate.
Each panel group gets an exponential weight; calibration POD, nu2 and totals are recomputed. 4,000 replicates."""
import json
import numpy as np
from loo.check import bounds
from panel_analysis import observations, reconcile
d = observations(reconcile(), wide=False, drop=()).reset_index(drop=True)
u, pan = np.unique(d.panel.to_numpy().astype(str), return_inverse=True)
K = 3.0 - d.misses.to_numpy(); cell = d.groupby(["group", "method_sequence", "band"]).ngroup().to_numpy()
seq = d.groupby(["group", "method_sequence"]).ngroup().to_numpy()
pc = np.unique(cell * len(u) + pan, return_inverse=True)[1]
def fit(w):
    s = lambda v, g: np.bincount(g, v)[g]
    b = (s(w * K, cell) - s(w * K, pc)) / 3 / (s(w, cell) - s(w, pc))
    b = np.clip(b, 0, 1)
    nu = s(w * K * (K - 1) / 6, seq) / s(w * K / 3 * b, seq)
    lo, hi = bounds(b, np.clip(nu * b * b, b * b, b))
    return np.array([(w * x).sum() for x in ((K == 0) * 1.0, (1 - b) ** 3, lo, hi)])
p = fit(np.ones(len(K))); R = np.random.default_rng(2026)
B = np.array([fit(R.exponential(size=len(u))[pan]) for _ in range(4000)])
c = lambda x: np.percentile(x, [2.5, 97.5]).round(2).tolist()
out = {"totals": dict(zip(("observed", "independent", "lower", "upper"), p.round(2).tolist())),
       "observed_minus_independent": c(B[:, 0] - B[:, 1]), "observed_minus_lower": c(B[:, 0] - B[:, 2]), "upper_minus_observed": c(B[:, 3] - B[:, 0])}
json.dump(out, open("results/truncated_uncertainty.json", "w"), indent=1); print(out)
