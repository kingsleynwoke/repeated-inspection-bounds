"""Sampling uncertainty of the ten-inspection bounds: 4,000 exponential reweightings of whole panel groups, all moments recomputed."""
import json, numpy as np
from measured_examples import reps, esc
from panel_analysis import reconcile
d = reconcile(); G = np.random.default_rng(2026); out = {}
for s, meths in (("Panel", "P1 P2 P3 U1 U2 E1 E2".split()), ("Weld", "P1 P2 P3".split())):
    z = d[(d.table == "III4") == (s == "Panel")]; u, ix = np.unique(z.panel, return_inverse=True); W = G.exponential(size=(4000, len(u)))[:, ix]
    for j, m in enumerate(meths):
        k = 3-np.array([int(c[j]) for c in z.codes]); assert len(k) == (139 if s == "Panel" else 238); r = []; bad = 0
        for w in W:
            w = w/w.sum(); mu = w@(k/3), w@(k*(k-1)/6), w@(k*(k-1)*(k-2)/6)
            try: R = reps(mu); r.append((esc(R["lo3"], 10), esc(R["up3"], 10), esc(R["lo2"], 10), esc(R["up2"], 10), (1-mu[0])**10, 1-mu[0]))
            except AssertionError: bad += 1
        r = np.array(r); q = lambda x: np.percentile(x, [2.5, 97.5]).tolist()
        out[f"{s} {m}"] = dict(groups=len(u), infeasible=bad, lo3=q(r[:, 0]), up3=q(r[:, 1]), lo2=q(r[:, 2]), up2=q(r[:, 3]), ind=q(r[:, 4]), min_ratio=float((r[:, 0]/r[:, 4]).min()), lo3_minus_ind_min=float((r[:, 0]-r[:, 4]).min()), miss1_minus_up3=q(r[:, 5]-r[:, 1]))
json.dump(out, open("results/bootstrap_examples.json", "w"), indent=1)
for k, v in out.items(): print(k, {a: np.round(b, 5).tolist() for a, b in v.items()})
