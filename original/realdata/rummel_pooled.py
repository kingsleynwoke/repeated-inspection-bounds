"""Pooled re-detection ratio per method and by length band, with crack-level bootstrap intervals."""
import json, numpy as np
exec(open("rummel_analysis.py").read().split("PB = {}")[0])
PB = {c: pod_fit(k)[1] for c, k in K.items()}
bands = [(0, 0.13), (0.13, 0.17), (0.17, 0.21), (0.21, 0.7)]
def R(idx, cells):
    return sum(np.sum(K[c][idx] * (K[c][idx] - 1)) for c in cells) / sum(np.sum(6 * PB[c][idx] ** 2) for c in cells)
out = {}
groups = {"penetrant": ["P1", "P2", "P3"], "ultrasonic": ["U1", "U2"], "eddy current": ["E1", "E2"], "all": list(K)}
for g, cells in groups.items():
    allidx = np.arange(n); est = R(allidx, cells)
    bt = [R(rng.integers(0, n, n), cells) for _ in range(B)]
    row = {"all": [est, *np.percentile(bt, [2.5, 97.5])], "bands": []}
    for lo_, hi_ in bands:
        idx = np.flatnonzero((a >= lo_) & (a < hi_)); e = R(idx, cells)
        bb = [R(rng.choice(idx, idx.size), cells) for _ in range(B)]
        row["bands"].append([lo_, hi_, int(idx.size), e, *np.percentile(bb, [2.5, 97.5])])
    out[g] = row
    print(f"{g:13s} pooled R2 {est:.3f} [{row['all'][1]:.3f}, {row['all'][2]:.3f}] | bands: " +
          "; ".join(f"{b[3]:.2f} [{b[4]:.2f},{b[5]:.2f}]" for b in row["bands"]))
json.dump(out, open("rummel_pooled.json", "w"), indent=1, default=float)
