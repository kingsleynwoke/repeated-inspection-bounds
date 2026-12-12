"""Out-of-sample checks of the risk bounds on Rummel et al. (1975) data, using only order-2 (pair) information.
(1) Within a sequence: cracks missed by all 3 operators, from the first two moments of h in each length band (Theorem 2, p = 1).
(2) Across two sequences: cracks missed by all 6 operators, from pair moments of (h1, h2) (bivariate LP, with the smallest
    moment slack that makes the sample moments feasible). Also checks calibration of the fitted average POD by band."""
import json, numpy as np, pandas as pd
from scipy.optimize import linprog
exec(open("rummel_analysis.py").read().split("PB = {}")[0])          # data, K, pod_fit
PB = {c: pod_fit(k)[1] for c, k in K.items()}
bands = [(0, 0.10), (0.10, 0.13), (0.13, 0.16), (0.16, 0.18), (0.18, 0.21), (0.21, 0.30), (0.30, 0.7)]
def F2(m1, m2):
    m2 = min(max(m2, m1 ** 2), m1)                                   # project onto the feasible set
    if m2 <= m1 ** 2 + 1e-12 or m1 >= 1 - 1e-12 or m2 >= m1 - 1e-12:
        return None
    up = (np.array([0, m2 / m1]), np.array([1 - m1 ** 2 / m2, m1 ** 2 / m2]))
    y = (m1 - m2) / (1 - m1); wb = (m1 - y) / (1 - y)
    return up, (np.array([y, 1.0]), np.array([1 - wb, wb]))
out = {"within": {}, "six": {}, "calibration": {}}
tot = np.zeros(4)
for c, k in K.items():
    obs = int(np.sum(k == 0)); ind_curve = float(np.sum((1 - PB[c]) ** 3)); L = U = I = 0.0
    for lo_, hi_ in bands:
        sel = (a >= lo_) & (a < hi_); kk = k[sel]; nb = sel.sum()
        m1, m2 = kk.mean() / 3, np.mean(kk * (kk - 1)) / 6
        I += nb * (1 - m1) ** 3
        r = F2(m1, m2)
        if r is None:                                                # degenerate: bounds collapse
            v = nb * ((1 - m1) ** 3 if m2 <= m1 ** 2 + 1e-12 else (1 - m1)); L += v; U += v; continue
        (ua, uw), (la, lw) = r
        U += nb * uw @ (1 - ua) ** 3; L += nb * lw @ (1 - la) ** 3
    out["within"][c] = dict(observed=obs, indep_curve=ind_curve, indep_band=I, bounds=[L, U])
    tot += [obs, ind_curve, L, U]
    print(f"{c}: missed by all 3 = {obs:3d} | independence {ind_curve:5.1f} (curve), {I:5.1f} (band means) | bounds from pairs [{L:5.1f}, {U:5.1f}]")
print(f"total: observed {tot[0]:.0f}, independence {tot[1]:.1f}, bounds [{tot[2]:.1f}, {tot[3]:.1f}]")
out["within_total"] = tot.tolist()

G = np.linspace(0, 1, 51); H1, H2 = (x.ravel() for x in np.meshgrid(G, G, indexing="ij"))
A = np.vstack([np.ones_like(H1), H1, H2, H1 ** 2, H2 ** 2, H1 * H2]); f6 = (1 - H1) ** 3 * (1 - H2) ** 3
def lp_slack(f, b, sense):
    nv, nc = A.shape[1], A.shape[0]
    Aeq = np.hstack([A, np.eye(nc), -np.eye(nc)])
    ph1 = linprog(np.r_[np.zeros(nv), np.ones(2 * nc)], A_eq=Aeq, b_eq=b, bounds=(0, None), method="highs")
    tol = ph1.fun + 1e-9
    r = linprog(np.r_[sense * f, np.zeros(2 * nc)], A_ub=np.r_[np.zeros(nv), np.ones(2 * nc)][None, :], b_ub=[tol],
                A_eq=Aeq, b_eq=b, bounds=(0, None), method="highs")
    return sense * r.fun, ph1.fun
for m in ("P", "U", "E"):
    k1, k2 = K[f"{m}1"], K[f"{m}2"]; obs = int(np.sum((k1 == 0) & (k2 == 0)))
    ind = float(np.sum((1 - PB[f"{m}1"]) ** 3 * (1 - PB[f"{m}2"]) ** 3)); L = U = 0.0; sl = 0.0
    for lo_, hi_ in bands:
        sel = (a >= lo_) & (a < hi_); x1, x2 = k1[sel], k2[sel]; nb = sel.sum()
        b = np.r_[1.0, x1.mean() / 3, x2.mean() / 3, np.mean(x1 * (x1 - 1)) / 6, np.mean(x2 * (x2 - 1)) / 6, np.mean(x1 * x2) / 9]
        lo, s1 = lp_slack(f6, b, 1); hi, _ = lp_slack(f6, b, -1); L += nb * lo; U += nb * hi; sl = max(sl, s1)
    out["six"][m] = dict(observed=obs, independent=ind, bounds=[L, U], max_slack=sl)
    print(f"{m}: missed by all 6 operators (seq 1+2) = {obs} | independence {ind:.2f} | bounds from pairs [{L:.1f}, {U:.1f}] (moment slack {sl:.1e})")
for c, k in K.items():
    row = []
    for lo_, hi_ in bands:
        sel = (a >= lo_) & (a < hi_); row.append((round(float(k[sel].mean() / 3), 3), round(float(PB[c][sel].mean()), 3)))
    out["calibration"][c] = row
print("calibration (observed vs fitted mean POD per band):")
for c, r in out["calibration"].items(): print(" ", c, r)
json.dump(out, open("rummel_bounds.json", "w"), indent=1, default=float)
