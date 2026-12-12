"""Repeated-inspection analysis of Rummel et al. (1975), Table III-4 (139 fatigue cracks, integrally stiffened panels).
Each cell: misses among 3 operators who inspected independently (penetrant sequences 1-3; ultrasonic and eddy current
sequences 1-2; in sequence 3 the ultrasonic and eddy current recordings were shared, so those are excluded).
K = hits of 3. For K ~ Bin(3, h) given the crack: E K = 3 E h, E K(K-1) = 6 E h^2, E K1 K2 = 9 E h1 h2 (sequences 1, 2).
Writes rummel_results.json."""
import json, numpy as np, pandas as pd
from scipy.optimize import minimize, linprog
from scipy.stats import norm
d = pd.read_csv("table_III4.csv"); a = d.length_in.values; n = len(d)
rng = np.random.default_rng(1975); B = 4000
CELLS = {"P": (1, 2, 3), "U": (1, 2), "E": (1, 2)}
NAMES = {"P": "penetrant", "U": "ultrasonic", "E": "eddy current"}
K = {f"{m}{s}": 3 - d[f"{m}{s}"].values for m in CELLS for s in CELLS[m]}

def pod_fit(k):
    """Average POD c * Phi((ln a - ln a50)/s) by binomial ML (a marginal fit, valid for the mean under heterogeneity)."""
    def nll(t):
        p = np.clip(1 / (1 + np.exp(-t[0])) * norm.cdf((np.log(a) - t[1]) / np.exp(t[2])), 1e-9, 1 - 1e-9)
        return -np.sum(k * np.log(p) + (3 - k) * np.log(1 - p))
    r = min((minimize(nll, [c0, np.log(0.12), np.log(0.4)], method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-8, "fatol": 1e-10})
             for c0 in (1, 3, 6)), key=lambda r: r.fun)
    c, la50, s = 1 / (1 + np.exp(-r.x[0])), r.x[1], np.exp(r.x[2])
    return dict(ceiling=c, a50=float(np.exp(la50)), s=s), c * norm.cdf((np.log(a) - la50) / s)

PB = {}; res = {"n_cracks": n, "cells": {}}
for c, k in K.items():
    par, PB[c] = pod_fit(k); p = PB[c]
    R2 = np.sum(k * (k - 1)) / np.sum(6 * p ** 2)
    boot = []
    for _ in range(B):
        i = rng.integers(0, n, n); boot.append(np.sum(k[i] * (k[i] - 1)) / np.sum(6 * p[i] ** 2))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    res["cells"][c] = dict(pod=par, hits=int(k.sum()), R2=R2, R2_ci=[lo, hi], missed_all3=int(np.sum(k == 0)),
                           missed_all3_indep=float(np.sum((1 - p) ** 3)))
    print(f"{c}: hits {k.sum()}/{3*n}  R2 {R2:.3f} [{lo:.3f}, {hi:.3f}]  missed by all 3: {np.sum(k==0)} (independence {np.sum((1-p)**3):.1f})")

# size bands: is R2 the same for small and large cracks (multiplicative structure)?
bands = [(0, 0.13), (0.13, 0.17), (0.17, 0.21), (0.21, 0.7)]
res["bands"] = {}
for m in CELLS:
    row = []
    for lo_, hi_ in bands:
        sel = (a >= lo_) & (a < hi_)
        num = sum(np.sum(K[f"{m}{s}"][sel] * (K[f"{m}{s}"][sel] - 1)) for s in CELLS[m])
        den = sum(np.sum(6 * PB[f"{m}{s}"][sel] ** 2) for s in CELLS[m])
        row.append((int(sel.sum()), float(num / den)))
    res["bands"][m] = row
    print(f"{NAMES[m]:12s} R2 by length band {bands}: " + ", ".join(f"{r:.2f} (n={c})" for c, r in row))

# persistence across sequences: same crack, changed condition
res["cross"] = {}
for m in CELLS:
    for s1, s2 in [(1, 2), (1, 3), (2, 3)]:
        if s2 not in CELLS[m]:
            continue
        k1, k2, p1, p2 = K[f"{m}{s1}"], K[f"{m}{s2}"], PB[f"{m}{s1}"], PB[f"{m}{s2}"]
        Rx = np.sum(k1 * k2) / np.sum(9 * p1 * p2)
        boot = []
        for _ in range(B):
            i = rng.integers(0, n, n); boot.append(np.sum(k1[i] * k2[i]) / np.sum(9 * p1[i] * p2[i]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res["cross"][f"{m}{s1}{s2}"] = dict(R=Rx, ci=[lo, hi])
        print(f"{NAMES[m]:12s} across sequences {s1}-{s2}: ratio {Rx:.3f} [{lo:.3f}, {hi:.3f}]")

# missed by every operator in two sequences (6 inspections): observed, independence, and sharp bounds from pair moments
G = np.linspace(0, 1, 41); H1, H2 = np.meshgrid(G, G, indexing="ij"); H1, H2 = H1.ravel(), H2.ravel()
def bounds6(k1, k2):
    """Sharp bounds on E[(1-h1)^3 (1-h2)^3] over joint laws of (h1, h2) on [0,1]^2 with the pair moments
    E h1, E h2, E h1^2, E h2^2, E h1 h2 estimated from the operators (order-2 information only)."""
    mom = [np.mean(k1) / 3, np.mean(k2) / 3, np.mean(k1 * (k1 - 1)) / 6, np.mean(k2 * (k2 - 1)) / 6, np.mean(k1 * k2) / 9]
    A = np.vstack([np.ones_like(H1), H1, H2, H1 ** 2, H2 ** 2, H1 * H2]); b = np.r_[1.0, mom]
    f = (1 - H1) ** 3 * (1 - H2) ** 3
    lo = linprog(f, A_eq=A, b_eq=b, bounds=(0, None), method="highs"); hi = linprog(-f, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    return (lo.fun if lo.success else np.nan), (-hi.fun if hi.success else np.nan), lo.success and hi.success
res["six"] = {}
for m, (s1, s2) in [("P", (1, 2)), ("U", (1, 2)), ("E", (1, 2))]:
    k1, k2, p1, p2 = K[f"{m}{s1}"], K[f"{m}{s2}"], PB[f"{m}{s1}"], PB[f"{m}{s2}"]
    obs = int(np.sum((k1 == 0) & (k2 == 0))); ind = float(np.sum((1 - p1) ** 3 * (1 - p2) ** 3))
    L = U = 0.0; ok = True
    for lo_, hi_ in bands:
        sel = (a >= lo_) & (a < hi_); l, u, s_ = bounds6(k1[sel], k2[sel]); L += sel.sum() * l; U += sel.sum() * u; ok &= s_
    res["six"][m] = dict(observed=obs, independent=ind, bounds=[L, U], feasible=bool(ok))
    print(f"{NAMES[m]:12s} missed by all 6 operators (seq {s1}+{s2}): observed {obs}, independence {ind:.2f}, bounds from pairs [{L:.1f}, {U:.1f}]")
# largest share never found (h = 0 in both sequences would be needed); per method, never found across all independent inspections
for m in CELLS:
    allmiss = np.all([K[f"{m}{s}"] == 0 for s in CELLS[m]], axis=0)
    res.setdefault("never", {})[m] = dict(count=int(allmiss.sum()), cracks=d.crack.values[allmiss].tolist(), lengths=a[allmiss].tolist())
    print(f"{NAMES[m]:12s} missed by all {3*len(CELLS[m])} independent inspections: {allmiss.sum()} cracks, lengths {np.round(a[allmiss],3).tolist()}")
json.dump(res, open("rummel_results.json", "w"), indent=1, default=float)
