"""Same analysis for the weld panels of Rummel et al. (1975), Tables V-6 to V-9: penetrant only (the only method with
three independent full inspections per sequence; ultrasonic, eddy current and X-ray used one shared recording).
238 fatigue cracks with penetrant observations; configurations 'crown' (V-6, V-7) and 'flush' (V-8, V-9).
Sequences: 1 as machined, 2 after etching, 3 after proof loading. Writes weld_results.json."""
import json, numpy as np, pandas as pd
from scipy.optimize import minimize, linprog
from scipy.stats import norm
W = pd.read_csv("table_V6_V9_penetrant.csv")
rng = np.random.default_rng(1976); B = 4000
def pod_fit(k, a):
    def nll(t):
        p = np.clip(1 / (1 + np.exp(-t[0])) * norm.cdf((np.log(a) - t[1]) / np.exp(t[2])), 1e-9, 1 - 1e-9)
        return -np.sum(k * np.log(p) + (3 - k) * np.log(1 - p))
    r = min((minimize(nll, [c0, np.log(0.08), np.log(0.6)], method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-8, "fatol": 1e-10})
             for c0 in (1, 3, 6)), key=lambda r: r.fun)
    c, la50, s = 1 / (1 + np.exp(-r.x[0])), r.x[1], np.exp(r.x[2])
    return dict(ceiling=c, a50=float(np.exp(la50)), s=s), c * norm.cdf((np.log(a) - la50) / s)
def F2(m1, m2):
    m2 = min(max(m2, m1 ** 2), m1)
    if m2 <= m1 ** 2 + 1e-12 or m1 >= 1 - 1e-12 or m2 >= m1 - 1e-12:
        return None
    y = (m1 - m2) / (1 - m1); wb = (m1 - y) / (1 - y)
    return (np.array([0, m2 / m1]), np.array([1 - m1 ** 2 / m2, m1 ** 2 / m2])), (np.array([y, 1.0]), np.array([1 - wb, wb]))
bands = [(0, 0.08), (0.08, 0.13), (0.13, 0.25), (0.25, 0.45), (0.45, 2.0)]
res = {"n": int(len(W)), "cells": {}}; tot = np.zeros(4); KK, PP, AA = {}, {}, {}
for cfg in ("crown", "flush"):
    D = W[W.config == cfg]; a = D.length_in.values
    for s in (1, 2, 3):
        k = 3 - D[f"P{s}"].values; par, p = pod_fit(k, a); c = f"{cfg}{s}"; KK[c], PP[c], AA[c] = k, p, a
        R2 = np.sum(k * (k - 1)) / np.sum(6 * p ** 2)
        bt = [(lambda i: np.sum(k[i] * (k[i] - 1)) / np.sum(6 * p[i] ** 2))(rng.integers(0, len(k), len(k))) for _ in range(B)]
        obs = int(np.sum(k == 0)); ind = float(np.sum((1 - p) ** 3)); L = U = 0.0
        for lo_, hi_ in bands:
            sel = (a >= lo_) & (a < hi_)
            if not sel.any():
                continue
            kk = k[sel]; nb = sel.sum(); m1, m2 = kk.mean() / 3, np.mean(kk * (kk - 1)) / 6; r = F2(m1, m2)
            if r is None:
                v = nb * ((1 - m1) ** 3 if m2 <= m1 ** 2 + 1e-12 else (1 - m1)); L += v; U += v; continue
            (ua, uw), (la, lw) = r; U += nb * uw @ (1 - ua) ** 3; L += nb * lw @ (1 - la) ** 3
        res["cells"][c] = dict(n=int(len(k)), pod=par, R2=R2, R2_ci=list(np.percentile(bt, [2.5, 97.5])), observed=obs, independent=ind, bounds=[L, U])
        tot += [obs, ind, L, U]
        print(f"{c}: n {len(k)} hits {k.sum()}/{3*len(k)} | R2 {R2:.3f} [{np.percentile(bt,2.5):.3f}, {np.percentile(bt,97.5):.3f}] | "
              f"missed by all 3: {obs} vs independence {ind:.1f}, bounds from pairs [{L:.1f}, {U:.1f}]")
res["total"] = tot.tolist(); print("total", np.round(tot, 1))
# pooled ratio with crack-level bootstrap (cracks resampled within configuration)
def pooled(idx):
    num = den = 0.0
    for cfg in ("crown", "flush"):
        for s in (1, 2, 3):
            c = f"{cfg}{s}"; i = idx[cfg]; num += np.sum(KK[c][i] * (KK[c][i] - 1)); den += np.sum(6 * PP[c][i] ** 2)
    return num / den
nc = {cfg: int((W.config == cfg).sum()) for cfg in ("crown", "flush")}
est = pooled({cfg: np.arange(nc[cfg]) for cfg in nc})
bt = [pooled({cfg: rng.integers(0, nc[cfg], nc[cfg]) for cfg in nc}) for _ in range(B)]
res["pooled"] = [est, *np.percentile(bt, [2.5, 97.5])]; print(f"pooled R2 {est:.3f} [{res['pooled'][1]:.3f}, {res['pooled'][2]:.3f}]")
# by length band, pooled over configurations and sequences
res["bands"] = []
for lo_, hi_ in bands:
    def rb(idx):
        num = den = 0.0
        for c in KK:
            i = idx[c[:-1]]; sel = i[(AA[c][i] >= lo_) & (AA[c][i] < hi_)]
            num += np.sum(KK[c][sel] * (KK[c][sel] - 1)); den += np.sum(6 * PP[c][sel] ** 2)
        return num / den
    e = rb({cfg: np.arange(nc[cfg]) for cfg in nc}); bb = [rb({cfg: rng.integers(0, nc[cfg], nc[cfg]) for cfg in nc}) for _ in range(B)]
    nb = int(((W.length_in >= lo_) & (W.length_in < hi_)).sum())
    res["bands"].append([lo_, hi_, nb, e, *np.percentile(bb, [2.5, 97.5])])
    print(f"band {lo_}-{hi_} in (n={nb}): R2 {e:.2f} [{np.percentile(bb,2.5):.2f}, {np.percentile(bb,97.5):.2f}]")
# across sequences, and cracks missed by all nine
for cfg in ("crown", "flush"):
    for s1, s2 in ((1, 2), (1, 3), (2, 3)):
        k1, k2, p1, p2 = KK[f"{cfg}{s1}"], KK[f"{cfg}{s2}"], PP[f"{cfg}{s1}"], PP[f"{cfg}{s2}"]
        res.setdefault("cross", {})[f"{cfg}{s1}{s2}"] = float(np.sum(k1 * k2) / np.sum(9 * p1 * p2))
    print(cfg, "cross-sequence ratios", {k: round(v, 3) for k, v in res["cross"].items() if k.startswith(cfg)})
allmiss = (W.P1 == 3) & (W.P2 == 3) & (W.P3 == 3); res["missed_all9"] = W[allmiss][["crack", "length_in"]].values.tolist()
print("missed by all 9 penetrant inspections:", res["missed_all9"])
json.dump(res, open("weld_results.json", "w"), indent=1, default=float)
