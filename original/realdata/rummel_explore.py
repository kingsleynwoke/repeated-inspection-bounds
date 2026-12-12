"""First look at Rummel et al. (1975) Table III-4: hits among 3 independent operators per crack, method and sequence."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
d = pd.read_csv("table_III4.csv")
a = d.length_in.values
def fit(K, a):
    """Average POD pbar(a) = c * Phi((ln a - ln a50)/s), binomial ML on K hits of 3 (marginal fit)."""
    def nll(t):
        c, la50, s = 1 / (1 + np.exp(-t[0])), t[1], np.exp(t[2])
        p = np.clip(c * norm.cdf((np.log(a) - la50) / s), 1e-9, 1 - 1e-9)
        return -np.sum(K * np.log(p) + (3 - K) * np.log(1 - p))
    best = min((minimize(nll, [c0, np.log(0.12), np.log(0.4)], method="Nelder-Mead", options={"maxiter": 4000}) for c0 in (1, 3, 6)), key=lambda r: r.fun)
    c, la50, s = 1 / (1 + np.exp(-best.x[0])), best.x[1], np.exp(best.x[2])
    return c, np.exp(la50), s, (lambda x: c * norm.cdf((np.log(x) - la50) / s))
print(f"{len(d)} cracks, length {a.min():.3f} to {a.max():.3f} in")
for m, seqs in (("P", (1, 2, 3)), ("U", (1, 2)), ("E", (1, 2))):
    for s in seqs:
        K = 3 - d[f"{m}{s}"].values
        c, a50, sd, pb = fit(K, a); p = pb(a)
        R2 = np.sum(K * (K - 1)) / np.sum(6 * p ** 2); R3 = np.sum(K * (K - 1) * (K - 2)) / np.sum(6 * p ** 3)
        miss3, exp3 = np.sum(K == 0), np.sum((1 - p) ** 3)
        print(f"{m}{s}: ceiling {c:.3f}, a50 {a50:.3f} in, s {sd:.2f} | hits {K.sum()}/{3*len(K)} | R2 {R2:.3f}, R3 {R3:.3f} | "
              f"missed by all 3: {miss3} vs {exp3:.1f} under independence")
