"""Application: inspection interval for the hydrogen X65 pipeline of paper two (EMAT tool), when some cracks are
persistently harder to detect. Reuses paper two's crack histories (same model, same seed).
Detection at run k: M * p_k, with p_k the EMAT POD (depth and length) of a fully detectable crack and M in [0, 1]
the crack's detectability; field average POD pbar = mu1 * p with ceiling mu1 = 0.9 (assumed).
For a distribution F of M, the annual failure probability is linear in F:
  p_n(F) = int phi_n(m) dF(m),  phi_n(m) = E[ prod_{k: t_k < t_f} (1 - m p_k) 1{n-1 <= t_f < n} ].
Sharp bounds on the peak annual value given the moments that r runs reveal follow from linear programmes over F.
Usage: python app_intervals.py [Nsamp]"""
import sys, json, numpy as np
from scipy.optimize import linprog
src = open("d6_deliverable_inspection_interval.py").read().split("peaks = {}")[0]
NS = sys.argv[1] if len(sys.argv) > 1 else "150000"
sys.argv = [sys.argv[0], NS, "2.0", "appl"]
g = {"__name__": "appl"}; exec(src, g)
data, LR, times, TOOLS, Phi, annual = (g[k] for k in ("data", "LR", "times", "TOOLS", "Phi", "annual"))
tf, aI, cI = data["H2"]; L = LR["H2"]                       # hydrogen: plain Monte Carlo, L = 1

def base_pod(delta, tool="EMAT (gas line)", s=0.4):
    T = TOOLS[tool]; a50, l50 = T["a90"] * np.exp(-1.2816 * s), T["l90"] * np.exp(-1.2816 * s)
    cols = np.flatnonzero(np.isclose(np.mod(times + 1e-9, delta), 0, atol=1e-6) | (times == 0))
    A, C = aI[:, cols].astype(float), cI[:, cols].astype(float)
    valid = ~np.isnan(A) & (times[cols][None, :] < tf[:, None])
    A, C = np.where(valid, A, 1e-9), np.where(valid, C, 1e-9)
    return np.where(valid, Phi(np.log(A / a50) / s) * Phi(np.log(2 * C / l50) / s), 0.0)

MGRID = np.unique(np.r_[np.linspace(0, 1, 401), 0.05, 0.9])
YEARS = np.arange(1, 41)

def phi_matrix(p):
    """phi[n, i]: annual failure probability in year n if every crack had detectability MGRID[i]."""
    out = np.zeros((YEARS.size, MGRID.size))
    yr = np.floor(tf).astype(int)                            # failure in year yr+1
    fail = tf < 40
    for i, m in enumerate(MGRID):
        esc = np.prod(1 - m * p, axis=1) * L
        out[:, i] = np.bincount(yr[fail], weights=esc[fail], minlength=40)[:40] / tf.size
    return out

def bounds(phi, moments):
    """Sharp lower and upper bounds on the peak annual failure probability over F on MGRID with given moments."""
    k = len(moments)
    Aeq = np.vstack([np.ones_like(MGRID)] + [MGRID ** j for j in range(1, k + 1)]); beq = np.r_[1.0, moments]
    up = max(-linprog(-phi[n], A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs").fun for n in range(YEARS.size))
    # lower bound of the peak: minimise t subject to phi_n . F <= t for all n
    c = np.r_[np.zeros(MGRID.size), 1.0]
    A_ub = np.hstack([phi, -np.ones((YEARS.size, 1))])
    Aeq2 = np.hstack([Aeq, np.zeros((Aeq.shape[0], 1))])
    lo = linprog(c, A_ub=A_ub, b_ub=np.zeros(YEARS.size), A_eq=Aeq2, b_eq=beq, bounds=(0, None), method="highs").fun
    return lo, up

MU1 = 0.9
# true population (unknown to the operator): 8% of cracks almost never found (M = 0.05), the rest at 0.9 or 1.0
TRUE_AT, TRUE_W = np.array([1.0, 0.9, 0.05]), np.array([0.68, 0.24, 0.08])
assert abs(TRUE_W @ TRUE_AT - MU1) < 1e-12
mu2, mu3 = TRUE_W @ TRUE_AT ** 2, TRUE_W @ TRUE_AT ** 3
print(f"true population: nu2 = {mu2 / MU1**2:.4f}, nu3 = {mu3 / MU1**3:.4f}; largest nu2 possible with ceiling 0.9: {1/MU1:.4f}")
deltas = [0.5, 1, 2, 3, 4, 5]
res = {"deltas": deltas, "rows": {}}
for d in deltas:
    p = base_pod(d); phi = phi_matrix(p)
    i_ind = np.argmin(np.abs(MGRID - MU1))
    ind = phi[:, i_ind].max()                                 # every crack equally detectable: independent runs
    truth = sum(w * phi[:, np.argmin(np.abs(MGRID - a))] for a, w in zip(TRUE_AT, TRUE_W)).max()
    b1 = bounds(phi, [MU1])                                   # average POD only (no repeat-run information)
    b2 = bounds(phi, [MU1, mu2])                              # two runs: nu2 known
    b3 = bounds(phi, [MU1, mu2, mu3])                         # three runs: nu2, nu3 known
    res["rows"][str(d)] = dict(independent=ind, truth=truth, avg_only=b1, two_runs=b2, three_runs=b3)
    print(f"Delta {d:>3} y | independent {ind:.2e} | truth {truth:.2e} | average POD only [{b1[0]:.2e}, {b1[1]:.2e}] | "
          f"two runs [{b2[0]:.2e}, {b2[1]:.2e}] | three runs [{b3[0]:.2e}, {b3[1]:.2e}]", flush=True)
json.dump(res, open("app_intervals.json", "w"), indent=1)
