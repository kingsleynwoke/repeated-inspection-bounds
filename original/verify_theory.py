"""Checks of every formula against brute force or raw simulation. Prints PASS/FAIL lines."""
import itertools
import numpy as np
from scipy.stats import norm
from theory import (pattern_probs_general, D_multiplicative, conditional, escape_poly, moment_bounds,
                    never_found_bound, window_bounds, lp_all_miss_bounds)

rng = np.random.default_rng(7)
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name)

# 1. inclusion-exclusion pattern formula against direct enumeration (multiplicative, 3 runs)
atoms, w = np.array([0.0, 0.4, 1.0]), np.array([0.1, 0.3, 0.6]); p = np.array([0.3, 0.5, 0.8])
P = pattern_probs_general(D_multiplicative(atoms, w, p), 3)
direct = {pat: float(np.sum(w * np.prod([atoms * p[j] if pat[j] else 1 - atoms * p[j] for j in range(3)], axis=0)))
          for pat in itertools.product([0, 1], repeat=3)}
ok("pattern probabilities = direct enumeration", max(abs(P[k] - direct[k]) for k in P) < 1e-14)

# 2. identification: two distributions with equal mu1, mu2 give identical conditional 2-run data at any p1, p2,
#    and differ with 3 runs.  A: two-class; B: share never found (atoms {0, mu2/mu1}).
A_at, A_w = np.array([1.0, 0.3]), np.array([0.7, 0.3])
mu1, mu2 = A_w @ A_at, A_w @ A_at ** 2
B_at = np.array([0.0, mu2 / mu1]); B_w = np.array([1 - mu1 ** 2 / mu2, mu1 ** 2 / mu2])
ok("B has same mu1, mu2", abs(B_w @ B_at - mu1) < 1e-14 and abs(B_w @ B_at ** 2 - mu2) < 1e-14)
ok("B attains the never-found bound", abs(B_w[0] - never_found_bound(mu1, mu2)) < 1e-14)
d2 = d3 = 0
for _ in range(200):
    pp = np.sort(rng.uniform(0.05, 1.0, 3))
    cA = conditional(pattern_probs_general(D_multiplicative(A_at, A_w, pp[:2]), 2))
    cB = conditional(pattern_probs_general(D_multiplicative(B_at, B_w, pp[:2]), 2))
    d2 = max(d2, max(abs(cA[k] - cB[k]) for k in cA))
    cA3 = conditional(pattern_probs_general(D_multiplicative(A_at, A_w, pp), 3))
    cB3 = conditional(pattern_probs_general(D_multiplicative(B_at, B_w, pp), 3))
    d3 = max(d3, max(abs(cA3[k] - cB3[k]) for k in cA3))
ok(f"two runs cannot separate A and B (max diff {d2:.1e})", d2 < 1e-13)
ok(f"three runs can (max diff {d3:.3f})", d3 > 1e-3)

# 3. identification formula: D_12 recovered from conditional data and known average POD
pp = np.array([0.4, 0.7]); C = conditional(pattern_probs_general(D_multiplicative(A_at, A_w, pp), 2))
pbar = mu1 * pp
D12 = pbar[0] * C[(1, 1)] / (C[(1, 0)] + C[(1, 1)])          # P(H2 | H1) * P(H1)
ok("D_12 identified from conditional patterns + average POD", abs(D12 - mu2 * pp[0] * pp[1]) < 1e-14)

# 4. escape polynomial
pp = rng.uniform(0, 1, 5); m = 0.37
ok("escape polynomial", abs(np.polyval(escape_poly(pp)[::-1], m) - np.prod(1 - m * pp)) < 1e-14)

# 5. moment bounds: escape over k runs given (mu1, mu2) contains both A and B values, and with 2 runs collapses
grid = np.unique(np.r_[np.linspace(0, 1, 2001), A_at, B_at])
for k in (2, 3, 5):
    pp = np.full(k, 0.8); phi = np.prod(1 - grid[:, None] * pp, axis=1)
    lo, hi, _, _ = moment_bounds(phi, grid, [mu1, mu2])
    vA = A_w @ np.prod(1 - A_at[:, None] * pp, axis=1); vB = B_w @ np.prod(1 - B_at[:, None] * pp, axis=1)
    inside = lo - 1e-9 <= min(vA, vB) and max(vA, vB) <= hi + 1e-9
    ok(f"k = {k}: A {vA:.4f}, B {vB:.4f} within [{lo:.4f}, {hi:.4f}]" + (" (collapses)" if k == 2 else ""),
       inside and (k != 2 or hi - lo < 1e-7))

# 6. model-free chain bounds, Eq. (windowbounds) with k = 2, against brute-force LP over all histories
worst = 0
for _ in range(60):
    mm = rng.integers(2, 7); q = rng.uniform(0.05, 0.95, mm)
    s = np.array([rng.uniform(max(0, q[j] + q[j + 1] - 1), min(q[j], q[j + 1])) for j in range(mm - 1)])
    lo, hi = window_bounds(s, q[1:-1]) if mm > 2 else (s[0], s[0])
    lo2, hi2 = lp_all_miss_bounds(q, s, mm)
    worst = max(worst, abs(lo - lo2), abs(hi - hi2))
ok(f"chain bounds = LP over histories (60 cases, max diff {worst:.1e})", worst < 1e-8)

# 7. raw simulation: flaws with sizes, growth, latent M; only flaws found at least once are seen.
#    The re-detection ratio estimates nu_2 = mu2 / mu1^2 for both A and B, without knowing N or the size law.
def simulate(at, wt, N, g=1.25, a50=1.91, sp=0.4, sizing=0.0, runs=2, seed=0):
    r = np.random.default_rng(seed)
    a = np.exp(np.log(2.0) + 0.5 * r.standard_normal(N))
    M = r.choice(at, size=N, p=wt)
    sizes = np.stack([a * g ** j for j in range(runs)], 1)
    pbase = norm.cdf((np.log(sizes) - np.log(a50)) / sp)
    H = r.uniform(size=(N, runs)) < M[:, None] * pbase
    meas = sizes * np.exp(sizing * r.standard_normal((N, runs)))
    seen = H.any(1)
    return H[seen], meas[seen], sizes[seen]

def redetection_ratio(H, meas, mu1, g=1.25, a50=1.91, sp=0.4):
    """Found in run 1 -> expected re-finds in run 2 from the average POD at the predicted size, and the reverse."""
    pbar = lambda x: mu1 * norm.cdf((np.log(x) - np.log(a50)) / sp)
    f1, f2 = H[:, 0], H[:, 1]
    num = 2 * np.sum(f1 & f2)
    den = np.sum(pbar(meas[f1, 0] * g)) + np.sum(pbar(meas[f2, 1] / g))
    return num / den
nu2 = mu2 / mu1 ** 2
for name, at, wt in (("A", A_at, A_w), ("B", B_at, B_w)):
    H, meas, _ = simulate(at, wt, 2_000_000, seed=1)
    R = redetection_ratio(H, meas, mu1)
    ok(f"re-detection ratio, population {name}: {R:.4f} vs nu2 {nu2:.4f}", abs(R - nu2) < 0.01)
# identical observable distributions for A and B (pattern shares by size band)
HA, mA, _ = simulate(A_at, A_w, 2_000_000, seed=2); HB, mB, _ = simulate(B_at, B_w, 2_000_000, seed=3)
def table(H, m):
    bands = np.digitize(m[:, 0] * np.where(H[:, 0], 1, 1), [1.5, 2.5, 3.5]); out = []
    for bnd in range(4):
        sel = bands == bnd; n = sel.sum()
        out.append([np.mean(H[sel, 0] & ~H[sel, 1]), np.mean(~H[sel, 0] & H[sel, 1]), np.mean(H[sel, 0] & H[sel, 1])])
    return np.array(out)
dt = np.abs(table(HA, mA) - table(HB, mB)).max()
ok(f"raw-simulated pattern shares by size band agree for A and B (max diff {dt:.4f}, Monte Carlo noise)", dt < 0.01)
print(f"  flaws seen: A {len(HA)}, B {len(HB)} of 2,000,000 present (B hides a share never found: {B_w[0]:.3f})")

# 8. closed-form principal representations reproduce the LP bounds for many random cases
from theory import principal_two_moment
worst = 0
for _ in range(100):
    at = rng.uniform(0, 1, 4); wt = rng.dirichlet(np.ones(4)); m1, m2 = wt @ at, wt @ at**2
    k = rng.integers(3, 8); pp = rng.uniform(0.05, 1, k)
    (la, lw), (ua, uw) = principal_two_moment(m1, m2)
    g2 = np.unique(np.r_[np.linspace(0, 1, 4001), la, ua])
    phi = np.prod(1 - g2[:, None] * pp, axis=1)
    lo, hi, _, _ = moment_bounds(phi, g2, [m1, m2])
    vlo = lw @ np.prod(1 - la[:, None] * pp, axis=1); vhi = uw @ np.prod(1 - ua[:, None] * pp, axis=1)
    worst = max(worst, abs(lo - vlo), abs(hi - vhi))
ok(f"closed-form extremes = LP bounds (100 random cases, max diff {worst:.1e})", worst < 1e-7)
