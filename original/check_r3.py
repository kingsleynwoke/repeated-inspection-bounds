"""Check: with three moments the extremes of E prod(1 - M p_k) are the two principal representations."""
import numpy as np
from theory import moment_bounds
rng = np.random.default_rng(3)
def reps3(m1, m2, m3):
    xi = (m2 - m3) / (m1 - m2); wxi = (m1 - m2) / (xi * (1 - xi)); w1 = m1 - wxi * xi
    up = (np.array([0, xi, 1.0]), np.array([1 - wxi - w1, wxi, w1]))
    c = np.linalg.solve([[1, m1], [m1, m2]], [-m2, -m3])        # t^2 + c1 t + c0 orthogonal
    t = np.sort(np.roots([1, c[1], c[0]])).real
    w = np.linalg.solve([[1, 1], [t[0], t[1]]], [1, m1])
    return up, (t, w)
worst = 0
for _ in range(60):
    at = rng.uniform(0, 1, 4); w = rng.dirichlet(np.ones(4))
    m = [w @ at ** k for k in (1, 2, 3)]
    (ua, uw), (la, lw) = reps3(*m)
    assert np.all(uw > -1e-12) and np.all(lw > -1e-12)
    grid = np.unique(np.r_[np.linspace(0, 1, 2001), ua, la])
    p = rng.uniform(0.2, 0.95, rng.integers(2, 9))
    phi = lambda x: np.prod(1 - np.outer(x, p), axis=1)
    lo, hi, _, _ = moment_bounds(phi(grid), grid, m)
    worst = max(worst, abs(hi - uw @ phi(ua)), abs(lo - lw @ phi(la)))
print(f"three moments: LP extremes vs principal representations, max diff {worst:.2e}")
