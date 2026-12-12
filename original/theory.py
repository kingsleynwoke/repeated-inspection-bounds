"""Core results for 'what repeated inspections reveal'.

Notation. A flaw has latent detectability V and size path x(t). At run j it is found with probability h(V, x_j),
independently across runs given (V, x) ('local independence'). V is independent of x. The average POD
pbar(x) = E[h(V, x)] is known from capability trials and field verification. D_S(x) = E[prod_{j in S} h(V, x_j)].

Multiplicative family: h = M p(x), M in [0, 1], p = POD of a fully detectable flaw, mu_k = E[M^k],
pbar = mu_1 p. Normalised moments nu_k = mu_k / mu_1^k.
"""
import itertools
import numpy as np
from scipy.optimize import linprog


# ---------- pattern probabilities ----------
def pattern_probs_general(D, r):
    """D: dict frozenset(S) -> D_S for all non-empty S of {0..r-1}. Returns P(pattern) for every pattern
    (tuple of 0/1), by inclusion-exclusion: P(H = h) = sum_{S >= hits} (-1)^{|S|-|hits|} D_S, D_empty = 1."""
    out = {}
    for pat in itertools.product([0, 1], repeat=r):
        hits = frozenset(j for j in range(r) if pat[j])
        rest = [j for j in range(r) if not pat[j]]
        tot = 0.0
        for k in range(len(rest) + 1):
            for extra in itertools.combinations(rest, k):
                S = hits | frozenset(extra)
                tot += (-1) ** k * (1.0 if not S else D[S])
        out[pat] = tot
    return out


def D_multiplicative(atoms, weights, p):
    """D_S for a discrete distribution of M (atoms, weights) and base POD values p (length r)."""
    r = len(p); D = {}
    for k in range(1, r + 1):
        for S in itertools.combinations(range(r), k):
            D[frozenset(S)] = float(np.sum(weights * np.prod([atoms * p[j] for j in S], axis=0)))
    return D


def conditional(probs):
    """Condition pattern probabilities on at least one hit (what field data can show)."""
    z = tuple(0 for _ in next(iter(probs)))
    s = 1.0 - probs[z]
    return {k: v / s for k, v in probs.items() if k != z}


# ---------- risk functionals ----------
def escape_poly(p):
    """Coefficients c_k of prod_j (1 - m p_j) = sum_k c_k m^k."""
    c = np.array([1.0])
    for pj in p:
        c = np.convolve(c, [1.0, -pj])
    return c


def moment_bounds(phi_vals, grid, moments, extra_eq=None):
    """Min and max of int phi dF over distributions F on 'grid' with E[M^k] = moments[k-1] (k = 1..len).
    phi_vals: values of the functional's integrand at the grid points. Returns (lo, hi, argmin F, argmax F)."""
    A = [np.ones_like(grid)] + [grid ** k for k in range(1, len(moments) + 1)]
    b = [1.0] + list(moments)
    if extra_eq is not None:
        for row, val in extra_eq:
            A.append(row); b.append(val)
    lo = linprog(phi_vals, A_eq=np.array(A), b_eq=b, bounds=(0, None), method="highs")
    hi = linprog(-phi_vals, A_eq=np.array(A), b_eq=b, bounds=(0, None), method="highs")
    assert lo.status == 0 and hi.status == 0, (lo.message, hi.message)
    return lo.fun, -hi.fun, lo.x, hi.x


def never_found_bound(mu1, mu2):
    """Largest P(M = 0) given E[M] = mu1, E[M^2] = mu2 (Cauchy-Schwarz; attained by atoms {0, mu2/mu1})."""
    return 1.0 - mu1 ** 2 / mu2


# ---------- model-free bounds from joint tables of successive runs (Paper 2, chain form) ----------
def window_bounds(b, c):
    """Missing all m runs, given all-miss probabilities b_j of windows of k successive runs and c_j of their
    overlaps. Returns (lower, upper)."""
    return max(0.0, float(np.sum(b) - np.sum(c))), float(np.min(b))


def lp_all_miss_bounds(q_single, q_pairs, m):
    """Brute-force LP over all 2^m miss/hit histories matching single and successive-pair miss probabilities.
    q_single[j] = P(miss j); q_pairs[j] = P(miss j and j+1)."""
    hist = list(itertools.product([0, 1], repeat=m))       # 1 = miss
    A, b = [np.ones(len(hist))], [1.0]
    for j in range(m):
        A.append([h[j] for h in hist]); b.append(q_single[j])
    for j in range(m - 1):
        A.append([h[j] * h[j + 1] for h in hist]); b.append(q_pairs[j])
    c = np.array([float(all(h)) for h in hist])
    lo = linprog(c, A_eq=np.array(A, float), b_eq=b, bounds=(0, None), method="highs").fun
    hi = -linprog(-c, A_eq=np.array(A, float), b_eq=b, bounds=(0, None), method="highs").fun
    return lo, hi


# ---------- closed-form two-moment extremes (Chebyshev-Markov-Krein principal representations) ----------
def principal_two_moment(mu1, mu2, b=1.0):
    """For M in [0, b] with E[M] = mu1, E[M^2] = mu2: the two-point distributions with an atom at 0 (upper principal)
    and at b (lower principal). For a functional phi with (-1)^j phi^(j) >= 0 (j = 0..3), such as the probability of
    escaping several runs, prod_k (1 - m p_k), the first gives the largest and the second the smallest value."""
    up = (np.array([0.0, mu2 / mu1]), np.array([1 - mu1**2 / mu2, mu1**2 / mu2]))
    x = (mu1 * b - mu2) / (b - mu1)
    wb = (mu1 - x) / (b - x)
    low = (np.array([x, b]), np.array([1 - wb, wb]))
    return low, up
