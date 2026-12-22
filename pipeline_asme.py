"""Section 7 (revised): 36-inch API 5L X52 pipeline driven only by the published ASME B31.12 Code Case 220
fatigue design curves (San Marchi et al., PVP2024-122529, Tables 1 and 2), read in full.

Geometry, flaw, detection and population inputs are unchanged from pipeline_x52.py. Two things change:
the growth law, and the reported risk (failure within 40 years; the annual peak is still reported).
Target: 1e-3 per year averaged over the 40-year horizon, i.e. 40 failures per 1,000 flaws.
Writes results/asme_curves.json, results/asme_sensitivity.csv, results/asme_sweep.csv
"""
from concurrent.futures import ProcessPoolExecutor
import csv, itertools, json, time
import numpy as np
from scipy.optimize import brentq
import pipeline_x52 as m

def rate_cc220(dK, XC, scaled_5p5=True):
    """B31.12 Code Case 220 (hydrogen pressure P_MAX) or, unscaled, Code Case 2938-1 (103 MPa). m/cycle, MPa m^0.5."""
    dK = np.maximum(dK, 1e-6)
    R = m.R_RATIO
    air = 3.8e-12 * (2.88 / (2.88 - R)) ** 3.07 * dK ** 3.07
    g = 0.071 * m.P_MAX ** 0.51 if scaled_5p5 else 1.0
    low = 3.5e-14 * (1 + 0.43 * R) / (1 - R) * dK ** 6.5 * g
    high = 1.5e-11 * (1 + 2.0 * R) / (1 - R) * dK ** 3.66
    return XC * np.maximum(air, np.minimum(low, high))


m.rate_asme = rate_cc220           # used by m.sim_chunk in this process and in every worker

H = m.HORIZON
TARGET = 1e-3 * H * 1e3            # per 1,000 initial flaws within the horizon
SEEDS = list(range(607, 617))
INTERVALS = (1, 2, 3, 4, 5, 7, 10)
SCEN = ([1.0, 0.90, 0.05], [0.68, 0.24, 0.08])
NU = m.NU2_SCENARIO


def two(nu, mu1=m.MU1):
    """Lower and upper two-moment populations."""
    mu2 = nu * mu1 ** 2
    y = (mu1 - mu2) / (1 - mu1)
    w = (mu1 - y) / (1 - y)
    return ([y, 1.0], [1 - w, w]), ([0.0, mu2 / mu1], [1 - 1 / nu, 1 / nu])


def setup(t, R):
    m.T_MM, m.R_RATIO = t, R
    m.HOOP_MAX = m.P_MAX * m.D_MM / (2 * t)
    m.DELTA_SIGMA = m.HOOP_MAX * (1 - R)
    m.A90_M = max(1.0, 0.2 * t) * 1e-3


def risk(tf, P, pop):
    y = m.annual_curve(tf, m.escape_weights(P, *pop)) * 1e3
    return float(y.sum()), float(y.max()), int(y.argmax()) + 1


def paths(seed, mode, depth, nstep=400, n=100_000):
    U = np.random.default_rng(seed).standard_normal((n, 5))
    return m.sim_chunk((U, np.arange(0.0, H, 1.0), mode, m.FREQ_DAILY, depth, nstep))


def main_batch(seed):
    """All schedules and populations for one 100,000-path batch of the base case."""
    setup(11.0, 0.5)
    tf, A, C = paths(seed, "asme_scaled", 0.8)
    r = m.principal_reps()
    pops = {"independent": ([m.MU1], [1.0]), "scenario": SCEN}
    for k in "123":
        pops["lo" + k], pops["up" + k] = r[k]["lower"], r[k]["upper"]
    out = {}
    for d in INTERVALS:
        P = m.pod_matrix(A[:, ::d], C[:, ::d])
        out[str(d)] = {k: (m.annual_curve(tf, m.escape_weights(P, *p)) * 1e3).tolist() for k, p in pops.items()}
    P5 = m.pod_matrix(A[:, ::5], C[:, ::5])
    grid = [risk(tf, P5, p)[0] for nu in NU_GRID for p in two(nu)]
    return out, np.reshape(grid, (-1, 2)).tolist(), float((tf < H).mean())


NU_GRID = np.unique(np.r_[np.linspace(1 + 1e-12, 1 / m.MU1 - 1e-9, 23), NU]).tolist()

CASES = [  # label, wall, R, law, depth limit, nominal POD factor, mu1
    ("Base case", 11.0, .5, "asme_scaled", .8, .90, .90),
    ("Code Case 2938-1 (103 MPa)", 11.0, .5, "asme_unscaled", .8, .90, .90),
    ("Load ratio R = 0.7", 11.0, .7, "asme_scaled", .8, .90, .90),
    ("Wall 12.7 mm", 12.7, .5, "asme_scaled", .8, .90, .90),
    ("Depth limit 70% wall", 11.0, .5, "asme_scaled", .7, .90, .90),
    ("Phi(z) = 0.85", 11.0, .5, "asme_scaled", .8, .85, .90),
    ("Phi(z) = 0.95", 11.0, .5, "asme_scaled", .8, .95, .90),
    ("Ceiling mu1 = 0.85", 11.0, .5, "asme_scaled", .8, .90, .85),
    ("Ceiling mu1 = 0.92", 11.0, .5, "asme_scaled", .8, .90, .92),
]


def case_batch(a):
    (lab, t, R, law, dep, q, mu1), seed = a
    setup(t, R)
    tf, A, C = paths(seed, law, dep)
    row = []
    for d in (1, 5):
        P = m.pod_matrix(A[:, ::d], C[:, ::d], q)
        lo, up = two(NU, mu1)
        row += [risk(tf, P, ([mu1], [1.0]))[0], risk(tf, P, lo)[0], risk(tf, P, up)[0]]
        g = [risk(tf, P, two(nu, mu1)[0])[0] for nu in np.linspace(1 + 1e-12, 1 / mu1 - 1e-9, 12)] if d == 5 else []
    return row, g


def sweep_job(a):
    """Every wall, load ratio and law version, 300,000 paths, common draws; nothing tuned or dropped."""
    t, R, law = a
    setup(t, R)
    parts = [paths(s, law, .8, 300) for s in (4242, 4243, 4244)]
    tf, A, C = (np.concatenate([p[i] for p in parts]) for i in range(3))
    lo, up = two(NU)
    rows = []
    for d in INTERVALS:
        P = m.pod_matrix(A[:, ::d], C[:, ::d])
        v = [risk(tf, P, p) for p in (([m.MU1], [1.0]), lo, up)]
        rows.append([t, R, law, d] + [x for r in v for x in r[:2]])
    return rows


def step_check():
    setup(11.0, 0.5)
    a, b = (paths(101, "asme_scaled", .8, k, 10_000)[0] for k in (400, 800))
    return float(np.max(np.abs(a - b) / np.maximum(b, 1e-12)))


def crossing(nu, y):
    f = lambda x: np.interp(x, nu, y) - TARGET
    return brentq(f, nu[0], nu[-1]) if f(nu[0]) < 0 < f(nu[-1]) else float("nan")


if __name__ == "__main__":
    t0 = time.time()
    se = lambda x: (np.std(x, axis=0, ddof=1) / np.sqrt(len(x))).tolist()
    with ProcessPoolExecutor(6) as ex:
        B = list(ex.map(main_batch, SEEDS))
        curves = {d: {k: np.mean([b[0][d][k] for b in B], axis=0).tolist() for k in B[0][0][d]} for d in B[0][0]}
        cum_se = {d: {k: se([sum(b[0][d][k]) for b in B]) for k in B[0][0][d]} for d in B[0][0]}
        G = np.array([b[1] for b in B])
        cr = [crossing(NU_GRID, g[:, 0]) for g in G]
        json.dump({"n_paths": 1_000_000, "seeds": SEEDS, "target_40y_per_1000": TARGET, "mu": [m.MU1, m.MU2, m.MU3],
                   "nu2": NU, "uninspected_40y": float(np.mean([b[2] for b in B])), "step_rel_400_800": step_check(),
                   "curves_per_1000": curves, "cum_se": cum_se, "nu_grid": NU_GRID, "lo_5y": G.mean(0)[:, 0].tolist(),
                   "up_5y": G.mean(0)[:, 1].tolist(), "nu2_cross_5y": crossing(NU_GRID, G.mean(0)[:, 0]),
                   "nu2_cross_5y_se": se(cr)}, open(m.RES / "asme_curves.json", "w"), indent=1)
        for d in curves:
            print(d, {k: (round(sum(v), 2), round(max(v), 3), int(np.argmax(v)) + 1) for k, v in curves[d].items()}, flush=True)
        print("crossing 5y", crossing(NU_GRID, G.mean(0)[:, 0]), se(cr), round(time.time() - t0), "s", flush=True)
        jobs = [(c, s) for c in CASES for s in SEEDS[:5]]
        R = list(ex.map(case_batch, jobs))
        with open(m.RES / "asme_sensitivity.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("case,ind_1y,lo2_1y,up2_1y,ind_5y,lo2_5y,up2_5y,se_ind_1y,se_lo2_1y,se_up2_1y,se_ind_5y,se_lo2_5y,se_up2_5y,nu2_star_5y".split(","))
            for i, c in enumerate(CASES):
                r = R[5 * i:5 * i + 5]
                v = np.array([x[0] for x in r]); g = np.mean([x[1] for x in r], axis=0)
                row = [c[0], *v.mean(0), *se(v), crossing(np.linspace(1, 1 / c[6], 12), g)]
                w.writerow(row); print([x if isinstance(x, str) else round(x, 4) for x in row], flush=True)
        S = [r for j in ex.map(sweep_job, itertools.product((11., 12.7, 14.3, 15.9, 19.1), (.5, .7), ("asme_scaled", "asme_unscaled"))) for r in j]
    with open(m.RES / "asme_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("wall_mm,R,law,interval_y,ind_40y,ind_peak,lo2_40y,lo2_peak,up2_40y,up2_peak".split(","))
        w.writerows(S)
    flips = [r[:4] + [round(r[4], 2), round(r[6], 2)] for r in S if r[4] < TARGET <= r[6]]
    pk = [r[:4] + [round(r[5], 3), round(r[7], 3)] for r in S if r[5] < 1 <= r[7]]
    print("sweep", len(S), "40y reversals", flips, "peak reversals", pk)
    for d in INTERVALS:
        q = [r[6] / r[4] for r in S if r[3] == d and r[4] >= .1]
        print("ratio lo2/ind", d, len(q), round(min(q), 2), round(float(np.median(q)), 2), round(max(q), 2))
    print("total", round(time.time() - t0), "s")
