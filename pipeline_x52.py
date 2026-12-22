"""Section 7 pipeline decision study: 36-inch API 5L X52 hydrogen transmission pipeline
driven by the physics-derived frequency-dependent Modified Paris' Law of Nwokebirinwa & Peschka (2026).

Produces:
  - results/x52_curves.json       (250,000 paths, 7 schedules x 8 moment models x 40 years)
  - results/x52_replication.json  (1,000,000 fresh paths, Delta = 2 yr nu2-crossing curve)
  - results/x52_sensitivity.csv   (250,000 paths, one-at-a-time growth/POD/limit sensitivity)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import time
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

# 36-inch API 5L X52 hydrogen transmission pipeline (matching Paper 6, Section 4.5)
D_MM = 914.0
T_MM = 11.0
P_MAX = 5.5                 # MPa
R_RATIO = 0.5
HOOP_MAX = P_MAX * D_MM / (2.0 * T_MM)      # 228.5 MPa (0.60 SMYS)
DELTA_SIGMA = HOOP_MAX * (1.0 - R_RATIO)    # 114.25 MPa
E_MPA = 207e3
D_L = 1.27e-2               # mm^2/s (API 5L X52 pure BCC lattice diffusivity)
SY0_MPA = 380.0             # API 5L X52 SMYS
SMTS_RATIO = 460.0 / 380.0  # API 5L X52 SMTS / SMYS
CPY = 365.0                 # 1 daily demand cycle per day
FREQ_DAILY = 1.0 / 86400.0  # 1.1574e-5 Hz (length-scale-invariant saturated daily cycling)
HORIZON = 40

# ROSEN RoCD EMAT-C specification for t = 11.0 mm: a_* = max(1 mm, 0.20 t) = 2.20 mm, L_* = 40 mm
A90_M = max(1.0, 0.20 * T_MM) * 1e-3
L90_M = 40.0e-3
POD_S = 0.4
Z90 = 1.2816

# Detectability population moments (68% M=1, 24% M=0.90, 8% M=0.05)
MU1 = 0.90
MU2 = 0.8746
MU3 = 0.85497
NU2_SCENARIO = MU2 / (MU1 ** 2)


def principal_reps(mu1=MU1, mu2=MU2, mu3=MU3):
    """Principal representations F_r^- and F_r^+ of Theorem 2 for r = 1, 2, 3."""
    y2 = (mu1 - mu2) / (1.0 - mu1)
    w2_lo = (mu1 - y2) / (1.0 - y2)
    a2 = mu2 / mu1
    w2_up = (mu1 ** 2) / mu2

    xi = (mu2 - mu3) / (mu1 - mu2)
    w_xi = (mu1 - mu2) / (xi * (1.0 - xi))
    w_1 = mu1 - w_xi * xi
    w_0 = 1.0 - w_xi - w_1

    c2 = mu2 - mu1 ** 2
    c1 = -(mu3 - mu1 * mu2)
    c0 = mu1 * mu3 - mu2 ** 2
    r_lo3 = np.sort(np.roots([c2, c1, c0]))
    w_lo3 = np.linalg.solve([[1.0, 1.0], [r_lo3[0], r_lo3[1]]], [1.0, mu1])

    return {
        "1": {"lower": ([mu1], [1.0]), "upper": ([0.0, 1.0], [1.0 - mu1, mu1])},
        "2": {"lower": ([y2, 1.0], [1.0 - w2_lo, w2_lo]), "upper": ([0.0, a2], [1.0 - w2_up, w2_up])},
        "3": {"lower": (r_lo3.tolist(), w_lo3.tolist()), "upper": ([0.0, xi, 1.0], [w_0, w_xi, w_1])},
    }


def kfac(a, c, phi):
    """Newman-Raju wide-plate surface crack K factor with Folias bulging multiplier (a, c in m)."""
    r = np.minimum(a / c, 1.0)
    b = a / (T_MM * 1e-3)
    Q = 1.0 + 1.464 * (r ** 1.65)
    F = (
        (1.13 - 0.09 * r)
        + (-0.54 + 0.89 / (0.2 + r)) * (b ** 2)
        + (0.5 - 1.0 / (0.65 + r) + 14.0 * ((1.0 - r) ** 24)) * (b ** 4)
    )
    Z = 4.0 * (c ** 2) / (((D_MM - T_MM) * 1e-3) * (T_MM * 1e-3))
    MT = np.where(Z <= 50.0, np.sqrt(np.maximum(1.0 + 0.6275 * Z - 0.003375 * (Z ** 2), 1.0)), 0.032 * Z + 3.3)
    Ms = (1.0 - b / MT) / np.maximum(1.0 - b, 1e-6)
    ka = Ms * F * np.sqrt(np.pi * a / Q)
    if phi == 0.0:
        return ka * np.sqrt(r) * (1.1 + 0.35 * (b ** 2)), Ms
    return ka, Ms


def rate_mod_paris(dK, freq, XC):
    """Physics-derived Modified Paris' Law from Paper 6 (m/cycle)."""
    dK = np.maximum(dK, 1e-6)
    rp = np.maximum((1.0 / (3.0 * np.pi)) * (((dK * np.sqrt(1000.0)) / (2.0 * SY0_MPA)) ** 2), 1e-6)
    Pi = D_L / (freq * (rp ** 2))
    s = (Pi ** 0.450) / ((Pi ** 0.450) + (2.222 ** 0.450))
    Cpiv = 10.0 ** (-4.109 + 1.136 * s)
    meff = 1.944 + 0.216 * s - 1.98 * np.log(10.0) * 1.136 * 0.450 * s * (1.0 - s)
    return XC * Cpiv * ((dK / 18.0) ** meff) * 1e-3


def rate_asme(dK, XC, scaled_5p5=False):
    """ASME B31.12 / BPVC Section VIII Div. 3 Code Case 2938 ferritic-steel master curve (m/cycle).
    Uses exact min(b1, b2) branch switching with BS 7910 high-R air floor, and optional
    Bortot et al. (2023) sqrt(f / 211) partial-pressure correction at p_max = 5.5 MPa."""
    dK = np.maximum(dK, 1e-6)
    x = dK * np.sqrt(1000.0)
    air = np.where(x < 196.0, 4.80e-18 * (x ** 5.10), 5.86e-13 * (x ** 2.88)) * 1e-3  # m/cycle
    fug = P_MAX * np.exp(15.84e-6 * (P_MAX * 1e6) / (8.314 * 293.15)) if scaled_5p5 else 211.0
    b1 = 3.5e-14 * ((1.0 + 0.4286 * R_RATIO) / (1.0 - R_RATIO)) * (dK ** 6.5) * np.sqrt(fug / 211.0)
    b2 = 1.5e-11 * ((1.0 + 2.0 * R_RATIO) / (1.0 - R_RATIO)) * (dK ** 3.66)
    return XC * np.maximum(air, np.minimum(b1, b2))


def fad_margin(a, c, Kmat, sy):
    """BS 7910 Option 1 FAD margin at maximum operating pressure."""
    fa, Ms = kfac(a, c, np.pi / 2.0)
    Lr = HOOP_MAX * Ms / sy
    Kr = HOOP_MAX * fa / Kmat
    su = sy * SMTS_RATIO
    mu = np.minimum(0.001 * E_MPA / sy, 0.6)
    Lmax = (sy + su) / (2.0 * sy)
    # Above Lr = 1 the standard continues as f(1) Lr^((N-1)/(2N)), N = 0.3 (1 - sy/su). In the cases here every flaw
    # that gets there has Kr far above f(1) and has already failed, so this branch does not change any failure time.
    N = 0.3 * (1.0 - 1.0 / SMTS_RATIO)
    L1 = np.minimum(Lr, 1.0)
    f = ((1.0 + 0.5 * (L1 ** 2)) ** (-0.5)) * (0.3 + 0.7 * np.exp(-mu * (L1 ** 6)))
    f = f * np.maximum(Lr, 1.0) ** ((N - 1.0) / (2.0 * N))
    return np.minimum(f - Kr, (Lmax - Lr) / Lmax)


def sim_chunk(args):
    """Integrate one chunk of random flaw paths via Heun's method in log-depth."""
    U, times, mode, freq, depth_frac, nstep = args
    a0 = 2.0e-3 * np.exp(0.40 * U[:, 0])
    c0 = a0 * 5.0 * np.exp(0.30 * U[:, 1])
    XC = np.exp(0.35 * U[:, 2])
    Kmat = 100.0 * np.exp(0.15 * U[:, 3])
    sy = 415.0 * np.exp(0.05 * U[:, 4])

    a_end = depth_frac * T_MM * 1e-3
    deep = a0 >= a_end
    a = np.where(deep, 0.5 * a_end, a0)
    c = c0.copy()
    h = np.log(a_end / a) / nstep
    N = np.zeros_like(a)
    m_old = fad_margin(a, c, Kmat, sy)
    Nf = np.where(m_old <= 0.0, 1.0, np.nan)

    NI = times * CPY
    aI = np.full((len(U), len(times)), np.nan, dtype=np.float32)
    cI = np.full((len(U), len(times)), np.nan, dtype=np.float32)
    aI[:, 0] = a0
    cI[:, 0] = c0

    if mode == "mod":
        rate_fn = lambda dk: rate_mod_paris(dk, freq, XC)
    elif mode == "asme_unscaled":
        rate_fn = lambda dk: rate_asme(dk, XC, scaled_5p5=False)
    elif mode == "asme_scaled":
        rate_fn = lambda dk: rate_asme(dk, XC, scaled_5p5=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    for _ in range(nstep):
        ra1 = rate_fn(DELTA_SIGMA * kfac(a, c, np.pi / 2.0)[0])
        rc1 = rate_fn(DELTA_SIGMA * kfac(a, c, 0.0)[0])
        n1, c1 = a / ra1, a * rc1 / ra1
        ap, cp = a * np.exp(h), c + h * c1
        ra2 = rate_fn(DELTA_SIGMA * kfac(ap, cp, np.pi / 2.0)[0])
        rc2 = rate_fn(DELTA_SIGMA * kfac(ap, cp, 0.0)[0])
        n2, c2 = ap / ra2, ap * rc2 / ra2
        a_new = ap
        c_new = c + 0.5 * h * (c1 + c2)
        N_new = N + 0.5 * h * (n1 + n2)

        m_new = fad_margin(a_new, c_new, Kmat, sy)
        cross = np.isnan(Nf) & (m_new <= 0.0)
        if np.any(cross):
            w = m_old[cross] / (m_old[cross] - m_new[cross])
            Nf[cross] = N[cross] + w * (N_new[cross] - N[cross])

        k0 = int(np.searchsorted(NI, float(N.min()), "right"))
        k1 = int(np.searchsorted(NI, float(N_new.max()), "right"))
        for k in range(max(k0, 1), k1):
            hit = (N < NI[k]) & (N_new >= NI[k])
            if np.any(hit):
                wk = (NI[k] - N[hit]) / (N_new[hit] - N[hit])
                aI[hit, k] = np.exp(np.log(a[hit]) + wk * h[hit])
                cI[hit, k] = c[hit] + wk * (c_new[hit] - c[hit])

        a, c, N, m_old = a_new, c_new, N_new, m_new

    Nf = np.where(np.isnan(Nf), N, Nf)
    Nf = np.where(deep, 1.0, Nf)
    tf = Nf / CPY
    after = NI[None, :] >= Nf[:, None]
    aI[after] = np.nan
    cI[after] = np.nan
    aI[deep, 0] = a0[deep]
    cI[deep, 0] = c0[deep]
    return tf, aI, cI


def run_paths(U, times, mode="mod", freq=FREQ_DAILY, depth_frac=0.8, nstep=400, workers=6):
    chunks = np.array_split(U, workers * 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(sim_chunk, [(ch, times, mode, freq, depth_frac, nstep) for ch in chunks]))
    tf = np.concatenate([p[0] for p in parts])
    aI = np.concatenate([p[1] for p in parts])
    cI = np.concatenate([p[2] for p in parts])
    return tf, aI, cI


def pod_matrix(aI, cI, q_nom=0.90):
    z = Z90 if abs(q_nom - 0.90) < 1e-12 else float(ndtri(q_nom))
    pa = ndtr(np.log(aI.astype(float) / A90_M) / POD_S + z)
    pl = ndtr(np.log(2.0 * cI.astype(float) / L90_M) / POD_S + z)
    return np.nan_to_num(pa * pl)


def annual_curve(tf, w):
    return np.bincount(np.minimum(np.floor(tf).astype(int), HORIZON), weights=w, minlength=HORIZON + 1)[:HORIZON] / len(tf)


def escape_weights(P, nodes, probs):
    n = P.shape[0]
    w = np.zeros(n, dtype=float)
    for m, pr in zip(nodes, probs):
        w += pr * (np.ones(n) if m == 0.0 else np.prod(1.0 - m * P, axis=1))
    return w


def two_moment_extremes_at_nu(tf, P, nu, mu1=MU1):
    """Return (peak_lo, se_lo, peak_up, se_up) per 1,000 flaws at normalised second moment nu."""
    mu2 = nu * (mu1 ** 2)
    y = (mu1 - mu2) / (1.0 - mu1)
    w1 = (mu1 - y) / (1.0 - y) if y < 1.0 - 1e-15 else 1.0
    a_up = mu2 / mu1
    w_up = 1.0 / nu

    out = []
    for nodes, probs in [([y, 1.0], [1.0 - w1, w1]), ([0.0, a_up], [1.0 - w_up, w_up])]:
        w = escape_weights(P, nodes, probs)
        yrs = annual_curve(tf, w)
        j = int(yrs.argmax())
        vals = w * ((tf >= j) & (tf < j + 1))
        out.extend([float(yrs[j] * 1000.0), float(vals.std(ddof=1) * 1000.0 / np.sqrt(len(tf)))])
    return tuple(out)


def replication_worker(seed):
    """Independent 100,000-path batch for Delta = 2 yr nu2-crossing evaluation."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((100_000, 5))
    times2 = np.arange(0.0, HORIZON, 2.0)
    tf, aI, cI = sim_chunk((U, times2, "mod", FREQ_DAILY, 0.8, 400))
    P = pod_matrix(aI, cI, 0.90)
    nu_grid = np.linspace(1.0, 1.0 / MU1, 45)
    # Include exact scenario nu2
    nu_grid = np.unique(np.r_[nu_grid, NU2_SCENARIO])
    n = len(tf)
    lo_yr = np.zeros((len(nu_grid), HORIZON))
    up_yr = np.zeros((len(nu_grid), HORIZON))
    for i, nu in enumerate(nu_grid):
        mu2 = nu * (MU1 ** 2)
        y = max(0.0, (MU1 - mu2) / (1.0 - MU1))
        w1 = (MU1 - y) / (1.0 - y) if y < 1.0 - 1e-15 else 1.0
        a_up = min(1.0, mu2 / MU1)
        w_up = 1.0 / nu
        w_lo = escape_weights(P, [y, 1.0], [1.0 - w1, w1])
        w_hi = escape_weights(P, [0.0, a_up], [1.0 - w_up, w_up])
        lo_yr[i] = annual_curve(tf, w_lo)
        up_yr[i] = annual_curve(tf, w_hi)
    w_scen = escape_weights(P, [1.0, 0.90, 0.05], [0.68, 0.24, 0.08])
    scen_yr = annual_curve(tf, w_scen)
    return nu_grid, lo_yr, up_yr, scen_yr, n


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    reps = principal_reps()

    # 1. Integration step-size convergence check (nstep 200 vs 400 vs 800 on 10,000 paths)
    print("1. Step-size convergence check (10,000 paths)...", flush=True)
    U_chk = np.random.default_rng(101).standard_normal((10_000, 5))
    times2 = np.arange(0.0, HORIZON, 2.0)
    tf200, _, _ = sim_chunk((U_chk, times2, "mod", FREQ_DAILY, 0.8, 200))
    tf400, _, _ = sim_chunk((U_chk, times2, "mod", FREQ_DAILY, 0.8, 400))
    tf800, _, _ = sim_chunk((U_chk, times2, "mod", FREQ_DAILY, 0.8, 800))
    err_400_800 = float(np.max(np.abs(tf400 - tf800) / np.maximum(tf800, 1e-12)))
    err_200_800 = float(np.max(np.abs(tf200 - tf800) / np.maximum(tf800, 1e-12)))
    print(f"   max rel |dt_f|/t_f: 200 vs 800 = {err_200_800:.3e}; 400 vs 800 = {err_400_800:.3e}", flush=True)

    # 2. Unified 1,000,000-path ensemble (10 independent batches of 100,000 paths, seeds 607..616)
    # Used consistently for Table 2, Table 3, Section 7.3, and Fig. 4b (eliminates 250k vs 1M discrepancy!)
    print("2. Running unified 1,000,000-path 40-year calculation (seeds 607..616)...", flush=True)
    seeds = list(range(607, 617))
    U_batches = [np.random.default_rng(s).standard_normal((100_000, 5)) for s in seeds]
    U_main = np.concatenate(U_batches, axis=0)
    N_MAIN = len(U_main)
    times_all = np.arange(0.0, HORIZON, 0.5)
    tf_main, aI_main, cI_main = run_paths(U_main, times_all, mode="mod", freq=FREQ_DAILY, depth_frac=0.8, nstep=400, workers=6)
    uninspected = annual_curve(tf_main, np.ones(N_MAIN))
    pf40_noinsp = float(uninspected.sum())
    print(f"   Done in {time.time() - t0:.1f}s. Uninspected Pf(40y) = {pf40_noinsp:.4f}", flush=True)

    schedules = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    curves_out = {}
    for d in schedules:
        key = str(int(d)) if d == int(d) else str(d)
        cols = np.arange(0, len(times_all), int(round(2 * d)))
        P = pod_matrix(aI_main[:, cols], cI_main[:, cols], 0.90)
        models = {
            "independent": ([MU1], [1.0]),
            "truth": ([1.0, 0.90, 0.05], [0.68, 0.24, 0.08]),
            "lo1": reps["1"]["lower"], "up1": reps["1"]["upper"],
            "lo2": reps["2"]["lower"], "up2": reps["2"]["upper"],
            "lo3": reps["3"]["lower"], "up3": reps["3"]["upper"],
        }
        curves_out[key] = {}
        for mname, (nodes, probs) in models.items():
            w = escape_weights(P, nodes, probs)
            yrs = annual_curve(tf_main, w)
            curves_out[key][mname] = yrs.tolist()
        v = {k: max(arr) * 1000.0 for k, arr in curves_out[key].items()}
        c40 = {k: sum(arr) * 1000.0 for k, arr in curves_out[key].items()}
        print(
            f"   Delta={key:3s}y | peak: ind={v['independent']:.3f}, scen={v['truth']:.3f}, "
            f"m2=[{v['lo2']:.3f},{v['up2']:.3f}], m3=[{v['lo3']:.3f},{v['up3']:.3f}] | "
            f"40y: ind={c40['independent']:.2f}, scen={c40['truth']:.2f}",
            flush=True,
        )

    cols05 = np.arange(0, len(times_all), 1)
    P05 = pod_matrix(aI_main[:, cols05], cI_main[:, cols05], 0.90)
    w05_scen = escape_weights(P05, [1.0, 0.90, 0.05], [0.68, 0.24, 0.08])
    y05_scen = annual_curve(tf_main, w05_scen)
    j05 = int(y05_scen.argmax())
    se05 = float((w05_scen * ((tf_main >= j05) & (tf_main < j05 + 1))).std(ddof=1) * 1000.0 / np.sqrt(N_MAIN))

    payload = {
        "n_paths": N_MAIN,
        "seeds": seeds,
        "pipe": {"D_mm": D_MM, "t_mm": T_MM, "p_max_MPa": P_MAX, "R": R_RATIO, "cpy": CPY, "freq_Hz": FREQ_DAILY},
        "mu": [MU1, MU2, MU3],
        "years": list(range(1, HORIZON + 1)),
        "uninspected_40y": pf40_noinsp,
        "uninspected_annual": uninspected.tolist(),
        "step_check": {"rel_200_vs_800": err_200_800, "rel_400_vs_800": err_400_800},
        "half_yearly_scenario_peak": {"year": j05 + 1, "mean_per_1000": float(y05_scen[j05] * 1000.0), "se_per_1000": se05},
        "reps": reps,
        "curves": curves_out,
    }
    (RES / "x52_curves.json").write_text(json.dumps(payload, indent=1))

    # 3. Exact 1,000,000-path Delta = 2 yr nu2-crossing curve (computed on the exact same 10 batches)
    print("3. Computing Delta = 2 yr nu2-crossing curve on the 10 batches...", flush=True)
    cols2 = np.arange(0, len(times_all), 4)
    P2_all = pod_matrix(aI_main[:, cols2], cI_main[:, cols2], 0.90)
    nu_grid = np.unique(np.r_[np.linspace(1.0, 1.0 / MU1, 45), NU2_SCENARIO])
    lo_batches = np.zeros((len(seeds), len(nu_grid), HORIZON))
    up_batches = np.zeros((len(seeds), len(nu_grid), HORIZON))
    scen_batches = np.zeros((len(seeds), HORIZON))
    for b in range(len(seeds)):
        sl = slice(b * 100_000, (b + 1) * 100_000)
        tf_b, P_b = tf_main[sl], P2_all[sl]
        for i, nu in enumerate(nu_grid):
            mu2_i = nu * (MU1 ** 2)
            y = max(0.0, (MU1 - mu2_i) / (1.0 - MU1))
            w1 = (MU1 - y) / (1.0 - y) if y < 1.0 - 1e-15 else 1.0
            a_up = min(1.0, mu2_i / MU1)
            w_up = 1.0 / nu
            lo_batches[b, i] = annual_curve(tf_b, escape_weights(P_b, [y, 1.0], [1.0 - w1, w1]))
            up_batches[b, i] = annual_curve(tf_b, escape_weights(P_b, [0.0, a_up], [1.0 - w_up, w_up]))
        scen_batches[b] = annual_curve(tf_b, escape_weights(P_b, [1.0, 0.90, 0.05], [0.68, 0.24, 0.08]))

    lo_pool = lo_batches.mean(axis=0)
    up_pool = up_batches.mean(axis=0)
    scen_pool = scen_batches.mean(axis=0)
    lo_peak = lo_pool.max(axis=1) * 1000.0
    up_peak = up_pool.max(axis=1) * 1000.0
    scen_peak = float(scen_pool.max() * 1000.0)
    lo_peak_yr = lo_pool.argmax(axis=1)
    up_peak_yr = up_pool.argmax(axis=1)
    lo_se = np.array([lo_batches[:, i, lo_peak_yr[i]].std(ddof=1) * 1000.0 / np.sqrt(len(seeds)) for i in range(len(nu_grid))])
    up_se = np.array([up_batches[:, i, up_peak_yr[i]].std(ddof=1) * 1000.0 / np.sqrt(len(seeds)) for i in range(len(nu_grid))])
    j_sc = int(scen_pool.argmax())
    scen_se = float(scen_batches[:, j_sc].std(ddof=1) * 1000.0 / np.sqrt(len(seeds)))

    def find_cross(vals):
        idx = int(np.flatnonzero(vals >= 1.0)[0])
        x0, x1 = float(nu_grid[idx - 1]), float(nu_grid[idx])
        y0, y1 = float(vals[idx - 1]), float(vals[idx])
        return x0 + (1.0 - y0) * (x1 - x0) / (y1 - y0)

    nu_star_pool = find_cross(lo_peak)
    batch_cross = [find_cross(lo_batches[b].max(axis=1) * 1000.0) for b in range(len(seeds))]
    nu_star_se = float(np.std(batch_cross, ddof=1) / np.sqrt(len(seeds)))
    i_scen = int(np.argmin(np.abs(nu_grid - NU2_SCENARIO)))

    rep_out = {
        "n_paths": N_MAIN,
        "seeds": seeds,
        "nu_grid": nu_grid.tolist(),
        "lo_peak": lo_peak.tolist(),
        "lo_se": lo_se.tolist(),
        "up_peak": up_peak.tolist(),
        "up_se": up_se.tolist(),
        "ind_peak": float(lo_peak[0]),
        "ind_se": float(lo_se[0]),
        "scen_peak": scen_peak,
        "scen_se": scen_se,
        "lo2_at_scenario": float(lo_peak[i_scen]),
        "lo2_at_scenario_se": float(lo_se[i_scen]),
        "up2_at_scenario": float(up_peak[i_scen]),
        "up2_at_scenario_se": float(up_se[i_scen]),
        "nu2_scenario": NU2_SCENARIO,
        "nu2_cross": nu_star_pool,
        "nu2_cross_se": nu_star_se,
    }
    (RES / "x52_replication.json").write_text(json.dumps(rep_out, indent=1))
    print(
        f"   1M-path baseline: ind={rep_out['ind_peak']:.4f}±{rep_out['ind_se']:.4f}, "
        f"lo2@scen={rep_out['lo2_at_scenario']:.4f}±{rep_out['lo2_at_scenario_se']:.4f}, "
        f"scen={scen_peak:.4f}±{scen_se:.4f}, up2@scen={rep_out['up2_at_scenario']:.4f}±{rep_out['up2_at_scenario_se']:.4f}, "
        f"nu2*={nu_star_pool:.5f}±{nu_star_se:.5f}",
        flush=True,
    )

    # 4. One-at-a-time sensitivity at Delta = 2 yr on the exact same 1,000,000 random draws
    print("4. Running one-at-a-time sensitivity (Delta = 2 yr, 1,000,000 shared paths)...", flush=True)
    sens_rows = []

    def add_sens(label, tf_s, aI_s, cI_s, q_nom=0.90, mu1_eff=MU1):
        P = pod_matrix(aI_s, cI_s, q_nom)
        mu2_eff = NU2_SCENARIO * (mu1_eff ** 2)
        y2 = max(0.0, (mu1_eff - mu2_eff) / (1.0 - mu1_eff))
        w2_lo = (mu1_eff - y2) / (1.0 - y2) if y2 < 1.0 - 1e-15 else 1.0
        a2_up = min(1.0, mu2_eff / mu1_eff)
        w2_up = 1.0 / NU2_SCENARIO

        w_ind = escape_weights(P, [mu1_eff], [1.0])
        w_lo2 = escape_weights(P, [y2, 1.0], [1.0 - w2_lo, w2_lo])
        if abs(mu1_eff - MU1) < 1e-12:
            w_scen = escape_weights(P, [1.0, 0.90, 0.05], [0.68, 0.24, 0.08])
        else:
            w_scen = None
        w_up2 = escape_weights(P, [0.0, a2_up], [1.0 - w2_up, w2_up])

        stats_row = []
        peak_yrs = []
        for w in (w_ind, w_lo2, w_scen, w_up2):
            if w is None:
                stats_row.extend([float("nan"), float("nan")])
                peak_yrs.append(-1)
                continue
            yrs = annual_curve(tf_s, w)
            j = int(yrs.argmax())
            vals = w * ((tf_s >= j) & (tf_s < j + 1))
            stats_row.extend([float(yrs[j] * 1000.0), float(vals.std(ddof=1) * 1000.0 / np.sqrt(len(tf_s)))])
            peak_yrs.append(j + 1)

        def f_lo(nu):
            return two_moment_extremes_at_nu(tf_s, P, nu, mu1=mu1_eff)[0] - 1.0

        nu_star = float("nan")
        if f_lo(1.0) < 0.0 and f_lo(1.0 / mu1_eff - 1e-6) > 0.0:
            nu_star = float(brentq(f_lo, 1.0, 1.0 / mu1_eff - 1e-6, xtol=1e-5))
        sens_rows.append([label, q_nom, mu1_eff, *stats_row, nu_star, peak_yrs[0], peak_yrs[1]])
        print(
            f"   {label:32s} | ind={stats_row[0]:.3f}±{stats_row[1]:.3f} (y{peak_yrs[0]}) | "
            f"lo2={stats_row[2]:.3f}±{stats_row[3]:.3f} (y{peak_yrs[1]}) | "
            f"scen={stats_row[4]:.3f} | up2={stats_row[6]:.3f} | nu2*={nu_star:.4f}",
            flush=True,
        )

    add_sens("Baseline (daily, 1.16e-5 Hz)", tf_main, aI_main[:, cols2], cI_main[:, cols2], 0.90, MU1)
    add_sens("Phi(z) = 0.85", tf_main, aI_main[:, cols2], cI_main[:, cols2], 0.85, MU1)
    add_sens("Phi(z) = 0.95", tf_main, aI_main[:, cols2], cI_main[:, cols2], 0.95, MU1)
    add_sens("Ceiling mu1 = 0.85 (fixed nu2)", tf_main, aI_main[:, cols2], cI_main[:, cols2], 0.90, 0.85)
    add_sens("Ceiling mu1 = 0.92 (fixed nu2)", tf_main, aI_main[:, cols2], cI_main[:, cols2], 0.90, 0.92)

    for label, mode, freq, dfrac in [
        ("70% wall depth", "mod", FREQ_DAILY, 0.7),
        ("Intraday (0.01 Hz)", "mod", 0.01, 0.8),
        ("Fast operational (0.1 Hz)", "mod", 0.10, 0.8),
        ("ASME CC 2938 (5.5 MPa scaled)", "asme_scaled", FREQ_DAILY, 0.8),
        ("ASME CC 2938 (106 MPa unscaled)", "asme_unscaled", FREQ_DAILY, 0.8),
    ]:
        tf_v, aI_v, cI_v = run_paths(U_main, times2, mode=mode, freq=freq, depth_frac=dfrac, nstep=400, workers=6)
        add_sens(label, tf_v, aI_v, cI_v, 0.90, MU1)

    with (RES / "x52_sensitivity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "q_nom", "mu1", "ind_peak", "ind_se", "lo2_peak", "lo2_se", "scen_peak", "scen_se", "up2_peak", "up2_se", "nu2_star", "ind_peak_yr", "lo2_peak_yr"])
        w.writerows(sens_rows)

    print(f"Completed unified 1,000,000-path study in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
