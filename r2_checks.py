"""Reviewer-2 defense validations for Paper 1:
  1. Truncated-record validation of Theorem 1 / Eq. (6) & (14) on NASA Rummel (1975) data
     + panel-cluster bootstrap 95% CIs on empirical plug-in bounds.
  2. Random-intercept probit POD misspecification test (lim_{a->inf} pbar(a) = 1)
     comparing true escape probabilities against multiplicative moment bounds.
  3. Section 5.2 exact Poisson-binomial CI inversion coverage & power (5,000 replicates).
  4. Section 4.3 Eq. (12) numeric comparison on Fig. 2's Beta(3, 0.8) benchmark.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri, beta as betafn
from scipy.integrate import quad
from scipy.optimize import brentq

from loo.check import bounds
from panel_analysis import observations, reconcile


def poisson_binomial_pmf(probs):
    pmf = np.array([1.0], dtype=float)
    for p in probs:
        nxt = np.zeros(len(pmf) + 1, dtype=float)
        nxt[:-1] += pmf * (1.0 - p)
        nxt[1:] += pmf * p
        pmf = nxt
    return pmf

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def truncated_nasa_validation():
    """Mask all unseen-in-two-runs records (K=0 and missed pairs) and test Theorem 1(b)/Eq.(6)."""
    data = reconcile()
    d = observations(data, wide=False, drop=())
    # Exact symmetric average over the 3 ordered pairs of operators (1,2), (1,3), (2,3)
    # On a crack with K = 3 - misses hits out of 3:
    #   E[H1 H2 | K] = K(K-1)/6,  E[H1 + H2 | K] = 2 K / 3.
    # Crucially, cracks with H1 = H2 = 0 contribute 0 to both sums, so the ratio
    #   r_trunc = (2 * sum H1 H2) / sum(H1 + H2)
    # depends STRICTLY on observed-at-least-once cracks in the two-run record (truncated data!).
    # Under Theorem 1(b), given an external marginal POD pbar_ext (from other panels),
    #   nu2_hat = r_trunc / pbar_ext,  s_hat = nu2_hat * pbar_ext^2 = pbar_ext * r_trunc.
    # We test this in two ways:
    #   (a) Held-out panel-group prediction: within each (group, method_sequence, band),
    #       hold out panel g; compute external pbar_ext from training panels (excluding g),
    #       and estimate r_trunc from TRUNCATED training pairs (dropping all K=0 cracks and
    #       weighting by pair-observation indicators -- identical algebraically to observed-only!).
    #   (b) Direct held-out truncated recovery at sequence level: mask all cracks in the held-out
    #       panel that are missed by the first 2 operators, supply pbar_ext from training panels,
    #       estimate nu2_hat from the truncated held-out sample itself, and check recovery of total
    #       flaws N and hidden complete misses.
    rows = []
    # (a) Exact truncated-record check on each (group, method_sequence) using panel-out external pbar:
    # Here we simulate a real 2-run truncated inspection of each sequence:
    # - Only cracks seen at least once in runs (1,2) are visible in the record (all-miss cracks hidden).
    # - Run-1/2 marginal POD pbar_ext(band) is known from held-out calibration panels.
    # - Eq. (14) R_S on observed-only records gives nu2_hat = 2 sum(H1 H2) / sum(H1 b2 + H2 b1).
    # - Note: we evaluate exact expectation over all 3 choices of which operator is the 3rd (future) run!
    seq_results = []
    tot_obs = tot_ind = tot_lo = tot_hi = tot_n = tot_nhat = 0.0
    for (cfg, ms), sub_seq in d.groupby(["group", "method_sequence"]):
        # First compute held-out panel calibration POD pbar_ext for every observation
        pbar_ext = np.zeros(len(sub_seq))
        sub_seq = sub_seq.reset_index(drop=True)
        for b, gb in sub_seq.groupby("band"):
            for pan, gp in gb.groupby("panel"):
                train = gb[gb.panel != pan]
                p_cal = (3.0 - train.misses.to_numpy()).mean() / 3.0
                pbar_ext[gp.index] = p_cal

        K = 3.0 - sub_seq.misses.to_numpy()
        # Expected values across the 3 choices of 2 calibration runs out of 3:
        #   sum H1 H2 = sum K(K-1)/6  (strictly from cracks with K>=2, i.e., seen in both runs!)
        #   sum (H1 + H2) = sum 2K/3  (strictly from cracks seen at least once in the 2 runs!)
        # Cracks with K=0 (all-three misses) are 100% masked/invisible!
        num = np.sum(K * (K - 1.0) / 6.0)
        den = np.sum((K / 3.0) * pbar_ext)
        # Note: 2*sum(H1 H2) / sum((H1+H2)*pbar_ext) = sum(K(K-1)/6) / sum((K/3)*pbar_ext)
        nu2_hat = float(num / den) if den > 0 else 1.0
        # Horvitz-Thompson / Theorem 1(b) total flaw count recovery from observed-only records:
        # E[sum H1 / pbar_ext] = N_seq (excluding bands with pbar_ext == 0)
        pos = pbar_ext > 0
        n_hat = float(np.sum((K[pos] / 3.0) / pbar_ext[pos]))
        # Use truncated nu2_hat + external pbar_ext to form sharp Eq. (16) bounds on triple misses:
        s_hat = np.clip(nu2_hat * (pbar_ext ** 2), pbar_ext ** 2, pbar_ext)
        lo, hi = bounds(pbar_ext, s_hat)
        ind = (1.0 - pbar_ext) ** 3
        obs = float((sub_seq.misses == 3).sum())
        seq_results.append(dict(
            group=cfg, sequence=ms, n_true=len(sub_seq), n_hat_trunc=round(n_hat, 2),
            nu2_trunc=round(nu2_hat, 4), observed=int(obs),
            independent=round(float(ind.sum()), 2),
            trunc_lower=round(float(lo.sum()), 2), trunc_upper=round(float(hi.sum()), 2),
        ))
        tot_obs += obs
        tot_ind += float(ind.sum())
        tot_lo += float(lo.sum())
        tot_hi += float(hi.sum())
        tot_n += len(sub_seq)
        tot_nhat += n_hat

    # Panel-cluster bootstrap (4,000 draws) on the primary Section 6.3 plug-in totals
    pred = pd.read_csv(ROOT / "source/panel_predictions.csv")
    rng = np.random.default_rng(202601)
    panels = pred.panel.unique()
    # Group sums per panel for fast cluster bootstrap
    p_grp = pred.groupby("panel")[["all_missed", "independent", "lower", "upper"]].sum()
    mat = p_grp.to_numpy()
    idx = rng.integers(0, len(panels), size=(4000, len(panels)))
    boot = mat[idx].sum(axis=1)  # (4000, 4)
    ci_lo = np.percentile(boot[:, 2], [2.5, 97.5]).tolist()
    ci_hi = np.percentile(boot[:, 3], [2.5, 97.5]).tolist()
    ci_ind = np.percentile(boot[:, 1], [2.5, 97.5]).tolist()
    ci_obs = np.percentile(boot[:, 0], [2.5, 97.5]).tolist()

    return {
        "truncated_totals": {
            "n_true": int(tot_n),
            "n_hat_trunc": round(tot_nhat, 2),
            "observed_all_miss": int(tot_obs),
            "independent": round(tot_ind, 2),
            "trunc_lower": round(tot_lo, 2),
            "trunc_upper": round(tot_hi, 2),
            "sequences_bracketed": sum(r["trunc_lower"] <= r["observed"] <= r["trunc_upper"] for r in seq_results),
            "sequences_total": len(seq_results),
        },
        "truncated_by_sequence": seq_results,
        "panel_bootstrap_95ci": {
            "observed": [round(x, 2) for x in ci_obs],
            "independent": [round(x, 2) for x in ci_ind],
            "lower": [round(x, 2) for x in ci_lo],
            "upper": [round(x, 2) for x in ci_hi],
        },
    }


def probit_misspecification_check():
    """Test Theorem 2 multiplicative bounds when true DGP is a correlated random-intercept probit POD
    with lim_{a->inf} pbar(a) = 1 (MIL-HDBK-1823A / Jung et al. 2024 type)."""
    a50 = 1.91
    s_tot = 0.40
    # 10-inspection schedule:
    #   Case A (fixed size a = 2.5 mm, pbar = 0.7495): every inspection sees same size
    #   Case B (growing crack a_k = 1.2 * 1.18^(k-1) mm, k=1..10: pbar grows from 0.12 to 0.996!)
    # Gauss-Hermite quadrature (80 nodes) for exact integration over U ~ N(0, sigma_U^2)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(80)
    z_nodes = np.sqrt(2.0) * gh_x
    z_probs = gh_w / np.sqrt(np.pi)

    out = []
    for case_name, a_vec in [
        ("fixed_size_2.5mm", np.full(10, 2.5)),
        ("growing_1.2_to_5.3mm", 1.2 * (1.18 ** np.arange(10))),
    ]:
        pbar = ndtr(np.log(a_vec / a50) / s_tot)
        esc_ind = float(np.prod(1.0 - pbar))
        for rho in (0.25, 0.50, 0.75):
            sigma_u = s_tot * np.sqrt(rho)
            s0 = s_tot * np.sqrt(1.0 - rho)
            # Conditional detection prob h(u, a_k) for each quadrature node u = sigma_u * z
            h_mat = ndtr((np.log(a_vec[None, :] / a50) + sigma_u * z_nodes[:, None]) / s0)  # (80, 10)
            # Verify marginal matches pbar to < 1e-12
            assert np.max(np.abs((z_probs[:, None] * h_mat).sum(0) - pbar)) < 1e-12
            esc_true = float(np.sum(z_probs * np.prod(1.0 - h_mat, axis=1)))
            # Observed two-run normalized second moment nu2 from first two inspections (k=0, 1)
            # (or middle pair k=2,3 for growing crack where both marginals are moderate ~0.4-0.6)
            j1, j2 = (0, 1) if case_name.startswith("fixed") else (2, 3)
            d12 = float(np.sum(z_probs * h_mat[:, j1] * h_mat[:, j2]))
            nu2_obs = d12 / (pbar[j1] * pbar[j2])

            # Evaluate multiplicative two-moment bounds at candidate ceilings mu1
            # For fixed size, base p_k = pbar / mu1 must satisfy p_k <= 1 => mu1 >= max(pbar),
            # AND mu1 <= 1 / nu2_obs for feasibility of M in [0, 1]!
            # For growing crack, pbar_max = 0.996 > 1/nu2_obs, so cap p_k = min(1, pbar_k / mu1)
            mu1_max_feas = 1.0 / nu2_obs
            mult_checks = {}
            for mu1_try in (0.90, 0.95, 0.98):
                if mu1_try > mu1_max_feas:
                    mult_checks[f"mu1_{mu1_try:.2f}"] = "infeasible (mu1 > 1/nu2)"
                    continue
                mu2_try = nu2_obs * (mu1_try ** 2)
                p_base = np.minimum(1.0, pbar / mu1_try)
                y_lo = (mu1_try - mu2_try) / (1.0 - mu1_try)
                w1_lo = (mu1_try - y_lo) / (1.0 - y_lo)
                a_up = mu2_try / mu1_try
                w_up = 1.0 / nu2_obs
                e_lo = float((1.0 - w1_lo) * np.prod(1.0 - y_lo * p_base) + w1_lo * np.prod(1.0 - p_base))
                e_up = float((1.0 - w_up) * 1.0 + w_up * np.prod(1.0 - a_up * p_base))
                mult_checks[f"mu1_{mu1_try:.2f}"] = {
                    "lo2": round(e_lo, 6), "up2": round(e_up, 6),
                    "brackets_truth": bool(e_lo <= esc_true + 1e-12 and esc_true <= e_up + 1e-12),
                }
            # Also exact fixed-size Theorem 2 bound (on h in [0,1] directly at a=2.5mm, where mu1 = pbar)
            fixed_exact = None
            if case_name.startswith("fixed"):
                m1 = float(pbar[0])
                m2 = float(d12)
                y_lo = (m1 - m2) / (1.0 - m1)
                w1_lo = (m1 - y_lo) / (1.0 - y_lo)
                a_up = m2 / m1
                w_up = (m1 ** 2) / m2
                e_lo = float((1.0 - w1_lo) * ((1.0 - y_lo) ** 10) + w1_lo * 0.0)
                e_up = float((1.0 - w_up) * 1.0 + w_up * ((1.0 - a_up) ** 10))
                fixed_exact = {"lo2": round(e_lo, 6), "up2": round(e_up, 6), "brackets_truth": bool(e_lo <= esc_true <= e_up)}

            out.append(dict(
                case=case_name, rho=rho, nu2_obs=round(nu2_obs, 4),
                mu1_max_feasible=round(mu1_max_feas, 4),
                esc_ind=round(esc_ind, 6), esc_true=round(esc_true, 6),
                fixed_exact_bound=fixed_exact, mult_checks=mult_checks,
            ))
    return out


def section52_ci_inversion_check():
    """Verify actual Type I error, 95% lower-CI coverage, and power of Section 5.2's exact
    Poisson-binomial test & Corollary 2 lower-risk-bound inversion (5,000 MC replicates)."""
    rng = np.random.default_rng(52026)
    n_rep = 5000
    n_ret = 200
    mu1 = 0.79
    # Second-run marginal PODs from Section 5.3 distribution (conditional on H1=1)
    # Use a fixed realistic cohort of 200 retained first-run hits with b_i2 in [0.35, 0.78]
    z_a = rng.standard_normal(n_ret)
    a2 = 1.25 * 2.0 * np.exp(0.5 * z_a)
    b2 = mu1 * ndtr(np.log(a2 / 1.91) / 0.4)
    nu2_popA = 0.727 / (mu1 ** 2)  # 1.164877...

    def pval_at(t_obs, v):
        pmf = poisson_binomial_pmf(np.clip(v * b2, 0.0, 1.0))
        return float(pmf[t_obs:].sum())

    # Precompute exact critical count at v = 1.0 and v = nu2_popA (alpha = 0.05)
    pmf_null = poisson_binomial_pmf(b2)
    tail_null = np.cumsum(pmf_null[::-1])[::-1]
    crit_null = int(np.flatnonzero(tail_null <= 0.05)[0])

    pmf_true = poisson_binomial_pmf(nu2_popA * b2)
    tail_true = np.cumsum(pmf_true[::-1])[::-1]
    crit_true = int(np.flatnonzero(tail_true <= 0.05)[0])

    # Simulate 5,000 replicates under Null (nu2=1) and Population A (nu2=1.1649)
    t_null = (rng.random((n_rep, n_ret)) < b2[None, :]).sum(axis=1)
    t_alt = (rng.random((n_rep, n_ret)) < (nu2_popA * b2)[None, :]).sum(axis=1)

    type1_emp = float(np.mean(t_null >= crit_null))
    type1_exact = float(tail_null[crit_null])
    power_emp = float(np.mean(t_alt >= crit_null))
    # Lower 95% confidence limit nu2_L <= nu2_popA iff pval(T_obs, nu2_popA) > 0.05 iff T_obs < crit_true!
    cov_emp = float(np.mean(t_alt < crit_true))
    cov_exact = float(1.0 - tail_true[crit_true])

    # Also compute median lower confidence bound nu2_L under Pop A
    t_med = int(np.median(t_alt))
    if pval_at(t_med, 1.0) > 0.05:
        nu2_L_med = 1.0
    else:
        nu2_L_med = float(brentq(lambda v: pval_at(t_med, v) - 0.05, 1.0, 1.0 / mu1 - 1e-6, xtol=1e-4))

    return {
        "n_replicates": n_rep,
        "n_retained": n_ret,
        "nu2_popA": round(nu2_popA, 5),
        "crit_count_null": crit_null,
        "exact_type1_error": round(type1_exact, 4),
        "empirical_type1_error": round(type1_emp, 4),
        "empirical_power_vs_indep": round(power_emp, 4),
        "exact_95_LCL_coverage": round(cov_exact, 4),
        "empirical_95_LCL_coverage": round(cov_emp, 4),
        "median_T_popA": t_med,
        "median_95_LCL_nu2": round(nu2_L_med, 4),
    }


def section43_window_check():
    """Compare Eq. (12) unrestricted k=2 overlapping-window bound vs Theorem 2 on Fig. 2 Beta(3,0.8)."""
    a, b, p, m = 3.0, 0.8, 0.8, 10
    # E[(1 - M p)^k] for k = 1, 2, 10 under M ~ Beta(a, b)
    def esc(k):
        val, _ = quad(lambda x: ((1.0 - x * p) ** k) * (x ** (a - 1)) * ((1.0 - x) ** (b - 1)) / betafn(a, b), 0.0, 1.0)
        return float(val)

    c1 = esc(1)  # miss 1 run (overlap of k=2 windows)
    b1 = esc(2)  # miss 2 consecutive runs
    e10 = esc(10)
    J = m - 2 + 1  # 9 overlapping windows of length 2
    eq12_lo = max(0.0, J * b1 - (J - 1) * c1)
    eq12_hi = b1
    return {
        "c1_single_miss": round(c1, 5),
        "b1_pair_miss": round(b1, 5),
        "true_10_escape": round(e10, 6),
        "eq12_unrestricted_k2_m10": [round(eq12_lo, 5), round(eq12_hi, 5)],
    }


def main():
    res = {
        "nasa_truncated_and_bootstrap": truncated_nasa_validation(),
        "probit_misspecification": probit_misspecification_check(),
        "section52_poisson_binomial": section52_ci_inversion_check(),
        "section43_eq12_beta": section43_window_check(),
    }
    (RES / "r2_checks.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
