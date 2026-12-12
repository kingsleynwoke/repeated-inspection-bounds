"""
D6 deliverable: risk-based inspection interval for a flawed X65 pipeline, hydrogen (10 MPa) against air.

Model: D5 pipe and flaw (D = 610 mm, t = 15.9 mm, MAOP 10 MPa, 4 cycles/day), six random inputs, Newman-Raju x Folias K,
BS 7910 Option 1 FAD at MAOP, failure at the first of FAD exit or a = 0.8 t.
  hydrogen: ASME master curve with sqrt(f/211) pressure term, K_mat = 100 exp(0.15 u5) MPa sqrt(m)
  air:      BS 7910 mean curve (R >= 0.5, two-stage), K_mat = 200 exp(0.15 u5) MPa sqrt(m) (as assumed in paper one)
  scatter X_C = exp(0.35 u4) about either curve.
Inspection: baseline at year 0, then every Delta years up to the 40-year horizon. Detection needs depth AND length:
  PoD(a, 2c) = Phi(ln(a/a50)/s) * Phi(ln(2c/l50)/s),  a50 = a90 exp(-1.2816 s), l50 = l90 exp(-1.2816 s), s = 0.4 (assumed).
  EMAT crack tool, usable in gas lines (ROSEN RoCD EMAT-C spec 21.1.1, 2021): minimum depth max(1 mm, 0.2 t) = 3.18 mm,
     minimum length 40 mm, depth sizing +-0.15 t at 80 % certainty -> s_e = 0.15 t / 1.2816 = 1.86 mm.
  UT crack tool, liquid lines only (Haindl et al., PPSA 2015): 1 mm x 20 mm at POD > 90 %, depth +-1.0 mm at 90 % -> s_e = 0.61 mm.
  ASSUMPTION: the specified minimum size is detected with probability 0.9 in each dimension (a90, l90).
Hydrogen rate: ASME master curve with the proposed pressure term (Bortot et al., PVP2023-106417), floored by the air curve
(as in HELPR, Sandia), because below dK = 5.6 MPa sqrt(m) the pressure-scaled curve at 10 MPa falls below air. Detected and accepted-for-repair flaws are removed (perfect repair, no new flaws).
Per sample i with failure time t_i, the weight w_i = probability that the flaw survives every inspection before t_i:
  independent inspections:   w_i = prod_k (1 - PoD(a_ik) * P(repair | a_ik))
  fully dependent (same flaw missed again; latent detectability):  w_i = 1 - PoD(max_k a_ik)          (no sizing error)
  sizing error and acceptance: P(repair | a) = Phi((a - a_acc)/s_e)  (measured depth a + N(0, s_e^2) must exceed a_acc)
Then Pf(T) = mean_i( w_i 1{t_i < T} ), a weighted empirical CDF; annual Pf p_n = Pf(n) - Pf(n-1).
Air failures are rare, so air is sampled by importance sampling: u is drawn from N(mu, I) with mu shifted in u1 (flaw depth)
and u4 (growth-rate scatter), and every sample carries the likelihood ratio L = phi(u)/phi(u - mu) = exp(-mu.u + |mu|^2/2).
All probabilities are conditional on one flaw of the D5 size distribution (median 2 mm deep) being present.
Usage: python d6_deliverable_inspection_interval.py
"""
import sys, time
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore")

src = open("../d5_deliverable_pipeline_reliability.py").read().split("def n_fail(U):")[0]; ns = {}; exec(src, ns)
transform, Kfac, rate_h2, hoop, p_max, t, E = (ns[k] for k in ("transform", "Kfac", "rate", "hoop", "p_max", "t", "E"))
import os                                                            # growth-law variants for the sensitivity study (paper two, Sec. 5.4)
if os.environ.get("PF_NOPRESS"):                                     # code-case curve without the proposed pressure correction
    ns["fug"] = 211.0                                                #   (sqrt(f/f_ref) = 1: the 106 MPa curve applies at 10 MPa)
XCS = float(os.environ.get("PF_XCS", 0.35))                          # log-standard deviation of the growth scatter factor X_C
if XCS != 0.35:
    _transform0 = transform
    def transform(U):
        r = list(_transform0(U)); r[3] = r[3] ** (XCS / 0.35); return tuple(r)
CPY, HORIZON = 1460.0, 40
TOOLS = {"EMAT (gas line)": dict(a90=max(1.0, 0.2 * t) * 1e-3, l90=40e-3, s_e=0.15 * t * 1e-3 / 1.2816),
         "UT (liquid line)": dict(a90=1.0e-3, l90=20e-3, s_e=1.0e-3 / 1.6449),
         "illustrative (lesson 1)": dict(a90=2.5e-3, l90=1e-9, s_e=0.5e-3)}
Phi = stats.norm.cdf


def rate_air(dK, R, XC):                                   # BS 7910 mean, R >= 0.5, m/cycle
    k = dK * np.sqrt(1000.0)
    return XC * np.where(k < 196, 4.80e-18 * k**5.10, 5.86e-13 * k**2.88) * 1e-3


def rate_h2_floor(dK, R, XC):                              # hydrogen rate never below air (as in HELPR, Sandia)
    return np.maximum(rate_h2(dK, R, XC), rate_air(dK, R, XC))


def margin(a, c, Kmat, sy):                                # D5 FAD margin (copied so K_mat can differ by environment)
    fa, Ms = Kfac(a, c, np.pi / 2); Lr = hoop * Ms / sy; Kr = hoop * fa / Kmat
    su = sy * 531 / 448; mu = np.minimum(0.001 * E / sy, 0.6); Lmax = (sy + su) / (2 * sy)
    return np.minimum((1 + 0.5 * Lr**2) ** -0.5 * (0.3 + 0.7 * np.exp(-mu * Lr**6)) - Kr, (Lmax - Lr) / Lmax)


def paths(U, env, NI, nstep=400):
    """Failure cycle Nf and crack depth at each inspection cycle count NI (nan after failure)."""
    U = U.copy(); U[:, 0] += A0SHIFT
    a0, c0, pmin, XC, Kmat, sy = transform(U)
    rate = rate_h2_floor if env == "H2" else rate_air
    if env == "air": Kmat = 2.0 * Kmat
    R = pmin / p_max; ds = hoop * (1 - R); a_end = 0.8 * t * 1e-3; deep = a0 >= a_end
    a = np.where(deep, 0.5 * a_end, a0); c = c0.copy(); h = np.log(a_end / a) / nstep; N = np.zeros_like(a)
    m_old = margin(a, c, Kmat, sy); Nf = np.where(m_old <= 0, 1.0, np.nan)
    aI = np.full((a.size, NI.size), np.nan, dtype=np.float32); aI[:, 0] = a0; cI = aI.copy(); cI[:, 0] = c0       # NI[0] = 0: baseline sees a0
    def deriv(a, c):
        ra = rate(ds * Kfac(a, c, np.pi / 2)[0], R, XC); rc = rate(ds * Kfac(a, c, 0.0)[0], R, XC); return a / ra, a * rc / ra
    for _ in range(nstep):
        n1, c1 = deriv(a, c); n2, c2 = deriv(a * np.exp(h), c + h * c1)
        a_new, c_new, N_new = a * np.exp(h), c + 0.5 * h * (c1 + c2), N + 0.5 * h * (n1 + n2)
        m_new = margin(a_new, c_new, Kmat, sy)
        cross = np.isnan(Nf) & (m_new <= 0); w = m_old[cross] / (m_old[cross] - m_new[cross]); Nf[cross] = N[cross] + w * (N_new[cross] - N[cross])
        k0, k1 = np.searchsorted(NI, N.min(), "right"), np.searchsorted(NI, N_new.max(), "right")
        for k in range(max(k0, 1), k1):                    # ln a interpolated linearly in N inside the step
            hit = (N < NI[k]) & (N_new >= NI[k])
            wk = (NI[k] - N[hit]) / (N_new[hit] - N[hit])
            aI[hit, k] = np.exp(np.log(a[hit]) + wk * h[hit]); cI[hit, k] = c[hit] + wk * (c_new[hit] - c[hit])
        a, c, N, m_old = a_new, c_new, N_new, m_new
    Nf = np.where(np.isnan(Nf), N, Nf); Nf = np.where(deep, 1.0, Nf)
    after = NI[None, :] >= Nf[:, None]; aI[after] = np.nan; cI[after] = np.nan   # no inspection after failure
    aI[deep, 0] = a0[deep]; cI[deep, 0] = c0[deep]
    return Nf / CPY, aI, cI


def weights(tf, aI, cI, times, delta, tool, mode="indep", a_acc=0.0, s=0.4):
    T = TOOLS[tool]; a50, l50 = T["a90"] * np.exp(-1.2816 * s), T["l90"] * np.exp(-1.2816 * s)
    cols = np.flatnonzero(np.isclose(np.mod(times + 1e-9, delta), 0, atol=1e-6) | (times == 0))
    A, C = aI[:, cols].astype(float), cI[:, cols].astype(float); valid = ~np.isnan(A) & (times[cols][None, :] < tf[:, None])
    A, C = np.where(valid, A, 1e-9), np.where(valid, C, 1e-9)
    pod = np.where(valid, Phi(np.log(A / a50) / s) * Phi(np.log(2 * C / l50) / s), 0.0)
    if mode == "dep":
        return 1.0 - pod.max(axis=1)
    prep = Phi((A - a_acc) / T["s_e"]) if a_acc > 0 else 1.0
    return np.prod(1.0 - pod * prep, axis=1)


def annual(tf, w):
    yrs = np.arange(0, HORIZON + 1); order = np.argsort(tf); cum = np.cumsum(w[order]) / w.size
    Pf = np.r_[0.0, cum][np.searchsorted(tf[order], yrs, "left")]
    return Pf, np.diff(Pf)


def peak_with_cov(tf, w):                                  # w includes the likelihood ratio
    Pf, p = annual(tf, w); n = int(p.argmax()) + 1
    x = w * ((tf >= n - 1) & (tf < n)); return p.max(), x.std(ddof=1) / np.sqrt(x.size) / max(x.mean(), 1e-300), Pf[-1]


deltas = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 13, 20])
times = np.unique(np.r_[0.0, np.concatenate([np.arange(d, HORIZON, d) for d in deltas])]); NI = times * CPY
Nsamp = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
A0MED = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0            # median initial depth (mm); D5 default 2 mm
TAG = sys.argv[3] if len(sys.argv) > 3 else "main"
A0SHIFT = np.log(A0MED / 2.0) / 0.4                                 # shift of u1 that moves the lognormal median of a0
print(f"run {TAG}: N = {Nsamp}, median initial depth {A0MED} mm", flush=True)
rng = np.random.default_rng(61); U = rng.standard_normal((Nsamp, 6))
MU = {"H2": np.zeros(6), "air": np.array([1.5, 0, 0, 1.0, 0, 0])}
data, LR = {}, {}
for env in ("H2", "air"):
    Ue = U + MU[env]; LR[env] = np.exp(-Ue @ MU[env] + MU[env] @ MU[env] / 2)
    t0 = time.time(); tf = np.empty(Nsamp); aI = np.empty((Nsamp, times.size), dtype=np.float32); cI = np.empty_like(aI)
    for i in range(0, Nsamp, 50_000):
        tf[i:i + 50_000], aI[i:i + 50_000], cI[i:i + 50_000] = paths(Ue[i:i + 50_000], env, NI)
    data[env] = (tf, aI, cI); fail = tf < HORIZON
    print(f"{env}: paths in {time.time() - t0:.0f} s; Pf(40 y) without inspection {np.mean(LR[env] * fail):.3e}; "
          f"samples failing within {HORIZON} y: {fail.sum()}", flush=True)
print("PoD at the initial flaw (EMAT): median over flaws %.3f; UT: %.3f" % tuple(
    np.median(Phi(np.log(data["H2"][1][:, 0] / (TOOLS[k]["a90"] * np.exp(-0.5126))) / 0.4) * Phi(np.log(2 * data["H2"][2][:, 0] / (TOOLS[k]["l90"] * np.exp(-0.5126))) / 0.4))
    for k in ("EMAT (gas line)", "UT (liquid line)")))

peaks = {}
for env in ("H2", "air"):
    tf, aI, cI = data[env]; peaks[(env, "none")] = peak_with_cov(tf, LR[env])
    for tool in TOOLS:
        for d in deltas:
            for mode in ("indep", "dep"):
                peaks[(env, tool, mode, d)] = peak_with_cov(tf, LR[env] * weights(tf, aI, cI, times, d, tool, mode))
for tool in TOOLS:
    print(f"\n[{tool}] peak annual Pf over 40 y per flaw, baseline + every Delta years  [CoV]")
    print(f"{'Delta (y)':>9s} | {'H2 indep':>18s} {'H2 dependent':>18s} | {'air indep':>18s} {'air dependent':>18s}")
    print(f"{'none':>9s} | {peaks[('H2', 'none')][0]:10.2e} [{peaks[('H2', 'none')][1]:5.1%}] {'':18s} | {peaks[('air', 'none')][0]:10.2e} [{peaks[('air', 'none')][1]:5.1%}]")
    for d in deltas:
        print(f"{d:9.2f} | " + " ".join(f"{peaks[(e, tool, m, d)][0]:10.2e} [{peaks[(e, tool, m, d)][1]:5.1%}]" + (" |" if (e, m) == ("H2", "dep") else "")
                                         for e in ("H2", "air") for m in ("indep", "dep")))

def longest(env, tool, mode, target):
    if peaks[(env, "none")][0] <= target: return "no inspection needed"
    ok = [d for d in deltas if peaks[(env, tool, mode, d)][0] <= target]
    return f"{max(ok):g} y" if ok else f"< {deltas.min():g} y"
print("\nLongest interval in the grid meeting a per-flaw peak annual target:")
for tool in TOOLS:
    for target in (2e-3, 1e-3, 1e-4, 1e-5):
        print(f"   [{tool:23s}] {target:.0e}:  H2 indep {longest('H2', tool, 'indep', target):>20s} | H2 dep {longest('H2', tool, 'dep', target):>20s} | "
              f"air indep {longest('air', tool, 'indep', target):>20s} | air dep {longest('air', tool, 'dep', target):>20s}")
print("\nPer-km target 1e-3 per km-yr (CSA Z662 Annex O leak limit state) -> per-flaw target 1e-3 / lambda; EMAT, independent:")
for lam in (0.1, 1.0, 10.0):
    print(f"   lambda = {lam:5.1f} flaws/km: per-flaw target {1e-3 / lam:.0e}: H2 {longest('H2', 'EMAT (gas line)', 'indep', 1e-3 / lam):>20s} | air {longest('air', 'EMAT (gas line)', 'indep', 1e-3 / lam):>20s}")

tfH, aH, cH = data["H2"]
print("\nEMAT, H2, independent: sizing error s_e = 1.86 mm, repair only if measured depth > a_acc")
acc = {}
for a_acc in (0.0, 2e-3, 4e-3, 6e-3):
    for d in (1, 2, 4):
        acc[(a_acc, d)] = peak_with_cov(tfH, weights(tfH, aH, cH, times, d, "EMAT (gas line)", "indep", a_acc=a_acc))
    print(f"   a_acc = {a_acc * 1e3:3.0f} mm:  " + "  ".join(f"Delta {d} y: {acc[(a_acc, d)][0]:.2e}" for d in (1, 2, 4)))
print("\nEMAT, H2, independent: PoD scatter s (assumed 0.4) at Delta = 1, 2, 4 y")
for s_ in (0.2, 0.4, 0.6):
    print(f"   s = {s_}: " + "  ".join(f"Delta {d} y: {peak_with_cov(tfH, weights(tfH, aH, cH, times, d, 'EMAT (gas line)', 'indep', s=s_))[0]:.2e}" for d in (1, 2, 4)))
print("\nEffect of the air floor on hydrogen (EMAT, independent), from the v1 run without floor is in d6_v1_run.log (illustrative PoD only);"
      f" with floor, illustrative PoD: Delta 2 y -> {peaks[('H2', 'illustrative (lesson 1)', 'indep', 2)][0]:.2e} (v1 without floor: 8.68e-05)")

curves = {}
for e in ("H2", "air"):
    tf, aI, cI = data[e]; curves[f"{e}_none"] = annual(tf, LR[e])[1]
    for d in (1, 2, 4):
        curves[f"{e}_EMAT_{d}"] = annual(tf, LR[e] * weights(tf, aI, cI, times, d, "EMAT (gas line)", "indep"))[1]
np.savez(f"d6_results_{TAG}.npz", deltas=deltas, a0med=A0MED,
         **{f"cov_{e}_{tool[:4]}_{m}": np.array([peaks[(e, tool, m, d)][1] for d in deltas]) for e in ("H2", "air") for tool in TOOLS for m in ("indep", "dep")},
         **{f"curve_{k}": v for k, v in curves.items()},
         acc=np.array([[acc[(a, d)][0] for d in (1, 2, 4)] for a in (0.0, 2e-3, 4e-3, 6e-3)]),
         svals=np.array([[peak_with_cov(tfH, weights(tfH, aH, cH, times, d, "EMAT (gas line)", "indep", s=s_))[0] for d in (1, 2, 4)] for s_ in (0.2, 0.4, 0.6)]), **{f"{e}_{tool[:4]}_{m}": np.array([peaks[(e, tool, m, d)][0] for d in deltas])
                                               for e in ("H2", "air") for tool in TOOLS for m in ("indep", "dep")},
         H2_none=peaks[("H2", "none")][0], air_none=peaks[("air", "none")][0])

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0)); E_ = "EMAT (gas line)"
for e, c in (("H2", "#eb6834"), ("air", "#2a78d6")):
    for m, ls, mk in (("indep", "-", "o"), ("dep", "--", "s")):
        ok = [d for d in deltas if peaks[(e, E_, m, d)][1] < 0.3]
        ax[0].loglog(ok, [peaks[(e, E_, m, d)][0] for d in ok], color=c, ls=ls, marker=mk, ms=4,
                     label=f"{'hydrogen' if e == 'H2' else 'air'}, EMAT, {'independent' if m == 'indep' else 'fully dependent'}")
    ax[0].axhline(peaks[(e, "none")][0], color=c, lw=0.8, ls=":")
ok = [d for d in deltas if peaks[("H2", "UT (liquid line)", "indep", d)][1] < 0.3]
ax[0].loglog(ok, [peaks[("H2", "UT (liquid line)", "indep", d)][0] for d in ok], color="#8a5cd1", lw=1, marker=".", label="hydrogen, UT tool (liquid lines only)")
for tg in (1e-3, 1e-4, 1e-5):
    ax[0].axhline(tg, color="#999", lw=0.6); ax[0].text(0.26, tg * 1.15, f"{tg:.0e}", fontsize=7, color="#666")
ax[0].set_xlabel(r"inspection interval $\Delta$ (years)"); ax[0].set_ylabel("peak annual Pf per flaw")
ax[0].set_title("(a) risk against interval (CoV < 30 %)", fontsize=10); ax[0].set_ylim(1e-13, 0.1)
yrs = np.arange(1, HORIZON + 1)
for e, c in (("H2", "#eb6834"), ("air", "#2a78d6")):
    tf, aI, cI = data[e]
    p0 = annual(tf, LR[e])[1]; ax[1].semilogy(yrs, np.where(p0 > 0, p0, np.nan), color=c, ls=":", lw=1)
    p = annual(tf, LR[e] * weights(tf, aI, cI, times, 2, E_, "indep"))[1]
    ax[1].semilogy(yrs, np.where(p > 0, p, np.nan), color=c, label=f"{'hydrogen' if e == 'H2' else 'air'}, EMAT every 2 y")
ax[1].set_xlabel("year"); ax[1].set_ylabel("annual Pf per flaw"); ax[1].set_ylim(1e-12, 0.1)
ax[1].set_title("(b) annual Pf, every 2 years (dotted: none)", fontsize=10); ax[1].legend(frameon=False, fontsize=8)
for a_acc, c in zip((0.0, 2e-3, 4e-3, 6e-3), ("#222", "#1baf7a", "#8a5cd1", "#e87ba4")):
    ax[2].semilogy((1, 2, 4), [acc[(a_acc, d)][0] for d in (1, 2, 4)], marker="o", ms=4, color=c,
                   label="repair every detection" if a_acc == 0 else f"repair if sized > {a_acc * 1e3:.0f} mm")
ax[2].set_xlabel(r"inspection interval $\Delta$ (years)"); ax[2].set_ylabel("peak annual Pf per flaw"); ax[2].set_xticks((1, 2, 4))
ax[2].set_title("(c) hydrogen, EMAT: acceptance depth", fontsize=10); ax[2].legend(frameon=False, fontsize=8)
h_, l_ = ax[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.savefig(f"d6_deliverable_figure_{TAG}.png", dpi=200); print(f"saved d6_deliverable_figure_{TAG}.png")

if TAG != "main": sys.exit(0)
# ---------- convergence in the integration step (same 50 000 inputs, hydrogen, EMAT) ----------
print("\nStep-size check, hydrogen, 50 000 samples, NSTEP = 200 and 400 against 800:")
Us = U[:50_000]; res_ = {nst: paths(Us, "H2", NI, nstep=nst) for nst in (200, 400, 800)}
tf8, aI8, cI8 = res_[800]
for nst in (200, 400):
    tf_s, aI_s, cI_s = res_[nst]; m = ~np.isnan(aI8) & ~np.isnan(aI_s)
    pf_s, pf8 = (annual(x, weights(x, y, z, times, 2, E_, "indep"))[0][-1] for x, y, z in ((tf_s, aI_s, cI_s), (tf8, aI8, cI8)))
    print(f"   NSTEP {nst}: max |dt_f|/t_f = {np.max(np.abs(tf_s / tf8 - 1)):.1e};  max |da|/a at inspections = {np.max(np.abs(aI_s[m] / aI8[m] - 1)):.1e};"
          f"  cumulative Pf(40 y), EMAT every 2 y: {pf_s:.5e} vs {pf8:.5e} ({100 * (pf_s / pf8 - 1):+.3f} %)")
