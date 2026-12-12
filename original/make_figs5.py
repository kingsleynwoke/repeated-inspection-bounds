"""Figures for the repeated-inspection paper. Figures 1-2 are computed here; 3-4 read the JSON outputs of
estimator_study.py, mle_sizing.py and app/app_intervals.py."""
import json, os, itertools
import numpy as np, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; os.makedirs("figs", exist_ok=True)   # output folder
from scipy.stats import norm
from theory import pattern_probs_general, D_multiplicative, conditional, moment_bounds

C1, C2, C3, C4, C5, C6 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a5cd1"
INK, MUTED = "#222222", "#777777"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.4, "axes.edgecolor": "#444444", "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "legend.frameon": False, "savefig.dpi": 300})
W1, W2 = 3.5, 7.0
os.makedirs("figs", exist_ok=True)
def save(fig, name):
    fig.tight_layout(); fig.savefig(f"figs/{name}.pdf"); fig.savefig(f"figs/{name}.png"); plt.close(fig)

A_at, A_w = np.array([1.0, 0.3]), np.array([0.7, 0.3])
mu1, mu2 = A_w @ A_at, A_w @ A_at ** 2
B_at, B_w = np.array([0.0, mu2 / mu1]), np.array([1 - mu1 ** 2 / mu2, mu1 ** 2 / mu2])
pod = lambda a: norm.cdf((np.log(a) - np.log(1.91)) / 0.4)

# Fig 1: two populations, same two-run data, different third run ----------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.5), gridspec_kw={"width_ratios": [0.8, 1.1, 1.1]})
a0 = ax[0]
a0.bar(A_at - 0.012, A_w, width=0.024, color=C1, label="A: 30% with $M = 0.3$")
a0.bar(B_at + 0.012, B_w, width=0.024, color=C2, label=f"B: {100*B_w[0]:.1f}% with $M = 0$")
a0.set_xlabel("detectability $M$"); a0.set_ylabel("share of cracks"); a0.set_xlim(-0.06, 1.06); a0.set_ylim(0, 1.3)
a0.legend(loc="upper left", fontsize=6.6); a0.set_title("(a) two crack populations", fontsize=9)
depth = np.linspace(1.0, 6.0, 120); g = 1.25
for k, (runs, t) in enumerate([(2, "(b) two runs: identical"), (3, "(c) three runs: different")]):
    a = ax[k + 1]
    for pat, ls in [((1,) * runs, "-"), ((1,) + (0,) * (runs - 1), "--")]:
        for at, w, col in [(A_at, A_w, C1), (B_at, B_w, C2)]:
            v = [conditional(pattern_probs_general(D_multiplicative(at, w, [pod(d * g ** j) for j in range(runs)]), runs))[pat] for d in depth]
            a.plot(depth, v, color=col, ls=ls, lw=1.6 if col == C2 else 2.6, alpha=0.9 if col == C2 else 0.45)
    a.set_xlabel("crack depth at first run (mm)"); a.set_ylabel("share of cracks found"); a.set_title(t, fontsize=9); a.set_ylim(0, 1)
    lab_all = "found in every run" ; lab_one = "found in the first run only"
    a.text(5.9, 0.9 if runs == 2 else 0.83, lab_all, ha="right", fontsize=7); a.text(5.9, 0.2 if runs == 2 else 0.12, lab_one, ha="right", fontsize=7)
save(fig, "fig1_identical")

# Fig 2: what risk statements r runs support -------------------------------------------------------------
grid = np.linspace(0, 1, 4001)
K = np.arange(1, 11); p = 0.8
from scipy.stats import beta as _beta
TA, TB = 3.0, 0.8                                   # true detectability: Beta(3, 0.8), mean 0.79, not an extreme case
fig, ax = plt.subplots(figsize=(W1, 2.6))
m1, m2, m3 = (_beta.moment(k, TA, TB) for k in (1, 2, 3))
truth = [_beta.expect(lambda m: (1 - m * p) ** k, args=(TA, TB)) for k in K]
for mom, col, lab in [([m1], C4, "average POD only"), ([m1, m2], C1, "two runs ($\\nu_2$)"), ([m1, m2, m3], C3, "three runs ($\\nu_2, \\nu_3$)")]:
    lo, hi = [], []
    for k in K:
        phi = (1 - grid * p) ** k
        l, h, _, _ = moment_bounds(phi, grid, mom); lo.append(l); hi.append(h)
    ax.fill_between(K, lo, hi, color=col, alpha=0.18, lw=0); ax.plot(K, hi, color=col, lw=1.2, label=lab); ax.plot(K, lo, color=col, lw=0.8, ls=":")
ax.plot(K, (1 - m1 * p) ** K, color=INK, ls="--", lw=1.0, label="independent runs")
ax.plot(K, truth, color=C2, lw=1.4, marker="o", ms=2.5, label="true population")
ax.set_yscale("log"); ax.set_xlabel("number of inspections $K$"); ax.set_ylabel("probability of escaping all $K$")
ax.set_ylim(1e-5, 1); ax.legend(loc="lower left", fontsize=6.8)
save(fig, "fig2_bounds")
print("figures 1-2 written")

# Fig 3: estimation ----------------------------------------------------------------------------------------
if os.path.exists("mle_sizing.json"):
    est = json.load(open("estimator_study.json")); mle = json.load(open("mle_sizing.json"))
    nu2 = est["nu2"]; prec = np.array(est["precision"])
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
    a = ax[0]
    a.fill_between(prec[:, 0], prec[:, 1] - 2 * prec[:, 2], prec[:, 1] + 2 * prec[:, 2], color=C1, alpha=0.18, lw=0)
    a.plot(prec[:, 0], prec[:, 1], color=C1, marker="o", ms=3, label="population A: mean $\\pm$ 2 s.d.")
    i0 = est["independent_200"]
    a.errorbar([200], [i0[0]], yerr=[2 * i0[1]], color=INK, marker="s", ms=3, capsize=2, lw=1, label="independent runs (200 flaws)")
    a.axhline(nu2, color=C2, lw=1, ls="--"); a.text(1000, nu2 + 0.012, "$\\nu_2 = 1.165$", ha="right", fontsize=7.5, color=C2)
    a.axhline(1.0, color=MUTED, lw=0.8, ls=":")
    a.set_xscale("log"); a.set_xticks([50, 100, 200, 500, 1000]); a.set_xticklabels(["50", "100", "200", "500", "1000"]); a.set_xlabel("flaws found at least once"); a.set_ylabel("re-detection ratio $R$")
    a.set_title("(a) precision", fontsize=9); a.legend(loc="lower right", fontsize=6.8); a.set_ylim(0.9, 1.4)
    a = ax[1]
    se = np.array([0.0, 0.5, 1.0, 1.86]); rob = est["robustness"]
    naive = [rob[f"sizing {s}"][0] for s in se]; corr = [rob[f"sizing {s}"][1] for s in se]
    a.plot(se, naive, color=C4, marker="o", ms=3, label="ratio, POD at measured size")
    a.plot(se, corr, color=C6, marker="^", ms=3, label="ratio, POD averaged over error")
    ms = [0.5, 1.0, 1.86]
    big = [nu2] + [mle[str(s)][0] for s in ms]; m300 = [mle[str(s)][1] for s in ms]; s300 = [mle[str(s)][2] for s in ms]
    a.plot(se, big, color=C3, marker="s", ms=3, label="conditional likelihood")
    a.errorbar(np.array(ms) + 0.04, m300, yerr=np.array(s300) * 2, color=C3, ls="none", capsize=2, lw=0.9, marker=".", ms=2,
               label="cond. likelihood, 300 flaws ($\\pm$ 2 s.d.)")
    a.axhline(nu2, color=C2, lw=1, ls="--")
    a.set_xlabel("sizing error s.d. (mm)"); a.set_ylabel("estimate of $\\nu_2$"); a.set_title("(b) sizing error", fontsize=9)
    a.legend(loc="upper left", fontsize=6.6); a.set_ylim(0.9, 1.55)
    save(fig, "fig3_estimation"); print("figure 3 written")

# Fig 4: application --------------------------------------------------------------------------------------
if os.path.exists("app/app_curves.json"):
    A = json.load(open("app/app_curves.json")); Y = np.array(A["years"]); TGT = 1e-3
    dl = [0.5, 1, 1.5, 2, 3, 4, 5]; cur = lambda d, k: np.array(A["curves"][str(d)][k])
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.85))
    bands = [("1", C4, "average POD only"), ("2", C1, "two runs"), ("3", C3, "three runs")]
    a = ax[0]; d = 1
    for r, col, lab in bands:
        a.fill_between(Y, cur(d, "lo" + r), cur(d, "up" + r), color=col, alpha=0.16, lw=0, step="mid")
        a.step(Y, cur(d, "up" + r), color=col, lw=1.1, where="mid", label=lab)
    a.step(Y, cur(d, "independent"), color=INK, ls="--", lw=1.0, where="mid", label="independent runs")
    a.step(Y, cur(d, "truth"), color=C2, lw=1.4, where="mid", label="true population")
    a.axhline(TGT, color=MUTED, lw=0.8, ls=":")
    a.set_yscale("log"); a.set_ylim(1e-5, 1e-2); a.set_xlim(0, 40)
    a.set_xlabel("year of service"); a.set_ylabel("annual failure probability"); a.set_title("(a) inspection every year", fontsize=9)
    for k, (key, ttl, ylab) in enumerate([("peak", "(b) peak over 40 years", "peak annual failure probability"),
                                          ("sum", "(c) failure within 40 years", "probability of failure in 40 years")]):
        a = ax[k + 1]; f = (lambda v: v.max()) if key == "peak" else (lambda v: v.sum())
        for r, col, lab in bands:
            lo = [f(cur(d, "lo" + r)) for d in dl]; up = [f(cur(d, "up" + r)) for d in dl]
            a.fill_between(dl, lo, up, color=col, alpha=0.16, lw=0); a.plot(dl, up, color=col, lw=1.1); a.plot(dl, lo, color=col, lw=0.7, ls=":")
        a.plot(dl, [f(cur(d, "independent")) for d in dl], color=INK, ls="--", lw=1.0)
        a.plot(dl, [f(cur(d, "truth")) for d in dl], color=C2, lw=1.4, marker="o", ms=2.5)
        if key == "peak":
            a.axhline(TGT, color=MUTED, lw=0.8, ls=":"); a.text(5, TGT * 0.82, "target $10^{-3}$", ha="right", va="top", fontsize=7, color=MUTED)
        a.set_yscale("log"); a.set_xlabel("inspection interval (years)"); a.set_ylabel(ylab); a.set_title(ttl, fontsize=9)
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.legend(h, l, loc="upper center", ncol=5, fontsize=7.2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig("figs/fig4_application.pdf"); fig.savefig("figs/fig4_application.png"); plt.close(fig); print("figure 4 written")

# Fig 5: real repeated inspections (Rummel et al. 1975) ----------------------------------------------------
if os.path.exists("realdata/rummel_bounds.json") and os.path.exists("realdata/weld_results.json"):
    import pandas as pd
    rb = json.load(open("realdata/rummel_bounds.json")); rp = json.load(open("realdata/rummel_pooled.json"))
    wr = json.load(open("realdata/weld_results.json"))
    T4 = pd.read_csv("realdata/table_III4.csv"); WP = pd.read_csv("realdata/table_V6_V9_penetrant.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw={"width_ratios": [1.45, 1]})
    a = ax[0]
    labs = {"P": "PT", "U": "UT", "E": "ET"}
    items = [(f"{labs[c[0]]} {c[1]}", v["observed"], v["indep_curve"], v["bounds"]) for c, v in rb["within"].items()]
    items += [(f"{labs[m]}", v["observed"], v["independent"], v["bounds"]) for m, v in rb["six"].items()]
    for cfg, lab in (("crown", "weld\ncrown"), ("flush", "weld\nflush")):
        cs = [wr["cells"][f"{cfg}{q}"] for q in (1, 2, 3)]
        items.append((lab, sum(c["observed"] for c in cs), sum(c["independent"] for c in cs),
                      [sum(c["bounds"][0] for c in cs), sum(c["bounds"][1] for c in cs)]))
    x = np.arange(len(items))
    for i, (lab, o, ind, (lo, hi)) in enumerate(items):
        a.plot([i, i], [max(lo, 0.05), hi], color=C1, lw=5, alpha=0.35, solid_capstyle="butt", label="bounds from pairs" if i == 0 else None)
        a.plot(i, ind, "x", color=INK, ms=5, label="independence" if i == 0 else None)
        a.plot(i, o, "o", color=C2, ms=4.5, label="observed" if i == 0 else None)
    for xv in (6.5, 9.5):
        a.axvline(xv, color=MUTED, lw=0.6, ls=":")
    a.text(3, 45, "stiffened panels, 3 operators", ha="center", fontsize=6.8, color=MUTED)
    a.text(8, 45, "seq. 1+2, 6 ops", ha="center", fontsize=6.8, color=MUTED); a.text(10.5, 45, "welds, PT", ha="center", fontsize=6.8, color=MUTED)
    a.set_xticks(x); a.set_xticklabels([it[0] for it in items], fontsize=6.3); a.set_yscale("log"); a.set_ylim(0.04, 90)
    a.set_ylabel("cracks missed by every operator"); a.set_title("(a) cracks missed by all", fontsize=9)
    a.legend(loc="lower left", fontsize=6.8, ncol=1)
    a = ax[1]
    for name, rows, L, col, mk in [("stiffened panels, all methods", rp["all"]["bands"], T4.length_in.values, C1, "o"),
                                   ("weld panels, penetrant", wr["bands"], WP.length_in.values, C2, "s")]:
        bb = np.array(rows); xc = [np.median(L[(L >= lo) & (L < hi)]) for lo, hi in bb[:, :2]]
        a.errorbar(np.array(xc) * 25.4, bb[:, 3], yerr=[bb[:, 3] - bb[:, 4], bb[:, 5] - bb[:, 3]], color=col, marker=mk, ms=4, capsize=2, lw=1.2, label=name)
    a.axhline(1, color=MUTED, lw=0.8, ls=":")
    a.set_xscale("log"); a.set_xticks([1.5, 3, 5, 10, 20]); a.set_xticklabels(["1.5", "3", "5", "10", "20"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("crack length, band median (mm)"); a.set_ylabel("re-detection ratio $R$"); a.set_title("(b) by crack length", fontsize=9)
    a.legend(loc="upper right", fontsize=6.6)
    save(fig, "fig5_rummel"); print("figure 5 written")
