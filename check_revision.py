"""Check every new number in the revised manuscript against the saved results."""
import json, re, csv
import numpy as np
t = open("manuscript/Paper_1.tex", encoding="utf-8").read()
d = json.load(open("results/asme_curves.json")); c = d["curves_per_1000"]; z = lambda k, m: sum(c[k][m]); T = d["target_40y_per_1000"]
s = json.load(open("results/smooth_pod.json")); u = json.load(open("results/truncated_uncertainty.json"))
from threshold_test import compute
p = compute(d["nu2_cross_5y"])
def has(x, ctx):
    assert x in t, (ctx, x)
for f in ("asme_rows", "asme_sens_rows"): has(open(f"manuscript/{f}.tex", encoding="utf-8").read().strip(), f)
assert [k for k in c if z(k, "independent") < T] == ["1", "2", "3", "4", "5"]
assert not [k for k in c if z(k, "up1") < T] and [k for k in c if z(k, "up2") < T] == ["1", "2", "3"]
assert [k for k in c if z(k, "lo2") > T > z(k, "independent")] == ["5"] and z("4", "lo3") > T > z("4", "independent")
for m in ("lo", "up"):
    for a, b in zip(("scenario",) * 3, "123"):
        for k in c: assert (np.array(c[k][m + b]) <= np.array(c[k][a]) + 1e-9).all() if m == "lo" else (np.array(c[k][m + b]) >= np.array(c[k][a]) - 1e-9).all()
assert min(max(c[k]["independent"]) for k in c) > 1
has(f"${z('5','lo2'):.2f}\\pm{d['cum_se']['5']['lo2']:.2f}$ against ${z('5','independent'):.2f}\\pm{d['cum_se']['5']['independent']:.2f}$", "5y")
r = lambda m: [z(k, m) / z(k, "independent") for k in "125"]
a = [f"{x:.1f}" for x in r("lo2")]; has(f"is {a[0]} times the independent value for annual inspection, {a[1]} times for two-yearly and {a[2]} times", "ratio")
a = [f"{x:.1f}" for x in r("scenario")]; has(f"gives {a[0]}, {a[1]} and {a[2]} times", "scen")
has(f"\\nu_2^*={d['nu2_cross_5y']:.4f}\\pm{d['nu2_cross_5y_se']:.4f}", "cross"); has(f"{1000*d['uninspected_40y']:.0f} of 1,000", "unins")
has("1.2\\times10^{-5}", "step"); assert round(d["step_rel_400_800"] * 1e5, 1) == 1.2
has(f"${z('1','up1'):.2f}\\pm{d['cum_se']['1']['up1']:.2f}$", "annual upper"); has(f"{z('4','lo3'):.2f} to {z('4','up3'):.2f}", "4y three moments")
for x in (s["smooth_linear"], s["smooth_quadratic"]): has(f"{x:.2f}", "smooth")
for k in ("smooth_linear", "smooth_quadratic"):
    has("%.1f to %.1f" % tuple(s["excess_ci95"][k]), k); has(f"{s['brier'][k]:.5f}", k)
has("%.1f to %.1f" % tuple(u["observed_minus_independent"]), "trunc"); a = u["upper_minus_observed"]; has(f"${a[0]:.1f}$ to ${a[1]:.1f}$", "trunc")
k = p.critical_count.tolist(); w = (100 * p.power).round(1).tolist()
has(f"required {k[0]} redetections for independence and {k[1]} for", "power"); has(f"{w[0]}\\% and {w[1]}\\%", "power")
has(f"{w[3]}\\% (critical counts {k[2]:,} and {k[3]:,})", "power"); has(f"{w[5]}\\% (critical counts {k[4]:,} and {k[5]:,})", "power")
S = list(csv.DictReader(open("results/asme_sweep.csv"))); assert len(S) == 140
F = [x for x in S if float(x["ind_40y"]) < T <= float(x["lo2_40y"])]; P = [x for x in S if float(x["ind_peak"]) < 1 <= float(x["lo2_peak"])]
print("40-year reversals", [(x["wall_mm"], x["R"], x["law"], x["interval_y"]) for x in F], "peak reversals", len(P))
print("above target under independence", sum(float(x["ind_40y"]) >= T for x in S), "safe even at upper", sum(float(x["up2_40y"]) < T for x in S), "undecided", sum(float(x["ind_40y"]) < T and float(x["lo2_40y"]) < T <= float(x["up2_40y"]) for x in S))
assert "@@" not in t and "NwokebirinwaPaper6" not in t
print("All checked numbers agree with the saved results.")
