"""Check the numbers of the manuscript against the saved results and the source records."""
import json, re, numpy as np, pandas as pd
t = open("manuscript/Paper_1.tex", encoding="utf-8").read(); J = lambda n: json.load(open(f"results/{n}.json"))
V, X, B, s, u = J("measured_examples"), J("example_P1"), J("bootstrap_examples"), J("smooth_pod"), J("truncated_uncertainty"); N = 0
def has(x):
    global N
    assert x in t, x
    N += 1
has(open("manuscript/measured_rows.tex", encoding="utf-8").read().strip())
P = V["Panel P1"]; f = lambda x, d=1: f"{100*x:.{d}f}"
for x in (f"\\mu_1={P['mu'][0]:.3f}", f"\\mu_2={P['mu'][1]:.3f}", f"{f(P['lo210'])}\\% to {f(P['up210'])}\\%", f"{f(P['lo310'])}\\% to {f(P['up310'])}\\%", f"b_j={X['miss2']:.4f}", f"c_j={X['miss1']:.4f}", f"[0,{X['window'][1]:.4f}]", f"[{P['lo210']:.4f},{P['up210']:.4f}]", f"{X['ind'][2]*1e7:.1f}\\times10^{{-7}}", f"difference is {X['maxdiff3']:.3f}"): has(x)
L = lambda k: [v[k] for v in V.values()]
for x in (f"{f(min(L('up110')))}\\% to {f(max(L('up110')))}\\%", f"At least {f(min(L('lo310')),2)}\\%", f"at least {f(max(L('lo310')))}\\%", f"At most {f(min(L('up310')))}\\% to {f(max(L('up310')))}\\%"): has(x)
b = [v["infeasible"] for v in B.values()]; has(f"between {min(b)} and {max(b)} per procedure"); has(f"at least {min(v['min_ratio'] for v in B.values()):.1f} times")
for v in V.values(): assert v["lo310"] >= v["lo210"] >= v["ind10"] and v["up310"] <= v["up210"] <= v["up110"] and abs(1-3*v["mu"][0]+3*v["mu"][1]-v["mu"][2]-v["missed3"]) < 1e-12
z = pd.read_csv("source/panel_predictions.csv"); c = z[["independent", "lower", "upper"]].sum(); has(f"{z.all_missed.sum()} &".replace(" &", "&") if False else f"All &{z.all_missed.sum()}&{c.iloc[0]:.2f}&{c.iloc[1]:.2f}&{c.iloc[2]:.2f}&{z.projected.sum()}")
for k in ("smooth_linear", "smooth_quadratic"): has(f"{s[k]:.2f}"); has("%.1f to %.1f" % tuple(s["excess_ci95"][k])); has(f"{s['brier'][k]:.5f}")
has("%.1f to %.1f" % tuple(u["observed_minus_independent"])); a = u["upper_minus_observed"]; has(f"${a[0]:.1f}$ to ${a[1]:.1f}$")
# second experiment (1974)
k = J("known_miss_1974"); has(f"{k['observations']:,} observations on 311 cracks in {k['panels']} panels"); a = k["totals"]
has(f"missed the crack in {a[0]:.0f} observations. Independence predicted {a[1]}, and the fitted limits were {a[2]} and {a[3]}"); assert k["inside"] == 12
has("%d to %d for observed minus independent" % tuple(int(v + .5) for v in k["observed_minus_independent"])); has(f"{k['misses_short']} of the 700 complete misses")
M = [q for q in k["nu2_short"] if " X" not in q]
for d, w in (("nu2_short", "shorter than 0.10~in"), ("nu2_long", "for longer ones")): y = [k[d][q] for q in M]; has(f"{min(y):.2f} to {max(y):.2f}"); has(w)
assert all(k["short_minus_long_95"][q][0] > 0 for q in M)
z = open("results/size_dependent_test.txt").read(); W = {}
for l in z.splitlines():
    if "inside" in l: W[tuple(v.strip() for v in l.split("|")[:2])] = ([float(v) for v in re.search(r"\[(.*?)\]", l)[1].split()], re.search(r"inside (\d+) of (\d+)", l).groups())
for n in ("1975 paper bands", "1974 panel bands"):
    for q in ("one value (paper)", "by crack length"): v, i = W[n, q]; has(f"{v[0]:.0f} & {v[2]:.1f} & {v[3]:.1f} & {i[0]} of {i[1]}")
y = re.search(r"known misses, fine bands \[(.*?)\]", open("results/short_crack_check.txt").read())[1].split(); has(f"predicted {y[1]}"); has(f"became {y[2]} and {y[3]}")
g = J("general_dynamics"); a, b, c = (g["panel bands, " + q] for q in ("known", "one value", "by length"))
has(f"with {a['totals'][0]:.0f} complete misses"); has(f"Independence predicted {a['totals'][1]}"); has(f"limits were {a['totals'][2]} and {a['totals'][3]}"); has(f"gave {b['totals'][2]} to {b['totals'][3]}"); has(f"gave {c['totals'][2]} to {c['totals'][3]}"); has("excess was %.0f to %.0f" % tuple(a["observed_minus_independent"]))
assert (a["inside"], b["inside"], c["inside"]) == (3, 4, 2)
h = J("upper_limit_count"); assert h["by length"]["exceeded"] == 0 and h["by length"]["cases"] == 33
has(f"this happened in {h['one value']['exceeded']} with one value per sequence, by up to {h['one value']['largest']:.1f} cracks")
for w in ("pipeline", "Beta", "simulat", "hydrogen"): assert w not in re.sub(r"\\bib.*", "", t).replace("simultaneous", ""), w
print(N, "values agree with the saved results.")
