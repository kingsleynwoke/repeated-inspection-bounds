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
h = J("upper_limit_count"); assert h["by length"]["exceeded"] == 0 and h["by length"]["cases"] == 41
has(f"this happened in {h['one value']['exceeded']} with one value per sequence, by up to {h['one value']['largest']:.1f} cracks")
assert (h["one value, finer bands"]["exceeded"], h["by length, finer bands"]["exceeded"]) == (17, 2) and h["by length, finer bands"]["largest"] < 0.65; has("it happened in 17 and in two, the latter by at most 0.6 cracks")
c = J("convair"); o, v, l = (c[f"panel bands, {k}"] for k in ("known", "one value", "by length"))
has(f"there were {o['without_xray'][0]:.0f} complete misses, and independence predicted {o['without_xray'][1]:.1f}")
has(f"One value per sequence gave {v['without_xray'][2]:.1f} to {v['without_xray'][3]:.1f}"); has(f"gave {l['without_xray'][2]:.1f} to {l['without_xray'][3]:.1f}. With the finer division independence predicted {J('fine_band_check')['1973, without X-ray, known']['totals'][1]}")
has(f"& one value & 16 & {v['without_xray'][2]:.1f} & {v['without_xray'][3]:.1f} & {v['inside_without_xray']} of 6"); has(f"& by length & 16 & {l['without_xray'][2]:.1f} & {l['without_xray'][3]:.1f} & {l['inside_without_xray']} of 6")
has(f"independence predicted {J('fine_band_check')['1974, all, known']['totals'][1]} and the 95")
w = J("two_laboratories"); assert w["matched"] == 110 and w["panel bands PUE"]["both"] == 7
has(f"{w['panel bands PUE']['both_if_unrelated']:.1f} would be expected with the original bands and {w['fine bands PUE']['both_if_unrelated']:.1f} with the finer")
x = J("six_inspections"); a, b, e, f = (x[f"{k}, all"] for k in ("panel bands, from 1974", "panel bands, from 1973", "fine bands, from 1974", "fine bands, from 1973"))
has(f"limits of {a[2]:.1f} and {a[3]:.1f} for six"); has(f"gave {b[2]:.1f} and {b[3]:.1f}. Independence predicted {a[1]:.1f} and {b[1]:.1f}"); has(f"predicted {e[1]:.1f} and {f[1]:.1f}, and the limits of {e[2]:.1f} to {e[3]:.1f} and {f[2]:.1f} to {f[3]:.1f}")
y = J("fourth_inspection"); z = J("fourth_inspection_check"); a, b, m = y["original bands, P+U+E"], y["finer bands, P+U+E"], z["main"]
assert y["cracks"] == m["cracks"] == 266 and len(y["panels_left_out"]) == 11 and (z["totals_equal"], z["totals_different"]) == (22, 6) and a["missed_by_all_four"] == m["also_by_convair"]
has(f"there were {m['missed_by_three']} cases in which"); has(f"again in {m['also_by_convair']} of them ({100*m['also_by_convair']/m['missed_by_three']:.0f}\\%), but in only {m['rest_missed']} of the remaining {m['rest']} cases ({100*m['rest_missed']/m['rest']:.1f}\\%)")
has(f"{a['expected_if_unrelated_within_band']} common misses would be expected with the original bands and {b['expected_if_unrelated_within_band']} with the finer"); has("excess are %.1f to %.1f and %.1f to %.1f" % (*a["excess_over_unrelated_ci"], *b["excess_over_unrelated_ci"]))
q, r = z["uniquely linked panels"], z["all panels, linked cracks"]; has(f"It is {q['also_by_convair']} of {q['missed_by_three']} for the panels"); has(f"and {r['also_by_convair']} of {r['missed_by_three']} for all linked")
has(f"Independence gives {a['independent_four']}, and the limits of {a['lower_four']} and {a['upper_four']} contain"); has(f"independence gives {b['independent_four']}, and the limits of {b['lower_four']} to {b['upper_four']} are")
for w in ("pipeline", "Beta", "simulat", "hydrogen"): assert w not in re.sub(r"\\bib.*", "", t).replace("simultaneous", ""), w
print(N, "values agree with the saved results.")
