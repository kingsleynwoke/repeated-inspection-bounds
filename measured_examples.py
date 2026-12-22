"""Figs 1 and 2 and the ten-inspection table. Every input is a count from Rummel et al. (1975); nothing is assumed or simulated.
h is the chance that one inspection finds a randomly chosen crack. For K hits by three operators, the averages of K/3, K(K-1)/6 and
K(K-1)(K-2)/6 estimate E[h], E[h^2], E[h^3]. Bounds: principal representations of Theorem 2."""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import linprog
H = pathlib.Path(__file__).resolve().parent; FIG = H/"manuscript/figs"
M = {"III4": "P1 P2 P3 U1 U2 E1 E2".split(), "weld": "P1 P2 P3".split()}
def moments(k): return (k/3).mean(), (k*(k-1)/6).mean(), (k*(k-1)*(k-2)/6).mean()
def reps(m):
    a, b, c = m; R = {"lo1": ([a], [1.]), "up1": ([0, 1], [1-a, a]), "up2": ([0, b/a], [1-a*a/b, a*a/b])}
    y = (a-b)/(1-a); w = (a-y)/(1-y); R["lo2"] = ([y, 1], [1-w, w])
    xi = (b-c)/(a-b); wx = (a-b)/(xi*(1-xi)); w1 = a-wx*xi; R["up3"] = ([0, xi, 1], [1-wx-w1, wx, w1])
    A = np.array([[1, a], [a, b]]); c1, c0 = np.linalg.solve(np.array([[a, 1], [b, a]]), [b, c]); r = np.sort(np.roots([1, -c1, -c0]).real)
    w = (a-r[0])/(r[1]-r[0]); R["lo3"] = (r.tolist(), [1-w, w])
    for n, (x, p) in R.items():
        x, p = np.array(x, float), np.array(p, float); assert p.min() > -1e-12 and x.min() > -1e-12 and x.max() < 1+1e-12, (n, x, p)
        for j in range(int(n[-1])): assert abs(p@x**(j+1)-m[j]) < 1e-10, n
        R[n] = (x, p)
    return R
esc = lambda r, n: float(r[1]@(1-r[0])**n)
out = {}; D = {}
for s in M:
    r = [l.split() for l in open(H/f"source/{s}.txt")]; r = [w for w in r if len(w) == 3 and w[2] != "---"]
    for j, meth in enumerate(M[s]):
        k = 3-np.array([int(w[2][j]) for w in r]); m = moments(k); R = reps(m); name = ("Weld " if s == "weld" else "Panel ")+meth; D[name] = (k, m, R)
        g = np.linspace(0, 1, 2001)  # independent check by linear programming at 10 inspections
        for q in (2, 3):
            A = np.vstack([g**i for i in range(q+1)]); b = [1, *m[:q]]
            for sg, lab in ((1, "lo"), (-1, "up")):
                z = linprog(sg*(1-g)**10, A_ub=np.vstack([A[1:], -A[1:]]), b_ub=np.r_[np.array(b[1:])+1e-6, -np.array(b[1:])+1e-6], A_eq=A[:1], b_eq=[1], bounds=(0, None)); assert z.status == 0 and abs(sg*z.fun-esc(R[f"{lab}{q}"], 10)) < 2e-3, (name, q, lab, sg*z.fun, esc(R[f"{lab}{q}"], 10))
        out[name] = dict(n=len(k), mu=m, nu2=m[1]/m[0]**2, missed3=float((k == 0).mean()), ind10=(1-m[0])**10, never2=1-m[0]**2/m[1], never3=float(R["up3"][1][0]), **{f"{a}10": esc(R[a], 10) for a in R})
json.dump(out, open(H/"results/measured_examples.json", "w"), indent=1)
for n, v in out.items(): print(n, {a: (np.round(b, 5).tolist() if not isinstance(b, int) else b) for a, b in v.items()})
# ---- table rows
def pc(x): x *= 100; return "$<$0.01" if x < .005 else f"{x:.2f}" if x < .995 else f"{x:.1f}"
rows = []
for n, v in out.items():
    if n == "Weld P1": rows.append(r"\addlinespace")
    rows.append(f"{n} & {v['n']} & {v['nu2']:.3f} & {pc((1-v['mu'][0])**3)} & {pc(v['missed3'])} & {pc(v['ind10'])} & {pc(v['ind10'])} to {pc(v['up110'])} & {pc(v['lo210'])} to {pc(v['up210'])} & {pc(v['lo310'])} to {pc(v['up310'])}" + r" \\")
(H/"manuscript/measured_rows.tex").write_text("\n".join(rows)+"\n")
# ---- figures for the first penetrant procedure on the stiffened panels
mpl = matplotlib; mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#71808a", "pdf.fonttype": 42, "axes.labelcolor": "#162936", "xtick.color": "#344555", "ytick.color": "#344555"})
B, O, K = "#156481", "#b04b1c", "#1a2636"; k, m, R = D["Panel P1"]; n = len(k); A, C = R["lo2"], R["up2"]
from math import comb
hits = lambda r, N: np.array([comb(N, j)*float(r[1]@(r[0]**j*(1-r[0])**(N-j))) for j in range(N+1)])
pairs = np.array([1-2*m[0]+m[1], 2*(m[0]-m[1]), m[1]]); assert np.allclose(hits(A, 2), pairs) and np.allclose(hits(C, 2), pairs)
f, ax = plt.subplots(1, 3, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [1.15, 1, 1.25]})
a = ax[0]
for r, c, l, s in ((A, B, "A", -.012), (C, O, "B", .012)):
    a.vlines(r[0]+s, 0, 100*r[1], color=c, lw=4, label=l)
    for x, p in zip(*r): a.annotate(f"{100*p:.1f}", (x+s, 100*p), xytext=((9, 3) if c == B and x > .9 else (0, 3)), textcoords="offset points", ha="center", fontsize=7.6, color=c)
a.set(xlabel="Chance $h$ of finding the crack\nin one inspection", ylabel="Share of cracks (%)", xlim=(-.09, 1.12), ylim=(0, 100)); a.legend(frameon=False, title="Population", loc="upper center", fontsize=8, title_fontsize=8)
for a, N, obs in ((ax[1], 2, 100*pairs), (ax[2], 3, 100*np.bincount(k, minlength=4)/n)):
    x = np.arange(N+1); w = .3; a.bar(x-w/2, 100*hits(A, N), w, color=B); a.bar(x+w/2, 100*hits(C, N), w, color=O); a.plot(x, obs, "o", mfc="white", mec=K, mew=1.1, ms=4.8, label="Measured", zorder=3)
    a.set(xticks=x, xlabel="Times found in %s inspections" % ("two" if N == 2 else "three"), ylim=(0, 100)); a.legend(frameon=False, loc="upper left", fontsize=8, handletextpad=.3)
for a, t in zip(ax, "abc"): a.set_title(f"({t})", loc="left", fontsize=9.4, fontweight="bold")
f.tight_layout(w_pad=1.6); f.savefig(FIG/"fig1_identical.pdf", metadata={"CreationDate": None}); f.savefig(H/"logs/fig1.png", dpi=170)
f, a = plt.subplots(figsize=(3.4, 2.85)); x = np.arange(1, 11); e = lambda r: np.array([100*esc(R[r], j) for j in x])
a.fill_between(x, np.maximum(e("lo1"), 1e-9), e("up1"), color="#c9d3d9", alpha=.55, lw=0, label="Average only"); a.fill_between(x, e("lo2"), e("up2"), color=B, alpha=.33, lw=0, label="Pairs"); a.fill_between(x, e("lo3"), e("up3"), color=B, alpha=.95, lw=0, label="Triples")
a.plot(x, e("lo1"), "x-", color=O, lw=1.2, ms=4, label="Independent"); a.plot([1, 2, 3], 100*np.array([1-m[0], pairs[0], (k == 0).mean()]), "o", mfc="white", mec=K, mew=1.1, ms=4.8, label="Measured", zorder=4)
a.set_yscale("log"); a.set_ylim(1e-3, 60); a.set_xlim(.8, 10.2); a.set_xticks(x); a.set_yticks([1e-3, 1e-2, .1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"]); a.set_xlabel("Number of inspections"); a.set_ylabel("Cracks missed every time (%)"); a.legend(frameon=False, fontsize=7.8, loc="lower center", bbox_to_anchor=(.45, 1), ncol=3, columnspacing=1, handlelength=1.4, labelspacing=.3)
f.tight_layout(); f.savefig(FIG/"fig2_bounds.pdf", metadata={"CreationDate": None}); f.savefig(H/"logs/fig2.png", dpi=170)
ex = dict(A=[A[0].tolist(), A[1].tolist()], B=[C[0].tolist(), C[1].tolist()], hits3_A=(n*hits(A, 3)).tolist(), hits3_B=(n*hits(C, 3)).tolist(), hits3_obs=np.bincount(k, minlength=4).tolist(), miss2=pairs[0], miss1=1-m[0], window=[max(0., 9*pairs[0]-8*(1-m[0])), pairs[0]], maxdiff2=float(abs(hits(A, 2)-hits(C, 2)).max()), maxdiff3=float(abs(hits(A, 3)-hits(C, 3)).max()), ind=[(1-m[0])**j for j in (2, 3, 10)])
json.dump(ex, open(H/"results/example_P1.json", "w"), indent=1); print(json.dumps(ex)); print("\n".join(rows))
