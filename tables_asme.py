"""Write the Section 7 table rows from results/asme_curves.json and results/asme_sensitivity.csv."""
import csv, json
d = json.load(open("results/asme_curves.json")); T = d["target_40y_per_1000"]; L = []
for lab, f in ((r"Failure within 40 years ($\times10^{-3}$)", sum), (r"Peak annual failure probability ($\times10^{-3}$)", max)):
    L.append(r"\multicolumn{6}{@{}l}{\emph{" + lab + r"}}\\")
    for k, c in d["curves_per_1000"].items():
        v = {a: f(x) for a, x in c.items()}; row = [k]
        n = 2 if f is sum else 3
        row += [f"{v['independent']:.{n}f}", f"{v['scenario']:.{n}f}"]
        for r in "123":
            a, b = v["lo" + r], v["up" + r]
            assert a - 1e-9 <= v["scenario"] <= b + 1e-9
            s = f"{a:.{n}f} to {b:.{n}f}" if b - a > 1e-9 else f"{a:.{n}f}"
            if f is sum:
                s = r"\textbf{" + s + "}" if a > T >= v["independent"] else (r"\textit{" + s + "}" if b <= T else s)
            row.append(s)
        L.append(" & ".join(row) + r"\\")
    L.append(r"\midrule")
open("manuscript/asme_rows.tex", "w").write("\n".join(L[:-1]) + "\n")
lab = ["Base case", r"CC~2938-1, 103~MPa", r"$R=0.7$", r"Wall 12.7~mm", r"70\% wall depth", r"$\Phi(z)=0.85$", r"$\Phi(z)=0.95$", r"$\mu_1=0.85$", r"$\mu_1=0.92$"]
S = []
for l, r in zip(lab, csv.DictReader(open("results/asme_sensitivity.csv"))):
    g = lambda k: f"{float(r[k]):.1f}"
    nu = float(r["nu2_star_5y"])
    S.append(f"{l} & {g('ind_1y')} & {g('lo2_1y')} to {g('up2_1y')} & {g('ind_5y')} & {g('lo2_5y')} to {g('up2_5y')} & " + ("---" if nu != nu else f"{nu:.3f}") + r"\\")
open("manuscript/asme_sens_rows.tex", "w").write("\n".join(S) + "\n")
print(open("manuscript/asme_rows.tex").read(), "\n".join(S))
