"""Recompute the two 40-year Table 2 panels from results/x52_curves.json."""
import json
from pathlib import Path

base = Path(__file__).resolve().parent
curves = json.loads((base / "results/x52_curves.json").read_text())["curves"]
lines = []
for label, fn in [
    ("Peak annual failure probability", max),
    ("Probability of failure within 40 years", sum),
]:
    lines.append(r"\multicolumn{6}{@{}l}{\emph{" + label + r" ($\times 10^{-3}$)}}\\")
    for d, arrays in curves.items():
        v = {k: fn(x) * 1000.0 for k, x in arrays.items()}
        row = [d, format(v["independent"], ".3f"), format(v["truth"], ".3f")]
        for r in "123":
            a, b = v["lo" + r], v["up" + r]
            assert a - 1e-10 <= v["truth"] <= b + 1e-10
            col = f"{a:.3f} to {b:.3f}" if abs(a - b) > 1e-9 else f"{a:.3f}"
            if fn == max and a > 1.0 and v["independent"] <= 1.0:
                col = r"\textbf{" + col + "}"
            row.append(col)
        lines.append(" & ".join(row) + r"\\")
    lines.append(r"\midrule")
(base / "schedule_rows.tex").write_text("\n".join(lines[:-1]) + "\n")
print((base / "schedule_rows.tex").read_text())
