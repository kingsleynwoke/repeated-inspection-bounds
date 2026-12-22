"""Generate Fig. 4 (evidence.pdf): (a) NASA whole-panel holdout bounds and
(b) 40-year failure probability against inspection interval on the simulated pipeline."""
import json
from pathlib import Path
import shutil
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
mpl.rcParams.update({
    "font.size": 8.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#71808a",
    "pdf.fonttype": 42,
    "axes.labelcolor": "#162936",
    "xtick.color": "#344555",
    "ytick.color": "#344555",
})
blue, red, ink = "#156481", "#b04b1c", "#1a2636"
fig, axs = plt.subplots(1, 2, figsize=(6.76, 2.95), gridspec_kw={"width_ratios": [1.35, 1.05]})

# Panel (a): NASA Rummel whole-panel holdouts
d = pd.read_csv(root / "source/panel_predictions.csv")
z = d.groupby(["group", "method_sequence"])[["independent", "lower", "upper", "all_missed"]].sum()
idx = [("stiffened", c) for c in ("P1", "P2", "P3", "U1", "U2", "E1", "E2")] + [
    (g, c) for g in ("crown", "flush") for c in ("P1", "P2", "P3")
]
a = axs[0]
for j, (g, c) in enumerate(idx):
    y = 12 - j
    i, l, u, v = z.loc[(g, c)]
    a.plot([l, u], [y, y], lw=3.5, c=blue, solid_capstyle="round", label="Pair bounds" if not j else None)
    a.plot(i, y, marker="x", color=red, ms=5, label="Independent" if not j else None)
    a.plot(v, y, marker="o", ms=4.8, mec=ink, mew=1, mfc="white", label="Observed" if not j else None)
for y in [5.5, 2.5]:
    a.axhline(y, color="#d1dae0", lw=0.7)
a.set_yticks(range(12, -1, -1), [("Panel" if g == "stiffened" else g.title()) + " " + c for g, c in idx], fontsize=7.6)
a.tick_params(axis="y", length=0)
a.set_xlabel("All-three misses (count)")
a.set_title("(a)  Whole panels held out", loc="left", fontsize=9.4, fontweight="bold")
a.legend(frameon=False, loc="lower right", fontsize=7.4, handlelength=1.05)

# Panel (b): 40-year failure probability against inspection interval, published ASME curve
a = axs[1]
rep = json.loads((root / "results/asme_curves.json").read_text())
c = rep["curves_per_1000"]
x = [int(k) for k in c if int(k) <= 7]
f = lambda k: [sum(c[str(d)][k]) for d in x]
a.fill_between(x, f("lo1"), f("up1"), color="#c9d3d9", alpha=0.55, lw=0, label="Mean only")
a.fill_between(x, f("lo2"), f("up2"), color=blue, alpha=0.45, lw=0, label="Two moments")
a.plot(x, f("independent"), "x-", color=red, lw=1.3, ms=4.5, label="Independent")
a.axhline(rep["target_40y_per_1000"], lw=1.0, color=ink, ls="--")
a.text(1.0, rep["target_40y_per_1000"] + 2.2, "Target", color=ink, fontsize=7.8)
a.set_xlim(0.9, 7.1)
a.set_ylim(0, 70)
a.set_xticks(x)
a.set_ylabel("Failures in 40 years per 1,000 flaws")
a.set_xlabel("Inspection interval (years)")
a.set_title("(b)  Simulated pipeline", loc="left", fontsize=9.4, fontweight="bold")
a.legend(frameon=False, loc="lower right", fontsize=7.4, handlelength=1.25)

fig.subplots_adjust(left=0.10, bottom=0.18, right=0.986, top=0.89, wspace=0.38)
fig.savefig(root / "logs/evidence_preview.png", dpi=170)
fig.savefig(root / "evidence.pdf", metadata={"CreationDate": None})
shutil.copy2(root / "evidence.pdf", root / "manuscript/figs/evidence.pdf")
print("Saved evidence.pdf and manuscript/figs/evidence.pdf")
