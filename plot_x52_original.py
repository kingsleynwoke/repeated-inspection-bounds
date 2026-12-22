"""Generate Fig. 4 (evidence.pdf): (a) NASA whole-panel holdout bounds and
(b) sharp two-moment peak-risk band vs. nu_2 for biennial inspection on the 36-in API 5L X52 pipeline."""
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

# Panel (b): Sharp two-moment peak-risk band vs nu_2 for biennial inspection (Delta = 2 y, X52 pipe)
a = axs[1]
rep = json.loads((root / "results/x52_replication.json").read_text())
nu = np.array(rep["nu_grid"])
lo = np.array(rep["lo_peak"])
up = np.array(rep["up_peak"])
cross = float(rep["nu2_cross"])
nu_scen = float(rep["nu2_scenario"])
ind_val = float(rep["ind_peak"])
scen_val = float(rep["scen_peak"])

a.fill_between(nu, lo, up, color=blue, alpha=0.18, lw=0, label="Two-moment band")
a.plot(nu, lo, color=blue, lw=1.7, label=r"Sharp lower ($F_2^-$)")
a.plot(nu, up, color=blue, lw=1.2, ls="--", label=r"Sharp upper ($F_2^+$)")
a.axhline(1.0, lw=1.0, color=red, ls="--")
a.plot([cross, cross], [0.4, 1.0], color="#677884", ls=":", lw=1.0)
a.plot([1.0, cross], [ind_val, 1.0], "o", ms=4.0, c=ink)
a.plot(nu_scen, scen_val, "s", ms=4.4, c=red, label="Scenario")
a.set_xlim(0.995, 1.116)
a.set_ylim(0.4, 3.15)
a.set_xticks([1.0, 1.05, 1.10])
a.text(1.085, 0.87, "Target", color=red, fontsize=7.8)
a.text(1.004, ind_val - 0.16, "Independent", fontsize=7.5)
a.text(cross + 0.0025, 0.54, f"{cross:.4f}", fontsize=7.8)
a.set_ylabel("Peak annual failures per 1,000 flaws")
a.set_xlabel(r"Normalised second moment  $\nu_2$")
a.set_title("(b)  Biennial inspection", loc="left", fontsize=9.4, fontweight="bold")
a.legend(frameon=False, loc="upper left", fontsize=6.9, handlelength=1.25)

fig.subplots_adjust(left=0.10, bottom=0.18, right=0.986, top=0.89, wspace=0.38)
fig.savefig(root / "evidence.pdf", metadata={"CreationDate": None})
shutil.copy2(root / "evidence.pdf", root / "manuscript/figs/evidence.pdf")
print("Saved evidence.pdf and manuscript/figs/evidence.pdf")
