"""Fig. 3 (evidence.pdf): NASA whole-panel holdout bounds, from source/panel_predictions.csv."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
root = Path(__file__).resolve().parent
mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#71808a", "pdf.fonttype": 42, "axes.labelcolor": "#162936", "xtick.color": "#344555", "ytick.color": "#344555"})
blue, red, ink = "#156481", "#b04b1c", "#1a2636"
z = pd.read_csv(root / "source/panel_predictions.csv").groupby(["group", "method_sequence"])[["independent", "lower", "upper", "all_missed"]].sum()
idx = [("stiffened", c) for c in ("P1", "P2", "P3", "U1", "U2", "E1", "E2")] + [(g, c) for g in ("crown", "flush") for c in ("P1", "P2", "P3")]
fig, a = plt.subplots(figsize=(3.4, 3.3))
for j, k in enumerate(idx):
    y = 12 - j; i, l, u, v = z.loc[k]; f = not j
    a.plot([l, u], [y, y], lw=3.5, c=blue, solid_capstyle="round", label="Pair bounds" if f else None)
    a.plot(i, y, "x", color=red, ms=5, label="Independent" if f else None)
    a.plot(v, y, "o", ms=4.8, mec=ink, mew=1, mfc="white", label="Observed" if f else None)
for y in (5.5, 2.5): a.axhline(y, color="#d1dae0", lw=0.7)
a.set_yticks(range(12, -1, -1), [("Panel" if g == "stiffened" else g.title()) + " " + c for g, c in idx], fontsize=7.8)
a.tick_params(axis="y", length=0); a.set_xlabel("Cracks missed by all three operators"); a.legend(frameon=False, loc="lower right", fontsize=7.8, handlelength=1.05)
fig.tight_layout(); fig.savefig(root / "logs/evidence_preview.png", dpi=170); fig.savefig(root / "manuscript/figs/evidence.pdf", metadata={"CreationDate": None})
