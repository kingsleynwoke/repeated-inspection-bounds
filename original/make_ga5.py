"""Graphical abstract: what each linked run reveals, and what it means for the interval."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; os.makedirs("paper", exist_ok=True)   # output folder
from scipy.stats import beta as _beta
from theory import moment_bounds
C1, C2, C3, C4, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#222222", "#777777"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 10,
                     "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False})
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
grid = np.linspace(0, 1, 4001); K = np.arange(1, 11); p = 0.8; TA, TB = 3.0, 0.8
m = [_beta.moment(k, TA, TB) for k in (1, 2, 3)]
for mom, col, lab in [(m[:1], C4, "average POD only"), (m[:2], C1, "+ two linked runs"), (m, C3, "+ three linked runs")]:
    lo, hi = zip(*[moment_bounds((1 - grid * p) ** k, grid, mom)[:2] for k in K])
    ax[0].fill_between(K, lo, hi, color=col, alpha=0.2, lw=0); ax[0].plot(K, hi, color=col, lw=1.4, label=lab)
ax[0].plot(K, (1 - m[0] * p) ** K, color=INK, ls="--", lw=1.1, label="independent inspections")
ax[0].plot(K, [_beta.expect(lambda x: (1 - x * p) ** k, args=(TA, TB)) for k in K], color=C2, lw=1.6, marker="o", ms=3, label="true population")
ax[0].set_yscale("log"); ax[0].set_ylim(1e-5, 1); ax[0].set_xlabel("number of inspections"); ax[0].set_ylabel("probability a flaw escapes all")
ax[0].set_title("Each linked run narrows the risk", fontsize=11); ax[0].legend(loc="lower left", fontsize=8.5)
A = json.load(open("app/app_curves.json")); dl = [0.5, 1, 1.5, 2]; c = lambda d, k: np.array(A["curves"][str(d)][k]).max()
for r, col in [("1", C4), ("2", C1), ("3", C3)]:
    ax[1].fill_between(dl, [c(d, "lo" + r) for d in dl], [c(d, "up" + r) for d in dl], color=col, alpha=0.2, lw=0)
    ax[1].plot(dl, [c(d, "up" + r) for d in dl], color=col, lw=1.4)
ax[1].plot(dl, [c(d, "independent") for d in dl], color=INK, ls="--", lw=1.1); ax[1].plot(dl, [c(d, "truth") for d in dl], color=C2, lw=1.6, marker="o", ms=3)
ax[1].axhline(1e-3, color=MUTED, ls=":"); ax[1].text(2, 0.93e-3, "target", ha="right", va="top", color=MUTED, fontsize=9)
ax[1].annotate("independence:\nannual inspection passes", (1, 0.965e-3), (1.25, 0.5e-3), fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.7))
ax[1].annotate("two runs:\nannual inspection fails", (1, 1.2e-3), (0.55, 1.75e-3), fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.7))
ax[1].set_yscale("log"); ax[1].set_xlabel("inspection interval (years)"); ax[1].set_ylabel("peak annual failure probability")
ax[1].set_title("Hydrogen pipeline, gas-line EMAT tool", fontsize=11)
fig.tight_layout(); fig.savefig("paper/graphical_abstract5.pdf"); fig.savefig("paper/graphical_abstract5.png", dpi=200)
