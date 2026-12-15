# Repeated inspections and bounds on failure probability

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/repeated-inspection-bounds/blob/main/notebooks/colab_runner.ipynb)

Computational companion to **What repeated inspections reveal about missed flaws and the bounds on failure probability** (K.C. Nwokebirinwa & D. Peschka).

## Run in Google Colab

Click the **Open in Colab** badge above to launch [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) (pure NumPy/SciPy/Matplotlib, zero special installation required).

## Structure

- `manuscript/` — LaTeX source (`Paper_1.tex`), bibliography (`refs5.bib`), and vector figures (`figs/`).
- `pipeline_x52.py` — Section 7 simulation engine for the 36-inch API 5L X52 hydrogen transmission pipeline driven by the physics-derived frequency-dependent Modified Paris' Law of Nwokebirinwa & Peschka (2026) (`kingsleynwoke/h2-phasefield-paris`), with ASME Code Case 2938 comparison.
- `results/` — Generated X52 pipeline outputs (`x52_curves.json`, `x52_replication.json`, `x52_sensitivity.csv`).
- `source/` & `panel_analysis.py` — NASA MCR-75-212 (Rummel et al., 1975) source inventory, whole-panel-group holdout predictions, Brier sensitivity, and scan-reading robustness checks.
- `threshold_test.py` — Exact Poisson-binomial conditional power tests (Section 5.2 & Section 7.4).
- `tables.py`, `plot.py`, `calibration_plot.py` — Reproduce Table 2 rows (`schedule_rows.tex`), Fig. 4 (`evidence.pdf`), and Fig. 3 (`calibration.pdf`).
- `check_results.py` — End-to-end verification suite checking all prediction tables, 1,000 random moment checks, all 2,240 X52 annual probabilities, nested sharp bounds, panel holdouts, and conditional tests.
- `original/` — Analytical verification scripts (`verify_theory.py`, `check_r3.py`) and preserved historical scripts.

## Quick Verification

```bash
python loo/check.py
python panel_analysis.py
python threshold_test.py
python tables.py
python calibration_plot.py
python plot.py
python check_results.py
python original/verify_theory.py
python original/check_r3.py
```

## Full Pipeline Reproduction (Section 7)

Re-runs the 10,000-path step-size convergence check, 250,000-path 40-year schedule matrix, 250,000-path one-at-a-time sensitivity sweep, and 1,000,000-path independent biennial replication (~4 minutes on 6 cores):

```bash
python pipeline_x52.py
```
