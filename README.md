# Repeated inspections and bounds on failure probability

> Corrected version of December 2026. See `CHANGES.md` for what changed. The earlier version is kept on the `archive-old-version` branch.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/repeated-inspection-bounds/blob/main/notebooks/colab_runner.ipynb)

Computational companion to **What repeated inspections reveal about missed flaws and the bounds on failure probability** (K.C. Nwokebirinwa & D. Peschka).

## Run in Google Colab

Click the **Open in Colab** badge above to launch [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) (pure NumPy/SciPy/Matplotlib, zero special installation required).

## Structure

- `manuscript/` — LaTeX source (`Paper_1.tex`), bibliography (`refs5.bib`), and vector figures (`figs/`).
- `pipeline_asme.py`: Section 7 study with the published fatigue design curves of ASME B31.12 Code Case 220. Writes `results/asme_*`. It imports the stress-intensity, failure and detection functions of `pipeline_x52.py`.
- `pipeline_x52.py`, `tables.py`, `plot_x52_original.py`, `results/x52_*`: earlier version of the example with a different growth law. Kept for the record and not used in the manuscript.
- `smooth_pod_check.py`, `truncated_uncertainty.py`: the crack-length check and the uncertainty of the hidden-miss test.
- `check_revision.py`: compares the manuscript numbers with the saved results.
- `source/` & `panel_analysis.py` — NASA MCR-75-212 (Rummel et al., 1975) source inventory, whole-panel-group holdout predictions, Brier sensitivity, and scan-reading robustness checks.
- `threshold_test.py` — Exact Poisson-binomial conditional power tests (Section 5.2 & Section 7.4).
- `tables_asme.py`, `plot.py`, `calibration_plot.py` — Reproduce the Section 7 table rows, Fig. 4 (`evidence.pdf`), and Fig. 3 (`calibration.pdf`).
- `check_results.py` — End-to-end verification suite checking all prediction tables, 1,000 random moment checks, all 2,240 X52 annual probabilities, nested sharp bounds, panel holdouts, and conditional tests.
- `original/` — Analytical verification scripts (`verify_theory.py`, `check_r3.py`) and preserved historical scripts.

## Quick Verification

```bash
python loo/check.py
python panel_analysis.py
python threshold_test.py
python smooth_pod_check.py
python truncated_uncertainty.py
python tables_asme.py
python calibration_plot.py
python plot.py
python check_results.py
python check_revision.py
python original/verify_theory.py
python original/check_r3.py
```

## Full pipeline reproduction (Section 7)

```bash
python pipeline_asme.py
```
