# Repeated inspections and bounds on failure probability

This project accompanies Paper 1. It is an independent local Git project. It includes the source calculations for the illustrative pipeline shared with the separate inspection-interval study (Paper 3). The original scripts use that study's earlier internal number. This directory also preserves scripts for earlier analyses. Use the instructions below for the revised manuscript.

## Quick verification

Run from the root of a fresh working copy using Python 3.12. The commands below use the POSIX shell. On Windows choose the corresponding Python executable in the virtual environment.

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python loo/check.py
python panel_analysis.py
python threshold_test.py
python check_results.py
python tables.py
python calibration_plot.py
python plot.py
~~~

- Section 5 and Figure 3 use calibration_plot.py and original/app/calibration.py. Calibration and evaluation use separate random seeds. growth.csv gives the quadrature results.
- Section 6, Table 1 and Figure 4a use panel_analysis.py and the source directory. See source/README.md for the source reconciliation, assumptions and omission checks. Section 7 uses threshold_test.py to calculate conditional power.
- The comparison in Section 6 uses loo/check.py. It leaves out every record for one crack together, checks the analytic subtraction against explicit removal and repeats the fit with 4,000 sets of normalised exponential weights. The original and merged CSV files contain one row per held-out crack, method and sequence. A band index of zero denotes the shortest band. Units of length are inches.
- The curves in original/app/app_curves.json supply Table 2 through tables.py. The independent re-evaluation in pipeline_check.py uses the same archived equations and seed. The supplied arrays use the key truth for the specified simulated population. They contain no field observations.
- Figure 4 uses plot.py, the prediction CSV and the first two years from the additional simulation in original/app/replication.txt.
- In original run python verify_theory.py and python check_r3.py for the analytical checks. Use python check.py for the original counting audit and growth error comparison. Figures 1 and 2 are the first two outputs of make_figs5.py. Only its first two figures belong to this version.
- In original/realdata the historical analysis scripts reconstruct the fitted full-sample independence expectations. The within-sample and six-opportunity calculations in those files are superseded in the article. The historical estimator and sizing scripts are also outside the revised results.

## Pipeline replication

These runs take longer. Use a fresh copy. Some scripts overwrite prior result files. The full model uses 150,000 sampled paths and the separate two-year study uses 2.7 million. All commands below run in original/app. Retain the directory hierarchy so that the original model can locate the growth equations.

~~~sh
python pipeline_check.py
python replication.py
python sensitivity.py
~~~

The last command writes sensitivity.csv for Table 3. Each variant uses the same random draws. The 70 percent depth sensitivity changes only the endpoint in a private copy of the archived path function. The unscaled variant sets the fugacity ratio in the growth law to one. The supplied growth engine and the existing GitHub repositories were left unchanged.

The experimental source is Rummel et al., MCR-75-212 (1975), https://ntrs.nasa.gov/citations/19760007387. The transcriptions are the copies supplied with the study. The source directory documents the source check and remaining ambiguities. The article retains the original inputs and reports sensitivity to readings in the scan. These research calculations do not determine an operating interval.
