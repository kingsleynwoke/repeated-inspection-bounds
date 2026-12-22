# Repeated inspections and bounds on failure probability

Programs and data for **What repeated inspections reveal about missed flaws and the bounds on failure probability** (K.C. Nwokebirinwa and D. Peschka).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/repeated-inspection-bounds/blob/main/notebooks/colab_runner.ipynb)

All examples and figures use the measured crack records of Rummel et al. (1975), NASA document 19760007387, and Rummel et al. (1974), NASA document 19740009172. No detection probability or level of dependence is assumed. See `CHANGES.md` for earlier versions.

## Contents
- `manuscript/`: LaTeX source, references, figures and PDF.
- `source/`: crack records read from the NASA scan, with page numbers and panel groups.
- `data_1973/`: results of three rounds for 117 cracks, typed from Table 5.3-2 of NASA CR-128946 (`convair.py`), and its single inspection of the main 1974 panels, typed from Table 4.4-1 (`martin_panels.py`), with the links to the 1974 cracks (`matches.csv`, `martin_linked.csv`).
- `data_1974/`: results of every operator for 328 predicted cracks read from the 1974 NASA report (`hits.csv`, 1 = found), crack sizes and panels (`cracks.py`), the 116 further cracks from Tables 16 and 17 (`hits_gd.csv`), and the reading programs. These need images of the report pages, which are not included.
- `loo/`: earlier transcription of the records, used as a cross-check, and the bound formulas.
- `results/`: saved numbers used in the manuscript.
- `original/`: theory functions and their checks. The checks use random or chosen test inputs only to compare formulas with brute force.

## Run
```bash
pip install -r requirements.txt
python panel_analysis.py          # held-out predictions, Table 1
python smooth_pod_check.py        # crack-length check
python truncated_uncertainty.py   # hidden-miss test
python measured_examples.py       # Figures 1 and 2, Table 3
python bootstrap_examples.py      # sampling uncertainty of Table 3
python known_miss_1974.py       # second experiment, known misses (a few minutes)
python size_dependent_test.py   # Table 2, dependence by crack length (several minutes)
python short_crack_check.py     # finer length bands
python general_dynamics_test.py # check on 116 further cracks
python convair_test.py         # the same cracks in a second laboratory
python two_laboratories.py     # which cracks both laboratories miss
python six_inspections.py      # one laboratory predicts six inspections
python match_panels.py         # link the main 1974 panels to the second laboratory's table
python fourth_inspection.py    # does the second laboratory miss the same cracks?
python fourth_inspection_check.py # printed totals and choice of panels
python fine_band_check.py      # further cracks with finer length bands
python upper_limit_count.py     # how often misses exceed the upper limit
python plot.py                    # Figure 3
python check_revision.py          # manuscript numbers against results
python independent_check.py       # separate implementation of bounds and data analysis
python original/verify_theory.py  # formulas against brute force
python original/check_r3.py       # three-moment bounds against linear programming
```
