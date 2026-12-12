Reproduction code for "Flaws that inspections keep missing" (Nwokebirinwa and Peschka).
Python 3.11, numpy, scipy, matplotlib.

theory.py             pattern probabilities, moment bounds (LP), principal representations, chain bounds
verify_theory.py      15 checks of the theory (all should print PASS)
check_r3.py           three-moment extremes against LP
check_extra.py        third-run ratio, repair between runs, never-found bound
estimator_study.py    precision and robustness of the re-detection ratio (writes estimator_study.json)
mle_sizing.py         conditional likelihood with sizing error (writes mle_sizing.json)
make_figs5.py         Figures 1 to 4
make_ga5.py           graphical abstract
app/                  hydrogen pipeline application; needs the crack-growth engine of the companion paper
  app_intervals.py    LP bounds on the peak annual failure probability
  app_curves.py       annual failure curves under the extreme populations (writes app_curves.json)
  app_noinsp.py       uninspected failure curve
realdata/             test on Rummel et al. (1975), NASA CR-144639, Table III-4
  table_III4.csv      our transcription (139 cracks; misses of 3 operators per method and sequence)
  rummel_analysis.py  POD fits, re-detection ratios, cross-sequence ratios
  rummel_bounds.py    pair-based bounds on cracks missed by every operator (3 and 6 inspections)
  rummel_pooled.py    pooled ratios and size bands with bootstrap intervals
  table_V6_V9_penetrant.csv  our transcription of the weld panel penetrant results (238 cracks)
  weld_analysis.py    same analysis for the weld panels
