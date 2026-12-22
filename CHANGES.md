# Changes

## 22 December 2026: second experiment
- New Section 6.6 tests the bounds on 311 cracks from an earlier NASA experiment (1974). With known misses, all twelve combinations of method and sequence lie within their limits.
- With hidden misses, one dependence value for all crack lengths was too low there. Estimating it by crack length removes most of the error. The change was suggested by the 1974 data and is checked on the 1975 data.
- 116 further cracks from the same report, not used to choose the change, confirm the excess over independence. The change by crack length is slightly too cautious there.
- The author contribution statement was corrected.
- The version before this change is on branch `archive-before-1974-test`.

## 22 December 2026: assumed values removed
- The simulated pipeline section, its tables and its programs are gone. It depended on assumed detection probabilities, an assumed level of dependence and assumed material distributions.
- Figures 1 and 2 used chosen populations. They now use the measured records of Rummel et al. (1975).
- The simulation studies on calibration, growth error and the probit model are gone. A short text keeps the conclusions that need no numbers.
- New Section 7 gives, for all ten measured procedures, the bounds on the share of cracks missed in ten inspections, with sampling uncertainty.
- The theorems, proofs and held-out panel results are unchanged.

The paper no longer contains a worked failure-probability example. The theorems still bound failure probability, but the measured data support statements about missed cracks only.

## Earlier versions
- Branch `archive-pipeline-version`: corrected version of December 2026 with the pipeline example.
- Branch `archive-old-version`: version before the December 2026 corrections.
