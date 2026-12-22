# Paper 03: what changed in this copy (22 December 2026)

The original folder `03_repeated-inspection-bounds` is untouched. Nothing has been submitted. This is the `version-2` branch; `main` holds the earlier version.

## Main changes
1. **Growth law.** Section 7 no longer uses paper 01's law. It uses the published fatigue design curves of ASME B31.12 Code Case 220 for pipelines (San Marchi et al. 2024, read in full). A first draft of this revision labelled the curve Code Case 2938, which is the vessel rule without the pressure correction, and left out the lower limit given by growth in air. All cases were rerun.
2. **Risk measure.** The annual peak does not respond to dependence with the published law. Section 7 now applies the same target (1 in 1,000 per year) averaged over 40 years. The paper states that this was changed after seeing the result.
3. **New pipeline result.** Independence accepts intervals up to 5 years. The average detection probability alone confirms none of them (annual inspection gives 40.03 against a target of 40). Two repeat inspections confirm 3 years and rule out 5 years. A third also rules out 4 years.
4. **New check.** A smooth detection curve in crack length predicts 36.8 or 43.6 joint misses, against 138 observed. Coarse size bands are not the cause.
5. **Hidden-miss test reported in full.** The total agrees (107 to 138, observed 138), but only 5 of 13 sequences fall inside their own bounds. The earlier text did not say this. A 95% range is added.
6. **Earlier work credited.** Shook 2008, Jung 2024, and Eckhardt and Lee 1985, all read in full. The paper no longer implies that dependence itself is a new finding.
7. **Weld data.** The paper now explains why only the penetrant weld records are used.
8. **Correction.** The earlier text cited Jung 2024 and MIL-HDBK-1823A as using a random flaw effect. Jung uses a repeated-measures correlation, so the sentence was changed.
9. Abstract, introduction, discussion, conclusions, highlights, cover letter and README rewritten to match.

## Unchanged
Title, authors, theorems, proofs, Figures 1 to 3 and the NASA held-out panel results.

## Still open
- The dependence level in the pipeline example (1.08) is assumed. No pipeline measurement was found.
- In 140 pipeline settings, the treatment of dependence affects the decision in 6 (2 reversed, 4 undecided). The paper says so.
- Removed because no readable copy was found: Erland 1989, Forsyth and Fahr 2000, Littlewood and Miller 1989. Bortot 2023 and San Marchi 2019 were replaced by the 2024 ASME paper.
- Other references from the original manuscript still need a full reading. See `REFERENCES_TO_READ.md`.
- Dirk Peschka needs to approve the revised text.
