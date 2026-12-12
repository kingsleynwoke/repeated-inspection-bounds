# Source reconciliation and panel analysis

The source is Rummel, Rathke, Todd and Mullen, MCR-75-212 (October 1975), NASA document 19760007387. Download the [original scan](https://ntrs.nasa.gov/api/citations/19760007387/downloads/19760007387.pdf). The 188-page copy checked here has SHA-256 b81f592033938310cc9ace0bb32c75895f3a85009c56a706b044019ac6d2edaf. Page indices below start at the cover as 1.

## Page guide

| PDF pages | Printed source | Use |
|---|---|---|
| 39–40 | III-17 to III-18 | Inspection protocol and shared recordings |
| 42–44 | III-20 and Table III-3 | Coding, fracture examination and stiffened panel labels |
| 45–47 | Table III-4 | 139 records, seven retained sequences |
| 93–94 | V-5 and Table V-1 | Summary total of 293 welded cracks |
| 98–103 | V-2 through V-5 | Welded panel labels |
| 104 | V-16 | Welded inspection codes |
| 105–106 | V-6 | Longitudinal crown, 54 retained of 90 |
| 107–108 | V-7 | Transverse crown, 58 retained of 70 |
| 109–111 | V-8 | Longitudinal flush, 108 retained of 116 |
| 112 | V-9 | Transverse flush, 18 retained of 18 |

III4.txt and weld.txt contain readings from the scanned tables, reconciled against the existing CSVs. A single integer begins a PDF page. Other lines give crack ID, length in thousandths of an inch and a sequence of miss counts. Read the codes as strings with leading zeroes. III4 uses P1 P2 P3 U1 U2 E1 E2 in that order. Welded rows use P1 P2 P3. A triple dash denotes three printed minus-zero entries, for which there were no penetrant observations. The excluded weld IDs are 201–226, 252–262, 264–274 and 701–708. Some have matching dimensions in the source. Never add them to the analytical sample as zero misses. The summary and the observation row count differ by one. This remains unresolved.

The stiffened dimensions list omits IDs 45, 96 and 134. IDs 39, 64, 72 and 116 are present in III-3 and absent from III-4. Page III-20 mentions four lost flaws but does not connect them to particular IDs. IDs are local to the material series. The observation table supplies the length band when a dimensional reading differs. For example, the V-7 reading for ID 20 was retained as 0.396 in while V-3 appears to show 0.306 in. Both imply the same band. Worn digits on page 107, including ID 79 P3, were read in context with adjacent zeroes and compared with the supplied transcription. This is a reconciliation by one reader-assisted workflow, not a blinded second transcription.

## Coding sensitivities

The most conspicuous mark occurs in III-4 for 136 P3. A dark stroke precedes zero. The primary run preserves the supplied zero and omit136 removes this observation. The report explicitly defines the missing code in Section V. Section III does not say whether it applies here. Two additional stress tests omit 93 P2 in III-4 and then 38 P2 in V-6 and 538 P2 in V-8 because of faint marks or horizontal lines. They do not identify the four unspecified welded readings mentioned in the earlier manuscript. The general four-cell bound in Section 6 covers any four welded count substitutions between 0 and 3. It does not cover changing band membership, deleting rows or changing panel groups.

## Grouping and outputs

In panels.txt the table key identifies the inspection series. Each token gives a numerical panel label, an equals sign and a crack ID or inclusive ID range. The mapping covers all stiffened dimension rows and all analysed welded rows. Panel labels are prefixed with the table key, because numbering can recur. Position suffixes and P or X modifiers are pooled by numerical label. These are working blocks, not certified independent specimens. Check the original scan before making claims about physical identity.

Run python panel_analysis.py from the project root to verify the retained digits against the earlier inputs and recreate inventory.csv, panel_predictions.csv, merged_predictions.csv, summary.csv and weighted_gain.csv. Predictions use a separate training sample for each group, sequence and length band, excluding every record of the held-out panel. The influence column sums reciprocal training sizes over predictions trained on a given row. Each of 4,000 draws uses one exponential weight per group across all methods, sequences and bands. The difference in scores is independence minus the midpoint. The end points of the central 95 percent describe sensitivity to weights.

Run python threshold_test.py to recreate test_design.csv. The threshold comes from the separate 2.7 million path calculation in original/app/replication.txt and is treated as fixed. The script checks convolution against a conditional binomial calculation. Neither test represents measured pipeline performance.
