# 16. x86 vs M1 comparison

Self-contained source file for the paper-writing assistant (Bohrium). Numbers below are copied
verbatim from the x86 and M1 analysis output files (cited per row/section), from the repo
(`green-ai-energy-phase1`) at commit `2044c1cecf3db09cbb8b2533fb24889f87d7fb65`, except the
AUTHOR/REVIEW NOTE in 16.2, which is the author's own interpretation text, reproduced exactly as
given. The M1 machine is referred to throughout as "a borrowed MacBook Air M1" — no location or
address is given anywhere in this file.

---

## 16.1 Side-by-side table

| Quantity | x86 | M1 |
|---|---|---|
| Primary test: estimate (mean d) | 0.82388876 | 0.60227976 |
| Primary test: 95% CI | [0.81517899, 0.83259852] | [0.60035614, 0.60420337] |
| Primary test: exp(d) | 2.27934645 | 1.82627753 |
| Primary test: p (one-sided) | 1.11616458e-11 | 2.81000879e-14 |
| All 54 d-values positive? | TRUE (min=0.3083175438729178, max=1.7934449203666007) | TRUE (min=0.2664987970074118, max=1.1136028392525725) |
| Mixed-model cross-check: converged | TRUE | FALSE (`max\|grad\|=0.00375205`, reported as-is) |
| Mixed-model cross-check: singular | FALSE | FALSE |
| Mixed-model cross-check: mu_hat | 0.82388876 | 0.60227976 |
| Per-architecture slopes: resnet18 | 0.81226527 (se 0.01441081) | 0.52742329 (se 0.00990877) |
| Per-architecture slopes: mobilenet_v3_small | 0.12886569 (se 0.01737619) | 0.58237142 (se 0.01194773) |
| Per-architecture slopes: efficientnet_b0 | 0.22249289 (se 0.01654797) | 0.56796385 (se 0.01137826) |
| Common-slope test: lrt_chisq | 174.20514674 | 14.06983837 |
| Common-slope test: lrt_df | 2 | 2 |
| Common-slope test: lrt_p | 1.48536445e-38 | 8.80589325e-04 |
| D2r1 (FP32-eager vs FP32-TS), resnet18: bounded within log(1.05)? | FALSE (mean log ratio -0.05219058, sd 0.00611970) | TRUE (mean log ratio -0.04611637, sd 0.00083728) |
| D2r1, mobilenet_v3_small: bounded? | FALSE (mean log ratio -0.37954261, sd 0.02466572) | TRUE (mean log ratio -0.01428121, sd 0.00664654) |
| D2r1, efficientnet_b0: bounded? | FALSE (mean log ratio -0.31013788, sd 0.02952280) | TRUE (mean log ratio -0.00454058, sd 0.00615092) |
| D3r1 overall verdict | YES (all 6 pairs bounded) | YES (all 6 pairs bounded) |
| INT8 energy ratio (geom. mean vs same-arch FP32-TS): resnet18_int8 | 0.422414 | 1.376325 |
| INT8 energy ratio: mobilenet_v3_small_int8 | 0.460850 | not available (structurally excluded on M1, see 15.2) |
| INT8 energy ratio: efficientnet_b0_int8 | 0.636744 | 0.024398 |
| Deployability (INT8 % of same-arch FP32 accuracy, 99% rule): resnet18 | 100.03% — meets rule | 100.118% — meets rule |
| Deployability: mobilenet_v3_small | 97.05% — fails rule | not computable (INT8 load FAILED on M1) |
| Deployability: efficientnet_b0 | 98.10% — fails rule | 98.020% — fails rule (no tolerance in the rule) |

On both platforms, only `resnet18` INT8 meets the registered 99% deployability rule.

Source, x86 rows: `analysis/results/h2_primary_output.txt`, `analysis/results/sensitivity_part1_output.txt`,
`analysis/results/accuracy_table_output.txt` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

Source, M1 rows: `analysis/results/h2_primary_m1_output.txt`, `analysis/results/sensitivity_part1_m1_output.txt`
(section 3f, Table-4 geometric-mean ratios, for the INT8 energy-ratio row), `results_m1_accuracy/summary.csv`
@ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65 (see files 14 and 15 of this set for full verbatim output)

**AUTHOR/REVIEW NOTE on a correction made 2026-12-03:** the INT8 energy-ratio row for M1 previously
(incorrectly) showed raw `gross_j_per_image_mean` values (0.048521, 0.014265) instead of the
registered Table-4 geometric-mean ratios shown above. `resnet18_int8`'s M1 ratio (1.376325) means
INT8 used **more** energy than FP32-TS on M1 — the opposite direction from x86 (0.422414, less than
half) — consistent with the backend-availability interpretation in 16.2 (M1 FP32 falls back to an
unoptimized convolution path while INT8 uses qnnpack; x86 FP32 uses oneDNN for most convolutions).

---

## 16.2 AUTHOR/REVIEW NOTE

Interpretation agreed by the author: the primary gap replicates (2.28× x86, 1.83× M1). The
architecture dependence is much weaker on M1 and its ordering differs; the eager-vs-TorchScript
penalty and the INT8 benefit are platform-dependent. A plausible (not tested) mechanism is kernel-
backend availability: the macOS arm64 PyTorch wheel has no oneDNN (USE_MKLDNN=OFF), so FP32
convolutions use aten::_slow_conv2d_forward, while INT8 uses qnnpack; x86 uses oneDNN for most but
not all convolutions. The M1 block is reported as measured; it is not rerun.
