# 17. Exploratory analyses on existing data (Steps 1a-1e)

Labels: EXPLORATORY unless otherwise marked. All numbers below are copied verbatim from
committed repo files; the source path is given after each number or block. No new analysis
was performed to write this file — every figure already existed in a committed `analysis/results/*`
file before this file was written.

---

## 17.1 Affine fixed-cost model and its limits

**Model:** `E = a + b * MACs`, fit per architecture per session over the 4 zero-finetune points
(fp32_ts, pruned30, pruned50, pruned70).

**x86 fit** (mean over 6 sessions, 95% CI t df=5):
- resnet18: a = 23.9522 mJ (95% CI 23.5650 to 24.3395), a/E_baseline = 13.00% (95% CI 12.70 to
  13.30), R^2 = 0.967169
- mobilenet_v3_small: a = 25.5459 mJ (95% CI 24.8192 to 26.2727), a/E_baseline = 74.41% (95% CI
  71.95 to 76.88), R^2 = 0.955718
- efficientnet_b0: a = 42.9371 mJ (95% CI 42.2122 to 43.6620), a/E_baseline = 53.46% (95% CI
  52.30 to 54.62), R^2 = 0.987069

Source: `analysis/results/exploratory_affine_fixed_cost_x86.txt`

**M1 fit:**
- resnet18: a = 8.2379 mJ, a/E_baseline = 23.29% (95% CI 23.10 to 23.49), R^2 = 0.983777
- mobilenet_v3_small: a = 40.4526 mJ, a/E_baseline = 25.10% (95% CI 24.77 to 25.44), R^2 =
  0.982388
- efficientnet_b0: a = 148.0211 mJ, a/E_baseline = 25.64% (95% CI 25.33 to 25.96), R^2 = 0.980049

Source: `analysis/results/exploratory_affine_fixed_cost_m1.txt`

**Marginal-cost d_marg** (using each session's own fitted `a`; no flagged cells on either platform):
x86 platform mean = -0.118863 (95% CI -0.148727 to -0.088998, exp = 0.887930); M1 platform mean
= -0.100379 (95% CI -0.106402 to -0.094357, exp = 0.904494).

Source: `analysis/results/exploratory_affine_fixed_cost_x86.txt`,
`analysis/results/exploratory_affine_fixed_cost_m1.txt`

### 17.1.1 Out-of-sample failure at pruned70

Leaving out pruned70 (fitting the affine model on fp32_ts+pruned30+pruned50 only) and
predicting pruned70's energy gives a systematic, large, positive error on both platforms:

- x86: resnet18 +57.18% (95% CI +54.60 to +59.76%), mobilenet_v3_small +5.88% (95% CI +4.46 to
  +7.30%), efficientnet_b0 +4.39% (95% CI +1.72 to +7.06%), platform pooled (n=18) +22.48% (95%
  CI +7.13 to +37.84%).
- M1: resnet18 +24.17% (95% CI +22.45 to +25.89%), mobilenet_v3_small +28.91% (95% CI +27.58 to
  +30.24%), efficientnet_b0 +31.86% (95% CI +30.48 to +33.23%), platform pooled (n=18) +28.31%
  (95% CI +26.18 to +30.44%).

By contrast, leaving out pruned50 instead (predicting the middle point from the two extremes)
gives much smaller errors: x86 platform pooled +1.86% (95% CI -0.12 to +3.84%); M1 platform
pooled -3.97% (95% CI -6.11 to -1.83%).

Source: `analysis/results/exploratory_affine_oos_x86.txt`, `analysis/results/exploratory_affine_oos_m1.txt`

### 17.1.2 Curvature

Quadratic curvature term `q` (mJ per MMAC^2), mean over 6 sessions, 95% CI t df=5 — negative and
excluding zero for every architecture on both platforms:

x86: resnet18 q = -0.00037430 (95% CI -0.00038535 to -0.00036325); mobilenet_v3_small q =
-0.22285925 (95% CI -0.29430872 to -0.15140978); efficientnet_b0 q = -0.01364085 (95% CI
-0.01712496 to -0.01015675). Mean AIC (lower is better) favours quadratic for all three
architectures (resnet18: affine=24.888, power=22.330, quadratic=18.776; mobilenet_v3_small:
affine=1.800, power=-3.370, quadratic=-13.174; efficientnet_b0: affine=8.723, power=11.773,
quadratic=3.387).

M1: resnet18 q = -0.00004504 (95% CI -0.00004718 to -0.00004290); mobilenet_v3_small q =
-2.00403612 (95% CI -2.10294030 to -1.90513193); efficientnet_b0 q = -0.23147310 (95% CI
-0.24580980 to -0.21713639). Mean AIC favours quadratic for resnet18 and mobilenet_v3_small,
power for efficientnet_b0 (resnet18: affine=7.683, power=3.320, quadratic=-0.840;
mobilenet_v3_small: affine=19.506, power=2.234, quadratic=1.164; efficientnet_b0: affine=30.336,
power=13.073, quadratic=14.731).

**Degrees-of-freedom limit, stated plainly in the source file:** "with 4 points per fit (2
residual df for affine/power, 1 for quadratic), this cannot be a well-powered curve-vs-line test
from any single session."

Source: `analysis/results/exploratory_affine_curvature_x86.txt`,
`analysis/results/exploratory_affine_curvature_m1.txt`

---

## 17.2 Channel structure and exact MACs of pruned checkpoints

Pruned checkpoints were reconstructed as eager models (verified channel-identical to the
committed TorchScript checkpoints) and their MACs computed via `thop.profile` at input 1x3x32x32.

| Model | State | Min out_channels | Layers not div-by-8 | 1-3 channel layers | Realized MAC reduction | Registered reduction | Rel. diff |
|---|---|---|---|---|---|---|---|
| resnet18 | pruned30 | 44 | 20/20 | none | 0.515579 | 0.516000 | 0.0815% |
| resnet18 | pruned50 | 32 | 0/20 | none | 0.748100 | 0.748000 | 0.0133% |
| resnet18 | pruned70 | 19 | 20/20 | none | 0.910020 | 0.910000 | 0.0022% |
| mobilenet_v3_small | pruned30 | 5 | 43/52 | none | 0.462292 | 0.467000 | 1.0082% |
| mobilenet_v3_small | pruned50 | 4 | 16/52 | none | 0.685277 | 0.691000 | 0.8282% |
| mobilenet_v3_small | pruned70 | 2 | 46/52 | 1 (`features.1.block.1.fc1`=2) | 0.863475 | 0.868000 | 0.5213% |
| efficientnet_b0 | pruned30 | 2 | 59/81 | 1 (`features.2.0.block.2.fc1`=2) | 0.477845 | 0.484000 | 1.2716% |
| efficientnet_b0 | pruned50 | 2 | 16/81 | 3 | 0.705500 | 0.712000 | 0.9129% |
| efficientnet_b0 | pruned70 | 1 | 58/81 | 6 (down to 1 channel) | 0.875827 | 0.881000 | 0.5872% |

Baseline MACs (1x3x32x32): resnet18 557,889,024; mobilenet_v3_small 5,992,504; efficientnet_b0
34,383,104. resnet18 stays divisible by 8 at pruned50 and never drops below 19 channels anywhere;
the 1-3-channel collapses are all squeeze-excite `fc1` bottleneck layers in mobilenet/efficientnet,
not the main convolution path. Two cells exceed a 1% relative difference from the registered
MAC reduction table (mobilenet_v3_small pruned30, efficientnet_b0 pruned30), flagged in the
source file.

**Note on mobilenet_v3_small's baseline MAC count.** `analysis/results/exploratory_channel_structure.txt`
reports 5,992,504 MACs (via `thop.profile`); `results_stage2/stage2_deliverable.md` section 4
reports "baseline: 5.80M MACs" for the same architecture and input shape (1x3x32x32). The two
figures come from two different counting implementations: Stage 2's number is produced by
`tp.utils.count_ops_and_params` (`prune_full_grid.py` line 76), torch_pruning's own op/param
counter, while the exploratory check in 17.2 uses `thop.profile` instead. Both resnet18 (557.2M
vs 557,889,024) and efficientnet_b0 (33.28M vs 34,383,104) show the same kind of small gap
between the two counters, consistent with a counting-convention difference between the two
libraries rather than an error specific to mobilenet_v3_small; the exact per-layer source of the
difference (e.g. how each library treats the squeeze-excite block's pooling/sigmoid ops, or
depthwise convolutions) was not traced further here. **The registered d computation uses the
registered MAC ratios** (`scripts/extract_h2_input.py`'s `MAC_REDUCTIONS` table, i.e. Stage 2's
counting), not the `thop`-based absolute MAC counts in 17.2 — this note does not change any
registered number, it only flags that the two MAC-counting tools used across this repo's
exploratory and registered work do not agree on absolute MAC counts.

Source: `analysis/results/exploratory_channel_structure.txt`, `results_stage2/stage2_deliverable.md`,
`prune_full_grid.py`

---

## 17.3 Net-of-idle d

Primary d recomputed with `net_j_per_image = gross_j_per_image_mean - idle_power_w * time_per_image`
(idle power from each condition's own `summary.csv`; reproduction check against the harness's own
`above_idle_fraction_mean` column: max relative difference 3.195e-04 on x86, 6.353e-04 on M1).

x86: d_net, all 9 cells (n=6 sessions) mean = 0.814497 (95% CI 0.801603 to 0.827392, exp =
2.258041); d_net, above-chance cells (excludes the 4 chance-level cells; includes 3 cells at 13-18% accuracy) mean = 0.487396 (95%
CI 0.476913 to 0.497879, exp = 1.628071).

M1: d_net, all 9 cells mean = 0.602308 (95% CI 0.599763 to 0.604853, exp = 1.826329); d_net,
above-chance cells (excludes the 4 chance-level cells; includes 3 cells at 13-18% accuracy) mean = 0.400035 (95% CI 0.394230 to 0.405839, exp = 1.491876). No cells
flagged with non-positive net energy on either platform.

Source: `analysis/results/exploratory_net_of_idle_d_x86.txt`,
`analysis/results/exploratory_net_of_idle_d_m1.txt`

---

## 17.4 Usable-cell d (x86 and M1)

Restricted to the 2 cells that retain real function (resnet18_pruned30, efficientnet_b0_pruned30):

x86: efficientnet_b0_pruned30 d = 0.451624 (95% CI 0.437996 to 0.465252, exp(d) = 1.570862);
resnet18_pruned30 d = 0.322026 (95% CI 0.313426 to 0.330627, exp(d) = 1.379921); both cells,
session mean (n=6) d = 0.386825 (95% CI 0.381182 to 0.392469, exp(d) = 1.472299).

M1: efficientnet_b0_pruned30 d = 0.305381 (95% CI 0.298810 to 0.311952, exp(d) = 1.357142);
resnet18_pruned30 d = 0.330640 (95% CI 0.326346 to 0.334934, exp(d) = 1.391859); both cells,
session mean (n=6) d = 0.318010 (95% CI 0.314728 to 0.321293, exp(d) = 1.374391).

Source: `analysis/results/exploratory_usable_cells_d_x86.txt`,
`analysis/results/exploratory_usable_cells_d_m1.txt`

---

## 17.5 Above-chance cells: curvature persists outside the degenerate cells

Label corrected in this repo from "functional cells" to **"above-chance cells (excludes the 4
chance-level cells; includes 3 cells at 13-18% accuracy)"** — the set still contains 3 cells
that are above chance but far from functional (13.4-17.6% top-1), so "functional" overstated
what was kept.

With the 4 chance-level cells dropped, resnet18 (3 points: fp32_ts, pruned30, pruned50) still
shows a large collinearity failure on both platforms: segment slope difference (pruned30->pruned50
minus fp32_ts->pruned30) x86 mean = 0.450476 (95% CI 0.429345 to 0.471607, CI excludes 0); M1
mean = 0.143245 (95% CI 0.138425 to 0.148064, CI excludes 0). Within this restricted set, x86
resnet18's largest out-of-sample error (hold out pruned50, fit on fp32_ts+pruned30) is +49.78%
(95% CI +47.75 to +51.81%).

efficientnet_b0 (3 points) shows no significant segment-slope difference on x86 (mean = 0.019035,
95% CI -0.013039 to 0.051110, CI includes 0) but does on M1 (mean = 0.038898, 95% CI 0.018839 to
0.058957, CI excludes 0) — x86's efficientnet_b0 curvature signal appears attributable to the
now-excluded pruned70 cell; M1's does not.

mobilenet_v3_small keeps only 2 above-chance points (fp32_ts, pruned30) on either platform — a
line is fit exactly and no curvature statement is possible with 2 points.

**Plain conclusion:** the curvature reported in 17.1.2 is not purely an artifact of degenerate
pruned70 cells — resnet18 shows real curvature on both platforms even restricted to above-chance
cells.

Source: `analysis/results/exploratory_functional_cells_curvature_x86.txt`,
`analysis/results/exploratory_functional_cells_curvature_m1.txt`

---

## 17.6 psys-net specification points

Plan v1 section 8 pre-registered an 8-point specification curve (instrument {package-0, psys} x
runtime {fp32_ts, fp32_eager} x quantity {gross, net}); `analysis/run_sensitivity_part2.R` marks
`(psys, fp32_ts, net)` and `(psys, fp32_eager, net)` "Unavailable." Both are in fact computable
(idle windows log `cpu_psys_energy_j`) and were computed, using the same idle-subtraction method
already used for package net:

| state | (psys, fp32_ts, net) log_r | (psys, fp32_eager, net) log_r |
|---|---|---|
| resnet18_pruned30 | -0.428319 | -0.475265 |
| resnet18_pruned50 | -1.091614 | -1.138561 |
| resnet18_pruned70 | -1.811858 | -1.858805 |
| resnet18_int8 | -0.876107 | -0.923053 |
| mobilenet_v3_small_pruned30 | -0.093676 | -0.470620 |
| mobilenet_v3_small_pruned50 | -0.190078 | -0.567022 |
| mobilenet_v3_small_pruned70 | -0.288570 | -0.665514 |
| mobilenet_v3_small_int8 | -0.765497 | -1.142441 |
| efficientnet_b0_pruned30 | -0.224190 | -0.531935 |
| efficientnet_b0_pruned50 | -0.423491 | -0.731236 |
| efficientnet_b0_pruned70 | -0.574397 | -0.882142 |
| efficientnet_b0_int8 | -0.456741 | -0.764486 |

Comparing these psys-net points against the existing package-net values for the same 24
state/baseline pairs: **no sign difference in any pair** between package-net and psys-net.

Source: `analysis/results/exploratory_psys_net.txt`, `analysis/results/exploratory_psys_vs_pkg_net.txt`

---

## 17.7 Table 5 recomputed from CPU predictions

`analysis/accuracy_table.py` currently uses GPU-measured predictions for the pruned30/50/70
rows even though CPU-measured predictions exist for all 9 cells. Recomputed with the registered
method (`wilson_ci`, `exact_mcnemar`, `determine_tier`):

| model | state | old (GPU preds) acc% | new (CPU preds) acc% | tier (both) |
|---|---|---|---|---|
| resnet18 | pruned30 | 64.8200 | 64.8200 | not deployable |
| resnet18 | pruned50 | 17.6100 | 17.6100 | not deployable |
| resnet18 | pruned70 | 10.3500 | 10.3500 | not deployable |
| mobilenet_v3_small | pruned30 | 17.1600 | 17.1600 | not deployable |
| mobilenet_v3_small | pruned50 | 10.0000 | 10.0000 | not deployable |
| mobilenet_v3_small | pruned70 | 10.0000 | 10.0000 | not deployable |
| efficientnet_b0 | pruned30 | 60.2900 | 60.3000 | not deployable |
| efficientnet_b0 | pruned50 | 13.3500 | 13.3300 | not deployable |
| efficientnet_b0 | pruned70 | 10.0000 | 10.0000 | not deployable |

No tier changes anywhere; differences are 0-4 flipped predictions out of 10,000 per cell.

Source: `analysis/results/exploratory_table5_cpu_predictions.txt`

---

## 17.8 Cross-block FP32-eager comparison

FP32-eager with the trained checkpoint (`results_stage4b/main_session{1..6}/<arch>_fp32_cpu`,
GPU-block style) vs. FP32-eager with seed-2026 random weights (`results_stage5/cpu/session_0{1..6}/<arch>_fp32_eager`,
CPU-block style), existing data only, each file's own `environment.json` "weights" field
verified before use:

| architecture | trained mean (mJ) | random-weight mean (mJ) | diff % |
|---|---|---|---|
| resnet18 | 195.5296 | 194.1359 | 0.72 |
| mobilenet_v3_small | 50.8913 | 50.1891 | 1.40 |
| efficientnet_b0 | 109.0171 | 109.5449 | -0.48 |

All three within about 1.5% — the trained-weight and random-weight energy per image are not
distinguishable at a scale that matters for any claim in this project. **MANUSCRIPT TO-DO**: any
sentence describing `fp32_eager` as running "the trained model in eager mode" or using "the same
weights as fp32_ts" must be corrected to describe it as a seeded-random-weight, timing-only
condition (already corrected in `paper_md/00_guide_update_m1.md` and
`paper_md/16_x86_vs_m1_comparison.md`, per `analysis/results/referee_mismatch_check.md` row 1).

Source: `analysis/results/exploratory_cross_block_eager.txt`

---

## 17.9 Session-mean diagnostics

Shapiro-Wilk and QQ diagnostics on the 6 session-mean d values each platform's primary test uses:

x86: session means = [0.83723007, 0.81990856, 0.83004912, 0.82117234, 0.82089653, 0.81407592];
Shapiro-Wilk W=0.915661, p=0.474672; realised SD = 0.008299.

M1: session means = [0.60160053, 0.60471764, 0.60166798, 0.60374357, 0.59947944, 0.60246939];
Shapiro-Wilk W=0.971712, p=0.903732; realised SD = 0.001833.

**Assumed SD vs realised SD.** `docs/stage5_plan_v1.md` section 4 states only that at a true mean
d of 0.03, the primary test (one-sided t, df=5, n=6, alpha=0.05) detects the effect about 45% of
the time; solving the noncentral-t power equation for SD given those four numbers gives an
implied assumed SD of session means of 0.041766 (cross-checked against `analysis/sessmean_sim.py`
scenario E's reported sampling SD of 0.0173 for the session-mean-t estimator: 0.0173 * sqrt(6) =
0.042376, consistent). Realised SD is far smaller than this conservative design assumption:
0.008299/0.041766 = 0.1987 on x86, 0.001833/0.041766 = 0.0439 on M1.

**Caveat, stated in the source file:** "n=6 gives Shapiro-Wilk (and any normality check) very
little power to detect non-normality -- a non-significant p-value here is not evidence that the
session means are normally distributed, only that the test could not rule out normality with 6
points."

Source: `analysis/results/exploratory_session_mean_diagnostics.txt`

**On `analysis/sessmean_sim.py` itself:** this script (seed 20261011, deterministic) simulates
the session-mean-t estimator under several null and non-null scenarios and is the basis for the
45%-power claim quoted above; it directly supports the registered design decision to use
session-mean t rather than pooling all 54/9 raw values. Its own numeric output is not separately
committed to a results file (open item, see `paper_md/19_provenance_and_open_items.md`); the one
number cited above (sampling SD = 0.0173) is quoted from
`analysis/results/exploratory_session_mean_diagnostics.txt`, which is committed.

---

## 17.10 Referee mismatch check: manuscript to-dos

`analysis/results/referee_mismatch_check.md` independently re-verified every row of an external
referee report's manuscript-vs-repository mismatch table against the current repo state. The 8
rows marked **CONFIRMED** (the referee's repository-side claim checked and found accurate, no
corrective action taken in this repo yet) are manuscript-text to-dos:

1. **Thermal threshold percentile basis** — the committed threshold (`T_mhz = 3952.07`) uses the
   301-window no-throttle subset (5th percentile 4391.194214 MHz), not all 360 windows (which
   would give 4301.164830 MHz, T=3871.048). Already disclosed in the plan as an open choice, not
   an error; no manuscript text currently claims otherwise to fix.
2. **Recalibrated-state CPU-vs-CUDA flip counts** — manuscript text saying "each off by one
   image" must say instead: efficientnet_b0 pruned30_bnrecal is off by two; resnet18 pruned70_bnrecal
   has five individual disagreements netting to one.
3. **Input normalization consistency** — manuscript text claiming inputs pass through "the same
   normalisation as training" is technically inaccurate: training uses std (0.2470, 0.2435,
   0.2616); the harness/evaluation use (0.247, 0.243, 0.261), explaining the 86.46->86.44 and
   88.91->88.87 accuracy shifts.
4. **MAC ratio rounding (Table 1)** — MAC ratio constants used in the registered pipeline are
   rounded to 3 decimals; exact counts give a primary exp(d) of 2.283 (95% CI 2.263 to 2.303),
   not the rounded-constant 2.279 currently reported, if exact ratios were substituted.
5. **Trace reading count per window** — manuscript text saying "twelve or thirteen readings per
   window" should say "at least 14" (verified minimum across 3,456 windows).
6. **Post-login wait time** — manuscript text implying a uniform 5-minute post-login wait is
   contradicted by sessions 1 and 3, which started at 152.11 s and 44.43 s of uptime.
7. **Lowest busy-core frequency across sessions** — manuscript text citing only 3 sessions'
   lowest busy-core means (4385, 4388, 4388 MHz) should state the minimum across all six
   sessions is 4381.195982 MHz (sessions 4 and 6).
8. **Code line references** — manuscript line references into `train_baseline.py`,
   `run_cpu_block_session.py`, and `quantize_int8.py` point past each file's actual length (176,
   225, and 92 lines respectively); the citations need updating or removing.

Source: `analysis/results/referee_mismatch_check.md`
