# 18. E1 exploratory results

Labels: EXPLORATORY for the four pre-specified arms (verdict words copied word-for-word from
the frozen plan's rules); POST-HOC for anything not pre-specified before data existed. All
numbers below are copied verbatim from `analysis/results/e1_results.txt`, which is itself
computed only from numbers in `results_e1/session_01..03/*/summary.csv` and the MAC counts
already fixed in `docs/exploratory_E1_plan.md`.

---

## 18.1 Design

E1 is pre-registered in `docs/exploratory_E1_plan.md`, frozen at tag `e1-plan-frozen-20261205`
(commit `20a879c37bdc616a69bbdd2900461d66452e5996`), before any E1 data existed. 25 conditions
per session (`E1_CONDITIONS` in `scripts/run_cpu_block_session.py`), 3 fresh-boot sessions, same
harness/guards/thermal threshold (`T_mhz = 3952.07`) as Stage 5.

Data: `results_e1/session_01` (commit `cfbfeb8`), `results_e1/session_02` (commit `f763647`),
`results_e1/session_03` (commit `87c2582`). All three sessions report `"voids": []` in their
`void_log.json` — no condition was voided or rerun in any session.

Source: `docs/exploratory_E1_plan.md`, `analysis/results/e1_results.txt`

---

## 18.2 Alignment

d(aligned), d(near-twin), d(pruned30, secondary) vs `resnet18_fp32_ts` at 32 px, plan's MAC
counts (aligned MACs 265,271,720; near-twin MACs 259,548,381; misaligned pruned30 MACs
270,252,930; baseline MACs 557,889,024).

- mean d(aligned) = 0.294150 (95% CI 0.261654 to 0.326647)
- mean d(near-twin) = 0.352631 (95% CI 0.333820 to 0.371442)
- mean d(pruned30, secondary) = 0.339202 (95% CI 0.327242 to 0.351162)
- paired difference (aligned - near-twin) = -0.058481 (95% CI -0.080668 to -0.036293)

**VERDICT: SUPPORT** (the plan's rule: support if aligned's mean d is below near-twin's and the
95% CI of the difference excludes 0 — both hold here).

---

## 18.3 Resolution

d(pruned30) vs fp32_ts at the same resolution/threads, per architecture, section 6 MAC ratios.

- resnet18: d(64px) mean = 0.228896 (95% CI 0.193354 to 0.264438); d(224px) mean = 0.213893
  (95% CI 0.193403 to 0.234382). Paired difference d(224)-d(64): mean = -0.015003 (95% CI
  -0.046244 to 0.016237).
- efficientnet_b0: d(64px) mean = 0.431863 (95% CI 0.404049 to 0.459677); d(224px) mean =
  0.316626 (95% CI 0.218602 to 0.414650). Paired difference d(224)-d(64): mean = -0.115237 (95%
  CI -0.239758 to 0.009284).

**VERDICT: INCONCLUSIVE** (the plan's rule requires the CI below 0 for both architectures for
SUPPORT, or above 0 for either for NO SUPPORT; neither architecture's CI excludes 0, so neither
condition is met).

d(128px), reported descriptively per the plan: resnet18 mean = 0.236474 (95% CI 0.232388 to
0.240560); efficientnet_b0 mean = 0.373061 (95% CI 0.243111 to 0.503011).

Source: `analysis/results/e1_results.txt`

---

## 18.4 Fine-tuned weights (_ft)

Per state, ln(E_ft/E_twin) per session, mean with 90% t-CI (df=2), TOST bound +/-ln(1.02) =
+/-0.019803:

- resnet18: mean = 0.000197 (90% CI -0.010782 to 0.011175). **VERDICT: SUPPORT**
- mobilenet_v3_small: mean = -0.019260 (90% CI -0.052560 to 0.014041). **VERDICT: INCONCLUSIVE**
- efficientnet_b0: mean = 0.006136 (90% CI -0.018265 to 0.030537). **VERDICT: INCONCLUSIVE**

Source: `analysis/results/e1_results.txt`

---

## 18.5 Threads

Gap difference = d(1 thread) - d(4 threads) for resnet18_pruned30, each d vs resnet18_fp32_ts at
the same thread count, paired by session.

mean gap difference = -0.193934 (95% CI -0.223904 to -0.163964; the CI excludes 0).

**VERDICT: DESCRIPTIVE** (the plan states no directional prediction for this arm; the result is
reported, not tested against a pre-committed direction).

Raw energy ratios (1 thread / 4 threads): resnet18_fp32_ts mean = 1.407930 (95% CI 1.343582 to
1.472278); resnet18_pruned30 mean = 1.159674 (95% CI 1.119219 to 1.200129).

Source: `analysis/results/e1_results.txt`

---

## 18.6 POST-HOC (not pre-specified)

### 18.6.1 d across all four measured resolutions

Not part of the plan's pre-specified resolution rule (which compares only d(224) vs d(64), with
d(32px) and d(128px) each noted separately as descriptive, not combined into a 32-vs-64
comparison). All four measured points, both architectures:

- resnet18: d(32px) mean = 0.339201 (95% CI 0.327241 to 0.351161); d(64px) mean = 0.228896 (95%
  CI 0.193354 to 0.264438); d(128px) mean = 0.236474 (95% CI 0.232388 to 0.240560); d(224px)
  mean = 0.213893 (95% CI 0.193403 to 0.234382). The largest single-step drop is 32px->64px
  (0.339 -> 0.229); 64px->128px is a small rise, and 128px->224px is a smaller drop than
  32px->64px.
- efficientnet_b0: d(32px) mean = 0.445501 (95% CI 0.376015 to 0.514987); d(64px) mean =
  0.431863 (95% CI 0.404049 to 0.459677); d(128px) mean = 0.373061 (95% CI 0.243111 to
  0.503011); d(224px) mean = 0.316626 (95% CI 0.218602 to 0.414650). Here 32px->64px is the
  *smallest* step (0.446 -> 0.432); the largest single-step drop is 64px->128px (0.432 ->
  0.373), with 128px->224px (0.373 -> 0.317) a close second.

The two architectures do not agree on which resolution step produces the largest drop in d.

Source: `analysis/results/e1_results.txt`

### 18.6.2 Consistency check against Stage 5

E1's 32 px pruned30 d (3 sessions, 4 threads) vs. the registered Stage 5 x86 primary-analysis d
for the same cells (6 sessions), from `analysis/results/h2_input.csv`:

| architecture | E1 d (32px, n=3) | Stage5 d (n=6) |
|---|---|---|
| resnet18 | 0.339201 | 0.322026 |
| mobilenet_v3_small | 0.530467 | 0.536560 |
| efficientnet_b0 | 0.445501 | 0.451624 |

All three E1 estimates land close to the Stage 5 values for the same cells.

Source: `analysis/results/e1_results.txt`
