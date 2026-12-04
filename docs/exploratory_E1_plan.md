# E1 exploratory plan

**EXPLORATORY - not part of the registered Stage 5 analysis. Written and committed before
any E1 data.**

This plan covers four small follow-up arms raised by review: channel-alignment, input
resolution, fine-tuned-weight energy independence, and thread count. None of these were
pre-registered in `docs/stage5_plan_v1.md`; this document is the pre-registration for E1 itself,
written and committed before any E1 measurement is taken, so that "which comparisons were
planned" and "which were noticed afterward" stay separable in the eventual write-up.

---

## 1. Questions and directional predictions, stated before data

- **Alignment.** Does rounding every pruned layer's `out_channels` to a multiple of 8 (same
  MAC budget) change the measured energy ratio? **Prediction: the aligned variant has lower d
  than the misaligned variant at matched MACs** (SIMD-width alignment should let the CPU's
  vectorized kernels run at full width more often, using less energy per MAC than an
  off-width channel count forces).
- **Resolution.** Does the energy/MAC gap (d) shrink as input resolution grows? **Prediction:
  d decreases as input size increases** (a fixed per-inference overhead should become a
  smaller share of total energy at higher resolution, so the measured energy ratio should
  track the MAC ratio more closely).
- **Fine-tuned weights (_ft).** Does recovering accuracy by fine-tuning change the energy cost
  of the same pruned shape? **Prediction: energy equals the non-ft twin within 2%** (energy
  depends on tensor shapes, not weight values; D3r1 on the existing zero-finetune vs
  `_bnrecal` pair already supports this pattern).
- **Threads.** Does the energy/MAC gap differ between 1 and 4 intra-op threads? **No
  directional prediction stated** — this arm is reported descriptively (the 1- vs 4-thread
  difference in d, with its CI), not tested against a pre-committed direction.

---

## 2. Exact conditions list

All sessions use the same harness, guards, and instrument as Stage 5: `pilot.py` via
`scripts/run_cpu_block_session.py`-style orchestration, `--device cpu`, RAPL package-0 primary,
`--cpu-affinity pcores`, the same governor/AC/thermal/uptime guards, and the same void/rerun
rule (any flagged window voids the condition; void and rerun at the end of the session, max 2
voids per session before the session aborts). **3 fresh-boot sessions**, not 6 — see section 3
for why df=2, not df=5.

Per session, 22 conditions total:

**Alignment (2 conditions, 32 px, 4 threads):**
- `resnet18_pruned30_aligned` (torch_pruning `MagnitudePruner`, `pruning_ratio=0.26`,
  `round_to=8`, seed 2026, same `ignored_layers=[model.fc]` as `materialize_checkpoints.py`;
  verified in Part A.2 to land within 2% of the existing pruned30's MACs)
- `resnet18_pruned30` (the existing misaligned checkpoint, measured fresh in this session for a
  same-boot comparison, not reused from Stage 5)

**Resolution (12 conditions, 4 threads, `--sizes` passed per condition):**
- `resnet18_fp32_ts`, `resnet18_pruned30`, `efficientnet_b0_fp32_ts`, `efficientnet_b0_pruned30`,
  each at 64 px, 128 px, and 224 px (2 architectures x 2 states x 3 resolutions = 12)

**Fine-tuned weights (3 conditions, 32 px, 4 threads):**
- `resnet18_pruned30_ft`, `mobilenet_v3_small_pruned30_ft`, `efficientnet_b0_pruned30_ft`

**Threads (2 conditions, 32 px, 1 thread):**
- `resnet18_fp32_ts` at `--threads 1`
- `resnet18_pruned30` at `--threads 1`

**Baselines needed at 32 px, 4 threads (3 conditions):**
- `resnet18_fp32_ts`, `mobilenet_v3_small_fp32_ts`, `efficientnet_b0_fp32_ts` (fresh per-session
  baselines for the alignment, _ft, and thread arms' ratios — not reused from Stage 5, same
  reasoning Stage 5 itself uses: every session gets its own baseline)

Each condition follows the same repeat structure as Stage 5 (cold first repeat discarded, then
warm repeats until the stopping rule triggers, `window_s = 5`), so per-condition wall time is
not expected to depend on resolution or thread count (windows are time-bound, not
iteration-bound — see Part A.4 for the empirical check).

---

## 3. Analysis per arm

For every arm, the quantity analyzed is the same gap statistic the registered primary test
uses: `d = log(energy ratio) - log(MAC ratio)` (alignment, resolution, _ft) or the raw log
energy ratio (threads, since MACs are identical between the 1- and 4-thread runs of the same
checkpoint).

- **Per-session values**, then the **mean across 3 sessions with a 95% t-CI (df=2)**, same
  convention as the registered primary test (session-mean t) but with n=3 instead of n=6.
  **df=2 means very wide intervals** — the t-critical value at df=2 is 4.303 (vs 2.571 at
  df=5), so the CI half-width is roughly 1.7x wider than Stage 5's for the same per-session SD,
  before accounting for the fact that 3 sessions also estimate that SD far less precisely than
  6 do. Any "support" or "no support" verdict from E1 should be read as preliminary, not
  confirmatory.
- **Support / no support / inconclusive**, defined per arm before data:
  - **Alignment:** *support* if the aligned variant's mean d is below the misaligned variant's
    mean d and the 95% CI of the difference (aligned minus misaligned, paired by session)
    excludes 0. *No support* if the CI excludes 0 in the other direction. *Inconclusive* if the
    CI includes 0.
  - **Resolution:** *support* if the mean d at 224 px is below the mean d at 64 px for both
    architectures and both states, with non-overlapping 95% CIs. *No support* if the ordering
    reverses for either architecture/state with non-overlapping CIs. *Inconclusive* otherwise
    (including any case where the CIs overlap).
  - **_ft:** *support* if each `_ft` state's energy is within 2% of its non-ft twin's energy
    (same session, same architecture) and the 95% CI of the percent difference includes 0.
    *No support* if the CI excludes 0 and the point estimate is outside 2%. *Inconclusive* if
    the CI includes 0 but the point estimate itself is outside 2% (wide CI, can't rule out a
    real difference either way), or vice versa.
  - **Threads:** no support/no-support framing (no prediction was stated) — report the mean
    log energy ratio (1-thread / 4-thread) with its 95% CI (df=2) and state plainly whether the
    CI includes or excludes 0, without calling either outcome a confirmation.

---

## 4. Accuracy for all 9 `_ft` states

Computed with the registered accuracy method (`analysis/accuracy_table.py`'s `wilson_ci`,
`exact_mcnemar`, `determine_tier`, reference = same model's `fp32_cpu` predictions, n=10,000
CIFAR-10 test set) — **no new inference needed**; `results_accuracy/*_ft_preds.npy` already
exist for all 9 states and are already included in `analysis/accuracy_table.py`'s
`SECONDARY_STATES` list (`is_primary=False`, "not in the x86-CPU energy block"). See Part A.1
below for the current numbers; this section of the plan exists so the eventual E1 write-up
cites the pre-existing, already-registered-method accuracy numbers rather than recomputing them
ad hoc alongside the new energy data.

---

## 5. Post-hoc labeling

Anything not pre-specified in sections 1-4 above — any additional comparison, any different
support/no-support threshold, any additional condition beyond the 22 listed, any change to the
3-session/df=2 design — is **labelled post-hoc in the paper** if it appears after E1 data exist.
This plan is committed before any E1 measurement; the git commit timestamp is the pre-data
anchor.
