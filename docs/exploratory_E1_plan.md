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
  than the near-twin variant** (SIMD-width alignment should let the CPU's vectorized kernels
  run at full width more often, using less energy per MAC than an off-width channel count
  forces). **Main comparison: aligned vs. near-twin** (same architecture, channel counts
  differing by exactly 1 per layer, MACs matched within 3% — see section 2). **Tolerance
  relaxed from 2% to 3% before any data.** d normalises by the MAC ratio, and a partial
  near-twin (stages 1-2 only) would leave most channels aligned and could not test alignment.
  The existing
  misaligned `pruned30` checkpoint is kept as a **secondary** reference point, not the main
  comparison, since its MACs and its channel misalignment both differ from the aligned variant
  simultaneously, confounding which property drives any energy difference.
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

`pilot_args_for()` in `scripts/run_cpu_block_session.py` now takes optional `size` and
`threads` parameters (default 32 and 4, matching `pilot.py`'s own default and reproducing the
pre-existing Stage 5 argument list exactly when left at default — verified by
`tests/test_run_cpu_block_session.py::test_default_size_and_threads_reproduce_pre_existing_argument_list`).
The resolution and thread arms below pass these explicitly; every other condition uses the
defaults.

Per session, **25 conditions** total (revised from the first draft's 22 — see changes below).

**Alignment (3 conditions, 32 px, 4 threads):**
- `resnet18_pruned30_aligned` — torch_pruning `MagnitudePruner`, `pruning_ratio=0.26`,
  `round_to=8`, seed 2026, same `ignored_layers=[model.fc]` as `materialize_checkpoints.py`.
  Channels: `conv1`/`layer1.*` = 40, `layer2.*` = 88, `layer3.*` = 184, `layer4.*` = 376 (all
  divisible by 8). MACs = 265,271,720. Saved to `models/resnet18_pruned30_aligned.pt`,
  sha256 `62ee98babd2eb5b0657953fbf8534ea82a585a2b38882414a440dbae14fbd039`.
- `resnet18_pruned30_near_twin` — second `MagnitudePruner` pass on the aligned model, seed
  2026, removing exactly 1 output channel from **every conv layer in all four stages**.
  Channels: `conv1`/`layer1.*` = 39, `layer2.*` = 87, `layer3.*` = 183, `layer4.*` = 375 (every
  stage off by exactly 1 from aligned). MACs = 259,548,381 (2.158% below aligned — within the
  3% requirement). Saved to `models/resnet18_pruned30_near_twin.pt`,
  sha256 `ee4f155ac730d21d096acdb57fe4a4297ce0a383e5a7e4cc0949c2153eb41681`.
- `resnet18_pruned30` — the existing misaligned checkpoint (secondary reference, see section
  1). Channels: `conv1`/`layer1.*` = 44, `layer2.*` = 89, `layer3.*` = 179, `layer4.*` = 358.
  MACs = 270,252,930. Measured fresh in this session (not reused from Stage 5).

**Resolution (12 conditions, 4 threads, `--sizes` passed per condition):**
- `resnet18_fp32_ts`, `resnet18_pruned30`, `efficientnet_b0_fp32_ts`, `efficientnet_b0_pruned30`,
  each at 64 px, 128 px, and 224 px (2 architectures x 2 states x 3 resolutions = 12)

**Fine-tuned weights and their non-ft twins (5 conditions, 32 px, 4 threads):**
- `resnet18_pruned30_ft`, `mobilenet_v3_small_pruned30_ft`, `efficientnet_b0_pruned30_ft`
- `mobilenet_v3_small_pruned30`, `efficientnet_b0_pruned30` — **added in this revision.** Every
  `_ft` state's non-ft twin must exist at the same resolution (32 px), thread count (4), and
  session as the `_ft` state itself, so the energy comparison in section 3 is same-session,
  same-shape. `resnet18_pruned30` at 32 px/4 threads is already present (alignment arm,
  secondary reference above); `mobilenet_v3_small_pruned30` and `efficientnet_b0_pruned30` were
  missing from the first draft (the latter only appeared at 64/128/224 px, not 32 px) and are
  added here.

**Threads (2 conditions, 32 px, 1 thread):**
- `resnet18_fp32_ts` at `--threads 1`
- `resnet18_pruned30` at `--threads 1`

**Baselines needed at 32 px, 4 threads (3 conditions):**
- `resnet18_fp32_ts`, `mobilenet_v3_small_fp32_ts`, `efficientnet_b0_fp32_ts` (fresh per-session
  baselines for the alignment, _ft, and thread arms' ratios — not reused from Stage 5, same
  reasoning Stage 5 itself uses: every session gets its own baseline)

**Session length, revised:** 25 conditions x ~194.1 s/condition (empirical per-condition wall
time from Stage 5 session 1, confirmed uniform across all 24 existing conditions regardless of
architecture/state — window-bound, not iteration-bound, so resolution and thread count are not
expected to change it) = ~4,852 s = **~80.9 minutes per session**; **3 sessions = ~242.6
minutes (~4.04 hours)** of measurement time, not counting fresh-boot overhead between sessions.

Each condition follows the same repeat structure as Stage 5 (cold first repeat discarded, then
warm repeats until the stopping rule triggers, `window_s = 5`).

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
  - **Alignment:** *support* if the aligned variant's mean d is below the near-twin variant's
    mean d and the 95% CI of the difference (aligned minus near-twin, paired by session)
    excludes 0. *No support* if the CI excludes 0 in the other direction. *Inconclusive* if the
    CI includes 0. The misaligned `pruned30` checkpoint is reported alongside both (secondary),
    not used to decide support/no-support, since it differs from aligned in both channel
    alignment and MACs simultaneously.
  - **Resolution:** d is computed for `pruned30` only (vs `fp32_ts` at the SAME resolution and
    threads), using MAC counts computed at that resolution (thop, same method as Step 1c;
    report the MAC ratios — see section 6). Main comparison per architecture: paired
    difference d(224) - d(64) by session, mean with 95% t-CI (df=2). *Support:* the CI is
    below 0 for BOTH ResNet-18 and EfficientNet-B0. *No support:* the CI is above 0 for either.
    *Inconclusive* otherwise. d(128) is reported descriptively.
  - **_ft:** per `_ft` state, the log energy ratio `ln(E_ft/E_twin)` per session; mean with 90%
    t-CI (df=2) (TOST, same approach as D2r1). *Support (equivalent):* the 90% CI lies entirely
    within +/-ln(1.02). *No support (different):* the 90% CI lies entirely outside +/-ln(1.02).
    *Inconclusive* otherwise. Decided separately for each of the 3 states.
  - **Threads:** gap difference = d(1 thread) - d(4 threads) for `resnet18_pruned30`, each d vs
    `resnet18_fp32_ts` at the same thread count, paired by session; mean with 95% t-CI (df=2),
    descriptive only. The raw 1-/4-thread energy ratios of both models are also reported.

---

## 4. Condition order

Condition order is randomised independently per session with seed `5000 + session_number`,
using the same randomisation function Stage 5 uses: `session_order()` in
`scripts/run_cpu_block_session.py` (`random.Random(seed_base + session_n).shuffle(pairs)`;
Stage 5 itself uses `CONDITION_SEED_BASE = 3000`, E1 uses `5000` — a distinct seed family, same
reasoning `CONDITION_SEED_BASE`'s own comment gives for why it differs from the checkpoint seed
(2026) and the P8/series-R seed families: never confusable with another family's provenance).

Each `fp32_ts` baseline is measured in the same session as the states it normalises (i.e. a
session that includes any `resnet18` state also includes `resnet18_fp32_ts` in that same
session; likewise for `mobilenet_v3_small` and `efficientnet_b0`) — consistent with section 2's
"fresh per-session baselines" rule.

**x86 thermal-flag threshold:** `T_mhz = 3952.07`, the same value Stage 5 uses (unchanged for
E1 — same CPU, same calibration). Source: `config/thermal_thresholds.json`; derivation
documented in `docs/stage5_analysis_plan.md` line 1704 ("T = 3952.07 MHz = 0.90 x pooled 5th
percentile (4391.19 MHz) of the busy-core mean over calibration windows with no core-throttle
increase. Calibration: `calibration/thermal_20261012`").

---

## 5. No multiplicity correction

No multiplicity correction: E1 is exploratory. Each arm is reported separately.

---

## 6. MAC counts by resolution

Computed now (thop, no measurement, same method as Step 1c's `exploratory_channel_structure.py`
— eager reconstruction verified channel-identical to the committed checkpoints before trusting
it for MAC counting) for the four resolution-arm states, so the resolution rule above
(section 3) can cite exact MAC ratios per resolution rather than the 32 px value:

| Architecture | Size | fp32_ts MACs | pruned30 MACs | MAC ratio |
|---|---|---|---|---|
| resnet18 | 32 | 557,889,024 | 270,252,930 | 0.484421 |
| resnet18 | 64 | 2,231,539,200 | 1,080,999,906 | 0.484419 |
| resnet18 | 128 | 8,926,139,904 | 4,323,987,810 | 0.484419 |
| resnet18 | 224 | 27,336,291,840 | 13,242,204,546 | 0.484418 |
| efficientnet_b0 | 32 | 34,383,104 | 17,953,295 | 0.522155 |
| efficientnet_b0 | 64 | 135,581,696 | 70,860,671 | 0.522642 |
| efficientnet_b0 | 128 | 540,376,064 | 282,490,175 | 0.522766 |
| efficientnet_b0 | 224 | 1,653,560,576 | 864,471,311 | 0.522794 |

The MAC ratio is essentially resolution-invariant for both architectures (resnet18: 0.484421 to
0.484418 across 32-224 px; efficientnet_b0: 0.522155 to 0.522794) — expected, since this
pruning removes a fixed fraction of channels regardless of input resolution, and MACs scale
with spatial area in both the pruned and unpruned model alike. This means d's resolution trend
(section 3) will be driven almost entirely by the energy ratio changing with resolution, not by
the MAC ratio.

---

## 7. Accuracy for all 9 `_ft` states

Computed with the registered accuracy method (`analysis/accuracy_table.py`'s `wilson_ci`,
`exact_mcnemar`, `determine_tier`, reference = same model's `fp32_cpu` predictions, n=10,000
CIFAR-10 test set) — **no new inference needed**; `results_accuracy/*_ft_preds.npy` already
exist for all 9 states and are already included in `analysis/accuracy_table.py`'s
`SECONDARY_STATES` list (`is_primary=False`, "not in the x86-CPU energy block"). See Part A.1
below for the current numbers; this section of the plan exists so the eventual E1 write-up
cites the pre-existing, already-registered-method accuracy numbers rather than recomputing them
ad hoc alongside the new energy data.

**`_ft` states do not meet the 99% deployability rule (best 98.04%); reported as
near-deployable.** The best `_ft` result (`resnet18_pruned30_ft`, 98.04% of its own `fp32_cpu`
reference) falls short of the registered 99% threshold, and every other `_ft` state is further
below it. None of the 9 `_ft` states should be described as "deployable" under the registered
rule; the correct framing is that fine-tuning recovers substantial accuracy without reaching the
deployability bar, not that it restores a deployable model.

---

## 8. Post-hoc labeling

Anything not pre-specified in sections 1-7 above — any additional comparison, any different
support/no-support threshold, any additional condition beyond the 25 listed, any change to the
3-session/df=2 design — is **labelled post-hoc in the paper** if it appears after E1 data exist.
This plan is committed before any E1 measurement; the git commit timestamp is the pre-data
anchor.
