# 12. M1 deviations and chronology

Self-contained source file for the paper-writing assistant (Bohrium). All content below is copied
verbatim from the repo (`green-ai-energy-phase1`) at commit `2044c1cecf3db09cbb8b2533fb24889f87d7fb65`
unless inside a section explicitly marked **AUTHOR/REVIEW NOTE**. Every table or verbatim block is
followed by a `Source:` line. The M1 machine is referred to throughout as "a borrowed MacBook Air
M1" — no location or address is given anywhere in this file.

---

## 12.1 Deviation note 1, full verbatim

```
# Deviation: M1 code fix after freeze (recorded 2026-11-20, before any M1 session data)
The first session-1 attempt failed at preflight with NoQEngine: INT8
checkpoints were loaded before torch.backends.quantized.engine was set.
Fix: set the engine to qnnpack (the registered M1 engine) before
torch.jit.load in preflight. One line plus one test; no other change.
Commit 2e645f8, tag m1-measurement-v2 supersedes m1-measurement-v1.
The aborted attempt left an empty results/m1/session_1 directory on the Mac
(no files, no measurement data); it was renamed to
results/m1/_aborted_session1_noqengine_2026-11-20 and kept, not deleted.
All 23 conditions were verified to load and run a forward pass on the M1
before any session. No measurement data were collected or discarded.
```

Source: `docs/deviations/D-M1-qengine-fix-2026-11-20.md` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

## 12.2 Deviation note 2, full verbatim

```
# Deviation: M1 v3 eager-weights and input-source fix (recorded 2026-11-20, before any M1 session data)

(a) The first complete session-1 attempt (v2, commit 2e645f8) voided itself
after 16 of 23 conditions: `from train_baseline import build_model` raised
`ModuleNotFoundError: No module named 'train_baseline'` because neither
entry script (`m1_session_runner.py`, `m1_condition_runner.py`) added the
repo root to `sys.path` -- only their own `scripts/m1/` directory, where
`train_baseline.py` does not live. This branch runs only for `fp32_eager`
(the one condition with no checkpoint file), so all three `fp32_eager`
conditions voided identically; the >2-void rule then aborted the session.
13 conditions ran cleanly (verified: 13 `raw_powermetrics.txt` files in
`archive/m1_void_attempts_2026-11.tar.gz`); 7 (one per remaining `fp32_eager`
x86-vs-M1 condition-list position) never ran.

(b) Before this fix, the `fp32_eager` branch called `build_model(arch)`
with no seeding at all, so it would have produced PyTorch's default
unseeded random weights -- not matching x86 `pilot.py`'s deterministic
`torch.manual_seed(2026); random.seed(2026)` (called unconditionally,
before `build_model`, for every condition). This was never exercised in
the v2 run because the import failed first.

(c) The successfully-completed conditions in the v2 run did not use the
synthetic-random-tensor fallback that session-1 attempt 2 (v1,
2026-11-20) would have hit -- by the time v2 ran, no diagnostic check had
confirmed this either way. Read-only diagnosis found: neither
`<repo>/data` nor `/tmp/cifar10` (the two paths the pre-v3 code checked)
exist on the Mac, so every M1 condition that reached the data-loading step
before v3 would have silently fallen through to
`torch.manual_seed(2026); raw = torch.randn(1, 3, 32, 32)` -- a synthetic
noise image, not real CIFAR-10 -- with no error or warning surfaced
anywhere. The real CIFAR-10 test split exists on the Mac, but one
directory level higher than the code checked: `~/green-ai-m1/data`
(sibling of the `repo/` checkout), not `~/green-ai-m1/repo/data`.

Fix (v3, commit e7160a8, tag m1-measurement-v3):
1. Both entry scripts add the repo root (`Path(__file__).resolve().parents[2]`)
   to `sys.path`, alongside the existing `scripts/m1/` insert.
2. `fp32_eager` now calls `torch.manual_seed(2026); random.seed(2026)`
   immediately before `build_model(arch)`, mirroring `pilot.py` exactly.
   `environment.json` records `weights` ("seeded random weights (seed
   2026), timing only, as x86 pilot.py" for eager, "checkpoint" otherwise)
   and a SHA-256 of the eager state_dict, for traceability.
3. Default CIFAR-10 resolution now also tries
   `checkpoints_dir.resolve().parent.parent / 'data'` (matches the real Mac
   layout) in addition to the original `checkpoints_dir.parent / 'data'`.
   If no candidate loads, `measure_condition` raises `RuntimeError` --
   the synthetic-tensor fallback was removed entirely. `environment.json`
   records the actual `input_source` used (dataset, path, split, index,
   transform) for every condition.

Verified through the real CLI (`m1_session_runner.py --single-condition`,
session 0, protocol-check path) for `resnet18`, `mobilenet_v3_small`, and
`efficientnet_b0` `fp32_eager`, plus `resnet18 fp32_ts` as a trained-weight
reference: all 4 ran to completion (exit 0, 24 windows.csv rows,
`condition_voided: false`, `thermal_flagged: false`), with `input_source`
confirming real CIFAR-10 from `/Users/shohan/green-ai-m1/data` in every
case -- no synthetic fallback triggered.

A one-off top-1 accuracy check (1000 CIFAR-10 test images, not a repo
file) confirmed the eager models are genuinely untrained: `resnet18
fp32_ts` (trained checkpoint) scored 0.9290; `resnet18`, `mobilenet_v3_small`,
and `efficientnet_b0` `fp32_eager` scored 0.1000, 0.1010, and 0.0840
respectively -- chance level for 10 classes, as expected under the
confirmed design (fp32_eager mirrors x86's seeded-random, timing-only
baseline; it is not meant to match fp32_ts's accuracy).

The v2 session-1 output (16 conditions attempted, 3 of them voided on
ModuleNotFoundError) is void and is kept, not used as data.
```

**AUTHOR/REVIEW NOTE:** the wording of note (c) above ("did not use ... no diagnostic check had
confirmed this either way") is superseded by the plain statement in 12.6: the voided v2 attempt's
completed conditions ran on the synthetic fallback input. The note text is kept verbatim as recorded.

Source: `docs/deviations/D-M1-v3-eager-weights-input-2026-11-20.md` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

## 12.3 Deviation note 3, full verbatim

```
# Deviation/interpretation notes: M1 registered analysis (recorded 2026-12-02)

Notes from running the registered H2 analysis on the M1 block (commit
4375dfb, "M1 registered analysis outputs (same scripts, M1 input)") and the
unregistered FP32 speed diagnostic that followed it (commit a66125d).

(1) `run_sensitivity_part2_m1.R` was not created. `run_sensitivity_part2.R`
depends on x86-only instrumentation that has no M1 equivalent: the
package-0/psys RAPL split (`pkg_gross`/`psys_gross` columns in
`condition_energy_specs.csv`) and the `thermal_pkg_throttle_count_delta`
counter used for the A11 throttle audit. M1 has a single powermetrics
`CPU Power` channel (no package/psys split) and a frequency+pressure-based
thermal guard (Amendment A13), not a throttle-count delta. A path-only copy
of this script would either crash on missing columns or require fabricating
data to run; neither was done. This has no effect on the primary H2 result:
the primary test, mixed-model cross-check, per-architecture slopes, D2r1,
D3r1 and the Table-4 ratios all come from `run_h2_primary.R` and
`run_sensitivity_part1.R`, both of which were run on M1 data unmodified.

(2) `condition_energy_m1.csv` required one documented, non-script fix.
`scripts/extract_condition_energy.py` reads condition names from each
session's `session_log.json` `order` list, not its `conditions` list. For
M1 session 1, `order` contains `efficientnet_b0_pruned50_bnrecal` (the
original attempt, which crashed before writing `summary.csv`), not
`efficientnet_b0_pruned50_bnrecal_rerun` (the successful rerun that
actually produced data). The extraction therefore silently omitted that
one row. It was added back as a single CSV row using the rerun's real,
already-committed `gross_j_per_image_mean` value (0.2984935928436105) --
not fabricated, not re-derived -- so that D3r1's
`efficientnet_b0_pruned50_bnrecal` pair and the corresponding Table-4 row
have the full n=6 across sessions instead of n=5. The script itself was
not changed.

(3) `mobilenet_v3_small_int8` is structurally absent from the M1 Table-4
output. This is the pre-registered exclusion (`mobilenet_v3_small` INT8 is
structurally missing under qnnpack on M1 -- see A13 and
`M1_STRUCTURAL_EXCLUSIONS` in `scripts/m1/m1_session_runner.py`), not an
extraction omission. x86's `condition_energy.csv` has 24 conditions/session
(144 rows); M1's has 23/session (138 base rows, 139 after fix (2) above).

(4) Unregistered diagnostic (a66125d + `backend_config_and_x86_profile.txt`
in this commit): the standard PyTorch 2.7.1 macOS arm64 wheel has
`USE_MKLDNN=OFF` (`torch.backends.mkldnn.is_available()` is `False`), so
every M1 FP32 convolution ran via `aten::_slow_conv2d_forward`, with
depthwise/grouped convolutions (MobileNetV3, EfficientNet) executed
per-channel through that unoptimized path -- consistent with the very high
call counts (120k-337k) seen in the profiler. x86's PyTorch 2.7.1 build has
`USE_MKLDNN=ON` and dispatches most (not all) convolutions through
`aten::mkldnn_convolution` (oneDNN) instead. This is the direct explanation
for M1's comparatively low FP32 throughput on MobileNetV3/EfficientNet (32.8
and 11.9 images/s respectively at 4 threads, vs. 183.3 for resnet18) and
contributes to the very low M1 INT8/FP32-TS energy ratio seen in Table 4
(0.0244 for `efficientnet_b0_int8`) -- the FP32-TS baseline those INT8
ratios are measured against is itself unusually slow on M1 for exactly this
reason. The registered session data (sessions 1-6, commits 32a757b through
8c6e194) and the registered analysis outputs (commit 4375dfb) are
unchanged; this is reported as interpretation of already-registered
numbers, not a correction to them.
```

Source: `docs/deviations/D-M1-analysis-notes-2026-12-02.md` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 12.4 Load-check result

Full output, verbatim (23/23 conditions load and run one forward pass successfully, under `v2`,
before the eager-weights/input-source bug in 12.2 was found — this check used a throwaway script
that added the repo root to `sys.path` itself, which is exactly why it passed while the real
session runner did not; see 12.2(a) above):

```
23 conditions to check

arch                 condition              engine     load   forward  error
----------------------------------------------------------------------------
resnet18             fp32_ts                none       OK     OK       
resnet18             fp32_eager             none       OK     OK       
resnet18             int8                   qnnpack    OK     OK       
resnet18             pruned30               qnnpack    OK     OK       
resnet18             pruned50               qnnpack    OK     OK       
resnet18             pruned70               qnnpack    OK     OK       
resnet18             pruned30_bnrecal       qnnpack    OK     OK       
resnet18             pruned50_bnrecal       qnnpack    OK     OK       
resnet18             pruned70_bnrecal       qnnpack    OK     OK       
mobilenet_v3_small   fp32_ts                qnnpack    OK     OK       
mobilenet_v3_small   fp32_eager             qnnpack    OK     OK       
mobilenet_v3_small   pruned30               qnnpack    OK     OK       
mobilenet_v3_small   pruned50               qnnpack    OK     OK       
mobilenet_v3_small   pruned70               qnnpack    OK     OK       
mobilenet_v3_small   pruned30_bnrecal       qnnpack    OK     OK       
efficientnet_b0      fp32_ts                qnnpack    OK     OK       
efficientnet_b0      fp32_eager             qnnpack    OK     OK       
efficientnet_b0      int8                   qnnpack    OK     OK       
efficientnet_b0      pruned30               qnnpack    OK     OK       
efficientnet_b0      pruned50               qnnpack    OK     OK       
efficientnet_b0      pruned70               qnnpack    OK     OK       
efficientnet_b0      pruned30_bnrecal       qnnpack    OK     OK       
efficientnet_b0      pruned50_bnrecal       qnnpack    OK     OK       

23/23 conditions OK
```

Source: `calibration/m1_loadcheck_2026-11-20/output.txt` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 12.5 Chronology

All times below are taken only from `git log` commit timestamps (repo `green-ai-energy-phase1`) and
`environment.json` `timestamp` fields (Unix epoch, converted to UTC). No time is invented or
estimated.

| Date/time (UTC unless noted) | Event | Commit |
|---|---|---|
| 2026-11-03 18:32:57 +0600 | M1 powermetrics wrapper + scoped sudoers installer added | `cb8ad12` |
| 2026-11-03 19:35:39 +0600 | M1 harness plan, powermetrics parser, timing verification tests added | `218170b` |
| 2026-11-04 12:39:17 +0600 | A13 registered (`docs/stage5_analysis_plan.md`); tag `m1-measurement-v1` created at this commit | `5e87d14` |
| 2026-11-04 (same date) | Per `scripts/m1/HANDOVER_TO_AGY_20261104.md` line 19, the "one protocol-check run" item from A13 was still `[ ]` unchecked as of this handover — no protocol-check artifact of that name exists in the repo. A13 itself specifies this run is "not deposited", so its absence from the repo is by design, not an omission. | — |
| 2026-11-20 (time not recorded for this attempt) | First session-1 launch attempt crashes at preflight: `NoQEngine` on INT8 checkpoint load (tag `m1-measurement-v1`). Left an empty `results/m1/session_1` directory on the Mac, renamed and kept as `results/m1/_aborted_session1_noqengine_2026-11-20` (0 files). | (pre-`2e645f8`) |
| 2026-11-20 21:09:01 +0600 | Fix for the NoQEngine crash; tag `m1-measurement-v2` created at this commit | `2e645f8` |
| 2026-11-20 21:47 (Mac local, gate file) – 22:30 (Mac local, `void_log.json` write) | Second session-1 launch attempt (`v2`) voids itself after 16 of 23 conditions on `ModuleNotFoundError: train_baseline` (all three `fp32_eager` conditions). Archived, not deleted, as `_void_session1_v2_2026-11-20/` (13 condition dirs with full artifacts, 3 with only raw crash artifacts) and `logs_v2_voided_2026-11-21/`. | (pre-`e7160a8`) |
| 2026-11-20 23:37:58 +0600 | Fix for the eager-weights/input-source bugs (12.2 above); tag `m1-measurement-v3` created at this commit | `e7160a8` |
| 2026-11-21T14:20:36.691723Z | Session 1 (seed 4001) first condition (`efficientnet_b0_pruned70`) `environment.json` timestamp — real launch, under `v3` | — |
| 2026-11-21 23:09:27 +0600 | Session 1 data committed: 23/23 conditions, 1 void with auto-rerun | `32a757b` |
| 2026-11-22T15:12:08.603156Z | Session 2 (seed 4002) first condition (`mobilenet_v3_small_pruned50`) `environment.json` timestamp | — |
| 2026-11-22 22:48:08 +0600 | Session 2 data committed: 23/23 conditions, 0 voids | `88fa7d7` |
| 2026-11-30T11:02:47.864664Z | Session 3 (seed 4003) first condition (`efficientnet_b0_fp32_ts`) `environment.json` timestamp | — |
| 2026-11-30 18:36:16 +0600 | Session 3 data committed: 23/23 conditions, 0 voids | `4042dcf` |
| 2026-12-02T08:38:23.759589Z | Session 4 (seed 4004) first condition (`resnet18_pruned70_bnrecal`) `environment.json` timestamp | — |
| 2026-12-02 16:30:14 +0600 | Session 4 data committed: 23/23 conditions, 0 voids | `f1085df` |
| 2026-12-02T11:02:36.820053Z | Session 5 (seed 4005) first condition (`efficientnet_b0_pruned50`) `environment.json` timestamp | — |
| 2026-12-02T12:31:47.182418Z | Session 6 (seed 4006) first condition (`mobilenet_v3_small_pruned30_bnrecal`) `environment.json` timestamp | — |
| 2026-12-02 19:57:07 +0600 | Session 6 data committed: 23/23 conditions, 0 voids | `a2c98e3` |
| 2026-12-02 19:59:12 +0600 | Session 5 data committed: 23/23 conditions, 0 voids | `8c6e194` |
| 2026-12-02 20:21:39 +0600 | M1 registered H2 analysis run (`run_h2_primary_m1.R`, `run_sensitivity_part1_m1.R`) and outputs committed | `4375dfb` |
| 2026-12-02 22:33:49 +0600 | Unregistered M1 FP32 speed diagnostic committed | `a66125d` |
| 2026-12-02 (commit) | M1 accuracy results committed (moved into canonical `results_m1_accuracy/` path) | `1951688` |
| 2026-12-02 22:58:21 +0600 | Voided/aborted M1 attempts archived into the repo | `c4351ad` |

Source: `git log` (repo `green-ai-energy-phase1`) and `results/m1/session_{1..6}/{session_log.json,
<first-condition>/environment.json}` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

**AUTHOR/REVIEW NOTE:** session 6's data commit (`a2c98e3`, 19:57:07) is timestamped two minutes
*before* session 5's data commit (`8c6e194`, 19:59:12), even though session 5's own
`environment.json` timestamp (11:02:36Z) is earlier than session 6's (12:31:47Z). This is because
session 5 was reviewed and committed to the repo *after* session 6 in the actual working sequence
(the researcher asked for session 6 to be launched and committed first, then went back for session
5's review). The collection order (5 before 6, by `environment.json` time) and the commit order (6
before 5) are genuinely different and both are reported here rather than reconciled.

---

## 12.6 Voided/aborted attempts: what happened and what's archived

Two M1 session-1 launch attempts preceded the real session 1 and never produced usable data:

1. **`v1` NoQEngine crash** (tag `m1-measurement-v1`): crashed during preflight checkpoint
   validation, before any measurement began. No condition ever started. Left an empty
   `results/m1/session_1` directory (no files), archived as
   `_aborted_session1_noqengine_2026-11-20/` — 0 bytes, confirmed empty by `du -sh` on the Mac.

2. **`v2` ModuleNotFoundError void** (tag `m1-measurement-v2`): voided itself after 16 of 23
   conditions when all three `fp32_eager` conditions failed identically on
   `ModuleNotFoundError: train_baseline` (12.2(a) above). 13 conditions completed with full
   artifacts before the session aborted.

**Stated plainly:** the read-only diagnosis of 2026-11-20 found that neither data path checked by
the pre-v3 code (`<repo>/data`, `/tmp/cifar10`) existed on the Mac, so the 13 conditions that
completed in the voided `v2` attempt ran on the synthetic fallback input (a seeded random tensor),
not real CIFAR-10. The pre-v3 code did not record `input_source`, so this follows from the path
diagnosis, not from a per-condition log field. The attempt is void and was never used as data; it
is kept in the repo archive for transparency only and is not included in any table in this file set.

Both attempts, plus their logs, are archived read-only from the Mac into
`archive/m1_void_attempts_2026-11.tar.gz` (1,228,800 bytes compressed; 17,682,836 bytes
uncompressed; 139 entries; 13 `raw_powermetrics.txt` files, confirming the 13-clean-conditions count
in 12.2(a) independently of the deviation note's own text).

Source: `archive/m1_void_attempts_2026-11.tar.gz` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65
