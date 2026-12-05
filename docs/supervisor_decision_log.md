# Supervisor decision log — Stage 5 (x86-CPU confirmatory block)

Purpose: record every methodological decision with its reason and evidence, so the paper's
Methods and Limitations sections can be written from facts, not memory. Append-only. Neutral
wording. Commit hashes refer to `ShohanRony/green-ai-energy-phase1`, branch `master`.

Status at time of writing (2026-10-13): plan frozen (tag `stage5-a7-frozen-20261012`);
x86-CPU sessions 1–3 of 6 complete and valid; sessions 4–6 pending.

---

## 1. Study in one paragraph

Question (RQ2/H2): do MAC reductions from structured pruning overstate the energy reduction on a
laptop CPU? For each of 9 cells (ResNet-18, MobileNetV3-Small, EfficientNet-B0 × pruned 30/50/70),
d = log(energy ratio) − log(MAC ratio) against the FP32-TorchScript baseline. Energy = gross J/image,
batch 1, 32×32 (CIFAR-10), RAPL package-0, Intel i5-13450HX. Replicate unit = session (fresh boot).
Primary test: one-sided one-sample t-test on 6 session means of d (df = 5), H1: mean d > 0. Headline:
exp(mean d) with 95% CI. Non-rejection is reported as inconclusive. If any cell is missing:
`d ~ 0 + cell + (1|session) + (1|session:model)` (decided in advance).

## 2. Plan consolidation (A10)

| Decision | Reason | Evidence |
|---|---|---|
| Single authoritative plan `docs/stage5_plan_v1.md` (sha256 ace75a6b…7434) | 20+ overlapping amendments (A1–A9, A7r1–r9, A8–A8r2) made the current rule set hard to determine | A10 entry, `docs/stage5_analysis_plan.md`; commits 4a701f6, 7fb61d0 |
| First plan draft rejected and rewritten | Draft had wrong accuracy rule, empty decision rules, wrong supersession table | — |
| x86-CPU is the only confirmatory block | Fully controlled; registered before data | Plan §1 |
| M1-CPU = registered replication; never delays Paper 1 | Remote hardware, uncertain timing | Plan §1 |
| x86-GPU = supplementary, not prospectively registered | Collected before registration; FP32-eager baseline | Plan §1, §10 |
| RQ1b (CodeCarbon estimation mode) → Paper 2 | Separate study; would double scope and blur H2 | A10; supersession table |
| RQ3 (platform × state interaction) secondary | M1 data timing uncertain | A10 |
| Deferred: series R, A5 fine-tune, A6 224×224, P8 | Scope control | Plan §1 |
| Session-mean t-test as primary | Simulation: correct type I error; heterogeneity across architectures costs power, not type I error; pseudo-replication (54 values as independent) inflates type I error | Simulation script `analysis/sessmean_sim.py` (to be committed; see §8) |
| Accuracy: deployable = ≥99% of own FP32 (strict 99.9%), Wilson CI, McNemar | Researcher's established rule | Plan §9 |
| Python always from `measurement_env` | System Python silently skipped 2 GPU tests (63 vs 65) | D28 |

## 3. CPU governor (D29)

- Finding: the governor returns to `powersave` within ~3 min of every boot. A boot-time service
  set `performance` and ran, but was overridden later. Not caused by power-profiles-daemon (its EPP
  write fails with EBUSY under `performance` and leaves the governor unchanged) or Ubuntu
  ondemand.service (not installed). Root cause not identified; search stopped (no value for the
  paper; each test cost a reboot).
- Control: governor set by hand before each session; `pilot.py` refuses any condition unless all 16
  CPUs read `performance`; runner checks at session start. Boot service removed.
- Prior data: 6 of 380 logged environment.json files recorded `powersave`, all Stage 2
  `pilot_proof_*` runs, none used in Stage 5.
- One early thermal calibration attempt ran under `powersave`; excluded.

## 4. Thermal guard (A11)

| Decision | Reason | Evidence |
|---|---|---|
| Package-throttle counter logged only, never used for flagging | Counter was 43,078 under normal use; would flag nearly every window | pre-calibration probe |
| Busy-core metric: per sample (0.4 s) mean of the 4 highest P-core frequencies; window mean | 4 inference threads on 12 P-core CPUs: ~8 idle at 800 MHz, so the all-core mean measured idleness (smoke test: min 800 MHz every window, mean jumping 2118–2543 MHz) | A11; commit c80aee0 |
| Only active windows (a1, a2) evaluated; idle windows logged, never flagged | Idle CPU runs far below a load-calibrated T; would void every condition | commit 6ba0f3d |
| T = 0.90 × pooled 5th percentile of busy-core mean over non-throttled calibration windows = 3952.07 MHz (p5 = 4391.19) | Formula fixed before calibration | `calibration/thermal_20261012` (57d0396); recomputed independently from pushed data: identical |
| Calibration conditions | 360 × 5 s windows; ResNet-18 FP32-TS and INT8, 15 min each, continuous batch-1 32×32, 4 threads, P-cores, governor/profile performance, AC, room 28.8 °C | environment.json |
| Core-throttle increase removed as a flag criterion (frequency-only flag) | 59/360 windows had core throttling (58 INT8, up to 97–98 °C) but busy-core mean fell at most to 4201.6 MHz (~4.5%), none below T; the count rule would void ~83% of conditions. Changed on calibration evidence, before any confirmatory data, stated openly in A11 | A11; commit 34cdd9d |
| Registered sensitivity analysis | Re-run primary H2 excluding warm repeats in which either active window had a package-throttle increase; report throttle share per cell; never changes the H2 verdict | A11 |
| Protocol check (session-runner arguments, ResNet-18 INT8) | 10 warm active windows, 0 throttled, 0 flagged, max 79 °C, 194 s/condition | A11 |

Code defects found in review before any session (all fixed, none affected confirmatory data):
runner read flags from a file pilot.py never writes (`summary.json`) with errors suppressed, so a
thermal void could never trigger; silent P-core fallback; suppressed sysfs read errors; cwd-dependent
threshold path; missing temperature written as 0; missing `T_mhz` silently treated as 0. Commits
dd82be5, 6ba0f3d (dd82be5's message documents that ddee237 also contained unannounced thermal code).

## 5. Runner defects found before/at session start

| ID | Defect | Consequence if missed | Fix |
|---|---|---|---|
| D30 | Runner passed no `--sizes/--batches`; pilot.py ran 4 sizes × 5 batches = 20 configs per condition | ~20× longer sessions; heat from large configs before measured windows | `--sizes 32 --batches 1` (b9f0b5a) |
| D31 (post-freeze) | 30-min fresh-boot check ran per condition | Every condition after ~30 min voided | Check once at session start (≤30 min); pilot gets `--max-uptime-min 180` (55110ea) |
| D32 (post-freeze) | `{arch}_fp32.pt` was a state_dict, not TorchScript; runner passed no `--arch` (default resnet18) | EfficientNet/MobileNet fp32_ts crashed (session 1 attempt 1 voided); ResNet fp32_ts silently ran eager | `{arch}_fp32_ts.pt` exported by `torch.jit.trace` on 1×3×32×32 in eval mode (same method as pruned checkpoints in `materialize_checkpoints.py`; output max abs diff 0); `--arch` always passed; preflight refuses to start unless every non-eager checkpoint loads as TorchScript (e1a1868) |

Voided data kept at `results_stage5/cpu/voided/session_01_attempt1`; excluded from all analyses.

## 6. Freeze and deposit

- A11 committed; freeze checklist (`docs/a7_freeze_checklist.md`) all PASS; annotated tag
  `stage5-a7-frozen-20261012` → commit 70f84f0, pushed to GitHub 2026-10-12, before any session.
- Archive `stage5_frozen.zip` (git archive of the tag), sha256
  99769bc1a0a7e0cd0ba4c8d92cb6019983fb697aec5c992a27e7d678389d362e.
- Zenodo deposit: STATUS UNKNOWN at time of writing. Record DOI and publish date here when known.
  If published after session 1, state so; the GitHub tag push is the pre-data timestamp.
- Post-freeze changes: D31, D32 only (implementation corrections; no analysis rule changed).

## 7. Confirmatory sessions (x86-CPU)

Procedure per session: reboot; wait ≥5 min after login (D29 reset window); set governor; start
within 30 min of boot; laptop untouched ~80 min. Runner checks uptime, governor, checkpoints, AC.
After each session: integrity check (no energy values inspected — "looked-at" rule until all six
sessions are complete), then commit and push.

| Session | Seed | Conditions | Voids | Flags / throttle | Min busy freq | Max pkg temp | Start uptime | Code | Data commit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3001 | 24/24 | 0 | 0 / 0 | 4385 MHz | 89 °C | 152 s | e1a1868 | 178f8e8 |
| 2 | 3002 | 24/24 | 0 | 0 / 0 | 4388 MHz | 87 °C | 475 s | 178f8e8 | 9cd96a8 |
| 3 | 3003 | 24/24 | 0 | 0 / 0 | 4388 MHz | 87 °C | 44 s | 9cd96a8 | 8ce9384 |

Session 3 note: started 44 s after boot (inside the D29 reset window). Data valid: pilot.py checks
the governor before every condition and the reset does not undo itself; condition 2 (~4 min after
boot) and all later conditions passed, so no reset occurred during condition 1.
Session 3 first condition timestamp: 2026-10-13T06:47:24Z.

## 8. Open items

1. Sessions 4–6 (seeds 3004–3006).
2. Zenodo DOI (see §6).
3. Commit `analysis/sessmean_sim.py` (simulation supporting the choice of test).
4. After session 6: primary H2 test; throttle sensitivity analysis; D2r1 TOST (TorchScript vs eager);
   specification curve; accuracy (deployability) table.
5. P1 wall-meter test with BENETECH GM86 (RQ1a; offset-vs-scale regression D1r1).
6. M1 replication (registered; does not block Paper 1).
7. Unresolved references (Iyer 2026, Santos 2026) — verify before citing.
8. Proposal §3/§5/§7 corrections; AI-assistance disclosure sentence in Methods.
9. `docs/incidents/` is git-ignored; check whether it should be in the record.

## 9. Methods-section checklist (what to report, where the evidence is)

- Hardware/OS/kernel, governor, platform profile, AC, thermal sensor → session environment.json
- Pre-registration: plan hash, tag, push date, deposit → §2, §6
- Thermal guard: metric, T, calibration, rule change and its reason → A11, §4
- All deviations D29–D32 with consequences → `docs/deviation_log.md`
- Voided attempt and why → §5
- Session dates and order randomisation (seed 3000+N) → session_log.json
- Test, completeness rule, headline, inconclusive wording → Plan §4
- Sensitivity analyses → A11, Plan §8

## 10. Final review flags (2026-10-13)

- Missing registered data-extraction script from session folders to d (see handover, priority 1).
  Must be written and registered before energy values are inspected.
- Plain pruned models are mostly non-deployable (e.g. ResNet-18 pruned50 17.6%, MobileNetV3-Small
  pruned50/70 10.0%, CUDA-evaluated; `results_accuracy/summary.csv`). Not a protocol issue; Methods and
  Discussion must state that H2 concerns the MAC–energy relationship, with accuracy reported alongside.
- Verified in review: torch 2.7.1+cu118 in all logged Stage 2/4b/5 environments; FP32 CPU vs CUDA
  predictions differ on 0/1/2 of 10,000 images (ResNet/MobileNet/EfficientNet); `_bnrecal` CPU vs CUDA
  differences ≤ 5 images (docs/bnrecal_cpu_equivalence.md).

## 11. External audit (2026-10-14) — triage

Accepted (presentation/reporting only, no protocol change):
- Paper appendix: chronology table mapping A10, A11, D29–D32, calibration, freeze tag and each
  session start (git commit times + environment.json timestamp_utc; not file mtimes).
- Discussion must address that gross energy includes a static package floor that by itself pushes
  d above 0; the registered net-of-idle sensitivity (Plan §3, spec curve §8) is the answer; report
  gross and net side by side.
- State package-0 boundary scope (excludes off-package DRAM); psys is a registered spec-curve axis.
- Report thermal-flag and throttle counts per condition (all zero so far).
- Minor: R lockfile (renv) or exact package list; document the PyTorch extra index URL.
Rejected as factually wrong for this repo:
- "Fine-tuned arms are measured under the same protocol" — _ft checkpoints are not in Stage 5
  sessions (P8 deferred). Do not claim this in the paper.
- "BN-recalibrated controls recover accuracy" — mostly not (e.g. MobileNetV3-Small 10.0%).
- "Tag name implies A8–A11 came after the freeze" — the tag points to the A11 commit (70f84f0);
  only D31, D32 are post-tag and both are disclosed.
- RAPL wraparound and AC-path concerns: already handled (pilot.py uses max_energy_range_uj and a
  generic Mains-type AC check; ACAD is hardcoded only in the Stage 4 watchdog).
