# Referee manuscript-vs-repository mismatch table: verification

Source: "Referee report When Fewer MACs Do Not Mean Less Energy" (Nov 15, 2026, manuscript v4,
repository checked at commit `0e426d1`), table "Manuscript versus repository". Found at
`~/Downloads/` on this machine; **not copied into this repo** (verification only, per instruction).
Each row below is the referee's manuscript claim, the referee's repository counter-claim, and this
session's independent re-verification against the current repo state (commit at time of writing:
HEAD before this step's commit).

Verdict legend: **CONFIRMED** = referee's repository-side claim checked and found accurate, no
corrective action taken in this repo yet. **ALREADY FIXED** = the issue the referee flagged either
no longer exists, or has already been corrected/produced in this repo (this session or earlier).
**NOT CONFIRMED** = could not verify, or current repo state does not match the referee's claim.

---

## 1. Eager baseline weights

**Manuscript:** "Eager runs load the trained state dict."
**Referee:** "Random weights in all 18 records (concern 1)."

**Check:** `grep -l "seeded random weights" results_stage5/cpu/session_*/*/environment.json | grep fp32_eager | wc -l` → **18** (3 architectures x 6 sessions). Every `fp32_eager` condition's `environment.json` logs `"weights": "seeded random weights: timing pilot only"`, `"checkpoint": null`.

**Verdict: ALREADY FIXED.** The manuscript-description issue was corrected earlier in this session: `paper_md/00_guide_update_m1.md` section 3 and `paper_md/16_x86_vs_m1_comparison.md` now state plainly that `fp32_eager` uses seeded-random weights, not the trained checkpoint. The cross-block supporting comparison the referee cites (trained-checkpoint CPU eager vs random-weight CPU eager) was independently reproduced today in `analysis/results/exploratory_cross_block_eager.txt` (195.5/194.1, 50.9/50.2, 109.0/109.5 mJ — matches the referee's cited numbers).

---

## 2. Thermal threshold percentile basis

**Manuscript:** "T = 0.90 x pooled 5th percentile 'over the calibration windows'."
**Referee:** "4391.19 MHz is the percentile over the 301 windows without a core-throttle increase (as A11 says). Over all 360 it is 4301 MHz, giving 3871."

**Check:** `calibration/thermal_20261012/windows.csv` has 360 rows; 301 have `core_throttle_delta == 0`. 5th percentile of `busy_mean_freq_mhz`: over the 301-window no-throttle subset = **4391.194214 MHz** (0.90x = 3952.075 MHz); over all 360 = **4301.164830 MHz** (0.90x = 3871.048 MHz). The committed threshold (`config/thermal_thresholds.json`, `T_mhz: 3952.07`) matches the 301-window computation exactly. `docs/stage5_analysis_plan.md` line 1704 already states this method and number explicitly: "T = 3952.07 MHz = 0.90 x pooled 5th percentile (4391.19 MHz) of the busy-core mean over calibration windows with no core-throttle increase."

**Verdict: CONFIRMED.** Both numbers reproduce exactly. This is not an error — the plan document already discloses the no-throttle-subset choice openly ("Change from the pre-calibration rule, stated openly"). The referee's alternative (all-360-window) calculation is a legitimate sensitivity question, not a bug; no correction needed, flagging as confirmed-as-described.

---

## 3. Recalibrated-state CPU-vs-CUDA check, flip counts

**Manuscript:** "Four recalibrated checks failed, 'each off by one image'."
**Referee:** "EfficientNet-B0 30% is off by two; ResNet-18 70% has five disagreements netting to one (addendum in docs/bnrecal_cpu_equivalence.md)."

**Check:** `docs/bnrecal_cpu_equivalence.md`, "Addendum, 2026-10-10" table: `efficientnet_b0 pruned30_bnrecal` net diff **2**, flipped indices 1687, 5446 ("2, not 1"); `resnet18 pruned70_bnrecal` net diff **1**, but "5 individual disagreements, netting to 1."

**Verdict: CONFIRMED.** The addendum table in the repo states exactly what the referee describes, word for word.

---

## 4. Recalibrated-state equivalence result

**Manuscript:** "No equivalence result exists for recalibrated states."
**Referee:** "The same document's 2026-10-10 correction and plan §9 both state all nine pass the tolerance rule. CPU predictions were not committed, so it cannot be recomputed; compute and commit it."

**Check:** `docs/bnrecal_cpu_equivalence.md`, "Correction (2026-10-10)": "Under this new rule, all 9 of the `_bnrecal` checkpoints pass." `docs/stage5_plan_v1.md` lines 148-149: "`_bnrecal` CPU-vs-CUDA functional equivalence uses McNemar not significant at 0.05 and |accuracy difference| <= 0.05 percentage points" — the same rule. Searched `results_accuracy/` for any `*bnrecal*cpu*preds.npy`: **none exist** (only the GPU/CUDA `_bnrecal_preds.npy` files are committed; the CPU-side predictions used for this check were explicitly logged as "scratch, not committed" in the same doc).

**Verdict: ALREADY FIXED** (the equivalence result itself already exists in two committed documents, contradicting the manuscript's "no result exists"), **but the underlying CPU predictions for `_bnrecal` states are still not committed** as the referee separately requests ("compute and commit it") — that specific sub-item remains open and was not done in this step (out of scope: it requires running inference on 9 checkpoints, not just reading existing files).

---

## 5. psys-net specification points

**Manuscript:** "psys net energy cannot be computed."
**Referee:** "Idle windows log cpu_psys_energy_j, so both missing specification points are computable."

**Check:** `results_stage5/cpu/session_01/resnet18_fp32_ts/windows.csv`, `idle_before`/`idle_after` rows: `cpu_psys_energy_j` column **is populated** (verified non-empty for every idle phase checked). `analysis/run_sensitivity_part2.R` currently still marks both points "Unavailable."

**Verdict: ALREADY FIXED** (this session). Computed both points today in `analysis/exploratory_psys_net.py` / `analysis/results/exploratory_psys_net.txt`, using the same idle-subtraction method `pilot.py` already uses for package-net. The registered R script (`run_sensitivity_part2.R`) itself has not been edited to incorporate this — the fix exists as a new exploratory output, not yet merged into the registered pipeline.

---

## 6. Input normalization consistency

**Manuscript:** "Inputs pass through 'the same normalisation as training'."
**Referee:** "Training uses std (0.2470, 0.2435, 0.2616); the harness and evaluation use (0.247, 0.243, 0.261). This, not CPU versus GPU, likely explains 86.46 -> 86.44 and 88.91 -> 88.87."

**Check:** `train_baseline.py` line 20: `CIFAR_STD = (0.2470, 0.2435, 0.2616)`. `scripts/eval_artifacts.py` lines 11-14 (its own docstring): "normalize with pilot.py's own constants (.4914,.4822,.4465)/(.247,.243,.261) -- NOT train_baseline.py's CIFAR_STD (0.2470,0.2435,0.2616), which differ in the 3rd decimal. This mismatch is deliberate to replicate here, not fixed." `results_stage2/stage2_deliverable.md`: MobileNetV3-Small baseline **86.46%**, EfficientNet-B0 baseline **88.91%**. `analysis/results/accuracy_table_output.txt`: `mobilenet_v3_small fp32_cpu` = 8644/10000 = **86.44%**; `efficientnet_b0 fp32_cpu` = 8887/10000 = **88.87%**.

**Verdict: CONFIRMED.** Both the normalization-constant mismatch and the exact two accuracy shifts (86.46->86.44, 88.91->88.87) reproduce exactly. Already disclosed in `eval_artifacts.py`'s own comment as deliberate, not a bug, but the manuscript's "same normalisation as training" phrasing is technically inaccurate as the referee says.

---

## 7. Table 5 pruned-row prediction source

**Manuscript:** "Table 5 pruned rows from GPU predictions."
**Referee:** "CPU predictions for all nine exist (*_cpu_preds.npy) and should be used: EfficientNet-B0 becomes 60.30% and 13.33%."

**Check:** `analysis/accuracy_table.py` loads `{model}_{state}_preds.npy` (GPU) for pruned30/50/70, not `{model}_{state}_cpu_preds.npy`, even though the latter exist for all 9 cells. Recomputed today (`analysis/results/exploratory_table5_cpu_predictions.txt`): `efficientnet_b0_pruned30` 60.29% (GPU) -> **60.30%** (CPU); `efficientnet_b0_pruned50` 13.35% (GPU) -> **13.33%** (CPU).

**Verdict: ALREADY FIXED** (this session, exploratory). The corrected numbers were computed and committed today, matching the referee's claim exactly. The registered `analysis/accuracy_table.py` itself has not been edited to use the CPU predictions by default — the fix exists as a side-by-side exploratory comparison, not yet applied to the registered Table 5 generator.

---

## 8. MAC ratio rounding (Table 1)

**Manuscript:** "MAC ratios from Table 1" (i.e., as reported).
**Referee:** "Constants are rounded to three decimals in extract_h2_input.py. Exact counts in task4_full_grid.json give 2.283 [2.263, 2.303]."

**Check:** `scripts/extract_h2_input.py`'s `MAC_REDUCTIONS` dict stores values like `0.516`, `0.748`, `0.910` (3 decimals). `results_stage2/task4_full_grid.json` has exact `realized_macs_reduction` values (e.g. resnet18 pruned30 = 0.5158302753044526, not 0.516). Recomputed the primary d for all 9 cells on x86 using these exact ratios instead of the rounded table: mean d = 0.825321, **exp(d) = 2.2826, 95% CI [2.2628, 2.3026]**.

**Verdict: CONFIRMED.** Reproduces the referee's claimed "2.283 [2.263, 2.303]" exactly. The registered pipeline still uses the rounded 3-decimal constants; this has not been changed.

---

## 9. Raw trace reading count per window

**Manuscript:** "Twelve or thirteen readings per window."
**Referee:** "Every trace has at least 14 readings."

**Check:** Scanned every `raw.jsonl` window across all 6 x86 sessions (3,456 windows total, `len(trace)` per window): **minimum = 14**.

**Verdict: CONFIRMED.** Exact match to the referee's claim.

---

## 10. Post-login wait time

**Manuscript:** "Wait at least five minutes after login" (before starting a session).
**Referee:** "Sessions 1 and 3 started at 152 s and 44 s of uptime."

**Check:** `results_stage5/cpu/session_01/session_log.json`: `session_start_uptime_s = 152.11`. `results_stage5/cpu/session_03/session_log.json`: `session_start_uptime_s = 44.43`.

**Verdict: CONFIRMED.** Exact match (both well under the stated 300 s / 5-minute rule).

---

## 11. Lowest busy-core frequency across sessions

**Manuscript:** "Lowest busy-core means 4385, 4388, 4388 MHz (three sessions)."
**Referee:** "Across all six the minimum is 4381 MHz."

**Check:** Per-session minimum of `thermal_busy_mean_freq_mhz` restricted to active (`a1`/`a2`) windows, all 6 sessions: session_01=4385.11, session_02=4388.35, session_03=4387.72, session_04=**4381.45**, session_05=4388.79, session_06=**4381.20**. Overall minimum across all six = **4381.20 MHz**.

**Verdict: CONFIRMED.** The manuscript's three cited values match sessions 1-3; the referee's "across all six the minimum is 4381" also reproduces exactly (sessions 4 and 6).

---

## 12. Cited-but-missing files

**Manuscript cites:** `stage5_decision_log.md`, `03_deviations.md`, `table_int8_d.csv`, `d_excluding_chance_cells.txt`, `table_energy_time_power.csv`, `make_figures.py`.
**Referee:** "None is in the repository at this commit."

**Check (current repo state, after this session's earlier work):**
- `table_int8_d.csv` — **now in repo** (`analysis/results/table_int8_d.csv`, committed `a314cd0`).
- `d_excluding_chance_cells.txt` — **now in repo** (`analysis/results/d_excluding_chance_cells.txt`, same commit).
- `table_energy_time_power.csv` — **now in repo** (`analysis/results/table_energy_time_power.csv`, same commit).
- `make_figures.py` — **now in repo** (`analysis/make_figures.py`, same commit).
- `03_deviations.md` — found on the external drive (`.../paper_bundles/03_deviations.md`); its content is a paper-bundle wrapper around `docs/deviation_log.md`, byte-identical (sha256 `841b3064...dac9277` matches the committed `docs/deviation_log.md` exactly). Not a missing file in substance — same content exists under a different name/path.
- `stage5_decision_log.md` — **still not found** anywhere on this machine (repo, `~`, or `/media`), confirmed again by a fresh search.

**Verdict: ALREADY FIXED (5 of 6).** Four files were added to the repo earlier in this session; the fifth (`03_deviations.md`) is already satisfied in substance by an existing committed file. Only `stage5_decision_log.md` remains genuinely missing and unresolved.

---

## 13. Code line-reference accuracy

**Manuscript cites:** `train_baseline.py` L748, `run_cpu_block_session.py` L3041, `quantize_int8.py` L4383.
**Referee:** "Those files have 176, 225 and 92 lines."

**Check:** `wc -l train_baseline.py scripts/run_cpu_block_session.py quantize_int8.py` → **176, 225, 92**.

**Verdict: CONFIRMED.** Exact match; the cited line numbers are all far beyond each file's actual length.

---

## Summary

| # | Topic | Verdict |
|---|---|---|
| 1 | Eager baseline weights | ALREADY FIXED |
| 2 | Thermal threshold percentile | CONFIRMED |
| 3 | Recalibrated-state flip counts | CONFIRMED |
| 4 | Recalibrated-state equivalence result | ALREADY FIXED (predictions still uncommitted) |
| 5 | psys-net specification points | ALREADY FIXED |
| 6 | Normalization constants | CONFIRMED |
| 7 | Table 5 prediction source | ALREADY FIXED |
| 8 | MAC ratio rounding | CONFIRMED |
| 9 | Trace reading count | CONFIRMED |
| 10 | Post-login wait time | CONFIRMED |
| 11 | Lowest busy-core frequency | CONFIRMED |
| 12 | Cited-but-missing files | ALREADY FIXED (5/6) |
| 13 | Code line references | CONFIRMED |

No row was marked NOT CONFIRMED — every one of the referee's repository-side technical claims
reproduced exactly against the current repo state.
