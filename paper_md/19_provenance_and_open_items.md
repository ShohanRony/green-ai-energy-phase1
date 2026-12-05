# 19. Provenance and open items

Labels: this file is a provenance/housekeeping record, not an analysis result; nothing in it is
EXPLORATORY or REGISTERED output. Facts below are drawn from committed repo files (cited) and,
where noted, from this session's own direct observation of machine/test state, which is not a
numeric analysis result and is not written to a committed `analysis/results/*` file.

---

## 19.1 Recovered files

- **`analysis/sessmean_sim.py`**: recovered from a local folder outside the repo (mtime
  2026-10-13 19:25:12 +0600, sha256
  `68d1ffec22c9631cdc044cdf39c1f305f63918819112e4961eda10e59cc0f489`), first committed
  2026-12-04; **not part of** tag `stage5-a7-frozen-20261012`. It simulates the session-mean-t
  estimator under several null and non-null scenarios and is the basis for the registered
  design's "detects the effect about 45% of the time" power statement (`docs/stage5_plan_v1.md`
  section 4).

  Source: `docs/provenance_recovered_files.md`

- **`docs/supervisor_decision_log.md`** (cited in the manuscript as `stage5_decision_log.md`):
  **now committed**, as of commit `0df0465` (mtime 2026-10-14 12:08:32 +0600, sha256
  `1461da71281d8403639f7ba32ddd9750cf32edf335b35247dfc9b015d818f9da`); recovered from a local
  folder, provenance recorded in `docs/provenance_recovered_files.md`. Its section 7 session
  table lists Stage 5 x86-CPU sessions 1-3 only (status as written 2026-10-13); the file itself
  was last modified 2026-10-14 12:08 +0600, after session 6 ended (2026-10-13 22:28 UTC), but
  its session table was not updated to include sessions 4-6.

  Source: `docs/supervisor_decision_log.md`, `docs/provenance_recovered_files.md`

---

## 19.2 Tests

`tests/` (run via `measurement_env/bin/python -m unittest discover -s tests`, or equivalently
`python -c "import unittest; ..."` as used throughout this session). This is not a committed
numeric result — pass/fail counts depend on live machine state (specifically, whether the CPU
governor is locked to `performance` on every core), not on repo content, so there is no
committed results file to cite a count from.

As last observed during this session's review of the full suite (before the CPU governor was
subsequently set to `performance` for the E1 measurement sessions): **119 tests run, 109
passed, 3 failures, 7 errors, 0 skipped.** All 10 failures/errors were caused by the same
underlying condition — the CPU governor not reading `performance` on every core at that moment
— each raising `pilot.py`'s own `check_governor()` error:
```
RuntimeError: CPU governor is not 'performance' on all cores. Found: ...
Fix: echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```
Affected tests (all in `tests/test_run_cpu_block_session.py`): `test_missing_thermal_flag_column_raises`,
`test_more_than_two_voids_aborts_session`, `test_runner_raises_on_active_warm_row_with_empty_thermal_flag`,
`test_full_session_calls_runner_once_per_condition`, `test_nothing_written_outside_tempdir`,
`test_session_log_written_to_tempdir`, `test_skip_ac_check_flag_bypasses_the_guard`,
`test_flagged_cold_window_only_is_not_voided`, `test_flagged_warm_condition_is_voided_and_rerun_at_end`,
`test_runner_ignores_low_frequency_idle_row`. None of these are a defect in the test logic or
the harness code under test — they are the harness correctly refusing to proceed when its own
precondition (governor locked to `performance`) is not met on the machine running the tests.
Re-run on 2026-12-05 05:11 UTC, governor confirmed `performance` on all cores
(`/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` reads `performance`): **119 tests run,
119 passed, 0 failures, 0 errors, 0 skipped.**

---

## 19.3 Tags and commits

| tag | commit |
|---|---|
| `backup-pre-history-rewrite-20261010` | `3421250a88c4eb707d16395ef6dd3bc3781f4a5d` |
| `stage4b-registered` | `34c0f74314d913d17701567ba7120cbbd9edf120` |
| `stage5-a7-frozen-20261012` | `70f84f04b8d0b9769f65374ea2c6765df11f4abd` |
| `m1-measurement-v1` | `5e87d149bfb1b309bba696b86060250535e22f5e` |
| `m1-measurement-v2` | `2e645f8dd5f0522d2bfc17fe347c9c2f41401015` |
| `m1-measurement-v3` | `e7160a80540a1ccecae06618509d82a73deb8251` |
| `e1-plan-frozen-20261205` | `20a879c37bdc616a69bbdd2900461d66452e5996` |

E1 session data commits: `cfbfeb8` (session 1), `f763647` (session 2), `87c2582` (session 3).
E1 analysis commit: `155b4d67f13d3213d57d6bcd8b5caaae196da208`.

Source: `git tag -l` / `git rev-parse <tag>^{commit}` against this repository.

---

## 19.4 Wall meter: NOT run

`docs/p1_wall_meter_protocol.md` is headed "P1 wall-meter protocol (draft — not executed, no
hardware acquired)." The manuscript's `[P1 WALL-METER PENDING]` placeholder has not been
resolved by any work in this repository and must **not** be removed by anything in files
17-19 — `paper_md/00_guide_update_m1.md` already states this explicitly: "`[P1 WALL-METER
PENDING]` stays pending — nothing in this update touches the wall-meter check; do not remove or
resolve that placeholder." **OPEN ITEM**, unchanged by Steps 1-3.

Source: `docs/p1_wall_meter_protocol.md`, `paper_md/00_guide_update_m1.md`

---

## 19.5 Zenodo: new version pending

The existing Zenodo deposit (DOI `10.5281/zenodo.23357783`) archives only the frozen-plan tag
`stage5-a7-frozen-20261012` (commit `70f84f0`) — the plan text, deposited 2026-10-16, after data
collection (2026-10-13 to 14) but before confirmatory analysis (`docs/deviation_log.md` D34).
"The commit the paper is built on, with the data and all analysis runners, exists only on
GitHub" — the repository commit actually containing the Stage 5 data and every analysis script
used in this project (now also Steps 1-3's exploratory and E1 work) has never been deposited.
**OPEN ITEM**: a new Zenodo version/deposit covering the current commit (including
`results_stage5/`, `results_e1/`, and `analysis/`) is still pending.

Source: `docs/deviation_log.md` (D34), `docs/paper_must_include.md`
