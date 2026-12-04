# E1 operator checklist (one session, this laptop)

Exploratory (`docs/exploratory_E1_plan.md`), same hardware, harness, and operating
preconditions as the registered Stage 5 x86-CPU block. Every step below cites where it comes
from so this stays traceable back to the Stage 5 procedure it reuses, not a new invented one.

## 0. Before you start

- Confirm no uncommitted changes you care about losing: `git status`. (Not a hard gate here,
  but good practice before a multi-hour run.)
- Confirm `docs/exploratory_E1_plan.md` is at the frozen commit/tag
  (`e1-plan-frozen-20261205` as of this checklist) — do not run a session against an
  unfrozen plan.

## 1. Fresh boot

- **Reboot the laptop.** Stage 5 requires a fresh boot per session (`docs/stage5_plan_v1.md`,
  "3 fresh-boot sessions" convention, mirrored by E1's own section 2: "3 fresh-boot
  sessions"). Session order is also session-scoped (E1 seed `5000 + session_number`,
  `docs/exploratory_E1_plan.md` section 4), which only has a clean interpretation if the
  session starts from a known, consistent boot state.
- **Start the session within 30 minutes of boot.** Enforced automatically: both
  `run_session()` and `run_e1_session()` in `scripts/run_cpu_block_session.py` raise
  `RuntimeError` if `get_system_uptime() > 30*60` before anything else runs. You do not need
  to time this by hand, but don't dawdle — if the guard fires, reboot again and restart from
  this step.

## 2. Close other applications

- Close browsers, chat apps, and anything else that does background CPU work. This is **not**
  a registered, harness-enforced rule the way the checks below are (no file in this repo
  checks "is Chrome closed") — it's ordinary good practice for a CPU energy measurement, and
  is not cited to a specific document because no such document makes it a formal gate. What
  *is* formally enforced is `docs/phase1-execution-plan.md`'s pre-flight checklist item 13,
  "No concurrent GPU jobs during any measurement run" — checked automatically by
  `pilot.py`'s concurrent-GPU guard (`flag_implausible_power`/the GPU-process check in
  `pilot.py`, same code Stage 5 uses unmodified).

## 3. AC power

- **Plug in the charger and confirm AC is online** before starting. Enforced automatically:
  `check_ac_power()` in `pilot.py` (D25) — raises if no `Mains`-type supply is found, or if
  found but not online. `run_cpu_block_session.py`'s session runners call this both before
  the session starts and after every single condition (so an AC loss mid-session is caught
  immediately, not just at the start).
- If AC is lost mid-session, the runner raises `RuntimeError('AC power lost mid-session --
  aborting session.')` — see "abort" below.

## 4. CPU governor → performance

- **Set the governor to `performance` on all cores**, the same way Stage 5 does:
  ```
  sudo /usr/local/sbin/set_cpu_governor.sh performance
  ```
  (the scoped, NOPASSWD-sudo wrapper installed by `scripts/setup_governor_sudoers.sh` — run
  that installer once if it hasn't been run on this machine; see its own docstring for why a
  fixed-path wrapper is used instead of granting sudo on `tee`/`echo` directly.)
- This is enforced automatically, twice over: `run_cpu_block_session.py`'s session runners
  call `check_governor()` (from `pilot.py`) once before the session starts, and `pilot.py`
  itself calls `check_governor()` again inside every single condition's own invocation
  (`pilot.py` main(), alongside `check_platform_profile()` and `check_ac_power()`). If the
  governor isn't `performance` on every core, you get:
  ```
  RuntimeError: CPU governor is not 'performance' on all cores. Found: ...
  Fix: echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  ```
  Re-run the wrapper and retry.
- **ACPI platform power profile** is also checked automatically per condition
  (`check_platform_profile()` in `pilot.py`, pre-flight checklist item 14) — must read
  `performance` at `/sys/firmware/acpi/platform_profile`. Fix the same way the error message
  states if it fires: `echo performance | sudo tee /sys/firmware/acpi/platform_profile`.

## 5. Uptime wait

- There is no separate "wait N minutes after login" step for E1/Stage 5 beyond the 30-minute
  session-start window in step 1 — the registered uptime guard in
  `scripts/run_cpu_block_session.py` is the only uptime rule the harness enforces
  (`uptime_s > 30*60` at session start). Do not confuse this with the older Stage 4b
  overnight procedure (`docs/overnight-instructions-2026-10-07.md`), which used a different,
  now-superseded uptime convention; Stage 5 and E1 share the 30-minute rule above only.

## 6. Exact run command

From the repo root, with `measurement_env` active:
```
measurement_env/bin/python scripts/run_cpu_block_session.py \
    --block e1 --session N --out-base results_e1/session_0N
```
(replace `N` with 1, 2, or 3). This:
- Loads exactly the 25 conditions in `docs/exploratory_E1_plan.md` section 2
  (`E1_CONDITIONS` in `scripts/run_cpu_block_session.py`).
- Orders them with `e1_session_order(N)` (seed `5000 + N`, same `session_order()`-style
  shuffle function Stage 5 uses, different seed family — plan section 4).
- Runs each condition through `pilot.py` with the plan's exact size/threads/checkpoint.
- Writes to `results_e1/session_0N/<condition_name>/` — never `results_stage5/`
  (`run_e1_session()` asserts this at the top of the function).
- Applies the same thermal-flag threshold Stage 5 uses, unchanged:
  `T_mhz = 3952.07` (`config/thermal_thresholds.json`, calibration source
  `docs/stage5_analysis_plan.md` line 1704 — see plan section 4).
- Applies the same void/rerun rule as Stage 5: a flagged or crashed condition is voided and
  rerun once at the end of the session; **more than 2 voided conditions voids the whole
  session** (`docs/stage5_analysis_plan.md`'s rerun-mechanics section, implemented
  identically in `run_e1_session()`).

To preview the plan without running anything (no RAPL, no harness, no files written):
```
measurement_env/bin/python scripts/run_cpu_block_session.py \
    --block e1 --session N --out-base results_e1/session_0N --dry-run
```

## 7. On abort

- **A single condition crashes or is thermally flagged:** handled automatically — it's voided
  and re-run once at the end of the session. No operator action needed unless it fails again
  on rerun (then it stays voided and is listed in `void_log.json`; no further retry, same as
  Stage 5).
- **More than 2 voided conditions in one session:** the whole session aborts
  (`RuntimeError: Session voided: more than 2 voided conditions`). Per Stage 5's own rule,
  this means something about the session itself, not just isolated conditions, is unreliable.
  **Reboot and restart the whole session from step 1**, same session number — the rerun seed
  convention identifies which *planned* session is being executed, not which attempt, so
  re-running session N after a full-session void still uses seed `5000 + N`.
- **AC power is lost mid-session:** the runner raises immediately after the condition in
  progress finishes (or crashes). Reconnect AC, then restart the whole session from step 1 on
  a fresh boot — do not resume mid-session (E1, like Stage 5, has no `--resume` path in
  `run_e1_session()`).
- **Governor or platform-profile check fails mid-run:** this will surface as a `pilot.py`
  failure for that specific condition (crash → voided → rerun). If it keeps failing, something
  reset the governor/profile outside the harness; re-apply step 4 and restart the session.

## 8. After the session: committing the data

- Confirm `results_e1/session_0N/session_log.json` and `void_log.json` were written (the
  runner writes both at the end of a successful session).
- `git add results_e1/session_0N/` — commit message should name the session number and
  nothing else (one commit per session keeps the history readable), e.g.:
  ```
  git commit -m "Add E1 session N raw data"
  ```
- **Do not** edit `docs/exploratory_E1_plan.md` to reflect anything learned from the data —
  per the plan's own section 8 ("Post-hoc labeling"), anything not already in the frozen plan
  is labelled post-hoc if it's added after data exist.
- Push once all 3 sessions are committed, so a partial/broken intermediate state isn't the
  one sitting on `origin/master` for longer than necessary.
