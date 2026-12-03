# 11. M1 design and protocol

Self-contained source file for the paper-writing assistant (Bohrium). All content below is copied
verbatim from the repo (`green-ai-energy-phase1`) at commit `6c578e677d1aca01c5319faf9a2d4be811bebb6a`
unless inside a section explicitly marked **AUTHOR/REVIEW NOTE**. Every table or verbatim block is
followed by a `Source:` line giving the exact repo path and commit. The M1 machine is referred to
throughout as "a borrowed MacBook Air M1" — no location or address is given anywhere in this file.

---

## 11.1 What the M1 block is

Quoted verbatim, Stage 5 analysis plan v1.0, section 1 (Scope):

```
| Block | Role | Status |
|---|---|---|
| x86-CPU (i5-13450HX) | **Single confirmatory block** | Not collected |
| M1-CPU (MacBook Air M1) | Registered replication: identical analysis, reported whether or not it replicates; never blocks Paper 1 | Not collected |
| x86-GPU (RTX 3050 Laptop) | Supplementary | Six sessions collected 2026-10-07 to 2026-10-09, before this plan; **not prospectively registered** |

No M1-GPU block. Comparisons are within block only; cross-block comparisons are descriptive.
```

Source: `docs/stage5_plan_v1.md` lines 10-17 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

Quoted verbatim, same document, section 3 (Measurement), the two sentences defining the M1 boundary
and session design:

```
- **Boundary:** x86-CPU = RAPL package-0 (psys logged, secondary). M1-CPU = `powermetrics` CPU
  power per `docs/m1_harness_design.md`. x86-GPU = NVML power-usage + RAPL package-0 (system),
  with GPU-only and CPU-package-only as secondary boundaries.
- **Conditions in every CPU-block session:** FP32-TorchScript (baseline), FP32-eager (for D2r1),
  INT8 (x86: fbgemm; M1: qnnpack), pruned30/50/70 zero-finetune, and their `_bnrecal` versions
  except the combinations excluded as known-collapsed in `scripts/run_cpu_block_session.py`
  (`BNRECAL_SKIP`). No FP16 on CPU. Harness settings and repetitions as implemented in
  `scripts/run_cpu_block_session.py` at the freeze commit.
- **Sessions:** six per block, fixed; no stopping rule; no session added or dropped based on
  results. Session is the replicate unit. Fresh boot per session; random condition order per
  session from seed **3000+N** (x86-CPU) and **4000+N** (M1-CPU). (x86-GPU used 1000+N.)
```

Source: `docs/stage5_plan_v1.md` lines 44-59 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

The full M1-CPU block registration, Amendment A13, quoted verbatim in full:

```
**A13 — M1-CPU block registration (2026-11-04). Registered before any M1-CPU primary session.**
- Energy boundary: powermetrics `CPU Power` (integer mW) is primary; GPU, ANE and Combined power are logged as secondary. Sample energy = power x printed elapsed. This is not RAPL package-0; cross-platform energy comparisons are descriptive only.
- Sampling: fixed wrapper (samplers cpu_power,thermal), requested 400 ms; measured mean interval 410.36 ms. One powermetrics run per condition; COUNT = ceil(expected_duration_s / 0.405) + 5; a condition starts only after the previous powermetrics process has exited.
- Timing: sample k covers [arrival_k - elapsed_k, arrival_k], arrival taken by a separate-process poller (os.stat every ~2 ms, incremental read); cross-process perf_counter offset 0.477 us. No offset correction (delta = 0). Edge test (calibration evidence, calibration/m1_edge_20261103): 20-ms poller lags the 2-ms poller by +12.7 ms mean; with the 2-ms poller the rise offset is +74.6 to +78.9 ms and the fall offset +9.0 to +11.4 ms, attributed to power ramp behaviour rather than clock offset. Only the console output of the clean run is archived (calibration/m1_edge_20261103); its raw per-sample files were not retained. All window boundaries lie after a 3 s settle. A sensitivity analysis shifting all window boundaries by +/-25 ms will be computed and reported with the results (pre-registered here; not yet computed). The marker-test -15 ms correction is withdrawn. A condition is void if any sample overlapping a measurement window lacks a live arrival.
- Conditions: 23 per session. MobileNetV3-Small INT8 is structurally missing under qnnpack; the three collapsed BN-recalibration states are skipped (collapse confirmed on M1 in m1_preflight). INT8 uses qnnpack, set explicitly and logged. M1 INT8 results are descriptive only and outside the confirmatory family; deployability is judged against M1's own FP32 (99% rule).
- Order: seed 4000 + N; condition list built base states then BN-recal states, as on x86.
- Session controls: fresh boot; session start within 30 min of boot; each condition starts within 180 min of boot; FileVault requires the operator's brother to restart and log in before each session. AC is checked before and after each condition and at the start of each phase's 3 s settle; no pmset call within 2.5 s of a window start; no subprocess inside any window. Blocked processes: AnyDesk, OneDrive, remoting_host, screensharingd. caffeinate is started by the harness. Clean git tree at the pinned commit; checkpoint sha256 re-checked per condition; memory and swap counters logged.
- Thermal guard: metric = mean of CPU 4-7 frequency per sample, averaged over the window. T = 2881.11 MHz = 0.90 x pooled 5th percentile (3201.23 MHz) of the reference set (n = 528: two continuous 15-min ResNet-18 FP32-TorchScript runs, 180 windows each, and 168 active windows of a 45-min session-like duty cycle alternating ResNet-18 INT8 and FP32-TorchScript). Excluded: the two continuous 15-min ResNet-18 INT8 runs, which showed significant frequency decline (-31.3 and -38.1 MHz/min) while thermal pressure read "Nominal" on every sample. Deviation from A11, stated openly: M1 exposes no throttle counter and the pressure field gave no signal, so the exclusion is based on the measured trend, decided before any M1 confirmatory data. Rule: only warm active windows (a1, a2, repeat > 0) are evaluated; a window is flagged if its mean is below T or any overlapping sample is not "Nominal"; a condition with any flagged window is void; void and rerun as on x86. Calibration: calibration/m1_thermal_20261104 (lid open, laptop stand, charger connected, air conditioner off, room temperature not measured). Limitations: reference windows define T, so their passing is not independent validation; calibration ran at night with an unmeasured room temperature.
- Remaining before the first M1 session: measurement loop implemented and tested; one protocol-check run under the session runner's exact arguments (guard-validation data only, not deposited, not analysed); a git tag at the commit used for the sessions.
- Disclosed overheads inside the measurement: the poller process and the powermetrics process. Full deviation table: scripts/m1/MEASUREMENT_LOOP_DESIGN.md section 2.
```

Source: `docs/stage5_analysis_plan.md` lines 1734-1743 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

**AUTHOR/REVIEW NOTE:** "the operator's brother" in the Session controls bullet above refers to the
person who physically operates the borrowed MacBook Air M1 (restarts it, logs in, quits background
apps) between sessions, since the researcher could not do this remotely. No name or location is
given here or anywhere else in this file.

---

## 11.2 Hardware and software, verified from `environment.json`

One complete `environment.json` from the registered sessions, quoted verbatim:

```json
{
  "platform": "macOS-26.6.2-arm64-arm-64bit",
  "machine": "arm64",
  "processor": "arm",
  "python": "3.12.16 (main, Oct 26 2026, 13:59:40) [Clang 23.1.3 ]",
  "arch": "resnet18",
  "condition": "fp32_ts",
  "quantized_engine": null,
  "threads": 4,
  "timestamp": 1795271427.789131,
  "settle_s": 3.0,
  "window_s": 5.0,
  "repeats": 6,
  "weights": "checkpoint",
  "weights_sha256": null,
  "input_source": {
    "dataset": "CIFAR-10",
    "path": "/Users/shohan/green-ai-m1/data",
    "split": "test",
    "index": 0,
    "transform": "ToTensor"
  }
}
```

Source: `results/m1/session_1/resnet18_fp32_ts/environment.json` @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

This confirms: macOS 26.6.2, arm64, Python 3.12.16, 4 threads. For `torch`/`torchvision` version and
backend configuration (torch 2.7.1, torchvision 0.22.1, `USE_MKLDNN=OFF`, qnnpack available), see
`calibration/m1_fp32_diagnostic_20261202/backend_config_and_x86_profile.txt`, quoted in full in file
15 of this set (`15_m1_accuracy_and_diagnostic.md`).

---

## 11.3 Instrument: powermetrics via the root wrapper

The wrapper script that the harness invokes under a scoped `sudo` NOPASSWD rule, quoted verbatim:

```bash
#!/bin/bash
# Installed to /usr/local/sbin/gai_powermetrics.sh, root:wheel, mode 0755.
# Fixed-path, fixed-argument-shape wrapper so sudoers can grant NOPASSWD on
# exactly this script without matching a shell-glob or free-form argument
# list (same reasoning as scripts/setup_governor_sudoers.sh on the x86 side).
#
# Samplers are hard-coded, not passed in: cpu_power,thermal. Confirmed on
# this Mac via `man powermetrics` (section 27-340 lists "cpu_power" and
# "thermal" samplers by name; "gpu_power" is NOT a real sampler name here --
# GPU power is reported as part of the cpu_power sampler on this platform).
# thermal was also confirmed by a manual run on this Mac on 2026-11-03
# ("Thermal pressure / Current pressure level: Nominal"); an earlier run
# with cpu_power alone printed CPU, GPU, ANE and Combined Power.
set -euo pipefail
umask 022
PATH=/usr/bin:/bin:/usr/sbin:/sbin
export LC_ALL=C

SAMPLERS="cpu_power,thermal"
OUTDIR="/var/gai-powermetrics"
POWERMETRICS="/usr/bin/powermetrics"
```
(remainder of the script performs argument validation on `INTERVAL_MS` [100-5000], `COUNT`
[1-20000], and `TAG` [`^[A-Za-z0-9_-]{1,64}$`], a 4-hour total-duration cap, and output-directory
ownership/mode checks, before invoking `powermetrics --samplers "$SAMPLERS" -i "$INTERVAL_MS" -n "$COUNT" -o "$OUTFILE"`.)

Source: `scripts/m1/gai_powermetrics.sh` @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

The COUNT sizing formula, quoted verbatim with its docstring:

```python
def compute_powermetrics_count(expected_duration_s: float) -> int:
    """Amendment A13 formula: COUNT = ceil(expected_duration_s / 0.405) + 5.

    0.405 is slightly below measured mean actual sample interval of 410.36 ms.
    """
    if expected_duration_s <= 0.0:
        return 5
    return math.ceil(expected_duration_s / 0.405) + 5
```

Source: `scripts/m1/m1_condition_runner.py` lines 73-80 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

**P2 out-of-process poller, live vs. post-mortem arrivals, and the cross-process `perf_counter`
assumption** — the exact code comment, quoted verbatim:

```python
    for w in phase_windows:
        w_start = w.start_t
        w_end = w.end_t
        for a in arrivals:
            # Note: arrival_perf (poller child) and start_t/end_t (parent) use
            # perf_counter from different processes. On macOS (mach_absolute_time),
            # the epoch is shared; validated in calibration/m1_edge_20261103
            # (cross-process offset: 0.477 µs). Not portable to Linux.
            arr_t = float(a['arrival_perf'])
            dur_s = float(a['elapsed_ms']) / 1000.0
            sample_start = arr_t - dur_s
            sample_end = arr_t

            # Check overlap
            if max(sample_start, w_start) < min(sample_end, w_end):
                if not a.get('is_live', True):
                    raise RuntimeError(
                        f"Condition voided: sample {a.get('sample_k')} overlapping window "
```

Source: `scripts/m1/m1_condition_runner.py` lines 180-199 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

"Poller" here means the standalone out-of-process P2 poller: it polls the powermetrics output file
via `os.stat`/incremental read every ~2 ms, records each sample's arrival in its own process (hence
the cross-process `perf_counter` assumption above), and marks a sample `is_live=True` if it was
observed while the measurement window was still open, or `False` if it was only recovered by a final
post-mortem read after the window closed. A sample with `is_live=False` overlapping a measurement
window voids the condition (see the `RuntimeError` above and 11.4).

---

## 11.4 Windows, thermal rule, void rules, 23 conditions, seeds, boot guard, blocked processes

**Phase structure and repeats** — quoted verbatim (defaults) and verbatim (per-phase loop):

```python
    repeats: int = 6,
    settle_s: float = 3.0,
    window_s: float = 5.0,
...
                for phase in ['idle_before', 'a1', 'a2', 'idle_after']:
```

Source: `scripts/m1/m1_condition_runner.py` lines 239-241, 442 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

So each condition is 6 repeats x 4 phases (`idle_before`, `a1`, `a2`, `idle_after`), each phase
preceded by a 3 s settle and comprising a 5 s measurement window. Only `a1`/`a2` with `repeat > 0`
(i.e. not the cold first repeat) are evaluated for thermal flagging (A13, section 11.1 above).

**Thermal threshold file**, quoted verbatim in full:

```json
{
  "T_mhz": 2881.11,
  "rule_version": "m1-v1",
  "source": "calibration/m1_thermal_calibration_20261104",
  "metric": "pcore_mean_freq_mhz",
  "flag_rule": "window_mean_below_T"
}
```

Source: `config/thermal_thresholds_m1.json` @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

**Void rule, >2 voids aborts the session** — quoted verbatim, the exact condition:

```python
            if void_count > 2:
```

Source: `scripts/m1/m1_session_runner.py` line 291 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

(Full context, same file, lines 285-299: a crashed or thermal-flagged condition is logged to
`void_log.json`, `void_count` is incremented, and if `void_count > 2` — i.e. on the third void — the
session raises `RuntimeError(f"Session {session_n} voided: more than 2 voided conditions ({void_count}).")`
and stops immediately, before attempting any further conditions. A condition that is not the third
void is instead scheduled into a rerun pass.)

**23 conditions and why** — the structural exclusion and the skip set, quoted verbatim:

```python
BNRECAL_SKIP = {
    ('mobilenet_v3_small', 'pruned50'),
    ('mobilenet_v3_small', 'pruned70'),
    ('efficientnet_b0', 'pruned70'),
}

M1_STRUCTURAL_EXCLUSIONS = {
    ('mobilenet_v3_small', 'int8'),
}
```

Source: `scripts/m1/m1_session_runner.py` lines 56-65 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

`mobilenet_v3_small` INT8 is structurally excluded because it fails to load under qnnpack on M1 (see
the verbatim error in `15_m1_accuracy_and_diagnostic.md`: `ops.quantized.add` is unsupported for that
architecture's skip-connection pattern under qnnpack). The three `BNRECAL_SKIP` pairs are states
confirmed collapsed (BN-recalibration produces a degenerate/near-chance model) in `m1_preflight`, so
they are never run. Per-architecture condition counts: resnet18 = 9 (fp32_ts, fp32_eager, int8,
pruned30/50/70, pruned30/50/70_bnrecal), mobilenet_v3_small = 6 (no int8, only pruned30_bnrecal),
efficientnet_b0 = 8 (no pruned70_bnrecal). Total 9+6+8 = 23.

**Seed**, quoted verbatim:

```python
CONDITION_SEED_BASE = 4000
...
    rng = random.Random(CONDITION_SEED_BASE + session_n)
```

Source: `scripts/m1/m1_session_runner.py` lines 53, 103 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

So sessions 1-6 use seeds 4001-4006 respectively.

**30-minute fresh-boot guard**, quoted verbatim (defaults, applied at session start and per
condition):

```python
    max_session_uptime_s: float = 1800.0,
    max_condition_uptime_s: float = 10800.0,
```

Source: `scripts/m1/m1_session_runner.py` lines 155-156 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

1800.0 s = 30 minutes (session-start guard); 10800.0 s = 180 minutes (per-condition guard, matching
A13's "each condition starts within 180 min of boot").

**Blocked processes**, quoted verbatim:

```python
BLOCKED_PROCESS_NAMES = ('AnyDesk', 'OneDrive', 'remoting_host', 'screensharingd')
```

Source: `scripts/m1/m1_condition_runner.py` line 53 @ 6c578e677d1aca01c5319faf9a2d4be811bebb6a

---

## 11.5 Code versions: tags and what changed

```
m1-measurement-v1
  commit 5e87d149bfb1b309bba696b86060250535e22f5e
  date: 2026-11-04 12:39:17 +0600
  Fix expected_duration_s sizing padding and document cross-process perf_counter assumption
  - Remove redundant +5.0s padding from expected_duration_s in measure_condition (buffer already in compute_powermetrics_count)
  - Add comment in verify_live_arrivals_coverage explaining cross-process perf_counter shared-epoch assumption on macOS validated in calibration/m1_edge_20261103 (0.477 us offset)

m1-measurement-v2
  commit 2e645f8dd5f0522d2bfc17fe347c9c2f41401015
  date: 2026-11-20 21:09:01 +0600
  Fix M1 session preflight crash on INT8 checkpoint load (NoQEngine)
  preflight_m1_checkpoints() called torch.jit.load on INT8 TorchScript
  checkpoints without first setting torch.backends.quantized.engine, which
  m1_condition_runner.py and thermal_calibration.py already do before any
  real INT8 inference. Without it, deserializing the quantized conv layer's
  packed weights fails immediately with "Didn't find engine for operation
  quantized::conv2d_prepack NoQEngine" -- this is what crashed the session 1
  launch attempt on the Mac today, before any measurement started.

m1-measurement-v3
  commit e7160a80540a1ccecae06618509d82a73deb8251
  date: 2026-11-20 23:37:58 +0600
  v3: eager mirrors x86 (seeded random weights), repo root on sys.path, no silent input fallback
```

Source: `git show -s --format=... m1-measurement-v1`, `m1-measurement-v2`, `m1-measurement-v3`
@ 6c578e677d1aca01c5319faf9a2d4be811bebb6a (tag annotations and commit messages, repo
`green-ai-energy-phase1`)

All six registered sessions (seeds 4001-4006) were collected under **v3** (`e7160a8`). v1 and v2 each
preceded a launch attempt that failed before any measurement data was collected under that version;
see `12_m1_deviations_and_chronology.md` for the full chronology and the two voided/aborted attempts.
