#!/usr/bin/env python3
"""EXPLORATORY (not registered): computes the two psys-net specification-curve points.

Plan v1 section 8 pre-registers an 8-point specification curve (instrument {package-0, psys} x
runtime {fp32_ts, fp32_eager} x quantity {gross, net}). analysis/run_sensitivity_part2.R marks
(psys, fp32_ts, net) and (psys, fp32_eager, net) "Unavailable -- no psys-specific idle quantity
or net column exists in windows.csv." An external referee report ("Referee report When Fewer
MACs Do Not Mean Less Energy", found at ~/Downloads, not in this repo) disputes this: idle
windows DO log cpu_psys_energy_j, so psys net is computable with the same idle-subtraction
method pilot.py already uses for package net (above_idle_j), substituting the psys column.

This script is labeled EXPLORATORY per this task's default rule, even though it fills a
pre-registered specification-curve slot with the registered method -- it was not previously
computed under that name, so it is not "reproducing a registered number".

Method (mirrors pilot.py summarize(), scripts/repeat_level_energy.py's compute_condition_value,
substituting cpu_psys_energy_j for energy_j / above_idle_j):
  idlepower_psys (per repeat) = mean(cpu_psys_energy_j/duration_s over idle_before, idle_after)
  above_idle_psys_j (per active phase) = cpu_psys_energy_j - idlepower_psys * duration_s
  per-image value = above_idle_psys_j / (batches * batch), mean of a1/a2, cold repeat discarded,
  condition value = mean over warm repeats (identical rules to repeat_level_energy.py).

Usage: python3 analysis/exploratory_psys_net.py <repo_root>
"""
import sys
import csv
import math
import statistics
from pathlib import Path

R = Path(sys.argv[1])
SESSIONS_DIR = R / "results_stage5/cpu"

MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
PRUNED_STATES = ["pruned30", "pruned50", "pruned70"]


def load_windows_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_psys_net(rows):
    """Condition-level mean psys-net energy per image over warm repeats."""
    if not rows:
        return None
    keys = sorted(
        {(r.get("device", ""), int(r.get("size", 0)), int(r.get("batch", 1)), float(r.get("requested_s", 0.0))) for r in rows}
    )
    repeat_vals = []
    for key in keys:
        group = [
            r for r in rows
            if (r.get("device", ""), int(r.get("size", 0)), int(r.get("batch", 1)), float(r.get("requested_s", 0.0))) == key
        ]
        ids = sorted({int(r["repeat"]) for r in group})
        if not ids:
            continue
        cold_rep = ids[0] if len(ids) > 1 else None
        for rep in ids:
            d = {r["phase"]: r for r in group if int(r["repeat"]) == rep}
            if set(d.keys()) != {"idle_before", "a1", "a2", "idle_after"}:
                continue
            if rep == cold_rep:
                continue
            idle_psys_power = statistics.mean(
                float(d[p]["cpu_psys_energy_j"]) / float(d[p]["duration_s"]) for p in ("idle_before", "idle_after")
            )
            per = []
            for p in ("a1", "a2"):
                row = d[p]
                gross_psys = float(row["cpu_psys_energy_j"])
                above_psys = gross_psys - idle_psys_power * float(row["duration_s"])
                imgs = int(row["batches"]) * key[2]
                if imgs <= 0:
                    raise ValueError(f"Zero images processed in phase {p}, repeat {rep}")
                per.append(above_psys / imgs)
            repeat_vals.append(statistics.mean(per))
    if not repeat_vals:
        return None
    return statistics.mean(repeat_vals)


print("EXPLORATORY (not registered): psys-net specification-curve points")
print("Fills Plan v1 section 8's (psys, fp32_ts, net) and (psys, fp32_eager, net), previously")
print("marked 'Unavailable' in analysis/run_sensitivity_part2.R, using the same idle-subtraction")
print("method already used for package net (above_idle_j), applied to cpu_psys_energy_j, which")
print("IS logged for idle_before/idle_after phases in every windows.csv.")
print()

# psys_net per (session, condition)
psys_net = {}
for sdir in sorted(SESSIONS_DIR.glob("session_*")):
    if not sdir.is_dir():
        continue
    sid = int(sdir.name.split("_")[-1].lstrip("0") or "0")
    for cdir in sorted(sdir.iterdir()):
        if not cdir.is_dir():
            continue
        wpath = cdir / "windows.csv"
        if not wpath.is_file():
            continue
        wrows = load_windows_csv(wpath)
        val = compute_psys_net(wrows)
        psys_net[(sid, cdir.name)] = val

sess_ids = list(range(1, 7))
target_states = []
for m in MODELS:
    for s in PRUNED_STATES:
        target_states.append(f"{m}_{s}")
    target_states.append(f"{m}_int8")

print(f'{"state":30s} {"(psys, fp32_ts, net) log_r":28s} {"(psys, fp32_eager, net) log_r":30s}')
rows_out = []
for st in target_states:
    arch = next(m for m in MODELS if st.startswith(m))
    base_ts = f"{arch}_fp32_ts"
    base_eager = f"{arch}_fp32_eager"
    log_r_ts = [math.log(psys_net[(s, st)] / psys_net[(s, base_ts)]) for s in sess_ids]
    log_r_eager = [math.log(psys_net[(s, st)] / psys_net[(s, base_eager)]) for s in sess_ids]
    m_ts = statistics.mean(log_r_ts)
    m_eager = statistics.mean(log_r_eager)
    rows_out.append((st, m_ts, m_eager))
    print(f"{st:30s} {m_ts:28.6f} {m_eager:30.6f}")

print()
print("(each value is the mean over 6 sessions of log(psys_net[state] / psys_net[baseline]);")
print(" matches the per-point log_r convention in analysis/run_sensitivity_part2.R's spec_defs loop)")
