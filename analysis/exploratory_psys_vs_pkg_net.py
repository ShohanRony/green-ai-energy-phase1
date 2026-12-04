#!/usr/bin/env python3
"""EXPLORATORY (not registered): psys-net vs package-net, same states and baselines.

The two new psys-net specification points (exploratory_psys_net.py) are each a mean over 6
per-session log ratios (log(psys_net[state]/psys_net[baseline]), one value per session, then
averaged) -- the same "merge by session, then mean" convention
analysis/run_sensitivity_part2.R's spec_defs loop uses for every other specification point
(package-0 and psys gross, package-0 net). Not a single pooled ratio across repeats.

This puts the two psys-net points next to the already-committed package-net values
(analysis/results/condition_energy_specs.csv's pkg_net column) for the same 12 target states and
the same two baselines (fp32_ts, fp32_eager), and flags any state where the sign of log_r differs
between package-net and psys-net.

Usage: python3 analysis/exploratory_psys_vs_pkg_net.py <repo_root>
"""
import sys
import csv
import math
import statistics
from pathlib import Path

R = Path(sys.argv[1])
SESSIONS_DIR = R / "results_stage5/cpu"
SPECS_CSV = R / "analysis/results/condition_energy_specs.csv"

MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
PRUNED_STATES = ["pruned30", "pruned50", "pruned70"]


def load_windows_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_psys_net(rows):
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
                above_psys = float(row["cpu_psys_energy_j"]) - idle_psys_power * float(row["duration_s"])
                imgs = int(row["batches"]) * key[2]
                per.append(above_psys / imgs)
            repeat_vals.append(statistics.mean(per))
    if not repeat_vals:
        return None
    return statistics.mean(repeat_vals)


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
        psys_net[(sid, cdir.name)] = compute_psys_net(load_windows_csv(wpath))

pkg_net = {}
for row in csv.DictReader(open(SPECS_CSV)):
    pkg_net[(int(row["session"]), row["condition"])] = float(row["pkg_net"])

sess_ids = list(range(1, 7))
target_states = []
for m in MODELS:
    for s in PRUNED_STATES:
        target_states.append(f"{m}_{s}")
    target_states.append(f"{m}_int8")

print("EXPLORATORY (not registered): psys-net vs package-net, same states and baselines")
print("Both log_r values are per-session means (log ratio computed per session, then averaged")
print("over 6 sessions) -- same convention as every other point in run_sensitivity_part2.R.")
print()
print(f'{"state":30s} {"base":12s} {"pkg_net log_r":15s} {"psys_net log_r":15s} {"sign match":10s}')

sign_mismatches = []
for st in target_states:
    arch = next(m for m in MODELS if st.startswith(m))
    for base, label in ((f"{arch}_fp32_ts", "fp32_ts"), (f"{arch}_fp32_eager", "fp32_eager")):
        pkg_log_r = statistics.mean(math.log(pkg_net[(s, st)] / pkg_net[(s, base)]) for s in sess_ids)
        psys_log_r = statistics.mean(math.log(psys_net[(s, st)] / psys_net[(s, base)]) for s in sess_ids)
        match = "yes" if (pkg_log_r > 0) == (psys_log_r > 0) else "NO <<<"
        if match == "NO <<<":
            sign_mismatches.append((st, label, pkg_log_r, psys_log_r))
        print(f"{st:30s} {label:12s} {pkg_log_r:15.6f} {psys_log_r:15.6f} {match:10s}")

print()
if sign_mismatches:
    print("States where package-net and psys-net log_r signs differ:")
    for st, label, pkg_log_r, psys_log_r in sign_mismatches:
        print(f"  {st} vs {label}: pkg_net={pkg_log_r:.6f}  psys_net={psys_log_r:.6f}")
else:
    print("No state/baseline combination has a sign difference between package-net and psys-net.")
