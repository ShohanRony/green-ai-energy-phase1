#!/usr/bin/env python3
"""EXPLORATORY (not registered): primary d recomputed with net-of-idle energy.

net_j_per_image = gross_j_per_image_mean - idle_power_w * time_per_image
  idle_power_w     = idle_j_mean / window_s on x86 (pilot.py), or idle_power_w_mean directly
                     on M1 (m1_pipeline.py) -- same quantity, different column name per platform.
  time_per_image   = 1 / images_per_s_mean
All source columns are read directly from each condition's own summary.csv -- the same file
the registered primary analysis uses. On x86, idle_j_mean is "idle power x (planned) window
duration", recorded per condition per session by pilot.py's summarize() (idlepower * key[3],
mean of idle_before/idle_after); window_s is that planned duration (key[3]). This reproduces
the harness's own above_idle_fraction_mean column exactly: net = gross * above_idle_fraction_mean
(verified below as a reproduction check), computed here from the idle/window/images columns
directly per the task's literal "gross minus idle power x time" wording rather than taken as
a shortcut.

d_net = log(net_E_pruned / net_E_baseline) - log(mac_ratio), session-mean t (df=5), same
aggregation convention as the registered primary H2 analysis. Reports all 9 cells and the
5 functional (non-chance-level) cells separately.

Usage: python3 analysis/exploratory_net_of_idle_d.py <repo_root> <x86|m1>
"""
import sys
import csv
import math
import statistics as st
from pathlib import Path

R = Path(sys.argv[1])
PLATFORM = sys.argv[2]
if PLATFORM not in ("x86", "m1"):
    raise SystemExit("platform must be 'x86' or 'm1'")

MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
STATES = ["pruned30", "pruned50", "pruned70"]
CHANCE_CELLS = {
    ("resnet18", "pruned70"),
    ("mobilenet_v3_small", "pruned50"),
    ("mobilenet_v3_small", "pruned70"),
    ("efficientnet_b0", "pruned70"),
}

MAC_REDUCTIONS = {
    "resnet18": {"pruned30": 0.516, "pruned50": 0.748, "pruned70": 0.910},
    "mobilenet_v3_small": {"pruned30": 0.467, "pruned50": 0.691, "pruned70": 0.868},
    "efficientnet_b0": {"pruned30": 0.484, "pruned50": 0.712, "pruned70": 0.881},
}
T_CRIT_DF5 = 2.5705818366147395


def mac_ratio(model, state):
    return 1.0 - MAC_REDUCTIONS[model][state]


if PLATFORM == "x86":
    sess_dirs = [(i, R / f"results_stage5/cpu/session_{i:02d}") for i in range(1, 7)]
else:
    sess_dirs = [(i, R / f"results/m1/session_{i}") for i in range(1, 7)]


def cond_dir(sdir, cond):
    d = sdir / cond
    if not (d / "summary.csv").is_file():
        d = sdir / f"{cond}_rerun"
    return d


def net_energy_j(sdir, cond):
    d = cond_dir(sdir, cond)
    with open(d / "summary.csv", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    gross = float(row["gross_j_per_image_mean"])
    # x86 (pilot.py) records idle_j_mean (idle power x window_s) + window_s; M1 (m1_pipeline.py)
    # records idle_power_w_mean directly. Same quantity, different column name per platform.
    if "idle_power_w_mean" in row:
        idle_power_w = float(row["idle_power_w_mean"])
    else:
        idle_power_w = float(row["idle_j_mean"]) / float(row["window_s"])
    time_per_image = 1.0 / float(row["images_per_s_mean"])
    idle_j_per_image = idle_power_w * time_per_image
    net = gross - idle_j_per_image
    # reproduction check vs the harness's own above_idle_fraction_mean column
    reported_net = gross * float(row["above_idle_fraction_mean"])
    return net, gross, reported_net


def mean_ci(vals):
    m = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals))
    return m, m - T_CRIT_DF5 * se, m + T_CRIT_DF5 * se


print("EXPLORATORY (not registered): primary d recomputed with net-of-idle energy")
print(f"Platform: {PLATFORM}")
print("idle_power_w = idle_j_mean/window_s (x86) or idle_power_w_mean (M1); time_per_image = 1/images_per_s_mean;")
print("net_j_per_image = gross_j_per_image_mean - idle_power_w * time_per_image")
print("(all source columns read from each condition's own summary.csv)")
print()

flagged = []
max_rel_diff_vs_reported = 0.0
all_cell_session_d = {}  # (model, state) -> list of d per session

for sid, sdir in sess_dirs:
    for model in MODELS:
        net_base, gross_base, rep_base = net_energy_j(sdir, f"{model}_fp32_ts")
        max_rel_diff_vs_reported = max(max_rel_diff_vs_reported, abs(net_base - rep_base) / rep_base if rep_base else 0)
        for state in STATES:
            net_cell, gross_cell, rep_cell = net_energy_j(sdir, f"{model}_{state}")
            max_rel_diff_vs_reported = max(max_rel_diff_vs_reported, abs(net_cell - rep_cell) / rep_cell if rep_cell else 0)
            if net_cell <= 0 or net_base <= 0:
                flagged.append((sid, model, state, net_cell, net_base))
                continue
            d = math.log(net_cell / net_base) - math.log(mac_ratio(model, state))
            all_cell_session_d.setdefault((model, state), {})[sid] = d

print(f"Reproduction check: max relative difference between my net_j_per_image and")
print(f"gross_j_per_image_mean * above_idle_fraction_mean (the harness's own net-of-idle fraction):")
print(f"  {max_rel_diff_vs_reported:.3e}")
print()

if flagged:
    print("Flagged cells (net energy <= 0, excluded):")
    for sid, model, state, nc, nb in flagged:
        print(f"  session {sid} {model}_{state}: net_cell={nc:.6f} J, net_base={nb:.6f} J")
else:
    print("Flagged cells (net energy <= 0): none")
print()

sess_ids = list(range(1, 7))


def session_means(cell_filter):
    cells = [c for c in all_cell_session_d if cell_filter(c)]
    out = []
    for sid in sess_ids:
        vals = [all_cell_session_d[c][sid] for c in cells if sid in all_cell_session_d[c]]
        if vals:
            out.append(st.mean(vals))
    return out


m, lo, hi = mean_ci(session_means(lambda c: True))
print(f"d_net, ALL 9 cells (session means, n={len(session_means(lambda c: True))}): mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp={math.exp(m):.6f}")

func_filter = lambda c: c not in CHANCE_CELLS
sm_func = session_means(func_filter)
m, lo, hi = mean_ci(sm_func)
print(f"d_net, functional cells only (dropping {sorted(CHANCE_CELLS)}) (session means, n={len(sm_func)}): mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp={math.exp(m):.6f}")
