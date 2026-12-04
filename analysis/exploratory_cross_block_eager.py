#!/usr/bin/env python3
"""EXPLORATORY (not registered): cross-block FP32-eager comparison.

Compares two different x86 FP32-eager measurements that both already exist in the repo:
  - GPU-block style (trained checkpoint, weights="checkpoint"):
    results_stage4b/main_session{1..6}/<arch>_fp32_cpu/summary.csv
  - CPU-block style (seed-2026 random weights, weights="seeded random weights: timing pilot only"):
    results_stage5/cpu/session_0{1..6}/<arch>_fp32_eager/summary.csv
Both exist for all three architectures (verified below by checking each file's
environment.json "weights" field before using it -- not assumed from naming alone).
No new measurement is taken; this only reads existing summary.csv / environment.json files.

Usage: python3 analysis/exploratory_cross_block_eager.py <repo_root>
"""
import sys
import csv
import json
import math
import statistics as st
from pathlib import Path

R = Path(sys.argv[1])
MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
T_CRIT_DF5 = 2.5705818366147395


def mean_ci(vals):
    m = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals))
    return m, m - T_CRIT_DF5 * se, m + T_CRIT_DF5 * se


def read_gross_j(path):
    with open(path, newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    return float(row["gross_j_per_image_mean"])


def read_weights_field(env_path):
    with open(env_path, encoding="utf-8") as f:
        return json.load(f).get("weights")


print("EXPLORATORY (not registered): cross-block FP32-eager comparison (existing data only)")
print()

trained_dirs = [R / f"results_stage4b/main_session{i}" for i in range(1, 7)]
random_dirs = [R / f"results_stage5/cpu/session_{i:02d}" for i in range(1, 7)]

all_present = True
for model in MODELS:
    for d in trained_dirs:
        p = d / f"{model}_fp32_cpu"
        if not (p / "summary.csv").is_file() or not (p / "environment.json").is_file():
            print(f"MISSING: {p} -- trained-checkpoint CPU eager data incomplete for {model}")
            all_present = False
    for d in random_dirs:
        p = d / f"{model}_fp32_eager"
        if not (p / "summary.csv").is_file() or not (p / "environment.json").is_file():
            print(f"MISSING: {p} -- random-weight CPU eager data incomplete for {model}")
            all_present = False

if not all_present:
    print()
    print("STOP: not both styles exist for every architecture. No comparison computed.")
    sys.exit(1)

print("Both styles exist for all three architectures. Verifying each file's own")
print("environment.json 'weights' field before using it (not assuming from directory naming):")
print()

for model in MODELS:
    for d in trained_dirs:
        p = d / f"{model}_fp32_cpu"
        w = read_weights_field(p / "environment.json")
        if w != "checkpoint":
            print(f"  UNEXPECTED weights field at {p}: {w!r} (expected 'checkpoint')")
    for d in random_dirs:
        p = d / f"{model}_fp32_eager"
        w = read_weights_field(p / "environment.json")
        if w != "seeded random weights: timing pilot only":
            print(f"  UNEXPECTED weights field at {p}: {w!r} (expected 'seeded random weights: timing pilot only')")

print("All weights fields confirmed as expected (see above for any exceptions).")
print()

print(f'{"model":20s} {"trained_mJ_mean":>16s} {"trained_sd":>11s} {"random_mJ_mean":>16s} {"random_sd":>11s} {"diff_%":>8s}')
for model in MODELS:
    trained_vals = [read_gross_j(d / f"{model}_fp32_cpu" / "summary.csv") * 1000.0 for d in trained_dirs]
    random_vals = [read_gross_j(d / f"{model}_fp32_eager" / "summary.csv") * 1000.0 for d in random_dirs]
    t_mean, t_lo, t_hi = mean_ci(trained_vals)
    r_mean, r_lo, r_hi = mean_ci(random_vals)
    t_sd = st.stdev(trained_vals)
    r_sd = st.stdev(random_vals)
    diff_pct = (t_mean - r_mean) / r_mean * 100.0
    print(f'{model:20s} {t_mean:16.4f} {t_sd:11.4f} {r_mean:16.4f} {r_sd:11.4f} {diff_pct:8.2f}')
    print(f'  trained 95% CI [{t_lo:.4f}, {t_hi:.4f}] mJ   random 95% CI [{r_lo:.4f}, {r_hi:.4f}] mJ')

print()
print("Context (from the external referee report, not re-derived here): claimed trained-vs-random")
print("values are 195.5 vs 194.1 (resnet18), 50.9 vs 50.2 (mobilenet_v3_small), 109.0 vs 109.5 (efficientnet_b0) mJ,")
print("'within 1.5% of the random-weight runs for all three architectures'. Compare against the computed values above.")
