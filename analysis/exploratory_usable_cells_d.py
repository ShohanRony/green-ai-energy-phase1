#!/usr/bin/env python3
"""EXPLORATORY (not registered): d restricted to the 2 usable (truly functional) cells.

An external referee report ("Referee report When Fewer MACs Do Not Mean Less Energy", found
at ~/Downloads, not in this repo) notes that of the 9 zero-finetune pruned cells, only
resnet18_pruned30 (64.8% top-1) and efficientnet_b0_pruned30 (60.3% top-1) retain real function;
the other 7 (including the 3 cells at 13-18% used in the "above-chance" d, see
exploratory_functional_cells_curvature.py) are degraded far enough that "functional" is a
stretch. This computes d for just those 2 usable cells: each cell's own d, and the 2-cell
session mean, with 95% CI (t, df=5), from the same h2_input.csv / h2_input_m1.csv the
registered primary analysis reads.

Usage: python3 analysis/exploratory_usable_cells_d.py <repo_root> <x86|m1>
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

path = R / ("analysis/results/h2_input.csv" if PLATFORM == "x86" else "analysis/results/h2_input_m1.csv")
T_CRIT_DF5 = 2.5705818366147395

USABLE_CELLS = {("resnet18", "pruned30"), ("efficientnet_b0", "pruned30")}


def mean_ci(vals):
    m = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals))
    return m, m - T_CRIT_DF5 * se, m + T_CRIT_DF5 * se


rows = list(csv.DictReader(open(path)))
by_cell = {c: {} for c in USABLE_CELLS}
session_pair_means = {}
for r in rows:
    key = (r["model"], r["state"])
    if key in USABLE_CELLS:
        s = r["session"]
        d = float(r["log_ratio"]) - float(r["log_mac"])
        by_cell[key][s] = d
        session_pair_means.setdefault(s, []).append(d)

print("EXPLORATORY (not registered): d restricted to the 2 usable cells (resnet18_pruned30, efficientnet_b0_pruned30)")
print(f"Platform: {PLATFORM}")
print()

for cell in sorted(USABLE_CELLS):
    vals = [by_cell[cell][s] for s in sorted(by_cell[cell], key=int)]
    m, lo, hi = mean_ci(vals)
    print(f"{cell[0]}_{cell[1]}: d={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp(d)={math.exp(m):.6f}  95% CI [{math.exp(lo):.6f}, {math.exp(hi):.6f}]")

sess_ids = sorted(session_pair_means, key=int)
session_means = [st.mean(session_pair_means[s]) for s in sess_ids]
m, lo, hi = mean_ci(session_means)
print()
print(f"Both cells, session mean over the 2 (n={len(session_means)} sessions): d={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp(d)={math.exp(m):.6f}  95% CI [{math.exp(lo):.6f}, {math.exp(hi):.6f}]")
