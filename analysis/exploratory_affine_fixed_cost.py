#!/usr/bin/env python3
"""EXPLORATORY (not registered): affine fixed-cost model E = a + b*MACs.

For each architecture, per session, fits E (mJ/image) = a + b * MACs (MMAC) by OLS
over its 4 zero-finetune points: fp32_ts baseline, pruned30, pruned50, pruned70.
Also computes a marginal-cost d: d_marg = log((E_pruned - a)/(E_base - a)) - log(MAC ratio),
using that session's own fitted a.

Energy input: same summary.csv files and same gross_j_per_image_mean column the registered
primary analysis uses (scripts/extract_h2_input.py / scripts/extract_condition_energy.py).
MAC reductions: same MAC_REDUCTIONS table as scripts/extract_h2_input.py (Stage 2 registered
specification). Baseline absolute MAC counts: results_stage2/stage2_deliverable.md section 4
(resnet18 557.2M, mobilenet_v3_small 5.80M, efficientnet_b0 33.28M MACs at 32x32 CIFAR-10 input).

Usage: python3 analysis/exploratory_affine_fixed_cost.py <repo_root> <x86|m1>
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
STATES = ["fp32_ts", "pruned30", "pruned50", "pruned70"]

# Source: results_stage2/stage2_deliverable.md section 4 ("baseline: N MACs")
BASE_MACS_MMAC = {"resnet18": 557.2, "mobilenet_v3_small": 5.80, "efficientnet_b0": 33.28}

# Source: scripts/extract_h2_input.py MAC_REDUCTIONS ("Realized MAC reductions from Stage 2
# registered specification") -- identical table, not re-derived.
MAC_REDUCTIONS = {
    "resnet18": {"pruned30": 0.516, "pruned50": 0.748, "pruned70": 0.910},
    "mobilenet_v3_small": {"pruned30": 0.467, "pruned50": 0.691, "pruned70": 0.868},
    "efficientnet_b0": {"pruned30": 0.484, "pruned50": 0.712, "pruned70": 0.881},
}

T_CRIT_DF5 = 2.5705818366147395  # t(0.975, df=5), same constant used throughout the repo


def macs_mmac(model: str, state: str) -> float:
    if state == "fp32_ts":
        return BASE_MACS_MMAC[model]
    red = MAC_REDUCTIONS[model][state]
    return BASE_MACS_MMAC[model] * (1.0 - red)


def mac_ratio(model: str, state: str) -> float:
    return 1.0 - MAC_REDUCTIONS[model][state]


if PLATFORM == "x86":
    sess_dirs = [(i, R / f"results_stage5/cpu/session_{i:02d}") for i in range(1, 7)]
else:
    sess_dirs = [(i, R / f"results/m1/session_{i}") for i in range(1, 7)]


def cond_dir(sdir: Path, cond: str) -> Path:
    d = sdir / cond
    if not (d / "summary.csv").is_file():
        d = sdir / f"{cond}_rerun"
    return d


def energy_j(sdir: Path, cond: str) -> float:
    d = cond_dir(sdir, cond)
    with open(d / "summary.csv", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    return float(row["gross_j_per_image_mean"])


def ols(xs, ys):
    n = len(xs)
    xb = sum(xs) / n
    yb = sum(ys) / n
    sxx = sum((x - xb) ** 2 for x in xs)
    sxy = sum((x - xb) * (y - yb) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = yb - b * xb
    yhat = [a + b * x for x in xs]
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    ss_tot = sum((y - yb) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return a, b, r2


def mean_ci(vals):
    m = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals))
    return m, m - T_CRIT_DF5 * se, m + T_CRIT_DF5 * se


print("EXPLORATORY (not registered): affine fixed-cost model E = a + b*MACs")
print(f"Platform: {PLATFORM}")
print("Input files (same as the registered primary analysis):")
for sid, sdir in sess_dirs:
    for model in MODELS:
        for state in STATES:
            cond = f"{model}_{state}"
            print(f"  session {sid}: {cond_dir(sdir, cond) / 'summary.csv'} (column gross_j_per_image_mean)")
print("MAC counts used (MMAC):")
for model in MODELS:
    for state in STATES:
        print(f"  {model}_{state}: {macs_mmac(model, state):.4f} MMAC (mac_ratio={mac_ratio(model, state) if state != 'fp32_ts' else 1.0:.6f})")
print()

# ---- Per-architecture OLS fits, per session ----
per_model_fits = {m: [] for m in MODELS}  # list of dicts per session
for sid, sdir in sess_dirs:
    for model in MODELS:
        xs = [macs_mmac(model, s) for s in STATES]
        ys = [energy_j(sdir, f"{model}_{s}") * 1000.0 for s in STATES]  # mJ
        a, b, r2 = ols(xs, ys)
        e_base = ys[0]
        per_model_fits[model].append(
            {"session": sid, "a_mJ": a, "b_mJ_per_MMAC": b, "r2": r2, "a_pct_of_base": a / e_base * 100.0}
        )

print("=== Per-architecture affine fit (OLS, 4 points/session: fp32_ts + pruned30/50/70), mean over 6 sessions, 95% CI (t, df=5) ===")
for model in MODELS:
    fits = per_model_fits[model]
    a_m, a_lo, a_hi = mean_ci([f["a_mJ"] for f in fits])
    b_m, b_lo, b_hi = mean_ci([f["b_mJ_per_MMAC"] for f in fits])
    pct_m, pct_lo, pct_hi = mean_ci([f["a_pct_of_base"] for f in fits])
    r2_m, r2_lo, r2_hi = mean_ci([f["r2"] for f in fits])
    print(f"{model}:")
    print(f"  a (mJ):            {a_m:.4f}  (95% CI {a_lo:.4f} to {a_hi:.4f})")
    print(f"  b (mJ per MMAC):   {b_m:.6f}  (95% CI {b_lo:.6f} to {b_hi:.6f})")
    print(f"  a / E_baseline (%): {pct_m:.2f}  (95% CI {pct_lo:.2f} to {pct_hi:.2f})")
    print(f"  R^2:               {r2_m:.6f}  (95% CI {r2_lo:.6f} to {r2_hi:.6f})")
print()

# ---- Marginal-cost d: d_marg = log((E_pruned - a)/(E_base - a)) - log(mac_ratio) ----
# Session-mean aggregation (same convention as the registered primary H2 analysis: replicate
# unit = session, not cell, to avoid pseudo-replication) -- mean over the 6 session means,
# 95% CI by t(0.975, df=5).
print("=== Marginal-cost d_marg (per session's own fitted a for that architecture) ===")
flagged = []
# per_model_session_dmarg[model][sid] = list of per-cell d_marg values for that session
per_model_session_dmarg = {m: {sid: [] for sid, _ in sess_dirs} for m in MODELS}
for sid, sdir in sess_dirs:
    for model in MODELS:
        fit = next(f for f in per_model_fits[model] if f["session"] == sid)
        a = fit["a_mJ"]
        e_base = energy_j(sdir, f"{model}_fp32_ts") * 1000.0
        for state in ("pruned30", "pruned50", "pruned70"):
            e_pruned = energy_j(sdir, f"{model}_{state}") * 1000.0
            num = e_pruned - a
            den = e_base - a
            if num <= 0 or den <= 0:
                flagged.append((sid, model, state, num, den))
                continue
            d_marg = math.log(num / den) - math.log(mac_ratio(model, state))
            per_model_session_dmarg[model][sid].append(d_marg)

if flagged:
    print("Flagged cells (E - a <= 0, excluded from d_marg session means):")
    for sid, model, state, num, den in flagged:
        print(f"  session {sid} {model}_{state}: E_pruned - a = {num:.4f} mJ, E_base - a = {den:.4f} mJ")
else:
    print("Flagged cells (E - a <= 0): none")
print()

# per-platform: session mean over all cells (any architecture) available that session
platform_session_means = []
for sid, _ in sess_dirs:
    cells = [v for model in MODELS for v in per_model_session_dmarg[model][sid]]
    if cells:
        platform_session_means.append(st.mean(cells))
m, lo, hi = mean_ci(platform_session_means)
print(f"d_marg, platform (session means, n={len(platform_session_means)} sessions): mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp={math.exp(m):.6f}")

for model in MODELS:
    sess_means = [st.mean(vals) for sid, vals in per_model_session_dmarg[model].items() if vals]
    m, lo, hi = mean_ci(sess_means)
    print(f"d_marg, {model} (session means, n={len(sess_means)} sessions): mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp={math.exp(m):.6f}")
