#!/usr/bin/env python3
"""EXPLORATORY (not registered): out-of-sample check for the affine fixed-cost model.

Fits E = a + b*MACs on 3 of the 4 zero-finetune points per session/architecture, predicts the
held-out 4th point, and reports the prediction error. Two leave-one-out cases:
  - leave out pruned70 (fit on fp32_ts, pruned30, pruned50)
  - leave out pruned50 (fit on fp32_ts, pruned30, pruned70)
Also recomputes the marginal-cost d (d_marg) using the "a" from the 3-point fit that still
includes pruned70 (i.e. the leave-pruned50-out fit, so all three pruned cells remain usable for
d_marg) and compares it against the 4-point-fit d_marg from analysis/exploratory_affine_fixed_cost.py.

Same input files/columns as the registered primary analysis and exploratory_affine_fixed_cost.py.

Usage: python3 analysis/exploratory_affine_oos.py <repo_root> <x86|m1>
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

BASE_MACS_MMAC = {"resnet18": 557.2, "mobilenet_v3_small": 5.80, "efficientnet_b0": 33.28}
MAC_REDUCTIONS = {
    "resnet18": {"pruned30": 0.516, "pruned50": 0.748, "pruned70": 0.910},
    "mobilenet_v3_small": {"pruned30": 0.467, "pruned50": 0.691, "pruned70": 0.868},
    "efficientnet_b0": {"pruned30": 0.484, "pruned50": 0.712, "pruned70": 0.881},
}
T_CRIT_DF5 = 2.5705818366147395


def macs_mmac(model, state):
    if state == "fp32_ts":
        return BASE_MACS_MMAC[model]
    return BASE_MACS_MMAC[model] * (1.0 - MAC_REDUCTIONS[model][state])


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


def energy_j(sdir, cond):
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
    return a, b


def mean_ci(vals):
    m = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals))
    return m, m - T_CRIT_DF5 * se, m + T_CRIT_DF5 * se


print("EXPLORATORY (not registered): out-of-sample check for the affine fixed-cost model")
print(f"Platform: {PLATFORM}")
print("Note: 3-point fits (2 parameters, a and b) leave 1 residual degree of freedom per fit;")
print("this is an exact-fit regime for anything beyond a straight line, not a free check of fit quality.")
print()

energies = {}  # (sid, model, state) -> mJ
for sid, sdir in sess_dirs:
    for model in MODELS:
        for state in STATES:
            energies[(sid, model, state)] = energy_j(sdir, f"{model}_{state}") * 1000.0

sess_ids = [sid for sid, _ in sess_dirs]


def fit_and_predict(fit_states, predict_state):
    """Per session/model: OLS on fit_states, predict predict_state, return % error."""
    per_model_err = {m: [] for m in MODELS}
    for sid in sess_ids:
        for model in MODELS:
            xs = [macs_mmac(model, s) for s in fit_states]
            ys = [energies[(sid, model, s)] for s in fit_states]
            a, b = ols(xs, ys)
            x_pred = macs_mmac(model, predict_state)
            y_hat = a + b * x_pred
            y_true = energies[(sid, model, predict_state)]
            pct_err = (y_hat - y_true) / y_true * 100.0
            per_model_err[model].append(pct_err)
    return per_model_err


for label, fit_states, predict_state in [
    ("Leave out pruned70 (fit fp32_ts+pruned30+pruned50, predict pruned70)", ["fp32_ts", "pruned30", "pruned50"], "pruned70"),
    ("Leave out pruned50 (fit fp32_ts+pruned30+pruned70, predict pruned50)", ["fp32_ts", "pruned30", "pruned70"], "pruned50"),
]:
    print(f"=== {label} ===")
    per_model_err = fit_and_predict(fit_states, predict_state)
    all_errs = []
    for model in MODELS:
        errs = per_model_err[model]
        all_errs.extend(errs)
        m, lo, hi = mean_ci(errs)
        print(f"  {model}: mean prediction error = {m:+.2f}%  (95% CI {lo:+.2f}% to {hi:+.2f}%)")
    m, lo, hi = mean_ci(all_errs)
    print(f"  platform (pooled across architectures, n={len(all_errs)}): mean = {m:+.2f}%  (95% CI {lo:+.2f}% to {hi:+.2f}%)")
    print()

# ---- d_marg recomputed from the 3-point fit (fp32_ts+pruned30+pruned70, drop pruned50) ----
# This fit keeps all three pruned cells usable for d_marg (pruned50 is predicted-from, not
# excluded from d_marg; a and b come from the 3-point fit).
print("=== d_marg recomputed using 'a' from the fp32_ts+pruned30+pruned70 3-point fit ===")
per_model_session_dmarg = {m: {sid: [] for sid in sess_ids} for m in MODELS}
flagged = []
for sid in sess_ids:
    for model in MODELS:
        xs = [macs_mmac(model, s) for s in ("fp32_ts", "pruned30", "pruned70")]
        ys = [energies[(sid, model, s)] for s in ("fp32_ts", "pruned30", "pruned70")]
        a, b = ols(xs, ys)
        e_base = energies[(sid, model, "fp32_ts")]
        for state in ("pruned30", "pruned50", "pruned70"):
            e_pruned = energies[(sid, model, state)]
            num = e_pruned - a
            den = e_base - a
            if num <= 0 or den <= 0:
                flagged.append((sid, model, state, num, den))
                continue
            d_marg = math.log(num / den) - math.log(mac_ratio(model, state))
            per_model_session_dmarg[model][sid].append(d_marg)

if flagged:
    print("Flagged cells (E - a <= 0):")
    for sid, model, state, num, den in flagged:
        print(f"  session {sid} {model}_{state}: E_pruned - a = {num:.4f} mJ, E_base - a = {den:.4f} mJ")
else:
    print("Flagged cells (E - a <= 0): none")
print()

platform_session_means = []
for sid in sess_ids:
    cells = [v for model in MODELS for v in per_model_session_dmarg[model][sid]]
    if cells:
        platform_session_means.append(st.mean(cells))
m, lo, hi = mean_ci(platform_session_means)
print(f"d_marg (3-point-fit a), platform (session means, n={len(platform_session_means)}): mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp={math.exp(m):.6f}")
for model in MODELS:
    sess_means = [st.mean(v) for sid, v in per_model_session_dmarg[model].items() if v]
    m, lo, hi = mean_ci(sess_means)
    print(f"d_marg (3-point-fit a), {model} (session means, n={len(sess_means)}): mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]  exp={math.exp(m):.6f}")
print()
print("Compare the above against the 4-point-fit d_marg in analysis/results/exploratory_affine_fixed_cost_{}.txt".format(PLATFORM))
