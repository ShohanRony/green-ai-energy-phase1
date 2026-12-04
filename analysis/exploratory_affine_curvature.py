#!/usr/bin/env python3
"""EXPLORATORY (not registered): curvature check for the fixed-cost model.

Per session/architecture, over the same 4 zero-finetune points (fp32_ts + pruned30/50/70), fits
three competing functional forms for E(MACs):
  - affine:    E = a + b*M                      (2 parameters)
  - power law: log E = c + s*log M              (2 parameters, fit in log-space; AIC compared
               on the original E scale via E_hat = exp(c + s*log M))
  - quadratic: E = a + b*M + q*M^2               (3 parameters)

Reports q (quadratic curvature term) with a 95% CI (t, df=5) over the 6 sessions, and the mean
AIC of each model (lower is better). With only 4 points per fit, the quadratic model has 1
residual degree of freedom per session (4 points - 3 parameters), and the affine/power-law
models each have 2; this is the hard ceiling on how much curvature evidence a single session can
carry. Cross-session aggregation (t over 6 session-level fits) is used throughout, matching the
rest of this repo's convention, but it does not relax the per-session df limit.

Usage: python3 analysis/exploratory_affine_curvature.py <repo_root> <x86|m1>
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


def mean_ci(vals):
    m = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals))
    return m, m - T_CRIT_DF5 * se, m + T_CRIT_DF5 * se


def ols_poly(xs, ys, degree):
    """Least squares polynomial fit of given degree via normal equations (no numpy needed)."""
    n = len(xs)
    k = degree + 1
    # Design matrix columns: 1, x, x^2, ...
    X = [[x**p for p in range(k)] for x in xs]
    # Normal equations: (X^T X) beta = X^T y
    XtX = [[sum(X[i][r] * X[i][c] for i in range(n)) for c in range(k)] for r in range(k)]
    Xty = [sum(X[i][r] * ys[i] for i in range(n)) for r in range(k)]
    beta = solve_linear(XtX, Xty)
    yhat = [sum(beta[p] * x**p for p in range(k)) for x in xs]
    rss = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    return beta, rss


def solve_linear(A, b):
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        pivval = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= pivval
        for r in range(n):
            if r != col:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def aic(rss, n, k):
    # Standard Gaussian AIC up to an additive constant shared across all models (same n),
    # used only for relative comparison among the three forms fit here.
    if rss <= 0:
        rss = 1e-12
    return n * math.log(rss / n) + 2 * (k + 1)


print("EXPLORATORY (not registered): curvature check (affine vs power-law vs quadratic)")
print(f"Platform: {PLATFORM}")
print("Degrees-of-freedom limit: 4 points per session/architecture fit. Affine and power-law")
print("(2 parameters each) leave 2 residual df; quadratic (3 parameters) leaves only 1. AIC")
print("values below are computed from 4-point fits and should be read as suggestive, not as a")
print("well-powered model comparison.")
print()

q_by_model = {m: [] for m in MODELS}
aic_by_model = {m: {"affine": [], "power": [], "quadratic": []} for m in MODELS}

for sid, sdir in sess_dirs:
    for model in MODELS:
        xs = [macs_mmac(model, s) for s in STATES]
        ys = [energy_j(sdir, f"{model}_{s}") * 1000.0 for s in STATES]  # mJ
        n = len(xs)

        # affine: E = a + b*M
        (a, b), rss_aff = ols_poly(xs, ys, 1)

        # power law: log E = c + s*log M, fit in log-space, AIC on E-scale
        lx = [math.log(x) for x in xs]
        ly = [math.log(y) for y in ys]
        (c, s), _ = ols_poly(lx, ly, 1)
        yhat_pow = [math.exp(c + s * lxi) for lxi in lx]
        rss_pow = sum((y - yh) ** 2 for y, yh in zip(ys, yhat_pow))

        # quadratic: E = a2 + b2*M + q*M^2
        (a2, b2, q), rss_quad = ols_poly(xs, ys, 2)

        q_by_model[model].append(q)
        aic_by_model[model]["affine"].append(aic(rss_aff, n, 2))
        aic_by_model[model]["power"].append(aic(rss_pow, n, 2))
        aic_by_model[model]["quadratic"].append(aic(rss_quad, n, 3))

print("=== Quadratic curvature term q (mJ per MMAC^2), mean over 6 sessions, 95% CI (t, df=5) ===")
for model in MODELS:
    m, lo, hi = mean_ci(q_by_model[model])
    print(f"  {model}: q = {m:.8f}  (95% CI {lo:.8f} to {hi:.8f})")
print()

print("=== Mean AIC per model form (lower is better), averaged over 6 sessions ===")
for model in MODELS:
    aff = st.mean(aic_by_model[model]["affine"])
    pow_ = st.mean(aic_by_model[model]["power"])
    quad = st.mean(aic_by_model[model]["quadratic"])
    best = min([("affine", aff), ("power", pow_), ("quadratic", quad)], key=lambda t: t[1])
    print(f"  {model}: affine={aff:.3f}  power={pow_:.3f}  quadratic={quad:.3f}  -> best: {best[0]}")
print()

print("Plain statement: with 4 points per fit (2 residual df for affine/power, 1 for quadratic),")
print("this cannot be a well-powered curve-vs-line test from any single session. The cross-session")
print("q estimates and the mean AICs above are reported as-is; read the summary line printed by")
print("the calling report for the overall verdict on this platform.")
