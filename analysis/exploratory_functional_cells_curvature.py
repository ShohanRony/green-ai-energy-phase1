#!/usr/bin/env python3
"""EXPLORATORY (not registered): out-of-sample and curvature checks, above-chance cells only.

Repeats the checks in exploratory_affine_oos.py / exploratory_affine_curvature.py after
dropping the four chance-level cells (same four as analysis/results/d_excluding_chance_cells*.txt:
resnet18_pruned70, mobilenet_v3_small_pruned50, mobilenet_v3_small_pruned70,
efficientnet_b0_pruned70). This leaves:
  resnet18:            fp32_ts, pruned30, pruned50          (3 points)
  mobilenet_v3_small:  fp32_ts, pruned30                    (2 points)
  efficientnet_b0:     fp32_ts, pruned30, pruned50          (3 points)

With 3 points: out-of-sample = leave one point out, fit the other two (a 2-point line has 0
residual df -- fitting it is just drawing the line through those two points), predict the third.
Large prediction error means the 3 points are not collinear, which is a direct curvature signal
with no degrees-of-freedom ambiguity (3 points are collinear or they are not). Also reports the
power-law slope s over all 3 points (1 residual df) and the two log-log secant slopes
(baseline->pruned30 vs pruned30->pruned50); a difference between the two secant slopes is the
same curvature signal stated as a slope comparison instead of a prediction error.

With 2 points (mobilenet_v3_small): a line is fit exactly; there is no information in the data
about whether a line or a curve is correct. Reported as a single secant slope only, flagged as
insufficient for any curvature statement.

Usage: python3 analysis/exploratory_functional_cells_curvature.py <repo_root> <x86|m1>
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
CHANCE_CELLS = {
    ("resnet18", "pruned70"),
    ("mobilenet_v3_small", "pruned50"),
    ("mobilenet_v3_small", "pruned70"),
    ("efficientnet_b0", "pruned70"),
}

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


def ols2(xs, ys):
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


sess_ids = [sid for sid, _ in sess_dirs]
energies = {}
for sid, sdir in sess_dirs:
    for model in MODELS:
        for state in ("fp32_ts", "pruned30", "pruned50", "pruned70"):
            energies[(sid, model, state)] = energy_j(sdir, f"{model}_{state}") * 1000.0  # mJ

print("EXPLORATORY (not registered): out-of-sample / curvature checks, above-chance cells only")
print("above-chance cells (excludes the 4 chance-level cells; includes 3 cells at 13-18% accuracy)")
print(f"Platform: {PLATFORM}")
print(f"Dropped chance-level cells: {sorted(CHANCE_CELLS)}")
print()

for model in MODELS:
    functional_states = [s for s in ("pruned30", "pruned50", "pruned70") if (model, s) not in CHANCE_CELLS]
    points = ["fp32_ts"] + functional_states
    print(f"=== {model}: above-chance points = {points} ({len(points)} points) ===")

    if len(points) < 3:
        # exactly 2 points: a single secant slope, no curvature information at all
        slopes = []
        for sid in sess_ids:
            lx0, ly0 = math.log(macs_mmac(model, points[0])), math.log(energies[(sid, model, points[0])])
            lx1, ly1 = math.log(macs_mmac(model, points[1])), math.log(energies[(sid, model, points[1])])
            slopes.append((ly1 - ly0) / (lx1 - lx0))
        m, lo, hi = mean_ci(slopes)
        print(f"  Only 2 points -> a line is fit exactly (0 residual df). No out-of-sample check and")
        print(f"  no curvature statement is possible with 2 points: any 2 points lie on some line.")
        print(f"  Single log-log secant slope ({points[0]}->{points[1]}): mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]")
        print()
        continue

    assert len(points) == 3
    p0, p1, p2 = points  # fp32_ts, pruned30, pruned50 (in all observed cases)

    # ---- out-of-sample: leave one of the 3 out, fit a line on the other two, predict it ----
    print("  Out-of-sample (2-point line through the other two, predict the held-out point):")
    for held_out, fit_pair in [(p2, (p0, p1)), (p1, (p0, p2)), (p0, (p1, p2))]:
        errs = []
        for sid in sess_ids:
            x_fit = [macs_mmac(model, s) for s in fit_pair]
            y_fit = [energies[(sid, model, s)] for s in fit_pair]
            a, b = ols2(x_fit, y_fit)
            x_pred = macs_mmac(model, held_out)
            y_hat = a + b * x_pred
            y_true = energies[(sid, model, held_out)]
            errs.append((y_hat - y_true) / y_true * 100.0)
        m, lo, hi = mean_ci(errs)
        print(f"    hold out {held_out:10s} fit on {fit_pair}: mean error = {m:+.2f}%  (95% CI {lo:+.2f}% to {hi:+.2f}%)")
    print()

    # ---- power-law slope over all 3 points (1 residual df) ----
    slopes_pow = []
    for sid in sess_ids:
        lx = [math.log(macs_mmac(model, s)) for s in points]
        ly = [math.log(energies[(sid, model, s)]) for s in points]
        c, s = ols2(lx, ly)
        slopes_pow.append(s)
    m, lo, hi = mean_ci(slopes_pow)
    print(f"  Power-law slope s (log E = c + s log M, OLS over all 3 points, 1 residual df):")
    print(f"    mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]")
    print()

    # ---- segment slopes: baseline->pruned30 vs pruned30->pruned50 ----
    seg1 = []  # baseline -> p1 (pruned30)
    seg2 = []  # p1 (pruned30) -> p2 (pruned50)
    diffs = []
    for sid in sess_ids:
        lx0, ly0 = math.log(macs_mmac(model, p0)), math.log(energies[(sid, model, p0)])
        lx1, ly1 = math.log(macs_mmac(model, p1)), math.log(energies[(sid, model, p1)])
        lx2, ly2 = math.log(macs_mmac(model, p2)), math.log(energies[(sid, model, p2)])
        s1 = (ly1 - ly0) / (lx1 - lx0)
        s2 = (ly2 - ly1) / (lx2 - lx1)
        seg1.append(s1)
        seg2.append(s2)
        diffs.append(s2 - s1)
    m1, lo1, hi1 = mean_ci(seg1)
    m2, lo2, hi2 = mean_ci(seg2)
    md, lod, hid = mean_ci(diffs)
    print(f"  Segment log-log slopes (secant, per session then mean over 6 sessions, 95% CI t df=5):")
    print(f"    {p0}->{p1}: mean={m1:.6f}  95% CI [{lo1:.6f}, {hi1:.6f}]")
    print(f"    {p1}->{p2}: mean={m2:.6f}  95% CI [{lo2:.6f}, {hi2:.6f}]")
    print(f"    difference ({p1}->{p2} minus {p0}->{p1}): mean={md:.6f}  95% CI [{lod:.6f}, {hid:.6f}]"
          f"  {'(CI excludes 0: segments differ)' if lod * hid > 0 else '(CI includes 0: no significant difference)'}")
    print()

print("Plain statement on data sufficiency:")
print("  resnet18 and efficientnet_b0 keep 3 above-chance points -- enough for one collinearity/")
print("  curvature check each (3 points are either collinear or not), but not enough for a")
print("  well-powered curve-fit comparison.")
print("  mobilenet_v3_small keeps only 2 above-chance points (fp32_ts, pruned30) -- a line is fit")
print("  exactly and there is no information left over to say anything about curvature at all.")
