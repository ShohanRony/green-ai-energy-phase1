#!/usr/bin/env python3
"""EXPLORATORY (not registered): session-mean normality diagnostics.

For the 6 x86 and 6 M1 session means of d (the same session means the registered primary
t-test uses, read from analysis/results/h2_input.csv / h2_input_m1.csv), reports:
  - Shapiro-Wilk p-value (scipy.stats.shapiro)
  - a QQ table: sorted sample values vs the matching normal-order-statistic theoretical
    quantiles (Blom's approximation, same convention R's qqnorm uses)
  - the realised SD of the 6 session means vs the SD docs/stage5_plan_v1.md's power
    calculation assumed

The plan document (section 4) states only: "at a true mean d of 0.03 the test detects the
effect about 45% of the time with 6 sessions" (one-sided t, df=5, alpha=0.05) -- no SD number
is written out directly. The assumed SD of session means is solved for analytically here
(noncentral-t power equation) from that one stated design fact, and cross-checked against
analysis/sessmean_sim.py scenario E's reported sampling SD of the estimator (0.0173, which
should equal population_SD / sqrt(6) = population_SD / 2.449).

Usage: python3 analysis/exploratory_session_mean_diagnostics.py <repo_root>
"""
import sys
import csv
import math
import statistics as st
from pathlib import Path

import scipy.stats as stats
from scipy.optimize import brentq

R = Path(sys.argv[1])


def session_means(path):
    rows = list(csv.DictReader(open(path)))
    sm = {}
    for r in rows:
        s = r["session"]
        d = float(r["log_ratio"]) - float(r["log_mac"])
        sm.setdefault(s, []).append(d)
    return [st.mean(sm[s]) for s in sorted(sm, key=int)]


def qq_table(vals):
    """Sorted sample values vs Blom's normal order-statistic approximation (R's qqnorm default)."""
    n = len(vals)
    sorted_vals = sorted(vals)
    out = []
    for i, v in enumerate(sorted_vals, start=1):
        p = (i - 3.0 / 8.0) / (n + 1.0 / 4.0)
        theo_q = stats.norm.ppf(p)
        out.append((v, theo_q))
    return out


def solve_assumed_sd(n, df, alpha, true_mean, target_power):
    tcrit = stats.t.ppf(1 - alpha, df)

    def power(sd):
        se = sd / math.sqrt(n)
        ncp = true_mean / se
        return 1 - stats.nct.cdf(tcrit, df, ncp)

    return brentq(lambda sd: power(sd) - target_power, 1e-4, 1.0)


print("EXPLORATORY (not registered): session-mean normality diagnostics")
print()
print("Assumed SD derivation: docs/stage5_plan_v1.md section 4 states only that at a true mean")
print("d of 0.03, the primary test (one-sided t, df=5, n=6, alpha=0.05) detects the effect about")
print("45% of the time. Solving the noncentral-t power equation for SD given those four numbers:")
assumed_sd = solve_assumed_sd(n=6, df=5, alpha=0.05, true_mean=0.03, target_power=0.45)
print(f"  implied assumed SD of session means = {assumed_sd:.6f}")
print(f"  (cross-check: analysis/sessmean_sim.py scenario E reports sampling SD=0.0173 for the")
print(f"   session-mean-t estimator; 0.0173 * sqrt(6) = {0.0173*math.sqrt(6):.6f}, consistent)")
print()

for label, path in [("x86", "analysis/results/h2_input.csv"), ("m1", "analysis/results/h2_input_m1.csv")]:
    vals = session_means(R / path)
    n = len(vals)
    realised_sd = st.stdev(vals)
    sh_stat, sh_p = stats.shapiro(vals)

    print(f"=== {label} ===")
    print(f"  session means (n={n}): {[f'{v:.8f}' for v in vals]}")
    print(f"  Shapiro-Wilk: W={sh_stat:.6f}  p={sh_p:.6f}")
    print(f"  realised SD of session means: {realised_sd:.6f}")
    print(f"  assumed SD (from plan's power statement): {assumed_sd:.6f}")
    print(f"  realised / assumed: {realised_sd/assumed_sd:.4f}")
    print(f"  QQ table (sample value, theoretical normal quantile, Blom's approximation):")
    for v, tq in qq_table(vals):
        print(f"    {v:12.8f}  {tq:9.5f}")
    print()

print("Caveat: n=6 gives Shapiro-Wilk (and any normality check) very little power to detect")
print("non-normality -- a non-significant p-value here is not evidence that the session means")
print("are normally distributed, only that the test could not rule out normality with 6 points.")
