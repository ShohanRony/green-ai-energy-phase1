#!/usr/bin/env python3
"""E1 analysis, exactly as pre-specified in docs/exploratory_E1_plan.md
(tag e1-plan-frozen-20261205, commit 20a879c37bdc616a69bbdd2900461d66452e5996).

Reads results_e1/session_01..03 (commits cfbfeb8, f763647, 87c2582), energy column
gross_j_per_image_mean (same as Stage 5). Implements plan section 3's four decision
rules word for word, plus a labeled consistency check against Stage 5 (not in the plan,
reported under POST-HOC).

Usage: python3 analysis/e1_analysis.py <repo_root>
"""
import sys
import csv
import math
import statistics as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from run_cpu_block_session import E1_CONDITIONS

PLAN_TAG = "e1-plan-frozen-20261205"
PLAN_COMMIT = "20a879c37bdc616a69bbdd2900461d66452e5996"

R = Path(sys.argv[1])
SESSIONS = [1, 2, 3]
T95_DF2 = 4.302652729749462  # stats.t.ppf(0.975, 2)
T90_DF2 = 2.9199855803537242  # stats.t.ppf(0.95, 2)

COND_BY_NAME = {c['name']: c for c in E1_CONDITIONS}


def energy(session, name):
    path = R / 'results_e1' / f'session_{session:02d}' / name / 'summary.csv'
    with open(path, newline='', encoding='utf-8') as f:
        row = next(csv.DictReader(f))
    return float(row['gross_j_per_image_mean'])


def mean_ci(vals, tcrit):
    m = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals))
    return m, m - tcrit * se, m + tcrit * se


# ---- MAC data, exactly as in the plan ----
# Section 2 (alignment, resnet18, 32 px):
MAC_RESNET18_FP32_TS_32PX = 557_889_024
MAC_ALIGNED = 265_271_720
MAC_NEAR_TWIN = 259_548_381
MAC_MISALIGNED_PRUNED30 = 270_252_930

# Section 6 (MAC ratios by resolution, pruned30 vs fp32_ts, same architecture/resolution):
MAC_RATIO = {
    ('resnet18', 32): 0.484421,
    ('resnet18', 64): 0.484419,
    ('resnet18', 128): 0.484419,
    ('resnet18', 224): 0.484418,
    ('efficientnet_b0', 32): 0.522155,
    ('efficientnet_b0', 64): 0.522642,
    ('efficientnet_b0', 128): 0.522766,
    ('efficientnet_b0', 224): 0.522794,
}

out_lines = []


def emit(line=""):
    print(line)
    out_lines.append(line)


emit(f"E1 analysis, as pre-specified in docs/exploratory_E1_plan.md (tag {PLAN_TAG}, commit {PLAN_COMMIT})")
emit("Data: results_e1/session_01..03 (commits cfbfeb8, f763647, 87c2582). Energy column: gross_j_per_image_mean (same as Stage 5).")
emit()

# =====================================================================================
# 1. Alignment
# =====================================================================================
emit("=== 1. Alignment ===")
emit("d(aligned), d(near-twin), d(pruned30) vs resnet18_fp32_ts at 32 px, plan's MAC counts.")

mac_ratio_aligned = MAC_ALIGNED / MAC_RESNET18_FP32_TS_32PX
mac_ratio_near_twin = MAC_NEAR_TWIN / MAC_RESNET18_FP32_TS_32PX
mac_ratio_misaligned = MAC_MISALIGNED_PRUNED30 / MAC_RESNET18_FP32_TS_32PX

d_aligned, d_near_twin, d_misaligned = [], [], []
paired_diff = []
for s in SESSIONS:
    e_base = energy(s, 'resnet18_fp32_ts')
    e_aligned = energy(s, 'resnet18_pruned30_aligned')
    e_near_twin = energy(s, 'resnet18_pruned30_near_twin')
    e_misaligned = energy(s, 'resnet18_pruned30')

    da = math.log(e_aligned / e_base) - math.log(mac_ratio_aligned)
    dn = math.log(e_near_twin / e_base) - math.log(mac_ratio_near_twin)
    dm = math.log(e_misaligned / e_base) - math.log(mac_ratio_misaligned)

    d_aligned.append(da)
    d_near_twin.append(dn)
    d_misaligned.append(dm)
    paired_diff.append(da - dn)

    emit(f"  session {s}: d(aligned)={da:.6f}  d(near-twin)={dn:.6f}  d(pruned30, secondary)={dm:.6f}")

m_al, lo_al, hi_al = mean_ci(d_aligned, T95_DF2)
m_nt, lo_nt, hi_nt = mean_ci(d_near_twin, T95_DF2)
m_mi, lo_mi, hi_mi = mean_ci(d_misaligned, T95_DF2)
m_diff, lo_diff, hi_diff = mean_ci(paired_diff, T95_DF2)

emit(f"  mean d(aligned)    = {m_al:.6f}  95% CI [{lo_al:.6f}, {hi_al:.6f}]")
emit(f"  mean d(near-twin)  = {m_nt:.6f}  95% CI [{lo_nt:.6f}, {hi_nt:.6f}]")
emit(f"  mean d(pruned30, secondary) = {m_mi:.6f}  95% CI [{lo_mi:.6f}, {hi_mi:.6f}]")
emit(f"  paired difference (aligned - near-twin) = {m_diff:.6f}  95% CI [{lo_diff:.6f}, {hi_diff:.6f}]")

if lo_diff > 0:
    verdict1 = "NO SUPPORT"
elif hi_diff < 0:
    verdict1 = "SUPPORT"
else:
    verdict1 = "INCONCLUSIVE"
emit(f"  VERDICT: {verdict1}")
emit()

# =====================================================================================
# 2. Resolution
# =====================================================================================
emit("=== 2. Resolution ===")
emit("d(pruned30) vs fp32_ts at the same resolution/threads, per architecture, using section 6 MAC ratios.")

RES_SUFFIX = {32: '', 64: '_64px', 128: '_128px', 224: '_224px'}
ARCHS_RES = ['resnet18', 'efficientnet_b0']

d_by_arch_size = {}  # (arch, size) -> list of per-session d
for arch in ARCHS_RES:
    for size in (32, 64, 128, 224):
        suf = RES_SUFFIX[size]
        base_name = f'{arch}_fp32_ts{suf}'
        cell_name = f'{arch}_pruned30{suf}'
        vals = []
        for s in SESSIONS:
            e_base = energy(s, base_name)
            e_cell = energy(s, cell_name)
            d = math.log(e_cell / e_base) - math.log(MAC_RATIO[(arch, size)])
            vals.append(d)
        d_by_arch_size[(arch, size)] = vals

for arch in ARCHS_RES:
    emit(f"  {arch}:")
    for size in (32, 64, 128, 224):
        vals = d_by_arch_size[(arch, size)]
        m, lo, hi = mean_ci(vals, T95_DF2)
        tag = " (descriptive)" if size == 128 else (" (from E1 data, 32 px)" if size == 32 else "")
        emit(f"    d({size}px) per session = {[f'{v:.6f}' for v in vals]}  mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]{tag}")

emit("  Main comparison: paired difference d(224) - d(64) by session, per architecture:")
verdict2_per_arch = {}
for arch in ARCHS_RES:
    diffs = [d224 - d64 for d224, d64 in zip(d_by_arch_size[(arch, 224)], d_by_arch_size[(arch, 64)])]
    m, lo, hi = mean_ci(diffs, T95_DF2)
    emit(f"    {arch}: diffs={[f'{v:.6f}' for v in diffs]}  mean={m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]")
    verdict2_per_arch[arch] = (lo, hi)

lo_resnet, hi_resnet = verdict2_per_arch['resnet18']
lo_eff, hi_eff = verdict2_per_arch['efficientnet_b0']
if hi_resnet < 0 and hi_eff < 0:
    verdict2 = "SUPPORT"
elif lo_resnet > 0 or lo_eff > 0:
    verdict2 = "NO SUPPORT"
else:
    verdict2 = "INCONCLUSIVE"
emit(f"  VERDICT: {verdict2}")
emit()

# =====================================================================================
# 3. _ft
# =====================================================================================
emit("=== 3. Fine-tuned weights (_ft) ===")
emit("Per state, ln(E_ft/E_twin) per session; mean with 90% t-CI (df=2) (TOST). Bounds +/-ln(1.02).")

FT_STATES = {
    'resnet18': ('resnet18_pruned30_ft', 'resnet18_pruned30'),
    'mobilenet_v3_small': ('mobilenet_v3_small_pruned30_ft', 'mobilenet_v3_small_pruned30'),
    'efficientnet_b0': ('efficientnet_b0_pruned30_ft', 'efficientnet_b0_pruned30'),
}
bound = math.log(1.02)
emit(f"  TOST bound: +/-ln(1.02) = +/-{bound:.6f}")

for arch, (ft_name, twin_name) in FT_STATES.items():
    vals = []
    for s in SESSIONS:
        e_ft = energy(s, ft_name)
        e_twin = energy(s, twin_name)
        vals.append(math.log(e_ft / e_twin))
    m, lo, hi = mean_ci(vals, T90_DF2)
    if lo > -bound and hi < bound:
        verdict = "SUPPORT"
    elif lo > bound or hi < -bound:
        verdict = "NO SUPPORT"
    else:
        verdict = "INCONCLUSIVE"
    emit(f"  {arch}: ln(E_ft/E_twin) per session = {[f'{v:.6f}' for v in vals]}  mean={m:.6f}  90% CI [{lo:.6f}, {hi:.6f}]  VERDICT: {verdict}")
emit()

# =====================================================================================
# 4. Threads
# =====================================================================================
emit("=== 4. Threads ===")
emit("Gap difference = d(1 thread) - d(4 threads) for resnet18_pruned30, descriptive only.")

mac_ratio_resnet18_32 = MAC_RATIO[('resnet18', 32)]
d_1t, d_4t, diffs_t = [], [], []
ratio_fp32_1_4, ratio_pruned30_1_4 = [], []
for s in SESSIONS:
    e_base_1t = energy(s, 'resnet18_fp32_ts_1thread')
    e_cell_1t = energy(s, 'resnet18_pruned30_1thread')
    e_base_4t = energy(s, 'resnet18_fp32_ts')
    e_cell_4t = energy(s, 'resnet18_pruned30')

    d1 = math.log(e_cell_1t / e_base_1t) - math.log(mac_ratio_resnet18_32)
    d4 = math.log(e_cell_4t / e_base_4t) - math.log(mac_ratio_resnet18_32)
    d_1t.append(d1)
    d_4t.append(d4)
    diffs_t.append(d1 - d4)
    ratio_fp32_1_4.append(e_base_1t / e_base_4t)
    ratio_pruned30_1_4.append(e_cell_1t / e_cell_4t)

    emit(f"  session {s}: d(1 thread)={d1:.6f}  d(4 threads)={d4:.6f}  gap={d1-d4:.6f}")

m, lo, hi = mean_ci(diffs_t, T95_DF2)
emit(f"  mean gap difference = {m:.6f}  95% CI [{lo:.6f}, {hi:.6f}]")
emit(f"  CI {'includes' if lo <= 0 <= hi else 'excludes'} 0.")
emit("  VERDICT: DESCRIPTIVE (no prediction was stated for this arm)")

m_fp, lo_fp, hi_fp = mean_ci(ratio_fp32_1_4, T95_DF2)
m_pr, lo_pr, hi_pr = mean_ci(ratio_pruned30_1_4, T95_DF2)
emit(f"  raw energy ratio (1 thread / 4 threads), resnet18_fp32_ts:  per session={[f'{v:.6f}' for v in ratio_fp32_1_4]}  mean={m_fp:.6f}  95% CI [{lo_fp:.6f}, {hi_fp:.6f}]")
emit(f"  raw energy ratio (1 thread / 4 threads), resnet18_pruned30: per session={[f'{v:.6f}' for v in ratio_pruned30_1_4]}  mean={m_pr:.6f}  95% CI [{lo_pr:.6f}, {hi_pr:.6f}]")
emit()

# =====================================================================================
# POST-HOC (not pre-specified)
# =====================================================================================
emit("=== POST-HOC (not pre-specified) ===")
emit("CONSISTENCY CHECK (not in the plan, informational): E1's 32 px pruned30 d (3 sessions, 4 threads)")
emit("vs. the registered Stage 5 x86 primary-analysis d for the same cells (6 sessions), from")
emit("analysis/results/h2_input.csv.")
emit()

h2_path = R / 'analysis/results/h2_input.csv'
h2_rows = list(csv.DictReader(open(h2_path)))
stage5_d = {}
for model in ('resnet18', 'mobilenet_v3_small', 'efficientnet_b0'):
    vals = [float(r['log_ratio']) - float(r['log_mac']) for r in h2_rows if r['model'] == model and r['state'] == 'pruned30']
    stage5_d[model] = st.mean(vals)

e1_pruned30_32px_d = {}
for arch in ('resnet18', 'efficientnet_b0'):
    e1_pruned30_32px_d[arch] = mean_ci(d_by_arch_size[(arch, 32)], T95_DF2)[0]
# mobilenet_v3_small pruned30 at 32px isn't part of the resolution arm's MAC-ratio loop above;
# compute it directly here (its own _ft-twin condition already measured this cell).
MOBILENET_PRUNED30_MAC_RATIO = 1.0 - 0.467  # registered MAC_REDUCTIONS['mobilenet_v3_small']['pruned30'] (scripts/extract_h2_input.py)
mob_vals = []
for s in SESSIONS:
    e_base = energy(s, 'mobilenet_v3_small_fp32_ts')
    e_cell = energy(s, 'mobilenet_v3_small_pruned30')
    mob_vals.append(math.log(e_cell / e_base) - math.log(MOBILENET_PRUNED30_MAC_RATIO))
e1_pruned30_32px_d['mobilenet_v3_small'] = st.mean(mob_vals)

emit(f"{'architecture':22s} {'E1 d (32px, n=3)':18s} {'Stage5 d (n=6)':16s}")
for model in ('resnet18', 'mobilenet_v3_small', 'efficientnet_b0'):
    emit(f"{model:22s} {e1_pruned30_32px_d[model]:18.6f} {stage5_d[model]:16.6f}")

out_path = R / 'analysis/results/e1_results.txt'
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text('\n'.join(out_lines) + '\n')
