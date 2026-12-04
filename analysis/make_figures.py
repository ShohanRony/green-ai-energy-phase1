import csv, glob, math, statistics as st, collections, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
M = ['resnet18', 'mobilenet_v3_small', 'efficientnet_b0']
NAME = {'resnet18': 'ResNet-18', 'mobilenet_v3_small': 'MobileNetV3-Small', 'efficientnet_b0': 'EfficientNet-B0'}
COL = {'resnet18': '#1f5fa8', 'mobilenet_v3_small': '#c2551b', 'efficientnet_b0': '#2f8a4c'}

# per-session summaries
S = collections.defaultdict(dict)
for f in glob.glob(f'{R}/results_stage5/cpu/session_0*/*/summary.csv'):
    s, c = f.split('/')[-3], f.split('/')[-2]
    r = next(csv.DictReader(open(f)))
    e = float(r['gross_j_per_image_mean']); ips = float(r['images_per_s_mean'])
    S[s][c] = (e, ips, e * ips)
sess = sorted(S)
assert len(sess) == 6

def gm(vals): return math.exp(st.mean(vals))
def tci(logs):
    m = st.mean(logs); se = st.stdev(logs) / math.sqrt(len(logs)); t = 2.5705818366147395
    return math.exp(m), math.exp(m - t * se), math.exp(m + t * se)

# MAC ratios
mac = {}
for r in csv.DictReader(open(f'{R}/analysis/results/h2_input.csv')):
    mac[(r['model'], r['state'])] = math.exp(float(r['log_mac']))

# accuracy (% of FP32 CPU)
acc = {}
for line in open(f'{R}/analysis/results/accuracy_table_output.txt'):
    p = line.split()
    if len(p) > 9 and p[0] in M and p[2] == '10000':
        acc.setdefault((p[0], p[1]), float(p[8]))

# ---- Table: decomposition
rows = []
states = ['fp32_eager', 'int8', 'pruned30', 'pruned30_bnrecal', 'pruned50', 'pruned50_bnrecal', 'pruned70', 'pruned70_bnrecal']
for m in M:
    b = m + '_fp32_ts'
    for stt in states:
        k = f'{m}_{stt}'
        if k not in S[sess[0]]: continue
        le = [math.log(S[s][k][0] / S[s][b][0]) for s in sess]
        lt = [math.log(S[s][b][1] / S[s][k][1]) for s in sess]   # time per image ratio
        lp = [math.log(S[s][k][2] / S[s][b][2]) for s in sess]   # package power ratio
        E = tci(le); T = tci(lt); P = tci(lp)
        ips = st.mean(S[s][k][1] for s in sess); W = st.mean(S[s][k][2] for s in sess)
        rows.append([NAME[m], stt, f'{E[0]:.3f}', f'{E[1]:.3f}–{E[2]:.3f}', f'{T[0]:.3f}', f'{T[1]:.3f}–{T[2]:.3f}',
                     f'{P[0]:.3f}', f'{P[1]:.3f}–{P[2]:.3f}', f'{ips:.0f}', f'{W:.1f}'])
    ips = st.mean(S[s][b][1] for s in sess); W = st.mean(S[s][b][2] for s in sess)
    rows.insert(len(rows) - sum(1 for st_ in states if f'{m}_{st_}' in S[sess[0]]),
                [NAME[m], 'fp32_ts (baseline)', '1', '', '1', '', '1', '', f'{ips:.0f}', f'{W:.1f}'])
hdr = ['Architecture', 'State', 'Energy ratio', '95% CI', 'Time-per-image ratio', '95% CI', 'Package power ratio', '95% CI', 'Images/s', 'Package power (W)']
with open(f'{OUT}/table_energy_time_power.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

# identity check: energy = time * power per session (exact by construction)
# ---- INT8 d (MAC count unchanged by dtype in the counter -> ratio 1)
int8 = []
for m in M:
    le = [math.log(S[s][m + '_int8'][0] / S[s][m + '_fp32_ts'][0]) for s in sess]
    mlog = st.mean(le); se = st.stdev(le) / math.sqrt(6); t = 2.5705818366147395
    int8.append([NAME[m], f'{mlog:.3f}', f'{mlog - t*se:.3f}–{mlog + t*se:.3f}', f'{math.exp(mlog):.3f}'])
with open(f'{OUT}/table_int8_d.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Architecture', 'd (INT8, MAC ratio = 1)', '95% CI', 'exp(d) = energy ratio']); w.writerows(int8)

# ---- descriptive d excluding chance-level cells (accuracy <= 10.5% absolute)
chance = {k for k, v in {(m, s_): None for m in M for s_ in ['pruned30', 'pruned50', 'pruned70']}.items()}
cells = [(m, s_) for m in M for s_ in ['pruned30', 'pruned50', 'pruned70']]
d = collections.defaultdict(dict)
for r in csv.DictReader(open(f'{R}/analysis/results/h2_input.csv')):
    d[r['session']][(r['model'], r['state'])] = float(r['log_ratio']) - float(r['log_mac'])
absacc = {}
for line in open(f'{R}/analysis/results/accuracy_table_output.txt'):
    p = line.split()
    if len(p) > 9 and p[0] in M and p[2] == '10000':
        absacc.setdefault((p[0], p[1]), float(p[4]))
keep = [c for c in cells if absacc[c] > 0.105]
sm = [st.mean(d[s][c] for c in keep) for s in d]
mm = st.mean(sm); se = st.stdev(sm) / math.sqrt(6); t = 2.5705818366147395
with open(f'{OUT}/d_excluding_chance_cells.txt', 'w') as f:
    f.write(f'Cells kept (top-1 > 10.5%): {keep}\nExcluded: {[c for c in cells if c not in keep]}\n')
    f.write(f'Session-mean d over kept cells: {mm:.4f} (95% CI {mm-t*se:.4f} to {mm+t*se:.4f}); exp = {math.exp(mm):.3f} ({math.exp(mm-t*se):.3f} to {math.exp(mm+t*se):.3f})\n')
    f.write('Descriptive only; not a registered analysis.\n')

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

# ---- Figure 1
fig, ax = plt.subplots(figsize=(5.2, 4.2))
lims = (-2.6, 0.15)
ax.plot(lims, lims, color='#888888', ls='--', lw=1, label='Proportional (slope 1)')
for m in M:
    xs, ys = [], []
    for s in d:
        for st_ in ['pruned30', 'pruned50', 'pruned70']:
            x = math.log(mac[(m, st_)]); y = d[s][(m, st_)] + x
            xs.append(x); ys.append(y)
    ax.scatter(xs, ys, s=10, color=COL[m], alpha=0.35, lw=0)
    mx = [math.log(mac[(m, st_)]) for st_ in ['pruned30', 'pruned50', 'pruned70']]
    my = [st.mean(d[s][(m, st_)] for s in d) + x for st_, x in zip(['pruned30', 'pruned50', 'pruned70'], mx)]
    ax.scatter(mx, my, s=34, color=COL[m], edgecolor='white', lw=0.8, zorder=3)
    n = len(xs); xb = sum(xs) / n; yb = sum(ys) / n
    b = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / sum((x - xb) ** 2 for x in xs); a = yb - b * xb
    xx = [min(xs) - 0.05, max(xs) + 0.05]
    ax.plot(xx, [a + b * x for x in xx], color=COL[m], lw=1.6, label=f'{NAME[m]} (slope {b:.3f})')
ax.scatter([0], [0], marker='s', s=26, color='black', zorder=4, label='FP32 TorchScript baseline')
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel('ln(realised MAC ratio)'); ax.set_ylabel('ln(measured energy ratio)')
ax.legend(frameon=False, fontsize=7.5, loc='lower right')
ax.set_title('Energy vs MAC reduction, nine pruned cells, six sessions', fontsize=9)
fig.tight_layout(); fig.savefig(f'{OUT}/figure1_energy_vs_mac.png', dpi=300); fig.savefig(f'{OUT}/figure1_energy_vs_mac.pdf')

# ---- Figure 2
fig, ax = plt.subplots(figsize=(5.2, 4.2))
MK = {'int8': ('D', 'INT8'), 'pruned': ('o', 'Pruned (zero-finetune)'), 'bnrecal': ('^', 'Pruned + BN recalibration')}
seen = set()
for m in M:
    b = m + '_fp32_ts'
    for st_ in ['int8', 'pruned30', 'pruned50', 'pruned70', 'pruned30_bnrecal', 'pruned50_bnrecal', 'pruned70_bnrecal']:
        k = f'{m}_{st_}'
        if k not in S[sess[0]]: continue
        er = gm([math.log(S[s][k][0] / S[s][b][0]) for s in sess])
        kind = 'int8' if st_ == 'int8' else ('bnrecal' if 'bnrecal' in st_ else 'pruned')
        ax.scatter(er, acc[(m, st_)], marker=MK[kind][0], s=36, color=COL[m], edgecolor='white', lw=0.6, zorder=3)
ax.axhline(99, color='#444444', lw=1, ls='--'); ax.text(0.02, 100.5, '99% deployability threshold', fontsize=7.5, color='#444444')
ax.scatter([1], [100], marker='s', s=26, color='black', zorder=4)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=MK[k][0], ls='', color='#555555', label=MK[k][1]) for k in MK]
h += [Line2D([], [], marker='o', ls='', color=COL[m], label=NAME[m]) for m in M]
h += [Line2D([], [], marker='s', ls='', color='black', label='FP32 TorchScript baseline')]
ax.legend(handles=h, frameon=False, fontsize=7.5, loc='center left', bbox_to_anchor=(0.01, 0.52))
ax.set_xlim(0, 1.05); ax.set_ylim(0, 108)
ax.set_xlabel('Energy per image relative to FP32 TorchScript'); ax.set_ylabel('Top-1 accuracy (% of own FP32 reference)')
ax.set_title('Accuracy–energy plane, 18 compressed states (CPU block)', fontsize=9)
fig.tight_layout(); fig.savefig(f'{OUT}/figure2_accuracy_energy.png', dpi=300); fig.savefig(f'{OUT}/figure2_accuracy_energy.pdf')
print('done')
