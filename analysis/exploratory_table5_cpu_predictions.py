#!/usr/bin/env python3
"""EXPLORATORY (not registered): Table 5 pruned rows recomputed from CPU predictions.

analysis/accuracy_table.py's compute_table_rows() loads `{model}_{state}_preds.npy` for every
state, including the zero-finetune pruned states (pruned30/50/70). Those prediction files are
the GPU-measured predictions (results_accuracy/*_preds.npy). CPU-measured predictions also
exist for exactly these 9 cells (results_accuracy/*_cpu_preds.npy, same naming convention as
*_fp32_cpu_preds.npy, already used as the reference). An external referee report ("Referee
report When Fewer MACs Do Not Mean Less Energy", found at ~/Downloads, not in this repo) flags
that Table 5's pruned rows should use these CPU predictions since the energy measurements in
this manuscript's CPU block, and asserts "EfficientNet-B0 becomes 60.30% and 13.33%".

This script recomputes accuracy, Wilson 95% CI, McNemar vs the same fp32_cpu reference, percent
of reference, and deployability tier for all 9 cells from both prediction sources, side by side.
Uses the same wilson_ci / exact_mcnemar / determine_tier functions as analysis/accuracy_table.py
(imported, not reimplemented) so the method is identical to the registered one.

Usage: python3 analysis/exploratory_table5_cpu_predictions.py <repo_root>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accuracy_table import wilson_ci, exact_mcnemar, determine_tier

R = Path(sys.argv[1])
ACC_DIR = R / "results_accuracy"

MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
STATES = ["pruned30", "pruned50", "pruned70"]

labels = np.load(ACC_DIR / "labels.npy")
n = len(labels)

print("EXPLORATORY (not registered): Table 5 pruned rows, GPU predictions (current/old) vs")
print("CPU predictions (new, available but not currently used for these 9 cells)")
print(f"n = {n} (CIFAR-10 test set)")
print()

hdr = (
    f'{"model":20s} {"state":10s} '
    f'{"old_acc%":>9s} {"new_acc%":>9s} '
    f'{"old_%ref":>9s} {"new_%ref":>9s} '
    f'{"old_tier":>15s} {"new_tier":>15s} '
    f'{"n_pred_diff":>11s}'
)
print(hdr)

for model in MODELS:
    ref = np.load(ACC_DIR / f"{model}_fp32_cpu_preds.npy")
    ref_correct_arr = ref == labels
    ref_acc = ref_correct_arr.sum() / n

    for state in STATES:
        gpu_preds = np.load(ACC_DIR / f"{model}_{state}_preds.npy")
        cpu_preds = np.load(ACC_DIR / f"{model}_{state}_cpu_preds.npy")

        old_corr = gpu_preds == labels
        new_corr = cpu_preds == labels
        old_acc = old_corr.sum() / n
        new_acc = new_corr.sum() / n
        old_lo, old_hi = wilson_ci(int(old_corr.sum()), n)
        new_lo, new_hi = wilson_ci(int(new_corr.sum()), n)
        old_pct_ref = old_acc / ref_acc * 100.0
        new_pct_ref = new_acc / ref_acc * 100.0
        old_b, old_c, old_p = exact_mcnemar(old_corr, ref_correct_arr)
        new_b, new_c, new_p = exact_mcnemar(new_corr, ref_correct_arr)
        old_tier = determine_tier(old_acc, old_lo, old_hi, ref_acc)
        new_tier = determine_tier(new_acc, new_lo, new_hi, ref_acc)
        n_diff_preds = int((gpu_preds != cpu_preds).sum())

        print(
            f'{model:20s} {state:10s} '
            f'{old_acc*100:9.4f} {new_acc*100:9.4f} '
            f'{old_pct_ref:9.4f} {new_pct_ref:9.4f} '
            f'{old_tier:>15s} {new_tier:>15s} '
            f'{n_diff_preds:11d}'
        )
        print(
            f'{"":20s} {"":10s} '
            f'  Wilson old [{old_lo:.4f},{old_hi:.4f}]  Wilson new [{new_lo:.4f},{new_hi:.4f}]  '
            f'McNemar old p={old_p:.4e} (b={old_b},c={old_c})  McNemar new p={new_p:.4e} (b={new_b},c={new_c})'
        )
