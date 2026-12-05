#!/usr/bin/env python3
"""Table 5 _bnrecal rows recomputed from the newly-committed CPU predictions.

analysis/accuracy_table.py's PRIMARY_STATES includes the 3 _bnrecal states per architecture
and currently loads `{model}_{state}_preds.npy` (GPU/CUDA) for them. CPU-measured predictions
now exist (results_accuracy/*_bnrecal_cpu_preds.npy, scripts/eval_bnrecal_cpu.py). Recomputes
accuracy, Wilson 95% CI, McNemar vs the same fp32_cpu reference, percent of reference, and
deployability tier for all 9 _bnrecal cells from both prediction sources, side by side, using
the same wilson_ci / exact_mcnemar / determine_tier functions as analysis/accuracy_table.py
(imported, not reimplemented).

Usage: python3 analysis/table5_bnrecal_cpu_predictions.py <repo_root>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accuracy_table import wilson_ci, exact_mcnemar, determine_tier

R = Path(sys.argv[1])
ACC_DIR = R / "results_accuracy"

MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
STATES = ["pruned30_bnrecal", "pruned50_bnrecal", "pruned70_bnrecal"]
BNRECAL_SKIP = {
    ("mobilenet_v3_small", "pruned50_bnrecal"),
    ("mobilenet_v3_small", "pruned70_bnrecal"),
    ("efficientnet_b0", "pruned70_bnrecal"),
}

labels = np.load(ACC_DIR / "labels.npy")
n = len(labels)

lines = []


def emit(line=""):
    print(line)
    lines.append(line)


emit("Table 5 _bnrecal rows, GPU predictions (current/old) vs CPU predictions (new)")
emit(f"n = {n} (CIFAR-10 test set)")
emit()

hdr = (
    f'{"model":20s} {"state":18s} '
    f'{"old_acc%":>9s} {"new_acc%":>9s} '
    f'{"old_%ref":>9s} {"new_%ref":>9s} '
    f'{"old_tier":>15s} {"new_tier":>15s} '
    f'{"n_pred_diff":>11s} {"skipped(D-logged)":>18s}'
)
emit(hdr)

for model in MODELS:
    ref = np.load(ACC_DIR / f"{model}_fp32_cpu_preds.npy")
    ref_correct_arr = ref == labels
    ref_acc = ref_correct_arr.sum() / n

    for state in STATES:
        skip_tag = "yes" if (model, state) in BNRECAL_SKIP else ""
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

        emit(
            f'{model:20s} {state:18s} '
            f'{old_acc*100:9.4f} {new_acc*100:9.4f} '
            f'{old_pct_ref:9.4f} {new_pct_ref:9.4f} '
            f'{old_tier:>15s} {new_tier:>15s} '
            f'{n_diff_preds:11d} {skip_tag:>18s}'
        )
        emit(
            f'{"":20s} {"":18s} '
            f'  Wilson old [{old_lo:.4f},{old_hi:.4f}]  Wilson new [{new_lo:.4f},{new_hi:.4f}]  '
            f'McNemar old p={old_p:.4e} (b={old_b},c={old_c})  McNemar new p={new_p:.4e} (b={new_b},c={new_c})'
        )

out_path = R / "analysis/results/table5_bnrecal_cpu_predictions.txt"
out_path.write_text("\n".join(lines) + "\n")
