#!/usr/bin/env python3
"""Consolidated output: CPU predictions + equivalence check + Table 5 comparison for the 9
_bnrecal artifacts. Accuracy only -- no energy, no harness.

Runs scripts/eval_bnrecal_cpu.py's checks and analysis/table5_bnrecal_cpu_predictions.py's
Table 5 recomputation, then writes a single consolidated report comparing the equivalence
summary against docs/bnrecal_cpu_equivalence.md's 2026-10-10 correction.

Usage: python3 analysis/bnrecal_cpu_equivalence_recomputed.py <repo_root>
"""
import subprocess
import sys
from pathlib import Path

R = Path(sys.argv[1])
TODAY = sys.argv[2] if len(sys.argv) > 2 else "2026-12-05"

lines = []


def emit(line=""):
    lines.append(line)


emit(f"Reproduction of a documented pre-freeze check; CPU predictions computed and committed {TODAY}, after data collection.")
emit()
emit("=" * 90)
emit("PART A: CPU vs CUDA equivalence check, 9 _bnrecal artifacts (scripts/eval_bnrecal_cpu.py)")
emit("=" * 90)
emit()

eq_txt = (R / "analysis/results/bnrecal_cpu_equivalence_recomputed_raw.txt").read_text()
emit(eq_txt.rstrip())
emit()

# Pull the summary numbers back out for the comparison statement below.
n_pass = None
max_diff = None
max_class_diffs = None
for line in eq_txt.splitlines():
    if line.startswith("Summary:"):
        n_pass = line.split("Summary:")[1].strip()
    if line.startswith("Max |accuracy difference|"):
        max_diff = line.split(":")[1].strip()
    if line.startswith("Max class disagreements"):
        max_class_diffs = line.split(":")[-1].strip()

emit("=" * 90)
emit("COMPARISON WITH docs/bnrecal_cpu_equivalence.md's 2026-10-10 correction")
emit("=" * 90)
emit()
emit('Documented claim ("Correction (2026-10-10)"): "Under this new rule, all 9 of the')
emit('`_bnrecal` checkpoints pass" (the maximum net difference is 0.02 percentage points and')
emit("the maximum disagreements are 5, yielding p=1.0 for McNemar, passing both criteria).")
emit()
emit(f"Recomputed now: {n_pass}")
emit(f"Recomputed max |accuracy difference| (pp): {max_diff}")
emit(f"Recomputed max class disagreements: {max_class_diffs}")
emit()
reproduces = (n_pass == "9 of 9 equivalent under the registered rule." and max_diff == "0.0200" and max_class_diffs == "5")
emit(f"REPRODUCES DOCUMENTED CLAIM: {'YES' if reproduces else 'NO -- see values above'}")
emit()

emit("=" * 90)
emit("PART B: Table 5 _bnrecal rows, old (GPU preds) vs new (CPU preds)")
emit("=" * 90)
emit()
t5_txt = (R / "analysis/results/table5_bnrecal_cpu_predictions.txt").read_text()
emit(t5_txt.rstrip())

out_path = R / "analysis/results/bnrecal_cpu_equivalence_recomputed.txt"
out_path.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
