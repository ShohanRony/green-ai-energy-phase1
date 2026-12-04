#!/usr/bin/env python3
"""EXPLORATORY (not registered): channel structure of pruned checkpoints.

For every pruned, zero-finetune checkpoint (3 architectures x pruned30/50/70), lists every
Conv2d layer's out_channels next to the baseline's, and reports per model/state: how many
layers have out_channels not divisible by 8 (and by 4), the minimum out_channels, and any
layer left with 1-3 channels. Also computes exact MACs via thop.profile on a 1x3x32x32 input
(same input shape used throughout this repo, e.g. prune_decision_checkpoint.py) and compares
the realized MAC reduction against scripts/extract_h2_input.py's registered MAC_REDUCTIONS
table, flagging any difference over 1%.

The committed checkpoints (checkpoints/<arch>_pruned{30,50,70}.pt) are saved as traced
TorchScript modules, which do not support forward hooks (needed by thop) or register_buffer
(so thop cannot profile them directly). This script reconstructs the pruned models as plain
eager nn.Modules using the exact same deterministic procedure materialize_checkpoints.py used
(torch_pruning MagnitudePruner, seed 2026, same pruning_ratio, same ignored final layer) and
VERIFIES every reconstructed Conv2d's out_channels matches the committed checkpoint's
out_channels exactly, per layer, before trusting the reconstruction for MAC counting. If any
mismatch is found it is reported, not silently ignored.

Usage: python3 analysis/exploratory_channel_structure.py <repo_root>
"""
import copy
import sys
from pathlib import Path

import torch
import torch_pruning as tp
from thop import profile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_baseline import build_model

R = Path(sys.argv[1])
CKPT = R / "checkpoints"

MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
STATES = ["pruned30", "pruned50", "pruned70"]
RATIO_OF_STATE = {"pruned30": 0.3, "pruned50": 0.5, "pruned70": 0.7}

FINAL_LAYER = {
    "resnet18": lambda m: m.fc,
    "mobilenet_v3_small": lambda m: m.classifier[3],
    "efficientnet_b0": lambda m: m.classifier[1],
}

MAC_REDUCTIONS = {
    "resnet18": {"pruned30": 0.516, "pruned50": 0.748, "pruned70": 0.910},
    "mobilenet_v3_small": {"pruned30": 0.467, "pruned50": 0.691, "pruned70": 0.868},
    "efficientnet_b0": {"pruned30": 0.484, "pruned50": 0.712, "pruned70": 0.881},
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def committed_channels(path):
    m = torch.jit.load(str(path), map_location="cpu")
    m.eval()
    return {n: int(mod.weight.shape[0]) for n, mod in m.named_modules() if getattr(mod, "original_name", "") == "Conv2d"}


def macs(model, example_inputs):
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    with torch.no_grad():
        m, _ = profile(model_cpu, inputs=(example_inputs.to("cpu"),), verbose=False)
    return float(m)


print("EXPLORATORY (not registered): channel structure and exact MACs of pruned checkpoints")
print("Input shape: 1x3x32x32 (same as prune_decision_checkpoint.py's example_inputs)")
print(f"Device for reconstruction (deterministic seed 2026): {DEVICE}")
print("MACs via thop.profile on eager reconstructions, verified channel-identical to the committed TorchScript checkpoints.")
print()

for model_name in MODELS:
    torch.manual_seed(2026)
    example_inputs = torch.randn(1, 3, 32, 32, device=DEVICE)

    base = build_model(model_name)
    base.load_state_dict(torch.load(CKPT / f"{model_name}_fp32.pt", map_location="cpu", weights_only=True))
    base = base.to(DEVICE).eval()
    base_ch = {n: int(m.out_channels) for n, m in base.named_modules() if isinstance(m, torch.nn.Conv2d)}
    base_macs = macs(base, example_inputs)

    print(f"=== {model_name} (baseline MACs = {base_macs:,.0f}, {len(base_ch)} conv layers) ===")

    for state in STATES:
        ratio = RATIO_OF_STATE[state]
        pruned = copy.deepcopy(base)
        imp = tp.importance.MagnitudeImportance(p=2)
        pruner = tp.pruner.MagnitudePruner(
            pruned, example_inputs, importance=imp, pruning_ratio=ratio,
            ignored_layers=[FINAL_LAYER[model_name](pruned)],
        )
        pruner.step()
        recon_ch = {n: int(m.out_channels) for n, m in pruned.named_modules() if isinstance(m, torch.nn.Conv2d)}

        committed_path = CKPT / f"{model_name}_{state}.pt"
        comm_ch = committed_channels(committed_path)
        mismatches = [n for n in set(recon_ch) | set(comm_ch) if recon_ch.get(n) != comm_ch.get(n)]
        if mismatches:
            print(f"  {state}: *** RECONSTRUCTION MISMATCH vs committed checkpoint, layers: {mismatches} ***")
            print(f"  {state}: MACs/channel report below uses the COMMITTED checkpoint's channel counts, not the mismatched reconstruction.")
            p_ch = comm_ch
            p_macs = None  # cannot trust reconstruction for MACs either
        else:
            p_ch = recon_ch
            p_macs = macs(pruned, example_inputs)

        not_div8 = sum(1 for c in p_ch.values() if c % 8 != 0)
        not_div4 = sum(1 for c in p_ch.values() if c % 4 != 0)
        min_ch = min(p_ch.values()) if p_ch else None
        tiny_layers = [(n, c) for n, c in p_ch.items() if 1 <= c <= 3]

        print(f"  {state}:" if not mismatches else f"  {state} (continued):")
        print(f"    layers (pruned vs baseline), out_channels:")
        for n in base_ch:
            print(f"      {n}: baseline={base_ch[n]}  pruned={p_ch.get(n, 'MISSING')}  (reconstruction={'OK' if n not in mismatches else 'MISMATCH'})")
        print(f"    layers not divisible by 8: {not_div8} / {len(p_ch)}")
        print(f"    layers not divisible by 4: {not_div4} / {len(p_ch)}")
        print(f"    minimum out_channels: {min_ch}")
        print(f"    layers with 1-3 channels: {tiny_layers if tiny_layers else 'none'}")

        if p_macs is not None:
            realized_red = 1.0 - p_macs / base_macs
            registered_red = MAC_REDUCTIONS[model_name][state]
            rel_diff_pct = abs(realized_red - registered_red) / registered_red * 100.0
            flag = " <<< FLAG >1%" if rel_diff_pct > 1.0 else ""
            print(f"    MACs: baseline={base_macs:,.0f}  pruned={p_macs:,.0f}  realized_reduction={realized_red:.6f}")
            print(f"    registered MAC_REDUCTIONS[{model_name!r}][{state!r}] = {registered_red:.6f}")
            print(f"    relative difference: {rel_diff_pct:.4f}%{flag}")
        else:
            print("    MACs: not computed (reconstruction mismatch, see above)")
        print()
