#!/usr/bin/env python3
"""Unregistered diagnostic (not part of the registered M1 measurement protocol).
FP32-TS speed check for resnet18, mobilenet_v3_small, efficientnet_b0 under
four settings: default, flush-denormal, 1-thread, and a profiler pass.
Not deposited data, not analysed as confirmatory -- speed/engineering diagnostic only.
"""
import time
import torch
import torchvision
from torchvision import transforms

REPO = "/Users/shohan/green-ai-research/green-ai-energy-phase1"
CHECKPOINTS_DIR = f"{REPO}/checkpoints"
DATA_DIR = "/Users/shohan/green-ai-m1/data"
ARCHS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]

WARMUP = 50
TIMED = 500


def load_input():
    ds = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=False,
                                       transform=transforms.ToTensor())
    raw = ds[0][0].unsqueeze(0)
    norm_mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.247, 0.243, 0.261]).view(1, 3, 1, 1)
    return (raw - norm_mean) / norm_std


def load_model(arch):
    ckpt_path = f"{CHECKPOINTS_DIR}/{arch}_fp32_ts.pt"
    model = torch.jit.load(ckpt_path, map_location="cpu")
    model.eval()
    return model


def measure(model, x, warmup, timed):
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        t0 = time.perf_counter()
        for _ in range(timed):
            model(x)
        t1 = time.perf_counter()
    elapsed = t1 - t0
    return timed / elapsed


def main():
    x = load_input()
    results = {}

    print("=== (a) default (4 threads) ===")
    torch.set_num_threads(4)
    for arch in ARCHS:
        model = load_model(arch)
        ips = measure(model, x, WARMUP, TIMED)
        results.setdefault(arch, {})["a_default"] = ips
        print(f"{arch}: {ips:.4f} images/s")

    print("\n=== (b) torch.set_flush_denormal(True) (4 threads) ===")
    torch.set_flush_denormal(True)
    for arch in ARCHS:
        model = load_model(arch)
        ips = measure(model, x, WARMUP, TIMED)
        results.setdefault(arch, {})["b_flush_denormal"] = ips
        print(f"{arch}: {ips:.4f} images/s")
    torch.set_flush_denormal(False)

    print("\n=== (c) torch.set_num_threads(1) ===")
    torch.set_num_threads(1)
    for arch in ARCHS:
        model = load_model(arch)
        ips = measure(model, x, WARMUP, TIMED)
        results.setdefault(arch, {})["c_1thread"] = ips
        print(f"{arch}: {ips:.4f} images/s")
    torch.set_num_threads(4)

    print("\n=== Summary table (images/s) ===")
    header = f"{'arch':<22} {'a_default':>12} {'b_flush_denormal':>18} {'c_1thread':>12}"
    print(header)
    for arch in ARCHS:
        r = results[arch]
        print(f"{arch:<22} {r['a_default']:>12.4f} {r['b_flush_denormal']:>18.4f} {r['c_1thread']:>12.4f}")

    print("\n=== (d) profiler: top 10 ops by self CPU time, default setting only ===")
    torch.set_num_threads(4)
    for arch in ARCHS:
        model = load_model(arch)
        with torch.inference_mode():
            for _ in range(WARMUP):
                model(x)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                for _ in range(50):
                    model(x)
        print(f"\n-- {arch} --")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))


if __name__ == "__main__":
    main()
