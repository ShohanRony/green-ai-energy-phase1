#!/usr/bin/env python3
"""EXPLORATORY (not registered): absolute energy/time/power table, x86-CPU and M1.

One row per platform x condition: mean J/image, mean time/image (ms), mean power (W), and the
SD of each across the 6 sessions. Energy input: same summary.csv files and same
gross_j_per_image_mean / images_per_s_mean columns the registered primary analysis and
analysis/make_figures.py use. Power per session = gross_j_per_image_mean * images_per_s_mean
(same convention as the "Package power (W)" column in analysis/results/table_energy_time_power.csv).

Usage: python3 analysis/exploratory_absolute_table.py <repo_root> <out_dir>
"""
import sys
import csv
import glob
import statistics as st
from pathlib import Path

R = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

NAME = {"resnet18": "ResNet-18", "mobilenet_v3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0"}


def cond_dir(sdir: Path, cond: str) -> Path:
    d = sdir / cond
    if not (d / "summary.csv").is_file():
        d = sdir / f"{cond}_rerun"
    return d


def load_platform(sess_dirs):
    """Return {condition: {'e': [J/image per session], 'ips': [images/s per session]}}"""
    data = {}
    for sdir in sess_dirs:
        for cdir in sorted(sdir.iterdir()):
            if not cdir.is_dir():
                continue
            summary_path = cdir / "summary.csv"
            if not summary_path.is_file():
                continue
            cond = cdir.name[: -len("_rerun")] if cdir.name.endswith("_rerun") else cdir.name
            with open(summary_path, newline="", encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            e = float(row["gross_j_per_image_mean"])
            ips = float(row["images_per_s_mean"])
            data.setdefault(cond, {"e": [], "ips": []})
            data[cond]["e"].append(e)
            data[cond]["ips"].append(ips)
    return data


def sd_or_blank(vals):
    return st.stdev(vals) if len(vals) > 1 else float("nan")


def build_rows(platform_label, data):
    rows = []
    for cond in sorted(data):
        es = data[cond]["e"]
        ipss = data[cond]["ips"]
        time_ms = [1000.0 / ips for ips in ipss]
        power_w = [e * ips for e, ips in zip(es, ipss)]
        rows.append(
            {
                "platform": platform_label,
                "condition": cond,
                "n_sessions": len(es),
                "j_per_image_mean": st.mean(es),
                "j_per_image_sd": sd_or_blank(es),
                "time_ms_mean": st.mean(time_ms),
                "time_ms_sd": sd_or_blank(time_ms),
                "power_w_mean": st.mean(power_w),
                "power_w_sd": sd_or_blank(power_w),
            }
        )
    return rows


x86_sess_dirs = [R / f"results_stage5/cpu/session_{i:02d}" for i in range(1, 7)]
m1_sess_dirs = [R / f"results/m1/session_{i}" for i in range(1, 7)]

x86_data = load_platform(x86_sess_dirs)
m1_data = load_platform(m1_sess_dirs)

rows = build_rows("x86", x86_data) + build_rows("m1", m1_data)

fieldnames = [
    "platform",
    "condition",
    "n_sessions",
    "j_per_image_mean",
    "j_per_image_sd",
    "time_ms_mean",
    "time_ms_sd",
    "power_w_mean",
    "power_w_sd",
]
with open(OUT / "absolute_table_x86_m1.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

# ---- Reproduction check against analysis/results/table_energy_time_power.csv (x86 only) ----
ref_path = R / "analysis/results/table_energy_time_power.csv"
ref = {}
STATE_MAP = {"fp32_ts (baseline)": "fp32_ts"}
with open(ref_path, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        arch_rev = {v: k for k, v in NAME.items()}[r["Architecture"]]
        state = STATE_MAP.get(r["State"], r["State"])
        ref[f"{arch_rev}_{state}"] = (float(r["Images/s"]), float(r["Package power (W)"]))

max_rel_diff_ips = 0.0
max_rel_diff_power = 0.0
checked = 0
for cond, (ref_ips, ref_power) in ref.items():
    if cond not in x86_data:
        continue
    es = x86_data[cond]["e"]
    ipss = x86_data[cond]["ips"]
    my_ips = st.mean(ipss)
    my_power = st.mean(e * ips for e, ips in zip(es, ipss))
    max_rel_diff_ips = max(max_rel_diff_ips, abs(my_ips - ref_ips) / ref_ips)
    max_rel_diff_power = max(max_rel_diff_power, abs(my_power - ref_power) / ref_power)
    checked += 1

with open(OUT / "absolute_table_x86_m1.txt", "w", encoding="utf-8") as f:
    def w(line=""):
        print(line)
        f.write(line + "\n")

    w("EXPLORATORY (not registered): absolute J/image, time/image, power table (x86-CPU and M1)")
    w("Energy input: same summary.csv files / gross_j_per_image_mean, images_per_s_mean columns")
    w("as the registered primary analysis. power_w = gross_j_per_image_mean * images_per_s_mean")
    w("(same convention as the 'Package power (W)' column in analysis/results/table_energy_time_power.csv).")
    w()
    w(f"Reproduction check vs analysis/results/table_energy_time_power.csv (x86, {checked} conditions checked):")
    w(f"  max relative difference, Images/s:        {max_rel_diff_ips:.3e}")
    w(f"  max relative difference, Package power(W): {max_rel_diff_power:.3e}")
    w()
    hdr = f'{"platform":8} {"condition":35} {"n":>2} {"J/img mean":>12} {"J/img sd":>12} {"t/img ms mean":>14} {"t/img ms sd":>12} {"W mean":>10} {"W sd":>10}'
    w(hdr)
    for r in rows:
        w(
            f'{r["platform"]:8} {r["condition"]:35} {r["n_sessions"]:2d} '
            f'{r["j_per_image_mean"]*1000:12.4f} {r["j_per_image_sd"]*1000:12.4f} '
            f'{r["time_ms_mean"]:14.4f} {r["time_ms_sd"]:12.4f} '
            f'{r["power_w_mean"]:10.4f} {r["power_w_sd"]:10.4f}'
        )
    w()
    w("(J/img columns above are in mJ/image for readability; CSV output uses raw J/image.)")
