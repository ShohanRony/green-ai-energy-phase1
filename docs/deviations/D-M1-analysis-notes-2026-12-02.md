# Deviation/interpretation notes: M1 registered analysis (recorded 2026-12-02)

Notes from running the registered H2 analysis on the M1 block (commit
4375dfb, "M1 registered analysis outputs (same scripts, M1 input)") and the
unregistered FP32 speed diagnostic that followed it (commit a66125d).

(1) `run_sensitivity_part2_m1.R` was not created. `run_sensitivity_part2.R`
depends on x86-only instrumentation that has no M1 equivalent: the
package-0/psys RAPL split (`pkg_gross`/`psys_gross` columns in
`condition_energy_specs.csv`) and the `thermal_pkg_throttle_count_delta`
counter used for the A11 throttle audit. M1 has a single powermetrics
`CPU Power` channel (no package/psys split) and a frequency+pressure-based
thermal guard (Amendment A13), not a throttle-count delta. A path-only copy
of this script would either crash on missing columns or require fabricating
data to run; neither was done. This has no effect on the primary H2 result:
the primary test, mixed-model cross-check, per-architecture slopes, D2r1,
D3r1 and the Table-4 ratios all come from `run_h2_primary.R` and
`run_sensitivity_part1.R`, both of which were run on M1 data unmodified.

(2) `condition_energy_m1.csv` required one documented, non-script fix.
`scripts/extract_condition_energy.py` reads condition names from each
session's `session_log.json` `order` list, not its `conditions` list. For
M1 session 1, `order` contains `efficientnet_b0_pruned50_bnrecal` (the
original attempt, which crashed before writing `summary.csv`), not
`efficientnet_b0_pruned50_bnrecal_rerun` (the successful rerun that
actually produced data). The extraction therefore silently omitted that
one row. It was added back as a single CSV row using the rerun's real,
already-committed `gross_j_per_image_mean` value (0.2984935928436105) --
not fabricated, not re-derived -- so that D3r1's
`efficientnet_b0_pruned50_bnrecal` pair and the corresponding Table-4 row
have the full n=6 across sessions instead of n=5. The script itself was
not changed.

The manually restored row in (2) is now reproduced by the fixed extraction script (9052672435d367ff210d15eb69f7cf0d755e9e5).

(3) `mobilenet_v3_small_int8` is structurally absent from the M1 Table-4
output. This is the pre-registered exclusion (`mobilenet_v3_small` INT8 is
structurally missing under qnnpack on M1 -- see A13 and
`M1_STRUCTURAL_EXCLUSIONS` in `scripts/m1/m1_session_runner.py`), not an
extraction omission. x86's `condition_energy.csv` has 24 conditions/session
(144 rows); M1's has 23/session (138 base rows, 139 after fix (2) above).

(4) Unregistered diagnostic (a66125d + `backend_config_and_x86_profile.txt`
in this commit): the standard PyTorch 2.7.1 macOS arm64 wheel has
`USE_MKLDNN=OFF` (`torch.backends.mkldnn.is_available()` is `False`), so
every M1 FP32 convolution ran via `aten::_slow_conv2d_forward`, with
depthwise/grouped convolutions (MobileNetV3, EfficientNet) executed
per-channel through that unoptimized path -- consistent with the very high
call counts (120k-337k) seen in the profiler. x86's PyTorch 2.7.1 build has
`USE_MKLDNN=ON` and dispatches most (not all) convolutions through
`aten::mkldnn_convolution` (oneDNN) instead. This is the direct explanation
for M1's comparatively low FP32 throughput on MobileNetV3/EfficientNet (32.8
and 11.9 images/s respectively at 4 threads, vs. 183.3 for resnet18) and
contributes to the very low M1 INT8/FP32-TS energy ratio seen in Table 4
(0.0244 for `efficientnet_b0_int8`) -- the FP32-TS baseline those INT8
ratios are measured against is itself unusually slow on M1 for exactly this
reason. The registered session data (sessions 1-6, commits 32a757b through
8c6e194) and the registered analysis outputs (commit 4375dfb) are
unchanged; this is reported as interpretation of already-registered
numbers, not a correction to them.
