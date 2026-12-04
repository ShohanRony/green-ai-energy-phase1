#!/usr/bin/env python3
"""x86-CPU block session runner (BLOCK I item 3). Orchestrates one session's worth of
conditions for the CPU block design registered in stage5_analysis_plan.md A7r1(e):
FP32-TorchScript (baseline), FP32-eager, INT8 (fbgemm), pruned30/50/70, each paired with
its _bnrecal counterpart where meaningful. Condition order is randomised per session using
a registered seed rule (see CONDITION_SEED_BASE below) -- unlike the original Stage 4b
main sessions, which ran conditions in a fixed sequence (a known limitation, D-logged in
stage5_analysis_plan.md's section 4 serial-reps discussion).

This script only orchestrates -- it shells out to pilot.py for the actual measurement,
exactly once per condition. It does not implement any measurement logic itself.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pilot import check_ac_power

# New seed family, distinct from the standing checkpoint seed (2026), the P8 campaign's
# 1001-1003, and series R's 2000+N (A8r1) -- same reasoning A8r1 gave for choosing its own
# family: never confusable with another family's provenance.
CONDITION_SEED_BASE = 3000

BNRECAL_SKIP = {
    # Known-collapsed per docs/bnrecal_cpu_equivalence.md -- recalibration produces zero
    # recovery (single-class prediction before and after). Excluded from the default
    # condition list as "not meaningful"; callers can override via --include-collapsed-bnrecal.
    ('mobilenet_v3_small', 'pruned50'),
    ('mobilenet_v3_small', 'pruned70'),
    ('efficientnet_b0', 'pruned70'),
}


def conditions_for(arch, include_collapsed_bnrecal=False):
    """The x86-CPU block's fixed condition list for one architecture, per A7r1(e)."""
    conds = ['fp32_ts', 'fp32_eager', 'int8', 'pruned30', 'pruned50', 'pruned70']
    for ratio in ('pruned30', 'pruned50', 'pruned70'):
        if include_collapsed_bnrecal or (arch, ratio) not in BNRECAL_SKIP:
            conds.append(f'{ratio}_bnrecal')
    return conds


def session_order(session_n, architectures, include_collapsed_bnrecal=False):
    """Deterministic, reproducible shuffle of (arch, condition) pairs for one session.
    Same (session_n, architectures) always produces the same order -- the point of a
    registered seed rule is that the order is fixed before the session runs, not chosen
    after seeing anything."""
    pairs = [(arch, c) for arch in architectures
             for c in conditions_for(arch, include_collapsed_bnrecal)]
    rng = random.Random(CONDITION_SEED_BASE + session_n)
    rng.shuffle(pairs)
    return pairs


def get_system_uptime():
    return float(Path('/proc/uptime').read_text().split()[0])


def checkpoint_for(arch, condition):
    """Return the checkpoint filename for an (arch, condition) pair, or None if eager."""
    if condition == 'fp32_eager':
        return None
    if condition == 'fp32_ts':
        return f'{arch}_fp32_ts.pt'
    if condition == 'int8':
        return f'{arch}_int8.pt'
    return f'{arch}_{condition}.pt'


def pilot_args_for_path(arch, checkpoint_path, out_dir, size=32, threads=4):
    """Translate one (arch, checkpoint_path) pair into the pilot.py invocation that measures
    it. checkpoint_path is the exact path to pass to --checkpoint, or None for eager (fresh
    model, no checkpoint). size/threads default to the registered Stage 5 values (32 px,
    4 threads, matching pilot.py's own --threads default) -- with both left at default, the
    argument list is unchanged from before size/threads existed. --threads is only added to
    the argument list when it differs from pilot.py's default of 4, so the registered Stage 5
    invocation is untouched."""
    args = ['--device', 'cpu', '--out', str(out_dir), '--cpu-affinity', 'pcores',
            '--sizes', str(size), '--batches', '1',
            '--max-uptime-min', '180',
            '--arch', arch]
    if threads != 4:
        args += ['--threads', str(threads)]
    if checkpoint_path is not None:
        args += ['--checkpoint', str(checkpoint_path)]
    return args


def pilot_args_for(arch, condition, out_dir, checkpoints_dir, size=32, threads=4):
    """Translate one (arch, condition) pair into the pilot.py invocation that measures it.
    Always passes --arch {arch} for every condition. fp32_eager builds fresh; every other
    condition loads a checkpoint from checkpoints_dir, named by checkpoint_for()."""
    ckpt_name = checkpoint_for(arch, condition)
    ckpt_path = str(Path(checkpoints_dir) / ckpt_name) if ckpt_name is not None else None
    return pilot_args_for_path(arch, ckpt_path, out_dir, size, threads)


def default_runner(pilot_py, python_exe, args):
    """Production path: actually invoke pilot.py as a subprocess. Replaced with a stub in
    tests -- this function is the only place a real measurement would be launched from."""
    return subprocess.run([python_exe, str(pilot_py)] + args, check=True)


def preflight_checkpoints(architectures, checkpoints_dir, include_collapsed_bnrecal=False):
    """Verify that every non-eager checkpoint for the session exists and loads with torch.jit.load."""
    import torch
    checkpoints_dir = Path(checkpoints_dir)
    for arch in architectures:
        for cond in conditions_for(arch, include_collapsed_bnrecal):
            ckpt_name = checkpoint_for(arch, cond)
            if ckpt_name is None:
                continue
            ckpt_path = checkpoints_dir / ckpt_name
            if not ckpt_path.is_file():
                raise RuntimeError(f"Required checkpoint file missing: {ckpt_path}")
            try:
                torch.jit.load(str(ckpt_path), map_location='cpu')
            except Exception as e:
                raise RuntimeError(f"Checkpoint failed torch.jit.load: {ckpt_path} ({e})")


# ===================================================================================
# E1 (exploratory, pre-registered in docs/exploratory_E1_plan.md -- do not edit that
# file from here; this is the implementation of its section 2 condition list).
# ===================================================================================

# Distinct seed family from CONDITION_SEED_BASE (3000, Stage 5), the checkpoint seed
# (2026), and the P8/series-R families -- same reasoning as CONDITION_SEED_BASE's own
# comment: never confusable with another family's provenance.
E1_SEED_BASE = 5000

# Exactly the 25 conditions in docs/exploratory_E1_plan.md section 2 -- name, checkpoint
# path (relative to the repo root; None = eager/no checkpoint), size, threads. This list
# itself is the single source of truth; nothing here should diverge from the plan.
E1_CONDITIONS = [
    # Alignment (3): aligned, near-twin (both in models/, not checkpoints/), and the
    # existing misaligned pruned30 (secondary; also serves as the resnet18 _ft twin).
    dict(name='resnet18_pruned30_aligned', arch='resnet18',
         checkpoint='models/resnet18_pruned30_aligned.pt', size=32, threads=4),
    dict(name='resnet18_pruned30_near_twin', arch='resnet18',
         checkpoint='models/resnet18_pruned30_near_twin.pt', size=32, threads=4),
    dict(name='resnet18_pruned30', arch='resnet18',
         checkpoint='checkpoints/resnet18_pruned30.pt', size=32, threads=4),
    # Baselines at 32 px / 4 threads (3).
    dict(name='resnet18_fp32_ts', arch='resnet18',
         checkpoint='checkpoints/resnet18_fp32_ts.pt', size=32, threads=4),
    dict(name='mobilenet_v3_small_fp32_ts', arch='mobilenet_v3_small',
         checkpoint='checkpoints/mobilenet_v3_small_fp32_ts.pt', size=32, threads=4),
    dict(name='efficientnet_b0_fp32_ts', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_fp32_ts.pt', size=32, threads=4),
    # Fine-tuned weights (3) and their non-ft twins not already covered above (2).
    dict(name='resnet18_pruned30_ft', arch='resnet18',
         checkpoint='checkpoints/resnet18_pruned30_ft.pt', size=32, threads=4),
    dict(name='mobilenet_v3_small_pruned30_ft', arch='mobilenet_v3_small',
         checkpoint='checkpoints/mobilenet_v3_small_pruned30_ft.pt', size=32, threads=4),
    dict(name='efficientnet_b0_pruned30_ft', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_pruned30_ft.pt', size=32, threads=4),
    dict(name='mobilenet_v3_small_pruned30', arch='mobilenet_v3_small',
         checkpoint='checkpoints/mobilenet_v3_small_pruned30.pt', size=32, threads=4),
    dict(name='efficientnet_b0_pruned30', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_pruned30.pt', size=32, threads=4),
    # Resolution (12): resnet18 and efficientnet_b0, fp32_ts and pruned30, at 64/128/224 px.
    dict(name='resnet18_fp32_ts_64px', arch='resnet18',
         checkpoint='checkpoints/resnet18_fp32_ts.pt', size=64, threads=4),
    dict(name='resnet18_fp32_ts_128px', arch='resnet18',
         checkpoint='checkpoints/resnet18_fp32_ts.pt', size=128, threads=4),
    dict(name='resnet18_fp32_ts_224px', arch='resnet18',
         checkpoint='checkpoints/resnet18_fp32_ts.pt', size=224, threads=4),
    dict(name='resnet18_pruned30_64px', arch='resnet18',
         checkpoint='checkpoints/resnet18_pruned30.pt', size=64, threads=4),
    dict(name='resnet18_pruned30_128px', arch='resnet18',
         checkpoint='checkpoints/resnet18_pruned30.pt', size=128, threads=4),
    dict(name='resnet18_pruned30_224px', arch='resnet18',
         checkpoint='checkpoints/resnet18_pruned30.pt', size=224, threads=4),
    dict(name='efficientnet_b0_fp32_ts_64px', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_fp32_ts.pt', size=64, threads=4),
    dict(name='efficientnet_b0_fp32_ts_128px', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_fp32_ts.pt', size=128, threads=4),
    dict(name='efficientnet_b0_fp32_ts_224px', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_fp32_ts.pt', size=224, threads=4),
    dict(name='efficientnet_b0_pruned30_64px', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_pruned30.pt', size=64, threads=4),
    dict(name='efficientnet_b0_pruned30_128px', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_pruned30.pt', size=128, threads=4),
    dict(name='efficientnet_b0_pruned30_224px', arch='efficientnet_b0',
         checkpoint='checkpoints/efficientnet_b0_pruned30.pt', size=224, threads=4),
    # Threads (2): resnet18 fp32_ts and pruned30 at 1 thread, 32 px.
    dict(name='resnet18_fp32_ts_1thread', arch='resnet18',
         checkpoint='checkpoints/resnet18_fp32_ts.pt', size=32, threads=1),
    dict(name='resnet18_pruned30_1thread', arch='resnet18',
         checkpoint='checkpoints/resnet18_pruned30.pt', size=32, threads=1),
]
assert len(E1_CONDITIONS) == 25, f"E1_CONDITIONS must have exactly 25 entries, has {len(E1_CONDITIONS)}"
assert len({c['name'] for c in E1_CONDITIONS}) == 25, "E1_CONDITIONS names must be unique"


def e1_session_order(session_n):
    """Deterministic, reproducible shuffle of the 25 E1 conditions for one session.
    Same session_n always produces the same order (seed = E1_SEED_BASE + session_n)."""
    conds = list(E1_CONDITIONS)
    rng = random.Random(E1_SEED_BASE + session_n)
    rng.shuffle(conds)
    return conds


def e1_preflight_checkpoints(repo_root='.'):
    """Verify every E1 checkpoint exists and loads with torch.jit.load."""
    import torch
    repo_root = Path(repo_root)
    for cond in E1_CONDITIONS:
        ckpt_path = repo_root / cond['checkpoint']
        if not ckpt_path.is_file():
            raise RuntimeError(f"Required E1 checkpoint missing: {ckpt_path}")
        try:
            torch.jit.load(str(ckpt_path), map_location='cpu')
        except Exception as e:
            raise RuntimeError(f"E1 checkpoint failed torch.jit.load: {ckpt_path} ({e})")


def run_e1_session(session_n, out_base, repo_root='.',
                    runner=default_runner, python_exe=sys.executable,
                    pilot_py=None, skip_ac_check=False,
                    governor_check=None, uptime_fn=None,
                    checkpoint_preflight=None):
    """E1 session runner -- same guards, void/rerun rule, and pilot.py settings as Stage 5
    (run_session above), applied to the fixed 25-condition E1 list instead of Stage 5's
    arch x condition grid. Writes to out_base (results_e1/session_0N/), never
    results_stage5/. Does not touch run_session or its tests."""
    if uptime_fn is None:
        uptime_fn = get_system_uptime
    uptime_s = uptime_fn()
    if uptime_s > 30 * 60:
        raise RuntimeError(f'System uptime is {uptime_s/60:.1f} min (> 30 min) -- reboot and start within 30 min.')

    repo_root = Path(repo_root)
    if pilot_py is None:
        pilot_py = repo_root / 'pilot.py'

    if governor_check is None:
        from pilot import check_governor
        governor_check = check_governor
    governor_check()

    if checkpoint_preflight is None:
        checkpoint_preflight = e1_preflight_checkpoints
    checkpoint_preflight(repo_root)

    out_base = Path(out_base)
    assert 'results_stage5' not in str(out_base), \
        f"E1 output path must never point at results_stage5: {out_base}"
    out_base.mkdir(parents=True, exist_ok=True)

    if not skip_ac_check and not check_ac_power():
        raise RuntimeError('AC power is not connected -- refusing to start an E1 session '
                            '(same D26 precondition as Stage 5).')

    order = e1_session_order(session_n)
    log = {'session': session_n, 'seed': E1_SEED_BASE + session_n,
           'session_start_uptime_s': uptime_s,
           'order': [c['name'] for c in order], 'conditions': []}

    void_log = {'session': session_n, 'voids': []}
    reruns = []
    void_count = 0

    def process_condition(cond, is_rerun=False):
        nonlocal void_count
        label = cond['name'] + ('_rerun' if is_rerun else '')
        cond_out = out_base / label
        ckpt_path = repo_root / cond['checkpoint'] if cond['checkpoint'] is not None else None
        args = pilot_args_for_path(cond['arch'], ckpt_path, cond_out,
                                    size=cond['size'], threads=cond['threads'])

        crashed = False
        try:
            runner(pilot_py, python_exe, args)
        except subprocess.CalledProcessError:
            crashed = True

        if not skip_ac_check and not check_ac_power():
            raise RuntimeError('AC power lost mid-session -- aborting session.')

        flagged = False
        if not crashed:
            import csv
            csv_path = cond_out / 'windows.csv'
            if not csv_path.exists():
                raise RuntimeError(f"windows.csv is missing in {cond_out}")
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                if 'thermal_flag' not in reader.fieldnames:
                    raise RuntimeError(f"thermal_flag column missing from {csv_path}")
                for row in reader:
                    if row.get('phase') in {"a1", "a2"} and int(row['repeat']) > 0:
                        flag_val = row.get('thermal_flag', '')
                        if not flag_val:
                            raise RuntimeError(f"Evaluation missing (empty thermal_flag) in {csv_path}")
                        if flag_val == 'True':
                            flagged = True
                            break

        if crashed or flagged:
            void_log['voids'].append({'condition': cond['name'], 'crashed': crashed, 'thermal_flagged': flagged})
            void_count += 1
            if void_count > 2:
                (out_base / 'void_log.json').write_text(json.dumps(void_log, indent=2))
                raise RuntimeError(f"Session voided: more than 2 voided conditions ({void_count}).")
            if not is_rerun:
                reruns.append(cond)
        else:
            log['conditions'].append(label)

    for cond in order:
        process_condition(cond, is_rerun=False)

    for cond in reruns:
        process_condition(cond, is_rerun=True)

    (out_base / 'session_log.json').write_text(json.dumps(log, indent=2))
    (out_base / 'void_log.json').write_text(json.dumps(void_log, indent=2))
    return log


def e1_dry_run(session_n, out_base, repo_root='.'):
    """Print the ordered condition list and full pilot.py argument list for one E1 session.
    Runs no measurement -- does not call pilot.py, does not touch the filesystem beyond
    what the caller already has. out_base is the session's own output directory (e.g.
    results_e1/session_01), exactly as run_e1_session() expects it -- no session subfolder
    is appended here, so a dry run's printed paths match the real run's paths exactly."""
    repo_root = Path(repo_root)
    order = e1_session_order(session_n)
    lines = [f'=== E1 dry run: session {session_n} (seed {E1_SEED_BASE + session_n}) ===']
    for i, cond in enumerate(order, 1):
        cond_out = Path(out_base) / cond['name']
        ckpt_path = repo_root / cond['checkpoint'] if cond['checkpoint'] is not None else None
        args = pilot_args_for_path(cond['arch'], ckpt_path, cond_out,
                                    size=cond['size'], threads=cond['threads'])
        lines.append(f'{i:2d}. {cond["name"]}')
        lines.append('    pilot.py ' + ' '.join(args))
    return '\n'.join(lines)


def run_session(session_n, architectures, out_base, checkpoints_dir,
                 runner=default_runner, python_exe=sys.executable,
                 pilot_py=None, skip_ac_check=False, include_collapsed_bnrecal=False,
                 governor_check=None, uptime_fn=None,
                 checkpoint_preflight=None):
    if uptime_fn is None:
        uptime_fn = get_system_uptime
    uptime_s = uptime_fn()
    if uptime_s > 30 * 60:
        raise RuntimeError(f'System uptime is {uptime_s/60:.1f} min (> 30 min) -- reboot and start within 30 min.')

    if pilot_py is None:
        pilot_py = Path(__file__).resolve().parent.parent / 'pilot.py'
    
    if governor_check is None:
        from pilot import check_governor
        governor_check = check_governor
    governor_check()

    if checkpoint_preflight is None:
        checkpoint_preflight = preflight_checkpoints
    checkpoint_preflight(architectures, checkpoints_dir, include_collapsed_bnrecal)
    
    out_base = Path(out_base)
    out_base.mkdir(parents=True, exist_ok=True)

    if not skip_ac_check and not check_ac_power():
        raise RuntimeError('AC power is not connected -- refusing to start a CPU-block '
                            'session (D26 precondition).')

    order = session_order(session_n, architectures, include_collapsed_bnrecal)
    log = {'session': session_n, 'seed': CONDITION_SEED_BASE + session_n,
           'session_start_uptime_s': uptime_s,
           'order': [f'{a}_{c}' for a, c in order], 'conditions': []}
           
    void_log = {'session': session_n, 'voids': []}
    
    reruns = []
    void_count = 0
    
    def process_condition(arch, condition, is_rerun=False):
        nonlocal void_count
        label = f'{arch}_{condition}'
        if is_rerun:
            label += '_rerun'
        cond_out = out_base / label
        args = pilot_args_for(arch, condition, cond_out, checkpoints_dir)
        
        crashed = False
        try:
            runner(pilot_py, python_exe, args)
        except subprocess.CalledProcessError as e:
            crashed = True
            
        # check AC abort
        if not skip_ac_check and not check_ac_power():
            raise RuntimeError('AC power lost mid-session -- aborting session.')
            
        # Check if flagged
        flagged = False
        if not crashed:
            import csv
            csv_path = cond_out / 'windows.csv'
            if not csv_path.exists():
                raise RuntimeError(f"windows.csv is missing in {cond_out}")
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                if 'thermal_flag' not in reader.fieldnames:
                    raise RuntimeError(f"thermal_flag column missing from {csv_path}")
                for row in reader:
                    if row.get('phase') in {"a1", "a2"} and int(row['repeat']) > 0:
                        flag_val = row.get('thermal_flag', '')
                        if not flag_val:
                            raise RuntimeError(f"Evaluation missing (empty thermal_flag) in {csv_path}")
                        if flag_val == 'True':
                            flagged = True
                            break
            
        if crashed or flagged:
            void_log['voids'].append({'condition': f'{arch}_{condition}', 'crashed': crashed, 'thermal_flagged': flagged})
            void_count += 1
            if void_count > 2:
                (out_base / 'void_log.json').write_text(json.dumps(void_log, indent=2))
                raise RuntimeError(f"Session voided: more than 2 voided conditions ({void_count}).")
            if not is_rerun:
                reruns.append((arch, condition))
        else:
            log['conditions'].append(label)

    for arch, condition in order:
        process_condition(arch, condition, is_rerun=False)
        
    for arch, condition in reruns:
        process_condition(arch, condition, is_rerun=True)

    (out_base / 'session_log.json').write_text(json.dumps(log, indent=2))
    (out_base / 'void_log.json').write_text(json.dumps(void_log, indent=2))
    return log

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--block', choices=['stage5', 'e1'], default='stage5',
                    help="stage5 (default, registered) or e1 (exploratory, docs/exploratory_E1_plan.md).")
    p.add_argument('--session', type=int, required=True)
    p.add_argument('--architectures', nargs='+',
                    default=['resnet18', 'mobilenet_v3_small', 'efficientnet_b0'])
    p.add_argument('--out-base', required=True)
    p.add_argument('--checkpoints-dir', default='checkpoints')
    p.add_argument('--include-collapsed-bnrecal', action='store_true')
    p.add_argument('--dry-run', action='store_true',
                    help="e1 only: print the ordered condition list and pilot.py args, run nothing.")
    a = p.parse_args()

    if a.block == 'e1':
        if a.dry_run:
            print(e1_dry_run(a.session, a.out_base))
        else:
            run_e1_session(a.session, a.out_base)
        return

    run_session(a.session, a.architectures, a.out_base, a.checkpoints_dir,
                include_collapsed_bnrecal=a.include_collapsed_bnrecal)


if __name__ == '__main__':
    main()
