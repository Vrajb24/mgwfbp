#!/usr/bin/env python3
"""Stage 1 orchestrator: build profiles + emit MGWFBP config.

Produces a self-contained profile directory under
  ${OUTPUT_DIR}/profiles/{np}/{model}_bs{bs}_{hwtag}/

Phases:
  B   compute profile  (cycle=5, fusion=0)        ← per-tensor backward times
  C   network profile  (densified, cycle=0)       ← AllreduceLookup table
  DP1 first DP pass    (overlap-aware v5)         ← config v1
  D   group-size refine (cycle=0)                 ← lookup at v1's group sizes
  DP2 refined DP pass                             ← config v2 (final)

Phase A (per-tensor allreduce from training timeline) is REMOVED — it was
wait-polluted and corrupted the lookup via monotonization.  See
~/MGWFBP_LOOKUP_VERIFICATION.md.

Usage (typically called from slurm_build_profile.sh):
  python build_profiles.py --np 8 --nodes 2 --hostfile <file> \
      --model resnet50 --batch-size 32 --threads 8 \
      --hwtag param-2node --output-dir ~/param_v6_deploy
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from lookup import AllreduceLookup, LookupValidationError
from dp import run_dp

BENCHMARK_SCRIPT = os.path.join(SCRIPT_DIR, 'benchmark_full_timeline.py')
CALIBRATE_SCRIPT = os.path.join(SCRIPT_DIR, 'calibrate_allreduce.py')
GCALIB_SCRIPT = os.path.join(SCRIPT_DIR, 'calibrate_group_sizes.py')
MPIRUN_ENVALL_FLAG = os.environ.get('MPIRUN_ENVALL_FLAG', '-envall')


def run_cmd(cmd, env, label, timeout=3600):
    print(f'\n{"-"*70}\nRUN: {label}\n{"-"*70}')
    print(f'  CMD: {" ".join(cmd[:6])}...')
    env_summary = {k: v for k, v in env.items()
                   if k.startswith('HOROVOD_') or k.startswith('CALIBRATE_')
                   or k == 'OMP_NUM_THREADS'}
    print(f'  ENV: {env_summary}')
    t0 = time.time()
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                timeout=timeout)
        dt = time.time() - t0
        print(f'  Time: {dt:.1f}s  exit={result.returncode}')
        if result.returncode != 0:
            print(f'  stderr tail: {result.stderr[-600:]}')
        for line in result.stdout.split('\n'):
            stripped = line.strip()
            if stripped and ('Calibration' in stripped or 'Phase' in stripped
                             or 'Saved' in stripped or 'WARNING' in stripped
                             or 'CV' in stripped or 'Average' in stripped
                             or 'Backward' in stripped):
                print(f'  | {stripped}')
        return result.stdout + result.stderr
    except subprocess.TimeoutExpired as e:
        dt = time.time() - t0
        print(f'  Time: {dt:.1f}s (TIMEOUT)')
        return ''


def run_phase_b_compute(args, profile_dir):
    """Phase B: compute profile (cycle_time=5, fusion=0)."""
    b_tl = os.path.join(profile_dir, 'phase_b_timeline.json')
    b_prefix = os.path.join(profile_dir, 'phase_b')
    python = shutil.which('python') or sys.executable
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = str(args.threads)
    env['HOROVOD_TIMELINE'] = b_tl
    env['HOROVOD_CYCLE_TIME'] = '5'
    env['HOROVOD_FUSION_THRESHOLD'] = '0'
    cmd = ['mpirun', MPIRUN_ENVALL_FLAG, '-np', str(args.np)]
    if args.hostfile:
        cmd += ['-f', args.hostfile]
    cmd += [
        python, BENCHMARK_SCRIPT,
        '--num-batches', str(args.measure_batches),
        '--batch-size', str(args.batch_size),
        '--output', b_prefix,
        '--num-threads', str(args.threads),
        '--model', args.model,
    ]
    run_cmd(cmd, env, 'PHASE B: compute profile (cycle=5, fusion=0)')
    return f'{b_prefix}_compute_rank0.json'


def extract_layers_from_phase_b(b_compute_file):
    """Extract per-layer backward profile + sizes from Phase B compute file."""
    from collections import defaultdict
    with open(b_compute_file) as f:
        d = json.load(f)
    events = d['traceEvents']
    grads = [e for e in events if e.get('cat') == 'Gradient' and e.get('ph') == 'X']
    bwd_events = sorted([e for e in events if e.get('cat') == 'Backward' and e.get('ph') == 'X'],
                        key=lambda x: x['ts'])
    SKIP = 3
    all_gaps = defaultdict(list)
    for bi, be in enumerate(bwd_events):
        if bi < SKIP:
            continue
        bstart = be['ts']
        bend = bstart + be['dur']
        bg = sorted([e for e in grads if bstart <= e['ts'] <= bend], key=lambda x: x['ts'])
        for i, e in enumerate(bg):
            name = e['name'].replace('Grad: ', '')
            gap = (e['ts'] - bstart) / 1000 if i == 0 else (e['ts'] - bg[i - 1]['ts']) / 1000
            all_gaps[name].append(gap)
    layers = []
    for name, gaps in all_gaps.items():
        avg = sum(gaps) / len(gaps)
        size_bytes = 0
        for e in grads:
            if e['name'] == f'Grad: {name}':
                size_bytes = int(float(e.get('args', {}).get('size_mb', 0)) * 1024 * 1024)
                break
        layers.append({'name': name, 'backward_time_ms': avg, 'size_bytes': size_bytes})
    return layers


def run_phase_c_network(args, profile_dir):
    """Phase C: densified network profile (cycle=0, fusion=0).

    The densified size grid + 5+15 iterations replaces the v5 4-sizes/3+5-iter
    methodology that produced the unreliable lookup.
    """
    out = os.path.join(profile_dir, 'network_profile.json')
    python = shutil.which('python') or sys.executable
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = str(args.threads)
    env['CALIBRATE_SIZES'] = args.phase_c_sizes
    env['CALIBRATE_OUTPUT'] = out
    env['CALIBRATE_WARMUP'] = str(args.phase_c_warmup)
    env['CALIBRATE_REPEATS'] = str(args.phase_c_repeats)
    env['HOROVOD_FUSION_THRESHOLD'] = '0'
    env['HOROVOD_CYCLE_TIME'] = '0'
    cmd = ['mpirun', MPIRUN_ENVALL_FLAG, '-np', str(args.np)]
    if args.hostfile:
        cmd += ['-f', args.hostfile]
    cmd += [python, CALIBRATE_SCRIPT]
    run_cmd(cmd, env, f'PHASE C: densified allreduce calibration ({args.phase_c_sizes})')
    return out


def run_phase_d_refine(args, profile_dir, group_sizes_bytes):
    """Phase D: re-measure at the actual group sizes from DP-v1."""
    sizes_file = os.path.join(profile_dir, 'phase_d_sizes.json')
    out = os.path.join(profile_dir, 'phase_d_refine.json')
    with open(sizes_file, 'w') as f:
        json.dump({'sizes_bytes': sorted(set(group_sizes_bytes))}, f)
    python = shutil.which('python') or sys.executable
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = str(args.threads)
    env['CALIBRATE_GROUPS_FILE'] = sizes_file
    env['CALIBRATE_OUTPUT'] = out
    env['HOROVOD_FUSION_THRESHOLD'] = '0'
    env['HOROVOD_CYCLE_TIME'] = '0'
    cmd = ['mpirun', MPIRUN_ENVALL_FLAG, '-np', str(args.np)]
    if args.hostfile:
        cmd += ['-f', args.hostfile]
    cmd += [python, GCALIB_SCRIPT]
    run_cmd(cmd, env, f'PHASE D: refine at {len(group_sizes_bytes)} group sizes')
    return out


def write_mgwfbp_config(layers, groups, model, np_val, out_path,
                       lookup_summary=None):
    tensor_to_group = {}
    group_list = []
    for gid, idxs in enumerate(groups):
        names = [layers[i]['name'] for i in idxs]
        total_size = sum(layers[i]['size_bytes'] for i in idxs)
        for n in names:
            tensor_to_group[n] = gid
        group_list.append({
            'group_id': gid, 'tensors': names, 'tensor_names': names,
            'num_tensors': len(names), 'total_size_bytes': total_size,
        })
    config = {
        'model': model, 'method': 'v5_overlap_aware_dp', 'np': np_val,
        'num_groups': len(groups), 'total_tensors': len(layers),
        'tensor_to_group': tensor_to_group, 'groups': group_list,
    }
    if lookup_summary is not None:
        config['lookup_summary'] = lookup_summary
    with open(out_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f'  Config: {out_path} ({len(groups)} groups)')
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--np', type=int, required=True)
    ap.add_argument('--nodes', type=int, required=True)
    ap.add_argument('--hostfile', type=str, default=None)
    ap.add_argument('--model', type=str, default='resnet50',
                    choices=['resnet50', 'vgg16', 'vgg19'])
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--measure-batches', type=int, default=10)
    ap.add_argument('--hwtag', type=str, default='unknown',
                    help='Hardware tag for the profile directory (e.g. param-2node)')
    ap.add_argument('--output-dir', type=str, required=True,
                    help='Top-level output dir; profiles go under .../profiles/{np}/...')
    ap.add_argument('--phase-c-sizes', type=str,
                    default='0.064,0.256,1,2,4,8,16,32,64,128',
                    help='Phase C size grid in MB (comma-separated)')
    ap.add_argument('--phase-c-warmup', type=int, default=5)
    ap.add_argument('--phase-c-repeats', type=int, default=15)
    ap.add_argument('--skip-phase-d', action='store_true',
                    help='Skip Phase D feedback loop (faster, slightly less accurate)')
    args = ap.parse_args()

    profile_dir = os.path.join(args.output_dir, 'profiles', str(args.np),
                               f'{args.model}_bs{args.batch_size}_{args.hwtag}')
    os.makedirs(profile_dir, exist_ok=True)
    print('=' * 70)
    print(f'PROFILE BUILD — {args.model} np={args.np} bs={args.batch_size}')
    print(f'Output: {profile_dir}')
    print('=' * 70)

    # ----- Phase B: compute profile -----
    b_compute = run_phase_b_compute(args, profile_dir)
    if not os.path.exists(b_compute):
        sys.exit(f'ERROR: Phase B compute trace missing: {b_compute}')
    layers = extract_layers_from_phase_b(b_compute)

    # Phase B sanity check
    if len(layers) < 50:
        sys.exit(f'ERROR: Phase B produced only {len(layers)} layers; '
                 f'expected ~161 for ResNet-50 / ~32 for VGG-16. '
                 f'Phase B compute trace is malformed.')
    total_bwd = sum(l['backward_time_ms'] for l in layers)
    if total_bwd < 100 or total_bwd > 60000:
        print(f'WARNING: Phase B total backward = {total_bwd:.0f} ms, '
              f'unusual range; check trace.')
    print(f'  Phase B: {len(layers)} layers, total bwd = {total_bwd:.0f} ms')

    # Save extracted profile (used by analyze.py later)
    with open(os.path.join(profile_dir, 'compute_profile.json'), 'w') as f:
        json.dump({'layers': layers, 'total_backward_ms': total_bwd}, f, indent=2)

    # ----- Phase C: densified network profile -----
    c_out = run_phase_c_network(args, profile_dir)
    with open(c_out) as f:
        c_data = json.load(f)
    print(f'  Phase C: {len(c_data)} measurements')

    # ----- Build lookup v1 -----
    entries = [(e['size_bytes'], e['time_ms']) for e in c_data]
    try:
        lookup_v1 = AllreduceLookup(entries)
        print(f'  Lookup v1 OK: alpha={lookup_v1.alpha:.3f} ms, '
              f'beta={lookup_v1.beta*1e6:.4f} ms/MB, '
              f'floor={lookup_v1.latency_floor:.3f} ms')
    except LookupValidationError as e:
        sys.exit(f'ERROR: Phase C produced a degenerate lookup:\n  {e}\n'
                 f'Re-run Phase C; possibly bump --phase-c-repeats.')

    with open(os.path.join(profile_dir, 'lookup_v1.json'), 'w') as f:
        json.dump(lookup_v1.to_dict(), f, indent=2)

    # ----- DP v1 -----
    iter_end_v1, groups_v1, details_v1 = run_dp(layers, lookup_v1)
    cfg_v1_path = os.path.join(profile_dir, f'mgwfbp_config_v1_{len(groups_v1)}g.json')
    write_mgwfbp_config(layers, groups_v1, args.model, args.np, cfg_v1_path,
                       lookup_summary=lookup_v1.to_dict()['parametric_fit'])
    print(f'  DP v1: {len(groups_v1)} groups, predicted iter-end = {iter_end_v1:.1f} ms')

    # ----- Phase D + DP v2 (optional) -----
    final_cfg = cfg_v1_path
    final_groups = groups_v1
    final_iter_end = iter_end_v1
    final_lookup = lookup_v1

    if not args.skip_phase_d:
        group_sizes = sorted(set(d['size_bytes'] for d in details_v1))
        print(f'  Phase D: refining at {len(group_sizes)} group sizes')
        d_out = run_phase_d_refine(args, profile_dir, group_sizes)
        if os.path.exists(d_out):
            with open(d_out) as f:
                d_data = json.load(f)
            # Merge Phase D points with Phase C
            merged = list(entries) + [(e['size_bytes'], e['time_ms']) for e in d_data]
            try:
                lookup_v2 = AllreduceLookup(merged)
                with open(os.path.join(profile_dir, 'lookup_v2.json'), 'w') as f:
                    json.dump(lookup_v2.to_dict(), f, indent=2)
                iter_end_v2, groups_v2, details_v2 = run_dp(layers, lookup_v2)
                cfg_v2_path = os.path.join(profile_dir,
                                           f'mgwfbp_config_v2_{len(groups_v2)}g.json')
                write_mgwfbp_config(layers, groups_v2, args.model, args.np,
                                   cfg_v2_path,
                                   lookup_summary=lookup_v2.to_dict()['parametric_fit'])
                print(f'  DP v2: {len(groups_v2)} groups, '
                      f'predicted iter-end = {iter_end_v2:.1f} ms '
                      f'({iter_end_v2-iter_end_v1:+.1f} vs v1)')
                final_cfg = cfg_v2_path
                final_groups = groups_v2
                final_iter_end = iter_end_v2
                final_lookup = lookup_v2
            except LookupValidationError as e:
                print(f'  Phase D yielded degenerate lookup — keeping v1: {e}')

    # ----- Final manifest -----
    manifest = {
        'np': args.np,
        'model': args.model,
        'batch_size': args.batch_size,
        'hwtag': args.hwtag,
        'threads': args.threads,
        'final_config': os.path.basename(final_cfg),
        'final_num_groups': len(final_groups),
        'final_iter_end_ms_predicted': final_iter_end,
        'lookup_parametric_fit': final_lookup.to_dict()['parametric_fit'],
        'phase_b': {'n_layers': len(layers), 'total_backward_ms': total_bwd},
        'phase_c': {'n_measurements': len(c_data)},
        'phase_d': {'enabled': not args.skip_phase_d},
    }
    with open(os.path.join(profile_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    # Symlink the final config to a stable name for compare.py
    stable_link = os.path.join(profile_dir, 'mgwfbp_config.json')
    if os.path.lexists(stable_link):
        os.remove(stable_link)
    os.symlink(os.path.basename(final_cfg), stable_link)

    print(f'\n{"="*70}\nDONE.\n  Profile dir: {profile_dir}\n'
          f'  Final config: {os.path.basename(final_cfg)} '
          f'({len(final_groups)} groups, predicted iter-end = {final_iter_end:.1f} ms)\n'
          f'{"="*70}')


if __name__ == '__main__':
    main()
