#!/usr/bin/env python3
"""Stage 2: 4-mode comparison runner.

Reads a profile directory built by build_profiles.py and runs interleaved
trials of:
  uncached_vanilla  — HOROVOD_CACHE_CAPACITY=0, no MGWFBP        (slow path)
  cached_vanilla    — default cache, no MGWFBP                   (Horovod stock)
  cached_mgwfbp     — default cache, HOROVOD_MGWFBP_CONFIG set   (our fix)
  cached_bypass     — cached_mgwfbp + HOROVOD_MGWFBP_STATIC_SCHEDULE=1

This 4-way design lets you separately attribute the cache effect, the MGWFBP
fusion effect, and the bypass effect.

Outputs to ${OUTPUT_DIR}/results_{jobid}/ :
  {mode}_t{trial}_timeline.json  — Horovod timeline (used by analyze.py)
  {mode}_t{trial}_result.json    — per-trial avg_batch_time_ms
  comparison_summary.json        — all per-mode/per-trial samples + means
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SIMPLE_SCRIPT = os.path.join(SCRIPT_DIR, 'train_simple.py')
MPIRUN_ENVALL_FLAG = os.environ.get('MPIRUN_ENVALL_FLAG', '-envall')


def run_trial(np_, env_vars, hostfile, batches, warmup, threads, batch_size,
              model, result_out, label, timeout=3600):
    python = shutil.which('python') or sys.executable
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = str(threads)
    env.update(env_vars)
    cmd = ['mpirun', MPIRUN_ENVALL_FLAG, '-np', str(np_)]
    if hostfile:
        cmd += ['-f', hostfile]
    cmd += [
        python, SIMPLE_SCRIPT,
        '--num-batches', str(batches),
        '--warmup-batches', str(warmup),
        '--batch-size', str(batch_size),
        '--model', model,
        '--result-out', result_out,
    ]
    print(f'\n{"-"*70}\nRUN: {label}\n{"-"*70}')
    env_summary = {k: v for k, v in env.items()
                   if k.startswith('HOROVOD_') or k == 'OMP_NUM_THREADS'}
    print(f'  ENV: {env_summary}')
    t0 = time.time()
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                timeout=timeout)
        dt = time.time() - t0
        print(f'  Time: {dt:.1f}s  exit={result.returncode}')
        if result.returncode != 0:
            print(f'  stderr tail: {result.stderr[-500:]}')
        for line in result.stdout.split('\n'):
            if 'Average batch time' in line or 'Min/Max' in line:
                print(f'  | {line.strip()}')
    except subprocess.TimeoutExpired:
        dt = time.time() - t0
        print(f'  Time: {dt:.1f}s (TIMEOUT)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=str, required=True,
                    help='Path to profile dir from build_profiles.py')
    ap.add_argument('--np', type=int, required=True)
    ap.add_argument('--nodes', type=int, required=True)
    ap.add_argument('--hostfile', type=str, default=None)
    ap.add_argument('--output-dir', type=str, required=True,
                    help='Where to write results_{jobid}/')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--batches', type=int, default=20)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--trials', type=int, default=5)
    ap.add_argument('--modes', type=str,
                    default='uncached_vanilla,cached_vanilla,cached_mgwfbp,cached_bypass',
                    help='Comma-separated subset of modes to run')
    args = ap.parse_args()

    # Load profile
    manifest_path = os.path.join(args.profile, 'manifest.json')
    if not os.path.exists(manifest_path):
        sys.exit(f'ERROR: profile manifest not found: {manifest_path}\n'
                 f'Run build_profiles.py first.')
    with open(manifest_path) as f:
        manifest = json.load(f)
    config_path = os.path.join(args.profile, 'mgwfbp_config.json')
    if not os.path.exists(config_path):
        sys.exit(f'ERROR: MGWFBP config not found: {config_path}')
    config_path = os.path.realpath(config_path)  # resolve symlink

    print('=' * 70)
    print(f'COMPARE — {manifest["model"]} np={args.np} '
          f'bs={manifest["batch_size"]} hwtag={manifest["hwtag"]}')
    print(f'  Profile: {args.profile}')
    print(f'  Config:  {config_path} ({manifest["final_num_groups"]} groups)')
    print(f'  Modes:   {args.modes}')
    print('=' * 70)

    # Compute fusion threshold = max(64MB, biggest_group_size). MGWFBP can
    # produce groups up to total-model-size; the buffer must accommodate.
    with open(config_path) as f:
        cfg = json.load(f)
    max_group = max(g['total_size_bytes'] for g in cfg['groups'])
    fusion_threshold = max(67108864, max_group)
    print(f'  Fusion threshold: {fusion_threshold} bytes ({fusion_threshold/1e6:.1f} MB)')

    out = args.output_dir
    os.makedirs(out, exist_ok=True)

    # Mode definitions
    all_mode_envs = {
        'uncached_vanilla': {
            'HOROVOD_CYCLE_TIME': '0',
            'HOROVOD_FUSION_THRESHOLD': '67108864',
            'HOROVOD_CACHE_CAPACITY': '0',
        },
        'cached_vanilla': {
            'HOROVOD_CYCLE_TIME': '0',
            'HOROVOD_FUSION_THRESHOLD': '67108864',
            # default cache capacity (1024)
        },
        'cached_mgwfbp': {
            'HOROVOD_CYCLE_TIME': '0',
            'HOROVOD_FUSION_THRESHOLD': str(fusion_threshold),
            'HOROVOD_MGWFBP_CONFIG': config_path,
        },
        'cached_bypass': {
            'HOROVOD_CYCLE_TIME': '0',
            'HOROVOD_FUSION_THRESHOLD': str(fusion_threshold),
            'HOROVOD_MGWFBP_CONFIG': config_path,
            'HOROVOD_MGWFBP_STATIC_SCHEDULE': '1',
            'HOROVOD_MGWFBP_STATIC_WARMUP': '20',
        },
    }
    requested = [m.strip() for m in args.modes.split(',') if m.strip()]
    mode_envs = {m: all_mode_envs[m] for m in requested if m in all_mode_envs}
    if not mode_envs:
        sys.exit(f'ERROR: no valid modes; check --modes ({args.modes})')

    samples = {m: [] for m in mode_envs}

    # Interleaved trials
    for trial in range(1, args.trials + 1):
        for mode, env_vars in mode_envs.items():
            tl = os.path.join(out, f'{mode}_t{trial}_timeline.json')
            result_out = os.path.join(out, f'{mode}_t{trial}_result.json')
            env_with_tl = {'HOROVOD_TIMELINE': tl, **env_vars}
            run_trial(args.np, env_with_tl, args.hostfile,
                      args.batches, args.warmup, args.threads,
                      manifest['batch_size'], manifest['model'], result_out,
                      f'{mode} trial {trial}/{args.trials}')
            if os.path.exists(result_out):
                with open(result_out) as f:
                    r = json.load(f)
                t = r['avg_batch_time_ms']
                samples[mode].append(t)
                print(f'  -> {mode} t{trial}: {t:.2f} ms/batch')
            else:
                print(f'  -> {mode} t{trial}: MISSING result')

    # Summary
    print(f'\n{"="*70}\nRESULTS\n{"="*70}\n')
    print(f"{'mode':<20} {'n':>3} {'mean (ms)':>11} {'stdev':>9} {'min':>9} {'max':>9}")
    print('-' * 72)
    summary = {
        'experiment': vars(args),
        'profile_manifest': manifest,
        'config_path': config_path,
        'fusion_threshold_bytes': fusion_threshold,
        'modes': mode_envs,
        'results': {},
    }
    for mode, vals in samples.items():
        if not vals:
            print(f'{mode:<20} no data')
            summary['results'][mode] = {'n': 0}
            continue
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0
        print(f'{mode:<20} {len(vals):>3} {m:>11.2f} {sd:>9.2f} '
              f'{min(vals):>9.2f} {max(vals):>9.2f}')
        summary['results'][mode] = {
            'n': len(vals), 'mean_ms': m, 'stdev_ms': sd,
            'min_ms': min(vals), 'max_ms': max(vals), 'samples_ms': vals,
        }

    # Pairwise deltas anchored to uncached_vanilla
    if 'uncached_vanilla' in samples and samples['uncached_vanilla']:
        baseline = statistics.mean(samples['uncached_vanilla'])
        print(f'\nDeltas vs uncached_vanilla (lower = better):')
        for mode in samples:
            if mode == 'uncached_vanilla' or not samples[mode]:
                continue
            v = statistics.mean(samples[mode])
            print(f'  {mode}: {(v-baseline)/baseline*100:+.2f}% '
                  f'({v-baseline:+.2f} ms)')

    summary_path = os.path.join(out, 'comparison_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSummary: {summary_path}')


if __name__ == '__main__':
    main()
