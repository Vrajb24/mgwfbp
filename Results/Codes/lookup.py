#!/usr/bin/env python3

import bisect
import json
import math
import os
import shutil
import subprocess
import sys
from collections import defaultdict


# ---------------------------------------------------------------------------
# AllreduceLookup — power-law fit on plateau-filtered measurements
# ---------------------------------------------------------------------------

class AllreduceLookup:
    """Size -> allreduce time, fitted as a power law on clean entries."""

    def __init__(self, entries):
        # raw piecewise-linear fallback (kept for comparison; the fitted
        # constructor below is what the experiment uses)
        self.mode = 'piecewise'
        self.entries = sorted(entries, key=lambda x: x[0])
        # enforce monotonicity (allreduce time can never go down with size)
        for i in range(1, len(self.entries)):
            if self.entries[i][1] < self.entries[i - 1][1]:
                self.entries[i] = (self.entries[i][0], self.entries[i - 1][1])
        self.sizes = [s for s, _ in self.entries]
        self.times = {s: t for s, t in self.entries}
        self.power_a = 0.0
        self.power_b = 0.0

    @staticmethod
    def _drop_plateau(entries, eps=1e-6):
        """Drop every entry that is part of a plateau (2+ consecutive sizes
        with identical time). Plateau points are size-independent latency
        artefacts of running on a contention-prone setup at CT=0."""
        s_entries = sorted(entries, key=lambda x: x[0])
        n = len(s_entries)
        if n < 2:
            return list(s_entries)
        keep = [True] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(s_entries[j + 1][1] - s_entries[i][1]) < eps:
                j += 1
            if j > i:
                for k in range(i, j + 1):
                    keep[k] = False
            i = j + 1
        return [s_entries[k] for k in range(n) if keep[k]]

    @classmethod
    def from_entries_powerlaw_fit(cls, entries):
        """log-log linear regression on plateau-filtered entries.

           log(time) = a + b * log(size)   ->   time = exp(a) * size^b

        No analytical alpha+beta model is assumed; we just fit whatever
        trend the clean measured points exhibit.
        """
        obj = cls.__new__(cls)
        obj.mode = 'powerlaw'
        obj.raw_entries = sorted(entries, key=lambda x: x[0])
        filtered = cls._drop_plateau(obj.raw_entries)
        clean = [(s, t) for s, t in filtered if s > 0 and t > 0]
        if len(clean) < 2:
            raise ValueError(f'need >=2 non-plateau entries, got {len(clean)}')
        xs = [math.log(s) for s, _ in clean]
        ys = [math.log(t) for _, t in clean]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((xs[k] - mx) * (ys[k] - my) for k in range(n))
        den = sum((xs[k] - mx) ** 2 for k in range(n))
        obj.power_b = (num / den) if den else 0.0
        obj.power_a = my - obj.power_b * mx
        obj.entries = clean
        obj.sizes = [s for s, _ in clean]
        obj.times = {s: t for s, t in clean}
        return obj

    def get_time(self, size_bytes):
        if size_bytes <= 0:
            return 0.0
        if self.mode == 'powerlaw':
            return max(math.exp(self.power_a) * (size_bytes ** self.power_b), 1e-3)
        # piecewise interpolation (fallback path)
        if size_bytes in self.times:
            return self.times[size_bytes]
        idx = bisect.bisect_left(self.sizes, size_bytes)
        if idx == 0:
            return self.times[self.sizes[0]]
        if idx >= len(self.sizes):
            return self.times[self.sizes[-1]]
        s1, s2 = self.sizes[idx - 1], self.sizes[idx]
        t1, t2 = self.times[s1], self.times[s2]
        return t1 + (size_bytes - s1) / (s2 - s1) * (t2 - t1)


# ---------------------------------------------------------------------------
# Trace parsers (Horovod B/E timeline + benchmark X-phase compute trace)
# ---------------------------------------------------------------------------

WARMUP_SKIP = 3   # drop the first 3 batches before averaging


def parse_allreduce_from_timeline(timeline_file, skip_batches=WARMUP_SKIP):
    """Per-tensor MPI_ALLREDUCE durations from a raw HOROVOD_TIMELINE file.

    Horovod writes one process per tensor with name 'allreduce.<tensor>'.
    Each tensor pid contains B/E pairs for activities like NEGOTIATE,
    MPI_ALLREDUCE, MEMCPY_*, etc. We pop a stack and only keep the
    MPI_ALLREDUCE spans, then average across batches (after warmup).
    """
    with open(timeline_file) as f:
        events = json.load(f)

    # tensor name per pid
    pid_to_name = {}
    for e in events:
        if e.get('name') == 'process_name' and e.get('ph') == 'M':
            n = e.get('args', {}).get('name', 'unknown')
            if n.startswith('allreduce.'):
                n = n[len('allreduce.'):]
            pid_to_name[e.get('pid')] = n

    tensor_times = defaultdict(list)
    for pid, tname in pid_to_name.items():
        tevts = sorted([e for e in events if e.get('pid') == pid and 'ts' in e],
                       key=lambda x: x.get('ts', 0))
        stack = []
        for e in tevts:
            if e.get('ph') == 'B':
                stack.append({'name': e.get('name'), 'ts': e.get('ts')})
            elif e.get('ph') == 'E' and stack:
                s = stack.pop()
                if s['name'] == 'MPI_ALLREDUCE':
                    tensor_times[tname].append((e.get('ts') - s['ts']) / 1000)  # ms

    out = {}
    for name, times in tensor_times.items():
        times = times[skip_batches:]
        if times:
            out[name] = sum(times) / len(times)
    return out


def build_phase_a_entries(phase_a_timeline, phase_a_compute):
    """Pair Phase A allreduce times with their tensor sizes (from compute trace).

    The compute trace contains 'Grad: <name>' events with a size_mb arg
    written by GradientHookManager. We use it as the canonical
    name->size map and join against the Horovod allreduce times.
    """
    ar_times = parse_allreduce_from_timeline(phase_a_timeline)

    with open(phase_a_compute) as f:
        d = json.load(f)
    grads = [e for e in d['traceEvents']
             if e.get('cat') == 'Gradient' and e.get('ph') == 'X']
    name_to_size = {}
    for e in grads:
        n = e['name'].replace('Grad: ', '')
        if n not in name_to_size:
            size_mb = float(e.get('args', {}).get('size_mb', 0))
            name_to_size[n] = int(size_mb * 1024 * 1024)

    size_to_times = defaultdict(list)
    for name, t in ar_times.items():
        s = name_to_size.get(name, 0)
        if s > 0:
            size_to_times[s].append(t)

    return [(s, sum(ts) / len(ts)) for s, ts in sorted(size_to_times.items())]


def extract_backward_profile(compute_file, skip_batches=WARMUP_SKIP):
    """Per-tensor backward compute time gaps from the Phase B compute trace.

    For each Backward span, look at the Grad events that fall inside it
    in timestamp order. The 'gap' for tensor i is the time between the
    Grad event of tensor i-1 and tensor i (or between Backward start
    and the first Grad event for tensor 0). Average per name across
    batches (after warmup).

    Returns: list of {'name', 'backward_time_ms', 'size_bytes'}.
    """
    with open(compute_file) as f:
        d = json.load(f)
    events = d['traceEvents']
    grads = [e for e in events if e.get('cat') == 'Gradient' and e.get('ph') == 'X']
    bwds = sorted([e for e in events if e.get('cat') == 'Backward' and e.get('ph') == 'X'],
                  key=lambda x: x['ts'])

    all_gaps = defaultdict(list)
    for bi, be in enumerate(bwds):
        if bi < skip_batches:
            continue
        bstart, bend = be['ts'], be['ts'] + be['dur']
        bg = sorted([e for e in grads if bstart <= e['ts'] <= bend],
                    key=lambda x: x['ts'])
        for i, e in enumerate(bg):
            name = e['name'].replace('Grad: ', '')
            if i == 0:
                gap = (e['ts'] - bstart) / 1000
            else:
                gap = (e['ts'] - bg[i - 1]['ts']) / 1000
            all_gaps[name].append(gap)

    layers = []
    for name, gaps in all_gaps.items():
        avg = sum(gaps) / len(gaps)
        size_bytes = 0
        for e in grads:
            if e['name'] == f'Grad: {name}':
                size_bytes = int(float(e.get('args', {}).get('size_mb', 0)) * 1024 * 1024)
                break
        layers.append({'name': name,
                       'backward_time_ms': avg,
                       'size_bytes': size_bytes})
    return layers


# ---------------------------------------------------------------------------
# Driver: run Phase A, B, C as 3 mpirun jobs and build the lookup
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK = os.path.join(SCRIPT_DIR, 'benchmark_full_timeline.py')
CALIBRATE = os.path.join(SCRIPT_DIR, 'calibrate_allreduce.py')


def mpirun_benchmark(np, hostfile, output_prefix, env_overrides,
                     num_batches, batch_size, model, threads):
    """Wrap one mpirun call to benchmark_full_timeline.py."""
    python = shutil.which('python') or sys.executable
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = str(threads)
    env.update(env_overrides)
    cmd = ['mpirun', '-envall', '-np', str(np), '-f', hostfile,
           python, BENCHMARK,
           '--num-batches', str(num_batches),
           '--batch-size', str(batch_size),
           '--output', output_prefix,
           '--num-threads', str(threads),
           '--model', model]
    print(f'  $ {" ".join(cmd[:5])} ... env={list(env_overrides)}')
    subprocess.run(cmd, env=env, check=True, timeout=2400)


def mpirun_calibrate(np, hostfile, sizes_csv, out_path, threads):
    """Wrap one mpirun call to calibrate_allreduce.py."""
    python = shutil.which('python') or sys.executable
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = str(threads)
    env['CALIBRATE_SIZES'] = sizes_csv
    env['CALIBRATE_OUTPUT'] = out_path
    env['HOROVOD_FUSION_THRESHOLD'] = '0'
    env['HOROVOD_CYCLE_TIME'] = '0'
    cmd = ['mpirun', '-envall', '-np', str(np), '-f', hostfile,
           python, CALIBRATE]
    print(f'  $ {" ".join(cmd[:5])} ... sizes={sizes_csv}')
    subprocess.run(cmd, env=env, check=True, timeout=600)


def run_phases_and_build_lookup(np, hostfile, out_dir, *,
                                model='resnet152',
                                batch_size=8,
                                measure_batches=5,
                                threads=24,
                                calib_sizes='16,32,64,128,256,512'):
    """Top-level orchestration. Returns (lookup, layers, paths)."""
    os.makedirs(out_dir, exist_ok=True)

    # ---- Phase A: per-tensor allreduce ------------------------------------
    print('\n=== PHASE A: allreduce measurement (CT=0, FUSION=0) ===')
    a_tl = os.path.join(out_dir, 'phase_a_timeline.json')
    mpirun_benchmark(
        np, hostfile,
        os.path.join(out_dir, 'phase_a'),
        {'HOROVOD_TIMELINE':         a_tl,
         'HOROVOD_CYCLE_TIME':       '0',
         'HOROVOD_FUSION_THRESHOLD': '0'},
        measure_batches, batch_size, model, threads)
    a_compute = os.path.join(out_dir, 'phase_a_compute_rank0.json')
    phase_a_entries = build_phase_a_entries(a_tl, a_compute)
    print(f'  Phase A: {len(phase_a_entries)} (size, time) entries collected')

    # ---- Phase B: clean backward compute ----------------------------------
    print('\n=== PHASE B: compute measurement (CT=5, FUSION=0) ===')
    b_tl = os.path.join(out_dir, 'phase_b_timeline.json')
    mpirun_benchmark(
        np, hostfile,
        os.path.join(out_dir, 'phase_b'),
        {'HOROVOD_TIMELINE':         b_tl,
         'HOROVOD_CYCLE_TIME':       '5',
         'HOROVOD_FUSION_THRESHOLD': '0'},
        measure_batches, batch_size, model, threads)
    b_compute = os.path.join(out_dir, 'phase_b_compute_rank0.json')
    layers = extract_backward_profile(b_compute)
    total_bwd = sum(l['backward_time_ms'] for l in layers)
    print(f'  Phase B: {len(layers)} layers, total backward = {total_bwd:.0f} ms')

    # ---- Phase C: large-size calibration ----------------------------------
    print('\n=== PHASE C: large-size calibration (16-512 MB) ===')
    c_out = os.path.join(out_dir, 'calibration_standard.json')
    mpirun_calibrate(np, hostfile, calib_sizes, c_out, threads)
    with open(c_out) as f:
        phase_c_entries = [(e['size_bytes'], e['time_ms']) for e in json.load(f)]
    print(f'  Phase C: {len(phase_c_entries)} large-size entries')

    # ---- Build lookup (Phase A + C, power-law fit) ------------------------
    print('\n=== BUILD LOOKUP: power-law fit on (A + C) ===')
    lookup = AllreduceLookup.from_entries_powerlaw_fit(
        phase_a_entries + phase_c_entries)
    print(f'  Fit: time(s) = exp({lookup.power_a:.3f}) * s^{lookup.power_b:.3f}')
    print(f'  Clean entries used in fit: {len(lookup.entries)}')

    # Save the lookup
    lk_path = os.path.join(out_dir, 'lookup_v1.json')
    with open(lk_path, 'w') as f:
        json.dump({
            'description': f'Phase A+C power-law lookup, np={np}, model={model}',
            'power_a': lookup.power_a,
            'power_b': lookup.power_b,
            'num_entries': len(lookup.entries),
            'entries': [{'size_bytes': s, 'time_ms': t}
                        for s, t in lookup.entries],
        }, f, indent=2)
    print(f'  Saved: {lk_path}')

    return lookup, layers, {
        'phase_a_timeline': a_tl,
        'phase_a_compute':  a_compute,
        'phase_b_timeline': b_tl,
        'phase_b_compute':  b_compute,
        'phase_c_output':   c_out,
        'lookup_path':      lk_path,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Run Phase A/B/C and build the lookup')
    p.add_argument('--np',          type=int, required=True)
    p.add_argument('--hostfile',    type=str, required=True)
    p.add_argument('--output-dir',  type=str, required=True)
    p.add_argument('--model',       type=str, default='resnet152')
    p.add_argument('--batch-size',  type=int, default=8)
    p.add_argument('--measure-batches', type=int, default=5)
    p.add_argument('--threads',     type=int, default=24)
    p.add_argument('--calib-sizes', type=str, default='16,32,64,128,256,512')
    args = p.parse_args()

    lookup, layers, paths = run_phases_and_build_lookup(
        args.np, args.hostfile, args.output_dir,
        model=args.model,
        batch_size=args.batch_size,
        measure_batches=args.measure_batches,
        threads=args.threads,
        calib_sizes=args.calib_sizes)

    print('\nDone. Sample lookup queries:')
    for sz in [4096, 65536, 1048576, 16777216, 268435456]:
        print(f'  {sz:>11} bytes  ->  {lookup.get_time(sz):8.2f} ms')
