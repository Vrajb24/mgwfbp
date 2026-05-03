#!/usr/bin/env python3
"""Densified Phase C — direct allreduce calibration at fixed tensor sizes.

Differences from the v5 script:
  * Default sizes span 64 KB to 128 MB (10 sizes), not just 16-128 MB.  This
    closes the gap between the latency floor and the bandwidth-bound regime
    so the DP doesn't have to extrapolate across decade-wide gaps.
  * 5 warmup + 15 timed iterations per size (was 3 + 5).  Stabilizes the
    per-size mean against tail-latency outliers on Ethernet.
  * Logs per-size CV; warns if CV > 15% (signal that a measurement is
    unreliable and the orchestrator should consider re-running).
  * Floats accepted in CALIBRATE_SIZES (so 0.064 = 64 KB works).

Run via mpirun, outputs a JSON list of (size_bytes, time_ms, cv) entries.

Env vars:
  CALIBRATE_SIZES   comma-separated MB values (default: 10 sizes 64KB-128MB)
  CALIBRATE_OUTPUT  path to write JSON (default: calibrate_output.json)
  CALIBRATE_WARMUP  override warmup count (default: 5)
  CALIBRATE_REPEATS override timed iteration count (default: 15)
"""
import json
import os
import statistics
import time

import torch
import horovod.torch as hvd

hvd.init()
rank = hvd.rank()

DEFAULT_SIZES_MB = '0.064,0.256,1,2,4,8,16,32,64,128'
sizes_str = os.environ.get('CALIBRATE_SIZES', DEFAULT_SIZES_MB)
sizes_mb = [float(s) for s in sizes_str.split(',')]
warmup = int(os.environ.get('CALIBRATE_WARMUP', '5'))
repeats = int(os.environ.get('CALIBRATE_REPEATS', '15'))

results = []
if rank == 0:
    print(f'  Phase C: {len(sizes_mb)} sizes, warmup={warmup}, repeats={repeats}')

for size_mb in sizes_mb:
    numel = max(1, int(size_mb * 1024 * 1024 / 4))  # float32
    tensor = torch.zeros(numel)

    # Warmup
    for _ in range(warmup):
        hvd.allreduce(tensor, name=f'calib_{size_mb}mb')

    # Timed runs
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        hvd.allreduce(tensor, name=f'calib_{size_mb}mb')
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    mean_ms = statistics.mean(times)
    median_ms = statistics.median(times)
    stdev_ms = statistics.stdev(times) if len(times) > 1 else 0.0
    cv = stdev_ms / mean_ms if mean_ms > 0 else float('inf')

    if rank == 0:
        size_label = (f'{size_mb*1024:.0f}KB' if size_mb < 1
                      else f'{size_mb:.0f}MB')
        warn = '  ** HIGH CV **' if cv > 0.15 else ''
        print(f'    {size_label:>8}  mean={mean_ms:8.3f} ms  '
              f'median={median_ms:8.3f} ms  cv={cv:5.1%}{warn}')
        size_bytes = int(size_mb * 1024 * 1024)
        # Use median for the lookup; means are more outlier-sensitive
        results.append({
            'size_bytes': size_bytes,
            'time_ms': median_ms,
            'mean_ms': mean_ms,
            'cv': cv,
            'n_samples': len(times),
        })

if rank == 0:
    out_path = os.environ.get('CALIBRATE_OUTPUT', 'calibrate_output.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    n_warn = sum(1 for r in results if r['cv'] > 0.15)
    print(f'  Saved: {out_path} ({len(results)} entries; {n_warn} with CV > 15%)')
