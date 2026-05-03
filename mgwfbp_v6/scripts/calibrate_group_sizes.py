#!/usr/bin/env python3
"""Measure allreduce time at exact group sizes from an MG-WFBP config.

Reads group sizes from a JSON file (CALIBRATE_GROUPS_FILE env var),
measures allreduce at each unique size, and outputs time measurements.

Input JSON format (env CALIBRATE_GROUPS_FILE):
  {"sizes_bytes": [3145728, 6291456, 102760448, ...]}

Output JSON (env CALIBRATE_OUTPUT):
  [{"size_bytes": 3145728, "time_ms": 1.23}, ...]

Usage:
  CALIBRATE_GROUPS_FILE=group_sizes.json CALIBRATE_OUTPUT=group_calib.json \
      mpirun -envall -np 8 -f hostfile python calibrate_group_sizes.py
"""
import json
import os
import time

import torch
import horovod.torch as hvd

hvd.init()
rank = hvd.rank()

# Read group sizes
groups_file = os.environ.get('CALIBRATE_GROUPS_FILE', 'group_sizes.json')
with open(groups_file) as f:
    data = json.load(f)
sizes_bytes = sorted(set(data['sizes_bytes']))

warmup = 5
repeats = 10
results = []

if rank == 0:
    print(f'  Calibrating {len(sizes_bytes)} unique group sizes...')

for size_bytes in sizes_bytes:
    numel = max(1, size_bytes // 4)  # float32
    tensor = torch.zeros(numel)

    # Warmup
    for _ in range(warmup):
        hvd.allreduce(tensor, name=f'gcalib_{size_bytes}')

    # Timed runs
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        hvd.allreduce(tensor, name=f'gcalib_{size_bytes}')
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    avg_ms = sum(times) / len(times)
    if rank == 0:
        size_label = f'{size_bytes/1024/1024:.1f}MB' if size_bytes >= 1048576 else f'{size_bytes/1024:.0f}KB'
        results.append({'size_bytes': size_bytes, 'time_ms': avg_ms})
        print(f'    {size_label:>8} ({size_bytes:>12} B) -> {avg_ms:.3f} ms')

if rank == 0:
    out_path = os.environ.get('CALIBRATE_OUTPUT', 'group_calibration.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'  Saved: {out_path} ({len(results)} entries)')
