#!/usr/bin/env python
"""Simple ResNet-50/VGG-16/VGG-19 training driver for the v5 three-way comparison.

Used by run_experiment_v5.py for the comparison runs (vanilla / mgwfbp / bypass).
Phases A and B still use benchmark_full_timeline.py because the orchestrator
needs the gradient-hook instrumentation in that script to build the lookup
table and backward profile for the DP solver.

This driver intentionally has NO gradient hooks and NO explicit barriers — it's
the minimum surface area that exercises all three modes identically.  It writes
a one-line result file and prints the average batch time on rank 0 for the
orchestrator to harvest from stdout.

Usage:
    mpirun -np N python train_simple.py --model resnet50 --batch-size 4 \\
        --num-batches 30 --warmup-batches 5 --result-out /path/result.json
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as tvm
import horovod.torch as hvd


MODEL_REGISTRY = {
    'resnet50': tvm.resnet50,
    'vgg16': tvm.vgg16,
    'vgg19': tvm.vgg19,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='resnet50', choices=list(MODEL_REGISTRY))
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--num-batches', type=int, default=30)
    p.add_argument('--warmup-batches', type=int, default=5)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--result-out', type=str, default=None,
                   help='If set, write a one-line JSON result here.')
    args = p.parse_args()

    hvd.init()
    rank, size = hvd.rank(), hvd.size()
    device = 'cpu'

    if rank == 0:
        cfg = os.environ.get('HOROVOD_MGWFBP_CONFIG', '')
        sched = os.environ.get('HOROVOD_MGWFBP_STATIC_SCHEDULE', '')
        cache = os.environ.get('HOROVOD_CACHE_CAPACITY', '<default>')
        print(f'simple driver: model={args.model} np={size} bs={args.batch_size}')
        print(f'  HOROVOD_MGWFBP_CONFIG={"set" if cfg else "unset"}')
        print(f'  HOROVOD_MGWFBP_STATIC_SCHEDULE={"set" if sched else "unset"}')
        print(f'  HOROVOD_CACHE_CAPACITY={cache}')

    model = MODEL_REGISTRY[args.model](weights=None).to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr * size, momentum=0.9)
    optimizer = hvd.DistributedOptimizer(
        optimizer, named_parameters=model.named_parameters())
    hvd.broadcast_parameters(model.state_dict(), root_rank=0)
    hvd.broadcast_optimizer_state(optimizer, root_rank=0)
    criterion = nn.CrossEntropyLoss()

    def one_batch():
        images = torch.randn(args.batch_size, 3, 224, 224, device=device)
        labels = torch.randint(0, 1000, (args.batch_size,), device=device)
        t0 = time.perf_counter()
        optimizer.zero_grad()
        out = model(images)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        return (time.perf_counter() - t0) * 1000.0

    model.train()

    # Warmup
    if rank == 0:
        print(f'Warmup ({args.warmup_batches} batches)...')
    for _ in range(args.warmup_batches):
        one_batch()

    # Timed loop
    if rank == 0:
        print(f'Timed run ({args.num_batches} batches)...')
    times = [one_batch() for _ in range(args.num_batches)]

    if rank == 0:
        # Skip first 5 of timed batches to filter cold-cache effects
        stable = times[5:] if len(times) > 5 else times
        avg = sum(stable) / len(stable)
        mn = min(stable)
        mx = max(stable)
        print(f'Average batch time: {avg:.2f} ms')
        print(f'Min/Max: {mn:.2f} / {mx:.2f} ms')
        if args.result_out:
            with open(args.result_out, 'w') as f:
                json.dump({
                    'model': args.model, 'np': size, 'batch_size': args.batch_size,
                    'avg_batch_time_ms': avg, 'min_batch_time_ms': mn,
                    'max_batch_time_ms': mx, 'all_times_ms': times,
                    'stable_times_ms': stable,
                }, f, indent=2)
        # Force-exit before Horovod's clean shutdown.  The static-schedule
        # bypass doesn't process Request::SHUTDOWN, so a clean exit hangs
        # for ~30s until SIGTERM.  We've already saved everything we need;
        # bail out hard.  os._exit(0) skips Python's atexit handlers.
    import os as _os, sys as _sys  # noqa: E401
    _sys.stdout.flush(); _sys.stderr.flush()
    if rank != 0:
        time.sleep(10)  # let rank 0 finish writing result file
    _os._exit(0)


if __name__ == '__main__':
    main()
