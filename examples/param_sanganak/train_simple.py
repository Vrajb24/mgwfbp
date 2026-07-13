#!/usr/bin/env python
"""Minimal Horovod training driver for the MG-WFBP / bypass quick start.

Synthetic data, average batch time printed on rank 0. The fusion mode is chosen
purely by environment variables (see GUIDE.md) — this script is identical for
vanilla / MG-WFBP / bypass runs.

    mpirun -np 8 python train_simple.py --model simple --batch-size 32 \
        --num-batches 20 --warmup-batches 5
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
import horovod.torch as hvd

from simple_model import SimpleCNN


def build_model(name):
    if name == 'simple':
        return SimpleCNN()
    import torchvision.models as tvm
    return getattr(tvm, name)(weights=None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='simple',
                   help='simple | any torchvision name (resnet50, vgg16, mobilenet_v2, ...)')
    p.add_argument('--batch-size', type=int, default=32, help='per-rank batch size')
    p.add_argument('--num-batches', type=int, default=20)
    p.add_argument('--warmup-batches', type=int, default=5)
    p.add_argument('--lr', type=float, default=0.01)
    args = p.parse_args()

    hvd.init()
    torch.manual_seed(42)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '6')))

    if hvd.rank() == 0:
        print(f'model={args.model} np={hvd.size()} bs={args.batch_size}/rank')
        print(f'  HOROVOD_MGWFBP_CONFIG        = {os.environ.get("HOROVOD_MGWFBP_CONFIG", "<unset>")}')
        print(f'  HOROVOD_MGWFBP_STATIC_SCHEDULE = {os.environ.get("HOROVOD_MGWFBP_STATIC_SCHEDULE", "<unset>")}')

    model = build_model(args.model)
    optimizer = optim.SGD(model.parameters(), lr=args.lr * hvd.size(), momentum=0.9)
    optimizer = hvd.DistributedOptimizer(optimizer,
                                         named_parameters=model.named_parameters())
    hvd.broadcast_parameters(model.state_dict(), root_rank=0)
    hvd.broadcast_optimizer_state(optimizer, root_rank=0)
    loss_fn = nn.CrossEntropyLoss()

    data = torch.randn(args.batch_size, 3, 224, 224)
    target = torch.randint(0, 1000, (args.batch_size,))

    times = []
    for i in range(args.warmup_batches + args.num_batches):
        t0 = time.perf_counter()
        optimizer.zero_grad()
        loss = loss_fn(model(data), target)
        loss.backward()
        optimizer.step()
        dt = time.perf_counter() - t0
        if i >= args.warmup_batches:
            times.append(dt)
        if hvd.rank() == 0:
            print(f'  batch {i + 1:3d}  {dt * 1e3:8.1f} ms'
                  + ('  (warmup)' if i < args.warmup_batches else ''))

    if hvd.rank() == 0:
        avg = sum(times) / len(times)
        print(f'AVERAGE batch time over {len(times)} measured batches: {avg * 1e3:.1f} ms')


if __name__ == '__main__':
    main()
