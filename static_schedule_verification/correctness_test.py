#!/usr/bin/env python
"""Quick numerical correctness test for the static-schedule bypass.

Seeds PyTorch's RNG deterministically so baseline and bypass runs see
identical data sequences. After N training steps, prints a checksum of
the model's weights. If allreduce is correct (gradients averaged
identically), baseline and bypass must produce the same checksum on
every rank.
"""

import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet50
import horovod.torch as hvd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    hvd.init()

    # Seed each rank with a stable, rank-specific seed so the random
    # data is deterministic but distinct across ranks (mimics real DDP
    # data sharding). Same seed across baseline/bypass runs => same
    # data => any divergence in final weights is attributable to the
    # collective.
    torch.manual_seed(args.seed + hvd.rank())

    device = "cpu"
    model = resnet50(weights=None).to(device)

    # Broadcast initial weights from rank 0 so every rank starts identical.
    optimizer = optim.SGD(model.parameters(), lr=0.01 * hvd.size(), momentum=0.9)
    optimizer = hvd.DistributedOptimizer(
        optimizer, named_parameters=model.named_parameters()
    )
    hvd.broadcast_parameters(model.state_dict(), root_rank=0)
    hvd.broadcast_optimizer_state(optimizer, root_rank=0)

    criterion = nn.CrossEntropyLoss()

    # Pre-generate ALL data so the data sequence is identical across runs.
    # (Calling torch.randn once per step is also fine since seed is fixed.)
    images_list = []
    labels_list = []
    for _ in range(args.num_batches):
        images_list.append(torch.randn(args.batch_size, 3, 224, 224, device=device))
        labels_list.append(torch.randint(0, 1000, (args.batch_size,), device=device))

    losses = []
    for i in range(args.num_batches):
        optimizer.zero_grad()
        out = model(images_list[i])
        loss = criterion(out, labels_list[i])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Compute a stable checksum of model weights.
    total_sum = 0.0
    total_abs = 0.0
    n_params = 0
    for p in model.parameters():
        with torch.no_grad():
            total_sum += float(p.sum().item())
            total_abs += float(p.abs().sum().item())
            n_params += p.numel()

    if hvd.rank() == 0:
        mode = "BYPASS" if os.environ.get("HOROVOD_MGWFBP_STATIC_SCHEDULE") == "1" \
               else "BASELINE"
        print(f"==== CHECKSUM ({mode}) ====")
        print(f"num_batches: {args.num_batches}")
        print(f"seed: {args.seed}")
        print(f"n_params: {n_params}")
        print(f"loss[0]: {losses[0]:.10f}")
        print(f"loss[-1]: {losses[-1]:.10f}")
        print(f"weights_sum: {total_sum:.10f}")
        print(f"weights_abs_sum: {total_abs:.10f}")


if __name__ == "__main__":
    main()
