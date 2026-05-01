#!/usr/bin/env python
"""Test training script to validate MG-WFBP implementation.

This script trains ResNet50 with synthetic data to measure the impact
of MG-WFBP grouping optimization on distributed training performance.

Usage:
    # Baseline (Horovod default 128MB threshold):
    mpirun -np 8 python train_resnet50_test.py --num-batches 50

    # With MG-WFBP enabled:
    export HOROVOD_MGWFBP_CONFIG=/home/vrajb24/mgwfbp_config_resnet50_np8.json
    mpirun -np 8 python train_resnet50_test.py --num-batches 50

    # Compare results
"""

import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet50
import horovod.torch as hvd


def create_synthetic_data(batch_size, device='cpu'):
    """Create synthetic data for testing."""
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, 1000, (batch_size,), device=device)
    return images, labels


def train_epoch(model, optimizer, criterion, batch_size, num_batches, device='cpu'):
    """Train for one epoch and measure time."""
    model.train()

    total_loss = 0.0
    batch_times = []

    for batch_idx in range(num_batches):
        images, labels = create_synthetic_data(batch_size, device)

        start_time = time.perf_counter()

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Synchronize for accurate timing
        if device != 'cpu':
            torch.cuda.synchronize()

        batch_time = (time.perf_counter() - start_time) * 1000  # ms
        batch_times.append(batch_time)
        total_loss += loss.item()

        if hvd.rank() == 0 and batch_idx % 10 == 0:
            print(f"  Batch {batch_idx:3d}/{num_batches}, Loss: {loss.item():.4f}, "
                  f"Time: {batch_time:.2f} ms")

    return total_loss / num_batches, batch_times


def main():
    parser = argparse.ArgumentParser(
        description="Test training script for MG-WFBP validation"
    )
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Local batch size per rank (default: 4)")
    parser.add_argument("--num-batches", type=int, default=50,
                        help="Number of training batches (default: 50)")
    parser.add_argument("--warmup-batches", type=int, default=10,
                        help="Number of warmup batches (default: 10)")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="Learning rate (default: 0.01)")
    parser.add_argument("--use-cuda", action="store_true",
                        help="Use CUDA if available")
    args = parser.parse_args()

    # Initialize Horovod
    hvd.init()

    # Determine device
    if args.use_cuda and torch.cuda.is_available():
        torch.cuda.set_device(hvd.local_rank())
        device = f'cuda:{hvd.local_rank()}'
    else:
        device = 'cpu'

    # Check if MG-WFBP is enabled
    mgwfbp_config = os.environ.get("HOROVOD_MGWFBP_CONFIG", None)
    mgwfbp_enabled = mgwfbp_config is not None and len(mgwfbp_config) > 0

    if hvd.rank() == 0:
        print("=" * 70)
        print("ResNet50 Training Test - MG-WFBP Validation")
        print("=" * 70)
        print(f"Ranks:       {hvd.size()}")
        print(f"Batch size:  {args.batch_size} (per rank)")
        print(f"Global batch:{args.batch_size * hvd.size()}")
        print(f"Device:      {device}")
        print(f"MG-WFBP:     {'ENABLED' if mgwfbp_enabled else 'DISABLED (baseline)'}")
        if mgwfbp_enabled:
            print(f"Config:      {mgwfbp_config}")
        print("=" * 70)

    # Create model
    model = resnet50(weights=None)
    model = model.to(device)

    # Print model size
    if hvd.rank() == 0:
        total_params = sum(p.numel() for p in model.parameters())
        total_size = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"Model params:{total_params:,}")
        print(f"Model size:  {total_size/1e6:.2f} MB")
        print("=" * 70)

    # Create optimizer and wrap with Horovod
    optimizer = optim.SGD(model.parameters(), lr=args.lr * hvd.size(), momentum=0.9)
    optimizer = hvd.DistributedOptimizer(
        optimizer,
        named_parameters=model.named_parameters()
    )

    # Broadcast initial state
    hvd.broadcast_parameters(model.state_dict(), root_rank=0)
    hvd.broadcast_optimizer_state(optimizer, root_rank=0)

    criterion = nn.CrossEntropyLoss()

    # Warmup phase
    if hvd.rank() == 0:
        print(f"\nWarmup phase ({args.warmup_batches} batches)...")
    _, _ = train_epoch(model, optimizer, criterion, args.batch_size,
                       args.warmup_batches, device)

    # Timed run
    if hvd.rank() == 0:
        print(f"\nTimed run ({args.num_batches} batches)...")

    # hvd.barrier() removed for static-schedule bypass: barriers go through
    # the same queue path and cause cross-rank symmetry breaks in the fast
    # path. Timing is slightly fuzzier without them but adequate for a
    # research-mode comparison.
    start = time.perf_counter()
    avg_loss, batch_times = train_epoch(model, optimizer, criterion,
                                        args.batch_size, args.num_batches, device)
    total_time = (time.perf_counter() - start) * 1000  # ms

    if hvd.rank() == 0:
        # Skip first few batches for more stable timing
        stable_times = batch_times[5:] if len(batch_times) > 5 else batch_times
        avg_batch_time = sum(stable_times) / len(stable_times)
        min_batch_time = min(stable_times)
        max_batch_time = max(stable_times)

        # Calculate throughput
        images_per_sec = (args.batch_size * hvd.size() * 1000) / avg_batch_time

        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        print(f"Mode:              {'MG-WFBP' if mgwfbp_enabled else 'Baseline (Horovod default)'}")
        print(f"Average loss:      {avg_loss:.4f}")
        print(f"Total time:        {total_time:.2f} ms")
        print(f"Avg batch time:    {avg_batch_time:.2f} ms")
        print(f"Min batch time:    {min_batch_time:.2f} ms")
        print(f"Max batch time:    {max_batch_time:.2f} ms")
        print(f"Throughput:        {images_per_sec:.2f} images/sec")
        print(f"Batches/sec:       {1000/avg_batch_time:.2f}")
        print("=" * 70)

        # Output machine-readable result
        result_file = f"/home/vrajb24/result_{'mgwfbp' if mgwfbp_enabled else 'baseline'}_np{hvd.size()}.txt"
        with open(result_file, 'w') as f:
            f.write(f"mode={'mgwfbp' if mgwfbp_enabled else 'baseline'}\n")
            f.write(f"ranks={hvd.size()}\n")
            f.write(f"batch_size={args.batch_size}\n")
            f.write(f"avg_batch_time_ms={avg_batch_time:.4f}\n")
            f.write(f"min_batch_time_ms={min_batch_time:.4f}\n")
            f.write(f"max_batch_time_ms={max_batch_time:.4f}\n")
            f.write(f"throughput_images_per_sec={images_per_sec:.4f}\n")
        print(f"\nResults saved to: {result_file}")


if __name__ == "__main__":
    main()
