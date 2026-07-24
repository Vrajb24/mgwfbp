#!/usr/bin/env python
"""
Minimal Horovod + PyTorch data-parallel training demo for Param Sanganak.

What it shows (the whole point of Horovod):
  * hvd.init()                -> join the MPI communicator (one rank per process)
  * hvd.DistributedOptimizer  -> every optimizer.step() AVERAGES the gradients
                                 across all ranks with an MPI Allreduce
  * hvd.broadcast_*           -> all ranks start from identical weights (rank 0)

It trains ResNet-50 on SYNTHETIC data (random tensors) so there is no dataset to
download or mount -- it runs anywhere the environment is correct. It then reports
per-rank and global throughput (images/second), which is the number that should
scale up as you add nodes.

Launched by run.sh via:
    mpirun -np <N> python train.py --model resnet50 --batch-size 32
"""

import argparse
import os
import socket
import time

import torch
import torch.nn as nn
import torchvision.models as models
import horovod.torch as hvd

MODELS = {
    "resnet50": models.resnet50,
    "vgg16": models.vgg16,
    "mobilenet_v2": models.mobilenet_v2,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet50", choices=list(MODELS))
    ap.add_argument("--batch-size", type=int, default=32, help="per-rank batch size")
    ap.add_argument("--warmup-batches", type=int, default=5)
    ap.add_argument("--num-batches", type=int, default=30)
    args = ap.parse_args()

    # 1) Join the Horovod/MPI world. After this, hvd.rank() is this process's id
    #    (0..size-1) and hvd.size() is the total number of processes.
    hvd.init()
    rank, size = hvd.rank(), hvd.size()

    # CPU threading: use the cores SLURM gave this rank (OMP_NUM_THREADS, set in run.sh).
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

    # Sanity print: how ranks landed on physical nodes. If more ranks share a node
    # than you intended, MPI placement is wrong -- fix the launch, don't trust timings.
    host = socket.gethostname()
    placement = hvd.allgather_object((rank, host))
    if rank == 0:
        from collections import Counter
        per_node = Counter(h for _, h in placement)
        print(f"[setup] {size} ranks across {len(per_node)} node(s): {dict(per_node)}", flush=True)
        print(f"[setup] model={args.model}  per-rank batch={args.batch_size}  "
              f"global batch={args.batch_size * size}  threads/rank={torch.get_num_threads()}",
              flush=True)

    # 2) Build the model + a plain SGD optimizer, identical code on every rank.
    model = MODELS[args.model]()
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # 3) Wrap the optimizer so step() does the gradient Allreduce across all ranks.
    #    named_parameters lets Horovod name each gradient tensor it reduces.
    optimizer = hvd.DistributedOptimizer(
        optimizer, named_parameters=model.named_parameters()
    )

    # 4) Make every rank start from rank 0's weights (and optimizer state).
    hvd.broadcast_parameters(model.state_dict(), root_rank=0)
    hvd.broadcast_optimizer_state(optimizer, root_rank=0)

    # Synthetic input: one fixed random batch reused every step (we measure compute
    # + communication throughput, not accuracy).
    x = torch.randn(args.batch_size, 3, 224, 224)
    y = torch.randint(0, 1000, (args.batch_size,))

    # 5) Training loop. First `warmup-batches` are not timed (caches/JIT/first-allreduce).
    times = []
    for i in range(args.warmup_batches + args.num_batches):
        t0 = time.perf_counter()
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()          # <-- gradient Allreduce happens inside here
        dt = time.perf_counter() - t0
        if i >= args.warmup_batches:
            times.append(dt)

    # 6) Throughput. Local img/s for this rank, then sum across ranks for the global rate.
    mean_batch_s = sum(times) / len(times)
    local_imgs_s = args.batch_size / mean_batch_s
    global_imgs_s = hvd.allreduce(
        torch.tensor(local_imgs_s), op=hvd.Sum, name="imgs_s"
    ).item()

    if rank == 0:
        print(f"[result] mean batch time : {mean_batch_s * 1000:7.1f} ms", flush=True)
        print(f"[result] per-rank img/sec: {local_imgs_s:7.1f}", flush=True)
        print(f"[result] GLOBAL  img/sec : {global_imgs_s:7.1f}  "
              f"(over {size} ranks)", flush=True)

    # Clean return -> Horovod shuts the communicator down cleanly (rc=0). Do NOT call
    # os._exit() here: on multi-node runs a hard exit can race and kill rank 0's siblings.
    hvd.shutdown()


if __name__ == "__main__":
    main()