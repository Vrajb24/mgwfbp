#!/usr/bin/env python3
"""
Benchmark with FULL timeline instrumentation showing:
- Backward pass computation per layer (via gradient hooks)
- Horovod communication (allreduce)
- Overlap visualization

Supports multiple models: resnet50, vgg16, vgg19

This creates a merged timeline viewable in chrome://tracing
"""

import argparse
import json
import os
import time
import threading
from collections import defaultdict

import torch
import torch.nn as nn
import torchvision.models as models

# Initialize Horovod
import horovod.torch as hvd
hvd.init()

# Set device
device = torch.device('cpu')


MODEL_REGISTRY = {
    'resnet50': models.resnet50,
    'vgg16': models.vgg16,
    'vgg19': models.vgg19,
}

# ImageNet-style input sizes (all use 224x224)
MODEL_NUM_CLASSES = {
    'resnet50': 1000,
    'vgg16': 1000,
    'vgg19': 1000,
}


class TimelineRecorder:
    """Records events in Chrome tracing format."""

    def __init__(self, rank):
        self.rank = rank
        self.events = []
        self.start_time = None
        self.lock = threading.Lock()

    def set_start_time(self, t):
        self.start_time = t

    def _ts(self):
        return int((time.perf_counter() - self.start_time) * 1e6)

    def begin(self, name, category, pid=None, tid=None):
        if self.start_time is None:
            return
        with self.lock:
            self.events.append({
                'ph': 'B', 'name': name, 'cat': category,
                'ts': self._ts(),
                'pid': pid if pid is not None else f'Rank {self.rank}',
                'tid': tid if tid is not None else category
            })

    def end(self, name, category, pid=None, tid=None):
        if self.start_time is None:
            return
        with self.lock:
            self.events.append({
                'ph': 'E', 'name': name, 'cat': category,
                'ts': self._ts(),
                'pid': pid if pid is not None else f'Rank {self.rank}',
                'tid': tid if tid is not None else category
            })

    def complete(self, name, category, start_ts, end_ts, pid=None, tid=None, args=None):
        with self.lock:
            event = {
                'ph': 'X', 'name': name, 'cat': category,
                'ts': start_ts, 'dur': end_ts - start_ts,
                'pid': pid if pid is not None else f'Rank {self.rank}',
                'tid': tid if tid is not None else category
            }
            if args:
                event['args'] = args
            self.events.append(event)

    def save(self, filename):
        trace = {'traceEvents': self.events, 'displayTimeUnit': 'ms'}
        with open(filename, 'w') as f:
            json.dump(trace, f, indent=2)
        return len(self.events)


class GradientHookManager:
    def __init__(self, model, recorder):
        self.model = model
        self.recorder = recorder
        self.hooks = []
        self.grad_times = {}
        self.param_sizes = {}
        self.active = False

    def _make_grad_hook(self, name, size_mb):
        def hook(grad):
            if self.active and self.recorder.start_time is not None:
                ts = int((time.perf_counter() - self.recorder.start_time) * 1e6)
                self.grad_times[name] = ts
            return grad
        return hook

    def register_hooks(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                size_mb = param.numel() * param.element_size() / (1024 * 1024)
                self.param_sizes[name] = size_mb
                hook = param.register_hook(self._make_grad_hook(name, size_mb))
                self.hooks.append(hook)

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def start_recording(self):
        self.active = True
        self.grad_times = {}

    def stop_recording(self):
        self.active = False
        return dict(self.grad_times)


def merge_timelines(compute_file, horovod_file, output_file, recorder_start_time):
    """Merge compute timeline with Horovod timeline."""
    with open(compute_file) as f:
        compute_data = json.load(f)
    compute_events = compute_data.get('traceEvents', compute_data)

    horovod_events = []
    if os.path.exists(horovod_file):
        with open(horovod_file) as f:
            horovod_data = json.load(f)

        raw_events = horovod_data if isinstance(horovod_data, list) else horovod_data.get('traceEvents', [])

        pid_to_name = {}
        for e in raw_events:
            if e.get('name') == 'process_name' and e.get('ph') == 'M':
                pid_to_name[e.get('pid')] = e.get('args', {}).get('name', 'unknown')

        horovod_min_ts = float('inf')
        for e in raw_events:
            if 'ts' in e and isinstance(e.get('ts'), (int, float)) and e.get('ph') != 'M':
                horovod_min_ts = min(horovod_min_ts, e['ts'])

        for e in raw_events:
            if e.get('ph') == 'M':
                continue
            event_name = e.get('name', '')
            if not event_name or event_name == 'unnamed':
                continue
            ts = e.get('ts', 0)
            if not isinstance(ts, (int, float)):
                continue

            pid = e.get('pid')
            tensor_name = pid_to_name.get(pid, '').replace('allreduce.', '')
            new_event = {'ts': ts - horovod_min_ts, 'ph': e.get('ph'), 'pid': 'Communication'}

            if event_name == 'MPI_ALLREDUCE':
                new_event.update({'name': f'MPI: {tensor_name}', 'cat': 'MPI', 'tid': 'MPI_ALLREDUCE'})
            elif event_name == 'ALLREDUCE':
                new_event.update({'name': f'AR: {tensor_name}', 'cat': 'Allreduce', 'tid': 'ALLREDUCE'})
            elif 'NEGOTIATE' in event_name:
                new_event.update({'name': f'Neg: {tensor_name}', 'cat': 'Negotiate', 'tid': 'NEGOTIATE'})
            else:
                continue
            horovod_events.append(new_event)

    for e in compute_events:
        if 'pid' in e:
            e['pid'] = 'Computation'

    all_events = compute_events + horovod_events
    all_events.insert(0, {'name': 'process_name', 'ph': 'M', 'pid': 'Computation',
                          'args': {'name': 'Computation (Rank 0)'}})
    all_events.insert(1, {'name': 'process_name', 'ph': 'M', 'pid': 'Communication',
                          'args': {'name': 'Communication (Horovod)'}})
    all_events.sort(key=lambda x: x.get('ts', 0) if x.get('ph') != 'M' else -1)

    with open(output_file, 'w') as f:
        json.dump({'traceEvents': all_events, 'displayTimeUnit': 'ms'}, f)
    return len(compute_events), len(horovod_events)


def run_benchmark(args):
    rank = hvd.rank()
    size = hvd.size()
    model_name = args.model

    if rank == 0:
        print("=" * 70)
        print(f"BENCHMARK: {model_name.upper()} (batch={args.batch_size}, np={size})")
        print("=" * 70)

    # Create model
    model_fn = MODEL_REGISTRY.get(model_name)
    if model_fn is None:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    model = model_fn(weights=None)
    model = model.to(device)

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    num_grad_tensors = sum(1 for p in model.parameters() if p.requires_grad)
    if rank == 0:
        print(f"  Parameters: {total_params:,} ({total_bytes / 1024**2:.1f} MB)")
        print(f"  Gradient tensors: {num_grad_tensors}")

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    optimizer = hvd.DistributedOptimizer(
        optimizer, named_parameters=model.named_parameters(), op=hvd.Average)
    hvd.broadcast_parameters(model.state_dict(), root_rank=0)
    hvd.broadcast_optimizer_state(optimizer, root_rank=0)

    criterion = nn.CrossEntropyLoss()
    recorder = TimelineRecorder(rank)
    grad_manager = GradientHookManager(model, recorder)
    grad_manager.register_hooks()

    num_classes = MODEL_NUM_CLASSES.get(model_name, 1000)
    data = torch.randn(args.batch_size, 3, 224, 224, device=device)
    target = torch.randint(0, num_classes, (args.batch_size,), device=device)

    # Warmup
    if rank == 0:
        print("Warming up (2 iterations)...")
    model.train()
    for _ in range(2):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

    # Removed: hvd.allreduce(torch.tensor(0), name='barrier').  The bypass
    # cannot replay an allreduce whose name is absent from the MG-WFBP
    # config — once armed, it would drop the barrier tensor and the run
    # would hang.  The warmup iterations themselves naturally synchronise
    # ranks via their own gradient allreduces, so the explicit barrier
    # is unnecessary.

    if rank == 0:
        print(f"\nRunning {args.num_batches} batches with instrumentation...\n")

    start_time = time.perf_counter()
    recorder.set_start_time(start_time)
    batch_times = []

    for batch_idx in range(args.num_batches):
        batch_start = time.perf_counter()
        recorder.begin(f'Batch {batch_idx}', 'Batch', tid='Batch')

        # Forward
        fwd_start = time.perf_counter()
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        fwd_end = time.perf_counter()
        fwd_start_ts = int((fwd_start - start_time) * 1e6)
        fwd_end_ts = int((fwd_end - start_time) * 1e6)
        recorder.complete('Forward', 'Forward', fwd_start_ts, fwd_end_ts, tid='Forward')

        # Backward
        grad_manager.start_recording()
        bwd_start = time.perf_counter()
        loss.backward()
        bwd_end = time.perf_counter()
        bwd_start_ts = int((bwd_start - start_time) * 1e6)
        bwd_end_ts = int((bwd_end - start_time) * 1e6)
        recorder.complete('Backward', 'Backward', bwd_start_ts, bwd_end_ts, tid='Backward')

        grad_times = grad_manager.stop_recording()
        for name, ts in sorted(grad_times.items(), key=lambda x: x[1]):
            size_mb = grad_manager.param_sizes.get(name, 0)
            recorder.complete(f'Grad: {name}', 'Gradient', ts - 100, ts,
                              tid='Gradients', args={'size_mb': f'{size_mb:.3f}'})

        # Step
        step_start = time.perf_counter()
        optimizer.step()
        step_end = time.perf_counter()
        step_start_ts = int((step_start - start_time) * 1e6)
        step_end_ts = int((step_end - start_time) * 1e6)
        recorder.complete('Optimizer Step', 'Step', step_start_ts, step_end_ts, tid='Step')

        recorder.end(f'Batch {batch_idx}', 'Batch', tid='Batch')

        bt = time.perf_counter() - batch_start
        batch_times.append(bt * 1000)
        fwd_t = (fwd_end - fwd_start) * 1000
        bwd_t = (bwd_end - bwd_start) * 1000
        step_t = (step_end - step_start) * 1000

        if rank == 0:
            print(f"  Batch {batch_idx}: {bt*1000:.2f} ms "
                  f"(fwd: {fwd_t:.1f}, bwd: {bwd_t:.1f}, step: {step_t:.1f})")

    grad_manager.remove_hooks()

    compute_file = f'{args.output}_compute_rank{rank}.json'
    num_events = recorder.save(compute_file)
    if rank == 0:
        print(f"\nCompute timeline saved: {compute_file} ({num_events} events)")

    time.sleep(2)

    if rank == 0:
        horovod_file = os.environ.get('HOROVOD_TIMELINE', '')
        if horovod_file and os.path.exists(horovod_file):
            merged_file = f'{args.output}_merged.json'
            n_c, n_h = merge_timelines(compute_file, horovod_file, merged_file, start_time)
            print(f"Merged timeline saved: {merged_file} (compute={n_c}, horovod={n_h})")

        avg_time = sum(batch_times) / len(batch_times)
        print(f"\nAverage batch time: {avg_time:.2f} ms")
        print(f"Throughput: {args.batch_size * size / (avg_time/1000):.2f} img/sec")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-batches', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--output', type=str, default='full_timeline')
    parser.add_argument('--model', type=str, default='resnet50',
                        choices=list(MODEL_REGISTRY.keys()),
                        help='Model architecture (default: resnet50)')
    parser.add_argument('--num-threads', type=int, default=None)
    args = parser.parse_args()

    num_threads = args.num_threads
    if num_threads is None:
        num_threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    torch.set_num_threads(num_threads)

    if hvd.rank() == 0:
        print(f"Model: {args.model}")
        print(f"Torch threads per worker: {num_threads}")

    run_benchmark(args)


if __name__ == '__main__':
    main()
