# GPU functional test — results (2026-07-21)

MG-WFBP Horovod fork on 2× NVIDIA RTX PRO 2000 (Blackwell, 16 GB, 70 W cap), PCIe P2P
(no NVLink), NCCL data path. ResNet-50, np=2 (one rank per GPU), batch 32/rank,
5 warmup + 20 measured batches. Modes: baseline (stock Horovod) / grouped
(161 tensors → 8 groups ≤16 MB) / bypass (grouped + static-schedule replay).
Single functional run; timing figures are per-batch values from one run.

## gpu_batch_time
Per-batch time distributions: baseline 166.3 ms · grouped 166.6 ms · bypass 166.6 ms —
a three-way tie, expected at 2-GPU scale where the ~8.6 ms full-gradient allreduce hides
completely under the ~160 ms backward pass.

## gpu_negotiate_time_and_events
NEGOTIATE_ALLREDUCE in steady state (2nd half of run, native Horovod timeline):
baseline 2,576 events at 13.4 ms mean span · grouped 2,542 at 3.8 ms · **bypass 0** —
it negotiates only iteration 1 (161 events), arms after 14 cycles, then replays with no
negotiation. The coordination-elimination result transfers to GPUs unchanged.

## gpu_nccl_allreduce
Mean NCCL_ALLREDUCE sub-operation: baseline 3.30 ms → grouped 1.28 ms → bypass 1.29 ms
(2.6× lower) — the 8 uniform 16 MB fusion buffers produce cheaper collectives than
baseline's dynamic fusion. Invisible in batch time at this scale; single-run observation.
