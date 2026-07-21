# GPU functional port — results (2026-07-21)

First run of the MG-WFBP Horovod fork on GPUs: 2× NVIDIA RTX PRO 2000 (Blackwell, 16 GB,
**70 W power cap**), PCIe Gen5 x8 P2P (**no NVLink**), NCCL 2.29.7 data path, PyTorch 2.12
nightly/cu130. ResNet-50, np=2 (one rank per GPU), batch 32/rank, 5 warmup + 20 measured
batches, three modes: **baseline** (stock Horovod) / **grouped** (161 tensors → 8 groups ≤16 MB,
greedy packing) / **bypass** (grouped + static-schedule replay, `HOROVOD_MGWFBP_STATIC_WARMUP=10`).

**Scope note:** this is a single-run *functional* test — it establishes that the mechanisms
work and what the instruments see on GPUs. It is not a statistics campaign (that is the
follow-up: 20 trials/cell, vgg16, host-CPU starvation sweep, cycle-time probe). Absolute times
are specific to 70 W-capped cards. Full raw evidence: `TEST_REPORT.md` (the original test
report), `data/`, and the timeline traces in the test bundle.

## Findings

### 1. Batch time ties across modes — `figures/gpu_batch_time.*`
Baseline 166.3 ms · grouped 166.6 ms · bypass 166.6 ms (means over 20 measured batches, one
run). Expected: at 2-GPU scale the full-gradient allreduce (~8.6 ms) hides completely under
the ~160 ms backward pass, so no grouping or coordination strategy can move wall-clock time.
This mirrors the CPU campaign's healthy-occupancy control.

### 2. The bypass eliminates negotiation on GPUs — `figures/gpu_negotiate_elimination.*`
Steady state (2nd half of run, native Horovod timeline): baseline negotiates every tensor
instance (2,576 NEGOTIATE_ALLREDUCE events, mean span 13.4 ms), grouped negotiates the same
count at 3.8 ms mean, **bypass records zero** — it negotiates only iteration 1 (161 events),
arms after 14 cycles, then replays. The central CPU result transfers unchanged: coordination
is a property of the host-side runtime, not of the compute device.

### 3. Grouping makes the NCCL collective itself cheaper — `figures/gpu_nccl_subop.*`
Mean NCCL_ALLREDUCE sub-operation: baseline 3.30 ms → grouped 1.28 ms → bypass 1.29 ms
(**2.6× lower**). The 8 fixed 16 MB fusion buffers produce more uniform collectives than
baseline's ragged dynamic fusion. This is a GPU-specific effect (on the CPU cluster, grouped
per-event times were *higher* — fewer, larger messages on a slow link); it is invisible in
batch time here (finding 1) but would matter wherever the collective is exposed.
Single-run observation — to be confirmed with trials.

### 4. Numerical equivalence, not bit-exactness — `figures/gpu_loss_agreement.*`
Batch 1 loss is bit-identical across all three modes (7.000089). From batch 2 the losses
diverge (max 8.2e-4 at batch 2, growing chaotically later) — the signature of GPU
floating-point reduction-order nondeterminism amplified by SGD, not of an algorithmic
difference. On CPU/MPI the same comparison is bit-exact for the whole run. The follow-up
campaign adds the control that makes this rigorous (rerun-vs-rerun divergence envelope of a
single mode vs the mode-vs-mode envelope).

## Interpretation for the thesis
The GPU port demonstrates *generality*: config parsing, group gating, arming, and replay all
function unchanged over NCCL; negotiation exists on GPU training and is eliminated the same
way. What this hardware cannot show is scaling (np=2 only, no NVLink, no fabric) — the
coordination-cost-vs-scale story remains the CPU cluster's. The open GPU question is whether
host-CPU starvation surfaces coordination into batch time (the planned cpuset sweep).

## Contents
- `figures/` — the four figures above (PDF + PNG, thesis palette: baseline red / grouped
  orange / bypass blue)
- `data/` — per-batch times + losses per mode (from run logs), steady-state timeline summary
- `scripts/plot_gpu_functional.py` — regenerates the figures from `data/`
- `TEST_REPORT.md` — the original functional-test report (build fixes, criteria, deviations)

Reproduction: the run scripts, patches (vendored ResNet-50, CUDA driver patch), config, and
timeline traces are in the test bundle `mgwfbp_gpu_test_2026-07-21.tar.gz` (repo scripts
`run_matrix.sh` / `run_timeline.sh` / `parse_timeline.py`).
