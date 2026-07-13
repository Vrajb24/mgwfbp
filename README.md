# Horovod fork: MG-WFBP tensor fusion + static-schedule bypass

A research fork of [Horovod 0.28.1](https://github.com/horovod/horovod) implementing
**MG-WFBP (Merged-Gradient Wait-Free Backpropagation)** profile-guided tensor fusion and a
**static-schedule negotiation bypass**, developed for the M.Tech thesis *"Profile-Guided Tensor
Fusion and Coordination Elimination for Distributed Deep Learning on CPU Clusters"*
(IIT Kanpur, 2026). Upstream documentation: `README.rst`.

**Quick start on a SLURM cluster: [`examples/param_sanganak/GUIDE.md`](examples/param_sanganak/GUIDE.md).**

## What this fork does

Vanilla Horovod decides tensor fusion online: every background-thread cycle, all ranks run a
blocking **negotiation** (gather/broadcast of ready-tensor lists + a bitmap allreduce) and then
greedily fuse up to a 64 MB threshold. This fork replaces both decisions:

1. **MG-WFBP fusion** — a JSON config (built offline from a model profile + measured allreduce
   costs by a forward-DP solver) maps each gradient tensor to a `group_id`; Horovod fuses only
   within groups, so buffers match the model's backward structure instead of an arrival race.
2. **Static-schedule bypass** — after a warmup phase records the fusion schedule, ranks vote
   (an MPI AND-allreduce), **arm**, and thereafter replay the schedule locally — the per-cycle
   negotiation protocol is skipped entirely.

Measured on Param Sanganak (48-core Xeon nodes, 1 GbE): bypass removes 6–16× of coordination
time and 8–14× of MPI call volume with bit-exact gradients; on fully-occupied nodes this is a
**1.4–4.5× batch-time speedup** (model-dependent), 2.5× at Horovod's default 1 ms cycle time,
and +26% per-node throughput vs. leaving cores idle to protect the coordination thread.

## Modified / added files

| file | role |
|---|---|
| `horovod/common/mgwfbp_config.{h,cc}` | NEW — parses the JSON config; answers `SameGroup(a,b)` / `GetGroupId(name)` |
| `horovod/common/mgwfbp_static_schedule.{h,cc}` | NEW — bypass: warmup recording, cross-rank arming vote, local replay |
| `horovod/common/mgwfbp_group_tracker.{h,cc}` | NEW — group completion tracking |
| `horovod/common/simpleprof.{h,cc}` | NEW — 3-lane low-observer profiler (compute / negotiate-vs-synth / allreduce with bytes+group_id) |
| `horovod/common/controller.cc` | MODIFIED — config load, group-stable sort of ready tensors, `SameGroup` gate in `FuseResponses()` |
| `horovod/common/operations.cc` | MODIFIED — MG-WFBP init, bypass integration in the run loop, simpleprof hooks |
| `horovod/common/tensor_queue.{h,cc}` | MODIFIED — held-message gating (release tensors group-at-a-time) |
| `horovod/common/ops/mpi_operations.cc` | MODIFIED — allreduce-lane profiler hook |

## Runtime environment variables

| variable | effect |
|---|---|
| `HOROVOD_MGWFBP_CONFIG=<path>` | enable MG-WFBP fusion with this JSON config |
| `HOROVOD_MGWFBP_STATIC_SCHEDULE=1` | enable the bypass (requires the config too) |
| `HOROVOD_MGWFBP_STATIC_WARMUP=10` | background-thread work cycles to record before arming (default 20) |
| `HOROVOD_MGWFBP_TIMEOUT=10` | force-flush stuck groups after N seconds |
| `SIMPLEPROF_PREFIX=<path>` | write per-rank profiler CSVs `<path>.rank<R>.{compute,negotiate,allreduce}.csv` |
| `HOROVOD_LOG_LEVEL=info` | shows `MG-WFBP ... ENABLED` / `STATIC SCHEDULE ARMED` lines |

**Never set `HOROVOD_FUSION_THRESHOLD=0` together with MG-WFBP** — fused groups need the
default fusion buffer.

The config JSON needs `num_groups`, `tensor_to_group` (bare tensor names → group id; an
`allreduce.` prefix is stripped automatically) and a `groups` array with per-group metadata —
see `examples/param_sanganak/make_config.py` for a minimal generator.

## Building

Only the PyTorch target is supported/tested in this fork (the TensorFlow target has a known
flatbuffers link issue). Build with CMake directly (pip's build isolation cannot see PyTorch):

```bash
mkdir -p build_direct && cd build_direct
CMAKE_POLICY_VERSION_MINIMUM=3.5 cmake .. -DHOROVOD_WITH_PYTORCH=1 -DHOROVOD_WITH_MPI=1 \
    -DHOROVOD_WITHOUT_TENSORFLOW=1 -DHOROVOD_WITHOUT_MXNET=1 -DHOROVOD_WITHOUT_GLOO=1
make -j pytorch
# copy the built extension into your env's site-packages horovod/torch/
cp horovod/torch/mpi_lib_v2*.so $(python -c "import horovod.torch, os; print(os.path.dirname(horovod.torch.__file__))")/
```

Cluster-specific steps (Param Sanganak: miniforge3 env, Intel MPI, conda flatbuffers-header
conflict) are in `examples/param_sanganak/GUIDE.md`.
