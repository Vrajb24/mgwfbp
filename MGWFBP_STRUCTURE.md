# MG-WFBP / Static-Schedule Bypass — Horovod 0.28.1 fork

> **⚠ UPDATE (2026-06-23): the custom "HVP" runtime profiler — `horovod/horovod/common/profile.{h,cc}`, the `HOROVOD_PROFILE` env var, the Python `ComputeRecorder` (`HVPROF_COMPUTE`) in `train_simple.py`, and the `hvprof_merge.py` merger — has been surgically REMOVED from the codebase and is being replaced by a coarse profiler ("PROF2"). Any HVP / `profile.{h,cc}` / `HVPROF_*` / `hvprof_merge` / `RESP_LIST`-span references below are HISTORICAL and no longer exist in the tree. Other components described here are unaffected.**

A fork of Horovod with three communication-layer additions for distributed-training research,
plus a low-overhead custom profiler. Upstream behavior is preserved unless the MG-WFBP env vars
below are set. All modifications live in `horovod/common/` so the CMake build is unchanged.

## The three mechanisms

1. **Baseline Horovod** — stock per-cycle behavior: the background thread negotiates which tensors
   are ready across ranks (an `MPI_Allreduce` over a readiness bitvector), greedily fuses up to a
   byte threshold, then allreduces each fused buffer.
2. **MG-WFBP** (group-aware fusion) — fuse only tensors an offline DP assigned to the same group
   (loaded from `mgwfbp_config.json`), gating each group until all its tensors arrive.
3. **Static-schedule bypass** — after a short warmup every rank has the deterministic per-cycle
   schedule; the background thread then replays it locally and **skips cross-rank negotiation**.

## New files in this fork (`horovod/common/`)

| file | role |
|---|---|
| `mgwfbp_config.{h,cc}` | parse `mgwfbp_config.json`; answer `SameGroup(t1,t2)` / `GetGroupId(name)` |
| `mgwfbp_static_schedule.{h,cc}` | bypass: warmup observation, cross-rank arm vote, `SynthesizeIfReady` replay |
| `mgwfbp_group_tracker.{h,cc}` | group-completion tracking (auto-disabled at `CYCLE_TIME<=0`) |
| `profile.{h,cc}` | **HVP** — opt-in per-rank profiler (RAII spans + async writer, Chrome-trace) |

## Modified upstream files (`horovod/common/`)

| file | what changed |
|---|---|
| `controller.cc` | config load; stable-sort ready list by `group_id`; `SameGroup` fusion guard; bypass armed fast-path; HVP `RESP_LIST`/`SYNTH` envelopes + cache-coord timing |
| `tensor_queue.{h,cc}` | held-message gate (`held_messages_`, `ReleaseGroupMessages`, `FlushTimedOutGroups`); `GATING_WAIT` events |
| `operations.cc` | MG-WFBP + HVP init/shutdown; bg-thread cycle/sleep handling; `SLEEP` span |
| `ops/mpi_operations.cc` | HVP data-plane spans: `ARRIVAL`, `MPI_ALLREDUCE`, `MEMCPY_IN/OUT` |

## Profiling (custom HVP)

- Enabled by `HOROVOD_PROFILE=<prefix>` → one Chrome-trace JSON per rank, written by a separate
  thread so the communication thread is not perturbed (low observer effect).
- Event/stage model + RAII timers are in `profile.h`; recording/writer/volume-control in `profile.cc`.
- The Python compute lane (`ComputeRecorder`) and the merge tool (`hvprof_merge.py`) that turns the
  per-rank files into a synchronized two-lane timeline + `breakdown.json` live in the **offline
  pipeline** (not in this repo).

## Key runtime env vars

| var | effect |
|---|---|
| `HOROVOD_MGWFBP_CONFIG=<path>` | enable MG-WFBP group fusion |
| `HOROVOD_MGWFBP_STATIC_SCHEDULE=1` + `HOROVOD_MGWFBP_STATIC_WARMUP=20` | enable bypass |
| `HOROVOD_PROFILE=<prefix>` | enable the HVP profiler |
| `HOROVOD_CYCLE_TIME` | bg-thread cycle: `0` = spin, `5` = sleep 5 ms |
| `HOROVOD_MGWFBP_TIMEOUT` | force-flush a stuck group after N seconds (default 10) |

⚠ Do **not** set `HOROVOD_FUSION_THRESHOLD=0` together with a MG-WFBP config — fused groups need the
default 64 MB buffer; this combination is guarded with a clear error (was a segfault).

## Reading order (to learn the code)

`profile.h` → `profile.cc` (how events are recorded cheaply) → `controller.cc`
(`RESP_LIST`/`SYNTH`, the negotiation vs bypass paths) → `ops/mpi_operations.cc` (data-plane spans) →
`tensor_queue.cc` (the group gate) → `operations.cc` (lifecycle) → `mgwfbp_static_schedule.cc`
(record/arm/replay) → `mgwfbp_config.cc`.

## Build

PyTorch target only. The build needs three workarounds (CMake 4.x policy, conda flatbuffers header
conflict, PEP517 isolation) handled by `rebuild_horovod.sh` in the pipeline repo. The TensorFlow
target's link failure is pre-existing/expected. Never `pip install -e .`.
