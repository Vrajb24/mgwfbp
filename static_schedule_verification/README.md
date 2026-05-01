# Static-Schedule Bypass — Verification Artifacts

This directory accompanies the bypass implementation in `horovod/common/mgwfbp_static_schedule.{h,cc}`.

## Read order

1. **`SESSION_CONTEXT.md`** — orientation + handoff for next session
2. **`BYPASS_GUIDE.md`** — comprehensive technical reference (16 sections)

## Scripts

- **`train_resnet50_no_barrier.py`** — main benchmark driver (no `hvd.barrier()`)
- **`correctness_test.py`** — bit-exact baseline-vs-bypass comparison harness
- **`scaling/run*.sh`** — scaling experiment reproducers for np ∈ {2,4,8,16,32}

## Aggregated results

- **`scaling/master.log`** — np=2/4/8 trial timings (15 lines)
- **`scaling/master_np16.log`** — np=16 timings (10 lines)
- **`scaling/master_np32.log`** — np=32 timings (10 lines)

Per-trial individual log files (35 total at np ≤ 16, plus 10 at np=32) and
the multi-gigabyte design-iteration debug logs were excluded from this push.
