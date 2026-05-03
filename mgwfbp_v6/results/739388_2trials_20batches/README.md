# Job 739388 — partial 4-mode comparison

**Status:** SLURM TIMEOUT at 1.5h (resubmitted as 739419 with 4h walltime).
Only **2 of 5 trials per mode completed** before SIGTERM.

**Profile used:** `profiles/8/resnet50_bs32_param-2node/`
(111 groups; built in the same allocation, Stage 1 took ~5 min).

**Compare config:** 4 modes × 2 trials × (5 warmup + 20 timed) batches.

## Files

| File | Purpose |
|---|---|
| `analyze_summary.json` | per-mode NEG / MPI_AR statistics by percentile, computed from the timelines |
| `*_t{N}_result.json` | per-trial batch-time samples: `avg_batch_time_ms`, `min_batch_time_ms`, `max_batch_time_ms`, `all_times_ms`, `stable_times_ms` |
| `*_t{N}_timeline.json` | Horovod timeline (Chrome trace format). Events: `NEGOTIATE_ALLREDUCE`, `ALLREDUCE`, `MPI_ALLREDUCE`, `MEMCPY_IN_FUSION_BUFFER`, `MEMCPY_OUT_FUSION_BUFFER`, `NEGOTIATE_BROADCAST`, `BROADCAST`, `MPI_BCAST` |

`cached_bypass_t2_result.json` is **missing** because that trial was in
progress when SIGTERM landed; its timeline file is partial.
`comparison_summary.json` is also absent — `compare.py` writes it after all
trials complete.

## Re-analyze locally

```bash
python ../../scripts/analyze.py .
```

Open any timeline in `chrome://tracing` to inspect the bg-thread schedule
visually.

## Expected resolution

Job 739419 (resubmit with `--time=04:00:00`) will provide the full 5×4=20
trials when complete; once that's in we'll have stable means for all four
modes.
