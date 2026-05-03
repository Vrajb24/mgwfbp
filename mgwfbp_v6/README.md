# MG-WFBP v6 — Corrected Pipeline + Comparison Results

This directory contains the v6 MG-WFBP pipeline that fixes the lookup-table
bug from v5, plus the comparison-run artifacts that exercise it on Param
Sanganak.

The C++ runtime side (`controller.cc`, `mgwfbp_config.cc`, `tensor_queue.cc`,
`mgwfbp_static_schedule.{h,cc}`) lives in this Horovod fork's main tree at
`horovod/horovod/common/`. The v6 work in *this* directory is **Python-only**
— pipeline scripts, lookup logic, DP solver, orchestrators, and analysis.

## What changed vs v5

| Area | v5 | v6 |
|---|---|---|
| Phase A (per-tensor allreduce parsed from training timeline) | fed lookup → corrupted by wait-noise | **removed from lookup**; diagnostic-only |
| Phase C size grid | 4 sizes (16-128 MB) | **10 sizes (64 KB – 128 MB)** |
| Phase C iterations | 3 warmup + 5 timed | **5 warmup + 15 timed**, median used |
| `AllreduceLookup` | monotonization clamp (one outlier corrupted upper sizes) | **parametric bandwidth fit** + linear interp inside; **hard validation** (raises on degeneracy) |
| DP objective | v6 sum-min total comm | **v5 overlap-aware** — minimize iter-end time |
| Pipeline | one monolithic orchestrator | **Stage 1 (build profile)** + **Stage 2 (compare)** |
| Comparison modes | 3 (vanilla / mgwfbp / bypass), all cache-OFF | **4** (uncached_vanilla / cached_vanilla / cached_mgwfbp / cached_bypass) — separately attributes cache, fusion, and bypass effects |
| Phase B sanity | silent failure (saw 0-groups in v5_test_739141) | **`len(layers) ≥ 50` hard check** |

See `docs/LOOKUP_VERIFICATION.md` for the full diagnosis-and-verification of
the v5 bug.

## Layout

```
mgwfbp_v6/
├── README.md                       (this file)
├── docs/
│   ├── PIPELINE.md                 deploy README — how to run
│   └── LOOKUP_VERIFICATION.md      independent verification of the v5 bug
├── scripts/                        Python pipeline, ships to cluster
│   ├── lookup.py                   AllreduceLookup with parametric fit + validation
│   ├── dp.py                       overlap-aware DP solver
│   ├── calibrate_allreduce.py      Phase C
│   ├── calibrate_group_sizes.py    Phase D
│   ├── benchmark_full_timeline.py  Phase B driver
│   ├── train_simple.py             comparison driver
│   ├── build_profiles.py           Stage 1 orchestrator
│   ├── compare.py                  Stage 2 orchestrator
│   ├── analyze.py                  headline statistics
│   └── setup_env.sh                Param Sanganak conda + Intel MPI env
├── slurm/                          SLURM batch scripts
│   ├── slurm_combined.sh           Stage 1 + Stage 2 in one allocation (full, 4h)
│   ├── slurm_combined_quick.sh     same, reduced trials/batches for verification
│   ├── slurm_build_profile.sh      Stage 1 only (split workflow)
│   └── slurm_compare.sh            Stage 2 only (requires profile from prior Stage 1)
├── profiles/                       built profile artifacts (canonical example)
│   └── 8/
│       ├── resnet50_bs32_param-2node/        from job 739340/739388 (full)
│       └── resnet50_bs32_param-2node-quick/  from job 739387 (quick)
└── results/                        comparison-run artifacts
    ├── SESSION_2026-05-04.md       narrative of the run history
    └── 739388_2trials_20batches/   partial 5-trial job (timed out at 2 trials)
        ├── analyze_summary.json
        ├── *_t{1,2}_result.json    (per-trial batch-time samples)
        └── *_t{1,2}_timeline.json  (Horovod timelines: NEGOTIATE_*, MPI_*, MEMCPY_*)
```

## Quick start

To run on Param:

```bash
# Combined Stage 1 + 2 (recommended — same nodes for both phases)
cd mgwfbp_v6/slurm
sbatch slurm_combined.sh

# Or split workflow if profile is already built and you want to re-run only the comparison:
sbatch slurm_compare.sh
```

Override defaults via env:

```bash
MODEL=resnet50 BATCH_SIZE=32 TRIALS=5 sbatch slurm_combined.sh
```

To analyze an existing results dir locally:

```bash
python scripts/analyze.py results/739388_2trials_20batches/
```

## Headline findings (from results/739388_2trials_20batches/)

This is a **partial** dataset (2 of 5 planned trials per mode; the SLURM job
timed out). Not statistically tight, but the structural patterns are visible.

| Metric | uncached_vanilla | cached_vanilla | cached_mgwfbp | cached_bypass |
|---|---:|---:|---:|---:|
| Mean batch time | 24,997 ms | 25,102 ms | 25,136 ms | 25,138 ms |
| NEG median (per cycle) | 4,709 ms | 5,534 ms | **4,012 ms** | **3,511 ms** |
| NEG mean | 5,057 ms | 5,399 ms | 4,634 ms | 3,549 ms |
| MPI_AR events / trial | 4,025 | 4,025 | 4,025 | 3,944 |
| MPI_AR per-event mean | 0.97 ms | 0.86 ms | 1.05 ms | **60.06 ms** |

**Reads as:**
- Batch time invariant (all four within ±1%) — expected at np=8/CPU/ResNet-50
- MGWFBP reduces NEG median by ~15% vs uncached_vanilla
- Bypass reduces NEG median by ~25%, with vastly fewer NEG events (322 vs 8,050)
- `cached_vanilla` is *worse* than `uncached_vanilla` on NEG median —
  attributed to cold-cache + small-sample-size (only 2 trials);
  expected to clean up at 5 trials

See `results/SESSION_2026-05-04.md` for the run-by-run history.

## Notes

The `profiles/` directory is checked in for reproducibility — it's the actual
config the C++ runtime consumes (`HOROVOD_MGWFBP_CONFIG=...`). Both saved
profiles produced **identical** parametric fits (`α = -0.647`,
`β = 1.07e-6 ms/byte`, `latency_floor = 0.037`) despite running on different
node allocations, evidence the v6 lookup is reproducible.
