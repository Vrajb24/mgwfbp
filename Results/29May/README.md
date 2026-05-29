# Avg NEGOTIATE_ALLREDUCE time — np 2/4/8/16 (baseline vs bypass)

Metric: per-event mean NEGOTIATE_ALLREDUCE duration (`neg_mean_ms`).
Baseline = vanilla Horovod (uncached_vanilla); Bypass = static-schedule.

| np | nodes | baseline avg NEG (ms) | bypass avg NEG (ms) |
|---:|:-----:|----------------------:|--------------------:|
| 2 | 1 | 962 | 508 |
| 4 | 2 | 1904 | 1434 |
| 8 | 4 | 3464 | 2508 |
| 16 | 4 | 8829 | 8105 |

## Provenance
- Node mapping (current runs): np2=1, np4=2, np8=4, np16=4 nodes.
- np2/np8/np16 NEG values: identical across the original 2-node runs and the
  new runs, so the copied `*_analyze_summary.json` are the matching source files.
- **np4 bypass = 1434** is from the NEW run; its JSON is not in this bundle.
  The copied np4-bypass file (old 2-node run, 2199 ms) is renamed
  `*_SUPERSEDED_2node_2199ms.json` to avoid confusion. Point me to the new
  run dir and I will drop in the matching file.
