# Verification Critique: MGWFBP_LOOKUP_DIAGNOSIS.md

**Date:** 2026-05-03
**Verifier:** independent Claude Code session (Opus 4.7, local repo)
**Subject:** the diagnosis-and-fix proposal in `MGWFBP_LOOKUP_DIAGNOSIS.md`
**Verdict:** proceed with the fix, **but with required modifications below** — the proposal is structurally correct but has three real defects that must be fixed before shipping.

---

## TL;DR for the author

The diagnosis is structurally correct — the monotonization-clamping mechanism is real, the DP behavior on a degenerate lookup is real, and the v6 collapse to 2 groups is consistent with the code. **But the doc has three real defects** that must be addressed before shipping the fix:

1. **The Phase C iteration count claim is wrong** in two places (sections 6.2 and 6.3). The fix is therefore *incomplete* — densifying Phase C without bumping its warmup/repeats leaves the same noise-outlier pathology you're trying to escape.
2. **The MPI_ALLREDUCE event semantics are mis-described.** The conclusion (Phase A is wait-polluted) is right, but the mechanism is synchronization-wait *inside* MPI_Allreduce, not "bg-thread queue wait + transfer."
3. **The headline noise statistics (91% / 183%) cannot be verified from local artifacts.** The np=16 directory the doc cites (`v5_job2_medium_np16_739128`) is not in the local extract — only an aborted run (`_739015`) is. Several load-bearing claims in §3.1, §4.2, §4.5, §5.1, §5.2 are therefore taken on the cluster Claude's word.

---

## Verification of each claim

### §2 / §4.3 — AllreduceLookup monotonization

✓ **Confirmed but with a precision note.** The class is at `run_experiment_v5.py:72-79` (doc says `~73-79` — close enough). It runs in `__init__` on whatever entries are passed; the orchestrator calls it twice (line 493 with Phase A only, then line 499 with Phase A + Phase C merged). Phase A entries are *already-monotonized* by the time they're merged with Phase C, so the second call's clamping behaves the same as if both fed in raw. The doc is right in spirit; just say it precisely.

### §4.1 — Phase A timeline parsing

✓ **Confirmed at `run_experiment_v5.py:230-257`** (doc says `~165-195` — line numbers stale). It reads `MPI_ALLREDUCE` B/E pairs, divides by 1000 (μs→ms), skips first 3 batches (`WARMUP_SKIP=3`), averages the rest.

### §4.1 — "MPI_ALLREDUCE event = bg-thread queue-wait + transfer"

✗ **Mechanism is mis-described, conclusion is right.** Looking at `mpi_operations.cc:78-90`:
```cpp
timeline.ActivityStartAll(entries, MPI_ALLREDUCE);  // line 79
const void* sendbuf = ... ? MPI_IN_PLACE : fused_input_data;
int op = MPI_Allreduce(...);                          // lines 83-86
timeline.ActivityEndAll(entries);                     // line 90
```
The B/E pair brackets *only* the `MPI_Allreduce()` call. The bg-thread queue wait, NEGOTIATE_ALLREDUCE, and fusion-buffer copy are separate events. So the time isn't "queue-wait + transfer"; it's *synchronization wait inside MPI_Allreduce* + transfer. At cycle=0/fusion=0/np=16, ranks reach each per-tensor `MPI_Allreduce()` at very different times (because OS scheduling and gradient-emission jitter dominate per-tensor coordination). The slowest rank's arrival time bounds when the call returns for everyone, so fast ranks see (slow_arrival − own_arrival) of pure wait inside MPI_Allreduce. Same conclusion (it's not a transfer-time signal), but the framing in the doc is wrong. **Fix the wording in §4.1.**

### §4.2, §4.3, §4.5 — np=16 lookup_v1 has 22/23 entries clamped to 652 ms

? **Cannot directly verify.** `/tmp/mgwfbp_results/v5_job2_medium_np16_739015/` contains *only* `phase_a_timeline.json` (1.2 MB) — no `lookup_v1.json`, no `calibration*.json`. The 739128 directory the doc cites is not in `mgwfbp_v5_results.tar.gz`. From the partial Phase A timeline I recomputed:
- Median CV across 23 tensors with ≥2 samples: **40%** (NOT the doc's 183%)
- Tensors with CV > 50%: **43.5%** (NOT 91%)
- Widest spread tensor: `layer4.1.bn1.weight` → 1135 ms vs 3332 ms across just 2 samples, CV = 70%

But the run only has 2 samples per tensor (run aborted after ~5 batches), so the noise statistics are heavily under-sampled and mean little. **The qualitative claim (Phase A is severely noisy) is supported**: even with n=2, fc.bias spans 60–111 ms for a 4 KB tensor. A single 652 ms outlier at 8 KB is clearly within the realized distribution. **The specific 91%/183% figures should be presented as cluster Claude's measurement, not as a verified fact.**

### §4.4 — DP collapses correctly on flat lookup

✓ **Mechanism confirmed; specific 2-group result not directly verified.** Independent run of the DP on the np=8 lookup at `v5_job1_small_np8_739127/lookup_v1.json` gives **4 groups, 103.15 ms predicted** — exactly matching the run's `config_v1_4g.json` and `comparison_summary.json` (`predicted_total_comm_ms: 103.15490...`). The DP is deterministic and correct.

The np=8 lookup has **15 distinct time values across 23 entries** (clamping is mild). To get 2 groups you need a much flatter lookup. From the noise distribution I observed at np=16, "22 of 23 entries identical" *is* plausible if a single Phase A 8 KB outlier lands at >> the Phase C floor (~140 ms at 134 MB).

### §5 — Phase D dipped at 97.4 MB measuring 384 ms vs lookup's 652 ms

? **Cannot verify** (no `calibration_groups.json` in 739015). On np=8 runs that DO have it:
- 134 MB → 140 ms (Phase C, all 4 runs ± 4 ms)
- Phase D's measurements at 8–9 MB sizes are 7–10 ms (consistent ~ 1 ms/MB at np=8)

So Phase C/D agreement at np=8 is excellent, supporting the doc's "Phase C/D are clean" thesis.

### §5 — Non-determinism: 4, 5, 9, 11, 13 groups across np=8 runs

✓ **Confirmed.** I independently see:
- 739127: `config_v1_4g.json`, `config_v2_5g.json`
- 739089: `config_v1_13g.json`, `config_v2_11g.json`
- 739163: `config_v1_9g.json`, `config_v2_5g.json`
- 739141: `config_v1_0g.json`, `config_v2_0g.json` ← **degenerate, see "side bugs" below**

Same orchestrator, same model, same np=8 → wildly different group counts. ✓ **Strong support for the "Phase A roll-of-the-dice" claim.**

### §6.2 — "Each measurement is 5 warmup + 10 timed"

✗ **WRONG.** This is the most material error in the doc. Reading `calibrate_allreduce.py:24-25`:
```python
warmup = 3
repeats = 5
```
Phase C uses **3 warmup + 5 timed**, not 5+10. Phase D's `calibrate_group_sizes.py:33-34` is the one with 5+10. The doc has confused the two scripts. This is repeated in §6.3 ("with 5 warmup + 10 timed iters in calibrate_allreduce.py the chance of an outlier surviving the average is low") which is justifying the safety of Option A based on the wrong iteration count.

### §5.3 — C++ runtime references

✓ Mostly confirmed, line numbers stale:
- `tensor_queue.cc:42-52` has `GetMGWFBPTimeoutSeconds()` defaulting to 10
- `tensor_queue.cc:73-106` has `FlushTimedOutGroups()` and logs `"Force-flushing group X after Ys timeout (received N/M tensors)"`
- `controller.cc:381-398` does the stable_sort by group_id (doc said `~344-365`)
- `controller.cc:1075-1097` does the SameGroup check in fusion (doc said `~1001-1036`)
- `mgwfbp_config.cc:251-258` strips `allreduce.` prefix in `NormalizeTensorName`
- **No num_groups limit found** in the C++ code — the parser allocates `groups_.resize(num_groups_)` on whatever the JSON says (line 123). Even 161 single-tensor groups would be fine.

---

## Strengths of the proposed fix

1. **Correctly identifies the failure mechanism.** The path Phase A outlier → monotonization clamp → flat lookup → DP minimizes group count is real.
2. **Minimally invasive.** 4 small Python edits, no DP/C++ changes.
3. **Empirically supported.** Phase C reproduces 134 MB → 140 ms ± 4 ms across 4 independent runs (np=8) — clean methodology.
4. **Adds a sanity check** that would have caught the np=16 incident immediately.
5. **Correctly defers v6→v5 DP question** as orthogonal (the lookup must be fixed first regardless).

---

## Weaknesses of the proposed fix

### W1. Phase C iteration count is too low (CRITICAL)
The fix densifies Phase C from 4 to 13 sizes, but doesn't bump iterations. Phase C still runs **3 warmup + 5 timed** per size. On Ethernet at np=16, 5 timed iterations is in the same regime as Phase A's per-tensor measurements that the diagnosis (correctly) calls "wait-polluted." The fix's own argument in §6.3 — "with 5+10 iters the chance of an outlier surviving the average is low" — is bypassed because Phase C doesn't use 5+10.

**Required additional change**: `calibrate_allreduce.py:24-25`
```python
warmup = 5     # was: 3
repeats = 10   # was: 5
```
Or better, **15** repeats; per-size cost is dominated by setup, the marginal cost of more iterations is small (~30 s total at np=16 for 13 sizes).

### W2. Sanity check is too weak (`unique_times <= 2`)
- A flat lookup with 3 distinct values slips past
- Could false-positive on a real plateau (latency-dominated regime for small sizes naturally has equal times)
- Doesn't detect the failure mode "lookup is clamped to a single high value"

**Better sanity check**:
```python
# Verify the lookup spans a reasonable bandwidth range.
times = [t for _, t in lookup_v1.entries]
sizes = [s for s, _ in lookup_v1.entries]
small_t = lookup_v1.get_time(1024)              # 1KB
large_t = lookup_v1.get_time(128 * 1024 * 1024) # 128MB
ratio = large_t / max(small_t, 0.01)
if ratio < 50:
    sys.exit(f'ERROR: lookup time ratio 128MB/1KB = {ratio:.1f}x; '
             f'expected >50x. Likely Phase C is corrupted. {dict(lookup_v1.entries)}')

# Also verify monotonization didn't clamp >50% of entries together
from collections import Counter
top_count = Counter(times).most_common(1)[0][1]
if top_count > len(times) // 2:
    sys.exit(f'ERROR: {top_count}/{len(times)} entries clamped to same value; '
             f'lookup is degenerate.')
```

### W3. Monotonization is the wrong defense
§6.3 keeps monotonization as a "no-op on clean data" but acknowledges it can clamp on a single Phase C outlier. With the wrong iteration count (W1), this risk is higher than the doc claims. **Better approach**: drop monotonization entirely and replace with a **parametric bandwidth model** fit by least squares:

```python
# Fit time = max(latency, bytes / bandwidth)
import numpy as np
sizes = np.array([s for s, _ in entries], dtype=float)
times = np.array([t for _, t in entries], dtype=float)
# Linear regression of times against sizes for the bandwidth-bound regime
mask = sizes >= 1e6  # ≥1 MB
slope, intercept = np.polyfit(sizes[mask], times[mask], 1)
bandwidth_bytes_per_ms = 1.0 / slope
latency_ms = max(intercept, np.min(times[~mask])) if (~mask).any() else intercept
```
Then `get_time(bytes)` returns `max(latency_ms, intercept + slope * bytes)`. This naturally rejects single outliers via least-squares averaging and is robust to Phase D refinement.

For the immediate fix, **Option B (drop monotonization) is safer** than Option A given the iteration-count issue.

### W4. Doesn't verify Phase B is healthy
The 0-group case (`v5_test_739141/config_v1_0g.json` with `total_tensors: 0`) shows that **Phase B's `extract_backward_profile()` (lines 260-287) can return an empty layer list** — this isn't the lookup bug, it's a Phase B bug, but it's the same orchestrator. The fix doesn't add a sanity check that `len(layers) == expected_tensor_count` (~161 for ResNet-50). One-line addition:
```python
if len(layers) < 50:
    sys.exit(f'ERROR: Phase B produced only {len(layers)} layers; expected ~161 for ResNet-50')
```

### W5. The SLURM time budget is fine, but should be confirmed
`slurm_v5.sh:8` has `--time=04:00:00`. Estimated runtime: Phase A+B (~6 min) + Phase C (current: ~30 s, after densification + iter bump: ~3 min) + Phase D (~1 min) + 15 trials × 25 s/trial × 20 batches at np=8 (~125 min) = ~2.5 hours. Headroom is comfortable. But at np=16 with bigger model/batch the picture could be tighter — worth a back-of-envelope before shipping.

### W6. Doesn't address why mgwfbp could still tie with vanilla even after lookup fix
Even with a correct 7-group config, v6 DP doesn't model overlap. If backward computation can hide most of the allreduce cost at smaller group counts, the catch-all-at-the-end pattern v6 produces leaves overlap on the table. **The fix predicts mgwfbp will "no longer be slower than vanilla — at minimum tie"** (§7) — fine; but the user's actual goal is to *beat* vanilla. I'd argue the v6→v5 DP question should be tackled in the same PR, not deferred:
- v5 DP is already at `~/calculate_v5.py` and battle-tested
- Swap is small: replace the call site at line 509/562
- The lookup feeds either DP identically
Doing both at once means fewer round-trips to Param.

### W7. Phase A still consumed by `build_lookup` for `name_to_size`
The proposed code in §6.1 bypasses `build_lookup` entirely:
```python
lookup_v1 = AllreduceLookup([(e['size_bytes'], e['time_ms']) for e in calib])
```
But `build_lookup` (lines 309-325) also reads `phase_a_compute_rank0.json` to get `name_to_size`. The fix doesn't need this since Phase C/D already give `(size, time)` pairs. Fine. But the orchestrator at line 459 *requires* `phase_a_compute_rank0.json` to exist (`sys.exit(1)` otherwise) — Phase A's compute file is still required even though we don't use it for the lookup. The fix should leave that check in place (to avoid running Phase A in vain), or explicitly note that Phase A's output is now diagnostic-only.

### W8. Phase C 13-size list has questionable boundaries
`'0.001,0.004,0.016,0.064,0.256,1,2,4,8,16,32,64,128'` MB. Sizes ≤1KB on a 1Gbps Ethernet at np=16 are *purely latency-bound* — the network's MTU and TCP-coalescing will make 1KB and 4KB indistinguishable. Measurements there will be all the same value, which under monotonization is fine, but tells the DP nothing useful. Consider:
- Drop the sub-1KB sizes (1B and 4KB are noise floor)
- Add 0.5 MB and 12 MB to densify the bandwidth-bound shoulder where Phase A failed

```python
calib_env['CALIBRATE_SIZES'] = '0.016,0.064,0.256,0.5,1,2,4,8,12,16,24,32,48,64,96,128'  # 16 sizes
```

---

## Side bugs noticed (out of scope but worth tracking)

1. **`v5_test_739141` 0-groups failure**: Phase B's `extract_backward_profile()` returned 0 tensors. Root cause unknown — could be a missing `'Backward'` category in the trace, or `ph='X'` events not generated. The orchestrator should validate.
2. **`mgwfbp_config.cc` regex JSON parsing**: lines 100-113 use `std::regex` to parse `"name": value` pairs. Works but will silently drop tensors with quotes or special chars in names. Not a current concern but noted.
3. **`run_experiment_v5.py:158` silently swallows `subprocess.TimeoutExpired`** with a comment "Tolerates TimeoutExpired silently — some bypass runs may hang." This is a load-bearing assumption: if Phase A or Phase C hangs and times out, the orchestrator will continue with stale or missing artifacts. Should at least distinguish "expected hang on bypass" from "unexpected hang on Phase A/C."
4. **Line citations in the diagnosis doc itself are stale.** Several functions are off by 50-100 lines. Easy to fix; future revisions of the doc should regenerate citations from the actual file state.
5. **Comparison `HOROVOD_CACHE_CAPACITY=0`** (lines 364, 370) artificially slows vanilla. Doc acknowledges this in §9. Worth flagging that any "+16% vs vanilla" claim is against this artificial baseline.

---

## Recommendation

**Proceed, but with these required changes before shipping to Param**:

1. **(REQUIRED)** Bump `calibrate_allreduce.py` iterations to `warmup = 5; repeats = 10` (W1). Without this, the fix's central claim (Phase C is clean) is undermined by its own implementation.
2. **(REQUIRED)** Strengthen the sanity check (W2) — `unique_times <= 2` is too narrow.
3. **(REQUIRED)** Fix the doc's three precision errors:
   - §6.2/§6.3: Phase C is 3+5, not 5+10
   - §4.1: MPI_ALLREDUCE bounds the call, not "queue-wait + transfer"
   - §3.1/§4.2/§4.5: present 91%/183% as the cluster Claude's measurement, not verified locally
4. **(RECOMMENDED)** Drop monotonization (Option B) given W1; or replace with parametric bandwidth fit (W3).
5. **(RECOMMENDED)** Add Phase B sanity check `len(layers) ≥ 50` (W4).
6. **(RECOMMENDED, but do later)** Swap v6→v5 DP in the same PR (W6) — high-value, low-cost.

**The verifier's confidence**: high on the mechanism (90%), moderate on the specific np=16 numbers (60% — local artifacts incomplete). The fix is on the right track but the iteration-count issue makes it incomplete *as currently written*. Land the required changes, run on Param at np=16, and report back; expect somewhere between 5 and 12 groups depending on which sizes actually reach the bandwidth-bound regime cleanly.

---

## What I didn't verify

- The 739128 directory's `lookup_v1.json` contents (only the cluster Claude's report)
- Phase D's 97.4 MB → 384 ms measurement
- The full noise statistics (Q7) — only a partial run was local
- That the DP gives 7 groups on Phase C+D only at np=16 (no Phase C+D for np=16 locally)
- The bypass code path (explicitly out of scope)

For these, you're trusting the Param session's reports. If you want a stronger empirical foundation before shipping, re-run the diagnostic battery on Param after applying the fix and verify the lookup looks like a smooth bandwidth curve before kicking off the full comparison.
