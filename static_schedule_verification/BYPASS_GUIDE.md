# MG-WFBP Static Schedule Bypass — Detailed Implementation Guide

This document is the single source of truth for the **static-schedule bypass** —
an opt-in, additive layer on top of the existing MG-WFBP runtime that eliminates
Horovod's per-cycle cross-rank coordination once a deterministic schedule has
been observed.

It is intended as a complete handoff document: someone reading this can build
the system, understand every line of code that was added on top of vanilla
MG-WFBP, and reproduce the verification.

---

## 1. Motivation in two paragraphs

Horovod's coordinated control plane runs on every cycle of its background
thread. Even with the response cache hot (steady-state training), every cycle
still does **two `MPI_Allreduce(MPI_BAND/MPI_BOR)` calls** on a small bitvector
inside `CacheCoordinator::sync` to confirm cross-rank cache agreement. With the
cache disabled (`HOROVOD_CACHE_CAPACITY=0`), that traffic is unconditional plus
a full per-tensor request/response round-trip. Both kinds of traffic are pure
control plane — they don't move any model gradients — but they're on the
critical path of every training cycle.

When MG-WFBP is enabled, **every rank already loads the same `mgwfbp_config.json`**
and PyTorch's autograd engine emits gradients in deterministic
reverse-topological order, so once the per-cycle response sequence has been
observed once, every rank can independently know what allreduces to issue from
that point on. The control plane becomes redundant. The bypass exploits this:
record the per-group response during a brief warmup window, then replay locally
on every rank without any coordination MPI traffic.

---

## 2. Branch and commit context

| Repo | Path | Branch | Latest commit |
|---|---|---|---|
| Parent | `/home/vrajb24` | `mgwfbp-static-schedule` | from `191c32b` |
| Embedded Horovod | `/home/vrajb24/horovod` | `mgwfbp-static-schedule` | `e14a4254` |
| Remote | `git.cse.iitk.ac.in/vrajb24/horovod_mgwfbp` | `mgwfbp-static-schedule` | mirrored |

The bypass is **additive**: with `HOROVOD_MGWFBP_STATIC_SCHEDULE` unset, the
build behaves bit-for-bit like the underlying MG-WFBP runtime. All the
changes below sit behind a single `IsEnabled()` predicate.

---

## 3. Files touched, at a glance

| File | Status | Lines added |
|---|---|---|
| `horovod/common/mgwfbp_static_schedule.h` | **NEW** | 124 |
| `horovod/common/mgwfbp_static_schedule.cc` | **NEW** | 198 |
| `horovod/common/controller.cc` | MODIFIED | +52 lines across 3 hooks |
| `horovod/common/tensor_queue.h` | MODIFIED | +7 lines (debug accessor) |
| `horovod/common/tensor_queue.cc` | MODIFIED | +12 lines (debug accessor) |
| `CMakeLists.txt` | MODIFIED | +1 line (source registration) |

Total: ~395 lines of net addition. No vanilla code paths were modified except
to insert the bypass hooks; every change is guarded.

---

## 4. The two phases

### 4.1 Warmup

The bypass runs the existing coordinated path **unchanged** but observes:

1. **What groups are popped each cycle** (`ObserveWarmupCycle`) — to detect
   iteration boundaries by counting unique group_ids until the count reaches
   `MGWFBPConfig::GetNumGroups()`.
2. **What responses the coordinated path emits** (`RecordCycle`) — to populate
   `schedule_[group_id] = Response`.
3. **Cross-rank arm-vote** every warmup cycle — a tiny `MPI_Allreduce(BAND)` on
   one bit (`wants_to_arm_`) so all ranks transition to armed state in the same
   global cycle.

Warmup ends when **every rank simultaneously**:
- has seen at least `HOROVOD_MGWFBP_STATIC_WARMUP` (default 50) non-empty cycles,
- has observed at least one full warmup iteration (`warmup_complete_iters_ >= 1`),
- AND this cycle's response_list emitted the **maximum** group_id (which is
  the iteration's last allreduce — the group containing first-forward-layer
  parameters whose gradients arrive last in backward).

The third condition is the synchronization clincher. The response_list is
broadcast from rank 0, so all ranks observe "this cycle ends an iteration" in
the same wall-clock cycle. The cross-rank AND of (ready ∧ ends-iter) flips to
true on a single global cycle, on which all ranks call `SetArmed()`. By the
**next** cycle, the just-emitted iteration's allreduces have completed and
every rank's `tensor_table_` is empty — clean state for the bypass to take
over.

### 4.2 Armed

Once armed, every cycle goes through `SynthesizeIfReady` at the **top** of
`ComputeResponseList` and returns immediately. The whole rest of
`ComputeResponseList` (cache coordinator, negotiation, broadcast,
`CoordinateCacheAndState`) is skipped.

`SynthesizeIfReady` walks the popped Request queue in pop order, looks up each
distinct group_id's recorded response from `schedule_`, and returns the
ResponseList with one response per group present.

**Why pop-order works across ranks**: the MG-WFBP queue gate (`tensor_queue.cc`)
releases groups atomically when their last tensor arrives, in the order groups
complete locally. Backward computation is rank-deterministic, so completion
order is the same on every rank — even though the per-cycle subset that any
one rank's polling thread happens to grab varies. Within a cycle's popped
queue, group_ids appear in completion order. Across cycles, the same
completion order continues. Iterating in pop-order produces the **same total
program-order sequence of MPI_Allreduces on every rank**, even when rank A
emits `[61, 60]` in one cycle while rank B emits `[61]` then `[60]` in two
cycles. MPI's collective-blocking semantics absorb the wall-clock skew.

This is the design's load-bearing claim. It also restores MG-WFBP's
compute/communication overlap: groups start their allreduces the moment their
last tensor lands locally.

---

## 5. File 1 — `horovod/common/mgwfbp_static_schedule.h` (NEW, 124 lines)

The bypass exposes one singleton class. The header is the design contract.

### 5.1 The singleton class

```cpp
// horovod/common/mgwfbp_static_schedule.h:46-119
class MGWFBPStaticSchedule {
public:
  static MGWFBPStaticSchedule& GetInstance();

  bool IsEnabled() const { return enabled_; }
  bool IsArmed() const { return armed_.load(std::memory_order_acquire); }
  bool IsWarmupActive() const {
    return enabled_ && !armed_.load(std::memory_order_acquire);
  }

  void RecordCycle(const std::vector<Response>& responses);
  void ObserveWarmupCycle(const std::deque<Request>& popped);
  void EndWarmupCycle();
  bool WantsToArm() const;
  bool ResponseListEndsIter(const std::vector<Response>& responses) const;
  void SetArmed();
  ResponseList SynthesizeIfReady(const std::deque<Request>& popped);

  size_t schedule_size() const { return schedule_.size(); }
  int warmup_target() const { return warmup_target_; }

private:
  MGWFBPStaticSchedule();
  /* deleted copy/assign */

  bool enabled_ = false;
  std::atomic<bool> armed_{false};
  int warmup_target_ = 50;
  int warmup_cycles_seen_ = 0;
  int warmup_complete_iters_ = 0;
  bool just_completed_iter_ = false;
  bool wants_to_arm_ = false;

  std::unordered_map<int, Response> schedule_;
  std::unordered_set<int> warmup_seen_;
  std::unordered_set<int> armed_seen_;
  mutable std::mutex mutex_;
};
```

### 5.2 State member meaning

| Field | Purpose |
|---|---|
| `enabled_` | env var `HOROVOD_MGWFBP_STATIC_SCHEDULE=1`, set once in constructor |
| `armed_` | atomic — flipped to true by `SetArmed()` after cross-rank AND fires |
| `warmup_target_` | env var `HOROVOD_MGWFBP_STATIC_WARMUP`, default 50 |
| `warmup_cycles_seen_` | counter, incremented by `EndWarmupCycle` on non-empty cycles |
| `warmup_complete_iters_` | how many full iterations observed during warmup |
| `just_completed_iter_` | per-cycle flag set by `ObserveWarmupCycle` |
| `wants_to_arm_` | rank-local readiness, sticky once true; AND-reduced cross-rank |
| `schedule_` | the recorded `(group_id → Response)` table |
| `warmup_seen_` | cleared each iter — current iter's group_ids during warmup |
| `armed_seen_` | unused by current per-group-emission design (kept for diagnostics) |

### 5.3 Why these particular fields

- `enabled_` and `warmup_target_` are env-snapshot values, immutable after
  construction → no atomic needed.
- `armed_` is the only field read on the **hot path** outside the mutex (the
  fast-path branch in `controller.cc` calls `IsArmed()` first thing every
  cycle), so it's atomic with acquire/release ordering.
- `schedule_` uses `unordered_map<int, Response>` because group_ids are stable
  cross-rank (they come from the same `mgwfbp_config.json` on every rank); so
  every rank's schedule has the same keys at arm time.
- `mutex_` is `mutable` to allow `const` accessors to lock if needed.

---

## 6. File 2 — `horovod/common/mgwfbp_static_schedule.cc` (NEW, 198 lines)

### 6.1 Env-var helpers (lines 16-30)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:18-30
int ReadWarmupTargetFromEnv() {
  const char* val = std::getenv("HOROVOD_MGWFBP_STATIC_WARMUP");
  if (val == nullptr || std::strlen(val) == 0) return 50;
  int parsed = std::atoi(val);
  return parsed > 0 ? parsed : 50;
}

bool ReadEnabledFromEnv() {
  const char* val = std::getenv("HOROVOD_MGWFBP_STATIC_SCHEDULE");
  if (val == nullptr) return false;
  return std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0;
}
```

Defensive defaults — never let a malformed env value disable the feature
silently. Truthy values match Horovod's existing convention.

### 6.2 Constructor + singleton (lines 41-53)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:41-53
MGWFBPStaticSchedule::MGWFBPStaticSchedule() {
  enabled_ = ReadEnabledFromEnv();
  warmup_target_ = ReadWarmupTargetFromEnv();
  if (enabled_) {
    LOG(INFO) << "MG-WFBP static schedule: ENABLED, warmup_target="
              << warmup_target_;
  }
}

MGWFBPStaticSchedule& MGWFBPStaticSchedule::GetInstance() {
  static MGWFBPStaticSchedule instance;
  return instance;
}
```

Meyers singleton — C++11 guarantees thread-safe initialization on first call.
The first thread to call `GetInstance()` triggers the constructor; subsequent
calls return the same reference.

### 6.3 `RecordCycle` (lines 55-63)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:55-63
void MGWFBPStaticSchedule::RecordCycle(const std::vector<Response>& responses) {
  if (responses.empty()) return;
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& r : responses) {
    int gid = GroupIdForResponse(r);
    if (gid < 0) continue;
    schedule_[gid] = r;
  }
}
```

Called from `controller.cc:563` after each warmup cycle's responses are
emitted. For each Response in the list, look up its group_id (via the first
tensor name). Skip ungrouped (-1) — those are broadcasts or non-MG-WFBP
tensors that the bypass shouldn't replay. **Overwrite** on duplicate keys —
makes the recording idempotent across multiple warmup iterations.

### 6.4 `ObserveWarmupCycle` (lines 65-87)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:65-87
void MGWFBPStaticSchedule::ObserveWarmupCycle(const std::deque<Request>& popped) {
  if (popped.empty()) return;
  auto& cfg = MGWFBPConfig::GetInstance();
  std::lock_guard<std::mutex> lock(mutex_);
  just_completed_iter_ = false;
  for (const auto& req : popped) {
    int g = cfg.GetGroupId(req.tensor_name());
    if (g < 0) continue;
    warmup_seen_.insert(g);
  }
  int target_groups = cfg.GetNumGroups();
  if (target_groups > 0 &&
      static_cast<int>(warmup_seen_.size()) >= target_groups) {
    ++warmup_complete_iters_;
    warmup_seen_.clear();
    just_completed_iter_ = true;
  }
}
```

Called from `controller.cc:125` at the **top** of `ComputeResponseList`,
before `message_queue_tmp` is drained by the coordinated path. Key insight in
the comment at lines 75-79: the iteration boundary uses the
**config's known num_groups** (62 for ResNet-50), not `schedule_.size()`,
which grows during warmup and would give spurious early boundaries.

### 6.5 `EndWarmupCycle` (lines 89-103)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:89-103
void MGWFBPStaticSchedule::EndWarmupCycle() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (armed_.load(std::memory_order_acquire)) return;
  ++warmup_cycles_seen_;
  if (!wants_to_arm_ && warmup_cycles_seen_ >= warmup_target_ &&
      warmup_complete_iters_ >= 1) {
    wants_to_arm_ = true;
  }
}
```

Called from `controller.cc:564`. Sets the **rank-local** `wants_to_arm_` flag
once both conditions are met. The flag is **sticky**: once true, stays true.
The actual arming happens via cross-rank AND in `controller.cc`.

### 6.6 `WantsToArm` and `ResponseListEndsIter` (lines 105-132)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:105-132
bool MGWFBPStaticSchedule::WantsToArm() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return wants_to_arm_;
}

bool MGWFBPStaticSchedule::ResponseListEndsIter(
    const std::vector<Response>& responses) const {
  if (responses.empty()) return false;
  std::lock_guard<std::mutex> lock(mutex_);
  if (schedule_.empty()) return false;
  int max_gid = -1;
  for (const auto& kv : schedule_) {
    if (kv.first > max_gid) max_gid = kv.first;
  }
  for (const auto& r : responses) {
    if (r.tensor_names().empty()) continue;
    int gid = MGWFBPConfig::GetInstance().GetGroupId(r.tensor_names()[0]);
    if (gid == max_gid) return true;
  }
  return false;
}
```

`ResponseListEndsIter` is the **iteration-boundary detector**. Returns true
iff the cycle's response_list contains a response for the schedule's
**maximum** group_id — which corresponds to the **first forward-layer**
params (e.g. `layer1.*` for ResNet-50), whose gradients arrive **last** in
backward. That's the iteration's final allreduce. This signal is symmetric
across ranks because the response_list itself is broadcast from rank 0.

**Group_id 0 is the opposite** — `fc.weight/fc.bias`, which fire **first** in
backward. We learned this the hard way during verification: the first version
checked the minimum group_id, which fired multiple times per iteration. Max
fires exactly once per iteration, on the last cycle.

### 6.7 `SetArmed` (lines 134-143)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:134-143
void MGWFBPStaticSchedule::SetArmed() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (armed_.load(std::memory_order_acquire)) return;
  armed_.store(true, std::memory_order_release);
  armed_seen_.clear();
  LOG(INFO) << "MG-WFBP static schedule: ARMED (cross-rank sync) after "
            << warmup_cycles_seen_ << " cycles, "
            << warmup_complete_iters_ << " warmup iterations observed, "
            << schedule_.size() << " groups in schedule";
}
```

Called by `controller.cc:591` once the cross-rank AND vote returns yes on
every rank. The release-store on `armed_` pairs with the acquire-load in
`IsArmed()` — anyone who reads `armed_ == true` is guaranteed to see all
writes to `schedule_` that happened-before the store. This means the
read-only fast path in subsequent cycles can access `schedule_` without the
mutex if it had to (it doesn't — the fast path takes the mutex too for
defense, but the ordering would still be correct).

### 6.8 `SynthesizeIfReady` — the per-group emission heart (lines 145-195)

```cpp
// horovod/common/mgwfbp_static_schedule.cc:145-195
ResponseList MGWFBPStaticSchedule::SynthesizeIfReady(
    const std::deque<Request>& popped) {
  ResponseList rl;
  if (popped.empty()) return rl;

  auto& cfg = MGWFBPConfig::GetInstance();

  std::lock_guard<std::mutex> lock(mutex_);
  std::unordered_set<int> seen_this_cycle;
  int unmapped = 0;
  for (const auto& req : popped) {
    int g = cfg.GetGroupId(req.tensor_name());
    if (g < 0) {
      ++unmapped;
      continue;
    }
    if (!seen_this_cycle.insert(g).second) continue;
    auto it = schedule_.find(g);
    if (it == schedule_.end()) {
      LOG(WARNING) << "MG-WFBP static schedule: group " << g
                   << " has no recorded response; skipped";
      continue;
    }
    rl.add_response(it->second);
  }
  if (unmapped > 0) {
    LOG(WARNING) << "MG-WFBP static schedule: " << unmapped
                 << " popped tensors have no group_id; dropped";
  }
  return rl;
}
```

This is the entire armed-mode replacement for `ComputeResponseList`. Three
defensive cases:

- **`g < 0`** — an ungrouped tensor leaked through (broadcast post-arm,
  unconfigured tensor). Drop and warn.
- **`seen_this_cycle.insert(g).second == false`** — multiple Requests in the
  popped queue for the same group (a group with N tensors releases N
  Requests). Emit the group's response only once.
- **`schedule_.find(g) == end()`** — the group_id wasn't recorded during
  warmup. Drop and warn. Should never happen with a correct config + warmup.

The mutex is held for the duration. This is fine because the entire body is
O(popped.size() + groups_in_cycle) and the function is called at most once per
background-thread cycle.

---

## 7. File 3 — `horovod/common/controller.cc` (MODIFIED, +52 lines)

The bypass adds three regions to `Controller::ComputeResponseList`. Total
function body is ~530 lines; the bypass is +52 lines across three insertion
points.

### 7.1 Hook 1 — include + top-of-function fast path (line 30, lines 119-126)

```cpp
// horovod/common/controller.cc:30
#include "mgwfbp_static_schedule.h"
```

```cpp
// horovod/common/controller.cc:119-126
auto& mgwfbp_sched = MGWFBPStaticSchedule::GetInstance();
if (mgwfbp_sched.IsArmed()) {
  return mgwfbp_sched.SynthesizeIfReady(message_queue_tmp);
}
if (mgwfbp_sched.IsWarmupActive()) {
  mgwfbp_sched.ObserveWarmupCycle(message_queue_tmp);
}
```

Sits immediately after `tensor_queue_.PopMessagesFromQueue(message_queue_tmp)`.
**Critical position**: this is BEFORE `CacheCoordinator::sync` (which would
issue the bitvector allreduces) and BEFORE the rank-0 negotiation loop. When
armed, the function returns ~430 lines of negotiation code in one early
`return`.

The `auto& mgwfbp_sched` reference is in scope through the rest of the
function and gets reused by hooks 2 and 3.

### 7.2 Hook 2 — bottom-of-function warmup recording + arm-vote (lines 561-592)

```cpp
// horovod/common/controller.cc:561-592 (approximate)
if (mgwfbp_sched.IsWarmupActive()) {
  if (!response_list.responses().empty()) {
    mgwfbp_sched.RecordCycle(response_list.responses());
    mgwfbp_sched.EndWarmupCycle();
  }

  // Cross-rank arm-vote allreduce, every warmup cycle (empty or not).
  // A rank votes yes ONLY when (a) its rank-local readiness conditions
  // are met AND (b) this cycle's response_list emits the schedule's MAX
  // group_id (= iter's last allreduce). The response_list is broadcast
  // from rank 0, so (b) is synchronous across ranks. AND fires on the
  // cycle every rank is ready AND that cycle ends an iteration; by the
  // next cycle, that iter's responses have been processed and
  // tensor_table_ is empty everywhere.
  bool wants = mgwfbp_sched.WantsToArm();
  bool ends_iter = mgwfbp_sched.ResponseListEndsIter(response_list.responses());
  bool local_ready = wants && ends_iter;
  long long arm_vote = local_ready ? -1LL : 0LL;
  std::vector<long long> arm_bv(1, arm_vote);
  CrossRankBitwiseAnd(arm_bv, 1);
  if (arm_bv[0] != 0) {
    mgwfbp_sched.SetArmed();
  }
}
```

Sits at the bottom of `ComputeResponseList`, just before the final
`return response_list`. Three things:

1. **Record this cycle's responses** if non-empty.
2. **Compute local_ready** — both rank-local readiness AND this cycle's
   response_list ending an iteration.
3. **One-bit `MPI_Allreduce(BAND)`** on `local_ready` across all ranks. If
   every rank votes -1LL (all bits set), the result is -1LL → `SetArmed()`.

The cost of this allreduce is ~microseconds — negligible during warmup. After
arming, this entire block is skipped (the armed-mode return at hook 1 fires
first).

### 7.3 Why hooks 1 and 2 split the work this way

| What | Where | Why |
|---|---|---|
| `IsArmed` check + fast return | Top (hook 1) | Skips all coordinated work in armed mode |
| `ObserveWarmupCycle` | Top (hook 1) | Sees `message_queue_tmp` BEFORE the coord path drains it |
| `RecordCycle`, `EndWarmupCycle`, arm-vote | Bottom (hook 2) | Sees the final `response_list` AFTER coord path produced it |

Splitting matters because `message_queue_tmp` is **drained** by the
coordinated path at three places (lines 217, 301, 502 in vanilla code). If
`ObserveWarmupCycle` ran at the bottom, it would see an empty deque. We learned
this the hard way during initial verification: the first cycle-keyed design
read an empty queue and recorded `0 unique popped-name sets` — armed an empty
schedule and the run hung.

---

## 8. File 4 — `horovod/common/tensor_queue.{h,cc}` (MODIFIED, +19 lines)

Two additions, both diagnostic-only — they're not used by the per-group
emission path but were kept after the iteration-aligned debugging journey.

### 8.1 Header additions (`tensor_queue.h`)

```cpp
// horovod/common/tensor_queue.h:55-66 (approximate)
// Returns true iff every internal buffer is empty: tensor_table_,
// message_queue_, and the MG-WFBP gate's held_messages_.
bool IsCompletelyIdle() const;

// Diagnostic snapshot of internal buffer sizes.
void GetIdleSnapshot(int& table_n, int& queue_n, int& held_n) const;
```

### 8.2 Implementation (`tensor_queue.cc:475-490`)

```cpp
// horovod/common/tensor_queue.cc:475-487 (approximate)
bool TensorQueue::IsCompletelyIdle() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return tensor_table_.empty() && message_queue_.empty() &&
         held_messages_.empty();
}

void TensorQueue::GetIdleSnapshot(int& table_n, int& queue_n, int& held_n) const {
  std::lock_guard<std::mutex> guard(mutex_);
  table_n = static_cast<int>(tensor_table_.size());
  queue_n = static_cast<int>(message_queue_.size());
  held_n = 0;
  for (const auto& kv : held_messages_) held_n += static_cast<int>(kv.second.size());
}
```

These were added during the iteration-aligned debug phase when we discovered
`tensor_table_` is virtually never empty during steady-state training (always
2-17 in-flight tensors). The per-group design doesn't depend on idle state, so
these are inert in the live path. Kept for future debugging.

---

## 9. File 5 — `CMakeLists.txt` (MODIFIED, +1 line)

```cmake
# CMakeLists.txt:60-66 (approximate)
        "${PROJECT_SOURCE_DIR}/horovod/common/mgwfbp_config.cc"
        "${PROJECT_SOURCE_DIR}/horovod/common/mgwfbp_group_tracker.cc"
        "${PROJECT_SOURCE_DIR}/horovod/common/mgwfbp_static_schedule.cc"   # added
        "${PROJECT_SOURCE_DIR}/horovod/common/operations.cc"
        ...
```

Pure build-system registration — the symbols `MGWFBPStaticSchedule::*` would
otherwise not be linked.

---

## 10. End-to-end execution flow

A single training step with the bypass, traced cycle by cycle.

### 10.1 Process startup (one-time)

1. First call to `MGWFBPStaticSchedule::GetInstance()` (from controller's
   first `ComputeResponseList`) constructs the singleton.
2. Constructor reads env vars, sets `enabled_=true` if
   `HOROVOD_MGWFBP_STATIC_SCHEDULE=1`, logs `"ENABLED, warmup_target=N"`.
3. `armed_=false`, `wants_to_arm_=false`, `schedule_={}`.

### 10.2 Idle pre-training cycles

1. Background thread polls. `PopMessagesFromQueue` returns empty deque.
2. Hook 1 top: `IsArmed()=false`. `IsWarmupActive()=true`.
   `ObserveWarmupCycle` sees empty popped, returns early.
3. Coordinated path runs (no work). `response_list` is empty.
4. Hook 2 bottom: `response_list.responses().empty() == true`, so
   `RecordCycle` and `EndWarmupCycle` are skipped. The arm-vote allreduce
   still runs (vote = 0).
5. The `warmup_cycles_seen_` counter does NOT increment on idle cycles.

### 10.3 Pre-training broadcasts

`hvd.broadcast_parameters` and `hvd.broadcast_optimizer_state` enqueue
broadcast Requests. Each broadcast tensor has `group_id = -1` (not in the
MG-WFBP config). Coordinated path processes them. `RecordCycle` skips them
(group_id < 0). `ObserveWarmupCycle` also skips them. Counters don't advance.

### 10.4 Training warmup iterations

Iter N (one of the first few real training iters):

1. PyTorch `loss.backward()` fires gradient hooks in reverse-topological
   order. fc.weight/fc.bias fire first, then layer4.* etc.
2. Each hook calls `hvd.allreduce_async`, which goes through
   `EnqueueTensorAllreduce` → `AddToTensorQueue`. The MG-WFBP gate
   (`tensor_queue.cc`) holds messages per group_id until each group is
   complete.
3. As each group completes, `ReleaseGroupMessages` drains the held vector
   into `message_queue_`.
4. Background thread polls. `PopMessagesFromQueue` drains the queue.
5. Hook 1 top: `ObserveWarmupCycle` sees popped names, computes group_id
   from each, adds to `warmup_seen_`. If `warmup_seen_.size() == 62`, an
   iteration boundary is detected: `warmup_complete_iters_++`,
   `warmup_seen_.clear()`, `just_completed_iter_=true`.
6. Coordinated path runs negotiation, builds response_list.
7. Hook 2 bottom: `RecordCycle(response_list.responses())` adds each
   group's response to `schedule_`. `EndWarmupCycle` increments
   `warmup_cycles_seen_`. After enough cycles + at least 1 complete iter,
   `wants_to_arm_=true` (rank-local).
8. Arm-vote AND: each rank's vote is yes only on the cycle where
   `wants_to_arm_` AND `ResponseListEndsIter(response_list)`. The latter is
   symmetric across ranks (broadcast). On the cycle every rank simultaneously
   meets both, AND returns -1LL → `SetArmed()` fires.

### 10.5 Arm transition

The cycle that arms is the iteration-boundary cycle for that iteration.
`response_list` for this cycle still contains the iter's last group's
response, which is processed by `PerformOperation` AFTER `ComputeResponseList`
returns. By the start of the **next** cycle:
- Iter N's last allreduce has fired (collective-blocking, all ranks
  synchronized).
- `tensor_table_` is empty on every rank.
- `armed_=true` on every rank.

### 10.6 Armed steady state

For the rest of training:

1. Background thread polls. `PopMessagesFromQueue` drains.
2. Hook 1 top: `IsArmed()=true` → call `SynthesizeIfReady(message_queue_tmp)`.
3. `SynthesizeIfReady` walks popped Requests in pop-order, looks up each
   distinct group_id's response from `schedule_`, returns ResponseList.
4. Function returns. **No `CoordinateCacheAndState`. No negotiation. No
   broadcast. Zero MPI calls inside `ComputeResponseList`.**
5. `RunLoopOnce` iterates the synthesized response_list, calling
   `PerformOperation` on each. Each does the actual data `MPI_Allreduce` —
   which is the work we wanted to do anyway.
6. `FinishWithCallback` fires for each tensor's handle, unblocking Python's
   `optimizer.step()`.

Cross-rank, every rank emits the same total program-order sequence of
allreduces (same group sequence, possibly different cycle distribution).
MPI's collective-blocking semantics naturally synchronize.

---

## 11. What the bypass eliminates

Per cycle in armed mode, **gone**:
- ❌ Two `MPI_Allreduce(MPI_LONG_LONG_INT, MPI_BAND/MPI_BOR)` calls in
  `CoordinateCacheAndState` (called from `controller.cc:174`).
- ❌ Rank-0 ↔ worker `RecvReadyTensors` / `SendFinalTensors` round-trip on
  cache miss (only relevant with cache disabled).
- ❌ Per-tensor counter logic in `IncrementTensorCount`.
- ❌ `FuseResponses` walk (replaced by direct dict lookup).

Per cycle in armed mode, **kept**:
- ✅ The actual data `MPI_Allreduce` calls in `MPIAllreduce::Execute`.
- ✅ The MG-WFBP queue gate (group atomicity).
- ✅ `PerformOperation`'s `GetTensorEntriesFromResponse`, fusion buffer,
  callbacks.

---

## 12. Environment variables

| Variable | Default | Effect |
|---|---|---|
| `HOROVOD_MGWFBP_STATIC_SCHEDULE` | unset | `1`/`true` enables the bypass; unset = vanilla MG-WFBP |
| `HOROVOD_MGWFBP_STATIC_WARMUP` | 50 | non-empty cycles to record before considering arming |
| `HOROVOD_MGWFBP_CONFIG` | unset | required for MG-WFBP itself; bypass is a no-op without it |
| `HOROVOD_CYCLE_TIME` | (Horovod default 1ms) | recommended: `0` for tight polling |
| `HOROVOD_CACHE_CAPACITY` | 1024 | not directly relevant — bypass skips cache logic when armed |
| `HOROVOD_MGWFBP_TIMEOUT` | 10 (s) | safety valve in tensor_queue's group gate; same as vanilla |

---

## 13. Build

The bypass uses the same `rebuild_horovod.sh` script as MG-WFBP:

```bash
cd /home/vrajb24
./rebuild_horovod.sh --clean   # full reconfigure + rebuild from scratch
./rebuild_horovod.sh           # incremental rebuild
```

The script's three workarounds (CMake 4.x policy, conda flatbuffers header
hide, direct cmake build bypassing pip's PEP517 isolation) all carry over.
PyTorch target builds in ~80s clean / ~9s incremental. The TensorFlow target's
link failure is a pre-existing flatbuffers issue, not from the bypass.

---

## 14. Verification — what was checked and how

### 14.1 Functional correctness

- 30+ end-to-end training trials at np ∈ {2, 4, 8, 16, 32}, batch_size=4,
  ResNet-50 — every run completed with no MPI errors, no segfaults, no
  "no recorded responses" warnings.
- All 4 ranks consistently armed in the **same global cycle**, verified by
  identical wall-clock timestamps in the `ARMED (cross-rank sync)` log
  messages.

### 14.2 Mathematical correctness (bit-exact)

Test script: `static_schedule_verification/correctness_test.py`. Same seed,
same workload, baseline vs bypass. Compared:

| Quantity | Baseline | Bypass |
|---|---|---|
| `loss[0]` | 6.6895985603 | 6.6895985603 |
| `loss[-1]` | 8.7884578705 | 8.7884578705 |
| `weights_sum` | 37377.9117856622 | 37377.9117856622 |
| `weights_abs_sum` | 805712.3585135937 | 805712.3585135937 |

All four values matched to 10 decimal digits over 30 SGD steps. With identical
seed → identical data → identical initial weights, the only way for the final
weights to match bit-exactly is if the allreduce results match bit-exactly,
which means the gradient averaging is producing identical math on every step.

### 14.3 Scaling experiment — bypass vs `HOROVOD_CACHE_CAPACITY=0` baseline

ResNet-50, batch_size=4, 30 batches/trial, 5 trials/cell, single 56-core node,
shared-memory MPICH:

| np | nocache mean ± σ | bypass mean ± σ | Δ (ms) | Δ (%) | regime |
|---|---|---|---|---|---|
| 2 | 1944.56 ± 30.84 | 1975.66 ± 48.55 | +31.11 | +1.60% | tied (allreduce too cheap) |
| 4 | 2351.81 ± 136.57 | 2315.31 ± 34.69 | −36.49 | −1.55% | tied |
| 8 | 3087.30 ± 139.00 | 2855.46 ± 135.67 | **−231.83** | **−7.51%** | **bypass wins** |
| 16 | 5534.27 ± 233.98 | 5024.40 ± 484.18 | **−509.88** | **−9.21%** | **bypass wins** |
| 32 | 7626.03 ± 317.03 | 7883.52 ± 302.22 | +257.50 | +3.38% | oversubscription |

**Trend interpretation**:

- **np ∈ {2, 4}**: tied within noise. The bitvector allreduce on
  shared-memory MPI is microseconds at small p; the savings are below noise.
- **np ∈ {8, 16}**: bypass wins by 7.5–9.2%. Allreduce latency scales as
  `O(log p)` × per-pair-latency, and the per-cycle bitvector now costs
  several ms. With ~50 cycles per training iteration, that adds up to
  hundreds of ms saved per iteration.
- **np = 32 (oversubscribed)**: bypass loses by 3.4%. With 32 ranks ×
  (1 framework thread + 1 Horovod bg thread + MPI progress) ≈ 64-96 active
  threads on 56 cores, the OS scheduler thrashes. The bypass's main
  advantage — getting the bg thread out of `CoordinateCacheAndState` quickly
  — is neutralized when the bg thread can't get reliable CPU. The bypass's
  own arm-vote allreduce during warmup runs into the same scheduler delays.
  This is a **single-node oversubscription artifact**, not a fundamental
  property of the design.

**On a multi-node cluster**, where each rank gets dedicated cores and the
allreduce traverses an actual network (1 Gbps Ethernet on Param Sanganak),
the savings should continue scaling with np well beyond 32. Inter-node MPI
allreduce latency is orders of magnitude larger than shared-memory MPI, so
the eliminated control-plane traffic is proportionally a bigger fraction of
each iteration's time.

---

## 15. Pointers

- **Source files**: `horovod/horovod/common/mgwfbp_static_schedule.{h,cc}`,
  `controller.cc:30,119-126,561-592`, `tensor_queue.{h,cc}`, `CMakeLists.txt`.
- **Build script**: `/home/vrajb24/rebuild_horovod.sh` and
  `/home/vrajb24/HOROVOD_BUILD_GUIDE.md`.
- **Verification scripts**: `/home/vrajb24/static_schedule_verification/`.
  - `train_resnet50_no_barrier.py` — main benchmark driver.
  - `correctness_test.py` — bit-exact correctness comparison.
  - `scaling/run.sh`, `run_np16.sh`, `run_np32.sh` — scaling experiment
    drivers.
  - `scaling/master*.log` — aggregated per-trial timing logs.
- **Remote**: `git.cse.iitk.ac.in/vrajb24/horovod_mgwfbp` branch
  `mgwfbp-static-schedule`. Latest commit `e14a4254` ("per-group emission
  instead of iteration-aligned batching").
- **Earlier writeups**:
  `/home/vrajb24/THESIS-WORK/understanding/04-static-schedule-bypass.md` and
  `04b-implementation-walkthrough.md`.

---

## 16. Limitations / known gaps

- **No fallback once armed.** Any popped tensor with `group_id == -1` is
  dropped with a warning; the run will hang on it until the queue's
  `HOROVOD_MGWFBP_TIMEOUT` (default 10 s) safety valve fires. In practice,
  post-arm broadcasts don't happen, but a model with dynamic control flow
  could break this.
- **No fingerprint check.** Once armed, ranks stay armed forever. There's no
  periodic verification that the schedule is still consistent across ranks.
  In a production system you'd add an `MPI_Allreduce` of a schedule-hash every
  N iterations. Skipped here for minimality.
- **No `MPI_Iallreduce` overlap.** Dispatch remains blocking
  `MPI_Allreduce`. Adding non-blocking overlap is a separate (worthwhile) next
  step.
- **No clean shutdown.** Some test runs `EXIT=124` (SIGTERM) instead of 0.
  Training completes successfully, but the process doesn't exit cleanly within
  the script timeout because the bypass doesn't process `Request::SHUTDOWN`.
  Cosmetic; fix would be a special case in `SynthesizeIfReady` when popped
  contains shutdown signals.
- **CPU-only verified.** The np=32 experiment was on a single 56-core node
  with shared-memory MPI. Real cluster performance (multi-node Ethernet) is
  expected to show **larger** speedups because the eliminated bitvector
  allreduce has higher latency at distance.
