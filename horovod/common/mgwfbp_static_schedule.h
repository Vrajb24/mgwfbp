// MG-WFBP Static Schedule — iteration-aligned coordination-free allreduce.
//
// When HOROVOD_MGWFBP_STATIC_SCHEDULE=1, the controller records each cycle's
// responses keyed by their MG-WFBP group_id during a warmup window of
// HOROVOD_MGWFBP_STATIC_WARMUP non-empty cycles (default 50). After
// warmup, AND at the next clean iteration boundary, the singleton becomes
// "armed" and subsequent cycles bypass CoordinateCacheAndState + rank-0
// negotiation entirely.
//
// Per-cycle replay is unsafe because pop timing is non-deterministic
// across ranks (the polling thread races against the queue gate's per-
// group atomic releases, and adjacent groups can flip in completion
// order due to CPU scheduling jitter). So we replay at ITERATION
// granularity instead: each rank accumulates popped group_ids across
// armed cycles and only emits responses when it has seen all groups in
// the schedule. At that point it emits ALL recorded responses in
// ascending group_id order. Every rank emits the same 62 allreduces in
// the same order; cross-rank wall-clock skew is absorbed by MPI's
// blocking semantics on each MPI_Allreduce.
//
// Arming is also iteration-aligned: warmup ends only when both the cycle
// counter has hit the target AND a clean iteration boundary has been
// observed during warmup. This guarantees the first armed cycle starts
// with an empty seen-group set and a fresh iteration of work.
//
// No fallback. Once armed, the coordinated path never runs again. Any
// non-grouped (group_id == -1) tensor that arrives post-arm is dropped
// with a warning; the run will hang on it until HOROVOD_MGWFBP_TIMEOUT.

#ifndef HOROVOD_MGWFBP_STATIC_SCHEDULE_H
#define HOROVOD_MGWFBP_STATIC_SCHEDULE_H

#include <atomic>
#include <cstddef>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "message.h"

namespace horovod {
namespace common {

class MGWFBPStaticSchedule {
public:
  static MGWFBPStaticSchedule& GetInstance();

  bool IsEnabled() const { return enabled_; }
  bool IsArmed() const { return armed_.load(std::memory_order_acquire); }
  bool IsWarmupActive() const {
    return enabled_ && !armed_.load(std::memory_order_acquire);
  }

  // Called from the warmup path's hook at the bottom of
  // ComputeResponseList. Records each emitted Response keyed by its
  // group_id (skipping -1 entries — broadcasts, ungrouped tensors).
  void RecordCycle(const std::vector<Response>& responses);

  // Called from the warmup path's hook at the TOP of ComputeResponseList,
  // before message_queue_tmp gets drained. Tracks group_ids popped this
  // cycle in warmup_seen_; when warmup_seen_ reaches the configured
  // group count, increments warmup_complete_iters_ and clears the set.
  // This counts how many full iterations the warmup has observed.
  void ObserveWarmupCycle(const std::deque<Request>& popped);

  // Called from the warmup path. Increments cycles-seen counter and
  // updates wants_to_arm_ if rank-local readiness conditions are met
  // (cycle target hit AND >= 1 full iteration observed AND this cycle
  // just completed an iteration). Does NOT arm directly — the
  // controller does a cross-rank AND of wants_to_arm_ each warmup cycle
  // and calls SetArmed() when every rank votes yes.
  void EndWarmupCycle();

  // Returns the rank-local readiness flag set by EndWarmupCycle. Read
  // by the controller to feed into the cross-rank arm-vote allreduce.
  bool WantsToArm() const;

  // Returns true iff `responses` contains the schedule's minimum
  // group_id — i.e. this cycle's response_list emits the iteration's
  // last allreduce. Since coordinated-path response_list is broadcast
  // from rank 0, this signal fires synchronously on every rank.
  bool ResponseListEndsIter(const std::vector<Response>& responses) const;

  // Called by the controller when the cross-rank AND of wants_to_arm_
  // came back true on every rank. Idempotent: safe to call multiple
  // times if controller logic ever re-fires.
  void SetArmed();

  // Called from the armed path at the TOP of ComputeResponseList. Adds
  // popped group_ids to armed_seen_; if armed_seen_ now covers all
  // groups in the schedule, emits ALL recorded responses in ascending
  // group_id order and clears armed_seen_. Otherwise returns an empty
  // ResponseList (no MPI calls fire this cycle).
  ResponseList SynthesizeIfReady(const std::deque<Request>& popped);

  // Test/debug accessors.
  size_t schedule_size() const { return schedule_.size(); }
  int warmup_target() const { return warmup_target_; }

private:
  MGWFBPStaticSchedule();
  MGWFBPStaticSchedule(const MGWFBPStaticSchedule&) = delete;
  MGWFBPStaticSchedule& operator=(const MGWFBPStaticSchedule&) = delete;

  bool enabled_ = false;
  std::atomic<bool> armed_{false};
  int warmup_target_ = 50;
  int warmup_cycles_seen_ = 0;
  int warmup_complete_iters_ = 0;
  bool just_completed_iter_ = false;  // set by ObserveWarmupCycle, consumed by EndWarmupCycle
  bool wants_to_arm_ = false;         // rank-local readiness; cross-rank AND of this drives arming

  std::unordered_map<int, Response> schedule_;  // group_id -> recorded fused response
  std::unordered_set<int> warmup_seen_;         // group_ids seen since last warmup iter boundary
  std::unordered_set<int> armed_seen_;          // group_ids seen since last armed emit
  mutable std::mutex mutex_;
};

} // namespace common
} // namespace horovod

#endif // HOROVOD_MGWFBP_STATIC_SCHEDULE_H
