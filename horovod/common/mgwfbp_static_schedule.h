// MG-WFBP Static Schedule — minimal coordination-free allreduce prototype.
//
// When HOROVOD_MGWFBP_STATIC_SCHEDULE=1, the controller records each cycle's
// ResponseList during a warmup window of HOROVOD_MGWFBP_STATIC_WARMUP cycles
// (default 50). After warmup, the singleton becomes "armed" and subsequent
// cycles bypass CoordinateCacheAndState + rank-0 negotiation entirely; the
// controller calls Synthesize() to replay the recorded schedule locally on
// every rank.
//
// No fallback path. If anything deviates post-arming (group_id == -1 tensors,
// shape changes, JOIN/BARRIER, idle cycles with mismatched pops) behaviour
// is undefined.

#ifndef HOROVOD_MGWFBP_STATIC_SCHEDULE_H
#define HOROVOD_MGWFBP_STATIC_SCHEDULE_H

#include <atomic>
#include <cstddef>
#include <deque>
#include <mutex>
#include <vector>

#include "message.h"

namespace horovod {
namespace common {

class MGWFBPStaticSchedule {
public:
  static MGWFBPStaticSchedule& GetInstance();

  // True iff HOROVOD_MGWFBP_STATIC_SCHEDULE=1 in the env.
  bool IsEnabled() const { return enabled_; }

  // True after warmup_target_ cycles have been recorded.
  bool IsArmed() const { return armed_.load(std::memory_order_acquire); }

  // True while still in the recording window.
  bool IsWarmupActive() const {
    return enabled_ && !armed_.load(std::memory_order_acquire);
  }

  // Append a coordinated cycle's responses to the schedule. Called once per
  // warmup cycle from controller.cc, only when the cycle produced ≥ 1
  // response (idle cycles are skipped to keep the replay aligned).
  void RecordCycle(const std::vector<Response>& responses);

  // Bump the warmup-cycles-seen counter; flip armed_ when target reached.
  void EndWarmupCycle();

  // Replay the next recorded ResponseList. The popped deque is unused beyond
  // a non-empty check — if the caller has no popped requests we return an
  // empty ResponseList without advancing the cursor.
  ResponseList Synthesize(const std::deque<Request>& popped);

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
  std::vector<std::vector<Response>> schedule_;  // one entry per non-empty warmup cycle
  size_t cursor_ = 0;
  mutable std::mutex mutex_;
};

} // namespace common
} // namespace horovod

#endif // HOROVOD_MGWFBP_STATIC_SCHEDULE_H
