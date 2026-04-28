// MG-WFBP Static Schedule — minimal coordination-free allreduce prototype.
//
// When HOROVOD_MGWFBP_STATIC_SCHEDULE=1, the controller records each cycle's
// (popped tensor name set -> ResponseList) mapping during a warmup window
// of HOROVOD_MGWFBP_STATIC_WARMUP non-empty cycles (default 50). After
// warmup, the singleton becomes "armed" and subsequent cycles bypass
// CoordinateCacheAndState + rank-0 negotiation entirely; the controller
// calls Synthesize() with the popped requests and gets back the recorded
// ResponseList for that exact name set.
//
// No fallback path. If anything deviates post-arming (group_id == -1
// tensors, shape changes, JOIN/BARRIER, an unseen popped name set) the
// armed cycle returns an empty ResponseList and the run will hang.

#ifndef HOROVOD_MGWFBP_STATIC_SCHEDULE_H
#define HOROVOD_MGWFBP_STATIC_SCHEDULE_H

#include <atomic>
#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "message.h"

namespace horovod {
namespace common {

class MGWFBPStaticSchedule {
public:
  static MGWFBPStaticSchedule& GetInstance();

  // True iff HOROVOD_MGWFBP_STATIC_SCHEDULE=1 in the env.
  bool IsEnabled() const { return enabled_; }

  // True after warmup_target_ non-empty cycles have been recorded.
  bool IsArmed() const { return armed_.load(std::memory_order_acquire); }

  // True while still in the recording window.
  bool IsWarmupActive() const {
    return enabled_ && !armed_.load(std::memory_order_acquire);
  }

  // Record one warmup cycle: key by sorted concatenation of popped tensor
  // names, value is the responses produced. Skipped if either side empty.
  void RecordCycle(const std::deque<Request>& popped,
                   const std::vector<Response>& responses);

  // Bump the warmup-cycles-seen counter; flip armed_ when target reached.
  // Caller must only invoke this on cycles where work was actually done
  // (otherwise idle pre-training cycles burn the warmup window).
  void EndWarmupCycle();

  // Replay the next ResponseList. Looks up the recorded responses for
  // exactly the sorted set of popped tensor names; returns empty if there
  // is no match. Empty popped queue returns empty ResponseList without
  // affecting the schedule.
  ResponseList Synthesize(const std::deque<Request>& popped);

  // Test/debug accessors.
  size_t schedule_size() const { return schedule_.size(); }
  int warmup_target() const { return warmup_target_; }

private:
  MGWFBPStaticSchedule();
  MGWFBPStaticSchedule(const MGWFBPStaticSchedule&) = delete;
  MGWFBPStaticSchedule& operator=(const MGWFBPStaticSchedule&) = delete;

  // Key = sorted "name1|name2|...|" over all popped requests.
  static std::string ComputeKey(const std::deque<Request>& popped);

  bool enabled_ = false;
  std::atomic<bool> armed_{false};
  int warmup_target_ = 50;
  int warmup_cycles_seen_ = 0;
  std::unordered_map<std::string, std::vector<Response>> schedule_;
  mutable std::mutex mutex_;
};

} // namespace common
} // namespace horovod

#endif // HOROVOD_MGWFBP_STATIC_SCHEDULE_H
