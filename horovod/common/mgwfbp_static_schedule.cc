// MG-WFBP Static Schedule implementation. See header for the design contract.

#include "mgwfbp_static_schedule.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>

#include "logging.h"
#include "mgwfbp_config.h"

namespace horovod {
namespace common {

namespace {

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

// Look up a Response's group_id via the first tensor name. Returns -1 if
// the response is empty or the lookup fails (broadcast, ungrouped, etc.).
int GroupIdForResponse(const Response& r) {
  if (r.tensor_names().empty()) return -1;
  return MGWFBPConfig::GetInstance().GetGroupId(r.tensor_names()[0]);
}

} // namespace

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

void MGWFBPStaticSchedule::RecordCycle(const std::vector<Response>& responses) {
  if (responses.empty()) return;
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& r : responses) {
    int gid = GroupIdForResponse(r);
    if (gid < 0) continue;
    schedule_[gid] = r;
  }
}

void MGWFBPStaticSchedule::ObserveWarmupCycle(const std::deque<Request>& popped) {
  if (popped.empty()) return;
  auto& cfg = MGWFBPConfig::GetInstance();
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& req : popped) {
    int g = cfg.GetGroupId(req.tensor_name());
    if (g < 0) continue;
    warmup_seen_.insert(g);
  }
  // When we've seen every group defined in the MG-WFBP config, that's a
  // clean iteration boundary in this rank's local view. Use the config's
  // fixed num_groups (62 for ResNet-50) — NOT schedule_.size(), which
  // grows during warmup and would give spurious early boundaries when
  // warmup_seen catches up to a not-yet-fully-populated schedule.
  int target_groups = cfg.GetNumGroups();
  if (target_groups > 0 &&
      static_cast<int>(warmup_seen_.size()) >= target_groups) {
    ++warmup_complete_iters_;
    warmup_seen_.clear();
  }
}

void MGWFBPStaticSchedule::EndWarmupCycle() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (armed_.load(std::memory_order_acquire)) return;
  ++warmup_cycles_seen_;
  // Set rank-local readiness when (a) cycle target hit, AND (b) at
  // least one full warmup iteration observed, AND (c) the recorded
  // schedule covers EVERY group in the config. Condition (c) is critical:
  // if the coordinated path's response_list emitted Responses for fewer
  // distinct group_ids than the config defines (e.g. coarse DP grouping
  // where multiple groups land in one cycle), schedule_.size() can be
  // less than GetNumGroups() at the moment iter 1 completes. Arming
  // there would leave SynthesizeIfReady unable to replay the unrecorded
  // groups and the run would hang.
  int target_groups = MGWFBPConfig::GetInstance().GetNumGroups();
  bool schedule_complete = (target_groups <= 0) ||
      (static_cast<int>(schedule_.size()) >= target_groups);
  if (!wants_to_arm_ && warmup_cycles_seen_ >= warmup_target_ &&
      warmup_complete_iters_ >= 1 && schedule_complete) {
    wants_to_arm_ = true;
  }
}

bool MGWFBPStaticSchedule::WantsToArm() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return wants_to_arm_;
}

bool MGWFBPStaticSchedule::ResponseListEndsIter(
    const std::vector<Response>& responses) const {
  if (responses.empty()) return false;
  std::lock_guard<std::mutex> lock(mutex_);
  if (schedule_.empty()) return false;
  // Find the schedule's MAX group_id — that group contains the
  // earliest-forward-layer params (e.g. layer1.*), whose gradients
  // arrive LAST in backward. So its allreduce is the iteration's
  // final collective. Group_id 0 is the *opposite* — fc.weight/fc.bias,
  // which fire FIRST in backward.
  int max_gid = -1;
  for (const auto& kv : schedule_) {
    if (kv.first > max_gid) max_gid = kv.first;
  }
  // Check whether this cycle's response_list emits a response for
  // exactly that group_id — meaning iter boundary just fired.
  for (const auto& r : responses) {
    if (r.tensor_names().empty()) continue;
    int gid = MGWFBPConfig::GetInstance().GetGroupId(r.tensor_names()[0]);
    if (gid == max_gid) return true;
  }
  return false;
}

void MGWFBPStaticSchedule::SetArmed() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (armed_.load(std::memory_order_acquire)) return;
  armed_.store(true, std::memory_order_release);
  LOG(INFO) << "MG-WFBP static schedule: ARMED (cross-rank sync) after "
            << warmup_cycles_seen_ << " cycles, "
            << warmup_complete_iters_ << " warmup iterations observed, "
            << schedule_.size() << " groups in schedule";
}

ResponseList MGWFBPStaticSchedule::SynthesizeIfReady(
    const std::deque<Request>& popped) {
  ResponseList rl;
  if (popped.empty()) return rl;

  auto& cfg = MGWFBPConfig::GetInstance();

  // Per-group emission in queue-pop order. The MG-WFBP queue gate
  // releases groups atomically as their last tensor arrives, in the
  // order groups complete locally. Backward computation is rank-
  // deterministic, so completion order is the SAME on every rank —
  // even though the per-cycle subset that any one rank pops varies
  // due to polling vs. release races.
  //
  // Within a cycle's popped queue, group_ids appear in the order
  // their first tensor was inserted (= completion order). Across
  // cycles, the same completion order continues. Iterating over
  // `popped` and emitting one response per first-seen group_id in
  // order produces the SAME total program-order sequence of
  // MPI_Allreduces on every rank: rank A might emit [61, 60] in one
  // cycle while rank B emits [61] then [60] in two cycles, but both
  // ranks' MPI calls match in program order on the shared
  // communicator. MPI absorbs the wall-clock skew.
  //
  // This restores MG-WFBP's compute/communication overlap: groups
  // start their allreduces as soon as their last tensor lands,
  // overlapping with the backward computation of later layers.
  std::lock_guard<std::mutex> lock(mutex_);
  std::unordered_set<int> seen_this_cycle;
  int unmapped = 0;
  for (const auto& req : popped) {
    int g = cfg.GetGroupId(req.tensor_name());
    if (g < 0) {
      ++unmapped;
      continue;
    }
    if (!seen_this_cycle.insert(g).second) continue;  // already emitted this cycle
    auto it = schedule_.find(g);
    if (it == schedule_.end()) {
      LOG(WARNING) << "MG-WFBP static schedule: group " << g
                   << " has no recorded response; skipped";
      continue;
    }
    rl.add_response(it->second);
  }
  if (unmapped > 0) {
    unmapped_total_ += unmapped;
    LOG(WARNING) << "MG-WFBP static schedule: " << unmapped
                 << " popped tensors have no group_id; dropped ("
                 << unmapped_total_ << " total this run — their Python "
                 << "handles will never complete)";
  }
  return rl;
}

} // namespace common
} // namespace horovod
