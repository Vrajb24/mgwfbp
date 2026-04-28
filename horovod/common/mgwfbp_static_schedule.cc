// MG-WFBP Static Schedule implementation. See header for the design contract.

#include "mgwfbp_static_schedule.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "logging.h"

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

std::string MGWFBPStaticSchedule::ComputeKey(const std::deque<Request>& popped) {
  std::vector<std::string> names;
  names.reserve(popped.size());
  for (const auto& r : popped) {
    names.push_back(r.tensor_name());
  }
  std::sort(names.begin(), names.end());
  std::string key;
  for (const auto& n : names) {
    key += n;
    key.push_back('|');
  }
  return key;
}

void MGWFBPStaticSchedule::RecordCycle(const std::deque<Request>& popped,
                                       const std::vector<Response>& responses) {
  if (popped.empty() || responses.empty()) return;
  std::string key = ComputeKey(popped);
  std::lock_guard<std::mutex> lock(mutex_);
  schedule_[key] = responses;
}

void MGWFBPStaticSchedule::EndWarmupCycle() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (armed_.load(std::memory_order_acquire)) return;
  ++warmup_cycles_seen_;
  if (warmup_cycles_seen_ >= warmup_target_) {
    armed_.store(true, std::memory_order_release);
    LOG(INFO) << "MG-WFBP static schedule: ARMED after "
              << warmup_cycles_seen_ << " non-empty cycles, "
              << schedule_.size() << " unique popped-name sets recorded";
  }
}

ResponseList MGWFBPStaticSchedule::Synthesize(const std::deque<Request>& popped) {
  ResponseList rl;
  if (popped.empty()) return rl;

  std::string key = ComputeKey(popped);
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = schedule_.find(key);
  if (it == schedule_.end()) {
    LOG(WARNING) << "MG-WFBP static schedule: no recorded responses for "
                 << popped.size() << " popped tensors; returning empty";
    return rl;
  }
  for (const auto& r : it->second) {
    rl.add_response(r);
  }
  return rl;
}

} // namespace common
} // namespace horovod
