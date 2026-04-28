// MG-WFBP Static Schedule implementation. See header for the design contract.

#include "mgwfbp_static_schedule.h"

#include <cstdlib>
#include <cstring>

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

void MGWFBPStaticSchedule::RecordCycle(const std::vector<Response>& responses) {
  if (responses.empty()) return;
  std::lock_guard<std::mutex> lock(mutex_);
  schedule_.emplace_back(responses);
}

void MGWFBPStaticSchedule::EndWarmupCycle() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (armed_.load(std::memory_order_acquire)) return;
  ++warmup_cycles_seen_;
  if (warmup_cycles_seen_ >= warmup_target_) {
    armed_.store(true, std::memory_order_release);
    LOG(INFO) << "MG-WFBP static schedule: ARMED after "
              << warmup_cycles_seen_ << " cycles, "
              << schedule_.size() << " non-empty cycles recorded";
  }
}

ResponseList MGWFBPStaticSchedule::Synthesize(const std::deque<Request>& popped) {
  ResponseList rl;
  if (popped.empty()) return rl;

  std::lock_guard<std::mutex> lock(mutex_);
  if (schedule_.empty()) return rl;

  const auto& cycle = schedule_[cursor_ % schedule_.size()];
  ++cursor_;
  for (const auto& r : cycle) {
    rl.add_response(r);
  }
  return rl;
}

} // namespace common
} // namespace horovod
