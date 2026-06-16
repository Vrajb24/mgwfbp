// HorovodProfile implementation. See profile.h.

#include "profile.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace horovod {
namespace common {

namespace {

const char* StageName(ProfileStage s) {
  switch (s) {
    case ProfileStage::SLEEP: return "SLEEP";
    case ProfileStage::CACHE_COORD: return "CACHE_COORD";
    case ProfileStage::GATHER: return "GATHER";
    case ProfileStage::BUILD_RESPONSES: return "BUILD_RESPONSES";
    case ProfileStage::BCAST: return "BCAST";
    case ProfileStage::COLLECTIVE_DISPATCH: return "COLLECTIVE_DISPATCH";
    case ProfileStage::MPI_AR: return "MPI_ALLREDUCE";
    case ProfileStage::MEMCPY_IN: return "MEMCPY_IN";
    case ProfileStage::MEMCPY_OUT: return "MEMCPY_OUT";
    case ProfileStage::RESP_LIST: return "RESP_LIST";
    case ProfileStage::SYNTH: return "SYNTH";
  }
  return "?";
}

const char* GatingReasonName(int r) {
  switch (r) {
    case 1: return "complete";
    case 2: return "timeout";
    case 3: return "finalize";
  }
  return "?";
}

const char* CacheStateName(ProfileCacheState c) {
  switch (c) {
    case ProfileCacheState::NA: return "NA";
    case ProfileCacheState::HIT: return "HIT";
    case ProfileCacheState::MISS: return "MISS";
    case ProfileCacheState::INVALID: return "INVALID";
  }
  return "?";
}

// Escape a string for embedding inside a JSON double-quoted value.
std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

}  // namespace

HorovodProfile& HorovodProfile::Get() {
  static HorovodProfile instance;
  return instance;
}

HorovodProfile::~HorovodProfile() { Shutdown(); }

void HorovodProfile::Initialize(int rank, int world_size) {
  if (running_.load(std::memory_order_acquire)) return;

  const char* env = std::getenv("HOROVOD_PROFILE");
  if (env == nullptr || env[0] == '\0') return;

  rank_ = rank;
  world_size_ = world_size;
  start_time_ = std::chrono::steady_clock::now();
  start_wall_clock_ns_ =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count();

  std::ostringstream path;
  path << env << ".rank" << rank << ".json";
  file_.open(path.str(), std::ios::out | std::ios::trunc);
  if (!file_.is_open()) {
    std::cerr << "[HorovodProfile] Failed to open " << path.str()
              << " — profiling disabled on rank " << rank << "\n";
    return;
  }

  // Chrome trace format: top-level array of events.
  file_ << "[\n";
  first_event_ = true;

  WriteOriginMarker();

  running_.store(true, std::memory_order_release);
  enabled_.store(true, std::memory_order_release);
  writer_thread_ = std::thread(&HorovodProfile::WriterLoop, this);
}

void HorovodProfile::Shutdown() {
  if (!running_.exchange(false, std::memory_order_acq_rel)) return;
  enabled_.store(false, std::memory_order_release);
  queue_cv_.notify_all();
  if (writer_thread_.joinable()) writer_thread_.join();
  if (file_.is_open()) {
    file_ << "\n]\n";
    file_.close();
  }
}

long HorovodProfile::TimeSinceStartMicros() const {
  auto now = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::microseconds>(
             now - start_time_)
      .count();
}

void HorovodProfile::Enqueue(ProfileEvent ev) {
  if (!running_.load(std::memory_order_acquire)) return;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    queue_.emplace_back(std::move(ev));
  }
  queue_cv_.notify_one();
}

void HorovodProfile::RecordEnqueued(const std::string& tensor_name,
                                    int queue_depth) {
  ProfileEvent ev;
  ev.kind = ProfileEventKind::ENQUEUED;
  ev.tensor_name = tensor_name;
  ev.queue_depth = queue_depth;
  ev.ts_micros = TimeSinceStartMicros();
  Enqueue(std::move(ev));
}

void HorovodProfile::RecordPopped(const std::string& tensor_name,
                                  ProfileCacheState cache_state) {
  // Default OFF (HOROVOD_PROFILE_POPPED=1 enables). On worker ranks at
  // CYCLE_TIME=0, cache-replaced messages are re-popped EVERY cycle while
  // awaiting cross-rank consensus -> per-tensor POPPED events flooded
  // 1.7-3.4 GB/rank in a 5-batch np16 Param run (2026-06-10, job 750745);
  // the merge tool discards them anyway. Gate added on Param, mirrored here.
  static const bool popped_enabled =
      std::getenv("HOROVOD_PROFILE_POPPED") != nullptr &&
      std::getenv("HOROVOD_PROFILE_POPPED")[0] == '1';
  if (!popped_enabled) return;
  ProfileEvent ev;
  ev.kind = ProfileEventKind::POPPED;
  ev.tensor_name = tensor_name;
  ev.cache_state = cache_state;
  ev.cycle_id = CurrentCycleId();
  ev.ts_micros = TimeSinceStartMicros();
  Enqueue(std::move(ev));
}

void HorovodProfile::RecordNegotiateVote(const std::string& tensor_name,
                                         int voter_rank, int vote_count) {
  ProfileEvent ev;
  ev.kind = ProfileEventKind::NEGOTIATE_VOTE;
  ev.tensor_name = tensor_name;
  ev.voter_rank = voter_rank;
  ev.vote_count = vote_count;
  ev.cycle_id = CurrentCycleId();
  ev.ts_micros = TimeSinceStartMicros();
  Enqueue(std::move(ev));
}

void HorovodProfile::RecordCycleMark(int cycle_id, bool woken_early) {
  SetCycleId(cycle_id);
  ProfileEvent ev;
  ev.kind = ProfileEventKind::CYCLE_MARK;
  ev.cycle_id = cycle_id;
  ev.woken_early = woken_early ? 1 : 0;
  ev.ts_micros = TimeSinceStartMicros();
  Enqueue(std::move(ev));
}

void HorovodProfile::RecordCacheCoord(bool work_cycle, long ts_start,
                                      long dur_micros) {
  if (!work_cycle) {
    if (idle_cc_count_ == 0) idle_cc_first_ts_ = ts_start;
    idle_cc_total_us_ += dur_micros;
    ++idle_cc_count_;
    if (idle_cc_count_ < 100000) return;  // backstop flush for long idle tails
  }
  if (idle_cc_count_ > 0) {
    ProfileEvent roll;
    roll.kind = ProfileEventKind::IDLE_ROLLUP;
    roll.stage = ProfileStage::CACHE_COORD;
    roll.cycle_id = CurrentCycleId();
    roll.ts_micros = idle_cc_first_ts_;
    roll.dur_micros = (long)idle_cc_total_us_;
    roll.vote_count = (int)idle_cc_count_;  // rollup count
    Enqueue(std::move(roll));
    idle_cc_total_us_ = 0;
    idle_cc_count_ = 0;
  }
  if (work_cycle) {
    ProfileEvent ev;
    ev.kind = ProfileEventKind::STAGE_SPAN;
    ev.stage = ProfileStage::CACHE_COORD;
    ev.cycle_id = CurrentCycleId();
    ev.ts_micros = ts_start;
    ev.dur_micros = dur_micros;
    Enqueue(std::move(ev));
  }
}

void HorovodProfile::RecordArrival(int group_id, long long bytes,
                                   int n_tensors) {
  ProfileEvent ev;
  ev.kind = ProfileEventKind::ARRIVAL;
  ev.group_id = group_id;
  ev.bytes = bytes;
  ev.n_tensors = n_tensors;
  ev.cycle_id = CurrentCycleId();
  ev.ts_micros = TimeSinceStartMicros();
  Enqueue(std::move(ev));
}

void HorovodProfile::RecordGatingWait(int group_id, long held_micros,
                                      int reason) {
  ProfileEvent ev;
  ev.kind = ProfileEventKind::GATING_WAIT;
  ev.group_id = group_id;
  ev.dur_micros = held_micros;
  ev.reason = reason;
  ev.cycle_id = CurrentCycleId();
  ev.ts_micros = TimeSinceStartMicros();
  Enqueue(std::move(ev));
}

void HorovodProfile::WriterLoop() {
  while (true) {
    std::deque<ProfileEvent> drained;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, [&] {
        return !queue_.empty() ||
               !running_.load(std::memory_order_acquire);
      });
      drained.swap(queue_);
      if (drained.empty() && !running_.load(std::memory_order_acquire)) {
        return;
      }
    }
    for (auto& ev : drained) WriteEvent(ev);
    file_.flush();
  }
}

void HorovodProfile::WriteOriginMarker() {
  // Wall-clock anchor: lets the merger align ranks to a single timeline.
  std::ostringstream o;
  o << (first_event_ ? "" : ",\n");
  o << "  {\"name\":\"profile_origin\",\"ph\":\"M\",\"pid\":" << rank_
    << ",\"tid\":0,\"ts\":0,\"args\":{\"wall_clock_ns\":"
    << start_wall_clock_ns_ << ",\"world_size\":" << world_size_ << "}}";
  file_ << o.str();
  first_event_ = false;
}

void HorovodProfile::WriteEvent(const ProfileEvent& ev) {
  std::ostringstream o;
  o << (first_event_ ? "" : ",\n");
  first_event_ = false;

  switch (ev.kind) {
    case ProfileEventKind::ENQUEUED: {
      o << "  {\"name\":\"ENQUEUED\",\"ph\":\"i\",\"pid\":" << rank_
        << ",\"tid\":1,\"ts\":" << ev.ts_micros
        << ",\"args\":{\"tensor\":\"" << JsonEscape(ev.tensor_name)
        << "\",\"queue_depth\":" << ev.queue_depth << "}}";
      break;
    }
    case ProfileEventKind::POPPED: {
      o << "  {\"name\":\"POPPED\",\"ph\":\"i\",\"pid\":" << rank_
        << ",\"tid\":2,\"ts\":" << ev.ts_micros
        << ",\"args\":{\"tensor\":\"" << JsonEscape(ev.tensor_name)
        << "\",\"cache_state\":\"" << CacheStateName(ev.cache_state)
        << "\",\"cycle_id\":" << ev.cycle_id << "}}";
      break;
    }
    case ProfileEventKind::STAGE_SPAN: {
      o << "  {\"name\":\"" << StageName(ev.stage)
        << "\",\"ph\":\"X\",\"pid\":" << rank_
        << ",\"tid\":3,\"ts\":" << ev.ts_micros
        << ",\"dur\":" << ev.dur_micros
        << ",\"args\":{\"cycle_id\":" << ev.cycle_id << "}}";
      break;
    }
    case ProfileEventKind::NEGOTIATE_VOTE: {
      o << "  {\"name\":\"NEGOTIATE_VOTE\",\"ph\":\"i\",\"pid\":" << rank_
        << ",\"tid\":4,\"ts\":" << ev.ts_micros
        << ",\"args\":{\"tensor\":\"" << JsonEscape(ev.tensor_name)
        << "\",\"voter_rank\":" << ev.voter_rank
        << ",\"vote_count\":" << ev.vote_count
        << ",\"cycle_id\":" << ev.cycle_id << "}}";
      break;
    }
    case ProfileEventKind::CYCLE_MARK: {
      o << "  {\"name\":\"CYCLE_MARK\",\"ph\":\"i\",\"pid\":" << rank_
        << ",\"tid\":0,\"ts\":" << ev.ts_micros
        << ",\"args\":{\"cycle_id\":" << ev.cycle_id
        << ",\"woken_early\":" << ev.woken_early << "}}";
      break;
    }
    case ProfileEventKind::GROUP_OP: {
      o << "  {\"name\":\"" << StageName(ev.stage)
        << "\",\"ph\":\"X\",\"pid\":" << rank_
        << ",\"tid\":5,\"ts\":" << ev.ts_micros
        << ",\"dur\":" << ev.dur_micros
        << ",\"args\":{\"group_id\":" << ev.group_id
        << ",\"bytes\":" << ev.bytes
        << ",\"n_tensors\":" << ev.n_tensors
        << ",\"cycle_id\":" << ev.cycle_id << "}}";
      break;
    }
    case ProfileEventKind::ARRIVAL: {
      o << "  {\"name\":\"ARRIVAL\",\"ph\":\"i\",\"pid\":" << rank_
        << ",\"tid\":5,\"ts\":" << ev.ts_micros
        << ",\"args\":{\"group_id\":" << ev.group_id
        << ",\"bytes\":" << ev.bytes
        << ",\"n_tensors\":" << ev.n_tensors
        << ",\"cycle_id\":" << ev.cycle_id << "}}";
      break;
    }
    case ProfileEventKind::IDLE_ROLLUP: {
      o << "  {\"name\":\"" << StageName(ev.stage)
        << "_IDLE\",\"ph\":\"i\",\"pid\":" << rank_
        << ",\"tid\":3,\"ts\":" << ev.ts_micros
        << ",\"args\":{\"count\":" << ev.vote_count
        << ",\"total_us\":" << ev.dur_micros
        << ",\"cycle_id\":" << ev.cycle_id << "}}";
      break;
    }
    case ProfileEventKind::GATING_WAIT: {
      o << "  {\"name\":\"GATING_WAIT\",\"ph\":\"i\",\"pid\":" << rank_
        << ",\"tid\":6,\"ts\":" << ev.ts_micros
        << ",\"args\":{\"group_id\":" << ev.group_id
        << ",\"held_us\":" << ev.dur_micros
        << ",\"reason\":\"" << GatingReasonName(ev.reason)
        << "\",\"cycle_id\":" << ev.cycle_id << "}}";
      break;
    }
    case ProfileEventKind::PROFILE_ORIGIN:
      // Origin marker is written separately at startup.
      return;
  }
  file_ << o.str();
}

}  // namespace common
}  // namespace horovod
