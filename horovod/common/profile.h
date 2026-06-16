// HorovodProfile — opt-in per-rank profiler for decomposing NEGOTIATE_ALLREDUCE.
//
// See THESIS-WORK/profiling/negotiate_profiling.md for the design and
// inference recipe.
//
// Activated when env var HOROVOD_PROFILE is set; emits one JSON file per rank
// at "${HOROVOD_PROFILE}.rank${RANK}.json" in Chrome-trace format.

#ifndef HOROVOD_PROFILE_H
#define HOROVOD_PROFILE_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

namespace horovod {
namespace common {

enum class ProfileEventKind : uint8_t {
  ENQUEUED = 0,        // a rank's local message_queue_ received a request
  POPPED = 1,          // BG thread drained a request from the queue
  STAGE_SPAN = 2,      // RAII span around a per-cycle stage
  NEGOTIATE_VOTE = 3,  // rank 0 only: a vote arrived for a tensor
  CYCLE_MARK = 4,      // BG thread loop iteration boundary
  PROFILE_ORIGIN = 5,  // wall-clock anchor (one per rank, written at startup)
  GROUP_OP = 6,        // per-group data-plane op (allreduce / fusion memcpy)
  ARRIVAL = 7,         // instant: this rank entered the data collective
  GATING_WAIT = 8,     // instant at release: how long a group sat in the gate
  IDLE_ROLLUP = 9,     // aggregated idle-cycle stage time (count + total_us)
};

enum class ProfileStage : uint8_t {
  SLEEP = 0,
  CACHE_COORD = 1,
  GATHER = 2,
  BUILD_RESPONSES = 3,
  BCAST = 4,
  COLLECTIVE_DISPATCH = 5,
  // Data-plane ops (GROUP_OP events; names match the native Timeline labels)
  MPI_AR = 6,
  MEMCPY_IN = 7,
  MEMCPY_OUT = 8,
  // Negotiation envelopes
  RESP_LIST = 9,  // whole ComputeResponseList (baseline + mgwfbp path)
  SYNTH = 10,     // bypass armed-path SynthesizeIfReady (the RESP_LIST analogue)
};

enum class ProfileCacheState : uint8_t {
  NA = 0,
  HIT = 1,
  MISS = 2,
  INVALID = 3,
};

struct ProfileEvent {
  ProfileEventKind kind;
  ProfileStage stage = ProfileStage::SLEEP;
  ProfileCacheState cache_state = ProfileCacheState::NA;
  int32_t voter_rank = -1;
  int32_t cycle_id = -1;
  int32_t vote_count = 0;
  int32_t queue_depth = 0;
  int32_t woken_early = 0;
  long ts_micros = 0;
  long dur_micros = 0;
  // GROUP_OP / ARRIVAL / GATING_WAIT payload
  int32_t group_id = -1;   // MG-WFBP group id, -1 = no config / ungrouped
  long long bytes = 0;     // payload bytes across the fused entries
  int32_t n_tensors = 0;   // fused entry count
  int32_t reason = 0;      // GATING_WAIT: 1=complete 2=timeout 3=finalize
  std::string tensor_name;
};

class HorovodProfile {
 public:
  static HorovodProfile& Get();
  static bool Enabled() {
    return Get().enabled_.load(std::memory_order_acquire);
  }

  // Read HOROVOD_PROFILE env var; if set, open output file + start writer
  // thread. Idempotent. Safe to call from BackgroundThreadLoop init.
  void Initialize(int rank, int world_size);
  void Shutdown();

  // Hook entry points. Each one short-circuits on Enabled() == false at the
  // call site via the macros below; the body is still safe to call directly.
  void RecordEnqueued(const std::string& tensor_name, int queue_depth);
  void RecordPopped(const std::string& tensor_name,
                    ProfileCacheState cache_state);
  void RecordNegotiateVote(const std::string& tensor_name, int voter_rank,
                           int vote_count);
  void RecordCycleMark(int cycle_id, bool woken_early);
  void RecordArrival(int group_id, long long bytes, int n_tensors);
  void RecordGatingWait(int group_id, long held_micros, int reason);

  // CACHE_COORD runs its BAND allreduce on EVERY bg cycle when the response
  // cache is enabled — at CYCLE_TIME=0 that is hundreds of thousands of tiny
  // idle-cycle spans. Work-cycle calls are recorded as individual spans;
  // idle-cycle calls are accumulated and flushed as one CACHE_COORD_IDLE
  // rollup (count + total_us) on the next work cycle, preserving the
  // aggregate idle coordination tax at negligible trace volume.
  void RecordCacheCoord(bool work_cycle, long ts_start, long dur_micros);

  long TimeSinceStartMicros() const;
  int CurrentCycleId() const {
    return cycle_id_.load(std::memory_order_relaxed);
  }
  void SetCycleId(int id) {
    cycle_id_.store(id, std::memory_order_relaxed);
  }

  // RAII timer for per-cycle stage spans. Records {stage, cycle_id, ts, dur}
  // on destruction. Cheap when profiling disabled (one atomic load).
  class ScopedStage {
   public:
    explicit ScopedStage(ProfileStage stage)
        : stage_(stage), enabled_(HorovodProfile::Enabled()) {
      if (enabled_) {
        ts_start_ = HorovodProfile::Get().TimeSinceStartMicros();
        cycle_id_ = HorovodProfile::Get().CurrentCycleId();
      }
    }
    // Drop this span unless `keep` (e.g. suppress empty-cycle RESP_LIST/SYNTH
    // spans, which at HOROVOD_CYCLE_TIME=0 would otherwise flood the trace at
    // ~100k events/s). The generated variable is named _hvp_scope_<STAGE>.
    void KeepOnlyIf(bool keep) {
      if (!keep) enabled_ = false;
    }
    ~ScopedStage() {
      if (!enabled_) return;
      long ts_end = HorovodProfile::Get().TimeSinceStartMicros();
      ProfileEvent ev;
      ev.kind = ProfileEventKind::STAGE_SPAN;
      ev.stage = stage_;
      ev.cycle_id = cycle_id_;
      ev.ts_micros = ts_start_;
      ev.dur_micros = ts_end - ts_start_;
      HorovodProfile::Get().Enqueue(std::move(ev));
    }

   private:
    ProfileStage stage_;
    bool enabled_;
    long ts_start_ = 0;
    int cycle_id_ = -1;
  };

  // RAII timer for per-group data-plane ops (MPI_AR / MEMCPY_IN / MEMCPY_OUT).
  // Carries the MG-WFBP group id (-1 when no config / ungrouped), payload
  // bytes and fused-entry count. Cheap when profiling disabled.
  class ScopedGroupOp {
   public:
    ScopedGroupOp(ProfileStage op, int group_id, long long bytes, int n_tensors)
        : op_(op), group_id_(group_id), bytes_(bytes), n_tensors_(n_tensors),
          enabled_(HorovodProfile::Enabled()) {
      if (enabled_) {
        ts_start_ = HorovodProfile::Get().TimeSinceStartMicros();
        cycle_id_ = HorovodProfile::Get().CurrentCycleId();
      }
    }
    ~ScopedGroupOp() {
      if (!enabled_) return;
      long ts_end = HorovodProfile::Get().TimeSinceStartMicros();
      ProfileEvent ev;
      ev.kind = ProfileEventKind::GROUP_OP;
      ev.stage = op_;
      ev.group_id = group_id_;
      ev.bytes = bytes_;
      ev.n_tensors = n_tensors_;
      ev.cycle_id = cycle_id_;
      ev.ts_micros = ts_start_;
      ev.dur_micros = ts_end - ts_start_;
      HorovodProfile::Get().Enqueue(std::move(ev));
    }

   private:
    ProfileStage op_;
    int group_id_;
    long long bytes_;
    int n_tensors_;
    bool enabled_;
    long ts_start_ = 0;
    int cycle_id_ = -1;
  };

  void Enqueue(ProfileEvent ev);

 private:
  HorovodProfile() = default;
  ~HorovodProfile();
  HorovodProfile(const HorovodProfile&) = delete;
  HorovodProfile& operator=(const HorovodProfile&) = delete;

  void WriterLoop();
  void WriteEvent(const ProfileEvent& ev);
  void WriteOriginMarker();

  std::atomic<bool> enabled_{false};
  std::atomic<bool> running_{false};
  std::atomic<int> cycle_id_{-1};

  // Idle CACHE_COORD rollup accumulators (touched only by the bg thread).
  long long idle_cc_total_us_ = 0;
  long idle_cc_count_ = 0;
  long idle_cc_first_ts_ = 0;

  int rank_ = -1;
  int world_size_ = 0;
  std::chrono::steady_clock::time_point start_time_;
  long long start_wall_clock_ns_ = -1;

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<ProfileEvent> queue_;

  std::ofstream file_;
  bool first_event_ = true;
  std::thread writer_thread_;
};

#define HVP_EVENT_ENQUEUED(name, depth)                                      \
  do {                                                                       \
    if (::horovod::common::HorovodProfile::Enabled())                        \
      ::horovod::common::HorovodProfile::Get().RecordEnqueued((name), (depth));\
  } while (0)

#define HVP_EVENT_POPPED(name, cache_state)                                  \
  do {                                                                       \
    if (::horovod::common::HorovodProfile::Enabled())                        \
      ::horovod::common::HorovodProfile::Get().RecordPopped(                 \
          (name), (cache_state));                                            \
  } while (0)

#define HVP_EVENT_VOTE(name, voter, count)                                   \
  do {                                                                       \
    if (::horovod::common::HorovodProfile::Enabled())                        \
      ::horovod::common::HorovodProfile::Get().RecordNegotiateVote(          \
          (name), (voter), (count));                                         \
  } while (0)

#define HVP_EVENT_CYCLE_MARK(id, woken)                                      \
  do {                                                                       \
    if (::horovod::common::HorovodProfile::Enabled())                        \
      ::horovod::common::HorovodProfile::Get().RecordCycleMark((id), (woken));\
  } while (0)

#define HVP_SCOPED_STAGE(stage_id)                                           \
  ::horovod::common::HorovodProfile::ScopedStage _hvp_scope_##stage_id(      \
      ::horovod::common::ProfileStage::stage_id)

#define HVP_SCOPED_GROUP_OP(op_id, gid, bytes, n)                            \
  ::horovod::common::HorovodProfile::ScopedGroupOp _hvp_gop_##op_id(         \
      ::horovod::common::ProfileStage::op_id, (gid), (bytes), (n))

#define HVP_EVENT_ARRIVAL(gid, bytes, n)                                     \
  do {                                                                       \
    if (::horovod::common::HorovodProfile::Enabled())                        \
      ::horovod::common::HorovodProfile::Get().RecordArrival(                \
          (gid), (bytes), (n));                                              \
  } while (0)

#define HVP_EVENT_GATING_WAIT(gid, held_us, reason)                          \
  do {                                                                       \
    if (::horovod::common::HorovodProfile::Enabled())                        \
      ::horovod::common::HorovodProfile::Get().RecordGatingWait(             \
          (gid), (held_us), (reason));                                       \
  } while (0)

}  // namespace common
}  // namespace horovod

#endif  // HOROVOD_PROFILE_H
