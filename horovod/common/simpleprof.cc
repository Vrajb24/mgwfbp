// Minimal data collector for the comm/background thread. See simpleprof.h.

#include "simpleprof.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace horovod {
namespace common {
namespace {

// All of this is touched ONLY by the Horovod background thread (record) plus
// the main thread at init (before the bg thread starts) and at dump (after the
// bg thread has joined). So a plain bool / plain vectors are safe — no atomics.
bool g_enabled = false;
int g_rank = -1;
std::string g_path;
std::vector<int64_t> g_start_ns;  // wall-clock start of each response cycle
std::vector<int64_t> g_dur_ns;    // its duration in ns
std::vector<uint8_t> g_kind;      // 0 = coordinated negotiate, 1 = armed synth

// Allreduce lane (data movement). Recorded from the SAME bg thread, in
// MPIAllreduce::Execute. Kept in a separate file so the negotiate schema is
// unchanged. Single-writer, like the rest — no atomics.
std::string g_ar_path;
std::vector<int64_t> g_ar_start_ns;
std::vector<int64_t> g_ar_dur_ns;
std::vector<int64_t> g_ar_bytes;
std::vector<int32_t> g_ar_n_tensors;
std::vector<int32_t> g_ar_group_id;

}  // namespace

bool SimpleProfEnabled() { return g_enabled; }

int64_t SimpleProfNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

void SimpleProfInit(int rank) {
  const char* prefix = std::getenv("SIMPLEPROF_PREFIX");
  if (prefix == nullptr || prefix[0] == '\0') {
    return;  // disabled — stays a no-op
  }
  g_enabled = true;
  g_rank = rank;
  std::ostringstream path;
  path << prefix << ".rank" << rank << ".negotiate.csv";
  g_path = path.str();
  g_start_ns.reserve(4096);
  g_dur_ns.reserve(4096);
  g_kind.reserve(4096);
  std::ostringstream arpath;
  arpath << prefix << ".rank" << rank << ".allreduce.csv";
  g_ar_path = arpath.str();
  g_ar_start_ns.reserve(4096);
  g_ar_dur_ns.reserve(4096);
  g_ar_bytes.reserve(4096);
  g_ar_n_tensors.reserve(4096);
  g_ar_group_id.reserve(4096);
}

void SimpleProfRecordNegotiate(int64_t start_ns, int64_t end_ns) {
  if (!g_enabled) {
    return;
  }
  g_start_ns.push_back(start_ns);
  g_dur_ns.push_back(end_ns - start_ns);
  g_kind.push_back(0);  // coordinated negotiation
}

void SimpleProfRecordSynth(int64_t start_ns, int64_t end_ns) {
  if (!g_enabled) {
    return;
  }
  g_start_ns.push_back(start_ns);
  g_dur_ns.push_back(end_ns - start_ns);
  g_kind.push_back(1);  // armed static-schedule local replay (no coordination)
}

void SimpleProfRecordAllreduce(int64_t start_ns, int64_t end_ns, int64_t bytes,
                               int32_t n_tensors, int32_t group_id) {
  if (!g_enabled) {
    return;
  }
  g_ar_start_ns.push_back(start_ns);
  g_ar_dur_ns.push_back(end_ns - start_ns);
  g_ar_bytes.push_back(bytes);
  g_ar_n_tensors.push_back(n_tensors);
  g_ar_group_id.push_back(group_id);
}

void SimpleProfDump() {
  if (!g_enabled) {
    return;
  }
  std::ofstream f(g_path, std::ios::out | std::ios::trunc);
  if (!f.is_open()) {
    return;
  }
  f << "start_ns,dur_ns,kind\n";
  for (size_t i = 0; i < g_start_ns.size(); ++i) {
    f << g_start_ns[i] << "," << g_dur_ns[i] << ","
      << (g_kind[i] == 1 ? "synth" : "negotiate") << "\n";
  }

  // Allreduce lane (data movement) — separate file, clean schema.
  std::ofstream af(g_ar_path, std::ios::out | std::ios::trunc);
  if (af.is_open()) {
    af << "start_ns,dur_ns,bytes,n_tensors,group_id\n";
    for (size_t i = 0; i < g_ar_start_ns.size(); ++i) {
      af << g_ar_start_ns[i] << "," << g_ar_dur_ns[i] << ","
         << g_ar_bytes[i] << "," << g_ar_n_tensors[i] << ","
         << g_ar_group_id[i] << "\n";
    }
  }
}

}  // namespace common
}  // namespace horovod
