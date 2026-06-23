// Minimal data collector for the comm/background thread.
//
// Records the wall-clock duration of each (non-empty) negotiation
// (ComputeResponseList) and dumps them to a CSV at shutdown. Enabled by the
// SIMPLEPROF_PREFIX env var; a complete no-op when unset. No threads, no
// atomics, no levels — only the Horovod background thread ever writes here.

#ifndef HOROVOD_SIMPLEPROF_H
#define HOROVOD_SIMPLEPROF_H

#include <cstdint>

namespace horovod {
namespace common {

bool SimpleProfEnabled();
int64_t SimpleProfNowNs();  // wall-clock nanoseconds
void SimpleProfInit(int rank);
void SimpleProfRecordNegotiate(int64_t start_ns, int64_t end_ns);
void SimpleProfDump();

}  // namespace common
}  // namespace horovod

#endif  // HOROVOD_SIMPLEPROF_H
