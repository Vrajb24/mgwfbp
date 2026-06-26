// Minimal data collector for the comm/background thread.
//
// Records the wall-clock duration of each (non-empty) ComputeResponseList and
// dumps them to a CSV at shutdown. Each row is tagged `kind`: `negotiate` (a
// genuine coordinated negotiation) or `synth` (an armed static-schedule local
// replay, which does NO cross-rank coordination). Enabled by the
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
void SimpleProfRecordNegotiate(int64_t start_ns, int64_t end_ns);  // coordinated
void SimpleProfRecordSynth(int64_t start_ns, int64_t end_ns);      // armed local replay
void SimpleProfDump();

}  // namespace common
}  // namespace horovod

#endif  // HOROVOD_SIMPLEPROF_H
