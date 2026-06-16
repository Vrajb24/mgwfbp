// Copyright 2019 Uber Technologies, Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// =============================================================================

#ifndef HOROVOD_TENSOR_QUEUE_H
#define HOROVOD_TENSOR_QUEUE_H

#include <chrono>
#include <iostream>
#include <mutex>
#include <queue>
#include <unordered_set>

#include "common.h"

namespace horovod {
namespace common {

class TensorQueue {
public:
  TensorQueue() = default;
  TensorQueue(const TensorQueue&) = delete;
  Status AddToTensorQueue(TensorTableEntry& e, Request& message);
  Status AddToTensorQueueMulti(std::vector<TensorTableEntry>& entries, std::vector<Request>& messages);

  void FinalizeTensorQueue(const Status& status);

  int64_t GetTensorDataForAutotuner(const ResponseList& response_list,
                                    std::vector<std::string>& tensor_names);

  void GetTensorEntriesFromResponse(const Response& response,
                                    std::vector<TensorTableEntry>& entries,
                                    bool joined = false);

  const TensorTableEntry& GetTensorEntry(const std::string& tensor_name) const;

  bool IsTensorPresentInTable (const std::string& tensor_name) const;

  void PopMessagesFromQueue(std::deque<Request>& message_queue_buffer);

  void PushMessageToQueue(Request& message);

  void PushMessagesToQueue(std::deque<Request>& messages);

  void RemoveJoinTensor();

  // Returns true iff every internal buffer is empty: tensor_table_,
  // message_queue_, and the MG-WFBP gate's held_messages_. Used by the
  // static-schedule bypass to detect a clean iteration boundary across
  // ranks before arming.
  bool IsCompletelyIdle() const;

  // Diagnostic snapshot of internal buffer sizes (for troubleshooting).
  void GetIdleSnapshot(int& table_n, int& queue_n, int& held_n) const;

protected:
  // Tensors waiting to be allreduced or allgathered.
  std::unordered_map<std::string, TensorTableEntry> tensor_table_;

  // Queue of MPI requests waiting to be sent to the coordinator node.
  std::queue<Request> message_queue_;

  // A mutex that needs to be used whenever operations on message queue are
  // done.
  mutable std::mutex mutex_;

  // ── MG-WFBP Group Gating ──
  // When MG-WFBP is enabled, request messages for grouped tensors are held
  // here until ALL tensors in their group have arrived. Only then are all
  // messages released into message_queue_ at once, ensuring the background
  // thread sees complete groups and can fuse them in a single allreduce.
  //
  // Tensors not found in any MG-WFBP group bypass this gate entirely and
  // go straight into message_queue_ (normal Horovod path).

  // group_id -> held request messages awaiting group completion
  std::unordered_map<int, std::vector<Request>> held_messages_;

  // group_id -> normalized tensor names received so far for that group
  std::unordered_map<int, std::unordered_set<std::string>> received_tensors_;

  // group_id -> wall-clock time when the first tensor in the group arrived
  // Used for timeout-based safety flush of incomplete groups.
  std::unordered_map<int, std::chrono::steady_clock::time_point> held_timestamps_;

  // Count of timeout force-flushes this run (surfaced at finalize — a
  // nonzero count means grouping silently degraded on those iterations).
  int mgwfbp_flush_count_ = 0;

private:
  // Normalize tensor name by stripping "allreduce." prefix if present.
  // Used to match queue names (e.g. "allreduce.fc.weight") against config
  // names (e.g. "fc.weight").
  static std::string NormalizeTensorName(const std::string& name);

  // Release all held messages for a completed group into message_queue_.
  // Caller MUST hold mutex_. `reason` feeds the HVP GATING_WAIT event:
  // 1 = group complete, 2 = timeout flush, 3 = finalize flush.
  void ReleaseGroupMessages(int group_id, int reason = 1);

  // Flush all held messages for groups that have been waiting longer than
  // the timeout. Caller MUST hold mutex_.
  void FlushTimedOutGroups(int timeout_seconds);

  // Flush ALL held messages unconditionally (used during shutdown).
  // Caller MUST hold mutex_.
  void FlushAllHeldMessages();

  // Get the MG-WFBP timeout from environment or return default (10s).
  static int GetMGWFBPTimeoutSeconds();
};

} // namespace common
} // namespace horovod

#endif // HOROVOD_TENSOR_QUEUE_H
