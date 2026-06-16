// Copyright 2019 Uber Technologies, Inc. All Rights Reserved.
// Modifications copyright Microsoft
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

#include "tensor_queue.h"

#include <assert.h>
#include <cstdlib>

#include "logging.h"
#include "mgwfbp_config.h"
#include "mgwfbp_group_tracker.h"
#include "profile.h"

namespace horovod {
namespace common {

// ─────────────────────────────────────────────────────────────────────────────
// Private helpers
// ─────────────────────────────────────────────────────────────────────────────

std::string TensorQueue::NormalizeTensorName(const std::string& name) {
  const std::string prefix = "allreduce.";
  if (name.compare(0, prefix.size(), prefix) == 0) {
    return name.substr(prefix.size());
  }
  return name;
}

int TensorQueue::GetMGWFBPTimeoutSeconds() {
  // Default 10 seconds. Override via HOROVOD_MGWFBP_TIMEOUT env var.
  auto env_val = std::getenv("HOROVOD_MGWFBP_TIMEOUT");
  if (env_val != nullptr) {
    int val = std::atoi(env_val);
    if (val > 0) {
      return val;
    }
  }
  return 10;
}

void TensorQueue::ReleaseGroupMessages(int group_id, int reason) {
  // Caller MUST hold mutex_.
  auto it = held_messages_.find(group_id);
  if (it == held_messages_.end()) {
    return;
  }

  // HVP: how long this group sat in the gate (first tensor arrival ->
  // release). Computed before held_timestamps_ is erased below. May be
  // emitted from the main thread (hook-driven release) or the bg thread
  // (timeout/finalize) — HVP's Enqueue is thread-safe and takes only its
  // own queue mutex, so no lock-order issue with our mutex_.
  if (HorovodProfile::Enabled()) {
    long held_us = 0;
    auto ts_it = held_timestamps_.find(group_id);
    if (ts_it != held_timestamps_.end()) {
      held_us = (long)std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - ts_it->second).count();
    }
    HVP_EVENT_GATING_WAIT(group_id, held_us, reason);
  }

  LOG(DEBUG) << "MG-WFBP gate: Releasing group " << group_id
             << " (" << it->second.size() << " messages)";

  for (auto& msg : it->second) {
    message_queue_.push(std::move(msg));
  }

  held_messages_.erase(group_id);
  received_tensors_.erase(group_id);
  held_timestamps_.erase(group_id);
}

void TensorQueue::FlushTimedOutGroups(int timeout_seconds) {
  // Caller MUST hold mutex_.
  if (held_messages_.empty()) {
    return;
  }

  auto now = std::chrono::steady_clock::now();
  std::vector<int> timed_out;

  for (auto& pair : held_timestamps_) {
    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        now - pair.second).count();
    if (elapsed >= timeout_seconds) {
      timed_out.push_back(pair.first);
    }
  }

  for (int group_id : timed_out) {
    auto recv_it = received_tensors_.find(group_id);
    auto& config = MGWFBPConfig::GetInstance();
    const MGWFBPGroup* group = config.GetGroup(group_id);

    int expected = group ? group->num_tensors : -1;
    int received = recv_it != received_tensors_.end()
                       ? static_cast<int>(recv_it->second.size())
                       : 0;

    LOG(WARNING) << "MG-WFBP gate: Force-flushing group " << group_id
                 << " after " << timeout_seconds << "s timeout"
                 << " (received " << received << "/" << expected << " tensors)";

    ReleaseGroupMessages(group_id, /*reason=*/2);
    ++mgwfbp_flush_count_;
  }
}

void TensorQueue::FlushAllHeldMessages() {
  // Caller MUST hold mutex_.
  if (HorovodProfile::Enabled()) {
    auto now = std::chrono::steady_clock::now();
    for (auto& pair : held_messages_) {
      long held_us = 0;
      auto ts_it = held_timestamps_.find(pair.first);
      if (ts_it != held_timestamps_.end()) {
        held_us = (long)std::chrono::duration_cast<std::chrono::microseconds>(
            now - ts_it->second).count();
      }
      HVP_EVENT_GATING_WAIT(pair.first, held_us, /*reason=*/3);
    }
  }
  for (auto& pair : held_messages_) {
    for (auto& msg : pair.second) {
      message_queue_.push(std::move(msg));
    }
  }
  held_messages_.clear();
  received_tensors_.clear();
  held_timestamps_.clear();
}

// ─────────────────────────────────────────────────────────────────────────────
// AddToTensorQueue — single tensor
// ─────────────────────────────────────────────────────────────────────────────

Status TensorQueue::AddToTensorQueue(TensorTableEntry& e, Request& message) {
  std::string tensor_name = e.tensor_name;  // Copy before move

  // Check MG-WFBP group membership BEFORE acquiring the lock (read-only
  // singleton access; the config is immutable after initialization).
  auto& config = MGWFBPConfig::GetInstance();
  int group_id = config.IsEnabled()
                     ? config.GetGroupId(tensor_name)
                     : -1;

  bool group_became_complete = false;

  {
    std::lock_guard<std::mutex> guard(mutex_);

    // Reject duplicate tensor names (existing Horovod invariant).
    if (tensor_table_.find(e.tensor_name) != tensor_table_.end()) {
      return DUPLICATE_NAME_ERROR;
    }

    // Always store tensor data — the entry must be in tensor_table_ before
    // the background thread tries to look it up via GetTensorEntriesFromResponse.
    tensor_table_.emplace(e.tensor_name, std::move(e));

    if (group_id >= 0) {
      // ── MG-WFBP GATED PATH ──
      // Hold the request message until every tensor in this group has arrived.
      std::string normalized = NormalizeTensorName(tensor_name);

      // Record arrival
      auto& tensors_for_group = received_tensors_[group_id];
      tensors_for_group.insert(normalized);

      // Hold message
      held_messages_[group_id].push_back(std::move(message));

      // Record timestamp on first arrival for this group
      if (held_timestamps_.find(group_id) == held_timestamps_.end()) {
        held_timestamps_[group_id] = std::chrono::steady_clock::now();
      }

      // Check if the group is now complete
      const MGWFBPGroup* group = config.GetGroup(group_id);
      if (group &&
          static_cast<int>(tensors_for_group.size()) >= group->num_tensors) {
        // All tensors present — release every held message for this group
        // into message_queue_ so the background thread will pick them all
        // up together in the same cycle.
        ReleaseGroupMessages(group_id);
        group_became_complete = true;
      }

    } else {
      // ── NORMAL PATH ──
      // Tensor is not part of any MG-WFBP group (or MG-WFBP is disabled).
      // Push the message immediately — standard Horovod behavior.
      message_queue_.push(std::move(message));
      HVP_EVENT_ENQUEUED(tensor_name, static_cast<int>(message_queue_.size()));
    }
  }

  // Notify the group tracker outside the lock. This signals the background
  // thread's condition variable so it can wake up early when a group completes.
  GetGlobalGroupTracker().TrackTensorArrival(tensor_name);

  if (group_became_complete) {
    LOG(DEBUG) << "MG-WFBP gate: Group " << group_id
               << " complete, messages released to queue";
  }

  return Status::OK();
}

// ─────────────────────────────────────────────────────────────────────────────
// AddToTensorQueueMulti — batch enqueue
// ─────────────────────────────────────────────────────────────────────────────

Status TensorQueue::AddToTensorQueueMulti(std::vector<TensorTableEntry>& entries,
                                          std::vector<Request>& messages) {
  // Copy tensor names before moving entries (names are invalidated by move).
  std::vector<std::string> tensor_names;
  tensor_names.reserve(entries.size());
  for (const auto& entry : entries) {
    tensor_names.push_back(entry.tensor_name);
  }

  // Pre-compute group IDs outside the lock (read-only config access).
  auto& config = MGWFBPConfig::GetInstance();
  bool mgwfbp_enabled = config.IsEnabled();
  std::vector<int> group_ids(entries.size(), -1);
  if (mgwfbp_enabled) {
    for (size_t i = 0; i < entries.size(); ++i) {
      group_ids[i] = config.GetGroupId(tensor_names[i]);
    }
  }

  std::vector<int> completed_groups;

  {
    std::lock_guard<std::mutex> guard(mutex_);

    for (std::size_t i = 0; i < entries.size(); ++i) {
      if (tensor_table_.find(entries[i].tensor_name) != tensor_table_.end()) {
        return DUPLICATE_NAME_ERROR;
      }
      tensor_table_.emplace(entries[i].tensor_name, std::move(entries[i]));

      int gid = group_ids[i];

      if (gid >= 0) {
        // ── MG-WFBP GATED PATH ──
        std::string normalized = NormalizeTensorName(tensor_names[i]);
        received_tensors_[gid].insert(normalized);
        held_messages_[gid].push_back(std::move(messages[i]));

        if (held_timestamps_.find(gid) == held_timestamps_.end()) {
          held_timestamps_[gid] = std::chrono::steady_clock::now();
        }
      } else {
        // ── NORMAL PATH ──
        message_queue_.push(std::move(messages[i]));
        HVP_EVENT_ENQUEUED(tensor_names[i],
                           static_cast<int>(message_queue_.size()));
      }
    }

    // After processing all entries, check which groups became complete.
    // (Multiple tensors from the same group may arrive in a single batch.)
    if (mgwfbp_enabled) {
      std::unordered_set<int> checked;
      for (size_t i = 0; i < group_ids.size(); ++i) {
        int gid = group_ids[i];
        if (gid < 0 || checked.count(gid)) {
          continue;
        }
        checked.insert(gid);

        // Only check groups that still have held messages (may have been
        // released by an earlier tensor in this same batch — unlikely but safe).
        if (held_messages_.find(gid) == held_messages_.end()) {
          continue;
        }

        const MGWFBPGroup* group = config.GetGroup(gid);
        if (group &&
            static_cast<int>(received_tensors_[gid].size()) >= group->num_tensors) {
          ReleaseGroupMessages(gid);
          completed_groups.push_back(gid);
        }
      }
    }
  }

  // Track arrivals for group-tracker signaling (outside lock).
  auto& tracker = GetGlobalGroupTracker();
  for (const auto& name : tensor_names) {
    tracker.TrackTensorArrival(name);
  }

  for (int gid : completed_groups) {
    LOG(DEBUG) << "MG-WFBP gate: Group " << gid
               << " complete (multi-enqueue), messages released";
  }

  return Status::OK();
}

// ─────────────────────────────────────────────────────────────────────────────
// PopMessagesFromQueue — called by the background thread each cycle
// ─────────────────────────────────────────────────────────────────────────────

void TensorQueue::PopMessagesFromQueue(
    std::deque<Request>& message_queue_buffer) {
  std::lock_guard<std::mutex> guard(mutex_);

  // Normal: drain all ready messages from the queue.
  while (!message_queue_.empty()) {
    Request& message = message_queue_.front();
    message_queue_buffer.push_back(std::move(message));
    message_queue_.pop();
  }

  // Safety: flush any MG-WFBP groups that have been held too long.
  // This prevents deadlocks when the config references tensors the model
  // doesn't produce, or when a training step is abnormally slow.
  if (!held_messages_.empty()) {
    FlushTimedOutGroups(GetMGWFBPTimeoutSeconds());

    // After flushing, drain any newly released messages.
    while (!message_queue_.empty()) {
      Request& message = message_queue_.front();
      message_queue_buffer.push_back(std::move(message));
      message_queue_.pop();
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// FinalizeTensorQueue — called during shutdown
// ─────────────────────────────────────────────────────────────────────────────

void TensorQueue::FinalizeTensorQueue(const Status& status) {
  std::lock_guard<std::mutex> guard(mutex_);

  // Surface silent grouping degradation: every timeout flush meant one
  // group was reduced un-fused that iteration.
  if (mgwfbp_flush_count_ > 0) {
    LOG(WARNING) << "MG-WFBP gate: " << mgwfbp_flush_count_
                 << " timeout force-flush(es) occurred during this run — "
                    "grouping degraded on those iterations (config/tensor "
                    "mismatch or abnormally slow steps; see GATING_WAIT "
                    "reason=timeout events in HOROVOD_PROFILE output)";
  }

  // Flush any held MG-WFBP messages so their callbacks can fire.
  if (!held_messages_.empty()) {
    LOG(DEBUG) << "MG-WFBP gate: Flushing all held messages during finalize";
    FlushAllHeldMessages();
  }

  for (auto& e : tensor_table_) {
    e.second.FinishWithCallback(status);
  }
  tensor_table_.clear();
  while (!message_queue_.empty()) {
    message_queue_.pop();
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Unchanged methods below
// ─────────────────────────────────────────────────────────────────────────────

// Helper function to get list of allreduced tensor names and total size for
// use with the autotuner.
int64_t
TensorQueue::GetTensorDataForAutotuner(const ResponseList& response_list,
                                       std::vector<std::string>& tensor_names) {
  int64_t total_tensor_size = 0;
  for (auto& response : response_list.responses()) {
    if (response.response_type() == Response::ResponseType::ALLREDUCE) {
      for (auto& tensor_name : response.tensor_names()) {
        tensor_names.push_back(tensor_name);
        LOG(TRACE) << "Looking for tensor with name " << tensor_name;
        auto& entry = tensor_table_.at(tensor_name);
        LOG(TRACE) << "Found tensor with name " << tensor_name;
        total_tensor_size += entry.tensor->size();
      }
    }
  }
  return total_tensor_size;
}

// Parse tensor names from response and generate a vector of corresponding
// tensor entries.
void TensorQueue::GetTensorEntriesFromResponse(
    const Response& response, std::vector<TensorTableEntry>& entries,
    bool joined) {
  // Reserve to save re-allocation costs, as we know the size before.
  entries.reserve(response.tensor_names().size());
  {
    // Lock on the tensor table.
    std::lock_guard<std::mutex> guard(mutex_);
    if (response.response_type() == Response::JOIN) {
      assert(response.tensor_names().size() == 1);
      assert(response.tensor_names()[0] == JOIN_TENSOR_NAME);
      auto iter = tensor_table_.find(JOIN_TENSOR_NAME);
      assert(iter != tensor_table_.end());

      entries.push_back(std::move(iter->second));

      // The tensor table will be cleared of the join tensor later in
      // RemoveJoinTensor().
      return;
    }
    int64_t i = 0;
    for (auto& name : response.tensor_names()) {
      assert(response.response_type() == Response::ALLREDUCE ||
             response.response_type() == Response::ALLGATHER ||
             response.response_type() == Response::BROADCAST ||
             response.response_type() == Response::ALLTOALL ||
             response.response_type() == Response::REDUCESCATTER ||
             response.response_type() == Response::ADASUM ||
             response.response_type() == Response::BARRIER ||
             response.response_type() == Response::ERROR);

      if (!joined) {
        // We should never fail at finding this key in the tensor table.
        auto iter = tensor_table_.find(name);
        assert(iter != tensor_table_.end());
        entries.push_back(std::move(iter->second));

        // Clear the tensor table of this tensor.
        tensor_table_.erase(iter);

      } else if (response.response_type() != Response::ERROR) {

        // Find Join tensor to use its context.
        auto join_iter = tensor_table_.find(JOIN_TENSOR_NAME);
        assert(join_iter != tensor_table_.end());

        TensorTableEntry entry;
        join_iter->second.context->AllocateZeros(response.tensor_sizes()[i],
                                                 response.tensor_type(),
                                                 &(entry.tensor));

        entry.output = entry.tensor;
        entry.device = join_iter->second.device;
        entry.context = join_iter->second.context;
        entry.tensor_name = name;
        entries.push_back(std::move(entry));
      }
      i++;
    }
  }
}

// Get tensor entry given a tensor name
const TensorTableEntry&
TensorQueue::GetTensorEntry(const std::string& tensor_name) const{
  // Lock on the tensor table.
  std::lock_guard<std::mutex> guard(mutex_);
  auto& iter = tensor_table_.at(tensor_name);

  return iter;
}

bool TensorQueue::IsTensorPresentInTable(const std::string& tensor_name) const {
  // Lock on the tensor table.
  std::lock_guard<std::mutex> guard(mutex_);
  return tensor_table_.find(tensor_name) != tensor_table_.end();
}

// Push a message to message queue
void TensorQueue::PushMessageToQueue(Request& message) {
  std::lock_guard<std::mutex> guard(mutex_);
  message_queue_.push(std::move(message));
}

// Push messages to message queue
void TensorQueue::PushMessagesToQueue(
    std::deque<Request>& messages) {
  std::lock_guard<std::mutex> guard(mutex_);
  while (!messages.empty()) {
    Request& message = messages.front();
    message_queue_.push(std::move(message));
    messages.pop_front();
  }
}

// Remove JoinOp tensor from the table and execute the callback
void TensorQueue::RemoveJoinTensor() {
  // Lock on the tensor table.
  std::lock_guard<std::mutex> guard(mutex_);
  auto iter = tensor_table_.find(JOIN_TENSOR_NAME);
  assert(iter != tensor_table_.end());
  auto& e = iter->second;
  e.FinishWithCallback(Status::OK());
  tensor_table_.erase(iter);
}

bool TensorQueue::IsCompletelyIdle() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return tensor_table_.empty() && message_queue_.empty() &&
         held_messages_.empty();
}

void TensorQueue::GetIdleSnapshot(int& table_n, int& queue_n, int& held_n) const {
  std::lock_guard<std::mutex> guard(mutex_);
  table_n = static_cast<int>(tensor_table_.size());
  queue_n = static_cast<int>(message_queue_.size());
  held_n = 0;
  for (const auto& kv : held_messages_) held_n += static_cast<int>(kv.second.size());
}

} // namespace common
} // namespace horovod
