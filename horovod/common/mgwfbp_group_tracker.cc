// Copyright 2024 Horovod Authors. All Rights Reserved.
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

#include "mgwfbp_group_tracker.h"
#include "logging.h"

#include <algorithm>
#include <cstdlib>

namespace horovod {
namespace common {

// Singleton instance
static MGWFBPGroupTracker global_group_tracker;

MGWFBPGroupTracker& GetGlobalGroupTracker() {
    return global_group_tracker;
}

MGWFBPGroupTracker::MGWFBPGroupTracker()
    : config_(nullptr), enabled_(false), callback_(nullptr) {
    stats_.groups_completed = 0;
    stats_.tensors_tracked = 0;
    stats_.tensors_bypassed = 0;
}

MGWFBPGroupTracker::~MGWFBPGroupTracker() {
    // Nothing to clean up - config_ is a singleton we don't own
}

bool MGWFBPGroupTracker::Initialize() {
    std::lock_guard<std::mutex> lock(mutex_);

    config_ = &MGWFBPConfig::GetInstance();

    if (!config_->IsEnabled()) {
        LOG(DEBUG) << "MG-WFBP GroupTracker: Config not enabled, tracking disabled";
        enabled_.store(false);
        return false;
    }

    // The tracker's only live consumer is WaitForGroupComplete — the
    // early-wake CV used when the bg loop actually sleeps (cycle_time > 0).
    // At HOROVOD_CYCLE_TIME<=0 (this project's standard) that path never
    // runs, so tracking would only add a mutex+insert per tensor on the
    // main-thread enqueue path. Stay disabled in that case.
    const char* cycle_env = std::getenv("HOROVOD_CYCLE_TIME");
    if (cycle_env != nullptr && std::strtod(cycle_env, nullptr) <= 0.0) {
        LOG(INFO) << "MG-WFBP GroupTracker: disabled (HOROVOD_CYCLE_TIME<=0; "
                     "the early-wake CV is unused without a cycle sleep)";
        enabled_.store(false);
        return false;
    }

    enabled_.store(true);
    LOG(INFO) << "MG-WFBP GroupTracker: Initialized with "
              << config_->GetNumGroups() << " groups";

    return true;
}

void MGWFBPGroupTracker::SetGroupCompleteCallback(GroupCompleteCallback callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    callback_ = std::move(callback);
}

std::string MGWFBPGroupTracker::NormalizeName(const std::string& name) {
    // Horovod adds "allreduce." prefix to tensor names
    const std::string allreduce_prefix = "allreduce.";
    if (name.compare(0, allreduce_prefix.size(), allreduce_prefix) == 0) {
        return name.substr(allreduce_prefix.size());
    }
    return name;
}

bool MGWFBPGroupTracker::ShouldHandle(const std::string& tensor_name) const {
    if (!enabled_.load()) {
        return false;
    }

    std::string normalized = NormalizeName(tensor_name);

    // Check if this tensor is in the MG-WFBP config
    int group_id = config_->GetGroupId(normalized);
    return group_id >= 0;
}

bool MGWFBPGroupTracker::OnTensorReady(const std::string& tensor_name,
                                        TensorTableEntry& entry,
                                        Request& message) {
    if (!enabled_.load()) {
        return false;
    }

    std::string normalized = NormalizeName(tensor_name);

    // Get group ID for this tensor
    int group_id = config_->GetGroupId(normalized);

    if (group_id < 0) {
        // Tensor not in MG-WFBP config, let it go through normal path
        std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        stats_.tensors_bypassed++;
        return false;
    }

    // Lock for group state modification
    std::unique_lock<std::mutex> lock(mutex_);

    // Track this tensor
    ready_tensors_[group_id].insert(normalized);

    // Store the entry and message
    TrackedTensorEntry tracked;
    tracked.entry = std::move(entry);
    tracked.message = std::move(message);
    held_entries_[group_id].push_back(std::move(tracked));

    {
        std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        stats_.tensors_tracked++;
    }

    LOG(TRACE) << "MG-WFBP GroupTracker: Tensor " << normalized
               << " added to group " << group_id
               << " (" << ready_tensors_[group_id].size() << "/"
               << config_->GetGroup(group_id)->num_tensors << ")";

    // Check if group is complete
    CheckGroupComplete(group_id);

    return true;  // Tensor handled by MG-WFBP
}

void MGWFBPGroupTracker::CheckGroupComplete(int group_id) {
    // Called with mutex_ held

    const MGWFBPGroup* group_info = config_->GetGroup(group_id);
    if (!group_info) {
        LOG(WARNING) << "MG-WFBP GroupTracker: Invalid group_id " << group_id;
        return;
    }

    int expected_count = group_info->num_tensors;
    int ready_count = static_cast<int>(ready_tensors_[group_id].size());

    if (ready_count < expected_count) {
        // Group not complete yet
        return;
    }

    LOG(INFO) << "MG-WFBP GroupTracker: Group " << group_id << " complete with "
              << ready_count << " tensors";

    // Group is complete - invoke callback
    if (callback_) {
        auto& entries = held_entries_[group_id];

        // Release lock before callback to avoid potential deadlocks
        // Make a copy of callback and entries
        auto callback_copy = callback_;
        auto entries_copy = std::move(entries);

        // Clear state for this group before releasing lock
        ready_tensors_[group_id].clear();
        held_entries_[group_id].clear();

        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            stats_.groups_completed++;
        }

        // Call without holding mutex_
        // Note: We move entries_copy since we're passing it to the callback
        callback_copy(group_id, entries_copy);
    } else {
        // No callback set - just clear the state
        LOG(WARNING) << "MG-WFBP GroupTracker: Group complete but no callback set";
        ready_tensors_[group_id].clear();
        held_entries_[group_id].clear();
    }
}

void MGWFBPGroupTracker::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);

    // Clear all tracking state
    ready_tensors_.clear();
    held_entries_.clear();

    LOG(TRACE) << "MG-WFBP GroupTracker: Reset for new iteration";
}

MGWFBPGroupTracker::Stats MGWFBPGroupTracker::GetStats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

bool MGWFBPGroupTracker::TrackTensorArrival(const std::string& tensor_name) {
    // Fast path: check if tracking is enabled (atomic, no lock)
    if (!enabled_.load(std::memory_order_relaxed)) {
        return false;
    }

    // Get group ID - this handles normalization internally
    int group_id = config_->GetGroupId(tensor_name);

    if (group_id < 0) {
        // Tensor not in MG-WFBP config - fast exit
        return false;
    }

    // Only normalize once we know tensor is in config
    std::string normalized = NormalizeName(tensor_name);

    // Lock only for tensors that are actually tracked
    std::unique_lock<std::mutex> lock(mutex_);

    // Track this tensor arrival
    auto& group_tensors = ready_tensors_[group_id];
    group_tensors.insert(normalized);

    const MGWFBPGroup* group_info = config_->GetGroup(group_id);
    if (!group_info) {
        return false;
    }

    int expected_count = group_info->num_tensors;
    int ready_count = static_cast<int>(group_tensors.size());

    // Check if group is complete
    if (ready_count >= expected_count) {
        LOG(DEBUG) << "MG-WFBP: Group " << group_id << " complete (" << ready_count << " tensors)";

        // Add to completed groups queue and clear state
        completed_groups_.push(group_id);
        group_tensors.clear();

        // Signal waiting thread (while holding lock to avoid race)
        group_complete_cv_.notify_one();

        return true;
    }

    return false;
}

int MGWFBPGroupTracker::WaitForGroupComplete(int64_t timeout_us) {
    std::unique_lock<std::mutex> lock(mutex_);

    // Check if already have completed groups
    if (!completed_groups_.empty()) {
        int group_id = completed_groups_.front();
        completed_groups_.pop();
        return group_id;
    }

    // Wait with timeout
    auto timeout = std::chrono::microseconds(timeout_us);
    if (group_complete_cv_.wait_for(lock, timeout, [this] {
            return !completed_groups_.empty();
        })) {
        // Group completed
        int group_id = completed_groups_.front();
        completed_groups_.pop();
        return group_id;
    }

    // Timeout - no group completed
    return -1;
}

int MGWFBPGroupTracker::GetCompletedGroup() {
    std::lock_guard<std::mutex> lock(mutex_);

    if (completed_groups_.empty()) {
        return -1;
    }

    int group_id = completed_groups_.front();
    completed_groups_.pop();
    return group_id;
}

} // namespace common
} // namespace horovod
