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

#ifndef HOROVOD_MGWFBP_GROUP_TRACKER_H
#define HOROVOD_MGWFBP_GROUP_TRACKER_H

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common.h"
#include "message.h"
#include "mgwfbp_config.h"

namespace horovod {
namespace common {

// Holds a tensor entry along with its request message
struct TrackedTensorEntry {
    TensorTableEntry entry;
    Request message;
};

// Callback signature for when a group is complete
// Parameters: group_id, vector of tensor entries in the group
using GroupCompleteCallback = std::function<void(
    int group_id,
    std::vector<TrackedTensorEntry>& entries
)>;

// Tracks tensor arrivals and detects when MG-WFBP groups are complete.
// Thread-safe for concurrent tensor submissions.
//
// Usage:
// 1. Call OnTensorReady() when a tensor's allreduce is requested
// 2. If the tensor belongs to an MG-WFBP group, it's held until the group is complete
// 3. When all tensors in a group arrive, the callback is invoked
// 4. Reset() should be called at the start of each training iteration
class MGWFBPGroupTracker {
public:
    MGWFBPGroupTracker();
    ~MGWFBPGroupTracker();

    // Initialize with the MG-WFBP configuration
    // Returns true if MG-WFBP is enabled and initialization succeeded
    bool Initialize();

    // Check if MG-WFBP tracking is enabled
    bool IsEnabled() const { return enabled_.load(); }

    // Set callback for group completion
    void SetGroupCompleteCallback(GroupCompleteCallback callback);

    // Called when a tensor is ready for allreduce
    // Returns true if the tensor was handled by MG-WFBP (should not go to normal queue)
    // Returns false if tensor should go through normal Horovod path
    bool OnTensorReady(const std::string& tensor_name,
                       TensorTableEntry& entry,
                       Request& message);

    // Reset state for new iteration
    // Call this at the start of each training step
    void Reset();

    // Check if a tensor should be handled by MG-WFBP
    bool ShouldHandle(const std::string& tensor_name) const;

    // Get statistics for debugging
    struct Stats {
        int groups_completed;
        int tensors_tracked;
        int tensors_bypassed;
    };
    Stats GetStats() const;

    // Normalize tensor name (strip "allreduce." prefix if present)
    static std::string NormalizeName(const std::string& name);

    // Wait for any group to become complete (with timeout in microseconds)
    // Returns group_id of completed group, or -1 if timeout
    int WaitForGroupComplete(int64_t timeout_us);

    // Check if any group is complete (non-blocking)
    // Returns group_id of a completed group, or -1 if none
    int GetCompletedGroup();

    // Track tensor arrival WITHOUT holding it (for non-blocking approach)
    // Returns true if this tensor completes a group
    bool TrackTensorArrival(const std::string& tensor_name);

private:
    // Check if a group is complete and trigger callback if so
    void CheckGroupComplete(int group_id);

    // Configuration reference
    MGWFBPConfig* config_;

    // Whether tracking is enabled
    std::atomic<bool> enabled_{false};

    // Callback for group completion
    GroupCompleteCallback callback_;

    // Mutex for thread safety
    mutable std::mutex mutex_;

    // Per-group tracking
    // group_id -> set of ready tensor names (normalized)
    std::unordered_map<int, std::unordered_set<std::string>> ready_tensors_;

    // group_id -> held tensor entries
    std::unordered_map<int, std::vector<TrackedTensorEntry>> held_entries_;

    // Statistics
    mutable std::mutex stats_mutex_;
    Stats stats_;

    // Condition variable for signaling group completion
    std::condition_variable group_complete_cv_;

    // Queue of completed group IDs (for WaitForGroupComplete)
    std::queue<int> completed_groups_;
};

// Singleton accessor for global group tracker
// This allows integration without modifying many files
MGWFBPGroupTracker& GetGlobalGroupTracker();

} // namespace common
} // namespace horovod

#endif // HOROVOD_MGWFBP_GROUP_TRACKER_H
