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

#ifndef HOROVOD_MGWFBP_CONFIG_H
#define HOROVOD_MGWFBP_CONFIG_H

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <mutex>

namespace horovod {
namespace common {

// Configuration for a single MG-WFBP group
struct MGWFBPGroup {
    int group_id;
    std::vector<std::string> tensor_names;
    std::unordered_set<std::string> tensor_set;  // For O(1) lookup
    int num_tensors;
    int64_t total_size_bytes;
    double expected_comm_time_ms;
};

// Singleton class to manage MG-WFBP configuration
class MGWFBPConfig {
public:
    // Get singleton instance
    static MGWFBPConfig& GetInstance();

    // Load configuration from JSON file
    // Called once during Horovod initialization
    bool LoadConfig(const std::string& config_path);

    // Check if MG-WFBP mode is enabled
    bool IsEnabled() const;

    // Get group ID for a tensor name (-1 if not found or MG-WFBP disabled)
    int GetGroupId(const std::string& tensor_name) const;

    // Get group information by ID (nullptr if not found)
    const MGWFBPGroup* GetGroup(int group_id) const;

    // Get total number of groups
    int GetNumGroups() const;

    // Check if two tensors belong to the same group
    bool SameGroup(const std::string& tensor1, const std::string& tensor2) const;

    // Check if a tensor exists in the config
    bool HasTensor(const std::string& tensor_name) const;

    // Get the number of tensors in a group
    int GetGroupSize(int group_id) const;

    // Get all tensor names for a group
    std::vector<std::string> GetGroupTensors(int group_id) const;

    // Get configuration summary string for logging
    std::string GetSummary() const;

private:
    MGWFBPConfig();
    ~MGWFBPConfig() = default;

    // Disable copy/move
    MGWFBPConfig(const MGWFBPConfig&) = delete;
    MGWFBPConfig& operator=(const MGWFBPConfig&) = delete;

    // Simple JSON parsing helpers
    bool ParseJsonConfig(const std::string& content);
    std::string ExtractStringValue(const std::string& json, const std::string& key) const;
    int ExtractIntValue(const std::string& json, const std::string& key) const;
    double ExtractDoubleValue(const std::string& json, const std::string& key) const;
    std::vector<std::string> ExtractStringArray(const std::string& json, const std::string& key) const;

    bool enabled_;
    std::string model_name_;
    int num_ranks_;
    int num_groups_;
    int total_tensors_;
    double expected_speedup_;
    std::vector<MGWFBPGroup> groups_;
    std::unordered_map<std::string, int> tensor_to_group_;
    mutable std::mutex mutex_;
};

}  // namespace common
}  // namespace horovod

#endif  // HOROVOD_MGWFBP_CONFIG_H
