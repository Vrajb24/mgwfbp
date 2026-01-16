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

#include "mgwfbp_config.h"
#include "logging.h"

#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <regex>

namespace horovod {
namespace common {

MGWFBPConfig::MGWFBPConfig()
    : enabled_(false), num_ranks_(0), num_groups_(0),
      total_tensors_(0), expected_speedup_(1.0) {}

MGWFBPConfig& MGWFBPConfig::GetInstance() {
    static MGWFBPConfig instance;
    return instance;
}

bool MGWFBPConfig::LoadConfig(const std::string& config_path) {
    std::lock_guard<std::mutex> lock(mutex_);

    std::ifstream file(config_path);
    if (!file.is_open()) {
        LOG(WARNING) << "MG-WFBP: Could not open config file: " << config_path;
        return false;
    }

    // Read entire file
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();

    if (!ParseJsonConfig(content)) {
        LOG(WARNING) << "MG-WFBP: Failed to parse config file: " << config_path;
        return false;
    }

    enabled_ = true;
    LOG(INFO) << "MG-WFBP: Loaded configuration - " << GetSummary();

    return true;
}

bool MGWFBPConfig::ParseJsonConfig(const std::string& content) {
    // Extract top-level metadata
    model_name_ = ExtractStringValue(content, "model");
    num_ranks_ = ExtractIntValue(content, "np");
    num_groups_ = ExtractIntValue(content, "num_groups");
    total_tensors_ = ExtractIntValue(content, "total_tensors");
    expected_speedup_ = ExtractDoubleValue(content, "expected_speedup");

    if (model_name_.empty() || num_groups_ <= 0) {
        LOG(WARNING) << "MG-WFBP: Invalid config - missing required fields";
        return false;
    }

    // Parse tensor_to_group mapping
    // Format: "tensor_to_group": { "tensor_name": group_id, ... }
    size_t ttg_start = content.find("\"tensor_to_group\"");
    if (ttg_start == std::string::npos) {
        LOG(WARNING) << "MG-WFBP: Missing tensor_to_group section";
        return false;
    }

    // Find the opening brace for tensor_to_group
    size_t brace_start = content.find('{', ttg_start);
    if (brace_start == std::string::npos) {
        return false;
    }

    // Find matching closing brace
    int brace_count = 1;
    size_t brace_end = brace_start + 1;
    while (brace_end < content.size() && brace_count > 0) {
        if (content[brace_end] == '{') brace_count++;
        else if (content[brace_end] == '}') brace_count--;
        brace_end++;
    }

    std::string ttg_section = content.substr(brace_start, brace_end - brace_start);

    // Parse key-value pairs: "tensor_name": group_id
    // Use regex to extract: "name": number
    std::regex pattern("\"([^\"]+)\"\\s*:\\s*(-?\\d+)");
    std::sregex_iterator iter(ttg_section.begin(), ttg_section.end(), pattern);
    std::sregex_iterator end;

    tensor_to_group_.clear();
    while (iter != end) {
        std::smatch match = *iter;
        std::string tensor_name = match[1].str();
        int group_id = std::stoi(match[2].str());
        tensor_to_group_[tensor_name] = group_id;
        ++iter;
    }

    if (tensor_to_group_.empty()) {
        LOG(WARNING) << "MG-WFBP: No tensor mappings found";
        return false;
    }

    // Parse groups array for detailed group information
    // Format: "groups": [ { "group_id": 0, "tensor_names": [...], ... }, ... ]
    groups_.clear();
    groups_.resize(num_groups_);

    size_t groups_start = content.find("\"groups\"");
    if (groups_start != std::string::npos) {
        // Find the opening bracket for groups array
        size_t bracket_start = content.find('[', groups_start);
        if (bracket_start != std::string::npos) {
            // Parse each group object
            size_t pos = bracket_start + 1;
            int current_group = 0;

            while (pos < content.size() && current_group < num_groups_) {
                // Find next group object
                size_t obj_start = content.find('{', pos);
                if (obj_start == std::string::npos) break;

                // Find matching closing brace
                int obj_brace_count = 1;
                size_t obj_end = obj_start + 1;
                while (obj_end < content.size() && obj_brace_count > 0) {
                    if (content[obj_end] == '{') obj_brace_count++;
                    else if (content[obj_end] == '}') obj_brace_count--;
                    obj_end++;
                }

                std::string group_json = content.substr(obj_start, obj_end - obj_start);

                // Extract group properties
                int group_id = ExtractIntValue(group_json, "group_id");
                if (group_id >= 0 && group_id < num_groups_) {
                    groups_[group_id].group_id = group_id;
                    groups_[group_id].num_tensors = ExtractIntValue(group_json, "num_tensors");
                    groups_[group_id].total_size_bytes = static_cast<int64_t>(
                        ExtractDoubleValue(group_json, "total_size_bytes"));
                    groups_[group_id].expected_comm_time_ms =
                        ExtractDoubleValue(group_json, "expected_comm_time_ms");

                    // Extract tensor_names array
                    groups_[group_id].tensor_names = ExtractStringArray(group_json, "tensor_names");

                    // Build tensor set for O(1) lookup
                    for (const auto& name : groups_[group_id].tensor_names) {
                        groups_[group_id].tensor_set.insert(name);
                    }
                }

                pos = obj_end;
                current_group++;
            }
        }
    }

    LOG(INFO) << "MG-WFBP: Parsed " << tensor_to_group_.size() << " tensor mappings into "
              << num_groups_ << " groups";

    return true;
}

std::string MGWFBPConfig::ExtractStringValue(const std::string& json,
                                              const std::string& key) const {
    std::string pattern = "\"" + key + "\"\\s*:\\s*\"([^\"]*)\"";
    std::regex re(pattern);
    std::smatch match;
    if (std::regex_search(json, match, re)) {
        return match[1].str();
    }
    return "";
}

int MGWFBPConfig::ExtractIntValue(const std::string& json,
                                   const std::string& key) const {
    std::string pattern = "\"" + key + "\"\\s*:\\s*(-?\\d+)";
    std::regex re(pattern);
    std::smatch match;
    if (std::regex_search(json, match, re)) {
        return std::stoi(match[1].str());
    }
    return -1;
}

double MGWFBPConfig::ExtractDoubleValue(const std::string& json,
                                         const std::string& key) const {
    std::string pattern = "\"" + key + "\"\\s*:\\s*(-?[0-9]+\\.?[0-9]*)";
    std::regex re(pattern);
    std::smatch match;
    if (std::regex_search(json, match, re)) {
        return std::stod(match[1].str());
    }
    return 0.0;
}

std::vector<std::string> MGWFBPConfig::ExtractStringArray(const std::string& json,
                                                           const std::string& key) const {
    std::vector<std::string> result;

    // Find the key and its array value
    std::string search = "\"" + key + "\"";
    size_t key_pos = json.find(search);
    if (key_pos == std::string::npos) return result;

    // Find opening bracket
    size_t bracket_start = json.find('[', key_pos);
    if (bracket_start == std::string::npos) return result;

    // Find closing bracket
    size_t bracket_end = json.find(']', bracket_start);
    if (bracket_end == std::string::npos) return result;

    std::string array_content = json.substr(bracket_start + 1, bracket_end - bracket_start - 1);

    // Extract strings from array
    std::regex str_pattern("\"([^\"]*)\"");
    std::sregex_iterator iter(array_content.begin(), array_content.end(), str_pattern);
    std::sregex_iterator end;

    while (iter != end) {
        result.push_back((*iter)[1].str());
        ++iter;
    }

    return result;
}

bool MGWFBPConfig::IsEnabled() const {
    return enabled_;
}

// Helper function to normalize tensor names by stripping common prefixes
std::string NormalizeTensorName(const std::string& name) {
    // Horovod adds "allreduce." prefix to tensor names in FuseResponses
    const std::string allreduce_prefix = "allreduce.";
    if (name.compare(0, allreduce_prefix.size(), allreduce_prefix) == 0) {
        return name.substr(allreduce_prefix.size());
    }
    return name;
}

int MGWFBPConfig::GetGroupId(const std::string& tensor_name) const {
    if (!enabled_) return -1;

    // First try exact match
    auto it = tensor_to_group_.find(tensor_name);
    if (it != tensor_to_group_.end()) {
        return it->second;
    }

    // Try with normalized name (strip "allreduce." prefix)
    std::string normalized = NormalizeTensorName(tensor_name);
    it = tensor_to_group_.find(normalized);
    if (it != tensor_to_group_.end()) {
        return it->second;
    }

    return -1;
}

const MGWFBPGroup* MGWFBPConfig::GetGroup(int group_id) const {
    if (group_id >= 0 && static_cast<size_t>(group_id) < groups_.size()) {
        return &groups_[group_id];
    }
    return nullptr;
}

int MGWFBPConfig::GetNumGroups() const {
    return num_groups_;
}

bool MGWFBPConfig::SameGroup(const std::string& tensor1, const std::string& tensor2) const {
    if (!enabled_) return false;

    int group1 = GetGroupId(tensor1);
    int group2 = GetGroupId(tensor2);

    return (group1 >= 0 && group1 == group2);
}

bool MGWFBPConfig::HasTensor(const std::string& tensor_name) const {
    if (!enabled_) return false;
    return GetGroupId(tensor_name) >= 0;
}

int MGWFBPConfig::GetGroupSize(int group_id) const {
    if (group_id >= 0 && static_cast<size_t>(group_id) < groups_.size()) {
        return groups_[group_id].num_tensors;
    }
    return 0;
}

std::vector<std::string> MGWFBPConfig::GetGroupTensors(int group_id) const {
    if (group_id >= 0 && static_cast<size_t>(group_id) < groups_.size()) {
        return groups_[group_id].tensor_names;
    }
    return std::vector<std::string>();
}

std::string MGWFBPConfig::GetSummary() const {
    std::ostringstream oss;
    oss << "model=" << model_name_
        << ", ranks=" << num_ranks_
        << ", groups=" << num_groups_
        << ", tensors=" << tensor_to_group_.size()
        << ", expected_speedup=" << expected_speedup_ << "x";
    return oss.str();
}

}  // namespace common
}  // namespace horovod
