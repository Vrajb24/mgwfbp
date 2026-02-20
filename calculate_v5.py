#!/usr/bin/env python
"""Compare Horovod tensor fusion strategies using profiled data.

v5: Uses lookup table with interpolation for accurate allreduce time estimation.

Key changes from v4:
- AllreduceLookup class with interpolation for any tensor size
- Supports both lookup table (preferred) and legacy alpha+beta model (fallback)
- Uses per-layer allreduce measurements from model profiles when available

DP Definition:
  dp[i] = minimum comm_end time after layers 0..i-1 have been communicated
  dp[0] = 0 (no layers communicated yet)

Recurrence:
  For group [i, j]: comm_start = max(ready[j], dp[i])
                    comm_end = comm_start + lookup.get_time(size[i..j])
                    dp[j+1] = min(dp[j+1], comm_end)

Answer: dp[n]
"""

import argparse
import bisect
import json
import os

LOOKUP_DIR = "/home/vrajb24"
PROFILES_DIR = "/home/vrajb24/profiles"
LEGACY_NETWORK_PARAMS = "/home/vrajb24/network_params_scaling.json"
THRESHOLD = 128 * 1024 * 1024  # 128MB in bytes


class AllreduceLookup:
    """Lookup table with interpolation for allreduce times."""

    def __init__(self, lookup_file=None, model_profile=None, legacy_alpha=None, legacy_beta=None):
        """Initialize lookup table.

        Args:
            lookup_file: Path to allreduce_lookup_npX.json (preferred)
            model_profile: Optional model profile dict with per-layer allreduce times
            legacy_alpha: Fallback alpha (latency) if no lookup file
            legacy_beta: Fallback beta (inverse bandwidth) if no lookup file
        """
        self.sizes = []  # Sorted list of sizes
        self.times = {}  # size -> time mapping
        self.legacy_alpha = legacy_alpha
        self.legacy_beta = legacy_beta
        self.use_legacy = False

        # Load lookup table if available
        if lookup_file and os.path.exists(lookup_file):
            with open(lookup_file) as f:
                data = json.load(f)

            lookup_table = data.get("lookup_table", {})
            for size_str, stats in lookup_table.items():
                size = int(size_str)
                self.times[size] = stats["mean"]

            # Also store legacy values from lookup file
            if "legacy_alpha_ms" in data:
                self.legacy_alpha = data["legacy_alpha_ms"]
                self.legacy_beta = data["legacy_beta_ms_per_byte"]
        elif legacy_alpha is not None and legacy_beta is not None:
            # Use legacy model
            self.use_legacy = True
        else:
            raise ValueError("Either lookup_file or legacy_alpha/beta must be provided")

        # Add per-layer measurements from model profile if available
        if model_profile and "layers" in model_profile:
            for layer in model_profile["layers"]:
                size = layer.get("size_bytes", 0)
                ar_time = layer.get("allreduce_time_ms", 0)
                if size > 0 and ar_time > 0:
                    # Only add if not already in table, or if more accurate
                    if size not in self.times:
                        self.times[size] = ar_time

        # Sort sizes for binary search
        self.sizes = sorted(self.times.keys())

    def get_time(self, size_bytes):
        """Get allreduce time for any size using interpolation.

        Args:
            size_bytes: Size of tensor in bytes

        Returns:
            Estimated allreduce time in milliseconds
        """
        if size_bytes <= 0:
            return 0.0

        # Use legacy model if no lookup table
        if self.use_legacy:
            return self.legacy_alpha + self.legacy_beta * size_bytes

        # Exact match
        if size_bytes in self.times:
            return self.times[size_bytes]

        # No lookup data - fall back to legacy
        if not self.sizes:
            if self.legacy_alpha is not None:
                return self.legacy_alpha + self.legacy_beta * size_bytes
            return 0.0

        # Binary search for interpolation position
        idx = bisect.bisect_left(self.sizes, size_bytes)

        # Handle edge cases
        if idx == 0:
            # Extrapolate below minimum
            if len(self.sizes) >= 2:
                s1, s2 = self.sizes[0], self.sizes[1]
                t1, t2 = self.times[s1], self.times[s2]
                slope = (t2 - t1) / (s2 - s1)
                return max(0.0, t1 + slope * (size_bytes - s1))
            else:
                return self.times[self.sizes[0]]

        if idx >= len(self.sizes):
            # Extrapolate above maximum
            if len(self.sizes) >= 2:
                s1, s2 = self.sizes[-2], self.sizes[-1]
                t1, t2 = self.times[s1], self.times[s2]
                slope = (t2 - t1) / (s2 - s1)
                return t2 + slope * (size_bytes - s2)
            else:
                return self.times[self.sizes[-1]]

        # Linear interpolation between surrounding points
        s1, s2 = self.sizes[idx - 1], self.sizes[idx]
        t1, t2 = self.times[s1], self.times[s2]

        # Interpolate
        fraction = (size_bytes - s1) / (s2 - s1)
        return t1 + fraction * (t2 - t1)

    def __repr__(self):
        if self.use_legacy:
            return f"AllreduceLookup(legacy: alpha={self.legacy_alpha:.4f}, beta={self.legacy_beta:.2e})"
        return f"AllreduceLookup({len(self.sizes)} sizes, {min(self.sizes)}-{max(self.sizes)} bytes)"


def load_allreduce_lookup(np_ranks):
    """Load allreduce lookup table for the given number of ranks.

    Tries to load lookup table first, falls back to legacy alpha/beta.

    Returns:
        AllreduceLookup object
    """
    lookup_file = os.path.join(LOOKUP_DIR, f"allreduce_lookup_np{np_ranks}.json")

    # Try to load legacy params as fallback
    legacy_alpha = None
    legacy_beta = None
    if os.path.exists(LEGACY_NETWORK_PARAMS):
        with open(LEGACY_NETWORK_PARAMS) as f:
            data = json.load(f)
        key = str(np_ranks)
        if key in data:
            legacy_alpha = data[key]["alpha_ms"]["mean"]
            legacy_beta = data[key]["beta_ms_per_byte"]["mean"]

    return AllreduceLookup(
        lookup_file=lookup_file if os.path.exists(lookup_file) else None,
        legacy_alpha=legacy_alpha,
        legacy_beta=legacy_beta
    )


def load_model_profile(model, np_ranks):
    """Load model profile for the given model and rank count."""
    filepath = os.path.join(PROFILES_DIR, f"{model}_bs4_np{np_ranks}.json")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Profile not found: {filepath}")

    with open(filepath) as f:
        data = json.load(f)

    return data


def simulate_timeline(groups, layers, lookup):
    """Simulate the actual timeline for a given grouping.

    This correctly models:
    - Sequential backward computation
    - Sequential communication (one allreduce at a time)
    - Communication can overlap with backward of later layers

    Returns the total iteration time.
    """
    backward_done = 0.0  # Cumulative backward time
    comm_end = 0.0       # When the last communication finishes

    for group in groups:
        layer_indices = group["layers"]
        group_size = sum(layers[i]["size_bytes"] for i in layer_indices)
        group_backward = sum(layers[i]["backward_time_ms"] for i in layer_indices)

        # Backward for all layers in the group must complete
        backward_done += group_backward

        # Communication starts when: (1) group backward done, (2) previous comm done
        comm_start = max(backward_done, comm_end)
        g_comm = lookup.get_time(group_size)
        comm_end = comm_start + g_comm

    return comm_end


def strategy_no_fusion(layers, lookup):
    """Strategy 1: No fusion - each layer sent separately."""
    groups = [{"layers": [i]} for i in range(len(layers))]
    iteration_time = simulate_timeline(groups, layers, lookup)
    return iteration_time, len(layers), None


def strategy_full_fusion(layers, lookup):
    """Strategy 2: Full fusion - all gradients in one allreduce."""
    groups = [{"layers": list(range(len(layers)))}]
    iteration_time = simulate_timeline(groups, layers, lookup)

    total_size = sum(l["size_bytes"] for l in layers)
    total_comm = lookup.get_time(total_size)
    group_details = [{"layers": list(range(len(layers))), "size": total_size, "comm_time": total_comm}]
    return iteration_time, 1, group_details


def strategy_horovod_greedy(layers, lookup):
    """Strategy 3: Horovod greedy with 128MB threshold."""
    groups = []
    current_indices = []
    current_size = 0

    for i, layer in enumerate(layers):
        layer_size = layer["size_bytes"]

        if current_size + layer_size > THRESHOLD and current_indices:
            groups.append({"layers": current_indices.copy()})
            current_indices = [i]
            current_size = layer_size
        else:
            current_indices.append(i)
            current_size += layer_size

    if current_indices:
        groups.append({"layers": current_indices.copy()})

    # Simulate timeline
    iteration_time = simulate_timeline(groups, layers, lookup)

    # Build group details
    group_details = []
    for g in groups:
        g_size = sum(layers[i]["size_bytes"] for i in g["layers"])
        g_comm = lookup.get_time(g_size)
        g_backward = sum(layers[i]["backward_time_ms"] for i in g["layers"])
        group_details.append({
            "layers": g["layers"],
            "size": g_size,
            "comm_time": g_comm,
            "backward_time": g_backward
        })

    return iteration_time, len(groups), group_details


def strategy_mgwfbp_optimal(layers, lookup):
    """Strategy 4: MG-WFBP optimal grouping using forward DP.

    Key insight: ready time for each layer is FIXED regardless of grouping:
      ready[j] = sum of backward times for layers 0..j

    DP Definition:
      dp[i] = minimum comm_end time after layers 0..i-1 have been communicated
      dp[0] = 0 (no layers communicated yet)

    Recurrence:
      For group [i, j]: comm_start = max(ready[j], dp[i])
                        comm_end = comm_start + lookup.get_time(size[i..j])
                        dp[j+1] = min(dp[j+1], comm_end)

    Time: O(n^2), Space: O(n)
    """
    n = len(layers)
    if n == 0:
        return 0.0, 0, []

    # Precompute ready times (cumulative backward)
    ready = [0.0] * n
    ready[0] = layers[0]["backward_time_ms"]
    for i in range(1, n):
        ready[i] = ready[i - 1] + layers[i]["backward_time_ms"]

    # Precompute prefix sums for sizes
    prefix_size = [0] * (n + 1)
    for i in range(n):
        prefix_size[i + 1] = prefix_size[i] + layers[i]["size_bytes"]

    def group_size(i, j):
        return prefix_size[j + 1] - prefix_size[i]

    # Forward DP
    INF = float('inf')
    dp = [INF] * (n + 1)
    dp[0] = 0.0
    prev = [-1] * (n + 1)  # For reconstruction: prev[j+1] = start of group ending at j

    for j in range(n):  # Groups ending at layer j
        for i in range(j + 1):  # Groups starting at layer i
            g_size = group_size(i, j)
            g_comm = lookup.get_time(g_size)

            comm_start = max(ready[j], dp[i])
            comm_end = comm_start + g_comm

            if comm_end < dp[j + 1]:
                dp[j + 1] = comm_end
                prev[j + 1] = i

    # Reconstruct groups (backtrack)
    groups = []
    j = n
    while j > 0:
        i = prev[j]
        groups.append({"layers": list(range(i, j))})
        j = i
    groups.reverse()

    # Build group details
    group_details = []
    for g in groups:
        idxs = g["layers"]
        g_size = sum(layers[k]["size_bytes"] for k in idxs)
        g_comm = lookup.get_time(g_size)
        g_backward = sum(layers[k]["backward_time_ms"] for k in idxs)
        group_details.append({
            "layers": idxs,
            "size": g_size,
            "comm_time": g_comm,
            "backward_time": g_backward
        })

    return dp[n], len(groups), group_details


def analyze_model(model_name, np_ranks, lookup):
    """Analyze all strategies for a given model."""
    profile = load_model_profile(model_name, np_ranks)
    layers = profile["layers"]

    # Enhance lookup with per-layer measurements if available
    if any("allreduce_time_ms" in l and l["allreduce_time_ms"] > 0 for l in layers):
        # Create enhanced lookup with model-specific measurements
        lookup_file = os.path.join(LOOKUP_DIR, f"allreduce_lookup_np{np_ranks}.json")
        lookup = AllreduceLookup(
            lookup_file=lookup_file if os.path.exists(lookup_file) else None,
            model_profile=profile,
            legacy_alpha=lookup.legacy_alpha,
            legacy_beta=lookup.legacy_beta
        )

    total_size = sum(l["size_bytes"] for l in layers)
    total_backward = sum(l["backward_time_ms"] for l in layers)

    # Run all strategies
    time_no_fusion, groups_no_fusion, _ = strategy_no_fusion(layers, lookup)
    time_full_fusion, groups_full_fusion, full_fusion_details = strategy_full_fusion(layers, lookup)
    time_horovod, groups_horovod, horovod_groups = strategy_horovod_greedy(layers, lookup)
    time_mgwfbp, groups_mgwfbp, mgwfbp_groups = strategy_mgwfbp_optimal(layers, lookup)

    results = {
        "model": model_name,
        "num_layers": len(layers),
        "total_size_bytes": total_size,
        "total_backward_ms": total_backward,
        "strategies": {
            "no_fusion": {"time_ms": time_no_fusion, "groups": groups_no_fusion},
            "full_fusion": {"time_ms": time_full_fusion, "groups": groups_full_fusion, "group_details": full_fusion_details},
            "horovod_greedy": {"time_ms": time_horovod, "groups": groups_horovod, "group_details": horovod_groups},
            "mgwfbp_optimal": {"time_ms": time_mgwfbp, "groups": groups_mgwfbp, "group_details": mgwfbp_groups}
        }
    }

    return results, lookup


def print_results(results, lookup, np_ranks):
    """Print formatted results for a model."""
    model = results["model"].upper()
    n_layers = results["num_layers"]
    total_size_mb = results["total_size_bytes"] / 1e6

    print(f"\n{'='*70}")
    print(f"Model: {model} ({n_layers} layers, {total_size_mb:.1f} MB total gradients)")
    print(f"Batch Size: 4, Ranks: {np_ranks}")
    print(f"Lookup: {lookup}")
    print(f"{'='*70}")

    strats = results["strategies"]
    horovod_time = strats["horovod_greedy"]["time_ms"]

    print("\nStrategy Comparison:")
    print("-" * 70)
    print(f"| {'Strategy':<24} | {'Groups':>6} | {'Time (ms)':>12} | {'vs Horovod':>10} |")
    print("-" * 70)

    for name, label in [("no_fusion", "No Fusion"),
                        ("full_fusion", "Full Fusion"),
                        ("horovod_greedy", "Horovod Greedy 128MB"),
                        ("mgwfbp_optimal", "MG-WFBP Optimal")]:
        s = strats[name]
        ratio = horovod_time / s["time_ms"] if s["time_ms"] > 0 else 0
        print(f"| {label:<24} | {s['groups']:>6} | {s['time_ms']:>12.2f} | {ratio:>9.2f}x |")

    print("-" * 70)

    # Print MG-WFBP grouping details
    mgwfbp = strats["mgwfbp_optimal"]
    if mgwfbp.get("group_details"):
        print("\nMG-WFBP Optimal Grouping:")
        for i, g in enumerate(mgwfbp["group_details"][:10]):  # Show first 10
            n_layers_g = len(g["layers"])
            start = g["layers"][0]
            end = g["layers"][-1]
            size_mb = g["size"] / 1e6
            print(f"  Group {i+1}: layers {start}-{end} ({n_layers_g} layers), "
                  f"{size_mb:.1f} MB, comm_time={g['comm_time']:.2f}ms")
        if len(mgwfbp["group_details"]) > 10:
            print(f"  ... ({len(mgwfbp['group_details']) - 10} more groups)")

    # Verification: MG-WFBP should be optimal
    no_fusion_time = strats["no_fusion"]["time_ms"]
    full_fusion_time = strats["full_fusion"]["time_ms"]
    mgwfbp_time = strats["mgwfbp_optimal"]["time_ms"]

    eps = 0.01  # Floating point tolerance
    errors = []
    if mgwfbp_time > no_fusion_time + eps:
        errors.append(f"MG-WFBP ({mgwfbp_time:.2f}) > No Fusion ({no_fusion_time:.2f})")
    if mgwfbp_time > full_fusion_time + eps:
        errors.append(f"MG-WFBP ({mgwfbp_time:.2f}) > Full Fusion ({full_fusion_time:.2f})")
    if mgwfbp_time > horovod_time + eps:
        errors.append(f"MG-WFBP ({mgwfbp_time:.2f}) > Horovod ({horovod_time:.2f})")

    if errors:
        print("\nERROR: MG-WFBP is not optimal!")
        for e in errors:
            print(f"  - {e}")
    else:
        print("\nVerification: MG-WFBP <= all other strategies (PASS)")

    # Recommendation
    speedup = horovod_time / mgwfbp_time if mgwfbp_time > 0 else 0
    if speedup > 1.05:
        print(f"\nRecommendation: {speedup:.2f}x speedup over Horovod - WORTH IMPLEMENTING")
    else:
        print(f"\nRecommendation: {speedup:.2f}x - Horovod default is near-optimal")

    return results


def print_summary(all_results, np_ranks):
    """Print summary table for all models."""
    print(f"\n{'='*70}")
    print(f"SUMMARY: All Models (np={np_ranks})")
    print(f"{'='*70}")
    print(f"| {'Model':<10} | {'Layers':>6} | {'Horovod (ms)':>12} | {'MG-WFBP (ms)':>12} | {'Speedup':>7} |")
    print("-" * 70)

    for r in all_results:
        model = r["model"].upper()
        n_layers = r["num_layers"]
        horovod_time = r["strategies"]["horovod_greedy"]["time_ms"]
        mgwfbp_time = r["strategies"]["mgwfbp_optimal"]["time_ms"]
        speedup = horovod_time / mgwfbp_time if mgwfbp_time > 0 else 0
        print(f"| {model:<10} | {n_layers:>6} | {horovod_time:>12.2f} | {mgwfbp_time:>12.2f} | {speedup:>6.2f}x |")

    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description="Compare Horovod tensor fusion strategies")
    parser.add_argument("--np", type=int, required=True, choices=[2, 4, 8, 14, 28],
                        help="Number of ranks")
    parser.add_argument("--model", type=str, choices=["vgg16", "resnet50", "bert"],
                        help="Model to analyze (default: all)")
    parser.add_argument("--output", type=str, help="Save results to JSON file")
    args = parser.parse_args()

    # Load allreduce lookup table
    lookup = load_allreduce_lookup(args.np)
    print(f"Loaded: {lookup}")

    # Determine which models to run
    models = [args.model] if args.model else ["vgg16", "resnet50", "bert"]

    # Analyze each model
    all_results = []
    for model in models:
        try:
            results, model_lookup = analyze_model(model, args.np, lookup)
            results["np_ranks"] = args.np
            print_results(results, model_lookup, args.np)
            all_results.append(results)
        except FileNotFoundError as e:
            print(f"\nSkipping {model}: {e}")

    # Print summary if multiple models
    if len(all_results) > 1:
        print_summary(all_results, args.np)

    # Save results if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
