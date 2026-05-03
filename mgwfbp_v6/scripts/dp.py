"""Overlap-aware MGWFBP DP solver.

This is the v5 forward DP from ~/calculate_v5.py:strategy_mgwfbp_optimal,
extracted here so the deploy is self-contained.

Recurrence (see Sun et al., MGWFBP):
  ready[i]   = sum of backward_time_ms for layers 0..i (when layer i's
               gradient becomes ready for allreduce)
  dp[i]      = minimum comm_end time after layers 0..i-1 have all been
               communicated
  dp[0]      = 0
  For a candidate group [i, j]:
      comm_start = max(ready[j], dp[i])      # can't start before tensor
                                              # j is ready AND prior comm done
      comm_end   = comm_start + lookup.get_time(group_size(i, j))
      dp[j+1]    = min over i of comm_end

Returns groups that minimize the *iteration end time* — i.e., when the LAST
group's allreduce finishes — rather than total comm time.  This is the
critical-path metric MGWFBP cares about.

Time: O(n^2), Space: O(n).
"""


def run_dp(layers, lookup):
    """Compute optimal MGWFBP grouping.

    Args:
        layers:  list of dicts with keys 'size_bytes' and 'backward_time_ms'.
                 Order MUST be reverse-topological (= the order Horovod's
                 gradient hooks fire during backward).
        lookup:  any object with .get_time(size_bytes) -> ms.

    Returns:
        (predicted_iteration_end_ms, groups, group_details)
        where:
          groups: list of lists of layer indices (e.g. [[0,1,2], [3,4], [5]])
          group_details: list of dicts with size, comm_time, backward_time
    """
    n = len(layers)
    if n == 0:
        return 0.0, [], []

    # ready[i] = time at which layer i's gradient is available
    ready = [0.0] * n
    ready[0] = layers[0]['backward_time_ms']
    for i in range(1, n):
        ready[i] = ready[i - 1] + layers[i]['backward_time_ms']

    # Prefix sums for fast group-size lookup
    prefix_size = [0] * (n + 1)
    for i in range(n):
        prefix_size[i + 1] = prefix_size[i] + layers[i]['size_bytes']

    INF = float('inf')
    dp = [INF] * (n + 1)
    dp[0] = 0.0
    prev = [-1] * (n + 1)

    for j in range(n):
        for i in range(j + 1):
            g_size = prefix_size[j + 1] - prefix_size[i]
            comm_start = max(ready[j], dp[i])
            comm_end = comm_start + lookup.get_time(g_size)
            if comm_end < dp[j + 1]:
                dp[j + 1] = comm_end
                prev[j + 1] = i

    # Reconstruct groups
    groups = []
    j = n
    while j > 0:
        i = prev[j]
        groups.append(list(range(i, j)))
        j = i
    groups.reverse()

    # Build group details for the orchestrator's config-emission stage
    group_details = []
    for g in groups:
        g_size = sum(layers[k]['size_bytes'] for k in g)
        g_comm = lookup.get_time(g_size)
        g_bwd = sum(layers[k]['backward_time_ms'] for k in g)
        group_details.append({
            'layers': g,
            'size_bytes': g_size,
            'comm_time_ms': g_comm,
            'backward_time_ms': g_bwd,
        })

    return dp[n], groups, group_details
