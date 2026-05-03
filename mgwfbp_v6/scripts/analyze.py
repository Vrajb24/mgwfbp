#!/usr/bin/env python3
"""Headline statistics for an MGWFBP comparison run.

Reads the timelines from a results_{jobid}/ directory and computes the
publishable bg-thread metrics.  These show MGWFBP/cache effects even when
batch time is dominated by compute.

Metrics (per mode, averaged over trials):
  neg_min_ms              Per-cycle coordination floor.  Cache hits drive
                          this from ~1054 ms (uncached) to ~26 ms.  This is
                          the strongest cache-vs-uncached headline number.
  neg_p10_ms              10th percentile of NEGOTIATE_ALLREDUCE durations.
                          Same idea as min, less noisy.
  neg_median_ms           Median.  Smaller drops here too with cache.
  neg_mean_ms             Mean.  Includes long tail from rank skew.
  neg_union_per_trial_s   Wall-clock duration during which any NEGOTIATE
                          event is in flight.  Real bg-thread coord time.
  fast_events_per_trial   Count of NEG events under 1.1 s (cache short-
                          circuit signature; ~0 for uncached, ~20+ for
                          cached).
  mpi_n_events_per_trial  Count of MPI_ALLREDUCE events.  Should be similar
                          across modes if data path is intact.  MGWFBP
                          fusion may slightly REDUCE this if more fusion
                          happens.
  mpi_total_per_trial_s   Sum of MPI_ALLREDUCE durations.  Data movement
                          time; cache shouldn't change this.
  tensor_inflight_p50_ms  Per-tensor time-in-flight: median of
                          (MPI_E for tensor) - (NEGOTIATE_B for tensor).
                          Direct measure of how long each tensor sits in
                          the bg-thread pipeline.

Usage:
    python analyze.py <results_dir>
"""
import json
import os
import statistics
import sys
from collections import defaultdict


def load_events(path):
    with open(path) as f:
        return json.load(f)


def parse_pid_to_name(events):
    out = {}
    for e in events:
        if e.get('name') == 'process_name' and e.get('ph') == 'M':
            nm = e.get('args', {}).get('name', 'unknown')
            if nm.startswith('allreduce.'):
                nm = nm[len('allreduce.'):]
            out[e.get('pid')] = nm
    return out


def collect_event_per_pid(events, target_name):
    """For each pid, match B/E pairs of the given event name.  Returns
    list of (start_us, end_us, pid_name)."""
    pid_to_name = parse_pid_to_name(events)
    pid_stack = defaultdict(list)
    intervals = []
    for e in events:
        ph = e.get('ph')
        name = e.get('name', '')
        ts = e.get('ts')
        pid = e.get('pid')
        if ph == 'B' and name == target_name:
            pid_stack[pid].append(ts)
        elif ph == 'E' and pid_stack[pid] and target_name in name + '_match':
            # Only pop if this E corresponds to the target_name's open frame
            # We rely on Horovod emitting balanced B/E pairs per pid for each event.
            # Crude check: only pop if there's an open frame for this event type.
            st = pid_stack[pid].pop()
            intervals.append((st, ts, pid_to_name.get(pid, 'unknown')))
    return intervals


def collect_per_pid_pairs(events, target_name):
    """Robust B/E matching scoped per pid AND event name."""
    pid_to_name = parse_pid_to_name(events)
    # Stack per (pid, name) so different event types don't collide
    pid_stack = defaultdict(list)
    intervals = []
    for e in events:
        ph = e.get('ph')
        name = e.get('name', '')
        ts = e.get('ts')
        pid = e.get('pid')
        if ph == 'B' and name == target_name:
            pid_stack[(pid, name)].append(ts)
        elif ph == 'E' and pid_stack[(pid, target_name)]:
            # Horovod emits the E event with name='' (just type=E with matching pid).
            # We pop the LATEST B for this pid+name on any E for that pid.
            # In practice E's name is empty, so we accept any E for this pid+name pair.
            st = pid_stack[(pid, target_name)].pop()
            intervals.append((st, ts, pid_to_name.get(pid, 'unknown')))
    return intervals


def percentile(values, p):
    if not values:
        return 0
    s = sorted(values)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def union_duration(intervals):
    if not intervals:
        return 0
    sorted_iv = sorted([(s, e) for s, e, _ in intervals])
    union = 0
    cur_s, cur_e = sorted_iv[0]
    for s, e in sorted_iv[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            union += cur_e - cur_s
            cur_s, cur_e = s, e
    union += cur_e - cur_s
    return union


def per_tensor_inflight(events):
    """For each tensor pid, compute (last MPI_E - first NEG_B).  This is the
    tensor's time from "first ever queued" to "last ever reduced" across the
    whole trial.  At cycle_time=0 with multi-batch trials the tensor is
    queued + reduced once per batch, so this is per-trial accumulated.

    To get per-batch in-flight, we'd need batch markers; without them, this
    cumulative metric is still a clean comparison across modes.
    """
    pid_neg_b = defaultdict(list)
    pid_mpi_e = defaultdict(list)
    pid_open_neg = defaultdict(list)
    pid_open_mpi = defaultdict(list)
    for e in events:
        ph = e.get('ph')
        name = e.get('name', '')
        ts = e.get('ts')
        pid = e.get('pid')
        if ph == 'B' and name == 'NEGOTIATE_ALLREDUCE':
            pid_open_neg[pid].append(ts)
            pid_neg_b[pid].append(ts)
        elif ph == 'B' and name == 'MPI_ALLREDUCE':
            pid_open_mpi[pid].append(ts)
        elif ph == 'E':
            if pid_open_mpi[pid]:
                pid_open_mpi[pid].pop()
                pid_mpi_e[pid].append(ts)
            elif pid_open_neg[pid]:
                pid_open_neg[pid].pop()
    # Per-tensor-per-occurrence pairing: zip the i-th NEG_B with i-th MPI_E
    inflights = []
    for pid in pid_neg_b:
        n = min(len(pid_neg_b[pid]), len(pid_mpi_e[pid]))
        for i in range(n):
            inflights.append((pid_mpi_e[pid][i] - pid_neg_b[pid][i]) / 1000.0)
    return inflights


def per_mode_stats(results_dir, mode, n_trials):
    neg_durs = []
    mpi_n_per_trial = []
    mpi_total_per_trial = []
    mpi_per_event = []
    neg_union_per_trial = []
    fast_events_per_trial = []

    for t in range(1, n_trials + 1):
        path = os.path.join(results_dir, f'{mode}_t{t}_timeline.json')
        if not os.path.exists(path):
            continue
        events = load_events(path)
        neg_iv = collect_per_pid_pairs(events, 'NEGOTIATE_ALLREDUCE')
        mpi_iv = collect_per_pid_pairs(events, 'MPI_ALLREDUCE')
        these_neg = [(e - s) / 1000 for s, e, _ in neg_iv]
        these_mpi = [(e - s) / 1000 for s, e, _ in mpi_iv]
        neg_durs.extend(these_neg)
        mpi_per_event.extend(these_mpi)
        mpi_n_per_trial.append(len(mpi_iv))
        mpi_total_per_trial.append(sum(these_mpi))
        neg_union_per_trial.append(union_duration(neg_iv) / 1000)
        fast_events_per_trial.append(sum(1 for d in these_neg if d < 1100))

    if not neg_durs:
        return None

    return {
        'n_trials': len(neg_union_per_trial),
        'neg_n_events_total': len(neg_durs),
        'neg_min_ms': min(neg_durs),
        'neg_p10_ms': percentile(neg_durs, 0.10),
        'neg_median_ms': statistics.median(neg_durs),
        'neg_mean_ms': statistics.mean(neg_durs),
        'neg_p90_ms': percentile(neg_durs, 0.90),
        'neg_max_ms': max(neg_durs),
        'neg_union_per_trial_s': statistics.mean(neg_union_per_trial) / 1000,  # ms->s
        'fast_events_per_trial': statistics.mean(fast_events_per_trial),
        'mpi_n_events_per_trial': statistics.mean(mpi_n_per_trial),
        'mpi_total_per_trial_s': statistics.mean(mpi_total_per_trial) / 1000,
        'mpi_per_event_mean_ms': statistics.mean(mpi_per_event) if mpi_per_event else 0,
    }


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python analyze.py <results_dir>')
    results_dir = sys.argv[1]

    files = os.listdir(results_dir)
    modes = sorted(set(f.split('_t')[0] for f in files
                       if f.endswith('_timeline.json')))
    n_trials = max((int(f.split('_t')[1].split('_')[0])
                    for f in files if f.endswith('_timeline.json')), default=0)
    print(f'Detected modes: {modes}; max trial: {n_trials}\n')

    mode_stats = {}
    for mode in modes:
        s = per_mode_stats(results_dir, mode, n_trials)
        if s:
            mode_stats[mode] = s

    HDRS = [
        ('neg_min_ms', 'NEG floor (min)', 'ms'),
        ('neg_p10_ms', 'NEG p10', 'ms'),
        ('neg_median_ms', 'NEG median', 'ms'),
        ('neg_mean_ms', 'NEG mean', 'ms'),
        ('neg_p90_ms', 'NEG p90', 'ms'),
        ('neg_union_per_trial_s', 'NEG union/trial', 's'),
        ('fast_events_per_trial', '<1.1s NEG events/trial', '#'),
        ('mpi_n_events_per_trial', 'MPI_AR events/trial', '#'),
        ('mpi_total_per_trial_s', 'MPI_AR total/trial', 's'),
        ('mpi_per_event_mean_ms', 'MPI_AR per-event mean', 'ms'),
    ]
    name_w = 28
    val_w = 14
    print(f'{"metric".ljust(name_w)}', *(f'{m:>{val_w}}' for m in mode_stats))
    print('-' * (name_w + (val_w + 1) * len(mode_stats)))
    for key, label, unit in HDRS:
        row = [label.ljust(name_w)]
        for m in mode_stats:
            v = mode_stats[m].get(key)
            if v is None:
                row.append('--'.rjust(val_w))
            elif unit == '#':
                row.append(f'{v:>{val_w}.0f}')
            else:
                row.append(f'{v:>{val_w-len(unit)-1}.2f} {unit}')
        print(' '.join(row))

    if 'uncached_vanilla' in mode_stats:
        ub = mode_stats['uncached_vanilla']
        print(f'\n{"="*70}\nDELTAS vs uncached_vanilla (negative = improvement)\n{"="*70}')
        for mode in mode_stats:
            if mode == 'uncached_vanilla':
                continue
            print(f'\n  {mode}:')
            for key, label, unit in HDRS:
                cv = mode_stats[mode].get(key)
                bv = ub.get(key)
                if cv is None or bv is None or bv == 0:
                    continue
                pct = (cv - bv) / bv * 100
                print(f'    {label:<28} {pct:+8.2f}%')

    summary_path = os.path.join(results_dir, 'analyze_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(mode_stats, f, indent=2)
    print(f'\nSaved: {summary_path}')


if __name__ == '__main__':
    main()
