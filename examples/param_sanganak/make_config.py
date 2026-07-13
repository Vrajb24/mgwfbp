#!/usr/bin/env python
"""Minimal MG-WFBP config generator (quick start).

Walks the model's gradient tensors in reverse parameter order (an approximation
of backward completion order) and greedily packs them into groups up to
--group-mb per group. Emits the JSON schema the C++ loader expects:
`num_groups`, `tensor_to_group` (bare tensor name -> group id) and `groups`.

This produces a REASONABLE grouping, not an optimal one. The thesis pipeline
derives optimal groups from a per-layer backward-time profile + measured
allreduce costs with a forward-DP solver — use that for real experiments.

    python make_config.py --model simple --group-mb 16 --out mgwfbp_config_simple.json
"""
import argparse
import json

from train_simple import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='simple')
    p.add_argument('--group-mb', type=float, default=16.0,
                   help='max group size in MB (fusion buffer stays under 64 MB)')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    model = build_model(args.model)
    # reverse parameter order ~ backward completion order (output layers first)
    params = [(name, p.numel() * p.element_size())
              for name, p in model.named_parameters() if p.requires_grad][::-1]

    limit = int(args.group_mb * 1e6)
    groups, cur, cur_bytes = [], [], 0
    for name, size in params:
        if cur and cur_bytes + size > limit:
            groups.append(cur)
            cur, cur_bytes = [], 0
        cur.append((name, size))
        cur_bytes += size
    if cur:
        groups.append(cur)

    cfg = {
        'model': args.model,
        'num_groups': len(groups),
        'total_tensors': len(params),
        'total_size_bytes': sum(s for _, s in params),
        'groups': [
            {
                'group_id': gid,
                'tensor_names': [n for n, _ in g],
                'num_tensors': len(g),
                'total_size_bytes': sum(s for _, s in g),
            }
            for gid, g in enumerate(groups)
        ],
        'tensor_to_group': {n: gid for gid, g in enumerate(groups) for n, _ in g},
        'metadata': {'generator': 'make_config.py (greedy size-packed, reverse order)'},
    }

    out = args.out or f'mgwfbp_config_{args.model}.json'
    with open(out, 'w') as f:
        json.dump(cfg, f, indent=1)
    print(f'{out}: {len(params)} tensors -> {len(groups)} groups '
          f'({cfg["total_size_bytes"] / 1e6:.1f} MB total)')


if __name__ == '__main__':
    main()
