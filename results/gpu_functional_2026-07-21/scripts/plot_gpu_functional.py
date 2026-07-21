#!/usr/bin/env python3
"""Figures for the GPU functional port test (2026-07-21, 2x RTX PRO 2000, np=2).

Reads ../data/*.csv (extracted from the run logs + timeline analysis).
Style matches the thesis figure set: baseline #e41a1c circle, grouped #ff7f00
square, bypass #377eb8 triangle; serif; units on axes; no analysis text in plots.
Single-run functional test: batch-time figure shows per-batch distributions,
not trial means — stated in the captions/README.
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
FIG = os.path.join(HERE, '..', 'figures')
MODES = ['vanilla', 'mgwfbp', 'bypass']
C = {'vanilla': '#e41a1c', 'mgwfbp': '#ff7f00', 'bypass': '#377eb8'}
L = {'vanilla': 'baseline', 'mgwfbp': 'grouped', 'bypass': 'bypass'}

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10, 'axes.titlesize': 10.5,
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
})


def batches(mode):
    rows = list(csv.DictReader(open(f'{DATA}/{mode}_batches.csv')))
    return rows


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'{FIG}/{name}.png')
    fig.savefig(f'{FIG}/{name}.pdf')
    plt.close(fig)
    print('wrote', name)


# 1. per-batch time distributions (measured batches only)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for i, m in enumerate(MODES):
    v = [float(r['time_ms']) for r in batches(m) if r['warmup'] == 'False']
    bp = ax.boxplot([v], positions=[i], widths=0.6, patch_artist=True,
                    medianprops=dict(color='black', lw=1.2),
                    flierprops=dict(markersize=3))
    bp['boxes'][0].set_facecolor(C[m])
    bp['boxes'][0].set_alpha(0.75)
    mean = sum(v) / len(v)
    ax.text(i, max(v) + 0.35, f'{mean:.1f}', ha='center', fontsize=9)
ax.set_xticks(range(3))
ax.set_xticklabels([L[m] for m in MODES])
ax.set_ylabel('per-batch time (ms)')
ax.set_title('ResNet-50, 2 GPUs, batch 32/rank: 20 measured batches')
save(fig, 'gpu_batch_time')

# 2. negotiation elimination (steady-state, native timeline)
tl = {r['mode']: r for r in csv.DictReader(open(f'{DATA}/timeline_steadystate.csv'))}
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
for ax, key, ylab, scale in [(axes[0], 'neg_n', 'NEGOTIATE_ALLREDUCE events', 1),
                             (axes[1], 'neg_mean_us', 'mean span per tensor (ms)', 1e-3)]:
    for i, m in enumerate(MODES):
        v = float(tl[m][key]) * scale
        ax.bar(i, v, color=C[m], alpha=0.85)
        ax.text(i, v + ax.get_ylim()[1] * 0.001, f'{v:.0f}' if v >= 1 else '0',
                ha='center', va='bottom', fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels([L[m] for m in MODES], fontsize=8)
    ax.set_ylabel(ylab)
fig.suptitle('negotiation in steady state (2nd half of run, native timeline)', fontsize=10.5)
save(fig, 'gpu_negotiate_elimination')

# 3. NCCL allreduce sub-op mean
fig, ax = plt.subplots(figsize=(4.2, 3.2))
for i, m in enumerate(MODES):
    v = float(tl[m]['nccl_mean_us']) / 1e3
    ax.bar(i, v, color=C[m], alpha=0.85)
    ax.text(i, v + 0.05, f'{v:.2f}', ha='center', fontsize=9)
ax.set_xticks(range(3))
ax.set_xticklabels([L[m] for m in MODES])
ax.set_ylabel('NCCL_ALLREDUCE mean (ms)')
ax.set_title('data collective sub-operation, steady state')
save(fig, 'gpu_nccl_subop')

# 4. loss agreement / divergence
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
van = {int(r['batch']): float(r['loss']) for r in batches('vanilla')}
for m in MODES:
    rows = batches(m)
    axes[0].plot([int(r['batch']) for r in rows], [float(r['loss']) for r in rows],
                 color=C[m], lw=1.6, label=L[m], alpha=0.85)
for m in ['mgwfbp', 'bypass']:
    rows = batches(m)
    xs = [int(r['batch']) for r in rows]
    ds = [abs(float(r['loss']) - van[int(r['batch'])]) for r in rows]
    axes[1].semilogy([x for x, d in zip(xs, ds) if d > 0],
                     [d for d in ds if d > 0],
                     color=C[m], lw=1.6, label=f'|{L[m]} − baseline|')
axes[0].set_xlabel('batch')
axes[0].set_ylabel('training loss')
axes[0].legend(fontsize=8)
axes[1].set_xlabel('batch')
axes[1].set_ylabel('|loss difference|')
axes[1].legend(fontsize=8)
fig.suptitle('loss agreement: identical at batch 1, then reduction-order nondeterminism',
             fontsize=10.5)
save(fig, 'gpu_loss_agreement')
