"""
Figures for logistic_power full-time-budget experiment (mirrors logsig_fullrun).

Outputs (figures/):
  logpow_trajectory.{png,pdf}    — Instance A, single panel
  logpow_instance_cmp.{png,pdf} — Instance A | B
  logpow_ablation.{png,pdf}     — Instance B: all algorithms + QOPS zoom

T_MAX matches qops_converge_runs/data_paper_style/logistic_power/meta.json.

Usage
-----
    python plot_all.py
    python plot_all.py --only trajectory
    python plot_all.py --with-kscaling   # also logpow_kscaling.*
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_HERE, 'results')
FIGURES_DIR = os.path.join(_HERE, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

_META_JSON = os.path.join(
    _HERE, '..', 'qops_converge_runs', 'data_paper_style',
    'logistic_power', 'meta.json',
)


def _load_t_max() -> float:
    with open(_META_JSON, encoding='utf-8') as f:
        return float(json.load(f)['total_sim_time_per_seed'])


T_MAX = _load_t_max()
N_GRID = 500
T_GRID = np.linspace(0, T_MAX, N_GRID)
K_VALUES = [20, 50, 100, 200]

ENV_TITLE = 'Logistic + Power-concave $h$ ($\\kappa=0.7$, $a=0.1$)'

TRAJ_STYLE = {
    'qops':             ('QOPS (regen. + cap)',          '#1565C0', '-',   2.6),
    'qops_nocap':       ('QOPS (regen. + no cap)',       '#42A5F5', '--',  2.2),
    'qops_fixed':       ('QOPS (fixed + cap)',           '#BF360C', '-',   2.6),
    'qops_fixed_nocap': ('QOPS (fixed + no cap)',        '#FF7043', '--',  2.2),
    'ucb1':             ('UCB1',                         '#C62828', ':',   1.7),
    'thompson':         ('Thompson',                     '#6A1B9A', '--',  1.7),
    'trisection':       ('Trisection',                   '#2E7D32', '-.',  1.7),
    'etc':              ('ETC',                          '#4E342E', ':',   1.7),
    'eps_greedy':       (r'$\epsilon$-Greedy',           '#E65100', ':',   1.7),
    'succ_elim':        ('Succ. Elim.',                  '#37474F', '-.',  1.7),
    'greedy':           ('Greedy Plug-in',               '#00695C', '--',  1.7),
}

TRAJ_ORDER = [
    'qops', 'qops_nocap', 'qops_fixed', 'qops_fixed_nocap',
    'ucb1', 'thompson', 'trisection', 'etc', 'eps_greedy', 'succ_elim', 'greedy',
]

ABL_STYLE = {
    'qops':             ('QOPS (regen. + cap)',          '#1565C0', '-',   2.6),
    'qops_nocap':       ('QOPS (regen. + no cap)',       '#42A5F5', '--',  2.2),
    'qops_fixed':       ('QOPS (fixed + cap)',           '#BF360C', '-',   2.6),
    'qops_fixed_nocap': ('QOPS (fixed + no cap)',        '#FF7043', '--',  2.2),
    'no_monotone':      ('No monotone trunc.',           '#C62828', '--',  1.8),
    'no_pooling':       ('No pooling',                   '#E65100', '-.',  1.8),
    'greedy':           ('Greedy Plug-in',               '#00695C', ':',   1.8),
}

ABL_LEFT_ORDER = [
    'qops', 'qops_nocap', 'qops_fixed', 'qops_fixed_nocap',
    'no_monotone', 'no_pooling',
    'ucb1', 'thompson', 'trisection', 'etc', 'eps_greedy', 'succ_elim', 'greedy',
]


def _abl_left_npz_stem(name):
    if name in ('no_monotone', 'no_pooling'):
        return f'instB_abl_{name}'
    return f'instB_{name}'


def _abl_left_style(name):
    if name in TRAJ_STYLE:
        return TRAJ_STYLE[name]
    return ABL_STYLE[name]


ABL_FILE = {
    'qops':             'instB_qops',
    'qops_nocap':       'instB_qops_nocap',
    'qops_fixed':       'instB_qops_fixed',
    'qops_fixed_nocap': 'instB_qops_fixed_nocap',
    'no_monotone':      'instB_abl_no_monotone',
    'no_pooling':       'instB_abl_no_pooling',
    'greedy':           'instB_greedy',
}

KSCALE_STYLE = {
    'qops':       ('QOPS',               '#1565C0', '-',  2.5),
    'ucb1':       ('UCB1',               '#C62828', '--', 1.8),
    'thompson':   ('Thompson',           '#6A1B9A', '--', 1.8),
    'trisection': ('Trisection',         '#2E7D32', '-.', 1.8),
    'etc':        ('ETC',               '#4E342E', ':',  1.8),
    'eps_greedy': (r'$\epsilon$-Greedy', '#E65100', ':',  1.8),
    'succ_elim':  ('Succ. Elim.',        '#37474F', '-.', 1.8),
    'greedy':     ('Greedy Plug-in',     '#00695C', '--', 1.8),
}

KSCALE_ORDER = ['qops', 'ucb1', 'thompson', 'trisection',
                'etc', 'eps_greedy', 'succ_elim', 'greedy']


def load(name):
    path = os.path.join(RESULTS_DIR, f'{name}.npz')
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {k: d[k] for k in d.files}


def to_grid(all_times, all_regrets):
    n = all_regrets.shape[0]
    out = np.zeros((n, N_GRID))
    for i in range(n):
        out[i] = np.interp(T_GRID, all_times[i], all_regrets[i])
    return out


def plot_band(ax, on_grid, label, color, ls='-', lw=2):
    mean = np.mean(on_grid, axis=0)
    p10 = np.percentile(on_grid, 10, axis=0)
    p90 = np.percentile(on_grid, 90, axis=0)
    ax.plot(T_GRID, mean, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.fill_between(T_GRID, p10, p90, alpha=0.12, color=color)


def _time_formatter():
    def fmt(x, pos):
        if x == 0:
            return '0'
        return f'{int(x / 1000)}k'
    return mticker.FuncFormatter(fmt)


def _apply_time_axis(ax):
    ax.xaxis.set_major_formatter(_time_formatter())
    ax.set_xlabel('Real Time $t$')


def _rc():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 8.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })


def plot_trajectory():
    _rc()
    fig, ax = plt.subplots(figsize=(11, 6))

    for alg in TRAJ_ORDER:
        res = load(f'instA_{alg}')
        if res is None:
            print(f'  [skip] instA_{alg} not found')
            continue
        label, color, ls, lw = TRAJ_STYLE[alg]
        plot_band(ax, to_grid(res['all_times'], res['all_regrets']),
                  label, color, ls, lw)

    _apply_time_axis(ax)
    ax.set_ylabel('Cumulative Regret $R(t)$')
    ax.set_title(f'Regret Trajectories — {ENV_TITLE}, Instance A ($K=50$)')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper left', ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logpow_trajectory')
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=150)
    plt.close()
    print(f'  → {out}.png')


def plot_instance_cmp():
    _rc()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=False)

    panels = [
        ('instA', r'(a) Instance A  ($\kappa=0.7$, well-separated)'),
        ('instB', r'(b) Instance B  (near-critical, $\kappa=0.4$)'),
    ]

    for ax, (prefix, title) in zip(axes, panels):
        for alg in TRAJ_ORDER:
            res = load(f'{prefix}_{alg}')
            if res is None:
                print(f'  [skip] {prefix}_{alg}')
                continue
            label, color, ls, lw = TRAJ_STYLE[alg]
            plot_band(ax, to_grid(res['all_times'], res['all_regrets']),
                      label, color, ls, lw)
        _apply_time_axis(ax)
        ax.set_title(title)
        ax.legend(loc='upper left', ncol=2, fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel('Cumulative Regret $R(t)$')
    fig.suptitle(f'Instance Comparison — {ENV_TITLE} ($K=50$)', fontsize=13)
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logpow_instance_cmp')
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=150)
    plt.close()
    print(f'  → {out}.png')


def plot_ablation():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 9.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })
    fig, (ax_all, ax_mid, ax_qops) = plt.subplots(1, 3, figsize=(23, 6))

    for name in ABL_LEFT_ORDER:
        stem = _abl_left_npz_stem(name)
        res = load(stem)
        if res is None:
            print(f'  [skip] {stem}')
            continue
        label, color, ls, lw = _abl_left_style(name)
        plot_band(ax_all, to_grid(res['all_times'], res['all_regrets']),
                  label, color, ls, lw)

    _apply_time_axis(ax_all)
    ax_all.set_ylabel('Cumulative Regret $R(t)$')
    ax_all.set_title(r'(a) All algorithms — Instance B ($\kappa=0.4$)')
    ax_all.legend(loc='upper left', ncol=2, fontsize=8)
    ax_all.grid(alpha=0.3)

    # Middle panel: QOPS variants + ablation variants (6 curves)
    for variant in ('qops', 'qops_nocap', 'qops_fixed', 'qops_fixed_nocap',
                    'no_monotone', 'no_pooling'):
        stem = ABL_FILE.get(variant, None)
        if stem is None:
            stem = _abl_left_npz_stem(variant)
        res = load(stem)
        if res is None:
            print(f'  [skip] {stem}')
            continue
        label, color, ls, lw = ABL_STYLE[variant]
        plot_band(ax_mid, to_grid(res['all_times'], res['all_regrets']),
                  label, color, ls, lw)

    _apply_time_axis(ax_mid)
    ax_mid.set_ylabel('Cumulative Regret $R(t)$')
    ax_mid.set_title(r'(b) QOPS + Ablations — Instance B')
    ax_mid.legend(loc='upper left', ncol=1, fontsize=9)
    ax_mid.grid(alpha=0.3)

    for variant in ('qops', 'qops_nocap', 'qops_fixed', 'qops_fixed_nocap'):
        res = load(ABL_FILE[variant])
        if res is None:
            continue
        label, color, ls, lw = ABL_STYLE[variant]
        plot_band(ax_qops, to_grid(res['all_times'], res['all_regrets']),
                  label, color, ls, lw)

    _apply_time_axis(ax_qops)
    ax_qops.set_ylabel('Cumulative Regret $R(t)$')
    ax_qops.set_title('(c) QOPS Variants (zoomed)')
    ax_qops.legend(loc='upper left')
    ax_qops.grid(alpha=0.3)

    fig.suptitle(
        f'Ablation Study — {ENV_TITLE}, Instance B ($\\kappa=0.4$, $K=50$)',
        fontsize=13, y=1.01)
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logpow_ablation')
    fig.savefig(out + '.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(out + '.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  → {out}.png')


def plot_kscaling():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 9.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(K_VALUES))
    n_alg = len(KSCALE_ORDER)
    width = 0.8 / n_alg

    for i, alg in enumerate(KSCALE_ORDER):
        label, color, _, _ = KSCALE_STYLE[alg]
        means, lo_errs, hi_errs = [], [], []

        for K in K_VALUES:
            res = load(f'kscale_K{K}_{alg}')
            if res is None:
                means.append(np.nan)
                lo_errs.append(0)
                hi_errs.append(0)
                continue
            on_grid = to_grid(res['all_times'], res['all_regrets'])
            finals = on_grid[:, -1]
            m = float(np.mean(finals))
            p10 = float(np.percentile(finals, 10))
            p90 = float(np.percentile(finals, 90))
            means.append(m)
            lo_errs.append(m - p10)
            hi_errs.append(p90 - m)

        offset = (i - (n_alg - 1) / 2) * width
        x_pos = x + offset
        ax.bar(x_pos, means, width, label=label, color=color, alpha=0.85)

        valid = [j for j, m in enumerate(means) if not np.isnan(m)]
        if valid:
            ax.errorbar(
                x_pos[valid],
                [means[j] for j in valid],
                yerr=[[lo_errs[j] for j in valid], [hi_errs[j] for j in valid]],
                fmt='none', color='black', capsize=2, linewidth=0.8,
            )

    ax.set_yscale('log')
    ax.set_xlabel('Number of Candidate Thresholds ($K$)')
    ax.set_ylabel(f'Mean Cumulative Regret at $T={T_MAX // 1000}$k (log scale)')
    ax.set_title(f'$K$-Scaling — {ENV_TITLE}')
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in K_VALUES])
    ax.legend(ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=0.3, which='both')
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logpow_kscaling')
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=150)
    plt.close()
    print(f'  → {out}.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Generate logistic_power experiment figures.')
    p.add_argument('--only',
                   choices=['trajectory', 'instance_cmp', 'ablation', 'kscaling'],
                   default=None)
    p.add_argument('--with-kscaling', action='store_true',
                   help='When not using --only, also emit the K-scaling figure')
    args = p.parse_args()

    if args.only:
        figs = [args.only]
    else:
        figs = ['trajectory', 'instance_cmp', 'ablation']
        if args.with_kscaling:
            figs.append('kscaling')

    print(f'\nFigures → {FIGURES_DIR}\n')
    if 'trajectory' in figs:
        plot_trajectory()
    if 'instance_cmp' in figs:
        plot_instance_cmp()
    if 'ablation' in figs:
        plot_ablation()
    if 'kscaling' in figs:
        plot_kscaling()
    print('\nDone.')
