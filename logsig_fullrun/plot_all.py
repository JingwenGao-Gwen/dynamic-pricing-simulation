"""
Generate all 4 figures for the logistic_sigmoid full-time-budget experiment.

Figures produced
----------------
1. logsig_trajectory.png    — all algorithms on Instance A, single panel, real-time x-axis
2. logsig_instance_cmp.png  — Instance A vs B side-by-side, single panel each
3. logsig_ablation.png      — (a) all algorithms; (b) zoomed: 4 QOPS + No trunc. + No pooling; (c) 4 QOPS only
4. logsig_kscaling.png      — final regret at T_MAX vs K (bar chart, log scale)

Key design
----------
All trajectories are interpolated onto a common time grid [0, T_MAX] with
N_GRID = 500 points before computing mean / percentile bands.  This makes the
real-time comparison fully fair regardless of each algorithm's cycle length.

Usage
-----
    python plot_all.py                      # regenerate all figures
    python plot_all.py --only trajectory    # only one figure
"""

import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

_HERE       = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_HERE, 'results')
FIGURES_DIR = os.path.join(_HERE, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

T_MAX    = 200_000
N_GRID   = 500
T_GRID   = np.linspace(0, T_MAX, N_GRID)
K_VALUES = [20, 50, 100, 200]

# ── colour / style palette ────────────────────────────────────────────────────

TRAJ_STYLE = {
    # (label, colour, linestyle, linewidth)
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
    'no_monotone':      ('No truncation',                '#C62828', '--',  1.8),
    'no_pooling':       ('No pooling',                   '#E65100', '-.',  1.8),
    'greedy':           ('Greedy Plug-in',               '#00695C', ':',   1.8),
}

# Left ablation panel: everything on Instance B in one axes (incl. bandit baselines).
ABL_LEFT_ORDER = [
    'qops', 'qops_nocap', 'qops_fixed', 'qops_fixed_nocap',
    'no_monotone', 'no_pooling',
    'ucb1', 'thompson', 'trisection', 'etc', 'eps_greedy', 'succ_elim', 'greedy',
]

# Middle ablation panel: four QOPS + structural ablations (zoomed).
ABL_MID_ORDER = [
    'qops', 'qops_nocap', 'qops_fixed', 'qops_fixed_nocap',
    'no_monotone', 'no_pooling',
]

# Right ablation panel: four QOPS configurations only (original zoom).
ABL_QOPS_ONLY_ORDER = [
    'qops', 'qops_nocap', 'qops_fixed', 'qops_fixed_nocap',
]


def _abl_left_npz_stem(name):
    """NPZ base name under results/ for left ablation panel (Instance B)."""
    if name in ('no_monotone', 'no_pooling'):
        return f'instB_abl_{name}'
    return f'instB_{name}'


def _abl_left_style(name):
    if name in TRAJ_STYLE:
        return TRAJ_STYLE[name]
    return ABL_STYLE[name]


# File names that hold ablation data (some reuse instB trajectory results)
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


# ── data helpers ──────────────────────────────────────────────────────────────

def load(name):
    path = os.path.join(RESULTS_DIR, f'{name}.npz')
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {k: d[k] for k in d.files}


def to_grid(all_times, all_regrets):
    """Interpolate per-seed regret trajectories onto T_GRID.

    np.interp fills left of range with regrets[0] (≈0 at t=0) and
    right of range with regrets[-1] (last observed value), both correct
    since regret is non-decreasing.
    """
    n   = all_regrets.shape[0]
    out = np.zeros((n, N_GRID))
    for i in range(n):
        out[i] = np.interp(T_GRID, all_times[i], all_regrets[i])
    return out


def plot_band(ax, on_grid, label, color, ls='-', lw=2):
    mean = np.mean(on_grid, axis=0)
    p10  = np.percentile(on_grid, 10, axis=0)
    p90  = np.percentile(on_grid, 90, axis=0)
    ax.plot(T_GRID, mean, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.fill_between(T_GRID, p10, p90, alpha=0.12, color=color)


def _time_formatter():
    """Tick formatter: 0 → '0', 50000 → '50k', 200000 → '200k'."""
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


# ── Figure 1: Trajectory (Instance A) ────────────────────────────────────────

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
    ax.set_title(r'Regret Trajectories — Logistic$+$Sigmoid, '
                 r'Instance A ($\Delta=1.0$, $K=50$)')
    ax.legend(loc='upper left', ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logsig_trajectory')
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=150)
    plt.close()
    print(f'  → {out}.png')


# ── Figure 2: Instance Comparison ────────────────────────────────────────────

def plot_instance_cmp():
    _rc()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=False)

    panels = [
        ('instA', r'(a) Instance A  (well-separated, $\Delta=1.0$)'),
        ('instB', r'(b) Instance B  (near-critical, $\Delta=0.5$)'),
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
    fig.suptitle(r'Instance Comparison — Logistic$+$Sigmoid Demand ($K=50$)',
                 fontsize=13)
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logsig_instance_cmp')
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=150)
    plt.close()
    print(f'  → {out}.png')


# ── Figure 3: Ablation ────────────────────────────────────────────────────────

def plot_ablation():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 9.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })
    fig, (ax_all, ax_mid, ax_4q) = plt.subplots(1, 3, figsize=(24, 6))

    # (a) Left: QOPS + structural ablations + all trajectory baselines (Instance B)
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
    ax_all.set_title(r'(a) All algorithms — Instance B ($\Delta=0.5$)')
    ax_all.legend(loc='upper left', ncol=2, fontsize=7.5)
    ax_all.grid(alpha=0.3)

    # (b) Middle: 4 QOPS + No truncation + No pooling (zoomed)
    for variant in ABL_MID_ORDER:
        res = load(ABL_FILE[variant])
        if res is None:
            print(f'  [skip] {ABL_FILE[variant]}')
            continue
        label, color, ls, lw = ABL_STYLE[variant]
        plot_band(ax_mid, to_grid(res['all_times'], res['all_regrets']),
                  label, color, ls, lw)

    _apply_time_axis(ax_mid)
    ax_mid.set_ylabel('Cumulative Regret $R(t)$')
    ax_mid.set_title(
        r'(b) Zoomed: QOPS + No truncation + No pooling',
    )
    ax_mid.legend(loc='upper left', ncol=2, fontsize=8.5)
    ax_mid.grid(alpha=0.3)

    # (c) Right: four QOPS configurations only (original ablation zoom)
    for variant in ABL_QOPS_ONLY_ORDER:
        res = load(ABL_FILE[variant])
        if res is None:
            print(f'  [skip] {ABL_FILE[variant]}')
            continue
        label, color, ls, lw = ABL_STYLE[variant]
        plot_band(ax_4q, to_grid(res['all_times'], res['all_regrets']),
                  label, color, ls, lw)

    _apply_time_axis(ax_4q)
    ax_4q.set_ylabel('Cumulative Regret $R(t)$')
    ax_4q.set_title(r'(c) Zoomed: four QOPS configurations only')
    ax_4q.legend(loc='upper left', fontsize=9)
    ax_4q.grid(alpha=0.3)

    fig.suptitle(
        r'Ablation Study — Logistic$+$Sigmoid, Instance B ($\Delta=0.5$, $K=50$)',
        fontsize=13, y=1.01)
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logsig_ablation')
    fig.savefig(out + '.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(out + '.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  → {out}.png')


# ── Figure 4: K-Scaling ───────────────────────────────────────────────────────

def plot_kscaling():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 9.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x     = np.arange(len(K_VALUES))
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
            # Final regret = value at T_MAX on the common time grid
            on_grid = to_grid(res['all_times'], res['all_regrets'])
            finals  = on_grid[:, -1]
            m   = float(np.mean(finals))
            p10 = float(np.percentile(finals, 10))
            p90 = float(np.percentile(finals, 90))
            means.append(m)
            lo_errs.append(m - p10)
            hi_errs.append(p90 - m)

        offset = (i - (n_alg - 1) / 2) * width
        x_pos  = x + offset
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
    ax.set_ylabel(f'Mean Cumulative Regret at $T={T_MAX//1000}$k (log scale)')
    ax.set_title(r'$K$-Scaling — Logistic$+$Sigmoid Demand')
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in K_VALUES])
    ax.legend(ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=0.3, which='both')
    fig.tight_layout()

    out = os.path.join(FIGURES_DIR, 'logsig_kscaling')
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=150)
    plt.close()
    print(f'  → {out}.png')


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Generate all experiment figures.')
    p.add_argument('--only',
                   choices=['trajectory', 'instance_cmp', 'ablation', 'kscaling'],
                   default=None, help='Generate only this figure')
    args = p.parse_args()

    figs = [args.only] if args.only else \
           ['trajectory', 'instance_cmp', 'ablation', 'kscaling']

    print(f'\nFigures → {FIGURES_DIR}\n')
    if 'trajectory'   in figs: plot_trajectory()
    if 'instance_cmp' in figs: plot_instance_cmp()
    if 'ablation'     in figs: plot_ablation()
    if 'kscaling'     in figs: plot_kscaling()
    print('\nDone.')
