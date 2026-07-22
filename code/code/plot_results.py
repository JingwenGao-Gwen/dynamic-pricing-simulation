"""Plotting script for QOPS benchmark results.

Reads .npz files from results/ and produces publication-quality figures.
8 algorithms: QOPS, UCB1, Thompson, Trisection, ETC, Epsilon-Greedy,
              Successive Elimination, Greedy Plug-in.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from common.environment import Environment

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'figures')

# Consistent styling for all algorithms
ALG_STYLE = {
    'qops':       ('QOPS',                '#2196F3', '-',  2.5),
    'ucb1':       ('UCB1',                '#F44336', '--', 1.8),
    'thompson':   ('Thompson',            '#9C27B0', '--', 1.8),
    'trisection': ('Trisection',          '#4CAF50', '-.', 1.8),
    'etc':        ('ETC',                 '#795548', ':',  1.8),
    'eps_greedy': (r'$\epsilon$-Greedy',  '#FF9800', ':',  1.8),
    'succ_elim':  ('Succ. Elim.',         '#607D8B', '-.', 1.8),
    'greedy':     ('Greedy Plug-in',      '#009688', '--', 1.8),
}

# Algorithm groups
ALL_BANDITS = ['qops', 'ucb1', 'thompson', 'trisection',
               'etc', 'eps_greedy', 'succ_elim', 'greedy']
K_SCALING_ALGS = ['qops', 'ucb1', 'thompson', 'trisection',
                  'etc', 'eps_greedy', 'succ_elim']
ABLATION_ALGS = [
    ('qops',        'QOPS (full)',        '#2196F3', '-'),
    ('no_monotone', 'No monotone trunc.', '#F44336', '--'),
    ('no_pooling',  'No pooling',         '#FF9800', '-.'),
    ('greedy',      'Greedy plug-in',     '#009688', ':'),
]


def load_result(name):
    path = os.path.join(RESULTS_DIR, f'{name}.npz')
    if not os.path.exists(path):
        return None
    data = np.load(path)
    return {k: data[k] for k in data.files}


def setup_plot():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 9.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'figure.figsize': (8, 5), 'lines.linewidth': 2,
    })


def plot_with_bands(ax, x, all_y, label, color, ls='-', lw=2):
    mean = np.mean(all_y, axis=0)
    p10 = np.percentile(all_y, 10, axis=0)
    p90 = np.percentile(all_y, 90, axis=0)
    ax.plot(x, mean, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.fill_between(x, p10, p90, alpha=0.1, color=color)


# ============================================================
# Figure 1: K-Scaling
# ============================================================
def plot_figure1():
    setup_plot()
    K_values = [20, 50, 100, 200]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(K_values))
    n_alg = len(K_SCALING_ALGS)
    width = 0.8 / n_alg

    for i, alg in enumerate(K_SCALING_ALGS):
        label, color, _, _ = ALG_STYLE[alg]
        vals = []
        for K in K_values:
            res = load_result(f'fig1_{alg}_K{K}')
            vals.append(np.mean(res['all_regrets'][:, -1]) if res else 0)
        offset = (i - (n_alg - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.85)

    ax.set_xlabel('Number of Candidate Thresholds ($K$)')
    ax.set_ylabel('Mean Final Cumulative Regret')
    ax.set_xticks(x)
    ax.set_xticklabels(K_values)
    ax.legend(ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=0.3)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig1_k_scaling.pdf'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig1_k_scaling.png'), dpi=150)
    plt.close()
    print("  Saved fig1_k_scaling.pdf")


# ============================================================
# Figure 2: Regret Trajectories
# ============================================================
def plot_figure2():
    setup_plot()
    fig, ax = plt.subplots(figsize=(10, 6))

    for alg in ALL_BANDITS:
        res = load_result(f'fig2_{alg}')
        if res is None:
            continue
        label, color, ls, lw = ALG_STYLE[alg]
        cycles = np.arange(1, len(res['mean_regret']) + 1)
        plot_with_bands(ax, cycles, res['all_regrets'], label, color, ls, lw)

    ax.set_xlabel('Cycle Number')
    ax.set_ylabel('Cumulative Regret')
    ax.legend(loc='upper left', ncol=2)
    ax.grid(alpha=0.3)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig2_regret_trajectories.pdf'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig2_regret_trajectories.png'), dpi=150)
    plt.close()
    print("  Saved fig2_regret_trajectories.pdf")


# ============================================================
# Figure 3: Family A vs Family B
# ============================================================
def plot_figure3():
    setup_plot()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)

    for ax, (family, title) in zip(axes, [
        ('A', 'Family A (Well-Separated Gap)'),
        ('B', 'Family B (Near-Critical Gap)')
    ]):
        for alg in ALL_BANDITS:
            res = load_result(f'fig3_{family}_{alg}')
            if res is None:
                continue
            label, color, ls, lw = ALG_STYLE[alg]
            cycles = np.arange(1, len(res['mean_regret']) + 1)
            plot_with_bands(ax, cycles, res['all_regrets'], label, color, ls, lw)

        ax.set_xlabel('Cycle Number')
        ax.set_title(title)
        ax.legend(loc='upper left', ncol=2, fontsize=8.5)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel('Cumulative Regret')
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig3_instance_comparison.pdf'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig3_instance_comparison.png'), dpi=150)
    plt.close()
    print("  Saved fig3_instance_comparison.pdf")


# ============================================================
# Figure 4: Ablation Study
# ============================================================
def plot_figure4():
    setup_plot()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for name, label, color, ls in ABLATION_ALGS:
        res = load_result(f'fig4_{name}')
        if res is None:
            continue
        cycles = np.arange(1, len(res['mean_regret']) + 1)
        plot_with_bands(ax, cycles, res['all_regrets'], label, color, ls)

    ax.set_xlabel('Cycle Number')
    ax.set_ylabel('Cumulative Regret')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'fig4_ablation.pdf'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig4_ablation.png'), dpi=150)
    plt.close()
    print("  Saved fig4_ablation.pdf")


# ============================================================
# Figure 5: Multi-Server Scaling
# ============================================================
def plot_figure5():
    setup_plot()
    S_values = [1, 2, 5]
    fig, axes = plt.subplots(1, len(S_values), figsize=(17, 5), sharey=True)

    for ax, S in zip(axes, S_values):
        for alg in ALL_BANDITS:
            res = load_result(f'fig5_S{S}_{alg}')
            if res is None:
                continue
            label, color, ls, lw = ALG_STYLE[alg]
            cycles = np.arange(1, len(res['mean_regret']) + 1)
            plot_with_bands(ax, cycles, res['all_regrets'], label, color, ls, lw)

        env = Environment.family_C(num_servers=S, K=50, total_service_rate=3.0)
        ax.set_xlabel('Cycle Number')
        ax.set_title(f'$S={S}$, $\\mu={env.mu:.2f}$')
        ax.legend(loc='upper left', ncol=2, fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel('Cumulative Regret')
    fig.suptitle('Multi-Server Scaling ($S \\cdot \\mu = 3$, $K=50$)', fontsize=14)
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig5_multiserver.pdf'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig5_multiserver.png'), dpi=150)
    plt.close()
    print("  Saved fig5_multiserver.pdf")


# ============================================================
# Revenue Landscape
# ============================================================
def plot_revenue_landscape():
    setup_plot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    families = [
        ('Family A (Standard)', Environment.family_A(K=50)),
        ('Family B (Near-Critical)', Environment.family_B(K=50)),
    ]
    for ax, (title, env) in zip(axes, families):
        taus = np.arange(env.K)
        ax.plot(taus, env.real_values, 'b-', linewidth=2)
        ax.axvline(env.best_arm, color='r', linestyle='--', alpha=0.7,
                   label=f'$\\tau^*={env.best_arm}$')
        ax.set_xlabel('Threshold ($\\tau$)')
        ax.set_ylabel('Revenue Rate $R_\\tau$')
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, 'revenue_landscape.pdf'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'revenue_landscape.png'), dpi=150)
    plt.close()
    print("  Saved revenue_landscape.pdf")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--figure', type=int, default=0)
    args = parser.parse_args()

    print("Generating figures...")
    fns = {1: plot_figure1, 2: plot_figure2, 3: plot_figure3,
           4: plot_figure4, 5: plot_figure5, 6: plot_revenue_landscape}

    if args.figure == 0:
        plot_revenue_landscape()
        for f in [plot_figure1, plot_figure2, plot_figure3,
                  plot_figure4, plot_figure5]:
            f()
    elif args.figure in fns:
        fns[args.figure]()
    print(f"\nFigures saved to: {FIGURES_DIR}")
