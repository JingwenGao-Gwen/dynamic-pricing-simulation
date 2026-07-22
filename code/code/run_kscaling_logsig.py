"""
K-scaling experiment for the Logistic+Sigmoid environment (Case D, Cell 0).

Logistic utility with Sigmoid interaction term:
  λ(p,q) = Λ · P(U > p + h_lin·q + Δ·σ((q−q₀)/s_σ)),  U ~ Logistic(μ_U, s_U)

Naming convention:  logsig  =  Logistic utility + Sigmoid h-function
(Other logistic variants: logistic_power, logistic_step, etc.)

Saved outputs (in results/)
---------------------------
  logsig_kscaling_{alg}_K{K}.npz       – all_regrets, all_times, all_arms, …
  logsig_kscaling_{alg}_K{K}_info.json – env + run metadata

Saved figure (in figures/)
--------------------------
  logsig_kscaling.png / .pdf
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.logistic_env import LogisticSigmoidEnvironment
from qops.run             import run_qops_multi
from ucb1.run             import run_ucb1_multi
from thompson.run         import run_thompson_multi
from trisection.run       import run_trisection_multi
from etc.run              import run_etc_multi
from epsilon_greedy.run   import run_epsilon_greedy_multi
from successive_elim.run  import run_successive_elim_multi
from greedy.run           import run_greedy_multi

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'figures')

# ── consistent styling ──────────────────────────────────────────────────────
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

ALL_ALGS = ['qops', 'ucb1', 'thompson', 'trisection',
            'etc', 'eps_greedy', 'succ_elim', 'greedy']


# ── helpers ─────────────────────────────────────────────────────────────────

def save_result(name, result, info=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    npz_path = os.path.join(RESULTS_DIR, f'{name}.npz')
    save_dict = {
        'mean_regret': result['mean_regret'],
        'mean_time':   result['mean_time'],
        'all_regrets': result['all_regrets'],
        'all_times':   result['all_times'],
    }
    if 'all_arms' in result:
        save_dict['all_arms'] = result['all_arms']
    np.savez_compressed(npz_path, **save_dict)

    if info is not None:
        json_path = os.path.join(RESULTS_DIR, f'{name}_info.json')
        with open(json_path, 'w') as f:
            json.dump(info, f, indent=2)

    print(f"    saved → {npz_path}")


def make_runners(env, num_cycles, num_paths, seed):
    """Return dict of {alg_name: callable} for the given environment."""
    return {
        'qops':       lambda: run_qops_multi(env, num_cycles, num_paths, seed),
        'ucb1':       lambda: run_ucb1_multi(env, num_cycles, num_paths, 0.5, seed),
        'thompson':   lambda: run_thompson_multi(env, num_cycles, num_paths, seed),
        'trisection': lambda: run_trisection_multi(env, num_cycles, num_paths,
                                                    seed=seed),
        'etc':        lambda: run_etc_multi(env, num_cycles, num_paths,
                                            seed=seed),
        'eps_greedy': lambda: run_epsilon_greedy_multi(env, num_cycles,
                                                        num_paths, seed=seed),
        'succ_elim':  lambda: run_successive_elim_multi(env, num_cycles,
                                                         num_paths, seed=seed),
        'greedy':     lambda: run_greedy_multi(env, num_cycles, num_paths, seed),
    }


# ── main experiment ─────────────────────────────────────────────────────────

def run_kscaling(K_values=(20, 50, 100, 200),
                 num_paths=30,
                 num_cycles_base=300,
                 seed=42):
    """
    For each K, create a LogisticSigmoidEnvironment and run all 8 algorithms.
    Results saved to results/logistic_fig1_*.
    """
    print("=" * 60)
    print("  Logistic + Sigmoid  –  K-Scaling Experiment")
    print("=" * 60)

    for K in K_values:
        num_cycles = max(num_cycles_base, 2 * K)
        env = LogisticSigmoidEnvironment.logistic_sigmoid(K=K)

        base_info = {
            'label':          f'Logistic+Sigmoid, K={K}',
            'Lambda':         env.Lambda,
            'p_l':            env.pc,
            'p_h':            env.pc_h,
            'mu_server':      env.mu,
            'muU':            env.muU,
            'sU':             env.sU,
            'h_lin':          env.h_lin,
            'Delta':          env.Delta,
            'q0':             env.q0,
            's_sig':          env.s_sig,
            'K':              K,
            'best_arm':       int(env.best_arm),
            'best_arm_value': float(env.best_arm_value),
            'num_cycles':     num_cycles,
            'num_paths':      num_paths,
            'seed':           seed,
        }

        print(f"\n  K={K}  num_cycles={num_cycles}  "
              f"best_arm={env.best_arm}  R*={env.best_arm_value:.4f}")

        runners = make_runners(env, num_cycles, num_paths, seed)

        for alg in ALL_ALGS:
            t0  = time.time()
            res = runners[alg]()
            dt  = time.time() - t0
            final = res['mean_regret'][-1]
            print(f"    {alg:<12s}  mean_final_regret={final:8.3f}  ({dt:.1f}s)")
            save_result(f'logsig_kscaling_{alg}_K{K}', res, base_info)

    print("\n  All results saved.")


# ── plotting ─────────────────────────────────────────────────────────────────

def _load_final_regret(alg, K):
    """Return (mean, p10, p90) of final cumulative regret, or None if missing."""
    path = os.path.join(RESULTS_DIR, f'logsig_kscaling_{alg}_K{K}.npz')
    if not os.path.exists(path):
        return None
    data = np.load(path)
    finals = data['all_regrets'][:, -1]
    return float(np.mean(finals)), float(np.percentile(finals, 10)), float(np.percentile(finals, 90))


def plot_kscaling(K_values=(20, 50, 100, 200), alg_names=None):
    """
    Single log-scale bar chart of mean final cumulative regret vs K.
    Log scale is required: QOPS (~500) is ~60x smaller than baselines (~30 000).
    """
    if alg_names is None:
        alg_names = ALL_ALGS

    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 9.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x     = np.arange(len(K_values))
    n_alg = len(alg_names)
    width = 0.8 / n_alg

    for i, alg in enumerate(alg_names):
        label, color, _, _ = ALG_STYLE[alg]
        means, lo_errs, hi_errs = [], [], []
        for K in K_values:
            result = _load_final_regret(alg, K)
            if result is None:
                means.append(np.nan); lo_errs.append(0); hi_errs.append(0)
            else:
                mean, p10, p90 = result
                means.append(mean)
                lo_errs.append(mean - p10)
                hi_errs.append(p90 - mean)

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
    ax.set_ylabel('Mean Final Cumulative Regret (log scale)')
    ax.set_title('K-Scaling  –  Logistic + Sigmoid Demand')
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in K_values])
    ax.legend(ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=0.3, which='both')

    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    out_base = os.path.join(FIGURES_DIR, 'logsig_kscaling')
    fig.savefig(out_base + '.pdf', dpi=300)
    fig.savefig(out_base + '.png', dpi=150)
    plt.close()
    print(f"\n  Figure saved → {out_base}.png")
    return out_base + '.png'


# ── entry point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--K',      type=int, nargs='+', default=[20, 50, 100, 200])
    parser.add_argument('--paths',  type=int, default=30)
    parser.add_argument('--cycles', type=int, default=300)
    parser.add_argument('--seed',   type=int, default=42)
    parser.add_argument('--plot_only', action='store_true',
                        help='Skip experiments, just re-plot from saved results')
    args = parser.parse_args()

    K_values = args.K

    if not args.plot_only:
        run_kscaling(K_values=K_values,
                     num_paths=args.paths,
                     num_cycles_base=args.cycles,
                     seed=args.seed)

    plot_kscaling(K_values=K_values)
