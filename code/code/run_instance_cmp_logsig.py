"""
Instance Comparison – Logistic + Sigmoid Demand.

Two instances of the LogisticSigmoidEnvironment (K=50):

  Instance A  (well-separated, Δ=1.0)  gap ≈ 0.0044
  Instance B  (near-critical,  Δ=0.5)  gap ≈ 0.0009  (~5× smaller)

For each instance, all 9 algorithms are run and their cumulative regret
trajectories are plotted side-by-side (like Fig 3 in the original paper).

Instance A reuses the data already saved by run_regret_traj_logsig.py
(logsig_traj_*.npz).  Only Instance B results are freshly computed.

Saved outputs (results/)
------------------------
  logsig_instB_traj_{alg}.npz / _info.json

Saved figure (figures/)
-----------------------
  logsig_instance_cmp.png / .pdf
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import time, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.logistic_env      import LogisticSigmoidEnvironment
from qops.run                 import run_qops_multi
from fixedtime_qops.run       import run_fixedtime_qops_multi
from ucb1.run                 import run_ucb1_multi
from thompson.run             import run_thompson_multi
from trisection.run           import run_trisection_multi
from etc.run                  import run_etc_multi
from epsilon_greedy.run       import run_epsilon_greedy_multi
from successive_elim.run      import run_successive_elim_multi
from greedy.run               import run_greedy_multi
from ablations.no_lambar_cap  import run_qops_no_lambar_cap_multi

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'figures')

ALG_STYLE = {
    'qops':       ('QOPS (regen.)',       '#2196F3', '-',   2.5),
    'qops_nocap': (r'QOPS (regen., no $\lambda$ cap)', '#1565C0', '--',  2.2),
    'qops_fixed': ('QOPS (fixed-time)',   '#FF5722', '-',   2.5),
    'ucb1':       ('UCB1',               '#F44336', '--',  1.8),
    'thompson':   ('Thompson',           '#9C27B0', '--',  1.8),
    'trisection': ('Trisection',         '#4CAF50', '-.',  1.8),
    'etc':        ('ETC',               '#795548', ':',   1.8),
    'eps_greedy': (r'$\epsilon$-Greedy', '#FF9800', ':',   1.8),
    'succ_elim':  ('Succ. Elim.',        '#607D8B', '-.',  1.8),
    'greedy':     ('Greedy Plug-in',     '#009688', '--',  1.8),
}
PLOT_ORDER = ['qops', 'qops_nocap', 'qops_fixed', 'ucb1', 'thompson', 'trisection',
              'etc', 'eps_greedy', 'succ_elim', 'greedy']


# ── helpers ───────────────────────────────────────────────────────────────────

def save_result(name, result, info=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_dict = {
        'mean_regret': result['mean_regret'],
        'mean_time':   result['mean_time'],
        'all_regrets': result['all_regrets'],
        'all_times':   result['all_times'],
    }
    if 'all_arms' in result:
        save_dict['all_arms'] = result['all_arms']
    np.savez_compressed(os.path.join(RESULTS_DIR, f'{name}.npz'), **save_dict)
    if info is not None:
        with open(os.path.join(RESULTS_DIR, f'{name}_info.json'), 'w') as f:
            json.dump(info, f, indent=2)
    print(f"    saved → {name}.npz")


def load_result(name):
    path = os.path.join(RESULTS_DIR, f'{name}.npz')
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {k: d[k] for k in d.files}


def make_runners(env, num_epochs, num_paths, delta_t, seed):
    return {
        'qops':       lambda: run_qops_multi(env, num_epochs, num_paths, seed),
        'qops_nocap': lambda: run_qops_no_lambar_cap_multi(env, num_epochs,
                                                            num_paths, seed),
        'qops_fixed': lambda: run_fixedtime_qops_multi(env, num_epochs,
                                                        num_paths, delta_t, seed),
        'ucb1':       lambda: run_ucb1_multi(env, num_epochs, num_paths, 0.5, seed),
        'thompson':   lambda: run_thompson_multi(env, num_epochs, num_paths, seed),
        'trisection': lambda: run_trisection_multi(env, num_epochs, num_paths,
                                                    seed=seed),
        'etc':        lambda: run_etc_multi(env, num_epochs, num_paths, seed=seed),
        'eps_greedy': lambda: run_epsilon_greedy_multi(env, num_epochs,
                                                        num_paths, seed=seed),
        'succ_elim':  lambda: run_successive_elim_multi(env, num_epochs,
                                                         num_paths, seed=seed),
        'greedy':     lambda: run_greedy_multi(env, num_epochs, num_paths, seed),
    }


# ── experiment (only Instance B needs running) ────────────────────────────────

def run_instance_B(K=50, num_epochs=500, num_paths=20, delta_t=30.0, seed=42):
    print("=" * 60)
    print("  Instance B  (near-critical, Delta=0.5)")
    print(f"  K={K}  epochs={num_epochs}  paths={num_paths}  delta_t={delta_t}")
    print("=" * 60)

    env = LogisticSigmoidEnvironment.logistic_sigmoid_nearcrit(K=K)
    print(f"\n  best_arm={env.best_arm}  R*={env.best_arm_value:.5f}"
          f"  Delta={env.Delta}\n")

    info = {
        'instance': 'B_nearcrit', 'Delta': env.Delta,
        'K': K, 'num_epochs': num_epochs, 'num_paths': num_paths,
        'delta_t': delta_t, 'seed': seed,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
    }

    runners = make_runners(env, num_epochs, num_paths, delta_t, seed)

    for alg in PLOT_ORDER:
        t0  = time.time()
        res = runners[alg]()
        dt  = time.time() - t0
        print(f"  {alg:<14s}  final={res['mean_regret'][-1]:8.1f}  ({dt:.1f}s)")
        save_result(f'logsig_instB_traj_{alg}', res, info)

    print("\n  Instance B done.")


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_with_bands(ax, x, all_y, label, color, ls='-', lw=2):
    mean = np.mean(all_y, axis=0)
    p10  = np.percentile(all_y, 10, axis=0)
    p90  = np.percentile(all_y, 90, axis=0)
    ax.plot(x, mean, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.fill_between(x, p10, p90, alpha=0.12, color=color)


def plot_instance_comparison():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 12,
        'legend.fontsize': 8.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=False)

    instances = [
        ('A', 'logsig_traj_',    r'Instance A  (well-separated,  $\Delta=1.0$)'),
        ('B', 'logsig_instB_traj_', r'Instance B  (near-critical,  $\Delta=0.5$)'),
    ]

    for ax, (inst, prefix, title) in zip(axes, instances):
        for alg in PLOT_ORDER:
            res = load_result(f'{prefix}{alg}')
            if res is None:
                print(f"  [skip] {prefix}{alg} not found")
                continue
            label, color, ls, lw = ALG_STYLE[alg]
            epochs = np.arange(1, res['all_regrets'].shape[1] + 1)
            plot_with_bands(ax, epochs, res['all_regrets'], label, color, ls, lw)

        ax.set_xlabel('Epoch Number  (cycle / fixed-time window)')
        ax.set_title(title)
        ax.legend(loc='upper left', ncol=2, fontsize=8.5)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel('Cumulative Regret')
    fig.suptitle('Instance Comparison  –  Logistic + Sigmoid Demand  (K=50)',
                 fontsize=13)
    fig.tight_layout()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    out_base = os.path.join(FIGURES_DIR, 'logsig_instance_cmp')
    fig.savefig(out_base + '.pdf', dpi=300)
    fig.savefig(out_base + '.png', dpi=150)
    plt.close()
    print(f"\n  Figure saved → {out_base}.png")
    return out_base + '.png'


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--K',         type=int,   default=50)
    parser.add_argument('--epochs',    type=int,   default=500)
    parser.add_argument('--paths',     type=int,   default=20)
    parser.add_argument('--delta_t',   type=float, default=30.0)
    parser.add_argument('--seed',      type=int,   default=42)
    parser.add_argument('--plot_only', action='store_true')
    args = parser.parse_args()

    if not args.plot_only:
        run_instance_B(K=args.K, num_epochs=args.epochs,
                       num_paths=args.paths, delta_t=args.delta_t,
                       seed=args.seed)
    plot_instance_comparison()
