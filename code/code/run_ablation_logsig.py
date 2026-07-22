"""
Ablation Study – Logistic + Sigmoid Demand (Instance B, near-critical, Δ=0.5).

Compares QOPS variants (full / no-λ-cap / fixed-time) and structural ablations:

  1. QOPS (full)          – lam_bar cap + monotone UCB + pooling  (logsig_instB_traj_qops)
  2. QOPS (no λ cap)      – no lam_bar cap on visited UCB         (logsig_instB_traj_qops_nocap)
  3. QOPS (fixed-time)    – fixed Δt windows                      (logsig_instB_traj_qops_fixed)
  4. No monotone trunc.   – raw UCB, pooling kept                 (logsig_abl_no_monotone)
  5. No pooling           – per-arm tracker                       (logsig_abl_no_pooling)
  6. Greedy Plug-in       – MLE only                              (logsig_instB_traj_greedy)

Saved outputs (results/)
------------------------
  logsig_abl_{variant}.npz / _info.json

Saved figure (figures/)
-----------------------
  logsig_ablation.png / .pdf
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import time, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.logistic_env             import LogisticSigmoidEnvironment
from ablations.no_monotone           import run_qops_no_monotone_multi
from ablations.no_pooling            import run_qops_no_pooling_multi
from ablations.no_lambar_cap         import run_qops_no_lambar_cap_multi

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'figures')

# ── styling ───────────────────────────────────────────────────────────────────
ABL_STYLE = {
    'qops':        ('QOPS (full)',           '#2196F3', '-',   2.5),
    'qops_nocap':  (r'QOPS (regen., no $\lambda$ cap)', '#1565C0', '--',  2.2),
    'qops_fixed':  ('QOPS (fixed-time)',     '#FF5722', '-',   2.2),
    'no_monotone': ('No monotone trunc.',    '#F44336', '--',  1.8),
    'no_pooling':  ('No pooling',            '#FF9800', '-.',  1.8),
    'greedy':      ('Greedy Plug-in',        '#009688', ':',   1.8),
}
PLOT_ORDER = ['qops', 'qops_nocap', 'qops_fixed', 'no_monotone', 'no_pooling', 'greedy']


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


# ── experiment ────────────────────────────────────────────────────────────────

def run_ablation(K=50, num_epochs=500, num_paths=20, seed=42):
    """
    Run the two ablation variants on Instance B (near-critical, Δ=0.5).
    Full QOPS, Greedy, and fixed-time QOPS are reused from earlier runs.
    """
    print("=" * 60)
    print("  Ablation Study  –  Instance B (near-critical, Δ=0.5)")
    print(f"  K={K}  epochs={num_epochs}  paths={num_paths}")
    print("=" * 60)

    env = LogisticSigmoidEnvironment.logistic_sigmoid_nearcrit(K=K)
    print(f"\n  best_arm={env.best_arm}  R*={env.best_arm_value:.5f}\n")

    info = {
        'instance': 'B_nearcrit', 'Delta': env.Delta,
        'K': K, 'num_epochs': num_epochs, 'num_paths': num_paths, 'seed': seed,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
    }

    # No-λ-cap QOPS (same path as instance-B traj); skip if already computed
    nocap_npz = os.path.join(RESULTS_DIR, 'logsig_instB_traj_qops_nocap.npz')
    if not os.path.isfile(nocap_npz):
        t0 = time.time()
        res_nocap = run_qops_no_lambar_cap_multi(env, num_epochs, num_paths, seed)
        print(f"  {'qops_nocap':<14s}  final={res_nocap['mean_regret'][-1]:10.1f}  "
              f"({time.time()-t0:.1f}s)")
        save_result('logsig_instB_traj_qops_nocap', res_nocap, info)

    variants = [
        ('no_monotone',
         lambda: run_qops_no_monotone_multi(env, num_epochs, num_paths, seed)),
        ('no_pooling',
         lambda: run_qops_no_pooling_multi(env, num_epochs, num_paths, seed)),
    ]

    for name, runner in variants:
        t0  = time.time()
        res = runner()
        dt  = time.time() - t0
        print(f"  {name:<14s}  final={res['mean_regret'][-1]:10.1f}  ({dt:.1f}s)")
        save_result(f'logsig_abl_{name}', res, info)

    print("\n  Ablation variants done.")
    print("  (Full QOPS / Greedy / fixed-time reused from logsig_instB_traj_*)\n")


# ── plotting ──────────────────────────────────────────────────────────────────

# Map variant name → which saved file to load
FILE_MAP = {
    'qops':        'logsig_instB_traj_qops',
    'qops_nocap':  'logsig_instB_traj_qops_nocap',
    'qops_fixed':  'logsig_instB_traj_qops_fixed',
    'no_monotone': 'logsig_abl_no_monotone',
    'no_pooling':  'logsig_abl_no_pooling',
    'greedy':      'logsig_instB_traj_greedy',
}


def plot_with_bands(ax, x, all_y, label, color, ls='-', lw=2):
    mean = np.mean(all_y, axis=0)
    p10  = np.percentile(all_y, 10, axis=0)
    p90  = np.percentile(all_y, 90, axis=0)
    ax.plot(x, mean, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.fill_between(x, p10, p90, alpha=0.13, color=color)


def plot_ablation():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 13,
        'legend.fontsize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })

    fig, (ax_all, ax_qops) = plt.subplots(1, 2, figsize=(17, 5.5))

    # ── Left: all variants ────────────────────────────────────────────────────
    for variant in PLOT_ORDER:
        res = load_result(FILE_MAP[variant])
        if res is None:
            print(f"  [skip] {FILE_MAP[variant]} not found")
            continue
        label, color, ls, lw = ABL_STYLE[variant]
        epochs = np.arange(1, res['all_regrets'].shape[1] + 1)
        plot_with_bands(ax_all, epochs, res['all_regrets'], label, color, ls, lw)

    ax_all.set_xlabel('Epoch Number  (cycle / fixed-time window)')
    ax_all.set_ylabel('Cumulative Regret')
    ax_all.set_title(r'(a) All Variants')
    ax_all.legend(loc='upper left')
    ax_all.grid(alpha=0.3)

    # ── Right: QOPS variants only (zoomed) ───────────────────────────────────
    for variant in ('qops', 'qops_nocap', 'qops_fixed'):
        res = load_result(FILE_MAP[variant])
        if res is None:
            print(f"  [skip] {FILE_MAP[variant]} not found")
            continue
        label, color, ls, lw = ABL_STYLE[variant]
        epochs = np.arange(1, res['all_regrets'].shape[1] + 1)
        plot_with_bands(ax_qops, epochs, res['all_regrets'], label, color, ls, lw)

    ax_qops.set_xlabel('Epoch Number  (cycle / fixed-time window)')
    ax_qops.set_ylabel('Cumulative Regret')
    ax_qops.set_title(r'(b) QOPS Variants (zoomed)')
    ax_qops.legend(loc='upper left')
    ax_qops.grid(alpha=0.3)

    fig.suptitle(
        r'Ablation Study  –  Logistic + Sigmoid, Instance B ($\Delta=0.5$, near-critical,  $K=50$)',
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    out_base = os.path.join(FIGURES_DIR, 'logsig_ablation')
    fig.savefig(out_base + '.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(out_base + '.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Figure saved → {out_base}.png")
    return out_base + '.png'


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--K',         type=int, default=50)
    parser.add_argument('--epochs',    type=int, default=500)
    parser.add_argument('--paths',     type=int, default=20)
    parser.add_argument('--seed',      type=int, default=42)
    parser.add_argument('--plot_only', action='store_true')
    args = parser.parse_args()

    if not args.plot_only:
        run_ablation(K=args.K, num_epochs=args.epochs,
                     num_paths=args.paths, seed=args.seed)
    plot_ablation()
