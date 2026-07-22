"""
Unified experiment runner for all 6 demand-model cases.

For each case, runs 4 experiments and generates 4 figures:
  1. K-scaling          – final regret vs K (regenerative QOPS + baselines)
  2. Regret trajectories – cumulative regret (QOPS full, QOPS no-λ-cap, fixed-time QOPS, baselines)
  3. Instance comparison – side-by-side Instance A vs Instance B (same algorithms as traj)
  4. Ablation study      – Instance B; panel (b) zooms QOPS full / no-λ-cap / fixed-time

File-name conventions (results/ and figures/)
---------------------------------------------
  {case}_kscaling_{alg}_K{K}.npz
  {case}_traj_{alg}.npz           ← Instance A trajectories (includes qops_nocap)
  {case}_instB_traj_{alg}.npz     ← Instance B trajectories (includes qops_nocap)
  {case}_abl_no_monotone.npz
  {case}_abl_no_pooling.npz
  (If only ``ablation`` is run, missing {case}_instB_traj_qops_nocap is generated here.)
  {case}_kscaling.png/pdf
  {case}_regret_traj.png/pdf
  {case}_instance_cmp.png/pdf
  {case}_ablation.png/pdf

Usage
-----
  # run one case:
  python run_all_cases.py --case logpow

  # run all 6 cases sequentially:
  python run_all_cases.py --all

  # skip experiments, just re-plot (requires saved .npz files):
  python run_all_cases.py --case logpow --plot_only

  # run only specific experiments:
  python run_all_cases.py --case logpow --experiments kscaling traj
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import time
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.all_cases import CASES

from qops.run              import run_qops_multi
from fixedtime_qops.run    import run_fixedtime_qops_multi
from ucb1.run              import run_ucb1_multi
from thompson.run          import run_thompson_multi
from trisection.run        import run_trisection_multi
from etc.run               import run_etc_multi
from epsilon_greedy.run    import run_epsilon_greedy_multi
from successive_elim.run   import run_successive_elim_multi
from greedy.run            import run_greedy_multi
from ablations.no_monotone   import run_qops_no_monotone_multi
from ablations.no_pooling    import run_qops_no_pooling_multi
from ablations.no_lambar_cap import run_qops_no_lambar_cap_multi

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'figures')

# ── consistent colour / style map ─────────────────────────────────────────────
ALG_STYLE = {
    'qops':        ('QOPS (regen.)',        '#2196F3', '-',   2.5),
    'qops_nocap':  (r'QOPS (regen., no $\lambda$ cap)', '#1565C0', '--',  2.2),
    'qops_fixed':  ('QOPS (fixed-time)',    '#FF5722', '-',   2.5),
    'ucb1':        ('UCB1',                 '#F44336', '--',  1.8),
    'thompson':    ('Thompson',             '#9C27B0', '--',  1.8),
    'trisection':  ('Trisection',           '#4CAF50', '-.',  1.8),
    'etc':         ('ETC',                  '#795548', ':',   1.8),
    'eps_greedy':  (r'$\epsilon$-Greedy',   '#FF9800', ':',   1.8),
    'succ_elim':   ('Succ. Elim.',          '#607D8B', '-.',  1.8),
    'greedy':      ('Greedy Plug-in',       '#009688', '--',  1.8),
    # ablation variants
    'no_monotone': ('No monotone trunc.',   '#E91E63', '--',  1.8),
    'no_pooling':  ('No pooling',           '#FF9800', '-.',  1.8),
}

TRAJ_ORDER    = ['qops', 'qops_nocap', 'qops_fixed', 'ucb1', 'thompson', 'trisection',
                 'etc', 'eps_greedy', 'succ_elim', 'greedy']
KSCALE_ORDER  = ['qops', 'ucb1', 'thompson', 'trisection',
                 'etc', 'eps_greedy', 'succ_elim', 'greedy']
ABL_ORDER     = ['qops', 'qops_nocap', 'qops_fixed', 'no_monotone', 'no_pooling', 'greedy']


# ══════════════════════════════════════════════════════════════════════════════
# I/O helpers
# ══════════════════════════════════════════════════════════════════════════════

def save_result(name, result, info=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    d = {k: result[k] for k in ('mean_regret', 'mean_time', 'all_regrets', 'all_times')}
    if 'all_arms' in result:
        d['all_arms'] = result['all_arms']
    np.savez_compressed(os.path.join(RESULTS_DIR, f'{name}.npz'), **d)
    if info is not None:
        with open(os.path.join(RESULTS_DIR, f'{name}_info.json'), 'w') as f:
            json.dump(info, f, indent=2)
    print(f'    saved → {name}.npz')


def load_result(name):
    p = os.path.join(RESULTS_DIR, f'{name}.npz')
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


# ══════════════════════════════════════════════════════════════════════════════
# Experiment 1 – K-scaling
# ══════════════════════════════════════════════════════════════════════════════

def run_kscaling(case, K_values, num_paths=30, num_cycles_base=300, seed=42):
    cfg  = CASES[case]
    label = cfg['label']
    print(f'\n{"="*60}')
    print(f'  K-Scaling  –  {label}')
    print(f'{"="*60}')

    for K in K_values:
        num_cycles = max(num_cycles_base, 2 * K)
        env = cfg['main'](K=K)
        print(f'\n  K={K}  best_arm={env.best_arm}  R*={env.best_arm_value:.5f}'
              f'  gap={env.revenue_gap:.5f}')

        info = {'case': case, 'K': K, 'num_cycles': num_cycles,
                'num_paths': num_paths, 'seed': seed,
                'best_arm': int(env.best_arm),
                'best_arm_value': float(env.best_arm_value)}

        runners = {
            'qops':       lambda e=env: run_qops_multi(e, num_cycles, num_paths, seed),
            'ucb1':       lambda e=env: run_ucb1_multi(e, num_cycles, num_paths, 0.5, seed),
            'thompson':   lambda e=env: run_thompson_multi(e, num_cycles, num_paths, seed),
            'trisection': lambda e=env: run_trisection_multi(e, num_cycles, num_paths, seed=seed),
            'etc':        lambda e=env: run_etc_multi(e, num_cycles, num_paths, seed=seed),
            'eps_greedy': lambda e=env: run_epsilon_greedy_multi(e, num_cycles, num_paths, seed=seed),
            'succ_elim':  lambda e=env: run_successive_elim_multi(e, num_cycles, num_paths, seed=seed),
            'greedy':     lambda e=env: run_greedy_multi(e, num_cycles, num_paths, seed),
        }

        for alg in KSCALE_ORDER:
            t0  = time.time()
            res = runners[alg]()
            dt  = time.time() - t0
            print(f'    {alg:<12s}  final={res["mean_regret"][-1]:9.2f}  ({dt:.1f}s)')
            save_result(f'{case}_kscaling_{alg}_K{K}', res, info)

    print(f'\n  K-scaling done for {case}.')


# ══════════════════════════════════════════════════════════════════════════════
# Experiment 2 & 3 helper – trajectory for one env instance
# ══════════════════════════════════════════════════════════════════════════════

def run_traj_for_env(env, prefix, num_epochs=500, num_paths=20, seed=42):
    """Run all trajectory algorithms on `env` and save as {prefix}_{alg}.npz."""
    delta_t = env.compute_delta_t()
    print(f'\n  {env.info()}  (delta_t≈{delta_t:.1f})')

    info = {'prefix': prefix, 'num_epochs': num_epochs, 'num_paths': num_paths,
            'seed': seed, 'delta_t': round(delta_t, 2),
            'best_arm': int(env.best_arm),
            'best_arm_value': float(env.best_arm_value)}

    runners = [
        ('qops',       lambda: run_qops_multi(env, num_epochs, num_paths, seed)),
        ('qops_nocap', lambda: run_qops_no_lambar_cap_multi(env, num_epochs, num_paths, seed)),
        ('qops_fixed', lambda: run_fixedtime_qops_multi(env, num_epochs, num_paths, delta_t, seed)),
        ('ucb1',       lambda: run_ucb1_multi(env, num_epochs, num_paths, 0.5, seed)),
        ('thompson',   lambda: run_thompson_multi(env, num_epochs, num_paths, seed)),
        ('trisection', lambda: run_trisection_multi(env, num_epochs, num_paths, seed=seed)),
        ('etc',        lambda: run_etc_multi(env, num_epochs, num_paths, seed=seed)),
        ('eps_greedy', lambda: run_epsilon_greedy_multi(env, num_epochs, num_paths, seed=seed)),
        ('succ_elim',  lambda: run_successive_elim_multi(env, num_epochs, num_paths, seed=seed)),
        ('greedy',     lambda: run_greedy_multi(env, num_epochs, num_paths, seed)),
    ]

    for name, runner in runners:
        t0  = time.time()
        res = runner()
        dt  = time.time() - t0
        print(f'    {name:<14s}  final={res["mean_regret"][-1]:9.1f}  ({dt:.1f}s)')
        save_result(f'{prefix}_{name}', res, info)


def run_trajectories(case, num_epochs=500, num_paths=20, seed=42):
    cfg = CASES[case]
    print(f'\n{"="*60}')
    print(f'  Regret Trajectories  –  {cfg["label"]}')
    print(f'{"="*60}')

    env_A = cfg['main'](K=cfg['K_default'])
    run_traj_for_env(env_A, f'{case}_traj', num_epochs, num_paths, seed)

    print(f'\n  Trajectories (Instance A) done for {case}.')


# ══════════════════════════════════════════════════════════════════════════════
# Experiment 3 – Instance comparison (run Instance B)
# ══════════════════════════════════════════════════════════════════════════════

def run_instance_cmp(case, num_epochs=500, num_paths=20, seed=42):
    cfg = CASES[case]
    print(f'\n{"="*60}')
    print(f'  Instance Comparison  –  {cfg["label"]}')
    print(f'{"="*60}')

    env_B = cfg['nearcrit'](K=cfg['K_default'])
    run_traj_for_env(env_B, f'{case}_instB_traj', num_epochs, num_paths, seed)

    print(f'\n  Instance B trajectories done for {case}.')


# ══════════════════════════════════════════════════════════════════════════════
# Experiment 4 – Ablation (on Instance B)
# ══════════════════════════════════════════════════════════════════════════════

def run_ablation(case, num_epochs=500, num_paths=20, seed=42):
    cfg  = CASES[case]
    env_B = cfg['nearcrit'](K=cfg['K_default'])

    print(f'\n{"="*60}')
    print(f'  Ablation  –  {cfg["label"]}  (Instance B)')
    print(f'  {env_B.info()}')
    print(f'{"="*60}')

    info = {'case': case, 'instance': 'B', 'num_epochs': num_epochs,
            'num_paths': num_paths, 'seed': seed,
            'best_arm': int(env_B.best_arm),
            'best_arm_value': float(env_B.best_arm_value)}

    # No-λ-cap QOPS shares path with instB traj; generate if ablation-only was run
    nocap_npz = os.path.join(RESULTS_DIR, f'{case}_instB_traj_qops_nocap.npz')
    if not os.path.isfile(nocap_npz):
        t0 = time.time()
        res_nc = run_qops_no_lambar_cap_multi(
            env_B, num_epochs, num_paths, seed)
        print(f"    {'qops_nocap':<14s}  final={res_nc['mean_regret'][-1]:9.1f}  "
              f"({time.time()-t0:.1f}s)  [saved, instB traj missing]")
        save_result(f'{case}_instB_traj_qops_nocap', res_nc, info)

    abl_runners = [
        ('no_monotone', lambda: run_qops_no_monotone_multi(env_B, num_epochs, num_paths, seed)),
        ('no_pooling',  lambda: run_qops_no_pooling_multi(env_B, num_epochs, num_paths, seed)),
    ]

    for name, runner in abl_runners:
        t0  = time.time()
        res = runner()
        dt  = time.time() - t0
        print(f'    {name:<14s}  final={res["mean_regret"][-1]:9.1f}  ({dt:.1f}s)')
        save_result(f'{case}_abl_{name}', res, info)

    print(f'\n  Ablation done for {case}.')


# ══════════════════════════════════════════════════════════════════════════════
# Plotting helpers
# ══════════════════════════════════════════════════════════════════════════════

def _rcparams():
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 12,
        'legend.fontsize': 9.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })


def _plot_bands(ax, x, all_y, label, color, ls='-', lw=2):
    mean = np.mean(all_y, axis=0)
    p10  = np.percentile(all_y, 10, axis=0)
    p90  = np.percentile(all_y, 90, axis=0)
    ax.plot(x, mean, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.fill_between(x, p10, p90, alpha=0.13, color=color)


def _save_fig(fig, out_base):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(out_base + '.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(out_base + '.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  → {out_base}.png')


# ── Figure 1: K-scaling ───────────────────────────────────────────────────────

def plot_kscaling(case, K_values=None):
    cfg = CASES[case]
    if K_values is None:
        K_values = cfg['K_values']

    _rcparams()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    n    = len(KSCALE_ORDER)
    x    = np.arange(len(K_values))
    w    = 0.8 / n

    for i, alg in enumerate(KSCALE_ORDER):
        label, color, _, _ = ALG_STYLE[alg]
        means, lo_errs, hi_errs = [], [], []
        for K in K_values:
            d = load_result(f'{case}_kscaling_{alg}_K{K}')
            if d is None:
                means.append(np.nan); lo_errs.append(0); hi_errs.append(0)
            else:
                finals = d['all_regrets'][:, -1]
                m = float(np.mean(finals))
                means.append(m)
                lo_errs.append(m - float(np.percentile(finals, 10)))
                hi_errs.append(float(np.percentile(finals, 90)) - m)

        off   = (i - (n - 1) / 2) * w
        xpos  = x + off
        ax.bar(xpos, means, w, label=label, color=color, alpha=0.85)
        valid = [j for j, m in enumerate(means) if not np.isnan(m)]
        if valid:
            ax.errorbar(xpos[valid], [means[j] for j in valid],
                        yerr=[[lo_errs[j] for j in valid], [hi_errs[j] for j in valid]],
                        fmt='none', color='black', capsize=2, linewidth=0.8)

    ax.set_yscale('log')
    ax.set_xlabel('Number of Candidate Thresholds ($K$)')
    ax.set_ylabel('Mean Final Cumulative Regret (log scale)')
    ax.set_title(f'K-Scaling  –  {cfg["label"]}')
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in K_values])
    ax.legend(ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=0.3, which='both')
    fig.tight_layout()
    _save_fig(fig, os.path.join(FIGURES_DIR, f'{case}_kscaling'))


# ── Figure 2: Regret trajectories ─────────────────────────────────────────────

def plot_trajectories(case):
    cfg = CASES[case]
    _rcparams()
    fig, ax = plt.subplots(figsize=(10, 6))

    for alg in TRAJ_ORDER:
        res = load_result(f'{case}_traj_{alg}')
        if res is None:
            if alg == 'qops_nocap':
                print(f'  [MISSING] {case}_traj_qops_nocap.npz  '
                      f'(regen. QOPS without λ cap — run: '
                      f'python run_all_cases.py --case {case} --experiments traj)')
            else:
                print(f'  [skip] {case}_traj_{alg}')
            continue
        label, color, ls, lw = ALG_STYLE[alg]
        epochs = np.arange(1, res['all_regrets'].shape[1] + 1)
        _plot_bands(ax, epochs, res['all_regrets'], label, color, ls, lw)

    ax.set_xlabel('Epoch Number  (cycle / fixed-time window)')
    ax.set_ylabel('Cumulative Regret')
    ax.set_title(f'Regret Trajectories  –  {cfg["label"]}  (K={cfg["K_default"]})')
    ax.legend(loc='upper left', ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, os.path.join(FIGURES_DIR, f'{case}_regret_traj'))


# ── Figure 3: Instance comparison ─────────────────────────────────────────────

def plot_instance_cmp(case):
    cfg  = CASES[case]
    _rcparams()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=False)

    cfg_env_A = cfg['main'](K=cfg['K_default'])
    cfg_env_B = cfg['nearcrit'](K=cfg['K_default'])

    instances = [
        (axes[0], f'{case}_traj',      f'Instance A  (well-separated)\n{cfg_env_A.name}'),
        (axes[1], f'{case}_instB_traj', f'Instance B  ({cfg["nc_desc"]})\n{cfg_env_B.name}'),
    ]

    for ax, prefix, title in instances:
        for alg in TRAJ_ORDER:
            res = load_result(f'{prefix}_{alg}')
            if res is None:
                if alg == 'qops_nocap':
                    print(f'  [MISSING] {prefix}_qops_nocap.npz')
                continue
            label, color, ls, lw = ALG_STYLE[alg]
            epochs = np.arange(1, res['all_regrets'].shape[1] + 1)
            _plot_bands(ax, epochs, res['all_regrets'], label, color, ls, lw)

        ax.set_xlabel('Epoch Number')
        ax.set_ylabel('Cumulative Regret')
        ax.set_title(title)
        ax.legend(loc='upper left', ncol=2, fontsize=8.5)
        ax.grid(alpha=0.3)

    fig.suptitle(f'Instance Comparison  –  {cfg["label"]}', fontsize=13)
    fig.tight_layout()
    _save_fig(fig, os.path.join(FIGURES_DIR, f'{case}_instance_cmp'))


# ── Figure 4: Ablation ────────────────────────────────────────────────────────

# Map ablation variant name → saved file prefix
def _abl_file(case, variant):
    m = {
        'qops':        f'{case}_instB_traj_qops',
        'qops_nocap':  f'{case}_instB_traj_qops_nocap',
        'qops_fixed':  f'{case}_instB_traj_qops_fixed',
        'no_monotone': f'{case}_abl_no_monotone',
        'no_pooling':  f'{case}_abl_no_pooling',
        'greedy':      f'{case}_instB_traj_greedy',
    }
    return m[variant]


def plot_ablation(case):
    cfg = CASES[case]
    _rcparams()
    fig, (ax_all, ax_q) = plt.subplots(1, 2, figsize=(17, 5.5))

    for variant in ABL_ORDER:
        res = load_result(_abl_file(case, variant))
        if res is None:
            msg = f'  [skip] {_abl_file(case, variant)}'
            if variant == 'qops_nocap':
                msg += '  (need instB traj — run: --experiments instB)'
            print(msg)
            continue
        label, color, ls, lw = ALG_STYLE[variant]
        epochs = np.arange(1, res['all_regrets'].shape[1] + 1)
        _plot_bands(ax_all, epochs, res['all_regrets'], label, color, ls, lw)

    ax_all.set_xlabel('Epoch Number')
    ax_all.set_ylabel('Cumulative Regret')
    ax_all.set_title('(a) All Variants')
    ax_all.legend(loc='upper left')
    ax_all.grid(alpha=0.3)

    for variant in ('qops', 'qops_nocap', 'qops_fixed'):
        res = load_result(_abl_file(case, variant))
        if res is None:
            continue
        label, color, ls, lw = ALG_STYLE[variant]
        epochs = np.arange(1, res['all_regrets'].shape[1] + 1)
        _plot_bands(ax_q, epochs, res['all_regrets'], label, color, ls, lw)

    ax_q.set_xlabel('Epoch Number')
    ax_q.set_ylabel('Cumulative Regret')
    ax_q.set_title('(b) QOPS Variants (zoomed)')
    ax_q.legend(loc='upper left')
    ax_q.grid(alpha=0.3)

    fig.suptitle(f'Ablation Study  –  {cfg["label"]}, Instance B  (K={cfg["K_default"]})',
                 fontsize=13)
    fig.tight_layout()
    _save_fig(fig, os.path.join(FIGURES_DIR, f'{case}_ablation'))


# ══════════════════════════════════════════════════════════════════════════════
# Orchestration
# ══════════════════════════════════════════════════════════════════════════════

def run_all(case, args, experiments=None):
    if experiments is None:
        experiments = ['kscaling', 'traj', 'instB', 'ablation']

    cfg      = CASES[case]
    K_values = args.K_values if args.K_values else cfg['K_values']

    if not args.plot_only:
        if 'kscaling' in experiments:
            run_kscaling(case, K_values,
                         num_paths=args.kscaling_paths,
                         num_cycles_base=args.kscaling_cycles,
                         seed=args.seed)

        if 'traj' in experiments:
            run_trajectories(case, num_epochs=args.epochs,
                             num_paths=args.paths, seed=args.seed)

        if 'instB' in experiments:
            run_instance_cmp(case, num_epochs=args.epochs,
                             num_paths=args.paths, seed=args.seed)

        if 'ablation' in experiments:
            run_ablation(case, num_epochs=args.epochs,
                         num_paths=args.paths, seed=args.seed)

    # Plotting
    if 'kscaling' in experiments:
        plot_kscaling(case, K_values)
    if 'traj' in experiments:
        plot_trajectories(case)
    if 'instB' in experiments:
        plot_instance_cmp(case)
    if 'ablation' in experiments:
        plot_ablation(case)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run all 4 experiments for one or all demand-model cases.')

    parser.add_argument('--case',   choices=list(CASES.keys()),
                        help='Which case to run (omit if --all)')
    parser.add_argument('--all',    action='store_true',
                        help='Run all 6 cases sequentially')
    parser.add_argument('--experiments', nargs='+',
                        choices=['kscaling', 'traj', 'instB', 'ablation'],
                        default=None,
                        help='Which experiments to run (default: all 4)')
    parser.add_argument('--plot_only', action='store_true')

    parser.add_argument('--epochs',          type=int, default=500)
    parser.add_argument('--paths',           type=int, default=20)
    parser.add_argument('--kscaling_paths',  type=int, default=30)
    parser.add_argument('--kscaling_cycles', type=int, default=300)
    parser.add_argument('--seed',            type=int, default=42)
    parser.add_argument('--K_values',        type=int, nargs='+', default=None,
                        help='Override K values for K-scaling')

    args = parser.parse_args()

    exps = args.experiments

    if args.all:
        for c in CASES:
            run_all(c, args, exps)
    elif args.case:
        run_all(args.case, args, exps)
    else:
        parser.print_help()
