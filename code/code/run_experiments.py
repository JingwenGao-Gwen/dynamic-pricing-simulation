"""Master experiment runner for QOPS numerical benchmarks.

Implements the five figures from the revised plan:
  Figure 1: K-scaling (headline result)
  Figure 2: Regret trajectories (all 5 methods)
  Figure 3: Unimodal vs non-unimodal (trisection stress test)
  Figure 4: Ablation study
  Figure 5: Multi-server scaling
"""

import numpy as np
import os
import json
import time
import argparse

from common.environment import Environment
from qops.run import run_qops_multi
from ucb1.run import run_ucb1_multi
from trisection.run import run_trisection_multi
from greedy.run import run_greedy_multi
from thompson.run import run_thompson_multi
from ablations.no_monotone import run_qops_no_monotone_multi
from ablations.no_pooling import run_qops_no_pooling_multi

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')


def save_result(name, result, env_info=None):
    """Save experiment result as .npz file."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f'{name}.npz')
    save_dict = {
        'mean_regret': result['mean_regret'],
        'mean_time': result['mean_time'],
        'all_regrets': result['all_regrets'],
        'all_times': result['all_times'],
    }
    if 'all_arms' in result:
        save_dict['all_arms'] = result['all_arms']
    np.savez_compressed(path, **save_dict)
    if env_info:
        info_path = os.path.join(RESULTS_DIR, f'{name}_info.json')
        with open(info_path, 'w') as f:
            json.dump(env_info, f, indent=2)
    print(f"  Saved: {path}")


def env_info(env, label=""):
    """Extract environment info as a dict."""
    return {
        'label': label,
        'sc': env.sc,
        'pc': env.pc,
        'pc_h': env.pc_h,
        'mu': env.mu,
        'num_servers': env.num_servers,
        'K': env.K,
        'best_arm': env.best_arm,
        'best_arm_value': env.best_arm_value,
    }


# ============================================================
# Figure 1: K-Scaling
# ============================================================

def run_figure1(num_paths=100, seed=0):
    """K-scaling experiment: final regret vs K for QOPS, UCB1, Trisection."""
    print("\n=== Figure 1: K-Scaling ===")
    K_values = [20, 50, 100, 200]

    for K in K_values:
        num_cycles = max(500, 2 * K)
        env = Environment.family_A(K=K)
        info = env_info(env, f"Family A, K={K}")
        print(f"\n  K={K}, num_cycles={num_cycles}, "
              f"best_arm={env.best_arm}, best_val={env.best_arm_value:.4f}")

        t0 = time.time()
        res = run_qops_multi(env, num_cycles=num_cycles,
                             num_paths=num_paths, seed=seed)
        print(f"    QOPS: mean_final_regret={res['mean_regret'][-1]:.2f} "
              f"({time.time()-t0:.1f}s)")
        save_result(f'fig1_qops_K{K}', res, info)

        t0 = time.time()
        res = run_ucb1_multi(env, num_cycles=num_cycles,
                             num_paths=num_paths, ucb_c=0.5, seed=seed)
        print(f"    UCB1: mean_final_regret={res['mean_regret'][-1]:.2f} "
              f"({time.time()-t0:.1f}s)")
        save_result(f'fig1_ucb1_K{K}', res, info)

        t0 = time.time()
        res = run_trisection_multi(env, num_cycles=num_cycles,
                                   num_paths=num_paths, seed=seed)
        print(f"    Trisection: mean_final_regret={res['mean_regret'][-1]:.2f} "
              f"({time.time()-t0:.1f}s)")
        save_result(f'fig1_trisection_K{K}', res, info)


# ============================================================
# Figure 2: Regret Trajectories
# ============================================================

def run_figure2(num_paths=100, seed=0):
    """Regret trajectories for all 5 methods, Family A, K=50."""
    print("\n=== Figure 2: Regret Trajectories ===")
    K = 50
    num_cycles = 500
    env = Environment.family_A(K=K)
    info = env_info(env, "Family A, K=50")
    print(f"  best_arm={env.best_arm}, best_val={env.best_arm_value:.4f}")

    algorithms = [
        ('qops', lambda: run_qops_multi(env, num_cycles, num_paths, seed)),
        ('ucb1', lambda: run_ucb1_multi(env, num_cycles, num_paths, 0.5, seed)),
        ('trisection', lambda: run_trisection_multi(env, num_cycles, num_paths,
                                                     seed=seed)),
        ('greedy', lambda: run_greedy_multi(env, num_cycles, num_paths, seed)),
        ('thompson', lambda: run_thompson_multi(env, num_cycles, num_paths, seed)),
    ]

    for name, runner in algorithms:
        t0 = time.time()
        res = runner()
        print(f"    {name}: mean_final_regret={res['mean_regret'][-1]:.2f} "
              f"({time.time()-t0:.1f}s)")
        save_result(f'fig2_{name}', res, info)


# ============================================================
# Figure 3: Unimodal vs Non-Unimodal
# ============================================================

def run_figure3(num_paths=100, seed=0):
    """Trisection stress test: Family A (unimodal) vs Family D (non-unimodal)."""
    print("\n=== Figure 3: Unimodal vs Non-Unimodal ===")
    K = 50
    num_cycles = 500

    for family_name, env_factory in [('A', Environment.family_A),
                                      ('D', Environment.family_D)]:
        env = env_factory(K=K)
        info = env_info(env, f"Family {family_name}, K={K}")
        print(f"\n  Family {family_name}: best_arm={env.best_arm}, "
              f"best_val={env.best_arm_value:.4f}")

        for alg_name, runner in [
            ('qops', lambda e=env: run_qops_multi(e, num_cycles, num_paths, seed)),
            ('ucb1', lambda e=env: run_ucb1_multi(e, num_cycles, num_paths,
                                                   0.5, seed)),
            ('trisection', lambda e=env: run_trisection_multi(e, num_cycles,
                                                               num_paths,
                                                               seed=seed)),
        ]:
            t0 = time.time()
            res = runner()
            print(f"    {alg_name}: mean_final_regret="
                  f"{res['mean_regret'][-1]:.2f} ({time.time()-t0:.1f}s)")
            save_result(f'fig3_{family_name}_{alg_name}', res, info)


# ============================================================
# Figure 4: Ablation Study
# ============================================================

def run_figure4(num_paths=100, seed=0):
    """Ablation study on Family B (near-critical)."""
    print("\n=== Figure 4: Ablation Study ===")
    K = 50
    num_cycles = 500
    env = Environment.family_B(K=K)
    info = env_info(env, "Family B (near-critical), K=50")
    print(f"  best_arm={env.best_arm}, best_val={env.best_arm_value:.4f}")

    algorithms = [
        ('qops', lambda: run_qops_multi(env, num_cycles, num_paths, seed)),
        ('no_monotone', lambda: run_qops_no_monotone_multi(env, num_cycles,
                                                            num_paths, seed)),
        ('no_pooling', lambda: run_qops_no_pooling_multi(env, num_cycles,
                                                          num_paths, seed)),
        ('greedy', lambda: run_greedy_multi(env, num_cycles, num_paths, seed)),
    ]

    for name, runner in algorithms:
        t0 = time.time()
        res = runner()
        print(f"    {name}: mean_final_regret={res['mean_regret'][-1]:.2f} "
              f"({time.time()-t0:.1f}s)")
        save_result(f'fig4_{name}', res, info)


# ============================================================
# Figure 5: Multi-Server Scaling
# ============================================================

def run_figure5(num_paths=100, seed=0):
    """Multi-server comparison: S in {1, 5}."""
    print("\n=== Figure 5: Multi-Server Scaling ===")
    K = 50
    num_cycles = 500

    for S in [1, 5]:
        env = Environment.family_C(num_servers=S, K=K)
        info = env_info(env, f"Family C, S={S}, K={K}")
        print(f"\n  S={S}: best_arm={env.best_arm}, "
              f"best_val={env.best_arm_value:.4f}")

        for alg_name, runner in [
            ('qops', lambda e=env: run_qops_multi(e, num_cycles, num_paths,
                                                   seed)),
            ('ucb1', lambda e=env: run_ucb1_multi(e, num_cycles, num_paths,
                                                   0.5, seed)),
            ('trisection', lambda e=env: run_trisection_multi(e, num_cycles,
                                                               num_paths,
                                                               seed=seed)),
        ]:
            t0 = time.time()
            res = runner()
            print(f"    {alg_name}: mean_final_regret="
                  f"{res['mean_regret'][-1]:.2f} ({time.time()-t0:.1f}s)")
            save_result(f'fig5_S{S}_{alg_name}', res, info)


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='QOPS Benchmark Experiments')
    parser.add_argument('--figure', type=int, default=0,
                        help='Figure number to run (0=all, 1-5=specific)')
    parser.add_argument('--paths', type=int, default=100,
                        help='Number of Monte Carlo paths')
    parser.add_argument('--seed', type=int, default=42,
                        help='Base random seed')
    args = parser.parse_args()

    print("QOPS Numerical Benchmark Suite")
    print(f"Paths: {args.paths}, Seed: {args.seed}")

    runners = {
        1: run_figure1,
        2: run_figure2,
        3: run_figure3,
        4: run_figure4,
        5: run_figure5,
    }

    if args.figure == 0:
        for fig_num, runner in runners.items():
            runner(num_paths=args.paths, seed=args.seed)
    elif args.figure in runners:
        runners[args.figure](num_paths=args.paths, seed=args.seed)
    else:
        print(f"Unknown figure: {args.figure}. Choose 0-5.")

    print("\nDone! Results saved to:", RESULTS_DIR)
