"""Trisection elimination baseline.

Assumes the revenue-threshold curve is unimodal.
Queries two trisection points, compares cycle revenues,
eliminates one third of the interval, then commits.
Expected query complexity: O(log K) rounds.
"""

import numpy as np
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import simulate_cycle


def compare_thresholds(env, alpha, beta, eval_cycles=3):
    """Compare two thresholds by running multiple regenerative cycles each.

    Returns (revenue_rate_alpha, revenue_rate_beta, total_regret, total_time).
    """
    # Evaluate alpha
    rev_alpha = 0.0
    time_alpha = 0.0
    for _ in range(eval_cycles):
        res = simulate_cycle(env, alpha)
        rev_alpha += res['revenue']
        time_alpha += res['time']

    # Evaluate beta
    rev_beta = 0.0
    time_beta = 0.0
    for _ in range(eval_cycles):
        res = simulate_cycle(env, beta)
        rev_beta += res['revenue']
        time_beta += res['time']

    rate_alpha = rev_alpha / time_alpha if time_alpha > 0 else 0.0
    rate_beta = rev_beta / time_beta if time_beta > 0 else 0.0

    total_time = time_alpha + time_beta
    total_regret = env.best_arm_value * total_time - (rev_alpha + rev_beta)

    return rate_alpha, rate_beta, total_regret, total_time


def run_trisection(env, num_cycles=500, cycles_per_comparison=3, seed=None):
    """Run trisection elimination algorithm.

    Phase 1 (Exploration): Trisection search over [0, K-1], comparing
    trisection points with increasing sample sizes.
    Phase 2 (Exploitation): Commit to the surviving threshold for remaining cycles.

    Args:
        env: Environment instance
        num_cycles: total budget in regenerative cycles
        cycles_per_comparison: base cycles per comparison (grows geometrically)
        seed: random seed

    Returns:
        dict with 'cum_regret', 'cum_time', 'arms'
    """
    if seed is not None:
        np.random.seed(seed)

    K = env.K
    L = 0
    U = K - 1

    cum_regret_list = []
    cum_time_list = []
    arms_list = []
    running_regret = 0.0
    running_time = 0.0
    cycles_used = 0
    round_num = 1

    # Phase 1: Trisection search
    while U - L > 0 and cycles_used < num_cycles:
        alpha = L + (U - L) // 3
        beta = U - (U - L) // 3
        if alpha == beta:
            beta = min(alpha + 1, U)
        if alpha == beta:
            break

        # Number of evaluation cycles grows geometrically
        eval_cycles = max(cycles_per_comparison,
                          int(cycles_per_comparison * (1.5 ** round_num)))

        # Cap to remaining budget (each comparison uses 2 * eval_cycles)
        if cycles_used + 2 * eval_cycles > num_cycles:
            eval_cycles = max(1, (num_cycles - cycles_used) // 2)

        if eval_cycles <= 0:
            break

        rate_alpha, rate_beta, comp_regret, comp_time = \
            compare_thresholds(env, alpha, beta, eval_cycles)

        running_regret += comp_regret
        running_time += comp_time

        # Record per-cycle tracking for each evaluation cycle
        for _ in range(2 * eval_cycles):
            cycles_used += 1
            cum_regret_list.append(running_regret)
            cum_time_list.append(running_time)
            arms_list.append(alpha if len(cum_regret_list) % 2 == 1 else beta)
            if cycles_used >= num_cycles:
                break

        # Narrow the interval
        if U - L > 2:
            if rate_beta >= rate_alpha:
                L = alpha
            else:
                U = beta
        else:
            if rate_beta >= rate_alpha:
                L = L + 1
            else:
                U = U - 1

        round_num += 1

    # Phase 2: Commit to best surviving threshold
    committed_tau = (L + U) // 2

    while cycles_used < num_cycles:
        result = simulate_cycle(env, committed_tau)
        cycle_regret = env.best_arm_value * result['time'] - result['revenue']
        running_regret += cycle_regret
        running_time += result['time']
        cycles_used += 1

        cum_regret_list.append(running_regret)
        cum_time_list.append(running_time)
        arms_list.append(committed_tau)

    # Pad if needed
    while len(cum_regret_list) < num_cycles:
        cum_regret_list.append(running_regret)
        cum_time_list.append(running_time)
        arms_list.append(committed_tau)

    return {
        'cum_regret': np.array(cum_regret_list[:num_cycles]),
        'cum_time': np.array(cum_time_list[:num_cycles]),
        'arms': np.array(arms_list[:num_cycles], dtype=int),
    }


def run_trisection_multi(env, num_cycles=500, num_paths=100,
                         cycles_per_comparison=3, seed=0):
    """Run trisection over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_trisection(env, num_cycles=num_cycles,
                             cycles_per_comparison=cycles_per_comparison,
                             seed=seed + i)
        all_regrets[i] = res['cum_regret']
        all_times[i] = res['cum_time']
        all_arms[i] = res['arms']

    return {
        'all_regrets': all_regrets,
        'all_times': all_times,
        'all_arms': all_arms,
        'mean_regret': np.mean(all_regrets, axis=0),
        'mean_time': np.mean(all_times, axis=0),
    }


if __name__ == '__main__':
    env = Environment.family_A(K=50)
    print(f"Oracle: best_arm={env.best_arm}, best_value={env.best_arm_value:.4f}")
    res = run_trisection(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Final time: {res['cum_time'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
