"""Successive Elimination baseline.

Maintains a set of active arms. In each round, plays all active arms
once, then eliminates any arm whose UCB is below the LCB of the
current best arm. Continues until one arm remains or the budget
is exhausted.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import simulate_cycle


def run_successive_elim(env, num_cycles=500, ucb_c=0.5, seed=None):
    """Run Successive Elimination.

    Args:
        env: Environment instance
        num_cycles: total number of regenerative cycles
        ucb_c: confidence bound constant
        seed: random seed

    Returns:
        dict with 'cum_regret', 'cum_time', 'arms'
    """
    if seed is not None:
        np.random.seed(seed)

    K = env.K
    active_arms = list(range(K))
    arm_counts = np.zeros(K)
    arm_total_reward = np.zeros(K)

    cum_regret = np.zeros(num_cycles)
    cum_time = np.zeros(num_cycles)
    arms_arr = np.zeros(num_cycles, dtype=int)
    running_regret = 0.0
    running_time = 0.0
    k = 0

    while k < num_cycles:
        if len(active_arms) == 1:
            # Only one arm left: commit
            tau = active_arms[0]
            result = simulate_cycle(env, tau)
            if result['time'] > 0:
                arm_total_reward[tau] += result['revenue'] / result['time']
                arm_counts[tau] += 1
            cycle_regret = env.best_arm_value * result['time'] - result['revenue']
            running_regret += cycle_regret
            running_time += result['time']
            cum_regret[k] = running_regret
            cum_time[k] = running_time
            arms_arr[k] = tau
            k += 1
            continue

        # Play each active arm once
        for tau in list(active_arms):
            if k >= num_cycles:
                break
            result = simulate_cycle(env, tau)
            if result['time'] > 0:
                arm_total_reward[tau] += result['revenue'] / result['time']
                arm_counts[tau] += 1

            cycle_regret = env.best_arm_value * result['time'] - result['revenue']
            running_regret += cycle_regret
            running_time += result['time']
            cum_regret[k] = running_regret
            cum_time[k] = running_time
            arms_arr[k] = tau
            k += 1

        # Elimination step
        if len(active_arms) > 1:
            t = np.sum(arm_counts[active_arms])
            bonus = lambda n: ucb_c * np.sqrt(np.log(max(t, 2)) / max(n, 1))

            # Find the arm with highest LCB among active arms
            best_lcb = -np.inf
            for a in active_arms:
                if arm_counts[a] > 0:
                    avg = arm_total_reward[a] / arm_counts[a]
                    lcb = avg - bonus(arm_counts[a])
                    if lcb > best_lcb:
                        best_lcb = lcb

            # Eliminate arms whose UCB is below best LCB
            new_active = []
            for a in active_arms:
                if arm_counts[a] > 0:
                    avg = arm_total_reward[a] / arm_counts[a]
                    ucb = avg + bonus(arm_counts[a])
                    if ucb >= best_lcb:
                        new_active.append(a)
                else:
                    new_active.append(a)
            if len(new_active) > 0:
                active_arms = new_active

    return {
        'cum_regret': cum_regret,
        'cum_time': cum_time,
        'arms': arms_arr,
    }


def run_successive_elim_multi(env, num_cycles=500, num_paths=100,
                               ucb_c=0.5, seed=0):
    """Run Successive Elimination over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_successive_elim(env, num_cycles=num_cycles,
                                  ucb_c=ucb_c, seed=seed + i)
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
    res = run_successive_elim(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
