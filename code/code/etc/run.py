"""Explore-Then-Commit (ETC) baseline.

Phase 1: Explore each of the K arms for m cycles each.
Phase 2: Commit to the arm with the highest average reward rate
for all remaining cycles.

Total exploration budget: m*K cycles. A simple baseline showing
the cost of uniform non-adaptive exploration.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import simulate_cycle


def run_etc(env, num_cycles=500, explore_per_arm=None, seed=None):
    """Run Explore-Then-Commit.

    Args:
        env: Environment instance
        num_cycles: total number of regenerative cycles
        explore_per_arm: cycles per arm in exploration phase
            (default: max(1, num_cycles // (2*K)) — half budget for exploration)
        seed: random seed

    Returns:
        dict with 'cum_regret', 'cum_time', 'arms'
    """
    if seed is not None:
        np.random.seed(seed)

    K = env.K
    if explore_per_arm is None:
        explore_per_arm = max(1, num_cycles // (2 * K))

    explore_budget = min(explore_per_arm * K, num_cycles)

    arm_total_reward_rate = np.zeros(K)
    arm_counts = np.zeros(K)

    cum_regret = np.zeros(num_cycles)
    cum_time = np.zeros(num_cycles)
    arms = np.zeros(num_cycles, dtype=int)
    running_regret = 0.0
    running_time = 0.0

    for k in range(num_cycles):
        if k < explore_budget:
            # Exploration phase: round-robin
            tau = k % K
        else:
            if k == explore_budget:
                # Commit: pick the best arm
                arm_avg = arm_total_reward_rate / np.maximum(arm_counts, 1)
                committed_arm = int(np.argmax(arm_avg))
            tau = committed_arm

        result = simulate_cycle(env, tau)

        # Update arm statistics (only during exploration)
        if k < explore_budget and result['time'] > 0:
            arm_total_reward_rate[tau] += result['revenue'] / result['time']
            arm_counts[tau] += 1

        cycle_regret = env.best_arm_value * result['time'] - result['revenue']
        running_regret += cycle_regret
        running_time += result['time']

        cum_regret[k] = running_regret
        cum_time[k] = running_time
        arms[k] = tau

    return {
        'cum_regret': cum_regret,
        'cum_time': cum_time,
        'arms': arms,
    }


def run_etc_multi(env, num_cycles=500, num_paths=100, explore_per_arm=None,
                  seed=0):
    """Run ETC over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_etc(env, num_cycles=num_cycles,
                      explore_per_arm=explore_per_arm, seed=seed + i)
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
    res = run_etc(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
