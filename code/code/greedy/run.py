"""Greedy plug-in baseline.

Uses the SAME pooled state-price data as QOPS, but selects the threshold
that maximizes the ESTIMATED revenue (MLE) without any UCB bonus.
Isolates the value of optimism (UCB exploration) in QOPS.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import StateTracker, simulate_cycle, find_best_threshold


def run_greedy(env, num_cycles=500, seed=None):
    """Run greedy plug-in algorithm.

    Same data collection as QOPS (pooled state-price observations),
    but uses MLE rates instead of UCB for threshold selection.

    Args:
        env: Environment instance
        num_cycles: total number of regenerative cycles
        seed: random seed

    Returns:
        dict with 'cum_regret', 'cum_time', 'arms'
    """
    if seed is not None:
        np.random.seed(seed)

    tracker = StateTracker()

    cum_regret = np.zeros(num_cycles)
    cum_time = np.zeros(num_cycles)
    arms = np.zeros(num_cycles, dtype=int)
    running_regret = 0.0
    running_time = 0.0

    for k in range(num_cycles):
        # Threshold selection
        if k == 0:
            tau = 0
        elif k == 1:
            tau = env.K - 1
        else:
            # Greedy: use MLE rates, no UCB bonus
            tau, _ = find_best_threshold(env, tracker, mode='rates')

        # Run one regenerative cycle
        result = simulate_cycle(env, tau, tracker=tracker)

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


def run_greedy_multi(env, num_cycles=500, num_paths=100, seed=0):
    """Run greedy plug-in over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_greedy(env, num_cycles=num_cycles, seed=seed + i)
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
    res = run_greedy(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Final time: {res['cum_time'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
