"""QOPS: Queueing-aware Online Price Surge.

Uses pooled state-price data, UCB with monotone truncation,
and regenerative cycles. Regret scales as O(sqrt(T) log T),
independent of K.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import StateTracker, simulate_cycle, find_best_threshold


def run_qops(env, num_cycles=500, seed=None, apply_lam_bar_cap=True):
    """Run QOPS for a given number of regenerative cycles.

    Algorithm:
      1. Cycles 1 and 2: explore tau=0 and tau=K-1
      2. For each subsequent cycle:
         a. Construct monotone-truncated UCB estimates from pooled data
         b. Select tau maximizing estimated revenue (optimistic)
         c. Run one regenerative cycle with that tau
         d. Pool all state-price observations

    Args:
        env: Environment instance
        num_cycles: total number of regenerative cycles
        seed: random seed for reproducibility
        apply_lam_bar_cap: if False, do not cap visited UCB at lam_bar (ablation).

    Returns:
        dict with:
            'cum_regret': array of cumulative regret after each cycle
            'cum_time': array of cumulative time after each cycle
            'arms': array of selected thresholds per cycle
    """
    if seed is not None:
        np.random.seed(seed)

    tracker = StateTracker()
    rad = 1.5 * np.log(max(num_cycles, 3))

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
            tau, _ = find_best_threshold(
                env, tracker, mode='non_inc_ucb', rad=rad,
                apply_lam_bar_cap=apply_lam_bar_cap)

        # Run one regenerative cycle
        result = simulate_cycle(env, tau, tracker=tracker)

        # Track regret: R* * cycle_time - cycle_revenue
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


def run_qops_multi(env, num_cycles=500, num_paths=100, seed=0,
                   apply_lam_bar_cap=True):
    """Run QOPS over multiple independent paths.

    Returns:
        dict with arrays of shape (num_paths, num_cycles):
            'all_regrets', 'all_times', 'all_arms'
        and summary arrays:
            'mean_regret', 'mean_time'
    """
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_qops(env, num_cycles=num_cycles, seed=seed + i,
                       apply_lam_bar_cap=apply_lam_bar_cap)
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
    res = run_qops(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Final time: {res['cum_time'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
