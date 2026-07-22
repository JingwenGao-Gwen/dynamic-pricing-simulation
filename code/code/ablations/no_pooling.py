"""QOPS without cross-threshold pooling.

Each threshold maintains its own StateTracker. Observations from cycle k
(played with threshold tau_k) only update the tracker for tau_k.
Revenue estimation for threshold tau uses only tau's own tracker.
Isolates the contribution of data pooling.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import (StateTracker, simulate_cycle,
                                find_best_threshold,
                                compute_revenue_from_estimates)


def run_qops_no_pooling(env, num_cycles=500, seed=None):
    """Run QOPS without pooling: each threshold has its own tracker."""
    if seed is not None:
        np.random.seed(seed)

    K = env.K
    # Separate tracker for each threshold
    trackers = [StateTracker() for _ in range(K)]
    rad = 1.5 * np.log(max(num_cycles, 3))

    cum_regret = np.zeros(num_cycles)
    cum_time = np.zeros(num_cycles)
    arms = np.zeros(num_cycles, dtype=int)
    running_regret = 0.0
    running_time = 0.0

    for k in range(num_cycles):
        if k == 0:
            tau = 0
        elif k == 1:
            tau = env.K - 1
        else:
            # Evaluate each threshold using its own tracker
            values = np.zeros(K)
            for t in range(K):
                if trackers[t].n_visits.sum() == 0:
                    values[t] = float('inf')  # optimistic for unvisited
                else:
                    rates = trackers[t].get_non_inc_ucb_estimates(rad)
                    values[t] = compute_revenue_from_estimates(env, t, rates)
            tau = int(np.argmax(values))

        # Run one regenerative cycle, only recording to this threshold's tracker
        result = simulate_cycle(env, tau, tracker=trackers[tau])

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


def run_qops_no_pooling_multi(env, num_cycles=500, num_paths=100, seed=0):
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_qops_no_pooling(env, num_cycles=num_cycles, seed=seed + i)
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
    res = run_qops_no_pooling(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
