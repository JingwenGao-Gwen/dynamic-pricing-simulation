"""Arm-wise UCB1 baseline.

Each threshold tau is treated as an independent arm.
One pull = one regenerative cycle with that threshold.
Reward = cycle-average revenue rate (revenue / time).
No pooling across arms, no structural assumptions.
Expected regret: O(sqrt(KT) log T).
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import simulate_cycle


def run_ucb1(env, num_cycles=500, ucb_c=0.5, seed=None):
    """Run arm-wise UCB1.

    Args:
        env: Environment instance
        num_cycles: total number of regenerative cycles
        ucb_c: exploration constant
        seed: random seed

    Returns:
        dict with 'cum_regret', 'cum_time', 'arms'
    """
    if seed is not None:
        np.random.seed(seed)

    K = env.K
    arm_counts = np.zeros(K)
    arm_total_reward = np.zeros(K)  # sum of (revenue / time) across pulls

    cum_regret = np.zeros(num_cycles)
    cum_time = np.zeros(num_cycles)
    arms = np.zeros(num_cycles, dtype=int)
    running_regret = 0.0
    running_time = 0.0

    for k in range(num_cycles):
        # Arm selection
        if k < K:
            # Initial exploration: play each arm once
            tau = k
        else:
            # UCB selection
            arm_avg = arm_total_reward / np.maximum(arm_counts, 1)
            ucb_bonus = ucb_c * np.sqrt(np.log(k) / np.maximum(arm_counts, 1))
            ucb_values = arm_avg + ucb_bonus
            tau = int(np.argmax(ucb_values))

        # Run one regenerative cycle
        result = simulate_cycle(env, tau)

        # Update arm statistics
        if result['time'] > 0:
            avg_revenue_rate = result['revenue'] / result['time']
        else:
            avg_revenue_rate = 0.0
        arm_counts[tau] += 1
        arm_total_reward[tau] += avg_revenue_rate

        # Track regret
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


def run_ucb1_multi(env, num_cycles=500, num_paths=100, ucb_c=0.5, seed=0):
    """Run UCB1 over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_ucb1(env, num_cycles=num_cycles, ucb_c=ucb_c, seed=seed + i)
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
    res = run_ucb1(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Final time: {res['cum_time'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
