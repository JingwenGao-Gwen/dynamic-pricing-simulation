"""Epsilon-Greedy baseline.

With probability epsilon, explore a uniformly random arm.
With probability 1-epsilon, exploit the arm with the highest
observed average reward rate.

Uses decaying epsilon = min(1, c*K / t) following the standard
schedule that balances exploration and exploitation.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import simulate_cycle


def run_epsilon_greedy(env, num_cycles=500, eps_c=1.0, seed=None):
    """Run epsilon-greedy with decaying epsilon.

    epsilon_t = min(1, eps_c * K / t)

    Args:
        env: Environment instance
        num_cycles: total number of regenerative cycles
        eps_c: exploration constant (higher = more exploration)
        seed: random seed

    Returns:
        dict with 'cum_regret', 'cum_time', 'arms'
    """
    if seed is not None:
        np.random.seed(seed)

    K = env.K
    arm_counts = np.zeros(K)
    arm_total_reward = np.zeros(K)

    cum_regret = np.zeros(num_cycles)
    cum_time = np.zeros(num_cycles)
    arms = np.zeros(num_cycles, dtype=int)
    running_regret = 0.0
    running_time = 0.0

    for k in range(num_cycles):
        t = k + 1
        epsilon = min(1.0, eps_c * K / t)

        if np.random.random() < epsilon:
            # Explore: random arm
            tau = np.random.randint(K)
        else:
            # Exploit: best observed arm
            if np.any(arm_counts > 0):
                arm_avg = arm_total_reward / np.maximum(arm_counts, 1)
                # Break ties randomly among arms that have been tried
                tried = arm_counts > 0
                arm_avg[~tried] = -np.inf
                tau = int(np.argmax(arm_avg))
            else:
                tau = np.random.randint(K)

        result = simulate_cycle(env, tau)

        if result['time'] > 0:
            arm_total_reward[tau] += result['revenue'] / result['time']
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


def run_epsilon_greedy_multi(env, num_cycles=500, num_paths=100,
                              eps_c=1.0, seed=0):
    """Run epsilon-greedy over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_epsilon_greedy(env, num_cycles=num_cycles,
                                 eps_c=eps_c, seed=seed + i)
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
    res = run_epsilon_greedy(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
