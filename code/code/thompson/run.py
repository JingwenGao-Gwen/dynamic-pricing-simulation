"""Arm-wise Thompson Sampling baseline.

Each threshold tau is an independent arm. Maintains a Normal posterior
on the mean reward rate for each arm. Samples from posteriors and plays
the arm with the highest sample.
No pooling, no structural assumptions.
Expected regret: O(sqrt(KT) log T).
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.environment import Environment
from common.simulation import simulate_cycle


def run_thompson(env, num_cycles=500, seed=None):
    """Run arm-wise Thompson Sampling.

    Uses Normal-Normal conjugate model:
      Prior: N(mu_0, sigma_0^2) with mu_0=0, sigma_0^2 large
      After n observations with sample mean x_bar and sample var s^2:
        Posterior mean = x_bar (dominated by data for n >= 2)
        Posterior var = s^2 / n

    Args:
        env: Environment instance
        num_cycles: total number of regenerative cycles
        seed: random seed

    Returns:
        dict with 'cum_regret', 'cum_time', 'arms'
    """
    if seed is not None:
        np.random.seed(seed)

    K = env.K
    arm_counts = np.zeros(K)
    arm_sum = np.zeros(K)       # sum of reward rates
    arm_sum_sq = np.zeros(K)    # sum of squared reward rates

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
            # Thompson Sampling: sample from posterior for each arm
            samples = np.zeros(K)
            for a in range(K):
                n = arm_counts[a]
                if n < 2:
                    samples[a] = np.random.normal(0, 10.0)
                else:
                    mean = arm_sum[a] / n
                    var = (arm_sum_sq[a] / n - mean ** 2)
                    var = max(var, 1e-6)  # numerical floor
                    samples[a] = np.random.normal(mean, np.sqrt(var / n))
            tau = int(np.argmax(samples))

        # Run one regenerative cycle
        result = simulate_cycle(env, tau)

        # Update arm statistics
        if result['time'] > 0:
            reward_rate = result['revenue'] / result['time']
        else:
            reward_rate = 0.0
        arm_counts[tau] += 1
        arm_sum[tau] += reward_rate
        arm_sum_sq[tau] += reward_rate ** 2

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


def run_thompson_multi(env, num_cycles=500, num_paths=100, seed=0):
    """Run Thompson Sampling over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_cycles))
    all_times = np.zeros((num_paths, num_cycles))
    all_arms = np.zeros((num_paths, num_cycles), dtype=int)

    for i in range(num_paths):
        res = run_thompson(env, num_cycles=num_cycles, seed=seed + i)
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
    res = run_thompson(env, num_cycles=200, seed=42)
    print(f"Final regret: {res['cum_regret'][-1]:.2f}")
    print(f"Final time: {res['cum_time'][-1]:.2f}")
    print(f"Last 10 arms: {res['arms'][-10:]}")
