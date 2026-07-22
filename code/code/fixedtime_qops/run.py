"""
Fixed-Time QOPS.

Instead of waiting for a regenerative cycle (queue returning to state 0),
this variant slices time into fixed windows of width delta_t.  At the end
of each window the UCB+monotone-truncation rule picks the next threshold τ,
exactly as in regenerative QOPS.

Key differences from regenerative QOPS
---------------------------------------
* The queue state is carried over between windows (no reset to 0).
* Each window has the same real duration delta_t.
* Regret per window k  =  R* · delta_t  -  revenue collected in window k.

Choosing delta_t
-----------------
A natural choice is the mean cycle length at the optimal arm τ*,
which makes the two approaches use the same real time per epoch on average.
For the logsig environment (τ*=4) this is ≈ 28–30 time units.
"""

import numpy as np
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.simulation import StateTracker, find_best_threshold


# ─────────────────────────────────────────────────────────────────────────────
# Fixed-time simulation helper
# ─────────────────────────────────────────────────────────────────────────────

def simulate_window(env, tau, delta_t, q_init=0, tracker=None):
    """Run the queue for exactly delta_t time units under threshold tau.

    Starts from queue state q_init (carried over from previous window).
    Records every event to tracker if provided.
    The partial holding time at window end is recorded as a no-arrival
    observation so that it contributes to the denominator of rate estimates.

    Returns
    -------
    dict with:
        'revenue'  : total revenue collected in the window
        'q_final'  : queue state at the end of the window (for next window)
    """
    q = int(q_init)
    total_revenue = 0.0
    elapsed = 0.0

    while elapsed < delta_t:
        price     = env.pc_h if q >= tau else env.pc
        price_idx = 1       if q >= tau else 0

        lam       = env.arrival_rate(price, q)
        mu_q      = env.service_rate(q)
        total_rate = lam + mu_q

        remaining = delta_t - elapsed

        if total_rate <= 0:
            # Absorbing state – record the remaining time as a no-event observation
            if tracker is not None:
                tracker.add_observation(q, price_idx, remaining, 0)
            elapsed = delta_t
            break

        # Draw next event time
        holding_time = np.random.exponential(1.0 / total_rate)

        if holding_time >= remaining:
            # Window closes before the next event
            if tracker is not None:
                tracker.add_observation(q, price_idx, remaining, 0)
            elapsed = delta_t
            break

        # Event occurs inside the window
        is_arrival = 1 if np.random.random() < lam / total_rate else 0

        if tracker is not None:
            tracker.add_observation(q, price_idx, holding_time, is_arrival)

        elapsed += holding_time

        if is_arrival:
            total_revenue += price
            q += 1
        else:
            q = max(0, q - 1)

    return {'revenue': total_revenue, 'q_final': q}


# ─────────────────────────────────────────────────────────────────────────────
# Fixed-time QOPS
# ─────────────────────────────────────────────────────────────────────────────

def run_fixedtime_qops(env, num_intervals=500, delta_t=30.0, seed=None,
                       apply_lam_bar_cap=True):
    """Run Fixed-Time QOPS.

    Algorithm
    ---------
    Interval 1  : τ = 0          (force exploration of low extreme)
    Interval 2  : τ = K-1        (force exploration of high extreme)
    Intervals 3+: τ = argmax of monotone-truncated UCB revenue estimate

    Args
    ----
    env               : Environment (or LogisticSigmoidEnvironment)
    num_intervals     : number of fixed-time windows
    delta_t           : window width (time units); choose ≈ mean cycle time at τ*
    seed              : random seed
    apply_lam_bar_cap : if False, skip the lam_bar cap on visited UCB estimates
                        (ablation; mirrors the same flag in regenerative QOPS)

    Returns
    -------
    dict with arrays of length num_intervals:
        'cum_regret' : cumulative regret after each window
        'cum_time'   : cumulative real time after each window  (= k * delta_t)
        'arms'       : threshold selected for each window
    """
    if seed is not None:
        np.random.seed(seed)

    tracker = StateTracker()
    rad = 1.5 * np.log(max(num_intervals, 3))   # same rule as regenerative QOPS

    cum_regret = np.zeros(num_intervals)
    cum_time   = np.zeros(num_intervals)
    arms       = np.zeros(num_intervals, dtype=int)

    running_regret = 0.0
    q = 0   # queue state carried across windows

    for k in range(num_intervals):
        # ── threshold selection ──────────────────────────────────────────────
        if k == 0:
            tau = 0
        elif k == 1:
            tau = env.K - 1
        else:
            tau, _ = find_best_threshold(env, tracker, mode='non_inc_ucb', rad=rad,
                                         apply_lam_bar_cap=apply_lam_bar_cap)

        # ── run for exactly delta_t time units ──────────────────────────────
        result = simulate_window(env, tau, delta_t, q_init=q, tracker=tracker)
        q = result['q_final']

        # ── regret: R* · Δt  −  revenue ─────────────────────────────────────
        window_regret   = env.best_arm_value * delta_t - result['revenue']
        running_regret += window_regret

        cum_regret[k] = running_regret
        cum_time[k]   = (k + 1) * delta_t
        arms[k]       = tau

    return {
        'cum_regret': cum_regret,
        'cum_time':   cum_time,
        'arms':       arms,
    }


def run_fixedtime_qops_multi(env, num_intervals=500, num_paths=100,
                              delta_t=30.0, seed=0, apply_lam_bar_cap=True):
    """Run Fixed-Time QOPS over multiple independent paths."""
    all_regrets = np.zeros((num_paths, num_intervals))
    all_times   = np.zeros((num_paths, num_intervals))
    all_arms    = np.zeros((num_paths, num_intervals), dtype=int)

    for i in range(num_paths):
        res = run_fixedtime_qops(env, num_intervals=num_intervals,
                                  delta_t=delta_t, seed=seed + i,
                                  apply_lam_bar_cap=apply_lam_bar_cap)
        all_regrets[i] = res['cum_regret']
        all_times[i]   = res['cum_time']
        all_arms[i]    = res['arms']

    return {
        'all_regrets': all_regrets,
        'all_times':   all_times,
        'all_arms':    all_arms,
        'mean_regret': np.mean(all_regrets, axis=0),
        'mean_time':   np.mean(all_times,   axis=0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from common.logistic_env import LogisticSigmoidEnvironment

    env = LogisticSigmoidEnvironment.logistic_sigmoid(K=50)
    print(f"best_arm={env.best_arm}  R*={env.best_arm_value:.4f}")

    res = run_fixedtime_qops(env, num_intervals=200, delta_t=30.0, seed=42)
    print(f"Final regret : {res['cum_regret'][-1]:.2f}")
    print(f"Final time   : {res['cum_time'][-1]:.1f}")
    print(f"Last 10 arms : {res['arms'][-10:]}")
