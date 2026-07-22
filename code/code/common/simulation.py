import numpy as np
from .environment import Environment


class StateTracker:
    """Tracks per-state, per-price sufficient statistics for arrival rate estimation.

    For each (state q, price regime s in {low, high}), maintains:
      - n_visits: number of transition events observed
      - total_holding: total holding time (sum of inter-event times)
      - total_arrivals: number of upward jumps (arrivals)
    """

    def __init__(self, max_state=300):
        self.max_state = max_state
        # Sufficient statistics: [max_state, 2] where index 0=low, 1=high
        self.n_visits = np.zeros((max_state, 2), dtype=np.int64)
        self.total_holding = np.zeros((max_state, 2))
        self.total_arrivals = np.zeros((max_state, 2), dtype=np.int64)

    def add_observation(self, q, price_idx, holding_time, is_arrival):
        """Record one transition event.

        Args:
            q: queue state where the event occurred
            price_idx: 0 for low price, 1 for high price
            holding_time: time spent in state q before this event
            is_arrival: 1 if upward jump (arrival), 0 if downward (service)
        """
        if q >= self.max_state:
            return
        self.n_visits[q, price_idx] += 1
        self.total_holding[q, price_idx] += holding_time
        self.total_arrivals[q, price_idx] += is_arrival

    def get_rate_estimates(self):
        """Return MLE arrival rate estimates for all (state, price) pairs."""
        rates = np.zeros((self.max_state, 2))
        for s in range(2):
            mask = self.total_holding[:, s] > 0
            rates[mask, s] = self.total_arrivals[mask, s] / self.total_holding[mask, s]
        return rates

    def get_ucb_estimates(self, rad, lam_bar=4.0, apply_lam_bar_cap=True):
        """Return UCB arrival rate estimates: hat_lambda + sqrt(rad / n_visits).

        Args:
            rad: exploration radius (typically 1.5 * log(T))
            lam_bar: known upper bound on arrival rates (Assumption 3 in paper)
            apply_lam_bar_cap: if True, cap visited UCB at lam_bar and use lam_bar
                for unvisited optimism. If False, visited UCB is uncapped (ablation);
                unvisited states still use lam_bar as optimistic default.
        """
        rates = self.get_rate_estimates()
        ucb = rates.copy()
        for s in range(2):
            mask = self.n_visits[:, s] > 0
            ucb[mask, s] += np.sqrt(rad / self.n_visits[mask, s])
            if apply_lam_bar_cap:
                ucb[mask, s] = np.minimum(ucb[mask, s], lam_bar)
            ucb[~mask, s] = lam_bar
        return ucb

    def get_non_inc_ucb_estimates(self, rad, lam_bar=4.0, apply_lam_bar_cap=True):
        """Return monotone-truncated UCB estimates (non-increasing in q)."""
        ucb = self.get_ucb_estimates(rad, lam_bar=lam_bar,
                                    apply_lam_bar_cap=apply_lam_bar_cap)
        return make_non_increasing_2d(ucb)


def make_non_increasing_2d(arr):
    """Enforce non-increasing constraint along axis 0 for each column."""
    out = arr.copy()
    for s in range(out.shape[1]):
        for q in range(1, out.shape[0]):
            if out[q, s] > out[q - 1, s]:
                out[q, s] = out[q - 1, s]
    return out


def simulate_cycle(env, tau, tracker=None, max_time=10000.0):
    """Simulate one regenerative cycle starting and ending at state 0.

    The cycle begins at q=0. Since service rate at q=0 is 0, the first event
    is always an arrival. The cycle ends when q returns to 0.

    Args:
        env: Environment instance
        tau: threshold policy (charge high price when q >= tau)
        tracker: StateTracker to record observations (None = no tracking)
        max_time: safety cap on cycle duration

    Returns:
        dict with keys:
            'revenue': total revenue collected during the cycle
            'time': total time elapsed during the cycle
            'max_q': maximum queue length reached
    """
    q = 0
    total_revenue = 0.0
    total_time = 0.0
    max_q = 0
    started = False  # track whether we've left state 0

    while total_time < max_time:
        # Determine price regime
        if q >= tau:
            price = env.pc_h
            price_idx = 1
        else:
            price = env.pc
            price_idx = 0

        lam = env.arrival_rate(price, q)
        mu_q = env.service_rate(q)
        total_rate = lam + mu_q

        if total_rate <= 0:
            break

        # Generate next event
        holding_time = np.random.exponential(1.0 / total_rate)
        is_arrival = 1 if np.random.random() < lam / total_rate else 0

        # Record revenue: price charged per arrival
        if is_arrival:
            total_revenue += price

        # Record observation for learning algorithms
        if tracker is not None:
            tracker.add_observation(q, price_idx, holding_time, is_arrival)

        total_time += holding_time

        # State transition
        if is_arrival:
            q += 1
            max_q = max(max_q, q)
            started = True
        else:
            q -= 1

        # Check regeneration: returned to state 0 after having left
        if q == 0 and started:
            break

    return {
        'revenue': total_revenue,
        'time': total_time,
        'max_q': max_q,
    }


def _precompute_service_rates(env, n):
    """Precompute service rates for states 1..n."""
    return np.array([env.service_rate(q) for q in range(n + 1)])


def compute_revenue_from_estimates(env, tau, rates, max_state=None,
                                   _mu_cache=None):
    """Compute steady-state revenue using estimated arrival rates.

    Args:
        env: Environment instance (for service rates)
        tau: threshold policy
        rates: array of shape (M, 2), rates[:, 0] = low, rates[:, 1] = high
        max_state: truncation (default: min(100, rates.shape[0]))
        _mu_cache: precomputed service rates array (optional speedup)

    Returns:
        Estimated revenue rate under threshold tau.
    """
    if max_state is None:
        max_state = min(100, rates.shape[0])

    # Build weights using the birth-death chain
    weights = np.empty(max_state)
    weights[0] = 1.0
    effective_len = max_state

    for q in range(max_state - 1):
        s = 0 if q < tau else 1
        lam_q = rates[q, s]
        mu_next = _mu_cache[q + 1] if _mu_cache is not None else env.service_rate(q + 1)
        if mu_next <= 0 or lam_q <= 0:
            effective_len = q + 1
            break
        weights[q + 1] = weights[q] * lam_q / mu_next
        if weights[q + 1] < 1e-15:
            effective_len = q + 2
            break

    w = weights[:effective_len]
    total_weight = w.sum()
    if total_weight <= 0:
        return 0.0

    # Compute revenue: sum of weights[q] * price * rate
    revenue = 0.0
    t = min(tau, effective_len)
    # Low-price states: 0..tau-1
    if t > 0:
        revenue += np.dot(w[:t], rates[:t, 0]) * env.pc
    # High-price states: tau..end
    if t < effective_len:
        revenue += np.dot(w[t:], rates[t:effective_len, 1]) * env.pc_h

    return revenue / total_weight


def find_best_threshold(env, tracker, mode='non_inc_ucb', rad=None,
                        apply_lam_bar_cap=True):
    """Find the threshold that maximizes estimated revenue.

    Args:
        env: Environment instance
        tracker: StateTracker with accumulated observations
        mode: 'rates' (MLE), 'ucb' (raw UCB), 'non_inc_ucb' (monotone UCB)
        rad: exploration radius for UCB modes
        apply_lam_bar_cap: passed to UCB modes; set False to disable lam_bar cap

    Returns:
        (best_tau, all_values) where all_values[tau] = estimated revenue for tau
    """
    if mode == 'rates':
        rates = tracker.get_rate_estimates()
    elif mode == 'ucb':
        rates = tracker.get_ucb_estimates(rad, apply_lam_bar_cap=apply_lam_bar_cap)
    elif mode == 'non_inc_ucb':
        rates = tracker.get_non_inc_ucb_estimates(
            rad, apply_lam_bar_cap=apply_lam_bar_cap)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    max_state = min(100, rates.shape[0])
    mu_cache = _precompute_service_rates(env, max_state)

    values = np.array([
        compute_revenue_from_estimates(env, tau, rates, max_state, mu_cache)
        for tau in range(env.K)
    ])

    best_tau = int(np.argmax(values))
    return best_tau, values
