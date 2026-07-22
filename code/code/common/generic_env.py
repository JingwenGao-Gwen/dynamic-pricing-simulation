"""
Generic M/M/1 queue bandit environment.

λ(p, q) = Λ · survival_fn(h_fn(p, q))

  survival_fn(x)  : P(U > x)  – monotone decreasing callable
  h_fn(p, q)      : effective disutility (price + congestion)

Exposes the same interface as LogisticSigmoidEnvironment / Environment so that
all algorithm runners (QOPS, UCB1, Thompson, …) and simulation utilities work
unchanged.
"""

import numpy as np


class GenericQueueEnv:
    """
    Parameters
    ----------
    survival_fn : callable(x) → float in [0,1]
        Survival function of utility distribution; P(U > x).
    h_fn        : callable(p, q) → float
        Effective disutility given price p and queue length q.
    Lambda      : float  – base Poisson arrival intensity
    p_l, p_h    : float  – low / high price
    mu_server   : float  – per-server service rate (single M/M/1 server)
    K           : int    – number of candidate thresholds {0, 1, …, K−1}
    name        : str    – human-readable label (for logging / figure titles)
    """

    def __init__(self, survival_fn, h_fn, Lambda, p_l, p_h, mu_server, K,
                 name=""):
        self._survival_fn = survival_fn
        self._h_fn        = h_fn
        self.Lambda       = Lambda

        # ── attributes expected by existing algorithm code ─────────────────
        self.pc          = p_l
        self.pc_h        = p_h
        self.mu          = mu_server
        self.num_servers = 1
        self.sc          = 0.0      # dummy – not used
        self.K           = K
        self.name        = name

        # ── pre-compute oracle values ──────────────────────────────────────
        self.real_values    = np.array([self._revenue(tau) for tau in range(K)])
        self.best_arm       = int(np.argmax(self.real_values))
        self.best_arm_value = float(self.real_values[self.best_arm])

        # ── revenue gap (for diagnostics) ─────────────────────────────────
        sorted_vals = np.sort(self.real_values)[::-1]
        self.revenue_gap = float(sorted_vals[0] - sorted_vals[1]) \
            if len(sorted_vals) > 1 else 0.0

    # ── public interface ───────────────────────────────────────────────────

    def arrival_rate(self, p, q):
        """True arrival rate λ(p, q) = Λ · P(U > h(p, q))."""
        return self.Lambda * self._survival_fn(self._h_fn(p, max(float(q), 0.0)))

    def service_rate(self, q):
        """M/M/1: μ for q ≥ 1, 0 for q = 0."""
        return 0.0 if q <= 0 else self.mu

    # ── revenue computation ────────────────────────────────────────────────

    def _revenue(self, tau, max_state=200):
        """Steady-state revenue R(τ) via truncated birth-death chain."""
        def price(q):
            return self.pc if q < tau else self.pc_h

        weights = np.zeros(max_state)
        weights[0] = 1.0

        for q in range(max_state - 1):
            p     = price(q)
            lam_q = self.arrival_rate(p, q)
            mu1   = self.service_rate(q + 1)
            if mu1 == 0 or lam_q == 0:
                break
            weights[q + 1] = weights[q] * lam_q / mu1
            if weights[q + 1] < 1e-14:
                weights[q + 2:] = 0.0
                break

        total = weights.sum()
        if total == 0 or not np.isfinite(total):
            return 0.0

        revenue = 0.0
        for q in range(max_state):
            if weights[q] == 0:
                continue
            p     = price(q)
            lam_q = self.arrival_rate(p, q)
            revenue += weights[q] * p * lam_q

        return revenue / total

    # ── delta_t helper for fixed-time QOPS ────────────────────────────────

    def compute_delta_t(self, max_state=200):
        """
        Estimate mean regenerative-cycle time at τ* for calibrating
        the fixed-time window width.

        E[T₀(τ*)] = 1 / (π₀(τ*) · λ₀(τ*))
        """
        tau = self.best_arm

        def price(q):
            return self.pc if q < tau else self.pc_h

        weights = np.zeros(max_state)
        weights[0] = 1.0
        for q in range(max_state - 1):
            p     = price(q)
            lam_q = self.arrival_rate(p, q)
            mu1   = self.service_rate(q + 1)
            if mu1 == 0 or lam_q == 0:
                break
            weights[q + 1] = weights[q] * lam_q / mu1
            if weights[q + 1] < 1e-14:
                weights[q + 2:] = 0.0
                break

        total = weights.sum()
        if total == 0 or not np.isfinite(total):
            return 30.0

        pi0   = weights[0] / total
        p0    = price(0)
        lam0  = self.arrival_rate(p0, 0)
        denom = pi0 * lam0
        if denom <= 0 or not np.isfinite(denom):
            return 30.0
        return 1.0 / denom

    # ── diagnostics ────────────────────────────────────────────────────────

    def info(self):
        delta_t = self.compute_delta_t()
        return (f"{self.name}  K={self.K}  "
                f"tau*={self.best_arm}  R*={self.best_arm_value:.5f}  "
                f"gap={self.revenue_gap:.5f}  delta_t≈{delta_t:.1f}")
