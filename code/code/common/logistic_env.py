"""
Logistic + Sigmoid demand environment for M/M/1 queue bandit.

Arrival rate: λ(p, q) = Λ · P(U > h(p, q))
  where U ~ Logistic(μ_U, s_U)
  and   h(p, q) = p + h_lin·q + Δ·σ((q − q₀)/s_σ)

Matches the interface of common.environment.Environment so that all
existing algorithm runners (QOPS, UCB1, Thompson, …) work unchanged.
"""

import math
import numpy as np


class LogisticSigmoidEnvironment:
    """
    Parameters
    ----------
    Lambda     : float  – base arrival intensity
    p_l, p_h   : float  – low / high price
    mu_server  : float  – per-server service rate (single server)
    muU, sU    : float  – Logistic utility distribution parameters
    h_lin      : float  – linear queue-congestion coefficient in h(p,q)
    Delta      : float  – sigmoid jump amplitude in h(p,q)
    q0, s_sig  : float  – sigmoid inflection point and scale
    K          : int    – number of candidate thresholds {0, 1, …, K−1}
    """

    def __init__(self,
                 Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
                 muU=1.7, sU=0.4,
                 h_lin=0.01, Delta=1.0, q0=8.0, s_sig=2.0,
                 K=50):
        # Public attributes expected by existing algorithm code
        self.pc         = p_l
        self.pc_h       = p_h
        self.mu         = mu_server
        self.num_servers = 1
        self.sc         = 0.0   # dummy – not used by logistic model
        self.K          = K

        # Demand model parameters (kept for env_info / inspection)
        self.Lambda  = Lambda
        self.muU     = muU
        self.sU      = sU
        self.h_lin   = h_lin
        self.Delta   = Delta
        self.q0      = q0
        self.s_sig   = s_sig

        # Pre-compute oracle values for all K candidate thresholds
        self.real_values    = np.array([self._revenue(tau) for tau in range(K)])
        self.best_arm       = int(np.argmax(self.real_values))
        self.best_arm_value = float(self.real_values[self.best_arm])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _logistic_survival(self, x):
        """P(U > x) for U ~ Logistic(μ_U, s_U)."""
        z = (x - self.muU) / self.sU
        if z >  50: return 0.0
        if z < -50: return 1.0
        return 1.0 / (1.0 + math.exp(z))

    @staticmethod
    def _sigmoid(x):
        if x >  50: return 1.0
        if x < -50: return 0.0
        return 1.0 / (1.0 + math.exp(-x))

    def _h(self, p, q):
        return (p
                + self.h_lin * q
                + self.Delta * self._sigmoid((q - self.q0) / self.s_sig))

    # ------------------------------------------------------------------
    # Public interface  (mirrors common.environment.Environment)
    # ------------------------------------------------------------------

    def arrival_rate(self, p, q):
        """True arrival rate λ(p, q) = Λ · P(U > h(p, q))."""
        return self.Lambda * self._logistic_survival(
            self._h(p, max(float(q), 0.0))
        )

    def service_rate(self, q):
        """M/M/1 service rate: μ for q ≥ 1, 0 for q = 0."""
        return 0.0 if q <= 0 else self.mu

    def _revenue(self, tau, max_state=200):
        """Steady-state revenue R(τ) via birth-death chain truncated at max_state."""
        def price(q):
            return self.pc if q < tau else self.pc_h

        weights = np.zeros(max_state)
        weights[0] = 1.0

        for q in range(max_state - 1):
            p      = price(q)
            lam_q  = self.arrival_rate(p, q)
            mu_nxt = self.service_rate(q + 1)
            if mu_nxt == 0 or lam_q == 0:
                break
            weights[q + 1] = weights[q] * lam_q / mu_nxt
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

    # ------------------------------------------------------------------
    # Convenience factory – same signature style as Environment
    # ------------------------------------------------------------------

    @staticmethod
    def logistic_sigmoid(K=50):
        """Instance A – well-separated gap (Delta=1.0, gap≈0.0044).
        Cell-0 Case D from Revised cases.ipynb."""
        return LogisticSigmoidEnvironment(
            Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
            muU=1.7, sU=0.4,
            h_lin=0.01, Delta=1.0, q0=8.0, s_sig=2.0,
            K=K
        )

    @staticmethod
    def logistic_sigmoid_nearcrit(K=50):
        """Instance B – near-critical (Delta=0.5, gap≈0.0009, ~5x smaller).
        Weaker sigmoid congestion → flatter revenue landscape near τ*."""
        return LogisticSigmoidEnvironment(
            Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
            muU=1.7, sU=0.4,
            h_lin=0.01, Delta=0.5, q0=8.0, s_sig=2.0,
            K=K
        )
