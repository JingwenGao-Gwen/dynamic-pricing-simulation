import numpy as np


class Environment:
    """Configurable M/M/S queue environment with threshold-based surge pricing."""

    def __init__(self, sc=0.1, pc=1.0, ec=1.0, mu=2.0, num_servers=1, K=50):
        self.sc = sc
        self.pc = pc
        self.ec = ec
        self.pc_h = pc + ec
        self.mu = mu
        self.num_servers = num_servers
        self.K = K  # number of candidate thresholds: 0, 1, ..., K-1

        # Precompute oracle values
        self.real_values = np.array([self._revenue(tau) for tau in range(K)])
        self.best_arm = int(np.argmax(self.real_values))
        self.best_arm_value = float(self.real_values[self.best_arm])

    def arrival_rate(self, p, q):
        """State- and price-dependent arrival rate: lambda(p, q) = 4 / (p + sc*q)^2."""
        return 4.0 / (p + self.sc * max(q, 0)) ** 2

    def service_rate(self, q):
        """Service rate at queue length q: min(q, S) * mu."""
        if q <= 0:
            return 0.0
        return min(q, self.num_servers) * self.mu

    def _revenue(self, tau, max_state=300):
        """Compute steady-state revenue under threshold policy tau."""
        # Build birth-death chain weights
        weights = np.zeros(max_state)
        weights[0] = 1.0
        for q in range(max_state - 1):
            price = self.pc if q < tau else self.pc_h
            lam_q = self.arrival_rate(price, q)
            mu_next = self.service_rate(q + 1)
            if mu_next == 0:
                break
            weights[q + 1] = weights[q] * lam_q / mu_next

        total_weight = np.sum(weights)
        if total_weight == 0:
            return 0.0

        revenue = 0.0
        for q in range(max_state):
            price = self.pc if q < tau else self.pc_h
            lam_q = self.arrival_rate(price, q)
            revenue += weights[q] * price * lam_q

        return revenue / total_weight

    # --- Factory methods for instance families ---

    @staticmethod
    def family_A(K=50):
        """Standard unimodal instance with well-separated gap."""
        return Environment(sc=0.1, pc=1.0, ec=1.0, mu=2.0, num_servers=1, K=K)

    @staticmethod
    def family_B(K=50):
        """Near-critical instance with small price gap."""
        return Environment(sc=0.1, pc=1.0, ec=0.3, mu=2.0, num_servers=1, K=K)

    @staticmethod
    def family_C(num_servers, K=50, total_service_rate=2.0):
        """Multi-server scaling instance with fixed total service capacity.

        The per-server rate is mu = total_service_rate / S, so that the
        saturated service rate S*mu is the same across different S values.
        This isolates the effect of parallelism from total capacity.
        """
        mu = total_service_rate / num_servers
        return Environment(sc=0.1, pc=1.0, ec=1.0, mu=mu,
                           num_servers=num_servers, K=K)

    @staticmethod
    def family_D(K=50):
        """Flat-plateau instance: 2 servers, slow queue sensitivity, small
        price gap creates ~15 near-optimal thresholds (gap < 0.02).
        Trisection struggles because noisy comparisons cannot reliably
        distinguish close thresholds. Short regenerative cycles."""
        return Environment(sc=0.03, pc=1.0, ec=0.5, mu=2.0,
                           num_servers=2, K=K)
