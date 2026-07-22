"""QOPS without lam_bar upper-bound cap on visited UCB estimates.

Regenerative-cycle QOPS with monotone truncation + pooling; only disables
``np.minimum(ucb, lam_bar)`` on visited (q, price) cells. Unvisited optimism
still uses lam_bar.

Thin wrapper around ``qops.run.run_qops`` / ``run_qops_multi`` with
``apply_lam_bar_cap=False``. Isolates Assumption-3 style UCB capping.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from qops.run import run_qops, run_qops_multi


def run_qops_no_lambar_cap(env, num_cycles=500, seed=None):
    """Regenerative QOPS with ``apply_lam_bar_cap=False``."""
    return run_qops(env, num_cycles=num_cycles, seed=seed,
                    apply_lam_bar_cap=False)


def run_qops_no_lambar_cap_multi(env, num_cycles=500, num_paths=100, seed=0):
    """Multi-path wrapper."""
    return run_qops_multi(env, num_cycles=num_cycles, num_paths=num_paths,
                          seed=seed, apply_lam_bar_cap=False)
