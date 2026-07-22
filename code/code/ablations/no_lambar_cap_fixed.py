"""Fixed-Time QOPS without lam_bar upper-bound cap on visited UCB estimates.

Thin wrapper around ``fixedtime_qops.run`` with ``apply_lam_bar_cap=False``.
Mirrors ``ablations.no_lambar_cap`` for the regenerative variant.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from fixedtime_qops.run import run_fixedtime_qops, run_fixedtime_qops_multi


def run_qops_fixed_nocap(env, num_intervals=500, delta_t=30.0, seed=None):
    """Fixed-Time QOPS with ``apply_lam_bar_cap=False``."""
    return run_fixedtime_qops(env, num_intervals=num_intervals,
                               delta_t=delta_t, seed=seed,
                               apply_lam_bar_cap=False)


def run_qops_fixed_nocap_multi(env, num_intervals=500, num_paths=100,
                                delta_t=30.0, seed=0):
    """Multi-path wrapper."""
    return run_fixedtime_qops_multi(env, num_intervals=num_intervals,
                                     num_paths=num_paths, delta_t=delta_t,
                                     seed=seed, apply_lam_bar_cap=False)
