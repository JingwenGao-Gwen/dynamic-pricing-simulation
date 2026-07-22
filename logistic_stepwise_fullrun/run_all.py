"""
Full-time-budget experiment runner — logistic_stepwise environment.

Time budget  T_MAX
    From qops_converge_runs/data_paper_style/logistic_stepwise/meta.json
    field ``total_sim_time_per_seed`` (paper-aligned QOPS convergence horizon).

Instance A (main): ``make_logstep`` with the same arguments as
``run_qops_fixed_T.make_envs()['logistic_stepwise']`` (h1=0.01, h2=0.05, q0=8, …).

Instance B (near-critical): ``make_logstep(..., h2=0.020)`` matching
``CASES['logstep']['nearcrit']`` in ``common/all_cases.py``.

DELTA_T / NUM_FIXED / NUM_CYCLES
    See module-level constants below (derived from meta + ``compute_delta_t()``).

Algorithms — same set as ``logsig_fullrun``:
    Four QOPS variants, UCB1, Thompson, Trisection, ETC, ε-Greedy, Succ. Elim., Greedy.

Minimal outputs (three figures; skip-if-exists avoids重复模拟)
-------------------------------------------------------------
* Trajectory / instance-cmp: **44 files** = 11 algorithms × 2 instances × (``.npz`` + ``_meta.json``).
* Ablation figure: **only** ``instB_abl_no_monotone`` + ``instB_abl_no_pooling`` — two extra runs on Instance B
  (no overlap with the 11 traj algorithms on B).

Usage
-----
    set PYTHONUNBUFFERED=1
    python run_all.py 2>&1 | tee run_log.txt

    python run_all.py              # traj (A+B) + ablation; skip existing
    python run_all.py --only traj  # both instances only (44 files)
    python run_all.py --only ablation
    python run_all.py --force
"""

from __future__ import annotations

import sys
import os
import math
import json

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.join(_HERE, '..', 'code', 'code')
sys.path.insert(0, _CODE)

import time
import numpy as np

from common.all_cases import make_logstep
from qops.run import run_qops_multi
from fixedtime_qops.run import run_fixedtime_qops_multi
from ucb1.run import run_ucb1_multi
from thompson.run import run_thompson_multi
from trisection.run import run_trisection_multi
from etc.run import run_etc_multi
from epsilon_greedy.run import run_epsilon_greedy_multi
from successive_elim.run import run_successive_elim_multi
from greedy.run import run_greedy_multi
from ablations.no_lambar_cap import run_qops_no_lambar_cap_multi
from ablations.no_lambar_cap_fixed import run_qops_fixed_nocap_multi
from ablations.no_monotone import run_qops_no_monotone_multi
from ablations.no_pooling import run_qops_no_pooling_multi

# ── T_MAX from paper-style meta (single source of truth) ─────────────────────

_META_PATH = os.path.join(
    _HERE, '..', 'qops_converge_runs', 'data_paper_style',
    'logistic_stepwise', 'meta.json',
)
with open(_META_PATH, encoding='utf-8') as _f:
    _META = json.load(_f)
T_MAX = float(_META['total_sim_time_per_seed'])

# ── environments (aligned with ``run_qops_fixed_T.make_envs``) ───────────────


def make_instance_a(K: int = 50):
    """Main instance — matches ``logistic_stepwise`` entry in ``make_envs()``."""
    return make_logstep(
        K=K, h1=0.01, h2=0.05, q0=8,
        muU=1.40, sU=0.7, Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
    )


def make_instance_b(K: int = 50):
    """Near-critical step (smaller h2) — ``CASES['logstep']['nearcrit']``."""
    return make_logstep(
        K=K, h1=0.01, h2=0.020, q0=8,
        muU=1.40, sU=0.7, Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
    )


# Mean regenerative cycle at τ* (Instance A); fixed-time window width.
_ENV_A_PROBE = make_instance_a(50)
DELTA_T = float(_ENV_A_PROBE.compute_delta_t())
# Cover T_MAX with a small margin of extra windows (same spirit as sigmoid fullrun).
NUM_FIXED = int(math.ceil(T_MAX / DELTA_T) + 10)
# Regenerative paths: end-of-path cum_time must reach ≥ T_MAX for typical seeds.
# Smoke test (2 seeds, 11k cycles) gave last times ~252k–276k < T_MAX; bump cycles.
NUM_CYCLES = 15_000

NUM_PATHS = 20
SEED = 42

RESULTS_DIR = os.path.join(_HERE, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def _save(name, result, meta=None):
    path = os.path.join(RESULTS_DIR, f'{name}.npz')
    d = {k: result[k] for k in ('all_regrets', 'all_times') if k in result}
    if 'all_arms' in result:
        d['all_arms'] = result['all_arms']
    np.savez_compressed(path, **d)
    if meta is not None:
        with open(os.path.join(RESULTS_DIR, f'{name}_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
    print(f'    → {name}.npz')


def _exists(name):
    return os.path.isfile(os.path.join(RESULTS_DIR, f'{name}.npz'))


def _traj_runners(env):
    nc = NUM_CYCLES
    ni = NUM_FIXED
    np_ = NUM_PATHS
    dt = DELTA_T
    s = SEED
    return {
        'qops':             lambda: run_qops_multi(env, nc, np_, s),
        'qops_nocap':       lambda: run_qops_no_lambar_cap_multi(env, nc, np_, s),
        'qops_fixed':       lambda: run_fixedtime_qops_multi(env, ni, np_, dt, s),
        'qops_fixed_nocap': lambda: run_qops_fixed_nocap_multi(env, ni, np_, dt, s),
        'ucb1':             lambda: run_ucb1_multi(env, nc, np_, 0.5, s),
        'thompson':         lambda: run_thompson_multi(env, nc, np_, s),
        'trisection':       lambda: run_trisection_multi(env, nc, np_, seed=s),
        'etc':              lambda: run_etc_multi(env, nc, np_, seed=s),
        'eps_greedy':       lambda: run_epsilon_greedy_multi(env, nc, np_, seed=s),
        'succ_elim':        lambda: run_successive_elim_multi(env, nc, np_, seed=s),
        'greedy':           lambda: run_greedy_multi(env, nc, np_, s),
    }


def run_trajectory(instance='A', force=False):
    if instance == 'A':
        env = make_instance_a(50)
        prefix = 'instA'
        label = 'Instance A (h2=0.05, well-separated)'
    else:
        env = make_instance_b(50)
        prefix = 'instB'
        label = 'Instance B (h2=0.020, near-critical)'

    meta = {
        'instance': instance, 'label': label, 'K': 50,
        'T_MAX': T_MAX, 'NUM_CYCLES': NUM_CYCLES, 'NUM_FIXED': NUM_FIXED,
        'DELTA_T': DELTA_T, 'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
        'meta_json_source': _META_PATH,
    }

    print(f'\n{"="*60}')
    print(f'  Trajectory — {label}')
    print(f'  best_arm={env.best_arm}  R*={env.best_arm_value:.5f}')
    print(f'{"="*60}')

    runners = _traj_runners(env)
    for alg, runner in runners.items():
        name = f'{prefix}_{alg}'
        if not force and _exists(name):
            print(f'  {alg:<20s} [skip — already exists]')
            continue
        t0 = time.time()
        res = runner()
        elapsed = time.time() - t0
        print(f'  {alg:<20s}  ({elapsed:.1f}s)')
        _save(name, res, meta)


def run_ablation(force=False):
    env = make_instance_b(50)
    meta = {
        'instance': 'B', 'K': 50, 'T_MAX': T_MAX,
        'NUM_CYCLES': NUM_CYCLES, 'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
    }

    print(f'\n{"="*60}')
    print('  Ablation — Instance B')
    print(f'{"="*60}')

    nc = NUM_CYCLES
    np_ = NUM_PATHS
    s = SEED
    ablation_variants = {
        'no_monotone': lambda: run_qops_no_monotone_multi(env, nc, np_, s),
        'no_pooling':  lambda: run_qops_no_pooling_multi(env, nc, np_, s),
    }
    for variant, runner in ablation_variants.items():
        name = f'instB_abl_{variant}'
        if not force and _exists(name):
            print(f'  {variant:<18s} [skip]')
            continue
        t0 = time.time()
        res = runner()
        elapsed = time.time() - t0
        print(f'  {variant:<18s}  ({elapsed:.1f}s)')
        _save(name, res, meta)


def run_traj_both(force=False):
    """Inst A + B trajectory only (22 simulations → 44 files with meta)."""
    run_trajectory('A', force=force)
    run_trajectory('B', force=force)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Full-time-budget experiment runner (logistic_stepwise).')
    p.add_argument(
        '--only',
        choices=['traj', 'trajA', 'trajB', 'ablation'],
        default=None,
        help='traj = both instances (44 files); ablation = no_monotone + no_pooling only',
    )
    p.add_argument('--force', action='store_true',
                   help='Re-run even if result files already exist')
    args = p.parse_args()

    if args.only:
        parts = [args.only]
    else:
        parts = ['traj', 'ablation']

    t_total = time.time()
    if 'traj' in parts:
        run_traj_both(force=args.force)
    if 'trajA' in parts:
        run_trajectory('A', force=args.force)
    if 'trajB' in parts:
        run_trajectory('B', force=args.force)
    if 'ablation' in parts:
        run_ablation(force=args.force)
    print(f'\nAll done in {(time.time() - t_total) / 60:.1f} min.')
