"""
Full-time-budget experiment runner — logistic_power (Logistic + Power-concave h).

T_MAX
    Read from qops_converge_runs/data_paper_style/logistic_power/meta.json
    (field total_sim_time_per_seed).  Do not reuse logistic_sigmoid's 200000
    blindly for other envs; here it happens to also be 200000.

Instance A (main)
    Same constructor as qops_converge_runs/run_qops_fixed_T.py make_envs()['logistic_power']:
    make_logpow(K, kappa=0.7, a=0.1, muU=1.40, sU=0.7, Lambda=4.0,
                p_l=1.25, p_h=3.0, mu_server=1.25).

Instance B (near-critical)
    CASES['logpow']['nearcrit'](K) from common/all_cases.py — κ=0.4, a=0.1
    (same traffic / utility defaults as main).

DELTA_T / NUM_FIXED
    DELTA_T = ceil(GenericQueueEnv.compute_delta_t()) on Instance A (regeneration
    time scale at τ*).  NUM_FIXED = ceil(T_MAX/DELTA_T) + ceil(10000/DELTA_T)
    so the fixed-time budget matches the sigmoid script's ~10k extra time units.

NUM_CYCLES
    Chosen so typical regenerative paths reach cum_time ≥ T_MAX (Instance A
    has shorter cycles than logistic_sigmoid; 8000 is insufficient — see README).

Algorithms & CLI match logsig_fullrun (four QOPS variants + standard baselines).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.join(_HERE, '..', 'code', 'code')
sys.path.insert(0, _CODE)

import numpy as np

from common.all_cases import CASES, make_logpow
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

# ── paper-style time budget (truth: meta.json) ───────────────────────────────

_META_JSON = os.path.join(
    _HERE, '..', 'qops_converge_runs', 'data_paper_style',
    'logistic_power', 'meta.json',
)


def _load_t_max() -> float:
    with open(_META_JSON, encoding='utf-8') as f:
        return float(json.load(f)['total_sim_time_per_seed'])


T_MAX = _load_t_max()


def make_instance_a(K: int = 50):
    """Aligned with run_qops_fixed_T.make_envs()['logistic_power']."""
    return make_logpow(
        K=K, kappa=0.7, a=0.1,
        muU=1.40, sU=0.7, Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
    )


def make_instance_b(K: int = 50):
    """Near-critical power-concave (κ=0.4); see CASES['logpow']['nearcrit']."""
    return CASES['logpow']['nearcrit'](K)


def _fixed_time_windows(env, t_max: float) -> tuple[float, float, int]:
    raw_dt = float(env.compute_delta_t())
    delta_t = float(max(1.0, math.ceil(raw_dt)))
    # Same spirit as logsig: ceil(T_MAX/Δ) plus ~10k extra simulated time
    n_min = int(math.ceil(t_max / delta_t))
    n_buf = int(math.ceil(10_000.0 / delta_t))
    num_fixed = n_min + n_buf
    return raw_dt, delta_t, num_fixed


_ENV_CALIB = make_instance_a()
_RAW_DELTA_T, DELTA_T, NUM_FIXED = _fixed_time_windows(_ENV_CALIB, T_MAX)
# Empirical: 15k regenerative cycles gave mean terminal cum_time ~1.58e5 < T_MAX.
NUM_CYCLES = 20_000

NUM_PATHS = 20
SEED = 42

K_VALUES = [20, 50, 100, 200]
KSCALE_ALGS = ['qops', 'ucb1', 'thompson', 'trisection',
               'etc', 'eps_greedy', 'succ_elim', 'greedy']

RESULTS_DIR = os.path.join(_HERE, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def _probe():
    """Quick diagnostics for README / recalibration."""
    print('meta:', _META_JSON)
    print(f'T_MAX (from meta)     = {T_MAX:g}')
    print(f'compute_delta_t() raw = {_RAW_DELTA_T:.6g}  →  DELTA_T = {DELTA_T:g}')
    print(f'NUM_FIXED             = {NUM_FIXED}')
    print(f'NUM_FIXED * DELTA_T   = {NUM_FIXED * DELTA_T:g}')
    print(f'NUM_CYCLES (fixed)    = {NUM_CYCLES}')
    print('\nSanity: QOPS multi-path terminal mean_time[-1] (Instance A, small sample)')
    for nc in (15_000, NUM_CYCLES):
        r = run_qops_multi(_ENV_CALIB, nc, min(4, NUM_PATHS), SEED)
        mt = r['mean_time']
        print(f'  num_cycles={nc}: mean_time[-1]={float(mt[-1]):.1f}')


# ── I/O helpers ───────────────────────────────────────────────────────────────


def _save(name, result, meta=None):
    path = os.path.join(RESULTS_DIR, f'{name}.npz')
    d = {k: result[k] for k in ('all_regrets', 'all_times') if k in result}
    if 'all_arms' in result:
        d['all_arms'] = result['all_arms']
    np.savez_compressed(path, **d)
    if meta is not None:
        with open(os.path.join(RESULTS_DIR, f'{name}_meta.json'), 'w') as f:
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


def _kscale_runners(env):
    nc = NUM_CYCLES
    np_ = NUM_PATHS
    s = SEED
    return {
        'qops':       lambda: run_qops_multi(env, nc, np_, s),
        'ucb1':       lambda: run_ucb1_multi(env, nc, np_, 0.5, s),
        'thompson':   lambda: run_thompson_multi(env, nc, np_, s),
        'trisection': lambda: run_trisection_multi(env, nc, np_, seed=s),
        'etc':        lambda: run_etc_multi(env, nc, np_, seed=s),
        'eps_greedy': lambda: run_epsilon_greedy_multi(env, nc, np_, seed=s),
        'succ_elim':  lambda: run_successive_elim_multi(env, nc, np_, seed=s),
        'greedy':     lambda: run_greedy_multi(env, nc, np_, s),
    }


def run_trajectory(instance='A', force=False):
    if instance == 'A':
        env = make_instance_a(50)
        prefix = 'instA'
        label = 'Instance A (κ=0.7, well-separated)'
    else:
        env = make_instance_b(50)
        prefix = 'instB'
        label = 'Instance B (κ=0.4, near-critical)'

    meta = {
        'instance': instance, 'label': label, 'K': 50,
        'T_MAX': T_MAX, 'NUM_CYCLES': NUM_CYCLES, 'NUM_FIXED': NUM_FIXED,
        'DELTA_T': DELTA_T, 'RAW_DELTA_T': _RAW_DELTA_T,
        'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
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
        wall = time.time() - t0
        print(f'  {alg:<20s}  ({wall:.1f}s)')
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
        wall = time.time() - t0
        print(f'  {variant:<18s}  ({wall:.1f}s)')
        _save(name, res, meta)


def run_kscaling(force=False):
    print(f'\n{"="*60}')
    print(f'  K-Scaling  (T_MAX={T_MAX:,.0f})')
    print(f'{"="*60}')

    for K in K_VALUES:
        env = make_instance_a(K)
        meta = {
            'K': K, 'T_MAX': T_MAX, 'NUM_CYCLES': NUM_CYCLES,
            'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
            'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
        }
        print(f'\n  K={K}  best_arm={env.best_arm}  R*={env.best_arm_value:.4f}')

        runners = _kscale_runners(env)
        for alg in KSCALE_ALGS:
            name = f'kscale_K{K}_{alg}'
            if not force and _exists(name):
                print(f'    {alg:<14s} [skip]')
                continue
            t0 = time.time()
            res = runners[alg]()
            wall = time.time() - t0
            print(f'    {alg:<14s}  ({wall:.1f}s)')
            _save(name, res, meta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Full-time-budget experiment runner (logistic_power).')
    p.add_argument('--only', choices=['trajA', 'trajB', 'ablation', 'kscaling'],
                   default=None)
    p.add_argument('--with-kscaling', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--probe', action='store_true',
                   help='Print T_MAX, DELTA_T, NUM_FIXED, NUM_CYCLES sanity check, then exit')
    args = p.parse_args()

    if args.probe:
        _probe()
        sys.exit(0)

    if args.only:
        parts = [args.only]
    else:
        parts = ['trajA', 'trajB', 'ablation']
        if args.with_kscaling:
            parts.append('kscaling')

    t_total = time.time()
    if 'trajA' in parts:
        run_trajectory('A', force=args.force)
    if 'trajB' in parts:
        run_trajectory('B', force=args.force)
    if 'ablation' in parts:
        run_ablation(force=args.force)
    if 'kscaling' in parts:
        run_kscaling(force=args.force)
    print(f'\nAll done in {(time.time() - t_total) / 60:.1f} min.')
