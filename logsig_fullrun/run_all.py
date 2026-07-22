"""
Full-time-budget experiment runner — logistic_sigmoid environment.

Time budget  T_MAX = 200,000
    Taken from the QOPS paper-style convergence run on logistic_sigmoid
    (qops_converge_runs/data_paper_style/logistic_sigmoid/meta.json).
    All algorithms are run with enough epochs so that every seed exceeds
    T_MAX in real simulation time; plotting then interpolates each
    trajectory onto a common time grid [0, T_MAX].

Algorithms
----------
Trajectory + instance comparison (instA and instB):
    qops, qops_nocap, qops_fixed, qops_fixed_nocap,
    ucb1, thompson, trisection, etc, eps_greedy, succ_elim, greedy

Ablation (instB only — structural variants not yet covered above):
    instB_abl_no_monotone, instB_abl_no_pooling

K-scaling (optional — unchanged by the four-QOPS / time-axis work):
    qops, ucb1, thompson, trisection, etc, eps_greedy, succ_elim, greedy

Usage
-----
    python run_all.py                     # trajA + trajB + ablation (skip existing)
    python run_all.py --with-kscaling    # also run K-scaling
    python run_all.py --only trajA
    python run_all.py --force
    python run_all.py --only kscaling --force   # K-scaling only
"""

import sys
import os

_HERE    = os.path.dirname(os.path.abspath(__file__))
_CODE    = os.path.join(_HERE, '..', 'code', 'code')
sys.path.insert(0, _CODE)

import time
import json
import numpy as np

from common.logistic_env           import LogisticSigmoidEnvironment
from qops.run                      import run_qops_multi
from fixedtime_qops.run            import run_fixedtime_qops_multi
from ucb1.run                      import run_ucb1_multi
from thompson.run                  import run_thompson_multi
from trisection.run                import run_trisection_multi
from etc.run                       import run_etc_multi
from epsilon_greedy.run            import run_epsilon_greedy_multi
from successive_elim.run           import run_successive_elim_multi
from greedy.run                    import run_greedy_multi
from ablations.no_lambar_cap       import run_qops_no_lambar_cap_multi
from ablations.no_lambar_cap_fixed import run_qops_fixed_nocap_multi
from ablations.no_monotone         import run_qops_no_monotone_multi
from ablations.no_pooling          import run_qops_no_pooling_multi

# ── global settings ───────────────────────────────────────────────────────────

T_MAX      = 200_000   # simulation time budget (QOPS convergence time)
# At τ*=4 for logistic_sigmoid, mean regenerative cycle ≈ 30 time units.
# NUM_CYCLES = 8000 → expected real time ≈ 8000 × 30 = 240,000 > T_MAX.
NUM_CYCLES = 8_000
DELTA_T    = 30.0      # fixed-time window ≈ mean cycle at τ*=4
# For fixed-time: 7000 × 30 = 210,000 > T_MAX
NUM_FIXED  = 7_000
NUM_PATHS  = 20        # independent seeds per algorithm
SEED       = 42

K_VALUES    = [20, 50, 100, 200]
KSCALE_ALGS = ['qops', 'ucb1', 'thompson', 'trisection',
                'etc', 'eps_greedy', 'succ_elim', 'greedy']

RESULTS_DIR = os.path.join(_HERE, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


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


# ── algorithm runner factories ────────────────────────────────────────────────

def _traj_runners(env):
    """Return {alg_name: callable} for trajectory/instance-cmp experiments."""
    nc  = NUM_CYCLES
    ni  = NUM_FIXED
    np_ = NUM_PATHS
    dt  = DELTA_T
    s   = SEED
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
    """Return {alg_name: callable} for K-scaling experiment."""
    nc  = NUM_CYCLES
    np_ = NUM_PATHS
    s   = SEED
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


# ── experiments ───────────────────────────────────────────────────────────────

def run_trajectory(instance='A', force=False):
    """Run all trajectory algorithms on Instance A or B."""
    if instance == 'A':
        env    = LogisticSigmoidEnvironment.logistic_sigmoid(K=50)
        prefix = 'instA'
        label  = 'Instance A (Delta=1.0)'
    else:
        env    = LogisticSigmoidEnvironment.logistic_sigmoid_nearcrit(K=50)
        prefix = 'instB'
        label  = 'Instance B (Delta=0.5, near-critical)'

    meta = {
        'instance': instance, 'label': label, 'K': 50,
        'T_MAX': T_MAX, 'NUM_CYCLES': NUM_CYCLES, 'NUM_FIXED': NUM_FIXED,
        'DELTA_T': DELTA_T, 'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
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
        t0  = time.time()
        res = runner()
        dt  = time.time() - t0
        print(f'  {alg:<20s}  ({dt:.1f}s)')
        _save(name, res, meta)


def run_ablation(force=False):
    """Run structural ablation variants on Instance B.

    The four QOPS variants and greedy are already saved by run_trajectory('B').
    Here we only run the two additional structural ablations.
    """
    env  = LogisticSigmoidEnvironment.logistic_sigmoid_nearcrit(K=50)
    meta = {
        'instance': 'B', 'K': 50, 'T_MAX': T_MAX,
        'NUM_CYCLES': NUM_CYCLES, 'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
    }

    print(f'\n{"="*60}')
    print(f'  Ablation — Instance B')
    print(f'{"="*60}')

    nc  = NUM_CYCLES
    np_ = NUM_PATHS
    s   = SEED
    ablation_variants = {
        'no_monotone': lambda: run_qops_no_monotone_multi(env, nc, np_, s),
        'no_pooling':  lambda: run_qops_no_pooling_multi(env, nc, np_, s),
    }
    for variant, runner in ablation_variants.items():
        name = f'instB_abl_{variant}'
        if not force and _exists(name):
            print(f'  {variant:<18s} [skip]')
            continue
        t0  = time.time()
        res = runner()
        dt  = time.time() - t0
        print(f'  {variant:<18s}  ({dt:.1f}s)')
        _save(name, res, meta)


def run_kscaling(force=False):
    """Run K-scaling experiment: QOPS vs baselines at K in {20,50,100,200}."""
    print(f'\n{"="*60}')
    print(f'  K-Scaling  (T_MAX={T_MAX:,})')
    print(f'{"="*60}')

    for K in K_VALUES:
        env  = LogisticSigmoidEnvironment.logistic_sigmoid(K=K)
        meta = {
            'K': K, 'T_MAX': T_MAX, 'NUM_CYCLES': NUM_CYCLES,
            'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
            'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
        }
        print(f'\n  K={K}  best_arm={env.best_arm}  R*={env.best_arm_value:.4f}')

        # For K=50 the trajectory results already cover QOPS and baselines;
        # still re-run here under the kscale_ prefix for a self-contained dataset.
        runners = _kscale_runners(env)
        for alg in KSCALE_ALGS:
            name = f'kscale_K{K}_{alg}'
            if not force and _exists(name):
                print(f'    {alg:<14s} [skip]')
                continue
            t0  = time.time()
            res = runners[alg]()
            dt  = time.time() - t0
            print(f'    {alg:<14s}  ({dt:.1f}s)')
            _save(name, res, meta)


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Full-time-budget experiment runner.')
    p.add_argument('--only', choices=['trajA', 'trajB', 'ablation', 'kscaling'],
                   default=None, help='Run only this part')
    p.add_argument('--with-kscaling', action='store_true',
                   help='Include K-scaling when not using --only (default: off)')
    p.add_argument('--force', action='store_true',
                   help='Re-run even if result files already exist')
    args = p.parse_args()

    if args.only:
        parts = [args.only]
    else:
        parts = ['trajA', 'trajB', 'ablation']
        if args.with_kscaling:
            parts.append('kscaling')

    t_total = time.time()
    if 'trajA'    in parts: run_trajectory('A', force=args.force)
    if 'trajB'    in parts: run_trajectory('B', force=args.force)
    if 'ablation' in parts: run_ablation(force=args.force)
    if 'kscaling' in parts: run_kscaling(force=args.force)
    print(f'\nAll done in {(time.time()-t_total)/60:.1f} min.')
