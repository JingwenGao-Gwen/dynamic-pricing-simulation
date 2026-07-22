"""
Full-time-budget experiment runner — logistic_naor environment (Naor / linear congestion).

Time budget T_MAX
-----------------
    From qops_converge_runs/data_paper_style/logistic_naor/meta.json
    field total_sim_time_per_seed (paper-style QOPS convergence run).

Instance A (main)
-----------------
    Same construction as run_qops_fixed_T.make_envs()['logistic_naor']:
    make_logpow(K=50, kappa=1.0, a=0.01, muU=1.40, sU=0.7,
                Lambda=3.0, p_l=1.0, p_h=3.0, mu_server=1.25).

Instance B (near-critical, instance comparison + ablation)
----------------------------------------------------------
    CASES has no dedicated Naor entry. We use a heavier-load variant:
    Lambda=3.05 with all other parameters identical to Instance A.
    Both keep tau*=8; the oracle revenue gap shrinks by ~10x (harder learning),
    matching the “near-critical / smaller gap” role of sigmoid nearcrit.

DELTA_T / NUM_FIXED / NUM_CYCLES (final)
----------------------------------------
    T_MAX      = 442093.5259532547
    DELTA_T    = 45   # ceil(Instance A compute_delta_t()), raw ~44.21
    NUM_FIXED  = 9905 # ceil(T_MAX / DELTA_T) + 80
    NUM_CYCLES — from results/cycle_calibration.json if present (see --calibrate-cycles),
                 else NUM_CYCLES_FALLBACK (17500).

Algorithms — same set as logsig_fullrun.

Usage
-----
    python run_all.py                     # trajA + trajB + ablation (skip existing)
    python run_all.py --calibrate-cycles  # short QOPS runs → NUM_CYCLES, write results/cycle_calibration.json
    python run_all.py --auto-calibrate    # calibrate first if no matching JSON, then full run
    python run_all.py --with-kscaling    # also run K-scaling
    python run_all.py --only trajA
    python run_all.py --force

NUM_CYCLES: if results/cycle_calibration.json matches T_MAX + Instance-A fingerprint,
    use stored num_cycles; else fallback NUM_CYCLES_FALLBACK (run --calibrate-cycles).

Tip: PYTHONUNBUFFERED=1 and tee run.log for long jobs.
"""

import sys
import os
import math

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.join(_HERE, '..', 'code', 'code')
sys.path.insert(0, _CODE)

import time
import json
import numpy as np

from common.all_cases import make_logpow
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

# ── global settings ───────────────────────────────────────────────────────────
# Source: qops_converge_runs/data_paper_style/logistic_naor/meta.json
T_MAX = 442093.5259532547

_ENV_A = make_logpow(
    K=50, kappa=1.0, a=0.01,
    muU=1.40, sU=0.7, Lambda=3.0, p_l=1.0, p_h=3.0, mu_server=1.25,
)
# Integer fixed-window width ≈ mean regenerative cycle at tau* (ceil for stability).
_RAW_DT = float(_ENV_A.compute_delta_t())
DELTA_T = float(max(1, math.ceil(_RAW_DT)))

NUM_FIXED = int(math.ceil(T_MAX / DELTA_T) + 80)
# Used only when cycle_calibration.json is missing or stale.
NUM_CYCLES_FALLBACK = 17500
NUM_CYCLES = NUM_CYCLES_FALLBACK

NUM_PATHS = 20
SEED = 42

RESULTS_DIR = os.path.join(_HERE, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
CALIBRATION_JSON = os.path.join(RESULTS_DIR, 'cycle_calibration.json')

K_VALUES = [20, 50, 100, 200]
KSCALE_ALGS = ['qops', 'ucb1', 'thompson', 'trisection',
               'etc', 'eps_greedy', 'succ_elim', 'greedy']

# Short calibration: few paths, iterative QOPS until mean_time[-1] ≥ T_MAX * margin.
CALIB_PATHS_DEFAULT = 4
CALIB_MARGIN_DEFAULT = 1.06
CALIB_MAX_ROUNDS = 12
CALIB_MAX_CYCLES = 400_000


def _env_instance_a_fingerprint():
    """Must match make_env_instance_a(K=50) — used to validate calibration JSON."""
    return {
        'case': 'logistic_naor_instance_A',
        'K': 50, 'kappa': 1.0, 'a': 0.01, 'Lambda': 3.0,
        'p_l': 1.0, 'p_h': 3.0, 'mu_server': 1.25, 'muU': 1.40, 'sU': 0.7,
    }


def load_calibrated_num_cycles():
    """Return num_cycles from JSON if T_MAX and env fingerprint match; else None."""
    if not os.path.isfile(CALIBRATION_JSON):
        return None
    try:
        with open(CALIBRATION_JSON, encoding='utf-8') as f:
            d = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if d.get('T_MAX') != T_MAX:
        return None
    if d.get('env_fingerprint') != _env_instance_a_fingerprint():
        return None
    nc = d.get('num_cycles')
    if nc is None:
        return None
    return int(nc)


def calibrate_num_cycles_qops(
    env,
    T_budget,
    seed,
    num_paths=CALIB_PATHS_DEFAULT,
    margin=CALIB_MARGIN_DEFAULT,
    max_rounds=CALIB_MAX_ROUNDS,
    max_cycles=CALIB_MAX_CYCLES,
):
    """Iterative short runs: scale NUM_CYCLES until QOPS mean_time[-1] >= T_budget * margin.

    Uses Instance-A env and run_qops_multi only (same cum_time definition as full traj).
    Returns (num_cycles, mean_time_last, n_rounds).
    """
    dt0 = max(float(env.compute_delta_t()), 1.0)
    nc = int(max(3000, math.ceil(T_budget / dt0 * 1.45)))
    nc = min(nc, max_cycles)
    last_mt = 0.0
    for rnd in range(1, max_rounds + 1):
        t0 = time.time()
        r = run_qops_multi(env, nc, num_paths, seed)
        elapsed = time.time() - t0
        last_mt = float(r['mean_time'][-1])
        ok = last_mt >= T_budget * margin
        print(f'  calib round {rnd}: NUM_CYCLES={nc}  mean_time[-1]={last_mt:.1f}  '
              f'T_MAX*margin={T_budget * margin:.1f}  ok={ok}  ({elapsed:.1f}s)')
        if ok:
            return nc, last_mt, rnd
        if last_mt <= 1e-6:
            nc = min(max_cycles, max(nc * 2, nc + 500))
            continue
        nc_new = int(math.ceil(nc * (T_budget * margin) / last_mt))
        nc = min(max_cycles, max(nc + 1, nc_new))
    return nc, last_mt, max_rounds


def write_cycle_calibration(num_cycles, mean_time_last, rounds, num_paths_calib, margin):
    payload = {
        'T_MAX': T_MAX,
        'env_fingerprint': _env_instance_a_fingerprint(),
        'num_cycles': int(num_cycles),
        'mean_time_last': float(mean_time_last),
        'num_paths_calib': int(num_paths_calib),
        'margin': float(margin),
        'calib_rounds': int(rounds),
        'algorithm': 'qops_multi',
    }
    with open(CALIBRATION_JSON, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(f'  wrote {CALIBRATION_JSON}')


def apply_num_cycles_resolution(auto_calibrate=False, calib_paths=None, calib_margin=None):
    """Set global NUM_CYCLES from JSON, fallback, or on-demand calibration."""
    global NUM_CYCLES
    calib_paths = CALIB_PATHS_DEFAULT if calib_paths is None else calib_paths
    margin = CALIB_MARGIN_DEFAULT if calib_margin is None else calib_margin

    loaded = load_calibrated_num_cycles()
    if loaded is not None:
        NUM_CYCLES = loaded
        print(f'NUM_CYCLES={NUM_CYCLES} (from cycle_calibration.json)')
        return

    if auto_calibrate:
        print('No matching cycle_calibration.json — running --calibrate-cycles logic '
              f'({calib_paths} paths, margin={margin}) …')
        env = make_env_instance_a(K=50)
        nc, mt, rnds = calibrate_num_cycles_qops(
            env, T_MAX, SEED, num_paths=calib_paths, margin=margin)
        write_cycle_calibration(nc, mt, rnds, calib_paths, margin)
        NUM_CYCLES = nc
        if mt < T_MAX * margin:
            print(f'  WARNING: mean_time[-1]={mt:.1f} still below T_MAX*margin after '
                  f'{CALIB_MAX_ROUNDS} rounds; using NUM_CYCLES={nc} anyway.')
        return

    NUM_CYCLES = NUM_CYCLES_FALLBACK
    print(f'NUM_CYCLES={NUM_CYCLES} (fallback; run `python run_all.py --calibrate-cycles` '
          f'to measure, or use --auto-calibrate)')


def make_env_instance_a(K=50):
    """Paper / senior mainLogisticNaor alignment (see run_qops_fixed_T.make_envs)."""
    return make_logpow(
        K=K, kappa=1.0, a=0.01,
        muU=1.40, sU=0.7, Lambda=3.0, p_l=1.0, p_h=3.0, mu_server=1.25,
    )


def make_env_instance_b(K=50):
    """Near-critical: slightly higher Lambda, smaller oracle gap, same tau* as A when K=50."""
    return make_logpow(
        K=K, kappa=1.0, a=0.01,
        muU=1.40, sU=0.7, Lambda=3.05, p_l=1.0, p_h=3.0, mu_server=1.25,
    )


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
        env = make_env_instance_a(K=50)
        prefix = 'instA'
        label = 'Instance A (Λ=3.0, Naor h)'
    else:
        env = make_env_instance_b(K=50)
        prefix = 'instB'
        label = 'Instance B (Λ=3.05, near-critical, smaller gap)'

    meta = {
        'instance': instance, 'label': label, 'K': 50,
        'T_MAX': T_MAX, 'NUM_CYCLES': NUM_CYCLES, 'NUM_FIXED': NUM_FIXED,
        'DELTA_T': DELTA_T, 'DELTA_T_raw_A': _RAW_DT,
        'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
        'revenue_gap': float(env.revenue_gap),
    }

    print(f'\n{"="*60}')
    print(f'  Trajectory — {label}')
    print(f'  best_arm={env.best_arm}  R*={env.best_arm_value:.5f}  gap={env.revenue_gap:.6f}')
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
    env = make_env_instance_b(K=50)
    meta = {
        'instance': 'B', 'K': 50, 'T_MAX': T_MAX,
        'NUM_CYCLES': NUM_CYCLES, 'NUM_PATHS': NUM_PATHS, 'SEED': SEED,
        'best_arm': int(env.best_arm), 'best_arm_value': float(env.best_arm_value),
        'revenue_gap': float(env.revenue_gap),
    }

    print(f'\n{"="*60}')
    print(f'  Ablation — Instance B')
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


def run_kscaling(force=False):
    print(f'\n{"="*60}')
    print(f'  K-Scaling  (T_MAX={T_MAX:,.1f})')
    print(f'{"="*60}')

    for K in K_VALUES:
        env = make_env_instance_a(K=K)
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
            elapsed = time.time() - t0
            print(f'    {alg:<14s}  ({elapsed:.1f}s)')
            _save(name, res, meta)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Full-time-budget experiment runner (logistic_naor).')
    p.add_argument('--only', choices=['trajA', 'trajB', 'ablation', 'kscaling'],
                   default=None, help='Run only this part')
    p.add_argument('--with-kscaling', action='store_true',
                   help='Include K-scaling when not using --only (default: off)')
    p.add_argument('--force', action='store_true',
                   help='Re-run even if result files already exist')
    p.add_argument('--calibrate-cycles', action='store_true',
                   help='Only run short QOPS calibration; write results/cycle_calibration.json and exit')
    p.add_argument('--auto-calibrate', action='store_true',
                   help='If no valid calibration JSON, calibrate before running experiments')
    p.add_argument('--calib-paths', type=int, default=CALIB_PATHS_DEFAULT,
                   help='Independent paths per calibration round (default: %(default)s)')
    p.add_argument('--calib-margin', type=float, default=CALIB_MARGIN_DEFAULT,
                   help='Require mean_time[-1] >= T_MAX * this (default: %(default)s)')
    args = p.parse_args()

    if args.calibrate_cycles:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        env = make_env_instance_a(K=50)
        print(f'T_MAX={T_MAX:.4f}  calib paths={args.calib_paths}  margin={args.calib_margin}')
        nc, mt, rnds = calibrate_num_cycles_qops(
            env, T_MAX, SEED,
            num_paths=args.calib_paths, margin=args.calib_margin)
        write_cycle_calibration(nc, mt, rnds, args.calib_paths, args.calib_margin)
        print(f'\nCalibration done: NUM_CYCLES={nc}  mean_time[-1]={mt:.4f}  rounds={rnds}')
        sys.exit(0)

    apply_num_cycles_resolution(
        auto_calibrate=args.auto_calibrate,
        calib_paths=args.calib_paths,
        calib_margin=args.calib_margin,
    )

    print(f'T_MAX={T_MAX:.4f}  DELTA_T={DELTA_T} (raw_A={_RAW_DT:.4f})  '
          f'NUM_FIXED={NUM_FIXED}  NUM_CYCLES={NUM_CYCLES}')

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
