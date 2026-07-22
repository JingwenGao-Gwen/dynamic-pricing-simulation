"""
Paper-style fixed-T runner for QOPS.

Mirrors the C++ setup in UCB_with_Revised_Cases:
  * fixed total simulation time per seed   = num_periods * delta_t
  * each period is a fixed-time window of length delta_t (queue state carried)
  * at the start of each period, threshold tau is chosen by monotone-
    truncated UCB on pooled (state, price) statistics
  * we run M independent seeds and average across them

For each environment we save three CSV files in the senior C++ layout
(rows = experiments, columns = period_0 ... period_{N-1}):

  data/{env_id}/arms.csv       arm chosen at the *start* of each period
  data/{env_id}/regrets.csv    *cumulative* regret at the *end* of each period
  data/{env_id}/times.csv      *cumulative* simulation time at the end of period

A small JSON meta file is written alongside.

Run:  python run_qops_fixed_T.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

# code/code is a sibling of this folder's parent: Research/code/code
_RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE = os.path.join(_RESEARCH, "code", "code")
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

from common.all_cases import make_logpow, make_logstep  # noqa: E402
from common.logistic_env import LogisticSigmoidEnvironment  # noqa: E402
from common.simulation import StateTracker, find_best_threshold  # noqa: E402
from fixedtime_qops.run import simulate_window  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Experiment configuration
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class FixedTConfig:
    K: int = 50
    num_periods: int = 200          # columns in each csv
    num_seeds: int = 50             # rows in each csv
    base_seed: int = 42
    # Per-period window width:
    #   delta_t = max(delta_t_min, delta_t_mult * mean_cycle_time_at_tau_star)
    # With these defaults each seed runs >= 200,000 simulation time units
    # (≈ thousands of regenerative cycles per seed), so cumulative regret bands
    # become smooth after averaging across seeds.
    delta_t_min: float = 1000.0
    delta_t_mult: float = 50.0


# ─────────────────────────────────────────────────────────────────────────────
# Environments  (Logistic family: Naor, Power, Stepwise, Sigmoid)
# ─────────────────────────────────────────────────────────────────────────────


def _with_name(env, name: str):
    env.name = name
    return env


def make_envs(K: int = 50):
    return {
        # Naor: senior C++ mainLogisticNaor.cpp uses h(p,q)=p+0.01*q, Lambda=3,
        # pc=1.0, ec=2.0 (=> p_l=1.0, p_h=3.0), muU=1.4, sU=0.7, mu_server=1.25.
        "logistic_naor": make_logpow(
            K=K, kappa=1.0, a=0.01,
            muU=1.40, sU=0.7, Lambda=3.0, p_l=1.0, p_h=3.0, mu_server=1.25,
        ),
        "logistic_power": make_logpow(
            K=K, kappa=0.7, a=0.1,
            muU=1.40, sU=0.7, Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
        ),
        "logistic_stepwise": make_logstep(
            K=K, h1=0.01, h2=0.05, q0=8,
            muU=1.40, sU=0.7, Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
        ),
        "logistic_sigmoid": _with_name(
            LogisticSigmoidEnvironment(
                Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
                muU=1.7, sU=0.4,
                h_lin=0.01, Delta=1.0, q0=8.0, s_sig=2.0,
                K=K,
            ),
            "Logistic + Sigmoid h (Instance A, Δ=1.0)",
        ),
    }


def _delta_t_for(env, cfg: FixedTConfig) -> float:
    """Pick delta_t per env. Prefer mean cycle time at tau* * mult, else fallback."""
    delta = cfg.delta_t_min
    if hasattr(env, "compute_delta_t"):
        try:
            mean_cycle = float(env.compute_delta_t())
            if np.isfinite(mean_cycle) and mean_cycle > 0:
                delta = max(cfg.delta_t_min, cfg.delta_t_mult * mean_cycle)
        except Exception:
            pass
    return float(delta)


# ─────────────────────────────────────────────────────────────────────────────
# Single-seed fixed-time QOPS path
# ─────────────────────────────────────────────────────────────────────────────


def run_one_seed(env, num_periods: int, delta_t: float, seed: int) -> dict:
    """Run one fixed-time QOPS path of `num_periods` windows of length `delta_t`.

    Returns arrays of length num_periods:
      arms           : tau chosen at the *start* of each period
      cum_regret     : cumulative regret at the end of each period
      cum_time       : cumulative simulation time at the end of each period (= k*delta_t)
      per_period_R   : per-period revenue (kept for diagnostics; not saved)
    """
    np.random.seed(seed)

    tracker = StateTracker()
    rad = 1.5 * np.log(max(num_periods, 3))

    arms = np.zeros(num_periods, dtype=np.int64)
    cum_regret = np.zeros(num_periods, dtype=np.float64)
    cum_time = np.zeros(num_periods, dtype=np.float64)

    running_regret = 0.0
    q = 0  # queue state carried across periods (fixed-time, paper-style)

    for k in range(num_periods):
        # -- threshold selection (paper Algorithm 1: cycles 1,2 are forced explore)
        if k == 0:
            tau = 0
        elif k == 1:
            tau = env.K - 1
        else:
            tau, _ = find_best_threshold(
                env, tracker, mode="non_inc_ucb", rad=rad,
                apply_lam_bar_cap=True,
            )

        # -- run for exactly delta_t time units, carry queue state
        result = simulate_window(env, int(tau), float(delta_t),
                                 q_init=q, tracker=tracker)
        q = int(result["q_final"])

        period_regret = env.best_arm_value * delta_t - float(result["revenue"])
        running_regret += period_regret

        arms[k] = int(tau)
        cum_regret[k] = running_regret
        cum_time[k] = (k + 1) * delta_t

    return {
        "arms": arms,
        "cum_regret": cum_regret,
        "cum_time": cum_time,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Senior C++ - style CSV writer (rows = seeds, cols = periods)
# ─────────────────────────────────────────────────────────────────────────────


def _write_wide_csv(path: str, rows: np.ndarray, num_periods: int,
                    fmt: str = "{:.6g}", int_rows: bool = False) -> None:
    """rows shape (M, num_periods).  First column is the experiment index."""
    header = ["cycle_index"] + [f"period_{i}" for i in range(num_periods)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, row in enumerate(rows):
            if int_rows:
                w.writerow([i] + [int(x) for x in row])
            else:
                w.writerow([i] + [fmt.format(float(x)) for x in row])


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def run_one_env(env_id: str, env, cfg: FixedTConfig, out_dir: str) -> dict:
    delta_t = _delta_t_for(env, cfg)
    M, N = cfg.num_seeds, cfg.num_periods

    arms_mat = np.zeros((M, N), dtype=np.int64)
    regret_mat = np.zeros((M, N), dtype=np.float64)
    time_mat = np.zeros((M, N), dtype=np.float64)

    print(f"[{env_id}]  K={cfg.K}  τ*={env.best_arm}  R*={env.best_arm_value:.6f}  "
          f"M={M}  N={N}  delta_t={delta_t:.2f}  totalT/seed={N * delta_t:.0f}")

    t0 = time.time()
    for i in range(M):
        seed = cfg.base_seed + i
        res = run_one_seed(env, N, delta_t, seed)
        arms_mat[i] = res["arms"]
        regret_mat[i] = res["cum_regret"]
        time_mat[i] = res["cum_time"]
        if (i + 1) % max(1, M // 10) == 0 or i == M - 1:
            el = time.time() - t0
            print(f"   seed {i + 1:3d}/{M}    final R={res['cum_regret'][-1]:.1f}    "
                  f"final arm={int(res['arms'][-1])}    wall {el:.1f}s")

    env_dir = os.path.join(out_dir, env_id)
    os.makedirs(env_dir, exist_ok=True)
    _write_wide_csv(os.path.join(env_dir, "arms.csv"),
                    arms_mat, N, int_rows=True)
    _write_wide_csv(os.path.join(env_dir, "regrets.csv"),
                    regret_mat, N, fmt="{:.6f}")
    _write_wide_csv(os.path.join(env_dir, "times.csv"),
                    time_mat, N, fmt="{:.6g}")

    meta = {
        "env_id": env_id,
        "env_name": getattr(env, "name", ""),
        "K": cfg.K,
        "best_arm_tau_star": int(env.best_arm),
        "best_arm_value": float(env.best_arm_value),
        "real_values_per_arm": [float(v) for v in env.real_values],
        "num_seeds": M,
        "num_periods": N,
        "delta_t": float(delta_t),
        "total_sim_time_per_seed": float(N * delta_t),
        "base_seed": cfg.base_seed,
        "wall_seconds": time.time() - t0,
        "csv_layout": "rows = seeds, columns = period_0..period_{N-1}; "
                      "regrets = cumulative regret; times = cumulative time.",
    }
    with open(os.path.join(env_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def main():
    cfg = FixedTConfig()
    out_dir = os.path.join(_RESEARCH, "qops_converge_runs", "data_paper_style")
    os.makedirs(out_dir, exist_ok=True)

    envs = make_envs(K=cfg.K)
    summary = {
        "algorithm": "QOPS (fixed-time windows, monotone-truncated UCB, λ̄ cap, pooling)",
        "config": asdict(cfg),
        "envs": {},
    }
    for eid, env in envs.items():
        print("=" * 72)
        meta = run_one_env(eid, env, cfg, out_dir)
        summary["envs"][eid] = meta

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("Done.  Per-env CSVs in:", out_dir)


if __name__ == "__main__":
    main()
