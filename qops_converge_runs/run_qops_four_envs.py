"""
QOPS full (lam_bar cap on, regenerative) until convergence.
Four environments: Logistic + Naor (linear q), + Power, + Stepwise, + Sigmoid.

Saves per environment under data/csv/:
  {env_id}.csv  — one row per regenerative cycle (simulation trace)
  ../{env_id}_meta.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

# code/code is sibling of this folder's parent: Research/code/code
_RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE = os.path.join(_RESEARCH, "code", "code")
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

from common.all_cases import make_logpow, make_logstep  # noqa: E402
from common.logistic_env import LogisticSigmoidEnvironment  # noqa: E402
from common.simulation import StateTracker, find_best_threshold, simulate_cycle  # noqa: E402


@dataclass
class ConvergeParams:
    window: int = 200
    mode_frac: float = 0.90
    min_cycles: int = 500
    good_streak: int = 25
    max_cycles: int = 200_000


def make_envs(K: int = 50):
    """Four environments: Naor, Power, Stepwise, Sigmoid (Instance A for sigmoid)."""
    return {
        "logistic_naor": make_logpow(
            K=K, kappa=1.0, a=0.1,
            muU=1.40, sU=0.7, Lambda=4.0, p_l=1.25, p_h=3.0, mu_server=1.25,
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


def _with_name(env, name: str):
    env.name = name
    return env


def _mode_freq(window: np.ndarray) -> float:
    if window.size == 0:
        return 0.0
    b = np.bincount(window, minlength=int(window.max()) + 1)
    return float(b.max()) / float(window.size)


def run_qops_full_until_converge(
    env,
    params: ConvergeParams,
    seed: int | None = 42,
    apply_lam_bar_cap: bool = True,
):
    """
    QOPS with apply_lam_bar_cap=True (full). rad_t = 1.5*log(t) updated each cycle.

    Convergence: after min_cycles, if the last `window` arms have mode fraction
    >= mode_frac for `good_streak` consecutive cycle steps, stop.
    """
    if seed is not None:
        np.random.seed(seed)

    tracker = StateTracker()
    arms_list: list[int] = []
    cycle_time_list: list[float] = []
    cum_regret_list: list[float] = []
    cum_time_list: list[float] = []
    per_cycle_regret: list[float] = []

    running_regret = 0.0
    running_time = 0.0
    good_streak = 0
    k = 0
    t0 = time.time()
    stop_reason = "max_cycles"

    while k < params.max_cycles:
        rad = 1.5 * np.log(max(k + 1, 3))

        if k == 0:
            tau = 0
        elif k == 1:
            tau = env.K - 1
        else:
            tau, _ = find_best_threshold(
                env, tracker, mode="non_inc_ucb", rad=rad,
                apply_lam_bar_cap=apply_lam_bar_cap,
            )

        result = simulate_cycle(env, tau, tracker=tracker)
        dt = float(result["time"])
        cycle_regret = env.best_arm_value * dt - result["revenue"]
        running_regret += cycle_regret
        running_time += dt

        arms_list.append(tau)
        cycle_time_list.append(dt)
        per_cycle_regret.append(cycle_regret)
        cum_regret_list.append(running_regret)
        cum_time_list.append(running_time)

        n = k + 1
        if n >= max(params.min_cycles, params.window):
            w = _mode_freq(np.array(arms_list[-params.window :], dtype=int))
            if w >= params.mode_frac:
                good_streak += 1
            else:
                good_streak = 0
            if good_streak >= params.good_streak:
                stop_reason = "converged"
                k += 1
                break

        k += 1
        if k % 2000 == 0:
            el = time.time() - t0
            print(f"    … cycle {k:6d}  streak={good_streak:3d}  wall {el:.1f}s")

    arms = np.array(arms_list, dtype=int)
    cum_regret = np.array(cum_regret_list, dtype=np.float64)
    cum_time = np.array(cum_time_list, dtype=np.float64)
    per_c = np.array(per_cycle_regret, dtype=np.float64)
    cdt = np.array(cycle_time_list, dtype=np.float64)
    return {
        "arms": arms,
        "cum_regret": cum_regret,
        "cum_time": cum_time,
        "per_cycle_regret": per_c,
        "cycle_time": cdt,
        "num_cycles": int(arms.size),
        "stop_reason": stop_reason,
        "wall_seconds": time.time() - t0,
        "final_good_streak": int(good_streak),
    }


def _save_trace_csv(
    path: str,
    arms: np.ndarray,
    cycle_time: np.ndarray,
    per_cycle_regret: np.ndarray,
    cum_regret: np.ndarray,
    cum_time: np.ndarray,
) -> None:
    """One row per cycle. cycle is 1-based."""
    n = int(arms.size)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cycle",
                "arm",
                "cycle_time",
                "per_cycle_regret",
                "cum_regret",
                "cum_time",
            ]
        )
        for i in range(n):
            w.writerow(
                [
                    i + 1,
                    int(arms[i]),
                    f"{float(cycle_time[i]):.12g}",
                    f"{float(per_cycle_regret[i]):.12g}",
                    f"{float(cum_regret[i]):.12g}",
                    f"{float(cum_time[i]):.12g}",
                ]
            )


def main():
    out_dir = os.path.join(_RESEARCH, "qops_converge_runs", "data")
    csv_dir = os.path.join(out_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    pconv = ConvergeParams()
    envs = make_envs(K=50)
    base_meta = {
        "algorithm": "QOPS full (regenerative, lam_bar cap, monotone UCB, pooling)",
        "converge": asdict(pconv),
        "K": 50,
        "csv_columns": "cycle, arm, cycle_time, per_cycle_regret, cum_regret, cum_time",
    }

    for eid, env in envs.items():
        print("=" * 60)
        print(eid, env.name)
        print(f"  oracle: best_arm={env.best_arm}  value={env.best_arm_value:.6f}")
        res = run_qops_full_until_converge(env, pconv, seed=42, apply_lam_bar_cap=True)
        csv_path = os.path.join(csv_dir, f"{eid}.csv")
        _save_trace_csv(
            csv_path,
            res["arms"],
            res["cycle_time"],
            res["per_cycle_regret"],
            res["cum_regret"],
            res["cum_time"],
        )
        base = os.path.join(out_dir, eid)
        meta = {
            **base_meta,
            "env_id": eid,
            "env_name": env.name,
            "best_arm": int(env.best_arm),
            "best_arm_value": float(env.best_arm_value),
            "num_cycles": res["num_cycles"],
            "stop_reason": res["stop_reason"],
            "wall_seconds": res["wall_seconds"],
            "final_good_streak": res["final_good_streak"],
            "csv_path": os.path.relpath(csv_path, _RESEARCH).replace("\\", "/"),
        }
        with open(f"{base}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(
            f"  → {res['num_cycles']} cycles, {res['stop_reason']}, "
            f"wall {res['wall_seconds']:.1f}s  → {csv_path}"
        )

    print("Done. CSV traces in:", csv_dir)


if __name__ == "__main__":
    main()
