"""Rerun ONLY the logistic_naor environment with the corrected parameters
(Lambda=3.0, a=0.01, p_l=1.0, p_h=3.0) and overwrite its CSVs / meta.json.

The other three envs in `data_paper_style/` are left untouched.
"""

from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from run_qops_fixed_T import FixedTConfig, make_envs, run_one_env  # noqa: E402

_RESEARCH = os.path.dirname(_HERE)


def main() -> None:
    cfg = FixedTConfig()
    out_dir = os.path.join(_RESEARCH, "qops_converge_runs", "data_paper_style")
    os.makedirs(out_dir, exist_ok=True)

    envs = make_envs(K=cfg.K)
    env_id = "logistic_naor"
    env = envs[env_id]
    print(f"Rerunning ONLY env: {env_id}")
    print(f"  env name : {getattr(env, 'name', '')}")
    print(f"  Lambda   : {env.Lambda}")
    print(f"  p_l, p_h : {env.pc}, {env.pc_h}")
    print(f"  best_arm : {env.best_arm}  best_value: {env.best_arm_value:.6f}")
    print("=" * 72)

    meta = run_one_env(env_id, env, cfg, out_dir)

    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {
            "algorithm": "QOPS (fixed-time windows, monotone-truncated UCB, "
                         "lam_bar cap, pooling)",
            "config": cfg.__dict__,
            "envs": {},
        }
    summary.setdefault("envs", {})[env_id] = meta
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print(f"Done.  Updated CSVs in: {os.path.join(out_dir, env_id)}")


if __name__ == "__main__":
    main()
