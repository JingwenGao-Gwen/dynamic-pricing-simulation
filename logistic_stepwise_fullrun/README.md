# logistic_stepwise full-run

Paper-aligned time budget and plotting for **Logistic + Stepwise** demand (`logistic_stepwise`), mirroring `logsig_fullrun/`.

## Run

```text
set PYTHONUNBUFFERED=1
cd logistic_stepwise_fullrun
python run_all.py 2>&1 | tee run_log.txt
python plot_all.py
```

**Minimal simulations (no重复):** default `run_all.py` runs **traj** (inst A+B, 11 algorithms → **44 files** if each run writes `.npz` + `_meta.json`) then **ablation** only `no_monotone` / `no_pooling` on B (2 runs; traj 已覆盖 Instance B 上其余算法). Use `--only traj` or `--only ablation` to split.

## Final schedule constants

| Quantity | Value | Notes |
|----------|------:|-------|
| **T_MAX** | `341182.1082499759` | `total_sim_time_per_seed` from `qops_converge_runs/data_paper_style/logistic_stepwise/meta.json` |
| **DELTA_T** | `34.11821082499759` | `make_instance_a(50).compute_delta_t()` (mean cycle at τ*) |
| **NUM_FIXED** | `10010` | `ceil(T_MAX / DELTA_T) + 10` (computed in `run_all.py` at import) |
| **NUM_CYCLES** | `15000` | Raised after a 2-seed probe at 11k still ended below **T_MAX**; 15k gives headroom |

Instance A matches `run_qops_fixed_T.make_envs()['logistic_stepwise']`. Instance B uses `h2=0.020` (`CASES['logstep']['nearcrit']`).

## Outputs

- `results/`: `instA_*.npz`, `instB_*.npz`, `instB_abl_no_monotone.npz`, `instB_abl_no_pooling.npz` (+ matching `_meta.json` when written)
- `figures/`: `logstep_trajectory.{png,pdf}`, `logstep_instance_cmp.{png,pdf}`, `logstep_ablation.{png,pdf}`
