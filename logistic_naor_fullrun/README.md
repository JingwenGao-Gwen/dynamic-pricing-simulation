# Logistic + Naor (`logistic_naor`) — full time-budget runs

Mirrors `logsig_fullrun/` for the Naor-style environment from `run_qops_fixed_T.make_envs()['logistic_naor']` (`make_logpow` with κ=1.0, a=0.01, Λ=3, …).

## Paper-aligned time budget

From `qops_converge_runs/data_paper_style/logistic_naor/meta.json`:

| Quantity | Value |
|----------|-------|
| **T_MAX** (`total_sim_time_per_seed`) | `442093.5259532547` |
| **DELTA_T** | `45` (= ⌈`compute_delta_t()`⌉ on Instance A; raw ≈ 44.21) |
| **NUM_FIXED** | `9905` (= ⌈T_MAX / DELTA_T⌉ + 80) |
| **NUM_CYCLES** | Prefer **`results/cycle_calibration.json`** (see below). If missing/stale, **`NUM_CYCLES_FALLBACK`** = `17500`. |

Instance A uses Λ=3.0; Instance B uses Λ=3.05 (same τ*=8, smaller revenue gap — see `run_all.py`).

## Calibrating `NUM_CYCLES` (short QOPS runs)

Regenerative algorithms accumulate **less** time per cycle during exploration than at τ*, so `T_MAX / compute_delta_t()` is not enough. The runner can **measure** `mean_time[-1]` from `run_qops_multi` on Instance A and scale `NUM_CYCLES` until `mean_time[-1] ≥ T_MAX × margin` (default margin `1.06`), using only **4 paths** per round by default.

```bash
# Write results/cycle_calibration.json and exit
python run_all.py --calibrate-cycles

# Optional: more paths / tighter margin
python run_all.py --calibrate-cycles --calib-paths 6 --calib-margin 1.08

# Full run: calibrate first only if JSON is missing or does not match T_MAX / env
python run_all.py --auto-calibrate
```

Later `python run_all.py` (without `--auto-calibrate`) **loads** matching `cycle_calibration.json` automatically; otherwise it prints a hint and uses the fallback.

## Usage

```bash
set PYTHONUNBUFFERED=1
python run_all.py --calibrate-cycles
python run_all.py 2>&1 | tee run.log
python plot_all.py
```

Plots: `figures/lognaor_trajectory.{png,pdf}`, `lognaor_instance_cmp`, `lognaor_ablation`.
