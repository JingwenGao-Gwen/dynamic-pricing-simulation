# Logistic + Power-concave — full time-budget runs (`logistic_power`)

Mirrors `logsig_fullrun/` for env id **`logistic_power`**.

## Final calibration (Instance A, `K=50`)

| Quantity | Value | Notes |
|----------|-------|--------|
| **T_MAX** | `200000` | `qops_converge_runs/data_paper_style/logistic_power/meta.json` → `total_sim_time_per_seed` |
| **DELTA_T** | `14` | `ceil(env.compute_delta_t())`; raw mean cycle at τ* ≈ `13.733` |
| **NUM_FIXED** | `15001` | `ceil(T_MAX/DELTA_T) + ceil(10000/DELTA_T)` → fixed-time horizon ≥ T_MAX + ~10k margin (same spirit as sigmoid’s 7000×30) |
| **NUM_CYCLES** | `20000` | Regenerative algorithms; short probe showed 15k cycles → mean terminal `cum_time` ≈ `1.58×10^5` &lt; T_MAX, so 20k chosen |

Recompute after code changes: run `python run_all.py --probe` (prints `compute_delta_t`, suggested `NUM_FIXED`, and a small multi-seed `mean_time[-1]` check).

## Layout

- `run_all.py` — experiments → `results/*.npz`
- `plot_all.py` — figures → `figures/logpow_{trajectory,instance_cmp,ablation}.{png,pdf}`

## Usage

```text
set PYTHONUNBUFFERED=1
python run_all.py  1> run_log.txt 2>&1
python plot_all.py
```

Optional: `python plot_all.py --only trajectory` (same for `instance_cmp`, `ablation`).
