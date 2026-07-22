# Queue-Aware Dynamic Pricing Simulation

This repository contains simulation code and reproducible experiments for a
queue-aware dynamic pricing problem. Customers arrive to a service system,
observe congestion, and decide whether to join based on price, utility, and
waiting cost. The goal is to learn a revenue-maximising threshold policy when
the demand environment is not fully known.

The current implementation compares QOPS-style learning policies with standard
bandit and search baselines under a common **real simulation-time budget**.

## Research questions

- How quickly does a pricing policy identify the optimal queue threshold?
- How does cumulative regret change across customer-utility and waiting-cost
  models?
- Which parts of QOPS matter most: structural pooling, monotonicity, the
  arrival-rate cap, or regenerative sampling?
- How do conclusions change in near-critical, heavier-load instances?

## Methods

The simulation framework includes:

- regenerative and fixed-time QOPS variants;
- UCB1, Thompson sampling, trisection, explore-then-commit, epsilon-greedy,
  successive elimination, and greedy baselines;
- ablations without monotonicity, structural pooling, or the arrival-rate cap;
- multiple queueing environments with logistic utility and Naor, power,
  stepwise, or sigmoid waiting costs;
- trajectory, instance-comparison, ablation, and convergence analyses.

## Repository layout

```text
.
|-- code/code/                    # Python environments, algorithms, and runners
|-- logsig_fullrun/               # Logistic-sigmoid fixed-budget experiment
|-- logistic_power_fullrun/       # Logistic-power experiment
|-- logistic_naor_fullrun/        # Logistic-Naor experiment
|-- logistic_stepwise_fullrun/    # Logistic-stepwise experiment
|-- qops_converge_runs/           # QOPS convergence-horizon calibration
|-- results/                      # Lightweight summary table and key figures
|-- *.cpp, *.hpp                  # Earlier C++ simulator implementation
|-- *.ipynb                       # Exploratory threshold/revenue analyses
`-- presentation-*.pdf            # Project presentations
```

Large Monte Carlo arrays, raw CSV exports, logs, executables, and Python cache
files are intentionally excluded. The checked-in code regenerates those
artifacts locally.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run an experiment

Each full-run directory is self-contained and writes generated arrays to its
own `results/` directory and plots to its own `figures/` directory.

```powershell
cd logsig_fullrun
python -u .\run_all.py
python .\plot_all.py
```

Replace `logsig_fullrun` with `logistic_power_fullrun`,
`logistic_naor_fullrun`, or `logistic_stepwise_fullrun` for the other
environments. Existing result arrays are skipped unless the runner is invoked
with `--force`. The Naor runner also supports `--calibrate-cycles`.

The full experiments use 20 independent paths per algorithm and long simulated
time horizons, so they can take substantial time. For development, reduce
`NUM_PATHS`, `NUM_CYCLES`, and `NUM_FIXED` in the selected runner.

## Time-budget design

QOPS is first run until its threshold choice stabilises. The resulting real
simulation time defines `T_MAX` for that environment. Every competing algorithm
is then run until it covers the same horizon. Plotting scripts interpolate all
paths onto a shared grid over `[0, T_MAX]`, making regret trajectories
comparable even when regenerative cycles have different lengths.

Calibration metadata is stored under
`qops_converge_runs/data_paper_style/<environment>/meta.json`.

## Selected outputs

### Convergence across four environments

![QOPS convergence summary](results/figures/convergence_summary_grid.png)

### Logistic-sigmoid regret trajectories

![Logistic-sigmoid trajectories](results/figures/logsig_trajectory.png)

### Logistic-power ablation

![Logistic-power ablation](results/figures/logpow_ablation.png)

### Logistic-Naor instance comparison

![Logistic-Naor instance comparison](results/figures/lognaor_instance_cmp.png)

### Logistic-stepwise regret trajectories

![Logistic-stepwise trajectories](results/figures/logstep_trajectory.png)

The lightweight threshold summary is available at
[`results/final_arm_table.csv`](results/final_arm_table.csv).

## Reproducibility notes

- The standard seed is `42`; experiment runners record per-run metadata.
- Generated `.npz` files are ignored because the complete set is several
  hundred megabytes.
- Figures in `results/figures/` are representative outputs from the completed
  simulations and can be regenerated from the local raw arrays.
- The experimental code evolved from the earlier C++ simulator retained in the
  repository root.

## Technologies

Python, NumPy, Matplotlib, stochastic simulation, queueing models, multi-armed
bandits, optimisation, and statistical visualisation.

