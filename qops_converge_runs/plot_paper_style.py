"""
Plot QOPS fixed-T multi-seed results (paper-style figures).

Reads from:  data_paper_style/{env_id}/{arms,regrets,times}.csv
             data_paper_style/{env_id}/meta.json

Produces (under figures_paper_style/):

  1. cum_regret_4envs.{png,pdf}      mean ± SE of cumulative regret vs sim time
  2. R_over_t_4envs.{png,pdf}        mean ± SE of R(t)/t vs sim time
  3. arm_hist_4envs.{png,pdf}        histogram of selected arms in last 30%
                                     of periods, oracle τ* annotated
  4. summary_grid.{png,pdf}          2×4 grid: row1 cum regret, row2 R(t)/t
  5. final_arm_table.csv             per-env: τ*, mode arm, % seeds = τ*, etc.
"""

from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(_THIS, "data_paper_style")
FIG_ROOT = os.path.join(_THIS, "figures_paper_style")
os.makedirs(FIG_ROOT, exist_ok=True)


ENV_ORDER = ["logistic_naor", "logistic_power", "logistic_stepwise",
             "logistic_sigmoid"]
ENV_LABEL = {
    "logistic_naor":     "Logistic + Naor (linear h, κ=1)",
    "logistic_power":    "Logistic + Power-concave h (κ=0.7)",
    "logistic_stepwise": "Logistic + Stepwise h",
    "logistic_sigmoid":  "Logistic + Sigmoid h (Δ=1.0)",
}
ENV_COLOR = {
    "logistic_naor":     "#2196F3",
    "logistic_power":    "#43A047",
    "logistic_stepwise": "#FB8C00",
    "logistic_sigmoid":  "#E53935",
}


# ─────────────────────────────────────────────────────────────────────────────
# IO
# ─────────────────────────────────────────────────────────────────────────────


def _read_wide_csv(path: str, dtype) -> np.ndarray:
    """Read a senior-style CSV: row 0 is header, col 0 is row index."""
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        rows = list(r)
    # skip header
    data = [row[1:] for row in rows[1:]]
    return np.array(data, dtype=dtype)


def load_env(env_id: str) -> dict:
    env_dir = os.path.join(DATA_ROOT, env_id)
    meta_path = os.path.join(env_dir, "meta.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return {
        "meta": meta,
        "arms":    _read_wide_csv(os.path.join(env_dir, "arms.csv"),    np.int64),
        "regrets": _read_wide_csv(os.path.join(env_dir, "regrets.csv"), np.float64),
        "times":   _read_wide_csv(os.path.join(env_dir, "times.csv"),   np.float64),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────


def _mean_se(mat: np.ndarray):
    mean = mat.mean(axis=0)
    se = mat.std(axis=0, ddof=1) / np.sqrt(mat.shape[0]) if mat.shape[0] > 1 else \
        np.zeros_like(mean)
    return mean, se


def _plot_band(ax, t, mat, color, label, lw=2.0):
    mean, se = _mean_se(mat)
    ax.plot(t, mean, color=color, lw=lw, label=label)
    ax.fill_between(t, mean - se, mean + se, color=color, alpha=0.18,
                    linewidth=0)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1:  cumulative regret per env  (4 panels, mean ± SE)
# ─────────────────────────────────────────────────────────────────────────────


def fig_cum_regret(data_by_env: dict):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=False)
    axes = axes.ravel()
    for i, eid in enumerate(ENV_ORDER):
        d = data_by_env[eid]
        ax = axes[i]
        t = d["times"].mean(axis=0)
        _plot_band(ax, t, d["regrets"], color=ENV_COLOR[eid],
                   label=f"QOPS (mean ± SE, M={d['meta']['num_seeds']})")
        ax.set_title(f"{ENV_LABEL[eid]}\n"
                     f"τ*={d['meta']['best_arm_tau_star']}, "
                     f"R*={d['meta']['best_arm_value']:.4f}",
                     fontsize=11)
        ax.set_xlabel("simulation time")
        ax.set_ylabel("cumulative regret")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("QOPS: cumulative regret over fixed-time periods (paper-style)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG_ROOT, "cum_regret_4envs.png"), dpi=160)
    fig.savefig(os.path.join(FIG_ROOT, "cum_regret_4envs.pdf"))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2:  R(t)/t per env  (4 panels, mean ± SE)
# ─────────────────────────────────────────────────────────────────────────────


def fig_R_over_t(data_by_env: dict):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=False)
    axes = axes.ravel()
    for i, eid in enumerate(ENV_ORDER):
        d = data_by_env[eid]
        ax = axes[i]
        t = d["times"]
        ratio = d["regrets"] / np.where(t > 0, t, 1.0)
        tt = t.mean(axis=0)
        _plot_band(ax, tt, ratio, color=ENV_COLOR[eid],
                   label="R(t) / t")
        ax.axhline(0.0, color="k", lw=0.8, ls=":")
        ax.set_title(f"{ENV_LABEL[eid]}", fontsize=11)
        ax.set_xlabel("simulation time t")
        ax.set_ylabel("average regret R(t) / t")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
    fig.suptitle("QOPS: average regret per unit time  →  0  (paper-style)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG_ROOT, "R_over_t_4envs.png"), dpi=160)
    fig.savefig(os.path.join(FIG_ROOT, "R_over_t_4envs.pdf"))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3:  arm histogram in last 30% of periods, with oracle τ* annotated
# ─────────────────────────────────────────────────────────────────────────────


def fig_arm_hist(data_by_env: dict, last_frac: float = 0.30):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    axes = axes.ravel()
    for i, eid in enumerate(ENV_ORDER):
        d = data_by_env[eid]
        ax = axes[i]
        N = d["arms"].shape[1]
        cut = int((1 - last_frac) * N)
        last_arms = d["arms"][:, cut:].ravel()
        K = int(d["meta"]["K"])
        bins = np.arange(K + 1) - 0.5
        ax.hist(last_arms, bins=bins, color=ENV_COLOR[eid],
                edgecolor="white", alpha=0.85)
        tau_star = int(d["meta"]["best_arm_tau_star"])
        ax.axvline(tau_star, color="k", ls="--", lw=1.6,
                   label=f"τ* = {tau_star}")
        # mode
        vals, counts = np.unique(last_arms, return_counts=True)
        mode = int(vals[counts.argmax()])
        frac = counts.max() / last_arms.size
        ax.set_title(f"{ENV_LABEL[eid]}\n"
                     f"last {int(last_frac*100)}% of periods × {d['meta']['num_seeds']} seeds  "
                     f"|  mode arm = {mode}  ({100*frac:.1f}%)",
                     fontsize=10)
        ax.set_xlabel("arm τ")
        ax.set_ylabel("count")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle(
        f"QOPS: distribution of selected τ in the last {int(last_frac*100)}% of periods",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG_ROOT, "arm_hist_4envs.png"), dpi=160)
    fig.savefig(os.path.join(FIG_ROOT, "arm_hist_4envs.pdf"))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4:  combined comparison grid  (cum regret + R(t)/t in one figure)
# ─────────────────────────────────────────────────────────────────────────────


def fig_summary_grid(data_by_env: dict):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, eid in enumerate(ENV_ORDER):
        d = data_by_env[eid]
        t = d["times"].mean(axis=0)
        ax_top = axes[0, i]
        ax_bot = axes[1, i]

        _plot_band(ax_top, t, d["regrets"], color=ENV_COLOR[eid],
                   label=f"M={d['meta']['num_seeds']}")
        ax_top.set_title(ENV_LABEL[eid] +
                         f"\nτ*={d['meta']['best_arm_tau_star']}, "
                         f"R*={d['meta']['best_arm_value']:.4f}",
                         fontsize=10)
        ax_top.set_xlabel("simulation time")
        ax_top.set_ylabel("cum regret")
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(loc="lower right", fontsize=8)

        ratio = d["regrets"] / np.where(d["times"] > 0, d["times"], 1.0)
        _plot_band(ax_bot, t, ratio, color=ENV_COLOR[eid], label=None)
        ax_bot.axhline(0, color="k", lw=0.8, ls=":")
        ax_bot.set_xlabel("simulation time t")
        ax_bot.set_ylabel("R(t) / t")
        ax_bot.grid(True, alpha=0.3)

    fig.suptitle("QOPS  —  cumulative regret (top) and R(t)/t (bottom) per env",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG_ROOT, "summary_grid.png"), dpi=160)
    fig.savefig(os.path.join(FIG_ROOT, "summary_grid.pdf"))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Final-arm comparison table
# ─────────────────────────────────────────────────────────────────────────────


def write_final_arm_table(data_by_env: dict):
    out = os.path.join(FIG_ROOT, "final_arm_table.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "env_id", "tau_star", "R_star",
            "final_arm_mode", "frac_seeds_final_arm_eq_tau_star",
            "mode_arm_last30_frac",
            "mean_final_cum_regret", "se_final_cum_regret",
            "mean_R_over_t_final", "se_R_over_t_final",
            "num_seeds", "num_periods", "delta_t",
        ])
        for eid in ENV_ORDER:
            d = data_by_env[eid]
            arms = d["arms"]
            regrets = d["regrets"]
            times = d["times"]
            tau_star = int(d["meta"]["best_arm_tau_star"])

            final_arms = arms[:, -1]
            mode_final = int(np.bincount(final_arms).argmax())
            frac_eq_star = float((final_arms == tau_star).mean())

            cut = int(0.70 * arms.shape[1])
            last30 = arms[:, cut:].ravel()
            vals, counts = np.unique(last30, return_counts=True)
            mode_last30_frac = float(counts.max() / last30.size)

            final_R = regrets[:, -1]
            mu_R, se_R = float(final_R.mean()), float(
                final_R.std(ddof=1) / np.sqrt(len(final_R)) if len(final_R) > 1 else 0
            )
            ratio_final = regrets[:, -1] / np.where(times[:, -1] > 0,
                                                    times[:, -1], 1.0)
            mu_r, se_r = float(ratio_final.mean()), float(
                ratio_final.std(ddof=1) / np.sqrt(len(ratio_final))
                if len(ratio_final) > 1 else 0
            )
            w.writerow([
                eid, tau_star, f"{d['meta']['best_arm_value']:.6f}",
                mode_final, f"{frac_eq_star:.3f}",
                f"{mode_last30_frac:.3f}",
                f"{mu_R:.3f}", f"{se_R:.3f}",
                f"{mu_r:.6e}", f"{se_r:.6e}",
                d["meta"]["num_seeds"], d["meta"]["num_periods"],
                f"{d['meta']['delta_t']:.4f}",
            ])
    print("wrote", out)


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────


def main():
    data = {}
    missing = []
    for eid in ENV_ORDER:
        try:
            data[eid] = load_env(eid)
        except FileNotFoundError as e:
            missing.append((eid, str(e)))
    if missing:
        for eid, err in missing:
            print(f"[skip] {eid}: {err}", file=sys.stderr)
        if not data:
            sys.exit(1)

    fig_cum_regret(data)
    fig_R_over_t(data)
    fig_arm_hist(data)
    fig_summary_grid(data)
    write_final_arm_table(data)
    print("figures saved under:", FIG_ROOT)


if __name__ == "__main__":
    main()
