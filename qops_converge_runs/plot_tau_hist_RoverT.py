"""
 τ selection histogram (per arm) +  R(t)/t  curve for each environment.

  R(t)  = cum_regret at end of cycle t (from CSV)
  t     = cycle index 1..T
  R(t)/t = cumulative mean regret so far (NOT derivative)

Also saves regret rate vs simulation time: R(t_e)/t_e  where t_e = cum_time.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_converge_figures import ENVS, FIG, load_meta, load_trace

os.makedirs(FIG, exist_ok=True)


def _tau_histogram(ax, arms: np.ndarray, K: int, best_arm: int, title: str) -> None:
    counts = np.bincount(arms, minlength=K)[:K]
    x = np.arange(K)
    ax.bar(
        x,
        counts,
        width=0.85,
        color="#455A64",
        edgecolor="white",
        linewidth=0.35,
    )
    ax.axvline(
        best_arm,
        color="#C62828",
        ls="--",
        lw=1.3,
        label=rf"oracle $\tau^*={best_arm}$",
    )
    ax.set_xlabel(r"arm / threshold $\tau$")
    ax.set_ylabel("count (# cycles)")
    ax.set_xlim(-0.5, K - 0.5)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def _R_over_t_cycles(ax, cum_regret: np.ndarray, eid: str) -> None:
    """R(t)/t  with  t = cycle index 1..T."""
    t = np.arange(1, len(cum_regret) + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = cum_regret / t
    ax.plot(t, ratio, color="#1B5E20", lw=1.0)
    ax.set_xlabel("cycle $t$")
    ax.set_ylabel(r"$R(t)\,/\,t$  (per-cycle, cumulative mean)")
    ax.set_title(f"{eid}:  $R(t)/t$  vs cycle")
    ax.grid(alpha=0.3)


def _R_over_cumtime(ax, cum_regret: np.ndarray, cum_time: np.ndarray, eid: str) -> None:
    """Regret / elapsed simulation time (both cumulative): useful when cycle lengths differ."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(
            cum_regret,
            cum_time,
            out=np.zeros_like(cum_regret),
            where=cum_time > 0,
        )
    ax.plot(cum_time, ratio, color="#4A148C", lw=1.0)
    ax.set_xlabel("cumulative sim time  $t$")
    ax.set_ylabel(r"$R(t)\,/\,t$  (cumulative regret / time so far)")
    ax.set_title(f"{eid}:  $R/ t$  vs sim time (optional)")
    ax.grid(alpha=0.3)


def plot_combined_4x2() -> None:
    """4 rows (env) × 2 cols: τ histogram, R(t)/t vs cycle."""
    fig, axes = plt.subplots(len(ENVS), 2, figsize=(11, 2.6 * len(ENVS)))
    if len(ENVS) == 1:
        axes = np.array([axes])
    for i, eid in enumerate(ENVS):
        meta = load_meta(eid)
        tr = load_trace(eid)
        arms = tr["arms"]
        K = int(meta.get("K", 50))
        best = int(meta["best_arm"])
        name = meta.get("env_name", eid)
        if len(name) > 50:
            name = name[:47] + "…"
        _tau_histogram(
            axes[i, 0],
            arms,
            K,
            best,
            f"{eid}\n{name}",
        )
        _R_over_t_cycles(axes[i, 1], tr["cum_regret"], eid)
    fig.suptitle(
        "Left: histogram of selected τ (full run)  |  "
        "Right:  $R(t)/t$  with  $R$=cumulative regret,  $t$=cycle",
        y=1.00,
    )
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(
            os.path.join(FIG, f"tau_hist_R_over_t_cycles{ext}"),
            dpi=150,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_R_over_simtime_row() -> None:
    """Single row of 4 panels: R/cum_time vs cum_time (same R(t)/t spirit on time axis)."""
    fig, axes = plt.subplots(1, len(ENVS), figsize=(3.4 * len(ENVS), 3.0), sharey=False)
    for j, eid in enumerate(ENVS):
        tr = load_trace(eid)
        _R_over_cumtime(axes[j], tr["cum_regret"], tr["cum_time"], eid)
    fig.suptitle(
        r"Cumulative $R$ / cumulative sim time  vs  time  (analog of $R(t)/t$ on clock time)"
    )
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(
            os.path.join(FIG, f"R_over_t_simtime{ext}"),
            dpi=150,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    plot_combined_4x2()
    plot_R_over_simtime_row()
    print("Saved ->", os.path.join(FIG, "tau_hist_R_over_t_cycles.png"))
    print("Saved ->", os.path.join(FIG, "R_over_t_simtime.png"))
