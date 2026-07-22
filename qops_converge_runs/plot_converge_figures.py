"""
Load qops_converge_runs/data/csv/{env_id}.csv and draw diagnostics.
Saves PDF+PNG to qops_converge_runs/figures/
"""

from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "data")
DATA_CSV = os.path.join(DATA, "csv")
FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)


def load_trace(eid: str) -> dict:
    path = os.path.join(DATA_CSV, f"{eid}.csv")
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = list(r)
    if not rows:
        raise FileNotFoundError(path)
    return {
        "arms": np.array([int(x["arm"]) for x in rows], dtype=int),
        "cum_regret": np.array(
            [float(x["cum_regret"]) for x in rows], dtype=np.float64
        ),
        "cum_time": np.array([float(x["cum_time"]) for x in rows], dtype=np.float64),
        "per_cycle_regret": np.array(
            [float(x["per_cycle_regret"]) for x in rows], dtype=np.float64
        ),
        "cycle_time": np.array(
            [float(x["cycle_time"]) for x in rows], dtype=np.float64
        ),
    }

ENVS = [
    "logistic_naor",
    "logistic_power",
    "logistic_stepwise",
    "logistic_sigmoid",
]


def rolling_mode_freq(arms: np.ndarray, w: int) -> np.ndarray:
    n = len(arms)
    out = np.full(n, np.nan)
    for i in range(w - 1, n):
        win = arms[i - w + 1 : i + 1]
        b = np.bincount(win, minlength=int(win.max()) + 1)
        out[i] = b.max() / w
    return out


def load_meta(eid: str) -> dict:
    with open(os.path.join(DATA, f"{eid}_meta.json"), encoding="utf-8") as f:
        return json.load(f)


def plot_one(eid: str, ax_r, ax_a, w_meta: int):
    meta = load_meta(eid)
    p = load_trace(eid)
    arms = p["arms"].astype(int)
    R = p["cum_regret"].astype(float)
    # pr, Tt available as p['per_cycle_regret'], p['cum_time'] if needed
    best = int(meta["best_arm"])
    cycles = np.arange(1, len(arms) + 1)
    w = w_meta
    mode_frac_ts = rolling_mode_freq(arms, w)

    ax_r.plot(cycles, R, color="#1976D2", lw=1.2, label="cum. regret")
    ax_r.set_xlabel("cycle $t$")
    ax_r.set_ylabel("cumulative regret")
    ax_r.grid(alpha=0.3)
    title = meta.get("env_name", eid)
    if len(title) > 45:
        title = title[:42] + "…"
    ax_r.set_title(f'{eid}\n{title}  ·  stop: {meta["stop_reason"]}')

    ax_a.step(cycles, arms, where="post", color="#5C6BC0", lw=0.8, label=r"$\tau_t$")
    ax_a.axhline(best, color="#E91E63", ls="--", lw=1.0, label=f"opt $\\tau^*$={best}")
    ax2 = ax_a.twinx()
    valid = np.isfinite(mode_frac_ts)
    ax2.plot(
        cycles[valid], mode_frac_ts[valid], color="#FF8F00", lw=1.0, alpha=0.85, label=f"mode frac ({w})"
    )
    ax2.set_ylabel(f"mode share in last {w} cycles", color="#FF8F00")
    ax2.set_ylim(0, 1.05)
    ax_a.set_xlabel("cycle $t$")
    ax_a.set_ylabel("threshold (arm) $\\tau$")
    ax_a.legend(loc="upper left", fontsize=7)
    h2, l2 = ax2.get_legend_handles_labels()
    if h2:
        ax2.legend(h2, l2, loc="lower right", fontsize=7)

    last = arms[-w:]
    bcnt = np.bincount(last, minlength=arms.max() + 1)
    mod = int(bcnt.argmax())
    hit = float(bcnt[best]) / w
    return {
        "eid": eid,
        "num_cycles": len(arms),
        "stop_reason": meta["stop_reason"],
        "best_arm": best,
        "last_window_mode": mod,
        "last_window_opt_share": hit,
    }


def plot_summary_grid():
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=False, sharey=False)
    w = load_meta(ENVS[0])["converge"]["window"]
    stats = []
    for ax, eid in zip(axes.ravel(), ENVS):
        p = load_trace(eid)
        arms = p["arms"].astype(int)
        R = p["cum_regret"].astype(float)
        meta = load_meta(eid)
        best = int(meta["best_arm"])
        cycles = np.arange(1, len(arms) + 1)
        ax_twin = ax.twinx()
        ax.plot(cycles, R, color="#1565C0", lw=1.0, label="cum. regret")
        ax_twin.step(cycles, arms, where="post", color="#90A4AE", lw=0.6, alpha=0.9)
        ax_twin.axhline(best, color="#C62828", ls="--", lw=0.8)
        ax.set_title(
            f'{eid}  |  {meta["stop_reason"]}  |  $T$={len(arms)}  |  $\\tau^*$={best}'
        )
        ax.set_xlabel("cycle")
        ax.set_ylabel("cumulative regret", color="#1565C0")
        ax_twin.set_ylabel("τ (grey)", color="#90A4AE")
        ax.grid(alpha=0.25)
        last = arms[-w:]
        hit = float(np.sum(last == best)) / w
        stats.append(
            f"{eid}: converged={meta['stop_reason']=='converged'}, last-{w} opt-share={hit:.2f}, mode={int(np.argmax(np.bincount(last)))}\n"
        )
    fig.suptitle("QOPS full — four environments (cumulative regret + arm vs optimal τ*)", y=1.02)
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(os.path.join(FIG, f"summary_4envs{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return stats


def main():
    w = load_meta(ENVS[0])["converge"]["window"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    top = axes[0, :]
    bot = axes[1, :]
    report = []
    for j, eid in enumerate(ENVS):
        st = plot_one(eid, top[j], bot[j], w)
        d = load_trace(eid)
        st["R_final"] = float(d["cum_regret"][-1])
        st["time_final"] = float(d["cum_time"][-1])
        report.append(st)
    fig.suptitle(
        f"QOPS full: regret (top) & arms + rolling mode share w={w} (bottom) — orange curve ≥0.9 triggers stop streak"
    )
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(os.path.join(FIG, f"converge_detail_4envs{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    stats = plot_summary_grid()
    with open(os.path.join(FIG, "converge_report.txt"), "w", encoding="utf-8") as f:
        f.write("Convergence (per pre-set rule) and last-window vs oracle τ*\n\n")
        for s in report:
            line = (
                f"{s['eid']}: stop={s['stop_reason']}, cycles={s['num_cycles']}, "
                f"opt_τ={s['best_arm']}, last{w} mode={s['last_window_mode']}, "
                f"last{w} share@opt={s['last_window_opt_share']:.3f}, "
                f"R_end={s['R_final']:.2f}, sim_time={s['time_final']:.2f}\n"
            )
            f.write(line)
        f.write("\n")
        f.writelines(stats)
        f.write(
            "\n"
            "Notes:\n"
            "  (A) 'stop=converged' means the PRESET rule fired: in the last 200 cycles,\n"
            "      the modal arm share >= 0.9 for 25 consecutive check steps (policy stabilized).\n"
            "  (B) 'last200 share@opt' = fraction of the LAST 200 cycles using oracle τ*.\n"
            "      High (A) does NOT guarantee high (B) — a stable wrong arm can still stop the run.\n"
            "  (C) Cumulative regret is a random walk with positive drift: the curve wiggles by nature;\n"
            "      it will not 'flatten' to a horizontal line in finite time.\n"
        )

    print("Figures ->", FIG)
    for line in open(os.path.join(FIG, "converge_report.txt"), encoding="utf-8"):
        print(line, end="")

    # τ histogram + R(t)/t (cycle & sim time)
    from plot_tau_hist_RoverT import plot_combined_4x2, plot_R_over_simtime_row

    plot_combined_4x2()
    plot_R_over_simtime_row()
    print("Also: tau_hist_R_over_t_cycles, R_over_t_simtime ->", FIG)


if __name__ == "__main__":
    main()
