"""Numerically verify R(t) has decreasing slope (sub-linear growth)."""
from __future__ import annotations

import csv
import os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "data_paper_style")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return np.array([row[1:] for row in rows[1:]], dtype=np.float64)


for eid in ["logistic_naor", "logistic_power",
            "logistic_stepwise", "logistic_sigmoid"]:
    R = read_csv(os.path.join(ROOT, eid, "regrets.csv"))
    T = read_csv(os.path.join(ROOT, eid, "times.csv"))
    R_mean = R.mean(axis=0)
    t_mean = T.mean(axis=0)
    n = len(R_mean)

    early_slope = R_mean[n // 10] / t_mean[n // 10]
    mid_slope = (R_mean[n // 2] - R_mean[n // 4]) / \
                (t_mean[n // 2] - t_mean[n // 4])
    late_slope = (R_mean[-1] - R_mean[3 * n // 4]) / \
                 (t_mean[-1] - t_mean[3 * n // 4])

    R_over_t_first = R_mean[0] / t_mean[0]
    R_over_t_last = R_mean[-1] / t_mean[-1]

    print(f"\n[{eid}]")
    print(f"   R(t1)/t1   = {R_over_t_first:.4f}    "
          f"R(tN)/tN   = {R_over_t_last:.5f}    "
          f"ratio = {R_over_t_first / R_over_t_last:.1f}x reduction")
    print(f"   slope @  10%t = {early_slope:.5f}    "
          f"slope @ 25-50%t = {mid_slope:.5f}    "
          f"slope @ 75-100%t = {late_slope:.5f}    "
          f"early/late = {early_slope / max(late_slope, 1e-9):.1f}x reduction")
