"""Recompute the E2 descriptive statistics and Holm-adjusted paired tests.

All three optimization methods are compared on the same 40 instances and use
best-of-two initialization values. This script reproduces Table 1 and the
statistical values discussed in the manuscript.
"""
from __future__ import annotations
import json
import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
SIZES = ["3x3", "6x4", "10x5", "15x8", "20x10"]


def load_parts(size: str):
    parts = [json.load(open(os.path.join(RESULTS, f"e2_{size}.json")))]
    if size == "20x10":
        parts += [
            json.load(open(os.path.join(RESULTS, "e2_20x10_14.json"))),
            json.load(open(os.path.join(RESULTS, "e2_20x10_28.json"))),
        ]
    return parts


def cat(parts, key):
    return np.concatenate([np.asarray(d["F"][key], dtype=float) for d in parts])


def round_half_up(value, ndigits=2):
    quantum = Decimal("1").scaleb(-ndigits)
    return float(Decimal(str(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


rows, p_raw = [], []
for size in SIZES:
    parts = load_parts(size)
    dca = np.minimum(cat(parts, "dca0"), cat(parts, "dcals"))
    sub = cat(parts, "sub")
    adam = cat(parts, "adam")
    p_sub = float(wilcoxon(dca, sub, alternative="two-sided").pvalue)
    p_adam = float(wilcoxon(dca, adam, alternative="two-sided").pvalue)
    p_raw.extend([p_sub, p_adam])
    weights = np.asarray([len(np.asarray(d["F"]["dca0"])) for d in parts], dtype=float)
    def weighted_mean(field, method):
        vals = np.asarray([d[field][method] for d in parts], dtype=float)
        return float(np.average(vals, weights=weights))
    dca_time_ms = 1000.0 * (weighted_mean("times", "dca0") + weighted_mean("times", "dcals"))
    dca_lps = weighted_mean("iters", "dca0") + weighted_mean("iters", "dcals")
    rows.append({
        "size": size,
        "dca_mean": float(dca.mean()), "dca_sd": float(dca.std(ddof=1)),
        "sub_mean": float(sub.mean()), "sub_sd": float(sub.std(ddof=1)),
        "adam_mean": float(adam.mean()), "adam_sd": float(adam.std(ddof=1)),
        "p_raw_subgradient": p_sub, "p_raw_adam": p_adam,
        "dca_time_ms_two_starts": dca_time_ms,
        "dca_lps_two_starts": dca_lps,
        "subgradient_time_s_two_starts": weighted_mean("times", "sub"),
        "adam_time_s_two_starts": weighted_mean("times", "adam"),
    })

p_holm = holm_adjust(p_raw)
for i, row in enumerate(rows):
    row["p_holm_subgradient"] = float(p_holm[2 * i])
    row["p_holm_adam"] = float(p_holm[2 * i + 1])
    print(
        row["size"],
        f'DCA {row["dca_mean"]:.2f} +/- {row["dca_sd"]:.2f};',
        f'SG {row["sub_mean"]:.2f} +/- {row["sub_sd"]:.2f};',
        f'Adam {row["adam_mean"]:.2f} +/- {row["adam_sd"]:.2f};',
        f'p_Holm={row["p_holm_subgradient"]:.5g}, {row["p_holm_adam"]:.5g}',
        f'time_ms={row["dca_time_ms_two_starts"]:.2f}, LPs={round_half_up(row["dca_lps_two_starts"]):.2f}',
    )

out = {
    "n_paired_tests": len(p_raw),
    "adjustment": "Holm step-down adjustment over all ten paired Wilcoxon tests",
    "rows": rows,
}
with open(os.path.join(RESULTS, "e2_statistics_corrected.json"), "w") as f:
    json.dump(out, f, indent=2)
