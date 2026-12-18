"""Rebuild the E6 ratio-of-means table from saved sensitivity summaries.

Only settings with one certified MILP reference for every method run are
reported. In particular, 10x5 at kappa=1.2 has 39 certified references but
40 DCA/subgradient runs and is deliberately left undefined here.
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

six = json.loads((ROOT / "results/e6_sens_6x4.json").read_text())
ten = json.loads((ROOT / "results/e6_sens_10x5.json").read_text())
rows = []
for i, (a, b) in enumerate(zip(six["settings"], ten["settings"])):
    row = {k: a[k] for k in ("kind", "kappa", "alpha", "beta")}
    for tag, item in (("6x4", a), ("10x5", b)):
        complete = item["n_certified"] == item.get("n_instances", 40)
        for method in ("dca", "sub"):
            if complete:
                row[f"{tag}_{method}"] = 100.0 * (
                    item[f"{method}_mean"] - item["milp_mean"]
                ) / item["milp_mean"]
            else:
                row[f"{tag}_{method}"] = None
        row[f"{tag}_n_certified"] = item["n_certified"]
    rows.append(row)

out = ROOT / "results/e6_ratio_of_means.json"
out.write_text(json.dumps(rows, indent=2) + "\n")
print(f"Wrote {out}")
