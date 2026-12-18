"""Horizon-wide N=8 joint release DC optimization (open-loop) vs E4 controllers.

For each E4 test instance (seed 6000+, eight rounds), all eight release
vectors are optimized jointly by the horizon-wide LP-DCA (mode-timing
alternation, monotone releases).  The resulting open-loop plan is realized
under exact and noisy durations with the E4 noise protocol, and compared with
the stored E4 controller costs on the same instances and realizations using
paired cluster bootstrap.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from core import make_instance
from horizon import horizon_solve, episode_openloop

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

NROUNDS = 8
NTEST = 40
NNOISE = {"exact": 1, "noisy": 5}

for J, M in [(6, 4), (10, 5)]:
    for setting in ("exact", "noisy"):
        tag = f"{J}x{M}_{setting}"
        e4 = json.load(open(os.path.join(OUT, f"e4_{tag}.json")))
        rule_dca = e4["rule_dca"]
        costs = np.zeros((NTEST, NNOISE[setting]))
        preds, times, nlps, iters, inits = [], [], [], [], []
        for i in range(NTEST):
            inst = make_instance(J, M, seed=6000 + i, n_rounds=NROUNDS)
            res = horizon_solve(inst, inst.due, NROUNDS, rule_dca)
            preds.append(float(res["predicted"]))
            times.append(float(res["time_s"]))
            nlps.append(int(res["nlp"]))
            iters.append(int(res["iters"]))
            inits.append(res["init"])
            for r in range(NNOISE[setting]):
                seed = i * 101 + r
                costs[i, r] = episode_openloop(inst, res["modes"], res["U"],
                                               setting, seed)
            if (i + 1) % 10 == 0:
                print(f"[{tag}] {i+1:02d}/40 solved, mean cost so far "
                      f"{costs[:i+1].mean():.1f}", flush=True)
        out = {
            "size": f"{J}x{M}", "setting": setting, "rule": rule_dca,
            "n": NTEST, "nnoise": NNOISE[setting],
            "predicted": preds, "solve_time_s": times, "nlp": nlps,
            "iters": iters, "init": inits,
            "costs": costs.tolist(),
            "mean_cost": float(costs.mean()),
            "mean_solve_time_s": float(np.mean(times)),
            "mean_nlp": float(np.mean(nlps)),
        }
        # exact-setting consistency: realized == predicted
        if setting == "exact":
            out["max_abs_pred_minus_realized"] = float(
                np.max(np.abs(np.array(preds) - costs[:, 0])))
        # paired cluster bootstrap against the E4 controllers
        ref = costs.mean(axis=1)
        rng = np.random.default_rng(20261216 + J * 100 + M + (1 if setting == "noisy" else 0))
        picks = rng.integers(0, NTEST, size=(10000, NTEST))
        boot = {"unit": "job-shop instance; noise draws averaged within instance",
                "replicates": 10000,
                "paired_difference_horizon_minus_baseline": {}}
        for strat in ("const", "dca", "dcap", "mpc", "mpcp"):
            if strat not in e4["costs"]:
                continue
            base = np.asarray(e4["costs"][strat], dtype=float).reshape(NTEST, -1)
            bm = base.mean(axis=1)
            diffs = bm - ref            # positive: baseline worse than horizon
            bs = diffs[picks].mean(axis=1)
            boot["paired_difference_horizon_minus_baseline"][strat] = {
                "mean": float(diffs.mean()),
                "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                "baseline_mean": float(bm.mean()),
            }
        out["boot"] = boot
        with open(os.path.join(OUT, f"e8_horizon_{tag}.json"), "w") as f:
            json.dump(out, f, indent=2)
        msg = (f"[{tag}] horizon mean={out['mean_cost']:.1f} "
               f"solve={out['mean_solve_time_s']*1000:.0f}ms "
               f"nlp={out['mean_nlp']:.1f}")
        if setting == "exact":
            msg += f" pred-real diff={out['max_abs_pred_minus_realized']:.2e}"
        for strat, bb in boot["paired_difference_horizon_minus_baseline"].items():
            msg += f" | {strat} vs H: {bb['mean']:.0f} {bb['ci95']}"
        print(msg, flush=True)
