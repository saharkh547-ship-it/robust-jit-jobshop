"""Shared experiment helpers."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from core import (make_instance, gt_decode, forward, jit_cost, dc_parts,
                  jit_cost_rob, robust_cost, dca, subgradient, adam_smooth,
                  multistart_best, RULES)

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RES, exist_ok=True)

ALPHA, BETA = 1.0, 3.0
LO, HI = 0.7, 1.3

def setup_round(inst, rule, seed=0):
    """Single-round setup: mode from GT rule with latest-start release, zero state."""
    Z = inst.due[0]
    J = inst.J
    u_ls = np.clip(Z - inst.P, 0.0, None)
    yprev = np.zeros(J); mprev = np.zeros(inst.M)
    mode, _ = gt_decode(inst, rule, u_ls, yprev, mprev, Z)
    return Z, u_ls, yprev, mprev, mode

def pick_rule(inst_list, sizes=None):
    """Pick GT rule minimizing mean single-round E/T with latest-start release."""
    best_rule, best_c = None, np.inf
    for rule in RULES:
        c = []
        for inst in inst_list:
            Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
            _, y, _ = forward(inst, mode, u_ls, yprev, mprev)
            c.append(jit_cost(y, Z, ALPHA, BETA))
        m = float(np.mean(c))
        if m < best_c:
            best_c, best_rule = m, rule
    return best_rule

def save(name, obj):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print("saved", name)
