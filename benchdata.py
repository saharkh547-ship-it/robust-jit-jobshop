"""Standard job-shop benchmark instances: FT06 and LA01.

Data transcribed from the JSPLIB mirror (tamy0612/JSPLIB, file instances/ft06
and instances/la01) of the OR-Library collection jobshop1.txt (Beasley, 1990).
Format per job line: (machine, processing time) pairs, machines 0-indexed.
Known optimal makespans (minimization over all machine sequences, releases 0):
FT06 = 55 (Fisher & Thompson, 1963), LA01 = 666 (Lawrence, 1984); for LA01 the
optimum equals the load of the most heavily loaded machine (666), which
verifies the transcription.
"""

FT06 = {
    "name": "ft06",
    "J": 6, "M": 6,
    "opt_makespan": 55,
    # job: list of (machine, duration)
    "ops": [
        [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
        [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
        [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
        [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
        [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
        [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
    ],
}

LA01 = {
    "name": "la01",
    "J": 10, "M": 5,
    "opt_makespan": 666,
    "ops": [
        [(1, 21), (0, 53), (4, 95), (3, 55), (2, 34)],
        [(0, 21), (3, 52), (4, 16), (2, 26), (1, 71)],
        [(3, 39), (4, 98), (1, 42), (2, 31), (0, 12)],
        [(1, 77), (0, 55), (4, 79), (2, 66), (3, 77)],
        [(0, 83), (3, 34), (2, 64), (1, 19), (4, 37)],
        [(1, 54), (2, 43), (4, 79), (0, 92), (3, 62)],
        [(3, 69), (4, 77), (1, 87), (2, 87), (0, 93)],
        [(2, 38), (0, 60), (1, 41), (3, 24), (4, 83)],
        [(3, 17), (1, 49), (4, 25), (0, 44), (2, 98)],
        [(4, 77), (3, 79), (2, 43), (1, 75), (0, 96)],
    ],
}


def bench_instance(spec, n_rounds=1):
    """Build a core.Instance-compatible object from a benchmark spec.

    Due dates follow the paper's repetitive-shop protocol:
      T = 1.1 * max machine load,   Z_j(n) = n*T + P_j + U(0, T),
    drawn with a per-call rng so that pilots and test draws are reproducible.
    """
    import numpy as np
    from core import Instance

    J, M = spec["J"], spec["M"]
    route = [[m for m, _p in spec["ops"][j]] for j in range(J)]
    p = np.array([[pt for _m, pt in spec["ops"][j]] for j in range(J)], dtype=float)
    load = np.zeros(M)
    for j in range(J):
        for k in range(M):
            load[route[j][k]] += p[j, k]
    T = 1.1 * load.max()
    P = p.sum(axis=1)

    class BenchInst(Instance):
        pass

    bi = BenchInst(J, M, route, p, T, P, seed=0, due=None)
    bi.spec_name = spec["name"]
    bi.opt_makespan = spec["opt_makespan"]
    bi.machine_load = load
    return bi


def draw_due(bi, seed, n_rounds=1):
    """Draw due dates for one benchmark test instance (reproducible)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    due = np.empty((n_rounds, bi.J))
    for n in range(n_rounds):
        due[n] = n * bi.T + bi.P + rng.uniform(0, bi.T, size=bi.J)
    return due
