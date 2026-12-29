"""Reproducible audit of pair and ternary compact local certificates.

200 DCA stopping points are regenerated from the saved E2 test settings. The
240 supplemental points consist, for each of the 40 instances at sizes 3x3,
6x4 and 10x5, of (i) an independent uniform release vector and (ii) a
latest-start vector perturbed coordinatewise by U[-0.2,0.2] times the release
box width and clipped to the box. The seed is fixed below.

Every point is checked by the pair MILP, the ternary-support MILP, and exact
ternary enumeration over S with all remaining (linear) coordinates optimized
at a box endpoint. Timings are empirical wall-clock measurements.
"""
import json, os, time
import numpy as np
from core import make_instance, dca
from expcommon import setup_round
from cert_milp import certificate_milp
from ternary_cert_milp import ternary_certificate_milp, ternary_bruteforce_value

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SIZES = [(3,3),(6,4),(10,5),(15,8),(20,10)]
EXTRA_SEED = 3261226


def load_e2(tag):
    d = json.load(open(os.path.join(OUT, f"e2_{tag}.json")))
    if tag == "20x10":
        d = json.loads(json.dumps(d))
        for part in ("e2_20x10_14.json", "e2_20x10_28.json"):
            shard = json.load(open(os.path.join(OUT, part)))
            d["F"]["dca0"].extend(shard["F"]["dca0"])
            d["F"]["dcals"].extend(shard["F"]["dcals"])
    return d


def check_point(inst, mode, u, yprev, mprev, Z, kind, i, size):
    t0 = time.perf_counter()
    pair = certificate_milp(inst, mode, u, yprev, mprev, Z, time_limit=300.0)
    tpair = time.perf_counter() - t0
    tri = ternary_certificate_milp(inst, mode, u, yprev, mprev, Z, time_limit=300.0)
    bf = ternary_bruteforce_value(inst, mode, u, yprev, mprev, Z, max_patterns=2000000)
    if pair.get("value") is None or tri.get("value") is None or bf.get("status") != "ok":
        raise RuntimeError(f"unsolved/capped point: {size} {kind} {i} pair={pair} tri={tri} bf={bf}")
    tol = 2e-6 * max(1.0, abs(pair["value"]), abs(tri["value"]))
    if abs(pair["value"] - tri["value"]) > tol or abs(tri["value"] - bf["value"]) > tol:
        raise RuntimeError(f"certificate mismatch: {size} {kind} {i} pair={pair['value']} tri={tri['value']} enum={bf['value']}")
    return {
        "size": size, "kind": kind, "index": i,
        "pair_status": pair["status"], "ternary_status": tri["status"],
        "pair_value": pair["value"], "ternary_value": tri["value"],
        "enum_value": bf["value"], "abs_diff": max(abs(pair["value"]-tri["value"]), abs(tri["value"]-bf["value"])),
        "pair_binaries": pair["n_binaries"], "ternary_binaries": tri["n_binaries"],
        "integer_coordinates": tri["n_integer_coordinates"], "support_size": tri["support_size"],
        "patterns": bf["patterns_checked"],
        "pair_time_ms": 1000*tpair, "ternary_time_ms": 1000*tri["time_s"],
        "speedup": tpair/max(tri["time_s"],1e-12),
        "direction": tri["direction"],
    }


def main():
    rng = np.random.default_rng(EXTRA_SEED)
    records = []
    by_size = {}
    # The 200 DCA stopping points.
    for J,M in SIZES:
        tag = f"{J}x{M}"
        e2 = load_e2(tag)
        for i in range(40):
            inst = make_instance(J,M,seed=2000+i)
            Z,u_ls,yprev,mprev,mode = setup_round(inst,e2["rule"])
            r0 = dca(inst,mode,np.zeros(J),yprev,mprev,Z)
            rl = dca(inst,mode,u_ls,yprev,mprev,Z)
            u = r0["u"] if r0["F"] <= rl["F"] else rl["u"]
            rec = check_point(inst,mode,u,yprev,mprev,Z,"DCA",i,tag)
            records.append(rec)
            by_size.setdefault(tag,[]).append(rec)
            print(f"DCA {tag} {i+1:02d}/40: {rec['ternary_status']} phi={rec['ternary_value']:.6g} |S|={rec['support_size']} speedup={rec['speedup']:.1f}x",flush=True)
    # 240 deterministic supplemental release vectors; status is not pre-selected.
    extra_summary = {}
    for J,M in [(3,3),(6,4),(10,5)]:
        tag = f"{J}x{M}"
        e2 = load_e2(tag)
        for i in range(40):
            inst = make_instance(J,M,seed=2000+i)
            Z,u_ls,yprev,mprev,mode = setup_round(inst,e2["rule"])
            lo=np.zeros(J); hi=np.full(J,float(np.max(Z)))
            urand=rng.uniform(lo,hi)
            upert=np.clip(u_ls+rng.uniform(-0.2,0.2,size=J)*(hi-lo),lo,hi)
            for kind,u in (("uniform",urand),("perturbed-latest",upert)):
                rec=check_point(inst,mode,u,yprev,mprev,Z,kind,i,tag)
                records.append(rec)
                extra_summary.setdefault((tag,kind),[]).append(rec)
                print(f"EXTRA {tag} {kind} {i+1:02d}/40: {rec['ternary_status']} phi={rec['ternary_value']:.6g} |S|={rec['support_size']}",flush=True)
    summary={}
    for tag,recs in by_size.items():
        pair_bins=np.array([x["pair_binaries"] for x in recs],float)
        tri_bins=np.array([x["ternary_binaries"] for x in recs],float)
        pt=np.array([x["pair_time_ms"] for x in recs],float)
        tt=np.array([x["ternary_time_ms"] for x in recs],float)
        support=np.array([x["support_size"] for x in recs],float)
        summary[tag]={
            "n":len(recs),"local":sum(x["ternary_status"]=="local" for x in recs),
            "not_local":sum(x["ternary_status"]=="not_local" for x in recs),
            "mean_support_size":float(support.mean()),"max_support_size":int(support.max()),
            "mean_pair_binaries":float(pair_bins.mean()),"max_pair_binaries":int(pair_bins.max()),
            "mean_ternary_binaries":float(tri_bins.mean()),"max_ternary_binaries":int(tri_bins.max()),
            "mean_pair_time_ms":float(pt.mean()),"mean_ternary_time_ms":float(tt.mean()),
            "speedup_ratio_of_means":float(pt.mean()/tt.mean()),
            "mean_of_speedups":float(np.mean([x["speedup"] for x in recs])),
            "max_abs_value_difference":float(max(x["abs_diff"] for x in recs)),
            "max_local_phi":float(max([x["ternary_value"] for x in recs if x["ternary_status"]=="local"] or [0.])),
        }
    extras={}
    for (tag,kind),recs in extra_summary.items():
        extras[f"{tag}_{kind}"]={"n":len(recs),"local":sum(x["ternary_status"]=="local" for x in recs),
            "not_local":sum(x["ternary_status"]=="not_local" for x in recs),
            "max_abs_value_difference":float(max(x["abs_diff"] for x in recs)),
            "max_support_size":max(x["support_size"] for x in recs)}
    all_summary={
        "extra_seed":EXTRA_SEED,"n_total":len(records),"n_dca":200,"n_extra":240,
        "all_statuses_agree":all(x["pair_status"]==x["ternary_status"] for x in records),
        "all_bruteforce_values_agree":max(x["abs_diff"] for x in records)<=2e-6,
        "max_abs_value_difference":float(max(x["abs_diff"] for x in records)),
        "total_local":sum(x["ternary_status"]=="local" for x in records),
        "total_not_local":sum(x["ternary_status"]=="not_local" for x in records),
        "dca_local":sum(x["ternary_status"]=="local" for x in records if x["kind"]=="DCA"),
        "dca_not_local":sum(x["ternary_status"]=="not_local" for x in records if x["kind"]=="DCA"),
        "extra":extras,"dca_by_size":summary,"records":records}
    with open(os.path.join(OUT,"e5_ternary_cert_audit_440.json"),"w") as f: json.dump(all_summary,f,indent=2)
    print(json.dumps({k:v for k,v in all_summary.items() if k!="records"},indent=2))

if __name__=="__main__": main()
