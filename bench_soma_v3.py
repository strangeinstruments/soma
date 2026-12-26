#!/usr/bin/env python3
"""Reproducible benchmark, cProfile hotspot dump, and numerical regression check for soma_v3."""
from __future__ import annotations

import cProfile
import io
import json
import math
import pathlib
import pstats
import random
import resource
import sys
import time
import tracemalloc

from curiosity_engine import LIBRARY, VALIDATION_STIM, est_ppt_from_workers
from eval_synthetic import make_plant, rmse
from soma_v3 import BudgetCuriosityEngine, CalibratedThermalBelief, coverage_90, gaussian_nll


def run_workload(seed: int = 11):
    """Representative workload: 3 synthetic plants + BudgetCuriosityEngine selection + validation."""
    out = {}
    for plant_kind in ("truth_1pole", "truth_2pole", "truth_misspec"):
        plant = make_plant(plant_kind)
        rng = random.Random(seed)
        belief = CalibratedThermalBelief(seed=42)
        eng = BudgetCuriosityEngine(safety_peak_limit_c=62.0)
        el_s, e_wh, t_cur = 0.0, 0.0, 35.0
        chosen = []
        while el_s < 100.0:
            rem_s = 100.0 - el_s
            rem_wh = 0.25 - e_wh
            avail = [s for s in LIBRARY if s.duration_s <= rem_s + 0.5]
            if not avail:
                break
            stim, _ = eng.select(belief, t_cur, rem_s, rem_wh, candidates=avail)
            if stim is None:
                break
            ts, ws = stim.profile(dt=0.5)
            ppt = [est_ppt_from_workers(w) for w in ws]
            y_obs = [y + rng.gauss(0.0, 0.30) for y in plant(ts, ppt, t_cur)]
            belief.update(ts, ppt, y_obs, max_workers=max(ws))
            e_wh += sum(ppt[i] * 0.5 for i in range(len(ts) - 1)) / 3600.0
            el_s += stim.duration_s
            t_cur = y_obs[-1]
            chosen.append(stim.name)
        vts, vws = VALIDATION_STIM.profile(dt=0.5)
        vppt = [est_ppt_from_workers(w) for w in vws]
        vy = plant(vts, vppt, 35.5)
        mu, std = belief.predict(vts, vppt, 35.5)
        bs = belief.summary()
        out[plant_kind] = {
            "chosen": chosen,
            "rmse": round(rmse(vy, mu), 6),
            "nll": round(gaussian_nll(vy, mu, std), 6),
            "cov90": round(coverage_90(vy, mu, std), 6),
            "p_m1": bs["p_m1"],
            "p_m2": bs["p_m2"],
            "tau2_span_s": bs["tau2_span_s"],
            "mu_sum": round(sum(mu), 5),
            "std_sum": round(sum(std), 5),
        }
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "bench"
    ref_path = pathlib.Path("/tmp/soma_v3_ref.json")

    tracemalloc.start()
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    if mode == "profile":
        pr = cProfile.Profile()
        pr.enable()
        res = run_workload(seed=11)
        pr.disable()
    else:
        res = run_workload(seed=11)
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    cpu_ms = (time.process_time() - t_cpu0) * 1000.0
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Regression check against saved baseline reference
    ok = True
    diffs = []
    if mode == "save_ref":
        ref_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        for k in ref:
            if res[k]["chosen"] != ref[k]["chosen"]:
                ok = False
                diffs.append(f"{k} chosen: {res[k]['chosen']} != {ref[k]['chosen']}")
            for m in ("rmse", "nll", "cov90", "p_m1", "p_m2", "tau2_span_s", "mu_sum", "std_sum"):
                d = abs(res[k][m] - ref[k][m])
                tol = 1e-3 if m in ("rmse", "nll", "mu_sum", "std_sum") else 1e-3
                if d > tol:
                    ok = False
                    diffs.append(f"{k}.{m}: {res[k][m]} vs {ref[k][m]} (d={d:.6g})")

    print(json.dumps({
        "wall_ms": round(wall_ms, 2),
        "cpu_ms": round(cpu_ms, 2),
        "peak_py_kib": round(peak_py / 1024.0, 1),
        "peak_rss_mib": round(rss_mib, 1),
        "regression_ok": ok,
        "diffs": diffs,
    }, indent=2))
    if mode == "profile":
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(10)
        print(s.getvalue())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
