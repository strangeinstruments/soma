#!/usr/bin/env python3
"""SOMA Commission 003 — Multi-seed synthetic calibration & 4-policy comparison.

Compares:
  A_active_orig  (Exp. 2 untempered disc/cost)
  B_active_v3    (Commission 003 tempered, discrepancy-aware, budget-constrained)
  C_fixed        (fixed balanced ladder)
  D_random       (seeded random)
Metrics: RMSE, Gaussian NLL (proper scoring rule), 90% PI coverage, tau2 span,
energy, elapsed time, and epistemic surprise detection on misspecified plant.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import List

from curiosity_engine import (
    LIBRARY,
    VALIDATION_STIM,
    CuriosityEngine,
    ThermalBelief,
    est_ppt_from_workers,
    sim_m1,
    sim_m2,
)
from eval_synthetic import make_plant, rmse
from soma_v3 import (
    FROZEN_V3,
    VERSION,
    BudgetCuriosityEngine,
    CalibratedThermalBelief,
    coverage_90,
    gaussian_nll,
    v3_config_hash,
)

TIME_BUDGET_S = 100.0
ENERGY_BUDGET_WH = 0.25
FIXED_SEQ = ["step_2w_20s_r15s", "step_3w_25s_r15s", "rest_20s"]


def eval_one(plant_kind: str, policy: str, seed: int) -> dict:
    plant = make_plant(plant_kind)
    rng = random.Random(seed)
    by_name = {s.name: s for s in LIBRARY}
    is_orig = (policy == "A_active_orig")
    belief = ThermalBelief(sigma_c=0.8, seed=42) if is_orig else CalibratedThermalBelief(seed=42)
    eng_orig = CuriosityEngine(safety_peak_limit_c=62.0)
    eng_v3 = BudgetCuriosityEngine(safety_peak_limit_c=62.0)

    el_s = 0.0
    e_wh = 0.0
    t_cur = 35.0
    chosen: List[str] = []
    fi = 0

    while el_s < TIME_BUDGET_S:
        rem_s = TIME_BUDGET_S - el_s
        rem_wh = ENERGY_BUDGET_WH - e_wh
        avail = [s for s in LIBRARY if s.duration_s <= rem_s + 0.5]
        if not avail:
            break
        if policy == "A_active_orig":
            stim, _ = eng_orig.score_candidates(belief, t_cur, candidates=avail)
        elif policy == "B_active_v3":
            stim, _ = eng_v3.select(belief, t_cur, rem_s, rem_wh, candidates=avail)
        elif policy == "C_fixed":
            stim = by_name[FIXED_SEQ[fi % len(FIXED_SEQ)]]
            fi += 1
            if stim.duration_s > rem_s + 0.5:
                break
        else:
            stim = rng.choice(avail)
        if stim is None:
            break

        ts, ws = stim.profile(dt=0.5)
        ppt = [est_ppt_from_workers(w) for w in ws]
        y_true = plant(ts, ppt, t_cur)
        y_obs = [y + rng.gauss(0.0, 0.30) for y in y_true]
        if is_orig:
            belief.update(ts, ppt, y_obs)
        else:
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
    tau2_span = bs.get("tau2_span_s")
    if tau2_span is None:
        tau2_span = bs["m2_quantiles"]["tau2_s"]["p90"] - bs["m2_quantiles"]["tau2_s"]["p10"]
    return {
        "policy": policy,
        "seed": seed,
        "rmse_c": round(rmse(vy, mu), 3),
        "nll": round(gaussian_nll(vy, mu, std), 3),
        "cov90": round(coverage_90(vy, mu, std), 3),
        "std_c": round(sum(std) / len(std), 3),
        "p_m1": bs["p_m1"],
        "p_m2": bs["p_m2"],
        "tau2_span_s": round(tau2_span, 1),
        "energy_wh": round(e_wh, 4),
        "elapsed_s": round(el_s, 1),
        "surprise": bs.get("surprise_count", 0),
        "chosen": chosen,
    }


def main():
    seeds = [11, 22, 33]
    out = {"version": VERSION, "config_hash": v3_config_hash(), "frozen": FROZEN_V3, "plants": {}}
    for plant in ("truth_1pole", "truth_2pole", "truth_misspec"):
        print(f"\n=== {plant} (mean across 3 seeds) ===")
        out["plants"][plant] = {}
        for pol in ("A_active_orig", "B_active_v3", "C_fixed", "D_random"):
            rows = [eval_one(plant, pol, s) for s in seeds]
            avg = {
                "rmse_c": round(sum(r["rmse_c"] for r in rows) / len(rows), 3),
                "nll": round(sum(r["nll"] for r in rows) / len(rows), 3),
                "cov90": round(sum(r["cov90"] for r in rows) / len(rows), 3),
                "std_c": round(sum(r["std_c"] for r in rows) / len(rows), 3),
                "p_m2": round(sum(r["p_m2"] for r in rows) / len(rows), 3),
                "tau2_span_s": round(sum(r["tau2_span_s"] for r in rows) / len(rows), 1),
                "energy_wh": round(sum(r["energy_wh"] for r in rows) / len(rows), 4),
                "surprise": sum(r["surprise"] for r in rows),
                "runs": rows,
            }
            out["plants"][plant][pol] = avg
            print(f"  {pol:<14} RMSE={avg['rmse_c']:.3f}C  NLL={avg['nll']:>6.2f}  cov90={avg['cov90']:.2f}  "
                  f"std={avg['std_c']:.2f}C  P(M2)={avg['p_m2']:.3f}  tau2={avg['tau2_span_s']:>5.1f}s  "
                  f"E={avg['energy_wh']:.3f}Wh  surp={avg['surprise']}")

    pathlib.Path("data/soma_exp3_synthetic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
