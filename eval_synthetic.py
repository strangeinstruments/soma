#!/usr/bin/env python3
"""SOMA Exp. 002 — Synthetic validation of Active vs Fixed vs Random policies.

Tests all three policies under equivalent 120 s budgets against:
  1. truth_1pole  (single RC pole — M2 is unnecessary)
  2. truth_2pole  (dual RC pole — slow chassis pole tau2=65 s)
  3. truth_misspec (saturating nonlinear thermal gain + ambient drift)
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Callable, List, Tuple

from curiosity_engine import (
    LIBRARY,
    VALIDATION_STIM,
    CuriosityEngine,
    ThermalBelief,
    est_ppt_from_workers,
    sim_m1,
    sim_m2,
)

BUDGET_S = 120.0
FIXED_ORDER = ["pulse_2w_8s_r12s", "step_2w_20s_r15s", "rest_20s", "hold_1w_30s_r10s", "double_2w_6s_g6s_r12s"]


def make_plant(kind: str) -> Callable[[List[float], List[float], float], List[float]]:
    if kind == "truth_1pole":
        return lambda ts, ppt, t0: sim_m1((26.0, 2.0, 6.0), ts, ppt, t0)
    if kind == "truth_2pole":
        return lambda ts, ppt, t0: sim_m2((24.0, 1.35, 5.0, 1.25, 65.0), ts, ppt, t0)

    def misspec(ts: List[float], ppt: List[float], t0: float) -> List[float]:
        # Mildly saturating thermal resistance + slow ambient drift
        cur = t0
        out = [cur]
        for i in range(1, len(ts)):
            dt = ts[i] - ts[i - 1]
            t_amb = 25.5 + 0.015 * ts[i]
            eff_p = ppt[i - 1] / (1.0 + 0.045 * ppt[i - 1])
            t_eq = t_amb + 2.4 * eff_p
            cur = t_eq + (cur - t_eq) * math.exp(-dt / 9.0)
            out.append(cur)
        return out

    return misspec


def rmse(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))) / len(a))


def run_policy(plant_kind: str, policy: str, seed: int = 123) -> dict:
    plant = make_plant(plant_kind)
    rng = random.Random(seed)
    belief = ThermalBelief(sigma_c=0.8, seed=42)
    curiosity = CuriosityEngine(safety_peak_limit_c=62.0)

    elapsed = 0.0
    t_cur = 34.5
    chosen = []
    fixed_idx = 0
    by_name = {s.name: s for s in LIBRARY}
    energy_wh = 0.0

    while elapsed < BUDGET_S:
        rem = BUDGET_S - elapsed
        avail = [s for s in LIBRARY if s.duration_s <= rem + 0.5]
        if not avail:
            break
        if policy == "A_active":
            stim, _ = curiosity.score_candidates(belief, t_cur, candidates=avail)
            if stim is None:
                break
        elif policy == "B_fixed":
            picked = None
            for off in range(len(FIXED_ORDER)):
                cand = by_name[FIXED_ORDER[(fixed_idx + off) % len(FIXED_ORDER)]]
                if cand in avail:
                    picked = cand
                    fixed_idx = (fixed_idx + off + 1) % len(FIXED_ORDER)
                    break
            stim = picked or avail[0]
        else:
            stim = rng.choice(avail)

        ts, ws = stim.profile(dt=0.5)
        ppt = [est_ppt_from_workers(w) for w in ws]
        y_true = plant(ts, ppt, t_cur)
        y_noisy = [y + rng.gauss(0.0, 0.25) for y in y_true]
        belief.update(ts, ppt, y_noisy)
        energy_wh += sum(ppt[i] * 0.5 for i in range(len(ts) - 1)) / 3600.0
        elapsed += stim.duration_s
        t_cur = y_noisy[-1]
        chosen.append(stim.name)

    # Independent held-out validation stimulus
    vts, vws = VALIDATION_STIM.profile(dt=0.5)
    vppt = [est_ppt_from_workers(w) for w in vws]
    vy_true = plant(vts, vppt, 35.0)
    vy_pred, vy_std = belief.predict(vts, vppt, 35.0)
    bs = belief.summary()
    tau2_span = bs["m2_quantiles"]["tau2_s"]["p90"] - bs["m2_quantiles"]["tau2_s"]["p10"]
    return {
        "policy": policy,
        "elapsed_s": round(elapsed, 1),
        "energy_wh": round(energy_wh, 4),
        "chosen": chosen,
        "val_rmse_c": round(rmse(vy_true, vy_pred), 3),
        "val_mean_std_c": round(sum(vy_std) / len(vy_std), 3),
        "p_m1": bs["p_m1"],
        "p_m2": bs["p_m2"],
        "tau2_iqr_s": round(tau2_span, 1),
    }


def main():
    out = {}
    for plant in ("truth_1pole", "truth_2pole", "truth_misspec"):
        rows = [run_policy(plant, pol, seed=77) for pol in ("A_active", "B_fixed", "C_random")]
        out[plant] = rows
        print(f"=== {plant} ===")
        for r in rows:
            print(f"  {r['policy']:<10} val_RMSE={r['val_rmse_c']:.3f}C  std={r['val_mean_std_c']:.3f}C  "
                  f"P(M1)={r['p_m1']:.3f} P(M2)={r['p_m2']:.3f}  tau2_span={r['tau2_iqr_s']:.1f}s  "
                  f"E={r['energy_wh']:.3f}Wh  picks={r['chosen']}")

    pathlib.Path("data/soma_exp2_synthetic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
