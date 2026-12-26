#!/usr/bin/env python3
"""SOMA Commission 003 — Stability-gated, budget-constrained 4-policy physical trials.

Preserves Exp. 1 and Exp. 2 data untouched.
Compares:
  A_active_orig  (Exp. 2 untempered disc/cost)
  B_active_v3    (Commission 003 tempered, discrepancy-aware, budget-constrained)
  C_fixed        (fixed sequence)
  D_random       (seeded random)
Records cooldown energy and elapsed time separately and in total experimental cost.
Evaluates all 4 policies on a reserved independent validation stimulus.
No GUI. No LLM. Independent thermal watchdog unchanged (soft=68 C, hard=74 C).
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import time
from typing import List, Tuple

from curiosity_engine import LIBRARY, VALIDATION_STIM, CuriosityEngine, ThermalBelief
from run_exp2 import SafeExecutor, load_exp1_train, rmse
from soma_exp1 import HARD_LIMIT_C, SOFT_LIMIT_C, discover_sensors, _read_proc_stat, read_snapshot
from soma_v3 import (
    FROZEN_V3,
    VERSION,
    BudgetCuriosityEngine,
    CalibratedThermalBelief,
    coverage_90,
    gaussian_nll,
    v3_config_hash,
)

TIME_BUDGET_S = 60.0
ENERGY_BUDGET_WH = 0.20
FIXED_SEQ = ["step_2w_20s_r15s", "rest_20s"]
STAB_WINDOW_S = 10.0
STAB_SPREAD_C = 1.2
COOL_MAX_WAIT_S = 40.0
COOL_TARGET_C = 41.0


def wait_stable_cooldown(executor: SafeExecutor, cfg: dict, fout, tag: str) -> dict:
    """Wait until Tctl <= COOL_TARGET_C and stays within STAB_SPREAD_C over STAB_WINDOW_S.
    Records cooldown elapsed time and measured PPT energy separately."""
    executor.pool.set_workers(0)
    t0 = time.monotonic()
    prev_stat = _read_proc_stat()
    hist: List[Tuple[float, float]] = []
    ppts: List[float] = []
    ts: List[float] = []
    stable_ok = False
    while not executor.abort_flag.is_set() and (time.monotonic() - t0) < COOL_MAX_WAIT_S:
        el = time.monotonic() - t0
        snap, prev_stat = read_snapshot(cfg, prev_stat)
        tc = snap["tctl_c"]
        pw = snap["ppt_w"] if snap["ppt_w"] is not None else 4.2
        fout.write(json.dumps({"tag": f"COOLDOWN_{tag}", "t_s": round(el, 3), "n_workers": 0, **snap}) + "\n")
        fout.flush()
        ts.append(el)
        ppts.append(pw)
        if tc is not None:
            hist.append((el, tc))
            recent = [v for t_h, v in hist if el - t_h <= STAB_WINDOW_S]
            if el >= STAB_WINDOW_S and recent and (max(recent) - min(recent) <= STAB_SPREAD_C) and tc <= COOL_TARGET_C:
                stable_ok = True
                break
        time.sleep(0.5)
    dur = time.monotonic() - t0
    e_wh = sum(ppts[i] * max(0.0, ts[i + 1] - ts[i]) for i in range(len(ts) - 1)) / 3600.0 if len(ts) >= 2 else 0.0
    end_c = hist[-1][1] if hist else -1.0
    spread_c = (max(v for t_h, v in hist if hist[-1][0] - t_h <= STAB_WINDOW_S)
                - min(v for t_h, v in hist if hist[-1][0] - t_h <= STAB_WINDOW_S)) if hist else -1.0
    return {
        "cooldown_s": round(dur, 1),
        "cooldown_wh": round(e_wh, 4),
        "end_tctl_c": round(end_c, 2),
        "window_spread_c": round(spread_c, 2),
        "stable_ok": stable_ok,
    }


def main() -> int:
    out_dir = pathlib.Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "soma_exp3_raw.jsonl"
    res_path = out_dir / "soma_exp3_results.json"

    cfg = discover_sensors()
    ac_init = None
    try:
        ac_init = int(pathlib.Path(cfg["ac_online_path"]).read_text(encoding="utf-8").strip())
    except OSError:
        pass

    e1_ts, e1_ppt, e1_tctl = load_exp1_train()
    by_name = {s.name: s for s in LIBRARY}
    eng_orig = CuriosityEngine(safety_peak_limit_c=62.0)
    eng_v3 = BudgetCuriosityEngine(safety_peak_limit_c=62.0)
    rng = random.Random(202603)

    # Counterbalanced order (single clean block on battery: D, B, C, A)
    order = ["D_random", "B_active_v3", "C_fixed", "A_active_orig"]
    beliefs = {
        "A_active_orig": ThermalBelief(sigma_c=1.0, seed=42),
        "B_active_v3": CalibratedThermalBelief(seed=42),
        "C_fixed": CalibratedThermalBelief(seed=42),
        "D_random": CalibratedThermalBelief(seed=42),
    }
    for pol, b in beliefs.items():
        if pol == "A_active_orig":
            b.update(e1_ts, e1_ppt, e1_tctl)
        else:
            b.update(e1_ts, e1_ppt, e1_tctl, max_workers=2)

    executor = SafeExecutor(cfg, ac_init)
    executor.start()
    policy_logs = {}
    val_rows = []
    val_cool = {}

    try:
        with open(raw_path, "w", encoding="utf-8") as fout:
            for pol in order:
                if executor.abort_flag.is_set():
                    break
                cool = wait_stable_cooldown(executor, cfg, fout, pol)
                print(f"\n=== {pol} | start={cool['end_tctl_c']}C spread={cool['window_spread_c']}C stable={cool['stable_ok']} cool={cool['cooldown_s']}s/{cool['cooldown_wh']}Wh ===")
                belief = beliefs[pol]
                is_orig = (pol == "A_active_orig")
                el_s = 0.0
                stim_wh = 0.0
                chosen: List[str] = []
                decisions: List[dict] = []
                fi = 0
                abstentions = 0

                while el_s < TIME_BUDGET_S and not executor.abort_flag.is_set():
                    rem_s = TIME_BUDGET_S - el_s
                    rem_wh = ENERGY_BUDGET_WH - stim_wh
                    avail = [s for s in LIBRARY if s.duration_s <= rem_s + 0.5]
                    if not avail:
                        break
                    t_now = cool["end_tctl_c"] if not chosen else (rows[-1]["tctl_c"] if rows else cool["end_tctl_c"])
                    if pol == "A_active_orig":
                        stim, board = eng_orig.score_candidates(belief, t_now, candidates=avail)
                        decisions.append({"selected": stim.name if stim else None, "top2": board[:2]})
                    elif pol == "B_active_v3":
                        stim, board = eng_v3.select(belief, t_now, rem_s, rem_wh, candidates=avail)
                        decisions.append({"selected": stim.name if stim else None, "top2": board[:2]})
                    elif pol == "C_fixed":
                        if fi >= len(FIXED_SEQ):
                            break
                        stim = by_name[FIXED_SEQ[fi]]
                        fi += 1
                    else:
                        stim = rng.choice(avail)

                    if stim is None:
                        abstentions += 1
                        print("  ABSTAIN: no admissible candidate.")
                        break

                    print(f"  running {stim.name} ({stim.duration_s:.0f}s)...")
                    rows = executor.run_stimulus(stim, pol, fout)
                    if not rows:
                        break
                    ts = [r["t_s"] for r in rows]
                    ppt = [r["ppt_w"] if r["ppt_w"] is not None else 4.2 for r in rows]
                    tctl = [r["tctl_c"] for r in rows]
                    if is_orig:
                        belief.update(ts, ppt, tctl)
                        diag = {"diagnosis": "untracked"}
                    else:
                        diag = belief.update(ts, ppt, tctl, max_workers=max(r["n_workers"] for r in rows))
                    e_wh = sum(ppt[i] * max(0.0, ts[i + 1] - ts[i]) for i in range(len(ts) - 1)) / 3600.0
                    stim_wh += e_wh
                    el_s += stim.duration_s
                    chosen.append(stim.name)
                    print(f"    peak={max(tctl):.2f}C PPT={sum(ppt)/len(ppt):.2f}W P(M2)={belief.p_m2:.3f} diag={diag['diagnosis']}")

                policy_logs[pol] = {
                    "cooldown": cool,
                    "stim_s": round(el_s, 1),
                    "stim_wh": round(stim_wh, 4),
                    "total_s": round(cool["cooldown_s"] + el_s, 1),
                    "total_wh": round(cool["cooldown_wh"] + stim_wh, 4),
                    "abstentions": abstentions,
                    "chosen": chosen,
                    "decisions": decisions,
                    "belief_after": belief.summary(),
                }

            if not executor.abort_flag.is_set():
                val_cool = wait_stable_cooldown(executor, cfg, fout, "VALIDATION")
                print(f"\n=== VALIDATION {VALIDATION_STIM.name} | start={val_cool['end_tctl_c']}C stable={val_cool['stable_ok']} ===")
                val_rows = executor.run_stimulus(VALIDATION_STIM, "VALIDATION", fout)
    finally:
        executor.stop()

    val_eval = {}
    if val_rows:
        vts = [r["t_s"] for r in val_rows]
        vppt = [r["ppt_w"] if r["ppt_w"] is not None else 4.2 for r in val_rows]
        vtctl = [r["tctl_c"] for r in val_rows]
        for pol in order:
            b = beliefs[pol]
            mu, std = b.predict(vts, vppt, vtctl[0])
            bs = b.summary()
            t2_span = bs.get("tau2_span_s")
            if t2_span is None:
                t2_span = bs["m2_quantiles"]["tau2_s"]["p90"] - bs["m2_quantiles"]["tau2_s"]["p10"]
            val_eval[pol] = {
                "rmse_c": round(rmse(vtctl, mu), 3),
                "nll": round(gaussian_nll(vtctl, mu, std), 3),
                "cov90": round(coverage_90(vtctl, mu, std), 3),
                "std_c": round(sum(std) / len(std), 3),
                "p_m1": bs["p_m1"],
                "p_m2": bs["p_m2"],
                "tau2_span_s": round(t2_span, 1),
                "surprise": bs.get("surprise_count", 0),
                "total_s": policy_logs[pol]["total_s"],
                "total_wh": policy_logs[pol]["total_wh"],
                "stim_wh": policy_logs[pol]["stim_wh"],
                "chosen": policy_logs[pol]["chosen"],
            }
            print(f"  VAL {pol:<14} RMSE={val_eval[pol]['rmse_c']:.3f}C  NLL={val_eval[pol]['nll']:.2f}  "
                  f"cov90={val_eval[pol]['cov90']:.2f}  std={val_eval[pol]['std_c']:.2f}C  "
                  f"P(M2)={val_eval[pol]['p_m2']:.3f}  tau2={val_eval[pol]['tau2_span_s']:.1f}s  "
                  f"tot={val_eval[pol]['total_s']}s/{val_eval[pol]['total_wh']}Wh")

    out = {
        "version": VERSION,
        "config_hash": v3_config_hash(),
        "frozen": FROZEN_V3,
        "order": order,
        "ac_online_init": ac_init,
        "soft_limit_c": SOFT_LIMIT_C,
        "hard_limit_c": HARD_LIMIT_C,
        "max_watchdog_tctl_c": round(executor.max_wd_c, 3),
        "aborted": executor.abort_flag.is_set(),
        "abort_reasons": executor.abort_reasons,
        "policy_logs": policy_logs,
        "validation_cooldown": val_cool,
        "validation_samples": len(val_rows),
        "validation_eval": val_eval,
    }
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSOMA Exp 3 done | max_tctl={executor.max_wd_c:.2f}C | aborted={out['aborted']}")
    return 1 if out["aborted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
