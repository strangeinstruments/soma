#!/usr/bin/env python3
"""SOMA Commission 002 — Sequential physical curiosity trials on Forge.

Leaves data/soma_exp1_* completely unchanged as historical evidence.
Compares:
  A_active  — active discriminative selection (CuriosityEngine)
  B_fixed   — fixed stimulus ladder
  C_random  — seeded random selection
under comparable ~60 s budgets, same AC/battery state, independent thermal watchdog
(soft=68 C, hard=74 C), and evaluates all three on a reserved physical validation
stimulus (VALIDATION_STIM) never used for fitting or selection.

No GUI. No LLM. Zero modifications to safety controller by curiosity engine.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import pathlib
import random
import signal
import sys
import threading
import time
from typing import List, Optional, Tuple

HIVE_DIR = pathlib.Path(os.environ.get("HIVE_DIR", str(pathlib.Path.home() / "hive")))
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))

import thermal_guard  # noqa: E402
from curiosity_engine import (  # noqa: E402
    LIBRARY,
    VALIDATION_STIM,
    CuriosityEngine,
    Stimulus,
    ThermalBelief,
)
from soma_exp1 import (  # noqa: E402
    HARD_LIMIT_C,
    SOFT_LIMIT_C,
    VALID_TEMP_MAX_C,
    VALID_TEMP_MIN_C,
    WorkerPool,
    _read_proc_stat,
    _valid_temp,
    discover_sensors,
    read_snapshot,
)

SAMPLE_S = 0.5
WD_S = 0.25
BUDGET_S = 60.0
FIXED_LADDER = ["pulse_2w_8s_r12s", "step_2w_20s_r15s"]
COOL_TARGET_C = 39.5
COOL_TIMEOUT_S = 35.0


def load_exp1_train() -> Tuple[List[float], List[float], List[float]]:
    ts, ppt, tctl = [], [], []
    with open("data/soma_exp1_raw.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["phase"] in ("baseline", "stim1", "rec1"):
                ts.append(r["t_s"])
                ppt.append(r["ppt_w"] if r["ppt_w"] is not None else 4.2)
                tctl.append(r["tctl_c"])
    return ts, ppt, tctl


def rmse(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))) / max(1, len(a)))


class SafeExecutor:
    """Independent safety-guarded stimulus runner. Curiosity engine never touches this."""

    def __init__(self, cfg: dict, ac_init: Optional[int]):
        self.cfg = cfg
        self.ac_init = ac_init
        self.sensors = thermal_guard.find_cpu_temp_sensors()
        self.pool = WorkerPool()
        atexit.register(self.pool.emergency_stop)
        self.abort_flag = threading.Event()
        self.abort_reasons: List[str] = []
        self.wd_stop = threading.Event()
        self.max_wd_c = 0.0
        self.wd_thread = threading.Thread(target=self._watchdog, daemon=True)
        signal.signal(signal.SIGINT, self._on_sig)
        signal.signal(signal.SIGTERM, self._on_sig)

    def _on_sig(self, signum, _frame):
        self.abort_reasons.append(f"signal_{signum}")
        self.abort_flag.set()
        self.pool.emergency_stop()

    def _watchdog(self):
        while not self.wd_stop.is_set():
            tc = thermal_guard.read_cpu_temp_c(self.sensors)
            if not _valid_temp(tc):
                self.abort_reasons.append(f"invalid_temp:{tc}")
                self.abort_flag.set()
                self.pool.emergency_stop()
                return
            if tc > self.max_wd_c:
                self.max_wd_c = tc
            if tc >= HARD_LIMIT_C:
                self.abort_reasons.append(f"hard_limit:{tc}")
                self.abort_flag.set()
                self.pool.emergency_stop()
                return
            if tc >= SOFT_LIMIT_C:
                self.abort_reasons.append(f"soft_limit:{tc}")
                self.abort_flag.set()
                self.pool.emergency_stop()
                return
            self.wd_stop.wait(WD_S)

    def start(self):
        tc = thermal_guard.read_cpu_temp_c(self.sensors)
        if not _valid_temp(tc) or tc >= SOFT_LIMIT_C:
            raise RuntimeError(f"Unsafe initial temp: {tc}")
        self.max_wd_c = tc
        self.wd_thread.start()

    def stop(self):
        self.wd_stop.set()
        self.pool.emergency_stop()
        self.wd_thread.join(timeout=1.0)

    def cooldown(self) -> float:
        self.pool.set_workers(0)
        t0 = time.monotonic()
        while not self.abort_flag.is_set() and (time.monotonic() - t0) < COOL_TIMEOUT_S:
            tc = thermal_guard.read_cpu_temp_c(self.sensors)
            if tc is not None and tc <= COOL_TARGET_C and (time.monotonic() - t0) >= 8.0:
                return tc
            time.sleep(1.0)
        return thermal_guard.read_cpu_temp_c(self.sensors) or -1.0

    def run_stimulus(self, stim: Stimulus, tag: str, fout) -> List[dict]:
        rows: List[dict] = []
        t0 = time.monotonic()
        prev_stat = _read_proc_stat()
        next_tick = t0
        seg_idx = 0
        seg_start = t0
        cur_dur, cur_w = stim.segments[0]
        self.pool.set_workers(cur_w)
        try:
            while not self.abort_flag.is_set():
                now = time.monotonic()
                el = now - t0
                if now - seg_start >= cur_dur:
                    seg_idx += 1
                    if seg_idx >= len(stim.segments):
                        break
                    seg_start = now
                    cur_dur, cur_w = stim.segments[seg_idx]
                    self.pool.set_workers(cur_w)

                snap, prev_stat = read_snapshot(self.cfg, prev_stat)
                if not _valid_temp(snap["tctl_c"]):
                    self.abort_reasons.append(f"main_invalid_temp:{snap['tctl_c']}")
                    self.abort_flag.set()
                    break
                if self.ac_init is not None and snap["ac_online"] != self.ac_init:
                    self.abort_reasons.append(f"ac_state_changed:{self.ac_init}->{snap['ac_online']}")
                    self.abort_flag.set()
                    break

                rec = {
                    "tag": tag,
                    "stim": stim.name,
                    "t_s": round(el, 3),
                    "n_workers": cur_w,
                    **snap,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                rows.append(rec)

                next_tick += SAMPLE_S
                ws = next_tick - time.monotonic()
                if ws > 0:
                    self.abort_flag.wait(ws)
        finally:
            self.pool.set_workers(0)
        return rows


def main() -> int:
    out_dir = pathlib.Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "soma_exp2_raw.jsonl"
    rat_path = out_dir / "soma_exp2_rationale.json"
    res_path = out_dir / "soma_exp2_results.json"

    cfg = discover_sensors()
    ac_init = None
    try:
        ac_init = int(pathlib.Path(cfg["ac_online_path"]).read_text(encoding="utf-8").strip())
    except OSError:
        pass

    e1_ts, e1_ppt, e1_tctl = load_exp1_train()
    print(f"Loaded historical Exp 1 training prior: {len(e1_ts)} samples | AC={ac_init} | soft={SOFT_LIMIT_C}C hard={HARD_LIMIT_C}C")

    by_name = {s.name: s for s in LIBRARY}
    curiosity = CuriosityEngine(safety_peak_limit_c=62.0)
    rng = random.Random(2026)

    beliefs = {
        "A_active": ThermalBelief(sigma_c=1.0, seed=42),
        "B_fixed": ThermalBelief(sigma_c=1.0, seed=42),
        "C_random": ThermalBelief(sigma_c=1.0, seed=42),
    }
    for b in beliefs.values():
        b.update(e1_ts, e1_ppt, e1_tctl)

    executor = SafeExecutor(cfg, ac_init)
    executor.start()
    rationale_log: List[dict] = []
    policy_stats: dict = {}

    try:
        with open(raw_path, "w", encoding="utf-8") as fout:
            for policy in ("A_active", "B_fixed", "C_random"):
                if executor.abort_flag.is_set():
                    break
                tc_start = executor.cooldown()
                print(f"\n=== Policy {policy} (start Tctl={tc_start:.2f} C) ===")
                belief = beliefs[policy]
                elapsed = 0.0
                energy_wh = 0.0
                chosen: List[str] = []
                fixed_i = 0

                while elapsed < BUDGET_S and not executor.abort_flag.is_set():
                    rem = BUDGET_S - elapsed
                    avail = [s for s in LIBRARY if s.duration_s <= rem + 0.5]
                    if not avail:
                        break
                    t_now = thermal_guard.read_cpu_temp_c(executor.sensors) or tc_start
                    if policy == "A_active":
                        stim, board = curiosity.score_candidates(belief, t_now, candidates=avail)
                        rationale_log.append({
                            "policy": policy,
                            "elapsed_before_s": round(elapsed, 1),
                            "t_start_c": round(t_now, 2),
                            "belief_before": belief.summary(),
                            "candidates": board,
                            "selected": stim.name if stim else None,
                        })
                        if stim is None:
                            print("  ABSTAIN: no safe informative candidate.")
                            break
                    elif policy == "B_fixed":
                        if fixed_i >= len(FIXED_LADDER):
                            break
                        stim = by_name[FIXED_LADDER[fixed_i]]
                        fixed_i += 1
                    else:
                        stim = rng.choice(avail)

                    print(f"  running {stim.name} ({stim.duration_s:.0f}s) ...")
                    rows = executor.run_stimulus(stim, policy, fout)
                    if not rows:
                        break
                    ts = [r["t_s"] for r in rows]
                    ppt = [r["ppt_w"] if r["ppt_w"] is not None else 4.2 for r in rows]
                    tctl = [r["tctl_c"] for r in rows]
                    belief.update(ts, ppt, tctl)
                    e_wh = sum(ppt[i] * max(0.0, ts[i + 1] - ts[i]) for i in range(len(ts) - 1)) / 3600.0
                    energy_wh += e_wh
                    elapsed += stim.duration_s
                    chosen.append(stim.name)
                    print(f"    done: peak={max(tctl):.2f}C avg_PPT={sum(ppt)/len(ppt):.2f}W P(M1)={belief.p_m1:.3f} P(M2)={belief.p_m2:.3f}")

                policy_stats[policy] = {
                    "elapsed_s": round(elapsed, 1),
                    "energy_wh": round(energy_wh, 4),
                    "chosen": chosen,
                    "belief_after": belief.summary(),
                }

            # --- Reserved independent physical validation stimulus ---
            val_rows: List[dict] = []
            if not executor.abort_flag.is_set():
                tc_val = executor.cooldown()
                print(f"\n=== Validation Stimulus {VALIDATION_STIM.name} (start Tctl={tc_val:.2f} C) ===")
                val_rows = executor.run_stimulus(VALIDATION_STIM, "VALIDATION", fout)
    finally:
        executor.stop()

    val_eval = {}
    if val_rows:
        vts = [r["t_s"] for r in val_rows]
        vppt = [r["ppt_w"] if r["ppt_w"] is not None else 4.2 for r in val_rows]
        vtctl = [r["tctl_c"] for r in val_rows]
        for policy, b in beliefs.items():
            pred_mu, pred_std = b.predict(vts, vppt, vtctl[0])
            bs = b.summary()
            val_eval[policy] = {
                "val_rmse_c": round(rmse(vtctl, pred_mu), 3),
                "val_mean_std_c": round(sum(pred_std) / len(pred_std), 3),
                "p_m1": bs["p_m1"],
                "p_m2": bs["p_m2"],
                "tau2_span_s": round(bs["m2_quantiles"]["tau2_s"]["p90"] - bs["m2_quantiles"]["tau2_s"]["p10"], 1),
                "elapsed_s": policy_stats.get(policy, {}).get("elapsed_s"),
                "energy_wh": policy_stats.get(policy, {}).get("energy_wh"),
                "chosen": policy_stats.get(policy, {}).get("chosen"),
            }
            print(f"  VAL {policy:<10} RMSE={val_eval[policy]['val_rmse_c']:.3f}C  std={val_eval[policy]['val_mean_std_c']:.3f}C  "
                  f"P(M1)={val_eval[policy]['p_m1']:.3f} P(M2)={val_eval[policy]['p_m2']:.3f}  E={val_eval[policy]['energy_wh']}Wh")

    rat_path.write_text(json.dumps(rationale_log, indent=2), encoding="utf-8")
    res = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ac_online_init": ac_init,
        "soft_limit_c": SOFT_LIMIT_C,
        "hard_limit_c": HARD_LIMIT_C,
        "max_watchdog_tctl_c": round(executor.max_wd_c, 3),
        "aborted": executor.abort_flag.is_set(),
        "abort_reasons": executor.abort_reasons,
        "policy_stats": policy_stats,
        "validation_stim": VALIDATION_STIM.name,
        "validation_samples": len(val_rows),
        "validation_eval": val_eval,
    }
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSOMA Exp 2 done | max_tctl={executor.max_wd_c:.2f}C | aborted={res['aborted']} {res['abort_reasons']}")
    return 1 if res["aborted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
