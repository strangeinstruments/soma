#!/usr/bin/env python3
"""SOMA usability CLI — inspect sensors, report experiment results, compare runs.

Implemented commands:
  examine  — probe live Forge/Linux thermal & power sensors (read-only, no load)
  report   — print concise summary of a saved experiment (exp1, exp2, or exp3)
  compare  — print side-by-side comparison of Exp. 2 vs Exp. 3 validation metrics

Not implemented (experimental proposals only):
  - GUI / visual dashboard
  - Active-cooling (fan) regime identification
  - LLM-driven hypothesis generation
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from soma_exp1 import discover_sensors, _read_proc_stat, read_snapshot
from soma_v3 import VERSION, _CKERNEL, v3_config_hash

DATA_DIR = pathlib.Path(__file__).with_name("data")


def cmd_examine(_args) -> int:
    cfg = discover_sensors()
    prev = _read_proc_stat()
    snap, _ = read_snapshot(cfg, prev)
    print(json.dumps({
        "soma_version": VERSION,
        "native_kernel_loaded": _CKERNEL is not None,
        "config_hash": v3_config_hash(),
        "snapshot": snap,
        "intel_rapl_readable": cfg["intel_rapl_readable"],
        "ignored_stubs": cfg["note_ignored_stubs"],
    }, indent=2))
    return 0


def cmd_report(args) -> int:
    if args.exp == "exp1":
        m = json.loads((DATA_DIR / "soma_exp1_models.json").read_text(encoding="utf-8"))
        print(f"SOMA Exp. 1 | n={m['n_samples']} dur={m['duration_s']}s | base={m['baseline_mean_tctl_c']}C/{m['baseline_mean_ppt_w']}W | peak={m['peak_tctl_c']}C/{m['peak_ppt_w']}W | fan={m['fan1_max_rpm']} RPM")
        for name, r in m["models"].items():
            print(f"  {name:<16} tr_RMSE={r['train']['rmse_c']:.3f}C  ho_RMSE={r['held_out_stim2_rec2']['rmse_c']:.3f}C  rec2_pk={r['held_out_rec2_from_peak']['rmse_c']:.3f}C  ho_R2={r['held_out_stim2_rec2']['r2']:.4f}")
        return 0
    if args.exp == "exp2":
        r = json.loads((DATA_DIR / "soma_exp2_results.json").read_text(encoding="utf-8"))
        print(f"SOMA Exp. 2 | AC={r['ac_online_init']} | max_Tctl={r['max_watchdog_tctl_c']}C | aborted={r['aborted']}")
        for pol, v in r["validation_eval"].items():
            print(f"  {pol:<12} val_RMSE={v['val_rmse_c']:.3f}C  std={v['val_mean_std_c']:.3f}C  P(M2)={v['p_m2']:.3f}  E={v['energy_wh']}Wh  chosen={v['chosen']}")
        return 0
    r = json.loads((DATA_DIR / "soma_exp3_results.json").read_text(encoding="utf-8"))
    print(f"SOMA Exp. 3 | hash={r['config_hash']} | AC={r['ac_online_init']} | max_Tctl={r['max_watchdog_tctl_c']}C | aborted={r['aborted']}")
    for pol, v in r["validation_eval"].items():
        print(f"  {pol:<14} RMSE={v['rmse_c']:.3f}C  NLL={v['nll']:>5.2f}  cov90={v['cov90']:.2f}  std={v['std_c']:.2f}C  P(M2)={v['p_m2']:.3f}  tau2={v['tau2_span_s']:.1f}s  tot={v['total_s']}s/{v['total_wh']}Wh")
    return 0


def cmd_compare(_args) -> int:
    e2 = json.loads((DATA_DIR / "soma_exp2_results.json").read_text(encoding="utf-8"))["validation_eval"]
    e3 = json.loads((DATA_DIR / "soma_exp3_results.json").read_text(encoding="utf-8"))["validation_eval"]
    print(f"{'RUN':<6} {'POLICY':<14} {'RMSE':>7} {'NLL':>7} {'COV90':>6} {'STD':>6} {'P(M2)':>6}")
    print("-" * 58)
    for pol in ("A_active", "B_fixed", "C_random"):
        v = e2[pol]
        print(f"{'exp2':<6} {pol:<14} {v['val_rmse_c']:>6.3f}C {'n/a':>7} {'n/a':>6} {v['val_mean_std_c']:>5.2f}C {v['p_m2']:>6.3f}")
    for pol in ("C_fixed", "B_active_v3", "A_active_orig", "D_random"):
        v = e3[pol]
        print(f"{'exp3':<6} {pol:<14} {v['rmse_c']:>6.3f}C {v['nll']:>7.2f} {v['cov90']:>6.2f} {v['std_c']:>5.2f}C {v['p_m2']:>6.3f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=f"SOMA {VERSION} — examine, report, and compare thermal experiments.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("examine", help="Read-only live sensor probe (no thermal load)").set_defaults(fn=cmd_examine)
    rp = sub.add_parser("report", help="Summarize saved experiment results")
    rp.add_argument("exp", choices=["exp1", "exp2", "exp3"])
    rp.set_defaults(fn=cmd_report)
    sub.add_parser("compare", help="Compare Exp. 2 vs Exp. 3 held-out validation metrics").set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
