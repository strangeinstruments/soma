#!/usr/bin/env python3
"""SOMA Experiment 1 — Competing thermal model identification & held-out prediction.

Fits models strictly on training data (baseline + stim1 + rec1) and evaluates
out-of-sample predictions on the held-out stim2 + rec2 segments.
Zero external dependencies (pure Python stdlib).
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Callable, List, Tuple


def load_samples(path: pathlib.Path) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# Forward simulators
# ---------------------------------------------------------------------------
def sim_const(params: List[float], ts: List[float], u: List[float], t0: float) -> List[float]:
    t_amb = params[0]
    return [t_amb for _ in ts]


def sim_1st_order(params: List[float], ts: List[float], u: List[float], t0: float) -> List[float]:
    t_amb, r_th, tau = params
    tau = max(0.5, tau)
    preds = [t0]
    cur = t0
    for i in range(1, len(ts)):
        dt = max(1e-3, ts[i] - ts[i - 1])
        # Exact exponential integration over constant-input interval
        a = math.exp(-dt / tau)
        t_eq = t_amb + r_th * u[i - 1]
        cur = t_eq + (cur - t_eq) * a
        preds.append(cur)
    return preds


def sim_2nd_order(params: List[float], ts: List[float], u: List[float], t0: float) -> List[float]:
    """Two-pole cascade thermal model: fast die node (tau1, R1) over slow package/heatsink node (tau2, R2)."""
    t_amb, r1, tau1, r2, tau2 = params
    tau1 = max(0.5, tau1)
    tau2 = max(2.0, tau2)
    td = t0
    tc = t_amb + 0.5 * (t0 - t_amb)
    preds = [td]
    for i in range(1, len(ts)):
        dt = max(1e-3, ts[i] - ts[i - 1])
        # Sub-step Euler for numerical stability even if tau1 is short
        steps = max(1, int(math.ceil(dt / 0.1)))
        h = dt / steps
        ui = u[i - 1]
        for _ in range(steps):
            d_tc = (t_amb + r2 * ui - tc) / tau2
            d_td = (tc + r1 * ui - td) / tau1
            tc += h * d_tc
            td += h * d_td
        preds.append(td)
    return preds


# ---------------------------------------------------------------------------
# Minimal Nelder-Mead optimizer + Gauss-Newton covariance uncertainty
# ---------------------------------------------------------------------------
def nelder_mead(
    fn: Callable[[List[float]], float],
    x0: List[float],
    steps: List[float],
    max_iter: int = 350,
    tol: float = 1e-6,
) -> Tuple[List[float], float]:
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        v = list(x0)
        v[i] += steps[i]
        simplex.append(v)
    fvals = [fn(v) for v in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda k: fvals[k])
        simplex = [simplex[k] for k in order]
        fvals = [fvals[k] for k in order]
        if fvals[-1] - fvals[0] < tol:
            break
        centroid = [sum(simplex[k][j] for k in range(n)) / n for j in range(n)]
        xr = [centroid[j] + 1.0 * (centroid[j] - simplex[-1][j]) for j in range(n)]
        fr = fn(xr)
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[0]:
            xe = [centroid[j] + 2.0 * (xr[j] - centroid[j]) for j in range(n)]
            fe = fn(xe)
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        else:
            xc = [centroid[j] + 0.5 * (simplex[-1][j] - centroid[j]) for j in range(n)]
            fc = fn(xc)
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:
                for k in range(1, n + 1):
                    simplex[k] = [simplex[0][j] + 0.5 * (simplex[k][j] - simplex[0][j]) for j in range(n)]
                    fvals[k] = fn(simplex[k])
    return simplex[0], fvals[0]


def invert_matrix(m: List[List[float]]) -> List[List[float]] | None:
    n = len(m)
    a = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(m)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        d = a[col][col]
        a[col] = [x / d for x in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                a[r] = [a[r][j] - f * a[col][j] for j in range(2 * n)]
    return [row[n:] for row in a]


def param_std_errors(
    sim_fn: Callable,
    params: List[float],
    ts: List[float],
    u: List[float],
    y: List[float],
) -> List[float | None]:
    m = len(y)
    p = len(params)
    if m <= p:
        return [None] * p
    base = sim_fn(params, ts, u, y[0])
    rss = sum((base[i] - y[i]) ** 2 for i in range(m))
    s2 = rss / max(1, m - p)
    J: List[List[float]] = [[0.0] * p for _ in range(m)]
    for j in range(p):
        eps = max(1e-4, abs(params[j]) * 1e-3)
        p_hi = list(params)
        p_hi[j] += eps
        y_hi = sim_fn(p_hi, ts, u, y[0])
        for i in range(m):
            J[i][j] = (y_hi[i] - base[i]) / eps
    # J^T J
    jtj = [[sum(J[i][r] * J[i][c] for i in range(m)) for c in range(p)] for r in range(p)]
    # Small ridge only for conditioning check reporting
    for r in range(p):
        jtj[r][r] += 1e-9
    inv = invert_matrix(jtj)
    if inv is None:
        return [None] * p
    return [round(math.sqrt(max(0.0, s2 * inv[j][j])), 4) for j in range(p)]


def metrics(y_true: List[float], y_pred: List[float], k_params: int) -> dict:
    n = len(y_true)
    errs = [y_pred[i] - y_true[i] for i in range(n)]
    rss = sum(e * e for e in errs)
    mse = rss / max(1, n)
    rmse = math.sqrt(mse)
    mae = sum(abs(e) for e in errs) / max(1, n)
    max_e = max(abs(e) for e in errs)
    mean_y = sum(y_true) / max(1, n)
    tss = sum((v - mean_y) ** 2 for v in y_true)
    r2 = 1.0 - (rss / tss) if tss > 1e-9 else 0.0
    aic = n * math.log(max(mse, 1e-9)) + 2 * k_params
    bic = n * math.log(max(mse, 1e-9)) + k_params * math.log(max(1, n))
    return {
        "n": n,
        "rmse_c": round(rmse, 3),
        "mae_c": round(mae, 3),
        "max_err_c": round(max_e, 3),
        "r2": round(r2, 4),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
    }


def main() -> int:
    raw_path = pathlib.Path("data/soma_exp1_raw.jsonl")
    out_path = pathlib.Path("data/soma_exp1_models.json")
    samples = load_samples(raw_path)

    ts = [s["t_s"] for s in samples]
    ys = [s["tctl_c"] for s in samples]
    ppt = [s["ppt_w"] if s["ppt_w"] is not None else 0.0 for s in samples]
    wrk = [float(s["n_workers"]) for s in samples]
    phases = [s["phase"] for s in samples]

    train_idx = [i for i, ph in enumerate(phases) if ph in ("baseline", "stim1", "rec1")]
    hold_all_idx = [i for i, ph in enumerate(phases) if ph in ("stim2", "rec2")]
    rec2_idx = [i for i, ph in enumerate(phases) if ph == "rec2"]

    t_tr = [ts[i] for i in train_idx]
    y_tr = [ys[i] for i in train_idx]
    p_tr = [ppt[i] for i in train_idx]
    w_tr = [wrk[i] for i in train_idx]

    # Ambient idle estimate from baseline phase
    base_y = [s["tctl_c"] for s in samples if s["phase"] == "baseline"]
    base_p = [s["ppt_w"] for s in samples if s["phase"] == "baseline" and s["ppt_w"] is not None]
    t_base = sum(base_y) / len(base_y)
    p_base = sum(base_p) / len(base_p) if base_p else 0.0

    # --- Fit Model 0: constant ambient ---
    m0_params = [t_base]

    # --- Fit Model 1 (PPT): 1st-order RC driven by measured PPT ---
    def loss_m1(p):
        if p[2] < 0.5 or p[2] > 200.0 or p[1] < 0.0 or p[1] > 10.0:
            return 1e9
        yh = sim_1st_order(p, t_tr, p_tr, y_tr[0])
        return sum((yh[i] - y_tr[i]) ** 2 for i in range(len(y_tr)))

    best_m1 = (None, 1e18)
    for r0 in (0.4, 1.0, 2.0):
        for tau0 in (3.0, 10.0, 25.0):
            x, f = nelder_mead(loss_m1, [t_base - r0 * p_base, r0, tau0], [1.0, 0.3, 4.0])
            if f < best_m1[1]:
                best_m1 = (x, f)
    m1_params = best_m1[0]

    # --- Fit Model 1w (workload intensity only, no measured power) ---
    def loss_m1w(p):
        if p[2] < 0.5 or p[2] > 200.0 or p[1] < 0.0 or p[1] > 30.0:
            return 1e9
        yh = sim_1st_order(p, t_tr, w_tr, y_tr[0])
        return sum((yh[i] - y_tr[i]) ** 2 for i in range(len(y_tr)))

    best_m1w = (None, 1e18)
    for r0 in (2.0, 5.0, 10.0):
        for tau0 in (3.0, 10.0, 25.0):
            x, f = nelder_mead(loss_m1w, [t_base, r0, tau0], [1.0, 1.5, 4.0])
            if f < best_m1w[1]:
                best_m1w = (x, f)
    m1w_params = best_m1w[0]

    # --- Fit Model 2 (PPT): 2nd-order two-pole RC ---
    def loss_m2(p):
        if p[1] < 0 or p[2] < 0.5 or p[2] > 80.0 or p[3] < 0 or p[4] < 4.0 or p[4] > 400.0 or p[4] <= p[2]:
            return 1e9
        yh = sim_2nd_order(p, t_tr, p_tr, y_tr[0])
        return sum((yh[i] - y_tr[i]) ** 2 for i in range(len(y_tr)))

    best_m2 = (None, 1e18)
    for r1, t1, r2, t2 in (
        (0.6, 2.5, 0.6, 30.0),
        (1.0, 4.0, 0.8, 60.0),
        (0.4, 2.0, 1.2, 40.0),
    ):
        x0 = [t_base - (r1 + r2) * p_base, r1, t1, r2, t2]
        x, f = nelder_mead(loss_m2, x0, [1.0, 0.25, 1.5, 0.25, 12.0], max_iter=450)
        if f < best_m2[1]:
            best_m2 = (x, f)
    m2_params = best_m2[0]

    # --- Evaluate all models on full trajectory (for held-out stim2 & rec2) ---
    specs = [
        ("M0_const", ["T_amb_C"], m0_params, sim_const, ppt),
        ("M1_rc1_ppt", ["T_amb_C", "R_th_C_per_W", "tau_s"], m1_params, sim_1st_order, ppt),
        ("M1w_rc1_workers", ["T_amb_C", "R_w_C_per_worker", "tau_s"], m1w_params, sim_1st_order, wrk),
        ("M2_rc2_ppt", ["T_amb_C", "R1_C_per_W", "tau1_s", "R2_C_per_W", "tau2_s"], m2_params, sim_2nd_order, ppt),
    ]

    results = {}
    for name, pnames, params, fn, u_all in specs:
        u_tr = [u_all[i] for i in train_idx]
        pred_all = fn(params, ts, u_all, ys[0])
        pred_tr = [pred_all[i] for i in train_idx]
        pred_hold = [pred_all[i] for i in hold_all_idx]
        pred_rec2 = [pred_all[i] for i in rec2_idx]
        y_hold = [ys[i] for i in hold_all_idx]
        y_rec2 = [ys[i] for i in rec2_idx]
        # Free-running held-out recovery starting from true state at rec2 onset
        t_rec2 = [ts[i] for i in rec2_idx]
        u_rec2 = [u_all[i] for i in rec2_idx]
        pred_rec2_free = fn(params, t_rec2, u_rec2, y_rec2[0])

        ses = param_std_errors(fn, params, t_tr, u_tr, y_tr)
        results[name] = {
            "params": {pnames[j]: round(params[j], 4) for j in range(len(pnames))},
            "param_std_err": {pnames[j]: ses[j] for j in range(len(pnames))},
            "train": metrics(y_tr, pred_tr, len(pnames)),
            "held_out_stim2_rec2": metrics(y_hold, pred_hold, len(pnames)),
            "held_out_rec2_rollout": metrics(y_rec2, pred_rec2, len(pnames)),
            "held_out_rec2_from_peak": metrics(y_rec2, pred_rec2_free, len(pnames)),
        }

    # Summary stats of physical run
    summary = {
        "n_samples": len(samples),
        "duration_s": round(ts[-1] - ts[0], 2),
        "baseline_mean_tctl_c": round(t_base, 3),
        "baseline_mean_ppt_w": round(p_base, 3),
        "peak_tctl_c": round(max(ys), 3),
        "peak_ppt_w": round(max(ppt), 3),
        "fan1_max_rpm": max((s["fan1_rpm"] or 0) for s in samples),
        "fan2_max_rpm": max((s["fan2_rpm"] or 0) for s in samples),
        "models": results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Samples={summary['n_samples']} dur={summary['duration_s']}s | base={t_base:.2f}C / {p_base:.2f}W | peak={max(ys):.2f}C / {max(ppt):.2f}W | fan_max={summary['fan1_max_rpm']} RPM")
    print(f"{'MODEL':<18} {'TR_RMSE':>8} {'TR_AIC':>8} {'HO_RMSE':>8} {'REC2_RMSE':>9} {'REC2_PK':>8} {'HO_R2':>8}")
    print("-" * 74)
    for name, r in results.items():
        print(f"{name:<18} {r['train']['rmse_c']:>8.3f} {r['train']['aic']:>8.1f} "
              f"{r['held_out_stim2_rec2']['rmse_c']:>8.3f} {r['held_out_rec2_rollout']['rmse_c']:>9.3f} "
              f"{r['held_out_rec2_from_peak']['rmse_c']:>8.3f} {r['held_out_stim2_rec2']['r2']:>8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
