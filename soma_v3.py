#!/usr/bin/env python3
"""SOMA Commission 003 — Calibrated tempered belief, epistemic surprise,
and budget-constrained active curiosity engine.

Preserves curiosity_engine.py (Exp. 2) untouched.
No GUI. No LLM. Zero additional sensor modalities.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import pathlib
import random
from typing import Dict, List, Optional, Tuple


def _load_c_kernel():
    so_path = pathlib.Path(__file__).with_name("lib_soma_kernel.so")
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.soma_kernel_abi_version.argtypes = []
        lib.soma_kernel_abi_version.restype = ctypes.c_int
        if lib.soma_kernel_abi_version() != 1:
            return None
        dp = ctypes.POINTER(ctypes.c_double)
        sig = [
            ctypes.c_int, dp, dp, ctypes.c_double,
            ctypes.c_int, dp, dp, ctypes.c_double,
            dp, dp, dp,
            ctypes.c_int, dp, ctypes.c_int, dp, ctypes.c_double,
        ]
        lib.soma_m1_accum.argtypes = sig
        lib.soma_m1_accum.restype = None
        lib.soma_m2_accum.argtypes = sig
        lib.soma_m2_accum.restype = None
        return lib
    except (OSError, AttributeError):
        return None


_CKERNEL = _load_c_kernel()


def _pack_params(params: List[tuple]):
    flat = [x for row in params for x in row]
    return (ctypes.c_double * len(flat))(*flat)


def _c_accum_m1(m1_buf, weights, w_thr, dts, ppt, t0, do_sse=False, tctl=None, stride=1, logw=None, coef=0.0):
    n_p = len(weights)
    n_t = len(ppt)
    w_buf = (ctypes.c_double * n_p)(*weights)
    dt_buf = (ctypes.c_double * len(dts))(*dts)
    p_buf = (ctypes.c_double * n_t)(*ppt)
    mu_buf = (ctypes.c_double * n_t)()
    sq_buf = (ctypes.c_double * n_t)()
    s_out = ctypes.c_double(0.0)
    if do_sse:
        tc_buf = (ctypes.c_double * n_t)(*tctl)
        lw_buf = (ctypes.c_double * n_p)(*logw)
        _CKERNEL.soma_m1_accum(n_p, m1_buf, w_buf, w_thr, n_t, dt_buf, p_buf, t0,
                               mu_buf, sq_buf, ctypes.byref(s_out), 1, tc_buf, stride, lw_buf, coef)
        return list(mu_buf), list(sq_buf), s_out.value, list(lw_buf)
    null_p = ctypes.POINTER(ctypes.c_double)()
    _CKERNEL.soma_m1_accum(n_p, m1_buf, w_buf, w_thr, n_t, dt_buf, p_buf, t0,
                           mu_buf, sq_buf, ctypes.byref(s_out), 0, null_p, stride, null_p, 0.0)
    return list(mu_buf), list(sq_buf), s_out.value, None


def _c_accum_m2(m2_buf, weights, w_thr, dts, ppt, t0, do_sse=False, tctl=None, stride=1, logw=None, coef=0.0):
    n_p = len(weights)
    n_t = len(ppt)
    w_buf = (ctypes.c_double * n_p)(*weights)
    dt_buf = (ctypes.c_double * len(dts))(*dts)
    p_buf = (ctypes.c_double * n_t)(*ppt)
    mu_buf = (ctypes.c_double * n_t)()
    sq_buf = (ctypes.c_double * n_t)()
    s_out = ctypes.c_double(0.0)
    if do_sse:
        tc_buf = (ctypes.c_double * n_t)(*tctl)
        lw_buf = (ctypes.c_double * n_p)(*logw)
        _CKERNEL.soma_m2_accum(n_p, m2_buf, w_buf, w_thr, n_t, dt_buf, p_buf, t0,
                               mu_buf, sq_buf, ctypes.byref(s_out), 1, tc_buf, stride, lw_buf, coef)
        return list(mu_buf), list(sq_buf), s_out.value, list(lw_buf)
    null_p = ctypes.POINTER(ctypes.c_double)()
    _CKERNEL.soma_m2_accum(n_p, m2_buf, w_buf, w_thr, n_t, dt_buf, p_buf, t0,
                           mu_buf, sq_buf, ctypes.byref(s_out), 0, null_p, stride, null_p, 0.0)
    return list(mu_buf), list(sq_buf), s_out.value, None

from curiosity_engine import (
    LIBRARY,
    Stimulus,
    est_ppt_from_workers,
    sim_m1,
    sim_m2,
)


def _sim_m1_fast(prm: Tuple[float, float, float], dts: List[float], uniform: bool, ppt: List[float], t0: float) -> List[float]:
    ta, r_th, tau = prm
    n = len(ppt)
    cur = t0
    out = [cur]
    if uniform:
        a = math.exp(-dts[0] / tau)
        om = 1.0 - a
        for i in range(1, n):
            cur = a * cur + om * (ta + r_th * ppt[i - 1])
            out.append(cur)
    else:
        inv_t = -1.0 / tau
        for i in range(1, n):
            a = math.exp(dts[i - 1] * inv_t)
            cur = a * cur + (1.0 - a) * (ta + r_th * ppt[i - 1])
            out.append(cur)
    return out


def _sim_m2_fast(
    prm: Tuple[float, float, float, float, float],
    dts: List[float],
    uniform: bool,
    steps0: int,
    h0: float,
    ppt: List[float],
    t0: float,
) -> List[float]:
    ta, r1, tau1, r2, tau2 = prm
    n = len(ppt)
    td = t0
    tc = ta + r2 * ppt[0]
    if tc > td:
        tc = td
    if tc < ta:
        tc = ta
    out = [td]
    if uniform and steps0 == 2:
        k1 = h0 / tau1
        k2 = h0 / tau2
        om1 = 1.0 - k1
        om2 = 1.0 - k2
        for i in range(1, n):
            ui = ppt[i - 1]
            eq = ta + r2 * ui
            ru = r1 * ui
            tc = tc * om2 + k2 * eq
            td = td * om1 + k1 * (tc + ru)
            tc = tc * om2 + k2 * eq
            td = td * om1 + k1 * (tc + ru)
            out.append(td)
    else:
        inv_t1 = 1.0 / tau1
        inv_t2 = 1.0 / tau2
        for i in range(1, n):
            dt = dts[i - 1]
            st = max(1, int(math.ceil(dt / 0.25)))
            h = dt / st
            k1 = h * inv_t1
            k2 = h * inv_t2
            om1 = 1.0 - k1
            om2 = 1.0 - k2
            ui = ppt[i - 1]
            eq = ta + r2 * ui
            ru = r1 * ui
            for _ in range(st):
                tc = tc * om2 + k2 * eq
                td = td * om1 + k1 * (tc + ru)
            out.append(td)
    return out

VERSION = "0.1.0-alpha.2"

FROZEN_V3 = {
    "sigma_obs_c": 0.50,
    "sigma_disc_c": 1.60,
    "likelihood_tempering_beta": 0.25,
    "likelihood_stride": 8,
    "n_m1": 160,
    "n_m2": 320,
    "ess_floor": 14.0,
    "safety_peak_limit_c": 62.0,
    "surprise_z_thr": 2.0,
    "structural_fail_frac": 0.25,
    "structural_min_samples": 10,
    "min_excitation_workers": 2,
    "within_weight": 0.50,
}


def v3_config_hash() -> str:
    payload = json.dumps(FROZEN_V3, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def gaussian_nll(y_true: List[float], mu: List[float], std: List[float]) -> float:
    """Proper scoring rule: lower is better; confidently wrong scores harshly."""
    tot = 0.0
    for y, m, s in zip(y_true, mu, std):
        sv = max(0.15, s)
        tot += 0.5 * math.log(2.0 * math.pi * sv * sv) + 0.5 * ((y - m) / sv) ** 2
    return tot / max(1, len(y_true))


def coverage_90(y_true: List[float], mu: List[float], std: List[float]) -> float:
    """Fraction of observations inside ±1.645 * pred_std (nominal 90%)."""
    hits = sum(1 for y, m, s in zip(y_true, mu, std) if abs(y - m) <= 1.645 * max(0.15, s))
    return hits / max(1, len(y_true))


class CalibratedThermalBelief:
    """Tempered Bayesian ensemble with explicit model-discrepancy variance,
    adaptive ESS resampling, and epistemic surprise classification."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.sigma_obs = FROZEN_V3["sigma_obs_c"]
        self.sigma_disc = FROZEN_V3["sigma_disc_c"]
        self.sigma_eff = math.sqrt(self.sigma_obs ** 2 + self.sigma_disc ** 2)
        self.beta = FROZEN_V3["likelihood_tempering_beta"]
        self.stride = FROZEN_V3["likelihood_stride"]

        self.m1_bounds = ((19.0, 35.0), (0.8, 3.2), (2.5, 22.0))
        self.m2_bounds = ((19.0, 34.0), (0.5, 2.8), (2.0, 14.0), (0.15, 2.2), (18.0, 220.0))

        self.m1_params = [self._sample_m1() for _ in range(FROZEN_V3["n_m1"])]
        self.m2_params = [self._sample_m2() for _ in range(FROZEN_V3["n_m2"])]
        self._m1_buf = _pack_params(self.m1_params) if _CKERNEL else None
        self._m2_buf = _pack_params(self.m2_params) if _CKERNEL else None
        self.logw_m1 = [0.0] * len(self.m1_params)
        self.logw_m2 = [0.0] * len(self.m2_params)
        self.p_m1 = 0.5
        self.p_m2 = 0.5

        # Epistemic surprise tracking (never conflates faults / param unc / structural failure)
        self.surprise_events: List[dict] = []
        self.structural_inadequate = False
        self.resamples_m1 = 0
        self.resamples_m2 = 0
        self.min_excitation_seen = 0

    def _sample_m1(self) -> Tuple[float, float, float]:
        b = self.m1_bounds
        return (
            self.rng.uniform(*b[0]),
            self.rng.uniform(*b[1]),
            math.exp(self.rng.uniform(math.log(b[2][0]), math.log(b[2][1]))),
        )

    def _sample_m2(self) -> Tuple[float, float, float, float, float]:
        b = self.m2_bounds
        return (
            self.rng.uniform(*b[0]),
            self.rng.uniform(*b[1]),
            math.exp(self.rng.uniform(math.log(b[2][0]), math.log(b[2][1]))),
            self.rng.uniform(*b[3]),
            math.exp(self.rng.uniform(math.log(b[4][0]), math.log(b[4][1]))),
        )

    @staticmethod
    def _softmax(logws: List[float]) -> Tuple[List[float], float]:
        mx = max(logws)
        exps = [math.exp(max(-60.0, x - mx)) for x in logws]
        z = sum(exps)
        return [e / z for e in exps], mx + math.log(max(z, 1e-300))

    @staticmethod
    def _clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))

    def _maybe_resample(self):
        """Prevent numerical ensemble collapse by jittering around weighted posterior."""
        w1, _ = self._softmax(self.logw_m1)
        ess1 = 1.0 / sum(w * w for w in w1)
        if ess1 < FROZEN_V3["ess_floor"]:
            new_p = []
            n = len(self.m1_params)
            for _ in range(n):
                base = self.rng.choices(self.m1_params, weights=w1, k=1)[0]
                b = self.m1_bounds
                new_p.append((
                    self._clamp(base[0] + self.rng.gauss(0.0, 0.9), *b[0]),
                    self._clamp(base[1] + self.rng.gauss(0.0, 0.14), *b[1]),
                    self._clamp(base[2] * math.exp(self.rng.gauss(0.0, 0.14)), *b[2]),
                ))
            self.m1_params = new_p
            self._m1_buf = _pack_params(self.m1_params) if _CKERNEL else None
            # Retain mild prior spread rather than hard-locking log weights
            self.logw_m1 = [0.0] * n
            self.resamples_m1 += 1

        w2, _ = self._softmax(self.logw_m2)
        ess2 = 1.0 / sum(w * w for w in w2)
        if ess2 < FROZEN_V3["ess_floor"]:
            new_p2 = []
            n2 = len(self.m2_params)
            for _ in range(n2):
                base = self.rng.choices(self.m2_params, weights=w2, k=1)[0]
                b = self.m2_bounds
                new_p2.append((
                    self._clamp(base[0] + self.rng.gauss(0.0, 0.9), *b[0]),
                    self._clamp(base[1] + self.rng.gauss(0.0, 0.14), *b[1]),
                    self._clamp(base[2] * math.exp(self.rng.gauss(0.0, 0.15)), *b[2]),
                    self._clamp(base[3] + self.rng.gauss(0.0, 0.12), *b[3]),
                    self._clamp(base[4] * math.exp(self.rng.gauss(0.0, 0.22)), *b[4]),
                ))
            self.m2_params = new_p2
            self._m2_buf = _pack_params(self.m2_params) if _CKERNEL else None
            self.logw_m2 = [0.0] * n2
            self.resamples_m2 += 1

    def _update_model_probs(self):
        _, z1 = self._softmax(self.logw_m1)
        _, z2 = self._softmax(self.logw_m2)
        ml1 = z1 - math.log(len(self.m1_params))
        ml2 = z2 - math.log(len(self.m2_params))
        mx = max(ml1, ml2)
        e1, e2 = math.exp(ml1 - mx), math.exp(ml2 - mx)
        self.p_m1 = e1 / (e1 + e2)
        self.p_m2 = e2 / (e1 + e2)

    def predict(self, ts: List[float], ppt: List[float], t0: float) -> Tuple[List[float], List[float]]:
        """Model-averaged predictive mean and CALIBRATED std (includes model discrepancy!)."""
        w1, _ = self._softmax(self.logw_m1)
        w2, _ = self._softmax(self.logw_m2)
        n = len(ts)
        dts = [max(1e-3, ts[i] - ts[i - 1]) for i in range(1, n)]
        uniform = n > 1 and all(abs(d - dts[0]) < 1e-6 for d in dts)
        steps0 = max(1, int(math.ceil(dts[0] / 0.25))) if n > 1 else 2
        h0 = (dts[0] / steps0) if n > 1 else 0.25
        if _CKERNEL is not None and self._m1_buf is not None:
            mu1, sq1, s1, _ = _c_accum_m1(self._m1_buf, w1, 1e-4, dts, ppt, t0)
            mu2, sq2, s2, _ = _c_accum_m2(self._m2_buf, w2, 1e-4, dts, ppt, t0)
            s1 = s1 or 1.0
            s2 = s2 or 1.0
        else:
            mu1 = [0.0] * n
            sq1 = [0.0] * n
            mu2 = [0.0] * n
            sq2 = [0.0] * n
            for w, prm in zip(w1, self.m1_params):
                if w < 1e-4:
                    continue
                yh = _sim_m1_fast(prm, dts, uniform, ppt, t0)
                for i in range(n):
                    yi = yh[i]
                    mu1[i] += w * yi
                    sq1[i] += w * yi * yi
            for w, prm in zip(w2, self.m2_params):
                if w < 1e-4:
                    continue
                yh = _sim_m2_fast(prm, dts, uniform, steps0, h0, ppt, t0)
                for i in range(n):
                    yi = yh[i]
                    mu2[i] += w * yi
                    sq2[i] += w * yi * yi
            s1 = sum(w for w in w1 if w >= 1e-4) or 1.0
            s2 = sum(w for w in w2 if w >= 1e-4) or 1.0
        disc_var = self.sigma_disc ** 2 + self.sigma_obs ** 2
        mu, std = [], []
        for i in range(n):
            m1i, m2i = mu1[i] / s1, mu2[i] / s2
            v1 = max(0.0, sq1[i] / s1 - m1i * m1i)
            v2 = max(0.0, sq2[i] / s2 - m2i * m2i)
            mi = self.p_m1 * m1i + self.p_m2 * m2i
            between = self.p_m1 * (m1i - mi) ** 2 + self.p_m2 * (m2i - mi) ** 2
            within = self.p_m1 * v1 + self.p_m2 * v2
            mu.append(mi)
            std.append(math.sqrt(max(0.0, between + within + disc_var)))
        return mu, std

    def update(self, ts: List[float], ppt: List[float], tctl: List[float], max_workers: int = 0) -> dict:
        """Check epistemic surprise BEFORE updating, then run tempered update."""
        self.min_excitation_seen = max(self.min_excitation_seen, max_workers)
        if len(ts) < 3:
            return {"diagnosis": "measurement_fault", "detail": "too_few_samples"}
        if any(t is None or not (0.0 <= t <= 115.0) for t in tctl):
            return {"diagnosis": "measurement_fault", "detail": "out_of_range_temp"}

        # Single-pass pre-update surprise + tempered strided likelihood update
        t0 = tctl[0]
        dts = [max(1e-3, ts[i] - ts[i - 1]) for i in range(1, len(ts))]
        uniform = len(ts) > 1 and all(abs(d - dts[0]) < 1e-6 for d in dts)
        steps0 = max(1, int(math.ceil(dts[0] / 0.25))) if len(ts) > 1 else 2
        h0 = (dts[0] / steps0) if len(ts) > 1 else 0.25
        coef = self.beta / (2.0 * self.sigma_eff * self.sigma_eff)
        if _CKERNEL is not None and self._m1_buf is not None:
            w1, _ = self._softmax(self.logw_m1)
            w2, _ = self._softmax(self.logw_m2)
            mu1, sq1, s1, new_lw1 = _c_accum_m1(
                self._m1_buf, w1, 1e-4, dts, ppt, t0,
                do_sse=True, tctl=tctl, stride=self.stride, logw=self.logw_m1, coef=coef,
            )
            mu2, sq2, s2, new_lw2 = _c_accum_m2(
                self._m2_buf, w2, 1e-4, dts, ppt, t0,
                do_sse=True, tctl=tctl, stride=self.stride, logw=self.logw_m2, coef=coef,
            )
            s1 = s1 or 1.0
            s2 = s2 or 1.0
            disc_var = self.sigma_disc ** 2 + self.sigma_obs ** 2
            mu_pre, std_pre = [], []
            for i in range(len(ts)):
                m1i, m2i = mu1[i] / s1, mu2[i] / s2
                v1 = max(0.0, sq1[i] / s1 - m1i * m1i)
                v2 = max(0.0, sq2[i] / s2 - m2i * m2i)
                mi = self.p_m1 * m1i + self.p_m2 * m2i
                between = self.p_m1 * (m1i - mi) ** 2 + self.p_m2 * (m2i - mi) ** 2
                within = self.p_m1 * v1 + self.p_m2 * v2
                mu_pre.append(mi)
                std_pre.append(math.sqrt(max(0.0, between + within + disc_var)))
            self.logw_m1 = new_lw1
            self.logw_m2 = new_lw2
        else:
            mu_pre, std_pre = self.predict(ts, ppt, tctl[0])
            idx = list(range(0, len(ts), self.stride))
            for k, prm in enumerate(self.m1_params):
                yh = _sim_m1_fast(prm, dts, uniform, ppt, t0)
                sse = sum((yh[i] - tctl[i]) ** 2 for i in idx)
                self.logw_m1[k] -= sse * coef
            for k, prm in enumerate(self.m2_params):
                yh = _sim_m2_fast(prm, dts, uniform, steps0, h0, ppt, t0)
                sse = sum((yh[i] - tctl[i]) ** 2 for i in idx)
                self.logw_m2[k] -= sse * coef

        if _CKERNEL is not None and self._m1_buf is not None:
            out_cnt = sum(1 for y, m, s in zip(tctl, mu_pre, std_pre) if abs(y - m) > FROZEN_V3["surprise_z_thr"] * s)
            out_frac = out_cnt / len(tctl)
            mean_std = sum(std_pre) / len(std_pre)
            diagnosis = "ok"
            if len(tctl) >= FROZEN_V3["structural_min_samples"] and out_frac >= FROZEN_V3["structural_fail_frac"]:
                diagnosis = "structural_failure"
                self.structural_inadequate = True
                self.surprise_events.append({
                    "kind": "structural_failure",
                    "out_frac": round(out_frac, 3),
                    "mean_std_c": round(mean_std, 3),
                    "n": len(tctl),
                })
            elif mean_std >= 2.2:
                diagnosis = "parameter_uncertainty"
        else:
            out_cnt = sum(1 for y, m, s in zip(tctl, mu_pre, std_pre) if abs(y - m) > FROZEN_V3["surprise_z_thr"] * s)
            out_frac = out_cnt / len(tctl)
            mean_std = sum(std_pre) / len(std_pre)
            diagnosis = "ok"
            if len(tctl) >= FROZEN_V3["structural_min_samples"] and out_frac >= FROZEN_V3["structural_fail_frac"]:
                diagnosis = "structural_failure"
                self.structural_inadequate = True
                self.surprise_events.append({
                    "kind": "structural_failure",
                    "out_frac": round(out_frac, 3),
                    "mean_std_c": round(mean_std, 3),
                    "n": len(tctl),
                })
            elif mean_std >= 2.2:
                diagnosis = "parameter_uncertainty"

        self._update_model_probs()
        self._maybe_resample()
        return {"diagnosis": diagnosis, "out_frac": round(out_frac, 3), "mean_std_c": round(mean_std, 3)}

    @staticmethod
    def _weighted_quantiles(vals: List[float], ws: List[float]) -> dict:
        pairs = sorted(zip(vals, ws), key=lambda x: x[0])
        out = {}
        for q, lbl in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
            c = 0.0
            picked = pairs[-1][0]
            for v, w in pairs:
                c += w
                if c >= q:
                    picked = v
                    break
            out[lbl] = round(picked, 3)
        return out

    def summary(self) -> dict:
        w1, _ = self._softmax(self.logw_m1)
        w2, _ = self._softmax(self.logw_m2)
        ess1 = 1.0 / sum(w * w for w in w1)
        ess2 = 1.0 / sum(w * w for w in w2)
        tau2_q = self._weighted_quantiles([p[4] for p in self.m2_params], w2)
        return {
            "p_m1": round(self.p_m1, 4),
            "p_m2": round(self.p_m2, 4),
            "ess_m1": round(ess1, 1),
            "ess_m2": round(ess2, 1),
            "resamples_m1": self.resamples_m1,
            "resamples_m2": self.resamples_m2,
            "structural_inadequate": self.structural_inadequate,
            "surprise_count": len(self.surprise_events),
            "tau2_quantiles_s": tau2_q,
            "tau2_span_s": round(tau2_q["p90"] - tau2_q["p10"], 1),
            "m1_rth_q": self._weighted_quantiles([p[1] for p in self.m1_params], w1),
            "m1_tau_q": self._weighted_quantiles([p[2] for p in self.m1_params], w1),
        }


class BudgetCuriosityEngine:
    """Budget-constrained information maximization (NO disc/cost timidity bias!)."""

    def __init__(self, safety_peak_limit_c: float = FROZEN_V3["safety_peak_limit_c"]):
        self.safety_peak_limit_c = safety_peak_limit_c

    def select(
        self,
        belief: CalibratedThermalBelief,
        t_start_c: float,
        remaining_s: float,
        remaining_wh: float,
        base_ppt_w: float = 4.2,
        candidates: Optional[List[Stimulus]] = None,
    ) -> Tuple[Optional[Stimulus], List[dict]]:
        cands = candidates if candidates is not None else LIBRARY
        w1, _ = belief._softmax(belief.logw_m1)
        w2, _ = belief._softmax(belief.logw_m2)
        s1 = sum(w for w in w1 if w >= 1e-4) or 1.0
        s2 = sum(w for w in w2 if w >= 1e-4) or 1.0

        need_excitation = belief.min_excitation_seen < FROZEN_V3["min_excitation_workers"]
        scored: List[dict] = []
        best: Optional[Stimulus] = None
        best_val = -1.0

        for stim in cands:
            ts, ws = stim.profile(dt=0.5)
            ppt_est = [est_ppt_from_workers(w, base_ppt_w) for w in ws]
            max_w = max(ws)
            n = len(ts)
            e_wh = sum(ppt_est[i] * 0.5 for i in range(n - 1)) / 3600.0

            fits_time = stim.duration_s <= remaining_s + 0.5
            fits_energy = e_wh <= remaining_wh + 1e-4
            meets_exc = (not need_excitation) or (max_w >= FROZEN_V3["min_excitation_workers"])
            if not (fits_time and fits_energy and meets_exc):
                reason = ("exceeds_time_budget" if not fits_time
                          else ("exceeds_energy_budget" if not fits_energy else "below_min_excitation"))
                scored.append({
                    "name": stim.name,
                    "duration_s": stim.duration_s,
                    "est_energy_wh": round(e_wh, 4),
                    "est_peak_95_c": None,
                    "between_model_var": 0.0,
                    "within_model_var": 0.0,
                    "info_score": 0.0,
                    "admissible": False,
                    "reason": reason,
                })
                continue

            dts = [0.5] * (n - 1)
            if _CKERNEL is not None and belief._m1_buf is not None:
                mu1, sq1, _, _ = _c_accum_m1(belief._m1_buf, w1, 1e-4, dts, ppt_est, t_start_c)
                mu2, sq2, _, _ = _c_accum_m2(belief._m2_buf, w2, 1e-4, dts, ppt_est, t_start_c)
            else:
                mu1 = [0.0] * n
                sq1 = [0.0] * n
                mu2 = [0.0] * n
                sq2 = [0.0] * n
                for w, prm in zip(w1, belief.m1_params):
                    if w < 1e-4:
                        continue
                    yh = _sim_m1_fast(prm, dts, True, ppt_est, t_start_c)
                    for i in range(n):
                        yi = yh[i]
                        mu1[i] += w * yi
                        sq1[i] += w * yi * yi
                for w, prm in zip(w2, belief.m2_params):
                    if w < 1e-4:
                        continue
                    yh = _sim_m2_fast(prm, dts, True, 2, 0.25, ppt_est, t_start_c)
                    for i in range(n):
                        yi = yh[i]
                        mu2[i] += w * yi
                        sq2[i] += w * yi * yi

            m1_seq = [mu1[i] / s1 for i in range(n)]
            m2_seq = [mu2[i] / s2 for i in range(n)]
            v1 = [max(0.0, sq1[i] / s1 - m1_seq[i] ** 2) for i in range(n)]
            v2 = [max(0.0, sq2[i] / s2 - m2_seq[i] ** 2) for i in range(n)]

            between = belief.p_m1 * belief.p_m2 * (sum((m1_seq[i] - m2_seq[i]) ** 2 for i in range(n)) / n)
            within = (belief.p_m1 * sum(v1) + belief.p_m2 * sum(v2)) / n
            # Maximize RAW expected information within budget (no cost division!)
            info = between + FROZEN_V3["within_weight"] * within

            peak_95 = max(
                max(m1_seq[i] + 1.645 * math.sqrt(v1[i] + belief.sigma_disc ** 2),
                    m2_seq[i] + 1.645 * math.sqrt(v2[i] + belief.sigma_disc ** 2))
                for i in range(n)
            )
            safe = peak_95 <= self.safety_peak_limit_c
            admissible = safe
            reason = "admissible" if safe else f"peak_95_{peak_95:.1f}C_gt_{self.safety_peak_limit_c:.1f}C"

            rec = {
                "name": stim.name,
                "duration_s": stim.duration_s,
                "est_energy_wh": round(e_wh, 4),
                "est_peak_95_c": round(peak_95, 2),
                "between_model_var": round(between, 4),
                "within_model_var": round(within, 4),
                "info_score": round(info, 4),
                "admissible": admissible,
                "reason": reason,
            }
            scored.append(rec)
            if admissible and info > best_val:
                best_val = info
                best = stim

        scored.sort(key=lambda r: (r["admissible"], r["info_score"]), reverse=True)
        return best, scored
