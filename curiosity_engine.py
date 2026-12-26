#!/usr/bin/env python3
"""SOMA Commission 002 — Bounded ensemble uncertainty & active curiosity engine.

Zero GUI. Zero LLM. Zero extra sensor modalities.
Represents competing thermal models (M1: 1-pole RC, M2: 2-pole cascade RC) using
bounded discrete parameter ensembles with Bayesian marginal-likelihood weights.
Never treats unidentified point estimates (e.g. Exp 1's tau2=400±4288 s) as known.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Forward models (exact/sub-stepped integration)
# ---------------------------------------------------------------------------
def sim_m1(params: Tuple[float, float, float], ts: List[float], ppt: List[float], t0: float) -> List[float]:
    t_amb, r_th, tau = params
    preds = [t0]
    cur = t0
    for i in range(1, len(ts)):
        dt = max(1e-3, ts[i] - ts[i - 1])
        a = math.exp(-dt / tau)
        t_eq = t_amb + r_th * ppt[i - 1]
        cur = t_eq + (cur - t_eq) * a
        preds.append(cur)
    return preds


def sim_m2(
    params: Tuple[float, float, float, float, float],
    ts: List[float],
    ppt: List[float],
    t0: float,
) -> List[float]:
    t_amb, r1, tau1, r2, tau2 = params
    td = t0
    # Initialize slow node near steady-state at initial power
    tc = min(td, max(t_amb, t_amb + r2 * ppt[0]))
    preds = [td]
    for i in range(1, len(ts)):
        dt = max(1e-3, ts[i] - ts[i - 1])
        steps = max(1, int(math.ceil(dt / 0.25)))
        h = dt / steps
        ui = ppt[i - 1]
        for _ in range(steps):
            tc += h * ((t_amb + r2 * ui - tc) / tau2)
            td += h * ((tc + r1 * ui - td) / tau1)
        preds.append(td)
    return preds


# ---------------------------------------------------------------------------
# Safety-validated candidate stimulus library (passive regime focused)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Stimulus:
    name: str
    segments: Tuple[Tuple[float, int], ...]  # (duration_s, n_workers)
    description: str

    @property
    def duration_s(self) -> float:
        return sum(d for d, _ in self.segments)

    def profile(self, dt: float = 0.5) -> Tuple[List[float], List[int]]:
        ts: List[float] = []
        ws: List[int] = []
        t = 0.0
        for dur, w in self.segments:
            end = t + dur
            while t < end - 1e-6:
                ts.append(round(t, 3))
                ws.append(w)
                t += dt
        ts.append(round(t, 3))
        ws.append(0)
        return ts, ws


LIBRARY: List[Stimulus] = [
    Stimulus("rest_20s", ((20.0, 0),), "Extended low-load cooling observation"),
    Stimulus("pulse_2w_8s_r12s", ((8.0, 2), (12.0, 0)), "Short 2-worker pulse + recovery"),
    Stimulus("hold_1w_30s_r10s", ((30.0, 1), (10.0, 0)), "Low-power sustained warmth + recovery"),
    Stimulus("step_2w_20s_r15s", ((20.0, 2), (15.0, 0)), "Medium 2-worker step + recovery"),
    Stimulus("double_2w_6s_g6s_r12s", ((6.0, 2), (6.0, 0), (6.0, 2), (12.0, 0)), "Double modulated pulse + recovery"),
    Stimulus("step_3w_25s_r15s", ((25.0, 3), (15.0, 0)), "Sustained 3-worker step (excites slow pole)"),
]

# Reserved independent validation stimulus (NEVER used for fitting or selection)
VALIDATION_STIM = Stimulus(
    "val_4w_18s_r27s",
    ((18.0, 4), (27.0, 0)),
    "Held-out independent validation stimulus (4 workers x 18s + 27s recovery)",
)

# Planning-only nominal power estimate from Exp 1 (NOT treated as measured PPT)
def est_ppt_from_workers(w: int, base_w: float = 4.2) -> float:
    if w <= 0:
        return base_w
    # Sublinear scaling reflecting Exp 1 observation (4.4W idle -> ~9W @ 2w, ~12W @ 4w)
    return min(16.0, base_w + 3.8 * math.sqrt(float(w)))


# ---------------------------------------------------------------------------
# Bounded Parameter Ensemble Belief State
# ---------------------------------------------------------------------------
class ThermalBelief:
    """Bounded discrete ensembles for M1 (1-pole) and M2 (2-pole) with Bayesian
    model probabilities and percentile credible intervals."""

    def __init__(self, sigma_c: float = 1.0, seed: int = 42):
        self.sigma_c = sigma_c
        self.rng = random.Random(seed)
        # Explicit bounded priors (NOT claimed point measurements)
        self.m1_params: List[Tuple[float, float, float]] = [
            (ta, r, tau)
            for ta in (22.0, 24.5, 27.0, 29.5, 32.0)
            for r in (1.0, 1.4, 1.8, 2.2, 2.6)
            for tau in (3.0, 5.5, 8.5, 12.0, 17.0)
        ]  # 125 hypotheses
        self.m2_params: List[Tuple[float, float, float, float, float]] = []
        for _ in range(256):
            ta = self.rng.uniform(21.0, 32.0)
            r1 = self.rng.uniform(0.6, 2.4)
            tau1 = self.rng.uniform(2.5, 12.0)
            r2 = self.rng.uniform(0.2, 1.8)
            tau2 = math.exp(self.rng.uniform(math.log(20.0), math.log(200.0)))
            self.m2_params.append((ta, r1, tau1, r2, tau2))

        self.logw_m1 = [0.0 for _ in self.m1_params]
        self.logw_m2 = [0.0 for _ in self.m2_params]
        self.p_m1 = 0.5
        self.p_m2 = 0.5

    @staticmethod
    def _softmax(logws: List[float]) -> Tuple[List[float], float]:
        mx = max(logws)
        exps = [math.exp(max(-60.0, x - mx)) for x in logws]
        z = sum(exps)
        return [e / z for e in exps], mx + math.log(max(z, 1e-300))

    def _update_model_probs(self):
        # Marginal log-likelihood per hypothesis count (natural Occam factor via prior average)
        _, z1 = self._softmax(self.logw_m1)
        _, z2 = self._softmax(self.logw_m2)
        ml1 = z1 - math.log(len(self.m1_params))
        ml2 = z2 - math.log(len(self.m2_params))
        mx = max(ml1, ml2)
        e1, e2 = math.exp(ml1 - mx), math.exp(ml2 - mx)
        self.p_m1 = e1 / (e1 + e2)
        self.p_m2 = e2 / (e1 + e2)

    def update(self, ts: List[float], ppt: List[float], tctl: List[float], stride: int = 6):
        """Update ensemble log-likelihoods using strided residuals to avoid
        overconfident collapse from autocorrelated thermal samples."""
        if len(ts) < 3:
            return
        idx = list(range(0, len(ts), stride))
        t0 = tctl[0]
        inv2s2 = 1.0 / (2.0 * self.sigma_c * self.sigma_c)
        for k, prm in enumerate(self.m1_params):
            yh = sim_m1(prm, ts, ppt, t0)
            sse = sum((yh[i] - tctl[i]) ** 2 for i in idx)
            self.logw_m1[k] -= sse * inv2s2
        for k, prm in enumerate(self.m2_params):
            yh = sim_m2(prm, ts, ppt, t0)
            sse = sum((yh[i] - tctl[i]) ** 2 for i in idx)
            self.logw_m2[k] -= sse * inv2s2
        self._update_model_probs()

    def weights(self) -> Tuple[List[float], List[float]]:
        w1, _ = self._softmax(self.logw_m1)
        w2, _ = self._softmax(self.logw_m2)
        return w1, w2

    @staticmethod
    def _weighted_quantiles(vals: List[float], ws: List[float]) -> dict:
        pairs = sorted(zip(vals, ws), key=lambda x: x[0])
        qs = {}
        for q, lbl in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
            c = 0.0
            picked = pairs[-1][0]
            for v, w in pairs:
                c += w
                if c >= q:
                    picked = v
                    break
            qs[lbl] = round(picked, 3)
        return qs

    def summary(self) -> dict:
        w1, w2 = self.weights()
        ess1 = 1.0 / sum(w * w for w in w1)
        ess2 = 1.0 / sum(w * w for w in w2)
        m1_q = {
            "T_amb_C": self._weighted_quantiles([p[0] for p in self.m1_params], w1),
            "R_th_C_per_W": self._weighted_quantiles([p[1] for p in self.m1_params], w1),
            "tau_s": self._weighted_quantiles([p[2] for p in self.m1_params], w1),
        }
        m2_q = {
            "T_amb_C": self._weighted_quantiles([p[0] for p in self.m2_params], w2),
            "R1_C_per_W": self._weighted_quantiles([p[1] for p in self.m2_params], w2),
            "tau1_s": self._weighted_quantiles([p[2] for p in self.m2_params], w2),
            "R2_C_per_W": self._weighted_quantiles([p[3] for p in self.m2_params], w2),
            "tau2_s": self._weighted_quantiles([p[4] for p in self.m2_params], w2),
        }
        return {
            "p_m1": round(self.p_m1, 4),
            "p_m2": round(self.p_m2, 4),
            "ess_m1": round(ess1, 1),
            "ess_m2": round(ess2, 1),
            "m1_quantiles": m1_q,
            "m2_quantiles": m2_q,
        }

    def predict(self, ts: List[float], ppt: List[float], t0: float) -> Tuple[List[float], List[float]]:
        """Return Bayesian model-averaged mean prediction and predictive std per sample."""
        w1, w2 = self.weights()
        n = len(ts)
        mu1 = [0.0] * n
        mu2 = [0.0] * n
        v1 = [0.0] * n
        v2 = [0.0] * n
        for w, prm in zip(w1, self.m1_params):
            if w < 1e-4:
                continue
            yh = sim_m1(prm, ts, ppt, t0)
            for i in range(n):
                mu1[i] += w * yh[i]
                v1[i] += w * yh[i] * yh[i]
        for w, prm in zip(w2, self.m2_params):
            if w < 1e-4:
                continue
            yh = sim_m2(prm, ts, ppt, t0)
            for i in range(n):
                mu2[i] += w * yh[i]
                v2[i] += w * yh[i] * yh[i]
        # Re-normalize after pruning tiny weights
        s1 = sum(w for w in w1 if w >= 1e-4) or 1.0
        s2 = sum(w for w in w2 if w >= 1e-4) or 1.0
        mu = []
        std = []
        for i in range(n):
            m1i, m2i = mu1[i] / s1, mu2[i] / s2
            var1 = max(0.0, v1[i] / s1 - m1i * m1i)
            var2 = max(0.0, v2[i] / s2 - m2i * m2i)
            mi = self.p_m1 * m1i + self.p_m2 * m2i
            between = self.p_m1 * (m1i - mi) ** 2 + self.p_m2 * (m2i - mi) ** 2
            within = self.p_m1 * var1 + self.p_m2 * var2
            mu.append(mi)
            std.append(math.sqrt(max(0.0, between + within)))
        return mu, std


# ---------------------------------------------------------------------------
# Curiosity Engine (admissibility filter + discriminative value per cost)
# ---------------------------------------------------------------------------
class CuriosityEngine:
    def __init__(self, safety_peak_limit_c: float = 62.0):
        self.safety_peak_limit_c = safety_peak_limit_c

    def score_candidates(
        self,
        belief: ThermalBelief,
        t_start_c: float,
        base_ppt_w: float = 4.2,
        candidates: Optional[List[Stimulus]] = None,
    ) -> Tuple[Optional[Stimulus], List[dict]]:
        cands = candidates if candidates is not None else LIBRARY
        w1, w2 = belief.weights()
        s1 = sum(w for w in w1 if w >= 1e-4) or 1.0
        s2 = sum(w for w in w2 if w >= 1e-4) or 1.0

        scored: List[dict] = []
        best_stim: Optional[Stimulus] = None
        best_score = -1.0

        for stim in cands:
            ts, ws = stim.profile(dt=0.5)
            ppt_est = [est_ppt_from_workers(w, base_ppt_w) for w in ws]
            n = len(ts)
            mu1 = [0.0] * n
            mu2 = [0.0] * n
            sq1 = [0.0] * n
            sq2 = [0.0] * n

            for w, prm in zip(w1, belief.m1_params):
                if w < 1e-4:
                    continue
                yh = sim_m1(prm, ts, ppt_est, t_start_c)
                for i in range(n):
                    mu1[i] += w * yh[i]
                    sq1[i] += w * yh[i] * yh[i]
            for w, prm in zip(w2, belief.m2_params):
                if w < 1e-4:
                    continue
                yh = sim_m2(prm, ts, ppt_est, t_start_c)
                for i in range(n):
                    mu2[i] += w * yh[i]
                    sq2[i] += w * yh[i] * yh[i]

            m1_seq = [mu1[i] / s1 for i in range(n)]
            m2_seq = [mu2[i] / s2 for i in range(n)]
            var1 = [max(0.0, sq1[i] / s1 - m1_seq[i] ** 2) for i in range(n)]
            var2 = [max(0.0, sq2[i] / s2 - m2_seq[i] ** 2) for i in range(n)]

            between = belief.p_m1 * belief.p_m2 * (
                sum((m1_seq[i] - m2_seq[i]) ** 2 for i in range(n)) / n
            )
            within = (belief.p_m1 * sum(var1) + belief.p_m2 * sum(var2)) / n
            disc_value = between + 0.35 * within

            # Conservative upper peak estimate (mean + 2*std across both models)
            peak_est_c = max(
                max(m1_seq[i] + 2.0 * math.sqrt(var1[i]), m2_seq[i] + 2.0 * math.sqrt(var2[i]))
                for i in range(n)
            )
            energy_wh = sum(ppt_est[i] * 0.5 for i in range(n - 1)) / 3600.0
            cost = (stim.duration_s / 30.0) + (energy_wh / 0.12)
            admissible = peak_est_c <= self.safety_peak_limit_c
            info_per_cost = disc_value / max(0.25, cost)

            rec = {
                "name": stim.name,
                "duration_s": stim.duration_s,
                "est_energy_wh": round(energy_wh, 4),
                "est_peak_95_c": round(peak_est_c, 2),
                "between_model_var": round(between, 4),
                "within_model_var": round(within, 4),
                "disc_value": round(disc_value, 4),
                "cost": round(cost, 3),
                "score_per_cost": round(info_per_cost, 4),
                "admissible": admissible,
                "reason": "admissible" if admissible else f"peak_est_{peak_est_c:.1f}C_gt_{self.safety_peak_limit_c:.1f}C",
            }
            scored.append(rec)
            if admissible and info_per_cost > best_score:
                best_score = info_per_cost
                best_stim = stim

        scored.sort(key=lambda r: (r["admissible"], r["score_per_cost"]), reverse=True)
        return best_stim, scored
