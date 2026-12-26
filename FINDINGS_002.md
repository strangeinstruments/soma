# SOMA — Commission 002 Findings: Experimental Curiosity

*The machine selects its own experiments — and discovers why timid curiosity fails.*  
**Date:** `2026-12-26` · **Host:** Forge (`AMD Ryzen 5 7535U`, on battery `AC=0`, passive `fan1_max_rpm = 0`)  
**Historical evidence preserved:** `data/soma_exp1_*` left untouched.

---

## 1. AMD `PPT` Measurement Foundation (Verified)

Direct 3 s high-rate probe at `50 ms` polling against `/sys/class/hwmon/hwmon5/power1_input` (`label: PPT`):
- **Update rate:** ≥ **20 Hz** (`59` changes in `60` polls; `dt = 0.050–0.052 s`, median `0.051 s`).
- **Resolution:** `1 mW` (`1000 µW` precision; `60/60` unique values).
- **Idle dynamic range:** `1.903–14.888 W` (captures transient background bursts).
- **Scope:** `amdgpu` `PPT` is **APU package power** (CPU + iGPU + SoC/uncore combined), **not** CPU-core-only power and **not** total system draw (`BAT0 ≈ 8.11 W` idle).

Distinction maintained throughout:
- **Measured:** `tctl_c`, `ppt_w`, `fan1_rpm`, `bat_w`, `ac_online`.
- **Planning estimate (never confused with measurement):** `est_ppt_from_workers(w)`.
- **Inferred model state:** `P(M1)`, `P(M2)`, ensemble percentile credible intervals.

## 2. Bounded Ensemble Uncertainty

Replaced Exp. 1's local Gauss-Newton covariance (`tau2 = 400 ± 4288 s`) with bounded discrete parameter ensembles (`125` `M1` hypotheses, `256` `M2` hypotheses) updated via strided Bayesian log-likelihood (`stride=6`, `sigma_c=1.0°C` physical / `0.8°C` synthetic) with natural Occam marginal-likelihood weighting so `M2` can be rejected if unnecessary.

## 3. Synthetic Validation (`eval_synthetic.py`, `120 s` budget)

| Plant | `A_active` RMSE (std) | `B_fixed` RMSE (std) | `C_random` RMSE (std) | Model Discrimination |
| --- | --- | --- | --- | --- |
| `truth_1pole` | `0.607°C` (`0.072°C`) | **`0.490°C`** (`0.378°C`) | `0.510°C` (`0.509°C`) | All: `P(M1) = 1.000` (correctly rejected `M2`) |
| `truth_2pole` | `0.665°C` (`0.957°C`) | **`0.324°C`** (`0.736°C`) | `0.874°C` (`0.007°C`) | All: `P(M2) = 1.000` |
| `truth_misspec` | **`1.016°C`** (`0.057°C`) | `1.499°C` (`0.429°C`) | `1.212°C` (`0.401°C`) | All: `P(M2) ≥ 0.999` |

`A_active` beat `B_fixed` and `C_random` on the misspecified plant, while `B_fixed` edged out `A_active` on both matched plants.

## 4. Sequential Physical Trials on Forge (`run_exp2.py`)

Safety: independent `0.25 s` watchdog (`soft=68.0°C`, `hard=74.0°C`), AC/battery lock (`AC=0` unchanged), peak observed `Tctl = 48.00°C`, `aborted = False`, `fan1_max_rpm = 0`. All three policies initialized identically from historical Exp. 1 training data (`t < 60 s`) and evaluated against the **reserved independent physical validation stimulus** `val_4w_18s_r27s` (never used for fitting or selection).

| Policy | Stimuli Selected | Elapsed | Energy | Peak `Tctl` | `P(M1)` / `P(M2)` | Held-Out `VAL` RMSE | Pred. Std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`A_active`** | `rest_20s`, `pulse_2w_8s_r12s`, `pulse_2w_8s_r12s` | `60.0 s` | **`0.0574 Wh`** | `38.00°C` | `1.000` / `0.000` | **`5.445°C`** | `0.460°C` |
| **`B_fixed`** | `pulse_2w_8s_r12s`, `step_2w_20s_r15s` | `55.0 s` | `0.0803 Wh` | `45.75°C` | `0.780` / `0.220` | **`3.983°C`** | `0.134°C` |
| **`C_random`** | `rest_20s`, `hold_1w_30s_r10s` | `60.0 s` | `0.0980 Wh` | `46.00°C` | `0.723` / `0.277` | **`3.984°C`** | `0.101°C` |

## 5. Honest Verdict: **Negative Result on Real Hardware**

Active discriminative selection (`A_active`) **lost** to both the fixed ladder (`B_fixed`) and random selection (`C_random`) on real held-out prediction (`5.445°C` vs `3.983°C` / `3.984°C`, a **+1.46°C** disadvantage), while saving energy (`0.0574 Wh` vs `0.0803–0.0980 Wh`).

### Root Causes Identified in the Rationale Log (`data/soma_exp2_rationale.json`)
1. **Cost normalization created timid curiosity:** At step 0, `step_3w_25s_r15s` had **64% higher raw discriminative value** (`disc = 0.4490` vs `0.2732`), and at step 1 **79% higher** (`0.1651` vs `0.0923`) — yet dividing by `cost = 2.103` vs `0.861 / 0.961` pushed `A_active` to pick `rest_20s` and two short `pulse_2w_8s_r12s` stimuli (max `38.0°C`).
2. **Premature posterior collapse & overconfidence:** Because `rest_20s` dropped `P(M2)` to `0.0003`, the between-model term `P(M1)*P(M2)` vanished. On the hotter `48°C` validation stimulus, all three policies were **severely overconfident** (`std = 0.10–0.46°C` vs actual RMSE `3.98–5.45°C`), indicating discrete ensemble depletion (`tau2_span_s = 0.0` at end of run).
3. **Sequential chassis warming confound:** Starting `Tctl` drifted upward across runs (`34.62°C` → `35.25°C` → `37.75°C` → `39.25°C`) despite cooldowns — direct physical evidence of a **slow unmodeled chassis thermal state** that `M1` alone misses.

### Clear Next Steps (if Commission 003 proceeds)
- Replace discrete fixed-grid ensembles with continuous posterior sampling / tempered likelihood to prevent `tau2_span_s → 0` collapse and overconfident `std`.
- Remove aggressive linear cost division (or use a hard budget constraint instead of `disc / cost`) so the engine is not biased toward timid low-energy repeats.
- Randomize policy order or cool to a stricter ambient threshold (`<= 35.5°C`) to eliminate sequential chassis warming drift.

## Reproducible Commands
```bash
python3 eval_synthetic.py   # synthetic plant validation -> data/soma_exp2_synthetic.json
python3 run_exp2.py         # safe sequential physical trials -> data/soma_exp2_{raw.jsonl,rationale.json,results.json}
```
