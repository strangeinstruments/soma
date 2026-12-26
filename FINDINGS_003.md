# SOMA — Commission 003 Findings: The Courage to Be Wrong

**Release:** `v0.1.0-alpha.1` (experimental, local tag) · **Config hash:** `FROZEN_V3` in `soma_v3.py`  
**Host:** Forge (`AMD Ryzen 5 7535U`, `AC=0` locked throughout, passive regime)  
**Historical preservation:** Exp. 1 (`data/soma_exp1_*`) and Exp. 2 (`data/soma_exp2_*`, `curiosity_engine.py`) left completely untouched.

---

## 1. What Was Repaired

1. **Repeatable stability-gated starting conditions (`run_exp3.py`):** Every policy and the validation stimulus required `Tctl <= 41.0°C` and `max - min <= 1.2°C` across a `10 s` window. All **5/5** gates achieved `stable=True` (`10.1 s` each, spread `0.38–1.12°C`). Cooldown elapsed time and energy (`0.0083–0.0106 Wh`) were logged separately and included in total cost.
2. **Counterbalanced policy order:** Executed `D_random → B_active_v3 → C_fixed → A_active_orig` (single battery block).
3. **Budget-constrained information maximization (`B_active_v3`):** Replaced Exp. 2's timid `disc / cost` ratio with raw expected information maximization subject to hard time (`60 s`), energy (`0.20 Wh`), peak thermal (`62.0°C`), and minimum-excitation constraints.
4. **Tempered posterior + model discrepancy + adaptive resampling:** `sigma_obs=0.50°C`, `sigma_disc=1.60°C`, `beta=0.25`, `stride=8`, `ess_floor=14.0` — preventing discrete collapse to `tau2_span=0.0 s`.
5. **Epistemic surprise:** Pre-update residual check distinguishes `measurement_fault`, `parameter_uncertainty`, and `structural_failure` (`>= 25%` of samples outside `±2.0 * pred_std`).

## 2. Synthetic Calibration (`eval_synthetic_v3.py`, 3 seeds × 3 plants)

| Plant | `A_active_orig` (untempered) | `B_active_v3` | `C_fixed` | `D_random` |
| --- | --- | --- | --- | --- |
| `truth_1pole` | RMSE `0.551°C`, NLL `2.26`, cov90 **`0.52`** | RMSE `0.747°C`, NLL **`1.91`**, cov90 **`1.00`** | RMSE `0.747°C`, NLL **`1.91`**, cov90 **`1.00`** | RMSE `0.847°C`, NLL **`1.90`**, cov90 **`1.00`** |
| `truth_2pole` | RMSE `1.283°C`, NLL **`5.99`**, cov90 **`0.47`** | RMSE `1.475°C`, NLL **`2.11`**, cov90 **`1.00`** | RMSE `1.475°C`, NLL **`2.11`**, cov90 **`1.00`** | RMSE `1.299°C`, NLL **`2.02`**, cov90 **`1.00`** |
| `truth_misspec` | RMSE `0.645°C`, NLL **`4.55`**, cov90 **`0.68`** | RMSE `0.407°C`, NLL **`1.76`**, cov90 **`1.00`** | RMSE `0.253°C`, NLL **`1.74`**, cov90 **`1.00`** | RMSE `0.620°C`, NLL **`1.79`**, cov90 **`1.00`** |

## 3. Physical Trials on Forge (`run_exp3.py`)

Safety: `AC=0` unchanged, `max_tctl = 51.00°C` (17°C below `68.0°C` soft limit), `aborted = False`. All 4 policies evaluated on the reserved independent validation stimulus `val_4w_18s_r27s` (`start=40.62°C`, `stable=True`):

| Policy (order) | Start `Tctl` (spread) | Stimuli | Total Time / Energy (incl. cooldown) | RMSE | NLL (lower=better) | `cov90` | Pred `std` | `P(M2)` | `tau2` span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`C_fixed`** (3rd) | `40.00°C` (`1.12°C`) | `step_2w_20s_r15s`, `rest_20s` | `65.1 s` / `0.0833 Wh` | **`1.541°C`** | **`2.02`** | **`1.00`** | `2.43°C` | `0.558` | `181.0 s` |
| **`B_active_v3`** (2nd) | `37.75°C` (`0.75°C`) | `step_3w_25s_r15s`, `pulse_2w_8s_r12s` | `70.1 s` / `0.1041 Wh` | `1.938°C` | `2.13` | `0.98` | `2.24°C` | `0.437` | `109.4 s` |
| **`A_active_orig`** (4th) | `39.38°C` (`0.38°C`) | `step_3w_25s_r15s`, `rest_20s` | `70.1 s` / `0.1047 Wh` | `2.969°C` | **`77.55`** | **`0.01`** | `0.25°C` | `0.000` | `0.0 s` |
| **`D_random`** (1st) | `38.50°C` (`0.62°C`) | `rest_20s`, `double_2w_6s_g6s_r12s` | `60.1 s` / `0.0608 Wh` | `4.041°C` | `3.41` | `0.32` | `2.21°C` | `0.038` | `69.1 s` |

## 4. Honest Synthesis (Experiments 001–003)

1. **Calibration & proper scoring decisively fixed overconfidence:** `A_active_orig` suffered catastrophic overconfidence (`NLL = 77.55`, **`cov90 = 0.01`**, `tau2_span = 0.0 s`), whereas `B_active_v3` achieved **`NLL = 2.13`, `cov90 = 0.98`, `tau2_span = 109.4 s`**.
2. **Budget-constrained curiosity fixed Exp. 2's timidity:** `B_active_v3` chose `step_3w_25s_r15s` (peak `51.0°C`) instead of repeating cheap low-power pulses, cutting held-out RMSE from `5.445°C` (Exp. 2) to **`1.938°C`** and clearly beating `D_random` (`4.041°C`) and `A_active_orig` (`2.969°C`).
3. **Active selection did NOT beat a well-designed fixed ladder:** `C_fixed` edged out `B_active_v3` on RMSE (`1.541°C` vs `1.938°C`), NLL (`2.02` vs `2.13`), and energy (`0.0833` vs `0.1041 Wh`).
4. **Epistemic surprise worked as intended:** every calibrated policy flagged `structural_failure` on real segments, honestly reporting that a passive 2-pole linear RC family driven by `amdgpu PPT` leaves real physical dynamics unexplained (likely slow chassis thermal memory, background drift, or SMU `PPT` power lag).
5. **Prominent negative finding retained:** See [`FINDINGS_002.md`](FINDINGS_002.md) for the full Exp. 2 failure (`A_active` `5.445°C` vs `B_fixed` `3.983°C`).

## Reproducible Commands
```bash
python3 eval_synthetic_v3.py   # synthetic calibration -> data/soma_exp3_synthetic.json
python3 run_exp3.py            # stability-gated physical trials -> data/soma_exp3_{raw.jsonl,results.json}
```
