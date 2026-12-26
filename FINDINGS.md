# SOMA — Experiment 1 Findings

*The machine discovers its own body.*  
**Date:** `2026-12-26` · **Host:** Forge (`AMD Ryzen 5 7535U with Radeon Graphics`, 6C/12T, on battery `AC=0`)

## 1. Sensor Audit (Verified on Forge)

| Sensor | Interface | Resolution / Reading | Status for Identification |
| --- | --- | --- | --- |
| `k10temp` `Tctl` | `hwmon6/temp1_input` | m°C (`32.5–42.75°C`) | **Primary temperature** (discovered dynamically via `hive/thermal_guard.py`) |
| `amdgpu` `PPT` | `hwmon5/power1_input` | µW (`4.42–11.92 W`) | **Primary measured power** (readable without root!) |
| `BAT0` `power1_input` | `hwmon2/power1_input` | µW (~`8.86 W` idle) | Auxiliary total system discharge power |
| `amdgpu` `edge` | `hwmon5/temp1_input` | °C (`30–31°C` idle) | Auxiliary iGPU edge temperature |
| `thinkpad` `CPU` | `hwmon4/temp1_input` | 1°C integer | Coarse cross-check only |
| `thinkpad` `fan1`/`fan2` | `hwmon4/fan*_input` | RPM (`0` throughout) | Genuine, inactive below passive threshold |
| `nvme` `Composite` | `hwmon3/temp1_input` | m°C (`23.85°C` idle) | Auxiliary drive sensor |
| `cpufreq` / `/proc/stat` | sysfs / procfs | MHz / utilization | Recorded; not used as power proxy |
| `intel-rapl:0/energy_uj` | `powercap` | `0400 root:root` | **Permission denied** (not readable unprivileged) |
| `thinkpad` `temp2..temp8`, `acpitz temp2` | sysfs | `0.0°C` / unreadable / constant `20.0°C` | **Ignored** (stub/unconnected) |

Point sensors are never extrapolated into spatial temperature fields.

## 2. Safe Experiment Protocol & Run Summary

Reusing `thermal_guard.find_cpu_temp_sensors` / `read_cpu_temp_c` with conservative limits (`soft_c=68.0°C`, `hard_c=74.0°C`), an independent `0.25 s` watchdog thread, and immediate abort on any invalid/missing temperature reading:

- Schedule (`110.5 s`, `222` samples @ `0.5 s`):
  `baseline` (10 s, 0 workers) → `stim1` (15 s, 2 workers) → `rec1` (35 s, 0 workers) → `stim2` (15 s, 4 workers) → `rec2` (35 s, 0 workers).
- Observed range: idle baseline `35.38°C` / `4.42 W` PPT → peak **`42.75°C`** / **`11.92 W`** PPT.
- `fan1_max_rpm = 0`, `fan2_max_rpm = 0` (**passive thermal regime**).
- `aborted = False` (25.25°C below soft limit).

## 3. Competing Models (Trained on `t < 60 s`, Evaluated on Held-Out `stim2 + rec2`)

| Model | Input | Train RMSE | Train AIC | Held-Out `stim2+rec2` RMSE | Held-Out `R²` | `rec2` Rollout RMSE | `rec2` From-Peak RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `M0_const` | none | `2.403°C` | `214.2` | `2.791°C` | `-0.1806` | `2.167°C` | `2.167°C` |
| `M1_rc1_ppt` | measured `PPT` | `1.169°C` | **`43.8`** | `2.007°C` | `0.3895` | **`1.564°C`** | **`1.112°C`** |
| `M1w_rc1_workers` | `n_workers` only | **`0.835°C`** | `-37.7` | `3.091°C` | **`-0.4488`** | `2.449°C` | `0.784°C` |
| `M2_rc2_ppt` | measured `PPT` | `1.165°C` | `47.0` | **`1.778°C`** | **`0.5206`** | `1.611°C` | `2.270°C` |

### Fitted Parameters & Gauss-Newton Std. Errors
- **`M1_rc1_ppt`:** `T_amb = 25.58 ± 0.87°C`, `R_th = 2.20 ± 0.18°C/W`, `tau = 5.79 ± 0.69 s` (well-identified).
- **`M1w_rc1_workers`:** `T_amb = 32.89 ± 0.23°C`, `R_w = 4.70 ± 0.29°C/worker`, `tau = 9.86 ± 0.88 s`.
- **`M2_rc2_ppt`:** `T_amb = 16.86 ± 4.50°C`, `R1 = 2.06 ± 0.44°C/W`, `tau1 = 5.64 ± 1.61 s`, **`R2 = 0.86 ± 10.81°C/W`, `tau2 = 400.0 ± 4288.3 s`** (slow pole unidentifiable — hit upper bound!).

## 4. Key Scientific Takeaways

1. **Success criterion met:** Using only measured `PPT` and `Tctl`, the machine acquired a simple 1st-order thermal model (`M1_rc1_ppt`) that cuts held-out `rec2` recovery error to **`1.11°C` (`R² = 0.734`)** from peak and strongly beats the constant baseline (`R² = 0.390` vs `-0.181` on full `stim2 + rec2`).
2. **Measured power beats workload intensity out-of-sample:** `M1w_rc1_workers` achieved a *lower* training RMSE (`0.835°C`) by memorizing the 2-worker response, then **failed catastrophically** when extrapolating to 4 workers (`HO_R² = -0.449`, RMSE `3.091°C`) because package power scales sublinearly with worker count.
3. **Why experimental curiosity is justified next:** The 15 s pulse excited the fast die pole (`tau1 ≈ 5.7 s`) cleanly, but left the slow chassis/heatsink pole (`tau2`) **completely unidentifiable** (`400 ± 4288 s`). Next commission: select stimuli (e.g., longer sustained steps or modulated pulses) specifically to minimize parameter uncertainty and discriminate `M1` vs `M2`.

## Reproducible Commands
```bash
python3 soma_exp1.py   # safe bounded run (~110 s) -> data/soma_exp1_raw.jsonl, data/soma_exp1_meta.json
python3 fit_models.py  # deterministic fit & held-out evaluation -> data/soma_exp1_models.json
```
