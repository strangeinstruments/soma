# SOMA

*The machine discovers its own body.*

**Strange Instruments — `v0.1.0-alpha.2`** (original experimental revision preserved at tag `v0.1.0-alpha.1`)

An experimental, zero-dependency, headless thermal system-identification and calibrated curiosity harness for Linux. Reuses `thermal_guard.py` (when available via `HIVE_DIR`) for dynamic CPU temperature discovery and conservative thermal safety limits (`soft=68.0°C`, `hard=74.0°C`, independent `0.25 s` watchdog).

## Implemented vs. Proposed
- **Implemented:** Read-only sensor probe (`soma.py examine`), experiment reports (`soma.py report`), side-by-side comparison (`soma.py compare`), Exp. 1–3 harnesses, bounded/tempered Bayesian ensembles, epistemic surprise detection, optional `-O3` C kernel (`make kernel`) with automatic pure-Python fallback.
- **Not implemented (proposals only):** GUI/dashboard, active-cooling (fan) regime identification, LLM-driven hypothesis generation.

## Key Results (Honest Summary)
- **Commission 001 (`FINDINGS.md`):** Acquired a 1st-order `PPT`-driven model on Forge (`M1_rc1_ppt`, held-out recovery RMSE `1.11°C`, `R²=0.734`) that beat a workers-only model (`HO_R²=-0.449`). The slow pole (`tau2`) remained unidentifiable (`400 ± 4288 s`).
- **Commission 002 (`FINDINGS_002.md`, negative result):** Cost-normalized active selection (`disc / cost`) became timid, collapsed `tau2_span` to `0.0 s`, and **lost** to fixed and random policies (`5.445°C` vs `3.983°C` / `3.984°C`).
- **Commission 003 (`FINDINGS_003.md`):** Tempered posteriors, explicit model discrepancy, and budget-constrained selection fixed catastrophic overconfidence (`NLL 77.55 → 2.13`, `cov90 0.01 → 0.98`) and beat random (`4.041°C`) and original active (`2.969°C`) — while a well-designed fixed ladder still edged out active selection (`1.541°C` vs `1.938°C`, `0.0833` vs `0.1041 Wh`). Epistemic surprise flagged `structural_failure` on real hardware.
- **Optimisation (`OPTIMISATION.md`):** Optional strict IEEE-754 C kernel speeds up Bayesian computation by **38.3×** in interleaved benchmarks (`15.02 s → 0.39 s`, exact match). Physical experiment durations remain governed by real thermal dynamics.

## Optional Native Kernel Build
Pure Python works out of the box. For ~38× faster Bayesian inference/sweeps:
```bash
make kernel   # builds lib_soma_kernel.so with -O3 -Wall -Wextra -shared -fPIC (no -ffast-math)
```

## Run
```bash
python3 soma.py examine        # read-only live sensor probe (no thermal load)
python3 soma.py report exp3    # summarize Exp. 1, 2, or 3 results
python3 soma.py compare        # side-by-side Exp. 2 vs Exp. 3 validation table
python3 bench_soma_v3.py bench # reproducible compute benchmark & regression check
python3 eval_synthetic_v3.py   # synthetic calibration (RMSE, NLL, cov90)
```

## Documentation
- [`FINDINGS.md`](FINDINGS.md) — Commission 001 (sensor audit & `M1` vs `M2` identifiability).
- [`FINDINGS_002.md`](FINDINGS_002.md) — Commission 002 (preserved negative result & root causes).
- [`FINDINGS_003.md`](FINDINGS_003.md) — Commission 003 (calibrated posterior, epistemic surprise, comparison).
- [`OPTIMISATION.md`](OPTIMISATION.md) — interleaved benchmarks, rejected attempts, safety & ABI audit.

## License
MIT — see [`LICENSE`](LICENSE).
