# SOMA

*The machine discovers its own body.*

**Strange Instruments — `v0.1.0-alpha.1` (Commissions 001–003)**

An experimental, zero-dependency, headless thermal system-identification and calibrated curiosity harness for Linux. No GUI, no LLM inside the experimental loop, no additional sensor modalities. Reuses `/home/brack/hive/thermal_guard.py` for dynamic CPU temperature discovery and conservative thermal safety limits (`soft=68.0°C`, `hard=74.0°C`, independent `0.25 s` watchdog).

## Key Results (Honest Summary)
- **Commission 001:** Acquired a 1st-order `PPT`-driven thermal model on Forge (`M1_rc1_ppt`, held-out recovery RMSE `1.11°C`, `R²=0.734`) that generalized across load levels while a workers-only model collapsed (`HO_R²=-0.449`). The slow pole (`tau2`) remained unidentifiable from a 15 s pulse (`400 ± 4288 s`).
- **Commission 002 (negative result):** Cost-normalized active selection (`disc / cost`) became timid, collapsed `tau2_span` to `0.0 s`, and **lost** to fixed and random policies on real held-out validation (`5.445°C` vs `3.983°C` / `3.984°C`).
- **Commission 003 (`v0.1.0-alpha.1`):** Tempered posteriors, explicit model discrepancy, and budget-constrained selection eliminated catastrophic overconfidence (`NLL 77.55 → 2.13`, `cov90 0.01 → 0.98`) and beat random (`4.041°C`) and original active (`2.969°C`) — while a well-designed fixed ladder still edged out active selection (`1.541°C` vs `1.938°C`, `0.0833` vs `0.1041 Wh`). Epistemic surprise flagged `structural_failure` on real hardware, indicating unmodeled physical dynamics beyond linear passive 1–2 pole RC models.

## Run
```bash
python3 soma_exp1.py          # Commission 001: bounded stimulus run (~110 s)
python3 fit_models.py         # Commission 001: M0/M1/M1w/M2 fits & held-out eval
python3 eval_synthetic.py     # Commission 002: synthetic policy test
python3 run_exp2.py           # Commission 002: physical trials (preserved negative result)
python3 eval_synthetic_v3.py  # Commission 003: synthetic calibration (NLL, cov90)
python3 run_exp3.py           # Commission 003: stability-gated 4-policy physical trials
```

## Documentation
- [`FINDINGS.md`](FINDINGS.md) — Commission 001 (sensor audit & `M1` vs `M2` identifiability).
- [`FINDINGS_002.md`](FINDINGS_002.md) — Commission 002 (negative result & root causes).
- [`FINDINGS_003.md`](FINDINGS_003.md) — Commission 003 (calibrated posterior, epistemic surprise, final comparison).

## License
MIT — see [`LICENSE`](LICENSE).
