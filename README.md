# SOMA

*The machine discovers its own body.*

**Strange Instruments — Commissions 001–002**

A minimal, zero-dependency, headless thermal system-identification and experimental-curiosity harness for Linux. No GUI, no LLM inside the experimental loop. Reuses `/home/brack/hive/thermal_guard.py` for dynamic CPU temperature sensor discovery and conservative thermal safety limits.

## Run

```bash
python3 soma_exp1.py       # Commission 001: safe bounded stimulus run (~110 s)
python3 fit_models.py      # Commission 001: fit M0/M1/M1w/M2 & held-out prediction
python3 eval_synthetic.py  # Commission 002: synthetic policy validation (1-pole, 2-pole, misspec)
python3 run_exp2.py        # Commission 002: sequential physical curiosity trials + validation
```

- [`FINDINGS.md`](FINDINGS.md) — Commission 001 (sensor audit, safety limits, `M1` vs `M2` identifiability).
- [`FINDINGS_002.md`](FINDINGS_002.md) — Commission 002 (AMD `PPT` probe, bounded ensembles, active vs fixed vs random negative result on Forge).
