# SOMA

*The machine discovers its own body.*

**Strange Instruments — Commission 001 (Experiment 1)**

A minimal, zero-dependency, headless thermal system-identification harness for Linux. No GUI, no LLM inside the experimental loop. Reuses `/home/brack/hive/thermal_guard.py` for dynamic CPU temperature sensor discovery and conservative thermal safety limits.

## Run

```bash
python3 soma_exp1.py   # safe bounded stimulus run (~110 s)
python3 fit_models.py  # fit M0/M1/M1w/M2 on t<60s and predict held-out stim2+rec2
```

See [`FINDINGS.md`](FINDINGS.md) for sensor audit, safety limits, fitted parameters with uncertainties, and held-out prediction results.
