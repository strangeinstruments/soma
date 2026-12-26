# SOMA — Recursive Optimisation Report (`v0.1.0-alpha.2`)

Branch: `opt/recursive-perf` (merged into `master`).  
Original experimental revision preserved at tag **`v0.1.0-alpha.1`** (`74d4855`).

## 1. Computational Speedup vs. Physical Experiment Duration

> **Important distinction:** Physical experiment durations on Forge (`~110 s` for Exp. 1, `~4.2 min` for Exp. 2, `~5.4 min` for Exp. 3) are **governed by real thermal heating and cooling dynamics**, not CPU compute time. The speedups below apply strictly to **Bayesian ensemble inference, active stimulus scoring, and synthetic calibration** (`soma_v3.py`).

## 2. Interleaved Benchmark Results (`bench_soma_v3.py`, 3 synthetic plants × active selection + validation)

Run on clean clones with `regression_ok: true` and `diffs: []` across every run:

| Configuration | Round 1 Wall | Round 2 Wall | Mean Wall | Mean CPU | Peak RSS | Speedup vs. Baseline |
| --- | --- | --- | --- | --- | --- | --- |
| **Baseline (`74d4855`)** | `15,014.52 ms` | `15,018.50 ms` | **`15,016.51 ms`** | `14,943.44 ms` | `20.9 MiB` | `1.0×` |
| **Pure-Python fallback** (`PATH=/nonexistent`, no compiler, no `.so`) | `11,420.89 ms` | — | **`11,420.89 ms`** | `11,365.75 ms` | `21.7 MiB` | **`1.31×` (`-23.9%`)** |
| **Optional C kernel** (`cc -O3 -Wall -Wextra -shared -fPIC`, strict IEEE-754) | `396.56 ms` | `387.86 ms` | **`392.21 ms`** | `390.05 ms` | `22.0 MiB` | **`38.3×` (`-97.4%`)** |

*Note: Earlier standalone single-run baseline during initial profiling measured `18,488.84 ms` → `801.78 ms` (`23.1×`) under lower battery boost clock. The interleaved numbers above control for CPU scaling.*

## 3. Changes Retained & Rejected

- **Rejected:** Monolithic inlined pure-Python loop rewrite — **regressed to `30,398.38 ms`** vs `18,488.84 ms` baseline (reverted immediately after benchmarking).
- **Retained (Iter 1 — `5465acc`):** `_sim_m1_fast` / `_sim_m2_fast` (precomputed `dt` constants, removed `math.ceil`/`max` churn) + admissible-first pruning in `BudgetCuriosityEngine.select()`.
- **Retained (Iter 2 — `8cbf1d3` & `1d7cbc2`):** Optional ~140-line strict IEEE-754 C kernel (`_soma_kernel.c`, compiled without `-ffast-math` via `make kernel`), ABI version check (`soma_kernel_abi_version() == 1`), NULL/bounds/positive-`tau` guards, cached packed `c_double` parameter buffers, single-pass moment + strided-SSE accumulation, and automatic pure-Python fallback.

## 4. Safety, Regressions & Build Verification

- Clean checkout builds `lib_soma_kernel.so` from source with **zero warnings** (`cc -O3 -Wall -Wextra -shared -fPIC -o lib_soma_kernel.so _soma_kernel.c -lm`).
- `lib_soma_kernel.so` is gitignored so no prebuilt binaries enter the repository.
- Pure-Python fallback verified with `PATH=/nonexistent` (no compiler, no `.so`).
- All `FROZEN_V3` thresholds, independent watchdog (`soft=68.0°C`, `hard=74.0°C`), and `AC` lock remain unchanged.
