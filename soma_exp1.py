#!/usr/bin/env python3
"""SOMA Experiment 1 — Safe thermal & power system identification harness.

Records idle baseline, applies two short bounded CPU stimuli with recovery windows,
samples all verified Forge sensors (never inferring spatial fields from point sensors),
and enforces conservative thermal limits + independent cancellation reusing
thermal_guard.py (via HIVE_DIR).

No GUI. No LLM inside the experimental loop.
"""
from __future__ import annotations

import atexit
import json
import math
import multiprocessing as mp
import os
import pathlib
import signal
import sys
import threading
import time
from typing import Optional

HIVE_DIR = pathlib.Path(os.environ.get("HIVE_DIR", str(pathlib.Path.home() / "hive")))
if str(HIVE_DIR) not in sys.path:
    sys.path.insert(0, str(HIVE_DIR))

import thermal_guard  # noqa: E402

SOFT_LIMIT_C = float(os.environ.get("SOMA_SOFT_C", "68.0"))
HARD_LIMIT_C = float(os.environ.get("SOMA_HARD_C", "74.0"))
SAMPLE_INTERVAL_S = 0.5
WATCHDOG_INTERVAL_S = 0.25
VALID_TEMP_MIN_C = 0.0
VALID_TEMP_MAX_C = 115.0

# Deterministic bounded schedule: (phase_name, duration_s, n_workers)
SCHEDULE = [
    ("baseline", 10.0, 0),
    ("stim1", 15.0, 2),
    ("rec1", 35.0, 0),
    ("stim2", 15.0, 4),
    ("rec2", 35.0, 0),
]


def _read_int(path: pathlib.Path) -> Optional[int]:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        return int(raw) if raw else None
    except (OSError, ValueError):
        return None


def _find_hwmon_by_name(name: str) -> Optional[pathlib.Path]:
    for d in sorted(pathlib.Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            if (d / "name").read_text(encoding="utf-8").strip() == name:
                return d
        except OSError:
            continue
    return None


def discover_sensors() -> dict:
    """Dynamically locate Forge's verified physical sensors and record audit."""
    cpu_temps = thermal_guard.find_cpu_temp_sensors()
    amdgpu = _find_hwmon_by_name("amdgpu")
    thinkpad = _find_hwmon_by_name("thinkpad")
    bat0 = _find_hwmon_by_name("BAT0")
    nvme = _find_hwmon_by_name("nvme")

    freq_paths = sorted(pathlib.Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"))
    rapl_path = pathlib.Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    rapl_readable = False
    try:
        rapl_path.read_text(encoding="utf-8")
        rapl_readable = True
    except OSError:
        rapl_readable = False

    return {
        "cpu_temp_paths": [str(p) for p in cpu_temps],
        "tctl_path": str(cpu_temps[0]) if cpu_temps else None,
        "thinkpad_cpu_path": str(thinkpad / "temp1_input") if thinkpad and (thinkpad / "temp1_input").exists() else None,
        "fan1_path": str(thinkpad / "fan1_input") if thinkpad and (thinkpad / "fan1_input").exists() else None,
        "fan2_path": str(thinkpad / "fan2_input") if thinkpad and (thinkpad / "fan2_input").exists() else None,
        "amdgpu_edge_path": str(amdgpu / "temp1_input") if amdgpu and (amdgpu / "temp1_input").exists() else None,
        "amdgpu_ppt_path": str(amdgpu / "power1_input") if amdgpu and (amdgpu / "power1_input").exists() else None,
        "bat_power_path": str(bat0 / "power1_input") if bat0 and (bat0 / "power1_input").exists() else None,
        "nvme_temp_path": str(nvme / "temp1_input") if nvme and (nvme / "temp1_input").exists() else None,
        "ac_online_path": "/sys/class/power_supply/AC/online",
        "freq_count": len(freq_paths),
        "freq_paths": [str(p) for p in freq_paths],
        "intel_rapl_readable": rapl_readable,
        "note_ignored_stubs": "thinkpad temp2..temp7 read 0.0 C, temp8 unreadable, acpitz temp2 constant 20.0 C",
    }


def _read_proc_stat() -> tuple[int, int]:
    try:
        line = pathlib.Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        nums = [int(x) for x in line.split()[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
        return idle, total
    except (OSError, IndexError, ValueError):
        return 0, 0


def read_snapshot(cfg: dict, prev_stat: tuple[int, int]) -> tuple[dict, tuple[int, int]]:
    tctl_raw = _read_int(pathlib.Path(cfg["tctl_path"])) if cfg["tctl_path"] else None
    tctl_c = (tctl_raw / 1000.0) if tctl_raw is not None else None

    tp_raw = _read_int(pathlib.Path(cfg["thinkpad_cpu_path"])) if cfg["thinkpad_cpu_path"] else None
    edge_raw = _read_int(pathlib.Path(cfg["amdgpu_edge_path"])) if cfg["amdgpu_edge_path"] else None
    ppt_raw = _read_int(pathlib.Path(cfg["amdgpu_ppt_path"])) if cfg["amdgpu_ppt_path"] else None
    bat_raw = _read_int(pathlib.Path(cfg["bat_power_path"])) if cfg["bat_power_path"] else None
    nvme_raw = _read_int(pathlib.Path(cfg["nvme_temp_path"])) if cfg["nvme_temp_path"] else None
    fan1 = _read_int(pathlib.Path(cfg["fan1_path"])) if cfg["fan1_path"] else None
    fan2 = _read_int(pathlib.Path(cfg["fan2_path"])) if cfg["fan2_path"] else None
    ac_online = _read_int(pathlib.Path(cfg["ac_online_path"]))

    freqs = []
    for p in cfg["freq_paths"]:
        v = _read_int(pathlib.Path(p))
        if v is not None:
            freqs.append(v / 1000.0)
    freq_avg_mhz = round(sum(freqs) / len(freqs), 1) if freqs else None

    cur_stat = _read_proc_stat()
    d_idle = cur_stat[0] - prev_stat[0]
    d_total = cur_stat[1] - prev_stat[1]
    cpu_util = round(1.0 - (d_idle / d_total), 4) if d_total > 0 else None

    snap = {
        "tctl_c": round(tctl_c, 3) if tctl_c is not None else None,
        "thinkpad_cpu_c": round(tp_raw / 1000.0, 1) if tp_raw is not None else None,
        "amdgpu_edge_c": round(edge_raw / 1000.0, 1) if edge_raw is not None else None,
        "ppt_w": round(ppt_raw / 1_000_000.0, 3) if ppt_raw is not None else None,
        "bat_w": round(bat_raw / 1_000_000.0, 3) if bat_raw is not None else None,
        "nvme_c": round(nvme_raw / 1000.0, 2) if nvme_raw is not None else None,
        "fan1_rpm": fan1,
        "fan2_rpm": fan2,
        "freq_avg_mhz": freq_avg_mhz,
        "cpu_util": cpu_util,
        "ac_online": ac_online,
    }
    return snap, cur_stat


def _cpu_burn_worker(stop_evt: mp.Event):
    """Deterministic floating-point / integer load loop until stop_evt is set."""
    x = 1.000123
    while not stop_evt.is_set():
        for _ in range(20000):
            x = math.sin(x) * math.cos(x) + 1.000123


class WorkerPool:
    def __init__(self):
        self.stop_evt = mp.Event()
        self.procs: list[mp.Process] = []

    def set_workers(self, n: int):
        while len(self.procs) > n:
            p = self.procs.pop()
            if p.is_alive():
                p.terminate()
                p.join(timeout=0.5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=0.5)
        if len(self.procs) < n:
            if len(self.procs) == 0:
                self.stop_evt.clear()
            while len(self.procs) < n:
                p = mp.Process(target=_cpu_burn_worker, args=(self.stop_evt,), daemon=True)
                p.start()
                self.procs.append(p)

    def emergency_stop(self):
        self.stop_evt.set()
        for p in list(self.procs):
            try:
                if p.is_alive():
                    p.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + 0.5
        for p in list(self.procs):
            try:
                p.join(timeout=max(0.05, deadline - time.monotonic()))
                if p.is_alive():
                    p.kill()
                    p.join(timeout=0.2)
            except OSError:
                pass
        self.procs.clear()


def _valid_temp(t: Optional[float]) -> bool:
    return t is not None and VALID_TEMP_MIN_C <= t <= VALID_TEMP_MAX_C


def main() -> int:
    out_dir = pathlib.Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "soma_exp1_raw.jsonl"
    meta_path = out_dir / "soma_exp1_meta.json"

    cfg = discover_sensors()
    if not cfg["tctl_path"]:
        print("ABORT: No primary CPU temperature sensor (k10temp) found.", file=sys.stderr)
        return 2

    sensors = thermal_guard.find_cpu_temp_sensors()
    t_init = thermal_guard.read_cpu_temp_c(sensors)
    if not _valid_temp(t_init):
        print(f"ABORT: Initial temperature reading invalid: {t_init}", file=sys.stderr)
        return 2
    if t_init >= SOFT_LIMIT_C:
        print(f"ABORT: Initial temperature {t_init} C >= soft limit {SOFT_LIMIT_C} C.", file=sys.stderr)
        return 2

    pool = WorkerPool()
    atexit.register(pool.emergency_stop)

    abort_flag = threading.Event()
    abort_reason: list[str] = []

    def _on_signal(signum, _frame):
        abort_reason.append(f"signal_{signum}")
        abort_flag.set()
        pool.emergency_stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    # Independent watchdog thread
    wd_stop = threading.Event()
    max_wd_temp = [t_init]

    def _watchdog():
        while not wd_stop.is_set():
            tc = thermal_guard.read_cpu_temp_c(sensors)
            if not _valid_temp(tc):
                abort_reason.append(f"invalid_sensor_reading:{tc}")
                abort_flag.set()
                pool.emergency_stop()
                return
            if tc > max_wd_temp[0]:
                max_wd_temp[0] = tc
            if tc >= HARD_LIMIT_C:
                abort_reason.append(f"hard_limit_exceeded:{tc}")
                abort_flag.set()
                pool.emergency_stop()
                return
            if tc >= SOFT_LIMIT_C:
                abort_reason.append(f"soft_limit_exceeded:{tc}")
                abort_flag.set()
                pool.emergency_stop()
                return
            wd_stop.wait(WATCHDOG_INTERVAL_S)

    wd_thread = threading.Thread(target=_watchdog, daemon=True)
    wd_thread.start()

    print(f"SOMA Exp 1 starting | tctl_init={t_init:.2f} C | soft={SOFT_LIMIT_C} C | hard={HARD_LIMIT_C} C | total={sum(d for _, d, _ in SCHEDULE):.0f} s")

    t0 = time.monotonic()
    prev_stat = _read_proc_stat()
    samples_written = 0
    phase_idx = 0
    phase_start = t0

    try:
        with open(raw_path, "w", encoding="utf-8") as fout:
            cur_phase, cur_dur, cur_workers = SCHEDULE[0]
            pool.set_workers(cur_workers)
            print(f"  phase={cur_phase:<8} workers={cur_workers} dur={cur_dur:.0f}s")

            next_tick = t0
            while not abort_flag.is_set():
                now = time.monotonic()
                elapsed = now - t0
                if now - phase_start >= cur_dur:
                    phase_idx += 1
                    if phase_idx >= len(SCHEDULE):
                        break
                    cur_phase, cur_dur, cur_workers = SCHEDULE[phase_idx]
                    phase_start = now
                    pool.set_workers(cur_workers)
                    print(f"  phase={cur_phase:<8} workers={cur_workers} dur={cur_dur:.0f}s  (t={elapsed:.1f}s)")

                snap, prev_stat = read_snapshot(cfg, prev_stat)
                if not _valid_temp(snap["tctl_c"]):
                    abort_reason.append(f"main_invalid_tctl:{snap['tctl_c']}")
                    abort_flag.set()
                    pool.emergency_stop()
                    break

                rec = {
                    "t_s": round(elapsed, 3),
                    "phase": cur_phase,
                    "n_workers": cur_workers,
                    **snap,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                samples_written += 1

                next_tick += SAMPLE_INTERVAL_S
                wait_s = next_tick - time.monotonic()
                if wait_s > 0:
                    abort_flag.wait(wait_s)
    finally:
        wd_stop.set()
        pool.emergency_stop()
        wd_thread.join(timeout=1.0)

    aborted = bool(abort_reason)
    meta = {
        "experiment": "soma_exp1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "soft_limit_c": SOFT_LIMIT_C,
        "hard_limit_c": HARD_LIMIT_C,
        "sample_interval_s": SAMPLE_INTERVAL_S,
        "watchdog_interval_s": WATCHDOG_INTERVAL_S,
        "schedule": [{"phase": p, "duration_s": d, "n_workers": w} for p, d, w in SCHEDULE],
        "tctl_init_c": t_init,
        "tctl_max_watchdog_c": round(max_wd_temp[0], 3),
        "samples_written": samples_written,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "sensor_audit": cfg,
        "raw_file": str(raw_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SOMA Exp 1 done | samples={samples_written} | max_tctl={max_wd_temp[0]:.2f} C | aborted={aborted} {abort_reason}")
    return 1 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
