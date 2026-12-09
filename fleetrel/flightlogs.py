"""Health screening on REAL flight logs (public PX4 Flight Review uploads).

Field returns start as symptoms in flight: vibration, a sagging battery, poor GPS,
one motor working harder than the rest. This module reads real PX4 ULog files,
computes a health indicator for each of those per flight, and flags flights that
stand out from the rest of the sample.

Why benchmark against the fleet instead of fixed limits?
PX4's documentation gives few hard numbers (e.g. vibration "peak-to-peak of more
than 2-3 m/s/s" is strong; GPS should use "around 12 or higher" satellites).
Rather than invent limits, each metric is compared with the distribution across
all screened flights using a modified z-score (median and MAD, which a few bad
flights can't drag around). A flight is flagged when it's an outlier in the
"bad" direction: |z| > 3.5 (Iglewicz & Hoaglin's standard cut-off).

Privacy: only the log ID, date, hardware/firmware and computed metrics are kept.
No GPS positions, descriptions or vehicle identifiers are stored.
"""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

INDEX_URL = "https://logs.px4.io/dbinfo"
REVIEW_URL = "https://review.px4.io/plot_app?log={}"
TOPICS = ["vehicle_status", "vehicle_imu_status", "battery_status", "sensor_gps",
          "vehicle_gps_position", "actuator_motors"]
OUTLIER_Z = 3.5

# metric: (label, unit, bad direction, parts the symptom points to)
METRICS = {
    "vibration_p95": ("Accel vibration (p95)", "m/s²", "high", "Propellers, motor mounts, IMU isolation"),
    "cell_v_min": ("Lowest cell voltage", "V", "low", "Battery pack"),
    "cell_delta_max": ("Max cell imbalance", "V", "high", "Battery pack"),
    "pack_resistance_mohm": ("Pack internal resistance", "mΩ", "high", "Battery pack (aging)"),
    "gps_sats_min": ("Min GPS satellites", "", "low", "GNSS receiver / antenna"),
    "gps_eph_p95": ("GPS horizontal error (p95)", "m", "high", "GNSS receiver / antenna"),
    "motor_imbalance": ("Motor output imbalance", "", "high", "Motor, ESC, propeller, or CG"),
}

# Plausibility limits. Real logs come from real (sometimes misconfigured) setups: a battery
# with its cell count left at 1, an uncalibrated current sensor, a GPS that reports 0 error.
# Values outside these ranges are physically implausible, so they're dropped and the reason
# is recorded instead of letting them distort the benchmark.
PLAUSIBLE = {
    "cell_v_min": (2.5, 4.5, "cell count not configured"),
    "pack_resistance_mohm": (2.0, 500.0, "current sensor not calibrated"),
    "gps_eph_p95": (0.01, 100.0, "GPS accuracy not reported"),
}

MANIFEST_COLS = ["log_id", "log_date", "sys_hw", "ver_sw_release", "mav_type", "airframe_name", "duration_s"]


# ---------- selecting and downloading ----------

def select_logs(index_path: str | Path, n: int = 30, seed: int = 7, since: str = "2025-01-01") -> pd.DataFrame:
    """Random sample of real (non-simulator) multirotor flights of 5-60 minutes."""
    with open(index_path, encoding="utf-8") as f:
        db = json.load(f)
    pool = [d for d in db
            if d.get("mav_type") in ("Quadrotor", "Hexarotor")
            and "SITL" not in (d.get("sys_hw") or "")
            and 300 <= (d.get("duration_s") or 0) <= 3600
            and (d.get("log_date") or "") >= since]
    picked = random.Random(seed).sample(pool, min(n * 2, len(pool)))  # extra in case some logs are unusable
    return pd.DataFrame(picked)[MANIFEST_COLS]


def download_log(log_id: str, cache_dir: str | Path) -> Path:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{log_id}.ulg"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(f"https://cdn.logs.px4.io/{log_id}.ulg", tmp)
        tmp.rename(path)
    return path


# ---------- per-flight health metrics ----------

def _armed_mask(ulog, ts: np.ndarray) -> np.ndarray:
    """True for samples taken while the vehicle was armed (i.e. flying or about to)."""
    try:
        vs = ulog.get_dataset("vehicle_status").data
    except (KeyError, IndexError, ValueError):
        return np.ones_like(ts, dtype=bool)
    idx = np.searchsorted(vs["timestamp"], ts, side="right") - 1
    armed = vs["arming_state"][np.clip(idx, 0, None)] == 2
    return armed & (idx >= 0)


def _datasets(ulog, name):
    return [d for d in ulog.data_list if d.name == name]


def screen_log(path: str | Path) -> dict:
    """Compute health metrics for one ULog file. Missing topics give NaN, not an error."""
    from pyulog import ULog  # imported here so the rest of the toolkit doesn't need pyulog

    u = ULog(str(path), TOPICS)
    m = {k: np.nan for k in METRICS}
    armed_s = 0.0

    # Vibration: worst IMU, 95th percentile while armed
    vib = []
    for d in _datasets(u, "vehicle_imu_status"):
        t = d.data["timestamp"]
        a = _armed_mask(u, t)
        if a.any():
            vib.append(np.percentile(d.data["accel_vibration_metric"][a], 95))
            armed_s = max(armed_s, (t[a][-1] - t[a][0]) / 1e6)
    if vib:
        m["vibration_p95"] = float(max(vib))

    # Battery: per-cell minimum, cell imbalance, and internal resistance from voltage vs current
    for d in _datasets(u, "battery_status")[:1]:
        x = d.data
        a = _armed_mask(u, x["timestamp"]) & (x["voltage_v"] > 1)
        cells = int(np.median(x["cell_count"][a])) if a.any() and "cell_count" in x else 0
        if a.sum() > 20 and cells > 0:
            v, i = x["voltage_v"][a], x["current_a"][a]
            m["cell_v_min"] = float(np.percentile(v, 1) / cells)  # 1st percentile ignores single glitches
            if "max_cell_voltage_delta" in x and np.nanmax(x["max_cell_voltage_delta"][a]) > 0:
                m["cell_delta_max"] = float(np.nanmax(x["max_cell_voltage_delta"][a]))
            # Ohm's law: voltage drops by I*R under load. Fit over short windows so the slow
            # discharge trend doesn't get mixed into the slope.
            m["pack_resistance_mohm"] = _internal_resistance(v, i)

    # GPS quality while armed
    for name in ("sensor_gps", "vehicle_gps_position"):
        ds = _datasets(u, name)
        if ds:
            x = ds[0].data
            a = _armed_mask(u, x["timestamp"]) & (x["fix_type"] >= 3)
            if a.any():
                m["gps_sats_min"] = float(np.min(x["satellites_used"][a]))
                m["gps_eph_p95"] = float(np.percentile(x["eph"][a], 95))
            break

    # Motor imbalance: spread of average motor commands, relative to their mean
    for d in _datasets(u, "actuator_motors")[:1]:
        x = d.data
        a = _armed_mask(u, x["timestamp"])
        cols = [k for k in x if k.startswith("control[")]
        means = [np.nanmean(x[k][a]) for k in cols if a.any() and np.isfinite(x[k][a]).any()]
        means = [v for v in means if v > 0.05]  # unused outputs sit at 0 or NaN
        if len(means) >= 4:
            m["motor_imbalance"] = float((max(means) - min(means)) / np.mean(means))

    issues = []
    for col, (lo, hi, why) in PLAUSIBLE.items():
        if not np.isnan(m[col]) and not lo <= m[col] <= hi:
            issues.append(f"{col}: {why} ({m[col]:.3g})")
            m[col] = np.nan

    errors = sum(1 for msg in u.logged_messages if _level(msg) <= 3)
    warnings = sum(1 for msg in u.logged_messages if _level(msg) == 4)
    return dict(m, armed_minutes=round(armed_s / 60, 1), logged_errors=errors, logged_warnings=warnings,
                data_issues="; ".join(issues))


def _level(msg) -> int:
    lvl = msg.log_level
    return lvl - ord("0") if lvl >= ord("0") else lvl


def _internal_resistance(v: np.ndarray, i: np.ndarray, window: int = 50) -> float:
    """Median of local -dV/dI slopes, in milliohms. NaN if current barely changes.

    Within each window, voltage is fitted against current AND time. Without the time
    term, the battery's steady discharge gets mixed into the slope whenever current
    is also trending, which overstates resistance (a unit test caught this).
    """
    slopes = []
    t = np.arange(window, dtype=float)
    for s in range(0, len(v) - window, window // 2):
        iv, vv = i[s:s + window], v[s:s + window]
        if np.ptp(iv) < 3:  # need a few amps of swing to see the drop
            continue
        design = np.column_stack([iv, t, np.ones(window)])
        slope = np.linalg.lstsq(design, vv, rcond=None)[0][0]
        if slope < 0:
            slopes.append(-slope)
    return float(np.median(slopes) * 1000) if len(slopes) >= 3 else np.nan


# ---------- benchmarking ----------

def modified_z(values: pd.Series) -> pd.Series:
    """Iglewicz & Hoaglin modified z-score: 0.6745 * (x - median) / MAD."""
    med = values.median()
    mad = (values - med).abs().median()
    if not mad or np.isnan(mad):
        return pd.Series(0.0, index=values.index)
    return 0.6745 * (values - med) / mad


def flag_outliers(df: pd.DataFrame, z: float = OUTLIER_Z) -> pd.DataFrame:
    out = df.copy()
    flags = [[] for _ in range(len(out))]
    for col, (label, _, direction, _) in METRICS.items():
        score = modified_z(out[col].dropna()).reindex(out.index)
        out[f"{col}_z"] = score.round(2)
        bad = score > z if direction == "high" else score < -z
        for pos in np.flatnonzero(bad.fillna(False).to_numpy()):
            flags[pos].append(col)
    out["flags"] = [", ".join(f) for f in flags]
    out["n_flags"] = [len(f) for f in flags]
    return out


def fetch_and_screen(index_path, cache_dir, n=30, seed=7, progress=print) -> pd.DataFrame:
    candidates = select_logs(index_path, n, seed)
    rows = []
    for rec in candidates.to_dict("records"):
        if len(rows) >= n:
            break
        try:
            path = download_log(rec["log_id"], cache_dir)
            metrics = screen_log(path)
        except Exception as e:  # corrupt or truncated uploads exist; skip them
            progress(f"  skip {rec['log_id']}: {type(e).__name__}")
            continue
        if np.isnan(metrics["vibration_p95"]) or metrics["armed_minutes"] < 2:
            progress(f"  skip {rec['log_id']}: not enough armed flight data")
            continue
        rows.append(dict(rec, **metrics))
        progress(f"  [{len(rows)}/{n}] {rec['log_id']} {rec['sys_hw']} {metrics['armed_minutes']} min")
    return flag_outliers(pd.DataFrame(rows))
