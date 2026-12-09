"""Flight-log screening math, tested on inputs with known answers (no downloads needed)."""
import numpy as np
import pandas as pd
import pytest

from fleetrel.flight_report import build_flight_report, outlier_limit
from fleetrel.flightlogs import METRICS, _internal_resistance, flag_outliers, modified_z


def test_internal_resistance_recovers_known_value():
    rng = np.random.default_rng(0)
    current = 10 + 8 * np.sin(np.linspace(0, 40, 2000)) + rng.normal(0, 0.3, 2000)
    open_circuit = np.linspace(25.0, 22.0, 2000)  # slow discharge trend
    voltage = open_circuit - current * 0.025 + rng.normal(0, 0.005, 2000)  # 25 mΩ pack
    assert _internal_resistance(voltage, current) == pytest.approx(25, rel=0.1)


def test_internal_resistance_needs_current_swing():
    assert np.isnan(_internal_resistance(np.full(500, 24.0), np.full(500, 10.0)))


def test_modified_z_ignores_the_outlier_itself():
    z = modified_z(pd.Series([1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 10.0]))
    assert z.iloc[-1] > 3.5          # the 10.0 stands out...
    assert (z.iloc[:-1].abs() < 3.5).all()  # ...and nothing else does


def _flights(n=20, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(10, 0.5, n) for c in METRICS})
    return df.assign(log_id=[f"id{i:02d}xxxxxxxx" for i in range(n)], log_date="2025-06-01",
                     sys_hw="HW", ver_sw_release="v1", armed_minutes=10.0)


def test_flags_respect_bad_direction():
    df = _flights()
    df.loc[0, "vibration_p95"] = 30   # high vibration is bad -> flagged
    df.loc[1, "vibration_p95"] = 1    # unusually LOW vibration is fine -> not flagged
    df.loc[2, "gps_sats_min"] = 1     # few satellites is bad -> flagged
    out = flag_outliers(df)
    assert out.loc[0, "flags"] == "vibration_p95"
    assert out.loc[1, "flags"] == ""
    assert out.loc[2, "flags"] == "gps_sats_min"
    assert out["n_flags"].sum() == 2


def test_outlier_limit_matches_flagging():
    df = flag_outliers(_flights().assign(vibration_p95=lambda d: d["vibration_p95"].where(d.index != 0, 30)))
    lim = outlier_limit(df["vibration_p95"], "high")
    assert ((df["vibration_p95"] > lim) == df["flags"].str.contains("vibration")).all()


def test_flight_report_builds(tmp_path):
    df = flag_outliers(_flights().assign(vibration_p95=lambda d: d["vibration_p95"].where(d.index != 0, 30)))
    text = build_flight_report(df, tmp_path / "f.html").read_text(encoding="utf-8")
    assert "review.px4.io/plot_app?log=id00" in text and "<svg" in text
