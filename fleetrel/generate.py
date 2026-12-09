"""Generate a synthetic UAS fleet + field-return dataset.

Everything here is made up. The generator exists so the toolkit can be
demonstrated end to end without any real or proprietary data.

It deliberately plants a few "stories" in the data so the analysis has
something real to find, the same way real fleet data would:

1. ESC over-temperature removals rise sharply starting Aug 2026
   (the watch list should flag this).
2. The telemetry radio has a very high No-Fault-Found rate
   (suggests a troubleshooting gap, not a hardware problem).
3. One battery serial number keeps coming back: it tested fine twice,
   went back to stock, and failed a third time (a "rogue unit").
4. Two records contain data-entry errors (validation should catch them).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
FLEET_SIZE = 40
START = "2025-01-01"
END = "2026-11-30"  # the dataset's "as of" date

# For each part:
#   qty   = how many are installed on one aircraft
#   rate  = expected removals per 1,000 unit flight hours
#   nff   = probability a removed part tests fine (No Fault Found)
#   modes = (failure mode, relative weight, root-cause category, disposition)
CATALOG = {
    "MTR-100": dict(
        name="Propulsion Motor", subsystem="Propulsion", qty=6, rate=0.08, nff=0.15,
        symptoms=["High vibration alert", "Motor temperature high", "Abnormal noise"],
        modes=[("Bearing wear", 0.60, "Wear-out", "Repair"),
               ("Winding short", 0.25, "Manufacturing", "Return to Vendor"),
               ("Magnet delamination", 0.15, "Manufacturing", "Return to Vendor")]),
    "ESC-200": dict(
        name="Electronic Speed Controller", subsystem="Propulsion", qty=6, rate=0.05, nff=0.15,
        symptoms=["ESC fault code", "Motor desync", "Thrust loss warning"],
        modes=[("Over-temperature shutdown", 0.30, "Design", "Send to Engineering"),
               ("MOSFET failure", 0.40, "Manufacturing", "Return to Vendor"),
               ("Connector damage", 0.30, "Handling/Ops", "Repair")]),
    "PRP-300": dict(
        name="Propeller", subsystem="Propulsion", qty=6, rate=0.25, nff=0.05,
        symptoms=["Damage found on preflight", "Vibration alert"],
        modes=[("Impact damage", 0.45, "Handling/Ops", "Scrap"),
               ("Leading-edge erosion", 0.40, "Wear-out", "Scrap"),
               ("Blade crack", 0.15, "Manufacturing", "Return to Vendor")]),
    "BAT-400": dict(
        name="Battery Pack", subsystem="Power", qty=1, rate=0.60, nff=0.10,
        symptoms=["Low capacity warning", "Cell voltage imbalance", "Swelling observed"],
        modes=[("Capacity fade", 0.50, "Wear-out", "Scrap"),
               ("Cell imbalance", 0.35, "Manufacturing", "Return to Vendor"),
               ("Cell swelling", 0.15, "Manufacturing", "Return to Vendor")]),
    "GPS-500": dict(
        name="GNSS Receiver", subsystem="Navigation", qty=1, rate=0.15, nff=0.30,
        symptoms=["Position accuracy degraded", "GNSS dropout"],
        modes=[("Antenna damage", 0.50, "Handling/Ops", "Repair"),
               ("Receiver failure", 0.50, "Manufacturing", "Return to Vendor")]),
    "IMU-600": dict(
        name="Inertial Measurement Unit", subsystem="Navigation", qty=1, rate=0.10, nff=0.20,
        symptoms=["Attitude estimate error", "Sensor health warning"],
        modes=[("Sensor drift", 0.60, "Wear-out", "Scrap"),
               ("Vibration-induced damage", 0.40, "Design", "Send to Engineering")]),
    "LCH-700": dict(
        name="Payload Release Latch", subsystem="Payload", qty=1, rate=0.30, nff=0.20,
        symptoms=["Release fault", "Latch position sensor error"],
        modes=[("Actuator jam", 0.55, "Design", "Send to Engineering"),
               ("Position sensor failure", 0.45, "Manufacturing", "Return to Vendor")]),
    "RAD-800": dict(
        name="Telemetry Radio", subsystem="Communications", qty=1, rate=0.20, nff=0.45,
        symptoms=["Link dropout", "Low RSSI"],
        modes=[("Connector corrosion", 0.60, "Handling/Ops", "Repair"),
               ("RF amplifier failure", 0.40, "Manufacturing", "Return to Vendor")]),
}

ESC_SPIKE_START = pd.Timestamp("2026-08-01")
ESC_SPIKE_EXTRA_RATE = 0.20  # extra over-temp removals per 1,000 unit flight hours
ROGUE_SERIAL = "BAT-400-SN01337"


def _make_fleet(rng: np.random.Generator, months: pd.PeriodIndex):
    """Aircraft enter service over the first 10 months, then fly ~55 h/month."""
    aircraft, util = [], []
    for i in range(FLEET_SIZE):
        ac = f"AC-{i + 1:03d}"
        entry = months[int(rng.integers(0, 10))]
        aircraft.append(dict(aircraft_id=ac, airframe="Multirotor-X6", in_service_month=str(entry)))
        for m in months:
            if m >= entry:
                hours = round(max(0.0, rng.normal(55, 12)), 1)
                util.append(dict(month=str(m), aircraft_id=ac, flight_hours=hours))
    return pd.DataFrame(aircraft), pd.DataFrame(util)


def _new_serial(rng, pn, used):
    while True:
        serial = f"{pn}-SN{int(rng.integers(10000, 99999)):05d}"
        if serial not in used:
            used.add(serial)
            return serial


def _make_event(rng, util_row, period, pn, spec, used_serials, forced_mode=None):
    """One part removed from one aircraft. Hidden _fields hold the 'true' outcome."""
    removed = period.start_time + pd.Timedelta(days=int(rng.integers(0, period.days_in_month)))
    hours_at_removal = util_row.cum_hours - rng.uniform(0, util_row.flight_hours)

    if forced_mode:
        mode = next(m for m in spec["modes"] if m[0] == forced_mode)
        is_nff = rng.random() < 0.05
    else:
        weights = np.array([m[1] for m in spec["modes"]])
        mode = spec["modes"][rng.choice(len(weights), p=weights / weights.sum())]
        is_nff = rng.random() < spec["nff"]

    return dict(
        aircraft_id=util_row.aircraft_id,
        part_number=pn,
        serial_number=_new_serial(rng, pn, used_serials),
        reported_symptom=str(rng.choice(spec["symptoms"])),
        date_removed=removed,
        aircraft_hours_at_removal=round(hours_at_removal, 1),
        _mode=mode,
        _nff=is_nff,
    )


def _apply_lifecycle(df: pd.DataFrame, rng, end: pd.Timestamp) -> pd.DataFrame:
    """Walk each return through: In Transit -> Received -> In Analysis -> Dispositioned."""
    rows = []
    for ev in df.to_dict("records"):
        received = ev["date_removed"] + pd.Timedelta(days=int(rng.integers(1, 6)))
        analysis_days = 2 + rng.gamma(2.0, 4.0)
        if rng.random() < 0.07:  # some analyses get stuck waiting on parts/engineering
            analysis_days += int(rng.integers(20, 45))
        dispositioned = received + pd.Timedelta(days=round(analysis_days))

        out = dict(ev, date_received=pd.NaT, date_dispositioned=pd.NaT, status="",
                   finding="", failure_mode="", root_cause_category="", disposition="")
        if received > end:
            out["status"] = "In Transit"
        elif dispositioned > end:
            out["date_received"] = received
            out["status"] = "Received" if (end - received).days < 2 else "In Analysis"
        else:
            out.update(date_received=received, date_dispositioned=dispositioned, status="Dispositioned")
            if ev["_nff"]:
                out.update(finding="No Fault Found", disposition="Return to Stock")
            else:
                mode, _, root_cause, disposition = ev["_mode"]
                out.update(finding="Confirmed Failure", failure_mode=mode,
                           root_cause_category=root_cause, disposition=disposition)
        rows.append(out)
    return pd.DataFrame(rows)


def _plant_rogue_unit(df: pd.DataFrame) -> pd.DataFrame:
    """One battery serial: NFF -> back to stock -> NFF -> back to stock -> confirmed failure."""
    batt = df[(df.part_number == "BAT-400") & (df.status == "Dispositioned")].sort_values("date_removed")
    picks = [batt.index[len(batt) // 5], batt.index[len(batt) // 2], batt.index[4 * len(batt) // 5]]
    for idx in picks[:2]:
        df.loc[idx, ["serial_number", "finding", "failure_mode", "root_cause_category", "disposition"]] = \
            [ROGUE_SERIAL, "No Fault Found", "", "", "Return to Stock"]
    df.loc[picks[2], ["serial_number", "finding", "failure_mode", "root_cause_category", "disposition"]] = \
        [ROGUE_SERIAL, "Confirmed Failure", "Cell imbalance", "Manufacturing", "Return to Vendor"]
    return df


def _plant_data_errors(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Two realistic data-entry mistakes for the validator to catch."""
    candidates = df[(df.status == "Dispositioned") & (df.serial_number != ROGUE_SERIAL)].index
    a, b = rng.choice(candidates, size=2, replace=False)
    df.loc[a, "date_received"] = df.loc[a, "date_removed"] - pd.Timedelta(days=3)  # typo'd date
    df.loc[b, "disposition"] = ""  # closed without recording a disposition
    return df


def generate(out_dir: str | Path, seed: int = SEED) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(END)
    months = pd.period_range(START, END, freq="M")

    aircraft, util = _make_fleet(rng, months)
    util_c = util.sort_values(["aircraft_id", "month"]).copy()
    util_c["cum_hours"] = util_c.groupby("aircraft_id")["flight_hours"].cumsum()

    used_serials = {ROGUE_SERIAL}
    events = []
    for row in util_c.itertuples():
        period = pd.Period(row.month, freq="M")
        for pn, spec in CATALOG.items():
            expected = row.flight_hours * spec["qty"] * spec["rate"] / 1000
            for _ in range(rng.poisson(expected)):
                events.append(_make_event(rng, row, period, pn, spec, used_serials))
            if pn == "ESC-200" and period.start_time >= ESC_SPIKE_START:
                extra = row.flight_hours * spec["qty"] * ESC_SPIKE_EXTRA_RATE / 1000
                for _ in range(rng.poisson(extra)):
                    events.append(_make_event(rng, row, period, pn, spec, used_serials,
                                              forced_mode="Over-temperature shutdown"))

    returns = _apply_lifecycle(pd.DataFrame(events), rng, end)
    returns = returns.sort_values("date_removed").reset_index(drop=True)
    returns = _plant_rogue_unit(returns)
    returns = _plant_data_errors(returns, rng)

    year = returns.date_removed.dt.year
    seq = returns.groupby(year).cumcount() + 1
    returns.insert(0, "rma_id", [f"RMA-{y}-{s:04d}" for y, s in zip(year, seq)])

    cols = ["rma_id", "aircraft_id", "part_number", "serial_number", "reported_symptom",
            "date_removed", "date_received", "date_dispositioned", "status", "finding",
            "failure_mode", "root_cause_category", "disposition", "aircraft_hours_at_removal"]
    returns = returns[cols]
    for c in ["date_removed", "date_received", "date_dispositioned"]:
        returns[c] = returns[c].dt.strftime("%Y-%m-%d")

    components = pd.DataFrame(
        [dict(part_number=pn, name=s["name"], subsystem=s["subsystem"], qty_per_aircraft=s["qty"])
         for pn, s in CATALOG.items()])

    returns.to_csv(out / "returns.csv", index=False)
    components.to_csv(out / "components.csv", index=False)
    aircraft.to_csv(out / "aircraft.csv", index=False)
    util.to_csv(out / "utilization.csv", index=False)
    return out
