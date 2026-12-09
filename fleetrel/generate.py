"""Generate a synthetic UAS fleet + field-return dataset.

Everything here is made up. The generator exists so the toolkit can be
demonstrated end to end without any real or proprietary data.

How it works
------------
Every installed part position on every aircraft is simulated individually:

1. A new serial is installed. Each of its failure modes draws a time-to-failure
   from a Weibull distribution (shape beta, scale eta). A separate exponential
   draw models an unjustified removal (the part is fine: No Fault Found).
2. Whichever comes first is the removal. A fresh serial goes in and the clock
   restarts for that position.
3. If nothing happens before the end of the data, the serial is still flying:
   a "suspension" in reliability terms, written to installed_base.csv.
   Weibull analysis needs these, or it would only ever see the failures.

Weibull shape (beta) tells you what kind of failure it is:
  beta < 1  early-life ("infant mortality"): defects that show up fast
  beta ~ 1  random: failures that don't depend on age (e.g. impact damage)
  beta > 1  wear-out: failures that get more likely with age

Planted stories for the analysis to find
----------------------------------------
1. Bad supplier lot: ESCs installed in 2026 Q3 (including on 14 new aircraft
   added to the fleet then) have an early-life over-temperature defect.
2. Fleet aging: propeller leading-edge erosion is a wear-out mode, so removals
   climb as the fleet accumulates hours. Worse at the desert site (sand).
3. Coastal corrosion: telemetry radio connector corrosion is 4x more likely at
   the coastal site.
4. High NFF on the telemetry radio (troubleshooting gap).
5. A rogue battery serial that keeps coming back.
6. Two records with data-entry errors.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 3
START = "2025-01-01"
END = "2026-11-30"  # the dataset's "as of" date
INITIAL_FLEET = 36  # enter service Jan-Oct 2025
EXPANSION_FLEET = 14  # enter service Jul-Sep 2026

SITES = pd.DataFrame([
    dict(site="SITE-A", name="Site A", climate="Desert (hot, dusty)"),
    dict(site="SITE-B", name="Site B", climate="Coastal (humid, salt air)"),
    dict(site="SITE-C", name="Site C", climate="Temperate"),
])

# modes: (failure mode, beta, eta in unit hours, root-cause category, disposition)
# nff_mean: mean unit hours between unjustified removals (higher = fewer NFFs)
CATALOG = {
    "MTR-100": dict(
        name="Propulsion Motor", subsystem="Propulsion", qty=6, nff_mean=40000,
        symptoms=["High vibration alert", "Motor temperature high", "Abnormal noise"],
        modes=[("Bearing wear", 2.5, 3500, "Wear-out", "Repair"),
               ("Winding short", 0.9, 60000, "Manufacturing", "Return to Vendor"),
               ("Magnet delamination", 1.0, 90000, "Manufacturing", "Return to Vendor")]),
    "ESC-200": dict(
        name="Electronic Speed Controller", subsystem="Propulsion", qty=6, nff_mean=60000,
        symptoms=["ESC fault code", "Motor desync", "Thrust loss warning"],
        modes=[("Over-temperature shutdown", 1.2, 60000, "Design", "Send to Engineering"),
               ("MOSFET failure", 1.0, 40000, "Manufacturing", "Return to Vendor"),
               ("Connector damage", 1.0, 50000, "Handling/Ops", "Repair")]),
    "PRP-300": dict(
        name="Propeller", subsystem="Propulsion", qty=6, nff_mean=200000,
        symptoms=["Damage found on preflight", "Vibration alert"],
        modes=[("Leading-edge erosion", 3.0, 1800, "Wear-out", "Scrap"),
               ("Impact damage", 1.0, 25000, "Handling/Ops", "Scrap"),
               ("Blade crack", 0.8, 100000, "Manufacturing", "Return to Vendor")]),
    "BAT-400": dict(
        name="Battery Pack", subsystem="Power", qty=1, nff_mean=8000,
        symptoms=["Low capacity warning", "Cell voltage imbalance", "Swelling observed"],
        modes=[("Capacity fade", 2.5, 1300, "Wear-out", "Scrap"),
               ("Cell imbalance", 0.8, 15000, "Manufacturing", "Return to Vendor"),
               ("Cell swelling", 1.0, 30000, "Manufacturing", "Return to Vendor")]),
    "GPS-500": dict(
        name="GNSS Receiver", subsystem="Navigation", qty=1, nff_mean=10000,
        symptoms=["Position accuracy degraded", "GNSS dropout"],
        modes=[("Antenna damage", 1.0, 12000, "Handling/Ops", "Repair"),
               ("Receiver failure", 0.9, 15000, "Manufacturing", "Return to Vendor")]),
    "IMU-600": dict(
        name="Inertial Measurement Unit", subsystem="Navigation", qty=1, nff_mean=15000,
        symptoms=["Attitude estimate error", "Sensor health warning"],
        modes=[("Sensor drift", 1.5, 12000, "Wear-out", "Scrap"),
               ("Vibration-induced damage", 1.0, 20000, "Design", "Send to Engineering")]),
    "LCH-700": dict(
        name="Payload Release Latch", subsystem="Payload", qty=1, nff_mean=8000,
        symptoms=["Release fault", "Latch position sensor error"],
        modes=[("Actuator jam", 1.3, 6000, "Design", "Send to Engineering"),
               ("Position sensor failure", 0.9, 9000, "Manufacturing", "Return to Vendor")]),
    "RAD-800": dict(
        name="Telemetry Radio", subsystem="Communications", qty=1, nff_mean=5000,
        symptoms=["Link dropout", "Low RSSI"],
        modes=[("Connector corrosion", 1.5, 4000, "Handling/Ops", "Repair"),
               ("RF amplifier failure", 1.0, 20000, "Manufacturing", "Return to Vendor")]),
}

# Environmental effect: multiplies the hazard (failure likelihood) of one mode at one site
SITE_FACTORS = {
    ("SITE-B", "RAD-800", "Connector corrosion"): 4.0,
    ("SITE-A", "PRP-300", "Leading-edge erosion"): 2.0,
}

# Bad supplier lot: an extra early-life failure mode for units from this lot
BAD_LOT = "ESC-26Q3"
BAD_LOT_MODE = ("Over-temperature shutdown", 0.6, 3000, "Manufacturing", "Return to Vendor")

ROGUE_SERIAL = "BAT-400-SN01337"


def lot_for(part_number: str, install_date: pd.Timestamp) -> str:
    """Lot = part family + install quarter, e.g. ESC-26Q3."""
    return f"{part_number.split('-')[0]}-{install_date:%y}Q{install_date.quarter}"


class _Clock:
    """Converts an aircraft's cumulative flight hours to calendar dates and back."""

    def __init__(self, util_rows: pd.DataFrame):
        self.months = [pd.Period(m, freq="M") for m in util_rows["month"]]
        self.hours = util_rows["flight_hours"].to_numpy()
        self.cum_end = np.cumsum(self.hours)
        self.total = float(self.cum_end[-1]) if len(self.cum_end) else 0.0

    def date_at(self, h: float) -> pd.Timestamp:
        i = int(np.searchsorted(self.cum_end, h, side="right"))
        i = min(i, len(self.months) - 1)
        start_h = self.cum_end[i] - self.hours[i]
        frac = (h - start_h) / self.hours[i] if self.hours[i] else 0.0
        m = self.months[i]
        return m.start_time + pd.Timedelta(days=int(min(max(frac, 0), 0.999) * m.days_in_month))


def _make_fleet(rng, months):
    aircraft, util = [], []
    entries = [months[int(rng.integers(0, 10))] for _ in range(INITIAL_FLEET)]
    entries += [pd.Period(f"2026-{int(rng.integers(7, 10)):02d}", freq="M") for _ in range(EXPANSION_FLEET)]
    for i, entry in enumerate(entries):
        ac = f"AC-{i + 1:03d}"
        aircraft.append(dict(aircraft_id=ac, airframe="Multirotor-X6",
                             site=SITES["site"].iloc[i % len(SITES)], in_service_month=str(entry)))
        for m in months:
            if m >= entry:
                util.append(dict(month=str(m), aircraft_id=ac,
                                 flight_hours=round(max(1.0, rng.normal(55, 12)), 1)))
    return pd.DataFrame(aircraft), pd.DataFrame(util)


def _new_serial(rng, pn, used):
    while True:
        serial = f"{pn}-SN{int(rng.integers(10000, 99999)):05d}"
        if serial not in used:
            used.add(serial)
            return serial


def _simulate_position(rng, ac, site, pn, spec, clock, used, removals, installed):
    """Run one installed position (e.g. motor #3 on AC-007) from entry to END."""
    t = 0.0  # aircraft hours at which the current serial was installed
    while True:
        install_date = clock.date_at(t)
        lot = lot_for(pn, install_date)
        modes = list(spec["modes"]) + ([BAD_LOT_MODE] if lot == BAD_LOT else [])

        # Draw a time-to-failure for every mode; the earliest one "wins"
        best_time, best_mode = rng.exponential(spec["nff_mean"]), None  # NFF removal
        for mode in modes:
            name, beta, eta, _, _ = mode
            hazard_factor = SITE_FACTORS.get((site, pn, name), 1.0)
            eta_eff = eta / hazard_factor ** (1 / beta)  # scales the hazard by hazard_factor
            ttf = eta_eff * rng.weibull(beta)
            if ttf < best_time:
                best_time, best_mode = ttf, mode

        serial = _new_serial(rng, pn, used)
        if t + best_time >= clock.total:  # still flying at END: a suspension
            installed.append(dict(serial_number=serial, part_number=pn, lot=lot, aircraft_id=ac,
                                  install_date=install_date.strftime("%Y-%m-%d"),
                                  serial_hours=round(clock.total - t, 1)))
            return
        t += best_time
        removals.append(dict(aircraft_id=ac, part_number=pn, serial_number=serial, lot=lot,
                             reported_symptom=str(rng.choice(spec["symptoms"])),
                             date_removed=clock.date_at(t), aircraft_hours_at_removal=round(t, 1),
                             serial_hours_at_removal=round(best_time, 1),
                             _mode=best_mode, _nff=best_mode is None))


def _apply_lifecycle(df: pd.DataFrame, rng, end: pd.Timestamp) -> pd.DataFrame:
    """Walk each return through: In Transit -> Received -> In Analysis -> Dispositioned."""
    rows = []
    for ev in df.to_dict("records"):
        received = ev["date_removed"] + pd.Timedelta(days=int(rng.integers(1, 6)))
        analysis_days = 3 + rng.gamma(2.0, 6.0)
        if rng.random() < 0.12:  # some analyses get stuck waiting on parts/engineering
            analysis_days += int(rng.integers(25, 60))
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
                mode, _, _, root_cause, disposition = ev["_mode"]
                out.update(finding="Confirmed Failure", failure_mode=mode,
                           root_cause_category=root_cause, disposition=disposition)
        rows.append(out)
    return pd.DataFrame(rows)


def _plant_rogue_unit(df: pd.DataFrame) -> pd.DataFrame:
    """One battery serial: NFF -> back to stock -> NFF -> back to stock -> confirmed failure."""
    batt = df[(df.part_number == "BAT-400") & (df.status == "Dispositioned")].sort_values("date_removed")
    picks = [batt.index[len(batt) // 5], batt.index[len(batt) // 2], batt.index[4 * len(batt) // 5]]
    cols = ["serial_number", "finding", "failure_mode", "root_cause_category", "disposition"]
    for idx in picks[:2]:
        df.loc[idx, cols] = [ROGUE_SERIAL, "No Fault Found", "", "", "Return to Stock"]
    df.loc[picks[2], cols] = [ROGUE_SERIAL, "Confirmed Failure", "Cell imbalance", "Manufacturing",
                              "Return to Vendor"]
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
    used, removals, installed = {ROGUE_SERIAL}, [], []
    for ac_row in aircraft.itertuples():
        clock = _Clock(util[util.aircraft_id == ac_row.aircraft_id])
        for pn, spec in CATALOG.items():
            for _ in range(spec["qty"]):
                _simulate_position(rng, ac_row.aircraft_id, ac_row.site, pn, spec, clock, used,
                                   removals, installed)

    returns = _apply_lifecycle(pd.DataFrame(removals), rng, end)
    returns = returns.sort_values(["date_removed", "aircraft_id"]).reset_index(drop=True)
    returns = _plant_rogue_unit(returns)
    returns = _plant_data_errors(returns, rng)

    year = returns.date_removed.dt.year
    seq = returns.groupby(year).cumcount() + 1
    returns.insert(0, "rma_id", [f"RMA-{y}-{s:04d}" for y, s in zip(year, seq)])

    cols = ["rma_id", "aircraft_id", "part_number", "serial_number", "lot", "reported_symptom",
            "date_removed", "date_received", "date_dispositioned", "status", "finding",
            "failure_mode", "root_cause_category", "disposition", "aircraft_hours_at_removal",
            "serial_hours_at_removal"]
    returns = returns[cols]
    for c in ["date_removed", "date_received", "date_dispositioned"]:
        returns[c] = returns[c].dt.strftime("%Y-%m-%d")

    components = pd.DataFrame(
        [dict(part_number=pn, name=s["name"], subsystem=s["subsystem"], qty_per_aircraft=s["qty"])
         for pn, s in CATALOG.items()])

    returns.to_csv(out / "returns.csv", index=False)
    components.to_csv(out / "components.csv", index=False)
    aircraft.to_csv(out / "aircraft.csv", index=False)
    SITES.to_csv(out / "sites.csv", index=False)
    util.to_csv(out / "utilization.csv", index=False)
    pd.DataFrame(installed).to_csv(out / "installed_base.csv", index=False)
    return out
