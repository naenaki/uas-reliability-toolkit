"""Field-return (RMA) handling: loading, validation, aging and repeat offenders."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OPEN_STATUSES = {"In Transit", "Received", "In Analysis"}
ALL_STATUSES = OPEN_STATUSES | {"Dispositioned"}
DATE_COLS = ["date_removed", "date_received", "date_dispositioned"]
TEXT_COLS = ["finding", "failure_mode", "root_cause_category", "disposition", "reported_symptom"]

REQUIRED_COLUMNS = {
    "returns.csv": {"rma_id", "aircraft_id", "part_number", "serial_number", "date_removed",
                    "date_received", "date_dispositioned", "status", "finding", "failure_mode",
                    "root_cause_category", "disposition"},
    "components.csv": {"part_number", "name", "subsystem", "qty_per_aircraft"},
    "aircraft.csv": {"aircraft_id"},
    "utilization.csv": {"month", "aircraft_id", "flight_hours"},
}


@dataclass
class Dataset:
    returns: pd.DataFrame
    components: pd.DataFrame
    aircraft: pd.DataFrame
    utilization: pd.DataFrame
    # Optional: enable site analysis and Weibull life analysis when present
    sites: pd.DataFrame | None = None
    installed_base: pd.DataFrame | None = None

    @property
    def has_sites(self) -> bool:
        return "site" in self.aircraft.columns

    @property
    def has_life_data(self) -> bool:
        return self.installed_base is not None and "serial_hours_at_removal" in self.returns.columns

    @property
    def as_of(self) -> pd.Timestamp:
        """Default reporting date: the most recent removal in the data."""
        return self.returns["date_removed"].max().normalize()


def load_dataset(data_dir: str | Path) -> Dataset:
    data_dir = Path(data_dir)
    frames = {}
    for filename, required in REQUIRED_COLUMNS.items():
        df = pd.read_csv(data_dir / filename, dtype={"month": str})
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
        frames[filename] = df

    returns = frames["returns.csv"]
    for c in DATE_COLS:
        returns[c] = pd.to_datetime(returns[c], errors="coerce")
    for c in TEXT_COLS:
        if c in returns:
            returns[c] = returns[c].fillna("").astype(str)

    optional = {name: pd.read_csv(data_dir / f"{name}.csv")
                for name in ("sites", "installed_base") if (data_dir / f"{name}.csv").exists()}
    return Dataset(returns, frames["components.csv"], frames["aircraft.csv"], frames["utilization.csv"],
                   **optional)


def validate_returns(returns: pd.DataFrame, components: pd.DataFrame | None = None,
                     aircraft: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row per data-quality problem. An empty frame means the data is clean.

    Bad records quietly distort every metric downstream, so check them before analysing.
    """
    issues: list[dict] = []

    def flag(mask: pd.Series, message: str) -> None:
        for rma in returns.loc[mask.fillna(False).astype(bool), "rma_id"]:
            issues.append({"rma_id": rma, "issue": message})

    closed = returns["status"] == "Dispositioned"
    flag(returns["rma_id"].duplicated(keep=False), "Duplicate RMA ID")
    flag(~returns["status"].isin(ALL_STATUSES), "Unknown status")
    if components is not None:
        flag(~returns["part_number"].isin(components["part_number"]), "Unknown part number")
    if aircraft is not None:
        flag(~returns["aircraft_id"].isin(aircraft["aircraft_id"]), "Unknown aircraft ID")
    flag(returns["date_received"] < returns["date_removed"], "Received date is before removal date")
    flag(returns["date_dispositioned"] < returns["date_received"], "Disposition date is before received date")
    flag(closed & returns["date_dispositioned"].isna(), "Dispositioned but no disposition date")
    flag(closed & (returns["finding"] == ""), "Dispositioned but no finding recorded")
    flag(closed & (returns["disposition"] == ""), "Dispositioned but no disposition recorded")
    flag((returns["finding"] == "Confirmed Failure") & (returns["failure_mode"] == ""),
         "Confirmed failure without a failure mode")
    return pd.DataFrame(issues, columns=["rma_id", "issue"])


def add_aging(returns: pd.DataFrame, as_of) -> pd.DataFrame:
    """Add is_open, turnaround_days (received -> dispositioned) and days_open (removed -> as_of)."""
    df = returns.copy()
    as_of = pd.Timestamp(as_of)
    df["is_open"] = df["status"].isin(OPEN_STATUSES)
    df["turnaround_days"] = (df["date_dispositioned"] - df["date_received"]).dt.days
    df["days_open"] = np.where(df["is_open"], (as_of - df["date_removed"]).dt.days, np.nan)
    return df


def open_backlog(returns: pd.DataFrame, as_of, sla_days: int = 14) -> pd.DataFrame:
    """Open returns, oldest first, with an over_sla flag (days since removal > sla_days)."""
    aged = add_aging(returns, as_of)
    backlog = aged[aged["is_open"]].copy()
    backlog["over_sla"] = backlog["days_open"] > sla_days
    return backlog.sort_values("days_open", ascending=False)


def repeat_serials(returns: pd.DataFrame, min_returns: int = 2) -> pd.DataFrame:
    """Serial numbers returned more than once: possible rogue units or intermittent faults."""
    counts = returns.groupby("serial_number")["rma_id"].transform("count")
    df = returns[counts >= min_returns].sort_values(["serial_number", "date_removed"])
    if df.empty:
        return pd.DataFrame(columns=["serial_number", "part_number", "returns", "aircraft", "history"])
    return (df.assign(finding=df["finding"].replace("", "Open"))
              .groupby("serial_number")
              .agg(part_number=("part_number", "first"),
                   returns=("rma_id", "count"),
                   aircraft=("aircraft_id", lambda s: ", ".join(dict.fromkeys(s))),
                   history=("finding", lambda s: " → ".join(s)))
              .reset_index()
              .sort_values("returns", ascending=False))
