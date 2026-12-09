"""Reliability metrics for a fleet: MTBF, MTBUR, NFF rate, failure-mode Pareto, trends.

Key definitions (see docs/metrics.md for more):

- Unit flight hours: fleet flight hours x quantity installed per aircraft.
  Six motors per aircraft means each fleet hour is six motor-hours.
- MTBUR (Mean Time Between Unscheduled Removals): unit hours / all removals.
  What the maintenance and spares teams feel.
- MTBF (Mean Time Between Failures): unit hours / confirmed failures only.
  What engineering cares about. The gap between MTBUR and MTBF is driven by
  No-Fault-Found (NFF) removals: parts pulled that weren't actually broken.
- NFF rate: NFF findings / closed returns. A high rate points at a
  troubleshooting or procedure gap rather than a hardware problem.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONFIRMED = "Confirmed Failure"
NFF = "No Fault Found"


def _month(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("M").astype(str)


def component_reliability(returns: pd.DataFrame, components: pd.DataFrame,
                          utilization: pd.DataFrame) -> pd.DataFrame:
    """One row per part number with removal counts, NFF rate, MTBUR, MTBF and failure rate."""
    fleet_hours = utilization["flight_hours"].sum()
    r = returns.assign(confirmed=returns["finding"] == CONFIRMED, nff=returns["finding"] == NFF)
    counts = r.groupby("part_number").agg(removals=("rma_id", "count"),
                                          confirmed=("confirmed", "sum"),
                                          nff=("nff", "sum"))

    df = components.merge(counts, on="part_number", how="left").fillna(
        {"removals": 0, "confirmed": 0, "nff": 0})
    df[["removals", "confirmed", "nff"]] = df[["removals", "confirmed", "nff"]].astype(int)
    df["unit_hours"] = fleet_hours * df["qty_per_aircraft"]

    closed = df["confirmed"] + df["nff"]
    df["nff_rate"] = (df["nff"] / closed.replace(0, np.nan)).round(3)
    df["mtbur_hours"] = (df["unit_hours"] / df["removals"].replace(0, np.nan)).round(0)
    df["mtbf_hours"] = (df["unit_hours"] / df["confirmed"].replace(0, np.nan)).round(0)
    df["failures_per_1000_unit_hours"] = (df["confirmed"] / df["unit_hours"] * 1000).round(3)
    return df.sort_values("failures_per_1000_unit_hours", ascending=False).reset_index(drop=True)


def failure_mode_pareto(returns: pd.DataFrame, components: pd.DataFrame,
                        cutoff: float = 0.80) -> pd.DataFrame:
    """Confirmed failures by (part, mode), largest first, with cumulative share.

    `vital_few` marks the modes that together make up the first `cutoff` share of
    failures: fixing these gives the biggest reliability gain for the effort.
    """
    confirmed = returns[returns["finding"] == CONFIRMED]
    df = (confirmed.groupby(["part_number", "failure_mode"]).size()
                   .rename("failures").reset_index()
                   .merge(components[["part_number", "name"]], on="part_number")
                   .sort_values(["failures", "part_number"], ascending=[False, True])
                   .reset_index(drop=True))
    total = df["failures"].sum()
    df["share"] = df["failures"] / total
    df["cumulative_share"] = df["share"].cumsum()
    # A mode is in the vital few if the modes ranked above it haven't reached the cutoff yet
    df["vital_few"] = (df["cumulative_share"] - df["share"]) < cutoff
    return df


def monthly_removal_rate(returns: pd.DataFrame, utilization: pd.DataFrame,
                         part_number: str) -> pd.DataFrame:
    """Removals of one part per 1,000 fleet flight hours, month by month."""
    hours = utilization.groupby("month")["flight_hours"].sum()
    part = returns[returns["part_number"] == part_number]
    removals = part.groupby(_month(part["date_removed"])).size().reindex(hours.index, fill_value=0)
    return pd.DataFrame({"month": hours.index, "removals": removals.values,
                         "fleet_hours": hours.values,
                         "rate_per_1000_fh": (removals.values / hours.values * 1000).round(3)})


def poisson_tail(k: int, expected: float) -> float:
    """P(X >= k) for X ~ Poisson(expected): how likely is a count this high by chance alone?"""
    if k <= 0:
        return 1.0
    term = np.exp(-expected)  # P(X = 0)
    below = term
    for i in range(1, k):
        term *= expected / i  # P(X = i) from P(X = i - 1)
        below += term
    return float(max(0.0, 1.0 - below))


def watch_list(returns: pd.DataFrame, components: pd.DataFrame, utilization: pd.DataFrame,
               as_of, recent_months: int = 3, threshold: float = 1.5,
               min_recent: int = 3, alpha: float = 0.05) -> pd.DataFrame:
    """Compare each part's recent removal rate with its own historical baseline.

    Uses removals rather than confirmed failures on purpose: a removal is known the
    day it happens, while the confirmed finding can lag weeks behind in analysis.
    That makes this an early-warning signal.

    A part is flagged only when all three hold:
      - recent rate is at least `threshold` x its baseline (a meaningful jump),
      - at least `min_recent` removals in the window (1 vs 0 is not an alarm),
      - p_value < `alpha` / number of parts: if the baseline rate were still true, a
        count this high would be very unlikely by chance (Poisson model). Dividing
        alpha by the number of parts tested (Bonferroni correction) keeps the chance
        of ANY false alarm across the whole list near 5%. Without it, checking 8 parts
        at 5% each gives roughly a 1-in-3 chance that something flags on noise alone.
    """
    end = pd.Timestamp(as_of).to_period("M")
    recent = [str(end - i) for i in range(recent_months)]
    first_recent = min(recent)

    months = _month(returns["date_removed"])
    hours_recent = utilization.loc[utilization["month"].isin(recent), "flight_hours"].sum()
    hours_base = utilization.loc[utilization["month"] < first_recent, "flight_hours"].sum()

    rows = []
    for pn in components["part_number"]:
        is_part = returns["part_number"] == pn
        n_recent = int((is_part & months.isin(recent)).sum())
        n_base = int((is_part & (months < first_recent)).sum())
        rate_recent = n_recent / hours_recent * 1000 if hours_recent else np.nan
        rate_base = n_base / hours_base * 1000 if hours_base else np.nan
        if rate_base:
            ratio = rate_recent / rate_base
        else:
            ratio = np.inf if n_recent else np.nan
        expected_recent = rate_base * hours_recent / 1000 if rate_base else 0.0
        p_value = poisson_tail(n_recent, expected_recent) if expected_recent else np.nan
        rows.append(dict(part_number=pn, recent_removals=n_recent,
                         expected_removals=round(expected_recent, 1), baseline_removals=n_base,
                         recent_rate_per_1000_fh=round(rate_recent, 3),
                         baseline_rate_per_1000_fh=round(rate_base, 3),
                         ratio=round(ratio, 2) if np.isfinite(ratio) else ratio,
                         p_value=round(p_value, 4)))

    df = pd.DataFrame(rows).merge(components[["part_number", "name"]], on="part_number")
    # A brand-new failure type (no baseline) has no p-value; flag it on count alone.
    significant = (df["p_value"] < alpha / len(df)) | df["p_value"].isna()
    df["flagged"] = (df["ratio"] >= threshold) & (df["recent_removals"] >= min_recent) & significant
    df.attrs["window"] = f"{first_recent} to {recent[0]}"
    return df.sort_values("ratio", ascending=False).reset_index(drop=True)


def top_mode_in_window(returns: pd.DataFrame, part_number: str, months: list[str]) -> tuple[str, int, int]:
    """Most common reported symptom / confirmed mode for a part in the given months."""
    part = returns[(returns["part_number"] == part_number) & _month(returns["date_removed"]).isin(months)]
    modes = part.loc[part["failure_mode"] != "", "failure_mode"].value_counts()
    if modes.empty:
        return "", 0, len(part)
    return modes.index[0], int(modes.iloc[0]), len(part)
