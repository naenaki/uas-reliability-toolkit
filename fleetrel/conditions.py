"""Failure rates by site (operating environment).

Same failure mode, different place: if one site fails much more often than the
rest of the fleet, the environment (heat, sand, salt air) or local practice is
the likely cause, not the part design alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .reliability import poisson_tail
from .returns import Dataset

CONFIRMED = "Confirmed Failure"


def site_hours(ds: Dataset) -> pd.Series:
    util = ds.utilization.merge(ds.aircraft[["aircraft_id", "site"]], on="aircraft_id")
    return util.groupby("site")["flight_hours"].sum()


def site_comparison(ds: Dataset, min_failures: int = 3, threshold: float = 1.5,
                    alpha: float = 0.05) -> pd.DataFrame:
    """Confirmed failures per 1,000 FH for each (part, mode, site) vs. the rest of the fleet.

    Only modes with at least `min_failures` total are compared. Flagged when a site's rate is
    >= `threshold` x the other sites', with >= `min_failures` at that site, and significant
    (Poisson, Bonferroni-corrected over every site/mode comparison made).
    """
    hours = site_hours(ds)
    confirmed = ds.returns[ds.returns["finding"] == CONFIRMED].merge(
        ds.aircraft[["aircraft_id", "site"]], on="aircraft_id")
    counts = confirmed.groupby(["part_number", "failure_mode", "site"]).size()

    rows = []
    for (pn, mode), per_site in counts.groupby(level=[0, 1]):
        per_site = per_site.droplevel([0, 1]).reindex(hours.index, fill_value=0)
        if per_site.sum() < min_failures:
            continue
        for site, n in per_site.items():
            n_rest, h_rest = per_site.drop(site).sum(), hours.drop(site).sum()
            rate, rate_rest = n / hours[site] * 1000, n_rest / h_rest * 1000
            expected = rate_rest * hours[site] / 1000
            rows.append(dict(part_number=pn, failure_mode=mode, site=site, failures=int(n),
                             expected=round(expected, 1), rate_per_1000_fh=round(rate, 3),
                             rest_rate_per_1000_fh=round(rate_rest, 3),
                             ratio=round(rate / rate_rest, 2) if rate_rest else np.inf,
                             p_value=poisson_tail(int(n), expected) if expected else np.nan))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    n_tests = len(df)
    df["flagged"] = ((df["ratio"] >= threshold) & (df["failures"] >= min_failures)
                     & ((df["p_value"] < alpha / n_tests) | df["p_value"].isna()))
    df = df.merge(ds.components[["part_number", "name"]], on="part_number")
    if ds.sites is not None:
        df = df.merge(ds.sites[["site", "climate"]], on="site", how="left")
    return df.sort_values(["flagged", "ratio"], ascending=False).reset_index(drop=True)
