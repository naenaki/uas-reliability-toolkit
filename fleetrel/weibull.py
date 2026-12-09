"""Weibull life analysis: is a failure mode early-life, random, or wear-out?

The Weibull distribution describes how long parts last. Its two parameters:

- beta (shape): what kind of failure it is.
    beta < 1  early-life / infant mortality: weak units fail fast, survivors are fine.
              Fix: screen or burn-in, quarantine the lot, supplier corrective action.
    beta ~ 1  random: failure doesn't depend on age (impact, handling, environment).
              Fix: remove the cause. Replacing parts on a schedule won't help.
    beta > 1  wear-out: the older the part, the more likely it fails.
              Fix: scheduled replacement before failures pile up.
- eta (scale): the "characteristic life", the hours by which 63.2% of units have failed.

Suspensions matter. Units still flying (and units removed for other reasons)
haven't failed yet but have survived that long. Leaving them out makes parts
look far worse than they are. This fit uses maximum likelihood with right
censoring, so suspensions count properly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .reliability import poisson_tail
from .returns import Dataset

CONFIRMED = "Confirmed Failure"


def _neg_log_likelihood(log_params, t, failed):
    log_beta, log_eta = log_params
    beta, eta = np.exp(log_beta), np.exp(log_eta)
    z = t / eta
    # failures contribute the density f(t); suspensions contribute survival R(t) = exp(-z^beta)
    ll = failed * (log_beta - log_eta + (beta - 1) * np.log(z)) - z ** beta
    return -ll.sum()


def _hessian(f, x, eps=1e-4):
    """Numerical second derivatives, used to get confidence intervals."""
    n = len(x)
    h = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            e_i, e_j = np.eye(n)[i] * eps, np.eye(n)[j] * eps
            h[i, j] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * eps ** 2)
    return h


def classify(beta_lo: float, beta_hi: float) -> str:
    """Only call it early-life or wear-out when the whole 95% interval agrees."""
    if beta_hi < 1:
        return "Early-life"
    if beta_lo > 1:
        return "Wear-out"
    return "Random / not yet clear"


def fit_weibull(times, failed) -> dict:
    """Fit a 2-parameter Weibull to life data with suspensions.

    times:  hours on each unit (at failure, removal, or now if still flying)
    failed: True if that unit failed from the mode being studied
    """
    t = np.clip(np.asarray(times, dtype=float), 0.1, None)
    d = np.asarray(failed, dtype=bool).astype(float)
    if d.sum() < 3:
        raise ValueError("Need at least 3 failures to fit a Weibull")

    start = np.log([1.0, t.mean() * len(t) / d.sum()])
    f = lambda p: _neg_log_likelihood(p, t, d)  # noqa: E731
    res = minimize(f, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
    log_beta, log_eta = res.x

    # Standard errors from the curvature of the likelihood (Fisher information)
    try:
        se = np.sqrt(np.diag(np.linalg.inv(_hessian(f, res.x))))
    except np.linalg.LinAlgError:
        se = np.array([np.nan, np.nan])
    beta, eta = float(np.exp(log_beta)), float(np.exp(log_eta))
    beta_lo, beta_hi = float(np.exp(log_beta - 1.96 * se[0])), float(np.exp(log_beta + 1.96 * se[0]))
    return dict(beta=beta, beta_lo=beta_lo, beta_hi=beta_hi, eta=eta,
                b10_life=eta * (-np.log(0.9)) ** (1 / beta),
                n_failures=int(d.sum()), n_suspensions=int(len(d) - d.sum()),
                pattern=classify(beta_lo, beta_hi))


def life_data(ds: Dataset, part_number: str, failure_mode: str | None = None,
              lots: list[str] | None = None, exclude_lots: list[str] | None = None) -> pd.DataFrame:
    """Every unit of a part that has flown: hours on the unit, and whether it failed from this mode.

    Removed units: hours at removal. NFF, open (not yet analysed) and other-mode
    removals are suspensions. Units still installed: suspensions at their current hours.
    """
    r = ds.returns[ds.returns["part_number"] == part_number]
    failed = r["finding"] == CONFIRMED
    if failure_mode:
        failed &= r["failure_mode"] == failure_mode
    removed = pd.DataFrame({"lot": r["lot"], "hours": r["serial_hours_at_removal"], "failed": failed})

    ib = ds.installed_base
    ib = ib[ib["part_number"] == part_number]
    flying = pd.DataFrame({"lot": ib["lot"], "hours": ib["serial_hours"], "failed": False})

    df = pd.concat([removed, flying], ignore_index=True)
    if lots is not None:
        df = df[df["lot"].isin(lots)]
    if exclude_lots is not None:
        df = df[~df["lot"].isin(exclude_lots)]
    return df


def weibull_by_mode(ds: Dataset, min_failures: int = 5) -> pd.DataFrame:
    """Fit every (part, failure mode) with enough confirmed failures."""
    confirmed = ds.returns[ds.returns["finding"] == CONFIRMED]
    counts = confirmed.groupby(["part_number", "failure_mode"]).size()
    rows = []
    for (pn, mode), n in counts.items():
        if n < min_failures:
            continue
        data = life_data(ds, pn, mode)
        rows.append(dict(part_number=pn, failure_mode=mode, **fit_weibull(data["hours"], data["failed"])))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.merge(ds.components[["part_number", "name"]], on="part_number")
    return df.sort_values("n_failures", ascending=False).reset_index(drop=True)


def lot_screen(ds: Dataset, min_failures: int = 3, threshold: float = 2.0, alpha: float = 0.05) -> pd.DataFrame:
    """Compare each lot's failure rate (per unit hour) against all other lots of the same part.

    Flags lots that fail at >= `threshold` x the rate of the other lots with
    statistical significance (Poisson, Bonferroni-corrected over all lots tested).
    """
    rows = []
    for pn in ds.components["part_number"]:
        data = life_data(ds, pn)
        if data.empty or data["failed"].sum() == 0:
            continue
        by_lot = data.groupby("lot").agg(failures=("failed", "sum"), unit_hours=("hours", "sum"),
                                         units=("hours", "size"))
        for lot, row in by_lot.iterrows():
            rest = by_lot.drop(lot)
            rest_rate = rest["failures"].sum() / rest["unit_hours"].sum() if rest["unit_hours"].sum() else 0
            expected = rest_rate * row["unit_hours"]
            rate = row["failures"] / row["unit_hours"] if row["unit_hours"] else 0
            rows.append(dict(part_number=pn, lot=lot, units=int(row["units"]), failures=int(row["failures"]),
                             unit_hours=round(row["unit_hours"]), expected=round(expected, 1),
                             ratio=round(rate / rest_rate, 2) if rest_rate else np.inf,
                             p_value=poisson_tail(int(row["failures"]), expected) if expected else np.nan))
    df = pd.DataFrame(rows)
    n_tests = len(df)
    df["flagged"] = ((df["ratio"] >= threshold) & (df["failures"] >= min_failures)
                     & ((df["p_value"] < alpha / n_tests) | df["p_value"].isna()))
    return df.sort_values(["flagged", "ratio"], ascending=False).reset_index(drop=True)


def lot_weibull(ds: Dataset, part_number: str, lot: str) -> dict:
    """Weibull for one lot vs. all other lots of the same part (all confirmed failure modes)."""
    bad = life_data(ds, part_number, lots=[lot])
    rest = life_data(ds, part_number, exclude_lots=[lot])
    return dict(lot=fit_weibull(bad["hours"], bad["failed"]),
                others=fit_weibull(rest["hours"], rest["failed"]) if rest["failed"].sum() >= 3 else None)


def unreliability(beta: float, eta: float, hours) -> np.ndarray:
    """F(t): fraction of units expected to have failed by `hours`."""
    return 1 - np.exp(-(np.asarray(hours, dtype=float) / eta) ** beta)
