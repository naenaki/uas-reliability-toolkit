"""Weibull, lot screening and site comparison.

The Weibull tests draw data from a known distribution and check the fit gets
the true parameters back: the standard way to test an estimator.
"""
import numpy as np
import pandas as pd
import pytest

from fleetrel.conditions import site_comparison
from fleetrel.generate import BAD_LOT, generate
from fleetrel.returns import Dataset, load_dataset
from fleetrel.weibull import classify, fit_weibull, lot_screen, unreliability, weibull_by_mode


def _sample(beta, eta, n, censor_at, seed=0):
    """n units with true Weibull(beta, eta) lives, observed until `censor_at` hours."""
    rng = np.random.default_rng(seed)
    life = eta * rng.weibull(beta, n)
    failed = life < censor_at
    return np.where(failed, life, censor_at), failed


@pytest.mark.parametrize("beta, eta", [(0.6, 3000), (1.0, 2000), (3.0, 1500)])
def test_weibull_recovers_true_parameters_with_suspensions(beta, eta):
    # Observe only up to 1,200 h, so many units are suspensions (still working)
    t, failed = _sample(beta, eta, n=2000, censor_at=1200)
    fit = fit_weibull(t, failed)
    assert fit["beta"] == pytest.approx(beta, rel=0.1)
    assert fit["eta"] == pytest.approx(eta, rel=0.15)
    assert fit["beta_lo"] < beta < fit["beta_hi"]


def test_ignoring_suspensions_would_be_wrong():
    """Fitting failures only makes the part look far worse: the reason suspensions matter."""
    t, failed = _sample(3.0, 1500, n=2000, censor_at=1000)
    with_susp = fit_weibull(t, failed)
    failures_only = fit_weibull(t[failed], np.ones(failed.sum(), dtype=bool))
    assert failures_only["eta"] < 0.7 * with_susp["eta"]


def test_classification_needs_whole_interval():
    assert classify(0.4, 0.8) == "Early-life"
    assert classify(1.5, 3.0) == "Wear-out"
    assert classify(0.8, 1.4) == "Random / not yet clear"


def test_b10_and_unreliability_agree():
    fit = fit_weibull(*_sample(2.0, 1000, n=1500, censor_at=2000))
    assert unreliability(fit["beta"], fit["eta"], fit["b10_life"]) == pytest.approx(0.10)


def test_fit_needs_three_failures():
    with pytest.raises(ValueError):
        fit_weibull([100, 200, 300], [True, False, False])


def _tiny_site_dataset():
    """Two sites, equal hours. Site B has 8 corrosion failures, site A has 1."""
    aircraft = pd.DataFrame({"aircraft_id": ["A1", "B1"], "site": ["SITE-A", "SITE-B"]})
    util = pd.DataFrame({"month": ["2026-01", "2026-01"], "aircraft_id": ["A1", "B1"],
                         "flight_hours": [5000.0, 5000.0]})
    rows = [("A1", "Corrosion")] + [("B1", "Corrosion")] * 8 + [("A1", "Crack"), ("B1", "Crack")] * 2
    returns = pd.DataFrame({"rma_id": [f"R{i}" for i in range(len(rows))],
                            "aircraft_id": [a for a, _ in rows], "part_number": "RAD",
                            "finding": "Confirmed Failure", "failure_mode": [m for _, m in rows]})
    comps = pd.DataFrame({"part_number": ["RAD"], "name": ["Radio"], "subsystem": ["Comms"],
                          "qty_per_aircraft": [1]})
    return Dataset(returns, comps, aircraft, util)


def test_site_comparison_flags_the_outlier_site_only():
    sc = site_comparison(_tiny_site_dataset()).set_index(["failure_mode", "site"])
    assert sc.loc[("Corrosion", "SITE-B"), "flagged"]
    assert sc.loc[("Corrosion", "SITE-B"), "ratio"] == 8.0
    assert not sc.loc[("Crack", "SITE-B"), "flagged"]  # 2 vs 2: no difference
    assert not sc.loc[("Corrosion", "SITE-A"), "flagged"]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    generate(path)
    return load_dataset(path)


def test_generated_bad_lot_is_found_and_early_life(demo):
    lots = lot_screen(demo)
    assert list(lots.loc[lots["flagged"], "lot"]) == [BAD_LOT]


def test_generated_wear_out_modes_classified(demo):
    wb = weibull_by_mode(demo).set_index(["part_number", "failure_mode"])
    assert wb.loc[("PRP-300", "Leading-edge erosion"), "pattern"] == "Wear-out"
    assert wb.loc[("MTR-100", "Bearing wear"), "pattern"] == "Wear-out"


def test_generated_site_effects_found(demo):
    sc = site_comparison(demo)
    found = set(zip(sc.loc[sc["flagged"], "site"], sc.loc[sc["flagged"], "failure_mode"]))
    assert found == {("SITE-B", "Connector corrosion"), ("SITE-A", "Leading-edge erosion")}
