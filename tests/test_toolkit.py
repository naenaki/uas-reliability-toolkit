"""Tests use tiny hand-built datasets where the right answer can be worked out by hand."""
import math

import pandas as pd
import pytest

from fleetrel.generate import ROGUE_SERIAL, generate
from fleetrel.insights import key_findings
from fleetrel.reliability import (component_reliability, failure_mode_pareto, monthly_removal_rate,
                                  poisson_tail, watch_list)
from fleetrel.report import build_report
from fleetrel.returns import add_aging, load_dataset, open_backlog, repeat_serials, validate_returns


def make_returns(rows):
    cols = ["rma_id", "aircraft_id", "part_number", "serial_number", "date_removed", "date_received",
            "date_dispositioned", "status", "finding", "failure_mode", "root_cause_category", "disposition"]
    df = pd.DataFrame(rows, columns=cols)
    for c in ["date_removed", "date_received", "date_dispositioned"]:
        df[c] = pd.to_datetime(df[c])
    return df.fillna("")


COMPONENTS = pd.DataFrame({"part_number": ["MTR", "BAT"], "name": ["Motor", "Battery"],
                           "subsystem": ["Prop", "Power"], "qty_per_aircraft": [4, 1]})
AIRCRAFT = pd.DataFrame({"aircraft_id": ["AC-1", "AC-2"]})


def closed(rma, pn, finding, mode="", serial=None, removed="2026-01-05"):
    return [rma, "AC-1", pn, serial or f"{pn}-{rma}", removed, "2026-01-07", "2026-01-17",
            "Dispositioned", finding, mode, "", "Scrap" if finding == "Confirmed Failure" else "Return to Stock"]


# ---------- reliability math ----------

def test_mtbf_mtbur_nff_use_unit_hours():
    util = pd.DataFrame({"month": ["2026-01"], "aircraft_id": ["AC-1"], "flight_hours": [1000.0]})
    r = make_returns([closed("R1", "MTR", "Confirmed Failure", "Bearing wear"),
                      closed("R2", "MTR", "Confirmed Failure", "Bearing wear"),
                      closed("R3", "MTR", "No Fault Found"),
                      closed("R4", "MTR", "No Fault Found")])
    rel = component_reliability(r, COMPONENTS, util).set_index("part_number")
    motor = rel.loc["MTR"]
    # 1,000 fleet hours x 4 motors = 4,000 motor-hours
    assert motor["unit_hours"] == 4000
    assert motor["mtbur_hours"] == 1000   # 4,000 h / 4 removals
    assert motor["mtbf_hours"] == 2000    # 4,000 h / 2 confirmed
    assert motor["nff_rate"] == 0.5
    assert motor["failures_per_1000_unit_hours"] == 0.5
    # A part with no returns has no MTBF rather than a divide-by-zero
    assert rel.loc["BAT", "removals"] == 0 and math.isnan(rel.loc["BAT", "mtbf_hours"])


def test_pareto_orders_and_marks_vital_few():
    r = make_returns([closed(f"R{i}", "MTR", "Confirmed Failure", "Bearing wear") for i in range(6)]
                     + [closed(f"S{i}", "BAT", "Confirmed Failure", "Capacity fade") for i in range(3)]
                     + [closed("T1", "BAT", "Confirmed Failure", "Swelling")])
    p = failure_mode_pareto(r, COMPONENTS)
    assert list(p["failure_mode"]) == ["Bearing wear", "Capacity fade", "Swelling"]
    assert list(p["cumulative_share"].round(2)) == [0.6, 0.9, 1.0]
    # Bearing wear starts at 0%, capacity fade starts at 60% (< 80%), swelling starts at 90%
    assert list(p["vital_few"]) == [True, True, False]


def test_poisson_tail_known_values():
    assert poisson_tail(0, 3.0) == 1.0
    assert poisson_tail(1, 2.0) == pytest.approx(1 - math.exp(-2))
    # P(X >= 3 | mean 1) = 1 - e^-1 (1 + 1 + 1/2)
    assert poisson_tail(3, 1.0) == pytest.approx(1 - math.exp(-1) * 2.5)


def _monthly_util(months, hours=1000.0):
    return pd.DataFrame({"month": months, "aircraft_id": "AC-1", "flight_hours": hours})


def test_watch_list_flags_real_spike_not_steady_part():
    months = [str(p) for p in pd.period_range("2026-01", "2026-12", freq="M")]
    util = _monthly_util(months)
    rows = []
    # Battery: 1 removal every month, steady -> must not be flagged
    for i, m in enumerate(months):
        rows.append(closed(f"B{i}", "BAT", "Confirmed Failure", "Capacity fade", removed=f"{m}-10"))
    # Motor: 1 removal per quarter for 9 months, then 5 per month -> must be flagged
    for i, m in enumerate(months[:9:3]):
        rows.append(closed(f"M{i}", "MTR", "Confirmed Failure", "Bearing wear", removed=f"{m}-10"))
    for i, m in enumerate(months[9:]):
        for j in range(5):
            rows.append(closed(f"N{i}{j}", "MTR", "Confirmed Failure", "Bearing wear", removed=f"{m}-1{j}"))
    wl = watch_list(make_returns(rows), COMPONENTS, util, "2026-12-31").set_index("part_number")
    assert wl.loc["MTR", "flagged"]
    assert wl.loc["MTR", "recent_removals"] == 15
    assert not wl.loc["BAT", "flagged"]
    assert wl.attrs["window"] == "2026-10 to 2026-12"


def test_watch_list_ignores_tiny_counts():
    months = [str(p) for p in pd.period_range("2026-01", "2026-12", freq="M")]
    # 0 removals ever, then 2 in the window: big ratio, but too few to alarm on
    rows = [closed("M1", "MTR", "Confirmed Failure", "Bearing wear", removed="2026-11-01"),
            closed("M2", "MTR", "Confirmed Failure", "Bearing wear", removed="2026-12-01")]
    wl = watch_list(make_returns(rows), COMPONENTS, _monthly_util(months), "2026-12-31")
    assert not wl["flagged"].any()


def test_monthly_rate_fills_empty_months():
    util = _monthly_util(["2026-01", "2026-02"], hours=500.0)
    r = make_returns([closed("R1", "MTR", "Confirmed Failure", "Bearing wear", removed="2026-02-03")])
    df = monthly_removal_rate(r, util, "MTR")
    assert list(df["removals"]) == [0, 1]
    assert list(df["rate_per_1000_fh"]) == [0.0, 2.0]


# ---------- returns handling ----------

def test_validation_catches_bad_records():
    good = closed("R1", "MTR", "Confirmed Failure", "Bearing wear")
    bad_dates = closed("R2", "MTR", "Confirmed Failure", "Bearing wear")
    bad_dates[5] = "2026-01-01"  # received before removed
    no_disp = closed("R3", "MTR", "No Fault Found")
    no_disp[11] = ""
    no_mode = closed("R4", "MTR", "Confirmed Failure", "")
    unknown_part = closed("R5", "XYZ", "No Fault Found")
    issues = validate_returns(make_returns([good, bad_dates, no_disp, no_mode, unknown_part]),
                              COMPONENTS, AIRCRAFT)
    by_rma = issues.groupby("rma_id")["issue"].apply(list).to_dict()
    assert "R1" not in by_rma
    assert by_rma["R2"] == ["Received date is before removal date"]
    assert by_rma["R3"] == ["Dispositioned but no disposition recorded"]
    assert by_rma["R4"] == ["Confirmed failure without a failure mode"]
    assert by_rma["R5"] == ["Unknown part number"]


def test_aging_and_backlog():
    rows = [closed("R1", "MTR", "Confirmed Failure", "Bearing wear"),
            ["R2", "AC-1", "MTR", "S2", "2026-01-01", "2026-01-03", None, "In Analysis", "", "", "", ""],
            ["R3", "AC-1", "MTR", "S3", "2026-01-25", None, None, "In Transit", "", "", "", ""]]
    r = make_returns(rows)
    aged = add_aging(r, "2026-01-31").set_index("rma_id")
    assert aged.loc["R1", "turnaround_days"] == 10
    assert aged.loc["R2", "days_open"] == 30
    backlog = open_backlog(r, "2026-01-31", sla_days=14)
    assert list(backlog["rma_id"]) == ["R2", "R3"]  # oldest first
    assert list(backlog["over_sla"]) == [True, False]


def test_repeat_serials_history_in_order():
    r = make_returns([closed("R1", "BAT", "No Fault Found", serial="SN1", removed="2026-01-01"),
                      closed("R2", "BAT", "Confirmed Failure", "Cell imbalance", serial="SN1", removed="2026-03-01"),
                      closed("R3", "BAT", "No Fault Found", serial="SN2")])
    rep = repeat_serials(r)
    assert list(rep["serial_number"]) == ["SN1"]
    assert rep.iloc[0]["history"] == "No Fault Found → Confirmed Failure"


# ---------- end to end on generated data ----------

@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    generate(path)
    return load_dataset(path), path


def test_generated_data_tells_the_planted_stories(demo):
    ds, _ = demo
    wl = watch_list(ds.returns, ds.components, ds.utilization, ds.as_of)
    assert list(wl.loc[wl["flagged"], "part_number"]) == ["ESC-200"]
    assert ROGUE_SERIAL in set(repeat_serials(ds.returns)["serial_number"])
    assert len(validate_returns(ds.returns, ds.components, ds.aircraft)) == 2


def test_generation_is_reproducible(tmp_path):
    generate(tmp_path / "a")
    generate(tmp_path / "b")
    assert (tmp_path / "a" / "returns.csv").read_text() == (tmp_path / "b" / "returns.csv").read_text()


def test_findings_and_report_build(demo, tmp_path):
    ds, _ = demo
    titles = [f.title for f in key_findings(ds)]
    assert any("ESC-200" in t for t in titles)
    out = build_report(ds, tmp_path / "report.html")
    text = out.read_text(encoding="utf-8")
    assert "<svg" in text and "Key findings" in text and "synthetic data" in text
