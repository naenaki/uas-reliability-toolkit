"""Turn the numbers into plain-English findings a stakeholder can act on.

Each finding states what was seen, how big it is, and a recommended next step.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .reliability import (component_reliability, failure_mode_pareto, top_mode_in_window,
                          watch_list)
from .conditions import site_comparison
from .returns import Dataset, open_backlog, repeat_serials, validate_returns
from .weibull import lot_screen, lot_weibull, weibull_by_mode

NFF_ALERT = 0.30  # NFF rate above this suggests a troubleshooting gap
NFF_MIN_COUNT = 3  # ...but only once there are enough NFF returns to mean something


PATTERN_MEANING = {
    "Early-life": "failures concentrate early in a unit's life, the signature of a manufacturing or "
                  "quality escape rather than wear",
    "Wear-out": "failure likelihood rises with hours on the part",
    "Random / not yet clear": "no clear age dependence yet",
}


def _lc(text: str) -> str:
    """Lower-case the first letter for use mid-sentence, but leave acronyms (MOSFET, RF) alone."""
    return text if text[:2].isupper() else text[:1].lower() + text[1:]


def _p(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"


def _ci(lo: float, hi: float) -> str:
    return f"95% CI {lo:.2f}–{hi:.2f}"


@dataclass
class Finding:
    severity: str  # "Action" or "Watch" or "Info"
    title: str
    detail: str
    recommendation: str


def key_findings(ds: Dataset, as_of=None, sla_days: int = 14) -> list[Finding]:
    as_of = pd.Timestamp(as_of) if as_of is not None else ds.as_of
    r, comps, util = ds.returns, ds.components, ds.utilization
    names = dict(zip(comps["part_number"], comps["name"]))
    findings: list[Finding] = []
    bad_lots = pd.DataFrame()
    if ds.has_life_data:
        lots = lot_screen(ds)
        bad_lots = lots[lots["flagged"]]

    # 1. Emerging trends: the most time-sensitive, so they go first
    wl = watch_list(r, comps, util, as_of)
    recent_months = [str(as_of.to_period("M") - i) for i in range(3)]
    for row in wl[wl["flagged"]].itertuples():
        mode, mode_n, total = top_mode_in_window(r, row.part_number, recent_months)
        mode_txt = (f" The leading confirmed mode is {_lc(mode)} ({mode_n} of {total} removals)."
                    if mode else "")
        part_lots = bad_lots[bad_lots["part_number"] == row.part_number]
        if not part_lots.empty and "lot" in r.columns:
            recent = r[(r["part_number"] == row.part_number)
                       & r["date_removed"].dt.to_period("M").astype(str).isin(recent_months)]
            in_lot = recent["lot"].isin(part_lots["lot"]).sum()
            mode_txt += (f" {in_lot} of the {len(recent)} recent removals are from lot "
                         f"{', '.join(part_lots['lot'])} (see lot finding).")
        findings.append(Finding(
            "Action",
            f"{row.name} ({row.part_number}) removals are {row.ratio:.1f}x baseline",
            f"{row.recent_removals} removals in {wl.attrs['window']} against "
            f"{row.expected_removals:.1f} expected from the baseline rate "
            f"({row.recent_rate_per_1000_fh:.2f} vs {row.baseline_rate_per_1000_fh:.2f} per 1,000 FH; "
            f"{_p(row.p_value)}).{mode_txt}",
            "Open a cross-functional investigation with design engineering. Check for recent "
            "changes (supplier lot, firmware, operating conditions) that line up with the start "
            "of the rise, and pull the next returns for teardown first."))

    # 2. Supplier lots that fail early
    for row in bad_lots.itertuples():
        fit = lot_weibull(ds, row.part_number, row.lot)["lot"]
        early = fit["pattern"] == "Early-life"
        findings.append(Finding(
            "Action",
            f"Lot {row.lot} of {names[row.part_number]} fails at {row.ratio:.1f}x the rate of other lots",
            f"{row.failures} confirmed failures in {row.units} units ({row.unit_hours:,} unit hours) against "
            f"{row.expected:.1f} expected from other lots ({_p(row.p_value)}). Weibull shape "
            f"β = {fit['beta']:.2f} ({_ci(fit['beta_lo'], fit['beta_hi'])}): "
            f"{PATTERN_MEANING[fit['pattern']]}. 10% of this lot is expected to fail within "
            f"{fit['b10_life']:,.0f} hours.",
            ("Quarantine remaining stock from this lot and prioritize replacing installed units. Send "
             "failed units to the supplier for root cause and request a corrective action; consider "
             "a screening test or burn-in for incoming lots.") if early else
            ("Hold remaining stock from this lot pending investigation and send failed units to the "
             "supplier for root cause.")))

    # 3. Where most failures come from
    pareto = failure_mode_pareto(r, comps)
    if not pareto.empty:
        top = pareto.head(3)
        share = top["share"].sum()
        names = "; ".join(f"{t.name} {_lc(t.failure_mode)} ({t.failures})" for t in top.itertuples())
        findings.append(Finding(
            "Info",
            f"Top 3 failure modes account for {share:.0%} of confirmed failures",
            f"{names}. {int(pareto['vital_few'].sum())} of {len(pareto)} modes make up 80% of failures.",
            "Prioritize corrective actions on these modes for the largest reliability gain."))

    # 4. Wear-out modes: candidates for a scheduled replacement interval
    if ds.has_life_data:
        wb = weibull_by_mode(ds)
        for row in wb[wb["pattern"] == "Wear-out"].itertuples():
            findings.append(Finding(
                "Watch",
                f"{row.name} {_lc(row.failure_mode)} is a wear-out mode (β = {row.beta:.1f})",
                f"Failure likelihood rises with hours on the part ({_ci(row.beta_lo, row.beta_hi)}; "
                f"{row.n_failures} failures, {row.n_suspensions} units still flying or removed for "
                f"other reasons). B10 life is {row.b10_life:,.0f} unit hours: 10% of units fail "
                f"from this mode by then. Removals will keep rising as the fleet ages.",
                f"Evaluate a scheduled inspection or replacement interval near {row.b10_life:,.0f} "
                f"hours, weighing part cost against unscheduled removals and downtime."))

    # 5. Site / operating-environment effects
    if ds.has_sites:
        sc = site_comparison(ds)
        for row in sc[sc["flagged"]].itertuples():
            climate = f", {row.climate.lower()}" if isinstance(getattr(row, "climate", None), str) else ""
            findings.append(Finding(
                "Watch",
                f"{row.name} {_lc(row.failure_mode)} is {row.ratio:.1f}x higher at {row.site}{climate}",
                f"{row.failures} confirmed failures against {row.expected:.1f} expected at the rate "
                f"seen elsewhere in the fleet ({row.rate_per_1000_fh:.2f} vs "
                f"{row.rest_rate_per_1000_fh:.2f} per 1,000 FH; {_p(row.p_value)}).",
                f"Review environmental exposure and local practices at {row.site}. Options include a "
                f"site-specific inspection interval or a protective change (e.g. sealing, coatings, "
                f"covers). Re-check the site rate 3 months after the change."))

    # 6. No Fault Found: parts pulled that weren't broken
    rel = component_reliability(r, comps, util)
    for row in rel[(rel["nff_rate"] > NFF_ALERT) & (rel["nff"] >= NFF_MIN_COUNT)].itertuples():
        findings.append(Finding(
            "Watch",
            f"{row.name} ({row.part_number}) No-Fault-Found rate is {row.nff_rate:.0%}",
            f"{row.nff} of {row.nff + row.confirmed} closed returns tested good. MTBUR is "
            f"{row.mtbur_hours:,.0f} h but MTBF is {row.mtbf_hours:,.0f} h, so many removals "
            f"aren't real failures.",
            "Review the field troubleshooting procedure for this part. Add a verification "
            "step before removal (reseat connectors, run built-in test, recheck the fault) "
            "to avoid unnecessary swaps, shipping and spares use."))

    # 7. Rogue units
    for row in repeat_serials(r).itertuples():
        findings.append(Finding(
            "Action" if row.returns >= 3 else "Watch",
            f"Serial {row.serial_number} has been returned {row.returns} times",
            f"History: {row.history}. Installed on {row.aircraft}.",
            "Quarantine the unit. Consider a rule that a serial with 2 NFF returns is not "
            "returned to stock without extended testing."))

    # 8. Backlog / turnaround
    backlog = open_backlog(r, as_of, sla_days)
    over = backlog[backlog["over_sla"]]
    if len(over):
        findings.append(Finding(
            "Watch",
            f"{len(over)} of {len(backlog)} open returns are past the {sla_days}-day SLA",
            f"Oldest is {over.iloc[0]['rma_id']} ({over.iloc[0]['part_number']}) at "
            f"{int(over.iloc[0]['days_open'])} days since removal.",
            "Review blockers in the next returns stand-up. Aged returns delay failure-mode "
            "data that the watch list depends on."))

    # 9. Data quality
    issues = validate_returns(r, comps, ds.aircraft)
    if len(issues):
        findings.append(Finding(
            "Info",
            f"{len(issues)} record(s) failed data validation",
            "; ".join(f"{i.rma_id}: {i.issue.lower()}" for i in issues.itertuples()) + ".",
            "Correct at the source. These records are included in counts but may skew "
            "turnaround and disposition metrics."))

    return findings
