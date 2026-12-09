"""Turn the numbers into plain-English findings a stakeholder can act on.

Each finding states what was seen, how big it is, and a recommended next step.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .reliability import (component_reliability, failure_mode_pareto, top_mode_in_window,
                          watch_list)
from .returns import Dataset, open_backlog, repeat_serials, validate_returns

NFF_ALERT = 0.30  # NFF rate above this suggests a troubleshooting gap
NFF_MIN_COUNT = 3  # ...but only once there are enough NFF returns to mean something


@dataclass
class Finding:
    severity: str  # "Action" or "Watch" or "Info"
    title: str
    detail: str
    recommendation: str


def key_findings(ds: Dataset, as_of=None, sla_days: int = 14) -> list[Finding]:
    as_of = pd.Timestamp(as_of) if as_of is not None else ds.as_of
    r, comps, util = ds.returns, ds.components, ds.utilization
    findings: list[Finding] = []

    # 1. Emerging trends: the most time-sensitive, so they go first
    wl = watch_list(r, comps, util, as_of)
    recent_months = [str(as_of.to_period("M") - i) for i in range(3)]
    for row in wl[wl["flagged"]].itertuples():
        mode, mode_n, total = top_mode_in_window(r, row.part_number, recent_months)
        mode_txt = (f" The leading confirmed mode is {mode.lower()} ({mode_n} of {total} removals)."
                    if mode else "")
        findings.append(Finding(
            "Action",
            f"{row.name} ({row.part_number}) removals are {row.ratio:.1f}x baseline",
            f"{row.recent_removals} removals in {wl.attrs['window']} against "
            f"{row.expected_removals:.1f} expected from the baseline rate "
            f"({row.recent_rate_per_1000_fh:.2f} vs {row.baseline_rate_per_1000_fh:.2f} per 1,000 FH; "
            f"p = {row.p_value:.4f}).{mode_txt}",
            "Open a cross-functional investigation with design engineering. Check for recent "
            "changes (supplier lot, firmware, operating conditions) that line up with the start "
            "of the rise, and pull the next returns for teardown first."))

    # 2. Where most failures come from
    pareto = failure_mode_pareto(r, comps)
    if not pareto.empty:
        top = pareto.head(3)
        share = top["share"].sum()
        names = "; ".join(f"{t.name} {t.failure_mode.lower()} ({t.failures})" for t in top.itertuples())
        findings.append(Finding(
            "Info",
            f"Top 3 failure modes account for {share:.0%} of confirmed failures",
            f"{names}. {int(pareto['vital_few'].sum())} of {len(pareto)} modes make up 80% of failures.",
            "Prioritize corrective actions on these modes for the largest reliability gain."))

    # 3. No Fault Found: parts pulled that weren't broken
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

    # 4. Rogue units
    for row in repeat_serials(r).itertuples():
        findings.append(Finding(
            "Action" if row.returns >= 3 else "Watch",
            f"Serial {row.serial_number} has been returned {row.returns} times",
            f"History: {row.history}. Installed on {row.aircraft}.",
            "Quarantine the unit. Consider a rule that a serial with 2 NFF returns is not "
            "returned to stock without extended testing."))

    # 5. Backlog / turnaround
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

    # 6. Data quality
    issues = validate_returns(r, comps, ds.aircraft)
    if len(issues):
        findings.append(Finding(
            "Info",
            f"{len(issues)} record(s) failed data validation",
            "; ".join(f"{i.rma_id}: {i.issue.lower()}" for i in issues.itertuples()) + ".",
            "Correct at the source. These records are included in counts but may skew "
            "turnaround and disposition metrics."))

    return findings
