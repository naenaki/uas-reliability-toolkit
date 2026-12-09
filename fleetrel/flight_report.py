"""HTML report for the real-flight health screening."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from .flightlogs import METRICS, OUTLIER_Z, REVIEW_URL
from .report import CSS, GRAY, MUTED, TEXT, _clean_axes, _export, _table, plt

ORANGE = "#f47230"


def outlier_limit(values: pd.Series, direction: str, z: float = OUTLIER_Z) -> float:
    """The metric value where the modified z-score crosses the cut-off."""
    v = values.dropna()
    med = v.median()
    mad = (v - med).abs().median()
    step = z * mad / 0.6745
    return med + step if direction == "high" else med - step


def chart_metrics(df: pd.DataFrame, img_dir) -> str:
    """Small multiples: one strip per metric, each dot a real flight."""
    cols = [c for c in METRICS if df[c].notna().sum() >= 5]
    fig, axes = plt.subplots(len(cols), 1, figsize=(8, 0.95 * len(cols) + 0.6))
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, col in zip(axes, cols):
        label, unit, direction, _ = METRICS[col]
        v = df[col]
        ok = v.notna()
        flagged = df["flags"].fillna("").str.contains(col, regex=False) & ok
        jitter = rng.uniform(-0.25, 0.25, len(df))
        ax.scatter(v[ok & ~flagged], jitter[ok & ~flagged], s=40, color=GRAY, edgecolor="white", linewidth=1.5, zorder=2)
        ax.scatter(v[flagged], jitter[flagged], s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
        med = v.median()
        ax.axvline(med, color=MUTED, linewidth=1)
        lim = outlier_limit(v, direction)
        ax.axvline(lim, color=MUTED, linewidth=1, linestyle="--")
        ax.set_yticks([])
        ax.set_ylim(-0.6, 0.6)
        ax.set_title(f"{label}{f' ({unit})' if unit else ''}  ·  bad = {direction}", loc="left", fontsize=9, color=TEXT)
        _clean_axes(ax)
        ax.spines["left"].set_visible(False)
    fig.suptitle("Each dot is one real flight. Solid line = median, dashed = outlier limit, orange = flagged",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    return _export(fig, "flight_metrics", img_dir)


def flight_findings(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    out = []
    for col, (label, unit, direction, parts) in METRICS.items():
        v = df[col].dropna()
        if len(v) < 5:
            continue
        flagged = df[df["flags"].fillna("").str.contains(col, regex=False)]
        if flagged.empty:
            continue
        worst = flagged[col].max() if direction == "high" else flagged[col].min()
        u = f" {unit}" if unit else ""
        out.append((
            f"{len(flagged)} of {len(v)} flights are {label.lower()} outliers",
            f"Fleet median {v.median():.2f}{u}; outlier limit {outlier_limit(v, direction):.2f}{u}; "
            f"worst flight {worst:.2f}{u}.",
            f"Symptom points to: {parts}. Inspect before the next flight rather than waiting for a "
            f"failure; if confirmed, the part becomes a field return with this flight log attached as evidence."))
    return out


def build_flight_report(df: pd.DataFrame, out_path, img_dir=None) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Path(img_dir) if img_dir else None
    if img:
        img.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["flags"] = df["flags"].fillna("")

    kpis = [(f"{len(df)}", "Real flights screened"),
            (f"{df['armed_minutes'].sum() / 60:.1f} h", "Armed flight time"),
            (f"{df['sys_hw'].nunique()}", "Flight-controller types"),
            (f"{(df['n_flags'] > 0).sum()}", "Flights with ≥1 flag")]
    kpi_html = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{html.escape(l)}</div></div>"
                       for v, l in kpis)
    find_html = "".join(
        f"<div class='finding Watch'><p><span class='tag'>Watch</span><b>{html.escape(t)}</b></p>"
        f"<p>{html.escape(d)}</p><p class='rec'><b>Recommendation:</b> {html.escape(r)}</p></div>"
        for t, d, r in flight_findings(df)) or "<p class='muted'>No outliers.</p>"

    flagged = df[df["n_flags"] > 0].sort_values("n_flags", ascending=False)
    flagged_tbl = pd.DataFrame({
        "Flight (opens PX4 Flight Review)": [f"<a href='{REVIEW_URL.format(i)}'>{i[:8]}…</a>" for i in flagged["log_id"]],
        "Date": flagged["log_date"], "Hardware": flagged["sys_hw"], "Firmware": flagged["ver_sw_release"],
        "Armed min": flagged["armed_minutes"],
        "Flags": [", ".join(METRICS[f.strip()][0] for f in s.split(",") if f.strip()) for s in flagged["flags"]]})
    flagged_html = flagged_tbl.to_html(index=False, escape=False, classes="tbl", border=0) if len(flagged) else \
        "<p class='muted'>None.</p>"

    mapping = pd.DataFrame([{"Health indicator": lbl, "Bad direction": d, "Points to": parts}
                            for lbl, _, d, parts in METRICS.values()])
    dq = df[df.get("data_issues", pd.Series("", index=df.index)).fillna("") != ""]
    dq_html = _table(pd.DataFrame({"Flight": dq["log_id"].str[:8] + "…", "Excluded value": dq["data_issues"]}),
                     "No implausible values found.") if "data_issues" in df else "<p class='muted'>Not recorded.</p>"
    shown = ["log_date", "sys_hw", "armed_minutes"] + list(METRICS) + ["flags"]
    all_tbl = df[shown].round(3)

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Real-World Flight Health Screening</title><style>{CSS} a{{color:#1d64b3}}</style></head><body>
<h1>Real-World Flight Health Screening</h1>
<div class="muted">PX4 ULog files · modified z-score outliers (|z| &gt; {OUTLIER_Z})</div>
<div class="banner"><b>Real flights.</b> Randomly sampled public logs that the PX4 community uploaded to
PX4 Flight Review: real multirotors, 2025 onward, 5–60 min, no simulators. They come from many different
operators and setups, so this is a mixed population rather than one fleet. Outliers point to individual
aircraft worth a closer look. Only computed metrics are stored: no positions, descriptions or vehicle IDs.</div>
<div class="kpis">{kpi_html}</div>

<h2>Why screen flight logs?</h2>
<p>Most field returns start as a symptom in flight. Catching the symptom early means the part is inspected
on the ground instead of failing in the air, and the flight log becomes evidence for the failure analysis.
Each indicator maps to the parts it implicates:</p>
{_table(mapping)}

<h2>Findings</h2>{find_html}

<h2>Every flight, every indicator</h2>
<p class="muted">PX4's docs give few hard limits, so each flight is benchmarked against the other flights:
modified z-score = 0.6745 × (value − median) / MAD. Median and MAD resist being dragged by the outliers
themselves.</p>
<div class="chart">{chart_metrics(df, img)}</div>

<h2>Flagged flights</h2>
<p class="muted">Click a flight to open the original log in PX4 Flight Review and check the result yourself.</p>
{flagged_html}

<h2>Data quality</h2>
<p class="muted">Real logs come from real setups, some misconfigured. Physically implausible values were
excluded from the benchmark rather than allowed to distort it:</p>
{dq_html}

<h2>All screened flights</h2>{_table(all_tbl)}

<h2>How the indicators are computed</h2>
<ul class="muted" style="font-size:14px">
<li><b>Vibration:</b> 95th percentile of <code>vehicle_imu_status.accel_vibration_metric</code> while armed, worst IMU.</li>
<li><b>Lowest cell voltage:</b> 1st percentile of pack voltage ÷ cell count while armed (ignores single glitches).</li>
<li><b>Cell imbalance:</b> maximum <code>max_cell_voltage_delta</code> reported by the battery (only smart batteries report it).</li>
<li><b>Internal resistance:</b> median slope of voltage vs. current over short windows (Ohm's law, V drop = I × R). Rising resistance is a classic battery aging sign.</li>
<li><b>GPS:</b> minimum satellites used and 95th percentile horizontal error with a 3D fix while armed.</li>
<li><b>Motor imbalance:</b> (highest − lowest average motor command) ÷ mean. One motor working harder points to a weak motor/ESC, damaged prop, or off-center payload.</li>
</ul>
<p class="muted" style="margin-top:40px">Generated by uas-reliability-toolkit (fleetrel flightlogs).</p>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
