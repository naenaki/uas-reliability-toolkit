"""Build a single-file HTML reliability report (charts embedded as SVG, no external files)."""
from __future__ import annotations

import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .insights import NFF_ALERT, NFF_MIN_COUNT, key_findings  # noqa: E402
from .reliability import component_reliability, failure_mode_pareto, monthly_removal_rate, watch_list  # noqa: E402
from .conditions import site_comparison  # noqa: E402
from .returns import Dataset, add_aging, open_backlog, repeat_serials, validate_returns  # noqa: E402
from .weibull import lot_screen, lot_weibull, unreliability, weibull_by_mode  # noqa: E402

BLUE = "#257de0"
GRAY = "#c4c4c4"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
MIN_PLOT_HOURS = 500

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": TEXT,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "svg.fonttype": "none",
})


def _clean_axes(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _export(fig, name: str, img_dir: Path | None) -> str:
    """Return the figure as inline SVG; optionally also save a PNG (for the README)."""
    if img_dir is not None:
        fig.savefig(img_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]


def chart_trend(ds: Dataset, part_number: str, name: str, window_start: str, img_dir) -> str:
    df = monthly_removal_rate(ds.returns, ds.utilization, part_number)
    baseline = df.loc[df["month"] < window_start]
    base_rate = baseline["removals"].sum() / baseline["fleet_hours"].sum() * 1000
    # Months with few flight hours give wild rates (1 removal / 100 h = 10 per 1,000 FH),
    # so they are left off the chart. They still count toward the baseline totals.
    df = df[df["fleet_hours"] >= MIN_PLOT_HOURS]
    x = pd.PeriodIndex(df["month"], freq="M").to_timestamp()

    fig, ax = plt.subplots(figsize=(8, 3))
    start = pd.Period(window_start, freq="M").to_timestamp()
    ax.axvspan(start - pd.Timedelta(days=15), x.max() + pd.Timedelta(days=15),
               color=BLUE, alpha=0.07, linewidth=0)
    ax.axhline(base_rate, color=MUTED, linewidth=1, linestyle="--")
    ax.plot(x, df["rate_per_1000_fh"], color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.text(x.min(), base_rate, f"  baseline {base_rate:.2f}", va="bottom", color=MUTED, fontsize=9)
    ax.text(start, ax.get_ylim()[1], " recent window", va="top", color=MUTED, fontsize=9)
    ax.set_ylabel("Removals per 1,000 FH")
    ax.set_xlabel(f"Months with < {MIN_PLOT_HOURS} fleet flight hours omitted (too few hours for a stable rate)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title(f"{name} ({part_number}): monthly removal rate", loc="left", fontsize=11)
    _clean_axes(ax, "y")
    return _export(fig, f"trend_{part_number}", img_dir)


def chart_pareto(pareto: pd.DataFrame, img_dir) -> str:
    top = pareto.head(10).iloc[::-1]  # largest at the top
    labels = [f"{n}: {m}" for n, m in zip(top["name"], top["failure_mode"])]
    colors = [BLUE if v else GRAY for v in top["vital_few"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels, top["failures"], color=colors, height=0.7)
    for i, (n, cum) in enumerate(zip(top["failures"], top["cumulative_share"])):
        ax.text(n, i, f"  {n}  (cum. {cum:.0%})", va="center", color=MUTED, fontsize=9)
    ax.set_xlabel("Confirmed failures")
    ax.set_title("Failure-mode Pareto: blue = vital few (first 80% of failures)", loc="left", fontsize=11)
    ax.set_xlim(0, top["failures"].max() * 1.35)
    _clean_axes(ax)
    return _export(fig, "pareto", img_dir)


def chart_component_rates(rel: pd.DataFrame, img_dir) -> str:
    df = rel.sort_values("failures_per_1000_unit_hours")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(df["name"], df["failures_per_1000_unit_hours"], color=BLUE, height=0.7)
    for i, (v, mtbf) in enumerate(zip(df["failures_per_1000_unit_hours"], df["mtbf_hours"])):
        ax.text(v, i, f"  {v:.2f}  (MTBF {mtbf:,.0f} h)", va="center", color=MUTED, fontsize=9)
    ax.set_xlabel("Confirmed failures per 1,000 unit flight hours")
    ax.set_title("Failure rate by component", loc="left", fontsize=11)
    ax.set_xlim(0, df["failures_per_1000_unit_hours"].max() * 1.45)
    _clean_axes(ax)
    return _export(fig, "failure_rate", img_dir)


def chart_nff(rel: pd.DataFrame, img_dir) -> str:
    df = rel.sort_values("nff_rate")
    alert = (df["nff_rate"] > NFF_ALERT) & (df["nff"] >= NFF_MIN_COUNT)  # same rule as the findings
    threshold = NFF_ALERT
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(df["name"], df["nff_rate"] * 100, color=[BLUE if a else GRAY for a in alert], height=0.7)
    ax.axvline(threshold * 100, color=MUTED, linewidth=1, linestyle="--")
    for i, (v, nff, conf) in enumerate(zip(df["nff_rate"], df["nff"], df["confirmed"])):
        ax.text(v * 100 + 1, i, f"{v:.0%}  ({nff} of {nff + conf})", va="center", color=MUTED, fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlabel(f"No-Fault-Found rate (%)  ·  dashed line = {threshold:.0%} alert threshold  ·  "
                  f"blue = above threshold with {NFF_MIN_COUNT}+ NFF returns")
    ax.set_title("No-Fault-Found rate by component", loc="left", fontsize=11)
    ax.set_xlim(0, max(df["nff_rate"].max() * 100 * 1.4, threshold * 130))
    _clean_axes(ax)
    return _export(fig, "nff_rate", img_dir)


SERIES = ["#257de0", "#f47230", "#00b894"]  # fixed categorical order: blue, orange, aqua


def _life_curves(ax, curves, max_hours):
    """curves: list of (label, fit dict). Plots % of units failed vs hours on the unit."""
    hours = np.linspace(1, max_hours, 300)
    for (label, fit), color in zip(curves, SERIES):
        pct = unreliability(fit["beta"], fit["eta"], hours) * 100
        ax.plot(hours, pct, color=color, linewidth=2, label=f"{label} (β = {fit['beta']:.2f})")
        ax.text(hours[-1], pct[-1], f"  {label}", color=TEXT, fontsize=9, va="center")
    ax.set_xlabel("Hours on the unit")
    ax.set_ylabel("% of units failed")
    ax.set_xlim(0, max_hours * 1.3)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    _clean_axes(ax, "y")


def chart_lot(ds: Dataset, part_number: str, lot: str, name: str, img_dir) -> str:
    fits = lot_weibull(ds, part_number, lot)
    curves = [(f"Lot {lot}", fits["lot"])] + ([("All other lots", fits["others"])] if fits["others"] else [])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    _life_curves(ax, curves, 1000)
    ax.set_title(f"{name}: lot {lot} vs other lots (Weibull fit, all confirmed failures)",
                 loc="left", fontsize=11)
    return _export(fig, f"lot_{lot}", img_dir)


def chart_wearout(wb: pd.DataFrame, img_dir) -> str:
    wear = wb[wb["pattern"] == "Wear-out"].head(3)
    curves = [(f"{r.name}: {r.failure_mode}", r._asdict()) for r in wear.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    _life_curves(ax, curves, 2000)
    for (label, fit), color in zip(curves, SERIES):
        ax.plot([fit["b10_life"]], [10], marker="o", markersize=7, color=color,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.axhline(10, color=MUTED, linewidth=0.8, linestyle="--")
    ax.text(0, 10, " 10% failed (B10 life at dots)", color=MUTED, fontsize=8, va="bottom")
    ax.set_title("Wear-out modes: failures climb with hours on the part", loc="left", fontsize=11)
    return _export(fig, "wearout", img_dir)


def chart_sites(sc: pd.DataFrame, img_dir) -> str:
    """Heatmap: each site's failure rate relative to the rest of the fleet, per failure mode."""
    df = sc.assign(label=sc["name"] + ": " + sc["failure_mode"])
    grid = df.pivot(index="label", columns="site", values="ratio")
    flagged = df.pivot(index="label", columns="site", values="flagged")
    order = df.groupby("label")["ratio"].max().sort_values(ascending=False).index
    grid, flagged = grid.loc[order], flagged.loc[order]
    # log2 so that 2x higher and 2x lower are equally far from "same as fleet"
    values = np.log2(grid.replace(0, 0.25).clip(0.25, 8).astype(float))

    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#e8e8e8", "#f47230"])
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(grid) + 1.2))
    ax.imshow(values, cmap=cmap, vmin=-3, vmax=3, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            txt = "∞" if np.isinf(v) else f"{v:.1f}×"
            ax.text(j, i, txt + (" ◆" if flagged.iat[i, j] else ""), ha="center", va="center",
                    fontsize=8, color=TEXT, fontweight="bold" if flagged.iat[i, j] else "normal")
    ax.set_xticks(range(grid.shape[1]), grid.columns)
    ax.set_yticks(range(grid.shape[0]), grid.index, fontsize=8)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Failure rate vs. rest of fleet (orange = higher, blue = lower, ◆ = flagged)",
                 loc="left", fontsize=11, pad=24)
    return _export(fig, "sites", img_dir)


def _table(df: pd.DataFrame, empty_msg: str = "None.") -> str:
    if df.empty:
        return f"<p class='muted'>{html.escape(empty_msg)}</p>"
    return df.to_html(index=False, classes="tbl", border=0, na_rep="–", float_format=lambda v: f"{v:,.2f}")


CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;max-width:1000px;
 margin:0 auto;padding:32px 24px;line-height:1.45;background:#fff}
h1{font-size:26px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 10px;border-bottom:1px solid #e6e6e6;padding-bottom:6px}
.muted{color:#666} .banner{background:#fff6e0;border:1px solid #f2d48a;padding:8px 12px;border-radius:6px;margin:16px 0;font-size:14px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}
.kpi{border:1px solid #e6e6e6;border-radius:8px;padding:12px} .kpi .v{font-size:24px;font-weight:600} .kpi .l{font-size:13px;color:#666}
.finding{border:1px solid #e6e6e6;border-left-width:4px;border-radius:6px;padding:10px 14px;margin:10px 0}
.finding.Action{border-left-color:#d03b3b} .finding.Watch{border-left-color:#e0a100} .finding.Info{border-left-color:#257de0}
.tag{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;margin-right:8px}
.finding.Action .tag{color:#b02a2a} .finding.Watch .tag{color:#8a6300} .finding.Info .tag{color:#1d64b3}
.finding p{margin:4px 0;font-size:14px} .rec{color:#333} .rec b{font-weight:600}
.tbl{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
.tbl th{text-align:left;border-bottom:2px solid #ccc;padding:6px 8px;color:#444}
.tbl td{border-bottom:1px solid #eee;padding:5px 8px}
svg{max-width:100%;height:auto} .chart{margin:12px 0 24px}
"""


def _life_sections(ds: Dataset, img) -> str:
    """Weibull, lot and site sections. Only shown when the data supports them."""
    parts = []
    names = dict(zip(ds.components["part_number"], ds.components["name"]))
    if ds.has_life_data:
        wb = weibull_by_mode(ds)
        wb_tbl = pd.DataFrame({
            "Component": wb["name"], "Failure mode": wb["failure_mode"], "Failures": wb["n_failures"],
            "Suspensions": wb["n_suspensions"], "β": wb["beta"].map("{:.2f}".format),
            "β 95% CI": [f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(wb["beta_lo"], wb["beta_hi"])],
            "B10 life (h)": wb["b10_life"].map("{:,.0f}".format), "Pattern": wb["pattern"]})
        parts.append(f"""<h2>Life analysis (Weibull)</h2>
<p class="muted">How failure likelihood changes with hours on the part. β &lt; 1: early-life (quality escape);
β ≈ 1: random (handling, environment); β &gt; 1: wear-out (candidate for scheduled replacement). A pattern is
only assigned when the whole 95% interval agrees. Fit by maximum likelihood, counting units still flying as
suspensions. B10 life = hours by which 10% of units fail from that mode.</p>
<div class="chart">{chart_wearout(wb, img)}</div>{_table(wb_tbl)}""")

        lots = lot_screen(ds)
        flagged = lots[lots["flagged"]]
        charts = "".join(f"<div class=\"chart\">{chart_lot(ds, r.part_number, r.lot, names[r.part_number], img)}</div>"
                         for r in flagged.itertuples())
        lot_tbl = lots.head(max(5, len(flagged))).assign(
            p_value=lambda d: d["p_value"].map(lambda v: "–" if pd.isna(v) else ("<0.0001" if v < 1e-4 else f"{v:.4f}")),
            flagged=lambda d: d["flagged"].map({True: "YES", False: ""}))
        parts.append(f"""<h2>Supplier lots</h2>
<p class="muted">Each lot's failure rate per unit hour compared with all other lots of the same part.
Flagged at ≥2× with 3+ failures and significance after Bonferroni correction. Top lots by ratio shown.</p>
{charts}{_table(lot_tbl)}""")

    if ds.has_sites:
        sc = site_comparison(ds)
        if not sc.empty:
            sc_tbl = sc[sc["flagged"]][["name", "failure_mode", "site", "climate", "failures", "expected",
                                        "rate_per_1000_fh", "rest_rate_per_1000_fh", "ratio"]]
            parts.append(f"""<h2>Sites and operating conditions</h2>
<p class="muted">Confirmed failures per 1,000 FH at each site compared with the rest of the fleet, for every
failure mode with 3+ failures. Big ratios on small counts are common by chance; only ◆ cells passed the
significance test.</p>
<div class="chart">{chart_sites(sc, img)}</div>{_table(sc_tbl, "No site differences passed the significance test.")}""")
    return "\n".join(parts)


def build_report(ds: Dataset, out_path: str | Path, as_of=None, sla_days: int = 14,
                 img_dir: str | Path | None = None) -> Path:
    as_of = pd.Timestamp(as_of) if as_of is not None else ds.as_of
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Path(img_dir) if img_dir else None
    if img:
        img.mkdir(parents=True, exist_ok=True)

    r, comps, util = ds.returns, ds.components, ds.utilization
    rel = component_reliability(r, comps, util)
    pareto = failure_mode_pareto(r, comps)
    wl = watch_list(r, comps, util, as_of)
    backlog = open_backlog(r, as_of, sla_days)
    aged = add_aging(r, as_of)
    findings = key_findings(ds, as_of, sla_days)
    issues = validate_returns(r, comps, ds.aircraft)

    closed = r[r["status"] == "Dispositioned"]
    kpis = [
        (f"{ds.aircraft['aircraft_id'].nunique()}", "Aircraft in fleet"),
        (f"{util['flight_hours'].sum():,.0f}", "Fleet flight hours"),
        (f"{len(r)}", "Field returns"),
        (f"{(closed['finding'] == 'Confirmed Failure').sum()}", "Confirmed failures"),
        (f"{(closed['finding'] == 'No Fault Found').mean():.0%}", "Overall NFF rate"),
        (f"{aged['turnaround_days'].median():.0f} days", "Median analysis turnaround"),
        (f"{len(backlog)}", "Open returns"),
        (f"{int(backlog['over_sla'].sum())}", f"Open > {sla_days}-day SLA"),
    ]
    kpi_html = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{html.escape(l)}</div></div>"
                       for v, l in kpis)

    finding_html = "".join(
        f"<div class='finding {f.severity}'><p><span class='tag'>{f.severity}</span><b>{html.escape(f.title)}</b></p>"
        f"<p>{html.escape(f.detail)}</p><p class='rec'><b>Recommendation:</b> {html.escape(f.recommendation)}</p></div>"
        for f in findings)

    window_start = wl.attrs["window"].split(" to ")[0]
    flagged = wl[wl["flagged"]]
    trend_parts = flagged if not flagged.empty else wl.head(1)
    trend_html = "".join(f"<div class='chart'>{chart_trend(ds, p.part_number, p.name, window_start, img)}</div>"
                         for p in trend_parts.itertuples())

    rel_tbl = rel[["part_number", "name", "qty_per_aircraft", "removals", "confirmed", "nff",
                   "nff_rate", "mtbur_hours", "mtbf_hours", "failures_per_1000_unit_hours"]].rename(columns={
        "part_number": "Part", "name": "Component", "qty_per_aircraft": "Qty/AC", "removals": "Removals",
        "confirmed": "Confirmed", "nff": "NFF", "nff_rate": "NFF rate", "mtbur_hours": "MTBUR (h)",
        "mtbf_hours": "MTBF (h)", "failures_per_1000_unit_hours": "Failures / 1k unit-h"})
    rel_tbl["NFF rate"] = rel_tbl["NFF rate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "–")
    rel_tbl["MTBUR (h)"] = rel_tbl["MTBUR (h)"].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "–")
    rel_tbl["MTBF (h)"] = rel_tbl["MTBF (h)"].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "–")

    wl_tbl = wl[["part_number", "name", "recent_removals", "expected_removals", "ratio", "p_value", "flagged"]].rename(
        columns={"part_number": "Part", "name": "Component", "recent_removals": "Recent removals",
                 "expected_removals": "Expected", "ratio": "Ratio", "p_value": "p-value", "flagged": "Flagged"})
    wl_tbl["p-value"] = wl_tbl["p-value"].map(lambda v: "–" if pd.isna(v) else ("<0.0001" if v < 1e-4 else f"{v:.4f}"))
    wl_tbl["Flagged"] = wl_tbl["Flagged"].map({True: "YES", False: ""})

    bl_tbl = backlog[["rma_id", "part_number", "aircraft_id", "status", "date_removed", "days_open", "over_sla"]].copy()
    bl_tbl["date_removed"] = bl_tbl["date_removed"].dt.strftime("%Y-%m-%d")
    bl_tbl["days_open"] = bl_tbl["days_open"].astype(int)
    bl_tbl["over_sla"] = bl_tbl["over_sla"].map({True: "Over SLA", False: ""})
    bl_tbl.columns = ["RMA", "Part", "Aircraft", "Status", "Removed", "Days open", "SLA"]

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UAS Fleet Reliability Report</title><style>{CSS}</style></head><body>
<h1>UAS Fleet Reliability Report</h1>
<div class="muted">Data as of {as_of:%Y-%m-%d} · Trend window {html.escape(wl.attrs['window'])} · SLA {sla_days} days</div>
<div class="banner"><b>Demo report on synthetic data.</b> All aircraft, parts and returns are generated
by <code>fleetrel generate</code> and do not describe any real fleet.</div>
<div class="kpis">{kpi_html}</div>

<h2>Key findings</h2>{finding_html}

<h2>Emerging trends</h2>
<p class="muted">Each part's removal rate over the last 3 months versus its own history. A part is flagged
when the rise is at least 1.5x, has 3+ removals, and is statistically unlikely to be chance
(Poisson test, Bonferroni-corrected across all parts).</p>
{trend_html}{_table(wl_tbl)}

<h2>Where failures come from</h2>
<div class="chart">{chart_pareto(pareto, img)}</div>
<div class="chart">{chart_component_rates(rel, img)}</div>

{_life_sections(ds, img)}

<h2>No Fault Found</h2>
<p class="muted">Parts removed in the field that tested good. A high rate points to a troubleshooting or
procedure gap and costs shipping, spares and aircraft downtime.</p>
<div class="chart">{chart_nff(rel, img)}</div>

<h2>Component reliability</h2>
<p class="muted">MTBUR counts every removal; MTBF counts confirmed failures only. Unit hours = fleet hours × quantity per aircraft.</p>
{_table(rel_tbl)}

<h2>Open returns backlog</h2>{_table(bl_tbl, "No open returns.")}

<h2>Repeat serial numbers</h2>{_table(repeat_serials(r), "No serial numbers returned more than once.")}

<h2>Data quality</h2>{_table(issues, "All records passed validation.")}

<p class="muted" style="margin-top:40px">Generated by uas-reliability-toolkit (fleetrel).</p>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
