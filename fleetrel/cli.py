"""Command-line interface.

    python -m fleetrel generate --out data
    python -m fleetrel validate --data data
    python -m fleetrel analyze  --data data
    python -m fleetrel report   --data data --out reports/reliability_report.html
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .generate import generate
from .insights import key_findings
from .reliability import component_reliability
from .report import build_report
from .returns import load_dataset, validate_returns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fleetrel", description="UAS field-return and reliability toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="create a synthetic demo dataset")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=None)

    for name, help_text in [("validate", "check returns data for quality problems"),
                            ("analyze", "print key findings and component metrics"),
                            ("report", "build the HTML reliability report")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--data", default="data")
        p.add_argument("--as-of", default=None, help="reporting date (default: latest removal)")
        p.add_argument("--sla-days", type=int, default=14)
        if name == "report":
            p.add_argument("--out", default="reports/reliability_report.html")
            p.add_argument("--img-dir", default=None, help="also save charts as PNG here")

    args = parser.parse_args(argv)

    if args.command == "generate":
        out = generate(args.out, **({"seed": args.seed} if args.seed is not None else {}))
        print(f"Synthetic dataset written to {out}/")
        return 0

    ds = load_dataset(args.data)

    if args.command == "validate":
        issues = validate_returns(ds.returns, ds.components, ds.aircraft)
        if issues.empty:
            print(f"All {len(ds.returns)} records passed validation.")
            return 0
        print(issues.to_string(index=False))
        return 1  # non-zero so this can gate a pipeline

    if args.command == "analyze":
        for f in key_findings(ds, args.as_of, args.sla_days):
            print(f"[{f.severity.upper()}] {f.title}\n    {f.detail}\n    -> {f.recommendation}\n")
        rel = component_reliability(ds.returns, ds.components, ds.utilization)
        with pd.option_context("display.width", 200):
            print(rel[["part_number", "name", "removals", "confirmed", "nff_rate",
                       "mtbur_hours", "mtbf_hours"]].to_string(index=False))
        return 0

    if args.command == "report":
        path = build_report(ds, args.out, args.as_of, args.sla_days, args.img_dir)
        print(f"Report written to {path}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
