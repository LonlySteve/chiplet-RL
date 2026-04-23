"""
CLI for ranking layouts with the stress surrogate API.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from stress_pipeline_common import (
    DEFAULT_PIPELINE_ROOT,
    default_risk_config,
    read_csv_rows,
    read_json,
    read_jsonl,
    write_csv,
)
from stress_surrogate import load_bundle


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Rank layouts by stress surrogate scores.")
    p.add_argument(
        "--model-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "models" / "stress_surrogate_v1"),
        help="Model directory label.",
    )
    p.add_argument(
        "--layouts",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "layouts" / "layouts.jsonl"),
        help="Layouts JSONL path.",
    )
    p.add_argument(
        "--loads",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "load_cases" / "load_cases.csv"),
        help="Load cases CSV path.",
    )
    p.add_argument(
        "--bundle-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "bundles" / "stress_surrogate_v1_bundle"),
        help="Stress surrogate bundle directory.",
    )
    p.add_argument("--risk-config", default="", help="Optional risk config JSON path.")
    p.add_argument("--out", default="ranking_v1.csv", help="Output ranking CSV path.")
    return p


def main() -> None:
    args = make_parser().parse_args()

    layouts = read_jsonl(args.layouts)
    loads = read_csv_rows(args.loads)
    bundle = load_bundle(bundle_dir=args.bundle_dir)
    risk_cfg = read_json(args.risk_config, default=None) if args.risk_config else None

    rows = []
    for layout in sorted(layouts, key=lambda row: row.get("layout_id", "")):
        score = bundle.score_layout(layout, loads, risk_cfg=risk_cfg)
        rows.append(
            {
                "layout_id": layout.get("layout_id", ""),
                "risk_mean": score.get("risk_mean", 0.0),
                "risk_cvar95": score.get("risk_cvar95", 0.0),
                "risk_worst": score.get("risk_worst", 0.0),
                "score_total": score.get("score_total", 0.0),
                "n_loads_evaluated": score.get("n_loads_evaluated", len(loads)),
            }
        )

    rows.sort(key=lambda row: (row["score_total"], row["layout_id"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    write_csv(
        Path(args.out),
        [
            "layout_id",
            "risk_mean",
            "risk_cvar95",
            "risk_worst",
            "score_total",
            "n_loads_evaluated",
            "rank",
        ],
        rows,
    )

    used_risk_cfg = risk_cfg or bundle.default_risk_cfg or default_risk_config()
    print(f"Wrote stress ranking for {len(rows)} layouts using risk config: {used_risk_cfg.get('schema_version', 'unknown')}")


if __name__ == "__main__":
    main()
