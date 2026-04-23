"""Probe RL/random rollouts with the direct routability proxy.

This is an offline probe for comparing HPWL and fixed-reference route_score
trends for random or RL rollouts. It does not train PPO.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.distributions import Distribution

from layout_source_utils import collect_layout_records
from routability_metrics import (
    ROUTE_RAW_METRIC_FIELDS,
    apply_reference_route_score,
    load_route_reference,
    score_layout_routability,
)
from stress_pipeline_common import utc_now, write_csv, write_json, write_jsonl


Distribution.set_default_validate_args(False)


ROW_FIELDS = [
    "layout_id",
    "source_type",
    "seed",
    "hpwl_mm",
    "placement_quality",
    "route_score",
    "overflow_sum",
    "overflow_p95",
    "overflow_max",
    "escape_penalty",
    "overflow_sum_percentile",
    "overflow_p95_percentile",
    "overflow_max_percentile",
    "escape_penalty_percentile",
    "utilization",
    "routed_net_count",
    "route_net_bbox_area_mean",
    "route_net_bbox_hpwl_mean",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Probe HPWL/route_score trends for RL/random rollouts.")
    p.add_argument("--source", default="random", choices=["random", "rl_1m", "rl_2m", "rl_checkpoint"], help="Rollout source.")
    p.add_argument("--model-path", default="", help="Checkpoint path for rl_checkpoint or to override default RL sources.")
    p.add_argument("--num-layouts", type=int, default=24, help="Number of completed layouts to probe.")
    p.add_argument("--seed-base", type=int, default=7000, help="Initial rollout seed.")
    p.add_argument("--policy-mode", default="deterministic", choices=["deterministic", "stochastic"], help="RL rollout mode.")
    p.add_argument("--device", default="cpu", help="Device for RL checkpoint loading.")
    p.add_argument("--route-reference-csv", required=True, help="Reference CSV used to percentile-normalize route metrics.")
    p.add_argument("--out-csv", default="", help="Output CSV path.")
    p.add_argument("--out-json", default="", help="Output summary JSON path.")
    p.add_argument("--out-layouts-jsonl", default="", help="Optional JSONL export of collected layouts.")
    p.add_argument("--top-k", type=int, default=10, help="Number of best route_score candidates to summarize.")
    p.add_argument("--allow-duplicates", action="store_true", help="Allow duplicate placement signatures.")
    p.add_argument("--max-attempts", type=int, default=0, help="Max rollout attempts. 0 means auto.")
    return p


def summarize(values: list[float]) -> dict:
    """Return a compact numeric summary."""
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25.0)),
        "median": float(np.percentile(arr, 50.0)),
        "p75": float(np.percentile(arr, 75.0)),
        "max": float(arr.max()),
    }


def corr(left: list[float], right: list[float]) -> float | None:
    """Return Pearson correlation when defined."""
    if len(left) < 2 or len(left) != len(right):
        return None
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.std() <= 0 or b.std() <= 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    args = make_parser().parse_args()
    script_dir = Path(__file__).resolve().parent
    model_path = Path(args.model_path) if args.model_path else None
    layouts, collection_summary = collect_layout_records(
        source=args.source,
        data_dir=script_dir,
        num_layouts=args.num_layouts,
        start_seed=args.seed_base,
        model_path=model_path,
        deterministic=args.policy_mode == "deterministic",
        device=args.device,
        allow_duplicates=args.allow_duplicates,
        max_attempts=(args.max_attempts or None),
    )

    route_reference = load_route_reference(args.route_reference_csv)

    rows = []
    layouts_with_route = []
    for layout in layouts:
        metrics = score_layout_routability(layout)
        hpwl = layout.get("hpwl_mm")
        placement_quality = None if hpwl is None else 1.0 / (1.0 + float(hpwl) / 3000.0)
        row = {
            "layout_id": layout.get("layout_id", ""),
            "source_type": layout.get("source_type", ""),
            "seed": layout.get("seed", ""),
            "hpwl_mm": hpwl,
            "placement_quality": placement_quality,
            "overflow_sum": metrics.get("overflow_sum", ""),
            "overflow_p95": metrics.get("overflow_p95", ""),
            "overflow_max": metrics.get("overflow_max", ""),
            "escape_penalty": metrics.get("escape_penalty", ""),
            "utilization": metrics.get("utilization", ""),
            "routed_net_count": metrics.get("routed_net_count", ""),
            "route_net_bbox_area_mean": metrics.get("net_bbox_area_mean", ""),
            "route_net_bbox_hpwl_mean": metrics.get("net_bbox_hpwl_mean", ""),
        }
        apply_reference_route_score(row, route_reference)
        rows.append(row)

        layout_export = dict(layout)
        terminal_info = dict(layout_export.get("terminal_info", {}) or {})
        for field in ROW_FIELDS:
            if field in row:
                terminal_info[f"probe_{field}"] = row[field]
        layout_export["terminal_info"] = terminal_info
        layouts_with_route.append(layout_export)

    hpwls = [float(row["hpwl_mm"]) for row in rows if row["hpwl_mm"] not in ("", None)]
    route_scores = [float(row["route_score"]) for row in rows if row["route_score"] not in ("", None)]
    raw_metrics = {
        field: [float(row[field]) for row in rows if row[field] not in ("", None)]
        for field in ROUTE_RAW_METRIC_FIELDS
    }
    top_rows = sorted(
        rows,
        key=lambda row: (float(row.get("route_score", 1e9)), float(row.get("hpwl_mm", 1e9))),
    )[: max(1, args.top_k)]
    summary = {
        "schema_version": "rl_routability_probe_summary_v1",
        "created_at": utc_now(),
        "source": args.source,
        "num_requested": args.num_layouts,
        "num_scored": len(rows),
        "collection_summary": collection_summary,
        "route_reference_csv": str(Path(args.route_reference_csv).resolve()),
        "policy_mode": args.policy_mode,
        "hpwl_mm": summarize(hpwls),
        "route_score": summarize(route_scores),
        "raw_metrics": {field: summarize(values) for field, values in raw_metrics.items()},
        "correlations": {
            "hpwl_vs_route_score": corr(hpwls, route_scores),
        },
        "top_k_best": [
            {
                "layout_id": row.get("layout_id", ""),
                "seed": row.get("seed", ""),
                "hpwl_mm": row.get("hpwl_mm", ""),
                "route_score": row.get("route_score", ""),
                "overflow_sum": row.get("overflow_sum", ""),
                "overflow_p95": row.get("overflow_p95", ""),
                "overflow_max": row.get("overflow_max", ""),
                "escape_penalty": row.get("escape_penalty", ""),
            }
            for row in top_rows
        ],
    }

    out_csv = Path(args.out_csv) if args.out_csv else script_dir / "routability_probe_outputs" / f"{args.source}_routability_probe.csv"
    out_json = Path(args.out_json) if args.out_json else out_csv.with_suffix(".summary.json")
    out_layouts = Path(args.out_layouts_jsonl) if args.out_layouts_jsonl else None
    write_csv(out_csv, ROW_FIELDS, rows)
    write_json(out_json, summary)
    if out_layouts:
        write_jsonl(out_layouts, layouts_with_route)

    print(f"Wrote routability probe CSV to: {out_csv}")
    print(f"Wrote routability probe summary JSON to: {out_json}")
    if out_layouts:
        print(f"Wrote routed layout JSONL to: {out_layouts}")
    print(f"Scored {len(rows)} layouts | HPWL/route corr={summary['correlations']['hpwl_vs_route_score']}")


if __name__ == "__main__":
    main()
