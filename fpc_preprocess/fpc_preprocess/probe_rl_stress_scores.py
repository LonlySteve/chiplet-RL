"""
Run non-invasive RL/random rollouts and score them with stress_score_v2.

This is an offline probe for comparing HPWL, placement_quality, and stress
surrogate trends. It does not train PPO and does not modify rewards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.distributions import Distribution

from layout_source_utils import collect_layout_records
from rl_stress_probe import DEFAULT_RISK_LABEL_V2_BUNDLE, DEFAULT_RISK_LABEL_V2_LOADS, RLStressProbe
from stress_pipeline_common import utc_now, write_csv, write_json


Distribution.set_default_validate_args(False)


ROW_FIELDS = [
    "layout_id",
    "source_type",
    "seed",
    "hpwl_mm",
    "placement_quality",
    "stress_score_v2",
    "stress_risk_mean_v2",
    "stress_risk_cvar95_v2",
    "stress_risk_worst_v2",
    "stress_score_mean_v3hb",
    "stress_score_std_v3hb",
    "stress_balanced_score_v3hb",
    "stress_high_recall_score_v3hb",
    "stress_high_recall_threshold_v3hb",
    "stress_high_recall_filtered_v3hb",
    "stress_n_models_v3hb",
    "stress_n_loads_evaluated",
    "stress_inference_mode",
    "stress_is_scaffold_only",
]


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Probe HPWL/quality/stress_score_v2 trends for RL/random rollouts.")
    p.add_argument("--source", default="random", choices=["random", "rl_1m", "rl_2m", "rl_checkpoint"], help="Rollout source.")
    p.add_argument("--model-path", default="", help="Checkpoint path for rl_checkpoint or to override default RL sources.")
    p.add_argument("--num-layouts", type=int, default=10, help="Number of completed layouts to probe.")
    p.add_argument("--seed-base", type=int, default=7000, help="Initial rollout seed.")
    p.add_argument("--policy-mode", default="deterministic", choices=["deterministic", "stochastic"], help="RL rollout mode.")
    p.add_argument("--device", default="cpu", help="Device for RL checkpoint loading.")
    p.add_argument("--stress-probe-bundle", default=str(DEFAULT_RISK_LABEL_V2_BUNDLE), help="Stress surrogate model/bundle directory.")
    p.add_argument("--stress-probe-loads", default=str(DEFAULT_RISK_LABEL_V2_LOADS), help="Stress probe load case CSV.")
    p.add_argument("--stress-probe-device", default="cpu", help="Device for stress surrogate inference.")
    p.add_argument("--stress-balanced-std-lambda", type=float, default=-0.5, help="V3H-B balanced scorer lambda.")
    p.add_argument("--stress-high-recall-std-lambda", type=float, default=2.05, help="V3H-B high-recall scorer lambda.")
    p.add_argument("--stress-high-recall-threshold", type=float, default=None, help="V3H-B high-recall filter threshold.")
    p.add_argument("--out-csv", default="", help="Output CSV path.")
    p.add_argument("--out-json", default="", help="Output summary JSON path.")
    p.add_argument("--allow-duplicates", action="store_true", help="Allow duplicate placement signatures.")
    p.add_argument("--max-attempts", type=int, default=0, help="Max rollout attempts. 0 means auto.")
    return p


def summarize(values: list[float]) -> dict:
    """Return a compact numeric summary."""
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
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

    probe = RLStressProbe(
        bundle_dir=args.stress_probe_bundle,
        load_cases_path=args.stress_probe_loads,
        device=args.stress_probe_device,
        balanced_std_lambda=args.stress_balanced_std_lambda,
        high_recall_std_lambda=args.stress_high_recall_std_lambda,
        high_recall_threshold=args.stress_high_recall_threshold,
    )

    rows = []
    for layout in layouts:
        score = probe.score_layout_record(layout)
        hpwl = layout.get("hpwl_mm")
        placement_quality = None if hpwl is None else 1.0 / (1.0 + float(hpwl) / 3000.0)
        rows.append(
            {
                "layout_id": layout.get("layout_id", ""),
                "source_type": layout.get("source_type", ""),
                "seed": layout.get("seed", ""),
                "hpwl_mm": hpwl,
                "placement_quality": placement_quality,
                "stress_score_v2": score.get("stress_score_v2", ""),
                "stress_risk_mean_v2": score.get("stress_risk_mean_v2", ""),
                "stress_risk_cvar95_v2": score.get("stress_risk_cvar95_v2", ""),
                "stress_risk_worst_v2": score.get("stress_risk_worst_v2", ""),
                "stress_score_mean_v3hb": score.get("stress_score_mean_v3hb", ""),
                "stress_score_std_v3hb": score.get("stress_score_std_v3hb", ""),
                "stress_balanced_score_v3hb": score.get("stress_balanced_score_v3hb", ""),
                "stress_high_recall_score_v3hb": score.get("stress_high_recall_score_v3hb", ""),
                "stress_high_recall_threshold_v3hb": score.get("stress_high_recall_threshold_v3hb", ""),
                "stress_high_recall_filtered_v3hb": score.get("stress_high_recall_filtered_v3hb", ""),
                "stress_n_models_v3hb": score.get("stress_n_models_v3hb", ""),
                "stress_n_loads_evaluated": score.get("stress_n_loads_evaluated", ""),
                "stress_inference_mode": score.get("stress_inference_mode", ""),
                "stress_is_scaffold_only": score.get("stress_is_scaffold_only", ""),
            }
        )

    hpwls = [float(row["hpwl_mm"]) for row in rows if row["hpwl_mm"] not in ("", None)]
    qualities = [float(row["placement_quality"]) for row in rows if row["placement_quality"] not in ("", None)]
    stress_scores = [float(row["stress_score_v2"]) for row in rows if row["stress_score_v2"] not in ("", None)]
    high_recall_scores = [
        float(row["stress_high_recall_score_v3hb"])
        for row in rows
        if row["stress_high_recall_score_v3hb"] not in ("", None)
    ]
    filtered_count = sum(str(row.get("stress_high_recall_filtered_v3hb", "")).lower() == "true" for row in rows)
    summary = {
        "schema_version": "rl_stress_probe_summary_v1",
        "created_at": utc_now(),
        "source": args.source,
        "num_requested": args.num_layouts,
        "num_scored": len(rows),
        "collection_summary": collection_summary,
        "stress_probe_bundle": str(Path(args.stress_probe_bundle).resolve()),
        "stress_probe_loads": str(Path(args.stress_probe_loads).resolve()),
        "hpwl_mm": summarize(hpwls),
        "placement_quality": summarize(qualities),
        "stress_score_v2": summarize(stress_scores),
        "stress_high_recall_score_v3hb": summarize(high_recall_scores),
        "stress_high_recall_filtered_count": filtered_count,
        "correlations": {
            "hpwl_vs_stress_score_v2": corr(hpwls, stress_scores),
            "placement_quality_vs_stress_score_v2": corr(qualities, stress_scores),
            "hpwl_vs_stress_high_recall_score_v3hb": corr(hpwls, high_recall_scores),
        },
    }

    out_csv = Path(args.out_csv) if args.out_csv else script_dir / "stress_probe_outputs" / f"{args.source}_stress_probe.csv"
    out_json = Path(args.out_json) if args.out_json else out_csv.with_suffix(".summary.json")
    write_csv(out_csv, ROW_FIELDS, rows)
    write_json(out_json, summary)

    print(f"Wrote stress probe CSV to: {out_csv}")
    print(f"Wrote stress probe summary JSON to: {out_json}")
    print(f"Scored {len(rows)} layouts | HPWL/stress corr={summary['correlations']['hpwl_vs_stress_score_v2']}")


if __name__ == "__main__":
    main()
