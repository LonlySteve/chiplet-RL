"""Evaluate mean +/- std ensemble aggregation choices against layout truth."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from evaluate_surrogate_v3b_stability import compare_scores, read_scores
from stress_pipeline_common import utc_now, write_csv, write_json


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate ensemble aggregation sensitivity.")
    p.add_argument("--ensemble-ranking", required=True, help="ensemble_mean_ranking.csv path.")
    p.add_argument("--out-dir", required=True, help="Output directory.")
    p.add_argument("--mesh20-layout-scores", required=True, help="Mesh20 truth score CSV.")
    p.add_argument("--mesh15-layout-scores", default="", help="Optional mesh15 truth score CSV.")
    p.add_argument("--lambdas", default="-1,-0.5,0,0.25,0.5,1", help="Comma-separated std multipliers.")
    return p


def parse_float_list(raw: str) -> list[float]:
    return [float(token.strip()) for token in str(raw).split(",") if token.strip()]


def lambda_label(value: float) -> str:
    return f"mean_plus_{value:g}_std"


def read_ensemble_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "layout_id": row.get("layout_id", ""),
                    "score_total_mean": float(row.get("score_total_mean", 0.0)),
                    "score_total_std": float(row.get("score_total_std", 0.0)),
                    "score_total_min": float(row.get("score_total_min", 0.0)),
                    "score_total_max": float(row.get("score_total_max", 0.0)),
                    "n_models": int(float(row.get("n_models", 0) or 0)),
                }
            )
    return [row for row in rows if row["layout_id"]]


def main() -> None:
    args = make_parser().parse_args()
    ensemble_ranking = Path(args.ensemble_ranking)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_ensemble_rows(ensemble_ranking)
    mesh20_truth = read_scores(Path(args.mesh20_layout_scores), "region_stress_rank_combo_mean")
    mesh15_truth = read_scores(Path(args.mesh15_layout_scores), "region_stress_rank_combo_mean") if args.mesh15_layout_scores else {}

    summary_rows = []
    summary = {
        "schema_version": "surrogate_ensemble_aggregation_sensitivity_v1",
        "created_at": utc_now(),
        "ensemble_ranking": str(ensemble_ranking.resolve()),
        "lambdas": parse_float_list(args.lambdas),
        "evaluations": {},
    }

    for lam in summary["lambdas"]:
        label = lambda_label(lam)
        ranked_rows = []
        for row in rows:
            score = row["score_total_mean"] + float(lam) * row["score_total_std"]
            ranked_rows.append(
                {
                    "layout_id": row["layout_id"],
                    "score_total_agg": score,
                    "score_total_mean": row["score_total_mean"],
                    "score_total_std": row["score_total_std"],
                    "score_total_min": row["score_total_min"],
                    "score_total_max": row["score_total_max"],
                    "n_models": row["n_models"],
                }
            )
        ranked_rows.sort(key=lambda item: (item["score_total_agg"], item["layout_id"]))
        for rank, row in enumerate(ranked_rows, start=1):
            row["rank_low_to_high"] = rank
        write_csv(
            out_dir / f"ensemble_{label}_ranking.csv",
            [
                "layout_id",
                "score_total_agg",
                "score_total_mean",
                "score_total_std",
                "score_total_min",
                "score_total_max",
                "n_models",
                "rank_low_to_high",
            ],
            ranked_rows,
        )

        pred_scores = {row["layout_id"]: float(row["score_total_agg"]) for row in ranked_rows}
        mesh20 = compare_scores(pred_scores, mesh20_truth)
        mesh15 = compare_scores(pred_scores, mesh15_truth) if mesh15_truth else {}
        summary["evaluations"][label] = {"lambda": lam, "mesh20": mesh20, "mesh15_spotcheck": mesh15}
        summary_rows.append(
            {
                "aggregation": label,
                "lambda": lam,
                "mesh20_spearman": mesh20.get("spearman"),
                "mesh20_pairwise": (mesh20.get("pairwise") or {}).get("agreement"),
                "mesh20_high_top3": mesh20.get("high_top3_overlap"),
                "mesh20_high_top5": mesh20.get("high_top5_overlap"),
                "mesh20_high_top10": mesh20.get("high_top10_overlap"),
                "mesh15_spearman": mesh15.get("spearman"),
                "mesh15_high_top5": mesh15.get("high_top5_overlap"),
                "mesh15_high_top10": mesh15.get("high_top10_overlap"),
            }
        )

    write_json(out_dir / "ensemble_aggregation_sensitivity.json", summary)
    write_csv(
        out_dir / "ensemble_aggregation_sensitivity.csv",
        [
            "aggregation",
            "lambda",
            "mesh20_spearman",
            "mesh20_pairwise",
            "mesh20_high_top3",
            "mesh20_high_top5",
            "mesh20_high_top10",
            "mesh15_spearman",
            "mesh15_high_top5",
            "mesh15_high_top10",
        ],
        summary_rows,
    )

    lines = [
        "# Ensemble Aggregation Sensitivity",
        "",
        "| aggregation | mesh20 Spearman | mesh20 high top3 | mesh20 high top5 | mesh20 high top10 | mesh15 Spearman | mesh15 high top10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['aggregation']} | "
            f"{float(row['mesh20_spearman']):.6f} | "
            f"{row['mesh20_high_top3']} | "
            f"{row['mesh20_high_top5']} | "
            f"{row['mesh20_high_top10']} | "
            f"{float(row['mesh15_spearman']):.6f} | "
            f"{row['mesh15_high_top10']} |"
        )
    (out_dir / "ensemble_aggregation_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote aggregation sensitivity to: {out_dir / 'ensemble_aggregation_sensitivity.json'}")


if __name__ == "__main__":
    main()

