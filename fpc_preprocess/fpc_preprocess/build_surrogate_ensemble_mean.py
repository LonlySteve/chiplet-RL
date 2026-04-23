"""Build an ensemble-mean layout ranking from surrogate ranking CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from evaluate_surrogate_v3b_stability import compare_scores, read_scores
from stress_pipeline_common import utc_now, write_csv, write_json


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Average surrogate ranking CSVs and compare with truth scores.")
    p.add_argument("--rankings-dir", required=True)
    p.add_argument("--pattern", default="*_ranking.csv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mesh20-layout-scores", required=True)
    p.add_argument("--mesh15-layout-scores", default="")
    p.add_argument("--label", default="surrogate ensemble")
    return p


def read_prediction_scores(path: Path) -> dict[str, float]:
    scores = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            layout_id = row.get("layout_id", "")
            if not layout_id:
                continue
            scores[layout_id] = float(row.get("score_total", 0.0))
    return scores


def main() -> None:
    args = make_parser().parse_args()
    rankings_dir = Path(args.rankings_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ranking_paths = sorted(rankings_dir.glob(args.pattern))
    if not ranking_paths:
        raise FileNotFoundError(f"No ranking CSVs matched {args.pattern} in {rankings_dir}")

    by_layout: dict[str, list[float]] = {}
    for path in ranking_paths:
        for layout_id, score in read_prediction_scores(path).items():
            by_layout.setdefault(layout_id, []).append(score)

    rows = []
    for layout_id, values in by_layout.items():
        rows.append(
            {
                "layout_id": layout_id,
                "score_total_mean": statistics.fmean(values),
                "score_total_std": statistics.pstdev(values) if len(values) > 1 else 0.0,
                "score_total_min": min(values),
                "score_total_max": max(values),
                "n_models": len(values),
            }
        )
    rows.sort(key=lambda row: (row["score_total_mean"], row["layout_id"]))
    for rank, row in enumerate(rows, start=1):
        row["rank_low_to_high"] = rank

    ranking_csv = out_dir / "ensemble_mean_ranking.csv"
    write_csv(
        ranking_csv,
        [
            "layout_id",
            "score_total_mean",
            "score_total_std",
            "score_total_min",
            "score_total_max",
            "n_models",
            "rank_low_to_high",
        ],
        rows,
    )

    pred_scores = {row["layout_id"]: float(row["score_total_mean"]) for row in rows}
    mesh20_truth = read_scores(Path(args.mesh20_layout_scores), "region_stress_rank_combo_mean")
    summary = {
        "schema_version": "surrogate_ensemble_mean_summary_v1",
        "created_at": utc_now(),
        "label": args.label,
        "ranking_csv": str(ranking_csv.resolve()),
        "ranking_inputs": [str(path.resolve()) for path in ranking_paths],
        "n_models": len(ranking_paths),
        "mesh20": compare_scores(pred_scores, mesh20_truth),
    }
    if args.mesh15_layout_scores:
        mesh15_truth = read_scores(Path(args.mesh15_layout_scores), "region_stress_rank_combo_mean")
        summary["mesh15_spotcheck"] = compare_scores(pred_scores, mesh15_truth)

    write_json(out_dir / "ensemble_mean_summary.json", summary)

    lines = [
        f"# {args.label}",
        "",
        f"Models: `{len(ranking_paths)}`",
        "",
        "| reference | layouts | Spearman | pairwise | high top5 | high top10 | low top5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    mesh20 = summary["mesh20"]
    lines.append(
        f"| mesh20 | {mesh20['num_layouts']} | {mesh20['spearman']:.6f} | "
        f"{mesh20['pairwise']['agreement']:.6f} | {mesh20['high_top5_overlap']} | "
        f"{mesh20['high_top10_overlap']} | {mesh20['low_top5_overlap']} |"
    )
    mesh15 = summary.get("mesh15_spotcheck")
    if mesh15:
        lines.append(
            f"| mesh15 spot-check | {mesh15['num_layouts']} | {mesh15['spearman']:.6f} | "
            f"{mesh15['pairwise']['agreement']:.6f} | {mesh15['high_top5_overlap']} | "
            f"{mesh15['high_top10_overlap']} | {mesh15['low_top5_overlap']} |"
        )
    (out_dir / "ensemble_mean_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote ensemble ranking: {ranking_csv}")
    print(f"Wrote ensemble summary: {out_dir / 'ensemble_mean_summary.json'}")


if __name__ == "__main__":
    main()
