"""Materialize v3 ranking scores from aggregated Abaqus responses."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from stress_pipeline_common import utc_now


REGION_STRESS_WEIGHTS = {
    "sigma_interface_max_mpa": 0.40,
    "sigma_ic_region_max_mpa": 0.30,
    "sigma_connector_region_max_mpa": 0.30,
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def to_float(value) -> float | None:
    if value in (None, "", "None", "nan"):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def average_ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values.items(), key=lambda item: item[1])
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[ordered[k][0]] = avg_rank
        i = j
    return ranks


def average_percentiles(values: dict[str, float]) -> dict[str, float]:
    ranks = average_ranks(values)
    denom = max(1, len(values) - 1)
    return {key: (rank - 1.0) / denom for key, rank in ranks.items()}


def materialize_scores(responses: list[dict[str, str]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    by_load: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in responses:
        by_load[row.get("load_id", "")].append(row)

    row_scores_by_job: dict[str, dict[str, object]] = {}
    per_load_rows: list[dict[str, object]] = []

    for load_id, load_rows in sorted(by_load.items()):
        percentiles_by_field: dict[str, dict[str, float]] = {}
        for field in REGION_STRESS_WEIGHTS:
            values = {
                row.get("layout_id", ""): value
                for row in load_rows
                if (value := to_float(row.get(field))) is not None
            }
            percentiles_by_field[field] = average_percentiles(values)

        for row in load_rows:
            layout_id = row.get("layout_id", "")
            weighted_sum = 0.0
            used_weight = 0.0
            output = {
                "job_id": row.get("job_id", ""),
                "layout_id": layout_id,
                "load_id": load_id,
            }
            for field, weight in REGION_STRESS_WEIGHTS.items():
                percentile = percentiles_by_field.get(field, {}).get(layout_id)
                output[f"{field}_load_percentile"] = percentile
                if percentile is not None:
                    weighted_sum += weight * percentile
                    used_weight += weight
            score = weighted_sum / used_weight if used_weight > 0.0 else None
            output["region_stress_rank_combo_load_percentile"] = score
            output["region_stress_rank_combo_weight_coverage"] = used_weight / sum(REGION_STRESS_WEIGHTS.values())
            per_load_rows.append(output)
            row_scores_by_job[row.get("job_id", "")] = output

    enriched_rows: list[dict[str, object]] = []
    for row in responses:
        score = row_scores_by_job.get(row.get("job_id", ""), {})
        merged = dict(row)
        for key, value in score.items():
            if key not in {"job_id", "layout_id", "load_id"}:
                merged[key] = value
        enriched_rows.append(merged)

    by_layout: dict[str, list[dict[str, object]]] = defaultdict(list)
    raw_interface_by_layout: dict[str, list[float]] = defaultdict(list)
    for row in enriched_rows:
        layout_id = str(row.get("layout_id", ""))
        by_layout[layout_id].append(row)
        interface_value = to_float(row.get("sigma_interface_max_mpa"))
        if interface_value is not None:
            raw_interface_by_layout[layout_id].append(interface_value)

    layout_rows: list[dict[str, object]] = []
    for layout_id, rows in sorted(by_layout.items()):
        scores = [to_float(row.get("region_stress_rank_combo_load_percentile")) for row in rows]
        scores = [score for score in scores if score is not None]
        interfaces = raw_interface_by_layout.get(layout_id, [])
        layout_rows.append(
            {
                "layout_id": layout_id,
                "n_loads": len(rows),
                "n_scored_loads": len(scores),
                "region_stress_rank_combo_mean": mean(scores) if scores else None,
                "region_stress_rank_combo_p75": quantile(scores, 0.75),
                "region_stress_rank_combo_max": max(scores) if scores else None,
                "sigma_interface_max_mpa_p95": quantile(interfaces, 0.95),
                "sigma_interface_max_mpa_max": max(interfaces) if interfaces else None,
            }
        )

    layout_rows.sort(key=lambda row: (row["region_stress_rank_combo_mean"] is None, row["region_stress_rank_combo_mean"], row["layout_id"]))
    for index, row in enumerate(layout_rows, start=1):
        row["region_stress_rank_combo_rank_low_to_high"] = index
        if len(layout_rows) > 1:
            row["region_stress_rank_combo_layout_percentile"] = (index - 1) / (len(layout_rows) - 1)
        else:
            row["region_stress_rank_combo_layout_percentile"] = 0.0
    return enriched_rows, per_load_rows, layout_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize v3 region-stress ranking scores.")
    parser.add_argument("--responses", required=True, help="Aggregated responses.csv path.")
    parser.add_argument("--out-dir", required=True, help="Output score directory.")
    args = parser.parse_args()

    responses_path = Path(args.responses)
    out_dir = Path(args.out_dir)
    responses = read_csv_rows(responses_path)
    enriched_rows, per_load_rows, layout_rows = materialize_scores(responses)

    write_csv_rows(out_dir / "responses_with_region_score_v3.csv", enriched_rows)
    write_csv_rows(out_dir / "per_load_region_score_v3.csv", per_load_rows)
    write_csv_rows(out_dir / "layout_region_score_v3.csv", layout_rows)
    write_json(
        out_dir / "ranking_score_manifest_v3.json",
        {
            "schema_version": "ranking_score_manifest_v3",
            "created_at": utc_now(),
            "responses": str(responses_path),
            "responses_count": len(responses),
            "layout_count": len(layout_rows),
            "primary_score": "region_stress_rank_combo_mean",
            "direction": "higher_is_higher_risk",
            "weights": REGION_STRESS_WEIGHTS,
            "aggregation": "per-load layout percentiles, then mean across load cases",
            "outputs": {
                "responses_with_scores": str(out_dir / "responses_with_region_score_v3.csv"),
                "per_load_scores": str(out_dir / "per_load_region_score_v3.csv"),
                "layout_scores": str(out_dir / "layout_region_score_v3.csv"),
            },
        },
    )
    print(f"Wrote v3 ranking scores to: {out_dir}")


if __name__ == "__main__":
    main()
