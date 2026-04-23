"""Prepare v3c high-tail data expansion inputs.

The v3c policy is to spend new Abaqus budget on layouts that are likely to
improve the surrogate's high-risk tail:

- exclude layouts already simulated in v3a;
- generate/cache fresh random and RL-2M stochastic candidates;
- score the candidate pool with the v3b split ensemble;
- select mostly high predicted risk, with a smaller uncertainty/diversity fill.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from layout_source_utils import collect_layout_records
from prepare_v3a_expansion import JOB_FIELDS, SOURCE_FILES, build_jobs, placement_key
from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl
from stress_surrogate import load_bundle


def make_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Prepare v3c high-tail surrogate data expansion.")
    p.add_argument("--pipeline-root", default=str(script_dir / "stress_pipeline_v3_reliability"))
    p.add_argument("--target-layouts", type=int, default=120)
    p.add_argument("--generated-random", type=int, default=220)
    p.add_argument("--generated-rl2m", type=int, default=80)
    p.add_argument("--seed-base", type=int, default=960000)
    p.add_argument("--high-tail-count", type=int, default=90)
    p.add_argument("--uncertainty-count", type=int, default=20)
    p.add_argument("--diversity-count", type=int, default=10)
    p.add_argument("--material-version", default="02_layered")
    p.add_argument("--batch-mesh-version", default="v3_mesh20")
    p.add_argument("--device", default="cpu")
    p.add_argument("--force-generate", action="store_true")
    return p


def score_candidate(bundle_dirs: list[Path], layout: dict, loads: list[dict]) -> dict:
    scores = []
    for bundle_dir in bundle_dirs:
        bundle = load_bundle(bundle_dir=bundle_dir)
        score = bundle.score_layout(layout, loads)
        scores.append(float(score.get("score_total", 0.0)))
    return {
        "score_mean": mean(scores),
        "score_std": pstdev(scores) if len(scores) > 1 else 0.0,
        "score_min": min(scores),
        "score_max": max(scores),
        "n_models": len(scores),
    }


def generated_file(path: Path, source: str, num_layouts: int, seed_base: int, device: str, force: bool) -> list[dict]:
    if path.exists() and not force:
        rows = read_jsonl(path)
        if len(rows) >= num_layouts:
            return rows

    deterministic = False if source.startswith("rl_") else True
    rows, summary = collect_layout_records(
        source=source,
        data_dir=Path(__file__).resolve().parent,
        num_layouts=num_layouts,
        start_seed=seed_base,
        deterministic=deterministic,
        device=device,
        allow_duplicates=False,
        max_attempts=max(num_layouts * 8, num_layouts),
    )
    write_jsonl(path, rows)
    write_json(path.with_suffix(".manifest.json"), {**summary, "created_at": utc_now(), "path": str(path)})
    return rows


def add_candidates(
    rows: list[dict],
    *,
    source_label: str,
    source_file: str,
    seen_v3a: set[str],
    candidate_by_sig: dict[str, dict],
) -> dict:
    stats = {
        "source_label": source_label,
        "source_file": source_file,
        "rows_seen": len(rows),
        "rows_added": 0,
        "already_v3a": 0,
        "duplicate_candidate": 0,
    }
    for row in rows:
        sig = placement_key(row)
        if not sig:
            continue
        if sig in seen_v3a:
            stats["already_v3a"] += 1
            continue
        if sig in candidate_by_sig:
            stats["duplicate_candidate"] += 1
            continue
        candidate = dict(row)
        candidate["_candidate_source_label"] = source_label
        candidate["_candidate_source_file"] = source_file
        candidate_by_sig[sig] = candidate
        stats["rows_added"] += 1
    return stats


def write_candidate_scores(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "candidate_rank_by_mean",
        "candidate_rank_by_std",
        "source_label",
        "source_type",
        "source_layout_id",
        "seed",
        "hpwl_mm",
        "score_mean",
        "score_std",
        "score_min",
        "score_max",
        "n_models",
        "placement_signature",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def select_rows(scored_rows: list[dict], high_tail_count: int, uncertainty_count: int, diversity_count: int, target: int) -> list[dict]:
    selected: list[dict] = []
    selected_sigs: set[str] = set()

    def add(row: dict, reason: str) -> bool:
        sig = str(row.get("placement_signature") or "")
        if not sig or sig in selected_sigs or len(selected) >= target:
            return False
        out = dict(row)
        out["selection_reason"] = reason
        selected.append(out)
        selected_sigs.add(sig)
        return True

    for row in sorted(scored_rows, key=lambda item: (-float(item["score_mean"]), -float(item["score_std"]), str(item["source_layout_id"]))):
        if len([r for r in selected if r["selection_reason"] == "high_predicted_risk"]) >= high_tail_count:
            break
        add(row, "high_predicted_risk")

    highish_floor = 0.55
    for row in sorted(scored_rows, key=lambda item: (-float(item["score_std"]), -float(item["score_mean"]), str(item["source_layout_id"]))):
        if len([r for r in selected if r["selection_reason"] == "ensemble_disagreement"]) >= uncertainty_count:
            break
        if float(row["score_mean"]) < highish_floor:
            continue
        add(row, "ensemble_disagreement")

    remaining = [row for row in sorted(scored_rows, key=lambda item: float(item["score_mean"])) if row.get("placement_signature") not in selected_sigs]
    if remaining and diversity_count > 0:
        for slot in range(diversity_count):
            if len(selected) >= target:
                break
            idx = round(slot * (len(remaining) - 1) / max(1, diversity_count - 1))
            add(remaining[idx], "score_range_diversity")

    for row in sorted(scored_rows, key=lambda item: (-float(item["score_mean"]), -float(item["score_std"]), str(item["source_layout_id"]))):
        if len(selected) >= target:
            break
        add(row, "fill_high_predicted_risk")

    if len(selected) < target:
        raise RuntimeError(f"Only selected {len(selected)} layouts; target was {target}.")
    return selected


def main() -> None:
    args = make_parser().parse_args()
    script_dir = Path(__file__).resolve().parent
    pipeline_root = Path(args.pipeline_root)
    analysis_dir = pipeline_root / "analysis" / "surrogate_v3c_tail_expansion"
    candidate_dir = analysis_dir / "candidate_records"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    v3a_layouts = read_jsonl(pipeline_root / "inputs" / "layouts" / "layouts_v3a_mix150.jsonl")
    seen_v3a = {placement_key(row) for row in v3a_layouts if placement_key(row)}

    candidate_by_sig: dict[str, dict] = {}
    candidate_stats = []
    for source_label, rel_path in SOURCE_FILES:
        path = script_dir / rel_path
        rows = read_jsonl(path)
        candidate_stats.append(
            add_candidates(
                rows,
                source_label=source_label,
                source_file=str(rel_path).replace("\\", "/"),
                seen_v3a=seen_v3a,
                candidate_by_sig=candidate_by_sig,
            )
        )

    random_path = candidate_dir / f"generated_random_{args.generated_random}_seed{args.seed_base}.jsonl"
    rl2m_path = candidate_dir / f"generated_rl2m_{args.generated_rl2m}_seed{args.seed_base + 10000}.jsonl"
    random_rows = generated_file(random_path, "random", args.generated_random, args.seed_base, args.device, args.force_generate)
    rl2m_rows = generated_file(rl2m_path, "rl_2m", args.generated_rl2m, args.seed_base + 10000, args.device, args.force_generate)
    candidate_stats.append(
        add_candidates(
            random_rows,
            source_label="generated_random_v3c",
            source_file=str(random_path.relative_to(script_dir)).replace("\\", "/"),
            seen_v3a=seen_v3a,
            candidate_by_sig=candidate_by_sig,
        )
    )
    candidate_stats.append(
        add_candidates(
            rl2m_rows,
            source_label="generated_rl2m_v3c",
            source_file=str(rl2m_path.relative_to(script_dir)).replace("\\", "/"),
            seen_v3a=seen_v3a,
            candidate_by_sig=candidate_by_sig,
        )
    )

    bundle_dirs = sorted((pipeline_root / "bundles").glob("surrogate_v3b_high_tail_train42_split*_bundle"))
    if not bundle_dirs:
        raise FileNotFoundError("No v3b high-tail bundles found for candidate scoring.")
    loads_path = pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    loads = read_csv_rows(loads_path)

    scored_rows: list[dict] = []
    candidates = list(candidate_by_sig.values())
    for idx, candidate in enumerate(candidates, start=1):
        score = score_candidate(bundle_dirs, candidate, loads)
        scored_rows.append(
            {
                **score,
                "candidate_index": idx,
                "source_label": candidate.get("_candidate_source_label", ""),
                "source_file": candidate.get("_candidate_source_file", ""),
                "source_type": candidate.get("source_type", ""),
                "source_layout_id": candidate.get("layout_id", ""),
                "seed": candidate.get("seed", ""),
                "hpwl_mm": candidate.get("hpwl_mm", ""),
                "placement_signature": placement_key(candidate),
                "_layout": candidate,
            }
        )

    by_mean = sorted(scored_rows, key=lambda row: (-float(row["score_mean"]), str(row["source_layout_id"])))
    by_std = sorted(scored_rows, key=lambda row: (-float(row["score_std"]), str(row["source_layout_id"])))
    for rank, row in enumerate(by_mean, start=1):
        row["candidate_rank_by_mean"] = rank
    for rank, row in enumerate(by_std, start=1):
        row["candidate_rank_by_std"] = rank

    selected = select_rows(scored_rows, args.high_tail_count, args.uncertainty_count, args.diversity_count, args.target_layouts)

    layouts_out = pipeline_root / "inputs" / "layouts" / "layouts_v3c_tail120.jsonl"
    selection_out = pipeline_root / "inputs" / "layouts" / "layout_selection_v3c_tail120.json"
    jobs_out = pipeline_root / "inputs" / "job_manifest" / "jobs_v3c_mesh20.csv"
    scores_out = analysis_dir / "candidate_scores_v3c.csv"

    output_layouts = []
    selection_rows = []
    for index, selected_row in enumerate(selected, start=1):
        layout = dict(selected_row["_layout"])
        source_layout_id = layout.get("layout_id", "")
        layout["layout_id"] = f"layout_v3c_{index:06d}"
        layout["source_layout_id"] = source_layout_id
        layout["source_file"] = selected_row.get("source_file", "")
        layout["v3c_selection_index"] = index
        layout["v3c_selection_reason"] = selected_row.get("selection_reason", "")
        layout["v3c_candidate_rank_by_mean"] = selected_row.get("candidate_rank_by_mean", "")
        layout["v3c_candidate_rank_by_std"] = selected_row.get("candidate_rank_by_std", "")
        layout["v3c_pred_score_mean"] = selected_row.get("score_mean", "")
        layout["v3c_pred_score_std"] = selected_row.get("score_std", "")
        layout.pop("_candidate_source_label", None)
        layout.pop("_candidate_source_file", None)
        output_layouts.append(layout)
        selection_rows.append(
            {
                "layout_id": layout["layout_id"],
                "source_layout_id": source_layout_id,
                "source_type": layout.get("source_type", ""),
                "source_label": selected_row.get("source_label", ""),
                "source_file": selected_row.get("source_file", ""),
                "selection_reason": selected_row.get("selection_reason", ""),
                "candidate_rank_by_mean": selected_row.get("candidate_rank_by_mean", ""),
                "candidate_rank_by_std": selected_row.get("candidate_rank_by_std", ""),
                "score_mean": selected_row.get("score_mean", ""),
                "score_std": selected_row.get("score_std", ""),
                "score_min": selected_row.get("score_min", ""),
                "score_max": selected_row.get("score_max", ""),
                "hpwl_mm": layout.get("hpwl_mm", ""),
                "placement_signature": placement_key(layout),
            }
        )

    jobs = build_jobs(output_layouts, loads, args.material_version, args.batch_mesh_version)
    write_jsonl(layouts_out, output_layouts)
    write_csv(jobs_out, JOB_FIELDS, jobs)
    write_candidate_scores(scores_out, scored_rows)
    write_json(
        selection_out,
        {
            "schema_version": "layout_selection_v3c_tail_v1",
            "created_at": utc_now(),
            "layout_count": len(output_layouts),
            "target_layouts": args.target_layouts,
            "job_count": len(jobs),
            "batch_mesh_version": args.batch_mesh_version,
            "material_version": args.material_version,
            "load_cases": str(loads_path),
            "output_layouts": str(layouts_out),
            "job_manifest": str(jobs_out),
            "candidate_scores": str(scores_out),
            "candidate_count": len(scored_rows),
            "candidate_stats": candidate_stats,
            "bundle_dirs": [str(path) for path in bundle_dirs],
            "selection_reason_counts": dict(Counter(row["selection_reason"] for row in selection_rows)),
            "source_type_counts": dict(Counter(row["source_type"] for row in selection_rows)),
            "source_label_counts": dict(Counter(row["source_label"] for row in selection_rows)),
            "selection": selection_rows,
            "notes": [
                "Selection excludes all placement signatures already simulated in v3a.",
                "score_mean/score_std come from the v3b 10-model surrogate ensemble before new Abaqus labels exist.",
                "Primary purpose is improving high-risk-tail surrogate regression and recall.",
            ],
        },
    )

    print(f"Wrote v3c layouts: {layouts_out} ({len(output_layouts)} rows)")
    print(f"Wrote v3c mesh20 jobs: {jobs_out} ({len(jobs)} rows)")
    print(f"Wrote v3c selection manifest: {selection_out}")
    print(f"Wrote v3c candidate scores: {scores_out} ({len(scored_rows)} rows)")


if __name__ == "__main__":
    main()
