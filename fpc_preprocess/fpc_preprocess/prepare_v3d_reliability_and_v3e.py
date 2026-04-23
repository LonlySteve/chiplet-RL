"""Freeze v3d surrogate evidence and prepare the next v3e expansion.

This script creates three reproducible Phase 4 reliability artifacts:

1. A locked v3d baseline package with the current ensemble ranking and metrics.
2. A mesh15 reference-validation layout/job set for simulation credibility checks.
3. A v3e active-learning mesh20 layout/job set scored by the v3d ensemble.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from layout_source_utils import collect_layout_records
from prepare_v3a_expansion import JOB_FIELDS, SOURCE_FILES, build_jobs, placement_key
from stress_pipeline_common import read_csv_rows, read_json, read_jsonl, utc_now, write_csv, write_json, write_jsonl
from stress_surrogate import load_bundle


def make_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Prepare v3d reliability proof artifacts and v3e active expansion inputs.")
    p.add_argument("--pipeline-root", default=str(script_dir / "stress_pipeline_v3_reliability"))
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--skip-reference", action="store_true")
    p.add_argument("--skip-v3e", action="store_true")
    p.add_argument("--reference-layout-count", type=int, default=30)
    p.add_argument("--v3e-target-layouts", type=int, default=120)
    p.add_argument("--generated-random", type=int, default=280)
    p.add_argument("--generated-rl2m", type=int, default=80)
    p.add_argument("--seed-base", type=int, default=990000)
    p.add_argument("--high-tail-count", type=int, default=60)
    p.add_argument("--uncertainty-count", type=int, default=30)
    p.add_argument("--optimistic-count", type=int, default=15)
    p.add_argument("--diversity-count", type=int, default=15)
    p.add_argument("--uncertainty-min-score", type=float, default=0.55)
    p.add_argument("--material-version", default="02_layered")
    p.add_argument("--batch-mesh-version", default="v3_mesh20")
    p.add_argument("--reference-mesh-version", default="v3_mesh15")
    p.add_argument("--device", default="cpu")
    p.add_argument("--force-generate", action="store_true")
    return p


def to_float(value, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_score_map(path: Path, field: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        value = to_float(row.get(field))
        if layout_id and value is not None:
            scores[layout_id] = value
    return scores


def read_ensemble_ranking(path: Path) -> dict[str, dict]:
    rows = {}
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        if not layout_id:
            continue
        rows[layout_id] = {
            **row,
            "score_total_mean": to_float(row.get("score_total_mean"), 0.0),
            "score_total_std": to_float(row.get("score_total_std"), 0.0),
            "rank_low_to_high": int(to_float(row.get("rank_low_to_high"), 0) or 0),
        }
    return rows


def copy_if_exists(src: Path, dst: Path) -> str | None:
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst.resolve())


def freeze_v3d_baseline(pipeline_root: Path) -> dict:
    analysis_root = pipeline_root / "analysis" / "surrogate_v3d_v3ac_high_tail_stability"
    baseline_root = pipeline_root / "analysis" / "surrogate_v3d_baseline_locked"
    baseline_root.mkdir(parents=True, exist_ok=True)

    copied = {
        "ensemble_ranking": copy_if_exists(analysis_root / "ensemble_mean_ranking.csv", baseline_root / "v3d_ensemble_mean_ranking.csv"),
        "ensemble_summary_json": copy_if_exists(analysis_root / "ensemble_mean_summary.json", baseline_root / "ensemble_mean_summary.json"),
        "ensemble_summary_md": copy_if_exists(analysis_root / "ensemble_mean_summary.md", baseline_root / "ensemble_mean_summary.md"),
        "stability_summary_json": copy_if_exists(analysis_root / "stability_summary.json", baseline_root / "stability_summary.json"),
        "stability_summary_md": copy_if_exists(analysis_root / "stability_summary.md", baseline_root / "stability_summary.md"),
        "comparison_json": copy_if_exists(analysis_root / "v3b_vs_v3d_v3ac_comparison.json", baseline_root / "v3b_vs_v3d_v3ac_comparison.json"),
        "comparison_md": copy_if_exists(analysis_root / "v3b_vs_v3d_v3ac_comparison.md", baseline_root / "v3b_vs_v3d_v3ac_comparison.md"),
    }

    dataset_manifest = read_json(pipeline_root / "surrogate_dataset_region_rank_v3ac_mesh20" / "manifest.json", default={}) or {}
    combine_manifest = read_json(pipeline_root / "aggregated" / "v3ac_mesh20" / "combine_manifest.json", default={}) or {}
    v3c_manifest = read_json(pipeline_root / "aggregated" / "v3c_mesh20" / "dataset_build_manifest.json", default={}) or {}
    ensemble_summary = read_json(analysis_root / "ensemble_mean_summary.json", default={}) or {}
    stability_summary = read_json(analysis_root / "stability_summary.json", default={}) or {}
    bundle_dirs = sorted((pipeline_root / "bundles").glob("surrogate_v3d_v3ac_high_tail_train42_split*_bundle"))

    manifest = {
        "schema_version": "surrogate_v3d_baseline_locked_v1",
        "created_at": utc_now(),
        "baseline_id": "surrogate_v3d_v3ac_high_tail_ensemble",
        "source_analysis": str(analysis_root.resolve()),
        "baseline_root": str(baseline_root.resolve()),
        "training_dataset": str((pipeline_root / "surrogate_dataset_region_rank_v3ac_mesh20").resolve()),
        "layout_count": dataset_manifest.get("num_unique_layouts"),
        "sample_count": dataset_manifest.get("num_samples"),
        "target_schema": dataset_manifest.get("target_schema"),
        "load_cases": str((pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv").resolve()),
        "v3ac_combine_manifest": combine_manifest,
        "v3c_mesh20_manifest": v3c_manifest,
        "bundle_count": len(bundle_dirs),
        "bundle_dirs": [str(path.resolve()) for path in bundle_dirs],
        "recommended_selector": {
            "type": "ten_model_ensemble_mean",
            "ranking_csv": copied["ensemble_ranking"],
            "notes": "Use the ensemble mean ranking for batch selection; single-seed high-risk top10 still has one outlier split.",
        },
        "ensemble_metrics": ensemble_summary,
        "stability_aggregate": stability_summary.get("aggregate", {}),
        "copied_files": copied,
    }
    write_json(baseline_root / "baseline_manifest.json", manifest)

    mesh20 = ensemble_summary.get("mesh20", {})
    mesh15 = ensemble_summary.get("mesh15_spotcheck", {})
    lines = [
        "# Surrogate V3D Baseline Locked",
        "",
        f"Baseline: `{manifest['baseline_id']}`",
        f"Dataset layouts/samples: `{manifest['layout_count']}` / `{manifest['sample_count']}`",
        f"Bundles: `{manifest['bundle_count']}`",
        "",
        "| reference | layouts | Spearman | pairwise | high top5 | high top10 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| mesh20 v3ac | {mesh20.get('num_layouts', '')} | {mesh20.get('spearman', '')} | "
            f"{(mesh20.get('pairwise') or {}).get('agreement', '')} | {mesh20.get('high_top5_overlap', '')} | "
            f"{mesh20.get('high_top10_overlap', '')} |"
        ),
        (
            f"| mesh15 spot-check | {mesh15.get('num_layouts', '')} | {mesh15.get('spearman', '')} | "
            f"{(mesh15.get('pairwise') or {}).get('agreement', '')} | {mesh15.get('high_top5_overlap', '')} | "
            f"{mesh15.get('high_top10_overlap', '')} |"
        ),
        "",
        "Decision: use the v3d ten-model ensemble mean as the current surrogate baseline for screening and active learning.",
    ]
    (baseline_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def select_reference_layouts(pipeline_root: Path, layout_count: int, material_version: str, mesh_version: str) -> dict:
    layouts_path = pipeline_root / "inputs" / "layouts" / "layouts_v3ac_mix270.jsonl"
    loads_path = pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    score_path = pipeline_root / "aggregated" / "v3ac_mesh20" / "scores" / "layout_region_score_v3.csv"
    v3d_rank_path = pipeline_root / "analysis" / "surrogate_v3d_v3ac_high_tail_stability" / "ensemble_mean_ranking.csv"
    v3b_ref_rank_path = pipeline_root / "analysis" / "surrogate_v3b_high_tail_on_v3ac_reference" / "ensemble_mean_ranking.csv"

    layout_by_id = {row.get("layout_id", ""): row for row in read_jsonl(layouts_path)}
    true_scores = read_score_map(score_path, "region_stress_rank_combo_mean")
    v3d_pred = read_ensemble_ranking(v3d_rank_path)
    v3b_pred = read_ensemble_ranking(v3b_ref_rank_path) if v3b_ref_rank_path.exists() else {}
    selected: list[str] = []
    reason_tags: dict[str, list[str]] = {}

    def add(layout_id: str, reason: str, allow_over_count: bool = False) -> None:
        if not layout_id or layout_id not in layout_by_id:
            return
        reason_tags.setdefault(layout_id, [])
        if reason not in reason_tags[layout_id]:
            reason_tags[layout_id].append(reason)
        if layout_id not in selected and (allow_over_count or len(selected) < layout_count):
            selected.append(layout_id)

    true_ascending = sorted(true_scores, key=lambda lid: (true_scores[lid], lid))
    true_high = list(reversed(true_ascending[-10:]))
    true_low = true_ascending[:6]
    pred_ascending = sorted(v3d_pred, key=lambda lid: (v3d_pred[lid]["score_total_mean"], lid))
    pred_high = list(reversed(pred_ascending[-10:]))

    for layout_id in true_high:
        add(layout_id, "mesh20_true_high_top10")
    pred_high_set = set(pred_high)
    for layout_id in true_high:
        if layout_id not in pred_high_set:
            add(layout_id, "v3d_high_tail_miss")
    for layout_id in true_low:
        add(layout_id, "mesh20_true_low_top6")
    for layout_id in pred_high[:5]:
        add(layout_id, "v3d_predicted_high_top5")

    for layout_id in sorted(v3d_pred, key=lambda lid: (-float(v3d_pred[lid]["score_total_std"]), lid))[:8]:
        add(layout_id, "v3d_ensemble_uncertainty_top8")

    if v3b_pred:
        disagreement = []
        for layout_id, row in v3d_pred.items():
            old = v3b_pred.get(layout_id)
            if not old:
                continue
            disagreement.append((abs(int(row["rank_low_to_high"]) - int(old["rank_low_to_high"])), layout_id))
        for _delta, layout_id in sorted(disagreement, reverse=True)[:8]:
            add(layout_id, "v3b_v3d_rank_disagreement_top8")

    middle_pool = true_ascending[6 : max(6, len(true_ascending) - 10)]
    while len(selected) < layout_count and middle_pool:
        slot = len(selected)
        pos = round((slot + 1) * (len(middle_pool) - 1) / max(1, layout_count + 1))
        add(middle_pool[pos], "middle_risk_stratified_fill")
        middle_pool.pop(pos)

    selected = selected[:layout_count]
    selected_layouts = [layout_by_id[layout_id] for layout_id in selected]
    loads = read_csv_rows(loads_path)
    jobs = build_jobs(selected_layouts, loads, material_version, mesh_version)

    out_layouts = pipeline_root / "inputs" / "layouts" / "layouts_v3d_reference_mesh15.jsonl"
    out_jobs = pipeline_root / "inputs" / "job_manifest" / "jobs_v3d_reference_mesh15.csv"
    out_manifest = pipeline_root / "inputs" / "layouts" / "layout_selection_v3d_reference_mesh15.json"
    out_csv = pipeline_root / "analysis" / "simulation_reliability_v3d" / "reference_selection_mesh15.csv"

    selection_rows = []
    for index, layout_id in enumerate(selected, start=1):
        v3d = v3d_pred.get(layout_id, {})
        v3b = v3b_pred.get(layout_id, {})
        selection_rows.append(
            {
                "selection_index": index,
                "layout_id": layout_id,
                "reason_tags": ";".join(reason_tags.get(layout_id, [])),
                "mesh20_truth_score": true_scores.get(layout_id),
                "v3d_score_mean": v3d.get("score_total_mean"),
                "v3d_score_std": v3d.get("score_total_std"),
                "v3d_rank_low_to_high": v3d.get("rank_low_to_high"),
                "v3b_ref_score_mean": v3b.get("score_total_mean", ""),
                "v3b_ref_rank_low_to_high": v3b.get("rank_low_to_high", ""),
                "source_layout_id": layout_by_id[layout_id].get("source_layout_id", ""),
                "source_type": layout_by_id[layout_id].get("source_type", ""),
                "source_file": layout_by_id[layout_id].get("source_file", ""),
            }
        )

    write_jsonl(out_layouts, selected_layouts)
    write_csv(
        out_jobs,
        JOB_FIELDS,
        jobs,
    )
    write_csv(
        out_csv,
        [
            "selection_index",
            "layout_id",
            "reason_tags",
            "mesh20_truth_score",
            "v3d_score_mean",
            "v3d_score_std",
            "v3d_rank_low_to_high",
            "v3b_ref_score_mean",
            "v3b_ref_rank_low_to_high",
            "source_layout_id",
            "source_type",
            "source_file",
        ],
        selection_rows,
    )
    manifest = {
        "schema_version": "layout_selection_v3d_reference_mesh15_v1",
        "created_at": utc_now(),
        "purpose": "mesh15 reference set for simulation credibility: high-risk, low-risk, uncertainty, disagreement, and stratified middle layouts.",
        "input_layouts": str(layouts_path),
        "mesh20_score_csv": str(score_path),
        "v3d_ensemble_ranking": str(v3d_rank_path),
        "v3b_reference_ranking": str(v3b_ref_rank_path) if v3b_ref_rank_path.exists() else "",
        "output_layouts": str(out_layouts),
        "job_manifest": str(out_jobs),
        "selection_csv": str(out_csv),
        "layout_count": len(selected_layouts),
        "job_count": len(jobs),
        "mesh_version": mesh_version,
        "material_version": material_version,
        "selection_reason_counts": dict(Counter(tag for row in selection_rows for tag in row["reason_tags"].split(";") if tag)),
        "selection": selection_rows,
        "acceptance_checks": [
            "mesh20-vs-mesh15 Spearman on selected layouts should remain high.",
            "high-risk top5/top10 overlap should remain stable.",
            "hotspot coordinates and key-region stress drivers should be inspected for high-risk layouts.",
        ],
    }
    write_json(out_manifest, manifest)
    md_lines = [
        "# V3D Reference Mesh15 Selection",
        "",
        f"Layouts: `{len(selected_layouts)}`",
        f"Jobs: `{len(jobs)}`",
        f"Mesh: `{mesh_version}`",
        "",
        "## Reason Counts",
        "",
        "| reason | count |",
        "|---|---:|",
    ]
    for reason, count in sorted(manifest["selection_reason_counts"].items()):
        md_lines.append(f"| {reason} | {count} |")
    md_lines.extend(
        [
            "",
            "## Purpose",
            "",
            "Use this set to check whether the v3ac mesh20 truth remains stable under mesh15 reference simulation.",
            "The selection intentionally includes true high-risk, true low-risk, v3d misses, ensemble uncertainty, and v3b-v3d disagreement cases.",
        ]
    )
    (out_csv.parent / "reference_selection_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return manifest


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
    seen_signatures: set[str],
    candidate_by_sig: dict[str, dict],
) -> dict:
    stats = {
        "source_label": source_label,
        "source_file": source_file,
        "rows_seen": len(rows),
        "rows_added": 0,
        "already_simulated": 0,
        "duplicate_candidate": 0,
    }
    for row in rows:
        sig = placement_key(row)
        if not sig:
            continue
        if sig in seen_signatures:
            stats["already_simulated"] += 1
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


def score_candidate(bundles: list, layout: dict, loads: list[dict]) -> dict:
    scores = []
    for bundle in bundles:
        score = bundle.score_layout(layout, loads)
        scores.append(float(score.get("score_total", 0.0)))
    return {
        "score_mean": mean(scores),
        "score_std": pstdev(scores) if len(scores) > 1 else 0.0,
        "score_min": min(scores),
        "score_max": max(scores),
        "n_models": len(scores),
    }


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
    write_csv(path, fieldnames, [{field: row.get(field, "") for field in fieldnames} for row in rows])


def select_v3e_rows(
    scored_rows: list[dict],
    *,
    target: int,
    high_tail_count: int,
    uncertainty_count: int,
    optimistic_count: int,
    diversity_count: int,
    uncertainty_min_score: float,
) -> list[dict]:
    selected: list[dict] = []
    selected_sigs: set[str] = set()
    reason_counts: Counter = Counter()

    def add(row: dict, reason: str) -> bool:
        sig = str(row.get("placement_signature") or "")
        if not sig or sig in selected_sigs or len(selected) >= target:
            return False
        out = dict(row)
        out["selection_reason"] = reason
        selected.append(out)
        selected_sigs.add(sig)
        reason_counts[reason] += 1
        return True

    for row in sorted(scored_rows, key=lambda item: (-float(item["score_mean"]), -float(item["score_std"]), str(item["source_layout_id"]))):
        if reason_counts["high_predicted_risk"] >= high_tail_count:
            break
        add(row, "high_predicted_risk")

    for row in sorted(scored_rows, key=lambda item: (-float(item["score_std"]), -float(item["score_mean"]), str(item["source_layout_id"]))):
        if reason_counts["ensemble_disagreement"] >= uncertainty_count:
            break
        if float(row["score_mean"]) < uncertainty_min_score:
            continue
        add(row, "ensemble_disagreement")

    for row in sorted(scored_rows, key=lambda item: (float(item["score_mean"]), -float(item["score_std"]), str(item["source_layout_id"]))):
        if reason_counts["optimistic_uncertain_low_risk"] >= optimistic_count:
            break
        add(row, "optimistic_uncertain_low_risk")

    remaining = [row for row in sorted(scored_rows, key=lambda item: float(item["score_mean"])) if row.get("placement_signature") not in selected_sigs]
    if remaining and diversity_count > 0:
        for slot in range(diversity_count):
            if len(selected) >= target or reason_counts["score_range_diversity"] >= diversity_count:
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


def prepare_v3e_expansion(args: argparse.Namespace, pipeline_root: Path) -> dict:
    script_dir = Path(__file__).resolve().parent
    analysis_dir = pipeline_root / "analysis" / "surrogate_v3e_active_expansion"
    candidate_dir = analysis_dir / "candidate_records"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    simulated_layouts = read_jsonl(pipeline_root / "inputs" / "layouts" / "layouts_v3ac_mix270.jsonl")
    seen_signatures = {placement_key(row) for row in simulated_layouts if placement_key(row)}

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
                seen_signatures=seen_signatures,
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
            source_label="generated_random_v3e",
            source_file=str(random_path.relative_to(script_dir)).replace("\\", "/"),
            seen_signatures=seen_signatures,
            candidate_by_sig=candidate_by_sig,
        )
    )
    candidate_stats.append(
        add_candidates(
            rl2m_rows,
            source_label="generated_rl2m_v3e",
            source_file=str(rl2m_path.relative_to(script_dir)).replace("\\", "/"),
            seen_signatures=seen_signatures,
            candidate_by_sig=candidate_by_sig,
        )
    )

    bundle_dirs = sorted((pipeline_root / "bundles").glob("surrogate_v3d_v3ac_high_tail_train42_split*_bundle"))
    if not bundle_dirs:
        raise FileNotFoundError("No v3d high-tail bundles found for candidate scoring.")
    bundles = [load_bundle(bundle_dir=path, device=args.device) for path in bundle_dirs]
    loads_path = pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    loads = read_csv_rows(loads_path)

    scored_rows: list[dict] = []
    candidates = list(candidate_by_sig.values())
    for idx, candidate in enumerate(candidates, start=1):
        if idx == 1 or idx % 25 == 0:
            print(f"Scoring v3e candidate {idx}/{len(candidates)}")
        score = score_candidate(bundles, candidate, loads)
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

    selected = select_v3e_rows(
        scored_rows,
        target=args.v3e_target_layouts,
        high_tail_count=args.high_tail_count,
        uncertainty_count=args.uncertainty_count,
        optimistic_count=args.optimistic_count,
        diversity_count=args.diversity_count,
        uncertainty_min_score=args.uncertainty_min_score,
    )

    layouts_out = pipeline_root / "inputs" / "layouts" / f"layouts_v3e_active{args.v3e_target_layouts}.jsonl"
    selection_out = pipeline_root / "inputs" / "layouts" / f"layout_selection_v3e_active{args.v3e_target_layouts}.json"
    jobs_out = pipeline_root / "inputs" / "job_manifest" / "jobs_v3e_mesh20.csv"
    scores_out = analysis_dir / "candidate_scores_v3e.csv"

    output_layouts = []
    selection_rows = []
    for index, selected_row in enumerate(selected, start=1):
        layout = dict(selected_row["_layout"])
        source_layout_id = layout.get("layout_id", "")
        layout["layout_id"] = f"layout_v3e_{index:06d}"
        layout["source_layout_id"] = source_layout_id
        layout["source_file"] = selected_row.get("source_file", "")
        layout["v3e_selection_index"] = index
        layout["v3e_selection_reason"] = selected_row.get("selection_reason", "")
        layout["v3e_candidate_rank_by_mean"] = selected_row.get("candidate_rank_by_mean", "")
        layout["v3e_candidate_rank_by_std"] = selected_row.get("candidate_rank_by_std", "")
        layout["v3e_pred_score_mean"] = selected_row.get("score_mean", "")
        layout["v3e_pred_score_std"] = selected_row.get("score_std", "")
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
    manifest = {
        "schema_version": "layout_selection_v3e_active_learning_v1",
        "created_at": utc_now(),
        "layout_count": len(output_layouts),
        "target_layouts": args.v3e_target_layouts,
        "job_count": len(jobs),
        "batch_mesh_version": args.batch_mesh_version,
        "material_version": args.material_version,
        "load_cases": str(loads_path),
        "output_layouts": str(layouts_out),
        "job_manifest": str(jobs_out),
        "candidate_scores": str(scores_out),
        "candidate_count": len(scored_rows),
        "excluded_existing_layouts": len(seen_signatures),
        "candidate_stats": candidate_stats,
        "bundle_dirs": [str(path) for path in bundle_dirs],
        "selection_reason_counts": dict(Counter(row["selection_reason"] for row in selection_rows)),
        "source_type_counts": dict(Counter(row["source_type"] for row in selection_rows)),
        "source_label_counts": dict(Counter(row["source_label"] for row in selection_rows)),
        "selection": selection_rows,
        "notes": [
            "Selection excludes all placement signatures already simulated in v3a+v3c.",
            "score_mean/score_std come from the v3d 10-model surrogate ensemble.",
            "The mix targets high-risk tail recall, ensemble disagreement, optimistic uncertain low-risk candidates, and score-range diversity.",
        ],
    }
    write_json(selection_out, manifest)
    md_lines = [
        "# V3E Active-Learning Selection",
        "",
        f"Layouts: `{len(output_layouts)}`",
        f"Jobs: `{len(jobs)}`",
        f"Candidate pool: `{len(scored_rows)}`",
        f"Excluded already simulated signatures: `{len(seen_signatures)}`",
        "",
        "## Selection Reasons",
        "",
        "| reason | count |",
        "|---|---:|",
    ]
    for reason, count in sorted(manifest["selection_reason_counts"].items()):
        md_lines.append(f"| {reason} | {count} |")
    md_lines.extend(["", "## Source Types", "", "| source_type | count |", "|---|---:|"])
    for source_type, count in sorted(manifest["source_type_counts"].items()):
        md_lines.append(f"| {source_type} | {count} |")
    md_lines.extend(
        [
            "",
            "## Policy",
            "",
            "The v3e batch is selected by the v3d ten-model ensemble.",
            "It balances high predicted risk, ensemble disagreement, optimistic uncertain low-risk layouts, and score-range diversity.",
        ]
    )
    (analysis_dir / "selection_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    args = make_parser().parse_args()
    pipeline_root = Path(args.pipeline_root)

    if not args.skip_baseline:
        baseline = freeze_v3d_baseline(pipeline_root)
        print(f"Wrote v3d baseline lock: {baseline['baseline_root']}")

    if not args.skip_reference:
        reference = select_reference_layouts(
            pipeline_root,
            args.reference_layout_count,
            args.material_version,
            args.reference_mesh_version,
        )
        print(f"Wrote reference layouts: {reference['output_layouts']} ({reference['layout_count']} layouts)")
        print(f"Wrote reference jobs: {reference['job_manifest']} ({reference['job_count']} jobs)")

    if not args.skip_v3e:
        v3e = prepare_v3e_expansion(args, pipeline_root)
        print(f"Wrote v3e layouts: {v3e['output_layouts']} ({v3e['layout_count']} layouts)")
        print(f"Wrote v3e mesh20 jobs: {v3e['job_manifest']} ({v3e['job_count']} jobs)")


if __name__ == "__main__":
    main()
