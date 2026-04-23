"""Prepare v3g tail-strengthening Abaqus inputs.

v3g targets the strict high-risk tail that v3f still misses. It scores fresh
candidate layouts with v3f, v3d, and a 50/50 blend signal, then selects a mesh20
batch around high risk, model disagreement, uncertainty, and true-top10 miss
neighborhoods.
"""

from __future__ import annotations

import argparse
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
    p = argparse.ArgumentParser(description="Prepare v3g high-tail active expansion inputs.")
    p.add_argument("--pipeline-root", default=str(script_dir / "stress_pipeline_v3_reliability"))
    p.add_argument("--target-layouts", type=int, default=120)
    p.add_argument("--generated-random", type=int, default=360)
    p.add_argument("--generated-rl2m", type=int, default=120)
    p.add_argument("--seed-base", type=int, default=1030000)
    p.add_argument("--v3f-high-count", type=int, default=45)
    p.add_argument("--blend-high-count", type=int, default=25)
    p.add_argument("--miss-neighborhood-count", type=int, default=20)
    p.add_argument("--uncertainty-count", type=int, default=15)
    p.add_argument("--disagreement-count", type=int, default=10)
    p.add_argument("--diversity-count", type=int, default=5)
    p.add_argument("--material-version", default="02_layered")
    p.add_argument("--batch-mesh-version", default="v3_mesh20")
    p.add_argument("--reference-mesh-version", default="v3_mesh15")
    p.add_argument("--device", default="cpu")
    p.add_argument("--force-generate", action="store_true")
    return p


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = max(0.0, min(1.0, q)) * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def read_score_map(path: Path, field: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        if layout_id:
            scores[layout_id] = to_float(row.get(field))
    return scores


def read_ranking(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        if not layout_id:
            continue
        rows[layout_id] = {
            **row,
            "score_total_mean": to_float(row.get("score_total_mean")),
            "score_total_std": to_float(row.get("score_total_std")),
            "rank_low_to_high": to_int(row.get("rank_low_to_high")),
        }
    return rows


def rank_high_to_low(scores: dict[str, float]) -> dict[str, int]:
    ordered = sorted(scores, key=lambda lid: (-scores[lid], lid))
    return {layout_id: rank for rank, layout_id in enumerate(ordered, start=1)}


def component_grid_map(layout: dict) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for comp in layout.get("components", []) or []:
        refdes = str(comp.get("refdes") or "")
        if refdes:
            out[refdes] = (to_int(comp.get("row")), to_int(comp.get("col")))
    return out


def layout_distance(candidate: dict, anchors: list[dict]) -> float:
    cand = component_grid_map(candidate)
    if not cand or not anchors:
        return 1.0e9
    distances = []
    for anchor in anchors:
        ref = component_grid_map(anchor)
        common = sorted(set(cand) & set(ref))
        if not common:
            continue
        total = 0.0
        for refdes in common:
            ar, ac = ref[refdes]
            cr, cc = cand[refdes]
            total += abs(cr - ar) + abs(cc - ac)
        distances.append(total / max(1, len(common)))
    return min(distances) if distances else 1.0e9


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


def score_with_bundles(bundles: list, layout: dict, loads: list[dict]) -> dict:
    scores = []
    for bundle in bundles:
        score = bundle.score_layout(layout, loads)
        scores.append(float(score.get("score_total", 0.0)))
    return {
        "mean": mean(scores),
        "std": pstdev(scores) if len(scores) > 1 else 0.0,
        "min": min(scores),
        "max": max(scores),
        "n_models": len(scores),
    }


def select_rows(scored_rows: list[dict], args: argparse.Namespace) -> list[dict]:
    selected: list[dict] = []
    selected_sigs: set[str] = set()
    reason_counts: Counter = Counter()

    v3f_floor = percentile([float(row["v3f_score_mean"]) for row in scored_rows], 0.70)
    blend_floor = percentile([float(row["blend_score_mean"]) for row in scored_rows], 0.70)

    def add(row: dict, reason: str) -> bool:
        sig = str(row.get("placement_signature") or "")
        if not sig or sig in selected_sigs or len(selected) >= args.target_layouts:
            return False
        out = dict(row)
        out["selection_reason"] = reason
        selected.append(out)
        selected_sigs.add(sig)
        reason_counts[reason] += 1
        return True

    for row in sorted(scored_rows, key=lambda item: (-float(item["v3f_score_mean"]), -float(item["v3f_score_std"]), str(item["source_layout_id"]))):
        if reason_counts["v3f_high_predicted_risk"] >= args.v3f_high_count:
            break
        add(row, "v3f_high_predicted_risk")

    for row in sorted(scored_rows, key=lambda item: (-float(item["blend_score_mean"]), -float(item["v3f_v3d_disagreement"]), str(item["source_layout_id"]))):
        if reason_counts["blend_high_predicted_risk"] >= args.blend_high_count:
            break
        add(row, "blend_high_predicted_risk")

    near_pool = [
        row
        for row in scored_rows
        if float(row["v3f_score_mean"]) >= v3f_floor or float(row["blend_score_mean"]) >= blend_floor
    ]
    if len(near_pool) < args.miss_neighborhood_count:
        near_pool = scored_rows
    for row in sorted(near_pool, key=lambda item: (float(item["miss_anchor_distance"]), -float(item["v3f_score_mean"]), str(item["source_layout_id"]))):
        if reason_counts["miss_neighborhood_high_risk"] >= args.miss_neighborhood_count:
            break
        add(row, "miss_neighborhood_high_risk")

    for row in sorted(scored_rows, key=lambda item: (-float(item["v3f_score_std"]), -float(item["v3f_score_mean"]), str(item["source_layout_id"]))):
        if reason_counts["v3f_uncertainty_high_tail"] >= args.uncertainty_count:
            break
        if float(row["v3f_score_mean"]) < v3f_floor:
            continue
        add(row, "v3f_uncertainty_high_tail")

    for row in sorted(scored_rows, key=lambda item: (-float(item["v3f_v3d_disagreement"]), -float(item["blend_score_mean"]), str(item["source_layout_id"]))):
        if reason_counts["v3d_v3f_disagreement_high_tail"] >= args.disagreement_count:
            break
        if float(row["blend_score_mean"]) < blend_floor:
            continue
        add(row, "v3d_v3f_disagreement_high_tail")

    remaining = [
        row
        for row in sorted(scored_rows, key=lambda item: float(item["blend_score_mean"]))
        if row["placement_signature"] not in selected_sigs
    ]
    if remaining and args.diversity_count > 0:
        for slot in range(args.diversity_count):
            if reason_counts["score_range_diversity"] >= args.diversity_count:
                break
            idx = round(slot * (len(remaining) - 1) / max(1, args.diversity_count - 1))
            add(remaining[idx], "score_range_diversity")

    for row in sorted(scored_rows, key=lambda item: (-float(item["blend_score_mean"]), -float(item["v3f_score_mean"]), str(item["source_layout_id"]))):
        if len(selected) >= args.target_layouts:
            break
        add(row, "fill_blend_high_predicted_risk")

    if len(selected) < args.target_layouts:
        raise RuntimeError(f"Only selected {len(selected)} layouts; target was {args.target_layouts}.")
    return selected


def write_candidate_scores(path: Path, rows: list[dict]) -> None:
    fields = [
        "candidate_rank_by_v3f_mean",
        "candidate_rank_by_blend_mean",
        "candidate_rank_by_v3f_std",
        "candidate_rank_by_miss_distance",
        "source_label",
        "source_type",
        "source_layout_id",
        "seed",
        "hpwl_mm",
        "v3f_score_mean",
        "v3f_score_std",
        "v3f_score_min",
        "v3f_score_max",
        "v3f_n_models",
        "v3d_score_mean",
        "v3d_score_std",
        "v3d_n_models",
        "blend_score_mean",
        "v3f_v3d_disagreement",
        "miss_anchor_distance",
        "nearest_miss_layout_id",
        "placement_signature",
    ]
    write_csv(path, fields, [{field: row.get(field, "") for field in fields} for row in rows])


def build_tail_miss_analysis(pipeline_root: Path) -> tuple[list[dict], list[str]]:
    truth_path = pipeline_root / "aggregated" / "v3ace_mesh20" / "scores" / "layout_region_score_v3.csv"
    v3f_path = pipeline_root / "analysis" / "surrogate_v3f_v3ace_high_tail_stability" / "ensemble_mean_ranking.csv"
    v3d_path = pipeline_root / "analysis" / "surrogate_v3d_high_tail_on_v3ace_reference" / "ensemble_mean_ranking.csv"
    blend_path = pipeline_root / "analysis" / "surrogate_v3df_blend50_v3ace_reference" / "ensemble_blend50_ranking.csv"

    truth = read_score_map(truth_path, "region_stress_rank_combo_mean")
    v3f = read_ranking(v3f_path)
    v3d = read_ranking(v3d_path)
    blend = read_ranking(blend_path)
    true_high_rank = rank_high_to_low(truth)
    v3f_high_rank = rank_high_to_low({lid: row["score_total_mean"] for lid, row in v3f.items()})
    v3d_high_rank = rank_high_to_low({lid: row["score_total_mean"] for lid, row in v3d.items()})
    blend_high_rank = rank_high_to_low({lid: row["score_total_mean"] for lid, row in blend.items()})

    true_top10 = [layout_id for layout_id, _score in sorted(truth.items(), key=lambda item: (-item[1], item[0]))[:10]]
    rows = []
    misses = []
    for layout_id in true_top10:
        row = {
            "layout_id": layout_id,
            "true_score": truth.get(layout_id, ""),
            "true_high_rank": true_high_rank.get(layout_id, ""),
            "v3f_score_mean": (v3f.get(layout_id) or {}).get("score_total_mean", ""),
            "v3f_high_rank": v3f_high_rank.get(layout_id, ""),
            "v3d_score_mean": (v3d.get(layout_id) or {}).get("score_total_mean", ""),
            "v3d_high_rank": v3d_high_rank.get(layout_id, ""),
            "blend_score_mean": (blend.get(layout_id) or {}).get("score_total_mean", ""),
            "blend_high_rank": blend_high_rank.get(layout_id, ""),
            "v3f_hit_top10": v3f_high_rank.get(layout_id, 10**9) <= 10,
            "blend_hit_top10": blend_high_rank.get(layout_id, 10**9) <= 10,
        }
        if not row["v3f_hit_top10"]:
            misses.append(layout_id)
        rows.append(row)
    return rows, misses


def collect_candidates(args: argparse.Namespace, script_dir: Path, pipeline_root: Path, seen_signatures: set[str]) -> tuple[list[dict], list[dict]]:
    analysis_dir = pipeline_root / "analysis" / "surrogate_v3g_tail_strengthening"
    candidate_dir = analysis_dir / "candidate_records"
    candidate_dir.mkdir(parents=True, exist_ok=True)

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
            source_label="generated_random_v3g",
            source_file=str(random_path.relative_to(script_dir)).replace("\\", "/"),
            seen_signatures=seen_signatures,
            candidate_by_sig=candidate_by_sig,
        )
    )
    candidate_stats.append(
        add_candidates(
            rl2m_rows,
            source_label="generated_rl2m_v3g",
            source_file=str(rl2m_path.relative_to(script_dir)).replace("\\", "/"),
            seen_signatures=seen_signatures,
            candidate_by_sig=candidate_by_sig,
        )
    )
    return list(candidate_by_sig.values()), candidate_stats


def score_candidates(args: argparse.Namespace, pipeline_root: Path, candidates: list[dict], miss_layouts: list[dict]) -> list[dict]:
    v3f_bundle_dirs = sorted((pipeline_root / "bundles").glob("surrogate_v3f_v3ace_high_tail_train42_split*_bundle"))
    v3d_bundle_dirs = sorted((pipeline_root / "bundles").glob("surrogate_v3d_v3ac_high_tail_train42_split*_bundle"))
    if not v3f_bundle_dirs:
        raise FileNotFoundError("No v3f v3ace high-tail bundles found for v3g scoring.")
    if not v3d_bundle_dirs:
        raise FileNotFoundError("No v3d v3ac high-tail bundles found for v3g blend/disagreement scoring.")

    v3f_bundles = [load_bundle(bundle_dir=path, device=args.device) for path in v3f_bundle_dirs]
    v3d_bundles = [load_bundle(bundle_dir=path, device=args.device) for path in v3d_bundle_dirs]
    loads = read_csv_rows(pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv")

    scored_rows: list[dict] = []
    for idx, candidate in enumerate(candidates, start=1):
        if idx == 1 or idx % 25 == 0:
            print(f"Scoring v3g candidate {idx}/{len(candidates)}")
        v3f_score = score_with_bundles(v3f_bundles, candidate, loads)
        v3d_score = score_with_bundles(v3d_bundles, candidate, loads)
        nearest_miss = ""
        if miss_layouts:
            distances = [(layout_distance(candidate, [layout]), layout.get("layout_id", "")) for layout in miss_layouts]
            distances.sort(key=lambda item: (item[0], item[1]))
            nearest_miss = distances[0][1]
            miss_distance = distances[0][0]
        else:
            miss_distance = 1.0e9
        scored_rows.append(
            {
                "candidate_index": idx,
                "source_label": candidate.get("_candidate_source_label", ""),
                "source_file": candidate.get("_candidate_source_file", ""),
                "source_type": candidate.get("source_type", ""),
                "source_layout_id": candidate.get("layout_id", ""),
                "seed": candidate.get("seed", ""),
                "hpwl_mm": candidate.get("hpwl_mm", ""),
                "v3f_score_mean": v3f_score["mean"],
                "v3f_score_std": v3f_score["std"],
                "v3f_score_min": v3f_score["min"],
                "v3f_score_max": v3f_score["max"],
                "v3f_n_models": v3f_score["n_models"],
                "v3d_score_mean": v3d_score["mean"],
                "v3d_score_std": v3d_score["std"],
                "v3d_n_models": v3d_score["n_models"],
                "blend_score_mean": 0.5 * (v3f_score["mean"] + v3d_score["mean"]),
                "v3f_v3d_disagreement": abs(v3f_score["mean"] - v3d_score["mean"]),
                "miss_anchor_distance": miss_distance,
                "nearest_miss_layout_id": nearest_miss,
                "placement_signature": placement_key(candidate),
                "_layout": candidate,
            }
        )

    for rank, row in enumerate(sorted(scored_rows, key=lambda item: (-float(item["v3f_score_mean"]), str(item["source_layout_id"]))), start=1):
        row["candidate_rank_by_v3f_mean"] = rank
    for rank, row in enumerate(sorted(scored_rows, key=lambda item: (-float(item["blend_score_mean"]), str(item["source_layout_id"]))), start=1):
        row["candidate_rank_by_blend_mean"] = rank
    for rank, row in enumerate(sorted(scored_rows, key=lambda item: (-float(item["v3f_score_std"]), str(item["source_layout_id"]))), start=1):
        row["candidate_rank_by_v3f_std"] = rank
    for rank, row in enumerate(sorted(scored_rows, key=lambda item: (float(item["miss_anchor_distance"]), -float(item["v3f_score_mean"]))), start=1):
        row["candidate_rank_by_miss_distance"] = rank
    return scored_rows


def materialize_selection(
    args: argparse.Namespace,
    pipeline_root: Path,
    scored_rows: list[dict],
    selected: list[dict],
    candidate_stats: list[dict],
    miss_rows: list[dict],
    miss_layout_ids: list[str],
) -> dict:
    analysis_dir = pipeline_root / "analysis" / "surrogate_v3g_tail_strengthening"
    layouts_out = pipeline_root / "inputs" / "layouts" / f"layouts_v3g_tail{args.target_layouts}.jsonl"
    selection_out = pipeline_root / "inputs" / "layouts" / f"layout_selection_v3g_tail{args.target_layouts}.json"
    jobs_out = pipeline_root / "inputs" / "job_manifest" / "jobs_v3g_mesh20.csv"
    scores_out = analysis_dir / "candidate_scores_v3g.csv"
    loads_path = pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    loads = read_csv_rows(loads_path)

    output_layouts = []
    selection_rows = []
    for index, selected_row in enumerate(selected, start=1):
        layout = dict(selected_row["_layout"])
        source_layout_id = layout.get("layout_id", "")
        layout["layout_id"] = f"layout_v3g_{index:06d}"
        layout["source_layout_id"] = source_layout_id
        layout["source_file"] = selected_row.get("source_file", "")
        layout["v3g_selection_index"] = index
        layout["v3g_selection_reason"] = selected_row.get("selection_reason", "")
        layout["v3g_candidate_rank_by_v3f_mean"] = selected_row.get("candidate_rank_by_v3f_mean", "")
        layout["v3g_candidate_rank_by_blend_mean"] = selected_row.get("candidate_rank_by_blend_mean", "")
        layout["v3g_candidate_rank_by_miss_distance"] = selected_row.get("candidate_rank_by_miss_distance", "")
        layout["v3g_v3f_pred_score_mean"] = selected_row.get("v3f_score_mean", "")
        layout["v3g_blend_pred_score_mean"] = selected_row.get("blend_score_mean", "")
        layout["v3g_nearest_miss_layout_id"] = selected_row.get("nearest_miss_layout_id", "")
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
                "candidate_rank_by_v3f_mean": selected_row.get("candidate_rank_by_v3f_mean", ""),
                "candidate_rank_by_blend_mean": selected_row.get("candidate_rank_by_blend_mean", ""),
                "candidate_rank_by_v3f_std": selected_row.get("candidate_rank_by_v3f_std", ""),
                "candidate_rank_by_miss_distance": selected_row.get("candidate_rank_by_miss_distance", ""),
                "v3f_score_mean": selected_row.get("v3f_score_mean", ""),
                "v3f_score_std": selected_row.get("v3f_score_std", ""),
                "v3d_score_mean": selected_row.get("v3d_score_mean", ""),
                "v3d_score_std": selected_row.get("v3d_score_std", ""),
                "blend_score_mean": selected_row.get("blend_score_mean", ""),
                "v3f_v3d_disagreement": selected_row.get("v3f_v3d_disagreement", ""),
                "miss_anchor_distance": selected_row.get("miss_anchor_distance", ""),
                "nearest_miss_layout_id": selected_row.get("nearest_miss_layout_id", ""),
                "hpwl_mm": layout.get("hpwl_mm", ""),
                "placement_signature": placement_key(layout),
            }
        )

    jobs = build_jobs(output_layouts, loads, args.material_version, args.batch_mesh_version)
    write_jsonl(layouts_out, output_layouts)
    write_csv(jobs_out, JOB_FIELDS, jobs)
    write_candidate_scores(scores_out, scored_rows)

    selection_counts = dict(Counter(row["selection_reason"] for row in selection_rows))
    source_type_counts = dict(Counter(row["source_type"] for row in selection_rows))
    source_label_counts = dict(Counter(row["source_label"] for row in selection_rows))
    manifest = {
        "schema_version": "layout_selection_v3g_tail_strengthening_v1",
        "created_at": utc_now(),
        "layout_count": len(output_layouts),
        "target_layouts": args.target_layouts,
        "job_count": len(jobs),
        "batch_mesh_version": args.batch_mesh_version,
        "reference_mesh_version": args.reference_mesh_version,
        "material_version": args.material_version,
        "load_cases": str(loads_path),
        "output_layouts": str(layouts_out),
        "job_manifest": str(jobs_out),
        "candidate_scores": str(scores_out),
        "candidate_count": len(scored_rows),
        "candidate_stats": candidate_stats,
        "true_top10_miss_layout_ids": miss_layout_ids,
        "true_top10_analysis": miss_rows,
        "selection_reason_counts": selection_counts,
        "source_type_counts": source_type_counts,
        "source_label_counts": source_label_counts,
        "selection": selection_rows,
        "notes": [
            "Selection excludes all placement signatures already simulated in v3ace.",
            "v3f_score_* comes from the v3f v3ace ten-model ensemble.",
            "v3d_score_* comes from the prior v3d ensemble and is used for blend/disagreement.",
            "miss_anchor_distance is the mean grid Manhattan distance to the nearest v3f true-top10 miss layout.",
            "The policy intentionally targets strict high-risk retrieval instead of generic scaling.",
        ],
    }
    write_json(selection_out, manifest)

    md_lines = [
        "# V3G Tail-Strengthening Selection",
        "",
        f"Layouts: `{len(output_layouts)}`",
        f"Jobs: `{len(jobs)}`",
        f"Candidate pool: `{len(scored_rows)}`",
        "",
        "## True Top10 Miss Anchors",
        "",
    ]
    for layout_id in miss_layout_ids:
        md_lines.append(f"- `{layout_id}`")
    md_lines.extend(["", "## Selection Reasons", "", "| reason | count |", "|---|---:|"])
    for reason, count in sorted(selection_counts.items()):
        md_lines.append(f"| {reason} | {count} |")
    md_lines.extend(["", "## Source Types", "", "| source_type | count |", "|---|---:|"])
    for source_type, count in sorted(source_type_counts.items()):
        md_lines.append(f"| {source_type} | {count} |")
    md_lines.extend(
        [
            "",
            "## Policy",
            "",
            "v3g spends Abaqus budget on high predicted risk, blend-confirmed high risk, v3f uncertainty, v3d-v3f disagreement, and candidates near known v3f true-top10 miss anchors.",
        ]
    )
    (analysis_dir / "selection_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    args = make_parser().parse_args()
    script_dir = Path(__file__).resolve().parent
    pipeline_root = Path(args.pipeline_root).resolve()
    analysis_dir = pipeline_root / "analysis" / "surrogate_v3g_tail_strengthening"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    v3ace_layouts_path = pipeline_root / "inputs" / "layouts" / "layouts_v3ace_mix390.jsonl"
    v3ace_layouts = read_jsonl(v3ace_layouts_path)
    layout_by_id = {row.get("layout_id", ""): row for row in v3ace_layouts}
    seen_signatures = {placement_key(row) for row in v3ace_layouts if placement_key(row)}

    miss_rows, miss_layout_ids = build_tail_miss_analysis(pipeline_root)
    miss_layouts = [layout_by_id[layout_id] for layout_id in miss_layout_ids if layout_id in layout_by_id]
    write_csv(
        analysis_dir / "v3f_true_top10_miss_analysis.csv",
        [
            "layout_id",
            "true_score",
            "true_high_rank",
            "v3f_score_mean",
            "v3f_high_rank",
            "v3d_score_mean",
            "v3d_high_rank",
            "blend_score_mean",
            "blend_high_rank",
            "v3f_hit_top10",
            "blend_hit_top10",
        ],
        miss_rows,
    )

    candidates, candidate_stats = collect_candidates(args, script_dir, pipeline_root, seen_signatures)
    scored_rows = score_candidates(args, pipeline_root, candidates, miss_layouts)
    selected = select_rows(scored_rows, args)
    manifest = materialize_selection(args, pipeline_root, scored_rows, selected, candidate_stats, miss_rows, miss_layout_ids)

    print(f"Wrote v3g layouts: {manifest['output_layouts']} ({manifest['layout_count']} rows)")
    print(f"Wrote v3g mesh20 jobs: {manifest['job_manifest']} ({manifest['job_count']} rows)")
    print(f"Wrote v3g selection manifest with {manifest['candidate_count']} candidates")


if __name__ == "__main__":
    main()
