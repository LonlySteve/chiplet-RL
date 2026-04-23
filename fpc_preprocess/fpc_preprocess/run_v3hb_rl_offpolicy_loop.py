"""
Run an off-policy RL candidate loop with the v3h-b stress ensemble.

The loop is intentionally offline:
1. collect candidate layouts from random/RL rollouts and optional JSONL pools;
2. score each layout with the frozen v3h-b 10-seed ensemble;
3. use the balanced scorer for the main HPWL/stress ranking;
4. use the high-recall scorer as a conservative high-risk filter;
5. export a small candidate set for Abaqus sanity checking.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
from copy import deepcopy
from pathlib import Path

import numpy as np

from layout_source_utils import collect_layout_records, placement_signature
from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl
from stress_surrogate import load_bundle


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_BUNDLE_GLOB = str(PIPELINE_ROOT / "bundles" / "surrogate_v3hb_focus015_lite_cuda_train42_split*_bundle")
DEFAULT_LOADS = PIPELINE_ROOT / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
DEFAULT_OUT_DIR = PIPELINE_ROOT / "analysis" / "rl_offpolicy_v3hb_balanced_recall"

SCORE_FIELDS = [
    "layout_id",
    "original_layout_id",
    "source_type",
    "source_run",
    "seed",
    "policy_mode",
    "hpwl_mm",
    "placement_quality",
    "score_total_mean",
    "score_total_std",
    "score_total_min",
    "score_total_max",
    "balanced_score",
    "high_recall_score",
    "hpwl_norm",
    "balanced_score_norm",
    "high_recall_score_norm",
    "objective_cost",
    "main_reward",
    "high_recall_filter_threshold",
    "high_recall_filtered",
    "pareto_feasible",
    "rank_objective_all",
    "rank_objective_feasible",
    "rank_balanced_low_to_high",
    "rank_high_recall_high_to_low",
    "n_models",
    "n_loads_evaluated",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run v3h-b RL/off-policy candidate scoring and filtering.")
    p.add_argument("--sources", default="random,rl_2m", help="Comma-separated rollout sources.")
    p.add_argument("--num-layouts-per-source", type=int, default=40, help="Layouts to collect per rollout source.")
    p.add_argument("--seed-base", type=int, default=32000, help="Base seed for candidate rollouts.")
    p.add_argument("--policy-mode", default="stochastic", choices=("deterministic", "stochastic"))
    p.add_argument("--rl-device", default="cpu", help="Device used to load RL checkpoints.")
    p.add_argument("--rl-model-path", default="", help="Optional checkpoint for source=rl_checkpoint.")
    p.add_argument("--checkpoint-paths", default="", help="Optional comma-separated explicit historical RL checkpoints.")
    p.add_argument("--checkpoint-labels", default="", help="Optional comma-separated labels for --checkpoint-paths.")
    p.add_argument("--num-layouts-per-checkpoint", type=int, default=40, help="Layouts to collect per explicit checkpoint.")
    p.add_argument("--max-attempts", type=int, default=0, help="Max attempts per source. 0 means auto.")
    p.add_argument("--allow-duplicates", action="store_true", help="Keep duplicate placement signatures.")
    p.add_argument("--layout-jsonl", default="", help="Optional comma-separated existing layout JSONL pools.")
    p.add_argument("--perturb-layout-jsonl", default="", help="Optional comma-separated base layout pools for local perturbations.")
    p.add_argument("--num-perturbations", type=int, default=0, help="Local perturbation layouts to generate from base pools.")
    p.add_argument("--perturb-seed", type=int, default=12345, help="Seed for local perturbation generation.")
    p.add_argument("--perturb-radius-cells", type=int, default=2, help="Max row/col shift for each local perturbation move.")
    p.add_argument("--perturb-max-components", type=int, default=8, help="Max components moved per perturbed layout.")
    p.add_argument("--bundle-glob", default=DEFAULT_BUNDLE_GLOB, help="Glob for v3h-b ensemble bundle dirs.")
    p.add_argument("--loads", default=str(DEFAULT_LOADS), help="Load case CSV path.")
    p.add_argument("--stress-device", default="cuda", help="Device for surrogate inference; falls back in bundle loader.")
    p.add_argument("--balanced-std-lambda", type=float, default=-0.5, help="Balanced scorer: mean + lambda * std.")
    p.add_argument("--high-recall-std-lambda", type=float, default=2.05, help="High-recall scorer: mean + lambda * std.")
    p.add_argument("--hpwl-weight", type=float, default=0.55, help="Weight for normalized HPWL in objective.")
    p.add_argument("--stress-weight", type=float, default=0.45, help="Weight for normalized balanced stress in objective.")
    p.add_argument(
        "--high-recall-filter-quantile",
        type=float,
        default=0.90,
        help="Reject layouts at or above this high-recall risk quantile.",
    )
    p.add_argument("--num-abaqus-candidates", type=int, default=24, help="Candidate layouts to export for Abaqus sanity.")
    p.add_argument("--num-high-risk-controls", type=int, default=6, help="Filtered high-risk controls in sanity export.")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory.")
    return p


def parse_csv_list(value: str) -> list[str]:
    if str(value or "").strip().lower() in {"", "none", "null", "false"}:
        return []
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def resolve_input_path(value: str, base_dir: Path = SCRIPT_DIR) -> Path:
    path = Path(value)
    if path.exists() or path.is_absolute():
        return path
    return base_dir / path


def slugify_label(value: str, default: str = "checkpoint") -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip()).strip("_").lower()
    return (slug or default)[:64]


def derive_checkpoint_label(path: Path) -> str:
    stem = path.stem
    if stem.startswith("fpc_v2_"):
        stem = stem[len("fpc_v2_") :]
    return slugify_label(f"{path.parent.name}_{stem}")


def safe_float(value, default: float | None = None) -> float | None:
    try:
        if value in ("", None):
            return default
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def minmax_norm(value: float | None, low: float, high: float, missing: float = 1.0) -> float:
    if value is None:
        return missing
    span = high - low
    if span <= 1e-12:
        return 0.0
    return float((value - low) / span)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "p50": None, "p90": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(arr.max()),
    }


def ensure_unique_layout_ids(layouts: list[dict]) -> list[dict]:
    counts: dict[str, int] = {}
    unique = []
    for idx, layout in enumerate(layouts, start=1):
        row = dict(layout)
        original_id = str(row.get("layout_id") or f"layout_{idx:06d}")
        count = counts.get(original_id, 0) + 1
        counts[original_id] = count
        row["original_layout_id"] = row.get("original_layout_id", original_id)
        if count > 1:
            row["layout_id"] = f"{original_id}_dup{count:03d}"
        else:
            row["layout_id"] = original_id
        unique.append(row)
    return unique


def relabel_checkpoint_layouts(layouts: list[dict], checkpoint_path: Path, label: str) -> list[dict]:
    relabeled = []
    safe_label = slugify_label(label)
    for idx, layout in enumerate(layouts, start=1):
        row = dict(layout)
        original_id = str(row.get("layout_id") or f"layout_rl_checkpoint_{idx:06d}")
        row["original_layout_id"] = row.get("original_layout_id", original_id)
        row["layout_id"] = f"layout_rlckpt_{safe_label}_{idx:06d}"
        row["source_type"] = f"rl_checkpoint_{safe_label}"
        row["source_run"] = checkpoint_path.parent.name
        row["source_model_path"] = str(checkpoint_path)
        row["checkpoint_label"] = safe_label
        relabeled.append(row)
    return relabeled


def load_netlist_nets(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    nets = payload.get("nets", {})
    return nets if isinstance(nets, dict) else {}


def compute_hpwl_mm(components: list[dict], nets: dict, mm_per_cell: float) -> float | None:
    if not nets:
        return None
    by_refdes = {str(row.get("refdes")): row for row in components if row.get("refdes")}
    total = 0.0
    for pins in nets.values():
        seen: set[str] = set()
        coords = []
        for pin in pins:
            refdes = str(pin.get("component", ""))
            if not refdes or refdes in seen or refdes not in by_refdes:
                continue
            seen.add(refdes)
            comp = by_refdes[refdes]
            row = safe_float(comp.get("row"), 0.0) or 0.0
            col = safe_float(comp.get("col"), 0.0) or 0.0
            coords.append((col * mm_per_cell, row * mm_per_cell))
        if len(coords) < 2:
            continue
        xs = [item[0] for item in coords]
        ys = [item[1] for item in coords]
        total += (max(xs) - min(xs)) + (max(ys) - min(ys))
    return float(total)


def is_fixed_component(component: dict) -> bool:
    value = component.get("is_fixed", False)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def component_rect(component: dict, row: int | None = None, col: int | None = None) -> tuple[int, int, int, int]:
    r = int(row if row is not None else component.get("row", 0))
    c = int(col if col is not None else component.get("col", 0))
    h = int(component.get("grid_h", 1) or 1)
    w = int(component.get("grid_w", 1) or 1)
    return r, c, h, w


def rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ar, ac, ah, aw = a
    br, bc, bh, bw = b
    return not (ar + ah <= br or br + bh <= ar or ac + aw <= bc or bc + bw <= ac)


def can_place_component(components: list[dict], index: int, row: int, col: int, grid_size: int) -> bool:
    h = int(components[index].get("grid_h", 1) or 1)
    w = int(components[index].get("grid_w", 1) or 1)
    if row < 0 or col < 0 or row + h > grid_size or col + w > grid_size:
        return False
    candidate = component_rect(components[index], row=row, col=col)
    for other_idx, other in enumerate(components):
        if other_idx == index:
            continue
        if rects_overlap(candidate, component_rect(other)):
            return False
    return True


def update_component_position(component: dict, row: int, col: int, mm_per_cell: float) -> None:
    component["row"] = int(row)
    component["col"] = int(col)
    grid_h = int(component.get("grid_h", 1) or 1)
    grid_w = int(component.get("grid_w", 1) or 1)
    component["x_mm"] = float(col * mm_per_cell)
    component["y_mm"] = float(row * mm_per_cell)
    component["center_x_mm"] = float((col + grid_w / 2.0) * mm_per_cell)
    component["center_y_mm"] = float((row + grid_h / 2.0) * mm_per_cell)


def valid_layout_geometry(components: list[dict], grid_size: int) -> bool:
    for index, component in enumerate(components):
        row, col, h, w = component_rect(component)
        if row < 0 or col < 0 or row + h > grid_size or col + w > grid_size:
            return False
        for other in components[index + 1 :]:
            if rects_overlap((row, col, h, w), component_rect(other)):
                return False
    return True


def generate_perturbed_layouts(args: argparse.Namespace, seen_signatures: set[str]) -> tuple[list[dict], dict]:
    if args.num_perturbations <= 0:
        return [], {"requested_layouts": 0, "exported_layouts": 0, "attempts": 0, "base_pools": []}

    base_layouts: list[dict] = []
    pool_summaries = []
    for pool_path_raw in parse_csv_list(args.perturb_layout_jsonl):
        pool_path = resolve_input_path(pool_path_raw)
        pool_rows = read_jsonl(pool_path)
        base_layouts.extend(pool_rows)
        pool_summaries.append({"path": str(pool_path), "read": len(pool_rows)})

    if not base_layouts:
        return [], {
            "requested_layouts": args.num_perturbations,
            "exported_layouts": 0,
            "attempts": 0,
            "base_pools": pool_summaries,
            "warning": "no base layouts loaded",
        }

    rng = random.Random(args.perturb_seed)
    nets = load_netlist_nets(SCRIPT_DIR / "netlist_graph.json")
    results: list[dict] = []
    attempts = 0
    max_attempts = max(args.num_perturbations * 25, args.num_perturbations)
    radius = max(1, int(args.perturb_radius_cells))
    max_components = max(1, int(args.perturb_max_components))

    while len(results) < args.num_perturbations and attempts < max_attempts:
        attempts += 1
        base = rng.choice(base_layouts)
        components = deepcopy(base.get("components", []))
        if not components:
            continue
        grid_size = int(base.get("grid_size", 40) or 40)
        mm_per_cell = float(base.get("mm_per_cell", 1.0) or 1.0)
        movable = [idx for idx, comp in enumerate(components) if not is_fixed_component(comp)]
        if not movable:
            continue

        rng.shuffle(movable)
        n_moves = rng.randint(1, min(max_components, len(movable)))
        moved = 0
        for index in movable[:n_moves]:
            old_row = int(components[index].get("row", 0) or 0)
            old_col = int(components[index].get("col", 0) or 0)
            for _ in range(20):
                dr = rng.randint(-radius, radius)
                dc = rng.randint(-radius, radius)
                if dr == 0 and dc == 0:
                    continue
                new_row = old_row + dr
                new_col = old_col + dc
                if can_place_component(components, index, new_row, new_col, grid_size):
                    update_component_position(components[index], new_row, new_col, mm_per_cell)
                    moved += 1
                    break

        if moved == 0 or not valid_layout_geometry(components, grid_size):
            continue

        signature = placement_signature(components)
        if not args.allow_duplicates and signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        hpwl = compute_hpwl_mm(components, nets, mm_per_cell)
        if hpwl is None:
            hpwl = safe_float(base.get("hpwl_mm"))
        layout_index = len(results) + 1
        original_id = str(base.get("layout_id") or f"base_{layout_index:06d}")
        terminal_info = dict(base.get("terminal_info") or {})
        if hpwl is not None:
            terminal_info["hpwl"] = float(hpwl)
            terminal_info["placement_quality"] = 1.0 / (1.0 + float(hpwl) / 3000.0)
        terminal_info["perturbed_from_layout_id"] = original_id
        terminal_info["perturb_moved_components"] = moved

        results.append(
            {
                "schema_version": base.get("schema_version", "layout_v1"),
                "layout_id": f"layout_perturb_{layout_index:06d}",
                "original_layout_id": original_id,
                "board_id": base.get("board_id", "wandai_hw_v2p4"),
                "source_type": "perturb",
                "source_run": str(base.get("source_type") or base.get("source_run") or "local"),
                "seed": args.perturb_seed + attempts,
                "grid_size": grid_size,
                "mm_per_cell": mm_per_cell,
                "hpwl_mm": hpwl,
                "n_components": len(components),
                "policy_mode": "local_perturb",
                "terminal_info": terminal_info,
                "placement_signature": signature,
                "is_placeholder": False,
                "components": sorted(components, key=lambda row: str(row.get("refdes", ""))),
            }
        )

    summary = {
        "requested_layouts": args.num_perturbations,
        "exported_layouts": len(results),
        "attempts": attempts,
        "base_pools": pool_summaries,
        "perturb_seed": args.perturb_seed,
        "perturb_radius_cells": radius,
        "perturb_max_components": max_components,
    }
    return results, summary


def collect_candidate_layouts(args: argparse.Namespace) -> tuple[list[dict], dict]:
    layouts: list[dict] = []
    summaries = {"rollout_sources": {}, "checkpoint_sources": [], "layout_jsonl": [], "perturbations": {}}
    seen_signatures = set()

    for source_idx, source in enumerate(parse_csv_list(args.sources)):
        model_path = Path(args.rl_model_path) if args.rl_model_path and source == "rl_checkpoint" else None
        source_layouts, summary = collect_layout_records(
            source=source,
            data_dir=SCRIPT_DIR,
            num_layouts=args.num_layouts_per_source,
            start_seed=args.seed_base + source_idx * 10000,
            model_path=model_path,
            deterministic=args.policy_mode == "deterministic",
            device=args.rl_device,
            allow_duplicates=args.allow_duplicates,
            max_attempts=(args.max_attempts or None),
        )
        summaries["rollout_sources"][source] = summary
        for layout in source_layouts:
            signature = layout.get("placement_signature") or placement_signature(layout.get("components", []))
            if not args.allow_duplicates and signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            layouts.append(layout)

    checkpoint_paths = [resolve_input_path(path) for path in parse_csv_list(args.checkpoint_paths)]
    checkpoint_labels = parse_csv_list(args.checkpoint_labels)
    for checkpoint_idx, checkpoint_path in enumerate(checkpoint_paths):
        label = checkpoint_labels[checkpoint_idx] if checkpoint_idx < len(checkpoint_labels) else derive_checkpoint_label(checkpoint_path)
        checkpoint_layouts, summary = collect_layout_records(
            source="rl_checkpoint",
            data_dir=SCRIPT_DIR,
            num_layouts=args.num_layouts_per_checkpoint,
            start_seed=args.seed_base + 50000 + checkpoint_idx * 10000,
            model_path=checkpoint_path,
            deterministic=args.policy_mode == "deterministic",
            device=args.rl_device,
            allow_duplicates=args.allow_duplicates,
            max_attempts=(args.max_attempts or None),
        )
        checkpoint_layouts = relabel_checkpoint_layouts(checkpoint_layouts, checkpoint_path, label)
        kept = 0
        for layout in checkpoint_layouts:
            signature = layout.get("placement_signature") or placement_signature(layout.get("components", []))
            if not args.allow_duplicates and signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            layouts.append(layout)
            kept += 1
        summary.update({"checkpoint_label": slugify_label(label), "kept_after_global_dedup": kept})
        summaries["checkpoint_sources"].append(summary)

    for pool_path_raw in parse_csv_list(args.layout_jsonl):
        pool_path = resolve_input_path(pool_path_raw)
        pool_rows = read_jsonl(pool_path)
        kept = 0
        for layout in pool_rows:
            signature = layout.get("placement_signature") or placement_signature(layout.get("components", []))
            if not args.allow_duplicates and signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            layouts.append(layout)
            kept += 1
        summaries["layout_jsonl"].append({"path": str(pool_path), "read": len(pool_rows), "kept": kept})

    perturb_layouts, perturb_summary = generate_perturbed_layouts(args, seen_signatures)
    layouts.extend(perturb_layouts)
    summaries["perturbations"] = perturb_summary

    return ensure_unique_layout_ids(layouts), summaries


def resolve_bundle_paths(pattern: str) -> list[Path]:
    import glob

    bundle_paths = sorted(Path(path) for path in glob.glob(pattern) if Path(path).is_dir())
    if not bundle_paths:
        bundle_paths = sorted(Path(path) for path in Path().glob(pattern) if Path(path).is_dir())
    if not bundle_paths:
        raise FileNotFoundError(f"No bundle directories matched: {pattern}")
    return bundle_paths


def score_with_ensemble(layouts: list[dict], loads: list[dict], bundle_paths: list[Path], device: str) -> tuple[dict, dict]:
    by_layout = {
        layout["layout_id"]: {
            "scores": [],
            "n_loads": [],
        }
        for layout in layouts
    }
    bundle_manifests = []
    for index, bundle_path in enumerate(bundle_paths, start=1):
        print(f"[{utc_now()}] scoring bundle {index}/{len(bundle_paths)}: {bundle_path}", flush=True)
        bundle = load_bundle(bundle_path, device=device)
        bundle_manifests.append(
            {
                "bundle_dir": str(bundle_path.resolve()),
                "inference_mode": "learned_model" if bundle.has_learned_model else "heuristic_fallback",
                "is_scaffold_only": bool(bundle.is_scaffold_only),
            }
        )
        for layout in layouts:
            score = bundle.score_layout(layout, loads)
            bucket = by_layout[layout["layout_id"]]
            bucket["scores"].append(float(score.get("score_total", 0.0)))
            bucket["n_loads"].append(int(score.get("n_loads_evaluated", len(loads))))
        del bundle
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return by_layout, {"bundles": bundle_manifests}


def add_ranks(rows: list[dict], field: str, rank_field: str, reverse: bool = False, feasible_only: bool = False) -> None:
    ranked = rows
    if feasible_only:
        ranked = [row for row in rows if not row["high_recall_filtered"]]
    ranked = sorted(ranked, key=lambda row: (safe_float(row.get(field), 0.0), row["layout_id"]), reverse=reverse)
    for rank, row in enumerate(ranked, start=1):
        row[rank_field] = rank
    for row in rows:
        row.setdefault(rank_field, "")


def mark_pareto_feasible(rows: list[dict]) -> None:
    feasible = [row for row in rows if not row["high_recall_filtered"] and safe_float(row.get("hpwl_mm")) is not None]
    for row in rows:
        row["pareto_feasible"] = False
    for row in feasible:
        hpwl = float(row["hpwl_mm"])
        stress = float(row["balanced_score"])
        dominated = False
        for other in feasible:
            if other is row:
                continue
            other_hpwl = float(other["hpwl_mm"])
            other_stress = float(other["balanced_score"])
            if other_hpwl <= hpwl and other_stress <= stress and (other_hpwl < hpwl or other_stress < stress):
                dominated = True
                break
        row["pareto_feasible"] = not dominated


def build_score_rows(
    layouts: list[dict],
    ensemble_scores: dict,
    args: argparse.Namespace,
) -> tuple[list[dict], dict]:
    hpwls = [safe_float(layout.get("hpwl_mm")) for layout in layouts]
    hpwls_num = [value for value in hpwls if value is not None]

    raw_rows = []
    balanced_values = []
    high_recall_values = []
    for layout in layouts:
        layout_id = layout["layout_id"]
        scores = ensemble_scores[layout_id]["scores"]
        mean = statistics.fmean(scores)
        std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        balanced = mean + args.balanced_std_lambda * std
        high_recall = mean + args.high_recall_std_lambda * std
        balanced_values.append(float(balanced))
        high_recall_values.append(float(high_recall))
        raw_rows.append(
            {
                "layout_id": layout_id,
                "original_layout_id": layout.get("original_layout_id", layout_id),
                "source_type": layout.get("source_type", ""),
                "source_run": layout.get("source_run", ""),
                "seed": layout.get("seed", ""),
                "policy_mode": layout.get("policy_mode", ""),
                "hpwl_mm": safe_float(layout.get("hpwl_mm")),
                "placement_quality": None
                if safe_float(layout.get("hpwl_mm")) is None
                else 1.0 / (1.0 + float(layout.get("hpwl_mm")) / 3000.0),
                "score_total_mean": mean,
                "score_total_std": std,
                "score_total_min": min(scores),
                "score_total_max": max(scores),
                "balanced_score": balanced,
                "high_recall_score": high_recall,
                "n_models": len(scores),
                "n_loads_evaluated": min(ensemble_scores[layout_id]["n_loads"] or [0]),
            }
        )

    hpwl_low = min(hpwls_num) if hpwls_num else 0.0
    hpwl_high = max(hpwls_num) if hpwls_num else 1.0
    balanced_low, balanced_high = min(balanced_values), max(balanced_values)
    high_low, high_high = min(high_recall_values), max(high_recall_values)
    filter_threshold = float(np.quantile(np.asarray(high_recall_values, dtype=np.float64), args.high_recall_filter_quantile))

    hpwl_weight = float(args.hpwl_weight)
    stress_weight = float(args.stress_weight)
    total_weight = hpwl_weight + stress_weight
    if total_weight <= 1e-12:
        hpwl_weight, stress_weight, total_weight = 0.55, 0.45, 1.0
    hpwl_weight /= total_weight
    stress_weight /= total_weight

    for row in raw_rows:
        row["hpwl_norm"] = minmax_norm(safe_float(row["hpwl_mm"]), hpwl_low, hpwl_high)
        row["balanced_score_norm"] = minmax_norm(float(row["balanced_score"]), balanced_low, balanced_high)
        row["high_recall_score_norm"] = minmax_norm(float(row["high_recall_score"]), high_low, high_high)
        row["objective_cost"] = hpwl_weight * float(row["hpwl_norm"]) + stress_weight * float(row["balanced_score_norm"])
        row["main_reward"] = -float(row["objective_cost"])
        row["high_recall_filter_threshold"] = filter_threshold
        row["high_recall_filtered"] = bool(float(row["high_recall_score"]) >= filter_threshold)

    add_ranks(raw_rows, "objective_cost", "rank_objective_all", reverse=False)
    add_ranks(raw_rows, "objective_cost", "rank_objective_feasible", reverse=False, feasible_only=True)
    add_ranks(raw_rows, "balanced_score", "rank_balanced_low_to_high", reverse=False)
    add_ranks(raw_rows, "high_recall_score", "rank_high_recall_high_to_low", reverse=True)
    mark_pareto_feasible(raw_rows)

    stats = {
        "hpwl_mm": summarize(hpwls_num),
        "balanced_score": summarize(balanced_values),
        "high_recall_score": summarize(high_recall_values),
        "high_recall_filter_threshold": filter_threshold,
        "num_high_recall_filtered": sum(1 for row in raw_rows if row["high_recall_filtered"]),
    }
    return raw_rows, stats


def select_abaqus_candidates(rows: list[dict], layouts_by_id: dict[str, dict], args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    selected_ids: set[str] = set()
    selected_rows: list[dict] = []

    def add(row: dict, role: str) -> None:
        if row["layout_id"] in selected_ids:
            return
        out = dict(row)
        out["selection_role"] = role
        selected_ids.add(row["layout_id"])
        selected_rows.append(out)

    high_risk_budget = max(0, min(args.num_high_risk_controls, args.num_abaqus_candidates))
    feasible_budget = max(0, args.num_abaqus_candidates - high_risk_budget)

    pareto_rows = sorted(
        [row for row in rows if row["pareto_feasible"]],
        key=lambda row: (float(row["objective_cost"]), row["layout_id"]),
    )
    for row in pareto_rows:
        if len([item for item in selected_rows if item["selection_role"] != "high_recall_filter_control"]) >= feasible_budget:
            break
        add(row, "pareto_feasible")

    feasible_rows = sorted(
        [row for row in rows if not row["high_recall_filtered"]],
        key=lambda row: (float(row["objective_cost"]), row["layout_id"]),
    )
    for row in feasible_rows:
        if len([item for item in selected_rows if item["selection_role"] != "high_recall_filter_control"]) >= feasible_budget:
            break
        add(row, "top_objective_feasible")

    filtered_rows = sorted(
        [row for row in rows if row["high_recall_filtered"]],
        key=lambda row: (-float(row["high_recall_score"]), row["layout_id"]),
    )
    for row in filtered_rows[:high_risk_budget]:
        add(row, "high_recall_filter_control")

    all_by_objective = sorted(rows, key=lambda row: (float(row["objective_cost"]), row["layout_id"]))
    for row in all_by_objective:
        if len(selected_rows) >= args.num_abaqus_candidates:
            break
        add(row, "fill_top_objective")

    candidate_layouts = []
    role_by_id = {row["layout_id"]: row["selection_role"] for row in selected_rows}
    for row in selected_rows:
        layout = dict(layouts_by_id[row["layout_id"]])
        layout["selection_role"] = role_by_id[row["layout_id"]]
        candidate_layouts.append(layout)
    return selected_rows, candidate_layouts


def render_markdown(summary: dict, selected_rows: list[dict]) -> str:
    lines = [
        "# V3H-B RL Off-Policy Candidate Loop",
        "",
        f"Generated at: `{summary['created_at']}`",
        "",
        "## Scorers",
        "",
        f"- Balanced scorer: `mean + ({summary['scorers']['balanced_std_lambda']}) * std`.",
        f"- High-recall filter scorer: `mean + ({summary['scorers']['high_recall_std_lambda']}) * std`.",
        f"- High-recall filter quantile: `{summary['selection']['high_recall_filter_quantile']}`.",
        "",
        "## Candidate Pool",
        "",
        f"- Layouts scored: `{summary['candidate_pool']['num_layouts_scored']}`.",
        f"- Ensemble bundles: `{summary['candidate_pool']['num_bundles']}`.",
        f"- Loads per layout: `{summary['candidate_pool']['num_loads']}`.",
        f"- High-recall filtered: `{summary['score_stats']['num_high_recall_filtered']}`.",
        "",
        "## Abaqus Sanity Export",
        "",
        f"- Exported layouts: `{summary['selection']['num_abaqus_candidates']}`.",
        f"- JSONL: `{summary['outputs']['abaqus_candidates_jsonl']}`.",
        f"- Selection CSV: `{summary['outputs']['abaqus_selection_csv']}`.",
        f"- Top Pareto JSONL: `{summary['outputs']['top_pareto_candidates_jsonl']}`.",
        "",
        "| role | layout_id | source | hpwl | balanced | high-recall | objective | filtered |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in selected_rows[:20]:
        lines.append(
            "| "
            f"{row.get('selection_role', '')} | "
            f"`{row['layout_id']}` | "
            f"{row.get('source_type', '')} | "
            f"{row.get('hpwl_mm')} | "
            f"{float(row['balanced_score']):.6f} | "
            f"{float(row['high_recall_score']):.6f} | "
            f"{float(row['objective_cost']):.6f} | "
            f"{row['high_recall_filtered']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layouts, collection_summary = collect_candidate_layouts(args)
    if not layouts:
        raise RuntimeError("No candidate layouts collected.")
    write_jsonl(out_dir / "candidate_layouts.jsonl", layouts)

    loads = read_csv_rows(args.loads)
    if not loads:
        raise FileNotFoundError(f"No load cases found: {args.loads}")
    bundle_paths = resolve_bundle_paths(args.bundle_glob)

    print(f"[{utc_now()}] scoring {len(layouts)} layouts with {len(bundle_paths)} bundles", flush=True)
    ensemble_scores, ensemble_meta = score_with_ensemble(layouts, loads, bundle_paths, args.stress_device)
    rows, score_stats = build_score_rows(layouts, ensemble_scores, args)

    layouts_by_id = {layout["layout_id"]: layout for layout in layouts}
    selected_rows, selected_layouts = select_abaqus_candidates(rows, layouts_by_id, args)
    top_pareto_rows = sorted(
        [row for row in rows if row["pareto_feasible"]],
        key=lambda row: (float(row["objective_cost"]), row["layout_id"]),
    )[: args.num_abaqus_candidates]
    top_pareto_layouts = []
    for row in top_pareto_rows:
        layout = dict(layouts_by_id[row["layout_id"]])
        layout["selection_role"] = "top_pareto"
        top_pareto_layouts.append(layout)

    all_scores_csv = out_dir / "candidate_scores.csv"
    ranked_csv = out_dir / "candidate_scores_ranked.csv"
    selection_csv = out_dir / "abaqus_sanity_selection.csv"
    candidates_jsonl = out_dir / "abaqus_sanity_candidates.jsonl"
    top_pareto_csv = out_dir / "top_pareto_candidates.csv"
    top_pareto_jsonl = out_dir / "top_pareto_candidates.jsonl"
    write_csv(all_scores_csv, SCORE_FIELDS, rows)
    write_csv(ranked_csv, SCORE_FIELDS, sorted(rows, key=lambda row: (float(row["objective_cost"]), row["layout_id"])))
    write_csv(selection_csv, SCORE_FIELDS + ["selection_role"], selected_rows)
    write_jsonl(candidates_jsonl, selected_layouts)
    write_csv(top_pareto_csv, SCORE_FIELDS, top_pareto_rows)
    write_jsonl(top_pareto_jsonl, top_pareto_layouts)

    summary = {
        "schema_version": "rl_offpolicy_v3hb_balanced_recall_v1",
        "created_at": utc_now(),
        "candidate_pool": {
            "num_layouts_scored": len(layouts),
            "num_bundles": len(bundle_paths),
            "num_loads": len(loads),
            "source_type_counts": {
                source_type: sum(1 for layout in layouts if layout.get("source_type") == source_type)
                for source_type in sorted({str(layout.get("source_type", "")) for layout in layouts})
            },
            "collection_summary": collection_summary,
        },
        "scorers": {
            "balanced_std_lambda": args.balanced_std_lambda,
            "high_recall_std_lambda": args.high_recall_std_lambda,
            "hpwl_weight": args.hpwl_weight,
            "stress_weight": args.stress_weight,
            "bundle_glob": args.bundle_glob,
            "loads": str(Path(args.loads).resolve()),
        },
        "score_stats": score_stats,
        "selection": {
            "high_recall_filter_quantile": args.high_recall_filter_quantile,
            "num_abaqus_candidates": len(selected_rows),
            "num_high_risk_controls_requested": args.num_high_risk_controls,
            "selection_role_counts": {
                role: sum(1 for row in selected_rows if row.get("selection_role") == role)
                for role in sorted({row.get("selection_role", "") for row in selected_rows})
            },
        },
        "ensemble": ensemble_meta,
        "outputs": {
            "candidate_layouts_jsonl": str((out_dir / "candidate_layouts.jsonl").resolve()),
            "candidate_scores_csv": str(all_scores_csv.resolve()),
            "candidate_scores_ranked_csv": str(ranked_csv.resolve()),
            "abaqus_selection_csv": str(selection_csv.resolve()),
            "abaqus_candidates_jsonl": str(candidates_jsonl.resolve()),
            "top_pareto_candidates_csv": str(top_pareto_csv.resolve()),
            "top_pareto_candidates_jsonl": str(top_pareto_jsonl.resolve()),
            "summary_json": str((out_dir / "offpolicy_summary.json").resolve()),
            "summary_md": str((out_dir / "offpolicy_summary.md").resolve()),
        },
    }
    write_json(out_dir / "offpolicy_summary.json", summary)
    (out_dir / "offpolicy_summary.md").write_text(render_markdown(summary, selected_rows), encoding="utf-8")

    print(f"[{utc_now()}] wrote off-policy summary: {out_dir / 'offpolicy_summary.md'}", flush=True)
    print(f"[{utc_now()}] wrote Abaqus sanity candidates: {candidates_jsonl}", flush=True)


if __name__ == "__main__":
    main()
