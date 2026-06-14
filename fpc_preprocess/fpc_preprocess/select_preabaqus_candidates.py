"""Select pre-Abaqus layout candidate pools from PPO/student rollout datasets.

This script is intentionally limited to geometry and routability filters.  It
does not run Abaqus, train a stress surrogate, or assign stress labels.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")


def as_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in ("", None):
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y"):
        return True
    if text in ("false", "0", "no", "n"):
        return False
    return None


def sha1_text(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def metric(layout: dict, name: str) -> float | None:
    info = layout.get("terminal_info", {}) if isinstance(layout.get("terminal_info"), dict) else {}
    if name == "hpwl":
        return as_float(layout.get("hpwl_mm", info.get("hpwl")))
    return as_float(info.get(name, layout.get(name)))


def load_layout_precheck(skip_precheck: bool):
    if skip_precheck:
        return None, "skipped by --skip-precheck"
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        from run_abaqus_batch import layout_precheck
    except Exception as exc:  # pragma: no cover - used for operational diagnostics
        raise RuntimeError(
            "Could not import run_abaqus_batch.layout_precheck. "
            "Use --skip-precheck only for debugging, not for Abaqus candidate export."
        ) from exc
    return layout_precheck, ""


def load_dataset(dataset_dir: Path, dataset_index: int, precheck_fn) -> tuple[list[dict], dict]:
    dataset_dir = dataset_dir.resolve()
    manifest_path = dataset_dir / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    layouts_path = dataset_dir / "layouts.jsonl"
    episodes_path = dataset_dir / "episodes.jsonl"
    layouts = read_jsonl(layouts_path)
    episodes = read_jsonl(episodes_path)
    episode_by_layout_id = {str(row.get("layout_id")): row for row in episodes if row.get("layout_id")}

    records = []
    for local_index, layout in enumerate(layouts):
        row = copy.deepcopy(layout)
        source_layout_id = str(row.get("layout_id", f"layout_{local_index:06d}"))
        ep = episode_by_layout_id.get(source_layout_id, {})

        layout_hash = str(row.get("layout_hash") or ep.get("layout_hash") or "")
        if not layout_hash:
            layout_hash = sha1_text(str(row.get("placement_signature", source_layout_id)))
            row["layout_hash"] = layout_hash

        hpwl = metric(row, "hpwl")
        route_score = metric(row, "route_score")
        bad_tail = metric(row, "route_bad_tail_score")
        violation = metric(row, "route_constraint_violation")
        feasible = as_bool((row.get("terminal_info") or {}).get("route_feasible", row.get("route_feasible")))
        if feasible is None:
            feasible = as_bool(ep.get("route_feasible"))

        if precheck_fn is None:
            precheck_ok, precheck_reason = True, "skipped"
        else:
            precheck_ok, precheck_reason = precheck_fn(row)

        complete = bool(ep.get("complete", True))
        metrics = {
            "hpwl": hpwl,
            "route_score": route_score,
            "route_bad_tail_score": bad_tail,
            "route_constraint_violation": violation,
            "route_feasible": feasible,
            "complete": complete,
            "precheck_ok": bool(precheck_ok),
            "precheck_reason": precheck_reason,
        }
        provenance = {
            "dataset_index": dataset_index,
            "dataset_dir": str(dataset_dir),
            "layouts_jsonl": str(layouts_path),
            "episodes_jsonl": str(episodes_path),
            "source_layout_id": source_layout_id,
            "source_layout_hash": layout_hash,
            "source_run": row.get("source_run", manifest.get("source_run", "")),
            "source_type": row.get("source_type", manifest.get("source_type", "")),
            "source_model_path": row.get("source_model_path", manifest.get("model_path", "")),
            "episode_index": ep.get("episode_index"),
            "seed": row.get("seed", ep.get("seed")),
            "policy_mode": row.get("policy_mode", manifest.get("policy_mode", "")),
        }
        records.append({"layout": row, "metrics": metrics, "provenance": provenance})

    summary = {
        "dataset_dir": str(dataset_dir),
        "layouts": len(layouts),
        "episodes": len(episodes),
        "manifest": manifest,
    }
    return records, summary


def rejection_reasons(metrics: dict, thresholds: dict, args: argparse.Namespace) -> list[str]:
    reasons = []
    if not metrics["complete"]:
        reasons.append("incomplete_episode")
    if not metrics["precheck_ok"]:
        reasons.append(f"precheck:{metrics['precheck_reason']}")
    for name in ("hpwl", "route_score", "route_bad_tail_score", "route_constraint_violation"):
        if metrics[name] is None:
            reasons.append(f"missing_{name}")
    if metrics["route_feasible"] is not True:
        reasons.append("route_not_feasible")
    violation = metrics["route_constraint_violation"]
    if violation is not None and violation > args.max_route_constraint_violation:
        reasons.append("route_constraint_violation")
    if thresholds.get("relaxed_route_score") is not None and metrics["route_score"] is not None:
        if metrics["route_score"] > thresholds["relaxed_route_score"]:
            reasons.append("route_score_above_relaxed")
    if thresholds.get("relaxed_bad_tail") is not None and metrics["route_bad_tail_score"] is not None:
        if metrics["route_bad_tail_score"] > thresholds["relaxed_bad_tail"]:
            reasons.append("bad_tail_above_relaxed")
    if thresholds.get("relaxed_hpwl") is not None and metrics["hpwl"] is not None:
        if metrics["hpwl"] > thresholds["relaxed_hpwl"]:
            reasons.append("hpwl_above_relaxed")
    return reasons


def base_eligible(record: dict, args: argparse.Namespace) -> bool:
    metrics = record["metrics"]
    return (
        metrics["complete"]
        and metrics["precheck_ok"]
        and metrics["route_feasible"] is True
        and metrics["hpwl"] is not None
        and metrics["route_score"] is not None
        and metrics["route_bad_tail_score"] is not None
        and metrics["route_constraint_violation"] is not None
        and metrics["route_constraint_violation"] <= args.max_route_constraint_violation
    )


def dedupe_records(records: list[dict]) -> list[dict]:
    best_by_key: dict[str, dict] = {}
    for record in records:
        layout = record["layout"]
        key = str(layout.get("layout_hash") or layout.get("placement_signature") or record["provenance"]["source_layout_id"])
        current = best_by_key.get(key)
        if current is None:
            best_by_key[key] = record
            continue
        old = current["metrics"]
        new = record["metrics"]
        old_tuple = (
            old["route_score"] if old["route_score"] is not None else float("inf"),
            old["route_bad_tail_score"] if old["route_bad_tail_score"] is not None else float("inf"),
            old["hpwl"] if old["hpwl"] is not None else float("inf"),
        )
        new_tuple = (
            new["route_score"] if new["route_score"] is not None else float("inf"),
            new["route_bad_tail_score"] if new["route_bad_tail_score"] is not None else float("inf"),
            new["hpwl"] if new["hpwl"] is not None else float("inf"),
        )
        if new_tuple < old_tuple:
            best_by_key[key] = record
    return list(best_by_key.values())


def choose_pools(records: list[dict], thresholds: dict, args: argparse.Namespace) -> dict[str, list[dict]]:
    pools = {"tight": [], "balanced": [], "relaxed": [], "quarantine": []}
    for record in records:
        metrics = record["metrics"]
        reasons = rejection_reasons(metrics, thresholds, args)
        if reasons:
            record["rejection_reasons"] = reasons
            pools["quarantine"].append(record)
            continue

        primary_route = metrics["route_score"] <= thresholds["primary_route_score"]
        primary_tail = metrics["route_bad_tail_score"] <= thresholds["primary_bad_tail"]
        relaxed_route = metrics["route_score"] <= thresholds["relaxed_route_score"]
        relaxed_tail = metrics["route_bad_tail_score"] <= thresholds["relaxed_bad_tail"]
        hpwl = metrics["hpwl"]

        if primary_route and primary_tail and hpwl <= thresholds["tight_hpwl"]:
            pools["tight"].append(record)
        elif primary_route and primary_tail and hpwl <= thresholds["balanced_hpwl"]:
            pools["balanced"].append(record)
        elif relaxed_route and relaxed_tail and hpwl <= thresholds["relaxed_hpwl"]:
            pools["relaxed"].append(record)
        else:
            record["rejection_reasons"] = ["outside_pool_thresholds"]
            pools["quarantine"].append(record)

    for name in ("tight", "balanced", "relaxed", "quarantine"):
        pools[name].sort(
            key=lambda rec: (
                rec["metrics"]["hpwl"] if rec["metrics"]["hpwl"] is not None else float("inf"),
                rec["metrics"]["route_score"] if rec["metrics"]["route_score"] is not None else float("inf"),
                rec["metrics"]["route_bad_tail_score"] if rec["metrics"]["route_bad_tail_score"] is not None else float("inf"),
                rec["provenance"]["source_layout_id"],
            )
        )
        if name != "quarantine" and args.max_per_pool > 0:
            pools[name] = pools[name][: args.max_per_pool]
    return pools


def materialize_layout(record: dict, pool: str, rank: int, tag: str, thresholds: dict) -> dict:
    out = copy.deepcopy(record["layout"])
    suffix_source = str(out.get("layout_hash") or record["provenance"]["source_layout_id"])
    candidate_id = f"{tag}_{pool}_{rank + 1:05d}_{sha1_text(suffix_source, 8)}"
    out["layout_id"] = candidate_id
    out["candidate_id"] = candidate_id
    out["candidate_pool"] = pool
    out["selection_schema_version"] = "preabaqus_candidate_v1"
    out["selection_created_at"] = utc_now()
    out["selection_metrics"] = record["metrics"]
    out["selection_thresholds"] = thresholds
    out["selection_provenance"] = record["provenance"]
    if record.get("rejection_reasons"):
        out["selection_rejection_reasons"] = record["rejection_reasons"]
    return out


def summarize_pool(rows: list[dict]) -> dict:
    metrics = [row.get("selection_metrics", {}) for row in rows]

    def vals(name: str) -> list[float]:
        return [float(m[name]) for m in metrics if m.get(name) is not None]

    return {
        "count": len(rows),
        "hpwl": describe(vals("hpwl")),
        "route_score": describe(vals("route_score")),
        "route_bad_tail_score": describe(vals("route_bad_tail_score")),
        "sources": source_counts(rows),
    }


def describe(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "max": float(np.max(arr)),
    }


def source_counts(rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        prov = row.get("selection_provenance", {})
        key = str(prov.get("source_run") or prov.get("dataset_dir") or "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


def select(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    precheck_fn, precheck_note = load_layout_precheck(args.skip_precheck)

    all_records = []
    dataset_summaries = []
    for idx, dataset_text in enumerate(args.dataset_dir):
        records, summary = load_dataset(Path(dataset_text), idx, precheck_fn)
        all_records.extend(records)
        dataset_summaries.append(summary)

    raw_count = len(all_records)
    if not args.no_dedupe:
        all_records = dedupe_records(all_records)

    eligible = [row for row in all_records if base_eligible(row, args)]
    if not eligible:
        raise RuntimeError("No eligible layouts after complete/precheck/route feasibility filters.")

    hpwl_values = [row["metrics"]["hpwl"] for row in eligible]
    route_values = [row["metrics"]["route_score"] for row in eligible]
    bad_tail_values = [row["metrics"]["route_bad_tail_score"] for row in eligible]

    relaxed_hpwl_q = quantile(hpwl_values, args.relaxed_hpwl_quantile)
    relaxed_hpwl = relaxed_hpwl_q
    if args.hpwl_hard_cap > 0 and relaxed_hpwl is not None:
        relaxed_hpwl = min(relaxed_hpwl, float(args.hpwl_hard_cap))

    thresholds = {
        "basis": "eligible layouts only: complete, Abaqus precheck ok, route_feasible true, route_constraint_violation <= max",
        "tight_hpwl": quantile(hpwl_values, args.tight_hpwl_quantile),
        "balanced_hpwl": quantile(hpwl_values, args.balanced_hpwl_quantile),
        "relaxed_hpwl": relaxed_hpwl,
        "relaxed_hpwl_quantile_value": relaxed_hpwl_q,
        "hpwl_hard_cap": float(args.hpwl_hard_cap),
        "primary_route_score": quantile(route_values, args.primary_route_quantile),
        "relaxed_route_score": quantile(route_values, args.relaxed_route_quantile),
        "primary_bad_tail": quantile(bad_tail_values, args.primary_tail_quantile),
        "relaxed_bad_tail": quantile(bad_tail_values, args.relaxed_tail_quantile),
        "max_route_constraint_violation": float(args.max_route_constraint_violation),
        "quantiles": {
            "tight_hpwl": float(args.tight_hpwl_quantile),
            "balanced_hpwl": float(args.balanced_hpwl_quantile),
            "relaxed_hpwl": float(args.relaxed_hpwl_quantile),
            "primary_route_score": float(args.primary_route_quantile),
            "relaxed_route_score": float(args.relaxed_route_quantile),
            "primary_bad_tail": float(args.primary_tail_quantile),
            "relaxed_bad_tail": float(args.relaxed_tail_quantile),
        },
    }

    pools = choose_pools(all_records, thresholds, args)
    outputs = {}
    materialized = {}
    for pool_name, records in pools.items():
        rows = [materialize_layout(row, pool_name, i, args.tag, thresholds) for i, row in enumerate(records)]
        materialized[pool_name] = rows
        path = out_dir / f"candidate_{pool_name}.jsonl"
        write_jsonl(path, rows)
        outputs[f"{pool_name}_jsonl"] = str(path)

    all_candidate_rows = materialized["tight"] + materialized["balanced"] + materialized["relaxed"]
    write_jsonl(out_dir / "candidate_all_unique.jsonl", all_candidate_rows)
    outputs["all_unique_jsonl"] = str(out_dir / "candidate_all_unique.jsonl")

    filter_summary = {
        "schema_version": "preabaqus_candidate_filter_summary_v1",
        "created_at": utc_now(),
        "tag": args.tag,
        "raw_layout_count": raw_count,
        "deduped_layout_count": len(all_records),
        "eligible_count": len(eligible),
        "precheck_note": precheck_note,
        "thresholds": thresholds,
        "pool_summary": {name: summarize_pool(rows) for name, rows in materialized.items()},
        "dataset_summaries": dataset_summaries,
        "args": vars(args),
        "outputs": outputs,
    }
    write_json(out_dir / "filter_summary.json", filter_summary)

    manifest = {
        "schema_version": "preabaqus_candidate_manifest_v1",
        "created_at": utc_now(),
        "tag": args.tag,
        "status": "pre_abaqus_only",
        "stress_labels_present": False,
        "abaqus_not_run": True,
        "candidate_files": outputs,
        "filter_summary": str(out_dir / "filter_summary.json"),
        "pool_counts": {name: len(rows) for name, rows in materialized.items()},
        "thresholds": thresholds,
    }
    write_json(out_dir / "candidate_manifest.json", manifest)

    print(json.dumps(manifest, indent=2, ensure_ascii=True))


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Select pre-Abaqus candidate pools from rollout datasets.")
    p.add_argument("--dataset-dir", action="append", required=True, help="Rollout dataset dir containing layouts.jsonl and episodes.jsonl. Repeatable.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default="preabaqus_candidates")
    p.add_argument("--tight-hpwl-quantile", type=float, default=0.25)
    p.add_argument("--balanced-hpwl-quantile", type=float, default=0.75)
    p.add_argument("--relaxed-hpwl-quantile", type=float, default=0.95)
    p.add_argument("--hpwl-hard-cap", type=float, default=1360.0, help="<=0 disables the hard cap.")
    p.add_argument("--primary-route-quantile", type=float, default=0.90)
    p.add_argument("--relaxed-route-quantile", type=float, default=0.95)
    p.add_argument("--primary-tail-quantile", type=float, default=0.90)
    p.add_argument("--relaxed-tail-quantile", type=float, default=0.95)
    p.add_argument("--max-route-constraint-violation", type=float, default=0.0)
    p.add_argument("--max-per-pool", type=int, default=0, help="0 keeps all selected layouts.")
    p.add_argument("--no-dedupe", action="store_true")
    p.add_argument("--skip-precheck", action="store_true", help="Debug only; do not use for Abaqus-ready pools.")
    return p


def main() -> None:
    args = make_parser().parse_args()
    select(args)


if __name__ == "__main__":
    main()
