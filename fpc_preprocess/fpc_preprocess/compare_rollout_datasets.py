"""Compare two FlexChip rollout datasets without running new placement steps."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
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


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def describe(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        "mean": sum(values) / len(values),
        "p25": quantile(values, 0.25),
        "p50": quantile(values, 0.50),
        "p75": quantile(values, 0.75),
        "max": max(values),
    }


def dataset_summary(rows: list[dict], manifest: dict) -> dict:
    completed = [row for row in rows if row.get("complete") is True]

    def vals(name: str) -> list[float]:
        return [as_float(row.get(name)) for row in completed if as_float(row.get(name)) is not None]

    feasible = [as_bool(row.get("route_feasible")) for row in completed]
    return {
        "dataset_dir": manifest.get("dataset_dir", ""),
        "source_run": manifest.get("source_run", ""),
        "source_type": manifest.get("source_type", ""),
        "policy_mode": manifest.get("policy_mode", ""),
        "episodes": len(rows),
        "completed": len(completed),
        "complete_rate": len(completed) / len(rows) if rows else 0.0,
        "route_feasible": sum(1 for item in feasible if item is True),
        "route_infeasible": sum(1 for item in feasible if item is False),
        "hpwl": describe([v for v in vals("hpwl") if v is not None]),
        "route_score": describe([v for v in vals("route_score") if v is not None]),
        "route_bad_tail_score": describe([v for v in vals("route_bad_tail_score") if v is not None]),
        "route_constraint_violation": describe([v for v in vals("route_constraint_violation") if v is not None]),
    }


def load_dataset(dataset_dir: Path, name: str) -> tuple[list[dict], dict]:
    dataset_dir = dataset_dir.resolve()
    rows = read_jsonl(dataset_dir / "episodes.jsonl")
    manifest = read_json(dataset_dir / "manifest.json")
    manifest["dataset_dir"] = str(dataset_dir)
    manifest["name"] = name
    return rows, manifest


def pair_key(row: dict, key_name: str) -> str | None:
    if key_name == "seed":
        value = row.get("seed")
    elif key_name == "episode_index":
        value = row.get("episode_index")
    else:
        return None
    if value in ("", None):
        return None
    return str(value)


def pair_rows(left: list[dict], right: list[dict], key_name: str) -> list[tuple[str, dict, dict]]:
    if key_name == "none":
        n = min(len(left), len(right))
        return [(str(i), left[i], right[i]) for i in range(n)]
    right_by_key = {pair_key(row, key_name): row for row in right if pair_key(row, key_name) is not None}
    pairs = []
    for row in left:
        key = pair_key(row, key_name)
        if key is not None and key in right_by_key:
            pairs.append((key, row, right_by_key[key]))
    return pairs


def scalar(row: dict, name: str) -> float | None:
    return as_float(row.get(name))


def delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return b - a


def summarize_pairs(pair_dicts: list[dict]) -> dict:
    def vals(name: str) -> list[float]:
        return [row[name] for row in pair_dicts if row.get(name) is not None]

    return {
        "paired_count": len(pair_dicts),
        "hpwl_delta": describe(vals("delta_hpwl")),
        "route_score_delta": describe(vals("delta_route_score")),
        "route_bad_tail_delta": describe(vals("delta_route_bad_tail_score")),
        "candidate_better_hpwl": sum(1 for row in pair_dicts if row.get("delta_hpwl") is not None and row["delta_hpwl"] < 0),
        "candidate_better_route_score": sum(1 for row in pair_dicts if row.get("delta_route_score") is not None and row["delta_route_score"] < 0),
        "candidate_better_bad_tail": sum(1 for row in pair_dicts if row.get("delta_route_bad_tail_score") is not None and row["delta_route_bad_tail_score"] < 0),
        "baseline_feasible_candidate_infeasible": sum(
            1 for row in pair_dicts if row.get("baseline_route_feasible") is True and row.get("candidate_route_feasible") is False
        ),
        "baseline_infeasible_candidate_feasible": sum(
            1 for row in pair_dicts if row.get("baseline_route_feasible") is False and row.get("candidate_route_feasible") is True
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pair_key",
        "baseline_episode_index",
        "candidate_episode_index",
        "baseline_seed",
        "candidate_seed",
        "baseline_layout_id",
        "candidate_layout_id",
        "baseline_layout_hash",
        "candidate_layout_hash",
        "baseline_complete",
        "candidate_complete",
        "baseline_hpwl",
        "candidate_hpwl",
        "delta_hpwl",
        "baseline_route_score",
        "candidate_route_score",
        "delta_route_score",
        "baseline_route_bad_tail_score",
        "candidate_route_bad_tail_score",
        "delta_route_bad_tail_score",
        "baseline_route_constraint_violation",
        "candidate_route_constraint_violation",
        "baseline_route_feasible",
        "candidate_route_feasible",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_markdown(path: Path, summary: dict, baseline_name: str, candidate_name: str) -> None:
    lines = [
        f"# Rollout Dataset Comparison: {baseline_name} vs {candidate_name}",
        "",
        f"- Created at: `{summary['created_at']}`",
        f"- Pair key: `{summary['pair_key']}`",
        f"- Paired episodes: `{summary['paired']['paired_count']}`",
        "",
        "## Dataset Summary",
        "",
        "| Dataset | Episodes | Completed | Feasible | HPWL mean | Route score mean | Bad-tail mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("baseline", "candidate"):
        item = summary[label]
        lines.append(
            "| {name} | {episodes} | {completed} | {feasible} | {hpwl:.6g} | {route:.6g} | {bad:.6g} |".format(
                name=item["name"],
                episodes=item["episodes"],
                completed=item["completed"],
                feasible=item["route_feasible"],
                hpwl=item["hpwl"].get("mean", float("nan")),
                route=item["route_score"].get("mean", float("nan")),
                bad=item["route_bad_tail_score"].get("mean", float("nan")),
            )
        )
    paired = summary["paired"]
    lines.extend(
        [
            "",
            "## Paired Deltas",
            "",
            "Positive delta means candidate minus baseline.",
            "",
            f"- Mean HPWL delta: `{paired['hpwl_delta'].get('mean')}`",
            f"- Mean route_score delta: `{paired['route_score_delta'].get('mean')}`",
            f"- Mean route_bad_tail delta: `{paired['route_bad_tail_delta'].get('mean')}`",
            f"- Candidate better HPWL pairs: `{paired['candidate_better_hpwl']}`",
            f"- Candidate better route_score pairs: `{paired['candidate_better_route_score']}`",
            f"- Candidate better bad-tail pairs: `{paired['candidate_better_bad_tail']}`",
            "",
            "No stress labels are used in this report.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def compare(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    baseline_rows, baseline_manifest = load_dataset(Path(args.baseline_dir), args.baseline_name)
    candidate_rows, candidate_manifest = load_dataset(Path(args.candidate_dir), args.candidate_name)

    pairs = pair_rows(baseline_rows, candidate_rows, args.pair_key)
    pair_dicts = []
    for key, base, cand in pairs:
        base_hpwl = scalar(base, "hpwl")
        cand_hpwl = scalar(cand, "hpwl")
        base_route = scalar(base, "route_score")
        cand_route = scalar(cand, "route_score")
        base_bad = scalar(base, "route_bad_tail_score")
        cand_bad = scalar(cand, "route_bad_tail_score")
        pair_dicts.append(
            {
                "pair_key": key,
                "baseline_episode_index": base.get("episode_index"),
                "candidate_episode_index": cand.get("episode_index"),
                "baseline_seed": base.get("seed"),
                "candidate_seed": cand.get("seed"),
                "baseline_layout_id": base.get("layout_id"),
                "candidate_layout_id": cand.get("layout_id"),
                "baseline_layout_hash": base.get("layout_hash"),
                "candidate_layout_hash": cand.get("layout_hash"),
                "baseline_complete": base.get("complete"),
                "candidate_complete": cand.get("complete"),
                "baseline_hpwl": base_hpwl,
                "candidate_hpwl": cand_hpwl,
                "delta_hpwl": delta(base_hpwl, cand_hpwl),
                "baseline_route_score": base_route,
                "candidate_route_score": cand_route,
                "delta_route_score": delta(base_route, cand_route),
                "baseline_route_bad_tail_score": base_bad,
                "candidate_route_bad_tail_score": cand_bad,
                "delta_route_bad_tail_score": delta(base_bad, cand_bad),
                "baseline_route_constraint_violation": scalar(base, "route_constraint_violation"),
                "candidate_route_constraint_violation": scalar(cand, "route_constraint_violation"),
                "baseline_route_feasible": as_bool(base.get("route_feasible")),
                "candidate_route_feasible": as_bool(cand.get("route_feasible")),
            }
        )

    summary = {
        "schema_version": "rollout_dataset_comparison_v1",
        "created_at": utc_now(),
        "pair_key": args.pair_key,
        "baseline": {"name": args.baseline_name, **dataset_summary(baseline_rows, baseline_manifest)},
        "candidate": {"name": args.candidate_name, **dataset_summary(candidate_rows, candidate_manifest)},
        "paired": summarize_pairs(pair_dicts),
        "outputs": {
            "csv": str(out_dir / "rollout_eval_pairs.csv"),
            "json": str(out_dir / "rollout_eval_summary.json"),
            "md": str(out_dir / "rollout_eval_report.md"),
        },
    }

    write_csv(out_dir / "rollout_eval_pairs.csv", pair_dicts)
    write_json(out_dir / "rollout_eval_summary.json", summary)
    write_markdown(out_dir / "rollout_eval_report.md", summary, args.baseline_name, args.candidate_name)
    print(json.dumps(summary, indent=2, ensure_ascii=True))


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare two FlexChip rollout datasets.")
    p.add_argument("--baseline-dir", required=True)
    p.add_argument("--candidate-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--baseline-name", default="teacher")
    p.add_argument("--candidate-name", default="student")
    p.add_argument("--pair-key", choices=("seed", "episode_index", "none"), default="seed")
    return p


def main() -> None:
    args = make_parser().parse_args()
    compare(args)


if __name__ == "__main__":
    main()
