"""Summarize FlexChip v3 layered-shell mesh convergence smoke results.

The report is intentionally audit-first: before judging convergence, it checks
whether jobs finished, ODB postprocessing produced strain fields, and IC /
connector / interface region metrics are populated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


MESH_ORDER = [
    ("mesh40", "v3_mesh40", 4.0),
    ("mesh20", "v3_mesh20", 2.0),
    ("mesh15", "v3_mesh15", 1.5),
]

CONVERGENCE_FIELDS = [
    "sigma_vm_p95_mpa",
    "sigma_interface_max_mpa",
    "sigma_ic_region_max_mpa",
    "sigma_connector_region_max_mpa",
    "strain_max_principal_p95",
    "strain_ic_region_max",
    "strain_connector_region_max",
]

REGION_FIELDS = [
    "sigma_interface_max_mpa",
    "sigma_ic_region_max_mpa",
    "sigma_connector_region_max_mpa",
    "strain_ic_region_max",
    "strain_connector_region_max",
]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8", errors="ignore") as f:
        return json.load(f)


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


def pct(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * value:.1f}%"


def metric(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}g}"


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = int(round(q * (len(values) - 1)))
    return values[max(0, min(idx, len(values) - 1))]


def summarize_mesh(rows: list[dict[str, str]], failures: list[dict[str, str]], manifest_rows: int) -> dict:
    succeeded = sum(1 for row in rows if row.get("solver_status") in ("completed", "succeeded", "ok"))
    if rows and succeeded == 0:
        succeeded = len(rows)
    strain_found = sum(1 for row in rows if row.get("strain_field_name") not in ("", None, "None"))
    runtimes = [to_float(row.get("runtime_s")) for row in rows]
    runtimes = [v for v in runtimes if v is not None]
    region_rates = {}
    for field in REGION_FIELDS:
        region_rates[field] = sum(1 for row in rows if to_float(row.get(field)) is not None) / len(rows) if rows else None
    return {
        "manifest_rows": manifest_rows,
        "response_rows": len(rows),
        "failure_rows": len(failures),
        "success_rate": len(rows) / manifest_rows if manifest_rows else None,
        "strain_coverage": strain_found / len(rows) if rows else None,
        "runtime_mean_s": mean(runtimes) if runtimes else None,
        "runtime_p95_s": quantile(runtimes, 0.95),
        "region_rates": region_rates,
    }


def failure_counts(failures: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in failures:
        key = row.get("error_code") or row.get("stage") or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts


def relative_change_pairs(left_rows: list[dict[str, str]], right_rows: list[dict[str, str]], field: str) -> dict:
    left = {(r.get("layout_id"), r.get("load_id")): to_float(r.get(field)) for r in left_rows}
    right = {(r.get("layout_id"), r.get("load_id")): to_float(r.get(field)) for r in right_rows}
    changes = []
    for key, left_value in left.items():
        right_value = right.get(key)
        if left_value is None or right_value is None or abs(left_value) < 1e-12:
            continue
        changes.append((right_value - left_value) / abs(left_value))
    abs_changes = [abs(v) for v in changes]
    return {
        "n": len(changes),
        "mean_rel": mean(changes) if changes else None,
        "mean_abs_rel": mean(abs_changes) if abs_changes else None,
        "p95_abs_rel": quantile(abs_changes, 0.95),
        "max_abs_rel": max(abs_changes) if abs_changes else None,
    }


def rank_values(rows: list[dict[str, str]], field: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = to_float(row.get(field))
        if value is not None:
            grouped[row.get("layout_id", "")].append(value)
    return {layout_id: mean(values) for layout_id, values in grouped.items() if values}


def spearman(a: dict[str, float], b: dict[str, float]) -> float | None:
    keys = sorted(set(a) & set(b))
    if len(keys) < 3:
        return None
    a_order = {key: rank for rank, key in enumerate(sorted(keys, key=lambda k: a[k]), start=1)}
    b_order = {key: rank for rank, key in enumerate(sorted(keys, key=lambda k: b[k]), start=1)}
    n = len(keys)
    d2 = sum((a_order[key] - b_order[key]) ** 2 for key in keys)
    return 1.0 - (6.0 * d2) / (n * (n * n - 1))


def top_bottom_text(values: dict[str, float], k: int = 2) -> str:
    if not values:
        return "NA"
    ordered = sorted(values.items(), key=lambda item: item[1])
    top = ", ".join(f"{key}={metric(value, 5)}" for key, value in ordered[:k])
    bottom = ", ".join(f"{key}={metric(value, 5)}" for key, value in ordered[-k:])
    return f"low-risk: {top}; high-risk: {bottom}"


def build_report(pipeline_root: Path) -> str:
    lines = []
    lines.append("# Phase 4 Abaqus/Surrogate v3 Mesh Convergence Smoke Report")
    lines.append("")
    lines.append("This report audits the 5-layout x 6-load x 3-mesh layered-shell smoke run.")
    lines.append("It treats p95 stress/strain and region-specific metrics as decision signals; max values remain hotspot diagnostics.")
    lines.append("")

    mesh_rows = {}
    summaries = {}
    for mesh_name, mesh_version, mesh_size in MESH_ORDER:
        agg_dir = pipeline_root / "aggregated" / "smoke_mesh_convergence" / mesh_name
        manifest_path = pipeline_root / "inputs" / "job_manifest" / f"jobs_v3_smoke_{mesh_name}.csv"
        responses = read_csv_rows(agg_dir / "responses.csv")
        failures = read_csv_rows(agg_dir / "failures.csv")
        manifest_rows = len(read_csv_rows(manifest_path))
        mesh_rows[mesh_name] = responses
        summaries[mesh_name] = summarize_mesh(responses, failures, manifest_rows)
        summaries[mesh_name]["failure_counts"] = failure_counts(failures)
        summaries[mesh_name]["mesh_version"] = mesh_version
        summaries[mesh_name]["mesh_size_mm"] = mesh_size
        summaries[mesh_name]["dataset_manifest"] = read_json(agg_dir / "dataset_build_manifest.json", default={}) or {}

    lines.append("## Job And Field Audit")
    lines.append("")
    lines.append("| mesh | mesh_size_mm | manifest_jobs | responses | failures | success_rate | strain_coverage | runtime_mean_s | runtime_p95_s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mesh_name, _mesh_version, mesh_size in MESH_ORDER:
        summary = summaries[mesh_name]
        lines.append(
            "| "
            + " | ".join(
                [
                    mesh_name,
                    f"{mesh_size:.2f}",
                    str(summary["manifest_rows"]),
                    str(summary["response_rows"]),
                    str(summary["failure_rows"]),
                    pct(summary["success_rate"]),
                    pct(summary["strain_coverage"]),
                    metric(summary["runtime_mean_s"]),
                    metric(summary["runtime_p95_s"]),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Failure Summary")
    lines.append("")
    lines.append("| mesh | failure_code_counts |")
    lines.append("|---|---|")
    for mesh_name, _mesh_version, _mesh_size in MESH_ORDER:
        counts = summaries[mesh_name]["failure_counts"]
        text = ", ".join(f"{key}: {value}" for key, value in sorted(counts.items())) if counts else "none"
        lines.append(f"| {mesh_name} | {text} |")
    lines.append("")

    lines.append("## Region Metric Coverage")
    lines.append("")
    lines.append("| mesh | " + " | ".join(REGION_FIELDS) + " |")
    lines.append("|---|" + "|".join(["---:" for _ in REGION_FIELDS]) + "|")
    for mesh_name, _mesh_version, _mesh_size in MESH_ORDER:
        rates = summaries[mesh_name]["region_rates"]
        lines.append("| " + mesh_name + " | " + " | ".join(pct(rates[field]) for field in REGION_FIELDS) + " |")
    lines.append("")

    if not all(summaries[name]["response_rows"] == summaries[name]["manifest_rows"] and summaries[name]["manifest_rows"] > 0 for name, _, _ in MESH_ORDER):
        lines.append("## Current Decision")
        lines.append("")
        lines.append("Status: INCOMPLETE. At least one mesh level is still missing response rows, so convergence and ranking stability are not judged yet.")
        lines.append("")
        return "\n".join(lines) + "\n"

    lines.append("## Pairwise Mesh Convergence")
    lines.append("")
    lines.append("Relative changes are matched by `(layout_id, load_id)`. Lower mean/p95 absolute relative change is better.")
    lines.append("")
    lines.append("| field | mesh40_to_mesh20 n | mean_abs_change | p95_abs_change | mesh20_to_mesh15 n | mean_abs_change | p95_abs_change |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for field in CONVERGENCE_FIELDS:
        coarse_to_mid = relative_change_pairs(mesh_rows["mesh40"], mesh_rows["mesh20"], field)
        mid_to_fine = relative_change_pairs(mesh_rows["mesh20"], mesh_rows["mesh15"], field)
        lines.append(
            "| "
            + " | ".join(
                [
                    field,
                    str(coarse_to_mid["n"]),
                    pct(coarse_to_mid["mean_abs_rel"]),
                    pct(coarse_to_mid["p95_abs_rel"]),
                    str(mid_to_fine["n"]),
                    pct(mid_to_fine["mean_abs_rel"]),
                    pct(mid_to_fine["p95_abs_rel"]),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Layout Ranking Check")
    lines.append("")
    for field in ["sigma_vm_p95_mpa", "strain_max_principal_p95", "sigma_interface_max_mpa"]:
        fine_rank = rank_values(mesh_rows["mesh15"], field)
        lines.append(f"### {field}")
        lines.append("")
        for mesh_name, _mesh_version, _mesh_size in MESH_ORDER:
            values = rank_values(mesh_rows[mesh_name], field)
            corr = spearman(values, fine_rank)
            lines.append(f"- {mesh_name}: spearman_vs_mesh15={metric(corr, 4)}; {top_bottom_text(values)}")
        lines.append("")

    gates = {
        "all_jobs_succeeded": all(summaries[name]["success_rate"] is not None and summaries[name]["success_rate"] >= 0.95 for name, _, _ in MESH_ORDER),
        "strain_present": all(summaries[name]["strain_coverage"] is not None and summaries[name]["strain_coverage"] >= 0.95 for name, _, _ in MESH_ORDER),
        "regions_present": all(
            rate is not None and rate >= 0.95
            for name, _, _ in MESH_ORDER
            for rate in summaries[name]["region_rates"].values()
        ),
    }
    lines.append("## Current Decision")
    lines.append("")
    lines.append(f"- all_jobs_succeeded: {gates['all_jobs_succeeded']}")
    lines.append(f"- strain_present: {gates['strain_present']}")
    lines.append(f"- regions_present: {gates['regions_present']}")
    if all(gates.values()):
        lines.append("- status: PASS for smoke audit; inspect convergence percentages before scaling.")
    else:
        lines.append("- status: REVIEW before scaling; at least one audit gate failed.")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write v3 mesh convergence smoke report.")
    parser.add_argument(
        "--pipeline-root",
        default=str(Path(__file__).resolve().parent / "stress_pipeline_v3_reliability"),
        help="stress_pipeline_v3_reliability directory.",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Markdown report path. Defaults to analysis/mesh_convergence/mesh_convergence_report_v3.md.",
    )
    args = parser.parse_args()

    pipeline_root = Path(args.pipeline_root)
    out_path = Path(args.out) if args.out else pipeline_root / "analysis" / "mesh_convergence" / "mesh_convergence_report_v3.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_report(pipeline_root), encoding="utf-8")
    print(f"Wrote mesh convergence report: {out_path}")


if __name__ == "__main__":
    main()
