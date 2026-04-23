"""
Risk label utilities for Phase 4 stress responses.

The v2 label keeps the legacy global stress signal, but adds explicit
interface, IC-region, connector-region, and strain-aware terms.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_json, utc_now, write_csv, write_json


RISK_LABEL_V2_FIELDS = [
    "sigma_vm_max_mpa",
    "sigma_vm_p95_mpa",
    "sigma_interface_max_mpa",
    "sigma_ic_region_max_mpa",
    "sigma_connector_region_max_mpa",
    "strain_max_principal_abs",
    "strain_max_principal_p95",
    "strain_ic_region_max",
    "strain_connector_region_max",
]


PER_LOAD_OUTPUT_FIELDS = [
    "job_id",
    "layout_id",
    "load_id",
    "solver_status",
    "risk_per_load_v2",
    "risk_global_stress",
    "risk_interface_stress",
    "risk_ic_region_stress",
    "risk_connector_region_stress",
    "risk_global_strain",
    "risk_ic_region_strain",
    "risk_connector_region_strain",
    "missing_metric_penalty",
    "valid_metric_count",
    "missing_metric_names",
    *RISK_LABEL_V2_FIELDS,
]


LAYOUT_SCORE_OUTPUT_FIELDS = [
    "layout_id",
    "score_total_v2",
    "risk_mean_v2",
    "risk_cvar95_v2",
    "risk_worst_v2",
    "n_loads_evaluated",
    "valid_metric_count_total",
    "missing_metric_count_total",
    "risk_global_stress_mean",
    "risk_interface_stress_mean",
    "risk_ic_region_stress_mean",
    "risk_connector_region_stress_mean",
    "risk_global_strain_mean",
    "risk_ic_region_strain_mean",
    "risk_connector_region_strain_mean",
    "rank",
]


def default_risk_config_v2() -> dict:
    """Return the default Phase 4 risk-label-v2 configuration."""
    return {
        "schema_version": "risk_config_v2",
        "description": "Layered-shell stress/strain/interface-aware robust label.",
        "aggregation": {
            "alpha_mean": 1.0,
            "beta_cvar95": 1.0,
            "gamma_worst": 1.0,
            "cvar_tail_quantile": 0.95,
        },
        "normalization": {
            "sigma_ref_mpa": 10.0,
            "strain_ref_abs": 0.005,
        },
        "weights": {
            "global_stress": {
                "sigma_vm_max_mpa": 0.75,
                "sigma_vm_p95_mpa": 0.45,
            },
            "interface_stress": {
                "sigma_interface_max_mpa": 0.80,
            },
            "ic_region_stress": {
                "sigma_ic_region_max_mpa": 0.55,
            },
            "connector_region_stress": {
                "sigma_connector_region_max_mpa": 0.55,
            },
            "global_strain": {
                "strain_max_principal_abs": 0.85,
                "strain_max_principal_p95": 0.45,
            },
            "ic_region_strain": {
                "strain_ic_region_max": 0.45,
            },
            "connector_region_strain": {
                "strain_connector_region_max": 0.45,
            },
        },
        "missing_metric_penalty": 0.0,
        "required_metrics": [
            "sigma_vm_max_mpa",
            "sigma_vm_p95_mpa",
            "strain_max_principal_abs",
            "strain_max_principal_p95",
        ],
        "optional_metrics": [
            "sigma_interface_max_mpa",
            "sigma_ic_region_max_mpa",
            "sigma_connector_region_max_mpa",
            "strain_ic_region_max",
            "strain_connector_region_max",
        ],
    }


def default_region_rank_config_v3() -> dict:
    """Return the Phase 4 v3 region-rank surrogate scoring configuration."""
    return {
        "schema_version": "risk_config_v2",
        "description": (
            "Phase 4 v3 surrogate target: per-load region stress rank combo "
            "percentile, aggregated as the mean across load cases."
        ),
        "aggregation": {
            "alpha_mean": 1.0,
            "beta_cvar95": 0.0,
            "gamma_worst": 0.0,
            "cvar_tail_quantile": 0.95,
        },
        "normalization": {
            "sigma_ref_mpa": 1.0,
            "strain_ref_abs": 1.0,
        },
        "weights": {
            "region_rank_v3": {
                "region_stress_rank_combo_load_percentile": 1.0,
            },
        },
        "primary_sample_score": "region_stress_rank_combo_load_percentile",
        "primary_layout_score": "region_stress_rank_combo_mean",
        "direction": "higher_is_higher_risk",
    }


def safe_float(value, default: float | None = None) -> float | None:
    """Parse a float-like value with a safe fallback."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_metric(metric_name: str, value: float, config: dict) -> float:
    """Normalize a raw response metric according to its physical family."""
    normalization = config.get("normalization", {}) or {}
    if metric_name.startswith("sigma_"):
        ref = max(safe_float(normalization.get("sigma_ref_mpa"), 10.0) or 10.0, 1e-9)
        return value / ref
    if metric_name.startswith("strain_"):
        ref = max(safe_float(normalization.get("strain_ref_abs"), 0.005) or 0.005, 1e-12)
        return value / ref
    return value


def tail_mean(values: list[float], tail_quantile: float = 0.95) -> float:
    """Return a CVaR-style upper-tail mean."""
    if not values:
        return 0.0
    tail_fraction = max(0.0, min(1.0, 1.0 - tail_quantile))
    tail_count = max(1, int(math.ceil(len(values) * tail_fraction)))
    return sum(sorted(values)[-tail_count:]) / float(tail_count)


def score_group(row: dict, group_weights: dict, config: dict) -> tuple[float, list[str], int]:
    """Score one group of metrics and return risk, missing names, valid count."""
    risk = 0.0
    missing: list[str] = []
    valid_count = 0
    for metric_name, weight in group_weights.items():
        value = safe_float(row.get(metric_name))
        if value is None:
            missing.append(metric_name)
            continue
        risk += (safe_float(weight, 0.0) or 0.0) * normalize_metric(metric_name, value, config)
        valid_count += 1
    return risk, missing, valid_count


def score_response_row_v2(row: dict, config: dict) -> dict:
    """Compute per-load risk-label-v2 fields for one response row."""
    weights = config.get("weights", {}) or {}
    group_names = [
        "global_stress",
        "interface_stress",
        "ic_region_stress",
        "connector_region_stress",
        "global_strain",
        "ic_region_strain",
        "connector_region_strain",
    ]
    group_scores: dict[str, float] = {}
    missing_names: list[str] = []
    valid_count = 0
    for group_name in group_names:
        group_score, group_missing, group_valid = score_group(row, weights.get(group_name, {}) or {}, config)
        group_scores[group_name] = group_score
        missing_names.extend(group_missing)
        valid_count += group_valid

    missing_penalty = (safe_float(config.get("missing_metric_penalty"), 0.0) or 0.0) * len(missing_names)
    risk = sum(group_scores.values()) + missing_penalty

    return {
        "job_id": row.get("job_id", ""),
        "layout_id": row.get("layout_id", ""),
        "load_id": row.get("load_id", ""),
        "solver_status": row.get("solver_status", ""),
        "risk_per_load_v2": risk,
        "risk_global_stress": group_scores["global_stress"],
        "risk_interface_stress": group_scores["interface_stress"],
        "risk_ic_region_stress": group_scores["ic_region_stress"],
        "risk_connector_region_stress": group_scores["connector_region_stress"],
        "risk_global_strain": group_scores["global_strain"],
        "risk_ic_region_strain": group_scores["ic_region_strain"],
        "risk_connector_region_strain": group_scores["connector_region_strain"],
        "missing_metric_penalty": missing_penalty,
        "valid_metric_count": valid_count,
        "missing_metric_names": ";".join(sorted(set(missing_names))),
        **{field: row.get(field, "") for field in RISK_LABEL_V2_FIELDS},
    }


def summarize_mean(rows: list[dict], field: str) -> float:
    """Compute the mean for a numeric field over rows."""
    values = [safe_float(row.get(field)) for row in rows]
    numeric_values = [value for value in values if value is not None]
    if not numeric_values:
        return 0.0
    return sum(numeric_values) / len(numeric_values)


def aggregate_layout_scores_v2(per_load_rows: list[dict], config: dict) -> list[dict]:
    """Aggregate per-load v2 risks into layout-level robust labels."""
    grouped: dict[str, list[dict]] = {}
    for row in per_load_rows:
        if row.get("solver_status") != "succeeded":
            continue
        grouped.setdefault(row.get("layout_id", ""), []).append(row)

    aggregation = config.get("aggregation", {}) or {}
    alpha = safe_float(aggregation.get("alpha_mean"), 1.0) or 1.0
    beta = safe_float(aggregation.get("beta_cvar95"), 1.0) or 1.0
    gamma = safe_float(aggregation.get("gamma_worst"), 1.0) or 1.0
    tail_quantile = safe_float(aggregation.get("cvar_tail_quantile"), 0.95) or 0.95

    rows: list[dict] = []
    for layout_id, layout_rows in sorted(grouped.items()):
        risks = [safe_float(row.get("risk_per_load_v2"), 0.0) or 0.0 for row in layout_rows]
        risk_mean = sum(risks) / len(risks)
        risk_cvar = tail_mean(risks, tail_quantile)
        risk_worst = max(risks)
        score_total = alpha * risk_mean + beta * risk_cvar + gamma * risk_worst
        missing_metric_count = sum(
            len([name for name in str(row.get("missing_metric_names", "")).split(";") if name])
            for row in layout_rows
        )
        rows.append(
            {
                "layout_id": layout_id,
                "score_total_v2": score_total,
                "risk_mean_v2": risk_mean,
                "risk_cvar95_v2": risk_cvar,
                "risk_worst_v2": risk_worst,
                "n_loads_evaluated": len(layout_rows),
                "valid_metric_count_total": sum(int(safe_float(row.get("valid_metric_count"), 0.0) or 0) for row in layout_rows),
                "missing_metric_count_total": missing_metric_count,
                "risk_global_stress_mean": summarize_mean(layout_rows, "risk_global_stress"),
                "risk_interface_stress_mean": summarize_mean(layout_rows, "risk_interface_stress"),
                "risk_ic_region_stress_mean": summarize_mean(layout_rows, "risk_ic_region_stress"),
                "risk_connector_region_stress_mean": summarize_mean(layout_rows, "risk_connector_region_stress"),
                "risk_global_strain_mean": summarize_mean(layout_rows, "risk_global_strain"),
                "risk_ic_region_strain_mean": summarize_mean(layout_rows, "risk_ic_region_strain"),
                "risk_connector_region_strain_mean": summarize_mean(layout_rows, "risk_connector_region_strain"),
                "rank": 0,
            }
        )

    rows.sort(key=lambda row: (row["score_total_v2"], row["layout_id"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Build Phase 4 risk-label-v2 files from responses.csv.")
    p.add_argument("--responses", required=True, help="Aggregated responses.csv path.")
    p.add_argument("--out-dir", required=True, help="Output directory for risk label files.")
    p.add_argument("--risk-config", default="", help="Optional risk_config_v2 JSON override.")
    return p


def main() -> None:
    args = make_parser().parse_args()
    config = read_json(args.risk_config, default=default_risk_config_v2()) if args.risk_config else default_risk_config_v2()
    responses = [row for row in read_csv_rows(args.responses) if row.get("solver_status") == "succeeded"]
    per_load_rows = [score_response_row_v2(row, config) for row in responses]
    layout_rows = aggregate_layout_scores_v2(per_load_rows, config)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "risk_labels_v2.csv", PER_LOAD_OUTPUT_FIELDS, per_load_rows)
    write_csv(out_dir / "layout_scores_v2.csv", LAYOUT_SCORE_OUTPUT_FIELDS, layout_rows)
    write_json(out_dir / "risk_config_v2.json", config)
    write_json(
        out_dir / "risk_label_manifest.json",
        {
            "schema_version": "risk_label_manifest_v2",
            "created_at": utc_now(),
            "responses_path": str(Path(args.responses).resolve()),
            "num_response_rows": len(responses),
            "num_layouts": len(layout_rows),
            "per_load_output": "risk_labels_v2.csv",
            "layout_output": "layout_scores_v2.csv",
            "risk_config": "risk_config_v2.json",
            "risk_label_fields": RISK_LABEL_V2_FIELDS,
        },
    )
    print(f"Wrote risk-label-v2 files to: {out_dir}")


if __name__ == "__main__":
    main()
