"""
Paired offline probe for stress_score_v2plus on random/RL layouts.

This script samples each layout source once, then scores the exact same layouts
with one or more stress-surrogate model directories. It is intentionally
probe-only: no reward coupling and no PPO training are performed here.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Windows scientific Python stacks can load more than one OpenMP runtime via
# numpy/torch/sklearn. Keep this local to the probe process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

from layout_source_utils import collect_layout_records
from rl_stress_probe import DEFAULT_RISK_LABEL_V2_LOADS, RLStressProbe
from stress_pipeline_common import read_csv_rows, utc_now, write_csv, write_json, write_jsonl


ROW_FIELDS = [
    "model_id",
    "source_type",
    "layout_id",
    "seed",
    "hpwl_mm",
    "placement_quality",
    "stress_score_v2plus",
    "stress_risk_mean_v2plus",
    "stress_risk_cvar95_v2plus",
    "stress_risk_worst_v2plus",
    "stress_score_v2",
    "stress_n_loads_evaluated",
    "stress_inference_mode",
    "stress_is_scaffold_only",
    "stress_preprocess_version",
]


def make_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    p = argparse.ArgumentParser(description="Run paired random/RL stress_score_v2plus offline probes.")
    p.add_argument("--model-dirs", required=True, help="Comma-separated stress surrogate model/bundle directories.")
    p.add_argument("--model-labels", default="", help="Comma-separated labels matching --model-dirs.")
    p.add_argument("--sources", default="random,rl_2m", help="Comma-separated sources to probe.")
    p.add_argument("--num-layouts", type=int, default=50, help="Layouts per source.")
    p.add_argument("--seed-base", type=int, default=9200, help="Base seed for layout collection.")
    p.add_argument("--rl-policy-mode", default="stochastic", choices=["deterministic", "stochastic"])
    p.add_argument("--device", default="cpu", help="Device for RL checkpoint loading.")
    p.add_argument("--stress-probe-loads", default=str(DEFAULT_RISK_LABEL_V2_LOADS), help="Load cases CSV.")
    p.add_argument("--stress-probe-device", default="cpu", help="Device for stress surrogate inference.")
    p.add_argument("--out-dir", required=True, help="Output directory.")
    p.add_argument("--allow-duplicates", action="store_true", help="Allow duplicate placement signatures.")
    p.add_argument("--max-attempts", type=int, default=0, help="Max attempts per source. 0 means auto.")
    return p


def parse_csv_list(value: str) -> list[str]:
    """Parse a comma-separated CLI list."""
    return [item.strip() for item in str(value).split(",") if item.strip()]


def safe_float(value, default=None):
    """Parse a float safely."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def summarize(values: list[float]) -> dict:
    """Summarize numeric values."""
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None, "span": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "span": float(arr.max() - arr.min()),
    }


def corr(left: list[float], right: list[float]) -> float | None:
    """Return Pearson correlation when defined."""
    if len(left) < 2 or len(left) != len(right):
        return None
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.std() <= 0 or b.std() <= 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def values(rows: list[dict], field: str) -> list[float]:
    """Collect numeric field values from rows."""
    nums = []
    for row in rows:
        value = safe_float(row.get(field))
        if value is not None:
            nums.append(value)
    return nums


def summarize_rows(rows: list[dict]) -> dict:
    """Summarize one model/source subset."""
    hpwl = values(rows, "hpwl_mm")
    quality = values(rows, "placement_quality")
    stress = values(rows, "stress_score_v2plus")
    return {
        "count": len(rows),
        "hpwl_mm": summarize(hpwl),
        "placement_quality": summarize(quality),
        "stress_score_v2plus": summarize(stress),
        "correlations": {
            "hpwl_vs_stress_score_v2plus": corr(hpwl, stress),
            "placement_quality_vs_stress_score_v2plus": corr(quality, stress),
        },
    }


def relative_delta(right_mean: float | None, left_mean: float | None) -> float | None:
    """Return fractional right-vs-left delta."""
    if right_mean is None or left_mean in (None, 0):
        return None
    return float((right_mean - left_mean) / left_mean)


def build_markdown(summary: dict) -> str:
    """Render a compact markdown report."""
    lines = [
        "# Stress V2+ Paired Offline Probe",
        "",
        f"Generated at: {summary['created_at']}",
        f"Sources: `{summary['sources']}`",
        f"Models: `{summary['model_labels']}`",
        "",
        "## Decision",
        "",
        f"- Stable enough for small-weight reward smoke: `{summary['decision']['stable_enough_for_small_weight_reward_smoke']}`",
        f"- Direct reward integration recommended: `{summary['decision']['direct_reward_integration_recommended']}`",
        f"- Note: {summary['decision']['note']}",
        "",
        "## Source Trends",
        "",
    ]
    for model_id, comp in summary["random_vs_rl2m"].items():
        lines.extend(
            [
                f"### {model_id}",
                "",
                f"- HPWL mean delta rl_2m vs random: `{comp['hpwl_mean_delta_frac']}`",
                f"- placement_quality mean delta rl_2m vs random: `{comp['placement_quality_mean_delta_frac']}`",
                f"- stress_score_v2plus mean delta rl_2m vs random: `{comp['stress_score_mean_delta_frac']}`",
                f"- random stress span: `{comp['random_stress_span']}`",
                f"- rl_2m stress span: `{comp['rl_2m_stress_span']}`",
                f"- HPWL vs stress corr random/rl_2m: `{comp['random_hpwl_stress_corr']}` / `{comp['rl_2m_hpwl_stress_corr']}`",
                "",
            ]
        )
    lines.extend(["## Model Agreement", ""])
    for source, stats in summary["model_agreement"].items():
        lines.extend(
            [
                f"- `{source}` score correlation: `{stats['stress_score_corr']}`; mean abs delta: `{stats['stress_score_mean_abs_delta']}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- CSV: `{summary['outputs']['rows_csv']}`",
            f"- JSON: `{summary['outputs']['summary_json']}`",
            f"- Layout JSONL dir: `{summary['outputs']['layout_records_dir']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run paired offline probe."""
    args = make_parser().parse_args()
    script_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = [Path(item) for item in parse_csv_list(args.model_dirs)]
    labels = parse_csv_list(args.model_labels)
    if labels and len(labels) != len(model_dirs):
        raise ValueError("--model-labels must match --model-dirs length")
    if not labels:
        labels = [path.name for path in model_dirs]
    sources = parse_csv_list(args.sources)
    load_cases_path = Path(args.stress_probe_loads)
    load_records = read_csv_rows(load_cases_path)

    layout_dir = out_dir / "layout_records"
    layout_dir.mkdir(parents=True, exist_ok=True)
    layouts_by_source: dict[str, list[dict]] = {}
    collection_summaries = {}
    for source_idx, source in enumerate(sources):
        seed = args.seed_base + source_idx * 1000
        np.random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
        except Exception:
            pass

        deterministic = not (source.startswith("rl_") and args.rl_policy_mode == "stochastic")
        layouts, collection_summary = collect_layout_records(
            source=source,
            data_dir=script_dir,
            num_layouts=args.num_layouts,
            start_seed=seed,
            deterministic=deterministic,
            device=args.device,
            allow_duplicates=args.allow_duplicates,
            max_attempts=(args.max_attempts or None),
        )
        layouts_by_source[source] = layouts
        collection_summaries[source] = collection_summary
        write_jsonl(layout_dir / f"{source}_layouts.jsonl", layouts)

    probes = {
        label: RLStressProbe(bundle_dir=model_dir, load_cases_path=load_cases_path, device=args.stress_probe_device)
        for label, model_dir in zip(labels, model_dirs)
    }

    rows = []
    for label, probe in probes.items():
        for source, layouts in layouts_by_source.items():
            for layout in layouts:
                score = probe.bundle.score_layout(layout, load_records)
                hpwl = safe_float(layout.get("hpwl_mm"))
                placement_quality = None if hpwl is None else 1.0 / (1.0 + hpwl / 3000.0)
                rows.append(
                    {
                        "model_id": label,
                        "source_type": source,
                        "layout_id": layout.get("layout_id", ""),
                        "seed": layout.get("seed", ""),
                        "hpwl_mm": hpwl,
                        "placement_quality": placement_quality,
                        "stress_score_v2plus": score.get("score_total", ""),
                        "stress_risk_mean_v2plus": score.get("risk_mean", ""),
                        "stress_risk_cvar95_v2plus": score.get("risk_cvar95", ""),
                        "stress_risk_worst_v2plus": score.get("risk_worst", ""),
                        "stress_score_v2": score.get("score_total", ""),
                        "stress_n_loads_evaluated": score.get("n_loads_evaluated", ""),
                        "stress_inference_mode": score.get("inference_mode", ""),
                        "stress_is_scaffold_only": score.get("is_scaffold_only", ""),
                        "stress_preprocess_version": score.get("preprocess_version", ""),
                    }
                )

    rows_csv = out_dir / "paired_offline_probe_rows.csv"
    write_csv(rows_csv, ROW_FIELDS, rows)

    by_model_source = {}
    random_vs_rl2m = {}
    for label in labels:
        by_model_source[label] = {}
        for source in sources:
            subset = [row for row in rows if row["model_id"] == label and row["source_type"] == source]
            by_model_source[label][source] = summarize_rows(subset)
        if "random" in by_model_source[label] and "rl_2m" in by_model_source[label]:
            random_summary = by_model_source[label]["random"]
            rl_summary = by_model_source[label]["rl_2m"]
            random_vs_rl2m[label] = {
                "hpwl_mean_delta_frac": relative_delta(
                    rl_summary["hpwl_mm"]["mean"],
                    random_summary["hpwl_mm"]["mean"],
                ),
                "placement_quality_mean_delta_frac": relative_delta(
                    rl_summary["placement_quality"]["mean"],
                    random_summary["placement_quality"]["mean"],
                ),
                "stress_score_mean_delta_frac": relative_delta(
                    rl_summary["stress_score_v2plus"]["mean"],
                    random_summary["stress_score_v2plus"]["mean"],
                ),
                "random_stress_span": random_summary["stress_score_v2plus"]["span"],
                "rl_2m_stress_span": rl_summary["stress_score_v2plus"]["span"],
                "random_hpwl_stress_corr": random_summary["correlations"]["hpwl_vs_stress_score_v2plus"],
                "rl_2m_hpwl_stress_corr": rl_summary["correlations"]["hpwl_vs_stress_score_v2plus"],
            }

    model_agreement = {}
    if len(labels) >= 2:
        left_label, right_label = labels[:2]
        for source in sources:
            left_rows = {
                row["layout_id"]: row
                for row in rows
                if row["model_id"] == left_label and row["source_type"] == source
            }
            right_rows = {
                row["layout_id"]: row
                for row in rows
                if row["model_id"] == right_label and row["source_type"] == source
            }
            common_ids = sorted(set(left_rows) & set(right_rows))
            left_scores = [safe_float(left_rows[key]["stress_score_v2plus"]) for key in common_ids]
            right_scores = [safe_float(right_rows[key]["stress_score_v2plus"]) for key in common_ids]
            diffs = [
                abs(float(left) - float(right))
                for left, right in zip(left_scores, right_scores)
                if left is not None and right is not None
            ]
            model_agreement[source] = {
                "paired_count": len(common_ids),
                "stress_score_corr": corr(left_scores, right_scores),
                "stress_score_mean_abs_delta": float(np.mean(diffs)) if diffs else None,
            }

    source_trends_ok = []
    for comp in random_vs_rl2m.values():
        source_trends_ok.append(
            (comp["hpwl_mean_delta_frac"] or 0.0) < -0.02
            and (comp["placement_quality_mean_delta_frac"] or 0.0) > 0.02
            and (comp["stress_score_mean_delta_frac"] or 0.0) < -0.02
            and (comp["random_stress_span"] or 0.0) > 0.02
            and (comp["rl_2m_stress_span"] or 0.0) > 0.02
        )
    agreement_ok = all(
        (stats.get("stress_score_corr") is None or stats["stress_score_corr"] > 0.5)
        for stats in model_agreement.values()
    )
    stable_enough = bool(source_trends_ok and all(source_trends_ok) and agreement_ok)

    summary = {
        "schema_version": "stress_v2plus_paired_offline_probe_v1",
        "created_at": utc_now(),
        "sources": sources,
        "num_layouts_per_source": args.num_layouts,
        "model_labels": labels,
        "model_dirs": [str(path.resolve()) for path in model_dirs],
        "load_cases_path": str(load_cases_path.resolve()),
        "load_ids": [row.get("load_id", "") for row in load_records],
        "collection_summaries": collection_summaries,
        "by_model_source": by_model_source,
        "random_vs_rl2m": random_vs_rl2m,
        "model_agreement": model_agreement,
        "decision": {
            "stable_enough_for_small_weight_reward_smoke": stable_enough,
            "direct_reward_integration_recommended": False,
            "note": (
                "Both candidate models agree on source-level HPWL/quality/stress trends; proceed only with "
                "small-weight smoke tests."
                if stable_enough
                else "Probe trend is not stable enough; expand/clean data before stress reward experiments."
            ),
        },
        "outputs": {
            "rows_csv": str(rows_csv),
            "summary_json": str(out_dir / "paired_offline_probe_summary.json"),
            "summary_md": str(out_dir / "paired_offline_probe_summary.md"),
            "layout_records_dir": str(layout_dir),
        },
    }
    write_json(out_dir / "paired_offline_probe_summary.json", summary)
    (out_dir / "paired_offline_probe_summary.md").write_text(build_markdown(summary), encoding="utf-8")
    print(f"Wrote paired probe rows to: {rows_csv}")
    print(f"Wrote paired probe summary to: {out_dir / 'paired_offline_probe_summary.md'}")
    print(f"Stable enough for small-weight reward smoke: {stable_enough}")


if __name__ == "__main__":
    main()
