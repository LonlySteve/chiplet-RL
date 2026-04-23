"""Prepare v3i local-perturbation seed layouts from final candidate selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_FINAL_TAG = "final_candidate_selection_v3hb_ppo30k"
DEFAULT_SOURCE_TAG = "rl_offpolicy_v3hb_ppo30k_treat_search"
DEFAULT_OUTPUT_STEM = "v3i_local_perturb_seeds"


SELECTION_FIELDS = [
    "seed_index",
    "layout_id",
    "decision_tier",
    "role",
    "source_type",
    "mesh20_rank_low_to_high_36",
    "mesh15_rank_low_to_high_18",
    "mesh20_true_score",
    "mesh15_score",
    "hpwl_mm",
    "reason_tags",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare v3i local perturb seed layouts.")
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--final-selection-tag", default=DEFAULT_FINAL_TAG)
    p.add_argument("--source-analysis-tag", default=DEFAULT_SOURCE_TAG)
    p.add_argument("--output-stem", default=DEFAULT_OUTPUT_STEM)
    p.add_argument("--max-seeds", type=int, default=5)
    return p


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    final_dir = root / "analysis" / args.final_selection_tag
    source_dir = root / "analysis" / args.source_analysis_tag

    shortlist_path = final_dir / "final_candidate_shortlist.csv"
    layouts_path = source_dir / "abaqus_sanity_candidates.jsonl"
    shortlist = read_csv_rows(shortlist_path)
    layouts_by_id = {row.get("layout_id", ""): row for row in read_jsonl(layouts_path)}
    if not shortlist:
        raise FileNotFoundError(f"No final shortlist rows found: {shortlist_path}")
    if not layouts_by_id:
        raise FileNotFoundError(f"No source layouts found: {layouts_path}")

    selected_rows = [
        row
        for row in shortlist
        if row.get("role") in {"current_primary_candidate", "backup_or_local_search_seed"}
        and row.get("decision_tier") in {"primary_mesh15_confirmed", "mesh15_confirmed_shortlist"}
    ][: max(1, int(args.max_seeds))]

    missing = [row.get("layout_id", "") for row in selected_rows if row.get("layout_id", "") not in layouts_by_id]
    if missing:
        raise KeyError(f"Missing seed layouts in {layouts_path}: {missing}")

    selected_layouts = []
    selection_csv_rows = []
    for idx, row in enumerate(selected_rows, start=1):
        layout_id = row["layout_id"]
        layout = dict(layouts_by_id[layout_id])
        layout["v3i_seed_index"] = idx
        layout["v3i_seed_decision_tier"] = row.get("decision_tier", "")
        layout["v3i_seed_role"] = row.get("role", "")
        selected_layouts.append(layout)
        selection_csv_rows.append(
            {
                "seed_index": idx,
                "layout_id": layout_id,
                "decision_tier": row.get("decision_tier", ""),
                "role": row.get("role", ""),
                "source_type": row.get("source_type", ""),
                "mesh20_rank_low_to_high_36": row.get("mesh20_rank_low_to_high_36", ""),
                "mesh15_rank_low_to_high_18": row.get("mesh15_rank_low_to_high_18", ""),
                "mesh20_true_score": row.get("mesh20_true_score", ""),
                "mesh15_score": row.get("mesh15_score", ""),
                "hpwl_mm": row.get("hpwl_mm", ""),
                "reason_tags": row.get("reason_tags", ""),
            }
        )

    layouts_out = root / "inputs" / "layouts" / f"layouts_{args.output_stem}.jsonl"
    selection_csv = root / "analysis" / "v3i_local_perturb" / f"selection_{args.output_stem}.csv"
    selection_md = root / "analysis" / "v3i_local_perturb" / f"selection_{args.output_stem}.md"
    manifest_path = root / "inputs" / "layouts" / f"layout_selection_{args.output_stem}.json"

    write_jsonl(layouts_out, selected_layouts)
    write_csv(selection_csv, SELECTION_FIELDS, selection_csv_rows)
    manifest = {
        "schema_version": "v3i_local_perturb_seed_selection_v1",
        "created_at": utc_now(),
        "seed_count": len(selected_layouts),
        "final_selection_tag": args.final_selection_tag,
        "source_analysis_tag": args.source_analysis_tag,
        "source_shortlist": str(shortlist_path),
        "source_layouts": str(layouts_path),
        "output_layouts": str(layouts_out),
        "selection_csv": str(selection_csv),
        "selection": selection_csv_rows,
    }
    write_json(manifest_path, manifest)

    lines = [
        "# V3I Local Perturb Seeds",
        "",
        f"Generated at: `{manifest['created_at']}`",
        f"Seed count: `{len(selected_layouts)}`",
        "",
        "| index | layout_id | tier | mesh20 rank | mesh15 rank |",
        "|---:|---|---|---:|---:|",
    ]
    for row in selection_csv_rows:
        lines.append(
            f"| {row['seed_index']} | `{row['layout_id']}` | {row['decision_tier']} | "
            f"{row['mesh20_rank_low_to_high_36']} | {row['mesh15_rank_low_to_high_18']} |"
        )
    selection_md.parent.mkdir(parents=True, exist_ok=True)
    selection_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote v3i seed layouts: {layouts_out} ({len(selected_layouts)} rows)")
    print(f"Wrote v3i seed selection: {selection_csv}")
    print(f"Wrote v3i seed manifest: {manifest_path}")


if __name__ == "__main__":
    main()
