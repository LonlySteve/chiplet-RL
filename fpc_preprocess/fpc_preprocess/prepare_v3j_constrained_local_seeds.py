"""Prepare weighted anchor seeds for v3j constrained local perturbation."""

from __future__ import annotations

import argparse
from pathlib import Path

from stress_pipeline_common import read_jsonl, utc_now, write_csv, write_json, write_jsonl


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_SOURCE_TAG = "rl_offpolicy_v3i_local_perturb_000031"
DEFAULT_OUTPUT_STEM = "v3j_constrained_local_seeds"
DEFAULT_PRIMARY = "layout_rlckpt_ppo30k_s44_000031"
DEFAULT_TIE = "layout_perturb_000215"
DEFAULT_LOW_HPWL = "layout_perturb_000014"


SELECTION_FIELDS = [
    "seed_order",
    "layout_id",
    "anchor_role",
    "copy_index",
    "copy_count",
    "source_analysis_tag",
    "source_selection_role",
    "source_type",
    "hpwl_mm",
    "reason",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--source-analysis-tag", default=DEFAULT_SOURCE_TAG)
    p.add_argument("--output-stem", default=DEFAULT_OUTPUT_STEM)
    p.add_argument("--primary-layout-id", default=DEFAULT_PRIMARY)
    p.add_argument("--stress-tie-layout-id", default=DEFAULT_TIE)
    p.add_argument("--low-hpwl-control-layout-id", default=DEFAULT_LOW_HPWL)
    p.add_argument("--primary-copies", type=int, default=8)
    p.add_argument("--stress-tie-copies", type=int, default=3)
    p.add_argument("--low-hpwl-control-copies", type=int, default=2)
    return p


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    source_dir = root / "analysis" / args.source_analysis_tag
    source_layouts_path = source_dir / "abaqus_sanity_candidates.jsonl"
    source_layouts = read_jsonl(source_layouts_path)
    layouts_by_id = {str(row.get("layout_id", "")): row for row in source_layouts}
    if not layouts_by_id:
        raise FileNotFoundError(f"No source layouts found: {source_layouts_path}")

    anchors = [
        (
            args.primary_layout_id,
            "primary_anchor",
            max(1, int(args.primary_copies)),
            "mesh15-confirmed primary; v3j main local basin",
        ),
        (
            args.stress_tie_layout_id,
            "stress_tie_anchor",
            max(0, int(args.stress_tie_copies)),
            "v3i mesh20 stress tie with higher HPWL",
        ),
        (
            args.low_hpwl_control_layout_id,
            "low_hpwl_control_anchor",
            max(0, int(args.low_hpwl_control_copies)),
            "v3i lower-HPWL Pareto/control with worse mesh20 stress",
        ),
    ]

    missing = [layout_id for layout_id, _role, copies, _reason in anchors if copies > 0 and layout_id not in layouts_by_id]
    if missing:
        raise KeyError(f"Missing v3j anchor layouts in {source_layouts_path}: {missing}")

    expanded_layouts: list[dict] = []
    selection_rows: list[dict] = []
    seed_order = 0
    for layout_id, role, copies, reason in anchors:
        if copies <= 0:
            continue
        source_layout = layouts_by_id[layout_id]
        for copy_index in range(1, copies + 1):
            seed_order += 1
            layout = dict(source_layout)
            layout["v3j_seed_order"] = seed_order
            layout["v3j_anchor_role"] = role
            layout["v3j_anchor_copy_index"] = copy_index
            layout["v3j_anchor_copy_count"] = copies
            layout["v3j_anchor_reason"] = reason
            expanded_layouts.append(layout)
            selection_rows.append(
                {
                    "seed_order": seed_order,
                    "layout_id": layout_id,
                    "anchor_role": role,
                    "copy_index": copy_index,
                    "copy_count": copies,
                    "source_analysis_tag": args.source_analysis_tag,
                    "source_selection_role": source_layout.get("selection_role", ""),
                    "source_type": source_layout.get("source_type", ""),
                    "hpwl_mm": source_layout.get("hpwl_mm", ""),
                    "reason": reason,
                }
            )

    layouts_out = root / "inputs" / "layouts" / f"layouts_{args.output_stem}.jsonl"
    selection_csv = root / "analysis" / "v3j_constrained_local" / f"selection_{args.output_stem}.csv"
    selection_md = root / "analysis" / "v3j_constrained_local" / f"selection_{args.output_stem}.md"
    manifest_path = root / "inputs" / "layouts" / f"layout_selection_{args.output_stem}.json"

    write_jsonl(layouts_out, expanded_layouts)
    write_csv(selection_csv, SELECTION_FIELDS, selection_rows)

    unique_anchors = [
        {
            "layout_id": layout_id,
            "anchor_role": role,
            "copy_count": copies,
            "reason": reason,
        }
        for layout_id, role, copies, reason in anchors
        if copies > 0
    ]
    manifest = {
        "schema_version": "v3j_constrained_local_seed_selection_v1",
        "created_at": utc_now(),
        "source_analysis_tag": args.source_analysis_tag,
        "source_layouts": str(source_layouts_path),
        "output_layouts": str(layouts_out),
        "selection_csv": str(selection_csv),
        "unique_anchor_count": len(unique_anchors),
        "expanded_seed_rows": len(expanded_layouts),
        "anchors": unique_anchors,
    }
    write_json(manifest_path, manifest)

    lines = [
        "# V3J Constrained Local Seeds",
        "",
        f"Generated at: `{manifest['created_at']}`",
        f"Source analysis: `{args.source_analysis_tag}`",
        f"Unique anchors: `{len(unique_anchors)}`",
        f"Expanded seed rows: `{len(expanded_layouts)}`",
        "",
        "| layout_id | role | copies | reason |",
        "|---|---|---:|---|",
    ]
    for anchor in unique_anchors:
        lines.append(
            f"| `{anchor['layout_id']}` | {anchor['anchor_role']} | "
            f"{anchor['copy_count']} | {anchor['reason']} |"
        )
    selection_md.parent.mkdir(parents=True, exist_ok=True)
    selection_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote v3j seed layouts: {layouts_out} ({len(expanded_layouts)} rows)")
    print(f"Wrote v3j seed selection: {selection_csv}")
    print(f"Wrote v3j seed manifest: {manifest_path}")


if __name__ == "__main__":
    main()
