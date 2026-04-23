"""Prepare required v3k baseline/control anchor layouts."""

from __future__ import annotations

import argparse
from pathlib import Path

from stress_pipeline_common import read_jsonl, utc_now, write_csv, write_json, write_jsonl


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANCHORS = (
    "layout_perturb_000291,"
    "layout_rlckpt_ppo30k_s44_000031,"
    "layout_perturb_000075,"
    "layout_perturb_000014"
)


ANCHOR_ROLES = {
    "layout_perturb_000291": "current_primary_v3j_tiebreak",
    "layout_rlckpt_ppo30k_s44_000031": "previous_strict_stress_anchor",
    "layout_perturb_000075": "v3j_composite_beat_control",
    "layout_perturb_000014": "low_hpwl_worse_stress_control",
}


ANCHOR_REASONS = {
    "layout_perturb_000291": "frozen v3j mesh20 stress-tie plus mesh15-supported HPWL tie-break primary",
    "layout_rlckpt_ppo30k_s44_000031": "previous Abaqus-backed strict-stress primary before v3j tie-break",
    "layout_perturb_000075": "v3j mesh20 composite beat, not promoted because raw/interface and mesh15 were not clean",
    "layout_perturb_000014": "lower HPWL control with worse true stress in v3i mesh20",
}


CSV_FIELDS = ["order", "layout_id", "anchor_role", "source_jsonl", "hpwl_mm", "reason"]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--anchor-layout-ids", default=DEFAULT_ANCHORS)
    p.add_argument("--output-stem", default="v3k_baseline_anchors")
    return p


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def candidate_jsonl_paths(root: Path) -> list[Path]:
    preferred = [
        root / "analysis" / "rl_offpolicy_v3j_constrained_local_000031" / "abaqus_sanity_candidates.jsonl",
        root / "analysis" / "rl_offpolicy_v3j_constrained_local_000031" / "candidate_layouts.jsonl",
        root / "analysis" / "rl_offpolicy_v3i_local_perturb_000031" / "abaqus_sanity_candidates.jsonl",
        root / "analysis" / "rl_offpolicy_v3i_local_perturb_000031" / "candidate_layouts.jsonl",
        root / "analysis" / "rl_offpolicy_v3hb_ppo30k_treat_search" / "abaqus_sanity_candidates.jsonl",
        root / "analysis" / "rl_offpolicy_v3hb_ppo30k_treat_search" / "candidate_layouts.jsonl",
    ]
    seen: set[Path] = set()
    paths: list[Path] = []
    for path in preferred + sorted((root / "analysis").glob("**/*.jsonl")):
        if path in seen or not path.exists():
            continue
        seen.add(path)
        paths.append(path)
    return paths


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    anchor_ids = parse_csv(args.anchor_layout_ids)
    paths = candidate_jsonl_paths(root)

    found: dict[str, tuple[dict, Path]] = {}
    for path in paths:
        for row in read_jsonl(path):
            layout_id = str(row.get("layout_id", ""))
            if layout_id in anchor_ids and layout_id not in found:
                found[layout_id] = (row, path)
        if len(found) == len(anchor_ids):
            break

    missing = [layout_id for layout_id in anchor_ids if layout_id not in found]
    if missing:
        raise KeyError(f"Missing v3k anchor layouts: {missing}")

    layouts = []
    rows = []
    for order, layout_id in enumerate(anchor_ids, start=1):
        source_layout, source_path = found[layout_id]
        layout = dict(source_layout)
        layout["v3k_anchor_role"] = ANCHOR_ROLES.get(layout_id, "v3k_anchor")
        layout["v3k_anchor_reason"] = ANCHOR_REASONS.get(layout_id, "required v3k same-batch anchor")
        layout["selection_role"] = layout["v3k_anchor_role"]
        layouts.append(layout)
        rows.append(
            {
                "order": order,
                "layout_id": layout_id,
                "anchor_role": layout["v3k_anchor_role"],
                "source_jsonl": str(source_path.resolve()),
                "hpwl_mm": layout.get("hpwl_mm", ""),
                "reason": layout["v3k_anchor_reason"],
            }
        )

    layouts_out = root / "inputs" / "layouts" / f"layouts_{args.output_stem}.jsonl"
    analysis_dir = root / "analysis" / "v3k_longer_ppo_setup"
    csv_out = analysis_dir / f"selection_{args.output_stem}.csv"
    md_out = analysis_dir / f"selection_{args.output_stem}.md"
    manifest_out = root / "inputs" / "layouts" / f"layout_selection_{args.output_stem}.json"

    write_jsonl(layouts_out, layouts)
    write_csv(csv_out, CSV_FIELDS, rows)
    manifest = {
        "schema_version": "v3k_baseline_anchor_selection_v1",
        "created_at": utc_now(),
        "anchor_layout_ids": anchor_ids,
        "output_layouts": str(layouts_out.resolve()),
        "selection_csv": str(csv_out.resolve()),
        "anchors": rows,
    }
    write_json(manifest_out, manifest)

    lines = [
        "# V3K Baseline Anchors",
        "",
        f"Generated at: `{manifest['created_at']}`",
        f"Output layouts: `{layouts_out.resolve()}`",
        "",
        "| order | layout_id | role | hpwl | reason |",
        "|---:|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['order']} | `{row['layout_id']}` | {row['anchor_role']} | "
            f"{row['hpwl_mm']} | {row['reason']} |"
        )
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote v3k anchor layouts: {layouts_out} ({len(layouts)} rows)")
    print(f"Wrote v3k anchor manifest: {manifest_out}")


if __name__ == "__main__":
    main()
