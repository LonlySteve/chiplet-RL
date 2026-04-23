"""
Bridge the legacy 8602-layout placements dataset into layout_v1 JSONL records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stress_pipeline_common import (
    detect_component_type,
    ensure_parent,
    read_json,
    utc_now,
    write_json,
    write_jsonl,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Bridge placements_dataset.json into layout_v1 JSONL rows.")
    p.add_argument(
        "--placements-dataset",
        default=str(SCRIPT_DIR / "placements_dataset.json"),
        help="Legacy placements_dataset.json path.",
    )
    p.add_argument(
        "--components-features",
        default=str(SCRIPT_DIR / "components_features.json"),
        help="components_features.json path.",
    )
    p.add_argument(
        "--out-jsonl",
        default=str(PIPELINE_ROOT / "inputs" / "layouts" / "layouts_pretrain8602_bridge.jsonl"),
        help="Output layout_v1 JSONL path.",
    )
    p.add_argument(
        "--out-manifest",
        default=str(PIPELINE_ROOT / "inputs" / "layouts" / "layout_selection_pretrain8602_bridge.json"),
        help="Output manifest path.",
    )
    return p


def pixel_center_to_top_left(center_px: float, size_px: float) -> int:
    """Convert center-based pixel coordinates into a discrete top-left index."""
    return int(round(float(center_px) - float(size_px) / 2.0))


def build_component_row(comp: dict, comp_catalog: dict, mm_per_cell: float) -> dict:
    """Convert one legacy component placement to layout_v1 component format."""
    refdes = str(comp.get("designator", "") or "")
    comp_info = dict(comp_catalog.get(refdes, {}) or {})
    footprint = str(comp_info.get("footprint", "") or "")
    value = str(comp_info.get("value", "") or "")
    comp_type = detect_component_type(refdes, footprint=footprint, value=value)

    center_x_px = float(comp.get("x", 0.0) or 0.0)
    center_y_px = float(comp.get("y", 0.0) or 0.0)
    width_px = max(1, int(comp.get("w_px", 1) or 1))
    height_px = max(1, int(comp.get("h_px", 1) or 1))

    col = pixel_center_to_top_left(center_x_px, width_px)
    row = pixel_center_to_top_left(center_y_px, height_px)

    width_mm = float(comp.get("w_mm", comp_info.get("width_mm", 0.0)) or 0.0)
    height_mm = float(comp.get("h_mm", comp_info.get("length_mm", 0.0)) or 0.0)
    top_left_x_mm = col * mm_per_cell
    top_left_y_mm = row * mm_per_cell
    center_x_mm = center_x_px * mm_per_cell
    center_y_mm = center_y_px * mm_per_cell

    return {
        "refdes": refdes,
        "footprint": footprint,
        "value": value,
        "place_step": 0,
        "row": row,
        "col": col,
        "grid_h": height_px,
        "grid_w": width_px,
        "x_mm": top_left_x_mm,
        "y_mm": top_left_y_mm,
        "center_x_mm": center_x_mm,
        "center_y_mm": center_y_mm,
        "w_mm": width_mm,
        "h_mm": height_mm,
        "length_mm": float(comp_info.get("length_mm", height_mm) or height_mm),
        "width_mm": float(comp_info.get("width_mm", width_mm) or width_mm),
        "height_mm": float(comp_info.get("height_mm", 0.0) or 0.0),
        "rot_deg": 0,
        "type": comp_type,
        "stiffness_proxy": (
            1.0 if comp_type == "IC"
            else 0.8 if comp_type == "Connector"
            else 0.3 if comp_type == "Passive"
            else 0.5
        ),
        "is_fixed": False,
        "is_placeholder": False,
    }


def main() -> None:
    args = make_parser().parse_args()

    placements_path = Path(args.placements_dataset)
    out_jsonl = Path(args.out_jsonl)
    out_manifest = Path(args.out_manifest)
    comp_catalog = read_json(args.components_features, default={}) or {}

    with placements_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    placement_rows = payload.get("placements", []) or []
    top_meta = payload.get("metadata", {}) or {}
    scale = float(top_meta.get("scale", 1.0) or 1.0)
    mm_per_cell = 1.0 / scale if scale > 0 else 1.0
    grid_size = top_meta.get("grid_size", [200, 200])

    output_rows: list[dict] = []
    for idx, record in enumerate(placement_rows, start=1):
        meta = dict(record.get("metadata", {}) or {})
        hpwl_px = float(record.get("hpwl_score", 0.0) or 0.0)
        components = [
            build_component_row(comp, comp_catalog, mm_per_cell)
            for comp in sorted(record.get("placements", []) or [], key=lambda item: item.get("designator", ""))
        ]
        placement_signature = "|".join(
            f"{comp['refdes']}@{comp['row']},{comp['col']}"
            for comp in components
        )
        output_rows.append(
            {
                "schema_version": "layout_v1",
                "layout_id": f"layout_pretrain_{idx:06d}",
                "board_id": "wandai_hw_v2p4",
                "source_type": "pretrain_random",
                "source_run": "placements_dataset_8602_complete",
                "source_model_path": None,
                "seed": idx - 1,
                "grid_size": grid_size,
                "mm_per_cell": mm_per_cell,
                "hpwl_mm": hpwl_px / max(scale, 1e-6),
                "hpwl_px": hpwl_px,
                "n_components": len(components),
                "policy_mode": "random_complete",
                "terminal_info": {
                    "hpwl_px": hpwl_px,
                    "hpwl_normalized": record.get("hpwl_normalized"),
                },
                "placement_signature": placement_signature,
                "is_placeholder": False,
                "legacy_schema": "placements_dataset_v1",
                "legacy_metadata": meta,
                "components": components,
            }
        )

    ensure_parent(out_jsonl)
    write_jsonl(out_jsonl, output_rows)
    write_json(
        out_manifest,
        {
            "schema_version": "layout_bridge_manifest_v1",
            "created_at": utc_now(),
            "input": str(placements_path),
            "output_jsonl": str(out_jsonl),
            "layout_count": len(output_rows),
            "source_type": "pretrain_random",
            "grid_size": grid_size,
            "mm_per_cell": mm_per_cell,
            "top_level_metadata": top_meta,
        },
    )
    print(f"Wrote bridged layout JSONL to: {out_jsonl}")


if __name__ == "__main__":
    main()
