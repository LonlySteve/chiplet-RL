"""Unified HW_V2.4 design-rule graph and pin-aware HPWL helpers."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

try:
    from stress_pipeline_common import detect_component_type, read_json, utc_now, write_csv, write_json
except ModuleNotFoundError:
    from .stress_pipeline_common import detect_component_type, read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
ANALYSIS_ROOT = PIPELINE_ROOT / "analysis"
GEOMETRY_ROOT = ANALYSIS_ROOT / "hw_v24_pcb_geometry"
RULE_ROOT = ANALYSIS_ROOT / "hw_v24_routing_rules"

MIL_TO_MM = 0.0254


@dataclass(frozen=True)
class PinRecord:
    refdes: str
    pad_name: str
    net_name: str
    layer: str
    local_dx_mm: float
    local_dy_mm: float
    source_x_mm: float
    source_y_mm: float


@dataclass(frozen=True)
class DesignRuleGraph:
    schema_version: str
    board_id: str
    source_files: dict
    board: dict
    rules: dict
    components: dict[str, dict]
    nets: dict[str, list[dict]]
    pads_by_net: dict[str, list[PinRecord]]
    pads_by_component: dict[str, list[PinRecord]]
    component_order: list[str]


def to_float(value, default: float = 0.0) -> float:
    try:
        if value in ("", None, "None", "nan"):
            return float(default)
        number = float(value)
        return number if math.isfinite(number) else float(default)
    except (TypeError, ValueError):
        return float(default)


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_design_rule_graph(data_dir: Path | str = SCRIPT_DIR) -> DesignRuleGraph:
    """Load the parsed HW_V2.4 design data into one canonical structure."""
    data_dir = Path(data_dir)
    component_features = read_json(data_dir / "components_features.json", default={}) or {}
    netlist_graph = read_json(data_dir / "netlist_graph.json", default={}) or {}
    geometry_summary = read_json(GEOMETRY_ROOT / "HW_V2.4_geometry_summary.json", default={}) or {}
    rule_summary = read_json(RULE_ROOT / "HW_V2.4_summary.json", default={}) or {}
    canvas_meta = read_json(data_dir / "canvas_mask.json", default={}) or {}

    component_rows = read_csv_rows(GEOMETRY_ROOT / "components.csv")
    pad_rows = read_csv_rows(GEOMETRY_ROOT / "pads.csv")
    component_by_refdes = {row.get("refdes", ""): row for row in component_rows if row.get("refdes")}

    components: dict[str, dict] = {}
    component_names = sorted(set(component_features) | set(component_by_refdes))
    for refdes in component_names:
        feature = dict(component_features.get(refdes, {}) or {})
        geom = dict((geometry_summary.get("component_lookup", {}) or {}).get(refdes, {}) or {})
        row = dict(component_by_refdes.get(refdes, {}) or {})
        footprint = str(feature.get("footprint") or geom.get("pattern") or row.get("pattern") or "")
        value = str(feature.get("value") or "")
        comp_type = detect_component_type(refdes, footprint=footprint, value=value)
        components[refdes] = {
            "refdes": refdes,
            "footprint": footprint,
            "value": value,
            "type": comp_type,
            "bom": feature,
            "geometry": geom,
            "placed_origin_mm": {
                "x": to_float(row.get("x_mm")),
                "y": to_float(row.get("y_mm")),
            },
            "rotation_deg": to_float(row.get("rotation_deg")),
            "pad_count": int(to_float(geom.get("pad_count"), 0.0)),
            "pad_density": to_float(geom.get("pad_density")),
            "min_pad_pitch_mm": to_float(geom.get("min_pad_pitch_mm")),
        }

    pads_by_net: dict[str, list[PinRecord]] = {}
    pads_by_component: dict[str, list[PinRecord]] = {}
    for row in pad_rows:
        refdes = str(row.get("refdes", "") or "")
        net_name = str(row.get("net_name", "") or "").strip()
        if not refdes or not net_name:
            continue
        comp_row = component_by_refdes.get(refdes)
        if not comp_row:
            continue
        comp_x_mil = to_float(comp_row.get("x_mil"))
        comp_y_mil = to_float(comp_row.get("y_mil"))
        pad_x_mil = to_float(row.get("x_mil"))
        pad_y_mil = to_float(row.get("y_mil"))
        pin = PinRecord(
            refdes=refdes,
            pad_name=str(row.get("name", "") or ""),
            net_name=net_name,
            layer=str(row.get("layer", "") or ""),
            local_dx_mm=(pad_x_mil - comp_x_mil) * MIL_TO_MM,
            local_dy_mm=(pad_y_mil - comp_y_mil) * MIL_TO_MM,
            source_x_mm=pad_x_mil * MIL_TO_MM,
            source_y_mm=pad_y_mil * MIL_TO_MM,
        )
        pads_by_net.setdefault(net_name, []).append(pin)
        pads_by_component.setdefault(refdes, []).append(pin)

    return DesignRuleGraph(
        schema_version="design_rule_graph_v1",
        board_id="wandai_hw_v2p4",
        source_files={
            "components_features": str(data_dir / "components_features.json"),
            "netlist_graph": str(data_dir / "netlist_graph.json"),
            "canvas_mask": str(data_dir / "canvas_mask.npy"),
            "geometry_summary": str(GEOMETRY_ROOT / "HW_V2.4_geometry_summary.json"),
            "routing_rules": str(RULE_ROOT / "HW_V2.4_summary.json"),
            "components_csv": str(GEOMETRY_ROOT / "components.csv"),
            "pads_csv": str(GEOMETRY_ROOT / "pads.csv"),
        },
        board={
            "canvas": canvas_meta,
            "outline": geometry_summary.get("board_outline", {}),
            "layers": geometry_summary.get("layers", []),
            "keepouts_global": geometry_summary.get("keepouts_global", []),
        },
        rules=rule_summary.get("derived_routing_baseline", {}) or {},
        components=components,
        nets=netlist_graph.get("nets", {}) or {},
        pads_by_net=pads_by_net,
        pads_by_component=pads_by_component,
        component_order=component_names,
    )


def _positive_rule_values(rule_rows: list[dict], *field_names: str) -> list[float]:
    values = []
    for row in rule_rows or []:
        for field_name in field_names:
            value = row.get(field_name)
            if isinstance(value, dict):
                value = value.get("value")
            value = to_float(value)
            if value > 0.0:
                values.append(float(value))
    return values


def rule_clearance_mm(graph: DesignRuleGraph) -> float:
    """Return the conservative component/routing clearance used for placement footprints."""
    rules = graph.rules or {}
    clearance_values = _positive_rule_values(rules.get("clearance_rules", []), "gap", "generic_clearance")
    component_values = _positive_rule_values(rules.get("component_clearance", []), "gap", "vertical_gap")
    fallback_mil = 3.1
    clearance_mil = min(clearance_values) if clearance_values else fallback_mil
    component_mil = min(component_values) if component_values else clearance_mil
    return 0.0254 * max(float(clearance_mil), float(component_mil))


def component_footprint_bbox(graph: DesignRuleGraph, refdes: str, include_clearance: bool = True) -> dict:
    """Return one physical footprint bbox for RL, visualization, and GNN dataset generation."""
    component = graph.components.get(refdes, {}) or {}
    geometry = component.get("geometry", {}) or {}
    bom = component.get("bom", {}) or {}

    base_w_mm = to_float(bom.get("width_mm") or component.get("width_mm"))
    base_h_mm = to_float(bom.get("length_mm") or component.get("length_mm"))
    body_w_mm = to_float(geometry.get("body_bbox_w_mm"))
    body_h_mm = to_float(geometry.get("body_bbox_h_mm"))
    copper_w_mm = to_float(geometry.get("copper_bbox_w_mm"))
    copper_h_mm = to_float(geometry.get("copper_bbox_h_mm"))
    pad_w_mm = to_float(geometry.get("pad_bbox_w_mm"))
    pad_h_mm = to_float(geometry.get("pad_bbox_h_mm"))
    intrinsic_w_mm = to_float(geometry.get("intrinsic_bbox_w_mm"))
    intrinsic_h_mm = to_float(geometry.get("intrinsic_bbox_h_mm"))
    keepout_w_mm = to_float(geometry.get("keepout_bbox_w_mm"))
    keepout_h_mm = to_float(geometry.get("keepout_bbox_h_mm"))

    physical_w_mm = max(base_w_mm, body_w_mm, copper_w_mm, pad_w_mm, intrinsic_w_mm)
    physical_h_mm = max(base_h_mm, body_h_mm, copper_h_mm, pad_h_mm, intrinsic_h_mm)
    clearance_mm = rule_clearance_mm(graph) if include_clearance else 0.0
    footprint_w_mm = max(physical_w_mm + 2.0 * clearance_mm, keepout_w_mm)
    footprint_h_mm = max(physical_h_mm + 2.0 * clearance_mm, keepout_h_mm)

    return {
        "refdes": refdes,
        "footprint_source": "geometry_summary_body_copper_pad_keepout_clearance",
        "body_w_mm": float(body_w_mm),
        "body_h_mm": float(body_h_mm),
        "copper_w_mm": float(copper_w_mm),
        "copper_h_mm": float(copper_h_mm),
        "pad_w_mm": float(pad_w_mm),
        "pad_h_mm": float(pad_h_mm),
        "keepout_w_mm": float(keepout_w_mm),
        "keepout_h_mm": float(keepout_h_mm),
        "physical_w_mm": float(physical_w_mm),
        "physical_h_mm": float(physical_h_mm),
        "clearance_mm": float(clearance_mm),
        "footprint_w_mm": float(footprint_w_mm),
        "footprint_h_mm": float(footprint_h_mm),
        "geometry_found": bool(geometry),
    }


def component_footprint_table(graph: DesignRuleGraph, include_clearance: bool = True) -> dict[str, dict]:
    return {
        refdes: component_footprint_bbox(graph, refdes, include_clearance=include_clearance)
        for refdes in graph.component_order
    }


def component_center_mm(component: dict) -> tuple[float, float] | None:
    """Return the current component center from a layout_v1 component row."""
    if component.get("center_x_mm") not in ("", None) and component.get("center_y_mm") not in ("", None):
        return to_float(component.get("center_x_mm")), to_float(component.get("center_y_mm"))
    x = to_float(component.get("x_mm"))
    y = to_float(component.get("y_mm"))
    w = to_float(component.get("w_mm"), to_float(component.get("width_mm")))
    h = to_float(component.get("h_mm"), to_float(component.get("length_mm")))
    if w <= 0.0 and h <= 0.0 and component.get("x_mm") in ("", None):
        return None
    return x + w / 2.0, y + h / 2.0


def component_anchor_mm(component: dict) -> tuple[float, float] | None:
    """Return the legacy component anchor used by the current environment HPWL."""
    if component.get("x_mm") in ("", None) or component.get("y_mm") in ("", None):
        return component_center_mm(component)
    return to_float(component.get("x_mm")), to_float(component.get("y_mm"))


def layout_component_centers(layout: dict) -> dict[str, tuple[float, float]]:
    centers = {}
    for component in layout.get("components", []) or []:
        refdes = str(component.get("refdes", "") or "")
        center = component_center_mm(component)
        if refdes and center is not None:
            centers[refdes] = center
    return centers


def compute_component_anchor_hpwl(layout: dict, graph: DesignRuleGraph | None = None) -> dict:
    """Recompute the legacy component-anchor HPWL for a layout_v1 record."""
    graph = graph or load_design_rule_graph()
    anchors = {}
    for component in layout.get("components", []) or []:
        refdes = str(component.get("refdes", "") or "")
        anchor = component_anchor_mm(component)
        if refdes and anchor is not None:
            anchors[refdes] = anchor

    total = 0.0
    net_count = 0
    for pins in graph.nets.values():
        coords = []
        seen = set()
        for pin in pins:
            refdes = str(pin.get("component", "") or "")
            if not refdes or refdes in seen or refdes not in anchors:
                continue
            seen.add(refdes)
            coords.append(anchors[refdes])
        if len(coords) < 2:
            continue
        xs = [coord[0] for coord in coords]
        ys = [coord[1] for coord in coords]
        total += (max(xs) - min(xs)) + (max(ys) - min(ys))
        net_count += 1
    return {"component_anchor_hpwl_mm": float(total), "net_count": net_count}


def compute_pin_aware_hpwl(layout: dict, graph: DesignRuleGraph | None = None, fanout_cap: int = 0) -> dict:
    """Compute HPWL from real pad offsets rather than component anchors."""
    graph = graph or load_design_rule_graph()
    centers = layout_component_centers(layout)
    total = 0.0
    weighted_total = 0.0
    net_rows = []
    pin_count = 0

    for net_name, pins in graph.pads_by_net.items():
        coords = []
        components_seen = set()
        for pin in pins:
            center = centers.get(pin.refdes)
            if center is None:
                continue
            coords.append((center[0] + pin.local_dx_mm, center[1] + pin.local_dy_mm))
            components_seen.add(pin.refdes)
        if len(coords) < 2 or len(components_seen) < 2:
            continue
        xs = [coord[0] for coord in coords]
        ys = [coord[1] for coord in coords]
        hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
        fanout = len(components_seen)
        weight = 1.0
        if fanout_cap and fanout > fanout_cap:
            weight = float(fanout_cap) / float(fanout)
        total += hpwl
        weighted_total += hpwl * weight
        pin_count += len(coords)
        net_rows.append(
            {
                "net_name": net_name,
                "pin_count": len(coords),
                "component_count": fanout,
                "pin_hpwl_mm": float(hpwl),
                "weight": float(weight),
                "weighted_pin_hpwl_mm": float(hpwl * weight),
            }
        )

    net_rows.sort(key=lambda row: row["pin_hpwl_mm"], reverse=True)
    return {
        "pin_hpwl_mm": float(total),
        "weighted_pin_hpwl_mm": float(weighted_total),
        "net_count": len(net_rows),
        "pin_count": pin_count,
        "fanout_cap": int(fanout_cap or 0),
        "top_nets": net_rows[:20],
        "net_rows": net_rows,
    }


def graph_summary(graph: DesignRuleGraph) -> dict:
    """Return compact coverage counts for the unified design database."""
    board_size = (graph.board.get("canvas") or {}).get("board_size_mm") or []
    return {
        "schema_version": graph.schema_version,
        "board_id": graph.board_id,
        "created_at": utc_now(),
        "component_count": len(graph.components),
        "netlist_net_count": len(graph.nets),
        "pad_net_count": len(graph.pads_by_net),
        "pin_count": sum(len(pins) for pins in graph.pads_by_net.values()),
        "component_with_pads_count": len(graph.pads_by_component),
        "board_size_mm": board_size,
        "routing_layer_count": len(graph.rules.get("allowed_routing_layers", []) or []),
        "width_rule_count": len(graph.rules.get("width_rules", []) or []),
        "clearance_rule_count": len(graph.rules.get("clearance_rules", []) or []),
        "via_rule_count": len(graph.rules.get("via_rules", []) or []),
    }


def load_layouts_jsonl(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate the unified design DB and pin-aware HPWL on layout records.")
    p.add_argument("--layout-jsonl", default="", help="Optional layout_v1 JSONL file to score.")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--fanout-cap", type=int, default=0, help="Optional high-fanout net cap for weighted HPWL diagnostics.")
    p.add_argument("--out-dir", default=str(ANALYSIS_ROOT / "design_rule_graph_pin_hpwl"))
    return p


def main() -> None:
    args = make_parser().parse_args()
    graph = load_design_rule_graph()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = graph_summary(graph)
    layout_rows = []
    if args.layout_jsonl:
        layouts = load_layouts_jsonl(Path(args.layout_jsonl), limit=args.limit)
        for layout in layouts:
            legacy = compute_component_anchor_hpwl(layout, graph)
            pin = compute_pin_aware_hpwl(layout, graph, fanout_cap=args.fanout_cap)
            layout_rows.append(
                {
                    "layout_id": layout.get("layout_id", ""),
                    "source_type": layout.get("source_type", ""),
                    "source_run": layout.get("source_run", ""),
                    "record_hpwl_mm": layout.get("hpwl_mm", ""),
                    "component_anchor_hpwl_mm": f"{legacy['component_anchor_hpwl_mm']:.6f}",
                    "pin_hpwl_mm": f"{pin['pin_hpwl_mm']:.6f}",
                    "weighted_pin_hpwl_mm": f"{pin['weighted_pin_hpwl_mm']:.6f}",
                    "pin_net_count": pin["net_count"],
                    "pin_count": pin["pin_count"],
                    "fanout_cap": args.fanout_cap,
                }
            )
        summary["layout_jsonl"] = str(Path(args.layout_jsonl).resolve())
        summary["layout_count"] = len(layout_rows)

    write_json(out_dir / "design_rule_graph_summary.json", summary)
    if layout_rows:
        write_csv(
            out_dir / "pin_hpwl_layout_scores.csv",
            [
                "layout_id",
                "source_type",
                "source_run",
                "record_hpwl_mm",
                "component_anchor_hpwl_mm",
                "pin_hpwl_mm",
                "weighted_pin_hpwl_mm",
                "pin_net_count",
                "pin_count",
                "fanout_cap",
            ],
            layout_rows,
        )
    print(f"Design DB: {summary['component_count']} components, {summary['pin_count']} named pins, {summary['pad_net_count']} pad nets")
    if layout_rows:
        print(f"Scored {len(layout_rows)} layouts -> {out_dir / 'pin_hpwl_layout_scores.csv'}")
    print(f"Wrote summary -> {out_dir / 'design_rule_graph_summary.json'}")


if __name__ == "__main__":
    main()
