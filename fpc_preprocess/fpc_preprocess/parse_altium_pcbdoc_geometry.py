"""Parse a text-exported Altium PCBDoc into rule-aware geometry summaries.

This helper extracts placed-board geometry that is already embedded in the
current HW_V2.4 board document:
  - component instances and footprint names;
  - pad/via sizes and positions;
  - local footprint body/copper/pad envelopes;
  - component-associated and global keepout regions;
  - layer and net tables.

The main output is a machine-readable JSON summary keyed by reference
designator and by footprint pattern so the routability proxy can reuse real
pad/body dimensions instead of only coarse width/height placeholders.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from stress_pipeline_common import ensure_dir, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_PCBDOC = REPO_ROOT / "hwrul" / "HW_V2.4.pcbdoc"
DEFAULT_PCBLIB = REPO_ROOT / "hwrul" / "HW_V2.4.PcbLib"
DEFAULT_RULE_SUMMARY = (
    SCRIPT_DIR
    / "stress_pipeline_v3_reliability"
    / "analysis"
    / "hw_v24_routing_rules"
    / "HW_V2.4_summary.json"
)
DEFAULT_OUT_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability" / "analysis" / "hw_v24_pcb_geometry"

UNIT_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(mil|mm)?\s*$", re.IGNORECASE)
LAYER_NAME_RE = re.compile(r"^LAYER(\d+)NAME$")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Parse HW_V2.4 PCBDoc geometry into machine-readable summaries.")
    p.add_argument("--pcbdoc", default=str(DEFAULT_PCBDOC), help="Path to the Altium PCBDoc text export.")
    p.add_argument("--pcblib", default=str(DEFAULT_PCBLIB), help="Path to the companion PcbLib for bookkeeping.")
    p.add_argument(
        "--rule-summary",
        default=str(DEFAULT_RULE_SUMMARY),
        help="Optional parsed routing-rule summary JSON from parse_altium_rul_rules.py.",
    )
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Output directory.")
    return p


def parse_scalar(raw):
    """Parse numeric/unit-bearing tokens while leaving other strings intact."""
    if raw in (None, ""):
        return None
    text = str(raw).replace("\ufffd", "").strip()
    if not text:
        return None
    if text in {"TRUE", "FALSE"}:
        return text == "TRUE"
    match = UNIT_RE.match(text)
    if match:
        return float(match.group(1))
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


def parse_record_line(line: str) -> dict:
    """Parse one PCBDoc record line into a key/value dictionary."""
    line = line.strip()
    if not line:
        return {}
    if line.endswith("?"):
        line = line[:-1]
    fields: dict[str, str] = {}
    for token in line.split("|"):
        if not token or "=" not in token:
            continue
        key, value = token.split("=", 1)
        fields[key.strip()] = value.replace("\ufffd", "").strip()
    return fields


def field_float(record: dict, key: str, default: float | None = None) -> float | None:
    value = parse_scalar(record.get(key))
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return default


def field_bool(record: dict, key: str, default: bool = False) -> bool:
    value = parse_scalar(record.get(key))
    if isinstance(value, bool):
        return value
    return default


def field_int(record: dict, key: str, default: int = -1) -> int:
    value = parse_scalar(record.get(key))
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    return int(default)


def mil_to_mm(value_mil: float | None) -> float | None:
    if value_mil is None:
        return None
    return float(value_mil) * 0.0254


def bbox_width(bbox) -> float:
    if bbox is None:
        return 0.0
    return max(0.0, float(bbox[2]) - float(bbox[0]))


def bbox_height(bbox) -> float:
    if bbox is None:
        return 0.0
    return max(0.0, float(bbox[3]) - float(bbox[1]))


def bbox_area(bbox) -> float:
    return bbox_width(bbox) * bbox_height(bbox)


def bbox_to_row(prefix: str, bbox) -> dict:
    if bbox is None:
        return {
            f"{prefix}_x_min_mil": "",
            f"{prefix}_y_min_mil": "",
            f"{prefix}_x_max_mil": "",
            f"{prefix}_y_max_mil": "",
            f"{prefix}_w_mil": "",
            f"{prefix}_h_mil": "",
            f"{prefix}_w_mm": "",
            f"{prefix}_h_mm": "",
        }
    return {
        f"{prefix}_x_min_mil": f"{bbox[0]:.6f}",
        f"{prefix}_y_min_mil": f"{bbox[1]:.6f}",
        f"{prefix}_x_max_mil": f"{bbox[2]:.6f}",
        f"{prefix}_y_max_mil": f"{bbox[3]:.6f}",
        f"{prefix}_w_mil": f"{bbox_width(bbox):.6f}",
        f"{prefix}_h_mil": f"{bbox_height(bbox):.6f}",
        f"{prefix}_w_mm": f"{mil_to_mm(bbox_width(bbox)):.6f}",
        f"{prefix}_h_mm": f"{mil_to_mm(bbox_height(bbox)):.6f}",
    }


def union_bbox(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (
        min(float(a[0]), float(b[0])),
        min(float(a[1]), float(b[1])),
        max(float(a[2]), float(b[2])),
        max(float(a[3]), float(b[3])),
    )


def bbox_from_points(points: list[tuple[float, float]]):
    if not points:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return (min(xs), min(ys), max(xs), max(ys))


def bbox_corners(bbox) -> list[tuple[float, float]]:
    if bbox is None:
        return []
    return [
        (float(bbox[0]), float(bbox[1])),
        (float(bbox[0]), float(bbox[3])),
        (float(bbox[2]), float(bbox[1])),
        (float(bbox[2]), float(bbox[3])),
    ]


def rotate_point(x: float, y: float, angle_deg: float) -> tuple[float, float]:
    theta = math.radians(float(angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    return x * cos_t - y * sin_t, x * sin_t + y * cos_t


def global_bbox_to_local(bbox, origin_x: float, origin_y: float, rotation_deg: float):
    if bbox is None:
        return None
    local_points = []
    for x, y in bbox_corners(bbox):
        dx = float(x) - float(origin_x)
        dy = float(y) - float(origin_y)
        lx, ly = rotate_point(dx, dy, -float(rotation_deg))
        local_points.append((lx, ly))
    return bbox_from_points(local_points)


def classify_layer(layer_name: str) -> str:
    upper = str(layer_name or "").upper()
    if not upper:
        return "other"
    if upper == "KEEPOUT" or "KEEP" in upper:
        return "keepout"
    if upper in {"TOP", "BOTTOM", "MULTILAYER"} or upper.startswith("INNER") or upper.startswith("MID"):
        return "copper"
    if "MECHANICAL" in upper:
        return "mechanical"
    if "OVERLAY" in upper or "SILK" in upper:
        return "overlay"
    if "PASTE" in upper:
        return "paste"
    if "SOLDER" in upper:
        return "soldermask"
    if "BOARD OUTLINE" in upper:
        return "board_outline"
    return "other"


def parse_vertex_points(record: dict) -> list[tuple[float, float]]:
    indexes: list[int] = []
    for key in record:
        if key.startswith("VX"):
            try:
                indexes.append(int(key[2:]))
            except ValueError:
                continue
    if not indexes:
        return []
    points = []
    for idx in sorted(set(indexes)):
        x = field_float(record, f"VX{idx}")
        y = field_float(record, f"VY{idx}")
        if x is None or y is None:
            continue
        points.append((float(x), float(y)))
    return points


def record_bbox(record: dict):
    record_type = str(record.get("RECORD", ""))
    if record_type == "Pad":
        x = field_float(record, "X")
        y = field_float(record, "Y")
        w = field_float(record, "XSIZE")
        h = field_float(record, "YSIZE", w)
        if x is None or y is None or w is None or h is None:
            return None
        return (x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0)

    if record_type == "Via":
        x = field_float(record, "X")
        y = field_float(record, "Y")
        d = field_float(record, "DIAMETER", field_float(record, "TOPLAYERSIZE"))
        if x is None or y is None or d is None:
            return None
        return (x - d / 2.0, y - d / 2.0, x + d / 2.0, y + d / 2.0)

    if record_type == "Track":
        x1 = field_float(record, "X1")
        y1 = field_float(record, "Y1")
        x2 = field_float(record, "X2")
        y2 = field_float(record, "Y2")
        width = field_float(record, "WIDTH", 0.0) or 0.0
        if None in {x1, y1, x2, y2}:
            return None
        pad = width / 2.0
        return (
            min(x1, x2) - pad,
            min(y1, y2) - pad,
            max(x1, x2) + pad,
            max(y1, y2) + pad,
        )

    if record_type == "Arc":
        x = field_float(record, "LOCATION.X")
        y = field_float(record, "LOCATION.Y")
        radius = field_float(record, "RADIUS", field_float(record, "SECONDARYRADIUS"))
        width = field_float(record, "WIDTH", 0.0) or 0.0
        if x is None or y is None or radius is None:
            return None
        pad = width / 2.0
        return (x - radius - pad, y - radius - pad, x + radius + pad, y + radius + pad)

    if record_type in {"Region", "Polygon", "Board"}:
        bbox = bbox_from_points(parse_vertex_points(record))
        if bbox is None:
            return None
        arc_indexes: list[int] = []
        for key in record:
            if key.startswith("KIND"):
                try:
                    arc_indexes.append(int(key[4:]))
                except ValueError:
                    continue
        for idx in sorted(set(arc_indexes)):
            if int(field_float(record, f"KIND{idx}", 0.0) or 0.0) != 1:
                continue
            cx = field_float(record, f"CX{idx}")
            cy = field_float(record, f"CY{idx}")
            radius = field_float(record, f"R{idx}")
            if cx is None or cy is None or radius in (None, 0.0):
                continue
            bbox = union_bbox(bbox, (cx - radius, cy - radius, cx + radius, cy + radius))
        return bbox

    return None


def build_component_metric_rows(
    components: dict[int, dict],
    associated_records: dict[int, list[dict]],
    net_name_by_id: dict[int, str],
) -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    rows: list[dict] = []
    component_lookup: dict[str, dict] = {}
    pattern_accumulator: dict[str, list[dict]] = defaultdict(list)

    for component_id, component in sorted(components.items()):
        origin_x = float(component["x_mil"])
        origin_y = float(component["y_mil"])
        rotation = float(component["rotation_deg"])

        overall_bbox = None
        body_bbox = None
        copper_bbox = None
        pad_bbox = None
        overlay_bbox = None
        paste_bbox = None
        keepout_bbox = None
        pad_centers: list[tuple[float, float]] = []
        pad_count = 0
        pad_area_sq_mil = 0.0
        pad_net_ids: set[int] = set()
        keepout_count = 0
        multilayer_pad_count = 0

        for record in associated_records.get(component_id, []):
            bbox = record_bbox(record)
            if bbox is None:
                continue
            local_bbox = global_bbox_to_local(bbox, origin_x, origin_y, rotation)
            layer_name = str(record.get("LAYER", ""))
            layer_kind = classify_layer(layer_name)
            record_type = str(record.get("RECORD", ""))
            is_keepout = field_bool(record, "KEEPOUT", default=False) or layer_kind == "keepout"

            if local_bbox is not None:
                overall_bbox = union_bbox(overall_bbox, local_bbox)

            if record_type == "Pad":
                pad_count += 1
                x = field_float(record, "X")
                y = field_float(record, "Y")
                if x is not None and y is not None:
                    dx = float(x) - origin_x
                    dy = float(y) - origin_y
                    lx, ly = rotate_point(dx, dy, -rotation)
                    pad_centers.append((lx, ly))
                xsize = field_float(record, "XSIZE", 0.0) or 0.0
                ysize = field_float(record, "YSIZE", xsize) or xsize
                pad_area_sq_mil += float(xsize) * float(ysize)
                net_id = field_int(record, "NET", -1)
                if net_id >= 0:
                    pad_net_ids.add(net_id)
                if str(record.get("LAYER", "")).upper() == "MULTILAYER":
                    multilayer_pad_count += 1
                pad_bbox = union_bbox(pad_bbox, local_bbox)
                copper_bbox = union_bbox(copper_bbox, local_bbox)
                continue

            if is_keepout:
                keepout_bbox = union_bbox(keepout_bbox, local_bbox)
                keepout_count += 1

            if layer_kind == "mechanical":
                body_bbox = union_bbox(body_bbox, local_bbox)
            elif layer_kind == "copper":
                copper_bbox = union_bbox(copper_bbox, local_bbox)
            elif layer_kind == "overlay":
                overlay_bbox = union_bbox(overlay_bbox, local_bbox)
            elif layer_kind == "paste":
                paste_bbox = union_bbox(paste_bbox, local_bbox)

        intrinsic_bbox = body_bbox or copper_bbox or pad_bbox or overall_bbox
        local_pad_pitches = []
        for i in range(len(pad_centers)):
            for j in range(i + 1, len(pad_centers)):
                dx = pad_centers[i][0] - pad_centers[j][0]
                dy = pad_centers[i][1] - pad_centers[j][1]
                dist = math.hypot(dx, dy)
                if dist > 1e-6:
                    local_pad_pitches.append(dist)
        min_pad_pitch_mil = min(local_pad_pitches) if local_pad_pitches else 0.0
        intrinsic_area = bbox_area(intrinsic_bbox)
        pad_density = pad_area_sq_mil / max(intrinsic_area, 1e-6)

        row = {
            "component_id": component_id,
            "refdes": component["refdes"],
            "pattern": component["pattern"],
            "layer": component["layer"],
            "rotation_deg": f"{rotation:.4f}",
            "pad_count": pad_count,
            "multilayer_pad_count": multilayer_pad_count,
            "unique_pad_net_count": len(pad_net_ids),
            "pad_area_sq_mil": f"{pad_area_sq_mil:.6f}",
            "pad_density": f"{pad_density:.6f}",
            "min_pad_pitch_mil": f"{min_pad_pitch_mil:.6f}",
            "min_pad_pitch_mm": f"{mil_to_mm(min_pad_pitch_mil):.6f}",
            "keepout_count": keepout_count,
        }
        row.update(bbox_to_row("body_bbox", body_bbox))
        row.update(bbox_to_row("copper_bbox", copper_bbox))
        row.update(bbox_to_row("pad_bbox", pad_bbox))
        row.update(bbox_to_row("overlay_bbox", overlay_bbox))
        row.update(bbox_to_row("paste_bbox", paste_bbox))
        row.update(bbox_to_row("keepout_bbox", keepout_bbox))
        row.update(bbox_to_row("intrinsic_bbox", intrinsic_bbox))
        rows.append(row)

        lookup_entry = {
            "component_id": component_id,
            "refdes": component["refdes"],
            "pattern": component["pattern"],
            "layer": component["layer"],
            "rotation_deg": rotation,
            "pad_count": pad_count,
            "multilayer_pad_count": multilayer_pad_count,
            "unique_pad_net_count": len(pad_net_ids),
            "pad_area_sq_mil": pad_area_sq_mil,
            "pad_density": pad_density,
            "min_pad_pitch_mil": min_pad_pitch_mil,
            "min_pad_pitch_mm": mil_to_mm(min_pad_pitch_mil),
            "keepout_count": keepout_count,
            "body_bbox_w_mil": bbox_width(body_bbox),
            "body_bbox_h_mil": bbox_height(body_bbox),
            "body_bbox_w_mm": mil_to_mm(bbox_width(body_bbox)),
            "body_bbox_h_mm": mil_to_mm(bbox_height(body_bbox)),
            "copper_bbox_w_mil": bbox_width(copper_bbox),
            "copper_bbox_h_mil": bbox_height(copper_bbox),
            "copper_bbox_w_mm": mil_to_mm(bbox_width(copper_bbox)),
            "copper_bbox_h_mm": mil_to_mm(bbox_height(copper_bbox)),
            "pad_bbox_w_mil": bbox_width(pad_bbox),
            "pad_bbox_h_mil": bbox_height(pad_bbox),
            "pad_bbox_w_mm": mil_to_mm(bbox_width(pad_bbox)),
            "pad_bbox_h_mm": mil_to_mm(bbox_height(pad_bbox)),
            "keepout_bbox_w_mil": bbox_width(keepout_bbox),
            "keepout_bbox_h_mil": bbox_height(keepout_bbox),
            "keepout_bbox_w_mm": mil_to_mm(bbox_width(keepout_bbox)),
            "keepout_bbox_h_mm": mil_to_mm(bbox_height(keepout_bbox)),
            "intrinsic_bbox_w_mil": bbox_width(intrinsic_bbox),
            "intrinsic_bbox_h_mil": bbox_height(intrinsic_bbox),
            "intrinsic_bbox_w_mm": mil_to_mm(bbox_width(intrinsic_bbox)),
            "intrinsic_bbox_h_mm": mil_to_mm(bbox_height(intrinsic_bbox)),
            "pad_net_names": [net_name_by_id.get(net_id, str(net_id)) for net_id in sorted(pad_net_ids)],
        }
        component_lookup[component["refdes"]] = lookup_entry
        pattern_accumulator[component["pattern"]].append(lookup_entry)

    pattern_lookup: dict[str, dict] = {}
    numeric_fields = [
        "pad_count",
        "multilayer_pad_count",
        "unique_pad_net_count",
        "pad_area_sq_mil",
        "pad_density",
        "min_pad_pitch_mil",
        "min_pad_pitch_mm",
        "keepout_count",
        "body_bbox_w_mil",
        "body_bbox_h_mil",
        "body_bbox_w_mm",
        "body_bbox_h_mm",
        "copper_bbox_w_mil",
        "copper_bbox_h_mil",
        "copper_bbox_w_mm",
        "copper_bbox_h_mm",
        "pad_bbox_w_mil",
        "pad_bbox_h_mil",
        "pad_bbox_w_mm",
        "pad_bbox_h_mm",
        "keepout_bbox_w_mil",
        "keepout_bbox_h_mil",
        "keepout_bbox_w_mm",
        "keepout_bbox_h_mm",
        "intrinsic_bbox_w_mil",
        "intrinsic_bbox_h_mil",
        "intrinsic_bbox_w_mm",
        "intrinsic_bbox_h_mm",
    ]
    for pattern, items in sorted(pattern_accumulator.items()):
        aggregated = {
            "pattern": pattern,
            "instance_count": len(items),
            "refdes_examples": [item["refdes"] for item in items[:5]],
        }
        for field in numeric_fields:
            values = [float(item.get(field, 0.0) or 0.0) for item in items]
            aggregated[field] = statistics.median(values) if values else 0.0
        pattern_lookup[pattern] = aggregated

    return rows, component_lookup, pattern_lookup


def main() -> None:
    args = make_parser().parse_args()
    pcbdoc_path = Path(args.pcbdoc)
    pcblib_path = Path(args.pcblib)
    rule_summary_path = Path(args.rule_summary)
    out_root = ensure_dir(args.out_root)

    lines = pcbdoc_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    records = [parse_record_line(line) for line in lines if line.strip()]

    board_records: list[dict] = []
    net_rows: list[dict] = []
    components: dict[int, dict] = {}
    associated_records: dict[int, list[dict]] = defaultdict(list)
    pad_rows: list[dict] = []
    via_rows: list[dict] = []
    keepout_rows: list[dict] = []
    layer_name_rows: list[dict] = []
    layer_names: dict[str, str] = {}

    for record in records:
        record_type = str(record.get("RECORD", ""))
        if record_type == "Board":
            board_records.append(record)
            for key, value in record.items():
                match = LAYER_NAME_RE.match(key)
                if not match:
                    continue
                layer_id = match.group(1)
                layer_names[layer_id] = value
            continue
        if record_type == "Net":
            net_rows.append(
                {
                    "net_id": field_int(record, "ID", -1),
                    "net_name": str(record.get("NAME", "")),
                }
            )
            continue
        if record_type == "Component":
            component_id = field_int(record, "ID", -1)
            components[component_id] = {
                "component_id": component_id,
                "refdes": str(record.get("SOURCEDESIGNATOR", "")),
                "pattern": str(record.get("PATTERN", "")),
                "layer": str(record.get("LAYER", "")),
                "x_mil": float(field_float(record, "X", 0.0) or 0.0),
                "y_mil": float(field_float(record, "Y", 0.0) or 0.0),
                "rotation_deg": float(field_float(record, "ROTATION", 0.0) or 0.0),
                "locked": field_bool(record, "LOCKED", default=False),
                "source_unique_id": str(record.get("SOURCEUNIQUEID", "")),
            }
            continue

    net_name_by_id = {row["net_id"]: row["net_name"] for row in net_rows}

    global_keepout_count = 0
    for record in records:
        record_type = str(record.get("RECORD", ""))
        if record_type in {"Board", "Net", "Component"}:
            continue
        component_id = field_int(record, "COMPONENT", -1)
        layer_name = str(record.get("LAYER", ""))
        bbox = record_bbox(record)
        is_keepout = field_bool(record, "KEEPOUT", default=False) or classify_layer(layer_name) == "keepout"

        if component_id >= 0:
            associated_records[component_id].append(record)

        if record_type == "Pad":
            net_id = field_int(record, "NET", -1)
            pad_rows.append(
                {
                    "component_id": component_id,
                    "refdes": components.get(component_id, {}).get("refdes", ""),
                    "pattern": components.get(component_id, {}).get("pattern", ""),
                    "net_id": net_id,
                    "net_name": net_name_by_id.get(net_id, ""),
                    "layer": layer_name,
                    "name": str(record.get("NAME", "")),
                    "shape": str(record.get("SHAPE", "")),
                    "rotation_deg": f"{float(field_float(record, 'ROTATION', 0.0) or 0.0):.4f}",
                    "x_mil": f"{float(field_float(record, 'X', 0.0) or 0.0):.6f}",
                    "y_mil": f"{float(field_float(record, 'Y', 0.0) or 0.0):.6f}",
                    "xsize_mil": f"{float(field_float(record, 'XSIZE', 0.0) or 0.0):.6f}",
                    "ysize_mil": f"{float(field_float(record, 'YSIZE', field_float(record, 'XSIZE', 0.0)) or 0.0):.6f}",
                    "soldermask_expansion_top_mil": f"{float(field_float(record, 'CSE', 0.0) or 0.0):.6f}",
                    "soldermask_expansion_bottom_mil": f"{float(field_float(record, 'CSB', 0.0) or 0.0):.6f}",
                }
            )
            continue

        if record_type == "Via":
            net_id = field_int(record, "NET", -1)
            via_rows.append(
                {
                    "net_id": net_id,
                    "net_name": net_name_by_id.get(net_id, ""),
                    "layer": layer_name,
                    "start_layer": str(record.get("STARTLAYER", "")),
                    "end_layer": str(record.get("ENDLAYER", "")),
                    "x_mil": f"{float(field_float(record, 'X', 0.0) or 0.0):.6f}",
                    "y_mil": f"{float(field_float(record, 'Y', 0.0) or 0.0):.6f}",
                    "diameter_mil": f"{float(field_float(record, 'DIAMETER', 0.0) or 0.0):.6f}",
                    "hole_size_mil": f"{float(field_float(record, 'HOLESIZE', 0.0) or 0.0):.6f}",
                }
            )
            continue

        if is_keepout and bbox is not None:
            keepout_row = {
                "record_type": record_type,
                "component_id": component_id if component_id >= 0 else "",
                "refdes": components.get(component_id, {}).get("refdes", ""),
                "layer": layer_name,
                "keepout_restrictions": str(record.get("KEEPOUTRESTRICTIONS", "")),
                "x_min_mil": f"{bbox[0]:.6f}",
                "y_min_mil": f"{bbox[1]:.6f}",
                "x_max_mil": f"{bbox[2]:.6f}",
                "y_max_mil": f"{bbox[3]:.6f}",
                "w_mil": f"{bbox_width(bbox):.6f}",
                "h_mil": f"{bbox_height(bbox):.6f}",
                "w_mm": f"{mil_to_mm(bbox_width(bbox)):.6f}",
                "h_mm": f"{mil_to_mm(bbox_height(bbox)):.6f}",
            }
            keepout_rows.append(keepout_row)
            if component_id < 0:
                global_keepout_count += 1

    component_metric_rows, component_lookup, pattern_lookup = build_component_metric_rows(
        components=components,
        associated_records=associated_records,
        net_name_by_id=net_name_by_id,
    )

    board_outline_bbox = None
    board_outline_vertices = []
    if board_records:
        board_outline_vertices = parse_vertex_points(board_records[0])
        board_outline_bbox = bbox_from_points(board_outline_vertices)

    for layer_id, layer_name in sorted(layer_names.items(), key=lambda item: int(item[0])):
        layer_name_rows.append(
            {
                "layer_id": layer_id,
                "layer_name": layer_name,
                "layer_kind": classify_layer(layer_name),
            }
        )

    component_rows = []
    for component_id, component in sorted(components.items()):
        row = {
            "component_id": component_id,
            "refdes": component["refdes"],
            "pattern": component["pattern"],
            "layer": component["layer"],
            "x_mil": f"{component['x_mil']:.6f}",
            "y_mil": f"{component['y_mil']:.6f}",
            "x_mm": f"{mil_to_mm(component['x_mil']):.6f}",
            "y_mm": f"{mil_to_mm(component['y_mil']):.6f}",
            "rotation_deg": f"{component['rotation_deg']:.4f}",
            "locked": component["locked"],
            "source_unique_id": component["source_unique_id"],
        }
        row.update(
            {
                key: value
                for key, value in next(
                    (
                        item
                        for item in component_metric_rows
                        if int(item["component_id"]) == component_id
                    ),
                    {},
                ).items()
                if key
                not in {
                    "component_id",
                    "refdes",
                    "pattern",
                    "layer",
                    "rotation_deg",
                }
            }
        )
        component_rows.append(row)

    rule_summary = {}
    if rule_summary_path.exists():
        import json

        rule_summary = json.loads(rule_summary_path.read_text(encoding="utf-8"))

    summary = {
        "schema_version": "hw_v24_pcbdoc_geometry_v1",
        "created_at": utc_now(),
        "source_files": {
            "pcbdoc": str(pcbdoc_path),
            "pcblib": str(pcblib_path),
            "pcblib_exists": pcblib_path.exists(),
            "pcblib_note": "PcbLib is a compound-binary file and is not parsed in this first pass.",
            "rule_summary": str(rule_summary_path) if rule_summary_path.exists() else "",
        },
        "board_outline": {
            "vertex_count": len(board_outline_vertices),
            "bbox_mil": {
                "x_min": board_outline_bbox[0] if board_outline_bbox else 0.0,
                "y_min": board_outline_bbox[1] if board_outline_bbox else 0.0,
                "x_max": board_outline_bbox[2] if board_outline_bbox else 0.0,
                "y_max": board_outline_bbox[3] if board_outline_bbox else 0.0,
                "w": bbox_width(board_outline_bbox),
                "h": bbox_height(board_outline_bbox),
            },
            "bbox_mm": {
                "w": mil_to_mm(bbox_width(board_outline_bbox)),
                "h": mil_to_mm(bbox_height(board_outline_bbox)),
            },
            "vertices_mil": [[float(x), float(y)] for x, y in board_outline_vertices],
        },
        "counts": {
            "components": len(components),
            "nets": len(net_rows),
            "pads": len(pad_rows),
            "vias": len(via_rows),
            "keepouts_total": len(keepout_rows),
            "keepouts_global": global_keepout_count,
            "keepouts_component_local": len(keepout_rows) - global_keepout_count,
        },
        "layers": layer_name_rows,
        "nets": net_rows,
        "component_lookup": component_lookup,
        "pattern_lookup": pattern_lookup,
        "keepouts_global": [
            row
            for row in keepout_rows
            if row.get("component_id", "") in {"", None}
        ],
        "rule_context": rule_summary.get("derived_routing_baseline", {}),
    }

    write_csv(
        out_root / "components.csv",
        [
            "component_id",
            "refdes",
            "pattern",
            "layer",
            "x_mil",
            "y_mil",
            "x_mm",
            "y_mm",
            "rotation_deg",
            "locked",
            "source_unique_id",
            "pad_count",
            "multilayer_pad_count",
            "unique_pad_net_count",
            "pad_area_sq_mil",
            "pad_density",
            "min_pad_pitch_mil",
            "min_pad_pitch_mm",
            "keepout_count",
            "body_bbox_x_min_mil",
            "body_bbox_y_min_mil",
            "body_bbox_x_max_mil",
            "body_bbox_y_max_mil",
            "body_bbox_w_mil",
            "body_bbox_h_mil",
            "body_bbox_w_mm",
            "body_bbox_h_mm",
            "copper_bbox_x_min_mil",
            "copper_bbox_y_min_mil",
            "copper_bbox_x_max_mil",
            "copper_bbox_y_max_mil",
            "copper_bbox_w_mil",
            "copper_bbox_h_mil",
            "copper_bbox_w_mm",
            "copper_bbox_h_mm",
            "pad_bbox_x_min_mil",
            "pad_bbox_y_min_mil",
            "pad_bbox_x_max_mil",
            "pad_bbox_y_max_mil",
            "pad_bbox_w_mil",
            "pad_bbox_h_mil",
            "pad_bbox_w_mm",
            "pad_bbox_h_mm",
            "overlay_bbox_x_min_mil",
            "overlay_bbox_y_min_mil",
            "overlay_bbox_x_max_mil",
            "overlay_bbox_y_max_mil",
            "overlay_bbox_w_mil",
            "overlay_bbox_h_mil",
            "overlay_bbox_w_mm",
            "overlay_bbox_h_mm",
            "paste_bbox_x_min_mil",
            "paste_bbox_y_min_mil",
            "paste_bbox_x_max_mil",
            "paste_bbox_y_max_mil",
            "paste_bbox_w_mil",
            "paste_bbox_h_mil",
            "paste_bbox_w_mm",
            "paste_bbox_h_mm",
            "keepout_bbox_x_min_mil",
            "keepout_bbox_y_min_mil",
            "keepout_bbox_x_max_mil",
            "keepout_bbox_y_max_mil",
            "keepout_bbox_w_mil",
            "keepout_bbox_h_mil",
            "keepout_bbox_w_mm",
            "keepout_bbox_h_mm",
            "intrinsic_bbox_x_min_mil",
            "intrinsic_bbox_y_min_mil",
            "intrinsic_bbox_x_max_mil",
            "intrinsic_bbox_y_max_mil",
            "intrinsic_bbox_w_mil",
            "intrinsic_bbox_h_mil",
            "intrinsic_bbox_w_mm",
            "intrinsic_bbox_h_mm",
        ],
        component_rows,
    )
    write_csv(
        out_root / "pads.csv",
        [
            "component_id",
            "refdes",
            "pattern",
            "net_id",
            "net_name",
            "layer",
            "name",
            "shape",
            "rotation_deg",
            "x_mil",
            "y_mil",
            "xsize_mil",
            "ysize_mil",
            "soldermask_expansion_top_mil",
            "soldermask_expansion_bottom_mil",
        ],
        pad_rows,
    )
    write_csv(
        out_root / "vias.csv",
        [
            "net_id",
            "net_name",
            "layer",
            "start_layer",
            "end_layer",
            "x_mil",
            "y_mil",
            "diameter_mil",
            "hole_size_mil",
        ],
        via_rows,
    )
    write_csv(
        out_root / "keepouts.csv",
        [
            "record_type",
            "component_id",
            "refdes",
            "layer",
            "keepout_restrictions",
            "x_min_mil",
            "y_min_mil",
            "x_max_mil",
            "y_max_mil",
            "w_mil",
            "h_mil",
            "w_mm",
            "h_mm",
        ],
        keepout_rows,
    )
    write_csv(
        out_root / "layers.csv",
        ["layer_id", "layer_name", "layer_kind"],
        layer_name_rows,
    )
    write_csv(
        out_root / "nets.csv",
        ["net_id", "net_name"],
        net_rows,
    )
    write_json(out_root / "HW_V2.4_geometry_summary.json", summary)


if __name__ == "__main__":
    main()
