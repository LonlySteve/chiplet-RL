"""
Shared routability-scoring utilities for FlexChip layout datasets.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from stress_pipeline_common import detect_component_type, read_json
from stress_surrogate_preprocess import infer_board_spans_mm, infer_component_bounds_mm, parse_float, parse_grid_size


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ANALYSIS_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability" / "analysis"
HW_RULE_SUMMARY_PATH = PIPELINE_ANALYSIS_ROOT / "hw_v24_routing_rules" / "HW_V2.4_summary.json"
HW_GEOMETRY_SUMMARY_PATH = PIPELINE_ANALYSIS_ROOT / "hw_v24_pcb_geometry" / "HW_V2.4_geometry_summary.json"

ROUTE_SCORE_WEIGHTS = {
    "overflow_sum_percentile": 0.35,
    "overflow_p95_percentile": 0.25,
    "overflow_max_percentile": 0.20,
    "escape_penalty_percentile": 0.20,
}

ROUTE_RAW_METRIC_FIELDS = [
    "overflow_sum",
    "overflow_p95",
    "overflow_max",
    "escape_penalty",
]


@lru_cache(maxsize=2)
def load_rule_summary() -> dict:
    """Load the parsed Altium routing-rule baseline if available."""
    payload = read_json(HW_RULE_SUMMARY_PATH, default={}) or {}
    return payload.get("derived_routing_baseline", {}) or {}


@lru_cache(maxsize=2)
def load_pcb_geometry_summary() -> dict:
    """Load the parsed HW_V2.4 geometry summary if available."""
    return read_json(HW_GEOMETRY_SUMMARY_PATH, default={}) or {}


def _positive_rule_values(rule_rows: list[dict], *field_names: str) -> list[float]:
    values: list[float] = []
    for row in rule_rows or []:
        for field_name in field_names:
            value = row.get(field_name)
            if isinstance(value, dict):
                value = value.get("value")
            value = parse_float(value, 0.0)
            if value > 0:
                values.append(float(value))
    return values


def _rule_mil_min(rule_rows: list[dict], *field_names: str, fallback: float = 0.0) -> float:
    values = _positive_rule_values(rule_rows, *field_names)
    return float(min(values)) if values else float(fallback)


def _rule_mil_median(rule_rows: list[dict], *field_names: str, fallback: float = 0.0) -> float:
    values = _positive_rule_values(rule_rows, *field_names)
    if not values:
        return float(fallback)
    return float(np.median(np.asarray(values, dtype=np.float32)))


def _rotate_dims(width_mm: float, height_mm: float, rotation_deg: float) -> tuple[float, float]:
    rot = int(round(abs(parse_float(rotation_deg, 0.0)))) % 180
    if rot == 90:
        return float(height_mm), float(width_mm)
    return float(width_mm), float(height_mm)


def _lookup_component_geometry(component: dict, component_catalog: dict) -> dict:
    summary = load_pcb_geometry_summary()
    component_lookup = summary.get("component_lookup", {}) or {}
    pattern_lookup = summary.get("pattern_lookup", {}) or {}

    refdes = str(component.get("refdes", "") or "")
    if refdes and refdes in component_lookup:
        return dict(component_lookup[refdes])

    footprint = str(
        component.get("footprint")
        or component_catalog.get(refdes, {}).get("footprint")
        or ""
    )
    if footprint and footprint in pattern_lookup:
        return dict(pattern_lookup[footprint])
    return {}


def _component_route_meta(component: dict, component_catalog: dict) -> dict:
    geometry = _lookup_component_geometry(component, component_catalog)
    rules = load_rule_summary()

    clearance_gap_mil = _rule_mil_min(rules.get("clearance_rules", []), "gap", "generic_clearance", fallback=3.1)
    component_gap_mil = _rule_mil_min(rules.get("component_clearance", []), "gap", "vertical_gap", fallback=clearance_gap_mil)
    preferred_width_mil = _rule_mil_median(rules.get("width_rules", []), "preferred_width", "min_limit", fallback=5.0)
    via_width_mil = _rule_mil_median(rules.get("via_rules", []), "via_width", fallback=11.8110)

    base_w_mm = parse_float(component.get("w_mm"), parse_float(component.get("width_mm"), 0.0))
    base_h_mm = parse_float(component.get("h_mm"), parse_float(component.get("length_mm"), 0.0))
    body_w_mm = parse_float(geometry.get("body_bbox_w_mm"), 0.0)
    body_h_mm = parse_float(geometry.get("body_bbox_h_mm"), 0.0)
    copper_w_mm = parse_float(geometry.get("copper_bbox_w_mm"), 0.0)
    copper_h_mm = parse_float(geometry.get("copper_bbox_h_mm"), 0.0)
    pad_w_mm = parse_float(geometry.get("pad_bbox_w_mm"), 0.0)
    pad_h_mm = parse_float(geometry.get("pad_bbox_h_mm"), 0.0)
    keepout_w_mm = parse_float(geometry.get("keepout_bbox_w_mm"), 0.0)
    keepout_h_mm = parse_float(geometry.get("keepout_bbox_h_mm"), 0.0)
    intrinsic_w_mm = max(base_w_mm, body_w_mm, copper_w_mm, pad_w_mm)
    intrinsic_h_mm = max(base_h_mm, body_h_mm, copper_h_mm, pad_h_mm)
    clearance_mm = 0.0254 * max(clearance_gap_mil, component_gap_mil)
    route_w_mm = max(intrinsic_w_mm + 2.0 * clearance_mm, keepout_w_mm)
    route_h_mm = max(intrinsic_h_mm + 2.0 * clearance_mm, keepout_h_mm)
    escape_w_mm = max(route_w_mm, pad_w_mm + 2.0 * clearance_mm)
    escape_h_mm = max(route_h_mm, pad_h_mm + 2.0 * clearance_mm)

    rotation_deg = parse_float(component.get("rot_deg"), 0.0)
    intrinsic_w_mm, intrinsic_h_mm = _rotate_dims(intrinsic_w_mm, intrinsic_h_mm, rotation_deg)
    route_w_mm, route_h_mm = _rotate_dims(route_w_mm, route_h_mm, rotation_deg)
    escape_w_mm, escape_h_mm = _rotate_dims(escape_w_mm, escape_h_mm, rotation_deg)

    pad_count = max(0.0, parse_float(geometry.get("pad_count"), 0.0))
    min_pad_pitch_mm = parse_float(geometry.get("min_pad_pitch_mm"), 0.0)
    pad_density = parse_float(geometry.get("pad_density"), 0.0)
    via_pressure = 0.0
    if min_pad_pitch_mm > 0:
        via_pressure = min(2.0, 0.0254 * via_width_mil / max(min_pad_pitch_mm, 1e-6))
    trace_width_mm = 0.0254 * preferred_width_mil
    escape_pressure = float(
        np.log2(max(pad_count, 1.0) + 1.0)
        * (1.0 + min(1.5, pad_density))
        * (1.0 + via_pressure)
        * (1.0 + trace_width_mm / max(min_pad_pitch_mm, trace_width_mm, 1e-6))
    )

    return {
        "intrinsic_w_mm": float(intrinsic_w_mm),
        "intrinsic_h_mm": float(intrinsic_h_mm),
        "route_w_mm": float(route_w_mm),
        "route_h_mm": float(route_h_mm),
        "escape_w_mm": float(escape_w_mm),
        "escape_h_mm": float(escape_h_mm),
        "pad_count": float(pad_count),
        "pad_density": float(pad_density),
        "min_pad_pitch_mm": float(min_pad_pitch_mm),
        "via_pressure": float(via_pressure),
        "escape_pressure": float(escape_pressure),
        "geometry_found": 1.0 if geometry else 0.0,
    }


def _majority_resize(mask: np.ndarray, out_size: int) -> np.ndarray:
    """Resize a binary mask with block-majority when possible, otherwise nearest."""
    if mask.shape == (out_size, out_size):
        return (mask > 0.5).astype(np.float32)

    src_h, src_w = mask.shape
    if src_h % out_size == 0 and src_w % out_size == 0:
        block_h = src_h // out_size
        block_w = src_w // out_size
        out = np.zeros((out_size, out_size), dtype=np.float32)
        for r in range(out_size):
            for c in range(out_size):
                block = mask[r * block_h:(r + 1) * block_h, c * block_w:(c + 1) * block_w]
                out[r, c] = 1.0 if block.mean() > 0.5 else 0.0
        return out

    y_idx = np.clip(
        np.round((np.arange(out_size) + 0.5) * src_h / out_size - 0.5).astype(np.int32),
        0,
        src_h - 1,
    )
    x_idx = np.clip(
        np.round((np.arange(out_size) + 0.5) * src_w / out_size - 0.5).astype(np.int32),
        0,
        src_w - 1,
    )
    return (mask[np.ix_(y_idx, x_idx)] > 0.5).astype(np.float32)


@lru_cache(maxsize=8)
def load_board_mask_for_grid(grid_size: int) -> tuple[np.ndarray, dict]:
    """Load the canonical irregular-board mask at a requested grid size."""
    raw_mask = np.load(SCRIPT_DIR / "canvas_mask.npy").astype(np.uint8)
    meta = read_json(SCRIPT_DIR / "canvas_mask.json", default={}) or {}
    resized = _majority_resize(raw_mask, grid_size)
    return resized.astype(np.float32), meta


@lru_cache(maxsize=8)
def load_component_catalog() -> dict[str, dict]:
    """Load the canonical component metadata."""
    path = SCRIPT_DIR / "components_features.json"
    return read_json(path, default={}) or {}


@lru_cache(maxsize=8)
def load_netlist_graph() -> dict:
    """Load the canonical netlist graph."""
    path = SCRIPT_DIR / "netlist_graph.json"
    return read_json(path, default={}) or {}


@lru_cache(maxsize=8)
def build_component_net_metadata() -> dict:
    """Build fixed-order component metadata and netlist-derived degrees."""
    comp_catalog = load_component_catalog()
    netlist = load_netlist_graph()

    component_names = list(comp_catalog.keys())
    comp_to_idx = {name: idx for idx, name in enumerate(component_names)}

    degree_counts = {name: 0 for name in component_names}
    src: list[int] = []
    dst: list[int] = []

    for pins in (netlist.get("nets") or {}).values():
        comp_names = sorted(
            {
                pin.get("component", "")
                for pin in pins
                if pin.get("component", "") in comp_to_idx
            }
        )
        if len(comp_names) < 2:
            for comp_name in comp_names:
                degree_counts[comp_name] += 1
            continue

        for comp_name in comp_names:
            degree_counts[comp_name] += 1

        idxs = [comp_to_idx[name] for name in comp_names]
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                src.extend([idxs[i], idxs[j]])
                dst.extend([idxs[j], idxs[i]])

    edge_index = np.asarray([src, dst], dtype=np.int64)
    max_degree = max(degree_counts.values()) if degree_counts else 1
    return {
        "component_names": component_names,
        "component_catalog": comp_catalog,
        "degree_counts": degree_counts,
        "max_degree": max(max_degree, 1),
        "edge_index": edge_index,
        "netlist": netlist,
    }


@lru_cache(maxsize=4)
def build_route_static_feature_table() -> dict:
    """Build fixed per-component route-aware features for PPO encoder transfer."""
    net_meta = build_component_net_metadata()
    component_names = net_meta["component_names"]
    component_catalog = net_meta["component_catalog"]
    degree_counts = net_meta["degree_counts"]
    max_degree = float(net_meta["max_degree"])

    canvas_meta = read_json(SCRIPT_DIR / "canvas_mask.json", default={}) or {}
    board_size_mm = canvas_meta.get("board_size_mm") or [70.0, 30.0]
    board_span_x_mm = max(parse_float(board_size_mm[0], 70.0), 1e-6)
    board_span_y_mm = max(parse_float(board_size_mm[1], 30.0), 1e-6)
    max_span_mm = max(board_span_x_mm, board_span_y_mm, 1e-6)
    board_area_mm2 = max(board_span_x_mm * board_span_y_mm, 1e-6)

    route_meta_by_name = {
        name: _component_route_meta(component_catalog.get(name, {}), component_catalog)
        for name in component_names
    }
    max_pad_count = max((meta.get("pad_count", 0.0) for meta in route_meta_by_name.values()), default=1.0)
    max_pad_count = max(float(max_pad_count), 1.0)

    static_features = np.zeros((len(component_names), 10), dtype=np.float32)
    for idx, name in enumerate(component_names):
        comp_info = component_catalog.get(name, {})
        route_meta = route_meta_by_name.get(name, {})
        comp_type = detect_component_type(
            name,
            footprint=str(comp_info.get("footprint", "") or ""),
            value=str(comp_info.get("value", "") or ""),
        )

        w_mm = float(route_meta.get("intrinsic_w_mm", 0.0) or parse_float(comp_info.get("width_mm"), 0.0))
        h_mm = float(route_meta.get("intrinsic_h_mm", 0.0) or parse_float(comp_info.get("length_mm"), 0.0))
        area_norm = (w_mm * h_mm) / board_area_mm2
        degree_norm = float(degree_counts.get(name, 0)) / max_degree
        pad_count_norm = float(route_meta.get("pad_count", 0.0)) / max_pad_count
        pad_density_norm = min(1.0, float(route_meta.get("pad_density", 0.0)) / 1.5)

        static_features[idx] = np.asarray(
            [
                float(w_mm / max_span_mm),
                float(h_mm / max_span_mm),
                float(area_norm),
                float(degree_norm),
                float(pad_count_norm),
                float(pad_density_norm),
                1.0 if comp_type == "IC" else 0.0,
                1.0 if comp_type == "Passive" else 0.0,
                1.0 if comp_type == "Connector" else 0.0,
                1.0 if comp_type == "Other" else 0.0,
            ],
            dtype=np.float32,
        )

    return {
        "component_names": component_names,
        "feature_names": [
            "width_norm",
            "height_norm",
            "area_norm",
            "pin_degree_norm",
            "pad_count_norm",
            "pad_density_norm",
            "is_ic",
            "is_passive",
            "is_connector",
            "is_other",
        ],
        "static_features": static_features,
        "board_size_mm": [board_span_x_mm, board_span_y_mm],
    }


def infer_layout_group_id(layout: dict) -> str:
    """Infer a leakage-resistant group id for near-duplicate local-search layouts."""
    for key in ("original_layout_id", "anchor_layout_id", "base_layout_id"):
        value = layout.get(key)
        if value:
            return str(value)

    terminal_info = layout.get("terminal_info", {}) or {}
    for key in ("perturbed_from_layout_id", "original_layout_id", "base_layout_id"):
        value = terminal_info.get(key)
        if value:
            return str(value)

    return str(layout.get("layout_id", "layout_unknown"))


def _component_grid_box(
    component: dict,
    grid_size: int,
    mm_per_cell: float,
    board_span_x_mm: float,
    board_span_y_mm: float,
) -> tuple[int, int, int, int]:
    """Return (row, col, h, w) on the route-scoring grid."""
    row = component.get("row")
    col = component.get("col")
    grid_h = component.get("grid_h")
    grid_w = component.get("grid_w")
    if row not in ("", None) and col not in ("", None) and grid_h not in ("", None) and grid_w not in ("", None):
        return (
            max(0, min(grid_size - 1, int(row))),
            max(0, min(grid_size - 1, int(col))),
            max(1, int(grid_h)),
            max(1, int(grid_w)),
        )

    x_mm, y_mm, w_mm, h_mm = infer_component_bounds_mm(component)
    if mm_per_cell > 0:
        return (
            max(0, min(grid_size - 1, int(np.floor(y_mm / mm_per_cell)))),
            max(0, min(grid_size - 1, int(np.floor(x_mm / mm_per_cell)))),
            max(1, int(np.ceil(h_mm / mm_per_cell))),
            max(1, int(np.ceil(w_mm / mm_per_cell))),
        )

    col = max(0, min(grid_size - 1, int(np.floor(x_mm / max(board_span_x_mm, 1e-6) * grid_size))))
    row = max(0, min(grid_size - 1, int(np.floor(y_mm / max(board_span_y_mm, 1e-6) * grid_size))))
    grid_w = max(1, int(np.ceil(w_mm / max(board_span_x_mm, 1e-6) * grid_size)))
    grid_h = max(1, int(np.ceil(h_mm / max(board_span_y_mm, 1e-6) * grid_size)))
    return row, col, grid_h, grid_w


def _safe_percentile(values: np.ndarray, q: float) -> float:
    """Return a percentile or 0 for empty arrays."""
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, q))


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Convert lower-is-better values into percentile ranks in [0, 1]."""
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    if n == 1:
        return np.zeros((1,), dtype=np.float32)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return (ranks / float(n - 1)).astype(np.float32)


def _reference_percentile(sorted_values: np.ndarray, value: float) -> float:
    """Map a raw metric to a fixed empirical percentile in [0, 1]."""
    if sorted_values.size == 0:
        return 0.0
    idx = np.searchsorted(sorted_values, float(value), side="right")
    denom = max(int(sorted_values.size) - 1, 1)
    return float(np.clip(idx / denom, 0.0, 1.0))


def load_route_reference(reference_csv: str | Path) -> dict[str, np.ndarray]:
    """Load fixed empirical distributions from a routability dataset CSV."""
    path = Path(reference_csv)
    values = {field: [] for field in ROUTE_RAW_METRIC_FIELDS}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for field in ROUTE_RAW_METRIC_FIELDS:
                raw = row.get(field)
                if raw in ("", None):
                    continue
                try:
                    values[field].append(float(raw))
                except ValueError:
                    continue
    return {
        field: np.sort(np.asarray(field_values, dtype=np.float32))
        for field, field_values in values.items()
        if field_values
    }


def apply_reference_route_score(row: dict, route_reference: dict[str, np.ndarray]) -> dict:
    """Attach fixed-reference percentile fields and route_score in-place."""
    weights = ROUTE_SCORE_WEIGHTS
    row["overflow_sum_percentile"] = _reference_percentile(
        route_reference.get("overflow_sum", np.asarray([], dtype=np.float32)),
        parse_float(row.get("overflow_sum"), 0.0),
    )
    row["overflow_p95_percentile"] = _reference_percentile(
        route_reference.get("overflow_p95", np.asarray([], dtype=np.float32)),
        parse_float(row.get("overflow_p95"), 0.0),
    )
    row["overflow_max_percentile"] = _reference_percentile(
        route_reference.get("overflow_max", np.asarray([], dtype=np.float32)),
        parse_float(row.get("overflow_max"), 0.0),
    )
    row["escape_penalty_percentile"] = _reference_percentile(
        route_reference.get("escape_penalty", np.asarray([], dtype=np.float32)),
        parse_float(row.get("escape_penalty"), 0.0),
    )
    row["route_score"] = float(
        weights["overflow_sum_percentile"] * row["overflow_sum_percentile"]
        + weights["overflow_p95_percentile"] * row["overflow_p95_percentile"]
        + weights["overflow_max_percentile"] * row["overflow_max_percentile"]
        + weights["escape_penalty_percentile"] * row["escape_penalty_percentile"]
    )
    return row


def finalize_route_scores(rows: list[dict]) -> list[dict]:
    """Add percentile-normalized route scores in-place."""
    if not rows:
        return rows

    field_names = [
        "overflow_sum",
        "overflow_p95",
        "overflow_max",
        "escape_penalty",
    ]
    percentiles = {
        field: percentile_rank(np.asarray([parse_float(row.get(field), 0.0) for row in rows], dtype=np.float64))
        for field in field_names
    }
    weights = ROUTE_SCORE_WEIGHTS
    for i, row in enumerate(rows):
        route_score = 0.0
        for field in field_names:
            pct_name = f"{field}_percentile"
            row[pct_name] = float(percentiles[field][i])
        route_score += weights["overflow_sum_percentile"] * row["overflow_sum_percentile"]
        route_score += weights["overflow_p95_percentile"] * row["overflow_p95_percentile"]
        route_score += weights["overflow_max_percentile"] * row["overflow_max_percentile"]
        route_score += weights["escape_penalty_percentile"] * row["escape_penalty_percentile"]
        row["route_score"] = float(route_score)
    return rows


def score_layout_routability(layout: dict) -> dict:
    """Compute routability proxy metrics and fixed-order node features for one layout."""
    metadata = build_component_net_metadata()
    component_names: list[str] = metadata["component_names"]
    component_catalog: dict[str, dict] = metadata["component_catalog"]
    degree_counts: dict[str, int] = metadata["degree_counts"]
    max_degree: int = metadata["max_degree"]
    netlist = metadata["netlist"]

    grid_h, grid_w = parse_grid_size(layout.get("grid_size"), default=40)
    grid_size = max(grid_h, grid_w)
    board_mask, board_meta = load_board_mask_for_grid(grid_size)
    board_span_x_mm, board_span_y_mm = infer_board_spans_mm(layout)
    mm_per_cell = parse_float(layout.get("mm_per_cell"), 0.0)
    if mm_per_cell <= 0:
        scale = parse_float(board_meta.get("scale"), 0.0)
        if scale > 0:
            mm_per_cell = 1.0 / scale * (200.0 / grid_size)

    rules = load_rule_summary()
    clearance_gap_mil = _rule_mil_min(rules.get("clearance_rules", []), "gap", "generic_clearance", fallback=3.1)
    component_gap_mil = _rule_mil_min(rules.get("component_clearance", []), "gap", "vertical_gap", fallback=clearance_gap_mil)
    edge_gap_mil = _rule_mil_min(rules.get("board_outline_clearance_rules", []), "gap", "generic_clearance", fallback=10.0)
    preferred_width_mil = _rule_mil_median(rules.get("width_rules", []), "preferred_width", "min_limit", fallback=5.0)
    trace_width_mm = 0.0254 * preferred_width_mil
    clearance_mm = 0.0254 * max(clearance_gap_mil, component_gap_mil)
    edge_gap_mm = 0.0254 * edge_gap_mil
    clearance_cells = max(1, int(np.ceil(clearance_mm / max(mm_per_cell, 1e-6))))
    edge_gap_cells = max(1, int(np.ceil(edge_gap_mm / max(mm_per_cell, 1e-6))))
    trace_width_cells = max(1, int(np.ceil(trace_width_mm / max(mm_per_cell, 1e-6))))

    valid_mask = (board_mask > 0.5).astype(np.float32)
    occupancy = np.zeros((grid_size, grid_size), dtype=np.float32)
    component_centers: dict[str, tuple[float, float]] = {}
    component_centers_idx: dict[str, tuple[int, int]] = {}
    component_types: dict[str, str] = {}
    component_route_meta: dict[str, dict] = {}

    comp_rows = {comp.get("refdes", ""): comp for comp in layout.get("components", [])}

    for name in component_names:
        raw = comp_rows.get(name, {})
        comp_info = component_catalog.get(name, {})
        merged = dict(comp_info)
        merged.update(raw)
        route_meta = _component_route_meta(merged, component_catalog)
        component_route_meta[name] = route_meta

        center_x_mm = parse_float(
            merged.get("center_x_mm"),
            parse_float(merged.get("x_mm"), 0.0) + parse_float(merged.get("w_mm"), parse_float(merged.get("width_mm"), 0.0)) / 2.0,
        )
        center_y_mm = parse_float(
            merged.get("center_y_mm"),
            parse_float(merged.get("y_mm"), 0.0) + parse_float(merged.get("h_mm"), parse_float(merged.get("length_mm"), 0.0)) / 2.0,
        )
        route_component = dict(merged)
        route_component["center_x_mm"] = center_x_mm
        route_component["center_y_mm"] = center_y_mm
        route_component["w_mm"] = route_meta["route_w_mm"]
        route_component["h_mm"] = route_meta["route_h_mm"]
        route_component["width_mm"] = route_meta["route_w_mm"]
        route_component["length_mm"] = route_meta["route_h_mm"]
        route_component["x_mm"] = center_x_mm - route_meta["route_w_mm"] / 2.0
        route_component["y_mm"] = center_y_mm - route_meta["route_h_mm"] / 2.0

        row, col, comp_h, comp_w = _component_grid_box(
            route_component,
            grid_size=grid_size,
            mm_per_cell=mm_per_cell,
            board_span_x_mm=board_span_x_mm,
            board_span_y_mm=board_span_y_mm,
        )
        row_end = max(row + comp_h, row + 1)
        col_end = max(col + comp_w, col + 1)
        row_end = min(grid_size, row_end)
        col_end = min(grid_size, col_end)
        if row < row_end and col < col_end:
            occupancy[row:row_end, col:col_end] = 1.0
        center_r = min(grid_size - 1, max(0, int(round(row + comp_h / 2.0 - 0.5))))
        center_c = min(grid_size - 1, max(0, int(round(col + comp_w / 2.0 - 0.5))))
        component_centers[name] = (float(center_c) / grid_size, float(center_r) / grid_size)
        component_centers_idx[name] = (center_r, center_c)
        component_types[name] = (
            merged.get("type")
            or detect_component_type(
                name,
                footprint=str(merged.get("footprint", "") or ""),
                value=str(merged.get("value", "") or ""),
            )
        )

    boundary_cells = distance_transform_edt(valid_mask > 0.5).astype(np.float32)
    boundary_max = float(boundary_cells.max()) if boundary_cells.size else 0.0
    boundary_dist = boundary_cells.copy()
    if boundary_max > 0:
        boundary_dist /= boundary_max

    shadow_kernel = max(3, 1 + 2 * clearance_cells)
    occupancy_shadow = maximum_filter(occupancy, size=shadow_kernel, mode="constant")
    edge_relief = np.clip(
        (boundary_cells - edge_gap_cells) / float(max(edge_gap_cells + trace_width_cells, 1)),
        0.0,
        1.0,
    ).astype(np.float32)
    boundary_factor = valid_mask * (0.15 + 0.85 * edge_relief)
    shadow_factor = np.where(occupancy_shadow > 0.5, 0.45, 1.0).astype(np.float32)
    occupancy_factor = np.where(occupancy > 0.5, 0.08, 1.0).astype(np.float32)
    capacity = valid_mask * boundary_factor * shadow_factor * occupancy_factor

    demand = np.zeros_like(capacity, dtype=np.float32)
    net_bbox_area_sum = 0.0
    net_bbox_hpwl_sum = 0.0
    routed_net_count = 0

    for pins in (netlist.get("nets") or {}).values():
        comp_names = sorted(
            {
                pin.get("component", "")
                for pin in pins
                if pin.get("component", "") in component_centers_idx
            }
        )
        if len(comp_names) < 2:
            continue

        rows = [component_centers_idx[name][0] for name in comp_names]
        cols = [component_centers_idx[name][1] for name in comp_names]
        min_r, max_r = min(rows), max(rows)
        min_c, max_c = min(cols), max(cols)
        span_r = max_r - min_r + 1
        span_c = max_c - min_c + 1
        local_capacity_window = capacity[min_r:max_r + 1, min_c:max_c + 1]
        bbox_area = max(1.0, float((local_capacity_window > 0.05).sum()))
        hpwl_cells = float(span_r + span_c)
        net_weight = float(max(1, len(comp_names) - 1))
        if any(component_types.get(name) == "Connector" for name in comp_names):
            net_weight *= 1.15
        if any(component_types.get(name) == "IC" for name in comp_names):
            net_weight *= 1.05
        pin_logs = [np.log2(component_route_meta.get(name, {}).get("pad_count", 0.0) + 1.0) for name in comp_names]
        density_vals = [component_route_meta.get(name, {}).get("pad_density", 0.0) for name in comp_names]
        pitch_vals = [
            trace_width_mm / max(component_route_meta.get(name, {}).get("min_pad_pitch_mm", 0.0), trace_width_mm, 1e-6)
            for name in comp_names
        ]
        net_weight *= 1.0 + 0.10 * float(np.mean(pin_logs)) if pin_logs else 1.0
        net_weight *= 1.0 + 0.20 * min(1.5, float(np.mean(density_vals))) if density_vals else 1.0
        net_weight *= 1.0 + 0.10 * min(1.5, float(np.mean(pitch_vals))) if pitch_vals else 1.0
        demand_add = net_weight * hpwl_cells / bbox_area
        demand[min_r:max_r + 1, min_c:max_c + 1] += demand_add
        net_bbox_area_sum += float(bbox_area)
        net_bbox_hpwl_sum += hpwl_cells
        routed_net_count += 1

    overflow = np.maximum(demand - capacity, 0.0)
    valid_overflow = overflow[valid_mask > 0.5]

    escape_penalty = 0.0
    for name in component_names:
        center_r, center_c = component_centers_idx.get(name, (0, 0))
        degree = degree_counts.get(name, 0)
        comp_type = component_types.get(name, "Other")
        route_meta = component_route_meta.get(name, {})
        pad_count = route_meta.get("pad_count", 0.0)
        if degree < 4 and pad_count < 4 and comp_type not in {"Connector", "IC"}:
            continue
        local_half_h = max(2, int(np.ceil(route_meta.get("escape_h_mm", mm_per_cell) / max(mm_per_cell, 1e-6) / 2.0)) + clearance_cells)
        local_half_w = max(2, int(np.ceil(route_meta.get("escape_w_mm", mm_per_cell) / max(mm_per_cell, 1e-6) / 2.0)) + clearance_cells)
        r0 = max(0, center_r - local_half_h)
        r1 = min(grid_size, center_r + local_half_h + 1)
        c0 = max(0, center_c - local_half_w)
        c1 = min(grid_size, center_c + local_half_w + 1)
        local_demand = float(demand[r0:r1, c0:c1].sum())
        local_capacity = float(capacity[r0:r1, c0:c1].sum())
        local_excess = max(0.0, local_demand - local_capacity)
        type_bonus = 1.2 if comp_type == "Connector" else 1.0
        if comp_type == "IC":
            type_bonus = 1.1
        degree_weight = 1.0 + 0.5 * float(degree) / float(max_degree)
        pin_factor = 1.0 + 0.15 * np.log2(max(pad_count, 1.0) + 1.0)
        density_factor = 1.0 + 0.50 * min(2.0, route_meta.get("pad_density", 0.0))
        pitch_factor = 1.0 + 0.25 * min(
            1.5,
            trace_width_mm / max(route_meta.get("min_pad_pitch_mm", 0.0), trace_width_mm, 1e-6),
        )
        via_factor = 1.0 + 0.20 * route_meta.get("via_pressure", 0.0)
        escape_penalty += local_excess * degree_weight * type_bonus * pin_factor * density_factor * pitch_factor * via_factor

    util_valid = float((occupancy * valid_mask).sum())
    valid_cells = float(valid_mask.sum())
    utilization = util_valid / max(valid_cells, 1.0)

    local_density = maximum_filter(occupancy.astype(np.float32), size=5, mode="constant")
    max_span_mm = max(board_span_x_mm, board_span_y_mm, 1e-6)
    max_pad_count = max((meta.get("pad_count", 0.0) for meta in component_route_meta.values()), default=1.0)
    node_features = np.zeros((len(component_names), 14), dtype=np.float32)
    for idx, name in enumerate(component_names):
        raw = comp_rows.get(name, {})
        comp_info = component_catalog.get(name, {})
        merged = dict(comp_info)
        merged.update(raw)
        center_x_norm, center_y_norm = component_centers.get(name, (0.0, 0.0))
        center_r, center_c = component_centers_idx.get(name, (0, 0))
        route_meta = component_route_meta.get(name, {})
        w_mm = route_meta.get("intrinsic_w_mm", 0.0) or infer_component_bounds_mm(merged)[2]
        h_mm = route_meta.get("intrinsic_h_mm", 0.0) or infer_component_bounds_mm(merged)[3]
        comp_type = component_types.get(name, "Other")
        area_norm = (w_mm * h_mm) / max(board_span_x_mm * board_span_y_mm, 1e-6)
        degree_norm = float(degree_counts.get(name, 0)) / float(max_degree)
        pad_count_norm = float(route_meta.get("pad_count", 0.0)) / float(max(max_pad_count, 1.0))
        pad_density_norm = min(1.0, float(route_meta.get("pad_density", 0.0)) / 1.5)
        node_features[idx] = np.asarray(
            [
                center_x_norm,
                center_y_norm,
                float(w_mm / max_span_mm),
                float(h_mm / max_span_mm),
                float(area_norm),
                degree_norm,
                float(boundary_dist[center_r, center_c]),
                float(local_density[center_r, center_c]),
                pad_count_norm,
                pad_density_norm,
                1.0 if comp_type == "IC" else 0.0,
                1.0 if comp_type == "Passive" else 0.0,
                1.0 if comp_type == "Connector" else 0.0,
                1.0 if comp_type == "Other" else 0.0,
            ],
            dtype=np.float32,
        )

    return {
        "grid_size": grid_size,
        "valid_mask_ratio": float(valid_mask.mean()),
        "utilization": float(utilization),
        "overflow_sum": float(valid_overflow.sum()) if valid_overflow.size else 0.0,
        "overflow_p95": _safe_percentile(valid_overflow, 95.0),
        "overflow_max": float(valid_overflow.max()) if valid_overflow.size else 0.0,
        "escape_penalty": float(escape_penalty),
        "routed_net_count": int(routed_net_count),
        "net_bbox_area_mean": float(net_bbox_area_sum / max(routed_net_count, 1)),
        "net_bbox_hpwl_mean": float(net_bbox_hpwl_sum / max(routed_net_count, 1)),
        "node_features": node_features,
        "group_id": infer_layout_group_id(layout),
        "layout_hpwl_mm": parse_float(layout.get("hpwl_mm"), 0.0),
        "mean_pad_count": float(np.mean([meta.get("pad_count", 0.0) for meta in component_route_meta.values()])) if component_route_meta else 0.0,
        "mean_escape_pressure": float(np.mean([meta.get("escape_pressure", 0.0) for meta in component_route_meta.values()])) if component_route_meta else 0.0,
    }
