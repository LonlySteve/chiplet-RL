"""
Shared preprocessing utilities for the FlexChip stress surrogate pipeline.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from stress_pipeline_common import default_stiffness_proxy, detect_component_type, read_json


LAYOUT_CHANNELS = [
    "board_mask",
    "component_occupancy",
    "component_height",
    "component_stiffness",
    "ic_mask",
    "connector_mask",
]

TARGET_FIELDS = [
    "sigma_vm_max_mpa",
    "sigma_vm_p95_mpa",
    "high_stress_area_ratio",
    "sigma_interface_max_mpa",
    "hotspot_x_norm",
    "hotspot_y_norm",
]

TARGET_FIELDS_RISK_LABEL_V2 = [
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

TARGET_FIELDS_REGION_RANK_V3 = [
    "region_stress_rank_combo_load_percentile",
    "sigma_interface_max_mpa_load_percentile",
    "sigma_ic_region_max_mpa_load_percentile",
    "sigma_connector_region_max_mpa_load_percentile",
    "region_stress_rank_combo_weight_coverage",
    "sigma_interface_max_mpa",
    "sigma_ic_region_max_mpa",
    "sigma_connector_region_max_mpa",
    "sigma_vm_max_mpa",
    "sigma_vm_p95_mpa",
    "strain_max_principal_abs",
    "strain_max_principal_p95",
    "strain_ic_region_max",
    "strain_connector_region_max",
]


def parse_float(value, default=0.0) -> float:
    """Parse a float-like value with a default fallback."""
    if value in ("", None):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_grid_size(value, default: int = 40) -> tuple[int, int]:
    """Parse a square or 2D grid size payload."""
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return max(1, int(value[0])), max(1, int(value[1]))
    if value not in ("", None):
        try:
            size = int(value)
            return max(1, size), max(1, size)
        except (TypeError, ValueError):
            pass
    return default, default


def resize_mask_nearest(mask: np.ndarray, out_size: int) -> np.ndarray:
    """Resize a binary mask with nearest-neighbor sampling."""
    if mask.shape == (out_size, out_size):
        return mask.astype(np.float32)

    src_h, src_w = mask.shape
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
    return mask[np.ix_(y_idx, x_idx)].astype(np.float32)


@lru_cache(maxsize=8)
def _load_board_mask_cached(raster_size: int) -> tuple[np.ndarray, dict, tuple[int, int]]:
    """Load and resize the canonical board mask."""
    script_dir = Path(__file__).resolve().parent
    mask_path = script_dir / "canvas_mask.npy"
    meta_path = script_dir / "canvas_mask.json"

    raw_mask = np.load(mask_path).astype(np.uint8)
    meta = read_json(meta_path, default={}) or {}
    board_mask = resize_mask_nearest(raw_mask, raster_size)
    board_mask = (board_mask > 0.5).astype(np.float32)
    return board_mask, meta, tuple(int(v) for v in raw_mask.shape)


def load_board_mask(raster_size: int) -> tuple[np.ndarray, dict, tuple[int, int]]:
    """Return a copy of the resized board mask and its metadata."""
    board_mask, meta, raw_shape = _load_board_mask_cached(raster_size)
    return board_mask.copy(), dict(meta), raw_shape


def collect_raster_stats(layout_rows: list[dict]) -> dict:
    """Collect dataset-level normalization constants from layout geometry."""
    height_values: list[float] = []
    stiffness_values: list[float] = []

    for layout in layout_rows:
        for component in layout.get("components", []):
            height_values.append(parse_float(component.get("height_mm"), 0.0))
            stiffness = component.get("stiffness_proxy")
            if stiffness in ("", None):
                comp_type = component.get("type") or detect_component_type(component.get("refdes", ""))
                stiffness = default_stiffness_proxy(comp_type)
            stiffness_values.append(parse_float(stiffness, 0.0))

    return {
        "max_height_mm": max(height_values) if height_values else 1.0,
        "max_stiffness_proxy": max(stiffness_values) if stiffness_values else 1.0,
    }


def infer_component_bounds_mm(component: dict) -> tuple[float, float, float, float]:
    """Infer a component's top-left corner and size in millimeters."""
    w_mm = parse_float(component.get("w_mm"), parse_float(component.get("width_mm"), 0.0))
    h_mm = parse_float(component.get("h_mm"), parse_float(component.get("length_mm"), 0.0))

    x_mm = component.get("x_mm")
    y_mm = component.get("y_mm")
    if x_mm in ("", None):
        center_x = parse_float(component.get("center_x_mm"), 0.0)
        x_mm = center_x - w_mm / 2.0
    if y_mm in ("", None):
        center_y = parse_float(component.get("center_y_mm"), 0.0)
        y_mm = center_y - h_mm / 2.0

    return parse_float(x_mm, 0.0), parse_float(y_mm, 0.0), max(0.0, w_mm), max(0.0, h_mm)


def infer_board_spans_mm(layout: dict) -> tuple[float, float]:
    """Infer the board-frame size used by exported layout coordinates."""
    mm_per_cell = parse_float(layout.get("mm_per_cell"), 0.0)
    grid_h, grid_w = parse_grid_size(layout.get("grid_size"), default=40)
    if mm_per_cell > 0:
        return grid_w * mm_per_cell, grid_h * mm_per_cell

    max_x = 1.0
    max_y = 1.0
    for component in layout.get("components", []):
        x_mm, y_mm, w_mm, h_mm = infer_component_bounds_mm(component)
        max_x = max(max_x, x_mm + w_mm)
        max_y = max(max_y, y_mm + h_mm)
    return max_x, max_y


def mm_range_to_slice(start_mm: float, size_mm: float, span_mm: float, raster_size: int) -> slice | None:
    """Convert a clipped millimeter span into a raster slice."""
    if span_mm <= 0 or size_mm <= 0:
        return None

    end_mm = start_mm + size_mm
    clipped_start = max(0.0, min(span_mm, start_mm))
    clipped_end = max(0.0, min(span_mm, end_mm))
    if clipped_end <= clipped_start:
        return None

    px_start = clipped_start / span_mm * raster_size
    px_end = clipped_end / span_mm * raster_size

    start_idx = int(np.floor(px_start))
    end_idx = int(np.ceil(px_end))
    start_idx = max(0, min(raster_size - 1, start_idx))
    end_idx = max(start_idx + 1, min(raster_size, end_idx))
    return slice(start_idx, end_idx)


def build_layout_raster(
    layout: dict,
    raster_size: int,
    max_height_mm: float,
    max_stiffness_proxy: float,
    board_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Rasterize one layout record into the surrogate's multi-channel image."""
    if board_mask is None:
        board_mask, _, _ = load_board_mask(raster_size)

    raster = np.zeros((len(LAYOUT_CHANNELS), raster_size, raster_size), dtype=np.float32)
    raster[0] = board_mask

    board_span_x_mm, board_span_y_mm = infer_board_spans_mm(layout)
    components = layout.get("components", [])

    for component in components:
        x_mm, y_mm, w_mm, h_mm = infer_component_bounds_mm(component)
        x_slice = mm_range_to_slice(x_mm, w_mm, board_span_x_mm, raster_size)
        y_slice = mm_range_to_slice(y_mm, h_mm, board_span_y_mm, raster_size)
        if x_slice is None or y_slice is None:
            continue

        comp_type = component.get("type") or detect_component_type(component.get("refdes", ""))
        height_norm = parse_float(component.get("height_mm"), 0.0) / max(max_height_mm, 1e-6)
        stiffness = component.get("stiffness_proxy")
        if stiffness in ("", None):
            stiffness = default_stiffness_proxy(comp_type)
        stiffness_norm = parse_float(stiffness, 0.0) / max(max_stiffness_proxy, 1e-6)
        height_norm = float(np.clip(height_norm, 0.0, 1.0))
        stiffness_norm = float(np.clip(stiffness_norm, 0.0, 1.0))

        raster[1, y_slice, x_slice] = 1.0
        raster[2, y_slice, x_slice] = np.maximum(raster[2, y_slice, x_slice], height_norm)
        raster[3, y_slice, x_slice] = np.maximum(raster[3, y_slice, x_slice], stiffness_norm)
        if comp_type == "IC":
            raster[4, y_slice, x_slice] = 1.0
        if comp_type == "Connector":
            raster[5, y_slice, x_slice] = 1.0

    return raster, (board_span_x_mm, board_span_y_mm)


def build_load_vector(load_record: dict, bc_type_vocab: list[str]) -> np.ndarray:
    """Encode one load record into the training-time load vector format."""
    vec = np.zeros((2 + len(bc_type_vocab) + 3,), dtype=np.float32)
    vec[0] = parse_float(load_record.get("k_x_1_per_mm"), 0.0)
    vec[1] = parse_float(load_record.get("k_y_1_per_mm"), 0.0)

    bc_name = load_record.get("bc_type", "")
    if bc_name in bc_type_vocab:
        vec[2 + bc_type_vocab.index(bc_name)] = 1.0

    vec[2 + len(bc_type_vocab) + 0] = parse_float(load_record.get("t_sub_scale"), 1.0)
    vec[2 + len(bc_type_vocab) + 1] = parse_float(load_record.get("E_sub_scale"), 1.0)
    vec[2 + len(bc_type_vocab) + 2] = parse_float(load_record.get("E_pkg_scale"), 1.0)
    return vec


def normalize_hotspot_mm(value, span_mm: float) -> float | None:
    """Normalize a hotspot coordinate into [0, 1] using the board span."""
    if value in ("", None):
        return None
    coord = parse_float(value, 0.0)
    if span_mm <= 0:
        return None
    return float(np.clip(coord / span_mm, 0.0, 1.0))


def denormalize_hotspot_norm(value: float, span_mm: float) -> float:
    """Convert a normalized hotspot coordinate back to millimeters."""
    return float(np.clip(parse_float(value, 0.0), 0.0, 1.0) * max(span_mm, 0.0))
