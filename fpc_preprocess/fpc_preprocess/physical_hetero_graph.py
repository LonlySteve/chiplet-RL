"""Build component-pad-net-region hetero graphs for placement-quality learning.

The graph mirrors the routing physics we care about:
- components own pads,
- pads belong to nets,
- pads/nets project onto board regions,
- regions carry demand/capacity/overflow/keepout features.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from routability_metrics import (
    build_component_net_metadata,
    build_keepout_mask_for_grid,
    build_route_static_feature_table,
    load_cached_design_rule_graph,
)

try:
    from torch_geometric.data import HeteroData
except ImportError:  # pragma: no cover
    HeteroData = None


COMPONENT_FEATURE_NAMES = [
    "center_x_norm",
    "center_y_norm",
    "width_norm",
    "height_norm",
    "area_norm",
    "pin_degree_norm",
    "boundary_dist_norm",
    "local_density_norm",
    "pad_count_norm",
    "pad_density_norm",
    "is_ic",
    "is_passive",
    "is_connector",
    "is_other",
]

PAD_FEATURE_NAMES = [
    "x_norm",
    "y_norm",
    "local_dx_norm",
    "local_dy_norm",
    "source_x_norm",
    "source_y_norm",
    "net_pin_count_norm",
    "component_pad_count_norm",
    "is_top_layer",
    "is_bottom_layer",
]

NET_FEATURE_NAMES = [
    "pin_count_norm",
    "component_count_norm",
    "hpwl_norm",
    "bbox_area_norm",
    "mean_pad_density_norm",
    "mean_escape_pressure_norm",
    "has_ic",
    "has_connector",
]

REGION_FEATURE_NAMES = [
    "center_x_norm",
    "center_y_norm",
    "valid_ratio",
    "keepout_ratio",
    "occupancy_mean",
    "capacity_mean",
    "demand_mean",
    "overflow_mean",
    "overflow_max",
    "is_edge_region",
]

KEEPOUT_FEATURE_NAMES = [
    "keepout_ratio_mean",
    "keepout_ratio_max",
    "blocked_region_fraction",
    "global_node",
]

HETERO_GRAPH_METADATA = {
    "schema_version": "physical_hetero_graph_v1",
    "node_feature_names": {
        "component": COMPONENT_FEATURE_NAMES,
        "pad": PAD_FEATURE_NAMES,
        "net": NET_FEATURE_NAMES,
        "region": REGION_FEATURE_NAMES,
        "keepout": KEEPOUT_FEATURE_NAMES,
    },
    "node_types": ["component", "pad", "net", "region", "keepout"],
    "edge_types": [
        ["component", "has_pad", "pad"],
        ["pad", "rev_has_pad", "component"],
        ["pad", "belongs_to", "net"],
        ["net", "rev_belongs_to", "pad"],
        ["pad", "located_in", "region"],
        ["region", "rev_located_in", "pad"],
        ["component", "occupies", "region"],
        ["region", "rev_occupies", "component"],
        ["net", "projects_to", "region"],
        ["region", "rev_projects_to", "net"],
        ["region", "adjacent", "region"],
        ["keepout", "blocks", "region"],
        ["region", "rev_blocks", "keepout"],
    ],
}


def _edge_index(pairs: list[tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def _region_index(row: int, col: int, grid_size: int, region_grid: int) -> int:
    rr = min(region_grid - 1, max(0, int(row * region_grid / max(grid_size, 1))))
    cc = min(region_grid - 1, max(0, int(col * region_grid / max(grid_size, 1))))
    return rr * region_grid + cc


def _bbox_region_ids(
    min_x_mm: float,
    min_y_mm: float,
    max_x_mm: float,
    max_y_mm: float,
    board_span_x_mm: float,
    board_span_y_mm: float,
    region_grid: int,
) -> list[int]:
    c0 = int(np.floor(region_grid * max(0.0, min_x_mm) / max(board_span_x_mm, 1e-6)))
    c1 = int(np.floor(region_grid * min(board_span_x_mm, max_x_mm) / max(board_span_x_mm, 1e-6)))
    r0 = int(np.floor(region_grid * max(0.0, min_y_mm) / max(board_span_y_mm, 1e-6)))
    r1 = int(np.floor(region_grid * min(board_span_y_mm, max_y_mm) / max(board_span_y_mm, 1e-6)))
    c0 = min(region_grid - 1, max(0, c0))
    c1 = min(region_grid - 1, max(0, c1))
    r0 = min(region_grid - 1, max(0, r0))
    r1 = min(region_grid - 1, max(0, r1))
    return [r * region_grid + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def _block_mean(values: np.ndarray, region_grid: int) -> np.ndarray:
    grid_size = int(values.shape[0])
    out = np.zeros((region_grid, region_grid), dtype=np.float32)
    for r in range(region_grid):
        r0 = int(np.floor(r * grid_size / region_grid))
        r1 = int(np.ceil((r + 1) * grid_size / region_grid))
        for c in range(region_grid):
            c0 = int(np.floor(c * grid_size / region_grid))
            c1 = int(np.ceil((c + 1) * grid_size / region_grid))
            block = values[r0:r1, c0:c1]
            out[r, c] = float(block.mean()) if block.size else 0.0
    return out


def _block_max(values: np.ndarray, region_grid: int) -> np.ndarray:
    grid_size = int(values.shape[0])
    out = np.zeros((region_grid, region_grid), dtype=np.float32)
    for r in range(region_grid):
        r0 = int(np.floor(r * grid_size / region_grid))
        r1 = int(np.ceil((r + 1) * grid_size / region_grid))
        for c in range(region_grid):
            c0 = int(np.floor(c * grid_size / region_grid))
            c1 = int(np.ceil((c + 1) * grid_size / region_grid))
            block = values[r0:r1, c0:c1]
            out[r, c] = float(block.max()) if block.size else 0.0
    return out


def _require_context(score_result: dict[str, Any]) -> dict[str, Any]:
    context = score_result.get("graph_context")
    if not context:
        raise ValueError("score_result must come from score_layout_routability(..., include_graph_context=True)")
    return context


def build_layout_physical_hetero_data(
    layout: dict[str, Any],
    score_result: dict[str, Any],
    region_grid: int = 12,
):
    """Return one PyG HeteroData sample for a scored layout."""
    if HeteroData is None:  # pragma: no cover
        raise ImportError("torch_geometric is required to emit hetero graph samples.")

    metadata = build_component_net_metadata()
    component_names: list[str] = metadata["component_names"]
    component_to_idx = {name: idx for idx, name in enumerate(component_names)}
    design_graph = load_cached_design_rule_graph()
    context = _require_context(score_result)

    board_span_x_mm = float(context["board_span_x_mm"])
    board_span_y_mm = float(context["board_span_y_mm"])
    max_span_mm = max(board_span_x_mm, board_span_y_mm, 1e-6)
    board_area_mm2 = max(board_span_x_mm * board_span_y_mm, 1e-6)
    grid_size = int(context["grid_size"])

    data = HeteroData()
    data["component"].x = torch.as_tensor(score_result["node_features"], dtype=torch.float32)

    component_centers_mm = context["component_centers_mm"]
    component_route_meta = context["component_route_meta"]
    component_types = context["component_types"]

    pad_features: list[list[float]] = []
    pad_component_edges: list[tuple[int, int]] = []
    pad_net_edges: list[tuple[int, int]] = []
    pad_region_edges: list[tuple[int, int]] = []
    net_to_pad_indices: dict[str, list[int]] = defaultdict(list)
    net_component_names: dict[str, set[str]] = defaultdict(set)

    net_names = sorted(design_graph.pads_by_net.keys())
    net_to_idx = {name: idx for idx, name in enumerate(net_names)}
    max_net_pin_count = max((len(pins) for pins in design_graph.pads_by_net.values()), default=1)
    max_component_pad_count = max((len(pins) for pins in design_graph.pads_by_component.values()), default=1)

    for comp_name in component_names:
        comp_idx = component_to_idx[comp_name]
        center = component_centers_mm.get(comp_name)
        if center is None:
            continue
        comp_pad_count = max(len(design_graph.pads_by_component.get(comp_name, [])), 1)
        for pin in design_graph.pads_by_component.get(comp_name, []):
            if pin.net_name not in net_to_idx:
                continue
            x_mm = float(center[0] + pin.local_dx_mm)
            y_mm = float(center[1] + pin.local_dy_mm)
            net_pin_count = len(design_graph.pads_by_net.get(pin.net_name, []))
            layer_upper = str(pin.layer or "").upper()
            pad_idx = len(pad_features)
            pad_features.append(
                [
                    x_mm / max(board_span_x_mm, 1e-6),
                    y_mm / max(board_span_y_mm, 1e-6),
                    pin.local_dx_mm / max_span_mm,
                    pin.local_dy_mm / max_span_mm,
                    pin.source_x_mm / max(board_span_x_mm, 1e-6),
                    pin.source_y_mm / max(board_span_y_mm, 1e-6),
                    float(net_pin_count) / float(max(max_net_pin_count, 1)),
                    float(comp_pad_count) / float(max(max_component_pad_count, 1)),
                    1.0 if "TOP" in layer_upper else 0.0,
                    1.0 if "BOTTOM" in layer_upper else 0.0,
                ]
            )
            pad_component_edges.append((comp_idx, pad_idx))
            pad_net_edges.append((pad_idx, net_to_idx[pin.net_name]))
            row = int(np.floor(y_mm / max(board_span_y_mm, 1e-6) * grid_size))
            col = int(np.floor(x_mm / max(board_span_x_mm, 1e-6) * grid_size))
            pad_region_edges.append((pad_idx, _region_index(row, col, grid_size, region_grid)))
            net_to_pad_indices[pin.net_name].append(pad_idx)
            net_component_names[pin.net_name].add(comp_name)

    if pad_features:
        data["pad"].x = torch.tensor(pad_features, dtype=torch.float32)
    else:
        data["pad"].x = torch.zeros((0, len(PAD_FEATURE_NAMES)), dtype=torch.float32)

    net_features: list[list[float]] = []
    net_region_edges: list[tuple[int, int]] = []
    for net_name in net_names:
        pad_indices = net_to_pad_indices.get(net_name, [])
        comp_names = sorted(net_component_names.get(net_name, set()))
        if pad_indices:
            pad_xy = np.asarray([[pad_features[i][0], pad_features[i][1]] for i in pad_indices], dtype=np.float32)
            xs = pad_xy[:, 0] * board_span_x_mm
            ys = pad_xy[:, 1] * board_span_y_mm
            hpwl_mm = float((xs.max() - xs.min()) + (ys.max() - ys.min()))
            area_mm2 = float(max(xs.max() - xs.min(), 0.0) * max(ys.max() - ys.min(), 0.0))
            for region_id in _bbox_region_ids(
                float(xs.min()),
                float(ys.min()),
                float(xs.max()),
                float(ys.max()),
                board_span_x_mm,
                board_span_y_mm,
                region_grid,
            ):
                net_region_edges.append((net_to_idx[net_name], region_id))
        else:
            hpwl_mm = 0.0
            area_mm2 = 0.0
        route_meta = [component_route_meta.get(name, {}) for name in comp_names]
        mean_pad_density = float(np.mean([m.get("pad_density", 0.0) for m in route_meta])) if route_meta else 0.0
        mean_escape = float(np.mean([m.get("escape_pressure", 0.0) for m in route_meta])) if route_meta else 0.0
        types = {component_types.get(name, "Other") for name in comp_names}
        net_features.append(
            [
                float(len(pad_indices)) / float(max(max_net_pin_count, 1)),
                float(len(comp_names)) / float(max(len(component_names), 1)),
                hpwl_mm / max_span_mm,
                area_mm2 / board_area_mm2,
                min(1.0, mean_pad_density / 1.5),
                min(1.0, mean_escape / 20.0),
                1.0 if "IC" in types else 0.0,
                1.0 if "Connector" in types else 0.0,
            ]
        )

    if net_features:
        data["net"].x = torch.tensor(net_features, dtype=torch.float32)
    else:
        data["net"].x = torch.zeros((0, len(NET_FEATURE_NAMES)), dtype=torch.float32)

    valid = _block_mean(np.asarray(context["valid_mask"], dtype=np.float32), region_grid)
    keepout = _block_mean(np.asarray(context["keepout_mask"], dtype=np.float32), region_grid)
    occupancy = _block_mean(np.asarray(context["occupancy"], dtype=np.float32), region_grid)
    capacity = _block_mean(np.asarray(context["capacity"], dtype=np.float32), region_grid)
    demand = _block_mean(np.asarray(context["demand"], dtype=np.float32), region_grid)
    overflow = _block_mean(np.asarray(context["overflow"], dtype=np.float32), region_grid)
    overflow_max = _block_max(np.asarray(context["overflow"], dtype=np.float32), region_grid)

    region_features = []
    region_adj_edges = []
    for r in range(region_grid):
        for c in range(region_grid):
            region_features.append(
                [
                    (c + 0.5) / region_grid,
                    (r + 0.5) / region_grid,
                    float(valid[r, c]),
                    float(keepout[r, c]),
                    float(occupancy[r, c]),
                    float(capacity[r, c]),
                    float(demand[r, c]),
                    float(overflow[r, c]),
                    float(overflow_max[r, c]),
                    1.0 if r in {0, region_grid - 1} or c in {0, region_grid - 1} else 0.0,
                ]
            )
            here = r * region_grid + c
            for dr, dc in ((1, 0), (0, 1)):
                nr = r + dr
                nc = c + dc
                if nr < region_grid and nc < region_grid:
                    there = nr * region_grid + nc
                    region_adj_edges.extend([(here, there), (there, here)])
    data["region"].x = torch.tensor(region_features, dtype=torch.float32)

    component_region_edges: list[tuple[int, int]] = []
    for comp_name, comp_idx in component_to_idx.items():
        center = component_centers_mm.get(comp_name)
        route_meta = component_route_meta.get(comp_name, {})
        if center is None or not route_meta:
            continue
        half_w = float(route_meta.get("route_w_mm", 0.0)) / 2.0
        half_h = float(route_meta.get("route_h_mm", 0.0)) / 2.0
        for region_id in _bbox_region_ids(
            float(center[0] - half_w),
            float(center[1] - half_h),
            float(center[0] + half_w),
            float(center[1] + half_h),
            board_span_x_mm,
            board_span_y_mm,
            region_grid,
        ):
            component_region_edges.append((comp_idx, region_id))

    keepout_ratio_mean = float(keepout.mean()) if keepout.size else 0.0
    keepout_ratio_max = float(keepout.max()) if keepout.size else 0.0
    blocked_regions = np.argwhere(keepout > 0.01)
    blocked_fraction = float(len(blocked_regions)) / float(max(region_grid * region_grid, 1))
    data["keepout"].x = torch.tensor(
        [[keepout_ratio_mean, keepout_ratio_max, blocked_fraction, 1.0]],
        dtype=torch.float32,
    )
    keepout_region_edges = [(0, int(r * region_grid + c)) for r, c in blocked_regions]

    data["component", "has_pad", "pad"].edge_index = _edge_index(pad_component_edges)
    data["pad", "rev_has_pad", "component"].edge_index = _edge_index([(b, a) for a, b in pad_component_edges])
    data["pad", "belongs_to", "net"].edge_index = _edge_index(pad_net_edges)
    data["net", "rev_belongs_to", "pad"].edge_index = _edge_index([(b, a) for a, b in pad_net_edges])
    data["pad", "located_in", "region"].edge_index = _edge_index(pad_region_edges)
    data["region", "rev_located_in", "pad"].edge_index = _edge_index([(b, a) for a, b in pad_region_edges])
    data["component", "occupies", "region"].edge_index = _edge_index(component_region_edges)
    data["region", "rev_occupies", "component"].edge_index = _edge_index([(b, a) for a, b in component_region_edges])
    data["net", "projects_to", "region"].edge_index = _edge_index(net_region_edges)
    data["region", "rev_projects_to", "net"].edge_index = _edge_index([(b, a) for a, b in net_region_edges])
    data["region", "adjacent", "region"].edge_index = _edge_index(region_adj_edges)
    data["keepout", "blocks", "region"].edge_index = _edge_index(keepout_region_edges)
    data["region", "rev_blocks", "keepout"].edge_index = _edge_index([(b, a) for a, b in keepout_region_edges])

    data.region_grid = torch.tensor([region_grid], dtype=torch.long)
    return data


def hetero_manifest(region_grid: int) -> dict[str, Any]:
    out = dict(HETERO_GRAPH_METADATA)
    out["region_grid"] = int(region_grid)
    return out


def build_rl_physical_hetero_static(region_grid: int = 12) -> dict[str, Any]:
    """Build static tensors needed to recreate the physical hetero graph inside PPO."""
    metadata = build_component_net_metadata()
    component_names: list[str] = metadata["component_names"]
    component_to_idx = {name: idx for idx, name in enumerate(component_names)}
    design_graph = load_cached_design_rule_graph()
    route_table = build_route_static_feature_table()
    if route_table["component_names"] != component_names:
        raise ValueError("Route static feature order does not match component metadata order.")

    board_span_x_mm, board_span_y_mm = route_table["board_size_mm"]
    max_span_mm = max(float(board_span_x_mm), float(board_span_y_mm), 1e-6)
    board_area_mm2 = max(float(board_span_x_mm) * float(board_span_y_mm), 1e-6)

    net_names = sorted(design_graph.pads_by_net.keys())
    net_to_idx = {name: idx for idx, name in enumerate(net_names)}
    max_net_pin_count = max((len(pins) for pins in design_graph.pads_by_net.values()), default=1)
    max_component_pad_count = max((len(pins) for pins in design_graph.pads_by_component.values()), default=1)

    pad_component_idx: list[int] = []
    pad_net_idx: list[int] = []
    pad_static_features: list[list[float]] = []
    component_pad_edges: list[tuple[int, int]] = []
    pad_net_edges: list[tuple[int, int]] = []
    net_to_pad_indices: dict[int, list[int]] = defaultdict(list)
    net_component_names: dict[str, set[str]] = defaultdict(set)

    for comp_name in component_names:
        comp_idx = component_to_idx[comp_name]
        comp_pad_count = max(len(design_graph.pads_by_component.get(comp_name, [])), 1)
        for pin in design_graph.pads_by_component.get(comp_name, []):
            if pin.net_name not in net_to_idx:
                continue
            net_idx = net_to_idx[pin.net_name]
            layer_upper = str(pin.layer or "").upper()
            pad_idx = len(pad_static_features)
            pad_component_idx.append(comp_idx)
            pad_net_idx.append(net_idx)
            pad_static_features.append(
                [
                    pin.local_dx_mm / max_span_mm,
                    pin.local_dy_mm / max_span_mm,
                    pin.source_x_mm / max(float(board_span_x_mm), 1e-6),
                    pin.source_y_mm / max(float(board_span_y_mm), 1e-6),
                    float(len(design_graph.pads_by_net.get(pin.net_name, []))) / float(max(max_net_pin_count, 1)),
                    float(comp_pad_count) / float(max(max_component_pad_count, 1)),
                    1.0 if "TOP" in layer_upper else 0.0,
                    1.0 if "BOTTOM" in layer_upper else 0.0,
                ]
            )
            component_pad_edges.append((comp_idx, pad_idx))
            pad_net_edges.append((pad_idx, net_idx))
            net_to_pad_indices[net_idx].append(pad_idx)
            net_component_names[pin.net_name].add(comp_name)

    route_meta_by_name = {}
    try:
        from routability_metrics import load_component_catalog, _component_route_meta  # type: ignore

        catalog = load_component_catalog()
        route_meta_by_name = {
            name: _component_route_meta(dict(catalog.get(name, {}), refdes=name), catalog)
            for name in component_names
        }
    except Exception:
        route_meta_by_name = {}

    net_static_features: list[list[float]] = []
    for net_name in net_names:
        comp_names = sorted(net_component_names.get(net_name, set()))
        pins = design_graph.pads_by_net.get(net_name, [])
        if pins:
            xs = np.asarray([pin.source_x_mm for pin in pins], dtype=np.float32)
            ys = np.asarray([pin.source_y_mm for pin in pins], dtype=np.float32)
            hpwl_mm = float((xs.max() - xs.min()) + (ys.max() - ys.min()))
            area_mm2 = float(max(xs.max() - xs.min(), 0.0) * max(ys.max() - ys.min(), 0.0))
        else:
            hpwl_mm = 0.0
            area_mm2 = 0.0
        route_meta = [route_meta_by_name.get(name, {}) for name in comp_names]
        mean_pad_density = float(np.mean([m.get("pad_density", 0.0) for m in route_meta])) if route_meta else 0.0
        mean_escape = float(np.mean([m.get("escape_pressure", 0.0) for m in route_meta])) if route_meta else 0.0
        types = {design_graph.components.get(name, {}).get("type", "Other") for name in comp_names}
        net_static_features.append(
            [
                float(len(pins)) / float(max(max_net_pin_count, 1)),
                float(len(comp_names)) / float(max(len(component_names), 1)),
                hpwl_mm / max_span_mm,
                area_mm2 / board_area_mm2,
                min(1.0, mean_pad_density / 1.5),
                min(1.0, mean_escape / 20.0),
                1.0 if "IC" in types else 0.0,
                1.0 if "Connector" in types else 0.0,
            ]
        )

    region_grid = int(region_grid)
    keepout_region_mask = build_keepout_mask_for_grid(region_grid)
    region_features = []
    region_adj_edges = []
    for r in range(region_grid):
        for c in range(region_grid):
            region_features.append(
                [
                    (c + 0.5) / region_grid,
                    (r + 0.5) / region_grid,
                    float(keepout_region_mask[r, c]),
                    1.0 if r in {0, region_grid - 1} or c in {0, region_grid - 1} else 0.0,
                ]
            )
            here = r * region_grid + c
            for dr, dc in ((1, 0), (0, 1)):
                nr = r + dr
                nc = c + dc
                if nr < region_grid and nc < region_grid:
                    there = nr * region_grid + nc
                    region_adj_edges.extend([(here, there), (there, here)])

    blocked_regions = np.argwhere(keepout_region_mask > 0.01)
    keepout_region_edges = [(0, int(r * region_grid + c)) for r, c in blocked_regions]
    keepout_features = [
        [
            float(keepout_region_mask.mean()) if keepout_region_mask.size else 0.0,
            float(keepout_region_mask.max()) if keepout_region_mask.size else 0.0,
            float(len(blocked_regions)) / float(max(region_grid * region_grid, 1)),
            1.0,
        ]
    ]

    return {
        "schema_version": "rl_physical_hetero_static_v1",
        "component_names": component_names,
        "net_names": net_names,
        "region_grid": region_grid,
        "board_size_mm": [float(board_span_x_mm), float(board_span_y_mm)],
        "component_static_features": route_table["static_features"].astype(np.float32),
        "pad_component_idx": np.asarray(pad_component_idx, dtype=np.int64),
        "pad_net_idx": np.asarray(pad_net_idx, dtype=np.int64),
        "pad_static_features": np.asarray(pad_static_features, dtype=np.float32).reshape(-1, len(PAD_FEATURE_NAMES) - 2),
        "net_static_features": np.asarray(net_static_features, dtype=np.float32).reshape(-1, len(NET_FEATURE_NAMES)),
        "net_to_pad_indices": [net_to_pad_indices.get(i, []) for i in range(len(net_names))],
        "region_static_features": np.asarray(region_features, dtype=np.float32),
        "keepout_features": np.asarray(keepout_features, dtype=np.float32),
        "edge_index": {
            ("component", "has_pad", "pad"): np.asarray(component_pad_edges, dtype=np.int64).reshape(-1, 2),
            ("pad", "rev_has_pad", "component"): np.asarray([(b, a) for a, b in component_pad_edges], dtype=np.int64).reshape(-1, 2),
            ("pad", "belongs_to", "net"): np.asarray(pad_net_edges, dtype=np.int64).reshape(-1, 2),
            ("net", "rev_belongs_to", "pad"): np.asarray([(b, a) for a, b in pad_net_edges], dtype=np.int64).reshape(-1, 2),
            ("region", "adjacent", "region"): np.asarray(region_adj_edges, dtype=np.int64).reshape(-1, 2),
            ("keepout", "blocks", "region"): np.asarray(keepout_region_edges, dtype=np.int64).reshape(-1, 2),
            ("region", "rev_blocks", "keepout"): np.asarray([(b, a) for a, b in keepout_region_edges], dtype=np.int64).reshape(-1, 2),
        },
    }
