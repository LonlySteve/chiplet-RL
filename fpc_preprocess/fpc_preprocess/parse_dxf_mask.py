#!/usr/bin/env python3
"""
parse_dxf_mask.py - Convert DXF board outline to RL grid mask.

Input: wandai_data/DXF_HW_V2.4_2026-03-27_AutoCAD2007.dxf
Output: fpc_preprocess/canvas_mask.npy

Creates a binary numpy matrix where 1 = placable FPC area, 0 = forbidden region.
Uses Board-Outline-Layer to determine the FPC boundary.
"""

import numpy as np
import ezdxf
from PIL import Image, ImageDraw
from pathlib import Path
from typing import List, Tuple
import json


def extract_board_outline_polylines(dxf_path: str) -> List[List[Tuple[float, float]]]:
    """Extract all polylines from Board-Outline-Layer."""
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()

    polylines = []
    for entity in msp.query('LWPOLYLINE'):
        if hasattr(entity.dxf, 'layer') and 'Board-Outline' in entity.dxf.layer:
            points = [(pt[0], pt[1]) for pt in entity.get_points()]
            if len(points) >= 2:
                polylines.append(points)

    return polylines


def connect_polylines_to_boundary(polylines: List[List[Tuple[float, float]]],
                                   tolerance: float = 0.1) -> List[Tuple[float, float]]:
    """
    Connect separate polyline segments into a single closed boundary.
    Uses endpoint matching to chain segments together.
    """
    if not polylines:
        return []

    # Flatten all segments with their endpoints
    segments = []
    for poly in polylines:
        for i in range(len(poly) - 1):
            segments.append((poly[i], poly[i + 1]))

    if not segments:
        return []

    # Greedy algorithm to connect segments
    used = [False] * len(segments)
    boundary = [segments[0][0], segments[0][1]]
    used[0] = True

    def dist(p1, p2):
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5

    def find_nearest_unused(point):
        best_idx = -1
        best_dist = float('inf')
        best_reversed = False
        for i, (p1, p2) in enumerate(segments):
            if used[i]:
                continue
            d1 = dist(point, p1)
            d2 = dist(point, p2)
            if d1 < best_dist:
                best_dist = d1
                best_idx = i
                best_reversed = False
            if d2 < best_dist:
                best_dist = d2
                best_idx = i
                best_reversed = True
        return best_idx, best_reversed, best_dist

    # Try to connect from the end
    while True:
        idx, reversed_seg, d = find_nearest_unused(boundary[-1])
        if idx < 0 or d > tolerance:
            break
        used[idx] = True
        p1, p2 = segments[idx]
        if reversed_seg:
            boundary.append(p1)
        else:
            boundary.append(p2)

    # Try to connect from the start
    while True:
        idx, reversed_seg, d = find_nearest_unused(boundary[0])
        if idx < 0 or d > tolerance:
            break
        used[idx] = True
        p1, p2 = segments[idx]
        if reversed_seg:
            boundary.insert(0, p2)
        else:
            boundary.insert(0, p1)

    return boundary


def get_bounding_box(points: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    """Get bounding box (min_x, min_y, max_x, max_y)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def create_mask_from_boundary(boundary: List[Tuple[float, float]],
                               grid_size: Tuple[int, int] = (200, 200),
                               padding: int = 5) -> np.ndarray:
    """
    Create binary mask from boundary polygon.

    Args:
        boundary: List of (x, y) coordinates defining the polygon
        grid_size: (width, height) of output grid
        padding: Pixels to pad around the boundary

    Returns:
        Binary numpy array (1 = placable, 0 = forbidden)
    """
    if len(boundary) < 3:
        raise ValueError("Boundary must have at least 3 points")

    # Get bounds
    min_x, min_y, max_x, max_y = get_bounding_box(boundary)
    width_mm = max_x - min_x
    height_mm = max_y - min_y

    # Calculate scale
    grid_w, grid_h = grid_size
    scale_x = (grid_w - 2 * padding) / width_mm
    scale_y = (grid_h - 2 * padding) / height_mm
    scale = min(scale_x, scale_y)

    # Transform points to grid coordinates
    def transform(p):
        x = (p[0] - min_x) * scale + padding
        y = (p[1] - min_y) * scale + padding
        # Flip Y axis (DXF Y-up, image Y-down)
        y = grid_h - y
        return (int(x), int(y))

    grid_boundary = [transform(p) for p in boundary]

    # Create mask using PIL
    img = Image.new('L', (grid_w, grid_h), 0)
    draw = ImageDraw.Draw(img)
    draw.polygon(grid_boundary, fill=1)

    mask = np.array(img, dtype=np.uint8)

    return mask, {
        'scale': scale,
        'offset_mm': (min_x, min_y),
        'grid_size': grid_size,
        'board_size_mm': (width_mm, height_mm)
    }


def parse_dxf_mask(dxf_path: str, output_path: str,
                   grid_size: Tuple[int, int] = (200, 200)) -> np.ndarray:
    """
    Parse DXF and create board mask.

    Args:
        dxf_path: Path to DXF file
        output_path: Path to save .npy mask
        grid_size: Output grid dimensions

    Returns:
        Binary mask array
    """
    print(f"Reading DXF: {dxf_path}")

    # Extract polylines
    polylines = extract_board_outline_polylines(dxf_path)
    print(f"Found {len(polylines)} board outline polylines")

    # Connect to boundary
    boundary = connect_polylines_to_boundary(polylines)
    print(f"Connected boundary: {len(boundary)} points")

    if len(boundary) < 3:
        raise ValueError("Could not form valid boundary from DXF")

    # Create mask
    mask, meta = create_mask_from_boundary(boundary, grid_size)

    # Save mask
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, mask)

    # Save metadata
    meta_path = output_path.with_suffix('.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    return mask, meta


def visualize_mask(mask: np.ndarray, output_path: str = None):
    """Create PNG visualization of mask."""
    img = Image.fromarray(mask * 255)
    if output_path:
        img.save(output_path)
        print(f"Visualization saved to: {output_path}")
    return img


def main():
    base_dir = Path(__file__).parent.parent
    dxf_path = base_dir / 'wandai_data' / 'DXF_HW_V2.4_2026-03-27_AutoCAD2007.dxf'
    output_path = base_dir / 'fpc_preprocess' / 'canvas_mask.npy'
    viz_path = base_dir / 'fpc_preprocess' / 'canvas_mask_preview.png'

    mask, meta = parse_dxf_mask(str(dxf_path), str(output_path), grid_size=(200, 200))

    print(f"\nMask shape: {mask.shape}")
    print(f"Placable cells: {mask.sum()} / {mask.size} ({100*mask.sum()/mask.size:.1f}%)")
    print(f"Board size: {meta['board_size_mm'][0]:.2f} x {meta['board_size_mm'][1]:.2f} mm")
    print(f"Scale: {meta['scale']:.2f} pixels/mm")
    print(f"Output saved to: {output_path}")

    # Create visualization
    visualize_mask(mask, str(viz_path))


if __name__ == '__main__':
    main()
