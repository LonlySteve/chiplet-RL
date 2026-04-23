#!/usr/bin/env python3
"""
random_placer.py - Generate random legal component placements on FPC canvas.

Generates N placements where all 112 components are placed without overlap
and within the valid mask region.
"""

import json
import numpy as np
from pathlib import Path
import random
from typing import Dict, List, Tuple


def load_data(base_dir: Path) -> Tuple[Dict, np.ndarray, Dict]:
    """Load components, mask, and metadata."""
    with open(base_dir / 'fpc_preprocess/components_features.json', encoding='utf-8') as f:
        components = json.load(f)

    mask = np.load(base_dir / 'fpc_preprocess/canvas_mask.npy')

    with open(base_dir / 'fpc_preprocess/canvas_mask.json', encoding='utf-8') as f:
        meta = json.load(f)

    return components, mask, meta


def mm_to_pixels(length_mm: float, width_mm: float, scale: float) -> Tuple[int, int]:
    """Convert mm dimensions to pixel dimensions."""
    length_px = int(np.ceil(length_mm * scale))
    width_px = int(np.ceil(width_mm * scale))
    return max(length_px, 1), max(width_px, 1)


def check_overlap(rect1: Tuple[int, int, int, int], rect2: Tuple[int, int, int, int]) -> bool:
    """Check if two rectangles overlap. rect = (x, y, w, h)."""
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2

    # No overlap if one is to left of or above/below
    if x1 + w1 <= x2 or x2 + w2 <= x1:
        return False
    if y1 + h1 <= y2 or y2 + h2 <= y1:
        return False
    return True


def is_within_mask(x: int, y: int, w: int, h: int, mask: np.ndarray) -> bool:
    """Check if component bounding box is within the valid mask region."""
    # Check all four corners
    half_w = w // 2
    half_h = h // 2

    corners = [
        (x - half_w, y - half_h),
        (x + half_w, y - half_h),
        (x - half_w, y + half_h),
        (x + half_w, y + half_h),
    ]

    for cx, cy in corners:
        if cx < 0 or cx >= mask.shape[1] or cy < 0 or cy >= mask.shape[0]:
            return False
        if mask[int(cy), int(cx)] == 0:
            return False

    return True


def generate_single_placement(
    components: Dict,
    mask: np.ndarray,
    meta: Dict,
    placed_positions: set,
    max_attempts: int = 100
) -> Tuple[Dict, bool]:
    """Try to place a random component in a valid position."""
    # Get unplaced components
    unplaced = [c for c in components if c not in placed_positions]
    if not unplaced:
        return None, False

    component_name = random.choice(unplaced)
    comp = components[component_name]

    # Convert dimensions
    w_mm = comp['width_mm']
    h_mm = comp['length_mm']
    w_px, h_px = mm_to_pixels(w_mm, h_mm, meta['scale'])

    # Try to find valid position
    for attempt in range(max_attempts):
        # Random position (center)
        x = random.randint(w_px, mask.shape[1] - w_px)
        y = random.randint(h_px, mask.shape[0] - h_px)

        # Check if within mask
        if not is_within_mask(x, y, w_px, h_px, mask):
            continue

        # Check overlap with already placed positions
        overlap = False
        for (px, py, pw, ph) in placed_positions.values():
            if check_overlap((x, y, w_px, h_px), (px, py, pw, ph)):
                overlap = True
                break

        if not overlap:
            placement = {
                'designator': component_name,
                'x': x,
                'y': y,
                'w_px': w_px,
                'h_px': h_px,
                'w_mm': w_mm,
                'h_mm': h_mm
            }
            return placement, True

    return None, False


def generate_full_placement(
    components: Dict,
    mask: np.ndarray,
    meta: Dict,
    max_attempts: int = 100
) -> Dict:
    """Generate one complete placement with all 112 components."""
    placements = []
    placed_positions = {}  # designator -> (x, y, w, h)

    unplaced = set(components.keys())
    failed = set()  # Track components that failed to place

    while unplaced and len(failed) < len(components):
        # Pick a random component
        component_name = random.choice(list(unplaced))
        comp = components[component_name]

        w_mm = comp['width_mm']
        h_mm = comp['length_mm']
        w_px, h_px = mm_to_pixels(w_mm, h_mm, meta['scale'])

        # Try to find valid position
        placed = False
        for _ in range(max_attempts):
            x = random.randint(w_px, mask.shape[1] - w_px)
            y = random.randint(h_px, mask.shape[0] - h_px)

            if not is_within_mask(x, y, w_px, h_px, mask):
                continue

            # Check overlap
            overlap = False
            for (px, py, pw, ph) in placed_positions.values():
                if check_overlap((x, y, w_px, h_px), (px, py, pw, ph)):
                    overlap = True
                    break

            if not overlap:
                placements.append({
                    'designator': component_name,
                    'x': x,
                    'y': y,
                    'w_px': w_px,
                    'h_px': h_px,
                    'w_mm': w_mm,
                    'h_mm': h_mm
                })
                placed_positions[component_name] = (x, y, w_px, h_px)
                unplaced.remove(component_name)
                placed = True
                break

        if not placed:
            # Mark as failed and remove from unplaced to avoid infinite loop
            unplaced.remove(component_name)
            failed.add(component_name)

    return {
        'placements': placements,
        'metadata': {
            'valid_count': len(placements),
            'failed_count': len(failed),
            'grid_size': list(mask.shape),
            'scale': meta['scale'],
            'board_size_mm': meta['board_size_mm']
        }
    }


def generate_n_placements(
    components: Dict,
    mask: np.ndarray,
    meta: Dict,
    n_placements: int = 10000,
    max_attempts: int = 100
) -> Dict:
    """Generate N complete random placements."""
    all_placements = []

    print(f"Generating {n_placements} complete placements...")

    for i in range(n_placements):
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{n_placements}")

        result = generate_full_placement(components, mask, meta, max_attempts)

        if result['metadata']['valid_count'] == len(components):
            all_placements.append(result)

        else:
            print(f"  Placement {i+1} incomplete: {result['metadata']['valid_count']}/{len(components)} components")

    return {
        'placements': all_placements,
        'metadata': {
            'total_generated': n_placements,
            'complete_count': len(all_placements),
            'grid_size': list(mask.shape),
            'scale': meta['scale'],
            'board_size_mm': meta['board_size_mm']
        }
    }


def main():
    base_dir = Path(__file__).parent.parent

    # Load data
    components, mask, meta = load_data(base_dir)
    print(f"Loaded {len(components)} components")
    print(f"Mask shape: {mask.shape}")
    print(f"Board size: {meta['board_size_mm'][0]:.1f} x {meta['board_size_mm'][1]:.1f} mm")
    print(f"Scale: {meta['scale']:.2f} pixels/mm")

    # Generate placements
    n_placements = 10000  # Full dataset generation
    output_path = base_dir / 'fpc_preprocess' / 'placements_dataset.json'

    print(f"\nGenerating {n_placements} complete placements...")
    result = generate_n_placements(components, mask, meta, n_placements)

    print(f"\nComplete placements: {result['metadata']['complete_count']}/{n_placements}")

    # Save results
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f"Output saved to: {output_path}")

    # Print sample
    print("\nSample placement (first one):")
    if result['placements']:
        p = result['placements'][0]
        print(f"  Total components: {len(p['placements'])}")
        for comp in p['placements'][:5]:
            print(f"    {comp['designator']}: ({comp['x']}, {comp['y']}), {comp['w_px']}x{comp['h_px']} px")


if __name__ == '__main__':
    main()
