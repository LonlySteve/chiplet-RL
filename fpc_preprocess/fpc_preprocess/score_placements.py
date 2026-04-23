#!/usr/bin/env python3
"""
score_placements.py - Compute HPWL score for each placement.

HPWL (Half-Perimeter Wire Length) is the sum of the bounding box half-perimeters
of all nets in the netlist. Lower HPWL = better placement.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict


def load_data(base_dir: Path) -> Tuple[Dict, Dict]:
    """Load placements dataset and netlist graph."""
    with open(base_dir / 'fpc_preprocess/placements_dataset.json', encoding='utf-8') as f:
        placements_data = json.load(f)

    with open(base_dir / 'fpc_preprocess/netlist_graph.json', encoding='utf-8') as f:
        netlist = json.load(f)

    return placements_data, netlist


def build_component_positions(placements: List[Dict]) -> Dict:
    """Build a dict mapping designator to position."""
    return {p['designator']: (p['x'], p['y']) for p in placements}


def compute_net_hpwl(net_name: str, pins: List[Dict],
                    positions: Dict) -> float:
    """Compute HPWL for a single net."""
    # Get all component positions in this net
    component_coords = []

    for pin_info in pins:
        comp = pin_info['component']
        if comp in positions:
            x, y = positions[comp]
            component_coords.append((x, y))

    if len(component_coords) < 2:
        return 0.0  # No wire if only one component

    # Compute bounding box
    xs = [c[0] for c in component_coords]
    ys = [c[1] for c in component_coords]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # HPWL = half perimeter of bounding box
    hpwl = (max_x - min_x) + (max_y - min_y)

    return hpwl


def compute_placement_hpwl(placements: List[Dict],
                           netlist: Dict) -> float:
    """Compute total HPWL for a single placement."""
    positions = build_component_positions(placements)
    nets = netlist['nets']

    total_hpwl = 0.0

    for net_name, pins in nets.items():
        hpwl = compute_net_hpwl(net_name, pins, positions)
        total_hpwl += hpwl

    return total_hpwl


def compute_all_hpwl_scores(placements_data: Dict, netlist: Dict) -> List[float]:
    """Compute HPWL scores for all placements."""
    scores = []

    all_placements = placements_data['placements']

    print(f"Computing HPWL scores for {len(all_placements)} placements...")

    for i, placement in enumerate(all_placements):
        hpwl = compute_placement_hpwl(placement['placements'], netlist)
        scores.append(hpwl)

        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{len(all_placements)}")

    return scores


def normalize_scores(scores: List[float]) -> np.ndarray:
    """Normalize HPWL scores to [0, 1] range (lower is better, so invert)."""
    scores = np.array(scores)

    # Theoretical max HPWL = board diagonal
    board_size = 200 + 200  # Assuming 200x200 grid
    max_hpwl = board_size * 2.414  # sqrt(2) * 2

    # Normalize: score / max_hpwl, then invert (1 - normalized)
    normalized = 1 - (scores / max_hpwl)

    # Clip to [0, 1]
    normalized = np.clip(normalized, 0, 1)

    return normalized


def generate_score_distribution(scores: List[float], output_path: str):
    """Generate and save score distribution histogram."""
    import matplotlib
    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Raw HPWL distribution
    ax1 = axes[0]
    ax1.hist(scores, bins=50, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('HPWL Score')
    ax1.set_ylabel('Count')
    ax1.set_title('HPWL Score Distribution (Lower is Better)')

    # Normalized score distribution
    normalized = normalize_scores(scores)
    ax2 = axes[1]
    ax2.hist(normalized, bins=50, edgecolor='black', alpha=0.7, color='green')
    ax2.set_xlabel('Normalized Score (1 - HPWL/max)')
    ax2.set_ylabel('Count')
    ax2.set_title('Normalized Score Distribution (Higher is Better)')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Score distribution saved to: {output_path}")

    plt.close()


def main():
    base_dir = Path(__file__).parent.parent

    # Load data
    placements_data, netlist = load_data(base_dir)

    print(f"Loaded {len(placements_data['placements'])} placements")
    print(f"Netlist has {len(netlist['nets'])} nets")

    # Compute HPWL scores
    scores = compute_all_hpwl_scores(placements_data, netlist)

    print(f"\nHPWL Statistics:")
    print(f"  Min: {min(scores):.1f}")
    print(f"  Max: {max(scores):.1f}")
    print(f"  Mean: {np.mean(scores):.1f}")
    print(f"  Median: {np.median(scores):.1f}")
    print(f"  Std: {np.std(scores):.1f}")

    # Normalize scores
    normalized = normalize_scores(scores)

    print(f"\nNormalized Score Statistics:")
    print(f"  Min: {normalized.min():.3f}")
    print(f"  Max: {normalized.max():.3f}")
    print(f"  Mean: {normalized.mean():.3f}")

    # Add scores to placements data
    for i, placement in enumerate(placements_data['placements']):
        placement['hpwl_score'] = float(scores[i])
        placement['hpwl_normalized'] = float(normalized[i])

    # Save updated dataset
    output_path = base_dir / 'fpc_preprocess' / 'placements_dataset.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(placements_data, f, indent=2)

    print(f"\nUpdated dataset saved to: {output_path}")

    # Generate distribution plot
    plot_path = base_dir / 'fpc_preprocess' / 'hpwl_distribution.png'
    generate_score_distribution(scores, str(plot_path))


if __name__ == '__main__':
    main()
