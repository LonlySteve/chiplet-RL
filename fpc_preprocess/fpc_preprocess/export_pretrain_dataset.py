#!/usr/bin/env python3
"""
export_pretrain_dataset.py - Export scored placements to PyTorch format.

Converts placements_dataset.json into a format suitable for GNN encoder pretraining.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple


def load_scored_placements(base_dir: Path) -> List[Dict]:
    """Load placements dataset with HPWL scores."""
    with open(base_dir / 'fpc_preprocess/placements_dataset.json', encoding='utf-8') as f:
        data = json.load(f)

    placements = data['placements']
    print(f"Loaded {len(placements)} placements")

    return placements


def create_density_map(placements: List[Dict],
                       grid_size: Tuple[int, int] = (200, 200)) -> np.ndarray:
    """Create density heatmap of component placements."""
    density = np.zeros(grid_size, dtype=np.float32)

    for placement in placements:
        x = placement['x']
        y = placement['y']
        w = placement['w_px']
        h = placement['h_px']

        half_w = w // 2
        half_h = h // 2

        x_start = max(0, x - half_w)
        x_end = min(grid_size[1], x + half_w)
        y_start = max(0, y - half_h)
        y_end = min(grid_size[0], y + half_h)

        density[y_start:y_end, x_start:x_end] += 1

    if density.max() > 0:
        density = density / density.max()

    return density


def create_component_position_array(placements: List[Dict],
                                        grid_size: Tuple[int, int] = (200, 200),
                                        num_components: int = 112) -> np.ndarray:
    """Create array of component positions."""
    positions = np.zeros((num_components, 2), dtype=np.float32)

    sorted_placements = sorted(placements, key=lambda p: p['designator'])

    for i, placement in enumerate(sorted_placements):
        if i < num_components:
            positions[i, 0] = placement['x'] / grid_size[0]
            positions[i, 1] = placement['y'] / grid_size[1]

    return positions


def create_hpwl_label(placement: Dict, max_hpwl: float) -> np.ndarray:
    """Create normalized HPWL label for a placement."""
    hpwl = placement.get('hpwl_score', 0)
    if hpwl is None or hpwl == 0:
        return np.array([0.0])

    normalized = 1.0 - (hpwl / max_hpwl)
    return np.array([normalized])


def export_pretrain_dataset(placements: List[Dict],
                            grid_size: Tuple[int, int] = (200, 200),
                            num_components: int = 112,
                            max_hpwl: float = 10000.0) -> Dict:
    """Export placements to PyTorch format."""
    print(f"Exporting {len(placements)} placements to PyTorch format...")

    density_maps = []
    hpwl_labels = []
    component_positions = []

    for i, placement in enumerate(placements):
        density = create_density_map(placement['placements'], grid_size)
        density_maps.append(density)

        hpwl_label = create_hpwl_label(placement, max_hpwl)
        hpwl_labels.append(hpwl_label)

        comp_pos = create_component_position_array(placement['placements'], grid_size, num_components)
        component_positions.append(comp_pos)

        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{len(placements)}")

    return {
        'density_maps': np.array(density_maps),
        'hpwl_labels': np.array(hpwl_labels),
        'component_positions': np.array(component_positions),
        'metadata': {
            'num_samples': len(placements),
            'grid_size': grid_size,
            'num_components': num_components,
            'max_hpwl': max_hpwl
        }
    }


def save_npz(output_path: str, dataset: Dict):
    """Save dataset to .npz file."""
    np.savez(output_path,
        density_maps=dataset['density_maps'],
        hpwl_labels=dataset['hpwl_labels'],
        component_positions=dataset['component_positions'],
        metadata=dataset['metadata']
    )
    print(f"Dataset saved to: {output_path}")


def visualize_sample_placements(placements: List[Dict],
                                 mask: np.ndarray,
                                 output_path: str,
                                 n_samples: int = 3):
    """Visualize a few sample placements."""
    import matplotlib
    matplotlib.use('Agg')

    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(1, n_samples, figsize=(5 * n_samples, 4))

    for i in range(n_samples):
        ax = axes[i]

        ax.imshow(mask, cmap='gray', alpha=0.3)

        placement = placements[i]
        for comp in placement['placements']:
            x, y = comp['x'], comp['y']
            w, h = comp['w_px'], comp['h_px']

            rect = mpatches.Rectangle(
                (x - w//2, y - h//2), w, h,
                linewidth=1, edgecolor='blue', facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x, y, comp['designator'], fontsize=6, ha='center', va='bottom')

        hpwl = placement.get('hpwl_score', 0)
        ax.set_title(f"HPWL: {hpwl:.1f}" if hpwl else "no HPWL")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Sample placements saved to: {output_path}")
    plt.close()


def main():
    base_dir = Path(__file__).parent.parent

    grid_size = (200, 200)
    num_components = 112
    max_hpwl = 10000.0

    output_npz = base_dir / 'fpc_preprocess' / 'pretrain_data.npz'
    output_viz = base_dir / 'fpc_preprocess' / 'placement_samples.png'

    placements = load_scored_placements(base_dir)

    mask = np.load(base_dir / 'fpc_preprocess/canvas_mask.npy')

    dataset = export_pretrain_dataset(
        placements, grid_size, num_components, max_hpwl
    )

    print(f"\nDataset shapes:")
    print(f"  density_maps: {dataset['density_maps'].shape}")
    print(f"  hpwl_labels: {dataset['hpwl_labels'].shape}")
    print(f"  component_positions: {dataset['component_positions'].shape}")

    save_npz(str(output_npz), dataset)

    visualize_sample_placements(placements, mask, str(output_viz), n_samples=3)

    print(f"\n✓ Pretrain dataset exported successfully!")
    print(f"  Output: {output_npz}")
    print(f"  Visualization: {output_viz}")


if __name__ == '__main__':
    main()
