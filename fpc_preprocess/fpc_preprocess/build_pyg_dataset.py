#!/usr/bin/env python3
"""
build_pyg_dataset.py - Convert placement data to PyTorch Geometric Data objects.

Converts pretrain_data.npz + netlist_graph.json + components_features.json
into a list of PyG Data objects for GNN training.
"""

import json
import numpy as np
import torch
from torch_geometric.data import Data
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm


def load_data(base_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict, Dict]:
    """Load all required data files."""
    # Load pretrain data
    pretrain = np.load(base_dir / 'fpc_preprocess' / 'pretrain_data.npz')
    density_maps = pretrain['density_maps']
    hpwl_labels = pretrain['hpwl_labels']
    component_positions = pretrain['component_positions']

    # Load netlist graph
    with open(base_dir / 'fpc_preprocess' / 'netlist_graph.json', encoding='utf-8') as f:
        netlist = json.load(f)

    # Load component features
    with open(base_dir / 'fpc_preprocess' / 'components_features.json', encoding='utf-8') as f:
        components = json.load(f)

    return density_maps, hpwl_labels, component_positions, netlist, components


def build_edge_index(netlist: Dict, component_list: List[str]) -> torch.Tensor:
    """Build edge index from netlist adjacency list."""
    # Create mapping from component name to index
    comp_to_idx = {name: idx for idx, name in enumerate(component_list)}

    edges = set()

    # Add edges from adjacency list
    adjacency = netlist.get('adjacency', {})
    for source, neighbors in adjacency.items():
        if source in comp_to_idx:
            source_idx = comp_to_idx[source]
            for neighbor in neighbors:
                if neighbor in comp_to_idx:
                    neighbor_idx = comp_to_idx[neighbor]
                    # Add bidirectional edges
                    edges.add((source_idx, neighbor_idx))
                    edges.add((neighbor_idx, source_idx))

    if len(edges) == 0:
        # Fallback: create a simple chain graph
        print("Warning: No edges found in netlist, creating chain graph")
        edge_list = [(i, i+1) for i in range(len(component_list)-1)]
        edge_list += [(i+1, i) for i in range(len(component_list)-1)]
    else:
        edge_list = list(edges)

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    return edge_index


def build_node_features(
    component_positions: np.ndarray,  # [num_samples, num_components, 2]
    components: Dict,
    component_list: List[str],
    sample_idx: int
) -> torch.Tensor:
    """Build node features for a single placement."""
    num_components = len(component_list)
    features = np.zeros((num_components, 6), dtype=np.float32)

    for i, comp_name in enumerate(component_list):
        comp_info = components.get(comp_name, {})

        # Position (normalized to [0, 1])
        pos = component_positions[sample_idx, i]
        features[i, 0] = pos[0]  # pos_x
        features[i, 1] = pos[1]  # pos_y

        # Dimensions (normalized)
        features[i, 2] = comp_info.get('width_mm', 1.0) / 10.0  # width (normalized)
        features[i, 3] = comp_info.get('length_mm', 1.0) / 10.0  # height (normalized)

        # Component type flags
        des = comp_name[0] if comp_name else ''
        features[i, 4] = 1.0 if des in ['U', 'Q', 'D'] else 0.0  # is_ic
        features[i, 5] = 1.0 if des in ['R', 'C', 'L'] else 0.0  # is_passive

    return torch.tensor(features, dtype=torch.float32)


def normalize_labels(hpwl_labels: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Normalize HPWL labels to [0, 1] using min-max scaling."""
    min_val = hpwl_labels.min()
    max_val = hpwl_labels.max()

    normalized = (hpwl_labels - min_val) / (max_val - min_val + 1e-8)
    return normalized, min_val, max_val


def build_pyg_dataset(
    density_maps: np.ndarray,
    hpwl_labels: np.ndarray,
    component_positions: np.ndarray,
    netlist: Dict,
    components: Dict
) -> List[Data]:
    """Build list of PyG Data objects."""
    # Get sorted component list for consistent ordering
    component_list = sorted(components.keys())
    num_samples = len(hpwl_labels)

    print(f"Building dataset with {num_samples} samples, {len(component_list)} components")

    # Build edge index (same for all samples)
    edge_index = build_edge_index(netlist, component_list)
    print(f"Edge index shape: {edge_index.shape}")

    # Normalize labels
    normalized_labels, label_min, label_max = normalize_labels(hpwl_labels)
    print(f"Label range: [{label_min:.2f}, {label_max:.2f}]")

    # Build Data objects
    dataset = []

    for i in tqdm(range(num_samples), desc="Building PyG dataset"):
        # Node features
        x = build_node_features(component_positions, components, component_list, i)

        # Label
        y = torch.tensor([normalized_labels[i, 0]], dtype=torch.float32)

        # Create Data object
        data = Data(x=x, edge_index=edge_index, y=y)
        dataset.append(data)

    return dataset, label_min, label_max


def save_dataset(dataset: List[Data], output_path: str, metadata: Dict):
    """Save dataset to file."""
    torch.save({
        'data': dataset,
        'metadata': metadata
    }, output_path)
    print(f"Dataset saved to: {output_path}")


def main():
    base_dir = Path(__file__).parent.parent

    # Load data
    print("Loading data...")
    density_maps, hpwl_labels, component_positions, netlist, components = load_data(base_dir)

    print(f"Density maps shape: {density_maps.shape}")
    print(f"HPWL labels shape: {hpwl_labels.shape}")
    print(f"Component positions shape: {component_positions.shape}")
    print(f"Number of components: {len(components)}")

    # Build PyG dataset
    dataset, label_min, label_max = build_pyg_dataset(
        density_maps, hpwl_labels, component_positions, netlist, components
    )

    # Verify
    print(f"\nDataset size: {len(dataset)}")
    print(f"Sample data shapes:")
    print(f"  x: {dataset[0].x.shape}")
    print(f"  edge_index: {dataset[0].edge_index.shape}")
    print(f"  y: {dataset[0].y.shape}")

    # Save dataset
    output_path = base_dir / 'fpc_preprocess' / 'pyg_dataset.pt'
    metadata = {
        'num_samples': len(dataset),
        'num_components': dataset[0].x.shape[0],
        'num_edges': dataset[0].edge_index.shape[1],
        'label_min': float(label_min),
        'label_max': float(label_max)
    }
    save_dataset(dataset, str(output_path), metadata)


if __name__ == '__main__':
    main()
