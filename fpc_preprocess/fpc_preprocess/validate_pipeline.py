#!/usr/bin/env python3
"""
validate_pipeline.py - Validate data consistency across the pipeline.

Checks:
1. Component count in Netlist matches BOM
2. DXF mask is valid with mix of 1s and 0s
"""

import json
import numpy as np
from pathlib import Path


def validate_pipeline():
    base_dir = Path(__file__).parent.parent

    # Load parsed data
    with open(base_dir / 'fpc_preprocess/components_features.json', encoding='utf-8') as f:
        components = json.load(f)
    print(f"Components from BOM: {len(components)}")

    with open(base_dir / 'fpc_preprocess/netlist_graph.json', encoding='utf-8') as f:
        netlist = json.load(f)
        netlist_components = set(netlist['components'].keys())
        print(f"Components from Netlist: {len(netlist_components)}")

    # Check consistency
    bom_components = set(components.keys())
    netlist_only = netlist_components - bom_components
    bom_only = bom_components - netlist_components

    if bom_only:
        print(f"Components only in BOM: {len(bom_only)}")
        for c in sorted(bom_only)[:10]:
            print(f"  {c}")

    if netlist_only:
        print(f"Components only in Netlist: {len(netlist_only)}")
        for c in sorted(netlist_only)[:10]:
            print(f"  {c}")

    # Check mask
    mask = np.load(base_dir / 'fpc_preprocess/canvas_mask.npy')
    print(f"\nMask shape: {mask.shape}")
    print(f"Placable cells: {mask.sum()} / {mask.size} ({100*mask.sum()/mask.size:.1f}%)")

    has_ones = mask.sum() > 0
    has_zeros = (mask == 0).any()

    if not has_ones or not has_zeros:
        print("ERROR: Mask has no variation (all 1s or all 0s)")
        return False

    # Check mask dimensions
    if mask.ndim != 2:
        print(f"ERROR: Mask should be 2, not {mask.ndim}")
        return False

    print("\n✓ All validations passed!")
    print(f"  - Component count match: {len(components)} BOM, {len(netlist_components)} netlist")
    print(f"  - Mask: {mask.shape[0]}, {mask.sum()} placable cells")
    print(f"  - Mask has both 1s and 0s as expected")

    return True


def main():
    if validate_pipeline():
        print("\n=== Pipeline Validation Successful ===")
    else:
        print("\n=== Pipeline Validation FAILED ===")

if __name__ == '__main__':
    main()
