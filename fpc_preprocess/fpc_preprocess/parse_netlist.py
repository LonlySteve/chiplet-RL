#!/usr/bin/env python3
"""
parse_netlist.py - Parse Protel 2.0 format netlist to build connectivity graph.

Input: wandai_data/Netlist_HW_V2.4_2026-03-27.net
Output: fpc_preprocess/netlist_graph.json

Builds a graph of component connections from the netlist.
"""

import json
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def parse_protel_netlist(netlist_path: str) -> Tuple[Dict, Dict, List]:
    """
    Parse Protel 2.0 netlist file.

    Returns:
        components: dict mapping designator to component info
        nets: dict mapping net name to list of connected pins
        edges: list of (component1, component2, net_name) tuples
    """
    with open(netlist_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    components = {}
    nets = {}
    edges = []

    # Parse component definitions [...]
    # Each component block starts with [ and ends with ]
    component_pattern = re.compile(
        r'\[\s*DESIGNATOR\s*(\S+)\s*FOOTPRINT\s*([^\n]+)\s*',
        re.MULTILINE
    )

    for match in component_pattern.finditer(content):
        designator = match.group(1).strip()
        footprint = match.group(2).strip()

        components[designator] = {
            'footprint': footprint
        }

    # Parse net connections (...)
    # Format: ( NET_NAME\n PIN1 PARTTYPE Passive\n PIN2 PARTTYPE Passive\n ... )
    net_pattern = re.compile(
        r'\(\s*\n?\s*(\S[^\n]*)\s*\n((?:\s*\S+\s+\S+\s+Passive\s*\n?)+)\)',
        re.MULTILINE
    )

    for match in net_pattern.finditer(content):
        net_name = match.group(1).strip()
        pins_block = match.group(2)

        # Parse connected pins
        connected_pins = []
        pin_pattern = re.compile(r'(\S+)-(\d+)\s+\S+\s+Passive')

        for pin_match in pin_pattern.finditer(pins_block):
            component = pin_match.group(1)
            pin_num = pin_match.group(2)
            connected_pins.append({
                'component': component,
                'pin': pin_num
            })

        if len(connected_pins) >= 2:
            nets[net_name] = connected_pins

            # Generate edges between all connected components
            for i in range(len(connected_pins)):
                for j in range(i + 1, len(connected_pins)):
                    comp1 = connected_pins[i]['component']
                    comp2 = connected_pins[j]['component']
                    if comp1 != comp2:
                        edges.append({
                            'source': comp1,
                            'target': comp2,
                            'net': net_name
                        })

    return components, nets, edges


def build_adjacency_list(edges: List[dict]) -> Dict[str, Set[str]]:
    """Build adjacency list from edges."""
    adj = defaultdict(set)
    for edge in edges:
        adj[edge['source']].add(edge['target'])
        adj[edge['target']].add(edge['source'])
    return dict(adj)


def save_netlist_graph(components: Dict, nets: Dict, edges: List, output_path: str):
    """Save the parsed netlist graph to JSON."""
    adjacency = build_adjacency_list(edges)

    # Convert sets to lists for JSON serialization
    adjacency_json = {k: list(v) for k, v in adjacency.items()}

    graph_data = {
        'components': components,
        'nets': nets,
        'edges': edges,
        'adjacency': adjacency_json,
        'statistics': {
            'total_components': len(components),
            'total_nets': len(nets),
            'total_edges': len(edges)
        }
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)

    return graph_data


def main():
    base_dir = Path(__file__).parent.parent
    netlist_path = base_dir / 'wandai_data' / 'Netlist_HW_V2.4_2026-03-27.net'
    output_path = base_dir / 'fpc_preprocess' / 'netlist_graph.json'

    print(f"Parsing netlist: {netlist_path}")
    components, nets, edges = parse_protel_netlist(str(netlist_path))

    print(f"\nFound {len(components)} components, {len(nets)} nets, {len(edges)} edges")

    graph_data = save_netlist_graph(components, nets, edges, str(output_path))
    print(f"Output saved to: {output_path}")

    # Print sample
    print("\nSample components:")
    for i, (des, info) in enumerate(list(components.items())[:5]):
        print(f"  {des}: {info['footprint']}")

    print("\nSample nets:")
    for i, (net_name, pins) in enumerate(list(nets.items())[:5]):
        pin_strs = [f"{p['component']}-{p['pin']}" for p in pins[:4]]
        print(f"  {net_name}: {', '.join(pin_strs)}{'...' if len(pins) > 4 else ''}")

    print("\nSample edges:")
    for i, edge in enumerate(edges[:5]):
        print(f"  {edge['source']} <-> {edge['target']} (net: {edge['net']})")

    # Connectivity statistics
    degrees = [len(v) for v in graph_data['adjacency'].values()]
    if degrees:
        print(f"\nConnectivity statistics:")
        print(f"  Avg degree: {sum(degrees)/len(degrees):.2f}")
        print(f"  Max degree: {max(degrees)}")
        print(f"  Min degree: {min(degrees)}")


if __name__ == '__main__':
    main()
