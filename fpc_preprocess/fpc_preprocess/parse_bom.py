#!/usr/bin/env python3
"""
parse_bom.py - Parse BOM Excel file to extract component geometries.

Input: wandai_data/BOM_HW_V2.4_HW_V2.4_2026-03-27.xlsx
Output: fpc_preprocess/components_features.json

Maps Designator (e.g., C34, ANT1) to [Length, Width, Height] in mm.
Uses footprint package size as heuristic fallback when explicit dimensions are missing.
"""

import json
import pandas as pd
from pathlib import Path
import re


# Standard IPC footprint dimensions (Length x Width x Height in mm)
FOOTPRINT_DIMS = {
    # Imperial codes (0201, 0402, 0603, etc.)
    '0201': (0.6, 0.3, 0.25),
    '0402': (1.0, 0.5, 0.35),
    '0603': (1.6, 0.8, 0.45),
    '0805': (2.0, 1.25, 0.5),
    '1206': (3.2, 1.6, 0.55),
    '1210': (3.2, 2.5, 0.55),
    '2012': (2.0, 1.25, 0.5),  # Metric equivalent of 0805
    '3216': (3.2, 1.6, 0.55),  # Metric equivalent of 1206

    # Common IC packages
    'SOT23': (2.9, 1.3, 1.0),
    'SOT323': (2.0, 1.25, 0.85),
    'SOT353': (2.0, 1.25, 0.7),
    'SOT363': (2.0, 1.25, 0.6),
    'SOT563': (1.6, 0.8, 0.5),
    'SOT723': (1.2, 0.8, 0.5),
    'SOT89': (4.5, 2.5, 1.5),

    # SOP/SOIC packages
    'SOP8': (5.0, 4.0, 1.27),
    'SOP16': (10.0, 4.0, 1.27),
    'MSOP8': (3.0, 3.0, 0.85),
    'TSSOP8': (3.0, 4.4, 0.9),

    # QFN/DFN
    'QFN16': (3.0, 3.0, 0.75),
    'QFN24': (4.0, 4.0, 0.75),
    'DFN8': (2.0, 2.0, 0.6),

    # BGA/LGA
    'LGA16': (3.0, 3.0, 0.6),
    'BGA153': (12.0, 12.0, 1.0),

    # Special footprints
    'ANT': (10.0, 5.0, 0.5),  # Antenna
    'USB': (8.0, 5.0, 2.5),   # USB connector
    'LED0603': (1.6, 0.8, 0.6),
}


def extract_footprint_code(footprint: str) -> str:
    """Extract standard footprint code from footprint string."""
    if not footprint or pd.isna(footprint):
        return ''

    footprint = str(footprint).upper()

    # Try to find standard codes (0201, 0402, etc.) - 4 digit pattern
    match = re.search(r'[RC]?(\d{4})', footprint)
    if match:
        return match.group(1)

    # Try SOT codes
    match = re.search(r'SOT[-_]?(\d+)', footprint)
    if match:
        return f'SOT{match.group(1)}'

    # Try DFN/QFN codes
    match = re.search(r'(DFN|QFN|LGA|BGA)(\d+)', footprint)
    if match:
        return f'{match.group(1)}{match.group(2)}'

    # Try SOP codes
    match = re.search(r'(SOP|SOIC|TSSOP|MSOP)(\d+)?', footprint)
    if match:
        code = match.group(1)
        num = match.group(2) or ''
        return f'{code}{num}'

    # Clean up footprint name
    clean = footprint.split(':')[-1].split('_')[0]
    clean = clean.replace('-', '').replace(' ', '')

    return clean


def get_dimensions_from_footprint(footprint: str) -> tuple:
    """Get (length, width, height) from footprint string."""
    code = extract_footprint_code(footprint)

    # Direct lookup
    if code in FOOTPRINT_DIMS:
        return FOOTPRINT_DIMS[code]

    # Try partial match
    for key, dims in FOOTPRINT_DIMS.items():
        if key in code or code in key:
            return dims

    # Default small SMD component
    return (1.0, 0.5, 0.3)


def parse_dimension(value) -> float:
    """Parse dimension value, handling units and NaN."""
    if pd.isna(value):
        return None

    value_str = str(value).strip().lower()

    # Extract numeric part
    match = re.search(r'([\d.]+)', value_str)
    if not match:
        return None

    num = float(match.group(1))

    # Convert units to mm
    if 'um' in value_str or 'μm' in value_str:
        num /= 1000
    elif 'cm' in value_str:
        num *= 10
    elif 'in' in value_str or '"' in value_str:
        num *= 25.4

    return num


def parse_bom(bom_path: str, output_path: str) -> dict:
    """Parse BOM Excel and return component features dictionary."""
    df = pd.read_excel(bom_path)

    components = {}

    for _, row in df.iterrows():
        designators = str(row.get('Designator', '')).split(',')
        footprint = row.get('Footprint', '')

        # Try explicit dimensions first
        length = parse_dimension(row.get('Length'))
        width = parse_dimension(row.get('Width'))
        height = parse_dimension(row.get('Height'))

        # If any dimension is missing, use footprint heuristic
        if length is None or width is None or height is None:
            length, width, height = get_dimensions_from_footprint(footprint)
        else:
            length = float(length)
            width = float(width)
            height = float(height)

        for des in designators:
            des = des.strip()
            if not des:
                continue

            components[des] = {
                'length_mm': round(length, 3),
                'width_mm': round(width, 3),
                'height_mm': round(height, 3),
                'footprint': str(footprint) if pd.notna(footprint) else '',
                'value': str(row.get('Value', '')) if pd.notna(row.get('Value', '')) else ''
            }

    # Save to JSON
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(components, f, indent=2, ensure_ascii=False)

    return components


def main():
    base_dir = Path(__file__).parent.parent
    bom_path = base_dir / 'wandai_data' / 'BOM_HW_V2.4_HW_V2.4_2026-03-27.xlsx'
    output_path = base_dir / 'fpc_preprocess' / 'components_features.json'

    print(f"Parsing BOM: {bom_path}")
    components = parse_bom(str(bom_path), str(output_path))

    print(f"\nExtracted {len(components)} components")
    print(f"Output saved to: {output_path}")

    # Print sample
    print("\nSample components:")
    for i, (des, info) in enumerate(list(components.items())[:5]):
        print(f"  {des}: {info['length_mm']}x{info['width_mm']}x{info['height_mm']} mm "
              f"(footprint: {info['footprint']})")

    # Statistics
    footprints = {}
    for info in components.values():
        fp = info['footprint'] or 'unknown'
        footprints[fp] = footprints.get(fp, 0) + 1

    print(f"\nFootprint distribution (top 10):")
    for fp, count in sorted(footprints.items(), key=lambda x: -x[1])[:10]:
        print(f"  {fp}: {count}")


if __name__ == '__main__':
    main()
