"""
Scaffold CLI for generating Phase 4 bending load cases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from stress_pipeline_common import DEFAULT_PIPELINE_ROOT, utc_now, write_csv, write_json


LOAD_FIELDS = [
    "load_id",
    "load_family",
    "k_x_1_per_mm",
    "k_y_1_per_mm",
    "bc_type",
    "t_sub_scale",
    "E_sub_scale",
    "E_pkg_scale",
    "load_group",
    "notes",
]


def generate_group(group: str, count: int, start_idx: int) -> list[dict]:
    """Generate simple, deterministic scaffold load cases."""
    rows = []
    for i in range(count):
        idx = start_idx + i
        if group == "typical":
            rows.append(
                {
                    "load_id": f"load_typ_{idx:03d}",
                    "load_family": "bending",
                    "k_x_1_per_mm": f"{0.08 + 0.02 * (i % 3):.4f}",
                    "k_y_1_per_mm": f"{0.00 + 0.01 * (i % 2):.4f}",
                    "bc_type": "two_edge_clamped",
                    "t_sub_scale": f"{1.00:.3f}",
                    "E_sub_scale": f"{1.00:.3f}",
                    "E_pkg_scale": f"{1.00:.3f}",
                    "load_group": group,
                    "notes": "scaffold typical bending case",
                }
            )
        elif group == "extreme":
            rows.append(
                {
                    "load_id": f"load_ext_{idx:03d}",
                    "load_family": "bending",
                    "k_x_1_per_mm": f"{0.16 + 0.03 * (i % 3):.4f}",
                    "k_y_1_per_mm": f"{0.04 + 0.02 * (i % 2):.4f}",
                    "bc_type": "one_edge_clamped",
                    "t_sub_scale": f"{0.95:.3f}",
                    "E_sub_scale": f"{1.00:.3f}",
                    "E_pkg_scale": f"{1.10:.3f}",
                    "load_group": group,
                    "notes": "scaffold extreme bending case",
                }
            )
        else:
            rows.append(
                {
                    "load_id": f"load_per_{idx:03d}",
                    "load_family": "bending",
                    "k_x_1_per_mm": f"{0.10 + 0.01 * (i % 4):.4f}",
                    "k_y_1_per_mm": f"{0.01 * (i % 3):.4f}",
                    "bc_type": "four_corner_support",
                    "t_sub_scale": f"{0.97 + 0.02 * (i % 3):.3f}",
                    "E_sub_scale": f"{0.95 + 0.05 * (i % 3):.3f}",
                    "E_pkg_scale": f"{0.90 + 0.05 * (i % 4):.3f}",
                    "load_group": group,
                    "notes": "scaffold perturbation bending case",
                }
            )
    return rows


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Generate placeholder load cases.")
    p.add_argument("--profile", default="bending_v1", help="Load profile name.")
    p.add_argument("--num-typical", type=int, default=6, help="Typical case count.")
    p.add_argument("--num-extreme", type=int, default=3, help="Extreme case count.")
    p.add_argument("--num-perturb", type=int, default=3, help="Perturbation case count.")
    p.add_argument(
        "--out",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "load_cases" / "load_cases.csv"),
        help="Output CSV path.",
    )
    return p


def main() -> None:
    args = make_parser().parse_args()

    rows = []
    rows.extend(generate_group("typical", args.num_typical, 1))
    rows.extend(generate_group("extreme", args.num_extreme, 1))
    rows.extend(generate_group("perturb", args.num_perturb, 1))

    out_path = Path(args.out)
    write_csv(out_path, LOAD_FIELDS, rows)
    manifest = {
        "schema_version": "load_case_manifest_v1",
        "created_at": utc_now(),
        "profile": args.profile,
        "counts": {
            "typical": args.num_typical,
            "extreme": args.num_extreme,
            "perturb": args.num_perturb,
        },
        "num_cases": len(rows),
        "out_path": str(out_path),
        "is_placeholder_export": True,
    }
    write_json(out_path.with_name("load_case_manifest.json"), manifest)

    print(f"Wrote {len(rows)} load cases to: {out_path}")


if __name__ == "__main__":
    main()
