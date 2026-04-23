"""
Export a deployable stress surrogate bundle.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from stress_pipeline_common import DEFAULT_PIPELINE_ROOT, default_risk_config, read_json, utc_now, write_json


def copy_if_exists(src: Path, dst: Path) -> bool:
    """Copy a file if it exists."""
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Export a stress surrogate bundle.")
    p.add_argument(
        "--model-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "models" / "stress_surrogate_v1"),
        help="Model directory.",
    )
    p.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "surrogate_dataset_v1"),
        help="Dataset directory used for training.",
    )
    p.add_argument(
        "--out-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "bundles" / "stress_surrogate_v1_bundle"),
        help="Bundle output directory.",
    )
    return p


def main() -> None:
    args = make_parser().parse_args()

    model_dir = Path(args.model_dir)
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copy_if_exists(model_dir / "weights.pt", out_dir / "weights.pt")
    copy_if_exists(model_dir / "normalizers.npz", out_dir / "normalizers.npz")
    copy_if_exists(model_dir / "train_config.json", out_dir / "train_config.json")
    copy_if_exists(model_dir / "metrics_val.json", out_dir / "metrics_val.json")
    copy_if_exists(dataset_dir / "manifest.json", out_dir / "dataset_manifest.json")

    metrics = read_json(model_dir / "metrics_val.json", default={}) or {}
    dataset_manifest = read_json(dataset_dir / "manifest.json", default={}) or {}
    is_scaffold_only = bool(metrics.get("is_scaffold_only", True))
    risk_config = metrics.get("risk_config") if isinstance(metrics, dict) else None
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "risk_config_default.json", risk_config or default_risk_config())
    write_json(
        out_dir / "bundle_manifest.json",
        {
            "bundle_version": "stress_surrogate_bundle_v1",
            "created_at": utc_now(),
            "model_name": metrics.get("model_name", "unknown"),
            "schema_version": dataset_manifest.get("schema_version", "unknown"),
            "layout_raster_mode": dataset_manifest.get("layout_raster_mode", "unknown"),
            "layout_channels": dataset_manifest.get("layout_channels", []),
            "load_fields": dataset_manifest.get("load_fields", []),
            "target_fields": dataset_manifest.get("target_fields", []),
            "bc_type_vocab": dataset_manifest.get("bc_type_vocab", []),
            "raster_size": dataset_manifest.get("raster_size"),
            "normalization": dataset_manifest.get("normalization", {}),
            "board_mask": dataset_manifest.get("board_mask", {}),
            "trained_on_dataset": str(dataset_dir),
            "is_scaffold_only": is_scaffold_only,
        },
    )

    print(f"Wrote stress surrogate bundle to: {out_dir}")


if __name__ == "__main__":
    main()
