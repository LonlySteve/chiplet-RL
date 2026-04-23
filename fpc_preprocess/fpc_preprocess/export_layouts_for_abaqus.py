"""
Export FlexChip layouts for the Phase 4 stress pipeline.

This script now supports real layout collection from:
- random policy rollouts
- the default 1M checkpoint
- the default 2M checkpoint
- an explicit checkpoint path

The output schema matches the Phase 4 layout JSONL contract.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from layout_source_utils import collect_layout_records
from stress_pipeline_common import DEFAULT_PIPELINE_ROOT, utc_now, write_json, write_jsonl


VALID_SOURCES = ("manual_stub", "random", "rl_1m", "rl_2m", "rl_checkpoint")


def build_manual_stub_rows(
    num_layouts: int,
    board_id: str,
    start_seed: int,
) -> list[dict]:
    """Return minimal placeholder records for smoke tests."""
    rows = []
    for idx in range(num_layouts):
        rows.append(
            {
                "schema_version": "layout_v1",
                "layout_id": f"layout_manual_stub_{idx + 1:06d}",
                "board_id": board_id,
                "source_type": "manual_stub",
                "source_run": None,
                "source_model_path": None,
                "seed": start_seed + idx,
                "grid_size": 40,
                "mm_per_cell": 1.84,
                "hpwl_mm": None,
                "n_components": 0,
                "policy_mode": "none",
                "terminal_info": {},
                "placement_signature": "",
                "is_placeholder": True,
                "components": [],
            }
        )
    return rows


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Export layouts for Abaqus/stress simulation.")
    p.add_argument(
        "--source",
        default="manual_stub",
        choices=VALID_SOURCES,
        help="Layout source.",
    )
    p.add_argument(
        "--model-path",
        default="",
        help="Checkpoint path when --source=rl_checkpoint or to override the default checkpoint.",
    )
    p.add_argument("--board-id", default="wandai_hw_v2p4", help="Board identifier.")
    p.add_argument("--num-layouts", type=int, default=10, help="Number of layouts to export.")
    p.add_argument("--seed-base", type=int, default=1000, help="Initial rollout seed.")
    p.add_argument(
        "--policy-mode",
        default="deterministic",
        choices=("deterministic", "stochastic"),
        help="Policy rollout mode for RL sources.",
    )
    p.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Allow duplicate placement signatures in the export.",
    )
    p.add_argument(
        "--max-attempts",
        type=int,
        default=0,
        help="Maximum rollout attempts before giving up. 0 means auto.",
    )
    p.add_argument("--device", default="cpu", help="Checkpoint load device for RL sources.")
    p.add_argument(
        "--out",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "layouts" / "layouts.jsonl"),
        help="Output JSONL path.",
    )
    return p


def main() -> None:
    args = make_parser().parse_args()
    script_dir = Path(__file__).resolve().parent
    out_path = Path(args.out)

    if args.source == "manual_stub":
        rows = build_manual_stub_rows(args.num_layouts, args.board_id, args.seed_base)
        summary = {
            "requested_layouts": args.num_layouts,
            "exported_layouts": len(rows),
            "attempts": len(rows),
            "source": args.source,
            "source_run": None,
            "source_model_path": None,
            "deterministic": True,
        }
    else:
        deterministic = args.policy_mode == "deterministic"
        model_path = Path(args.model_path) if args.model_path else None
        rows, summary = collect_layout_records(
            source=args.source,
            data_dir=script_dir,
            num_layouts=args.num_layouts,
            start_seed=args.seed_base,
            model_path=model_path,
            deterministic=deterministic,
            device=args.device,
            allow_duplicates=args.allow_duplicates,
            max_attempts=(args.max_attempts or None),
            board_id=args.board_id,
        )

    write_jsonl(out_path, rows)
    manifest = {
        "schema_version": "layout_export_manifest_v2",
        "created_at": utc_now(),
        "source": args.source,
        "source_model_path_override": args.model_path or None,
        "num_layouts_requested": args.num_layouts,
        "num_layouts_exported": len(rows),
        "seed_base": args.seed_base,
        "policy_mode": args.policy_mode,
        "allow_duplicates": bool(args.allow_duplicates),
        "max_attempts": args.max_attempts or None,
        "device": args.device,
        "out_path": str(out_path),
        "summary": summary,
        "is_placeholder_export": args.source == "manual_stub",
    }
    write_json(out_path.with_name("layout_export_manifest.json"), manifest)

    print(f"Wrote {len(rows)} layouts to: {out_path}")
    if len(rows) < args.num_layouts:
        print(
            "Warning: exported fewer layouts than requested. "
            "This can happen when duplicates are filtered or rollouts fail."
        )


if __name__ == "__main__":
    main()
