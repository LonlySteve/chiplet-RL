"""Combine Phase 4 v3 mesh20 layout/response batches into one dataset surface."""

from __future__ import annotations

import argparse
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_json, read_jsonl, utc_now, write_csv, write_json, write_jsonl


def make_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    default_root = script_dir / "stress_pipeline_v3_reliability"
    p = argparse.ArgumentParser(description="Combine v3 mesh20 batches and preserve provenance.")
    p.add_argument("--pipeline-root", default=str(default_root))
    p.add_argument("--tag", default="v3aceg")
    p.add_argument("--layout-out-name", default="layouts_v3aceg_mix510.jsonl")
    p.add_argument("--agg-out-name", default="v3aceg_mesh20")
    p.add_argument(
        "--layout-inputs",
        nargs="+",
        default=[
            "inputs/layouts/layouts_v3a_mix150.jsonl",
            "inputs/layouts/layouts_v3c_tail120.jsonl",
            "inputs/layouts/layouts_v3e_active120.jsonl",
            "inputs/layouts/layouts_v3g_tail120.jsonl",
        ],
    )
    p.add_argument(
        "--response-inputs",
        nargs="+",
        default=[
            "aggregated/v3a_mesh20/responses.csv",
            "aggregated/v3c_mesh20/responses.csv",
            "aggregated/v3e_mesh20/responses.csv",
            "aggregated/v3g_mesh20/responses.csv",
        ],
    )
    return p


def resolve_under(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    layout_paths = [resolve_under(root, value) for value in args.layout_inputs]
    response_paths = [resolve_under(root, value) for value in args.response_inputs]
    if len(layout_paths) != len(response_paths):
        raise ValueError("layout input count must match response input count")

    layouts = []
    layout_counts = {}
    seen_layout_ids = set()
    duplicate_layout_ids = []
    for path in layout_paths:
        rows = read_jsonl(path)
        layout_counts[str(path)] = len(rows)
        for row in rows:
            layout_id = row.get("layout_id", "")
            if layout_id in seen_layout_ids:
                duplicate_layout_ids.append(layout_id)
            seen_layout_ids.add(layout_id)
            layouts.append(row)
    if duplicate_layout_ids:
        raise RuntimeError(f"Duplicate layout ids: {duplicate_layout_ids[:10]}")

    responses = []
    response_counts = {}
    seen_job_ids = set()
    duplicate_job_ids = []
    for path in response_paths:
        rows = read_csv_rows(path)
        response_counts[str(path)] = len(rows)
        for row in rows:
            job_id = row.get("job_id", "")
            if job_id in seen_job_ids:
                duplicate_job_ids.append(job_id)
            seen_job_ids.add(job_id)
            responses.append(row)
    if duplicate_job_ids:
        raise RuntimeError(f"Duplicate job ids: {duplicate_job_ids[:10]}")

    layout_ids = {row.get("layout_id", "") for row in layouts}
    response_layout_ids = {row.get("layout_id", "") for row in responses}
    missing_layout_records = sorted(response_layout_ids - layout_ids)
    layouts_without_responses = sorted(layout_ids - response_layout_ids)
    if missing_layout_records:
        raise RuntimeError(f"Responses reference missing layouts: {missing_layout_records[:10]}")

    layout_out = root / "inputs" / "layouts" / args.layout_out_name
    agg_out = root / "aggregated" / args.agg_out_name
    responses_out = agg_out / "responses.csv"

    fieldnames = list(responses[0].keys()) if responses else []
    write_jsonl(layout_out, layouts)
    write_csv(responses_out, fieldnames, responses)

    input_manifests = {}
    for response_path in response_paths:
        manifest_path = response_path.parent / "dataset_build_manifest.json"
        input_manifests[str(response_path)] = read_json(manifest_path, default={}) or {}

    manifest = {
        "schema_version": f"{args.tag}_combined_mesh20_v1",
        "created_at": utc_now(),
        "tag": args.tag,
        "layout_inputs": [str(path) for path in layout_paths],
        "response_inputs": [str(path) for path in response_paths],
        "layout_counts": layout_counts,
        "response_counts": response_counts,
        "layout_count": len(layouts),
        "response_count": len(responses),
        "expected_response_count_at_6_loads": len(layouts) * 6,
        "layouts_without_responses": layouts_without_responses,
        "input_dataset_manifests": input_manifests,
        "outputs": {
            "layouts": str(layout_out),
            "responses": str(responses_out),
        },
        "notes": [
            "Raw responses are combined first; region_rank_v3 scores must be rematerialized on this combined surface.",
            "Do not reuse per-batch percentiles as training labels for the combined surrogate dataset.",
        ],
    }
    write_json(agg_out / "combine_manifest.json", manifest)
    print(f"Wrote combined layouts: {layout_out} ({len(layouts)} rows)")
    print(f"Wrote combined responses: {responses_out} ({len(responses)} rows)")
    print(f"Wrote combine manifest: {agg_out / 'combine_manifest.json'}")


if __name__ == "__main__":
    main()
