"""
Prepare and execute Abaqus batch jobs for the Phase 4 stress pipeline.

This version supports:
1. Built-in smoke-test `.inp` generation from exported layouts + load cases.
2. Optional user-supplied Abaqus builder scripts.
3. Real solver invocation and optional automatic post-processing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from stress_pipeline_common import (
    DEFAULT_PIPELINE_ROOT,
    build_job_id,
    prepare_subprocess_command,
    read_csv_rows,
    read_json,
    read_jsonl,
    utc_now,
    write_csv,
    write_json,
    write_jsonl,
)
from stress_surrogate_preprocess import infer_board_spans_mm, infer_component_bounds_mm, parse_float


JOB_FIELDS = [
    "job_id",
    "layout_id",
    "load_id",
    "material_version",
    "mesh_version",
    "status",
]

JOB_AUDIT_FIELDS = [
    "job_id",
    "layout_id",
    "load_id",
    "status",
    "message",
    "error_code",
    "builder_mode",
    "material_version",
    "mesh_version",
    "run_dir",
    "solver_work_dir",
    "abaqus_cmd",
    "solver_returncode",
    "post_returncode",
    "runtime_s",
    "post_runtime_s",
    "completion_state",
    "skipped_by_resume",
    "input_exists",
    "artifact_inp_exists",
    "artifact_odb_exists",
    "solver_odb_exists",
    "response_summary_exists",
    "postprocess_audit_exists",
    "postprocess_ok",
    "stress_field_present",
    "strain_field_found",
    "strain_field_name",
    "n_elements_used",
    "n_strain_elements_used",
    "n_interface_labels",
    "n_ic_labels",
    "n_connector_labels",
    "created_at",
]


def read_log_excerpt(path: Path, max_chars: int = 4000) -> str:
    """Read a short tail excerpt from a log file."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def path_info(path: Path) -> dict:
    """Return compact path evidence for job audit payloads."""
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False, "size_bytes": 0, "mtime": None}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": int(stat.st_size),
        "mtime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)),
    }


def command_text(command: list[str] | None) -> str:
    """Render a command for audit output."""
    if not command:
        return ""
    return " ".join(str(item) for item in prepare_subprocess_command(command))


def write_job_audit(
    run_dir: Path,
    job: dict,
    args: argparse.Namespace,
    *,
    status: str | None = None,
    message: str | None = None,
    error_code: str | None = None,
    builder_command: list[str] | None = None,
    solver_command: list[str] | None = None,
    post_command: list[str] | None = None,
    build_returncode: int | None = None,
    solver_returncode: int | None = None,
    post_returncode: int | None = None,
    build_runtime_s: float | None = None,
    solver_runtime_s: float | None = None,
    post_runtime_s: float | None = None,
    completion_state: str | None = None,
    skipped_by_resume: bool = False,
    write_to_file: bool = True,
) -> dict:
    """Write per-job audit evidence and return the full audit payload."""
    artifacts_dir = run_dir / "artifacts"
    status_payload = read_json(run_dir / "status.json", default={}) or {}
    response_summary = read_json(run_dir / "response_summary.json", default={}) or {}
    post_audit = read_json(run_dir / "postprocess_audit.json", default={}) or {}
    model_meta = read_json(run_dir / "generated_model_metadata.json", default={}) or {}
    solver_work_dir_value = status_payload.get("solver_work_dir")
    solver_work_dir = Path(solver_work_dir_value) if solver_work_dir_value else None

    audit_status = status or status_payload.get("status", job.get("status", "unknown"))
    audit_message = message or status_payload.get("message", "")
    audit_error_code = error_code or status_payload.get("error_code")
    solver_odb = solver_work_dir / "job.odb" if solver_work_dir else artifacts_dir / "job.odb"
    files = {
        "input_deck": path_info(run_dir / "abaqus_job.inp"),
        "artifact_inp": path_info(artifacts_dir / "job.inp"),
        "artifact_odb": path_info(artifacts_dir / "job.odb"),
        "solver_odb": path_info(solver_odb),
        "response_summary": path_info(run_dir / "response_summary.json"),
        "postprocess_audit": path_info(run_dir / "postprocess_audit.json"),
        "build_stdout": path_info(run_dir / "build_stdout.log"),
        "build_stderr": path_info(run_dir / "build_stderr.log"),
        "solver_stdout": path_info(run_dir / "solver_stdout.log"),
        "solver_stderr": path_info(run_dir / "solver_stderr.log"),
        "post_stdout": path_info(run_dir / "post_stdout.log"),
        "post_stderr": path_info(run_dir / "post_stderr.log"),
    }
    if solver_work_dir:
        files.update(
            {
                "solver_log": path_info(solver_work_dir / "job.log"),
                "solver_sta": path_info(solver_work_dir / "job.sta"),
                "solver_msg": path_info(solver_work_dir / "job.msg"),
                "solver_dat": path_info(solver_work_dir / "job.dat"),
            }
        )

    audit = {
        "schema_version": "abaqus_job_audit_v1",
        "created_at": utc_now(),
        "job_id": job.get("job_id", run_dir.name),
        "layout_id": job.get("layout_id", ""),
        "load_id": job.get("load_id", ""),
        "status": audit_status,
        "message": audit_message,
        "error_code": audit_error_code,
        "builder_mode": args.builder_mode,
        "material_version": job.get("material_version", args.material_version),
        "mesh_version": job.get("mesh_version", args.mesh_version),
        "run_dir": str(run_dir.resolve()),
        "solver_work_dir": "" if solver_work_dir is None else str(solver_work_dir.resolve()),
        "abaqus_cmd": args.abaqus_cmd,
        "commands": {
            "builder": command_text(builder_command),
            "solver": command_text(solver_command),
            "postprocess": command_text(post_command),
        },
        "returncodes": {
            "build": build_returncode,
            "solver": solver_returncode if solver_returncode is not None else status_payload.get("returncode"),
            "postprocess": post_returncode,
        },
        "runtime_s": {
            "build": build_runtime_s,
            "solver": solver_runtime_s if solver_runtime_s is not None else status_payload.get("runtime_s"),
            "postprocess": post_runtime_s,
        },
        "completion_state": completion_state,
        "skipped_by_resume": bool(skipped_by_resume),
        "files": files,
        "response_summary": {
            "exists": bool(response_summary),
            "schema_version": response_summary.get("schema_version"),
            "solver_status": response_summary.get("solver_status"),
            "sigma_vm_max_mpa": response_summary.get("sigma_vm_max_mpa"),
            "sigma_vm_p95_mpa": response_summary.get("sigma_vm_p95_mpa"),
            "strain_field_name": response_summary.get("strain_field_name"),
            "strain_max_principal_abs": response_summary.get("strain_max_principal_abs"),
        },
        "postprocess_audit": post_audit,
        "generated_model_metadata": {
            "builder_mode": model_meta.get("builder_mode", args.builder_mode),
            "element_type": model_meta.get("element_type"),
            "mesh_size_mm": model_meta.get("mesh_size_mm"),
            "n_region_sets": model_meta.get("n_region_sets"),
        },
    }
    if write_to_file:
        write_json(run_dir / "job_audit.json", audit)
    return audit


def flatten_job_audit(audit: dict) -> dict:
    """Flatten a full job audit payload into one CSV row."""
    files = audit.get("files", {})
    post = audit.get("postprocess_audit", {}) or {}
    region_counts = post.get("region_label_counts", {}) or {}
    return {
        "job_id": audit.get("job_id", ""),
        "layout_id": audit.get("layout_id", ""),
        "load_id": audit.get("load_id", ""),
        "status": audit.get("status", ""),
        "message": audit.get("message", ""),
        "error_code": audit.get("error_code", ""),
        "builder_mode": audit.get("builder_mode", ""),
        "material_version": audit.get("material_version", ""),
        "mesh_version": audit.get("mesh_version", ""),
        "run_dir": audit.get("run_dir", ""),
        "solver_work_dir": audit.get("solver_work_dir", ""),
        "abaqus_cmd": audit.get("abaqus_cmd", ""),
        "solver_returncode": (audit.get("returncodes", {}) or {}).get("solver"),
        "post_returncode": (audit.get("returncodes", {}) or {}).get("postprocess"),
        "runtime_s": (audit.get("runtime_s", {}) or {}).get("solver"),
        "post_runtime_s": (audit.get("runtime_s", {}) or {}).get("postprocess"),
        "completion_state": audit.get("completion_state", ""),
        "skipped_by_resume": audit.get("skipped_by_resume", False),
        "input_exists": (files.get("input_deck", {}) or {}).get("exists", False),
        "artifact_inp_exists": (files.get("artifact_inp", {}) or {}).get("exists", False),
        "artifact_odb_exists": (files.get("artifact_odb", {}) or {}).get("exists", False),
        "solver_odb_exists": (files.get("solver_odb", {}) or {}).get("exists", False),
        "response_summary_exists": (files.get("response_summary", {}) or {}).get("exists", False),
        "postprocess_audit_exists": (files.get("postprocess_audit", {}) or {}).get("exists", False),
        "postprocess_ok": post.get("raw_ok"),
        "stress_field_present": post.get("stress_field_present"),
        "strain_field_found": post.get("strain_field_found"),
        "strain_field_name": post.get("strain_field_name"),
        "n_elements_used": post.get("n_elements_used"),
        "n_strain_elements_used": post.get("n_strain_elements_used"),
        "n_interface_labels": region_counts.get("interface"),
        "n_ic_labels": region_counts.get("ic"),
        "n_connector_labels": region_counts.get("connector"),
        "created_at": audit.get("created_at", ""),
    }


def classify_solver_failure(stdout_path: Path, stderr_path: Path) -> tuple[str, str]:
    """Classify common Abaqus solver failures from the captured logs."""
    stdout_text = read_log_excerpt(stdout_path)
    stderr_text = read_log_excerpt(stderr_path)
    combined = "\n".join(part for part in [stdout_text, stderr_text] if part)

    if any(
        token in combined
        for token in [
            "Error checking out Abaqus license",
            "Cannot connect to license server system",
            "FLEXnet Licensing error",
            "license server manager",
        ]
    ):
        return (
            "license_unavailable",
            "Abaqus license checkout failed. Check FLEXnet/ABAQUSLM_LICENSE_FILE connectivity.",
        )
    if "Abaqus/Analysis exited with errors" in combined:
        if "pre.exe" in combined and "system error code" in combined:
            return (
                "preprocessor_crash",
                "Abaqus input processor crashed. Check solver_work_dir and prefer ASCII-only staging paths.",
            )
        return ("analysis_error", "Abaqus/Analysis exited with errors.")
    return ("solver_failed", "Abaqus solver failed. Inspect solver_stdout.log and solver_stderr.log.")


def build_jobs(layouts: list[dict], loads: list[dict], material_version: str, mesh_version: str) -> list[dict]:
    """Create a full cross-product job manifest."""
    rows = []
    for layout in layouts:
        for load in loads:
            rows.append(
                {
                    "job_id": build_job_id(
                        layout.get("layout_id", "layout"),
                        load.get("load_id", "load"),
                        material_version,
                        mesh_version,
                    ),
                    "layout_id": layout.get("layout_id", ""),
                    "load_id": load.get("load_id", ""),
                    "material_version": material_version,
                    "mesh_version": mesh_version,
                    "status": "queued",
                }
            )
    return rows


def merge_updated_jobs(all_jobs: list[dict], updated_jobs: list[dict]) -> list[dict]:
    """Merge the jobs touched by this invocation back into the full manifest."""
    if not updated_jobs:
        return all_jobs
    updated_by_id = {row.get("job_id", ""): row for row in updated_jobs}
    merged = []
    for job in all_jobs:
        replacement = updated_by_id.get(job.get("job_id", ""))
        merged.append(replacement if replacement is not None else job)
    return merged


def update_status(run_dir: Path, job_id: str, status: str, message: str, **extra) -> None:
    """Write a stable run status payload."""
    payload = {
        "job_id": job_id,
        "status": status,
        "updated_at": utc_now(),
        "message": message,
        "is_scaffold_only": False,
    }
    payload.update(extra)
    write_json(run_dir / "status.json", payload)


def run_subprocess(
    command: list[str],
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    timeout_s: float,
    env: dict[str, str] | None = None,
) -> tuple[int, float]:
    """Run a subprocess and stream stdout/stderr to files."""
    start = time.time()
    prepared_command = prepare_subprocess_command(command)
    with stdout_path.open("w", encoding="utf-8", errors="ignore") as stdout_f, stderr_path.open(
        "w", encoding="utf-8", errors="ignore"
    ) as stderr_f:
        completed = subprocess.run(
            prepared_command,
            cwd=str(cwd),
            stdout=stdout_f,
            stderr=stderr_f,
            timeout=timeout_s,
            check=False,
            env=env,
        )
    return int(completed.returncode), float(time.time() - start)


def ensure_clean_child_dir(root_dir: Path, child_name: str) -> Path:
    """Create a clean child directory under a verified root."""
    root_dir = root_dir.resolve()
    root_dir.mkdir(parents=True, exist_ok=True)
    child_dir = (root_dir / child_name).resolve()
    if child_dir.parent != root_dir:
        raise ValueError(f"Refusing to prepare solver dir outside root: {child_dir}")
    if child_dir.exists():
        shutil.rmtree(child_dir)
    child_dir.mkdir(parents=True, exist_ok=True)
    return child_dir


def build_abaqus_env(tmp_root: Path) -> dict[str, str]:
    """Build a subprocess environment that keeps Abaqus scratch paths ASCII-safe."""
    tmp_root = tmp_root.resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TMP"] = str(tmp_root)
    env["TEMP"] = str(tmp_root)
    return env


def copy_solver_outputs(src_dir: Path, dst_dir: Path) -> None:
    """Copy flat Abaqus job outputs back into the run artifacts directory."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in list(src_dir.iterdir()):
        if item.is_file():
            if item.suffix.lower() == ".lck":
                continue
            try:
                shutil.copy2(item, dst_dir / item.name)
            except FileNotFoundError:
                # Abaqus can remove transient files between directory listing and copy.
                continue
            except PermissionError:
                if item.suffix.lower() == ".lck":
                    continue
                raise


def wait_for_abaqus_job_completion(job_dir: Path, job_name: str, timeout_s: float) -> tuple[str, float]:
    """Wait for a non-interactive Abaqus job to reach a terminal state."""
    start = time.time()
    log_path = job_dir / f"{job_name}.log"
    sta_path = job_dir / f"{job_name}.sta"
    dat_path = job_dir / f"{job_name}.dat"

    while True:
        elapsed = float(time.time() - start)
        sta_text = read_log_excerpt(sta_path, max_chars=4000)
        log_text = read_log_excerpt(log_path, max_chars=4000)
        dat_text = read_log_excerpt(dat_path, max_chars=4000)

        if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in sta_text or f"Abaqus JOB {job_name} COMPLETED" in log_text:
            return "completed", elapsed
        if "Abaqus/Analysis exited with errors" in log_text or "EXECUTION IS TERMINATED" in dat_text:
            return "failed", elapsed
        if elapsed >= timeout_s:
            return "timeout", elapsed
        time.sleep(1.0)


def layout_precheck(layout: dict) -> tuple[bool, str]:
    """Run basic geometry sanity checks before solver launch."""
    components = layout.get("components", [])
    if not components:
        return False, "layout has no components"

    board_x, board_y = infer_board_spans_mm(layout)
    if board_x <= 0 or board_y <= 0:
        return False, "invalid board spans"

    bounds = []
    for component in components:
        x_mm, y_mm, w_mm, h_mm = infer_component_bounds_mm(component)
        if w_mm <= 0 or h_mm <= 0:
            return False, f"component {component.get('refdes', '')} has non-positive size"
        if x_mm < 0 or y_mm < 0 or x_mm + w_mm > board_x + 1e-6 or y_mm + h_mm > board_y + 1e-6:
            return False, f"component {component.get('refdes', '')} is outside inferred board bounds"
        bounds.append((component.get("refdes", ""), x_mm, y_mm, x_mm + w_mm, y_mm + h_mm))

    for i in range(len(bounds)):
        ref_i, x0_i, y0_i, x1_i, y1_i = bounds[i]
        for j in range(i + 1, len(bounds)):
            ref_j, x0_j, y0_j, x1_j, y1_j = bounds[j]
            overlap_x = min(x1_i, x1_j) - max(x0_i, x0_j)
            overlap_y = min(y1_i, y1_j) - max(y0_i, y0_j)
            if overlap_x > 1e-6 and overlap_y > 1e-6:
                return False, f"components overlap: {ref_i} vs {ref_j}"

    return True, "ok"


def classify_component_type(component: dict) -> str:
    """Map a component record into coarse Abaqus patch classes."""
    comp_type = component.get("type", "Other")
    if comp_type == "Connector":
        return "connector"
    if comp_type == "IC":
        return "ic"
    if comp_type == "Passive":
        return "passive"
    return "other"


def point_in_rect(x_mm: float, y_mm: float, rect: tuple[float, float, float, float], pad_mm: float = 0.0) -> bool:
    """Check whether a point lies inside a padded axis-aligned rectangle."""
    x0, y0, x1, y1 = rect
    return (x0 - pad_mm) <= x_mm <= (x1 + pad_mm) and (y0 - pad_mm) <= y_mm <= (y1 + pad_mm)


def build_component_bounds_by_type(layout: dict) -> dict[str, list[tuple[float, float, float, float]]]:
    """Collect component rectangles grouped by the coarse Abaqus classes."""
    bounds_by_type: dict[str, list[tuple[float, float, float, float]]] = {
        "all": [],
        "passive": [],
        "other": [],
        "connector": [],
        "ic": [],
    }
    for component in layout.get("components", []):
        x_mm, y_mm, w_mm, h_mm = infer_component_bounds_mm(component)
        rect = (x_mm, y_mm, x_mm + w_mm, y_mm + h_mm)
        comp_type = classify_component_type(component)
        bounds_by_type["all"].append(rect)
        bounds_by_type.setdefault(comp_type, []).append(rect)
    return bounds_by_type


def assign_element_class(layout: dict, cx_mm: float, cy_mm: float) -> str:
    """Assign an element class from component coverage at the element centroid."""
    best_rank = -1
    best_type = "substrate"
    rank_map = {"substrate": 0, "passive": 1, "other": 2, "connector": 3, "ic": 4}
    for component in layout.get("components", []):
        x_mm, y_mm, w_mm, h_mm = infer_component_bounds_mm(component)
        if x_mm <= cx_mm <= x_mm + w_mm and y_mm <= cy_mm <= y_mm + h_mm:
            comp_type = classify_component_type(component)
            rank = rank_map.get(comp_type, 0)
            if rank > best_rank:
                best_rank = rank
                best_type = comp_type
    return best_type


def build_builtin_mesh_data(layout: dict, load_case: dict, mesh_size_mm: float, bend_scale: float) -> dict:
    """Build shared shell mesh data for the built-in Abaqus deck generators."""
    board_x_mm, board_y_mm = infer_board_spans_mm(layout)
    nx = max(6, int(round(board_x_mm / max(mesh_size_mm, 0.25))))
    ny = max(6, int(round(board_y_mm / max(mesh_size_mm, 0.25))))
    dx = board_x_mm / float(nx)
    dy = board_y_mm / float(ny)

    node_lines = []
    node_sets = {
        "LEFT_EDGE": [],
        "RIGHT_EDGE": [],
        "TOP_EDGE": [],
        "BOTTOM_EDGE": [],
        "CORNER_NODES": [],
    }
    boundary_u3 = []
    node_id = 1
    for iy in range(ny + 1):
        y_mm = iy * dy
        for ix in range(nx + 1):
            x_mm = ix * dx
            node_lines.append("{}, {:.6f}, {:.6f}, 0.0".format(node_id, x_mm, y_mm))

            is_left = ix == 0
            is_right = ix == nx
            is_top = iy == 0
            is_bottom = iy == ny
            if is_left:
                node_sets["LEFT_EDGE"].append(node_id)
            if is_right:
                node_sets["RIGHT_EDGE"].append(node_id)
            if is_top:
                node_sets["TOP_EDGE"].append(node_id)
            if is_bottom:
                node_sets["BOTTOM_EDGE"].append(node_id)
            if (is_left or is_right) and (is_top or is_bottom):
                node_sets["CORNER_NODES"].append(node_id)

            x_centered = x_mm - board_x_mm / 2.0
            y_centered = y_mm - board_y_mm / 2.0
            kx = parse_float(load_case.get("k_x_1_per_mm"), 0.0)
            ky = parse_float(load_case.get("k_y_1_per_mm"), 0.0)
            u3 = bend_scale * (0.5 * kx * x_centered * x_centered + 0.5 * ky * y_centered * y_centered)
            boundary_u3.append((node_id, u3))
            node_id += 1

    bounds_by_type = build_component_bounds_by_type(layout)
    neighborhood_pad_mm = max(dx, dy) * 0.75
    edge_ring_pad_mm = max(dx, dy) * 1.35

    elem_sets = {
        "E_SUBSTRATE": [],
        "E_PASSIVE": [],
        "E_OTHER": [],
        "E_CONNECTOR": [],
        "E_IC": [],
        "E_COMPONENTS": [],
        "E_COMPONENT_REGION": [],
        "E_INTERFACE_RING": [],
        "E_IC_REGION": [],
        "E_IC_EDGE_RING": [],
        "E_CONNECTOR_REGION": [],
        "E_CONNECTOR_EDGE_RING": [],
        "E_ALL": [],
    }
    element_lines = []
    elem_id = 1
    for iy in range(ny):
        for ix in range(nx):
            n1 = iy * (nx + 1) + ix + 1
            n2 = n1 + 1
            n3 = n2 + (nx + 1)
            n4 = n1 + (nx + 1)
            element_lines.append("{}, {}, {}, {}, {}".format(elem_id, n1, n2, n3, n4))
            cx_mm = (ix + 0.5) * dx
            cy_mm = (iy + 0.5) * dy
            elem_class = assign_element_class(layout, cx_mm, cy_mm)
            in_any_core = any(point_in_rect(cx_mm, cy_mm, rect, 0.0) for rect in bounds_by_type["all"])
            in_any_region = any(
                point_in_rect(cx_mm, cy_mm, rect, neighborhood_pad_mm) for rect in bounds_by_type["all"]
            )
            in_any_ring = any(
                point_in_rect(cx_mm, cy_mm, rect, edge_ring_pad_mm) for rect in bounds_by_type["all"]
            )
            in_ic_core = any(point_in_rect(cx_mm, cy_mm, rect, 0.0) for rect in bounds_by_type["ic"])
            in_ic_region = any(
                point_in_rect(cx_mm, cy_mm, rect, neighborhood_pad_mm) for rect in bounds_by_type["ic"]
            )
            in_ic_ring = any(point_in_rect(cx_mm, cy_mm, rect, edge_ring_pad_mm) for rect in bounds_by_type["ic"])
            in_connector_core = any(point_in_rect(cx_mm, cy_mm, rect, 0.0) for rect in bounds_by_type["connector"])
            in_connector_region = any(
                point_in_rect(cx_mm, cy_mm, rect, neighborhood_pad_mm) for rect in bounds_by_type["connector"]
            )
            in_connector_ring = any(
                point_in_rect(cx_mm, cy_mm, rect, edge_ring_pad_mm) for rect in bounds_by_type["connector"]
            )
            if elem_class == "ic":
                elem_sets["E_IC"].append(elem_id)
                elem_sets["E_COMPONENTS"].append(elem_id)
            elif elem_class == "connector":
                elem_sets["E_CONNECTOR"].append(elem_id)
                elem_sets["E_COMPONENTS"].append(elem_id)
            elif elem_class == "other":
                elem_sets["E_OTHER"].append(elem_id)
                elem_sets["E_COMPONENTS"].append(elem_id)
            elif elem_class == "passive":
                elem_sets["E_PASSIVE"].append(elem_id)
                elem_sets["E_COMPONENTS"].append(elem_id)
            else:
                elem_sets["E_SUBSTRATE"].append(elem_id)

            if in_any_region:
                elem_sets["E_COMPONENT_REGION"].append(elem_id)
            if in_any_ring and not in_any_core:
                elem_sets["E_INTERFACE_RING"].append(elem_id)
            if in_ic_region:
                elem_sets["E_IC_REGION"].append(elem_id)
            if in_ic_ring and not in_ic_core:
                elem_sets["E_IC_EDGE_RING"].append(elem_id)
            if in_connector_region:
                elem_sets["E_CONNECTOR_REGION"].append(elem_id)
            if in_connector_ring and not in_connector_core:
                elem_sets["E_CONNECTOR_EDGE_RING"].append(elem_id)
            elem_sets["E_ALL"].append(elem_id)
            elem_id += 1

    return {
        "board_x_mm": board_x_mm,
        "board_y_mm": board_y_mm,
        "nx": nx,
        "ny": ny,
        "dx": dx,
        "dy": dy,
        "node_lines": node_lines,
        "node_sets": node_sets,
        "boundary_u3": boundary_u3,
        "element_lines": element_lines,
        "elem_sets": elem_sets,
        "region_pad_mm": neighborhood_pad_mm,
        "ring_pad_mm": edge_ring_pad_mm,
        "bc_type": load_case.get("bc_type", ""),
    }


def build_material_profile(load_case: dict, base_substrate_thickness_mm: float, material_version: str) -> dict:
    """Resolve either an equivalent-shell or layered-shell material profile."""
    e_sub = 2500.0 * parse_float(load_case.get("E_sub_scale"), 1.0)
    e_pkg = 12000.0 * parse_float(load_case.get("E_pkg_scale"), 1.0)
    t_sub = base_substrate_thickness_mm * parse_float(load_case.get("t_sub_scale"), 1.0)

    version = str(material_version or "01").lower()
    if version in {"02", "02_layered", "layered_v1", "laminate_v1"}:
        material_defs = {
            "MAT_PI_CORE": {"E": e_sub, "nu": 0.34},
            "MAT_CU_EQ": {"E": max(18000.0 * parse_float(load_case.get("E_sub_scale"), 1.0), e_sub * 4.0), "nu": 0.34},
            "MAT_ADH_EQ": {"E": max(1400.0, e_sub * 0.7), "nu": 0.38},
            "MAT_PASSIVE_OVERLAY": {"E": max(e_sub * 1.4, e_pkg * 0.35), "nu": 0.35},
            "MAT_OTHER_OVERLAY": {"E": max(e_sub * 1.8, e_pkg * 0.5), "nu": 0.35},
            "MAT_CONNECTOR_OVERLAY": {"E": max(e_sub * 2.5, e_pkg * 0.75), "nu": 0.35},
            "MAT_IC_OVERLAY": {"E": max(e_sub * 4.0, e_pkg), "nu": 0.35},
        }
        substrate_layers = [
            {"thickness": t_sub * 0.45, "material": "MAT_PI_CORE", "angle": 0.0, "nint": 3},
            {"thickness": t_sub * 0.10, "material": "MAT_CU_EQ", "angle": 0.0, "nint": 3},
            {"thickness": t_sub * 0.45, "material": "MAT_ADH_EQ", "angle": 0.0, "nint": 3},
        ]
        overlay_stack = {
            "passive": [{"thickness": t_sub * 0.6, "material": "MAT_PASSIVE_OVERLAY", "angle": 0.0, "nint": 3}],
            "other": [{"thickness": t_sub * 1.5, "material": "MAT_OTHER_OVERLAY", "angle": 0.0, "nint": 3}],
            "connector": [{"thickness": t_sub * 3.0, "material": "MAT_CONNECTOR_OVERLAY", "angle": 0.0, "nint": 5}],
            "ic": [{"thickness": t_sub * 4.5, "material": "MAT_IC_OVERLAY", "angle": 0.0, "nint": 5}],
        }
        return {
            "profile_name": "layered_shell_v1",
            "section_mode": "layered",
            "material_defs": material_defs,
            "substrate_layers": substrate_layers,
            "overlay_stack": overlay_stack,
            "base_substrate_thickness_mm": t_sub,
        }

    material_defs = {
        "MAT_SUB": {"E": e_sub, "nu": 0.35},
        "MAT_PASSIVE": {"E": max(e_sub * 1.4, e_pkg * 0.35), "nu": 0.35},
        "MAT_OTHER": {"E": max(e_sub * 1.8, e_pkg * 0.5), "nu": 0.35},
        "MAT_CONNECTOR": {"E": max(e_sub * 2.5, e_pkg * 0.75), "nu": 0.35},
        "MAT_IC": {"E": max(e_sub * 4.0, e_pkg), "nu": 0.35},
    }
    section_thickness = {
        "substrate": t_sub,
        "passive": t_sub * 2.0,
        "other": t_sub * 3.0,
        "connector": t_sub * 4.0,
        "ic": t_sub * 5.5,
    }
    return {
        "profile_name": "equivalent_shell_v1",
        "section_mode": "equivalent",
        "material_defs": material_defs,
        "section_thickness": section_thickness,
        "base_substrate_thickness_mm": t_sub,
    }


def emit_ids(keyword: str, name: str, ids: list[int]) -> list[str]:
    """Emit comma-chunked Abaqus NSET/ELSET lines."""
    if not ids:
        return []
    lines = ["*{}, {}".format(keyword, name)]
    chunk = []
    for idx, item in enumerate(ids, start=1):
        chunk.append(str(item))
        if len(chunk) == 16 or idx == len(ids):
            lines.append(", ".join(chunk))
            chunk = []
    return lines


def emit_material_lines(profile: dict) -> list[str]:
    """Emit Abaqus material blocks for a resolved profile."""
    lines: list[str] = []
    for material_name, cfg in profile["material_defs"].items():
        lines += [
            "*Material, name={}".format(material_name),
            "*Elastic",
            "{:.6f}, {:.6f}".format(cfg["E"], cfg.get("nu", 0.35)),
        ]
    return lines


def emit_section_lines(profile: dict, elem_sets: dict[str, list[int]]) -> list[str]:
    """Emit section definitions for either equivalent or layered shell decks."""
    if profile["section_mode"] == "layered":
        set_to_key = {
            "E_SUBSTRATE": "substrate",
            "E_PASSIVE": "passive",
            "E_OTHER": "other",
            "E_CONNECTOR": "connector",
            "E_IC": "ic",
        }
        lines: list[str] = []
        for set_name, key in set_to_key.items():
            if not elem_sets.get(set_name):
                continue
            lines.append("*Shell Section, composite, elset={}".format(set_name))
            stack = list(profile["substrate_layers"])
            if key != "substrate":
                stack.extend(profile["overlay_stack"].get(key, []))
            for layer in stack:
                lines.append(
                    "{:.6f}, {}, {}, {:.6f}".format(
                        layer["thickness"],
                        layer.get("nint", 3),
                        layer["material"],
                        layer.get("angle", 0.0),
                    )
                )
        return lines

    thickness = profile["section_thickness"]
    material_map = {
        "E_SUBSTRATE": ("MAT_SUB", thickness["substrate"]),
        "E_PASSIVE": ("MAT_PASSIVE", thickness["passive"]),
        "E_OTHER": ("MAT_OTHER", thickness["other"]),
        "E_CONNECTOR": ("MAT_CONNECTOR", thickness["connector"]),
        "E_IC": ("MAT_IC", thickness["ic"]),
    }
    lines = []
    for set_name, (material_name, value) in material_map.items():
        if not elem_sets.get(set_name):
            continue
        lines += [
            "*Shell Section, elset={}, material={}".format(set_name, material_name),
            "{:.6f}, 5".format(value),
        ]
    return lines


def generate_builtin_shell_inp(
    layout: dict,
    load_case: dict,
    out_path: Path,
    mesh_size_mm: float,
    base_substrate_thickness_mm: float,
    bend_scale: float,
    step_initial_inc: float,
    step_total_time: float,
    step_min_inc: float,
    step_max_inc: float,
    step_stabilize_dissipation: float,
) -> dict:
    """Generate a simple shell-based smoke-test Abaqus input deck."""
    mesh = build_builtin_mesh_data(layout=layout, load_case=load_case, mesh_size_mm=mesh_size_mm, bend_scale=bend_scale)
    profile = build_material_profile(
        load_case=load_case,
        base_substrate_thickness_mm=base_substrate_thickness_mm,
        material_version="01",
    )
    board_x_mm = mesh["board_x_mm"]
    board_y_mm = mesh["board_y_mm"]
    nx = mesh["nx"]
    ny = mesh["ny"]
    dx = mesh["dx"]
    dy = mesh["dy"]
    node_lines = mesh["node_lines"]
    node_sets = mesh["node_sets"]
    boundary_u3 = mesh["boundary_u3"]
    element_lines = mesh["element_lines"]
    elem_sets = mesh["elem_sets"]
    bc_type = mesh["bc_type"]

    lines = [
        "*Heading",
        "** FlexChip built-in Abaqus smoke-test shell model",
        "*Preprint, echo=NO, model=NO, history=NO, contact=NO",
        "*Node",
        *node_lines,
        "*Element, type=S4R",
        *element_lines,
    ]
    lines += emit_ids("Nset", "nset=LEFT_EDGE", node_sets["LEFT_EDGE"])
    lines += emit_ids("Nset", "nset=RIGHT_EDGE", node_sets["RIGHT_EDGE"])
    lines += emit_ids("Nset", "nset=TOP_EDGE", node_sets["TOP_EDGE"])
    lines += emit_ids("Nset", "nset=BOTTOM_EDGE", node_sets["BOTTOM_EDGE"])
    lines += emit_ids("Nset", "nset=CORNER_NODES", node_sets["CORNER_NODES"])
    lines += emit_ids("Elset", "elset=E_ALL", elem_sets["E_ALL"])
    lines += emit_ids("Elset", "elset=E_SUBSTRATE", elem_sets["E_SUBSTRATE"])
    lines += emit_ids("Elset", "elset=E_PASSIVE", elem_sets["E_PASSIVE"])
    lines += emit_ids("Elset", "elset=E_OTHER", elem_sets["E_OTHER"])
    lines += emit_ids("Elset", "elset=E_CONNECTOR", elem_sets["E_CONNECTOR"])
    lines += emit_ids("Elset", "elset=E_IC", elem_sets["E_IC"])
    lines += emit_ids("Elset", "elset=E_COMPONENTS", elem_sets["E_COMPONENTS"])
    lines += emit_ids("Elset", "elset=E_COMPONENT_REGION", elem_sets["E_COMPONENT_REGION"])
    lines += emit_ids("Elset", "elset=E_INTERFACE_RING", elem_sets["E_INTERFACE_RING"])
    lines += emit_ids("Elset", "elset=E_IC_REGION", elem_sets["E_IC_REGION"])
    lines += emit_ids("Elset", "elset=E_IC_EDGE_RING", elem_sets["E_IC_EDGE_RING"])
    lines += emit_ids("Elset", "elset=E_CONNECTOR_REGION", elem_sets["E_CONNECTOR_REGION"])
    lines += emit_ids("Elset", "elset=E_CONNECTOR_EDGE_RING", elem_sets["E_CONNECTOR_EDGE_RING"])
    lines += emit_material_lines(profile)
    lines += emit_section_lines(profile, elem_sets)

    static_keyword = "*Static"
    if step_stabilize_dissipation > 0.0:
        static_keyword = f"*Static, stabilize={step_stabilize_dissipation:.6g}"

    lines += [
        "*Step, name=BEND_STEP, nlgeom=YES",
        static_keyword,
        "{:.6g}, {:.6g}, {:.6g}, {:.6g}".format(
            step_initial_inc,
            step_total_time,
            step_min_inc,
            step_max_inc,
        ),
        "** Basic support conditions",
    ]

    bc_type = load_case.get("bc_type", "")
    if bc_type == "one_edge_clamped":
        lines += [
            "*Boundary",
            "LEFT_EDGE, 1, 2, 0.0",
            "LEFT_EDGE, 4, 6, 0.0",
        ]
    elif bc_type == "two_edge_clamped":
        lines += [
            "*Boundary",
            "LEFT_EDGE, 1, 2, 0.0",
            "LEFT_EDGE, 4, 6, 0.0",
            "RIGHT_EDGE, 1, 2, 0.0",
            "RIGHT_EDGE, 4, 6, 0.0",
        ]
    else:
        lines += [
            "*Boundary",
            "CORNER_NODES, 1, 2, 0.0",
            "CORNER_NODES, 4, 6, 0.0",
        ]

    lines += ["** Prescribed boundary curvature via U3 on outer boundary nodes", "*Boundary"]
    seen_boundary = set(
        node_sets["LEFT_EDGE"] + node_sets["RIGHT_EDGE"] + node_sets["TOP_EDGE"] + node_sets["BOTTOM_EDGE"]
    )
    for node_label, u3 in boundary_u3:
        if node_label in seen_boundary:
            lines.append("{}, 3, 3, {:.6f}".format(node_label, u3))

    lines += [
        "*Output, field, variable=PRESELECT",
        "*Element Output",
        "S",
        "E",
        "*Node Output",
        "U",
        "*End Step",
    ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "builder_mode": "built_in_shell_smoke_v1",
        "material_profile_name": profile["profile_name"],
        "section_mode": profile["section_mode"],
        "board_span_x_mm": board_x_mm,
        "board_span_y_mm": board_y_mm,
        "nx": nx,
        "ny": ny,
        "dx_mm": dx,
        "dy_mm": dy,
        "mesh_size_mm": mesh_size_mm,
        "base_substrate_thickness_mm": base_substrate_thickness_mm,
        "bend_scale": bend_scale,
        "step_initial_inc": step_initial_inc,
        "step_total_time": step_total_time,
        "step_min_inc": step_min_inc,
        "step_max_inc": step_max_inc,
        "step_stabilize_dissipation": step_stabilize_dissipation,
        "n_nodes": len(node_lines),
        "n_elements": len(element_lines),
        "n_component_elements": len(elem_sets["E_COMPONENTS"]),
        "n_component_region_elements": len(elem_sets["E_COMPONENT_REGION"]),
        "n_interface_ring_elements": len(elem_sets["E_INTERFACE_RING"]),
        "n_ic_region_elements": len(elem_sets["E_IC_REGION"]),
        "n_connector_region_elements": len(elem_sets["E_CONNECTOR_REGION"]),
        "region_pad_mm": mesh["region_pad_mm"],
        "ring_pad_mm": mesh["ring_pad_mm"],
        "bc_type": bc_type,
    }


def generate_builtin_layered_shell_inp(
    layout: dict,
    load_case: dict,
    out_path: Path,
    mesh_size_mm: float,
    base_substrate_thickness_mm: float,
    bend_scale: float,
    step_initial_inc: float,
    step_total_time: float,
    step_min_inc: float,
    step_max_inc: float,
    step_stabilize_dissipation: float,
    material_version: str,
) -> dict:
    """Generate a layered-shell batch deck that preserves throughput while exposing better physics hooks."""
    mesh = build_builtin_mesh_data(layout=layout, load_case=load_case, mesh_size_mm=mesh_size_mm, bend_scale=bend_scale)
    resolved_material_version = material_version if str(material_version or "").lower() not in {"", "01"} else "02"
    profile = build_material_profile(
        load_case=load_case,
        base_substrate_thickness_mm=base_substrate_thickness_mm,
        material_version=resolved_material_version,
    )
    board_x_mm = mesh["board_x_mm"]
    board_y_mm = mesh["board_y_mm"]
    node_sets = mesh["node_sets"]
    boundary_u3 = mesh["boundary_u3"]
    elem_sets = mesh["elem_sets"]
    lines = [
        "*Heading",
        "** FlexChip built-in layered-shell prototype model",
        "*Preprint, echo=NO, model=NO, history=NO, contact=NO",
        "*Node",
        *mesh["node_lines"],
        "*Element, type=S4R",
        *mesh["element_lines"],
    ]
    lines += emit_ids("Nset", "nset=LEFT_EDGE", node_sets["LEFT_EDGE"])
    lines += emit_ids("Nset", "nset=RIGHT_EDGE", node_sets["RIGHT_EDGE"])
    lines += emit_ids("Nset", "nset=TOP_EDGE", node_sets["TOP_EDGE"])
    lines += emit_ids("Nset", "nset=BOTTOM_EDGE", node_sets["BOTTOM_EDGE"])
    lines += emit_ids("Nset", "nset=CORNER_NODES", node_sets["CORNER_NODES"])
    lines += emit_ids("Elset", "elset=E_ALL", elem_sets["E_ALL"])
    lines += emit_ids("Elset", "elset=E_SUBSTRATE", elem_sets["E_SUBSTRATE"])
    lines += emit_ids("Elset", "elset=E_PASSIVE", elem_sets["E_PASSIVE"])
    lines += emit_ids("Elset", "elset=E_OTHER", elem_sets["E_OTHER"])
    lines += emit_ids("Elset", "elset=E_CONNECTOR", elem_sets["E_CONNECTOR"])
    lines += emit_ids("Elset", "elset=E_IC", elem_sets["E_IC"])
    lines += emit_ids("Elset", "elset=E_COMPONENTS", elem_sets["E_COMPONENTS"])
    lines += emit_ids("Elset", "elset=E_COMPONENT_REGION", elem_sets["E_COMPONENT_REGION"])
    lines += emit_ids("Elset", "elset=E_INTERFACE_RING", elem_sets["E_INTERFACE_RING"])
    lines += emit_ids("Elset", "elset=E_IC_REGION", elem_sets["E_IC_REGION"])
    lines += emit_ids("Elset", "elset=E_IC_EDGE_RING", elem_sets["E_IC_EDGE_RING"])
    lines += emit_ids("Elset", "elset=E_CONNECTOR_REGION", elem_sets["E_CONNECTOR_REGION"])
    lines += emit_ids("Elset", "elset=E_CONNECTOR_EDGE_RING", elem_sets["E_CONNECTOR_EDGE_RING"])
    lines += emit_material_lines(profile)
    lines += emit_section_lines(profile, elem_sets)

    static_keyword = "*Static"
    if step_stabilize_dissipation > 0.0:
        static_keyword = f"*Static, stabilize={step_stabilize_dissipation:.6g}"

    lines += [
        "*Step, name=BEND_STEP, nlgeom=YES",
        static_keyword,
        "{:.6g}, {:.6g}, {:.6g}, {:.6g}".format(
            step_initial_inc,
            step_total_time,
            step_min_inc,
            step_max_inc,
        ),
        "** Basic support conditions",
    ]
    bc_type = mesh["bc_type"]
    if bc_type == "one_edge_clamped":
        lines += [
            "*Boundary",
            "LEFT_EDGE, 1, 2, 0.0",
            "LEFT_EDGE, 4, 6, 0.0",
        ]
    elif bc_type == "two_edge_clamped":
        lines += [
            "*Boundary",
            "LEFT_EDGE, 1, 2, 0.0",
            "LEFT_EDGE, 4, 6, 0.0",
            "RIGHT_EDGE, 1, 2, 0.0",
            "RIGHT_EDGE, 4, 6, 0.0",
        ]
    else:
        lines += [
            "*Boundary",
            "CORNER_NODES, 1, 2, 0.0",
            "CORNER_NODES, 4, 6, 0.0",
        ]
    lines += ["** Prescribed boundary curvature via U3 on outer boundary nodes", "*Boundary"]
    seen_boundary = set(
        node_sets["LEFT_EDGE"] + node_sets["RIGHT_EDGE"] + node_sets["TOP_EDGE"] + node_sets["BOTTOM_EDGE"]
    )
    for node_label, u3 in boundary_u3:
        if node_label in seen_boundary:
            lines.append("{}, 3, 3, {:.6f}".format(node_label, u3))
    lines += [
        "*Output, field, variable=PRESELECT",
        "*Element Output",
        "S",
        "E",
        "*Node Output",
        "U",
        "*End Step",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "builder_mode": "built_in_layered_shell_v1",
        "resolved_material_version": resolved_material_version,
        "material_profile_name": profile["profile_name"],
        "section_mode": profile["section_mode"],
        "layered_shell_enabled": True,
        "substrate_layer_count": len(profile.get("substrate_layers", [])),
        "component_overlay_keys": sorted(profile.get("overlay_stack", {}).keys()),
        "board_span_x_mm": board_x_mm,
        "board_span_y_mm": board_y_mm,
        "nx": mesh["nx"],
        "ny": mesh["ny"],
        "dx_mm": mesh["dx"],
        "dy_mm": mesh["dy"],
        "mesh_size_mm": mesh_size_mm,
        "base_substrate_thickness_mm": base_substrate_thickness_mm,
        "bend_scale": bend_scale,
        "step_initial_inc": step_initial_inc,
        "step_total_time": step_total_time,
        "step_min_inc": step_min_inc,
        "step_max_inc": step_max_inc,
        "step_stabilize_dissipation": step_stabilize_dissipation,
        "n_nodes": len(mesh["node_lines"]),
        "n_elements": len(mesh["element_lines"]),
        "n_component_elements": len(elem_sets["E_COMPONENTS"]),
        "n_component_region_elements": len(elem_sets["E_COMPONENT_REGION"]),
        "n_interface_ring_elements": len(elem_sets["E_INTERFACE_RING"]),
        "n_ic_region_elements": len(elem_sets["E_IC_REGION"]),
        "n_connector_region_elements": len(elem_sets["E_CONNECTOR_REGION"]),
        "region_pad_mm": mesh["region_pad_mm"],
        "ring_pad_mm": mesh["ring_pad_mm"],
        "bc_type": bc_type,
    }


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Prepare and run Abaqus stress batch jobs.")
    p.add_argument(
        "--job-manifest",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "job_manifest" / "jobs.csv"),
        help="Job manifest CSV path.",
    )
    p.add_argument(
        "--layouts",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "layouts" / "layouts.jsonl"),
        help="Layouts JSONL path used when building a manifest.",
    )
    p.add_argument(
        "--loads",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "load_cases" / "load_cases.csv"),
        help="Load case CSV path used when building a manifest.",
    )
    p.add_argument(
        "--out-root",
        default=str(DEFAULT_PIPELINE_ROOT / "runs"),
        help="Per-job run directory root.",
    )
    p.add_argument("--material-version", default="01", help="Material profile version label.")
    p.add_argument("--mesh-version", default="01", help="Mesh profile version label.")
    p.add_argument("--max-parallel", type=int, default=1, help="Currently reserved; jobs run sequentially.")
    p.add_argument("--resume", action="store_true", help="Skip jobs already marked succeeded.")
    p.add_argument("--build-manifest-only", action="store_true", help="Only emit jobs.csv.")
    p.add_argument("--limit", type=int, default=0, help="Optional job limit.")
    p.add_argument("--abaqus-cmd", default="abaqus", help="Abaqus launcher command.")
    p.add_argument(
        "--builder-mode",
        default="built_in_shell",
        choices=["built_in_shell", "built_in_layered_shell", "cae_noGUI", "python"],
        help="How to generate the Abaqus input file.",
    )
    p.add_argument("--builder-script", default="", help="Optional external Abaqus builder script path.")
    p.add_argument("--cpus", type=int, default=1, help="CPU count for Abaqus job execution.")
    p.add_argument("--solver-timeout-s", type=float, default=1800, help="Solver timeout in seconds.")
    p.add_argument("--post-timeout-s", type=float, default=300, help="Postprocess timeout in seconds.")
    p.add_argument(
        "--solver-work-root",
        default="C:/flexchip_abaqus_work",
        help="ASCII-safe working root used for Abaqus solver staging.",
    )
    p.add_argument("--mesh-size-mm", type=float, default=5.0, help="Built-in shell mesh size.")
    p.add_argument(
        "--base-substrate-thickness-mm",
        type=float,
        default=0.10,
        help="Baseline substrate shell thickness for built-in smoke tests.",
    )
    p.add_argument(
        "--bend-scale",
        type=float,
        default=0.02,
        help="Scale factor applied to curvature-derived U3 boundary displacements.",
    )
    p.add_argument("--step-initial-inc", type=float, default=0.1, help="Initial static-step increment.")
    p.add_argument("--step-total-time", type=float, default=1.0, help="Total static-step time.")
    p.add_argument("--step-min-inc", type=float, default=1e-05, help="Minimum static-step increment.")
    p.add_argument("--step-max-inc", type=float, default=0.1, help="Maximum static-step increment.")
    p.add_argument(
        "--step-stabilize-dissipation",
        type=float,
        default=0.0,
        help="Optional Abaqus automatic stabilization dissipation factor; 0 disables stabilization.",
    )
    p.add_argument("--skip-postprocess", action="store_true", help="Do not call postprocess_stress_results.py.")
    p.add_argument(
        "--postprocess-script",
        default=str(Path(__file__).resolve().with_name("postprocess_stress_results.py")),
        help="Python wrapper script used for ODB postprocessing.",
    )
    return p


def main() -> None:
    args = make_parser().parse_args()

    job_manifest_path = Path(args.job_manifest)
    jobs = read_csv_rows(job_manifest_path)

    layouts = read_jsonl(args.layouts)
    loads = read_csv_rows(args.loads)
    layout_index = {row.get("layout_id", ""): row for row in layouts}
    load_index = {row.get("load_id", ""): row for row in loads}

    if not jobs:
        jobs = build_jobs(layouts, loads, args.material_version, args.mesh_version)
        write_csv(job_manifest_path, JOB_FIELDS, jobs)

    all_jobs = list(jobs)
    if args.limit > 0:
        jobs = jobs[: args.limit]

    manifest = {
        "schema_version": "job_manifest_build_v1",
        "created_at": utc_now(),
        "num_jobs": len(all_jobs),
        "num_selected_jobs": len(jobs),
        "job_manifest_path": str(job_manifest_path),
        "build_manifest_only": bool(args.build_manifest_only),
        "max_parallel": args.max_parallel,
        "abaqus_cmd": args.abaqus_cmd,
        "builder_mode": args.builder_mode,
        "solver_work_root": str(Path(args.solver_work_root)),
        "is_scaffold_only": False,
    }
    write_json(job_manifest_path.with_name("jobs_manifest.json"), manifest)

    if args.build_manifest_only:
        print(f"Wrote job manifest only: {job_manifest_path}")
        return

    out_root = Path(args.out_root)
    solver_work_root = Path(args.solver_work_root)
    solver_tmp_root = solver_work_root / "_tmp"
    updated_jobs = []
    audit_payloads = []
    audit_rows = []
    created = 0
    skipped = 0

    def add_audit(run_dir: Path, job: dict, write_to_file: bool = True, **extra) -> None:
        audit = write_job_audit(run_dir, job, args, write_to_file=write_to_file, **extra)
        audit_payloads.append(audit)
        audit_rows.append(flatten_job_audit(audit))

    for job in jobs:
        run_dir = out_root / job["job_id"]
        artifacts_dir = run_dir / "artifacts"
        stdout_build = run_dir / "build_stdout.log"
        stderr_build = run_dir / "build_stderr.log"
        stdout_solver = run_dir / "solver_stdout.log"
        stderr_solver = run_dir / "solver_stderr.log"
        stdout_post = run_dir / "post_stdout.log"
        stderr_post = run_dir / "post_stderr.log"

        existing_status = {}
        if args.resume and (run_dir / "status.json").exists():
            existing_status = read_json(run_dir / "status.json", default={}) or {}
            if existing_status.get("status") == "succeeded":
                job["status"] = "succeeded"
                updated_jobs.append(job)
                add_audit(
                    run_dir,
                    job,
                    status="succeeded",
                    message="Skipped because --resume found a succeeded status.json.",
                    skipped_by_resume=True,
                    write_to_file=False,
                )
                skipped += 1
                continue

        run_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        layout = layout_index.get(job["layout_id"])
        load_case = load_index.get(job["load_id"])
        if layout is None or load_case is None:
            update_status(run_dir, job["job_id"], "failed_precheck", "layout_id or load_id missing from inputs")
            job["status"] = "failed_precheck"
            updated_jobs.append(job)
            add_audit(run_dir, job, status="failed_precheck", message="layout_id or load_id missing from inputs")
            continue

        ok, reason = layout_precheck(layout)
        if not ok:
            update_status(run_dir, job["job_id"], "failed_precheck", reason)
            job["status"] = "failed_precheck"
            updated_jobs.append(job)
            add_audit(run_dir, job, status="failed_precheck", message=reason)
            continue

        snapshot = {
            "schema_version": "abaqus_input_snapshot_v1",
            "created_at": utc_now(),
            "job": job,
            "layout": layout,
            "load_case": load_case,
            "builder_mode": args.builder_mode,
            "builder_script": args.builder_script or None,
            "mesh_size_mm": args.mesh_size_mm,
            "base_substrate_thickness_mm": args.base_substrate_thickness_mm,
            "bend_scale": args.bend_scale,
            "step_initial_inc": args.step_initial_inc,
            "step_total_time": args.step_total_time,
            "step_min_inc": args.step_min_inc,
            "step_max_inc": args.step_max_inc,
            "step_stabilize_dissipation": args.step_stabilize_dissipation,
            "is_scaffold_only": False,
        }
        write_json(run_dir / "input_snapshot.json", snapshot)

        inp_path = run_dir / "abaqus_job.inp"
        update_status(run_dir, job["job_id"], "building", "Preparing Abaqus input deck.")

        builder_command = None
        build_returncode = None
        build_runtime = None
        try:
            if args.builder_mode == "built_in_shell":
                model_meta = generate_builtin_shell_inp(
                    layout=layout,
                    load_case=load_case,
                    out_path=inp_path,
                    mesh_size_mm=args.mesh_size_mm,
                    base_substrate_thickness_mm=args.base_substrate_thickness_mm,
                    bend_scale=args.bend_scale,
                    step_initial_inc=args.step_initial_inc,
                    step_total_time=args.step_total_time,
                    step_min_inc=args.step_min_inc,
                    step_max_inc=args.step_max_inc,
                    step_stabilize_dissipation=args.step_stabilize_dissipation,
                )
                write_json(run_dir / "generated_model_metadata.json", model_meta)
            elif args.builder_mode == "built_in_layered_shell":
                model_meta = generate_builtin_layered_shell_inp(
                    layout=layout,
                    load_case=load_case,
                    out_path=inp_path,
                    mesh_size_mm=args.mesh_size_mm,
                    base_substrate_thickness_mm=args.base_substrate_thickness_mm,
                    bend_scale=args.bend_scale,
                    step_initial_inc=args.step_initial_inc,
                    step_total_time=args.step_total_time,
                    step_min_inc=args.step_min_inc,
                    step_max_inc=args.step_max_inc,
                    step_stabilize_dissipation=args.step_stabilize_dissipation,
                    material_version=args.material_version,
                )
                write_json(run_dir / "generated_model_metadata.json", model_meta)
            else:
                if not args.builder_script:
                    raise FileNotFoundError(
                        "builder_script is required for builder_mode not in {built_in_shell, built_in_layered_shell}"
                    )
                builder_script = Path(args.builder_script).resolve()
                if not builder_script.exists():
                    raise FileNotFoundError(f"builder_script not found: {builder_script}")
                if args.builder_mode == "cae_noGUI":
                    command = [
                        args.abaqus_cmd,
                        "cae",
                        f"noGUI={builder_script}",
                        "--",
                        "--run-dir",
                        str(run_dir.resolve()),
                    ]
                    builder_command = command
                else:
                    command = [
                        args.abaqus_cmd,
                        "python",
                        str(builder_script),
                        "--run-dir",
                        str(run_dir.resolve()),
                    ]
                    builder_command = command
                returncode, build_runtime = run_subprocess(
                    command=command,
                    cwd=run_dir,
                    stdout_path=stdout_build,
                    stderr_path=stderr_build,
                    timeout_s=args.solver_timeout_s,
                )
                build_returncode = returncode
                if returncode != 0:
                    raise RuntimeError(f"external builder returned code {returncode}")
                if not inp_path.exists():
                    raise FileNotFoundError("builder finished but abaqus_job.inp was not created")
                write_json(run_dir / "generated_model_metadata.json", {"builder_mode": args.builder_mode, "runtime_s": build_runtime})
        except Exception as exc:
            update_status(run_dir, job["job_id"], "failed_build", str(exc))
            job["status"] = "failed_build"
            updated_jobs.append(job)
            add_audit(
                run_dir,
                job,
                status="failed_build",
                message=str(exc),
                builder_command=builder_command,
                build_returncode=build_returncode,
                build_runtime_s=build_runtime,
            )
            continue

        update_status(run_dir, job["job_id"], "built", "Input deck generated successfully.", input_relpath="abaqus_job.inp")

        artifacts_inp = artifacts_dir / "job.inp"
        shutil.copy2(inp_path, artifacts_inp)

        solver_work_dir = ensure_clean_child_dir(solver_work_root, job["job_id"])
        solver_env = build_abaqus_env(solver_tmp_root)
        solver_inp = solver_work_dir / "job.inp"
        shutil.copy2(inp_path, solver_inp)

        update_status(
            run_dir,
            job["job_id"],
            "solving",
            "Launching Abaqus solver.",
            input_relpath="abaqus_job.inp",
            solver_work_dir=str(solver_work_dir),
            solver_tmp_dir=str(solver_tmp_root.resolve()),
        )
        solver_command = [
            args.abaqus_cmd,
            "job=job",
            "input=job.inp",
            f"cpus={max(1, args.cpus)}",
            "ask_delete=OFF",
            "mp_mode=threads",
            "standard_parallel=solver",
            "order_parallel=off",
            f"scratch={solver_tmp_root.resolve().as_posix()}",
        ]
        solver_returncode = None
        solver_runtime = None
        completion_state = None
        try:
            solver_returncode, solver_runtime = run_subprocess(
                command=solver_command,
                cwd=solver_work_dir,
                stdout_path=stdout_solver,
                stderr_path=stderr_solver,
                timeout_s=args.solver_timeout_s,
                env=solver_env,
            )
        except subprocess.TimeoutExpired:
            update_status(run_dir, job["job_id"], "failed_solver", "Abaqus solver timed out.")
            job["status"] = "failed_solver"
            updated_jobs.append(job)
            add_audit(
                run_dir,
                job,
                status="failed_solver",
                message="Abaqus solver timed out.",
                solver_command=solver_command,
                solver_returncode=solver_returncode,
                solver_runtime_s=solver_runtime,
                completion_state="timeout",
            )
            continue
        except Exception as exc:
            update_status(
                run_dir,
                job["job_id"],
                "failed_solver",
                f"Abaqus solver launch failed: {exc}",
                error_code="solver_launch_error",
                solver_work_dir=str(solver_work_dir),
            )
            job["status"] = "failed_solver"
            updated_jobs.append(job)
            add_audit(
                run_dir,
                job,
                status="failed_solver",
                message=f"Abaqus solver launch failed: {exc}",
                error_code="solver_launch_error",
                solver_command=solver_command,
                solver_returncode=solver_returncode,
                solver_runtime_s=solver_runtime,
                completion_state="launch_error",
            )
            continue

        if solver_returncode == 0:
            completion_state, wait_runtime = wait_for_abaqus_job_completion(
                solver_work_dir,
                "job",
                max(1.0, args.solver_timeout_s - solver_runtime),
            )
            solver_runtime += wait_runtime
            if completion_state == "failed":
                solver_returncode = 1
            elif completion_state == "timeout":
                update_status(run_dir, job["job_id"], "failed_solver", "Abaqus solver timed out while waiting for completion.")
                job["status"] = "failed_solver"
                updated_jobs.append(job)
                add_audit(
                    run_dir,
                    job,
                    status="failed_solver",
                    message="Abaqus solver timed out while waiting for completion.",
                    solver_command=solver_command,
                    solver_returncode=solver_returncode,
                    solver_runtime_s=solver_runtime,
                    completion_state=completion_state,
                )
                continue

        solver_odb_path = solver_work_dir / "job.odb"
        copy_solver_outputs(solver_work_dir, artifacts_dir)
        odb_path = artifacts_dir / "job.odb"
        if solver_returncode != 0 or not odb_path.exists():
            error_code, error_message = classify_solver_failure(stdout_solver, stderr_solver)
            log_excerpt = (
                read_log_excerpt(stderr_solver)
                or read_log_excerpt(stdout_solver)
                or read_log_excerpt(solver_work_dir / "job.log")
                or read_log_excerpt(solver_work_dir / "job.dat")
            )
            update_status(
                run_dir,
                job["job_id"],
                "failed_solver",
                error_message,
                returncode=solver_returncode,
                runtime_s=solver_runtime,
                error_code=error_code,
                log_excerpt=log_excerpt,
                solver_work_dir=str(solver_work_dir),
            )
            job["status"] = "failed_solver"
            updated_jobs.append(job)
            add_audit(
                run_dir,
                job,
                status="failed_solver",
                message=error_message,
                error_code=error_code,
                solver_command=solver_command,
                solver_returncode=solver_returncode,
                solver_runtime_s=solver_runtime,
                completion_state=completion_state,
            )
            continue

        update_status(
            run_dir,
            job["job_id"],
            "solved",
            "Abaqus solver completed successfully.",
            returncode=solver_returncode,
            runtime_s=solver_runtime,
            odb_relpath="artifacts/job.odb",
            solver_work_dir=str(solver_work_dir),
        )

        if not args.skip_postprocess:
            update_status(
                run_dir,
                job["job_id"],
                "postprocessing",
                "Extracting stress metrics from ODB.",
                runtime_s=solver_runtime,
                odb_relpath="artifacts/job.odb",
                solver_work_dir=str(solver_work_dir),
            )
            post_command = [
                sys.executable,
                str(Path(args.postprocess_script).resolve()),
                "--run-dir",
                str(run_dir.resolve()),
                "--abaqus-cmd",
                args.abaqus_cmd,
                "--odb-path",
                str(solver_odb_path.resolve()),
                "--abaqus-tmp-root",
                str(solver_tmp_root.resolve()),
            ]
            post_returncode = None
            post_runtime = None
            try:
                post_returncode, post_runtime = run_subprocess(
                    command=post_command,
                    cwd=solver_work_dir,
                    stdout_path=stdout_post,
                    stderr_path=stderr_post,
                    timeout_s=args.post_timeout_s,
                    env=solver_env,
                )
            except subprocess.TimeoutExpired:
                update_status(run_dir, job["job_id"], "failed_postprocess", "ODB postprocessing timed out.")
                job["status"] = "failed_postprocess"
                updated_jobs.append(job)
                add_audit(
                    run_dir,
                    job,
                    status="failed_postprocess",
                    message="ODB postprocessing timed out.",
                    solver_command=solver_command,
                    post_command=post_command,
                    solver_returncode=solver_returncode,
                    post_returncode=post_returncode,
                    solver_runtime_s=solver_runtime,
                    post_runtime_s=post_runtime,
                    completion_state=completion_state,
                )
                continue
            except Exception as exc:
                update_status(
                    run_dir,
                    job["job_id"],
                    "failed_postprocess",
                    f"ODB postprocessing launch failed: {exc}",
                    error_code="postprocess_launch_error",
                )
                job["status"] = "failed_postprocess"
                updated_jobs.append(job)
                add_audit(
                    run_dir,
                    job,
                    status="failed_postprocess",
                    message=f"ODB postprocessing launch failed: {exc}",
                    error_code="postprocess_launch_error",
                    solver_command=solver_command,
                    post_command=post_command,
                    solver_returncode=solver_returncode,
                    post_returncode=post_returncode,
                    solver_runtime_s=solver_runtime,
                    post_runtime_s=post_runtime,
                    completion_state=completion_state,
                )
                continue

            if post_returncode != 0 or not (run_dir / "response_summary.json").exists():
                update_status(
                    run_dir,
                    job["job_id"],
                    "failed_postprocess",
                    f"ODB postprocessing failed with return code {post_returncode}.",
                )
                job["status"] = "failed_postprocess"
                updated_jobs.append(job)
                add_audit(
                    run_dir,
                    job,
                    status="failed_postprocess",
                    message=f"ODB postprocessing failed with return code {post_returncode}.",
                    solver_command=solver_command,
                    post_command=post_command,
                    solver_returncode=solver_returncode,
                    post_returncode=post_returncode,
                    solver_runtime_s=solver_runtime,
                    post_runtime_s=post_runtime,
                    completion_state=completion_state,
                )
                continue
        else:
            post_command = None
            post_returncode = None
            post_runtime = None

        update_status(
            run_dir,
            job["job_id"],
            "succeeded",
            "Solver and postprocessing completed successfully.",
            odb_relpath="artifacts/job.odb",
            runtime_s=solver_runtime,
            solver_work_dir=str(solver_work_dir),
        )
        job["status"] = "succeeded"
        updated_jobs.append(job)
        add_audit(
            run_dir,
            job,
            status="succeeded",
            message="Solver and postprocessing completed successfully.",
            solver_command=solver_command,
            post_command=post_command,
            solver_returncode=solver_returncode,
            post_returncode=post_returncode,
            solver_runtime_s=solver_runtime,
            post_runtime_s=post_runtime,
            completion_state=completion_state,
        )
        created += 1

    write_csv(job_manifest_path, JOB_FIELDS, merge_updated_jobs(all_jobs, updated_jobs))
    if audit_rows:
        write_csv(out_root / "job_audit.csv", JOB_AUDIT_FIELDS, audit_rows)
        write_jsonl(out_root / "job_audit.jsonl", audit_payloads)
        write_json(
            out_root / "job_audit_manifest.json",
            {
                "schema_version": "abaqus_job_audit_manifest_v1",
                "created_at": utc_now(),
                "out_root": str(out_root.resolve()),
                "job_manifest_path": str(job_manifest_path.resolve()),
                "num_audited_jobs": len(audit_rows),
                "job_audit_csv": str((out_root / "job_audit.csv").resolve()),
                "job_audit_jsonl": str((out_root / "job_audit.jsonl").resolve()),
            },
        )
    print(f"Finished Abaqus batch run root: {out_root}")
    print(f"Succeeded this invocation: {created}")
    if skipped:
        print(f"Skipped succeeded jobs due to --resume: {skipped}")


if __name__ == "__main__":
    main()
