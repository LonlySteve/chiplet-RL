"""
Common helpers for the Phase 4 stress pipeline scaffolds.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline"


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dir(path: Path | str) -> Path:
    """Create a directory and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path: Path | str) -> Path:
    """Create the parent directory for a file path and return the file path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path | str, default=None):
    """Load JSON if it exists, otherwise return default."""
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path | str, payload) -> Path:
    """Write JSON with stable formatting."""
    path = ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    return Path(path)


def read_jsonl(path: Path | str) -> list[dict]:
    """Read a JSONL file into a list of dictionaries."""
    path = Path(path)
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> Path:
    """Write JSONL records."""
    path = ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            f.write("\n")
    return Path(path)


def read_csv_rows(path: Path | str) -> list[dict]:
    """Read a CSV file into a list of dictionaries."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path | str, fieldnames: list[str], rows: Iterable[dict]) -> Path:
    """Write CSV rows with a fixed header."""
    path = ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return Path(path)


def detect_component_type(refdes: str, footprint: str = "", value: str = "") -> str:
    """Infer a coarse component type from reference designator and package metadata."""
    if not refdes:
        return "Other"
    refdes_upper = str(refdes).upper()
    footprint_upper = str(footprint or "").upper()
    value_upper = str(value or "").upper()

    connector_refdes_prefixes = ("J", "JP", "CON", "CN", "CT", "TP", "TM", "TX", "RX")
    connector_tokens = (
        "CONNECTOR",
        "CONN",
        "HEADER",
        "SOCKET",
        "FPC",
        "FFC",
        "PAD-",
        "TEST-POINT",
        "TEST_POINT",
        "POGO",
        "SPRING",
        "CONTACT",
    )

    if refdes_upper.startswith("U"):
        return "IC"
    if refdes_upper.startswith(connector_refdes_prefixes):
        return "Connector"
    if any(token in footprint_upper for token in connector_tokens) or any(token in value_upper for token in connector_tokens):
        return "Connector"
    if refdes_upper[0] in {"R", "C", "L"}:
        return "Passive"
    return "Other"


def default_stiffness_proxy(component_type: str) -> float:
    """Return a coarse stiffness proxy used by the scaffolds."""
    mapping = {
        "IC": 1.0,
        "Connector": 0.8,
        "Passive": 0.3,
        "Other": 0.5,
    }
    return mapping.get(component_type, 0.5)


def slugify(text: str) -> str:
    """Convert a string into a filesystem-friendly identifier."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    return text.strip("_") or "item"


def build_job_id(
    layout_id: str,
    load_id: str,
    material_version: str,
    mesh_version: str,
) -> str:
    """Build a stable job identifier."""
    return (
        f"job_{slugify(layout_id)}__{slugify(load_id)}__"
        f"m{slugify(material_version)}__g{slugify(mesh_version)}"
    )


def prepare_subprocess_command(command: list[str]) -> list[str]:
    """Resolve launchers such as abaqus.bat into a subprocess-safe command."""
    if not command:
        return []
    head = str(command[0])
    resolved = shutil.which(head) or head
    suffix = Path(resolved).suffix.lower()
    tail = [str(item) for item in command[1:]]
    if sys.platform.startswith("win") and suffix in {".bat", ".cmd"}:
        return ["cmd", "/c", resolved, *tail]
    return [resolved, *tail]


def default_risk_config() -> dict:
    """Return a default robust risk configuration."""
    return {
        "schema_version": "risk_config_v1",
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 1.0,
        "metric_weights": {
            "sigma_vm_max": 1.0,
            "sigma_vm_p95": 1.0,
            "high_stress_area_ratio": 1.0,
        },
        "sigma_ref_mpa": 100.0,
    }
