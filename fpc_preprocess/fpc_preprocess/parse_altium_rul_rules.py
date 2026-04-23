"""Parse an Altium .RUL file into machine-readable routing rule summaries.

This helper converts the exported rule text into:
  - a flat CSV for quick inspection;
  - a structured JSON summary keyed by RULEKIND;
  - a short Markdown brief with the routing settings that matter most for
    future routability labeling.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from stress_pipeline_common import ensure_parent, slugify, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_RUL = REPO_ROOT / "hwrul" / "HW_V2.4.RUL"
DEFAULT_PCBDOC = REPO_ROOT / "hwrul" / "HW_V2.4.pcbdoc"
DEFAULT_PCBLIB = REPO_ROOT / "hwrul" / "HW_V2.4.PcbLib"
DEFAULT_NETLIST = REPO_ROOT / "wandai_data" / "wandai_data" / "Netlist_HW_V2.4_2026-03-27.net"
DEFAULT_BOM = REPO_ROOT / "wandai_data" / "wandai_data" / "BOM_HW_V2.4_HW_V2.4_2026-03-27.xlsx"
DEFAULT_DXF = REPO_ROOT / "wandai_data" / "wandai_data" / "DXF_HW_V2.4_2026-03-27_AutoCAD2007.dxf"
DEFAULT_OUT_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability" / "analysis" / "hw_v24_routing_rules"

UNIT_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(mil|mm)?\s*$", re.IGNORECASE)

CSV_FIELDS = [
    "rule_index",
    "RULEKIND",
    "NAME",
    "ENABLED",
    "PRIORITY",
    "LAYER",
    "NETSCOPE",
    "LAYERKIND",
    "SCOPE1EXPRESSION",
    "SCOPE2EXPRESSION",
    "UNIQUEID",
    "COMMENT",
    "numeric_fields",
    "boolean_fields",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Parse an Altium .RUL file into machine-readable summaries.")
    p.add_argument("--rul", default=str(DEFAULT_RUL), help="Path to the .RUL file.")
    p.add_argument("--pcbdoc", default=str(DEFAULT_PCBDOC), help="Optional path to the board document used with this rule set.")
    p.add_argument("--pcblib", default=str(DEFAULT_PCBLIB), help="Optional path to the PCB library used with this rule set.")
    p.add_argument("--netlist", default=str(DEFAULT_NETLIST), help="Optional path to the matching netlist export.")
    p.add_argument("--bom", default=str(DEFAULT_BOM), help="Optional path to the matching BOM export.")
    p.add_argument("--dxf", default=str(DEFAULT_DXF), help="Optional path to the matching board-outline DXF export.")
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Output directory for JSON/CSV/Markdown artifacts.")
    return p


def parse_unit_value(raw: str):
    """Return a normalized scalar with unit information when possible."""
    if raw in ("TRUE", "FALSE"):
        return raw == "TRUE"
    match = UNIT_RE.match(str(raw))
    if not match:
        try:
            if "." in str(raw):
                return float(raw)
            return int(raw)
        except ValueError:
            return raw
    value = float(match.group(1))
    unit = (match.group(2) or "").lower()
    if unit:
        return {
            "value": value,
            "unit": unit,
        }
    if value.is_integer():
        return int(value)
    return value


def parse_internal_clearance_map(raw: str) -> dict[str, dict]:
    """Parse OBJECTCLEARANCES values that store 1e-4 mil units."""
    result = {}
    for item in str(raw or "").split(";"):
        item = item.strip()
        if not item or ":" not in item:
            continue
        pair_name, value = item.split(":", 1)
        try:
            mil = float(value) / 10000.0
        except ValueError:
            continue
        result[pair_name] = {
            "raw_internal": int(float(value)),
            "mil": mil,
        }
    return result


def parse_rule_line(line: str) -> dict:
    """Parse one exported .RUL line into a field dictionary."""
    line = line.strip()
    if not line:
        return {}
    if line.endswith("?"):
        line = line[:-1]
    fields = {}
    for token in line.split("|"):
        if not token or "=" not in token:
            continue
        key, value = token.split("=", 1)
        clean_value = value.replace("\ufffd", "").strip()
        fields[key.strip()] = clean_value
    return fields


def extract_numeric_fields(rule: dict) -> dict:
    """Collect simple numeric/unit-bearing fields from one rule."""
    numeric = {}
    for key, raw in rule.items():
        if key in {"OBJECTCLEARANCES"}:
            continue
        parsed = parse_unit_value(raw)
        if isinstance(parsed, (bool, int, float)):
            numeric[key] = parsed
        elif isinstance(parsed, dict) and "unit" in parsed:
            numeric[key] = parsed
    return numeric


def extract_boolean_fields(rule: dict) -> dict:
    """Collect boolean-valued fields from one rule."""
    return {
        key: (value == "TRUE")
        for key, value in rule.items()
        if value in {"TRUE", "FALSE"}
    }


def summarize_by_kind(parsed_rules: list[dict]) -> dict:
    """Build a structured summary keyed by RULEKIND."""
    summary: dict[str, list[dict]] = {}
    for rule in parsed_rules:
        kind = str(rule.get("RULEKIND", "Unknown"))
        summary.setdefault(kind, []).append(
            {
                "rule_index": rule["rule_index"],
                "name": rule.get("NAME", ""),
                "enabled": rule.get("ENABLED") == "TRUE",
                "priority": int(rule["PRIORITY"]) if str(rule.get("PRIORITY", "")).isdigit() else rule.get("PRIORITY", ""),
                "layer": rule.get("LAYER", ""),
                "scope1": rule.get("SCOPE1EXPRESSION", ""),
                "scope2": rule.get("SCOPE2EXPRESSION", ""),
                "numeric_fields": extract_numeric_fields(rule),
                "boolean_fields": extract_boolean_fields(rule),
                "object_clearances": parse_internal_clearance_map(rule.get("OBJECTCLEARANCES", "")),
                "raw_fields": rule,
            }
        )
    for kind in summary:
        summary[kind] = sorted(
            summary[kind],
            key=lambda item: (
                1 if not item["enabled"] else 0,
                item["priority"] if isinstance(item["priority"], int) else 9999,
                item["name"],
            ),
        )
    return summary


def select_enabled_rules(summary_by_kind: dict, kind: str) -> list[dict]:
    return [item for item in summary_by_kind.get(kind, []) if item.get("enabled")]


def derive_routing_baseline(summary_by_kind: dict) -> dict:
    """Extract a compact baseline for future routability labels."""
    width_rules = select_enabled_rules(summary_by_kind, "Width")
    clearance_rules = select_enabled_rules(summary_by_kind, "Clearance")
    via_rules = select_enabled_rules(summary_by_kind, "RoutingVias")
    board_edge_rules = select_enabled_rules(summary_by_kind, "BoardOutlineClearance")
    diff_pair_rules = select_enabled_rules(summary_by_kind, "DiffPairsRouting")
    topology_rules = select_enabled_rules(summary_by_kind, "RoutingTopology")
    layer_rules = select_enabled_rules(summary_by_kind, "RoutingLayers")
    corner_rules = select_enabled_rules(summary_by_kind, "RoutingCorners")
    component_clearance_rules = select_enabled_rules(summary_by_kind, "ComponentClearance")

    allowed_layers = []
    if layer_rules:
        raw = layer_rules[0]["raw_fields"]
        for key, value in raw.items():
            if key.endswith("_V5") and value == "TRUE":
                allowed_layers.append(key.replace("_V5", ""))

    return {
        "width_rules": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "min_limit": rule["numeric_fields"].get("MINLIMIT"),
                "preferred_width": rule["numeric_fields"].get("PREFEREDWIDTH"),
                "max_limit": rule["numeric_fields"].get("MAXLIMIT"),
            }
            for rule in width_rules
        ],
        "clearance_rules": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "gap": rule["numeric_fields"].get("GAP"),
                "generic_clearance": rule["numeric_fields"].get("GENERICCLEARANCE"),
            }
            for rule in clearance_rules
        ],
        "via_rules": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "via_style": rule["raw_fields"].get("VIASTYLE", ""),
                "hole_width": rule["numeric_fields"].get("HOLEWIDTH"),
                "via_width": rule["numeric_fields"].get("WIDTH"),
                "min_hole_width": rule["numeric_fields"].get("MINHOLEWIDTH"),
                "min_width": rule["numeric_fields"].get("MINWIDTH"),
            }
            for rule in via_rules
        ],
        "board_outline_clearance_rules": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "gap": rule["numeric_fields"].get("GAP"),
                "generic_clearance": rule["numeric_fields"].get("GENERICCLEARANCE"),
            }
            for rule in board_edge_rules
        ],
        "diff_pair_rules": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "min_gap": rule["numeric_fields"].get("MINLIMIT"),
                "max_gap": rule["numeric_fields"].get("MAXLIMIT"),
                "most_freq_gap": rule["numeric_fields"].get("MOSTFREQGAP"),
                "top_pref_width": rule["numeric_fields"].get("TOPLAYER_PREFWIDTH"),
                "bottom_pref_width": rule["numeric_fields"].get("BOTTOMLAYER_PREFWIDTH"),
            }
            for rule in diff_pair_rules
        ],
        "routing_topology": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "topology": rule["raw_fields"].get("TOPOLOGY", ""),
            }
            for rule in topology_rules
        ],
        "routing_corners": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "corner_style": rule["raw_fields"].get("CORNERSTYLE", ""),
                "min_setback": rule["numeric_fields"].get("MINSETBACK"),
                "max_setback": rule["numeric_fields"].get("MAXSETBACK"),
            }
            for rule in corner_rules
        ],
        "component_clearance": [
            {
                "name": rule["name"],
                "priority": rule["priority"],
                "gap": rule["numeric_fields"].get("GAP"),
                "vertical_gap": rule["numeric_fields"].get("VERTICALGAP"),
            }
            for rule in component_clearance_rules
        ],
        "allowed_routing_layers": allowed_layers,
        "literature_metric_basis": {
            "true_router_targets": [
                "routing_completion_rate",
                "routed_wirelength",
                "via_count",
                "drv_or_drc_violations",
            ],
            "proxy_targets_enabled_by_rules": [
                "clearance_congestion_overflow_under_min_width_and_gap_constraints",
                "high_pin_escape_difficulty_near_connectors_and_dense_packages",
                "board_edge_and_cutout_clearance_risk",
                "via_usage_pressure_under_allowed_via_size_and layer rules",
            ],
        },
    }


def build_csv_rows(parsed_rules: list[dict]) -> list[dict]:
    rows = []
    for rule in parsed_rules:
        numeric_fields = extract_numeric_fields(rule)
        boolean_fields = extract_boolean_fields(rule)
        rows.append(
            {
                "rule_index": rule["rule_index"],
                "RULEKIND": rule.get("RULEKIND", ""),
                "NAME": rule.get("NAME", ""),
                "ENABLED": rule.get("ENABLED", ""),
                "PRIORITY": rule.get("PRIORITY", ""),
                "LAYER": rule.get("LAYER", ""),
                "NETSCOPE": rule.get("NETSCOPE", ""),
                "LAYERKIND": rule.get("LAYERKIND", ""),
                "SCOPE1EXPRESSION": rule.get("SCOPE1EXPRESSION", ""),
                "SCOPE2EXPRESSION": rule.get("SCOPE2EXPRESSION", ""),
                "UNIQUEID": rule.get("UNIQUEID", ""),
                "COMMENT": rule.get("COMMENT", ""),
                "numeric_fields": repr(numeric_fields),
                "boolean_fields": repr(boolean_fields),
            }
        )
    return rows


def write_markdown_summary(path: Path, summary: dict) -> None:
    baseline = summary["derived_routing_baseline"]
    def fmt_unit(value):
        if isinstance(value, dict) and "value" in value and "unit" in value:
            return f"{value['value']} {value['unit']}"
        if value in ("", None):
            return "n/a"
        return str(value)

    lines = [
        "# HW_V2.4 Routing Rule Summary",
        "",
        f"- Created: `{summary['created_at']}`",
        f"- Source RUL: `{summary['source_files']['rul']}`",
        f"- Total rules: `{summary['rule_count']}`",
        f"- Enabled rules: `{summary['enabled_rule_count']}`",
        "",
        "## Inputs Seen",
        "",
    ]
    for key, payload in summary["source_files"].items():
        lines.append(f"- `{key}`: `{payload}`")
    lines += [
        "",
        "## Key Routing Defaults",
        "",
    ]
    lines.append("- Width rules:")
    for rule in baseline["width_rules"]:
        lines.append(
            f"  - `{rule['name']}` (priority {rule['priority']}): min `{fmt_unit(rule['min_limit'])}`, "
            f"preferred `{fmt_unit(rule['preferred_width'])}`, max `{fmt_unit(rule['max_limit'])}`"
        )
    lines.append("- Clearance rules:")
    for rule in baseline["clearance_rules"]:
        lines.append(
            f"  - `{rule['name']}` (priority {rule['priority']}): gap `{fmt_unit(rule['gap'])}`, "
            f"generic `{fmt_unit(rule['generic_clearance'])}`"
        )
    lines.append("- Via rules:")
    for rule in baseline["via_rules"]:
        lines.append(
            f"  - `{rule['name']}`: style `{rule['via_style']}`, hole `{fmt_unit(rule['hole_width'])}`, "
            f"via `{fmt_unit(rule['via_width'])}`, min-hole `{fmt_unit(rule['min_hole_width'])}`, "
            f"min-via `{fmt_unit(rule['min_width'])}`"
        )
    lines.append("- Board-edge rules:")
    for rule in baseline["board_outline_clearance_rules"]:
        lines.append(
            f"  - `{rule['name']}` (priority {rule['priority']}): gap `{fmt_unit(rule['gap'])}`, "
            f"generic `{fmt_unit(rule['generic_clearance'])}`"
        )
    lines.append("- Diff-pair rules:")
    for rule in baseline["diff_pair_rules"]:
        lines.append(
            f"  - `{rule['name']}`: gap `{fmt_unit(rule['min_gap'])}` to `{fmt_unit(rule['max_gap'])}`, "
            f"most-frequent `{fmt_unit(rule['most_freq_gap'])}`, top/bottom preferred width "
            f"`{fmt_unit(rule['top_pref_width'])}` / `{fmt_unit(rule['bottom_pref_width'])}`"
        )
    lines.append("- Routing topology:")
    for rule in baseline["routing_topology"]:
        lines.append(f"  - `{rule['name']}`: `{rule['topology']}`")
    lines.append(f"- Allowed routing layers: `{baseline['allowed_routing_layers']}`")
    lines += [
        "",
        "## Literature-Driven Routability Basis",
        "",
        "- True-router targets: `routing_completion_rate`, `routed_wirelength`, `via_count`, `drv_or_drc_violations`.",
        "- Rule-aware proxy targets: `congestion overflow`, `escape difficulty`, `board-edge/cutout risk`, `via pressure`.",
        "",
        "## Next Use",
        "",
        "- Parameterize any future congestion/router proxy with the parsed width, clearance, via, and board-edge rules.",
        "- Use `PcbDoc + PcbLib + netlist + DXF` to reconstruct pin/pad geometry and board channels before replacing the current coarse proxy.",
    ]
    ensure_parent(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = make_parser().parse_args()
    rul_path = Path(args.rul)
    out_root = Path(args.out_root)
    stem = slugify(rul_path.stem)

    lines = rul_path.read_text(encoding="utf-8", errors="replace").splitlines()
    parsed_rules = []
    for idx, line in enumerate(lines):
        parsed = parse_rule_line(line)
        if not parsed:
            continue
        parsed["rule_index"] = len(parsed_rules)
        parsed["source_line_number"] = idx + 1
        parsed_rules.append(parsed)

    summary_by_kind = summarize_by_kind(parsed_rules)
    enabled_rule_count = sum(1 for rule in parsed_rules if rule.get("ENABLED") == "TRUE")
    payload = {
        "schema_version": "altium_rul_summary_v1",
        "created_at": utc_now(),
        "source_files": {
            "rul": str(rul_path.resolve()),
            "pcbdoc": str(Path(args.pcbdoc).resolve()) if Path(args.pcbdoc).exists() else "",
            "pcblib": str(Path(args.pcblib).resolve()) if Path(args.pcblib).exists() else "",
            "netlist": str(Path(args.netlist).resolve()) if Path(args.netlist).exists() else "",
            "bom": str(Path(args.bom).resolve()) if Path(args.bom).exists() else "",
            "dxf": str(Path(args.dxf).resolve()) if Path(args.dxf).exists() else "",
        },
        "rule_count": len(parsed_rules),
        "enabled_rule_count": enabled_rule_count,
        "rule_kind_counts": {
            kind: len(items)
            for kind, items in summary_by_kind.items()
        },
        "enabled_rule_kind_counts": {
            kind: sum(1 for item in items if item.get("enabled"))
            for kind, items in summary_by_kind.items()
        },
        "rules_by_kind": summary_by_kind,
        "derived_routing_baseline": derive_routing_baseline(summary_by_kind),
    }

    csv_rows = build_csv_rows(parsed_rules)
    write_csv(out_root / f"{stem}_rules.csv", CSV_FIELDS, csv_rows)
    write_json(out_root / f"{stem}_summary.json", payload)
    write_markdown_summary(out_root / f"{stem}_summary.md", payload)
    print(f"Wrote rule CSV to: {out_root / f'{stem}_rules.csv'}")
    print(f"Wrote rule JSON summary to: {out_root / f'{stem}_summary.json'}")
    print(f"Wrote rule Markdown summary to: {out_root / f'{stem}_summary.md'}")


if __name__ == "__main__":
    main()
