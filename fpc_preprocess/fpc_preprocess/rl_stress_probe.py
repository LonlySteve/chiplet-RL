"""
Non-invasive stress-surrogate probe for FlexChip RL rollouts.

The probe converts a completed FPCPlacementEnv episode into the Phase 4 layout
record schema and scores it with the learned stress surrogate. It is designed
for logging only; reward integration should remain disabled by default.
"""

from __future__ import annotations

import glob
import statistics
from pathlib import Path

from stress_pipeline_common import default_stiffness_proxy, detect_component_type, read_csv_rows
from stress_surrogate import load_bundle


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RISK_LABEL_V2_BUNDLE = (
    SCRIPT_DIR
    / "stress_pipeline_layered_labelv2_pilot_30layouts"
    / "models"
    / "stress_surrogate_risk_label_v2_seed42_rmse_select"
)
DEFAULT_RISK_LABEL_V2_LOADS = (
    SCRIPT_DIR
    / "stress_pipeline_layered_labelv2_pilot_30layouts"
    / "inputs"
    / "load_cases"
    / "load_cases_labelv2_pilot.csv"
)


class RLStressProbe:
    """Score completed RL layouts with the Phase 4 stress surrogate."""

    def __init__(
        self,
        bundle_dir: str | Path | None = None,
        load_cases_path: str | Path | None = None,
        device: str | None = "cpu",
        balanced_std_lambda: float = -0.5,
        high_recall_std_lambda: float = 2.05,
        high_recall_threshold: float | None = None,
    ):
        self.bundle_dir_raw = str(bundle_dir) if bundle_dir else str(DEFAULT_RISK_LABEL_V2_BUNDLE)
        self.load_cases_path = Path(load_cases_path) if load_cases_path else DEFAULT_RISK_LABEL_V2_LOADS
        self.device = device
        self.balanced_std_lambda = float(balanced_std_lambda)
        self.high_recall_std_lambda = float(high_recall_std_lambda)
        self.high_recall_threshold = None if high_recall_threshold is None else float(high_recall_threshold)

        self.bundle_dirs = self._resolve_bundle_dirs(self.bundle_dir_raw)
        if not self.bundle_dirs:
            raise FileNotFoundError(f"Stress surrogate bundle/model directory not found: {self.bundle_dir_raw}")
        if not self.load_cases_path.exists():
            raise FileNotFoundError(f"Stress probe load case CSV not found: {self.load_cases_path}")

        self.bundle_dir = self.bundle_dirs[0]
        self.bundles = [load_bundle(path, device=device) for path in self.bundle_dirs]
        self.bundle = self.bundles[0] if len(self.bundles) == 1 else None
        self.load_records = read_csv_rows(self.load_cases_path)
        if not self.load_records:
            raise ValueError(f"No load records found for stress probe: {self.load_cases_path}")

    @staticmethod
    def _resolve_bundle_dirs(bundle_dir_raw: str) -> list[Path]:
        bundle_dirs: list[Path] = []
        for raw_item in str(bundle_dir_raw or "").split(","):
            item = raw_item.strip()
            if not item:
                continue
            if any(ch in item for ch in "*?["):
                bundle_dirs.extend(Path(path) for path in glob.glob(item) if Path(path).is_dir())
            else:
                path = Path(item)
                if path.is_dir():
                    bundle_dirs.append(path)
        return sorted(dict.fromkeys(bundle_dirs))

    def build_layout_record_from_env(self, env, final_hpwl: float | None = None) -> dict:
        """Build a Phase 4 layout record from a completed FPCPlacementEnv."""
        components = []
        mm = float(env._mm_per_cell)
        for name in sorted(env._placements):
            r, c = env._placements[name]
            sorted_idx = env._name_to_sorted_idx[name]
            ch, cw = env._gh[sorted_idx], env._gw[sorted_idx]
            comp = env._comp_data[name]
            footprint = str(comp.get("footprint", "") or "")
            value = str(comp.get("value", "") or "")
            comp_type = detect_component_type(name, footprint=footprint, value=value)
            components.append(
                {
                    "refdes": name,
                    "footprint": footprint,
                    "value": value,
                    "place_step": int(sorted_idx),
                    "row": int(r),
                    "col": int(c),
                    "grid_h": int(ch),
                    "grid_w": int(cw),
                    "x_mm": float(c * mm),
                    "y_mm": float(r * mm),
                    "center_x_mm": float((c + cw / 2.0) * mm),
                    "center_y_mm": float((r + ch / 2.0) * mm),
                    "w_mm": float(comp.get("width_mm", 0.0)),
                    "h_mm": float(comp.get("length_mm", 0.0)),
                    "length_mm": float(comp.get("length_mm", 0.0)),
                    "width_mm": float(comp.get("width_mm", 0.0)),
                    "height_mm": float(comp.get("height_mm", 0.0)),
                    "rot_deg": 0,
                    "type": comp_type,
                    "stiffness_proxy": default_stiffness_proxy(comp_type),
                    "is_fixed": False,
                    "is_placeholder": False,
                }
            )

        return {
            "schema_version": "layout_v1",
            "layout_id": "rl_rollout_probe",
            "board_id": "wandai_hw_v2p4",
            "source_type": "rl_rollout_probe",
            "source_run": None,
            "source_model_path": None,
            "seed": None,
            "grid_size": int(env.grid_size),
            "mm_per_cell": mm,
            "hpwl_mm": None if final_hpwl is None else float(final_hpwl),
            "n_components": int(env.num_components),
            "policy_mode": "probe",
            "terminal_info": {},
            "placement_signature": "",
            "is_placeholder": False,
            "components": components,
        }

    def score_env_layout(self, env, final_hpwl: float | None = None) -> dict:
        """Score a completed environment state and return info fields for logging."""
        layout_record = self.build_layout_record_from_env(env, final_hpwl=final_hpwl)
        return self.score_layout_record(layout_record)

    def score_layout_record(self, layout_record: dict) -> dict:
        """Score an existing layout record with a single bundle or an ensemble."""
        if len(self.bundle_dirs) <= 1:
            assert self.bundle is not None
            score = self.bundle.score_layout(layout_record, self.load_records)
            return self._format_single_score(score)

        scores = []
        n_loads = []
        modes = []
        scaffold_flags = []
        bundle_dirs = []
        for bundle_dir, bundle in zip(self.bundle_dirs, self.bundles):
            score = bundle.score_layout(layout_record, self.load_records)
            scores.append(float(score.get("score_total", 0.0)))
            n_loads.append(int(score.get("n_loads_evaluated", 0)))
            modes.append(score.get("inference_mode", ""))
            scaffold_flags.append(bool(score.get("is_scaffold_only", True)))
            bundle_dirs.append(str(bundle_dir))

        mean = statistics.fmean(scores) if scores else 0.0
        std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        balanced = mean + self.balanced_std_lambda * std
        high_recall = mean + self.high_recall_std_lambda * std
        threshold = self.high_recall_threshold
        filtered = False if threshold is None else bool(high_recall >= threshold)
        return {
            "stress_score_v2": float(balanced),
            "stress_score_mean_v3hb": float(mean),
            "stress_score_std_v3hb": float(std),
            "stress_balanced_score_v3hb": float(balanced),
            "stress_high_recall_score_v3hb": float(high_recall),
            "stress_balanced_std_lambda_v3hb": self.balanced_std_lambda,
            "stress_high_recall_std_lambda_v3hb": self.high_recall_std_lambda,
            "stress_high_recall_threshold_v3hb": "" if threshold is None else float(threshold),
            "stress_high_recall_filtered_v3hb": filtered,
            "stress_n_models_v3hb": len(scores),
            "stress_n_loads_evaluated": min(n_loads or [0]),
            "stress_inference_mode": "ensemble",
            "stress_is_scaffold_only": all(scaffold_flags) if scaffold_flags else True,
            "stress_preprocess_version": "",
            "stress_bundle_dir": ";".join(bundle_dirs),
            "stress_load_cases_path": str(self.load_cases_path),
            "stress_per_load_score_min": "",
            "stress_per_load_score_max": "",
        }

    def _format_single_score(self, score: dict) -> dict:
        per_load = score.get("per_load_predictions", []) or []
        return {
            "stress_score_v2": float(score.get("score_total", 0.0)),
            "stress_risk_mean_v2": float(score.get("risk_mean", 0.0)),
            "stress_risk_cvar95_v2": float(score.get("risk_cvar95", 0.0)),
            "stress_risk_worst_v2": float(score.get("risk_worst", 0.0)),
            "stress_n_loads_evaluated": int(score.get("n_loads_evaluated", 0)),
            "stress_inference_mode": score.get("inference_mode", ""),
            "stress_is_scaffold_only": bool(score.get("is_scaffold_only", True)),
            "stress_preprocess_version": score.get("preprocess_version", ""),
            "stress_bundle_dir": str(self.bundle_dir),
            "stress_load_cases_path": str(self.load_cases_path),
            "stress_per_load_score_min": min((row.get("risk_value", 0.0) for row in per_load), default=0.0),
            "stress_per_load_score_max": max((row.get("risk_value", 0.0) for row in per_load), default=0.0),
        }
