"""
Python API for the FlexChip Phase 4 stress surrogate bundle.

This module now prefers a learned PyTorch model when the bundle contains a
`stress_surrogate_weights_v1` checkpoint. If that checkpoint is absent, it falls
back to the earlier geometry-aware heuristic so the API remains usable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from stress_pipeline_common import DEFAULT_PIPELINE_ROOT, default_risk_config, read_json
from stress_risk_labels import default_region_rank_config_v3, default_risk_config_v2
from stress_surrogate_model import StressSurrogateNet
from stress_surrogate_preprocess import (
    TARGET_FIELDS,
    build_layout_raster,
    build_load_vector,
    denormalize_hotspot_norm,
    infer_component_bounds_mm,
    load_board_mask,
    parse_float,
)


def _safe_mean(values: np.ndarray) -> float:
    """Return the mean of a numpy array or 0 for empty arrays."""
    if values.size == 0:
        return 0.0
    return float(values.mean())


def _tail_mean(values: np.ndarray, tail_quantile: float = 0.95) -> float:
    """Return a simple upper-tail mean used as a CVaR-style summary."""
    if values.size == 0:
        return 0.0
    tail_fraction = max(0.0, min(1.0, 1.0 - tail_quantile))
    tail_count = max(1, int(np.ceil(len(values) * tail_fraction)))
    return float(np.sort(values)[-tail_count:].mean())


def _resolve_device(device_label: str | None) -> torch.device:
    """Resolve a torch device with a safe CPU fallback."""
    if device_label is None:
        return torch.device("cpu")
    if device_label.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_label)


class StressSurrogateBundle:
    """Bundle loader with shared preprocessing and learned-model inference."""

    def __init__(self, bundle_dir: str | Path | None = None, device: str | None = None):
        self.bundle_dir = Path(bundle_dir) if bundle_dir else (
            DEFAULT_PIPELINE_ROOT / "bundles" / "stress_surrogate_v1_bundle"
        )
        self.device = _resolve_device(device)

        self.bundle_manifest = read_json(self.bundle_dir / "bundle_manifest.json", default={}) or {}
        self.dataset_manifest = read_json(self.bundle_dir / "dataset_manifest.json", default={}) or {}
        self.checkpoint = self._load_checkpoint()
        checkpoint_manifest = (self.checkpoint or {}).get("dataset_manifest", {}) or {}
        if not self.dataset_manifest and checkpoint_manifest:
            self.dataset_manifest = checkpoint_manifest
        if not self.dataset_manifest:
            trained_on_dataset = self.bundle_manifest.get("trained_on_dataset")
            if trained_on_dataset:
                self.dataset_manifest = read_json(Path(trained_on_dataset) / "manifest.json", default={}) or {}
        self.metrics = read_json(self.bundle_dir / "metrics.json", default={}) or {}
        self.train_config = read_json(self.bundle_dir / "train_config.json", default={}) or {}
        self.metrics_val = read_json(self.bundle_dir / "metrics_val.json", default={}) or {}
        self.default_risk_cfg = self._load_default_risk_config()

        self.preprocess_manifest = self.dataset_manifest or self.bundle_manifest
        self.raster_size = int(self.preprocess_manifest.get("raster_size") or 64)
        self.bc_type_vocab = list(self.preprocess_manifest.get("bc_type_vocab", []))
        self.target_fields = list(self.preprocess_manifest.get("target_fields", TARGET_FIELDS))

        normalization = self.preprocess_manifest.get("normalization", {}) or {}
        self.max_height_mm = max(parse_float(normalization.get("height_max_mm"), 1.0), 1e-6)
        self.max_stiffness_proxy = max(parse_float(normalization.get("stiffness_proxy_max"), 1.0), 1e-6)
        self.layout_raster_mode = self.preprocess_manifest.get("layout_raster_mode", "unknown")

        self.board_mask, self.board_mask_meta, self.board_mask_raw_shape = load_board_mask(self.raster_size)
        self.normalizers = self._load_normalizers()
        self.target_mean = self.normalizers.get("target_mean", np.zeros((len(self.target_fields),), dtype=np.float32))
        self.target_std = self.normalizers.get("target_std", np.ones((len(self.target_fields),), dtype=np.float32))
        self.model = self._load_learned_model()
        self.has_learned_model = self.model is not None
        self.is_scaffold_only = not self.has_learned_model

    def _load_default_risk_config(self) -> dict:
        """Load the risk config associated with this bundle/model directory."""
        explicit = read_json(self.bundle_dir / "risk_config_default.json", default=None)
        if explicit:
            return explicit
        for source in (self.train_config, self.metrics_val, self.metrics):
            risk_cfg = source.get("risk_config") if isinstance(source, dict) else None
            if risk_cfg:
                return risk_cfg
        if (self.dataset_manifest or {}).get("target_schema") == "risk_label_v2":
            return default_risk_config_v2()
        if (self.dataset_manifest or {}).get("target_schema") == "region_rank_v3":
            return default_region_rank_config_v3()
        return default_risk_config()

    def _load_normalizers(self) -> dict[str, np.ndarray]:
        """Load optional training normalizers."""
        path = self.bundle_dir / "normalizers.npz"
        if not path.exists():
            return {}
        with np.load(path) as data:
            return {key: data[key] for key in data.files}

    def _load_checkpoint(self) -> dict | None:
        """Load the bundle checkpoint if available."""
        path = self.bundle_dir / "weights.pt"
        if not path.exists():
            return None
        return torch.load(path, map_location=self.device)

    def _load_learned_model(self):
        """Instantiate the learned model from the checkpoint when possible."""
        if not self.checkpoint:
            return None
        if self.checkpoint.get("format_version") != "stress_surrogate_weights_v1":
            return None
        model_kwargs = self.checkpoint.get("model_kwargs")
        state_dict = self.checkpoint.get("model_state_dict")
        if not model_kwargs or not state_dict:
            return None

        model = StressSurrogateNet(**model_kwargs)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def prepare_inputs(self, layout_record: dict, load_record: dict) -> dict:
        """Encode one layout/load pair using the same shared preprocessing as training."""
        layout_raster, board_spans = build_layout_raster(
            layout=layout_record,
            raster_size=self.raster_size,
            max_height_mm=self.max_height_mm,
            max_stiffness_proxy=self.max_stiffness_proxy,
            board_mask=self.board_mask,
        )
        load_vec = build_load_vector(load_record, self.bc_type_vocab)

        load_mean = self.normalizers.get("load_mean")
        load_std = self.normalizers.get("load_std")
        if load_mean is not None and load_std is not None and load_mean.shape == load_vec.shape and load_std.shape == load_vec.shape:
            load_vec_normalized = ((load_vec - load_mean) / np.where(load_std == 0, 1.0, load_std)).astype(np.float32)
        else:
            load_vec_normalized = load_vec.copy()

        return {
            "layout_raster": layout_raster[np.newaxis, ...].astype(np.float32),
            "load_vec": load_vec[np.newaxis, ...].astype(np.float32),
            "load_vec_normalized": load_vec_normalized[np.newaxis, ...].astype(np.float32),
            "board_span_x_mm": float(board_spans[0]),
            "board_span_y_mm": float(board_spans[1]),
            "preprocess_version": self.layout_raster_mode,
        }

    def _estimate_hotspot_mm(self, layout_record: dict, board_span_x_mm: float, board_span_y_mm: float) -> tuple[float, float]:
        """Estimate a scaffold hotspot from component geometry and stiffness."""
        total_weight = 0.0
        sum_x = 0.0
        sum_y = 0.0

        for component in layout_record.get("components", []):
            x_mm, y_mm, w_mm, h_mm = infer_component_bounds_mm(component)
            center_x = x_mm + w_mm / 2.0
            center_y = y_mm + h_mm / 2.0
            area = max(w_mm * h_mm, 1e-4)
            height_norm = parse_float(component.get("height_mm"), 0.0) / self.max_height_mm
            stiffness_norm = parse_float(component.get("stiffness_proxy"), 0.0) / self.max_stiffness_proxy
            comp_type = component.get("type", "Other")

            weight = area * (0.35 + 0.45 * stiffness_norm + 0.25 * height_norm)
            if comp_type == "IC":
                weight *= 1.4
            elif comp_type == "Connector":
                weight *= 1.2

            total_weight += weight
            sum_x += weight * center_x
            sum_y += weight * center_y

        if total_weight <= 0:
            return board_span_x_mm / 2.0, board_span_y_mm / 2.0

        return (
            float(np.clip(sum_x / total_weight, 0.0, board_span_x_mm)),
            float(np.clip(sum_y / total_weight, 0.0, board_span_y_mm)),
        )

    def _predict_scaffold(self, layout_record: dict, load_record: dict, prepared: dict) -> dict:
        """Return a geometry-aware placeholder prediction using shared inputs."""
        raster = prepared["layout_raster"][0]
        load_vec = prepared["load_vec"][0]
        board_span_x_mm = prepared["board_span_x_mm"]
        board_span_y_mm = prepared["board_span_y_mm"]

        board_mask = raster[0]
        occupancy = raster[1]
        height_map = raster[2]
        stiffness_map = raster[3]
        ic_map = raster[4]
        connector_map = raster[5]

        valid_pixels = max(float(board_mask.sum()), 1.0)
        occupied_pixels = float(occupancy.sum())
        occupied_mask = occupancy > 0.0

        occupancy_ratio = occupied_pixels / valid_pixels
        mean_height = _safe_mean(height_map[occupied_mask])
        mean_stiffness = _safe_mean(stiffness_map[occupied_mask])
        ic_ratio = float(ic_map.sum()) / max(occupied_pixels, 1.0)
        connector_ratio = float(connector_map.sum()) / max(occupied_pixels, 1.0)

        kx = float(abs(load_vec[0]))
        ky = float(abs(load_vec[1]))
        bend_mag = kx + ky

        bc_name = load_record.get("bc_type", "")
        bc_factor = {
            "one_edge_clamped": 1.15,
            "two_edge_clamped": 1.00,
            "four_corner_support": 0.92,
        }.get(bc_name, 1.0)

        t_sub_scale = parse_float(load_record.get("t_sub_scale"), 1.0)
        e_sub_scale = parse_float(load_record.get("E_sub_scale"), 1.0)
        e_pkg_scale = parse_float(load_record.get("E_pkg_scale"), 1.0)
        material_factor = (
            (1.10 - 0.18 * t_sub_scale)
            * (0.92 + 0.10 * e_sub_scale)
            * (0.95 + 0.12 * e_pkg_scale)
        )

        layout_factor = (
            0.70
            + 0.45 * mean_stiffness
            + 0.30 * mean_height
            + 0.28 * occupancy_ratio
            + 0.18 * ic_ratio
            + 0.10 * connector_ratio
        )
        sigma_vm_max = max(0.0, 45.0 + 380.0 * bend_mag * bc_factor * material_factor * layout_factor)
        sigma_vm_p95 = max(0.0, sigma_vm_max * (0.70 + 0.10 * occupancy_ratio))
        high_stress_area_ratio = float(
            np.clip(
                0.015 + 0.38 * bend_mag * bc_factor * (0.35 + occupancy_ratio) / max(t_sub_scale, 0.25),
                0.0,
                0.98,
            )
        )
        sigma_interface_max = max(
            0.0,
            sigma_vm_max * (0.52 + 0.22 * mean_stiffness + 0.14 * mean_height + 0.05 * connector_ratio),
        )

        hotspot_x_mm, hotspot_y_mm = self._estimate_hotspot_mm(
            layout_record=layout_record,
            board_span_x_mm=board_span_x_mm,
            board_span_y_mm=board_span_y_mm,
        )
        hotspot_x_norm = hotspot_x_mm / max(board_span_x_mm, 1e-6)
        hotspot_y_norm = hotspot_y_mm / max(board_span_y_mm, 1e-6)

        uncertainty = float(
            np.clip(
                0.25
                + 0.90 * max(0.0, bend_mag - 0.08)
                + 0.15 * abs(t_sub_scale - 1.0)
                + 0.12 * abs(e_pkg_scale - 1.0),
                0.05,
                1.0,
            )
        )

        return {
            "sigma_vm_max_mpa": float(sigma_vm_max),
            "sigma_vm_p95_mpa": float(sigma_vm_p95),
            "high_stress_area_ratio": float(high_stress_area_ratio),
            "sigma_interface_max_mpa": float(sigma_interface_max),
            "hotspot_x_mm": float(denormalize_hotspot_norm(hotspot_x_norm, board_span_x_mm)),
            "hotspot_y_mm": float(denormalize_hotspot_norm(hotspot_y_norm, board_span_y_mm)),
            "uncertainty": uncertainty,
            "preprocess_version": prepared["preprocess_version"],
            "inference_mode": "heuristic_fallback",
            "is_scaffold_only": True,
        }

    @torch.no_grad()
    def _predict_learned(self, prepared: dict) -> dict:
        """Run the learned model and map outputs back into physical units."""
        layout_tensor = torch.from_numpy(prepared["layout_raster"]).to(self.device)
        load_tensor = torch.from_numpy(prepared["load_vec_normalized"]).to(self.device)

        pred_norm = self.model(layout_tensor, load_tensor).cpu().numpy()[0]
        pred_raw = pred_norm * self.target_std + self.target_mean

        target_map = {field: float(pred_raw[i]) for i, field in enumerate(self.target_fields)}
        board_span_x_mm = prepared["board_span_x_mm"]
        board_span_y_mm = prepared["board_span_y_mm"]

        hotspot_x_norm = float(np.clip(target_map.get("hotspot_x_norm", 0.5), 0.0, 1.0))
        hotspot_y_norm = float(np.clip(target_map.get("hotspot_y_norm", 0.5), 0.0, 1.0))

        prediction = {field: float(value) for field, value in target_map.items()}
        prediction.update({
            "sigma_vm_max_mpa": float(target_map.get("sigma_vm_max_mpa", 0.0)),
            "sigma_vm_p95_mpa": float(target_map.get("sigma_vm_p95_mpa", 0.0)),
            "high_stress_area_ratio": float(np.clip(target_map.get("high_stress_area_ratio", 0.0), 0.0, 1.0)),
            "sigma_interface_max_mpa": float(target_map.get("sigma_interface_max_mpa", 0.0)),
            "sigma_ic_region_max_mpa": float(target_map.get("sigma_ic_region_max_mpa", 0.0)),
            "sigma_connector_region_max_mpa": float(target_map.get("sigma_connector_region_max_mpa", 0.0)),
            "strain_max_principal_abs": float(target_map.get("strain_max_principal_abs", 0.0)),
            "strain_max_principal_p95": float(target_map.get("strain_max_principal_p95", 0.0)),
            "strain_ic_region_max": float(target_map.get("strain_ic_region_max", 0.0)),
            "strain_connector_region_max": float(target_map.get("strain_connector_region_max", 0.0)),
            "hotspot_x_mm": float(denormalize_hotspot_norm(hotspot_x_norm, board_span_x_mm)),
            "hotspot_y_mm": float(denormalize_hotspot_norm(hotspot_y_norm, board_span_y_mm)),
            "uncertainty": None,
            "preprocess_version": prepared["preprocess_version"],
            "inference_mode": "learned_model",
            "is_scaffold_only": False,
        })
        return prediction

    def _compute_prediction_risk(self, prediction: dict, risk_cfg: dict) -> float:
        """Compute a scalar risk from one per-load prediction."""
        if risk_cfg.get("schema_version") == "risk_config_v2":
            weights = risk_cfg.get("weights", {}) or {}
            normalization = risk_cfg.get("normalization", {}) or {}
            sigma_ref = max(parse_float(normalization.get("sigma_ref_mpa"), 10.0), 1e-6)
            strain_ref = max(parse_float(normalization.get("strain_ref_abs"), 0.005), 1e-12)
            risk = 0.0
            for group_weights in weights.values():
                for field, weight in (group_weights or {}).items():
                    ref = sigma_ref if field.startswith("sigma_") else strain_ref if field.startswith("strain_") else 1.0
                    risk += parse_float(weight, 0.0) * parse_float(prediction.get(field), 0.0) / ref
            return float(risk)

        metric_weights = risk_cfg.get("metric_weights", {}) or {}
        sigma_ref = max(parse_float(risk_cfg.get("sigma_ref_mpa"), 100.0), 1e-6)

        sigma_vm_max_w = parse_float(metric_weights.get("sigma_vm_max"), 1.0)
        sigma_vm_p95_w = parse_float(metric_weights.get("sigma_vm_p95"), 1.0)
        area_w = parse_float(metric_weights.get("high_stress_area_ratio"), 1.0)

        return float(
            sigma_vm_max_w * parse_float(prediction.get("sigma_vm_max_mpa"), 0.0) / sigma_ref
            + sigma_vm_p95_w * parse_float(prediction.get("sigma_vm_p95_mpa"), 0.0) / sigma_ref
            + area_w * parse_float(prediction.get("high_stress_area_ratio"), 0.0)
        )

    def predict(self, layout_record: dict, load_record: dict) -> dict:
        """Return a per-load prediction using the learned model when available."""
        prepared = self.prepare_inputs(layout_record, load_record)
        if self.has_learned_model:
            return self._predict_learned(prepared)
        return self._predict_scaffold(layout_record, load_record, prepared)

    def score_layout(self, layout_record: dict, load_records: list[dict], risk_cfg: dict | None = None) -> dict:
        """Aggregate per-load predictions into a robust stress-aware score."""
        risk_cfg = risk_cfg or self.default_risk_cfg or default_risk_config()
        per_load = []
        risk_values = []

        for load in load_records:
            prediction = self.predict(layout_record, load)
            risk_value = self._compute_prediction_risk(prediction, risk_cfg)
            prediction_with_risk = dict(prediction)
            prediction_with_risk["load_id"] = load.get("load_id", "")
            prediction_with_risk["risk_value"] = risk_value
            per_load.append(prediction_with_risk)
            risk_values.append(risk_value)

        risk_array = np.asarray(risk_values, dtype=np.float32)
        risk_mean = float(risk_array.mean()) if risk_array.size else 0.0
        risk_cvar95 = _tail_mean(risk_array, tail_quantile=0.95)
        risk_worst = float(risk_array.max()) if risk_array.size else 0.0

        aggregation = risk_cfg.get("aggregation", {}) or {}
        alpha = parse_float(aggregation.get("alpha_mean", risk_cfg.get("alpha")), 1.0)
        beta = parse_float(aggregation.get("beta_cvar95", risk_cfg.get("beta")), 1.0)
        gamma = parse_float(aggregation.get("gamma_worst", risk_cfg.get("gamma")), 1.0)
        score_total = alpha * risk_mean + beta * risk_cvar95 + gamma * risk_worst

        return {
            "risk_mean": float(risk_mean),
            "risk_cvar95": float(risk_cvar95),
            "risk_worst": float(risk_worst),
            "score_total": float(score_total),
            "n_loads_evaluated": len(load_records),
            "per_load_predictions": per_load,
            "risk_config": risk_cfg,
            "preprocess_version": self.layout_raster_mode,
            "inference_mode": "learned_model" if self.has_learned_model else "heuristic_fallback",
            "is_scaffold_only": self.is_scaffold_only,
        }


def load_bundle(bundle_dir: str | Path | None = None, device: str | None = None) -> StressSurrogateBundle:
    """Load a stress surrogate bundle."""
    return StressSurrogateBundle(bundle_dir=bundle_dir, device=device)


def prepare_inputs(
    layout_record: dict,
    load_record: dict,
    bundle_dir: str | Path | None = None,
    device: str | None = None,
) -> dict:
    """Module-level convenience wrapper for shared preprocessing."""
    return load_bundle(bundle_dir=bundle_dir, device=device).prepare_inputs(layout_record, load_record)


def predict(
    layout_record: dict,
    load_record: dict,
    bundle_dir: str | Path | None = None,
    device: str | None = None,
) -> dict:
    """Module-level convenience wrapper for single-load prediction."""
    return load_bundle(bundle_dir=bundle_dir, device=device).predict(layout_record, load_record)


def score_layout(
    layout_record: dict,
    load_records: list[dict],
    risk_cfg: dict | None = None,
    bundle_dir: str | Path | None = None,
    device: str | None = None,
) -> dict:
    """Module-level convenience wrapper for robust scoring."""
    return load_bundle(bundle_dir=bundle_dir, device=device).score_layout(layout_record, load_records, risk_cfg=risk_cfg)
