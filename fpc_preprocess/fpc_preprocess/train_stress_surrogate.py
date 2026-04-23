"""
Train the FlexChip stress surrogate with regression + layout-ranking supervision.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from stress_pipeline_common import (
    DEFAULT_PIPELINE_ROOT,
    default_risk_config,
    read_csv_rows,
    read_json,
    utc_now,
    write_json,
)
from stress_risk_labels import default_region_rank_config_v3, default_risk_config_v2
from stress_surrogate_model import StressSurrogateNet


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Train a ranking-aware FlexChip stress surrogate.")
    p.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "surrogate_dataset_v1"),
        help="Training dataset directory.",
    )
    p.add_argument("--model", default="cnn_fusion_v1", help="Model name label.")
    p.add_argument("--loss", default="huber", choices=["huber", "l1", "mse"], help="Pointwise loss name.")
    p.add_argument("--epochs", type=int, default=200, help="Epoch count.")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    p.add_argument("--device", default="cpu", help="Device label.")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    p.add_argument("--hidden-dim", type=int, default=128, help="Fusion hidden dimension.")
    p.add_argument("--dropout", type=float, default=0.1, help="Dropout rate.")
    p.add_argument("--split", default="split_random_v1", help="Requested split key from splits.json.")
    p.add_argument(
        "--split-mode",
        default="auto",
        choices=["auto", "layout_grouped", "sample"],
        help="Whether to reuse sample-level splits or rebuild layout-grouped splits.",
    )
    p.add_argument(
        "--val-layouts",
        type=int,
        default=5,
        help="Requested validation layout count when rebuilding grouped splits; auto-shrunk for small pilots.",
    )
    p.add_argument(
        "--test-layouts",
        type=int,
        default=5,
        help="Requested test layout count when rebuilding grouped splits; auto-shrunk for small pilots.",
    )
    p.add_argument(
        "--min-train-layouts",
        type=int,
        default=6,
        help="Minimum train layout target when rebuilding grouped splits on small datasets.",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Optional seed used only for grouped split rebuilding; defaults to --seed.",
    )
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping value.")
    p.add_argument("--regression-loss-weight", type=float, default=1.0, help="Weight for the pointwise regression loss.")
    p.add_argument("--ranking-loss-weight", type=float, default=1.0, help="Weight for the layout-level ranking loss.")
    p.add_argument(
        "--hotspot-loss-weight",
        type=float,
        default=0.15,
        help="Per-target regression weight applied to hotspot_x/y targets.",
    )
    p.add_argument(
        "--ranking-gap-floor",
        type=float,
        default=5e-4,
        help="Ignore layout pairs whose true score gap is below this threshold.",
    )
    p.add_argument(
        "--high-tail-target",
        default="",
        help="Optional target field used to up-weight high-risk samples during pointwise training.",
    )
    p.add_argument(
        "--high-tail-threshold",
        type=float,
        default=0.8,
        help="Samples with --high-tail-target above this value get multiplied by --high-tail-weight.",
    )
    p.add_argument(
        "--high-tail-weight",
        type=float,
        default=1.0,
        help="Sample-weight multiplier for high-tail samples. A value <= 1 disables high-tail weighting.",
    )
    p.add_argument(
        "--tail-layout-top-k",
        type=int,
        default=0,
        help="Layout-level true top-K used for tail sample weighting and tail ranking losses. A value <= 0 disables it.",
    )
    p.add_argument(
        "--tail-layout-sample-weight",
        type=float,
        default=1.0,
        help="Sample-weight multiplier for samples whose layout is in the true tail top-K.",
    )
    p.add_argument(
        "--hard-layout-ids",
        default="",
        help="Comma-separated layout ids to up-weight as known hard false negatives.",
    )
    p.add_argument(
        "--hard-layout-weight",
        type=float,
        default=1.0,
        help="Sample and ranking-layout weight multiplier for --hard-layout-ids.",
    )
    p.add_argument(
        "--hard-layout-weight-map",
        default="",
        help="Optional per-layout hard weights, e.g. layout_a:3.0,layout_b:5.0. Overrides --hard-layout-weight per id.",
    )
    p.add_argument(
        "--tail-pairwise-loss-weight",
        type=float,
        default=0.0,
        help="Extra tail-weighted pairwise ranking loss weight.",
    )
    p.add_argument(
        "--tail-listwise-loss-weight",
        type=float,
        default=0.0,
        help="Listwise softmax ranking loss weight focused by tail layout weights.",
    )
    p.add_argument(
        "--tail-topk-loss-weight",
        type=float,
        default=0.0,
        help="Top-K push loss weight that pushes true top-K layouts above non-top layouts.",
    )
    p.add_argument(
        "--tail-listwise-temperature",
        type=float,
        default=0.08,
        help="Temperature for the tail listwise softmax objective.",
    )
    p.add_argument(
        "--tail-topk-margin",
        type=float,
        default=0.02,
        help="Margin added to top-K push loss in layout-score units.",
    )
    p.add_argument(
        "--risk-config",
        default="",
        help="Optional risk_config JSON path. Defaults to v2 when the dataset target schema is risk_label_v2.",
    )
    p.add_argument(
        "--selection-metric",
        default="auto",
        choices=[
            "auto",
            "val_loss",
            "val_layout_score_rmse",
            "val_layout_score_spearman",
            "val_high_risk_top5",
            "val_high_risk_top10",
            "val_high_risk_combo",
        ],
        help="Checkpoint selection metric. Auto ignores Spearman when predicted score span is degenerate.",
    )
    p.add_argument(
        "--min-pred-score-span-for-spearman",
        type=float,
        default=1e-3,
        help="Minimum validation predicted score span required before auto selection trusts Spearman.",
    )
    p.add_argument(
        "--out-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "models" / "stress_surrogate_v1"),
        help="Output model directory.",
    )
    return p


def set_seed(seed: int) -> None:
    """Set deterministic seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_label: str) -> torch.device:
    """Resolve a torch device, falling back to CPU when needed."""
    if device_label.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_label)


def safe_norm(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and std arrays with safe defaults."""
    if values.size == 0:
        return np.zeros((0,), dtype=np.float32), np.ones((0,), dtype=np.float32)
    mean = values.mean(axis=0).astype(np.float32)
    std = values.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    return mean, std


def safe_target_norm(
    values: np.ndarray,
    mask: np.ndarray,
    indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-target mean/std over observed training labels only."""
    if values.size == 0:
        return np.zeros((0,), dtype=np.float32), np.ones((0,), dtype=np.float32)

    selected_values = values[indices] if indices else values
    selected_mask = mask[indices] if indices else mask

    target_dim = selected_values.shape[1]
    mean = np.zeros((target_dim,), dtype=np.float32)
    std = np.ones((target_dim,), dtype=np.float32)
    for i in range(target_dim):
        observed = selected_values[selected_mask[:, i] > 0.5, i]
        if observed.size == 0:
            continue
        mean[i] = float(observed.mean())
        observed_std = float(observed.std())
        std[i] = observed_std if observed_std > 0 else 1.0
    return mean, std


def normalize_targets(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Normalize targets with safe broadcasting."""
    if values.size == 0:
        return values.astype(np.float32)
    return ((values - mean) / np.where(std == 0, 1.0, std)).astype(np.float32)


def subset_indices(split: dict, key: str, n_total: int) -> list[int]:
    """Read split indices with basic bounds filtering."""
    raw = split.get(key, []) or []
    return [int(i) for i in raw if 0 <= int(i) < n_total]


def make_loss_fn(name: str):
    """Create a pointwise loss function."""
    if name == "l1":
        return lambda pred, target: torch.abs(pred - target)
    if name == "mse":
        return lambda pred, target: (pred - target) ** 2
    return lambda pred, target: nn.functional.smooth_l1_loss(pred, target, reduction="none")


def load_sample_metadata(dataset_dir: Path, n_total: int) -> dict[str, list[str]]:
    """Load per-sample layout/load metadata aligned to sample index order."""
    sample_rows = read_csv_rows(dataset_dir / "sample_index.csv")
    layout_ids = [f"layout_{i:06d}" for i in range(n_total)]
    load_ids = [f"load_{i:06d}" for i in range(n_total)]
    load_groups = ["unknown" for _ in range(n_total)]

    for row in sample_rows:
        try:
            sample_id = int(row.get("sample_id", ""))
        except ValueError:
            continue
        if not (0 <= sample_id < n_total):
            continue
        layout_ids[sample_id] = row.get("layout_id", layout_ids[sample_id]) or layout_ids[sample_id]
        load_ids[sample_id] = row.get("load_id", load_ids[sample_id]) or load_ids[sample_id]
        load_groups[sample_id] = row.get("load_group", load_groups[sample_id]) or load_groups[sample_id]

    return {
        "layout_ids": layout_ids,
        "load_ids": load_ids,
        "load_groups": load_groups,
    }


def has_layout_leakage(
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    sample_layout_ids: list[str],
) -> bool:
    """Detect whether the same layout appears in multiple splits."""
    split_layouts = {
        "train": {sample_layout_ids[i] for i in train_idx},
        "val": {sample_layout_ids[i] for i in val_idx},
        "test": {sample_layout_ids[i] for i in test_idx},
    }
    return bool(
        split_layouts["train"] & split_layouts["val"]
        or split_layouts["train"] & split_layouts["test"]
        or split_layouts["val"] & split_layouts["test"]
    )


def build_layout_grouped_split(
    sample_layout_ids: list[str],
    seed: int,
    val_layouts: int,
    test_layouts: int,
    min_train_layouts: int,
) -> dict:
    """Create a split where each layout stays entirely within one partition."""
    unique_layouts = sorted(set(sample_layout_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_layouts)

    n_layouts = len(unique_layouts)
    if n_layouts == 0:
        return {
            "train": [],
            "val": [],
            "test": [],
            "train_layout_ids": [],
            "val_layout_ids": [],
            "test_layout_ids": [],
        }

    requested_val = max(int(val_layouts), 0)
    requested_test = max(int(test_layouts), 0)
    requested_holdout = requested_val + requested_test

    if n_layouts >= 3:
        min_train_count = min(max(int(min_train_layouts), 1), n_layouts - 2)
    elif n_layouts == 2:
        min_train_count = 1
    else:
        min_train_count = n_layouts

    available_holdout = max(0, n_layouts - min_train_count)

    if requested_holdout <= 0 or available_holdout <= 0:
        val_count = 0
        test_count = 0
    elif requested_holdout <= available_holdout:
        val_count = requested_val
        test_count = requested_test
    else:
        requested_pairs = [
            ("val", requested_val),
            ("test", requested_test),
        ]
        exact_counts = {
            name: available_holdout * requested / requested_holdout
            for name, requested in requested_pairs
        }
        assigned = {name: int(math.floor(exact_counts[name])) for name, _ in requested_pairs}
        remaining = available_holdout - sum(assigned.values())
        remainders = sorted(
            requested_pairs,
            key=lambda item: (exact_counts[item[0]] - assigned[item[0]], item[1], item[0] == "test"),
            reverse=True,
        )
        while remaining > 0:
            progressed = False
            for name, requested in remainders:
                if requested <= assigned[name]:
                    continue
                assigned[name] += 1
                remaining -= 1
                progressed = True
                if remaining <= 0:
                    break
            if not progressed:
                break
        val_count = assigned["val"]
        test_count = assigned["test"]

    while n_layouts - test_count - val_count < 1 and (test_count > 0 or val_count > 0):
        if test_count >= val_count and test_count > 0:
            test_count -= 1
        elif val_count > 0:
            val_count -= 1
        else:
            break

    test_layout_set = set(unique_layouts[:test_count])
    val_layout_set = set(unique_layouts[test_count:test_count + val_count])
    train_layout_set = set(unique_layouts[test_count + val_count:])

    split = {"train": [], "val": [], "test": []}
    for sample_idx, layout_id in enumerate(sample_layout_ids):
        if layout_id in test_layout_set:
            split["test"].append(sample_idx)
        elif layout_id in val_layout_set:
            split["val"].append(sample_idx)
        else:
            split["train"].append(sample_idx)

    split["train_layout_ids"] = sorted(train_layout_set)
    split["val_layout_ids"] = sorted(val_layout_set)
    split["test_layout_ids"] = sorted(test_layout_set)
    split["grouped_split_request"] = {
        "val_layouts": requested_val,
        "test_layouts": requested_test,
        "min_train_layouts": int(min_train_layouts),
    }
    split["grouped_split_counts"] = {
        "train_layouts": len(train_layout_set),
        "val_layouts": len(val_layout_set),
        "test_layouts": len(test_layout_set),
    }
    return split


def resolve_split_indices(
    args,
    splits: dict,
    n_samples: int,
    sample_layout_ids: list[str],
) -> tuple[list[int], list[int], list[int], dict]:
    """Resolve the effective split, optionally rebuilding it by layout."""
    split_seed = args.seed if args.split_seed is None else int(args.split_seed)
    requested_split = splits.get(args.split, {}) or {}
    train_idx = subset_indices(requested_split, "train", n_samples)
    val_idx = subset_indices(requested_split, "val", n_samples)
    test_idx = subset_indices(requested_split, "test", n_samples)

    split_origin = "requested_sample_split"
    effective_key = args.split
    leakage = has_layout_leakage(train_idx, val_idx, test_idx, sample_layout_ids)
    grouped: dict = {}

    if args.split_mode == "sample":
        pass
    elif args.split_mode == "layout_grouped" or not requested_split or leakage:
        grouped = build_layout_grouped_split(
            sample_layout_ids=sample_layout_ids,
            seed=split_seed,
            val_layouts=args.val_layouts,
            test_layouts=args.test_layouts,
            min_train_layouts=args.min_train_layouts,
        )
        train_idx = grouped.get("train", [])
        val_idx = grouped.get("val", [])
        test_idx = grouped.get("test", [])
        split_origin = "layout_grouped_auto" if args.split_mode == "auto" else "layout_grouped"
        effective_key = f"{args.split}__layout_grouped_seed{split_seed}"

    effective_leakage = has_layout_leakage(train_idx, val_idx, test_idx, sample_layout_ids)
    effective = {
        "effective_split_key": effective_key,
        "requested_split_key": args.split,
        "split_mode": args.split_mode,
        "split_origin": split_origin,
        "split_seed": split_seed,
        "detected_layout_leakage": bool(leakage),
        "effective_layout_leakage": bool(effective_leakage),
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
        "grouped_split_request": grouped.get("grouped_split_request", {}),
        "grouped_split_counts": grouped.get("grouped_split_counts", {}),
    }
    return train_idx, val_idx, test_idx, effective


def build_target_weights(target_fields: list[str], hotspot_loss_weight: float) -> np.ndarray:
    """Build per-target regression weights."""
    weights = np.ones((len(target_fields),), dtype=np.float32)
    for i, field in enumerate(target_fields):
        if field in {"hotspot_x_norm", "hotspot_y_norm"}:
            weights[i] = max(float(hotspot_loss_weight), 0.0)
    return weights


def parse_layout_id_set(raw: str) -> set[str]:
    """Parse a comma/semicolon separated layout-id list."""
    if not raw:
        return set()
    normalized = str(raw).replace(";", ",")
    return {token.strip() for token in normalized.split(",") if token.strip()}


def parse_layout_weight_map(raw: str) -> dict[str, float]:
    """Parse layout-specific weights from a comma/semicolon separated string."""
    if not raw:
        return {}
    result: dict[str, float] = {}
    normalized = str(raw).replace(";", ",")
    for token in normalized.split(","):
        item = token.strip()
        if not item:
            continue
        if ":" not in item:
            continue
        layout_id, value = item.split(":", 1)
        layout_id = layout_id.strip()
        if not layout_id:
            continue
        try:
            weight = float(value.strip())
        except ValueError:
            continue
        result[layout_id] = max(weight, 0.0)
    return result


def build_layout_score_map(
    sample_layout_ids: list[str],
    targets: np.ndarray,
    field_to_idx: dict[str, int],
    risk_cfg: dict,
) -> dict[str, float]:
    """Compute full-dataset layout truth scores from per-sample targets."""
    if not sample_layout_ids or targets.size == 0:
        return {}
    all_indices = list(range(len(sample_layout_ids)))
    layout_groups = build_layout_groups(all_indices, sample_layout_ids)
    sample_risk = compute_sample_risk_np(targets, field_to_idx, risk_cfg)
    layout_ids, layout_scores = aggregate_layout_scores_np(sample_risk, layout_groups, risk_cfg)
    return {layout_id: float(score) for layout_id, score in zip(layout_ids, layout_scores)}


def apply_tail_layout_sample_weights(
    sample_weight: np.ndarray,
    sample_layout_ids: list[str],
    layout_score_map: dict[str, float],
    *,
    tail_top_k: int,
    tail_weight: float,
    hard_layout_ids: set[str],
    hard_weight: float,
    hard_weight_map: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict]:
    """Up-weight samples belonging to true top-K and known hard-negative layouts."""
    updated = sample_weight.copy()
    hard_weight_map = hard_weight_map or {}
    tail_ids: set[str] = set()
    if tail_top_k > 0 and tail_weight > 1.0 and layout_score_map:
        sorted_layouts = sorted(layout_score_map, key=lambda lid: (-layout_score_map[lid], lid))
        tail_ids = set(sorted_layouts[: min(tail_top_k, len(sorted_layouts))])

    matched_tail_samples = 0
    matched_hard_samples = 0
    for i, layout_id in enumerate(sample_layout_ids):
        if layout_id in tail_ids:
            updated[i] *= float(tail_weight)
            matched_tail_samples += 1
        layout_hard_weight = hard_weight_map.get(layout_id, hard_weight if layout_id in hard_layout_ids else 1.0)
        if layout_hard_weight > 1.0:
            updated[i] *= float(layout_hard_weight)
            matched_hard_samples += 1

    info = {
        "enabled": bool(tail_ids or (hard_layout_ids and hard_weight > 1.0)),
        "tail_top_k": int(tail_top_k),
        "tail_layout_sample_weight": float(tail_weight),
        "tail_layout_ids": sorted(tail_ids),
        "matched_tail_samples": int(matched_tail_samples),
        "hard_layout_ids": sorted(hard_layout_ids),
        "hard_layout_weight": float(hard_weight),
        "matched_hard_samples": int(matched_hard_samples),
        "hard_layout_weight_map": {key: float(value) for key, value in sorted(hard_weight_map.items())},
    }
    return updated, info


def masked_weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
    sample_weight: torch.Tensor,
    target_weight: torch.Tensor,
    loss_fn,
) -> torch.Tensor:
    """Apply elementwise loss with target masking, per-sample weights, and per-target weights."""
    pointwise = loss_fn(pred, target)
    weights = target_mask * sample_weight.unsqueeze(1) * target_weight.unsqueeze(0)
    denom = weights.sum().clamp_min(1.0)
    return (pointwise * weights).sum() / denom


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Return average ranks with stable tie handling."""
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr(pred: np.ndarray, truth: np.ndarray) -> float | None:
    """Compute Spearman correlation without scipy."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.size < 2 or truth.size < 2:
        return None
    rank_pred = rankdata_average(pred)
    rank_truth = rankdata_average(truth)
    pred_std = float(rank_pred.std())
    truth_std = float(rank_truth.std())
    if pred_std <= 0 or truth_std <= 0:
        return None
    return float(np.corrcoef(rank_pred, rank_truth)[0, 1])


def topk_overlap(pred_scores: np.ndarray, true_scores: np.ndarray, k: int) -> int | None:
    """Return overlap size among the k lowest-risk layouts."""
    if pred_scores.size == 0 or true_scores.size == 0:
        return None
    k = min(k, int(pred_scores.size), int(true_scores.size))
    if k <= 0:
        return None
    pred_top = set(np.argsort(pred_scores, kind="mergesort")[:k].tolist())
    true_top = set(np.argsort(true_scores, kind="mergesort")[:k].tolist())
    return int(len(pred_top & true_top))


def bottomk_overlap(pred_scores: np.ndarray, true_scores: np.ndarray, k: int) -> int | None:
    """Return overlap size among the k highest-risk layouts."""
    if pred_scores.size == 0 or true_scores.size == 0:
        return None
    k = min(k, int(pred_scores.size), int(true_scores.size))
    if k <= 0:
        return None
    pred_bottom = set(np.argsort(pred_scores, kind="mergesort")[-k:].tolist())
    true_bottom = set(np.argsort(true_scores, kind="mergesort")[-k:].tolist())
    return int(len(pred_bottom & true_bottom))


def get_target_field_index_map(target_fields: list[str]) -> dict[str, int]:
    """Build a field-to-index lookup."""
    return {field: idx for idx, field in enumerate(target_fields)}


def compute_sample_risk_np(
    targets: np.ndarray,
    field_to_idx: dict[str, int],
    risk_cfg: dict,
) -> np.ndarray:
    """Map per-sample targets into scalar risk values."""
    if risk_cfg.get("schema_version") == "risk_config_v2":
        weights = risk_cfg.get("weights", {}) or {}
        normalization = risk_cfg.get("normalization", {}) or {}
        sigma_ref = max(float(normalization.get("sigma_ref_mpa", 10.0)), 1e-6)
        strain_ref = max(float(normalization.get("strain_ref_abs", 0.005)), 1e-12)
        risk = np.zeros((targets.shape[0],), dtype=np.float32)
        for group_weights in weights.values():
            for field, weight in (group_weights or {}).items():
                if field not in field_to_idx:
                    continue
                ref = sigma_ref if field.startswith("sigma_") else strain_ref if field.startswith("strain_") else 1.0
                risk += float(weight) * targets[:, field_to_idx[field]].astype(np.float32) / ref
        return risk.astype(np.float32)

    metric_weights = risk_cfg.get("metric_weights", {}) or {}
    sigma_ref = max(float(risk_cfg.get("sigma_ref_mpa", 100.0)), 1e-6)

    sigma_vm_max = targets[:, field_to_idx["sigma_vm_max_mpa"]] if "sigma_vm_max_mpa" in field_to_idx else 0.0
    sigma_vm_p95 = targets[:, field_to_idx["sigma_vm_p95_mpa"]] if "sigma_vm_p95_mpa" in field_to_idx else 0.0
    area_ratio = targets[:, field_to_idx["high_stress_area_ratio"]] if "high_stress_area_ratio" in field_to_idx else 0.0

    return (
        float(metric_weights.get("sigma_vm_max", 1.0)) * sigma_vm_max / sigma_ref
        + float(metric_weights.get("sigma_vm_p95", 1.0)) * sigma_vm_p95 / sigma_ref
        + float(metric_weights.get("high_stress_area_ratio", 1.0)) * area_ratio
    ).astype(np.float32)


def compute_sample_risk_torch(
    targets: torch.Tensor,
    field_to_idx: dict[str, int],
    risk_cfg: dict,
) -> torch.Tensor:
    """Torch version of the scalar risk mapping used for ranking supervision."""
    if risk_cfg.get("schema_version") == "risk_config_v2":
        weights = risk_cfg.get("weights", {}) or {}
        normalization = risk_cfg.get("normalization", {}) or {}
        sigma_ref = max(float(normalization.get("sigma_ref_mpa", 10.0)), 1e-6)
        strain_ref = max(float(normalization.get("strain_ref_abs", 0.005)), 1e-12)
        risk = targets.new_zeros((targets.shape[0],))
        for group_weights in weights.values():
            for field, weight in (group_weights or {}).items():
                if field not in field_to_idx:
                    continue
                ref = sigma_ref if field.startswith("sigma_") else strain_ref if field.startswith("strain_") else 1.0
                risk = risk + float(weight) * targets[:, field_to_idx[field]] / ref
        return risk

    metric_weights = risk_cfg.get("metric_weights", {}) or {}
    sigma_ref = max(float(risk_cfg.get("sigma_ref_mpa", 100.0)), 1e-6)

    sigma_vm_max = targets[:, field_to_idx["sigma_vm_max_mpa"]] if "sigma_vm_max_mpa" in field_to_idx else 0.0
    sigma_vm_p95 = targets[:, field_to_idx["sigma_vm_p95_mpa"]] if "sigma_vm_p95_mpa" in field_to_idx else 0.0
    area_ratio = targets[:, field_to_idx["high_stress_area_ratio"]] if "high_stress_area_ratio" in field_to_idx else 0.0

    return (
        float(metric_weights.get("sigma_vm_max", 1.0)) * sigma_vm_max / sigma_ref
        + float(metric_weights.get("sigma_vm_p95", 1.0)) * sigma_vm_p95 / sigma_ref
        + float(metric_weights.get("high_stress_area_ratio", 1.0)) * area_ratio
    )


def _tail_mean_np(values: np.ndarray, tail_quantile: float = 0.95) -> float:
    """Return a CVaR-style upper tail mean for numpy arrays."""
    if values.size == 0:
        return 0.0
    tail_fraction = max(0.0, min(1.0, 1.0 - tail_quantile))
    tail_count = max(1, int(math.ceil(values.size * tail_fraction)))
    return float(np.sort(values)[-tail_count:].mean())


def _tail_mean_torch(values: torch.Tensor, tail_quantile: float = 0.95) -> torch.Tensor:
    """Return a CVaR-style upper tail mean for tensors."""
    if values.numel() == 0:
        return values.new_zeros(())
    tail_fraction = max(0.0, min(1.0, 1.0 - tail_quantile))
    tail_count = max(1, int(math.ceil(values.numel() * tail_fraction)))
    return torch.topk(values, k=tail_count).values.mean()


def score_layout_risks_np(risk_values: np.ndarray, risk_cfg: dict) -> float:
    """Aggregate per-load risk values into a layout-level robust score."""
    if risk_values.size == 0:
        return 0.0
    aggregation = risk_cfg.get("aggregation", {}) or {}
    alpha = float(aggregation.get("alpha_mean", risk_cfg.get("alpha", 1.0)))
    beta = float(aggregation.get("beta_cvar95", risk_cfg.get("beta", 1.0)))
    gamma = float(aggregation.get("gamma_worst", risk_cfg.get("gamma", 1.0)))
    tail_quantile = float(aggregation.get("cvar_tail_quantile", 0.95))
    risk_mean = float(risk_values.mean())
    risk_cvar95 = _tail_mean_np(risk_values, tail_quantile=tail_quantile)
    risk_worst = float(risk_values.max())
    return float(alpha * risk_mean + beta * risk_cvar95 + gamma * risk_worst)


def score_layout_risks_torch(risk_values: torch.Tensor, risk_cfg: dict) -> torch.Tensor:
    """Torch version of the robust layout score."""
    if risk_values.numel() == 0:
        return risk_values.new_zeros(())
    aggregation = risk_cfg.get("aggregation", {}) or {}
    alpha = float(aggregation.get("alpha_mean", risk_cfg.get("alpha", 1.0)))
    beta = float(aggregation.get("beta_cvar95", risk_cfg.get("beta", 1.0)))
    gamma = float(aggregation.get("gamma_worst", risk_cfg.get("gamma", 1.0)))
    tail_quantile = float(aggregation.get("cvar_tail_quantile", 0.95))
    risk_mean = risk_values.mean()
    risk_cvar95 = _tail_mean_torch(risk_values, tail_quantile=tail_quantile)
    risk_worst = risk_values.max()
    return alpha * risk_mean + beta * risk_cvar95 + gamma * risk_worst


def build_layout_groups(indices: list[int], sample_layout_ids: list[str]) -> list[tuple[str, list[int]]]:
    """Map each layout id to its local sample positions inside one split."""
    layout_to_positions: dict[str, list[int]] = {}
    for local_pos, sample_idx in enumerate(indices):
        layout_to_positions.setdefault(sample_layout_ids[sample_idx], []).append(local_pos)
    return [(layout_id, positions) for layout_id, positions in sorted(layout_to_positions.items())]


def aggregate_layout_scores_np(
    sample_risk: np.ndarray,
    layout_groups: list[tuple[str, list[int]]],
    risk_cfg: dict,
) -> tuple[list[str], np.ndarray]:
    """Aggregate sample-level risk into layout-level score arrays."""
    layout_ids = []
    scores = []
    for layout_id, positions in layout_groups:
        risks = sample_risk[np.asarray(positions, dtype=np.int64)]
        layout_ids.append(layout_id)
        scores.append(score_layout_risks_np(risks, risk_cfg))
    return layout_ids, np.asarray(scores, dtype=np.float32)


def aggregate_layout_scores_torch(
    sample_risk: torch.Tensor,
    layout_groups: list[tuple[str, list[int]]],
    risk_cfg: dict,
) -> torch.Tensor:
    """Torch aggregation from sample-level risk to layout-level score."""
    scores = []
    device = sample_risk.device
    for _, positions in layout_groups:
        pos_tensor = torch.as_tensor(positions, dtype=torch.long, device=device)
        scores.append(score_layout_risks_torch(sample_risk.index_select(0, pos_tensor), risk_cfg))
    if not scores:
        return sample_risk.new_zeros((0,))
    return torch.stack(scores, dim=0)


def pairwise_ranking_loss(
    pred_layout_scores: torch.Tensor,
    true_layout_scores: torch.Tensor,
    gap_floor: float,
    layout_weights: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Pairwise logistic ranking loss on layout-level robust scores."""
    if pred_layout_scores.numel() < 2 or true_layout_scores.numel() < 2:
        return None

    pred_diff = pred_layout_scores.unsqueeze(1) - pred_layout_scores.unsqueeze(0)
    true_diff = true_layout_scores.unsqueeze(1) - true_layout_scores.unsqueeze(0)
    pair_mask = torch.triu(torch.ones_like(true_diff, dtype=torch.bool), diagonal=1)
    pair_mask = pair_mask & (true_diff.abs() > gap_floor)
    if not bool(pair_mask.any().item()):
        return None

    sign = torch.sign(true_diff[pair_mask])
    weights = true_diff[pair_mask].abs()
    weights = weights / weights.mean().clamp_min(1e-6)
    if layout_weights is not None and layout_weights.numel() == true_layout_scores.numel():
        pair_weights = torch.maximum(layout_weights.unsqueeze(1), layout_weights.unsqueeze(0))[pair_mask]
        weights = weights * pair_weights / pair_weights.mean().clamp_min(1e-6)
    return (nn.functional.softplus(-sign * pred_diff[pair_mask]) * weights).mean()


def listwise_ranking_loss(
    pred_layout_scores: torch.Tensor,
    true_layout_scores: torch.Tensor,
    temperature: float,
    layout_weights: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Listwise softmax loss that treats higher layout scores as higher risk."""
    if pred_layout_scores.numel() < 2 or true_layout_scores.numel() < 2:
        return None
    temp = max(float(temperature), 1e-4)
    true_scaled = (true_layout_scores - true_layout_scores.mean()) / temp
    pred_scaled = (pred_layout_scores - pred_layout_scores.mean()) / temp
    target_probs = torch.softmax(true_scaled, dim=0)
    if layout_weights is not None and layout_weights.numel() == target_probs.numel():
        target_probs = target_probs * layout_weights.clamp_min(0.0)
        target_probs = target_probs / target_probs.sum().clamp_min(1e-8)
    return -(target_probs.detach() * torch.log_softmax(pred_scaled, dim=0)).sum()


def topk_push_loss(
    pred_layout_scores: torch.Tensor,
    true_layout_scores: torch.Tensor,
    top_k: int,
    gap_floor: float,
    margin: float,
    layout_weights: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Push true high-risk top-K layouts above non-top layouts."""
    n_layouts = int(true_layout_scores.numel())
    if n_layouts < 2 or top_k <= 0:
        return None
    k = min(int(top_k), n_layouts - 1)
    if k <= 0:
        return None

    top_idx = torch.topk(true_layout_scores, k=k, largest=True).indices
    non_mask = torch.ones((n_layouts,), dtype=torch.bool, device=true_layout_scores.device)
    non_mask[top_idx] = False
    non_idx = torch.nonzero(non_mask, as_tuple=False).flatten()
    if non_idx.numel() == 0:
        return None

    top_pred = pred_layout_scores.index_select(0, top_idx).unsqueeze(1)
    non_pred = pred_layout_scores.index_select(0, non_idx).unsqueeze(0)
    top_true = true_layout_scores.index_select(0, top_idx).unsqueeze(1)
    non_true = true_layout_scores.index_select(0, non_idx).unsqueeze(0)
    true_gap = top_true - non_true
    pair_mask = true_gap > float(gap_floor)
    if not bool(pair_mask.any().item()):
        return None

    raw_loss = nn.functional.softplus(non_pred - top_pred + float(margin))
    weights = true_gap.clamp_min(0.0)
    weights = weights / weights[pair_mask].mean().clamp_min(1e-6)
    if layout_weights is not None and layout_weights.numel() == n_layouts:
        top_weights = layout_weights.index_select(0, top_idx).unsqueeze(1)
        weights = weights * top_weights / top_weights.mean().clamp_min(1e-6)
    return (raw_loss[pair_mask] * weights[pair_mask]).mean()


def build_layout_loss_weights(
    layout_ids: list[str],
    true_layout_scores: np.ndarray,
    *,
    tail_top_k: int,
    tail_weight: float,
    hard_layout_ids: set[str],
    hard_weight: float,
    hard_weight_map: dict[str, float] | None = None,
) -> np.ndarray:
    """Build per-layout weights for tail-focused ranking objectives."""
    weights = np.ones((len(layout_ids),), dtype=np.float32)
    hard_weight_map = hard_weight_map or {}
    if len(layout_ids) == 0:
        return weights

    if tail_top_k > 0 and tail_weight > 1.0:
        order = np.argsort(-np.asarray(true_layout_scores, dtype=np.float32), kind="mergesort")
        for idx in order[: min(int(tail_top_k), len(order))]:
            weights[int(idx)] *= float(tail_weight)

    for i, layout_id in enumerate(layout_ids):
        if layout_id in hard_weight_map and hard_weight_map[layout_id] > 1.0:
            weights[i] *= float(hard_weight_map[layout_id])
        elif layout_id in hard_layout_ids and hard_weight > 1.0:
            weights[i] *= float(hard_weight)

    return weights


def forward_indices(
    model: nn.Module,
    layout_raster_tensor: torch.Tensor,
    load_vec_tensor: torch.Tensor,
    indices: list[int],
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """Run the model on an arbitrary subset of indices."""
    outputs = []
    if not indices:
        target_dim = 0
        if hasattr(model, "head") and len(model.head) > 0 and hasattr(model.head[-1], "out_features"):
            target_dim = int(model.head[-1].out_features)
        return torch.empty((0, target_dim), device=device)

    chunk_size = max(1, int(batch_size))
    for start in range(0, len(indices), chunk_size):
        idx_slice = indices[start:start + chunk_size]
        idx_tensor = torch.as_tensor(idx_slice, dtype=torch.long)
        layout_batch = layout_raster_tensor.index_select(0, idx_tensor).to(device)
        load_batch = load_vec_tensor.index_select(0, idx_tensor).to(device)
        outputs.append(model(layout_batch, load_batch))
    return torch.cat(outputs, dim=0)


def build_split_context(
    indices: list[int],
    sample_layout_ids: list[str],
    targets: np.ndarray,
    field_to_idx: dict[str, int],
    risk_cfg: dict,
) -> dict:
    """Prepare cached layout-level truth targets for one split."""
    layout_groups = build_layout_groups(indices, sample_layout_ids)
    if not indices:
        return {
            "indices": [],
            "layout_groups": [],
            "layout_ids": [],
            "true_layout_scores": np.zeros((0,), dtype=np.float32),
        }

    sample_risk = compute_sample_risk_np(targets[indices], field_to_idx, risk_cfg)
    layout_ids, true_layout_scores = aggregate_layout_scores_np(sample_risk, layout_groups, risk_cfg)
    return {
        "indices": indices,
        "layout_groups": layout_groups,
        "layout_ids": layout_ids,
        "true_layout_scores": true_layout_scores.astype(np.float32),
    }


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    layout_raster_tensor: torch.Tensor,
    load_vec_tensor: torch.Tensor,
    targets_norm_tensor: torch.Tensor,
    targets_raw_tensor: torch.Tensor,
    target_mask_tensor: torch.Tensor,
    sample_weight_tensor: torch.Tensor,
    indices: list[int],
    split_context: dict,
    device: torch.device,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    target_fields: list[str],
    field_to_idx: dict[str, int],
    target_weight: torch.Tensor,
    risk_cfg: dict,
    loss_fn,
    batch_size: int,
    ranking_gap_floor: float,
) -> dict:
    """Evaluate regression quality plus layout-level ranking quality."""
    if not indices:
        return {
            "num_samples": 0,
            "num_layouts": 0,
            "loss": None,
            "mae": None,
            "rmse": None,
            "ranking_loss": None,
            "layout_score_mae": None,
            "layout_score_rmse": None,
            "layout_score_spearman": None,
            "top3_overlap": None,
            "top5_overlap": None,
            "top10_overlap": None,
            "bottom3_overlap": None,
            "bottom5_overlap": None,
            "bottom10_overlap": None,
            "pred_score_span": None,
            "true_score_span": None,
            "per_target": {},
        }

    model.eval()
    pred_norm = forward_indices(model, layout_raster_tensor, load_vec_tensor, indices, device, batch_size)

    idx_tensor = torch.as_tensor(indices, dtype=torch.long)
    target_norm = targets_norm_tensor.index_select(0, idx_tensor).to(device)
    target_raw = targets_raw_tensor.index_select(0, idx_tensor).to(device)
    target_mask = target_mask_tensor.index_select(0, idx_tensor).to(device)
    sample_weight = sample_weight_tensor.index_select(0, idx_tensor).to(device)

    loss = masked_weighted_loss(pred_norm, target_norm, target_mask, sample_weight, target_weight, loss_fn)
    pred_raw = pred_norm * target_std.unsqueeze(0) + target_mean.unsqueeze(0)

    preds = pred_raw.cpu().numpy()
    targets = target_raw.cpu().numpy()
    masks = target_mask.cpu().numpy() > 0.5

    overall_abs = []
    overall_sq = []
    per_target = {}
    for i, field in enumerate(target_fields):
        observed = masks[:, i]
        if not observed.any():
            per_target[field] = {"mae": None, "rmse": None, "count": 0}
            continue
        diff = preds[observed, i] - targets[observed, i]
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        per_target[field] = {"mae": mae, "rmse": rmse, "count": int(observed.sum())}
        overall_abs.append(np.abs(diff))
        overall_sq.append(diff ** 2)

    overall_mae = float(np.mean(np.concatenate(overall_abs))) if overall_abs else None
    overall_rmse = float(np.sqrt(np.mean(np.concatenate(overall_sq)))) if overall_sq else None

    pred_sample_risk = compute_sample_risk_np(preds, field_to_idx, risk_cfg)
    _, pred_layout_scores = aggregate_layout_scores_np(pred_sample_risk, split_context["layout_groups"], risk_cfg)
    true_layout_scores = np.asarray(split_context["true_layout_scores"], dtype=np.float32)

    ranking_loss = None
    if pred_layout_scores.size >= 2 and true_layout_scores.size >= 2:
        pred_layout_scores_t = torch.from_numpy(pred_layout_scores).to(device)
        true_layout_scores_t = torch.from_numpy(true_layout_scores).to(device)
        ranking_loss_t = pairwise_ranking_loss(pred_layout_scores_t, true_layout_scores_t, ranking_gap_floor)
        if ranking_loss_t is not None:
            ranking_loss = float(ranking_loss_t.item())

    layout_score_diff = pred_layout_scores - true_layout_scores if pred_layout_scores.size else np.zeros((0,), dtype=np.float32)
    layout_score_mae = float(np.mean(np.abs(layout_score_diff))) if layout_score_diff.size else None
    layout_score_rmse = float(np.sqrt(np.mean(layout_score_diff ** 2))) if layout_score_diff.size else None
    spearman = spearman_corr(pred_layout_scores, true_layout_scores)

    return {
        "num_samples": int(len(indices)),
        "num_layouts": int(len(split_context["layout_ids"])),
        "loss": float(loss.item()),
        "mae": overall_mae,
        "rmse": overall_rmse,
        "ranking_loss": ranking_loss,
        "layout_score_mae": layout_score_mae,
        "layout_score_rmse": layout_score_rmse,
        "layout_score_spearman": spearman,
        "top3_overlap": topk_overlap(pred_layout_scores, true_layout_scores, 3),
        "top5_overlap": topk_overlap(pred_layout_scores, true_layout_scores, 5),
        "top10_overlap": topk_overlap(pred_layout_scores, true_layout_scores, 10),
        "bottom3_overlap": bottomk_overlap(pred_layout_scores, true_layout_scores, 3),
        "bottom5_overlap": bottomk_overlap(pred_layout_scores, true_layout_scores, 5),
        "bottom10_overlap": bottomk_overlap(pred_layout_scores, true_layout_scores, 10),
        "pred_score_span": float(pred_layout_scores.max() - pred_layout_scores.min()) if pred_layout_scores.size else None,
        "true_score_span": float(true_layout_scores.max() - true_layout_scores.min()) if true_layout_scores.size else None,
        "per_target": per_target,
    }


def choose_selection_metric(val_summary: dict, train_summary: dict, args: argparse.Namespace) -> tuple[float | None, str]:
    """Choose a checkpoint selection metric with small-pilot safeguards."""
    selection_metric = args.selection_metric
    if selection_metric == "val_layout_score_spearman":
        spearman = val_summary.get("layout_score_spearman")
        return (None if spearman is None else -float(spearman)), "val_layout_score_spearman"
    if selection_metric == "val_high_risk_top5":
        top5 = val_summary.get("bottom5_overlap")
        return (None if top5 is None else -float(top5)), "val_high_risk_top5"
    if selection_metric == "val_high_risk_top10":
        top10 = val_summary.get("bottom10_overlap")
        return (None if top10 is None else -float(top10)), "val_high_risk_top10"
    if selection_metric == "val_high_risk_combo":
        top5 = val_summary.get("bottom5_overlap")
        top10 = val_summary.get("bottom10_overlap")
        spearman = val_summary.get("layout_score_spearman") or 0.0
        if top5 is None and top10 is None:
            return None, "val_high_risk_combo"
        score = 100.0 * float(top5 or 0.0) + 10.0 * float(top10 or 0.0) + float(spearman)
        return -score, "val_high_risk_combo"
    if selection_metric == "val_layout_score_rmse":
        return val_summary.get("layout_score_rmse"), "val_layout_score_rmse"
    if selection_metric == "val_loss":
        return val_summary.get("loss"), "val_loss"

    spearman = val_summary.get("layout_score_spearman")
    pred_span = val_summary.get("pred_score_span")
    if (
        spearman is not None
        and pred_span is not None
        and float(pred_span) >= float(args.min_pred_score_span_for_spearman)
    ):
        return -float(spearman), "val_layout_score_spearman"
    layout_rmse = val_summary.get("layout_score_rmse")
    if layout_rmse is not None:
        return layout_rmse, "val_layout_score_rmse"
    val_loss = val_summary.get("loss")
    if val_loss is not None:
        return val_loss, "val_loss"
    return train_summary.get("loss"), "train_loss"


def main() -> None:
    args = make_parser().parse_args()
    set_seed(args.seed)

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_json(dataset_dir / "manifest.json", default={}) or {}
    splits = read_json(dataset_dir / "splits.json", default={}) or {}

    if not (dataset_dir / "layout_raster.npz").exists():
        raise FileNotFoundError(f"Missing dataset file: {dataset_dir / 'layout_raster.npz'}")

    layout_raster = np.load(dataset_dir / "layout_raster.npz")["layout_raster"].astype(np.float32)
    load_vec = np.load(dataset_dir / "load_vec.npy").astype(np.float32)
    targets = np.load(dataset_dir / "targets.npy").astype(np.float32)
    target_mask = np.load(dataset_dir / "target_mask.npy").astype(np.float32)
    sample_weight = np.load(dataset_dir / "sample_weight.npy").astype(np.float32)

    n_samples = targets.shape[0]
    if n_samples == 0:
        raise ValueError("The dataset contains zero samples; cannot train the stress surrogate.")

    target_fields = manifest.get("target_fields", [f"target_{i}" for i in range(targets.shape[1])])
    field_to_idx = get_target_field_index_map(target_fields)
    if args.risk_config:
        risk_cfg = read_json(args.risk_config, default={}) or {}
    elif manifest.get("target_schema") == "region_rank_v3":
        risk_cfg = read_json(dataset_dir / "risk_config_region_rank_v3.json", default={}) or default_region_rank_config_v3()
    elif manifest.get("target_schema") == "risk_label_v2":
        risk_cfg = default_risk_config_v2()
    else:
        risk_cfg = default_risk_config()

    high_tail_info = {
        "enabled": False,
        "target": args.high_tail_target,
        "threshold": float(args.high_tail_threshold),
        "weight": float(args.high_tail_weight),
        "matched_samples": 0,
    }
    if args.high_tail_target and float(args.high_tail_weight) > 1.0:
        target_idx = field_to_idx.get(args.high_tail_target)
        if target_idx is None:
            raise ValueError(f"Unknown --high-tail-target: {args.high_tail_target}")
        observed = target_mask[:, target_idx] > 0.5
        high_tail_mask = observed & (targets[:, target_idx] > float(args.high_tail_threshold))
        sample_weight = sample_weight.copy()
        sample_weight[high_tail_mask] *= float(args.high_tail_weight)
        high_tail_info.update(
            {
                "enabled": True,
                "matched_samples": int(high_tail_mask.sum()),
            }
        )

    sample_meta = load_sample_metadata(dataset_dir, n_samples)
    sample_layout_ids = sample_meta["layout_ids"]
    hard_layout_ids = parse_layout_id_set(args.hard_layout_ids)
    hard_layout_weight_map = parse_layout_weight_map(args.hard_layout_weight_map)
    hard_layout_ids.update(hard_layout_weight_map)
    layout_score_map = build_layout_score_map(sample_layout_ids, targets, field_to_idx, risk_cfg)
    sample_weight, tail_layout_weighting_info = apply_tail_layout_sample_weights(
        sample_weight,
        sample_layout_ids,
        layout_score_map,
        tail_top_k=int(args.tail_layout_top_k),
        tail_weight=float(args.tail_layout_sample_weight),
        hard_layout_ids=hard_layout_ids,
        hard_weight=float(args.hard_layout_weight),
        hard_weight_map=hard_layout_weight_map,
    )

    train_idx, val_idx, test_idx, effective_split = resolve_split_indices(
        args=args,
        splits=splits,
        n_samples=n_samples,
        sample_layout_ids=sample_layout_ids,
    )
    if not train_idx:
        train_idx = list(range(n_samples))
        effective_split["train"] = train_idx
    if not val_idx and len(train_idx) > 1:
        val_idx = train_idx[-min(1, len(train_idx)):]
        train_idx = train_idx[:-len(val_idx)]
        effective_split["train"] = train_idx
        effective_split["val"] = val_idx
    if not train_idx:
        train_idx = val_idx[:]
        effective_split["train"] = train_idx

    load_mean, load_std = safe_norm(load_vec[train_idx] if train_idx else load_vec)
    target_mean, target_std = safe_target_norm(targets, target_mask, train_idx)
    load_vec_norm = ((load_vec - load_mean) / np.where(load_std == 0, 1.0, load_std)).astype(np.float32)
    targets_norm = normalize_targets(targets, target_mean, target_std)

    target_weight_np = build_target_weights(target_fields, args.hotspot_loss_weight)

    layout_raster_tensor = torch.from_numpy(layout_raster)
    load_vec_tensor = torch.from_numpy(load_vec_norm)
    targets_norm_tensor = torch.from_numpy(targets_norm)
    targets_raw_tensor = torch.from_numpy(targets)
    target_mask_tensor = torch.from_numpy(target_mask)
    sample_weight_tensor = torch.from_numpy(sample_weight)
    sample_index_tensor = torch.arange(n_samples, dtype=torch.long)

    dataset = TensorDataset(
        layout_raster_tensor,
        load_vec_tensor,
        targets_norm_tensor,
        targets_raw_tensor,
        target_mask_tensor,
        sample_weight_tensor,
        sample_index_tensor,
    )

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx) if val_idx else None
    test_dataset = Subset(dataset, test_idx) if test_idx else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=max(1, min(args.batch_size, len(train_dataset))),
        shuffle=len(train_dataset) > 1,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=max(1, min(args.batch_size, len(val_dataset))), shuffle=False)
        if val_dataset
        else None
    )
    test_loader = (
        DataLoader(test_dataset, batch_size=max(1, min(args.batch_size, len(test_dataset))), shuffle=False)
        if test_dataset
        else None
    )
    _ = val_loader, test_loader

    device = resolve_device(args.device)
    model = StressSurrogateNet(
        in_channels=layout_raster.shape[1],
        load_dim=load_vec_norm.shape[1],
        target_dim=targets_norm.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    loss_fn = make_loss_fn(args.loss)

    target_mean_t = torch.from_numpy(target_mean).to(device)
    target_std_t = torch.from_numpy(target_std).to(device)
    target_weight_t = torch.from_numpy(target_weight_np).to(device)

    train_context = build_split_context(train_idx, sample_layout_ids, targets, field_to_idx, risk_cfg)
    val_context = build_split_context(val_idx, sample_layout_ids, targets, field_to_idx, risk_cfg)
    test_context = build_split_context(test_idx, sample_layout_ids, targets, field_to_idx, risk_cfg)
    train_layout_loss_weights_np = build_layout_loss_weights(
        train_context["layout_ids"],
        train_context["true_layout_scores"],
        tail_top_k=int(args.tail_layout_top_k),
        tail_weight=float(args.tail_layout_sample_weight),
        hard_layout_ids=hard_layout_ids,
        hard_weight=float(args.hard_layout_weight),
        hard_weight_map=hard_layout_weight_map,
    )
    tail_objective_info = {
        "tail_layout_top_k": int(args.tail_layout_top_k),
        "tail_layout_sample_weight": float(args.tail_layout_sample_weight),
        "hard_layout_ids": sorted(hard_layout_ids),
        "hard_layout_weight": float(args.hard_layout_weight),
        "hard_layout_weight_map": {key: float(value) for key, value in sorted(hard_layout_weight_map.items())},
        "tail_pairwise_loss_weight": float(args.tail_pairwise_loss_weight),
        "tail_listwise_loss_weight": float(args.tail_listwise_loss_weight),
        "tail_topk_loss_weight": float(args.tail_topk_loss_weight),
        "tail_listwise_temperature": float(args.tail_listwise_temperature),
        "tail_topk_margin": float(args.tail_topk_margin),
        "train_tail_weighted_layouts": int(np.sum(train_layout_loss_weights_np > 1.0)),
        "train_layout_loss_weight_max": float(train_layout_loss_weights_np.max()) if train_layout_loss_weights_np.size else 1.0,
        "full_dataset_tail_layout_ids": tail_layout_weighting_info.get("tail_layout_ids", []),
    }
    train_layout_loss_weights_t = torch.from_numpy(train_layout_loss_weights_np).to(device)

    history_rows = []
    best_epoch = 0
    best_metric = float("inf")
    best_state = deepcopy(model.state_dict())
    best_val_summary = None
    best_metric_name = "val_layout_score_spearman"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_weight = 0.0
        running_regression_loss = 0.0

        for layout_batch, load_batch, target_norm_batch, _, target_mask_batch, sample_weight_batch, _ in train_loader:
            layout_batch = layout_batch.to(device)
            load_batch = load_batch.to(device)
            target_norm_batch = target_norm_batch.to(device)
            target_mask_batch = target_mask_batch.to(device)
            sample_weight_batch = sample_weight_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred_norm = model(layout_batch, load_batch)
            regression_loss = masked_weighted_loss(
                pred_norm,
                target_norm_batch,
                target_mask_batch,
                sample_weight_batch,
                target_weight_t,
                loss_fn,
            )
            (args.regression_loss_weight * regression_loss).backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            batch_weight = float(
                (
                    target_mask_batch
                    * sample_weight_batch.unsqueeze(1)
                    * target_weight_t.unsqueeze(0)
                ).sum().item()
            )
            running_weight += batch_weight
            running_regression_loss += float(regression_loss.item()) * max(batch_weight, 1.0)

        train_ranking_loss = None
        train_tail_pairwise_loss = None
        train_tail_listwise_loss = None
        train_tail_topk_loss = None
        if (
            (
                args.ranking_loss_weight > 0
                or args.tail_pairwise_loss_weight > 0
                or args.tail_listwise_loss_weight > 0
                or args.tail_topk_loss_weight > 0
            )
            and len(train_context["layout_ids"]) >= 2
        ):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            pred_norm_full = forward_indices(
                model,
                layout_raster_tensor,
                load_vec_tensor,
                train_idx,
                device,
                args.batch_size,
            )
            pred_raw_full = pred_norm_full * target_std_t.unsqueeze(0) + target_mean_t.unsqueeze(0)
            pred_sample_risk = compute_sample_risk_torch(pred_raw_full, field_to_idx, risk_cfg)
            pred_layout_scores = aggregate_layout_scores_torch(pred_sample_risk, train_context["layout_groups"], risk_cfg)
            true_layout_scores_t = torch.from_numpy(train_context["true_layout_scores"]).to(device)
            loss_terms = []
            if args.ranking_loss_weight > 0:
                ranking_loss = pairwise_ranking_loss(pred_layout_scores, true_layout_scores_t, args.ranking_gap_floor)
                if ranking_loss is not None:
                    loss_terms.append(float(args.ranking_loss_weight) * ranking_loss)
                    train_ranking_loss = float(ranking_loss.item())
            if args.tail_pairwise_loss_weight > 0:
                tail_pairwise_loss = pairwise_ranking_loss(
                    pred_layout_scores,
                    true_layout_scores_t,
                    args.ranking_gap_floor,
                    layout_weights=train_layout_loss_weights_t,
                )
                if tail_pairwise_loss is not None:
                    loss_terms.append(float(args.tail_pairwise_loss_weight) * tail_pairwise_loss)
                    train_tail_pairwise_loss = float(tail_pairwise_loss.item())
            if args.tail_listwise_loss_weight > 0:
                tail_listwise_loss = listwise_ranking_loss(
                    pred_layout_scores,
                    true_layout_scores_t,
                    temperature=args.tail_listwise_temperature,
                    layout_weights=train_layout_loss_weights_t,
                )
                if tail_listwise_loss is not None:
                    loss_terms.append(float(args.tail_listwise_loss_weight) * tail_listwise_loss)
                    train_tail_listwise_loss = float(tail_listwise_loss.item())
            if args.tail_topk_loss_weight > 0:
                tail_topk_loss = topk_push_loss(
                    pred_layout_scores,
                    true_layout_scores_t,
                    top_k=args.tail_layout_top_k,
                    gap_floor=args.ranking_gap_floor,
                    margin=args.tail_topk_margin,
                    layout_weights=train_layout_loss_weights_t,
                )
                if tail_topk_loss is not None:
                    loss_terms.append(float(args.tail_topk_loss_weight) * tail_topk_loss)
                    train_tail_topk_loss = float(tail_topk_loss.item())
            if loss_terms:
                torch.stack(loss_terms).sum().backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

        scheduler.step()

        train_summary = evaluate_split(
            model=model,
            layout_raster_tensor=layout_raster_tensor,
            load_vec_tensor=load_vec_tensor,
            targets_norm_tensor=targets_norm_tensor,
            targets_raw_tensor=targets_raw_tensor,
            target_mask_tensor=target_mask_tensor,
            sample_weight_tensor=sample_weight_tensor,
            indices=train_idx,
            split_context=train_context,
            device=device,
            target_mean=target_mean_t,
            target_std=target_std_t,
            target_fields=target_fields,
            field_to_idx=field_to_idx,
            target_weight=target_weight_t,
            risk_cfg=risk_cfg,
            loss_fn=loss_fn,
            batch_size=args.batch_size,
            ranking_gap_floor=args.ranking_gap_floor,
        )
        val_summary = evaluate_split(
            model=model,
            layout_raster_tensor=layout_raster_tensor,
            load_vec_tensor=load_vec_tensor,
            targets_norm_tensor=targets_norm_tensor,
            targets_raw_tensor=targets_raw_tensor,
            target_mask_tensor=target_mask_tensor,
            sample_weight_tensor=sample_weight_tensor,
            indices=val_idx,
            split_context=val_context,
            device=device,
            target_mean=target_mean_t,
            target_std=target_std_t,
            target_fields=target_fields,
            field_to_idx=field_to_idx,
            target_weight=target_weight_t,
            risk_cfg=risk_cfg,
            loss_fn=loss_fn,
            batch_size=args.batch_size,
            ranking_gap_floor=args.ranking_gap_floor,
        )

        train_summary["epoch_regression_loss"] = (
            float(running_regression_loss / max(running_weight, 1.0)) if running_weight > 0 else None
        )
        train_summary["epoch_ranking_loss"] = train_ranking_loss
        train_summary["epoch_tail_pairwise_loss"] = train_tail_pairwise_loss
        train_summary["epoch_tail_listwise_loss"] = train_tail_listwise_loss
        train_summary["epoch_tail_topk_loss"] = train_tail_topk_loss

        val_loss = val_summary.get("loss")
        train_loss = train_summary.get("loss")
        metric_for_selection, metric_name = choose_selection_metric(val_summary, train_summary, args)

        if metric_for_selection is not None and metric_for_selection < best_metric:
            best_metric = float(metric_for_selection)
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            best_val_summary = val_summary if val_summary["num_samples"] > 0 else train_summary
            best_metric_name = metric_name

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": "" if train_loss is None else f"{train_loss:.6f}",
                "val_loss": "" if val_loss is None else f"{val_loss:.6f}",
                "train_mae": "" if train_summary["mae"] is None else f"{train_summary['mae']:.6f}",
                "val_mae": "" if val_summary["mae"] is None else f"{val_summary['mae']:.6f}",
                "train_layout_spearman": "" if train_summary["layout_score_spearman"] is None else f"{train_summary['layout_score_spearman']:.6f}",
                "val_layout_spearman": "" if val_summary["layout_score_spearman"] is None else f"{val_summary['layout_score_spearman']:.6f}",
                "val_high_top5": "" if val_summary["bottom5_overlap"] is None else val_summary["bottom5_overlap"],
                "val_high_top10": "" if val_summary["bottom10_overlap"] is None else val_summary["bottom10_overlap"],
                "train_ranking_loss": "" if train_summary["epoch_ranking_loss"] is None else f"{train_summary['epoch_ranking_loss']:.6f}",
                "val_ranking_loss": "" if val_summary["ranking_loss"] is None else f"{val_summary['ranking_loss']:.6f}",
                "train_tail_pairwise_loss": "" if train_summary["epoch_tail_pairwise_loss"] is None else f"{train_summary['epoch_tail_pairwise_loss']:.6f}",
                "train_tail_listwise_loss": "" if train_summary["epoch_tail_listwise_loss"] is None else f"{train_summary['epoch_tail_listwise_loss']:.6f}",
                "train_tail_topk_loss": "" if train_summary["epoch_tail_topk_loss"] is None else f"{train_summary['epoch_tail_topk_loss']:.6f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.8f}",
            }
        )

    model.load_state_dict(best_state)
    final_train_summary = evaluate_split(
        model=model,
        layout_raster_tensor=layout_raster_tensor,
        load_vec_tensor=load_vec_tensor,
        targets_norm_tensor=targets_norm_tensor,
        targets_raw_tensor=targets_raw_tensor,
        target_mask_tensor=target_mask_tensor,
        sample_weight_tensor=sample_weight_tensor,
        indices=train_idx,
        split_context=train_context,
        device=device,
        target_mean=target_mean_t,
        target_std=target_std_t,
        target_fields=target_fields,
        field_to_idx=field_to_idx,
        target_weight=target_weight_t,
        risk_cfg=risk_cfg,
        loss_fn=loss_fn,
        batch_size=args.batch_size,
        ranking_gap_floor=args.ranking_gap_floor,
    )
    final_val_summary = evaluate_split(
        model=model,
        layout_raster_tensor=layout_raster_tensor,
        load_vec_tensor=load_vec_tensor,
        targets_norm_tensor=targets_norm_tensor,
        targets_raw_tensor=targets_raw_tensor,
        target_mask_tensor=target_mask_tensor,
        sample_weight_tensor=sample_weight_tensor,
        indices=val_idx,
        split_context=val_context,
        device=device,
        target_mean=target_mean_t,
        target_std=target_std_t,
        target_fields=target_fields,
        field_to_idx=field_to_idx,
        target_weight=target_weight_t,
        risk_cfg=risk_cfg,
        loss_fn=loss_fn,
        batch_size=args.batch_size,
        ranking_gap_floor=args.ranking_gap_floor,
    )
    final_test_summary = evaluate_split(
        model=model,
        layout_raster_tensor=layout_raster_tensor,
        load_vec_tensor=load_vec_tensor,
        targets_norm_tensor=targets_norm_tensor,
        targets_raw_tensor=targets_raw_tensor,
        target_mask_tensor=target_mask_tensor,
        sample_weight_tensor=sample_weight_tensor,
        indices=test_idx,
        split_context=test_context,
        device=device,
        target_mean=target_mean_t,
        target_std=target_std_t,
        target_fields=target_fields,
        field_to_idx=field_to_idx,
        target_weight=target_weight_t,
        risk_cfg=risk_cfg,
        loss_fn=loss_fn,
        batch_size=args.batch_size,
        ranking_gap_floor=args.ranking_gap_floor,
    )

    torch.save(
        {
            "format_version": "stress_surrogate_weights_v1",
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "model_kwargs": {
                "in_channels": int(layout_raster.shape[1]),
                "load_dim": int(load_vec_norm.shape[1]),
                "target_dim": int(targets_norm.shape[1]),
                "hidden_dim": int(args.hidden_dim),
                "dropout": float(args.dropout),
            },
            "dataset_manifest": manifest,
            "split_key": effective_split["effective_split_key"],
            "best_epoch": int(best_epoch),
            "best_selection_metric": None if best_metric == float("inf") else float(best_metric),
            "best_selection_metric_name": best_metric_name,
            "device": str(device),
            "created_at": utc_now(),
            "training_objective": "regression_plus_layout_tail_ranking_v2",
            "is_scaffold_only": False,
        },
        out_dir / "weights.pt",
    )
    np.savez_compressed(
        out_dir / "normalizers.npz",
        load_mean=load_mean.astype(np.float32),
        load_std=load_std.astype(np.float32),
        target_mean=target_mean.astype(np.float32),
        target_std=target_std.astype(np.float32),
    )
    write_json(out_dir / "effective_split.json", effective_split)
    write_json(
        out_dir / "train_config.json",
        {
            "model": args.model,
            "loss": args.loss,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "device": str(device),
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "seed": args.seed,
            "split_seed": effective_split["split_seed"],
            "grad_clip": args.grad_clip,
            "dataset_dir": str(dataset_dir),
            "requested_split_key": args.split,
            "effective_split_key": effective_split["effective_split_key"],
            "split_mode": args.split_mode,
            "split_origin": effective_split["split_origin"],
            "detected_layout_leakage": effective_split["detected_layout_leakage"],
            "effective_layout_leakage": effective_split.get("effective_layout_leakage", False),
            "requested_val_layouts": args.val_layouts,
            "requested_test_layouts": args.test_layouts,
            "min_train_layouts": args.min_train_layouts,
            "split_sizes": {
                "train": len(train_idx),
                "val": len(val_idx),
                "test": len(test_idx),
            },
            "layout_split_sizes": {
                "train": len(train_context["layout_ids"]),
                "val": len(val_context["layout_ids"]),
                "test": len(test_context["layout_ids"]),
            },
            "regression_loss_weight": args.regression_loss_weight,
            "ranking_loss_weight": args.ranking_loss_weight,
            "tail_pairwise_loss_weight": args.tail_pairwise_loss_weight,
            "tail_listwise_loss_weight": args.tail_listwise_loss_weight,
            "tail_topk_loss_weight": args.tail_topk_loss_weight,
            "tail_layout_top_k": args.tail_layout_top_k,
            "tail_layout_sample_weight": args.tail_layout_sample_weight,
            "tail_listwise_temperature": args.tail_listwise_temperature,
            "tail_topk_margin": args.tail_topk_margin,
            "hard_layout_ids": sorted(hard_layout_ids),
            "hard_layout_weight": args.hard_layout_weight,
            "hard_layout_weight_map": {key: float(value) for key, value in sorted(hard_layout_weight_map.items())},
            "hotspot_loss_weight": args.hotspot_loss_weight,
            "ranking_gap_floor": args.ranking_gap_floor,
            "high_tail_weighting": high_tail_info,
            "tail_layout_weighting": tail_layout_weighting_info,
            "tail_objective": tail_objective_info,
            "selection_metric": args.selection_metric,
            "min_pred_score_span_for_spearman": args.min_pred_score_span_for_spearman,
            "risk_config": risk_cfg,
            "target_weights": {
                field: float(target_weight_np[i]) for i, field in enumerate(target_fields)
            },
            "created_at": utc_now(),
            "training_objective": "regression_plus_layout_tail_ranking_v2",
            "is_scaffold_only": False,
        },
    )
    with (out_dir / "train_history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "train_mae",
                "val_mae",
                "train_layout_spearman",
                "val_layout_spearman",
                "val_high_top5",
                "val_high_top10",
                "train_ranking_loss",
                "val_ranking_loss",
                "train_tail_pairwise_loss",
                "train_tail_listwise_loss",
                "train_tail_topk_loss",
                "lr",
            ],
        )
        writer.writeheader()
        writer.writerows(history_rows)
    write_json(
        out_dir / "metrics_val.json",
        {
            "schema_version": "stress_surrogate_metrics_v2",
            "created_at": utc_now(),
            "num_samples": int(targets.shape[0]),
            "num_targets": int(targets.shape[1]) if targets.ndim == 2 else 0,
            "model_name": args.model,
            "requested_split_key": args.split,
            "effective_split_key": effective_split["effective_split_key"],
            "train_seed": args.seed,
            "split_seed": effective_split["split_seed"],
            "training_objective": "regression_plus_layout_tail_ranking_v2",
            "best_epoch": int(best_epoch),
            "best_selection_metric": None if best_metric == float("inf") else float(best_metric),
            "best_selection_metric_name": best_metric_name,
            "target_fields": target_fields,
            "risk_config": risk_cfg,
            "high_tail_weighting": high_tail_info,
            "tail_layout_weighting": tail_layout_weighting_info,
            "tail_objective": tail_objective_info,
            "train": final_train_summary,
            "val": final_val_summary,
            "test": final_test_summary,
            "selected_split_summary": best_val_summary,
            "is_scaffold_only": False,
        },
    )

    selected_metric_value = (
        final_val_summary.get("layout_score_spearman")
        if final_val_summary.get("layout_score_spearman") is not None
        else final_val_summary.get("loss")
    )
    print(
        "Wrote trained ranking-aware stress surrogate to: "
        f"{out_dir} | best_epoch={best_epoch} | {best_metric_name}={selected_metric_value}"
    )


if __name__ == "__main__":
    main()
