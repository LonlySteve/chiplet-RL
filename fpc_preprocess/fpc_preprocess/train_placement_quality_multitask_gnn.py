"""Train an AlphaChip-style multi-task GNN placement-quality prior.

The shared route-aware GNN encoder learns several lower-is-better layout labels
at once, then exports only the encoder weights for PPO transfer.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from gnn_encoder import PhysicalHeteroGNNEncoder, RouteAwareGNNEncoder
from stress_pipeline_common import utc_now, write_json

try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
except ImportError as exc:  # pragma: no cover
    raise ImportError("torch_geometric is required for multi-task GNN training.") from exc


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_DATASET = PIPELINE_ROOT / "routability_dataset_v5_legal_footprint"
DEFAULT_OUT = PIPELINE_ROOT / "models" / "placement_quality_multitask_v4_legal_footprint"
DEFAULT_TARGETS = [
    "layout_hpwl_mm",
    "route_score",
    "bad_tail_score",
    "overflow_p95",
    "overflow_p99",
    "overflow_max",
    "congestion_overflow",
    "capacity_deficit",
    "escape_penalty",
]
DERIVED_TARGETS = {"constraint_violation", "quality_cost"}


class MultiTaskPlacementGNN(nn.Module):
    """Shared route-aware encoder with one regression head per target."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        heads: int,
        dropout: float,
        target_count: int,
        graph_mode: str = "component",
        hetero_layers: int = 2,
        hetero_structural_pools: bool = False,
    ):
        super().__init__()
        self.graph_mode = str(graph_mode or "component")
        if self.graph_mode == "hetero":
            self.encoder = PhysicalHeteroGNNEncoder(
                hidden_dim=hidden_dim,
                num_layers=hetero_layers,
                dropout=dropout,
                include_structural_pools=hetero_structural_pools,
            )
        else:
            self.encoder = RouteAwareGNNEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_heads=heads,
                dropout=dropout,
            )
        self.head = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, target_count),
        )

    def forward(self, data: Data) -> torch.Tensor:
        if self.graph_mode == "hetero":
            embedding = self.encoder(data)
        else:
            embedding = self.encoder.encode(data.x, data.edge_index, data.batch)
        return self.head(embedding)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train multi-task placement-quality GNN prior.")
    p.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    p.add_argument("--split", default="split_layout_grouped_seed42")
    p.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    p.add_argument(
        "--derived-targets",
        default="",
        help="Optional derived targets: constraint_violation,quality_cost.",
    )
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument(
        "--graph-mode",
        choices=["component", "hetero"],
        default="component",
        help="component uses node_features.npy; hetero uses hetero_graphs.pt.",
    )
    p.add_argument("--hetero-layers", type=int, default=2)
    p.add_argument(
        "--hetero-structural-pools",
        action="store_true",
        help="Append placed-component and region-risk pooled embeddings for hetero graph encoder.",
    )
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--target-weights",
        default="",
        help="Comma-separated weights, either name:weight pairs or one value per target.",
    )
    p.add_argument(
        "--selection-targets",
        default="",
        help="Targets used for best-model selection. Defaults to all targets.",
    )
    p.add_argument("--rank-loss-weight", type=float, default=0.0)
    p.add_argument(
        "--rank-targets",
        default="",
        help="Targets receiving pairwise ranking loss. Empty disables ranking loss.",
    )
    p.add_argument("--rank-min-gap", type=float, default=0.05)
    p.add_argument("--contrast-pair-loss-weight", type=float, default=0.0)
    p.add_argument("--contrast-pair-target", default="bad_tail_score")
    p.add_argument("--contrast-pair-min-gap", type=float, default=0.0)
    p.add_argument("--keep-contrast-pairs-in-batch", action="store_true")
    p.add_argument("--focus-target", default="", help="Optional target whose high-tail samples receive extra loss weight.")
    p.add_argument("--focus-quantile", type=float, default=0.90, help="Train-set quantile used by --focus-target.")
    p.add_argument("--focus-weight", type=float, default=1.0, help="Loss multiplier for samples above the focus quantile.")
    p.add_argument("--route-score-threshold", type=float, default=0.50)
    p.add_argument("--bad-tail-threshold", type=float, default=0.40)
    p.add_argument("--overflow-p99-threshold", type=float, default=20.0)
    p.add_argument("--overflow-max-threshold", type=float, default=125.0)
    p.add_argument("--quality-constraint-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(label: str) -> torch.device:
    if label.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(label)


def parse_targets(value: str) -> list[str]:
    targets = [part.strip() for part in str(value).split(",") if part.strip()]
    if not targets:
        raise ValueError("At least one target is required.")
    return targets


def parse_optional_targets(value: str) -> list[str]:
    if not str(value or "").strip():
        return []
    return parse_targets(value)


def parse_target_weights(value: str, target_names: list[str]) -> torch.Tensor:
    if not str(value or "").strip():
        return torch.ones(len(target_names), dtype=torch.float32)
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if all(":" in part for part in parts):
        weights = {name: 1.0 for name in target_names}
        for part in parts:
            name, raw_weight = part.split(":", 1)
            name = name.strip()
            if name not in weights:
                raise KeyError(f"Unknown target in --target-weights: {name}")
            weights[name] = float(raw_weight)
        return torch.tensor([weights[name] for name in target_names], dtype=torch.float32)
    if len(parts) != len(target_names):
        raise ValueError("--target-weights must be name:weight pairs or one value per target.")
    return torch.tensor([float(part) for part in parts], dtype=torch.float32)


def read_sample_rows(dataset_dir: Path) -> list[dict]:
    with (dataset_dir / "sample_index.csv").open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def infer_contrast_pair(row: dict) -> tuple[str, int]:
    layout_id = str(row.get("layout_id", "") or "")
    source_type = str(row.get("source_type", "") or "")
    if "bad_tail_contrast" not in source_type and "_pair_" not in layout_id:
        return "", -1
    if source_type.endswith("_bad") or layout_id.endswith("_bad"):
        role = 1
    elif source_type.endswith("_good") or layout_id.endswith("_good"):
        role = 0
    else:
        return "", -1
    pair_key = layout_id
    for suffix in ("_good", "_bad"):
        if pair_key.endswith(suffix):
            pair_key = pair_key[: -len(suffix)]
            break
    return pair_key, role


def _float_cell(row: dict, name: str) -> float:
    value = row.get(name, "")
    if value in ("", None):
        raise KeyError(f"Missing target column: {name}")
    return float(value)


def _relative_violation(value: float, threshold: float) -> float:
    if threshold <= 0.0:
        return 0.0
    return max(0.0, float(value) - float(threshold)) / max(abs(float(threshold)), 1e-6)


def derive_target_value(
    row: dict,
    name: str,
    thresholds: dict[str, float],
    hpwl_ref: float,
    quality_constraint_weight: float,
) -> float:
    route_violation = _relative_violation(_float_cell(row, "route_score"), thresholds["route_score"])
    tail_violation = _relative_violation(_float_cell(row, "bad_tail_score"), thresholds["bad_tail"])
    p99_violation = _relative_violation(_float_cell(row, "overflow_p99"), thresholds["overflow_p99"])
    max_violation = _relative_violation(_float_cell(row, "overflow_max"), thresholds["overflow_max"])
    constraint_violation = max(route_violation, tail_violation, p99_violation, max_violation)
    if name == "constraint_violation":
        return float(constraint_violation)
    if name == "quality_cost":
        hpwl_cost = _float_cell(row, "layout_hpwl_mm") / max(float(hpwl_ref), 1e-6)
        return float(hpwl_cost + float(quality_constraint_weight) * constraint_violation)
    raise KeyError(f"Unknown derived target: {name}")


def load_dataset(
    dataset_dir: Path,
    target_names: list[str],
    split_key: str,
    thresholds: dict[str, float],
    quality_constraint_weight: float,
    graph_mode: str,
) -> tuple[list[Data], list[dict], dict]:
    node_features = np.load(dataset_dir / "node_features.npy").astype(np.float32)
    edge_index = np.load(dataset_dir / "edge_index.npy").astype(np.int64)
    rows = read_sample_rows(dataset_dir)
    if node_features.shape[0] != len(rows):
        raise ValueError("node_features.npy and sample_index.csv sample counts differ.")
    hetero_graphs = None
    if graph_mode == "hetero":
        hetero_path = dataset_dir / "hetero_graphs.pt"
        if not hetero_path.exists():
            raise FileNotFoundError(
                f"{hetero_path} not found. Rebuild the dataset with --emit-hetero-graph."
            )
        hetero_graphs = torch.load(hetero_path, map_location="cpu", weights_only=False)
        if len(hetero_graphs) != len(rows):
            raise ValueError("hetero_graphs.pt and sample_index.csv sample counts differ.")

    hpwl_values = [_float_cell(row, "layout_hpwl_mm") for row in rows if row.get("layout_hpwl_mm") not in ("", None)]
    hpwl_ref = float(np.median(np.asarray(hpwl_values, dtype=np.float32))) if hpwl_values else 1.0
    targets = np.zeros((len(rows), len(target_names)), dtype=np.float32)
    for target_idx, name in enumerate(target_names):
        if name in DERIVED_TARGETS:
            values = [
                derive_target_value(row, name, thresholds, hpwl_ref, quality_constraint_weight)
                for row in rows
            ]
        else:
            missing = [i for i, row in enumerate(rows) if row.get(name, "") in ("", None)]
            if missing:
                raise KeyError(f"Target column {name!r} missing for {len(missing)} samples.")
            values = [float(row[name]) for row in rows]
        targets[:, target_idx] = np.asarray(values, dtype=np.float32)

    with (dataset_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)
    split = splits.get(split_key)
    if not split:
        raise KeyError(f"Split key not found: {split_key}")

    edge_tensor = torch.from_numpy(edge_index)
    pair_lookup: dict[str, int] = {}
    data_list = []
    for idx in range(node_features.shape[0]):
        pair_key, pair_role = infer_contrast_pair(rows[idx])
        pair_index = pair_lookup.setdefault(pair_key, len(pair_lookup)) if pair_key else -1
        if hetero_graphs is not None:
            data = hetero_graphs[idx]
            data.y = torch.from_numpy(targets[idx])
            data.sample_id = torch.tensor([idx], dtype=torch.long)
            data.sample_weight = torch.tensor([1.0], dtype=torch.float32)
            data.contrast_pair_id = torch.tensor([pair_index], dtype=torch.long)
            data.pair_role = torch.tensor([pair_role], dtype=torch.long)
        else:
            data = Data(
                x=torch.from_numpy(node_features[idx]),
                edge_index=edge_tensor,
                y=torch.from_numpy(targets[idx]),
                sample_id=torch.tensor([idx], dtype=torch.long),
                sample_weight=torch.tensor([1.0], dtype=torch.float32),
                contrast_pair_id=torch.tensor([pair_index], dtype=torch.long),
                pair_role=torch.tensor([pair_role], dtype=torch.long),
            )
        data_list.append(data)
    return data_list, rows, split


def make_loader(data_list: list[Data], indices: list[int], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader([data_list[i] for i in indices], batch_size=batch_size, shuffle=shuffle)


def make_pair_grouped_indices(data_list: list[Data], indices: list[int], seed: int) -> list[int]:
    pair_blocks: dict[int, list[int]] = {}
    singles: list[int] = []
    for idx in indices:
        pair_index = int(data_list[idx].contrast_pair_id.view(-1)[0])
        if pair_index >= 0:
            pair_blocks.setdefault(pair_index, []).append(idx)
        else:
            singles.append(idx)
    blocks = [sorted(block) for block in pair_blocks.values()]
    blocks.extend([idx] for idx in singles)
    rng = random.Random(seed)
    rng.shuffle(blocks)
    return [idx for block in blocks for idx in block]


def target_stats(data_list: list[Data], train_idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    train_targets = torch.stack([data_list[i].y for i in train_idx], dim=0).float()
    mean = train_targets.mean(dim=0)
    std = train_targets.std(dim=0).clamp_min(1e-6)
    return mean, std


def apply_focus_weights(
    data_list: list[Data],
    train_idx: list[int],
    target_names: list[str],
    focus_target: str,
    focus_quantile: float,
    focus_weight: float,
) -> dict:
    if not str(focus_target or "").strip() or float(focus_weight) <= 1.0:
        return {}
    if focus_target not in target_names:
        raise KeyError(f"--focus-target not in targets: {focus_target}")
    target_idx = target_names.index(focus_target)
    q = min(max(float(focus_quantile), 0.0), 1.0)
    train_values = np.asarray([float(data_list[i].y[target_idx]) for i in train_idx], dtype=np.float32)
    threshold = float(np.quantile(train_values, q))
    boosted = 0
    for data in data_list:
        value = float(data.y[target_idx])
        weight = float(focus_weight) if value >= threshold else 1.0
        data.sample_weight = torch.tensor([weight], dtype=torch.float32)
        if weight > 1.0:
            boosted += 1
    return {
        "focus_target": focus_target,
        "focus_quantile": q,
        "focus_threshold": threshold,
        "focus_weight": float(focus_weight),
        "boosted_samples": boosted,
        "total_samples": len(data_list),
    }


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return 0.0
    if float(np.ptp(y_true)) <= 1e-12 or float(np.ptp(y_pred)) <= 1e-12:
        return 0.0
    rt = np.argsort(np.argsort(y_true, kind="mergesort"), kind="mergesort").astype(np.float64)
    rp = np.argsort(np.argsort(y_pred, kind="mergesort"), kind="mergesort").astype(np.float64)
    corr = np.corrcoef(rt, rp)[0, 1]
    return 0.0 if np.isnan(corr) else float(corr)


def topk_overlap(y_true: np.ndarray, y_pred: np.ndarray, k: int, largest: bool) -> float:
    n = int(y_true.shape[0])
    if n == 0:
        return 0.0
    k = max(1, min(k, n))
    order_true = np.argsort(y_true)
    order_pred = np.argsort(y_pred)
    if largest:
        order_true = order_true[::-1]
        order_pred = order_pred[::-1]
    return float(len(set(order_true[:k].tolist()) & set(order_pred[:k].tolist()))) / float(k)


def pairwise_accuracy(y_true: np.ndarray, y_pred: np.ndarray, gap: float = 1e-8, max_pairs: int = 200_000) -> float:
    n = int(y_true.shape[0])
    if n < 2:
        return 0.0
    total_pairs = n * (n - 1) // 2
    if total_pairs > max_pairs:
        rng = np.random.default_rng(0)
        i = rng.integers(0, n, size=max_pairs)
        j = rng.integers(0, n, size=max_pairs)
        keep = i != j
        i = i[keep]
        j = j[keep]
    else:
        i, j = np.triu_indices(n, k=1)
    true_gap = y_true[i] - y_true[j]
    pred_gap = y_pred[i] - y_pred[j]
    valid = np.abs(true_gap) > gap
    if not np.any(valid):
        return 0.0
    true_gap = true_gap[valid]
    pred_gap = pred_gap[valid]
    return float(np.mean(np.sign(true_gap) == np.sign(pred_gap)))


def pairwise_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    target_indices: list[int],
    min_gap: float,
) -> torch.Tensor:
    losses = []
    for target_idx in target_indices:
        t = target[:, target_idx]
        p = pred[:, target_idx]
        t_gap = t[:, None] - t[None, :]
        p_gap = p[:, None] - p[None, :]
        mask = torch.triu(torch.abs(t_gap) > float(min_gap), diagonal=1)
        if torch.any(mask):
            sign = torch.sign(t_gap[mask])
            losses.append(F.softplus(-sign * p_gap[mask]).mean())
    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def contrast_pair_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    target_idx: int,
    pair_index: torch.Tensor,
    min_gap: float,
) -> torch.Tensor:
    if target_idx < 0:
        return pred.new_tensor(0.0)
    pair_index = pair_index.view(-1)
    valid_pair_ids = torch.unique(pair_index[pair_index >= 0])
    losses = []
    for pair_id in valid_pair_ids:
        sample_idx = torch.nonzero(pair_index == pair_id, as_tuple=False).view(-1)
        if sample_idx.numel() < 2:
            continue
        target_values = target[sample_idx, target_idx]
        hi = sample_idx[torch.argmax(target_values)]
        lo = sample_idx[torch.argmin(target_values)]
        if float(target[hi, target_idx] - target[lo, target_idx]) <= float(min_gap):
            continue
        losses.append(F.softplus(-(pred[hi, target_idx] - pred[lo, target_idx])))
    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    mean: torch.Tensor,
    std: torch.Tensor,
    target_weights: torch.Tensor,
    rank_target_indices: list[int],
    rank_loss_weight: float,
    rank_min_gap: float,
    contrast_pair_target_idx: int,
    contrast_pair_loss_weight: float,
    contrast_pair_min_gap: float,
    device: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    mean = mean.to(device)
    std = std.to(device)
    target_weights = target_weights.to(device)
    criterion = nn.SmoothL1Loss(reduction="none")
    total_loss = 0.0
    total_items = 0
    for batch in loader:
        batch = batch.to(device)
        target = (batch.y.view(-1, mean.numel()).float() - mean) / std
        pred = model(batch)
        regression = criterion(pred, target)
        item_loss = (regression * target_weights).sum(dim=1) / target_weights.sum().clamp_min(1e-6)
        sample_weight = getattr(batch, "sample_weight", None)
        if sample_weight is not None:
            sample_weight = sample_weight.view(-1).float().to(device)
            loss = (item_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
        else:
            loss = item_loss.mean()
        if rank_loss_weight > 0.0 and rank_target_indices:
            loss = loss + float(rank_loss_weight) * pairwise_rank_loss(pred, target, rank_target_indices, rank_min_gap)
        contrast_pair_id = getattr(batch, "contrast_pair_id", None)
        if contrast_pair_loss_weight > 0.0 and contrast_pair_id is not None:
            loss = loss + float(contrast_pair_loss_weight) * contrast_pair_rank_loss(
                pred,
                target,
                contrast_pair_target_idx,
                contrast_pair_id.to(device),
                contrast_pair_min_gap,
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        count = int(target.shape[0])
        total_loss += float(loss.item()) * count
        total_items += count
    return total_loss / max(total_items, 1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    mean: torch.Tensor,
    std: torch.Tensor,
    target_names: list[str],
    device: torch.device,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    mean_d = mean.to(device)
    std_d = std.to(device)
    pred_rows = []
    true_rows = []
    sample_ids = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch) * std_d + mean_d
            true = batch.y.view(-1, len(target_names)).float()
            pred_rows.append(pred.detach().cpu().numpy())
            true_rows.append(true.detach().cpu().numpy())
            sample_ids.extend(batch.sample_id.view(-1).detach().cpu().numpy().astype(int).tolist())
    y_true = np.concatenate(true_rows, axis=0) if true_rows else np.zeros((0, len(target_names)), dtype=np.float32)
    y_pred = np.concatenate(pred_rows, axis=0) if pred_rows else np.zeros_like(y_true)
    summary = {}
    spearmans = []
    high_overlaps = []
    for idx, name in enumerate(target_names):
        t = y_true[:, idx]
        p = y_pred[:, idx]
        mae = float(np.mean(np.abs(t - p))) if t.size else 0.0
        rmse = float(np.sqrt(np.mean(np.square(t - p)))) if t.size else 0.0
        spear = spearman_corr(t, p)
        low10 = topk_overlap(t, p, 10, largest=False)
        high10 = topk_overlap(t, p, 10, largest=True)
        summary[name] = {
            "mae": mae,
            "rmse": rmse,
            "spearman": spear,
            "pairwise_accuracy": pairwise_accuracy(t, p),
            "low_risk_top10_overlap": low10,
            "high_risk_top10_overlap": high10,
        }
        spearmans.append(spear)
        high_overlaps.append(high10)
    summary["macro"] = {
        "count": int(y_true.shape[0]),
        "mean_spearman": float(np.mean(spearmans)) if spearmans else 0.0,
        "mean_high_risk_top10_overlap": float(np.mean(high_overlaps)) if high_overlaps else 0.0,
    }
    return summary, y_true, y_pred, np.asarray(sample_ids, dtype=np.int64)


def select_metric(summary: dict, target_names: list[str], selection_targets: list[str]) -> float:
    names = [name for name in selection_targets if name in summary] or target_names
    spearmans = [float(summary[name].get("spearman", 0.0)) for name in names if name in summary]
    pairwise = [float(summary[name].get("pairwise_accuracy", 0.0)) for name in names if name in summary]
    low10 = [float(summary[name].get("low_risk_top10_overlap", 0.0)) for name in names if name in summary]
    high10 = [float(summary[name].get("high_risk_top10_overlap", 0.0)) for name in names if name in summary]
    return float(
        (np.mean(spearmans) if spearmans else 0.0)
        + 0.10 * (np.mean(pairwise) if pairwise else 0.0)
        + 0.15 * (np.mean(low10) if low10 else 0.0)
        + 0.15 * (np.mean(high10) if high10 else 0.0)
    )


def main() -> None:
    args = make_parser().parse_args()
    set_seed(args.seed)
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_names = parse_targets(args.targets) + parse_optional_targets(args.derived_targets)
    target_names = list(dict.fromkeys(target_names))
    selection_targets = parse_optional_targets(args.selection_targets) or target_names
    rank_target_names = parse_optional_targets(args.rank_targets)
    rank_target_indices = [target_names.index(name) for name in rank_target_names if name in target_names]
    contrast_pair_target_idx = -1
    if float(args.contrast_pair_loss_weight) > 0.0:
        if args.contrast_pair_target not in target_names:
            raise KeyError(f"--contrast-pair-target not in targets: {args.contrast_pair_target}")
        contrast_pair_target_idx = target_names.index(args.contrast_pair_target)
    target_weights = parse_target_weights(args.target_weights, target_names)
    device = resolve_device(args.device)
    thresholds = {
        "route_score": float(args.route_score_threshold),
        "bad_tail": float(args.bad_tail_threshold),
        "overflow_p99": float(args.overflow_p99_threshold),
        "overflow_max": float(args.overflow_max_threshold),
    }

    data_list, sample_rows, split = load_dataset(
        dataset_dir,
        target_names,
        args.split,
        thresholds=thresholds,
        quality_constraint_weight=float(args.quality_constraint_weight),
        graph_mode=args.graph_mode,
    )
    train_idx = split.get("train", [])
    val_idx = split.get("val", [])
    test_idx = split.get("test", [])
    if not train_idx or not val_idx or not test_idx:
        raise ValueError("Split must contain non-empty train/val/test partitions.")
    focus_config = apply_focus_weights(
        data_list,
        train_idx,
        target_names,
        args.focus_target,
        args.focus_quantile,
        args.focus_weight,
    )
    if focus_config:
        print(
            f"[focus] {focus_config['focus_target']} >= {focus_config['focus_threshold']:.6f} "
            f"weight={focus_config['focus_weight']} boosted={focus_config['boosted_samples']}",
            flush=True,
        )

    mean, std = target_stats(data_list, train_idx)
    train_order = (
        make_pair_grouped_indices(data_list, train_idx, args.seed)
        if args.keep_contrast_pairs_in_batch
        else train_idx
    )
    train_loader = make_loader(data_list, train_order, args.batch_size, not args.keep_contrast_pairs_in_batch)
    val_loader = make_loader(data_list, val_idx, args.batch_size, False)
    test_loader = make_loader(data_list, test_idx, args.batch_size, False)

    input_dim = 0 if args.graph_mode == "hetero" else int(data_list[0].x.shape[1])
    model = MultiTaskPlacementGNN(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout,
        target_count=len(target_names),
        graph_mode=args.graph_mode,
        hetero_layers=args.hetero_layers,
        hetero_structural_pools=args.hetero_structural_pools,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = deepcopy(model.state_dict())
    best_metric = -1.0e9
    best_epoch = 0
    history_rows = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            mean,
            std,
            target_weights,
            rank_target_indices,
            args.rank_loss_weight,
            args.rank_min_gap,
            contrast_pair_target_idx,
            args.contrast_pair_loss_weight,
            args.contrast_pair_min_gap,
            device,
            args.grad_clip,
        )
        val_summary, _, _, _ = evaluate(model, val_loader, mean, std, target_names, device)
        metric = select_metric(val_summary, target_names, selection_targets)
        if metric > best_metric:
            best_metric = metric
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mean_spearman": val_summary["macro"]["mean_spearman"],
            "val_mean_high_risk_top10": val_summary["macro"]["mean_high_risk_top10_overlap"],
        }
        history_rows.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"[epoch {epoch:03d}] train_loss={train_loss:.4f} "
                f"val_spearman={row['val_mean_spearman']:.4f} "
                f"val_high10={row['val_mean_high_risk_top10']:.4f}",
                flush=True,
            )

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / "best_model.pt")
    torch.save(model.encoder.state_dict(), out_dir / "best_encoder.pt")
    torch.save({"mean": mean, "std": std, "target_names": target_names}, out_dir / "target_normalization.pt")

    train_summary, _, _, _ = evaluate(model, train_loader, mean, std, target_names, device)
    val_summary, _, _, _ = evaluate(model, val_loader, mean, std, target_names, device)
    test_summary, test_true, test_pred, test_ids = evaluate(model, test_loader, mean, std, target_names, device)

    with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_mean_spearman", "val_mean_high_risk_top10"])
        writer.writeheader()
        writer.writerows(history_rows)

    prediction_fields = ["sample_id", "layout_id", "group_id", "source_type"]
    for name in target_names:
        prediction_fields.extend([f"{name}_true", f"{name}_pred"])
    with (out_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=prediction_fields)
        writer.writeheader()
        for local_idx, sample_id in enumerate(test_ids.tolist()):
            sample = sample_rows[sample_id]
            row = {
                "sample_id": sample_id,
                "layout_id": sample.get("layout_id", ""),
                "group_id": sample.get("group_id", ""),
                "source_type": sample.get("source_type", ""),
            }
            for target_idx, name in enumerate(target_names):
                row[f"{name}_true"] = f"{float(test_true[local_idx, target_idx]):.6f}"
                row[f"{name}_pred"] = f"{float(test_pred[local_idx, target_idx]):.6f}"
            writer.writerow(row)

    summary = {
        "schema_version": "placement_quality_multitask_gnn_v1",
        "created_at": utc_now(),
        "dataset_dir": str(dataset_dir),
        "split_key": args.split,
        "graph_mode": args.graph_mode,
        "targets": target_names,
        "derived_targets": [name for name in target_names if name in DERIVED_TARGETS],
        "selection_targets": selection_targets,
        "rank_targets": rank_target_names,
        "target_mean": {name: float(mean[i]) for i, name in enumerate(target_names)},
        "target_std": {name: float(std[i]) for i, name in enumerate(target_names)},
        "target_weights": {name: float(target_weights[i]) for i, name in enumerate(target_names)},
        "constraint_thresholds": thresholds,
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric),
        "device": str(device),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "hidden_dim": args.hidden_dim,
            "heads": args.heads,
            "dropout": args.dropout,
            "hetero_layers": args.hetero_layers,
            "hetero_structural_pools": bool(args.hetero_structural_pools),
            "grad_clip": args.grad_clip,
            "rank_loss_weight": args.rank_loss_weight,
            "rank_min_gap": args.rank_min_gap,
            "contrast_pair_loss_weight": args.contrast_pair_loss_weight,
            "contrast_pair_target": args.contrast_pair_target,
            "contrast_pair_min_gap": args.contrast_pair_min_gap,
            "keep_contrast_pairs_in_batch": bool(args.keep_contrast_pairs_in_batch),
            "focus": focus_config,
            "quality_constraint_weight": args.quality_constraint_weight,
            "seed": args.seed,
        },
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "metrics": {"train": train_summary, "val": val_summary, "test": test_summary},
        "exported_encoder": str(out_dir / "best_encoder.pt"),
    }
    write_json(out_dir / "summary.json", summary)
    print(f"Wrote multi-task placement prior to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
