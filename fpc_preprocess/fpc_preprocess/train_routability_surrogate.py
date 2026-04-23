"""
Train a grouped-split GNN baseline for FlexChip routability prediction.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch import nn

from stress_pipeline_common import utc_now, write_json


try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise ImportError(
        "torch_geometric is required for train_routability_surrogate.py. "
        "Please install torch-geometric in the active environment."
    ) from exc


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Train a grouped-split routability GNN baseline.")
    p.add_argument(
        "--dataset-dir",
        default=str(PIPELINE_ROOT / "routability_dataset_v1"),
        help="Dataset directory from build_routability_dataset.py.",
    )
    p.add_argument("--split", default="split_layout_grouped_seed42", help="Split key from splits.json.")
    p.add_argument("--epochs", type=int, default=80, help="Training epochs.")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    p.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension.")
    p.add_argument("--heads", type=int, default=4, help="Attention heads for the first two layers.")
    p.add_argument("--dropout", type=float, default=0.15, help="Dropout.")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping value.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--device", default="cuda", help="Torch device label.")
    p.add_argument(
        "--init-model",
        default="",
        help="Optional path to a compatible best_model.pt checkpoint used to initialize training.",
    )
    p.add_argument(
        "--out-dir",
        default=str(PIPELINE_ROOT / "models" / "routability_surrogate_v1"),
        help="Output directory.",
    )
    return p


class RouteGNNRegressor(nn.Module):
    """Compact graph regressor for layout-level routability scores."""

    def __init__(self, input_dim: int, hidden_dim: int, heads: int, dropout: float):
        super().__init__()
        self.dropout = float(dropout)
        self.gat1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout)
        self.gat3 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        x = self.gat1(x, edge_index)
        x = torch.relu(x)
        x = torch.dropout(x, self.dropout, self.training)
        x = self.gat2(x, edge_index)
        x = torch.relu(x)
        x = torch.dropout(x, self.dropout, self.training)
        x = self.gat3(x, edge_index)
        x = torch.relu(x)
        pooled = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch)], dim=1)
        return self.head(pooled).squeeze(-1)


def set_seed(seed: int) -> None:
    """Set deterministic seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_label: str) -> torch.device:
    """Resolve a torch device, falling back to CPU if CUDA is unavailable."""
    if device_label.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_label)


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rank correlation without scipy."""
    if y_true.size < 2:
        return 0.0
    if float(np.max(y_true) - np.min(y_true)) <= 1e-12:
        return 0.0
    if float(np.max(y_pred) - np.min(y_pred)) <= 1e-12:
        return 0.0
    rank_true = np.argsort(np.argsort(y_true, kind="mergesort"), kind="mergesort").astype(np.float64)
    rank_pred = np.argsort(np.argsort(y_pred, kind="mergesort"), kind="mergesort").astype(np.float64)
    corr = np.corrcoef(rank_true, rank_pred)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(corr)


def pairwise_accuracy(y_true: np.ndarray, y_pred: np.ndarray, gap: float = 1e-4) -> float:
    """Compute layout-pair ordering accuracy."""
    n = y_true.shape[0]
    if n < 2:
        return 0.0
    correct = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            true_gap = float(y_true[i] - y_true[j])
            if abs(true_gap) <= gap:
                continue
            pred_gap = float(y_pred[i] - y_pred[j])
            total += 1
            if (true_gap < 0 and pred_gap < 0) or (true_gap > 0 and pred_gap > 0):
                correct += 1
    if total == 0:
        return 0.0
    return float(correct) / float(total)


def low_risk_topk_overlap(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """Overlap between lowest-score true and predicted layouts."""
    n = y_true.shape[0]
    if n == 0:
        return 0.0
    k = max(1, min(k, n))
    true_ids = set(np.argsort(y_true)[:k].tolist())
    pred_ids = set(np.argsort(y_pred)[:k].tolist())
    return float(len(true_ids & pred_ids)) / float(k)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute RMSE."""
    if y_true.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def load_dataset(dataset_dir: Path) -> tuple[list[Data], list[dict], dict]:
    """Load arrays and convert them into PyG Data objects."""
    node_features = np.load(dataset_dir / "node_features.npy").astype(np.float32)
    edge_index = np.load(dataset_dir / "edge_index.npy").astype(np.int64)
    targets = np.load(dataset_dir / "targets.npy").astype(np.float32).reshape(-1)

    sample_rows: list[dict] = []
    with (dataset_dir / "sample_index.csv").open("r", encoding="utf-8", newline="") as f:
        sample_rows = list(csv.DictReader(f))

    data_list: list[Data] = []
    edge_index_tensor = torch.from_numpy(edge_index)
    for idx in range(node_features.shape[0]):
        data_list.append(
            Data(
                x=torch.from_numpy(node_features[idx]),
                edge_index=edge_index_tensor,
                y=torch.tensor([targets[idx]], dtype=torch.float32),
                sample_id=torch.tensor([idx], dtype=torch.long),
            )
        )

    import json

    with (dataset_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)
    return data_list, sample_rows, splits


def make_loader(data_list: list[Data], indices: list[int], batch_size: int, shuffle: bool) -> DataLoader:
    """Construct a PyG DataLoader from selected indices."""
    subset = [data_list[i] for i in indices]
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
) -> float:
    """Train one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    total_items = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch)
        target = batch.y.view(-1)
        loss = criterion(pred, target)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        count = int(target.numel())
        total_loss += float(loss.item()) * count
        total_items += count
    return total_loss / max(total_items, 1)


def evaluate_split(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate one split and return metrics plus arrays."""
    model.eval()
    preds: list[float] = []
    targets: list[float] = []
    sample_ids: list[int] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            preds.extend(pred.detach().cpu().numpy().tolist())
            targets.extend(batch.y.view(-1).detach().cpu().numpy().tolist())
            sample_ids.extend(batch.sample_id.view(-1).detach().cpu().numpy().astype(int).tolist())

    y_true = np.asarray(targets, dtype=np.float32)
    y_pred = np.asarray(preds, dtype=np.float32)
    split_summary = {
        "count": int(y_true.shape[0]),
        "mae": float(np.mean(np.abs(y_true - y_pred))) if y_true.size else 0.0,
        "rmse": rmse(y_true, y_pred),
        "spearman": spearman_corr(y_true, y_pred),
        "pairwise_accuracy": pairwise_accuracy(y_true, y_pred),
        "low_risk_top10_overlap": low_risk_topk_overlap(y_true, y_pred, 10),
        "low_risk_top20_overlap": low_risk_topk_overlap(y_true, y_pred, 20),
    }
    return split_summary, y_true, y_pred, np.asarray(sample_ids, dtype=np.int64)


def main() -> None:
    args = make_parser().parse_args()
    set_seed(args.seed)
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    data_list, sample_rows, splits = load_dataset(dataset_dir)
    split = splits.get(args.split)
    if not split:
        raise KeyError(f"Split key not found in splits.json: {args.split}")

    train_idx = split.get("train", [])
    val_idx = split.get("val", [])
    test_idx = split.get("test", [])
    if not train_idx or not val_idx or not test_idx:
        raise ValueError("Requested split must contain non-empty train/val/test partitions.")

    train_loader = make_loader(data_list, train_idx, args.batch_size, shuffle=True)
    val_loader = make_loader(data_list, val_idx, args.batch_size, shuffle=False)
    test_loader = make_loader(data_list, test_idx, args.batch_size, shuffle=False)

    input_dim = int(data_list[0].x.shape[1])
    model = RouteGNNRegressor(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    if args.init_model:
        init_path = Path(args.init_model)
        state = torch.load(init_path, map_location=device)
        model.load_state_dict(state, strict=True)
        print(f"Loaded init model: {init_path}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.SmoothL1Loss()

    history_rows: list[dict] = []
    best_state = deepcopy(model.state_dict())
    best_metric = -1.0e9
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip=args.grad_clip,
        )
        train_summary, _, _, _ = evaluate_split(model, train_loader, device)
        val_summary, _, _, _ = evaluate_split(model, val_loader, device)

        metric = float(val_summary["spearman"] + 0.5 * val_summary["low_risk_top10_overlap"])
        if metric > best_metric:
            best_metric = metric
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_mae": train_summary["mae"],
                "train_spearman": train_summary["spearman"],
                "val_mae": val_summary["mae"],
                "val_rmse": val_summary["rmse"],
                "val_spearman": val_summary["spearman"],
                "val_pairwise_accuracy": val_summary["pairwise_accuracy"],
                "val_low_risk_top10_overlap": val_summary["low_risk_top10_overlap"],
            }
        )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"[epoch {epoch:03d}] "
                f"train_loss={train_loss:.4f} "
                f"val_spearman={val_summary['spearman']:.4f} "
                f"val_top10={val_summary['low_risk_top10_overlap']:.4f}"
            )

    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best_model.pt")

    train_summary, train_true, train_pred, train_ids = evaluate_split(model, train_loader, device)
    val_summary, val_true, val_pred, val_ids = evaluate_split(model, val_loader, device)
    test_summary, test_true, test_pred, test_ids = evaluate_split(model, test_loader, device)

    prediction_rows: list[dict] = []
    split_payloads = [
        ("train", train_ids, train_true, train_pred),
        ("val", val_ids, val_true, val_pred),
        ("test", test_ids, test_true, test_pred),
    ]
    for split_name, sample_ids, y_true, y_pred in split_payloads:
        for local_idx, sample_id in enumerate(sample_ids.tolist()):
            row = sample_rows[sample_id] if sample_id < len(sample_rows) else {}
            prediction_rows.append(
                {
                    "split": split_name,
                    "sample_id": sample_id,
                    "layout_id": row.get("layout_id", ""),
                    "group_id": row.get("group_id", ""),
                    "source_type": row.get("source_type", ""),
                    "route_score_true": f"{float(y_true[local_idx]):.6f}",
                    "route_score_pred": f"{float(y_pred[local_idx]):.6f}",
                    "layout_hpwl_mm": row.get("layout_hpwl_mm", ""),
                }
            )

    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "sample_id",
                "layout_id",
                "group_id",
                "source_type",
                "route_score_true",
                "route_score_pred",
                "layout_hpwl_mm",
            ],
        )
        writer.writeheader()
        for row in prediction_rows:
            writer.writerow(row)

    with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_mae",
                "train_spearman",
                "val_mae",
                "val_rmse",
                "val_spearman",
                "val_pairwise_accuracy",
                "val_low_risk_top10_overlap",
            ],
        )
        writer.writeheader()
        for row in history_rows:
            writer.writerow(row)

    summary = {
        "schema_version": "routability_surrogate_train_v1",
        "created_at": utc_now(),
        "dataset_dir": str(dataset_dir),
        "split_key": args.split,
        "best_epoch": int(best_epoch),
        "best_selection_metric": float(best_metric),
        "device": str(device),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "hidden_dim": args.hidden_dim,
            "heads": args.heads,
            "dropout": args.dropout,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
        },
        "init_model": args.init_model,
        "split_sizes": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "metrics": {
            "train": train_summary,
            "val": val_summary,
            "test": test_summary,
        },
    }
    write_json(out_dir / "summary.json", summary)
    print(f"Wrote routability model artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
