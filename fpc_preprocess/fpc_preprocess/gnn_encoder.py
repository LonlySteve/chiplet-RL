#!/usr/bin/env python3
"""
gnn_encoder.py - Graph Attention Network (GAT) Encoder for placement quality prediction.

Architecture:
- GAT layers with multi-head attention
- Global mean pooling for graph-level embedding
- MLP head for HPWL prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,
    HeteroConv,
    SAGEConv,
    Linear as PygLinear,
    global_max_pool,
    global_mean_pool,
    BatchNorm,
)


class GNNEncoder(nn.Module):
    """
    Graph Attention Network Encoder for placement quality prediction.

    Input: Node features [num_nodes, 6] (pos_x, pos_y, width, height, is_ic, is_passive)
    Output: Predicted HPWL score [1] (normalized to [0, 1])
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        embedding_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()

        # First GAT layer: input_dim -> hidden_dim * num_heads
        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=dropout)
        self.bn1 = BatchNorm(hidden_dim * num_heads)

        # Second GAT layer: hidden_dim * num_heads -> hidden_dim * num_heads
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=dropout)
        self.bn2 = BatchNorm(hidden_dim * num_heads)

        # Third GAT layer: hidden_dim * num_heads -> embedding_dim
        self.gat3 = GATConv(hidden_dim * num_heads, embedding_dim, heads=1, dropout=dropout)

        # MLP head for prediction
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self.embedding_dim = embedding_dim

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor,
               batch: torch.Tensor = None) -> torch.Tensor:
        """
        Encode graph to embedding vector.

        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            batch: Batch assignment [num_nodes] (optional, for batched graphs)

        Returns:
            Graph-level embedding [batch_size, embedding_dim]
        """
        # GAT layers
        x = self.gat1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.gat2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.gat3(x, edge_index)
        x = F.relu(x)

        # Global pooling
        if batch is None:
            # Single graph: all nodes belong to same graph
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        embedding = global_mean_pool(x, batch)

        return embedding

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                batch: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass: predict HPWL score.

        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            batch: Batch assignment [num_nodes] (optional)

        Returns:
            Predicted HPWL score [batch_size, 1]
        """
        embedding = self.encode(x, edge_index, batch)
        prediction = self.mlp(embedding)
        return prediction


class RouteAwareGNNEncoder(nn.Module):
    """
    Route-aware GAT encoder compatible with the v2 routability surrogate backbone.

    Input: Node features [num_nodes, 14]
    Output: Graph embedding [batch_size, 128] via mean+max pooling.
    """

    def __init__(
        self,
        input_dim: int = 14,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = int(hidden_dim) * 2

        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=dropout)
        self.gat3 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, dropout=dropout)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.gat2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.gat3(x, edge_index)
        x = F.relu(x)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        pooled = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return pooled

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        return self.encode(x, edge_index, batch)


class PhysicalHeteroGNNEncoder(nn.Module):
    """Component-pad-net-region hetero encoder for routing-physics priors."""

    NODE_TYPES = ("component", "pad", "net", "region", "keepout")
    EDGE_TYPES = (
        ("component", "has_pad", "pad"),
        ("pad", "rev_has_pad", "component"),
        ("pad", "belongs_to", "net"),
        ("net", "rev_belongs_to", "pad"),
        ("pad", "located_in", "region"),
        ("region", "rev_located_in", "pad"),
        ("component", "occupies", "region"),
        ("region", "rev_occupies", "component"),
        ("net", "projects_to", "region"),
        ("region", "rev_projects_to", "net"),
        ("region", "adjacent", "region"),
        ("keepout", "blocks", "region"),
        ("region", "rev_blocks", "keepout"),
    )

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        pool_node_types: tuple[str, ...] = ("component", "pad", "net", "region", "keepout"),
        include_structural_pools: bool = False,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.pool_node_types = tuple(pool_node_types)
        self.include_structural_pools = bool(include_structural_pools)
        self.layout_embedding_dim = int(hidden_dim) * 2 * len(self.pool_node_types)
        self.component_embedding_dim = int(hidden_dim) * 2
        self.region_risk_embedding_dim = int(hidden_dim) * 2
        self.embedding_dim = self.layout_embedding_dim
        if self.include_structural_pools:
            self.embedding_dim += self.component_embedding_dim + self.region_risk_embedding_dim

        self.proj = nn.ModuleDict({
            node_type: PygLinear(-1, hidden_dim)
            for node_type in self.NODE_TYPES
        })
        self.convs = nn.ModuleList()
        for _ in range(max(int(num_layers), 1)):
            self.convs.append(
                HeteroConv(
                    {
                        edge_type: SAGEConv((-1, -1), hidden_dim)
                        for edge_type in self.EDGE_TYPES
                    },
                    aggr="sum",
                )
            )

    def _pool_type(self, x: torch.Tensor, batch: torch.Tensor | None) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_zeros((1, self.hidden_dim * 2))
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)

    def _weighted_pool_type(
        self,
        x: torch.Tensor,
        batch: torch.Tensor | None,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_zeros((1, self.hidden_dim * 2))
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        weights = weights.to(device=x.device, dtype=x.dtype).view(-1, 1).clamp_min(0.0)
        batch_size = int(batch.max().item()) + 1 if batch.numel() else 1
        weighted_sum = x.new_zeros((batch_size, x.size(1)))
        weight_sum = x.new_zeros((batch_size, 1))
        weighted_sum.index_add_(0, batch, x * weights)
        weight_sum.index_add_(0, batch, weights)
        weighted_mean = weighted_sum / weight_sum.clamp_min(1e-6)
        weighted_max = global_max_pool(x * weights, batch)
        if weighted_max.shape[0] < batch_size:
            pad = x.new_zeros((batch_size - weighted_max.shape[0], weighted_max.shape[1]))
            weighted_max = torch.cat([weighted_max, pad], dim=0)
        return torch.cat([weighted_mean, weighted_max], dim=1)

    def _component_active_weights(self, raw_component_x: torch.Tensor) -> torch.Tensor:
        if raw_component_x.numel() == 0:
            return raw_component_x.new_zeros((0,))
        return (raw_component_x[:, :2].abs().sum(dim=1) > 1e-8).to(raw_component_x.dtype)

    def _region_risk_weights(self, raw_region_x: torch.Tensor) -> torch.Tensor:
        if raw_region_x.numel() == 0:
            return raw_region_x.new_zeros((0,))
        keepout = raw_region_x[:, 3] if raw_region_x.shape[1] > 3 else raw_region_x.new_zeros(raw_region_x.shape[0])
        density = raw_region_x[:, 4] if raw_region_x.shape[1] > 4 else raw_region_x.new_zeros(raw_region_x.shape[0])
        capacity = raw_region_x[:, 5] if raw_region_x.shape[1] > 5 else raw_region_x.new_ones(raw_region_x.shape[0])
        demand = raw_region_x[:, 6] if raw_region_x.shape[1] > 6 else raw_region_x.new_zeros(raw_region_x.shape[0])
        overflow = raw_region_x[:, 7] if raw_region_x.shape[1] > 7 else raw_region_x.new_zeros(raw_region_x.shape[0])
        overflow_max = raw_region_x[:, 8] if raw_region_x.shape[1] > 8 else overflow
        pressure = torch.clamp(demand - capacity, min=0.0)
        return torch.clamp(overflow + overflow_max + 0.25 * pressure + 0.10 * density + 0.10 * keepout, min=0.0)

    @staticmethod
    def _normalize_embedding(x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        return F.layer_norm(x, (x.shape[1],))

    def encode_dict(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        batch_dict: dict[str, torch.Tensor] | None = None,
        return_parts: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Encode pre-built hetero graph dictionaries without constructing HeteroData."""
        batch_dict = batch_dict or {}
        raw_x_dict = {
            node_type: x.float()
            for node_type, x in x_dict.items()
            if node_type in self.NODE_TYPES
        }
        x_dict = {
            node_type: F.relu(self.proj[node_type](x.float()))
            for node_type, x in x_dict.items()
            if node_type in self.NODE_TYPES
        }
        edge_index_dict = {
            edge_type: edge_index
            for edge_type, edge_index in edge_index_dict.items()
            if edge_type in self.EDGE_TYPES and edge_index.numel() > 0
        }
        for conv in self.convs:
            if not edge_index_dict:
                break
            updates = conv(x_dict, edge_index_dict)
            next_x = dict(x_dict)
            for node_type, x in updates.items():
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
                next_x[node_type] = x
            x_dict = next_x

        pooled = []
        batch_size = None
        for node_type in self.pool_node_types:
            if node_type not in x_dict:
                continue
            pooled_part = self._pool_type(x_dict[node_type], batch_dict.get(node_type))
            if batch_size is None:
                batch_size = pooled_part.shape[0]
            pooled.append(pooled_part)
        if not pooled:
            raise ValueError("PhysicalHeteroGNNEncoder received no known node types.")

        if batch_size is None:
            batch_size = pooled[0].shape[0]
        normalized = []
        for part in pooled:
            if part.shape[0] == batch_size:
                normalized.append(part)
            elif part.shape[0] == 1:
                normalized.append(part.expand(batch_size, -1))
            else:
                raise ValueError("Inconsistent hetero batch sizes across node types.")
        layout_embedding = torch.cat(normalized, dim=1)

        component_embedding = layout_embedding.new_zeros((batch_size, self.component_embedding_dim))
        region_risk_embedding = layout_embedding.new_zeros((batch_size, self.region_risk_embedding_dim))
        if self.include_structural_pools or return_parts:
            if "component" in x_dict:
                component_weights = self._component_active_weights(raw_x_dict["component"])
                component_embedding = self._weighted_pool_type(
                    x_dict["component"],
                    batch_dict.get("component"),
                    component_weights,
                )
            if "region" in x_dict:
                region_weights = self._region_risk_weights(raw_x_dict["region"])
                region_risk_embedding = self._weighted_pool_type(
                    x_dict["region"],
                    batch_dict.get("region"),
                    region_weights,
                )

        if self.include_structural_pools:
            layout_embedding = self._normalize_embedding(layout_embedding)
            component_embedding = self._normalize_embedding(component_embedding)
            region_risk_embedding = self._normalize_embedding(region_risk_embedding)
            embedding = torch.cat([layout_embedding, component_embedding, region_risk_embedding], dim=1)
        else:
            embedding = layout_embedding
        if return_parts:
            return {
                "embedding": embedding,
                "layout_embedding": layout_embedding,
                "component_embedding": component_embedding,
                "region_risk_embedding": region_risk_embedding,
            }
        return embedding

    def encode(self, data) -> torch.Tensor:
        x_dict = {}
        for node_type in self.NODE_TYPES:
            if node_type not in data.node_types:
                continue
            x = data[node_type].x.float()
            x_dict[node_type] = x

        edge_index_dict = {
            edge_type: edge_index
            for edge_type, edge_index in data.edge_index_dict.items()
            if edge_type in self.EDGE_TYPES and edge_index.numel() > 0
        }
        batch_dict = {
            node_type: getattr(data[node_type], "batch", None)
            for node_type in x_dict
        }
        return self.encode_dict(x_dict, edge_index_dict, batch_dict)

    def forward(self, data) -> torch.Tensor:
        return self.encode(data)


class GNNEncoderWrapper(nn.Module):
    """
    Wrapper for handling PyG Data objects directly.
    """

    def __init__(self, encoder: GNNEncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, data) -> torch.Tensor:
        """Forward pass for PyG Data object."""
        return self.encoder(data.x, data.edge_index, data.batch if hasattr(data, 'batch') else None)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_encoder():
    """Test the encoder with dummy data."""
    # Create dummy data
    num_nodes = 112
    num_edges = 3428
    input_dim = 6

    x = torch.randn(num_nodes, input_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))

    # Create model
    model = GNNEncoder(input_dim=6, hidden_dim=64, embedding_dim=128, num_heads=4)

    print(f"Model parameters: {count_parameters(model):,}")

    # Test encode
    embedding = model.encode(x, edge_index)
    print(f"Embedding shape: {embedding.shape}")

    # Test forward
    prediction = model(x, edge_index)
    print(f"Prediction shape: {prediction.shape}")
    print(f"Prediction value: {prediction.item():.4f}")

    return model


if __name__ == '__main__':
    test_encoder()
