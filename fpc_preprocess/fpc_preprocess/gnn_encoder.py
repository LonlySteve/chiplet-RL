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
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool, BatchNorm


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
