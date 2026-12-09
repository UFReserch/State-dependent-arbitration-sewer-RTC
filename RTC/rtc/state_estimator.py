from __future__ import annotations

import torch

from torch import nn


def _safe_std(value: torch.Tensor) -> torch.Tensor:
    return value.clamp_min(1e-6)


def _inverse_degree(
    edge_index: torch.Tensor, node_count: int, *, dtype: torch.dtype
) -> torch.Tensor:
    dst = edge_index[1]
    degree = torch.zeros(node_count, device=edge_index.device, dtype=dtype)
    degree = degree.index_add(0, dst, torch.ones_like(dst, dtype=dtype))
    return degree.clamp_min(1.0).reciprocal()


class GraphMessageBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        inverse_degree: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_index = edge_index.long()
        src, dst = edge_index
        msg = self.message(torch.cat([x[:, src], x[:, dst]], dim=-1))
        # AMP can produce half-precision messages while the node activation remains float32.
        # Accumulate in the activation dtype so index_add receives matching tensors and the
        # graph reduction retains float32 numerical stability.
        agg = torch.zeros_like(x).index_add(1, dst, msg.to(dtype=x.dtype))
        inv = inverse_degree
        if inv is None:
            inv = _inverse_degree(edge_index, x.shape[1], dtype=x.dtype)
        else:
            inv = inv.to(device=x.device, dtype=x.dtype)
        agg = agg * inv.view(1, -1, 1)
        delta = self.update(torch.cat([x, agg], dim=-1))
        return self.norm(x + delta)


class SparseStateEstimator(nn.Module):
    """Step1 with physical-SI external interface and checkpointed internal normalization."""

    def __init__(
        self,
        observed_dim: int,
        static_dim: int,
        state_dim: int,
        hidden_dim: int = 128,
        graph_layers: int = 3,
        context_dim: int = 0,
        **runtime_metadata,
    ):
        super().__init__()
        self.context_dim = int(context_dim)
        self.runtime_metadata = dict(runtime_metadata)
        self.temporal = nn.GRU(
            observed_dim * 2 + static_dim + self.context_dim,
            hidden_dim,
            batch_first=True,
        )
        self.graph = nn.ModuleList(GraphMessageBlock(hidden_dim) for _ in range(graph_layers))
        self.head = nn.Linear(hidden_dim, state_dim)
        self.register_buffer("observed_mean", torch.zeros(observed_dim))
        self.register_buffer("observed_std", torch.ones(observed_dim))
        self.register_buffer("static_mean", torch.zeros(static_dim))
        self.register_buffer("static_std", torch.ones(static_dim))
        self.register_buffer("context_mean", torch.zeros(self.context_dim))
        self.register_buffer("context_std", torch.ones(self.context_dim))
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))

    @torch.no_grad()
    def set_normalization(
        self,
        *,
        observed_mean: torch.Tensor,
        observed_std: torch.Tensor,
        static_mean: torch.Tensor,
        static_std: torch.Tensor,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        context_mean: torch.Tensor | None = None,
        context_std: torch.Tensor | None = None,
    ) -> None:
        self.observed_mean.copy_(observed_mean.reshape_as(self.observed_mean))
        self.observed_std.copy_(_safe_std(observed_std.reshape_as(self.observed_std)))
        self.static_mean.copy_(static_mean.reshape_as(self.static_mean))
        self.static_std.copy_(_safe_std(static_std.reshape_as(self.static_std)))
        self.state_mean.copy_(state_mean.reshape_as(self.state_mean))
        self.state_std.copy_(_safe_std(state_std.reshape_as(self.state_std)))
        if self.context_dim:
            if context_mean is None or context_std is None:
                raise ValueError("context normalization is required")
            self.context_mean.copy_(context_mean.reshape_as(self.context_mean))
            self.context_std.copy_(_safe_std(context_std.reshape_as(self.context_std)))

    def forward(
        self,
        observed_history: torch.Tensor,
        observation_mask: torch.Tensor,
        static_node_features: torch.Tensor,
        edge_index: torch.Tensor,
        context_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if observed_history.shape != observation_mask.shape:
            raise ValueError("observed_history and observation_mask must have identical shape")
        b, t, n, _ = observed_history.shape
        observed_norm = (observed_history - self.observed_mean) / self.observed_std
        if static_node_features.dim() == 2:
            static_node_features = static_node_features.unsqueeze(0).expand(b, -1, -1)
        static_norm = (static_node_features - self.static_mean) / self.static_std
        static = static_norm[:, None].expand(-1, t, -1, -1)
        parts = [observed_norm * observation_mask, observation_mask, static]
        if self.context_dim:
            if context_history is None:
                raise ValueError("context_history is required when context_dim > 0")
            context_norm = (context_history - self.context_mean) / self.context_std
            if context_norm.dim() == 3:
                context = context_norm[:, :, None, :].expand(-1, -1, n, -1)
            elif context_norm.dim() == 4:
                if context_norm.shape[2] != n:
                    raise ValueError("node-local context has wrong node count")
                context = context_norm
            else:
                raise ValueError("context_history must be rank 3 or 4")
            parts.append(context)
        elif context_history is not None:
            raise ValueError("context_history supplied to context-free model")
        temporal_input = torch.cat(parts, dim=-1)
        node_sequences = temporal_input.permute(0, 2, 1, 3).reshape(b * n, t, -1)
        _, hidden = self.temporal(node_sequences)
        x = hidden[-1].reshape(b, n, -1)
        edge_index = edge_index.long()
        inv_degree = _inverse_degree(edge_index, n, dtype=x.dtype)
        for block in self.graph:
            x = block(x, edge_index, inv_degree)
        return self.head(x) * self.state_std + self.state_mean
