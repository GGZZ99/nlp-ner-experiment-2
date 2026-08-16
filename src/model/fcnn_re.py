"""全连接网络：关系实例特征向量 -> 三类关系."""

from __future__ import annotations

import torch
import torch.nn as nn


class FCNN_RE(nn.Module):
    """
    输入: 实体对及上下文拼接向量 [batch, 5 * emb_dim]
    输出: 三类关系 logits [batch, num_labels]
    """

    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        hidden_units: int = 600,
        num_hidden_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers 至少为 1")

        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_units))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_units
        layers.append(nn.Linear(in_dim, num_labels))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
