"""Models.

* :class:`MLP`          unconstrained ReLU MLP (logit output). Certifiable by MILP.
* :class:`MonotoneMLP`  monotone *by construction* in the constrained features for ANY
  parameter values (constrained-monotone network in the style of Runje &
  Shankaranarayana, ICML 2023). Because the constraint is a reparameterisation
  (|W|), FedAvg of any set of client models is again monotone; this is the
  architecture-based baseline whose FL compatibility the old paper denied.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    certified_by_construction = False

    def __init__(self, in_dim: int, hidden: Sequence[int] = (64, 64)):
        super().__init__()
        dims = [in_dim, *hidden, 1]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin in self.linears[:-1]:
            x = F.relu(lin(x))
        return self.linears[-1](x).squeeze(-1)


def _mixed_activation(z: torch.Tensor) -> torch.Tensor:
    """Split units into convex (ReLU), concave (-ReLU(-z)) and saturating (hardtanh) thirds.

    All three are non-decreasing, so monotonicity is preserved, while the mix lets a
    non-negative-weight network represent non-convex monotone functions.
    """
    k = z.shape[-1]
    a, b = k // 3, 2 * k // 3
    return torch.cat([F.relu(z[..., :a]), -F.relu(-z[..., a:b]), F.hardtanh(z[..., b:])], dim=-1)


class MonotoneMLP(nn.Module):
    certified_by_construction = True

    def __init__(self, in_dim: int, hidden: Sequence[int], mono_rules: List[Tuple[int, int]]):
        super().__init__()
        dims = [in_dim, *hidden, 1]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        mono_idx = torch.tensor([i for i, _ in mono_rules], dtype=torch.long)
        signs = torch.tensor([float(s) for _, s in mono_rules])
        self.register_buffer("mono_idx", mono_idx)
        self.register_buffer("mono_sign", signs)

    def _first_weight(self) -> torch.Tensor:
        w = self.linears[0].weight
        if self.mono_idx.numel() == 0:
            return w
        w = w.clone()
        w[:, self.mono_idx] = w[:, self.mono_idx].abs() * self.mono_sign
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.linear(x, self._first_weight(), self.linears[0].bias)
        h = _mixed_activation(z)
        for lin in self.linears[1:-1]:
            h = _mixed_activation(F.linear(h, lin.weight.abs(), lin.bias))
        out = F.linear(h, self.linears[-1].weight.abs(), self.linears[-1].bias)
        return out.squeeze(-1)


def build_model(kind: str, in_dim: int, hidden: Sequence[int], mono_rules) -> nn.Module:
    if kind == "mlp":
        return MLP(in_dim, hidden)
    if kind == "monotone_mlp":
        return MonotoneMLP(in_dim, hidden, mono_rules)
    raise ValueError(f"unknown model {kind!r}")
