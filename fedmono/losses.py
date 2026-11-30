"""Monotonicity penalties.

* :func:`pairwise_loss`   the random-pair hinge baseline, kept only as an ablation. It compares
  random pairs that differ in *all* features, so it penalises lack of marginal rank
  correlation, not violations of monotonicity.
* :func:`grad_penalty`    pointwise penalty on the signed partial derivative
  relu(margin - s_m * df/dx_m)^2 (cf. Gupta et al. 2019; Monteiro et al., UAI 2022).
  It can be evaluated on data points, mixup points, box samples or counterexamples.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

Rules = List[Tuple[int, int]]

# One tolerance for "violation" everywhere (metrics AND certificates): s_m * df/dx_m < -MONO_TOL.
# 1e-4 is above MILP solver feasibility tolerances and negligible for logits of O(1).
MONO_TOL = 1e-4


def pairwise_loss(logits: torch.Tensor, X: torch.Tensor, rules: Rules, max_pairs: int = 1024) -> torch.Tensor:
    if not rules or X.shape[0] < 2:
        return logits.new_zeros(())
    n = X.shape[0]
    i = torch.randint(0, n, (max_pairs,), device=X.device)
    j = torch.randint(0, n, (max_pairs,), device=X.device)
    losses = []
    for m, s in rules:
        mask = X[i, m] > X[j, m]
        if mask.any():
            losses.append(F.relu(s * (logits[j][mask] - logits[i][mask])).mean())
    return torch.stack(losses).mean() if losses else logits.new_zeros(())


def signed_input_grads(model: torch.nn.Module, X: torch.Tensor, rules: Rules,
                       create_graph: bool = False) -> torch.Tensor:
    """Returns (n_points, n_rules) tensor of s_m * d f(x) / d x_m."""
    X = X.detach().requires_grad_(True)
    out = model(X).sum()
    (g,) = torch.autograd.grad(out, X, create_graph=create_graph)
    idx = torch.tensor([m for m, _ in rules], device=X.device)
    sgn = torch.tensor([float(s) for _, s in rules], device=X.device)
    return g[:, idx] * sgn


def grad_penalty(model: torch.nn.Module, points: torch.Tensor, rules: Rules, margin: float = 0.0) -> torch.Tensor:
    if not rules or points.shape[0] == 0:
        return torch.zeros((), device=points.device)
    sg = signed_input_grads(model, points, rules, create_graph=True)
    return F.relu(margin - sg).pow(2).mean()


def mixup_points(X: torch.Tensor, n: int) -> torch.Tensor:
    """Random convex combinations of batch rows (covers the hull between client points)."""
    i = torch.randint(0, X.shape[0], (n,), device=X.device)
    j = torch.randint(0, X.shape[0], (n,), device=X.device)
    t = torch.rand(n, 1, device=X.device)
    return t * X[i] + (1 - t) * X[j]
