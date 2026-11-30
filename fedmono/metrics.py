"""Predictive and monotonicity metrics.

Monotonicity metrics are *ceteris paribus*: they look at how the output changes when
ONE constrained feature changes and all other features are held fixed.

* gradient violation rate:  fraction of points x with s_m * df/dx_m(x) < -tol for some m
  (the "rho" metric of Liu et al., NeurIPS 2020), on test points and on box samples
* perturbation violation rate: s_m * (f(x + delta e_m) - f(x)) < -tol for a finite step
* legacy random-pair MVR (old paper), reported only to show it is not a monotonicity
  measure: a truly monotone function scores well above 0 on it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from .losses import MONO_TOL, signed_input_grads
from .preprocess import FeatureSpace

Rules = List[Tuple[int, int]]


@torch.no_grad()
def predict_logits(model: torch.nn.Module, X: torch.Tensor, batch: int = 8192) -> np.ndarray:
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).cpu().numpy()


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def predictive_metrics(logits: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    p = 1.0 / (1.0 + np.exp(-logits))
    yhat = (p >= 0.5).astype(int)
    out = {
        "acc": accuracy_score(y, yhat),
        "bal_acc": balanced_accuracy_score(y, yhat),
        "f1": f1_score(y, yhat, zero_division=0),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(p, y),
        "pred_pos_rate": float(yhat.mean()),
    }
    return {k: float(v) for k, v in out.items()}


def grad_violation(model: torch.nn.Module, X: torch.Tensor, rules: Rules, tol: float = MONO_TOL,
                   batch: int = 4096) -> Dict[str, float]:
    if not rules:
        return {"point_rate": 0.0, "pair_rate": 0.0}
    model.eval()
    sg = torch.cat([signed_input_grads(model, X[i:i + batch], rules) for i in range(0, len(X), batch)])
    viol = sg < -tol
    out = {"point_rate": float(viol.any(dim=1).float().mean()),
           "pair_rate": float(viol.float().mean()),
           "mean_neg_grad": float(torch.relu(-sg).mean())}
    for r, (m, _) in enumerate(rules):
        out[f"rule{r}_rate"] = float(viol[:, r].float().mean())
    return out


@torch.no_grad()
def perturbation_violation(model: torch.nn.Module, X: torch.Tensor, rules: Rules, space: FeatureSpace,
                           step_frac: float = 0.05, tol: float = MONO_TOL) -> Dict[str, float]:
    if not rules:
        return {"point_rate": 0.0}
    model.eval()
    base = model(X)
    any_viol = torch.zeros(len(X), dtype=torch.bool, device=X.device)
    tested = torch.zeros(len(X), dtype=torch.bool, device=X.device)
    for m, s in rules:
        delta = step_frac * float(space.hi[m] - space.lo[m])
        Xp = X.clone()
        Xp[:, m] = torch.clamp(X[:, m] + delta, max=float(space.hi[m]))
        moved = Xp[:, m] > X[:, m] + 1e-9
        diff = s * (model(Xp) - base)
        any_viol |= moved & (diff < -tol)
        tested |= moved
    return {"point_rate": float(any_viol.float().sum() / tested.float().sum().clamp(min=1))}


@torch.no_grad()
def legacy_random_pair_mvr(model: torch.nn.Module, X: torch.Tensor, rules: Rules,
                           n_pairs: int = 10000, seed: int = 0) -> float:
    """The old paper's MVR: random pairs, all other features free. NOT a monotonicity metric."""
    if not rules:
        return 0.0
    g = torch.Generator().manual_seed(seed)
    p = torch.sigmoid(model(X)).cpu()
    Xc = X.cpu()
    i = torch.randint(0, len(X), (n_pairs,), generator=g)
    j = torch.randint(0, len(X), (n_pairs,), generator=g)
    viol, total = 0, 0
    for m, s in rules:
        mask = Xc[i, m] > Xc[j, m]
        viol += int((s * (p[i][mask] - p[j][mask]) < 0).sum())
        total += int(mask.sum())
    return viol / max(total, 1)


def evaluate(model: torch.nn.Module, X: torch.Tensor, y: np.ndarray, rules: Rules, space: FeatureSpace,
             box_points: Optional[torch.Tensor] = None, prefix: str = "") -> Dict[str, float]:
    out = {f"{prefix}{k}": v for k, v in predictive_metrics(predict_logits(model, X), y).items()}
    gv = grad_violation(model, X, rules)
    out[f"{prefix}vr_grad"] = gv["point_rate"]
    out[f"{prefix}vr_grad_pairs"] = gv["pair_rate"]
    out[f"{prefix}neg_grad_mass"] = gv["mean_neg_grad"]
    out[f"{prefix}vr_perturb"] = perturbation_violation(model, X, rules, space)["point_rate"]
    out[f"{prefix}mvr_legacy"] = legacy_random_pair_mvr(model, X, rules)
    if box_points is not None:
        out[f"{prefix}vr_grad_box"] = grad_violation(model, box_points, rules)["point_rate"]
        out[f"{prefix}vr_perturb_box"] = perturbation_violation(model, box_points, rules, space)["point_rate"]
    return out
