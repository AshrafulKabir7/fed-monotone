"""Federated training engine.

Client objective:   BCE + lam * monotonicity penalty (+ FedProx proximal term)
Monotonicity penalty point sources (``mono_points``):
  data   - the client's own minibatch (only covers the client's support)
  mixup  - convex combinations of minibatch rows
  box    - samples from the global input box (data-free; covers regions no client sees)
  cex    - counterexamples found by the server's MILP certifier, broadcast to clients
Server:  weighted FedAvg, optionally followed by ``server_steps`` of a data-free
         box penalty kept close to the aggregate by a proximal term, and periodic
         certification / counterexample collection (``cex_every``).
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .certify import sample_counterexamples
from .losses import grad_penalty, mixup_points, pairwise_loss
from .preprocess import FeatureSpace


class Client:
    def __init__(self, cid: int, X: torch.Tensor, y: torch.Tensor):
        self.cid = cid
        self.X = X
        self.y = y.float()

    @property
    def n(self) -> int:
        return len(self.y)

    def local_update(self, global_model: nn.Module, cfg: Dict, space: FeatureSpace, rules,
                     cex_pool: Optional[torch.Tensor], gen: torch.Generator) -> Dict[str, torch.Tensor]:
        model = copy.deepcopy(global_model)
        model.train()
        if cfg["optimizer"] == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        else:
            opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9)
        global_params = [p.detach().clone() for p in global_model.parameters()]
        bs = cfg["batch_size"]
        for _ in range(cfg["local_epochs"]):
            perm = torch.randperm(self.n, generator=gen)
            for start in range(0, self.n, bs):
                b = perm[start:start + bs]
                xb, yb = self.X[b], self.y[b]
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
                if cfg["mono"] == "pairwise" and cfg["lam"] > 0:
                    loss = loss + cfg["lam"] * pairwise_loss(logits, xb, rules)
                elif cfg["mono"] == "grad" and cfg["lam"] > 0:
                    pts = []
                    if "data" in cfg["mono_points"]:
                        pts.append(xb)
                    if "mixup" in cfg["mono_points"]:
                        pts.append(mixup_points(xb, len(xb)))
                    if "box" in cfg["mono_points"]:
                        pts.append(space.sample_box(cfg["n_box"], generator=gen).to(xb.device))
                    if "data_extra" in cfg["mono_points"]:
                        # matched-count control: n_box ADDITIONAL points from the client's own training data
                        k = torch.randint(0, self.n, (cfg["n_box"],), generator=gen)
                        pts.append(self.X[k])
                    if "cex" in cfg["mono_points"] and cex_pool is not None and len(cex_pool):
                        k = torch.randint(0, len(cex_pool), (min(cfg["n_box"], len(cex_pool)),), generator=gen)
                        pts.append(cex_pool[k].to(xb.device))
                    loss = loss + cfg["lam"] * grad_penalty(model, torch.cat(pts), rules, cfg["margin"])
                if cfg["fedprox_mu"] > 0:
                    prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                    loss = loss + 0.5 * cfg["fedprox_mu"] * prox
                opt.zero_grad()
                loss.backward()
                opt.step()
        return {k: v.detach().clone() for k, v in model.state_dict().items()}


def fedavg(states: List[Dict[str, torch.Tensor]], weights: List[float]) -> Dict[str, torch.Tensor]:
    w = torch.tensor(weights, dtype=torch.float64)
    w = w / w.sum()
    out = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            out[k] = sum(wi.item() * s[k] for wi, s in zip(w, states))
        else:
            out[k] = states[0][k].clone()
    return out


def server_mono_step(model: nn.Module, cfg: Dict, space: FeatureSpace, rules,
                     cex_pool: Optional[torch.Tensor], gen: torch.Generator) -> None:
    """Data-free server correction: min  lam_s * penalty(box [+cex]) + mu_s/2 ||theta - theta_agg||^2."""
    anchor = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=cfg["server_lr"])
    device = next(model.parameters()).device
    model.train()
    for _ in range(cfg["server_steps"]):
        pts = [space.sample_box(cfg["server_n_box"], generator=gen).to(device)]
        if cex_pool is not None and len(cex_pool):
            pts.append(cex_pool.to(device))
        pen = grad_penalty(model, torch.cat(pts), rules, cfg["margin"])
        prox = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
        loss = cfg["server_lam"] * pen + 0.5 * cfg["server_mu"] * prox
        opt.zero_grad()
        loss.backward()
        opt.step()


def update_cex_pool(model: nn.Module, cfg: Dict, space: FeatureSpace, rules,
                    pool: Optional[torch.Tensor], gen: torch.Generator) -> (Optional[torch.Tensor], Dict):
    """Server: find verified violating points of the current global model (data-free) and
    add them, with small numeric jitter, to the broadcast counterexample pool."""
    model.eval()
    xs = sample_counterexamples(model, space, rules, k=cfg["cex_per_rule"],
                                seed=int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
    model.train()
    info = {"n_found": 0 if xs is None else len(xs)}
    if xs is None:
        return pool, info
    base = torch.tensor(xs, dtype=torch.float32)
    # jitter numeric coordinates around each counterexample (categoricals untouched)
    reps = base.repeat_interleave(cfg["cex_jitter"] + 1, dim=0)
    num = torch.tensor(space.numeric_idx)
    scale = torch.tensor(space.hi - space.lo, dtype=torch.float32)[num] * 0.02
    noise = torch.randn(len(reps), len(num), generator=gen) * scale
    noise[:: cfg["cex_jitter"] + 1] = 0.0
    reps[:, num] += noise
    reps = space.clip(reps)
    pool = reps if pool is None else torch.cat([pool, reps])
    if len(pool) > cfg["cex_pool_max"]:
        pool = pool[-cfg["cex_pool_max"]:]
    return pool, info
