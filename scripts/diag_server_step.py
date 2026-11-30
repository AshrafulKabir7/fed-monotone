"""Diagnostic for the Grad-Box + server variant: violated box fraction immediately BEFORE and AFTER
each server step (and after the following client round). Answers the reviewer's bug-check question.

python scripts/diag_server_step.py --dataset german --seeds 0 1 --lam 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fedmono.data import load_dataset  # noqa: E402
from fedmono.experiment import _client_tensors, resolve_config  # noqa: E402
from fedmono.fl import Client, fedavg, server_mono_step  # noqa: E402
from fedmono.metrics import grad_violation  # noqa: E402
from fedmono.models import build_model  # noqa: E402
from fedmono.partition import make_partition, split_client  # noqa: E402
from fedmono.preprocess import FederatedPreprocessor, client_statistics  # noqa: E402
from fedmono.utils import set_seed  # noqa: E402

CONFIG = {"german": "configs/german.yaml", "heart": "configs/heart_natural.yaml",
          "synthetic": "configs/synthetic_skew.yaml"}


def run(dataset: str, seed: int, lam: float, rounds: int | None):
    with open(ROOT / CONFIG[dataset], encoding="utf-8") as f:
        base = yaml.safe_load(f)
    base.update(method="grad_box_server", lam=lam, seed=seed)
    if rounds:
        base["rounds"] = rounds
    cfg = resolve_config(base)
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    data = load_dataset(cfg["dataset"], **cfg["dataset_kwargs"])
    parts = make_partition(data, cfg["partition"], cfg["n_clients"], seed, alpha=cfg["alpha"],
                           skew_feature=cfg["skew_feature"], mix=cfg["mix"], min_size=cfg["min_client_size"])
    splits = [split_client(p, data.y, seed + k, cfg["val_frac"], cfg["test_frac"]) for k, p in enumerate(parts)]
    stats = [client_statistics(data.X.iloc[tr], data.numeric, data.categorical) for tr, _, _ in splits]
    prep = FederatedPreprocessor(data.numeric, data.categorical, data.monotone, seed=seed).fit_from_statistics(stats)
    space, rules = prep.space_, prep.space_.mono_rules
    dev = torch.device("cpu")
    clients = [Client(k, *_client_tensors(data, tr, prep, dev)) for k, (tr, _, _) in enumerate(splits)]
    box = space.sample_box(2000, generator=torch.Generator().manual_seed(2024))
    model = build_model(cfg["model"], space.dim, cfg["hidden"], rules)
    v = lambda: grad_violation(model, box, rules)["point_rate"]  # noqa: E731
    rows = []
    for r in range(1, cfg["rounds"] + 1):
        states = [c.local_update(model, cfg, space, rules, None, gen) for c in clients]
        model.load_state_dict(fedavg(states, [c.n for c in clients]))
        before = v()
        server_mono_step(model, cfg, space, rules, None, gen)
        after = v()
        rows.append((r, before, after))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="german")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--rounds", type=int, default=None)
    args = ap.parse_args()
    for s in args.seeds:
        a = run(args.dataset, s, args.lam, args.rounds)
        r, before, after = a[:, 0], a[:, 1], a[:, 2]
        # "after client round" of round t = "before server step" of round t+1
        print(f"{args.dataset} seed {s}: mean V_box after aggregation {before.mean():.4f} | "
              f"after server step {after.mean():.4f} | server step lowered V in {int((after < before).sum())}/"
              f"{len(r)} rounds, raised it in {int((after > before).sum())}")
        drift = before[1:] - after[:-1]
        print(f"   next client round changed V by {drift.mean():+.4f} on average "
              f"(raised it in {int((drift > 0).sum())}/{len(drift)} rounds)")
        print("   rounds 10/40/70/100 (before -> after):",
              [(int(r[i]), round(float(before[i]), 3), round(float(after[i]), 3)) for i in (9, 39, 69, len(r) - 1)])


if __name__ == "__main__":
    main()
