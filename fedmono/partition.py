"""Client partitioning schemes and per-client train/val/test splits.

All partitioners return a list of integer index arrays into the dataset rows.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.model_selection import train_test_split

from .data import TabularData


def iid_partition(n: int, n_clients: int, rng: np.random.Generator) -> List[np.ndarray]:
    return [np.sort(p) for p in np.array_split(rng.permutation(n), n_clients)]


def dirichlet_label_partition(
    y: np.ndarray, n_clients: int, alpha: float, rng: np.random.Generator,
    min_size: int = 20, max_tries: int = 1000,
) -> List[np.ndarray]:
    """Label-skew partition (Hsu et al., 2019). Resamples until every client has >= min_size rows."""
    classes = np.unique(y)
    for _ in range(max_tries):
        parts: List[list] = [[] for _ in range(n_clients)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            props = rng.dirichlet(np.full(n_clients, alpha))
            cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p, dtype=int)) for p in parts]
    raise RuntimeError(f"could not satisfy min_size={min_size} with alpha={alpha}; lower min_size or clients")


def feature_skew_partition(
    values: np.ndarray, n_clients: int, rng: np.random.Generator, mix: float = 0.0,
) -> List[np.ndarray]:
    """Covariate-skew partition: clients own contiguous quantile bands of ``values``.

    ``mix`` in [0, 1] moves that fraction of each client's rows to uniformly random
    clients, interpolating between full skew (0) and IID (1).
    """
    v = np.where(np.isnan(values), np.nanmedian(values), values)
    order = np.argsort(v + 1e-9 * rng.standard_normal(len(v)), kind="stable")
    owner = np.empty(len(v), dtype=int)
    for k, chunk in enumerate(np.array_split(order, n_clients)):
        owner[chunk] = k
    if mix > 0:
        move = rng.uniform(size=len(v)) < mix
        owner[move] = rng.integers(0, n_clients, move.sum())
    return [np.where(owner == k)[0] for k in range(n_clients)]


def natural_partition(group: np.ndarray, min_size: int = 1) -> List[np.ndarray]:
    parts = [np.where(group == g)[0] for g in np.unique(group)]
    return [p for p in parts if len(p) >= min_size]


def make_partition(
    data: TabularData, scheme: str, n_clients: int, seed: int,
    alpha: float = 0.3, skew_feature: Optional[str] = None, mix: float = 0.0, min_size: int = 20,
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(data.y)
    if scheme == "central":
        return [np.arange(n)]
    if scheme == "iid":
        return iid_partition(n, n_clients, rng)
    if scheme == "dirichlet":
        return dirichlet_label_partition(data.y, n_clients, alpha, rng, min_size=min_size)
    if scheme == "feature_skew":
        col = skew_feature or next(iter(data.monotone))
        return feature_skew_partition(data.X[col].values.astype(float), n_clients, rng, mix=mix)
    if scheme == "natural":
        if data.group is None:
            raise ValueError(f"{data.name} has no natural grouping")
        return natural_partition(data.group, min_size=min_size)
    raise ValueError(f"unknown partition scheme {scheme!r}")


def split_client(
    idx: np.ndarray, y: np.ndarray, seed: int, val_frac: float = 0.1, test_frac: float = 0.2,
):
    """Local train/val/test split, stratified when every class has >= 3 rows."""
    yy = y[idx]
    _, counts = np.unique(yy, return_counts=True)
    strat = yy if (len(counts) > 1 and counts.min() >= 3) else None
    tr, te = train_test_split(idx, test_size=test_frac, random_state=seed, stratify=strat)
    yy_tr = y[tr]
    _, counts = np.unique(yy_tr, return_counts=True)
    strat = yy_tr if (len(counts) > 1 and counts.min() >= 3) else None
    rel_val = val_frac / (1.0 - test_frac)
    tr, va = train_test_split(tr, test_size=rel_val, random_state=seed + 1, stratify=strat)
    return np.sort(tr), np.sort(va), np.sort(te)
