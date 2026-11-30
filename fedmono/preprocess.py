"""Federated-safe preprocessing.

No raw rows ever leave a client. Each client sends *sufficient statistics* of its
training split:
  numeric:     count of non-missing, sum, sum of squares, min, max
  categorical: per-category counts
The server aggregates them (this is exactly what secure aggregation can compute for
sums/counts; min/max can be replaced by a public schema or noised with
``bound_epsilon`` for differential privacy). The result is identical to fitting a
StandardScaler / OneHotEncoder on the pooled training data, without ever
concatenating raw client data on the server.

The fitted preprocessor also exposes the *input box* (global feature bounds in the
transformed space) and a sampler over it. Monotonicity is a property of the
function, not of the data, so penalties and certificates can be evaluated on box
samples without touching client data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


def client_statistics(df: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]) -> Dict:
    stats: Dict = {"num": {}, "cat": {}}
    for c in numeric:
        v = df[c].values.astype(float)
        v = v[~np.isnan(v)]
        stats["num"][c] = {
            "n": int(v.size),
            "sum": float(v.sum()),
            "sumsq": float((v ** 2).sum()),
            "min": float(v.min()) if v.size else np.inf,
            "max": float(v.max()) if v.size else -np.inf,
        }
    for c in categorical:
        stats["cat"][c] = df[c].astype(str).value_counts().to_dict()
    return stats


@dataclass
class FeatureSpace:
    names: List[str]
    numeric_idx: List[int]
    lo: np.ndarray                 # per transformed feature lower bound (box)
    hi: np.ndarray                 # per transformed feature upper bound (box)
    cat_groups: List[Tuple[int, int, np.ndarray]]   # (start, end, category probabilities)
    mono_rules: List[Tuple[int, int]]               # (transformed index, sign +1/-1)
    mono_names: List[str]

    @property
    def dim(self) -> int:
        return len(self.names)

    def sample_box(self, n: int, generator: Optional[torch.Generator] = None,
                   cat_mode: str = "freq") -> torch.Tensor:
        """Uniform samples over numeric bounds; categorical groups get a valid one-hot."""
        x = torch.zeros(n, self.dim)
        lo = torch.as_tensor(self.lo, dtype=torch.float32)
        hi = torch.as_tensor(self.hi, dtype=torch.float32)
        idx = torch.as_tensor(self.numeric_idx, dtype=torch.long)
        u = torch.rand(n, len(self.numeric_idx), generator=generator)
        x[:, idx] = lo[idx] + u * (hi[idx] - lo[idx])
        for start, end, probs in self.cat_groups:
            p = torch.as_tensor(probs if cat_mode == "freq" else np.full(end - start, 1.0 / (end - start)),
                                dtype=torch.float32)
            choice = torch.multinomial(p, n, replacement=True, generator=generator)
            x[torch.arange(n), start + choice] = 1.0
        return x

    def clip(self, x: torch.Tensor) -> torch.Tensor:
        lo = torch.as_tensor(self.lo, dtype=x.dtype, device=x.device)
        hi = torch.as_tensor(self.hi, dtype=x.dtype, device=x.device)
        return torch.maximum(torch.minimum(x, hi), lo)


class FederatedPreprocessor:
    def __init__(self, numeric: Sequence[str], categorical: Sequence[str], monotone: Dict[str, int],
                 bound_epsilon: Optional[float] = None, seed: int = 0):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.monotone = dict(monotone)
        self.bound_epsilon = bound_epsilon
        self.seed = seed

    # -- server side --------------------------------------------------------
    def fit_from_statistics(self, client_stats: List[Dict]) -> "FederatedPreprocessor":
        rng = np.random.default_rng(self.seed)
        self.mean_, self.std_, self.min_, self.max_ = {}, {}, {}, {}
        for c in self.numeric:
            n = sum(s["num"][c]["n"] for s in client_stats)
            sm = sum(s["num"][c]["sum"] for s in client_stats)
            sq = sum(s["num"][c]["sumsq"] for s in client_stats)
            mean = sm / max(n, 1)
            var = max(sq / max(n, 1) - mean ** 2, 0.0)
            lo = min(s["num"][c]["min"] for s in client_stats)
            hi = max(s["num"][c]["max"] for s in client_stats)
            if self.bound_epsilon is not None:  # Laplace mechanism on the bounds (sensitivity ~ range)
                scale = (hi - lo) / (self.bound_epsilon * max(n, 1))
                lo, hi = lo - abs(rng.laplace(0, scale)), hi + abs(rng.laplace(0, scale))
            self.mean_[c] = mean
            self.std_[c] = np.sqrt(var) if var > 1e-12 else 1.0
            self.min_[c], self.max_[c] = lo, hi
        self.vocab_, self.freq_ = {}, {}
        for c in self.categorical:
            counts: Dict[str, int] = {}
            for s in client_stats:
                for k, v in s["cat"][c].items():
                    counts[k] = counts.get(k, 0) + int(v)
            cats = sorted(counts)
            self.vocab_[c] = cats
            tot = sum(counts.values())
            self.freq_[c] = np.array([counts[k] / tot for k in cats])
        self.space_ = self._build_space()
        return self

    def _build_space(self) -> FeatureSpace:
        names, lo, hi = [], [], []
        for c in self.numeric:
            names.append(f"num__{c}")
            lo.append((self.min_[c] - self.mean_[c]) / self.std_[c])
            hi.append((self.max_[c] - self.mean_[c]) / self.std_[c])
        numeric_idx = list(range(len(self.numeric)))
        groups = []
        for c in self.categorical:
            start = len(names)
            for k in self.vocab_[c]:
                names.append(f"cat__{c}={k}")
                lo.append(0.0)
                hi.append(1.0)
            groups.append((start, len(names), self.freq_[c]))
        rules = [(names.index(f"num__{c}"), int(s)) for c, s in self.monotone.items()]
        return FeatureSpace(names, numeric_idx, np.array(lo), np.array(hi), groups, rules,
                            list(self.monotone))

    # -- client side ----------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.numeric:
            v = df[c].values.astype(float)
            v = np.where(np.isnan(v), self.mean_[c], v)
            cols.append(((v - self.mean_[c]) / self.std_[c])[:, None])
        for c in self.categorical:
            vals = df[c].astype(str).values
            onehot = np.zeros((len(df), len(self.vocab_[c])))
            pos = {k: i for i, k in enumerate(self.vocab_[c])}
            for r, v in enumerate(vals):
                if v in pos:
                    onehot[r, pos[v]] = 1.0
            cols.append(onehot)
        return np.hstack(cols).astype(np.float32)
