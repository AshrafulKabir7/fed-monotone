"""Dataset loaders with explicit schemas and monotonicity specifications.

Every loader returns a :class:`TabularData` with
  * ``X``          raw feature DataFrame (numeric columns as float, categoricals as str)
  * ``y``          binary labels (np.int64)
  * ``numeric`` / ``categorical``  explicit column lists (no dtype guessing)
  * ``monotone``   {numeric column: +1 / -1}; sign is w.r.t. the logit of P(y=1)
  * ``group``      optional natural client id per row (hospital, US state, ...)

Monotone constraints are documented next to each loader with the reasoning, so the
paper can cite them. Raw files are cached under ``data/raw`` (or $FEDMONO_DATA).
"""

from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .utils import DATA_DIR


@dataclass
class TabularData:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    numeric: List[str]
    categorical: List[str]
    monotone: Dict[str, int]
    group: Optional[np.ndarray] = None
    notes: str = ""
    truth: Optional[Callable[[pd.DataFrame], np.ndarray]] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        missing = [c for c in self.monotone if c not in self.numeric]
        if missing:
            raise ValueError(f"{self.name}: monotone features must be numeric: {missing}")
        for c in self.numeric:
            self.X[c] = pd.to_numeric(self.X[c], errors="coerce").astype(float)
        for c in self.categorical:
            self.X[c] = self.X[c].astype(str)
        self.X = self.X[self.numeric + self.categorical].reset_index(drop=True)
        self.y = np.asarray(self.y).astype(np.int64)
        if set(np.unique(self.y)) - {0, 1}:
            raise ValueError(f"{self.name}: labels must be binary")


# ---------------------------------------------------------------------------
# caching helpers
# ---------------------------------------------------------------------------
def _cached_bytes(url: str, fname: str) -> bytes:
    path = DATA_DIR / fname
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "fedmono-research-client"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    return path.read_bytes()


def _openml(name: str, version: int) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    return fetch_openml(name, version=version, as_frame=True, data_home=str(DATA_DIR / "openml")).frame


# ---------------------------------------------------------------------------
# Adult (UCI census income)
# ---------------------------------------------------------------------------
def load_adult(**_) -> TabularData:
    """Income > 50K.

    Monotone (+1): education_num, hours_per_week, capital_gain.
    Age is deliberately NOT constrained: income rises then falls with age, so an
    age constraint would be a misspecified rule.
    """
    df = _openml("adult", 2)
    df.columns = [c.replace("-", "_") for c in df.columns]
    y = df["class"].astype(str).str.strip().str.rstrip(".").eq(">50K").astype(int).values
    numeric = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    categorical = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
    X = df[numeric + categorical].copy()
    return TabularData(
        "adult", X, y, numeric, categorical,
        monotone={"education_num": +1, "hours_per_week": +1, "capital_gain": +1},
    )


# ---------------------------------------------------------------------------
# COMPAS (ProPublica two-year recidivism)
# ---------------------------------------------------------------------------
COMPAS_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"


def load_compas(include_race: bool = False, **_) -> TabularData:
    """Two-year recidivism with the standard ProPublica filtering.

    Monotone (+1): priors_count, juv_fel_count, juv_misd_count, juv_other_count
    (the constraint set used by Liu et al., NeurIPS 2020). Race is excluded by default.
    """
    df = pd.read_csv(io.BytesIO(_cached_bytes(COMPAS_URL, "compas-scores-two-years.csv")))
    df = df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["days_b_screening_arrest"] >= -30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
    ].copy()
    numeric = ["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]
    categorical = ["c_charge_degree", "sex"] + (["race"] if include_race else [])
    return TabularData(
        "compas", df[numeric + categorical].copy(), df["two_year_recid"].values, numeric, categorical,
        monotone={"priors_count": +1, "juv_fel_count": +1, "juv_misd_count": +1, "juv_other_count": +1},
    )


# ---------------------------------------------------------------------------
# German credit (Statlog)
# ---------------------------------------------------------------------------
def load_german(**_) -> TabularData:
    """P(good credit).

    Monotone (-1): duration, credit_amount (longer / larger loans should not make a
    'good' rating more likely, all else equal). Small (n=1000): use few clients only.
    """
    df = _openml("credit-g", 1)
    y = (df["class"].astype(str) == "good").astype(int).values
    numeric = ["duration", "credit_amount", "installment_commitment", "residence_since", "age",
               "existing_credits", "num_dependents"]
    categorical = [c for c in df.columns if c not in numeric + ["class"]]
    return TabularData(
        "german", df[numeric + categorical].copy(), y, numeric, categorical,
        monotone={"duration": -1, "credit_amount": -1},
    )


# ---------------------------------------------------------------------------
# Heart disease, 4 hospitals (natural federated split; same source as FLamby Fed-Heart-Disease)
# ---------------------------------------------------------------------------
HEART_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
HEART_SITES = ["cleveland", "hungarian", "switzerland", "va"]
HEART_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
              "oldpeak", "slope", "ca", "thal", "num"]


def load_heart(**_) -> TabularData:
    """Presence of heart disease (num > 0); natural client = hospital.

    slope / ca / thal are dropped (mostly missing outside Cleveland); chol==0 is
    treated as missing (Switzerland). Monotone: age +1, trestbps +1, oldpeak +1,
    thalach -1 (lower max heart rate on exercise test = higher risk).
    """
    frames = []
    for site_id, site in enumerate(HEART_SITES):
        raw = _cached_bytes(HEART_BASE + f"processed.{site}.data", f"heart_{site}.data")
        d = pd.read_csv(io.BytesIO(raw), header=None, names=HEART_COLS, na_values="?")
        d["site"] = site_id
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df.loc[df["chol"] == 0, "chol"] = np.nan
    y = (df["num"] > 0).astype(int).values
    numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    categorical = ["sex", "cp", "fbs", "restecg", "exang"]
    X = df[numeric + categorical].copy()
    for c in categorical:
        X[c] = X[c].fillna(-1).astype(int).astype(str)
    return TabularData(
        "heart", X, y, numeric, categorical,
        monotone={"age": +1, "trestbps": +1, "oldpeak": +1, "thalach": -1},
        group=df["site"].values,
        notes="natural split: 0=Cleveland 1=Hungary 2=Switzerland 3=VA",
    )


# ---------------------------------------------------------------------------
# ACS Income (folktables), natural client = US state
# ---------------------------------------------------------------------------
ACS_DEFAULT_STATES = ["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "MI", "NC"]


def load_acs_income(states: Optional[List[str]] = None, year: str = "2018",
                    max_per_state: Optional[int] = None, **_) -> TabularData:
    """ACSIncome (PINCP > 50K) from folktables; natural client = state.

    Monotone (+1): SCHL (educational attainment, ordinal), WKHP (usual hours/week).
    OCCP / POBP are dropped (hundreds of codes). Downloads ~50-150MB per state.
    ``max_per_state`` subsamples large states (fixed seed 0, independent of the run seed).
    """
    states = states or ACS_DEFAULT_STATES
    numeric = ["AGEP", "SCHL", "WKHP"]
    categorical = ["COW", "MAR", "RELP", "SEX", "RAC1P"]
    # The raw PUMS person files are ~1GB in memory per large state; build the small task table
    # once and cache it, so parallel sweep workers never load the raw files.
    cache = DATA_DIR / f"acs_income_{year}_{'-'.join(states)}_{max_per_state}.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        from folktables import ACSDataSource, ACSIncome

        src = ACSDataSource(survey_year=year, horizon="1-Year", survey="person", root_dir=str(DATA_DIR / "acs"))
        frames = []
        for sid, st in enumerate(states):
            feats, label, _ = ACSIncome.df_to_pandas(src.get_data(states=[st], download=True))
            feats = feats[numeric + categorical].copy()
            feats["label"] = label.values.ravel().astype(int)
            if max_per_state is not None and len(feats) > max_per_state:
                feats = feats.sample(n=max_per_state, random_state=0)
            feats["state_id"] = sid
            frames.append(feats)
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(cache, index=False)
    groups = [df["state_id"].values]
    X = df[numeric + categorical].copy()
    for c in categorical:
        X[c] = X[c].astype(int).astype(str)
    return TabularData(
        "acs_income", X, df["label"].values, numeric, categorical,
        monotone={"SCHL": +1, "WKHP": +1}, group=np.concatenate(groups),
        notes=f"states={states}",
    )


# ---------------------------------------------------------------------------
# Synthetic with known monotone ground truth
# ---------------------------------------------------------------------------
def synthetic_logit(X: pd.DataFrame, mono_scale: float = 1.0) -> np.ndarray:
    """Ground-truth logit: increasing in x1 and x2, arbitrary in x3..x5 and cat.
    ``mono_scale`` < 1 weakens the monotone effects relative to the others (as in real data,
    where constrained effects are often small and hard to learn from noisy samples)."""
    cat_eff = X["cat"].map({"a": 0.0, "b": 0.7, "c": -0.7}).astype(float).values
    return (
        mono_scale * (1.2 * X["x1"].values + 0.8 * np.tanh(2.0 * X["x2"].values))
        + np.sin(2.0 * X["x3"].values)
        + 0.6 * X["x4"].values * X["x5"].values
        + cat_eff
    )


def load_synthetic(n: int = 20000, seed: int = 0, temperature: float = 2.0, mono_scale: float = 1.0,
                   **_) -> TabularData:
    """y ~ Bernoulli(sigmoid(temperature * f*(x))) with f* monotone in x1, x2 (+1)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "x1": rng.uniform(-2, 2, n),
        "x2": rng.uniform(-2, 2, n),
        "x3": rng.normal(0, 1, n),
        "x4": rng.normal(0, 1, n),
        "x5": rng.normal(0, 1, n),
        "cat": rng.choice(["a", "b", "c"], n),
    })
    p = 1.0 / (1.0 + np.exp(-temperature * synthetic_logit(X, mono_scale)))
    y = (rng.uniform(size=n) < p).astype(int)
    return TabularData(
        "synthetic", X, y, ["x1", "x2", "x3", "x4", "x5"], ["cat"],
        monotone={"x1": +1, "x2": +1}, truth=lambda Z: synthetic_logit(Z, mono_scale),
    )


LOADERS: Dict[str, Callable[..., TabularData]] = {
    "adult": load_adult,
    "compas": load_compas,
    "german": load_german,
    "heart": load_heart,
    "acs_income": load_acs_income,
    "synthetic": load_synthetic,
}


def load_dataset(name: str, **kwargs) -> TabularData:
    if name not in LOADERS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(LOADERS)}")
    return LOADERS[name](**kwargs)
