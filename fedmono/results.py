"""Load sweep results from per-run JSON files (robust to concurrent writers) and select
hyper-parameters on the VALIDATION split only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .utils import PROJECT_ROOT

# config keys that identify a "setting" (everything except method/lam/seed)
SETTING_KEYS = ["dataset", "partition", "n_clients", "alpha", "mix", "skew_feature", "client_frac",
                "rounds", "local_epochs", "hidden", "fedprox_mu"]
PENALTY_METHODS = ["pairwise", "grad_data", "grad_mixup", "grad_box", "grad_box_server", "cegis"]


def load_results(exp: str, out_dir: str = "results", with_history: bool = False) -> pd.DataFrame:
    root = Path(out_dir)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    rows = []
    for p in sorted((root / exp / "runs").glob("*.json")):
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        cfg = rec["config"]
        row = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in cfg.items()}
        row["run_id"] = rec["run_id"]
        row.update({k: v for k, v in rec["final"].items() if k != "round"})
        row["wall_time_s"] = rec.get("wall_time_s")
        if with_history:
            row["history"] = rec["history"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["setting"] = df.apply(lambda r: "|".join(str(r.get(k)) for k in SETTING_KEYS if k in r
                                                     and k not in ("partition",)) + f"|{r['partition']}", axis=1)
        df["is_central"] = df["partition"] == "central"
    return df


def select_lambda(df: pd.DataFrame, auc_tol: float = 0.005, viol_metric: str = "val_vr_grad_box") -> pd.DataFrame:
    """For each (setting, penalty method): among swept lam values, pick the one with the lowest mean
    validation violation whose mean validation AUC is within ``auc_tol`` of FedAvg in the same
    setting. If no lam qualifies, pick the lam with the highest validation AUC.
    Returns one row per (setting, method, lam) with a boolean 'selected'."""
    fed = df[(df["method"] == "fedavg")].groupby("setting")["val_auc"].mean()
    g = (df[df["method"].isin(PENALTY_METHODS)]
         .groupby(["setting", "method", "lam"])[["val_auc", viol_metric]].mean().reset_index())
    g["selected"] = False
    for (setting, method), sub in g.groupby(["setting", "method"]):
        ref = fed.get(setting, np.nan)
        ok = sub[sub["val_auc"] >= ref - auc_tol] if not np.isnan(ref) else sub
        pick = ok.sort_values([viol_metric, "lam"]).index[0] if len(ok) else sub["val_auc"].idxmax()
        g.loc[pick, "selected"] = True
    return g


def selected_runs(df: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """Runs of non-penalty methods + runs of penalty methods at their selected lam."""
    keep = sel[sel["selected"]][["setting", "method", "lam"]]
    pen = df[df["method"].isin(PENALTY_METHODS)].merge(keep, on=["setting", "method", "lam"])
    other = df[~df["method"].isin(PENALTY_METHODS)]
    return pd.concat([other, pen], ignore_index=True)


def paired_vs_fedavg(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Paired (by seed) difference to FedAvg in the same setting, with a paired t-test p-value."""
    from scipy import stats

    out = []
    for (setting, method), sub in df.groupby(["setting", "method"]):
        if method == "fedavg":
            continue
        base = df[(df["setting"] == setting) & (df["method"] == "fedavg")].set_index("seed")[metric]
        cur = sub.set_index("seed")[metric]
        common = base.index.intersection(cur.index)
        if len(common) < 2:
            continue
        d = (cur[common] - base[common]).values
        p = stats.ttest_rel(cur[common].values, base[common].values).pvalue if np.std(d) > 0 else np.nan
        out.append({"setting": setting, "method": method, f"delta_{metric}": d.mean(),
                    f"delta_{metric}_std": d.std(ddof=1), "p_value": p, "n": len(common)})
    return pd.DataFrame(out)


def fmt(mu: float, sd: Optional[float], digits: int = 3) -> str:
    if pd.isna(mu):
        return "n/a"
    return f"{mu:.{digits}f}" if pd.isna(sd) else f"{mu:.{digits}f} ± {sd:.{digits}f}"


def summary_table(df: pd.DataFrame, metrics: List[str], group: List[str]) -> pd.DataFrame:
    agg = df.groupby(group, dropna=False)[metrics].agg(["mean", "std", "count"])
    rows = []
    for key, r in agg.iterrows():
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group, key))
        row["n"] = int(r[(metrics[0], "count")])
        for m in metrics:
            row[m] = fmt(r[(m, "mean")], r[(m, "std")])
        rows.append(row)
    return pd.DataFrame(rows)
