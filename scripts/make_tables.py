"""Aggregate results/<exp>/summary.csv into mean ± std tables (Markdown + LaTeX).

python scripts/make_tables.py --exp synthetic_skew --group dataset,partition,method,lam
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS = ["test_auc", "test_bal_acc", "test_f1", "test_vr_grad", "test_vr_grad_box",
                   "test_vr_perturb", "test_cert_frac", "test_cert_volume", "test_mvr_legacy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--group", default="dataset,partition,method,lam")
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    exp = ROOT / args.out_dir / args.exp
    df = pd.read_csv(exp / "summary.csv")
    group = [g for g in args.group.split(",") if g in df.columns]
    metrics = [m for m in args.metrics.split(",") if m in df.columns]
    agg = df.groupby(group, dropna=False)[metrics].agg(["mean", "std", "count"])

    rows = []
    for key, r in agg.iterrows():
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group, key))
        row["n_seeds"] = int(r[(metrics[0], "count")])
        for m in metrics:
            mu, sd = r[(m, "mean")], r[(m, "std")]
            row[m] = "n/a" if pd.isna(mu) else (f"{mu:.3f}" if pd.isna(sd) else f"{mu:.3f} ± {sd:.3f}")
        rows.append(row)
    table = pd.DataFrame(rows)
    md = table.to_markdown(index=False) if "tabulate" in sys.modules or _has_tabulate() else table.to_string(index=False)
    (exp / "table.md").write_text(md, encoding="utf-8")
    (exp / "table.tex").write_text(table.to_latex(index=False).replace("±", r"$\pm$"), encoding="utf-8")
    print(md)
    print(f"\nwrote {exp / 'table.md'} and {exp / 'table.tex'}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
