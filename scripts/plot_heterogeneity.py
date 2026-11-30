"""Heterogeneity analysis: violated box fraction and AUC vs. skew level, per method (matched λ).

python scripts/plot_heterogeneity.py --exp heterogeneity
Writes results/<exp>/analysis/heterogeneity_{adult,synthetic}.png and heterogeneity_table.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fedmono.results import load_results, summary_table  # noqa: E402

METHODS = ["fedavg", "grad_data", "grad_box", "cegis", "mono_arch"]
AXIS = {"adult": ("alpha", "Dirichlet α (smaller = more label skew)", True),
        "synthetic": ("mix", "mix (0 = each client owns a band of x1, 1 = IID)", False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="heterogeneity")
    args = ap.parse_args()
    df = load_results(args.exp)
    out = ROOT / "results" / args.exp / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    for ds, (col, label, logx) in AXIS.items():
        sub = df[df["dataset"] == ds]
        if not len(sub):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for m in METHODS:
            s = sub[sub["method"] == m]
            if not len(s):
                continue
            g = s.groupby(col).agg(v=("test_vr_grad_box", "mean"), vs=("test_vr_grad_box", "std"),
                                   a=("test_auc", "mean"), as_=("test_auc", "std")).reset_index()
            axes[0].errorbar(g[col], g["v"], yerr=g["vs"], marker="o", ms=4, capsize=2, label=m)
            axes[1].errorbar(g[col], g["a"], yerr=g["as_"], marker="o", ms=4, capsize=2, label=m)
        axes[0].set_ylabel("violated fraction of box")
        axes[1].set_ylabel("test AUC")
        for ax in axes:
            ax.set_xlabel(label)
            ax.grid(alpha=0.3)
            if logx:
                ax.set_xscale("log")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{ds}: heterogeneity (penalty methods at λ = 10)")
        fig.tight_layout()
        fig.savefig(out / f"heterogeneity_{ds}.png", dpi=150)
        plt.close(fig)
        t = summary_table(sub, ["test_auc", "test_bal_acc", "test_vr_grad", "test_vr_grad_box"], [col, "method"])
        t.insert(0, "dataset", ds)
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    try:
        md = table.to_markdown(index=False)
    except ImportError:
        md = table.to_string(index=False)
    (out / "heterogeneity_table.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
