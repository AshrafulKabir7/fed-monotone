"""Analyse a sweep: lambda selection on validation, test tables, paired tests vs FedAvg, plots.

python scripts/analyze.py --exp main
Outputs go to results/<exp>/analysis/.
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

from fedmono.results import (load_results, paired_vs_fedavg, select_lambda, selected_runs,  # noqa: E402
                             summary_table)

METHOD_ORDER = ["fedavg", "pairwise", "grad_data", "grad_mixup", "grad_box", "grad_box_server", "cegis",
                "mono_arch"]
MAIN_METRICS = ["test_auc", "test_bal_acc", "test_f1", "test_pred_pos_rate", "test_vr_grad",
                "test_vr_grad_box", "test_vr_perturb_box", "test_mvr_legacy"]


def _order(df):
    df = df.copy()
    df["_m"] = df["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    return df.sort_values([c for c in ["dataset", "partition", "alpha", "mix", "_m"] if c in df]).drop(columns="_m")


def _md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--auc_tol", type=float, default=0.005)
    ap.add_argument("--group", default="dataset,partition,alpha,mix,method")
    args = ap.parse_args()

    df = load_results(args.exp, with_history=True)
    out = ROOT / "results" / args.exp / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} runs loaded")

    sel = select_lambda(df, auc_tol=args.auc_tol) if df["method"].isin(
        ["pairwise", "grad_data", "grad_mixup", "grad_box", "grad_box_server", "cegis"]).any() else None
    if sel is not None and len(sel):
        sel.to_csv(out / "lambda_selection.csv", index=False)
        sr = selected_runs(df, sel)
    else:
        sr = df
    # alpha only matters for dirichlet, mix only for feature_skew: blank them elsewhere
    for col, part in (("alpha", "dirichlet"), ("mix", "feature_skew")):
        if col in sr.columns:
            sr[col] = sr[col].where(sr["partition"] == part)
    # Prop. 4: one-sided 95% Clopper-Pearson upper bound on the violated volume of the input box,
    # from k violations among the N uniform box samples of each run.
    from scipy.stats import beta

    n_box = int(df["eval_box_n"].iloc[0]) if "eval_box_n" in df.columns else 2000
    k = np.round(sr["test_vr_grad_box"].astype(float) * n_box)
    sr["test_vbox_ub95"] = np.where(k >= n_box, 1.0, beta.ppf(0.95, k + 1, n_box - k))
    group = [g for g in args.group.split(",") if g in sr.columns]
    metrics = [m for m in MAIN_METRICS + ["test_vbox_ub95", "test_cert_frac"]
               if m in sr.columns and sr[m].notna().any()]

    table = _order(summary_table(sr, metrics, group))
    if sel is not None and len(sel):
        sr_lam = sr.groupby(group, dropna=False)["lam"].first().reset_index()
        table = table.merge(sr_lam, on=group, how="left")
        table.loc[~table["method"].isin(["pairwise", "grad_data", "grad_mixup", "grad_box",
                                         "grad_box_server", "cegis"]), "lam"] = np.nan
    (out / "main_table.md").write_text(_md(table), encoding="utf-8")
    (out / "main_table.tex").write_text(table.to_latex(index=False).replace("±", r"$\pm$"), encoding="utf-8")
    print(_md(table))

    for metric in ["test_auc", "test_bal_acc", "test_vr_grad_box", "test_vr_grad"]:
        pv = paired_vs_fedavg(sr, metric)
        if len(pv):
            pv.to_csv(out / f"paired_{metric}.csv", index=False)

    # ---------- dose-response: box violation vs. lambda at MATCHED lambda (no selection involved)
    pen = df[(df["partition"] != "central") & df["method"].isin(["pairwise", "grad_data", "grad_box", "cegis"])]
    if len(pen):
        dsets = sorted(pen["dataset"].unique())
        fig, axes = plt.subplots(1, len(dsets), figsize=(3.0 * len(dsets), 3.0), sharey=True)
        axes = np.atleast_1d(axes)
        fed_v = df[(df["partition"] != "central") & (df["method"] == "fedavg")].groupby("dataset")["test_vr_grad_box"].mean()
        rows = []
        for ax, ds in zip(axes, dsets):
            for m in ["pairwise", "grad_data", "grad_box", "cegis"]:
                s = pen[(pen["dataset"] == ds) & (pen["method"] == m)]
                if not len(s):
                    continue
                g = s.groupby("lam")["test_vr_grad_box"].agg(["mean", "std", "count"]).reset_index()
                ax.errorbar(g["lam"], g["mean"].clip(lower=5e-4), yerr=g["std"], marker="o", ms=3, capsize=2,
                            label=m)
                for _, r in g.iterrows():
                    rows.append({"dataset": ds, "method": m, "lam": r["lam"], "vbox_mean": r["mean"],
                                 "vbox_std": r["std"], "n": int(r["count"])})
            if ds in fed_v:
                ax.axhline(max(fed_v[ds], 5e-4), color="k", ls="--", lw=0.8, label="fedavg")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(ds)
            ax.set_xlabel("λ")
            ax.grid(alpha=0.3, which="both")
        axes[0].set_ylabel("violated fraction of box (floor 5e-4)")
        axes[-1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "lambda_curves.png", dpi=150)
        plt.close(fig)
        pd.DataFrame(rows).to_csv(out / "lambda_curves.csv", index=False)

    # ---------- legacy random-pair MVR vs. ceteris-paribus box violation, every run (Fig. 5)
    fed = df[df["partition"] != "central"]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for m in METHOD_ORDER:
        s = fed[fed["method"] == m]
        if len(s):
            ax.scatter(s["test_vr_grad_box"], s["test_mvr_legacy"], s=10, alpha=0.6, label=m)
    ax.set_xlabel("violated fraction of input box (ceteris paribus)")
    ax.set_ylabel("legacy random-pair MVR")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(out / "mvr_vs_vbox.png", dpi=150)
    plt.close(fig)
    lines = []
    for ds, s in fed.groupby("dataset"):   # within-dataset: MVR levels differ a lot between datasets
        rho = s[["test_vr_grad_box", "test_mvr_legacy"]].corr(method="spearman").iloc[0, 1]
        lines.append(f"{ds}: Spearman rho(V_box, legacy MVR) = {rho:.3f} over {len(s)} runs")
    (out / "mvr_vs_vbox.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- plots per setting: trade-off over all lambdas, and convergence of selected runs
    for setting, sub_all in df.groupby("setting"):
        tag = setting.split("|")[0] + "_" + setting.split("|")[-1]
        a = sub_all.groupby(["method", "lam"])[["val_auc", "val_vr_grad_box"]].mean().reset_index()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for m in METHOD_ORDER:
            s = a[a["method"] == m].sort_values("lam")
            if len(s):
                ax.plot(s["val_vr_grad_box"], s["val_auc"], "o-", label=m, ms=4)
        ax.set_xlabel("validation violation rate on box (lower = better)")
        ax.set_ylabel("validation AUC")
        ax.set_title(tag)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"tradeoff_{tag}.png", dpi=150)
        plt.close(fig)

        sub = sr[sr["setting"] == setting]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for m in METHOD_ORDER:
            s = sub[sub["method"] == m]
            if not len(s):
                continue
            hist = [pd.DataFrame(h) for h in s["history"]]
            H = pd.concat(hist).groupby("round")[["test_auc", "test_vr_grad_box"]].mean()
            axes[0].plot(H.index, H["test_auc"], label=m)
            axes[1].plot(H.index, H["test_vr_grad_box"], label=m)
        axes[0].set_ylabel("test AUC")
        axes[1].set_ylabel("violation rate on box")
        for ax in axes:
            ax.set_xlabel("round")
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=7)
        fig.suptitle(tag)
        fig.tight_layout()
        fig.savefig(out / f"convergence_{tag}.png", dpi=150)
        plt.close(fig)
    print(f"\nwrote tables, paired tests and plots to {out}")


if __name__ == "__main__":
    main()
