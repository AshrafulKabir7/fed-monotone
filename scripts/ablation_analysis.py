"""Analysis of the ablations (E1: location vs. number of penalty points; E3: centralized).

All comparisons are at MATCHED lambda and paired by seed (same partition and initialisation), using the
in-run evaluation (2,000 box samples, test points); no lambda selection is involved.

python scripts/ablation_analysis.py
Writes paper_assets/tables/tab_ablation.tex, tab_central.tex and appends macros to numbers.tex
(run AFTER scripts/paper_figures.py, which rewrites numbers.tex).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fedmono.results import load_results  # noqa: E402

TABS = ROOT / "paper_assets" / "tables"
DS = ["synthetic", "adult", "compas", "german", "heart", "acs_income"]
DS_NAME = {"synthetic": "Synthetic", "adult": "Adult", "compas": "COMPAS", "german": "German",
           "heart": "Heart", "acs_income": "ACS Income"}
NAME = {"grad_data": "Grad-Data ($B$)", "grad_data2x": r"Grad-Data$\times$2 ($B$ + 64 data)",
        "grad_box": "Grad-Box ($B$ + 64 box)", "grad_boxonly": "Box-only (64 box)", "cegis": "CEGIS-FL"}


def _tex(name: str) -> str:
    """TeX macro names cannot contain digits."""
    return name.replace("100", "Hundred").replace("10", "Ten").replace("2", "Two")


def cell(s: pd.Series, scale=100.0, d=2) -> str:
    if not len(s):
        return "--"
    return f"{s.mean() * scale:.{d}f}"


def main():
    main_df = load_results("main")
    abl = load_results("ablations")
    allr = pd.concat([main_df, abl], ignore_index=True)
    fed = allr[allr["partition"] != "central"]
    cen = allr[allr["partition"] == "central"]

    # ---------------- E1: location vs. count, matched lambda
    rows, macros = [], []
    for lam in [10.0, 100.0]:
        for metric, mlab in [("test_vr_grad_box", r"$\Vol_\U$"), ("test_vr_grad", r"$\Vol_P$")]:
            for m in ["grad_data", "grad_data2x", "grad_box", "grad_boxonly"]:
                s = fed[(fed["method"] == m) & (fed["lam"] == lam)]
                rows.append(f"{NAME[m]}, {mlab}, $\\lambda={lam:g}$ & " +
                            " & ".join(cell(s[s["dataset"] == d][metric]) for d in DS) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    head = [r"\begin{tabular}{l" + "c" * len(DS) + "}", r"\toprule",
            " & " + " & ".join(DS_NAME[d] for d in DS) + r" \\", r"\midrule"]
    (TABS / "tab_ablation.tex").write_text("\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n",
                                          encoding="utf-8")

    # paired seed-level counts at matched lambda: Grad-Box vs Grad-Data2x (same number of points)
    def paired(a, b, metric, lam):
        A = fed[(fed["method"] == a) & (fed["lam"] == lam)].set_index(["dataset", "seed"])[metric]
        Bv = fed[(fed["method"] == b) & (fed["lam"] == lam)].set_index(["dataset", "seed"])[metric]
        c = A.index.intersection(Bv.index)
        return int((A[c] < Bv[c]).sum()), int((A[c] > Bv[c]).sum()), len(c)

    out = {}
    for lam in [10.0, 100.0]:
        for a, b, tag in [("grad_box", "grad_data2x", "BoxVsDataTwo"), ("grad_boxonly", "grad_data2x", "BoxOnlyVsDataTwo"),
                          ("grad_data2x", "grad_data", "DataTwoVsData")]:
            for metric, mt in [("test_vr_grad_box", "U"), ("test_vr_grad", "P")]:
                lt, gt, n = paired(a, b, metric, lam)
                key = f"{tag}{mt}{int(lam)}"
                out[key] = (lt, gt, n)
                macros.append(f"\\newcommand{{\\ab{_tex(key)}}}{{{lt}/{n}}}")
    # AUC sanity for the new variants (mean diff to FedAvg, matched seeds)
    fa = fed[fed["method"] == "fedavg"].set_index(["dataset", "seed"])["test_auc"]
    for m in ["grad_data2x", "grad_boxonly"]:
        s = fed[(fed["method"] == m) & (fed["lam"] == 100.0)].set_index(["dataset", "seed"])["test_auc"]
        c = s.index.intersection(fa.index)
        d = (s[c] - fa[c])
        macros.append(f"\\newcommand{{\\aucmax{_tex(m.replace('_', ''))}}}{{{d.abs().groupby(level=0).mean().max():.3f}}}")

    # ---------------- E3: centralized penalties vs federated, lambda = 100
    rows = []
    for part, frame, plab in [("federated", fed, "fed."), ("central", cen, "central")]:
        for m in ["grad_data", "grad_box", "cegis"]:
            s = frame[(frame["method"] == m) & (frame["lam"] == 100.0)]
            rows.append(f"{NAME[m]} ({plab}) & " + " & ".join(cell(s[s["dataset"] == d]["test_vr_grad_box"]) for d in DS) + r" \\")
        rows.append(r"\midrule")
    s_fa = cen[cen["method"] == "fedavg"]
    rows.append("FedAvg (central) & " + " & ".join(cell(s_fa[s_fa["dataset"] == d]["test_vr_grad_box"]) for d in DS) + r" \\")
    (TABS / "tab_central.tex").write_text("\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n",
                                          encoding="utf-8")
    # central: box < data counts per seed
    A = cen[(cen["method"] == "grad_box") & (cen["lam"] == 100.0)].set_index(["dataset", "seed"])["test_vr_grad_box"]
    Bv = cen[(cen["method"] == "grad_data") & (cen["lam"] == 100.0)].set_index(["dataset", "seed"])["test_vr_grad_box"]
    c = A.index.intersection(Bv.index)
    macros.append(f"\\newcommand{{\\cenBoxLtData}}{{{int((A[c] < Bv[c]).sum())}/{len(c)}}}")
    with open(TABS / "numbers.tex", "a", encoding="utf-8") as f:
        f.write("\n".join(macros) + "\n")

    # console summary
    print("E1 seed-level counts (a<b / a>b / n):")
    for k, v in out.items():
        print(f"  {k}: {v}")
    print("E3 central Grad-Box < Grad-Data (V_U, lambda=100):", int((A[c] < Bv[c]).sum()), "/", len(c))
    for name in ["tab_ablation.tex", "tab_central.tex"]:
        print("\n", (TABS / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
