"""Generate every figure and table used in the paper from results/ (no number is typed by hand).

python scripts/paper_figures.py
Outputs: paper_assets/figs/*.pdf and paper_assets/tables/*.tex
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fedmono.results import load_results, select_lambda, selected_runs  # noqa: E402

FIGS = ROOT / "paper_assets" / "figs"
TABS = ROOT / "paper_assets" / "tables"
FIGS.mkdir(parents=True, exist_ok=True)
TABS.mkdir(parents=True, exist_ok=True)

DS = ["synthetic", "adult", "compas", "german", "heart", "acs_income"]
DS_NAME = {"synthetic": "Synthetic", "adult": "Adult", "compas": "COMPAS", "german": "German",
           "heart": "Heart", "acs_income": "ACS Income"}
METH = ["fedavg", "pairwise", "grad_data", "grad_box", "cegis", "mono_arch"]
METH_APPX = ["grad_mixup", "grad_box_server"]
M_NAME = {"fedavg": "FedAvg", "pairwise": "Pairwise", "grad_data": "Grad-Data",
          "grad_mixup": "Grad-Mixup", "grad_box": "Grad-Box", "grad_box_server": "Grad-Box + server",
          "cegis": "CEGIS-FL", "mono_arch": "MonoNet"}
COLOR = {"fedavg": "#444444", "pairwise": "#E69F00", "grad_data": "#56B4E9", "grad_box": "#009E73",
         "cegis": "#D55E00", "mono_arch": "#CC79A7", "grad_mixup": "#0072B2", "grad_box_server": "#999999"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def _save(fig, name: str) -> None:
    """Vector PDF for the paper + PNG preview (figs/_preview) for quick visual checks."""
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    (FIGS / "_preview").mkdir(exist_ok=True)
    fig.savefig(FIGS / "_preview" / f"{name}.png", dpi=160, bbox_inches="tight")


N_BOX = {"value": 2000}   # box sample size behind test_vr_grad_box in the selected runs


def load_main():
    """Selected runs use the FRESH independent box evaluation (scripts/fresh_box_eval.py) when it
    exists, so reported violations and Clopper--Pearson bounds are free of selection bias."""
    df = load_results("main", with_history=True)
    sel = select_lambda(df)
    sr = selected_runs(df, sel)
    fresh = ROOT / "results" / "main" / "analysis" / "fresh_box.csv"
    if fresh.exists():
        fb = pd.read_csv(fresh)[["run_id", "fresh_vbox", "fresh_vperturb", "n_fresh"]]
        sr = sr.merge(fb, on="run_id", how="left")
        missing = sr["fresh_vbox"].isna().sum()
        if missing:
            raise SystemExit(f"{missing} selected runs lack a fresh evaluation; rerun fresh_box_eval.py")
        sr["test_vr_grad_box_inrun"] = sr["test_vr_grad_box"]
        sr["test_vr_grad_box"] = sr["fresh_vbox"]
        sr["test_vr_perturb_box"] = sr["fresh_vperturb"]
        N_BOX["value"] = int(sr["n_fresh"].iloc[0])
        print(f"using fresh box evaluation (N={N_BOX['value']}) for {len(sr)} selected runs")
    return df, sel, sr


# ---------------------------------------------------------------------------------------- tables
def _cell(s: pd.Series, scale: float = 1.0, digits: int = 1) -> tuple[float, str]:
    mu, sd = s.mean() * scale, s.std(ddof=1) * scale
    return mu, f"{mu:.{digits}f}{{\\scriptsize$\\pm${sd:.{digits}f}}}"


def table_results(sr: pd.DataFrame) -> None:
    fed = sr[sr["partition"] != "central"]
    cen = sr[sr["partition"] == "central"]
    for metric, scale, digits, fname, best in [("test_vr_grad_box", 100, 1, "tab_violation.tex", "min"),
                                               ("test_auc", 1, 3, "tab_auc.tex", None)]:
        lines = [r"\begin{tabular}{l" + "c" * len(DS) + "}", r"\toprule",
                 "Method & " + " & ".join(DS_NAME[d] for d in DS) + r" \\", r"\midrule"]
        cells = {}
        for m in METH:
            for d in DS:
                s = fed[(fed["method"] == m) & (fed["dataset"] == d)][metric]
                cells[(m, d)] = _cell(s, scale, digits) if len(s) else (np.nan, "--")
        for m in METH:
            row = []
            for d in DS:
                mu, txt = cells[(m, d)]
                if best == "min":
                    col_min = min(cells[(mm, d)][0] for mm in METH if mm != "mono_arch")
                    if m != "mono_arch" and np.isclose(mu, col_min):
                        txt = r"\textbf{" + txt.split("{")[0] + "}" + "{" + "{".join(txt.split("{")[1:])
                row.append(txt)
            lines.append(f"{M_NAME[m]} & " + " & ".join(row) + r" \\")
            if m == "cegis":
                lines.append(r"\midrule")
        lines.append(r"\midrule")
        for m in ["fedavg", "mono_arch"]:
            row = []
            for d in DS:
                s = cen[(cen["method"] == m) & (cen["dataset"] == d)][metric]
                row.append(_cell(s, scale, digits)[1] if len(s) else "--")
            lines.append(f"{M_NAME[m]} (centralized) & " + " & ".join(row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TABS / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_lambda(sel: pd.DataFrame, sr: pd.DataFrame) -> None:
    s = sr[(sr["partition"] != "central") & sr["method"].isin(["pairwise", "grad_data", "grad_box", "cegis"])]
    lam = s.groupby(["method", "dataset"])["lam"].first().unstack()
    lines = [r"\begin{tabular}{l" + "c" * len(DS) + "}", r"\toprule",
             "Method & " + " & ".join(DS_NAME[d] for d in DS) + r" \\", r"\midrule"]
    for m in ["pairwise", "grad_data", "grad_box", "cegis"]:
        lines.append(f"{M_NAME[m]} & " + " & ".join(f"{lam.loc[m, d]:g}" for d in DS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABS / "tab_lambda.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_cost(sr: pd.DataFrame) -> None:
    fed = sr[sr["partition"] != "central"]
    base = fed[fed["method"] == "fedavg"].groupby("dataset")["wall_time_s"].mean()
    lines = [r"\begin{tabular}{l" + "c" * len(DS) + "}", r"\toprule",
             "Method & " + " & ".join(DS_NAME[d] for d in DS) + r" \\", r"\midrule"]
    for m in METH:
        t = fed[fed["method"] == m].groupby("dataset")["wall_time_s"].mean()
        lines.append(f"{M_NAME[m]} & " + " & ".join(f"{t[d] / base[d]:.1f}$\\times$" for d in DS) + r" \\")
    lines += [r"\midrule", "FedAvg (s per run) & " + " & ".join(f"{base[d]:.0f}" for d in DS) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (TABS / "tab_cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _grid_table(rows: list[tuple[str, dict]], fname: str) -> None:
    lines = [r"\begin{tabular}{l" + "c" * len(DS) + "}", r"\toprule",
             " & " + " & ".join(DS_NAME[d] for d in DS) + r" \\", r"\midrule"]
    for name, cells in rows:
        if name == "---":
            lines.append(r"\midrule")
            continue
        lines.append(f"{name} & " + " & ".join(cells.get(d, "--") for d in DS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABS / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


def tables_appendix(df: pd.DataFrame, sr: pd.DataFrame) -> None:
    fed = sr[sr["partition"] != "central"]
    # threshold metrics at the selected lambda
    rows = []
    for metric, label in [("test_bal_acc", "bal.\\ acc."), ("test_f1", "F1")]:
        for m in METH:
            s = fed[fed["method"] == m]
            rows.append((f"{M_NAME[m]} ({label})",
                         {d: _cell(s[s["dataset"] == d][metric], 1, 3)[1] for d in DS if len(s[s["dataset"] == d])}))
        rows.append(("---", {}))
    _grid_table(rows[:-1], "tab_threshold.tex")
    # pairwise: validation AUC change vs FedAvg and violated fraction, per lambda
    all_fed = df[df["partition"] != "central"]
    fa = all_fed[all_fed["method"] == "fedavg"].groupby("dataset")["val_auc"].mean()
    p = all_fed[all_fed["method"] == "pairwise"].groupby(["lam", "dataset"]).agg(
        a=("val_auc", "mean"), v=("test_vr_grad_box", "mean"))
    rows = []
    for lam in sorted(p.index.get_level_values(0).unique()):
        rows.append((f"$\\lambda={lam:g}$",
                     {d: f"{p.loc[(lam, d), 'a'] - fa[d]:+.3f} / {100 * p.loc[(lam, d), 'v']:.1f}"
                      for d in DS if (lam, d) in p.index}))
    _grid_table(rows, "tab_pairwise.tex")
    # variants that did not help, at their selected lambda
    rows = []
    for m in ["grad_data", "grad_mixup", "grad_box", "grad_box_server"]:
        s = fed[fed["method"] == m]
        rows.append((M_NAME[m], {d: _cell(s[s["dataset"] == d]["test_vr_grad_box"], 100, 1)[1]
                                 for d in DS if len(s[s["dataset"] == d])}))
    _grid_table(rows, "tab_variants.tex")
    # last-round instead of validation-selected checkpoint
    rows = []
    for m in METH:
        s = fed[fed["method"] == m]
        rows.append((M_NAME[m], {d: _cell(s[s["dataset"] == d]["last_test_vr_grad_box"], 100, 1)[1]
                                 for d in DS if len(s[s["dataset"] == d])}))
    _grid_table(rows, "tab_lastround.tex")


def table_vp(sr: pd.DataFrame) -> None:
    """Violations on TEST DATA points (V_P), at the selected lambda."""
    fed = sr[sr["partition"] != "central"]
    rows = []
    for m in METH:
        s = fed[fed["method"] == m]
        rows.append((M_NAME[m], {d: _cell(s[s["dataset"] == d]["test_vr_grad"], 100, 2)[1]
                                 for d in DS if len(s[s["dataset"] == d])}))
    _grid_table(rows, "tab_vp.tex")


def table_clip(sr: pd.DataFrame) -> None:
    """Violations on the data-supported box (numeric features clipped to test-data 1-99% quantiles)."""
    f = ROOT / "results" / "main" / "analysis" / "fresh_box_clip0.01.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)[["run_id", "fresh_vbox"]].rename(columns={"fresh_vbox": "clip_vbox"})
    s = sr[sr["partition"] != "central"].merge(c, on="run_id", how="inner")
    rows = []
    for m in METH:
        t = s[s["method"] == m]
        rows.append((M_NAME[m], {d: _cell(t[t["dataset"] == d]["clip_vbox"], 100, 2)[1]
                                 for d in DS if len(t[t["dataset"] == d])}))
    _grid_table(rows, "tab_clip.tex")


def table_magnitude(sr: pd.DataFrame) -> None:
    """Magnitude-aware violations on fresh box samples: violated fraction at tau = 0.01 and 0.1."""
    f = ROOT / "results" / "main" / "analysis" / "fresh_box_mag.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)[["run_id", "fresh_v_tau1e-2", "fresh_v_tau1e-1", "fresh_neg_slope"]]
    s = sr[sr["partition"] != "central"].merge(c, on="run_id", how="inner")
    rows = []
    for col, lab in [("fresh_v_tau1e-2", r"$\tau=0.01$"), ("fresh_v_tau1e-1", r"$\tau=0.1$")]:
        for m in ["fedavg", "pairwise", "grad_data", "grad_box", "cegis"]:
            t = s[s["method"] == m]
            rows.append((f"{M_NAME[m]} ({lab})", {d: _cell(t[t["dataset"] == d][col], 100, 2)[1]
                                                    for d in DS if len(t[t["dataset"] == d])}))
        rows.append(("---", {}))
    _grid_table(rows[:-1], "tab_magnitude.tex")


def table_auc_ci(sr: pd.DataFrame, margin: float = 0.01) -> None:
    """Paired AUC difference vs FedAvg: mean, 95% CI and TOST equivalence p-value (margin +-0.01)."""
    from scipy import stats

    fed = sr[sr["partition"] != "central"]
    rows, n_equiv, n_tot = [], 0, 0
    for m in [mm for mm in METH if mm != "fedavg"]:
        cells = {}
        for d in DS:
            b = fed[(fed["method"] == "fedavg") & (fed["dataset"] == d)].set_index("seed")["test_auc"]
            a = fed[(fed["method"] == m) & (fed["dataset"] == d)].set_index("seed")["test_auc"]
            c = a.index.intersection(b.index)
            diff = (a[c] - b[c]).values
            n = len(diff)
            mu, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
            t = stats.t.ppf(0.975, n - 1)
            p_lo = stats.t.sf((mu + margin) / se, n - 1) if se > 0 else 0.0   # H0: diff <= -margin
            p_hi = stats.t.cdf((mu - margin) / se, n - 1) if se > 0 else 0.0  # H0: diff >= +margin
            p_tost = max(p_lo, p_hi)
            n_tot += 1
            n_equiv += p_tost < 0.05
            mark = "" if p_tost < 0.05 else r"$^\dagger$"
            cells[d] = f"{mu:+.3f} [{mu - t * se:+.3f}, {mu + t * se:+.3f}]{mark}"
        rows.append((M_NAME[m], cells))
    _grid_table(rows, "tab_auc_ci.tex")
    with open(TABS / "numbers.tex", "a", encoding="utf-8") as f:
        f.write(f"\\newcommand{{\\nEquiv}}{{{n_equiv}}}\n\\newcommand{{\\nEquivTot}}{{{n_tot}}}\n")


def table_shift(df: pd.DataFrame, lam_box: float = 10.0, B: int = 2000, seed: int = 0) -> None:
    """lambda-efficiency: lambda that Grad-Data needs to match Grad-Box's violation at lam_box,
    by log-log interpolation over the lambda grid, with a seed bootstrap (95% CI).
    '>' marks a lower bound (Grad-Data never reaches the level within the grid)."""
    rng = np.random.default_rng(seed)
    fed = df[df["partition"] != "central"]
    out = {}
    for d in DS:
        s = fed[fed["dataset"] == d]
        data = {lam: g["test_vr_grad_box"].values for lam, g in s[s["method"] == "grad_data"].groupby("lam")}
        box = s[(s["method"] == "grad_box") & (s["lam"] == lam_box)]["test_vr_grad_box"].values
        lams = sorted(data)

        def ratio(dmeans, target):
            lv = np.log(np.maximum(np.array(dmeans), 1e-4))
            tv = np.log(max(target, 1e-4))
            if tv < lv[-1]:
                return np.inf
            for i in range(len(lams) - 1):
                if lv[i] >= tv >= lv[i + 1] and lv[i] != lv[i + 1]:
                    w = (lv[i] - tv) / (lv[i] - lv[i + 1])
                    return float(np.exp(np.log(lams[i]) + w * (np.log(lams[i + 1]) - np.log(lams[i])))) / lam_box
            return np.nan

        point = ratio([data[l].mean() for l in lams], box.mean())
        boots = []
        for _ in range(B):
            dm = [rng.choice(data[l], len(data[l])).mean() for l in lams]
            bm = rng.choice(box, len(box)).mean()
            boots.append(ratio(dm, bm))
        boots = np.array(boots, dtype=float)
        fin = boots[np.isfinite(boots)]
        frac_inf = np.mean(np.isinf(boots))
        lo = np.nanpercentile(boots[~np.isnan(boots)], 2.5) if len(fin) else np.inf
        hi = np.inf if frac_inf > 0.025 else (np.nanpercentile(fin, 97.5) if len(fin) else np.inf)
        cap = f"$>\\!{lams[-1] / lam_box:g}$"          # Grad-Data never reaches the level within the grid
        fmt = lambda v: cap if not np.isfinite(v) else f"{v:.1f}"
        out[d] = (f"{fmt(point)} [{fmt(lo)}, {fmt(hi)}]" if np.isfinite(point)
                  else cap + f" [{fmt(lo)}, $\\infty$)")
    _grid_table([(r"$\lambda_{\mathrm{Data}}/\lambda_{\mathrm{Box}}$", out)], "tab_shift.tex")


def table_runs(df: pd.DataFrame) -> None:
    c = df.groupby(["dataset"]).agg(total=("run_id", "count"), central=("partition", lambda p: (p == "central").sum()),
                                    seeds=("seed", "nunique"))
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Task & runs & federated & centralized & seeds \\", r"\midrule"]
    for d in DS:
        r = c.loc[d]
        lines.append(f"{DS_NAME[d]} & {r.total} & {r.total - r.central} & {r.central} & {r.seeds}" + r" \\")
    lines += [r"\midrule", f"Total & {c.total.sum()} & {c.total.sum() - c.central.sum()} & {c.central.sum()} & " + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (TABS / "tab_runs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fig_convergence_all(sr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.8))
    for ax, d in zip(axes.ravel(), DS):
        sub = sr[(sr["dataset"] == d) & (sr["partition"] != "central")]
        for m in ["fedavg", "pairwise", "grad_data", "grad_box", "cegis", "mono_arch"]:
            s = sub[sub["method"] == m]
            if not len(s):
                continue
            H = pd.concat([pd.DataFrame(h) for h in s["history"]]).groupby("round")["test_vr_grad_box"].mean()
            ax.plot(H.index, H.values, color=COLOR[m], lw=1.1, label=M_NAME[m])
        ax.set_title(DS_NAME[d])
        ax.grid(alpha=0.3)
        ax.set_xlabel("round")
    axes[0, 0].set_ylabel("violated fraction")
    axes[1, 0].set_ylabel("violated fraction")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "convergence_all")


def table_ub(sr: pd.DataFrame) -> None:
    fed = sr[(sr["partition"] != "central") & sr["method"].isin(["grad_data", "grad_box", "cegis"])].copy()
    n = N_BOX["value"]
    k = np.round(fed["test_vr_grad_box"] * n)
    fed["ub"] = beta.ppf(0.95, k + 1, n - k)
    ub = fed.groupby(["method", "dataset"])["ub"].max().unstack() * 100
    lines = [r"\begin{tabular}{l" + "c" * len(DS) + "}", r"\toprule",
             "Method & " + " & ".join(DS_NAME[d] for d in DS) + r" \\", r"\midrule"]
    for m in ["grad_data", "grad_box", "cegis"]:
        lines.append(f"{M_NAME[m]} & " + " & ".join(f"{ub.loc[m, d]:.2f}" for d in DS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABS / "tab_ub95.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------- figures
def fig_convergence(sr: pd.DataFrame, ds: str = "adult", tag: str = "dirichlet") -> None:
    sub = sr[(sr["dataset"] == ds) & (sr["partition"] == tag)]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2))
    for m in METH:
        s = sub[sub["method"] == m]
        if not len(s):
            continue
        H = pd.concat([pd.DataFrame(h) for h in s["history"]]).groupby("round")
        mu = H[["test_auc", "test_vr_grad_box"]].mean()
        se = H[["test_auc", "test_vr_grad_box"]].std() / np.sqrt(len(s))   # standard error over seeds
        for ax, col in zip(axes, ["test_auc", "test_vr_grad_box"]):
            lo = (mu[col] - se[col]).clip(lower=0)
            ax.plot(mu.index, mu[col], color=COLOR[m], label=M_NAME[m], lw=1.2)
            ax.fill_between(mu.index, lo, mu[col] + se[col], color=COLOR[m], alpha=0.15, lw=0)
    axes[0].set_ylabel("test AUC")
    axes[1].set_ylabel("violated fraction of input box")
    for ax in axes:
        ax.set_xlabel("communication round")
        ax.grid(alpha=0.3)
    axes[1].legend(ncol=2, frameon=False)
    fig.tight_layout()
    _save(fig, f"convergence_{ds}")
    plt.close(fig)


def fig_lambda(df: pd.DataFrame) -> None:
    pen = df[(df["partition"] != "central")]
    fig, axes = plt.subplots(1, len(DS), figsize=(6.5, 1.9), sharey=True)
    floor = 5e-4
    for ax, d in zip(axes, DS):
        fv = pen[(pen["dataset"] == d) & (pen["method"] == "fedavg")]["test_vr_grad_box"].mean()
        ax.axhline(max(fv, floor), color=COLOR["fedavg"], ls="--", lw=0.8, label="FedAvg")
        for m in ["pairwise", "grad_data", "grad_box", "cegis"]:
            s = pen[(pen["dataset"] == d) & (pen["method"] == m)]
            g = s.groupby("lam")["test_vr_grad_box"].mean()
            ax.plot(g.index, g.clip(lower=floor), "o-", ms=2.5, lw=1.1, color=COLOR[m], label=M_NAME[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(DS_NAME[d])
        ax.set_xlabel(r"$\lambda$")
        ax.grid(alpha=0.3, which="major")
    axes[0].set_ylabel("violated fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "lambda_curves")
    plt.close(fig)


def fig_mvr(df: pd.DataFrame) -> None:
    fed = df[df["partition"] != "central"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0), sharey=False)
    for ax, d in zip(axes, ["adult", "compas", "acs_income"]):
        s = fed[fed["dataset"] == d]
        for m in METH:
            t = s[s["method"] == m]
            ax.scatter(t["test_vr_grad_box"], t["test_mvr_legacy"], s=6, alpha=0.7, color=COLOR[m],
                       label=M_NAME[m])
        rho = s[["test_vr_grad_box", "test_mvr_legacy"]].corr(method="spearman").iloc[0, 1]
        rho_txt = f"{rho:.2f}".replace("-0.00", "0.00")
        ax.set_title(f"{DS_NAME[d]} (Spearman $\\rho$ = {rho_txt})")
        ax.set_xlabel("violated fraction (ours)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("random-pair MVR")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04),
               markerscale=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "mvr_vs_vbox")
    plt.close(fig)


def fig_heterogeneity() -> None:
    try:
        df = load_results("heterogeneity")
    except Exception:
        return
    if not len(df):
        return
    spec = [("adult", "alpha", r"Dirichlet $\alpha$ (label skew; smaller = more skewed)", True),
            ("synthetic", "mix", r"mix (0 = each client owns one band of $x_1$; 1 = IID)", False)]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2))
    for ax, (d, col, lab, logx) in zip(axes, spec):
        s = df[df["dataset"] == d]
        for m in ["fedavg", "grad_data", "grad_box", "cegis", "mono_arch"]:
            t = s[s["method"] == m]
            if not len(t):
                continue
            g = t.groupby(col)["test_vr_grad_box"].agg(["mean", "std", "count"])
            se = g["std"] / np.sqrt(g["count"])
            ax.errorbar(g.index, g["mean"], yerr=[np.minimum(se, g["mean"]), se], marker="o", ms=3, lw=1.1,
                        capsize=2, color=COLOR[m], label=M_NAME[m])
        ax.set_title(DS_NAME[d])
        ax.set_xlabel(lab)
        ax.set_ylabel("violated fraction")
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "heterogeneity")
    plt.close(fig)


def numbers(df: pd.DataFrame, sr: pd.DataFrame) -> None:
    """Macros for numbers quoted in the text, so prose and results cannot drift apart."""
    fed = sr[sr["partition"] != "central"]
    out = []
    cnt = len(df)
    out.append(f"\\newcommand{{\\nRunsMain}}{{{cnt:,}}}")
    v = fed.groupby(["method", "dataset"])["test_vr_grad_box"].mean() * 100
    for d in DS:
        tag = d.replace("_", "")
        out.append(f"\\newcommand{{\\vFedAvg{tag}}}{{{v[('fedavg', d)]:.0f}}}")
    lc = df[(df["partition"] != "central")].groupby(["dataset", "lam", "method"])["test_vr_grad_box"].mean().unstack()
    lc = lc.dropna(subset=["cegis", "grad_box", "grad_data"])
    out.append(f"\\newcommand{{\\nCells}}{{{len(lc)}}}")
    out.append(f"\\newcommand{{\\nBoxBeatsData}}{{{int((lc.grad_box < lc.grad_data).sum())}}}")
    out.append(f"\\newcommand{{\\nCegisLeqBox}}{{{int((lc.cegis <= lc.grad_box).sum())}}}")
    (TABS / "numbers.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    df, sel, sr = load_main()
    numbers(df, sr)          # first: later tables append their own macros to numbers.tex
    table_results(sr)
    table_lambda(sel, sr)
    table_cost(sr)
    table_ub(sr)
    tables_appendix(df, sr)
    table_vp(sr)
    table_clip(sr)
    table_magnitude(sr)
    table_auc_ci(sr)
    table_shift(df)
    table_runs(df)
    fig_convergence_all(sr)
    fig_convergence(sr)
    fig_lambda(df)
    fig_mvr(df)
    fig_heterogeneity()
    print("figures:", sorted(p.name for p in FIGS.glob("*.pdf")))
    print("tables :", sorted(p.name for p in TABS.glob("*.tex")))


if __name__ == "__main__":
    main()
