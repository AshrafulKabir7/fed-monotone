"""Re-evaluate selected models on a FRESH, independent box sample.

Why: λ was selected on the violated fraction measured on the 2,000 fixed box points that are also used
for the in-run test metric (the box metric does not depend on the val/test split). Reporting and
certifying on those same points would be (mildly) selection-biased and would break the independence
assumption of the Clopper--Pearson certificate. Here every selected checkpoint is re-scored on N new
uniform box points drawn with a seed that was never used during training or selection.

python scripts/fresh_box_eval.py --exp main --n 10000 --workers 4
Writes results/<exp>/analysis/fresh_box.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FRESH_SEED = 99991   # not used anywhere in training, selection or the in-run metrics (2024)


def _eval(args):
    path, n, clip = args
    import dataclasses

    import numpy as np
    import torch

    torch.set_num_threads(1)
    from fedmono.experiment import load_run
    from fedmono.metrics import grad_violation, perturbation_violation

    R = load_run(path)
    space = R["space"]
    if clip > 0:
        # "data-supported" box: numeric bounds = [q, 1-q] quantiles of the (pooled) test inputs
        X = R["X_test"].numpy()
        lo, hi = space.lo.copy(), space.hi.copy()
        for j in space.numeric_idx:
            a, b = np.quantile(X[:, j], [clip, 1 - clip])
            lo[j], hi[j] = a, max(b, a + 1e-6)
        space = dataclasses.replace(space, lo=lo, hi=hi)
        R["space"] = space
    pts = space.sample_box(n, generator=torch.Generator().manual_seed(FRESH_SEED))
    g = grad_violation(R["model"], pts, R["rules"])
    p = perturbation_violation(R["model"], pts, R["rules"], R["space"])
    # magnitude-aware: mean negative slope, and violated fraction at stricter tolerances
    from fedmono.losses import signed_input_grads
    sg = torch.cat([signed_input_grads(R["model"], pts[i:i + 4096], R["rules"]) for i in range(0, n, 4096)])
    mag = {"fresh_neg_slope": float(torch.relu(-sg).mean()),
           "fresh_v_tau1e-2": float((sg < -1e-2).any(1).float().mean()),
           "fresh_v_tau1e-1": float((sg < -1e-1).any(1).float().mean())}
    cfg = R["config"]
    return {**mag, "run_id": R["record"]["run_id"], "n_fresh": n, "fresh_vbox": g["point_rate"],
            "fresh_k": int(round(g["point_rate"] * n)), "fresh_vperturb": p["point_rate"],
            "dataset": cfg["dataset"], "method": cfg["method"], "lam": cfg["lam"], "seed": cfg["seed"],
            "partition": cfg["partition"], "alpha": cfg["alpha"], "mix": cfg["mix"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="main")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--all", action="store_true", help="all runs, not only the validation-selected ones")
    ap.add_argument("--clip", type=float, default=0.0,
                    help="evaluate on the box clipped to [q, 1-q] test-data quantiles per numeric feature")
    ap.add_argument("--out_name", default="", help="alternative output csv name")
    args = ap.parse_args()

    from fedmono.results import load_results, select_lambda, selected_runs

    df = load_results(args.exp)
    runs = df if args.all else selected_runs(df, select_lambda(df))
    paths = [ROOT / "results" / args.exp / "runs" / f"{rid}.json" for rid in runs["run_id"]]
    out = ROOT / "results" / args.exp / "analysis" / (f"fresh_box_clip{args.clip:g}.csv" if args.clip > 0 else args.out_name if args.out_name
                                                      else "fresh_box.csv")
    done = set(pd.read_csv(out)["run_id"]) if out.exists() else set()
    todo = [p for p in paths if p.stem not in done]
    print(f"{len(paths)} selected runs, {len(todo)} to evaluate on {args.n} fresh box points", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_eval, (p, args.n, args.clip)) for p in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            rows.append(fu.result())
            if i % 25 == 0:
                print(f"[{i}/{len(todo)}]", flush=True)
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
