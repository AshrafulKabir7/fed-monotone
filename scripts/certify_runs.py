"""Offline certification of saved final models (after a sweep).

Re-certifies the runs that the analysis selected (validation-chosen lambda), with a larger
time budget than is affordable inside the sweep.

python scripts/certify_runs.py --exp main --seeds 0 1 2 --time_limit 120 --workers 4
Writes results/<exp>/analysis/certification.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _certify(args):
    path, time_limit = args
    import torch

    torch.set_num_threads(1)
    from fedmono.certify import certify_model
    from fedmono.experiment import load_run

    R = load_run(path)
    cfg = R["config"]
    cert = certify_model(R["model"], R["space"], R["rules"], time_limit=time_limit, engine="bab")
    rows = []
    names = R["space"].names
    if cert["by_construction"]:
        for m, _ in R["rules"]:
            rows.append({"verdict": "certified", "cert_volume": 1.0, "viol_volume": 0.0, "open_volume": 0.0,
                         "rule": names[m], "time": 0.0, "by_construction": True})
    else:
        for (m, _), r in zip(R["rules"], cert["rules"]):
            rows.append({"verdict": r["verdict"], "cert_volume": r["cert_volume"], "viol_volume": r["viol_volume"],
                         "open_volume": r["open_volume"], "rule": names[m], "time": r["time"],
                         "min_signed_grad_found": r.get("min_signed_grad"), "by_construction": False})
    for row in rows:
        row.update(run_id=R["record"]["run_id"], dataset=cfg["dataset"], partition=cfg["partition"],
                   method=cfg["method"], lam=cfg["lam"], seed=cfg["seed"], alpha=cfg["alpha"], mix=cfg["mix"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--time_limit", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--include_central", action="store_true")
    args = ap.parse_args()

    from fedmono.results import load_results, select_lambda, selected_runs

    df = load_results(args.exp)
    sel = select_lambda(df)
    sr = selected_runs(df, sel)
    sr = sr[sr["seed"].isin(args.seeds)]
    if not args.include_central:
        sr = sr[sr["partition"] != "central"]
    paths = [ROOT / "results" / args.exp / "runs" / f"{rid}.json" for rid in sr["run_id"]]
    print(f"certifying {len(paths)} models, {args.time_limit}s per rule", flush=True)

    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_certify, (p, args.time_limit)) for p in paths]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.extend(r)
            print(f"[{i}/{len(paths)}] {r[0]['dataset']} {r[0]['method']} s{r[0]['seed']}: "
                  + ", ".join(f"{x['rule']}={x['verdict']}({x['cert_volume']:.2f})" for x in r), flush=True)
    out = ROOT / "results" / args.exp / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "certification.csv", index=False)
    print(f"wrote {out / 'certification.csv'}")


if __name__ == "__main__":
    main()
