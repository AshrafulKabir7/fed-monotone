"""Run one config or a sweep.

Examples
--------
python scripts/run_experiment.py --config configs/smoke.yaml
python scripts/run_experiment.py --config configs/synthetic_skew.yaml \
    --set method=fedavg,pairwise,grad_data,grad_box,mono_arch --set lam=0.1,1.0 --seeds 0 1 2 --workers 6

``--set key=v1,v2`` values are parsed as YAML, comma-separated values form a Cartesian
sweep (use ``key=[a,b]`` with brackets to pass a list as ONE value).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_set(items):
    sweep = {}
    for it in items or []:
        key, val = it.split("=", 1)
        if val.startswith("[") or val.startswith("{"):
            sweep[key] = [yaml.safe_load(val)]
        else:
            sweep[key] = [yaml.safe_load(v) for v in val.split(",")]
    return sweep


def _worker(cfg):
    import torch

    torch.set_num_threads(1)
    from fedmono.experiment import run

    rec = run(cfg, verbose=False)
    f = rec["final"]
    return (f"{cfg.get('dataset')}|{cfg.get('method')}|lam={cfg.get('lam', '-')}|s{cfg['seed']}: "
            f"auc={f['test_auc']:.4f} vr_grad={f['test_vr_grad']:.4f} vr_box={f['test_vr_grad_box']:.4f} "
            f"cert={f['test_cert_frac']} ({rec['wall_time_s']:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", default=[], help="YAML file(s), later ones override")
    ap.add_argument("--set", action="append", help="key=value[,value2,...]")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    base = {}
    for c in args.config:
        with open(c, encoding="utf-8") as f:
            base.update(yaml.safe_load(f) or {})
    sweep = parse_set(args.set)
    keys = list(sweep)
    jobs = []
    for combo in itertools.product(*[sweep[k] for k in keys]) if keys else [()]:
        for s in args.seeds:
            cfg = dict(base)
            cfg.update(dict(zip(keys, combo)))
            cfg["seed"] = s
            jobs.append(cfg)
    print(f"{len(jobs)} run(s)")

    if args.workers <= 1:
        from fedmono.experiment import run

        for cfg in jobs:
            run(cfg)
    else:
        with ProcessPoolExecutor(args.workers) as ex:
            futs = [ex.submit(_worker, c) for c in jobs]
            for fu in as_completed(futs):
                print(fu.result(), flush=True)


if __name__ == "__main__":
    main()
