"""Resumable parallel sweeps from a YAML spec.

Spec format (see sweeps/*.yaml):

    exp_name: main                      # all runs go to results/<exp_name>/
    common: {rounds: 60, certify_final: false}
    datasets: [configs/adult_dirichlet.yaml, configs/heart_natural.yaml]
    grid:                               # each entry is expanded as a Cartesian product
      - {method: fedavg}
      - {method: [grad_data, grad_box], lam: [0.1, 1.0, 10.0]}
    seeds: [0, 1, 2, 3, 4]

Job config = dataset YAML <- common <- grid entry <- {seed, exp_name}. Runs whose run_id already
exists in results/<exp_name>/runs/ are skipped, so an interrupted sweep can simply be restarted.

python scripts/sweep.py sweeps/main.yaml --workers 11
python scripts/sweep.py sweeps/main.yaml --dry-run
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# rough relative cost per run, used only to schedule the slowest jobs first
COST = {"acs_income": 6, "adult": 6, "synthetic": 3, "compas": 2, "german": 1, "heart": 1}
METHOD_COST = {"fedavg": 1, "mono_arch": 1, "pairwise": 1.2, "grad_data": 2, "grad_mixup": 2.5,
               "grad_box": 2.5, "grad_box_server": 3, "cegis": 3, "grad_boxonly": 2.5, "grad_data2x": 2.5}


def _expand(entry: dict):
    keys = list(entry)
    vals = [v if isinstance(v, list) and k not in ("hidden", "mono_points") else [v] for k, v in entry.items()]
    # allow explicit list-of-lists for list-valued keys, e.g. hidden: [[32,32],[64,64]]
    for i, k in enumerate(keys):
        if k in ("hidden", "mono_points") and isinstance(entry[k], list) and entry[k] and isinstance(entry[k][0], list):
            vals[i] = entry[k]
    for combo in itertools.product(*vals):
        yield dict(zip(keys, combo))


def build_jobs(spec: dict):
    from fedmono.experiment import resolve_config, run_id

    jobs = []
    for ds_path in spec["datasets"]:
        with open(ROOT / ds_path, encoding="utf-8") as f:
            ds_cfg = yaml.safe_load(f)
        for entry in spec["grid"]:
            for g in _expand(entry):
                for seed in spec.get("seeds", [0]):
                    cfg = dict(ds_cfg)
                    cfg.update(spec.get("common", {}))
                    cfg.update(g)
                    cfg["seed"] = seed
                    cfg["exp_name"] = spec["exp_name"]
                    full = resolve_config(cfg)
                    jobs.append((run_id(full), cfg, full))
    # dedupe (e.g. lam is irrelevant for fedavg but may be swept)
    seen, out = set(), []
    for rid, cfg, full in jobs:
        if rid not in seen:
            seen.add(rid)
            out.append((rid, cfg, full))
    return out


def _worker(cfg):
    import torch

    torch.set_num_threads(1)
    from fedmono.experiment import run

    t = time.time()
    try:
        rec = run(cfg, verbose=False)
        f = rec["final"]
        return True, (f"{cfg['dataset']:10s} {cfg.get('partition', ''):12s} {cfg['method']:15s} "
                      f"lam={cfg.get('lam', '-')!s:5s} s{cfg['seed']}  auc={f['test_auc']:.4f} "
                      f"bacc={f['test_bal_acc']:.4f} vr_box={f['test_vr_grad_box']:.4f} ({time.time() - t:.0f}s)")
    except Exception:
        return False, f"FAILED {cfg}\n{traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    with open(args.spec, encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    jobs = build_jobs(spec)
    out_dir = ROOT / spec.get("common", {}).get("out_dir", "results") / spec["exp_name"]
    done = {p.stem for p in (out_dir / "runs").glob("*.json")} if (out_dir / "runs").exists() else set()
    todo = [j for j in jobs if j[0] not in done]
    todo.sort(key=lambda j: -COST.get(j[2]["dataset"], 2) * METHOD_COST.get(j[2]["method"], 2)
              * j[2]["rounds"] * (2 if j[2]["partition"] == "central" else 1))
    print(f"{len(jobs)} jobs in spec, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if args.dry_run:
        for _, cfg, _ in todo[:40]:
            print("  ", {k: cfg[k] for k in ("dataset", "method", "seed") if k in cfg},
                  {k: cfg[k] for k in ("lam", "partition", "alpha", "mix") if k in cfg})
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "sweep.log", "a", encoding="utf-8")
    t0 = time.time()
    n_ok = n_fail = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_worker, cfg) for _, cfg, _ in todo]
        for fu in as_completed(futs):
            ok, msg = fu.result()
            n_ok += ok
            n_fail += not ok
            line = f"[{n_ok + n_fail}/{len(todo)} | {(time.time() - t0) / 60:.1f} min] {msg}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
    print(f"done: {n_ok} ok, {n_fail} failed, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
