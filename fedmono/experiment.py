"""One experiment = one (config, seed). Produces a JSON record and a summary.csv row."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .certify import certify_model
from .data import load_dataset
from .fl import Client, fedavg, server_mono_step, update_cex_pool
from .metrics import evaluate
from .models import build_model
from .partition import make_partition, split_client
from .preprocess import FederatedPreprocessor, client_statistics
from .utils import PROJECT_ROOT, dump_json, get_device, set_seed, to_jsonable

DEFAULTS: Dict = {
    # data / federation
    "dataset": "synthetic", "dataset_kwargs": {},
    "partition": "dirichlet", "n_clients": 10, "alpha": 0.3, "skew_feature": None, "mix": 0.0,
    "min_client_size": 20, "val_frac": 0.1, "test_frac": 0.2, "client_frac": 1.0,
    # model / optimisation
    "model": "mlp", "hidden": [64, 64], "rounds": 50, "local_epochs": 1, "batch_size": 64,
    "lr": 1e-3, "optimizer": "adam", "fedprox_mu": 0.0,
    # monotonicity
    "method": "fedavg", "mono": "none", "lam": 0.0, "margin": 0.0, "mono_points": ["data"], "n_box": 64,
    "server_steps": 0, "server_lam": 1.0, "server_mu": 10.0, "server_lr": 1e-3, "server_n_box": 512,
    "cex_every": 0, "cex_per_rule": 8, "cex_jitter": 8, "cex_pool_max": 2048,
    # evaluation
    "eval_every": 5, "eval_box_n": 2000, "select": "best_val", "certify_final": True, "certify_engine": "bab",
    "certify_time_limit": 30.0,
    # bookkeeping
    "seed": 0, "device": "cpu", "out_dir": "results", "exp_name": "default", "bound_epsilon": None,
}

METHOD_PRESETS: Dict[str, Dict] = {
    "fedavg":          {"mono": "none", "model": "mlp"},
    "pairwise":        {"mono": "pairwise", "lam": 1.0, "model": "mlp"},          # random-pair hinge baseline (ablation)
    "grad_data":       {"mono": "grad", "lam": 1.0, "mono_points": ["data"], "model": "mlp"},
    "grad_mixup":      {"mono": "grad", "lam": 1.0, "mono_points": ["data", "mixup"], "model": "mlp"},
    "grad_box":        {"mono": "grad", "lam": 1.0, "mono_points": ["data", "box"], "model": "mlp"},
    "grad_box_server": {"mono": "grad", "lam": 1.0, "mono_points": ["data", "box"], "model": "mlp",
                        "server_steps": 5},
    "cegis":           {"mono": "grad", "lam": 1.0, "mono_points": ["data", "box", "cex"], "model": "mlp",
                        "cex_every": 5},
    "mono_arch":       {"mono": "none", "model": "monotone_mlp"},
    # ablations requested in review: location vs. number of penalty points
    "grad_boxonly":    {"mono": "grad", "lam": 1.0, "mono_points": ["box"], "model": "mlp"},
    "grad_data2x":     {"mono": "grad", "lam": 1.0, "mono_points": ["data", "data_extra"], "model": "mlp"},
}

SUMMARY_KEYS = ["dataset", "partition", "n_clients", "alpha", "mix", "skew_feature", "method", "model",
                "lam", "mono_points", "server_steps", "cex_every", "fedprox_mu", "rounds", "local_epochs",
                "hidden", "seed"]


def resolve_config(user: Dict) -> Dict:
    cfg = copy.deepcopy(DEFAULTS)
    method = user.get("method", cfg["method"])
    if method not in METHOD_PRESETS:
        raise KeyError(f"unknown method {method!r}; choose from {sorted(METHOD_PRESETS)}")
    cfg.update(copy.deepcopy(METHOD_PRESETS[method]))
    cfg.update(copy.deepcopy(user))
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    return cfg


def run_id(cfg: Dict) -> str:
    keep = {k: v for k, v in cfg.items() if k not in ("out_dir", "exp_name", "device")}
    return hashlib.sha1(json.dumps(to_jsonable(keep), sort_keys=True).encode()).hexdigest()[:12]


def _client_tensors(data, idx, prep, device):
    X = torch.tensor(prep.transform(data.X.iloc[idx]), device=device)
    y = torch.tensor(data.y[idx], device=device)
    return X, y


def run(user_cfg: Dict, verbose: bool = True) -> Dict:
    cfg = resolve_config(user_cfg)
    t0 = time.time()
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    gen = torch.Generator().manual_seed(cfg["seed"])

    data = load_dataset(cfg["dataset"], **cfg["dataset_kwargs"])
    parts = make_partition(data, cfg["partition"], cfg["n_clients"], cfg["seed"], alpha=cfg["alpha"],
                           skew_feature=cfg["skew_feature"], mix=cfg["mix"], min_size=cfg["min_client_size"])
    splits = [split_client(p, data.y, cfg["seed"] + k, cfg["val_frac"], cfg["test_frac"])
              for k, p in enumerate(parts)]

    # federated-safe preprocessing: only sufficient statistics of TRAIN splits reach the server
    stats = [client_statistics(data.X.iloc[tr], data.numeric, data.categorical) for tr, _, _ in splits]
    prep = FederatedPreprocessor(data.numeric, data.categorical, data.monotone,
                                 bound_epsilon=cfg["bound_epsilon"], seed=cfg["seed"]).fit_from_statistics(stats)
    space, rules = prep.space_, prep.space_.mono_rules

    clients = [Client(k, *_client_tensors(data, tr, prep, device)) for k, (tr, _, _) in enumerate(splits)]
    va_idx = np.concatenate([va for _, va, _ in splits])
    te_idx = np.concatenate([te for _, _, te in splits])
    Xva, yva = _client_tensors(data, va_idx, prep, device)
    Xte, yte = _client_tensors(data, te_idx, prep, device)
    yva_np, yte_np = yva.cpu().numpy(), yte.cpu().numpy()
    box_eval = space.sample_box(cfg["eval_box_n"], generator=torch.Generator().manual_seed(2024)).to(device)

    model = build_model(cfg["model"], space.dim, cfg["hidden"], rules).to(device)
    cex_pool, history, cex_log = None, [], []
    best_val, best_state, best_rec = -np.inf, None, None
    n_sample = max(1, int(round(cfg["client_frac"] * len(clients))))

    for r in range(1, cfg["rounds"] + 1):
        chosen = torch.randperm(len(clients), generator=gen)[:n_sample].tolist()
        states = [clients[k].local_update(model, cfg, space, rules, cex_pool, gen) for k in chosen]
        model.load_state_dict(fedavg(states, [clients[k].n for k in chosen]))
        if cfg["server_steps"] > 0 and rules:
            server_mono_step(model, cfg, space, rules, cex_pool, gen)
        if cfg["cex_every"] > 0 and r % cfg["cex_every"] == 0 and rules:
            cex_pool, info = update_cex_pool(model, cfg, space, rules, cex_pool, gen)
            cex_log.append({"round": r, "n_found": info["n_found"],
                            "pool": 0 if cex_pool is None else len(cex_pool)})
        if r % cfg["eval_every"] == 0 or r == cfg["rounds"]:
            rec = {"round": r}
            rec.update(evaluate(model, Xva, yva_np, rules, space, box_eval, prefix="val_"))
            rec.update(evaluate(model, Xte, yte_np, rules, space, box_eval, prefix="test_"))
            history.append(rec)
            if rec["val_auc"] > best_val:   # checkpoint selection on VALIDATION AUC only
                best_val, best_rec = rec["val_auc"], dict(rec)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if verbose:
                print(f"[{cfg['dataset']}|{cfg['method']}|s{cfg['seed']}] r{r:03d} "
                      f"auc={rec['test_auc']:.4f} bacc={rec['test_bal_acc']:.4f} "
                      f"vr_grad={rec['test_vr_grad']:.4f} vr_box={rec['test_vr_grad_box']:.4f} "
                      f"mvr_legacy={rec['test_mvr_legacy']:.4f}", flush=True)

    last = dict(history[-1])
    if cfg["select"] == "best_val":
        final = dict(best_rec)
        model.load_state_dict(best_state)       # certify / save the selected checkpoint
    else:
        final = dict(last)
    final["selected_round"] = final.pop("round")
    final.update({f"last_{k}": v for k, v in last.items() if k.startswith("test_")})
    # constant column set in summary.csv
    final.update(test_cert_frac=float("nan"), test_cert_volume=float("nan"), test_viol_volume=float("nan"))
    cert_summary = {}
    if cfg["certify_final"] and rules:
        cert = certify_model(model, space, rules, time_limit=cfg["certify_time_limit"],
                             engine=cfg["certify_engine"])
        cert_summary = {
            "cert_frac": cert["frac_certified"], "cert_all": cert["all_certified"],
            "cert_unknown": cert["frac_unknown"], "cert_by_construction": cert["by_construction"],
            "cert_rules": [{k: v for k, v in rr.items() if k != "counterexample"} for rr in cert["rules"]],
        }
        final.update(test_cert_frac=cert["frac_certified"], test_cert_volume=cert.get("cert_volume"),
                     test_viol_volume=cert.get("viol_volume"))

    record = {
        "run_id": run_id(cfg), "config": cfg, "final": final, "history": history,
        "certification": cert_summary, "cex_log": cex_log,
        "clients": [{"n_train": c.n, "pos_rate": float(c.y.mean())} for c in clients],
        "feature_space": {"dim": space.dim, "mono": dict(zip(space.mono_names, [s for _, s in rules]))},
        "wall_time_s": time.time() - t0,
    }
    _save(record, cfg, model)
    return record


def load_run(json_path) -> Dict:
    """Rebuild a finished run (feature space, rules, test tensors, trained model) from its JSON + .pt."""
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8") as f:
        rec = json.load(f)
    cfg = rec["config"]
    data = load_dataset(cfg["dataset"], **cfg["dataset_kwargs"])
    parts = make_partition(data, cfg["partition"], cfg["n_clients"], cfg["seed"], alpha=cfg["alpha"],
                           skew_feature=cfg["skew_feature"], mix=cfg["mix"], min_size=cfg["min_client_size"])
    splits = [split_client(p, data.y, cfg["seed"] + k, cfg["val_frac"], cfg["test_frac"])
              for k, p in enumerate(parts)]
    stats = [client_statistics(data.X.iloc[tr], data.numeric, data.categorical) for tr, _, _ in splits]
    prep = FederatedPreprocessor(data.numeric, data.categorical, data.monotone,
                                 bound_epsilon=cfg["bound_epsilon"], seed=cfg["seed"]).fit_from_statistics(stats)
    space = prep.space_
    model = build_model(cfg["model"], space.dim, cfg["hidden"], space.mono_rules)
    model.load_state_dict(torch.load(json_path.with_suffix(".pt")))
    model.eval()
    te_idx = np.concatenate([te for _, _, te in splits])
    Xte, yte = _client_tensors(data, te_idx, prep, torch.device("cpu"))
    return {"record": rec, "config": cfg, "space": space, "rules": space.mono_rules, "model": model,
            "X_test": Xte, "y_test": yte.numpy()}


def _save(record: Dict, cfg: Dict, model: torch.nn.Module) -> None:
    root = Path(cfg["out_dir"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    exp = root / cfg["exp_name"]
    dump_json(record, exp / "runs" / f"{record['run_id']}.json")
    torch.save(model.state_dict(), exp / "runs" / f"{record['run_id']}.pt")
    row = {k: json.dumps(cfg[k]) if isinstance(cfg[k], (list, dict)) else cfg[k] for k in SUMMARY_KEYS}
    row["run_id"] = record["run_id"]
    row.update({k: v for k, v in record["final"].items() if k != "round"})
    row["wall_time_s"] = round(record["wall_time_s"], 1)
    path = exp / "summary.csv"
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            w.writeheader()
        w.writerow(to_jsonable(row))
