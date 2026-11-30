# Monotonicity Under Federated Aggregation

Code, run logs and analysis scripts for the paper

**Monotonicity Under Federated Aggregation: Measuring, Enforcing and Auditing Domain Constraints**
Md. Ashraful Kabir Alif and Sadia Afrin (BRAC University).

The package `fedmono` trains federated models under domain monotonicity rules, measures violations ceteris
paribus, and certifies global models without client data. Every table and number in the paper is regenerated from
the files in `results/` by `scripts/paper_figures.py` and `scripts/ablation_analysis.py`.

## Install

Python 3.12; a CPU is enough.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # on Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pytest tests -q                     # sanity tests with known answers
```

## Reproduce the paper's tables and numbers (about 1 minute, no training)

```bash
.venv/Scripts/python scripts/paper_figures.py      # figures + tables -> paper_assets/
.venv/Scripts/python scripts/ablation_analysis.py  # ablation tables  -> paper_assets/tables/
```

`paper_assets/` already contains the outputs used in the paper. Rerunning the two scripts on the shipped
`results/` reproduces every table byte for byte.

## Rerun experiments

```bash
.venv/Scripts/python scripts/run_experiment.py --config configs/smoke.yaml --set method=fedavg,grad_box,cegis,mono_arch --workers 4
.venv/Scripts/python scripts/run_experiment.py --config configs/synthetic_skew.yaml \
    --set method=fedavg,pairwise,grad_data,grad_box,cegis,mono_arch --set lam=0.1,1.0 --seeds 0 1 2 3 4 --workers 4
.venv/Scripts/python scripts/make_tables.py --exp synthetic_skew --group dataset,partition,method,lam
```

The full sweeps behind the paper are defined in `sweeps/` and `configs/`. Each run writes
`results/<experiment>/runs/<run_id>.json` (config, per-round history, certification details) and `<run_id>.pt`
(final weights), and appends a row to `results/<experiment>/summary.csv`. `fedmono.experiment.load_run(path)`
rebuilds a finished run so that it can be re-certified offline (`scripts/certify_runs.py`,
`scripts/fresh_box_eval.py`).

## Methods (`method=`)

| name | what it does |
|---|---|
| `fedavg` | plain FedAvg, unconstrained MLP |
| `pairwise` | random-pair hinge loss (baseline examined in the paper) |
| `grad_data` | pointwise penalty `relu(-s·∂f/∂x_m)²` on the client's own minibatch |
| `grad_mixup` | the same, plus mixup points |
| `grad_box` | the same, plus data-free samples from the shared input box |
| `grad_box_server` | `grad_box` plus a data-free server step after aggregation |
| `cegis` | `grad_box` plus counterexample-guided training (CEGIS-FL): the server searches the global model for verified violations and broadcasts them |
| `mono_arch` | monotone-by-construction network under FedAvg |

Common options: `lam`, `margin`, `n_box`, `fedprox_mu`, `client_frac`, `server_steps`, `cex_every`, `hidden`,
`rounds`, `local_epochs`.

## Metrics written per run

* Predictive: `auc`, `bal_acc`, `f1`, `acc`, `brier`, `ece`, `pred_pos_rate`.
* Monotonicity, ceteris paribus:
  * `vr_grad`: share of test points where some rule has `s·∂f/∂x_m < -1e-4`;
  * `vr_grad_box`: the same on 2,000 fixed samples from the input box;
  * `vr_perturb`, `vr_perturb_box`: the same with a finite step of 5% of the feature range;
  * `cert_frac`, `cert_volume`, `viol_volume`: rules and box volume *proved* monotone or violating.
* `mvr_legacy`: the random-pair violation rate, reported only for comparison.

Certification (`certify.py`, `bab.py`) is sound: "certified" is a proof, and every counterexample is checked with
autograd. Branch-and-bound with interval bounds is the default; an exact MILP is available for small networks. For
unconstrained ReLU MLPs most neurons are unstable over the full box, so certification usually returns `unknown`
within its time budget; monotone-by-construction networks are certified immediately. The main comparative metric is
therefore `vr_grad_box`, with the statistical certificate of the paper (Proposition 4) on top.

## Datasets (`dataset=`)

`synthetic` (known monotone ground truth), `adult`, `compas` (ProPublica filtering; race excluded by default),
`german`, `heart` (four hospitals, natural split) and `acs_income` (folktables, one client per US state). The
loaders in `fedmono/data.py` download the public files on first use and cache them in `data/raw/` (not included
here). Each monotone rule and its rationale is documented in `fedmono/data.py` and in Appendix B.1 of the paper.

Partitions: `central`, `iid`, `dirichlet` (label skew, `alpha`), `feature_skew` (clients own quantile bands of
`skew_feature`; `mix` interpolates toward IID) and `natural`.

## Layout

```
fedmono/          library: data, partitions, federated preprocessing, models, losses, metrics,
                  certification (MILP and branch-and-bound), FedAvg/FedProx clients and server
scripts/          experiment runner, sweeps, analysis, re-certification, paper figures and tables
configs/, sweeps/ experiment definitions
results/          per-run JSON logs, final weights (.pt), summaries and analysis outputs
                  (main, heterogeneity, ablations, calibrate)
paper_assets/     figures and tables used in the paper, generated from results/
tests/            sanity tests with known answers
```

## Licence

MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
