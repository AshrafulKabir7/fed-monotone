"""Sanity tests: every metric, penalty and certificate must behave correctly on cases
where the right answer is known."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedmono.certify import certify_feature, certify_model  # noqa: E402
from fedmono.data import load_synthetic  # noqa: E402
from fedmono.fl import fedavg  # noqa: E402
from fedmono.losses import grad_penalty, pairwise_loss  # noqa: E402
from fedmono.metrics import grad_violation, legacy_random_pair_mvr, perturbation_violation  # noqa: E402
from fedmono.models import MLP, MonotoneMLP  # noqa: E402
from fedmono.partition import dirichlet_label_partition, feature_skew_partition, split_client  # noqa: E402
from fedmono.preprocess import FederatedPreprocessor, client_statistics  # noqa: E402


# ---------------------------------------------------------------- helpers
def small_space(n=600, seed=0):
    data = load_synthetic(n=n, seed=seed)
    prep = FederatedPreprocessor(data.numeric, data.categorical, data.monotone)
    prep.fit_from_statistics([client_statistics(data.X, data.numeric, data.categorical)])
    return data, prep, prep.space_


class LinearModel(nn.Module):
    certified_by_construction = False

    def __init__(self, w):
        super().__init__()
        self.lin = nn.Linear(len(w), 1)
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor(w, dtype=torch.float32)[None])
            self.lin.bias.zero_()
        self.linears = nn.ModuleList([self.lin])

    def forward(self, x):
        return self.lin(x).squeeze(-1)


# ---------------------------------------------------------------- metric validity
def test_monotone_function_has_zero_violation_but_positive_legacy_mvr():
    """The core flaw of the old paper: a monotone model scores 0 on a correct metric
    but far above 0 on the legacy random-pair MVR."""
    data, prep, space = small_space()
    w = np.zeros(space.dim)
    w[space.mono_rules[0][0]] = 0.5            # weakly increasing in x1
    w[space.mono_rules[1][0]] = 0.5            # weakly increasing in x2
    w[2] = 3.0                                 # strong dependence on unconstrained x3
    model = LinearModel(w)
    X = torch.tensor(prep.transform(data.X))
    assert grad_violation(model, X, space.mono_rules)["point_rate"] == 0.0
    assert perturbation_violation(model, X, space.mono_rules, space)["point_rate"] == 0.0
    assert legacy_random_pair_mvr(model, X, space.mono_rules) > 0.2


def test_decreasing_model_is_flagged():
    data, prep, space = small_space()
    w = np.zeros(space.dim)
    w[space.mono_rules[0][0]] = -1.0
    model = LinearModel(w)
    X = torch.tensor(prep.transform(data.X))
    assert grad_violation(model, X, space.mono_rules)["point_rate"] == 1.0
    assert certify_feature(model, space, *space.mono_rules[0])["certified"] is False


# ---------------------------------------------------------------- monotone architecture + FedAvg
def test_monotone_mlp_is_monotone_for_random_params_and_after_fedavg():
    _, _, space = small_space()
    torch.manual_seed(0)
    models = [MonotoneMLP(space.dim, [30, 30], space.mono_rules) for _ in range(4)]
    for m in models:
        for p in m.parameters():
            nn.init.normal_(p, std=2.0)
    avg = MonotoneMLP(space.dim, [30, 30], space.mono_rules)
    avg.load_state_dict(fedavg([m.state_dict() for m in models], [1, 2, 3, 4]))
    pts = space.sample_box(3000, generator=torch.Generator().manual_seed(1))
    for m in models + [avg]:
        assert grad_violation(m, pts, space.mono_rules)["point_rate"] == 0.0
        assert perturbation_violation(m, pts, space.mono_rules, space)["point_rate"] == 0.0


def test_fedavg_of_monotone_unconstrained_mlps_can_break_monotonicity_check_runs():
    """Parameter averaging of plain MLPs gives no guarantee; we only check the pipeline runs."""
    _, _, space = small_space()
    a, b = MLP(space.dim, [16]), MLP(space.dim, [16])
    avg = MLP(space.dim, [16])
    avg.load_state_dict(fedavg([a.state_dict(), b.state_dict()], [1, 1]))
    out = grad_violation(avg, space.sample_box(200), space.mono_rules)
    assert 0.0 <= out["point_rate"] <= 1.0


# ---------------------------------------------------------------- certification
def _mlp_with_known_sign(space, positive: bool):
    torch.manual_seed(3)
    m = MLP(space.dim, [12, 8])
    with torch.no_grad():
        for lin in m.linears[1:]:
            lin.weight.abs_()
        W0 = m.linears[0].weight
        for idx, _ in space.mono_rules:
            W0[:, idx] = W0[:, idx].abs() * (1 if positive else -1)
    return m


def test_certifier_proves_monotone_relu_net():
    _, _, space = small_space()
    m = _mlp_with_known_sign(space, positive=True)
    cert = certify_model(m, space, space.mono_rules, time_limit=30)
    assert cert["all_certified"]


@pytest.mark.parametrize("falsify_first", [True, False])
def test_certifier_counterexample_is_real(falsify_first):
    """Both the sampling falsifier and the exact MILP must return verified counterexamples."""
    _, _, space = small_space()
    torch.manual_seed(7)
    m = MLP(space.dim, [16, 8])
    found = False
    for idx, s in space.mono_rules:
        r = certify_feature(m, space, idx, s, time_limit=30, falsify_first=falsify_first)
        if r["verdict"] == "violated":
            found = True
            assert r["counterexample_autograd"] < 0, r          # verified with autograd
            assert abs(r["counterexample_autograd"] - r["min_signed_grad"]) < 1e-4
    assert found, "random net should violate at least one constraint somewhere in the box"


def test_milp_finds_violation_whenever_sampling_does():
    """Soundness cross-check: the MILP (no sampling shortcut) never certifies a rule that
    dense sampling shows to be violated, and its minimum is <= the sampled minimum."""
    _, _, space = small_space()
    from fedmono.losses import signed_input_grads
    pts = space.sample_box(5000, generator=torch.Generator().manual_seed(0))
    for seed in range(4):
        torch.manual_seed(seed)
        m = MLP(space.dim, [10, 6])
        sg = signed_input_grads(m, pts, space.mono_rules)
        for r, (idx, s) in enumerate(space.mono_rules):
            res = certify_feature(m, space, idx, s, time_limit=30, falsify_first=False)
            if sg[:, r].min().item() < -1e-6:
                assert res["verdict"] == "violated"
                assert res["min_signed_grad"] <= sg[:, r].min().item() + 1e-5


# ---------------------------------------------------------------- penalties
def test_grad_penalty_zero_for_monotone_and_positive_otherwise():
    _, _, space = small_space()
    pts = space.sample_box(256)
    w = np.zeros(space.dim)
    w[space.mono_rules[0][0]] = 1.0
    assert grad_penalty(LinearModel(w), pts, space.mono_rules).item() == 0.0
    w[space.mono_rules[0][0]] = -1.0
    assert grad_penalty(LinearModel(w), pts, space.mono_rules).item() > 0.0


def test_training_with_box_penalty_reduces_box_violations():
    """Labels DEcrease in x1 although the rule says increasing: an unconstrained model learns
    the violation, the box penalty must suppress it."""
    data, prep, space = small_space(n=2000)
    X = torch.tensor(prep.transform(data.X))
    y = (X[:, space.mono_rules[0][0]] + 0.3 * torch.randn(len(X)) < 0).float()
    pts = space.sample_box(1000, generator=torch.Generator().manual_seed(5))

    def train(lam):
        torch.manual_seed(0)
        m = MLP(space.dim, [32, 32])
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        for _ in range(300):
            i = torch.randint(0, len(X), (128,))
            loss = nn.functional.binary_cross_entropy_with_logits(m(X[i]), y[i])
            if lam:
                loss = loss + lam * grad_penalty(m, space.sample_box(128), space.mono_rules)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return grad_violation(m, pts, space.mono_rules)["point_rate"]

    assert train(10.0) < train(0.0)


def test_pairwise_loss_runs():
    _, _, space = small_space()
    x = space.sample_box(64)
    assert pairwise_loss(torch.randn(64), x, space.mono_rules).item() >= 0


# ---------------------------------------------------------------- preprocessing / partitions
def test_federated_statistics_equal_pooled_fit():
    data, _, _ = small_space(n=1500)
    parts = np.array_split(np.arange(1500), 4)
    stats = [client_statistics(data.X.iloc[p], data.numeric, data.categorical) for p in parts]
    fed = FederatedPreprocessor(data.numeric, data.categorical, data.monotone).fit_from_statistics(stats)
    from sklearn.preprocessing import StandardScaler
    ref = StandardScaler().fit(data.X[data.numeric].values)
    Z = fed.transform(data.X)[:, : len(data.numeric)]
    np.testing.assert_allclose(Z, ref.transform(data.X[data.numeric].values), atol=1e-4)


def test_dirichlet_partition_is_a_partition_with_min_size():
    y = np.random.default_rng(0).integers(0, 2, 5000)
    parts = dirichlet_label_partition(y, 10, 0.3, np.random.default_rng(1), min_size=50)
    allidx = np.concatenate(parts)
    assert len(allidx) == 5000 and len(np.unique(allidx)) == 5000
    assert min(len(p) for p in parts) >= 50


def test_feature_skew_bands_are_ordered():
    v = np.random.default_rng(0).uniform(size=1000)
    parts = feature_skew_partition(v, 4, np.random.default_rng(0))
    maxima = [v[p].max() for p in parts]
    assert maxima == sorted(maxima)


def test_client_split_disjoint():
    y = np.random.default_rng(0).integers(0, 2, 300)
    tr, va, te = split_client(np.arange(300), y, 0)
    assert len(set(tr) & set(va)) == len(set(tr) & set(te)) == len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == 300


# ---------------------------------------------------------------- branch-and-bound certifier
from fedmono.bab import bab_certify  # noqa: E402


def test_bab_certifies_monotone_relu_net_and_flags_decreasing():
    _, _, space = small_space()
    pos = _mlp_with_known_sign(space, positive=True)
    for idx, s in space.mono_rules:
        r = bab_certify(pos, space, idx, s, time_limit=20)
        assert r["verdict"] == "certified" and abs(r["cert_volume"] - 1.0) < 1e-9
    neg = _mlp_with_known_sign(space, positive=False)
    for idx, s in space.mono_rules:
        r = bab_certify(neg, space, idx, s, time_limit=20)
        assert r["verdict"] == "violated"
        assert r["counterexample_autograd"] < 0


def test_bab_volumes_are_sound_against_monte_carlo():
    """Proven-certified volume <= MC monotone fraction and proven-violated volume <= MC violation
    fraction (up to sampling error); and BaB never certifies a rule sampling shows violated."""
    _, _, space = small_space()
    from fedmono.losses import signed_input_grads
    pts = space.sample_box(20000, generator=torch.Generator().manual_seed(0))
    for seed in range(3):
        torch.manual_seed(seed)
        m = MLP(space.dim, [8, 6])
        sg = signed_input_grads(m, pts, space.mono_rules)
        for r, (idx, s) in enumerate(space.mono_rules):
            res = bab_certify(m, space, idx, s, time_limit=4)
            mc_viol = float((sg[:, r] < -1e-4).float().mean())
            assert res["cert_volume"] <= (1 - mc_viol) + 0.02
            assert res["viol_volume"] <= mc_viol + 0.02
            assert res["cert_volume"] + res["viol_volume"] + res["open_volume"] == pytest.approx(1.0, abs=1e-6)
            if mc_viol > 0:
                assert res["verdict"] != "certified"
