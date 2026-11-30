"""Exact monotonicity certification of ReLU MLPs over the input box.

For a ReLU network f, df/dx_m(x) = W_L D_{L-1}(x) W_{L-1} ... D_1(x) W_1[:, m], where
D_l(x) are 0/1 activation patterns. A rule (m, s) holds on the WHOLE box iff

        min_{x in box}  s * df/dx_m(x)  >=  -tol .

Decision procedure (per rule), cheapest first:
  1. sampling falsifier: dense box samples + local refinement -> counterexample;
  2. LP relaxation of the MILP below: if its minimum >= -tol, the rule is certified;
  3. feasibility MILP "exists x in box with s * df/dx_m <= -tol":
       infeasible -> certified (proof), feasible -> exact counterexample, limit -> unknown.

MILP encoding: big-M ReLUs, McCormick products delta * g for the derivative chain,
exact one-hot groups for categoricals. All big-M / McCormick constants are tightened
by LP-based bound tightening (OBBT); forward bounds are shared by all rules.
Generalises the two-layer formulation of Liu et al. (NeurIPS 2020) to any depth.

Because the procedure needs only the model and the public input box, a federated
server can certify the global model without any client data.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from .losses import MONO_TOL, signed_input_grads
from .preprocess import FeatureSpace


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _layer_params(model) -> List[Tuple[np.ndarray, np.ndarray]]:
    return [(l.weight.detach().cpu().double().numpy(), l.bias.detach().cpu().double().numpy())
            for l in model.linears]


def _ibp(W, b, lo, hi):
    Wp, Wn = np.clip(W, 0, None), np.clip(W, None, 0)
    return Wp @ lo + Wn @ hi + b, Wp @ hi + Wn @ lo + b


def _first_layer_bounds(W, b, space: FeatureSpace):
    """Exact bounds of the first affine layer over box x one-hot groups."""
    num = np.array(space.numeric_idx, dtype=int)
    lo, hi = _ibp(W[:, num], b, space.lo[num], space.hi[num])
    for start, end, _ in space.cat_groups:
        lo = lo + W[:, start:end].min(axis=1)
        hi = hi + W[:, start:end].max(axis=1)
    return lo, hi


class _Builder:
    """Accumulates a MILP in scipy.optimize.milp form."""

    def __init__(self):
        self.n = 0
        self.lb: List[float] = []
        self.ub: List[float] = []
        self.integ: List[int] = []
        self.rows: List[int] = []
        self.cols: List[int] = []
        self.vals: List[float] = []
        self.clb: List[float] = []
        self.cub: List[float] = []

    def var(self, k: int, lb, ub, integer: bool = False) -> np.ndarray:
        idx = np.arange(self.n, self.n + k)
        self.n += k
        self.lb.extend(np.broadcast_to(lb, k).astype(float).tolist())
        self.ub.extend(np.broadcast_to(ub, k).astype(float).tolist())
        self.integ.extend([1 if integer else 0] * k)
        return idx

    def con(self, terms, lo: float, hi: float) -> None:
        r = len(self.clb)
        for cols, coefs in terms:
            cols = np.atleast_1d(cols)
            coefs = np.broadcast_to(np.atleast_1d(np.asarray(coefs, dtype=float)), cols.shape)
            nz = coefs != 0
            self.rows.extend([r] * int(nz.sum()))
            self.cols.extend(cols[nz].tolist())
            self.vals.extend(coefs[nz].tolist())
        self.clb.append(float(lo))
        self.cub.append(float(hi))

    def solve(self, c: np.ndarray, relax: bool, time_limit: float):
        A = coo_matrix((self.vals, (self.rows, self.cols)), shape=(len(self.clb), self.n)).tocsr()
        integ = np.zeros(self.n) if relax else np.array(self.integ)
        return milp(c, constraints=LinearConstraint(A, self.clb, self.cub), integrality=integ,
                    bounds=Bounds(np.array(self.lb), np.array(self.ub)),
                    options={"time_limit": time_limit, "disp": False})

    def lp_range(self, cols: np.ndarray, coefs: np.ndarray, const: float, lo0: float, hi0: float,
                 time_limit: float = 5.0) -> Tuple[float, float]:
        """Tighten [lo0, hi0] for the affine expression coefs . v[cols] + const over the LP relaxation."""
        c = np.zeros(self.n)
        c[cols] = coefs
        lo, hi = lo0, hi0
        r = self.solve(c, relax=True, time_limit=time_limit)
        if r.status == 0:
            lo = max(lo0, r.fun + const - 1e-7)
        r = self.solve(-c, relax=True, time_limit=time_limit)
        if r.status == 0:
            hi = min(hi0, -r.fun + const + 1e-7)
        return lo, hi


# ---------------------------------------------------------------------------
# certifier
# ---------------------------------------------------------------------------
class ReluCertifier:
    def __init__(self, model, space: FeatureSpace, obbt: bool = True):
        params = _layer_params(model)
        self.model = model
        self.space = space
        self.hidden, (self.W_out, _) = params[:-1], params[-1]
        self.obbt = obbt
        self.fwd = self._forward_bounds() if self.hidden else []

    # -- encoding -----------------------------------------------------------------
    def _encode_inputs(self, B: _Builder) -> np.ndarray:
        x = B.var(self.space.dim, self.space.lo, self.space.hi)
        for s, e, _ in self.space.cat_groups:
            for c in range(s, e):
                B.integ[x[c]] = 1
                B.lb[x[c]], B.ub[x[c]] = 0.0, 1.0
            B.con([(x[s:e], np.ones(e - s))], 1.0, 1.0)
        return x

    def _encode_layer(self, B: _Builder, prev: np.ndarray, l: int, L: np.ndarray, U: np.ndarray):
        W, b = self.hidden[l]
        k = W.shape[0]
        a = B.var(k, 0.0, np.maximum(U, 0.0))
        dl = B.var(k, 0.0, 1.0, integer=True)
        fx = np.full(k, -1)
        for j in range(k):
            if U[j] <= 0:
                B.ub[a[j]] = 0.0
                B.ub[dl[j]] = 0.0
                fx[j] = 0
            elif L[j] >= 0:
                B.con([(a[j], 1.0), (prev, -W[j])], b[j], b[j])
                B.lb[dl[j]] = 1.0
                fx[j] = 1
            else:
                B.con([(prev, W[j]), (a[j], -1.0)], -np.inf, -b[j])                          # a >= z
                B.con([(a[j], 1.0), (prev, -W[j]), (dl[j], -L[j])], -np.inf, b[j] - L[j])   # a <= z - L(1-d)
                B.con([(a[j], 1.0), (dl[j], -U[j])], -np.inf, 0.0)                           # a <= U d
        return a, dl, fx

    def _forward_bounds(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        bounds = [_first_layer_bounds(*self.hidden[0], self.space)]
        for l in range(1, len(self.hidden)):
            B = _Builder()
            prev = self._encode_inputs(B)
            for q in range(l):
                prev, _, _ = self._encode_layer(B, prev, q, *bounds[q])
            W, b = self.hidden[l]
            Lp, Up = np.maximum(bounds[-1][0], 0), np.maximum(bounds[-1][1], 0)
            L, U = _ibp(W, b, Lp, Up)
            if self.obbt:
                for j in range(W.shape[0]):
                    if L[j] < 0 < U[j]:
                        L[j], U[j] = B.lp_range(prev, W[j], b[j], L[j], U[j])
            bounds.append((L, U))
        return bounds

    def _encode_problem(self, feature: int, sign: int) -> Tuple[_Builder, np.ndarray, list, np.ndarray]:
        """Full MILP for one rule. Returns (builder, objective vector, delta var lists, last h vars)."""
        B = _Builder()
        prev = self._encode_inputs(B)
        deltas, fixed = [], []
        for l in range(len(self.hidden)):
            prev, dl, fx = self._encode_layer(B, prev, l, *self.fwd[l])
            deltas.append(dl)
            fixed.append(fx)

        h_prev, h_lo, h_hi = None, None, None
        for l, (W, _) in enumerate(self.hidden):
            k = W.shape[0]
            dl, fx = deltas[l], fixed[l]
            if l == 0:
                gL = gU = W[:, feature].copy()
            else:
                gL, gU = _ibp(W, np.zeros(k), h_lo, h_hi)
                if self.obbt:
                    for j in range(k):
                        if fx[j] != 0 and gL[j] < gU[j]:
                            gL[j], gU[j] = B.lp_range(h_prev, W[j], 0.0, gL[j], gU[j])
            h = B.var(k, np.minimum(gL, 0.0), np.maximum(gU, 0.0))
            for j in range(k):
                if fx[j] == 0:
                    B.lb[h[j]] = B.ub[h[j]] = 0.0
                elif l == 0:
                    if fx[j] == 1:
                        B.lb[h[j]] = B.ub[h[j]] = gL[j]
                    else:
                        B.con([(h[j], 1.0), (dl[j], -gL[j])], 0.0, 0.0)
                elif fx[j] == 1:
                    B.con([(h[j], 1.0), (h_prev, -W[j])], 0.0, 0.0)
                    B.lb[h[j]], B.ub[h[j]] = gL[j], gU[j]
                else:
                    B.con([(h[j], 1.0), (dl[j], -gU[j])], -np.inf, 0.0)                       # h <= gU d
                    B.con([(h[j], -1.0), (dl[j], gL[j])], -np.inf, 0.0)                       # h >= gL d
                    B.con([(h[j], 1.0), (h_prev, -W[j]), (dl[j], -gL[j])], -np.inf, -gL[j])   # h <= g - gL(1-d)
                    B.con([(h[j], -1.0), (h_prev, W[j]), (dl[j], gU[j])], -np.inf, gU[j])     # h >= g - gU(1-d)
            h_prev = h
            h_lo = np.array([B.lb[i] for i in h])
            h_hi = np.array([B.ub[i] for i in h])

        c = np.zeros(B.n)
        c[h_prev] = sign * self.W_out[0]
        return B, c, deltas, h_prev

    # -- decision -----------------------------------------------------------------
    def check(self, feature: int, sign: int, time_limit: float = 60.0, tol: float = MONO_TOL,
              falsify_first: bool = True, n_samples: int = 20000) -> Dict:
        t0 = time.time()
        if not self.hidden:
            val = sign * self.W_out[0, feature]
            return {"certified": bool(val >= -tol), "verdict": "certified" if val >= -tol else "violated",
                    "min_signed_grad": float(val), "status": "linear", "counterexample": None, "time": 0.0}
        if falsify_first:
            v, xs = falsify_by_sampling(self.model, self.space, feature, sign, n=n_samples)
            if v < -tol:
                return {"certified": False, "verdict": "violated", "min_signed_grad": v, "status": "sampling",
                        "counterexample": xs, "counterexample_autograd": v, "time": time.time() - t0}

        B, c, deltas, h_last = self._encode_problem(feature, sign)
        n_bin = int(sum(B.integ))
        lp = B.solve(c, relax=True, time_limit=time_limit)
        if lp.status == 0 and lp.fun >= -tol:
            return {"certified": True, "verdict": "certified", "min_signed_grad": float("nan"),
                    "lp_lower_bound": float(lp.fun), "status": "lp_relaxation", "counterexample": None,
                    "time": time.time() - t0, "n_binary": n_bin}

        B.con([(h_last, c[h_last])], -np.inf, -tol)          # feasibility: a violation must exist
        res = B.solve(c, relax=False, time_limit=max(1.0, time_limit - (time.time() - t0)))
        if res.status == 2:
            verdict = "certified"
        elif res.x is not None and res.fun < -tol:
            verdict = "violated"
        else:
            verdict = "unknown"
        out = {
            "certified": verdict == "certified", "verdict": verdict,
            "min_signed_grad": float(res.fun) if res.x is not None else float("nan"),
            "lp_lower_bound": float(lp.fun) if lp.status == 0 else float("nan"),
            "status": {0: "milp_optimal", 1: "milp_time_limit", 2: "milp_infeasible"}.get(
                res.status, f"milp_status_{res.status}"),
            "counterexample": None, "time": time.time() - t0, "n_binary": n_bin,
        }
        if verdict == "violated":
            pattern = [np.round(res.x[dl]).astype(int) for dl in deltas]
            x_int, margin = _interior_point(self.hidden, self.space, res.x[: self.space.dim], pattern)
            xs = torch.tensor(x_int, dtype=torch.float32)[None]
            out["counterexample"] = xs[0].numpy()
            out["counterexample_margin"] = margin
            out["counterexample_autograd"] = float(signed_input_grads(self.model, xs, [(feature, sign)])[0, 0])
        return out


# ---------------------------------------------------------------------------
# helpers used by the decision procedure
# ---------------------------------------------------------------------------
def falsify_by_sampling(model, space: FeatureSpace, feature: int, sign: int, n: int = 20000,
                        refine_steps: int = 30, seed: int = 0) -> Tuple[float, np.ndarray]:
    """Dense box sampling + random local refinement of the worst points.
    Returns (most negative signed gradient found, its point)."""
    g = torch.Generator().manual_seed(seed)
    rule = [(feature, sign)]
    pts = space.sample_box(n, generator=g)
    sg = torch.cat([signed_input_grads(model, pts[i:i + 4096], rule)[:, 0] for i in range(0, n, 4096)])
    k = min(32, n)
    best_v, order = torch.topk(-sg, k)
    cur, cur_v = pts[order], -best_v
    num = torch.tensor(space.numeric_idx)
    scale = torch.tensor(space.hi - space.lo, dtype=torch.float32)[num]
    for step in range(refine_steps):
        cand = cur.clone()
        cand[:, num] += torch.randn(k, len(num), generator=g) * scale * 0.05 * (0.9 ** step)
        cand = space.clip(cand)
        v = signed_input_grads(model, cand, rule)[:, 0]
        better = v < cur_v
        cur[better], cur_v[better] = cand[better], v[better]
    i = int(torch.argmin(cur_v))
    return float(cur_v[i]), cur[i].detach().numpy()


def sample_counterexamples(model, space: FeatureSpace, rules, n: int = 20000, k: int = 8,
                           tol: float = MONO_TOL, seed: int = 0) -> Optional[np.ndarray]:
    """Fast falsifier used by counterexample-guided training: up to k verified violating
    points per rule (dense box sampling + local refinement). No proof, just witnesses."""
    out = []
    g = torch.Generator().manual_seed(seed)
    num = torch.tensor(space.numeric_idx)
    scale = torch.tensor(space.hi - space.lo, dtype=torch.float32)[num]
    for m, s in rules:
        rule = [(m, s)]
        pts = space.sample_box(n, generator=g)
        sg = torch.cat([signed_input_grads(model, pts[i:i + 4096], rule)[:, 0] for i in range(0, n, 4096)])
        kk = min(4 * k, n)
        v, order = torch.topk(-sg, kk)
        cur, cur_v = pts[order], -v
        for step in range(20):
            cand = cur.clone()
            cand[:, num] += torch.randn(kk, len(num), generator=g) * scale * 0.05 * (0.9 ** step)
            cand = space.clip(cand)
            cv = signed_input_grads(model, cand, rule)[:, 0]
            better = cv < cur_v
            cur[better], cur_v[better] = cand[better], cv[better]
        viol = cur_v < -tol
        if viol.any():
            idx = torch.argsort(cur_v[viol])[:k]
            out.append(cur[viol][idx].detach().numpy())
    return np.concatenate(out) if out else None


def _interior_point(hidden, space: FeatureSpace, x_star: np.ndarray, pattern, cap: float = 1e-2):
    """The MILP optimum often sits on a ReLU kink (z = 0) where the derivative is one-sided.
    Fix the optimal activation pattern and solve an LP for a point with the same pattern whose
    pre-activations are >= t (active) / <= -t (inactive), maximising t <= cap. At such a point
    the autograd gradient equals the MILP value exactly."""
    num = np.array(space.numeric_idx, dtype=int)
    cat = np.setdiff1d(np.arange(space.dim), num)
    A = np.eye(space.dim)
    c = np.zeros(space.dim)
    rows, rhs = [], []
    for (W, b), p in zip(hidden, pattern):
        Az, cz = W @ A, W @ c + b
        cz_eff = cz + Az[:, cat] @ x_star[cat]
        An = Az[:, num]
        for j in range(len(p)):
            if p[j] == 1:      # z_j >= t   ->  -An x + t <= cz_eff
                rows.append(np.r_[-An[j], 1.0]); rhs.append(cz_eff[j])
            else:              # z_j <= -t  ->   An x + t <= -cz_eff
                rows.append(np.r_[An[j], 1.0]); rhs.append(-cz_eff[j])
        D = p.astype(float)[:, None]
        A, c = D * Az, D[:, 0] * cz
    obj = np.zeros(len(num) + 1)
    obj[-1] = -1.0
    bounds = [(space.lo[i], space.hi[i]) for i in num] + [(None, cap)]
    lp = linprog(obj, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
    if lp.status != 0 or lp.x[-1] <= 0:
        return x_star, float(lp.x[-1]) if lp.status == 0 else float("nan")
    x = x_star.copy()
    x[num] = lp.x[:-1]
    return x, float(lp.x[-1])


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def certify_feature(model, space: FeatureSpace, feature: int, sign: int, time_limit: float = 60.0,
                    tol: float = MONO_TOL, falsify_first: bool = True, n_samples: int = 20000,
                    obbt: bool = True) -> Dict:
    return ReluCertifier(model, space, obbt=obbt).check(feature, sign, time_limit, tol, falsify_first, n_samples)


def _check_bab(model, space, m, s, time_limit, stop_at_violation):
    from .bab import bab_certify

    v, xs = falsify_by_sampling(model, space, m, s)
    r = bab_certify(model, space, m, s, time_limit=time_limit, stop_at_violation=stop_at_violation)
    if v < -MONO_TOL and (r["counterexample"] is None or v < r["counterexample_autograd"]):
        r.update(counterexample=xs, counterexample_autograd=v, min_signed_grad=v)
    if r["counterexample"] is not None:
        r.update(verdict="violated", certified=False)
    return r


def certify_model(model, space: FeatureSpace, rules, time_limit: float = 60.0, engine: str = "bab",
                  obbt: bool = True, stop_at_violation: bool = False) -> Dict:
    """engine='bab' (default): input-domain branch-and-bound, also returns proven volume fractions.
    engine='milp': feasibility MILP (exact, practical only for small nets)."""
    if getattr(model, "certified_by_construction", False):
        return {"all_certified": True, "frac_certified": 1.0, "frac_unknown": 0.0, "cert_volume": 1.0,
                "viol_volume": 0.0, "by_construction": True, "rules": []}
    was_training = model.training
    model.eval()
    if engine == "milp":
        cert = ReluCertifier(model, space, obbt=obbt)
        per_rule = [cert.check(m, s, time_limit=time_limit) for m, s in rules]
    else:
        per_rule = [_check_bab(model, space, m, s, time_limit, stop_at_violation) for m, s in rules]
    model.train(was_training)
    ok = [r["certified"] for r in per_rule]
    return {
        "all_certified": bool(all(ok)),
        "frac_certified": float(np.mean(ok)) if ok else 1.0,
        "frac_unknown": float(np.mean([r["verdict"] == "unknown" for r in per_rule])) if per_rule else 0.0,
        "cert_volume": float(np.mean([r.get("cert_volume", np.nan) for r in per_rule])) if per_rule else 1.0,
        "viol_volume": float(np.mean([r.get("viol_volume", np.nan) for r in per_rule])) if per_rule else 0.0,
        "by_construction": False,
        "rules": per_rule,
    }


def counterexamples(cert: Dict) -> Optional[np.ndarray]:
    xs = [r["counterexample"] for r in cert.get("rules", []) if r.get("counterexample") is not None]
    return np.stack(xs) if xs else None
