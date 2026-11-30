"""Input-domain branch-and-bound certification of monotonicity for ReLU MLPs.

For each rule (m, s) we bound  s * df/dx_m  on sub-boxes of the input domain with interval
arithmetic through the network AND through the derivative chain
    df/dx_m = W_L D_{L-1} ... D_1 W_1[:, m]
(a neuron that is provably active/dead on a sub-box fixes its D entry). If every neuron is
stable on a sub-box, the activation pattern is fixed, so the derivative is CONSTANT there and
the bound is exact. Sub-boxes are split (numeric dims at the midpoint, categorical groups into
two halves of their allowed categories) until each is

  * certified:  lower bound >= -tol      (monotone everywhere in it),
  * violated:   upper bound <  -tol      (every point in it violates),
  * or the budget runs out (undecided).

Output is a verdict (certified / violated / unknown), a verified counterexample if one was
found, and the VOLUME fractions certified / violated / undecided under the uniform measure on
the box (numeric) x categories (uniform over categories). Everything is sound: certified and
violated volumes are proven, not estimated.

Uses only the model and the public input box, so a federated server can run it data-free.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from .losses import MONO_TOL, signed_input_grads
from .preprocess import FeatureSpace


class _Net:
    def __init__(self, model, space: FeatureSpace):
        lins = list(model.linears)
        self.hidden = [(l.weight.detach().double(), l.bias.detach().double()) for l in lins[:-1]]
        self.w_out = lins[-1].weight.detach().double()[0]
        self.space = space
        self.num = torch.tensor(space.numeric_idx, dtype=torch.long)
        self.groups = [(s, e) for s, e, _ in space.cat_groups]
        self.full_lo = torch.tensor(space.lo, dtype=torch.float64)[self.num]
        self.full_hi = torch.tensor(space.hi, dtype=torch.float64)[self.num]
        self.full_w = (self.full_hi - self.full_lo).clamp(min=1e-12)

    def bounds(self, lo, hi, mask, feature: int, sign: int):
        """lo/hi: (B, n_num) numeric box; mask: (B, d) bool allowed one-hot columns.
        Returns lower/upper bound of sign*df/dx_feature, #unstable neurons, per-group ranges."""
        W1, b1 = self.hidden[0]
        Wn = W1[:, self.num]
        Wp, Wm = Wn.clamp(min=0), Wn.clamp(max=0)
        L = lo @ Wp.T + hi @ Wm.T + b1
        U = hi @ Wp.T + lo @ Wm.T + b1
        g_range = []
        for s, e in self.groups:
            Wg = W1[:, s:e][None]                 # 1 x H x k
            m = mask[:, None, s:e]                # B x 1 x k
            gmin = torch.where(m, Wg, torch.full_like(Wg, np.inf)).amin(-1)
            gmax = torch.where(m, Wg, torch.full_like(Wg, -np.inf)).amax(-1)
            L, U = L + gmin, U + gmax
            g_range.append((gmax - gmin).sum(-1))
        pre = [(L, U)]
        for W, b in self.hidden[1:]:
            aL, aU = L.clamp(min=0), U.clamp(min=0)
            Wp, Wm = W.clamp(min=0), W.clamp(max=0)
            L = aL @ Wp.T + aU @ Wm.T + b
            U = aU @ Wp.T + aL @ Wm.T + b
            pre.append((L, U))

        B = lo.shape[0]
        gL = W1[:, feature].expand(B, -1)
        gU = gL
        n_unstable = torch.zeros(B, dtype=torch.long)
        for l, (L, U) in enumerate(pre):
            act, dead = L >= 0, U <= 0
            n_unstable += (~act & ~dead).sum(-1)
            zero = torch.zeros_like(gL)
            hL = torch.where(act, gL, torch.where(dead, zero, gL.clamp(max=0)))
            hU = torch.where(act, gU, torch.where(dead, zero, gU.clamp(min=0)))
            if l + 1 < len(pre):
                W = self.hidden[l + 1][0]
                Wp, Wm = W.clamp(min=0), W.clamp(max=0)
                gL, gU = hL @ Wp.T + hU @ Wm.T, hU @ Wp.T + hL @ Wm.T
        c = sign * self.w_out
        cp, cm = c.clamp(min=0), c.clamp(max=0)
        lb = hL @ cp + hU @ cm
        ub = hU @ cp + hL @ cm
        g_range = torch.stack(g_range, -1) if g_range else torch.zeros(B, 0, dtype=lo.dtype)
        return lb, ub, n_unstable, g_range

    def volume(self, lo, hi, mask) -> torch.Tensor:
        v = ((hi - lo) / self.full_w).prod(-1)
        for s, e in self.groups:
            v = v * mask[:, s:e].sum(-1) / (e - s)
        return v

    def centers(self, lo, hi, mask) -> torch.Tensor:
        B = lo.shape[0]
        x = torch.zeros(B, self.space.dim, dtype=torch.float32)
        x[:, self.num] = ((lo + hi) / 2).float()
        for s, e in self.groups:
            first = mask[:, s:e].float().argmax(-1)
            x[torch.arange(B), s + first] = 1.0
        return x

    def split(self, lo, hi, mask, g_range):
        """Split each box in two along its highest-scoring numeric dim or categorical group."""
        W1 = self.hidden[0][0]
        num_score = (hi - lo) * W1[:, self.num].abs().sum(0)[None]          # B x n_num
        n_allowed = torch.stack([mask[:, s:e].sum(-1) for s, e in self.groups], -1) if self.groups else None
        grp_score = torch.where(n_allowed > 1, g_range, torch.zeros_like(g_range)) if self.groups else None
        best_num_val, best_num = num_score.max(-1)
        if self.groups:
            best_grp_val, best_grp = grp_score.max(-1)
            use_grp = best_grp_val > best_num_val
        else:
            use_grp = torch.zeros(lo.shape[0], dtype=torch.bool)

        lo1, hi1, m1 = lo.clone(), hi.clone(), mask.clone()
        lo2, hi2, m2 = lo.clone(), hi.clone(), mask.clone()
        idx = torch.arange(lo.shape[0])
        nb = ~use_grp
        if nb.any():
            i, d = idx[nb], best_num[nb]
            mid = (lo[i, d] + hi[i, d]) / 2
            hi1[i, d] = mid
            lo2[i, d] = mid
        if use_grp.any():
            colsum = W1.sum(0)
            for i in idx[use_grp].tolist():
                s, e = self.groups[int(best_grp[i])]
                allowed = torch.nonzero(mask[i, s:e]).flatten()
                order = allowed[torch.argsort(colsum[s + allowed])]
                half = len(order) // 2
                m1[i, s + order[half:]] = False
                m2[i, s + order[:half]] = False
        return torch.cat([lo1, lo2]), torch.cat([hi1, hi2]), torch.cat([m1, m2])


def bab_certify(model, space: FeatureSpace, feature: int, sign: int, time_limit: float = 60.0,
                tol: float = MONO_TOL, batch: int = 2048, stop_at_violation: bool = False,
                min_rel_width: float = 1e-4) -> Dict:
    t0 = time.time()
    net = _Net(model, space)
    rule = [(feature, sign)]
    lo = net.full_lo[None].clone()
    hi = net.full_hi[None].clone()
    mask = torch.ones(1, space.dim, dtype=torch.bool)
    lb, ub, _, g_range = net.bounds(lo, hi, mask, feature, sign)
    vol = net.volume(lo, hi, mask)

    cert_vol = viol_vol = small_vol = 0.0
    cex, cex_val = None, np.inf
    n_boxes = 1
    iters = 0
    while True:
        done_c = lb >= -tol
        done_v = ub < -tol
        cert_vol += float(vol[done_c].sum())
        viol_vol += float(vol[done_v].sum())
        if done_v.any():
            j = torch.nonzero(done_v).flatten()[0]
            x = net.centers(lo[j:j + 1], hi[j:j + 1], mask[j:j + 1])
            v = float(signed_input_grads(model, x, rule)[0, 0])
            if v < cex_val:
                cex, cex_val = x[0].numpy(), v
        keep = ~(done_c | done_v)
        # boxes too small to split further count as undecided
        rel = ((hi - lo) / net.full_w).amax(-1) if lo.shape[1] else torch.zeros(len(lb), dtype=lo.dtype)
        single = torch.ones_like(keep)
        for s, e in net.groups:
            single &= mask[:, s:e].sum(-1) == 1
        tiny = keep & (rel < min_rel_width) & single
        small_vol += float(vol[tiny].sum())
        keep &= ~tiny
        lo, hi, mask, lb, ub, vol, g_range = (t[keep] for t in (lo, hi, mask, lb, ub, vol, g_range))
        if len(lb) == 0 or time.time() - t0 > time_limit or (stop_at_violation and cex is not None):
            break
        # counterexample probe at the centres of the most suspicious boxes
        if cex is None or not stop_at_violation:
            k = min(batch, len(lb))
            sel = torch.topk(-lb, k).indices
            xc = net.centers(lo[sel], hi[sel], mask[sel])
            v = signed_input_grads(model, xc, rule)[:, 0]
            i = int(torch.argmin(v))
            if float(v[i]) < -tol and float(v[i]) < cex_val:
                cex, cex_val = xc[i].numpy(), float(v[i])
        # split the largest-volume boxes first (resolves the most volume per step)
        k = min(batch, len(lb))
        sel = torch.topk(vol, k).indices
        rest = torch.ones(len(lb), dtype=torch.bool)
        rest[sel] = False
        clo, chi, cmask = net.split(lo[sel], hi[sel], mask[sel], g_range[sel])
        clb, cub, _, cg = net.bounds(clo, chi, cmask, feature, sign)
        cvol = net.volume(clo, chi, cmask)
        lo, hi, mask = torch.cat([lo[rest], clo]), torch.cat([hi[rest], chi]), torch.cat([mask[rest], cmask])
        lb, ub, vol = torch.cat([lb[rest], clb]), torch.cat([ub[rest], cub]), torch.cat([vol[rest], cvol])
        g_range = torch.cat([g_range[rest], cg])
        n_boxes += 2 * k
        iters += 1

    open_vol = float(vol.sum()) + small_vol
    if cex is not None:
        verdict = "violated"
    elif open_vol <= 1e-12:
        verdict = "certified"
    else:
        verdict = "unknown"
    return {
        "certified": verdict == "certified", "verdict": verdict,
        "cert_volume": cert_vol, "viol_volume": viol_vol, "open_volume": open_vol,
        "counterexample": cex, "counterexample_autograd": None if cex is None else cex_val,
        "min_signed_grad": None if cex is None else cex_val,
        "status": "bab", "boxes": n_boxes, "iters": iters, "time": time.time() - t0,
    }
