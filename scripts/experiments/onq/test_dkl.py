#!/usr/bin/env python3
"""Checks on the Dynamic KL loss in scripts/tenpct/recover.py. Runs on CPU in a few seconds."""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tenpct"))
import recover as R  # noqa: E402

torch.manual_seed(0)
V, D, N = 2000, 32, 64
lm_t, lm_s = torch.randn(V, D), torch.randn(V, D)
h_t, h_s = torch.randn(N, D) * 2, torch.randn(N, D) * 2
mask = torch.ones(N)
R._teacher_lm[:] = [lm_t]

# Identical distributions give zero loss.
same = R.chunk_dkl(h_t, h_t, lm_t, mask)
assert abs(float(same)) < 1e-3, float(same)

# Masked positions do not contribute.
m0 = torch.zeros(N)
m0[:10] = 1
a = R.chunk_dkl(h_s, h_t, lm_s, m0)
b = R.chunk_dkl(h_s[:10], h_t[:10], lm_s, torch.ones(10))
assert torch.isclose(a, b, rtol=1e-4), (a, b)

small_t, small_s = torch.randn(100, D), torch.randn(100, D)
R._teacher_lm[:] = [small_t]
ht = h_t[:8]


def union(lp, lq):
    chosen = torch.zeros_like(lp, dtype=torch.bool)
    chosen.scatter_(-1, lp.topk(20, -1).indices, True).scatter_(-1, lq.detach().topk(20, -1).indices, True)
    assert (~chosen).any(-1).all()
    return chosen


def reference(lp, lq, chosen, eps=1e-8):
    """The paper's formula written out row by row, separately from the vectorized loss."""
    total, jeffreys = 0.0, 0.0
    for i in range(lp.shape[0]):
        idx, rest = chosen[i].nonzero().flatten(), ~chosen[i]
        p = torch.cat([lp[i][idx], torch.logsumexp(lp[i][rest], 0)[None]]).double().exp()
        p = (p + eps) / (p.sum() + eps * p.numel())  # teacher smoothing, section 3 of the paper
        log_p, p = p.log().float(), p.float()
        log_q = torch.cat([lq[i][idx], torch.logsumexp(lq[i][rest], 0)[None]])
        d = log_p - log_q
        w = torch.sigmoid(d).detach()
        total = total + (w * p * d - (1 - w) * log_q.exp() * d).sum()
        jeffreys = jeffreys + ((p - log_q.exp()) * d).sum()
    return total, jeffreys


# Sharp, mismatched distributions: smoothing is active. Value and gradient must match the written-out form.
hs = h_s[:8].clone().requires_grad_(True)
val = R.chunk_dkl(hs, ht, small_s, torch.ones(8))
lp, lq = F.log_softmax(ht @ small_t.T, -1), F.log_softmax(hs @ small_s.T, -1)
chosen = union(lp, lq)
ref, jeff = reference(lp, lq, chosen)
assert torch.isclose(val, ref, rtol=1e-3), (val, ref)
# With a = p/(p+q) the value equals (p - q) log(p/q), summed: Jeffreys divergence on the categories.
assert torch.isclose(val, jeff, rtol=1e-3), (val, jeff)
val.backward()
g_loss = hs.grad.clone()
hs2 = h_s[:8].clone().requires_grad_(True)
ref2, _ = reference(lp, F.log_softmax(hs2 @ small_s.T, -1), chosen)
ref2.backward()
assert torch.allclose(g_loss, hs2.grad, rtol=5e-3, atol=5e-4), (g_loss - hs2.grad).abs().max()

# Soft distributions: smoothing cannot matter, so the plain, unsmoothed formula must agree on its own.
soft_s, soft_t = h_s[:8] * 0.02, h_t[:8] * 0.02
sv = R.chunk_dkl(soft_s, soft_t, small_s, torch.ones(8))
slp, slq = F.log_softmax(soft_t @ small_t.T, -1), F.log_softmax(soft_s @ small_s.T, -1)
sc = union(slp, slq)
plain = ((slp.exp() - slq.exp()) * (slp - slq) * sc).sum()
rp, rq = torch.logsumexp(slp.masked_fill(sc, -torch.inf), -1), torch.logsumexp(slq.masked_fill(sc, -torch.inf), -1)
plain = plain + ((rp.exp() - rq.exp()) * (rp - rq)).sum()
assert torch.isclose(sv, plain, rtol=1e-3), (sv, plain)

# It is a different direction from plain forward KL.
hs3 = h_s[:8].clone().requires_grad_(True)
(lp.exp() * (lp - F.log_softmax(hs3 @ small_s.T, -1))).sum().backward()
cos = F.cosine_similarity(g_loss.flatten(), hs3.grad.flatten(), dim=0)
print(f"value {float(val):.4f} = written-out {float(ref):.4f} = Jeffreys {float(jeff):.4f}; soft {float(sv):.5f} = {float(plain):.5f}; "
      f"cosine with forward-KL gradient {float(cos):.3f}")

# Peak values in the bucket stay finite when the student is sure of something the teacher is not.
R._teacher_lm[:] = [lm_t]
hs4 = (h_s * 50).clone().requires_grad_(True)
v = R.chunk_dkl(hs4, h_t, lm_s, mask)
v.backward()
assert torch.isfinite(v) and torch.isfinite(hs4.grad).all()
print("all checks passed")
