import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Reference operator (reference.py, entry point Model):
#   y = F.one_hot(x, num_classes=C)          # (B, C) long
#   out = self.seq(y.float())                # Linear(C -> E) then ReLU  -> (B, E)
#
# y[r, j] = 1 iff x[r] == j, so the Linear collapses to a per-row gather:
#   pre[r, e] = W[e, x[r]] + b[e]           (y is one-hot, W has shape (E, C))
#   out[r, e] = relu(pre[r, e])
#
# out = (B, E) float32.  Implemented in Triton: load the class index, gather the
# weight row + bias, relu, store.  A per-row loop keeps each tensor 1-D (no
# rank-mixing / implicit broadcasting, which the backend rejects).


@triton.jit
def _oh_emb_kernel(X, W, Bv, OUT, E, EBLOCK: tl.constexpr):
    r = tl.program_id(0)
    j = tl.load(X + r)
    base = r * E
    for e0 in tl.range(0, E, EBLOCK):
        offs = e0 + tl.arange(0, EBLOCK)
        m = offs < E
        w = tl.load(W + j * E + offs, mask=m, other=0.0)
        b = tl.load(Bv + offs, mask=m, other=0.0)
        tl.store(OUT + base + offs, tl.maximum(w + b, 0.0), mask=m)


def _emb(x, weight, bias):
    B = x.shape[0]
    E = weight.shape[0]
    out = torch.empty((B, E), dtype=torch.float32, device=x.device)
    if B > 0:
        _oh_emb_kernel[(B,)](x, weight, bias, out, E, EBLOCK=128)
    return out


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        # Canonical path: the one-hot Linear collapses to an embedding gather.
        if x.dim() == 1 and x.dtype in (torch.int64, torch.long):
            C = self.seq[0].in_features
            E = self.seq[0].out_features
            W = self.seq[0].weight.detach().to(torch.float32).contiguous()
            B = self.seq[0].bias.detach().to(torch.float32).contiguous()
            return _emb(x, W, B)
        # Faithful reference fallback for any unexpected input shape/dtype.
        y = F.one_hot(x, num_classes=self.seq[0].in_features)
        return self.seq(y.float())
