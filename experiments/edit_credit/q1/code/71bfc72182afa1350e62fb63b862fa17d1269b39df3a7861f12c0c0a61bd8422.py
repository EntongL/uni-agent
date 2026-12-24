import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _perrow_stats_kernel(
    IDX, W, S,
    C, invN,
    BLK_C: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BLK_C)
    m = c < C
    idx = tl.load(IDX + r)
    x = tl.load(W + idx * C + c, mask=m, other=0.0)
    s = tl.sum(x, 0)
    ss = tl.sum(x * x, 0)
    mu = s * invN
    var = ss * invN - mu * mu
    var = tl.maximum(var, 0.0)
    tl.store(S + r * 2 + 0, mu)
    tl.store(S + r * 2 + 1, var)


@triton.jit
def _emb_bnfwd_kernel(
    IDX, W, S, G, B, RM, RS, OUT,
    C, eps,
    BLK_C: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BLK_C)
    m = c < C
    idx = tl.load(IDX + r)
    x = tl.load(W + idx * C + c, mask=m, other=0.0)
    mu = tl.load(S + r * 2 + 0)
    var = tl.load(S + r * 2 + 1)
    denom = tl.sqrt(var + eps)
    xn = (x - mu) / denom
    g = tl.load(G + c, mask=m, other=0.0)
    b = tl.load(B + c, mask=m, other=0.0)
    rm = tl.load(RM + c, mask=m, other=0.0)
    rs = tl.load(RS + c, mask=m, other=1.0)
    y = xn * g + b
    y = y * rs + rm
    tl.store(OUT + r * C + c, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)
        self.C = int(embedding_dim)

    def forward(self, x):
        idx = x.reshape(-1)
        W = self.embedding.weight
        bn = self.sync_batch_norm
        C = self.C
        N = idx.shape[0]
        dev = W.device

        eps = float(bn.eps)
        invN = 1.0 / float(N)

        S = torch.empty((N, 2), device=dev, dtype=torch.float32)
        _perrow_stats_kernel[(N,)](idx, W, S, C, invN, BLK_C=triton.next_power_of_2(C))

        out = torch.empty((N, C), device=dev, dtype=W.dtype)
        _emb_bnfwd_kernel[(N,)](
            idx, W, S, bn.weight, bn.bias, bn.running_mean, bn.running_var, out,
            C, eps, BLK_C=triton.next_power_of_2(C),
        )
        return out
