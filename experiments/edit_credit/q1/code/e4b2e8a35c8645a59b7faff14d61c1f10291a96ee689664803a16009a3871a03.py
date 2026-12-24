import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(
    IDX, W, S,
    C, N, invN,
    BLK_C: tl.constexpr,
):
    c = tl.program_id(0)
    i = tl.arange(0, BLK_C)
    m = i < N
    idx = tl.load(IDX + i, mask=m, other=0)
    x = tl.load(W + idx * C + c, mask=m, other=0.0)
    s = tl.sum(x, 0)
    ss = tl.sum(x * x, 0)
    tl.store(S + 2 * c, s)
    tl.store(S + 2 * c + 1, ss)


@triton.jit
def _emb_bnfwd_kernel(
    IDX, W, S, G, B, OUT,
    C, invN, eps,
    BLK_C: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BLK_C)
    m = c < C
    idx = tl.load(IDX + r)
    x = tl.load(W + idx * C + c, mask=m, other=0.0)
    s = tl.load(S + 2 * c, mask=m, other=0.0)
    ss = tl.load(S + 2 * c + 1, mask=m, other=0.0)
    mu = s * invN
    var = ss * invN - mu * mu
    var = tl.maximum(var, 0.0)
    xn = (x - mu) / tl.sqrt(var + eps)
    g = tl.load(G + c, mask=m, other=0.0)
    b = tl.load(B + c, mask=m, other=0.0)
    y = xn * g + b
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
        S = torch.empty((2 * C,), device=dev, dtype=torch.float32)
        _stats_kernel[(C,)](idx, W, S, C, N, invN, BLK_C=triton.next_power_of_2(max(C, N)))
        out = torch.empty((N, C), device=dev, dtype=W.dtype)
        _emb_bnfwd_kernel[(N,)](
            idx, W, S, bn.weight, bn.bias, out, C, invN, eps,
            BLK_C=triton.next_power_of_2(C),
        )
        return out
