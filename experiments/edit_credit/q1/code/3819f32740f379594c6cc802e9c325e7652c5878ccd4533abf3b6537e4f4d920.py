import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_bnfwd_kernel(
    IDX, W, G, B, OUT,
    C, N, eps,
    invN,
    BLK_C: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BLK_C)
    m = c < C

    # per-channel batch statistics: batch over the N gathered rows, NCD view
    idx_n = tl.arange(0, BLK_C)
    mn = idx_n < N
    idx_row = tl.load(IDX + idx_n, mask=mn, other=0)
    xs = tl.load(W + idx_row * C + c, mask=mn, other=0.0)
    s = tl.sum(xs, 0)
    ss = tl.sum(xs * xs, 0)
    mu = s * invN
    var = ss * invN - mu * mu

    # normalize this row with the batch statistics + affine
    idx_r = tl.load(IDX + r)
    x = tl.load(W + idx_r * C + c, mask=m, other=0.0)
    g = tl.load(G + c, mask=m, other=0.0)
    b = tl.load(B + c, mask=m, other=0.0)
    xn = (x - mu) / tl.sqrt(var + eps)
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
        out = torch.empty((N, C), device=dev, dtype=W.dtype)
        _emb_bnfwd_kernel[(N,)](
            idx, W, bn.weight, bn.bias, out,
            C, N, eps, invN,
            BLK_C=triton.next_power_of_2(C),
        )
        return out
