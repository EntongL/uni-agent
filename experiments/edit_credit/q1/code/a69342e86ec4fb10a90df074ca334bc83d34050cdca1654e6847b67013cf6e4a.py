import torch
import torch.nn as nn
import triton
import triton.language as tl

_EPS = tl.constexpr(1e-5)


@triton.jit
def _stats_kernel(
    weight_ptr,
    indices_ptr,
    row_mean_ptr,
    row_var_ptr,
    batch_mean_ptr,
    batch_var_ptr,
    N,
    Nf,
    D,
    Df,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    idx = tl.load(indices_ptr + offs, mask=mask, other=0)
    rows = idx * D
    x = tl.load(weight_ptr + rows[:, None] + offs[None, :], mask=mask[None, :], other=0.0)
    xmean = tl.sum(x, axis=0) / Df
    xvar = tl.sum((x - xmean[:, None]) * (x - xmean[:, None]), axis=0) / Df
    tl.store(row_mean_ptr + offs, xmean, mask=mask)
    tl.store(row_var_ptr + offs, xvar, mask=mask)
    bxmean = tl.sum(xmean) / Nf
    bxvar = tl.sum(xvar + (xmean - bxmean) * (xmean - bxmean)) / Nf
    tl.store(batch_mean_ptr, bxmean)
    tl.store(batch_var_ptr, bxvar)


@triton.jit
def _out_kernel(
    weight_ptr,
    indices_ptr,
    row_mean_ptr,
    row_var_ptr,
    batch_mean_ptr,
    batch_var_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    N,
    D,
    Df,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    idx = tl.load(indices_ptr + n)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    w = tl.load(weight_ptr + idx * D + offs, mask=mask, other=0.0)
    rm = tl.load(row_mean_ptr + n)
    rv = tl.load(row_var_ptr + n)
    bm = tl.load(batch_mean_ptr)
    bv = tl.load(batch_var_ptr)
    gamma = tl.load(gamma_ptr + offs, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
    rs = gamma / tl.sqrt(rv + eps)
    bs = gamma / tl.sqrt(bv + eps)
    tl.store(out_ptr + n * D + offs, w * (rs - bs) + beta - bm * bs, mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        idx = x.long()
        N = int(x.shape[0])
        D = int(self.embedding_dim)
        eps = float(self.sync_batch_norm.eps)
        dev = idx.device

        w = self.embedding.weight
        gamma = self.sync_batch_norm.weight
        beta = self.sync_batch_norm.bias

        BD = _next_pow2(D)
        row_mean = torch.empty((N,), device=dev, dtype=torch.float32)
        row_var = torch.empty((N,), device=dev, dtype=torch.float32)
        batch_mean = torch.empty((1,), device=dev, dtype=torch.float32)
        batch_var = torch.empty((1,), device=dev, dtype=torch.float32)
        out = torch.empty((N, D), device=dev, dtype=torch.float32)

        _stats_kernel[(1,)](w, idx, row_mean, row_var, batch_mean, batch_var,
                            N, float(N), D, float(D), BLOCK_SIZE=BD)
        _out_kernel[(N,)](w, idx, row_mean, row_var, batch_mean, batch_var,
                          gamma, beta, out, N, D, float(D), eps, BLOCK_SIZE=BD)
        return out
