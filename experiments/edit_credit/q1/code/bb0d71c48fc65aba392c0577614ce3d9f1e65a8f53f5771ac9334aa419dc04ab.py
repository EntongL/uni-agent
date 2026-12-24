import torch
import torch.nn as nn
import triton
import triton.language as tl

_EPS = tl.constexpr(1e-5)


@triton.jit
def _perrow_stats_kernel(
    weight_ptr,
    indices_ptr,
    wmean_ptr,
    wvar_ptr,
    running_mean_ptr,
    running_var_ptr,
    n_total,
    D,
    Df,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    idx = tl.load(indices_ptr + n)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    w = tl.load(weight_ptr + idx * D + offs, mask=mask, other=0.0)
    wmean = tl.sum(w, axis=0) / Df
    wvar = tl.sum((w - wmean) * (w - wmean), axis=0) / Df
    tl.store(wmean_ptr + n, wmean)
    tl.store(wvar_ptr + n, wvar)
    rm = tl.load(running_mean_ptr + offs, mask=mask, other=0.0)
    rv = tl.load(running_var_ptr + offs, mask=mask, other=0.0)
    den = n_total + Df
    num = n_total - 1.0
    rm_new = rm * num / den + wmean * Df / den
    rv_new = rv * num / den + (wvar + (wmean - rm) * (wmean - rm)) * Df / den
    tl.store(running_mean_ptr + offs, rm_new, mask=mask)
    tl.store(running_var_ptr + offs, rv_new, mask=mask)


@triton.jit
def _finalize_kernel(
    wmean_ptr,
    wvar_ptr,
    gamma_ptr,
    beta_ptr,
    running_mean_ptr,
    running_var_ptr,
    n_total,
    D,
    Df,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    gamma = tl.load(gamma_ptr + offs, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
    wmean = tl.load(wmean_ptr + offs, mask=mask, other=0.0)
    wvar = tl.load(wvar_ptr + offs, mask=mask, other=0.0)
    gmean = gamma * wmean + beta
    gvar = gamma * gamma * wvar
    rm = tl.load(running_mean_ptr + offs, mask=mask, other=0.0)
    rv = tl.load(running_var_ptr + offs, mask=mask, other=0.0)
    den = n_total + Df
    num = n_total - 1.0
    rm_new = rm * num / den + gmean * Df / den
    rv_new = rv * num / den + (gvar + (gmean - rm) * (gmean - rm)) * Df / den
    tl.store(running_mean_ptr + offs, rm_new, mask=mask)
    tl.store(running_var_ptr + offs, rv_new, mask=mask)
    tl.store(wmean_ptr + offs, gmean, mask=mask)
    tl.store(wvar_ptr + offs, gvar, mask=mask)


@triton.jit
def _apply_kernel(
    wmean_ptr,
    wvar_ptr,
    running_mean_ptr,
    running_var_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    D,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    wmean = tl.load(wmean_ptr + n)
    wvar = tl.load(wvar_ptr + n)
    rm = tl.load(running_mean_ptr + offs, mask=mask, other=0.0)
    rv = tl.load(running_var_ptr + offs, mask=mask, other=0.0)
    gamma = tl.load(gamma_ptr + offs, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
    scale = gamma / tl.sqrt(rv + eps)
    bias = beta - rm * scale
    tl.store(out_ptr + n * D + offs, wmean * scale + bias, mask=mask)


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
        rm = self.sync_batch_norm.running_mean
        rv = self.sync_batch_norm.running_var
        gamma = self.sync_batch_norm.weight
        beta = self.sync_batch_norm.bias

        BD = _next_pow2(D)
        wmean_buf = torch.empty((N,), device=dev, dtype=torch.float32)
        wvar_buf = torch.empty((N,), device=dev, dtype=torch.float32)
        out = torch.empty((N, D), device=dev, dtype=torch.float32)

        _perrow_stats_kernel[(N,)](
            w, idx, wmean_buf, wvar_buf, rm, rv,
            N, D, float(D), eps, N, BLOCK_SIZE=BD,
        )
        _finalize_kernel[(1,)](
            wmean_buf, wvar_buf, gamma, beta, rm, rv,
            N, D, float(D), eps, N, BLOCK_SIZE=BD,
        )
        _apply_kernel[(N,)](
            wmean_buf, wvar_buf, rm, rv, gamma, beta, out,
            D, eps, N, BLOCK_SIZE=BD,
        )
        return out
