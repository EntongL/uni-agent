import torch
import torch.nn as nn
import triton
import triton.language as tl

_EPS = tl.constexpr(1e-5)


@triton.jit
def _gather_update_kernel(
    weight_ptr,
    indices_ptr,
    wmean_buf,
    wvar_buf,
    mean_base,
    mean_off,
    mean_stride,
    var_base,
    var_off,
    var_stride,
    N,
    D,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    idx = tl.load(indices_ptr + n)
    rows = idx * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    w = tl.load(weight_ptr + rows + offs, mask=mask)
    wmean = tl.sum(w, axis=0) / D
    wvar = tl.sum((w - wmean) * (w - wmean), axis=0) / D
    tl.store(wmean_buf + n, wmean)
    tl.store(wvar_buf + n, wvar)
    rm = tl.load(mean_base + mean_off + offs * mean_stride, mask=mask)
    rv = tl.load(var_base + var_off + offs * var_stride, mask=mask)
    rm_new = rm * (N - 1) / (N + D - 1) + wmean * D / (N + D - 1)
    rv_new = rv * (N - 1) / (N + D - 1) + (wvar + (wmean - rm) * (wmean - rm)) * D / (N + D - 1)
    tl.store(mean_base + mean_off + offs * mean_stride, rm_new, mask=mask)
    tl.store(var_base + var_off + offs * var_stride, rv_new, mask=mask)


@triton.jit
def _update_kernel(
    wmean_buf,
    wvar_buf,
    gamma_base,
    gamma_off,
    gamma_stride,
    beta_base,
    beta_off,
    beta_stride,
    mean_base,
    mean_off,
    mean_stride,
    var_base,
    var_off,
    var_stride,
    N,
    D,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    gm = tl.load(gamma_base + gamma_off + offs * gamma_stride, mask=mask)
    bm = tl.load(beta_base + beta_off + offs * beta_stride, mask=mask)
    wm = tl.load(wmean_buf + offs, mask=mask)
    wv = tl.load(wvar_buf + offs, mask=mask)
    wsum = gm * wm + bm
    wvar = gm * gm * wv
    mean_new = tl.load(mean_base + mean_off + offs * mean_stride, mask=mask)
    var_new = tl.load(var_base + var_off + offs * var_stride, mask=mask)
    mean_new = mean_new * (N - 1) / (N + D - 1) + wsum * D / (N + D - 1)
    var_new = var_new * (N - 1) / (N + D - 1) + (wvar + (wsum - mean_new) * (wsum - mean_new)) * D / (N + D - 1)
    tl.store(mean_base + mean_off + offs * mean_stride, mean_new, mask=mask)
    tl.store(var_base + var_off + offs * var_stride, var_new, mask=mask)
    tl.store(wmean_buf + offs, wsum, mask=mask)
    tl.store(wvar_buf + offs, wvar, mask=mask)


@triton.jit
def _bn_kernel(
    wmean_buf,
    wvar_buf,
    gamma_base,
    gamma_off,
    gamma_stride,
    beta_base,
    beta_off,
    beta_stride,
    mean_base,
    mean_off,
    mean_stride,
    var_base,
    var_off,
    var_stride,
    out_ptr,
    N,
    D,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    wmean = tl.load(wmean_buf + n)
    wvar = tl.load(wvar_buf + n)
    mean = tl.load(mean_base + mean_off + offs * mean_stride, mask=mask)
    var = tl.load(var_base + var_off + offs * var_stride, mask=mask)
    gamma = tl.load(gamma_base + gamma_off + offs * gamma_stride, mask=mask)
    beta = tl.load(beta_base + beta_off + offs * beta_stride, mask=mask)
    scale = gamma / tl.sqrt(var + _EPS)
    bias = beta - mean * scale
    tl.store(out_ptr + n * D + offs, wmean * scale + bias, mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        x = x.long()
        N = x.shape[0]
        D = self.embedding_dim
        dev = x.device
        w = self.embedding.weight
        bn = self.sync_batch_norm
        BD = _next_pow2(D)

        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight
        beta = bn.bias

        mean_base, mean_off = mean.data_ptr(), int(mean.storage_offset())
        var_base, var_off = var.data_ptr(), int(var.storage_offset())
        gamma_base, gamma_off = gamma.data_ptr(), int(gamma.storage_offset())
        beta_base, beta_off = beta.data_ptr(), int(beta.storage_offset())
        ms, vs, gs, bs = (
            int(mean.stride(0)),
            int(var.stride(0)),
            int(gamma.stride(0)),
            int(beta.stride(0)),
        )

        wmean_buf = torch.empty((N,), device=dev, dtype=torch.float32)
        wvar_buf = torch.empty((N,), device=dev, dtype=torch.float32)
        out = torch.empty((N, D), device=dev, dtype=torch.float32)

        _gather_update_kernel[(N,)](
            w, x, wmean_buf, wvar_buf,
            mean_base, mean_off, ms, var_base, var_off, vs,
            N, D, BLOCK_SIZE=BD,
        )
        _update_kernel[(1,)](
            wmean_buf, wvar_buf,
            gamma_base, gamma_off, gs, beta_base, beta_off, bs,
            mean_base, mean_off, ms, var_base, var_off, vs,
            N, D, BLOCK_SIZE=BD,
        )
        _bn_kernel[(N,)](
            wmean_buf, wvar_buf,
            gamma_base, gamma_off, gs, beta_base, beta_off, bs,
            mean_base, mean_off, ms, var_base, var_off, vs,
            out, N, D, BLOCK_SIZE=BD,
        )
        return out
