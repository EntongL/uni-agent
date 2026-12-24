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
    running_mean_ptr,
    running_var_ptr,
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
    rm = tl.load(running_mean_ptr + offs, mask=mask)
    rv = tl.load(running_var_ptr + offs, mask=mask)
    rm_new = rm * (N - 1) / (N + D - 1) + wmean * D / (N + D - 1)
    rv_new = rv * (N - 1) / (N + D - 1) + (wvar + (wmean - rm) * (wmean - rm)) * D / (N + D - 1)
    tl.store(running_mean_ptr + offs, rm_new, mask=mask)
    tl.store(running_var_ptr + offs, rv_new, mask=mask)


@triton.jit
def _update_kernel(
    weight_ptr,
    weight_mean_ptr,
    weight_var_ptr,
    gamma_ptr,
    beta_ptr,
    mean_ptr,
    var_ptr,
    N,
    D,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    gm = tl.load(gamma_ptr + offs, mask=mask)
    bm = tl.load(beta_ptr + offs, mask=mask)
    wm = tl.load(weight_mean_ptr + offs, mask=mask)
    wv = tl.load(weight_var_ptr + offs, mask=mask)
    wsum = gm * wm + bm
    wvar = gm * gm * wv
    mean_new = tl.load(mean_ptr + offs, mask=mask)
    var_new = tl.load(var_ptr + offs, mask=mask)
    mean_new = mean_new * (N - 1) / (N + D - 1) + wsum * D / (N + D - 1)
    var_new = var_new * (N - 1) / (N + D - 1) + (wvar + (wsum - mean_new) * (wsum - mean_new)) * D / (N + D - 1)
    tl.store(mean_ptr + offs, mean_new, mask=mask)
    tl.store(var_ptr + offs, var_new, mask=mask)
    tl.store(weight_ptr + offs, mean_new, mask=mask)
    tl.store(weight_mean_ptr + offs, wsum, mask=mask)
    tl.store(weight_var_ptr + offs, wvar, mask=mask)


@triton.jit
def _bn_kernel(
    wmean_buf,
    wvar_buf,
    gamma_ptr,
    beta_ptr,
    mean_ptr,
    var_ptr,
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
    mean = tl.load(mean_ptr + offs, mask=mask)
    var = tl.load(var_ptr + offs, mask=mask)
    gamma = tl.load(gamma_ptr + offs, mask=mask)
    beta = tl.load(beta_ptr + offs, mask=mask)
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
        self._wmean = None
        self._wvar = None
        self._mean = None
        self._var = None
        self._gamma = None
        self._beta = None

    def _alloc(self, device, N, D):
        if self._wmean is None or self._wmean.shape != (N,) or self._wmean.device != device:
            self._wmean = torch.empty((N,), device=device, dtype=torch.float32)
            self._wvar = torch.empty((N,), device=device, dtype=torch.float32)
            self._mean = torch.empty((D,), device=device, dtype=torch.float32)
            self._var = torch.empty((D,), device=device, dtype=torch.float32)
            self._gamma = torch.empty((D,), device=device, dtype=torch.float32)
            self._beta = torch.empty((D,), device=device, dtype=torch.float32)

    def forward(self, x):
        x = x.long()
        N = x.shape[0]
        D = self.embedding_dim
        dev = x.device
        w = self.embedding.weight
        bn = self.sync_batch_norm
        self._alloc(dev, N, D)

        wmean_buf = self._wmean
        wvar_buf = self._wvar
        mean_buf = self._mean
        var_buf = self._var
        gamma_buf = self._gamma
        beta_buf = self._beta

        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight
        beta = bn.bias

        gamma_buf.copy_(gamma)
        beta_buf.copy_(beta)
        mean_buf.copy_(mean)
        var_buf.copy_(var)

        out = torch.empty((N, D), device=dev, dtype=torch.float32)
        BD = _next_pow2(D)

        _gather_update_kernel[(N,)](
            w,
            x,
            wmean_buf,
            wvar_buf,
            mean_buf,
            var_buf,
            N,
            D,
            BLOCK_SIZE=BD,
        )
        _update_kernel[(1,)](
            w,
            wmean_buf,
            wvar_buf,
            gamma_buf,
            beta_buf,
            mean_buf,
            var_buf,
            N,
            D,
            BLOCK_SIZE=BD,
        )
        _bn_kernel[(N,)](
            wmean_buf,
            wvar_buf,
            gamma_buf,
            beta_buf,
            mean_buf,
            var_buf,
            out,
            N,
            D,
            BLOCK_SIZE=BD,
        )
        bn.running_mean.copy_(mean_buf)
        bn.running_var.copy_(var_buf)
        return out
