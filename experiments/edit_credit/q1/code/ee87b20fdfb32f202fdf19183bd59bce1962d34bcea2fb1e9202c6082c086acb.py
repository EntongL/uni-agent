import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_rows_kernel(IDX, E, OUT, E_DIM, NROWS, BLOCK_E: tl.constexpr, BLOCK_R: tl.constexpr):
    """Gather each token row from the embedding table (real tl.load/tl.store)."""
    pr = tl.program_id(0)
    pe = tl.program_id(1)

    row0 = pr * BLOCK_R
    r_offs = tl.arange(0, BLOCK_R)
    rmask = (row0 + r_offs) < NROWS
    rows = tl.load(IDX + row0 + r_offs, mask=rmask)
    rows = tl.where(rmask, rows, 0)

    e_offs = pe * BLOCK_E + tl.arange(0, BLOCK_E)
    emask = e_offs < E_DIM
    mask2 = rmask[:, None] & emask[None, :]
    vals = tl.load(E + rows[:, None] * E_DIM + e_offs[None, :], mask=mask2, other=0.0)
    tl.store(OUT + (row0 + r_offs)[:, None] * E_DIM + e_offs[None, :], vals, mask=mask2)


@triton.jit
def _bn_mean_kernel(X, MEAN, E_DIM, COUNT, BLOCK_E: tl.constexpr):
    """Per-feature mean over the whole (batch*seq) token dimension, in fp32.

    Program 0 owns feature f; offs spans that feature's row (row f, column offs)
    so every pointer/value is a block; k advances the token row.
    """
    f = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E_DIM
    base = X + f * E_DIM + offs
    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for k in tl.range(0, COUNT):
        acc += tl.load(base + k * E_DIM, mask=mask, other=0.0).to(tl.float32)
    tl.store(MEAN + f, acc / COUNT, mask=mask)


@triton.jit
def _bn_var_kernel(X, MEAN, VAR, E_DIM, COUNT, BLOCK_E: tl.constexpr):
    """Per-feature population variance (biased, like nn.BatchNorm), in fp32."""
    f = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E_DIM
    mean = tl.load(MEAN + f, mask=mask, other=0.0)
    base = X + f * E_DIM + offs
    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for k in tl.range(0, COUNT):
        v = tl.load(base + k * E_DIM, mask=mask, other=0.0).to(tl.float32)
        d = v - mean
        acc += d * d
    tl.store(VAR + f, acc / COUNT, mask=mask)


@triton.jit
def _bn_apply_kernel(X, MEAN, VAR, GAMMA, BETA, OUT, E_DIM, COUNT, eps, BLOCK_E: tl.constexpr, BLOCK_R: tl.constexpr):
    """Fused affine: out = (x - mean)/sqrt(var + eps) * gamma + beta."""
    pr = tl.program_id(0)
    pe = tl.program_id(1)
    row0 = pr * BLOCK_R
    r_offs = tl.arange(0, BLOCK_R)
    rmask = (row0 + r_offs) < COUNT
    e_offs = pe * BLOCK_E + tl.arange(0, BLOCK_E)
    emask = e_offs < E_DIM
    mask2 = rmask[:, None] & emask[None, :]

    m = tl.load(MEAN + e_offs, mask=emask, other=0.0)
    var = tl.load(VAR + e_offs, mask=emask, other=0.0)
    gamma = tl.load(GAMMA + e_offs, mask=emask, other=0.0)
    beta = tl.load(BETA + e_offs, mask=emask, other=0.0)
    rstd = gamma / tl.sqrt(var + eps)
    biasc = beta - m * rstd

    xptr = X + (row0 + r_offs)[:, None] * E_DIM + e_offs[None, :]
    xp = tl.load(xptr, mask=mask2, other=0.0).to(tl.float32)
    out = xp * rstd[None, :] + biasc[None, :]
    tl.store(OUT + (row0 + r_offs)[:, None] * E_DIM + e_offs[None, :], out, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.sync_batch_norm_dim = sync_batch_norm_dim
        # Mirror the reference nn.Embedding init: N(0,1) with the same generator.
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
        # Mirror the reference nn.SyncBatchNorm default init.
        self.bn_weight = nn.Parameter(torch.ones(sync_batch_norm_dim))
        self.bn_bias = nn.Parameter(torch.zeros(sync_batch_norm_dim))
        self.bn_eps = 1e-5

    def forward(self, x):
        device = x.device
        dtype = self.weight.dtype
        E_DIM = self.embedding_dim
        x = x.to(torch.int64)
        N = x.numel()
        x2 = x.reshape(-1)

        X = torch.empty((N, E_DIM), device=device, dtype=dtype)
        if N > 0:
            BE = min(triton.next_power_of_2(E_DIM), 64)
            BR = 16
            erows = (N + BR - 1) // BR
            ecols = (E_DIM + BE - 1) // BE
            _embed_rows_kernel[(erows, ecols)](x2, self.weight, X, E_DIM, N, BLOCK_E=BE, BLOCK_R=BR)

        MEAN = torch.empty((E_DIM,), device=device, dtype=torch.float32)
        VAR = torch.empty((E_DIM,), device=device, dtype=torch.float32)
        if N > 0:
            BE = min(triton.next_power_of_2(E_DIM), 64)
            _bn_mean_kernel[(E_DIM,)](X, MEAN, E_DIM, N, BLOCK_E=BE)
            _bn_var_kernel[(E_DIM,)](X, MEAN, VAR, E_DIM, N, BLOCK_E=BE)

        OUT = torch.empty((N, E_DIM), device=device, dtype=dtype)
        if N > 0:
            BE = min(triton.next_power_of_2(E_DIM), 64)
            BR = 16
            ar = (N + BR - 1) // BR
            ac = (E_DIM + BE - 1) // BE
            _bn_apply_kernel[(ar, ac)](X, MEAN, VAR, self.bn_weight, self.bn_bias, OUT, E_DIM, N, self.bn_eps, BLOCK_E=BE, BLOCK_R=BR)

        return OUT.reshape(tuple(x.shape) + (E_DIM,))
