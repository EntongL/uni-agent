import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather(idx_ptr, weight_ptr, out_ptr, N, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    i = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    vals = tl.load(weight_ptr + i * D + offs, mask=mask)
    tl.store(out_ptr + row * D + offs, vals, mask=mask)


@triton.jit
def _bn_stats(emb_ptr, mean_ptr, var_ptr, N, D, BLOCK_D: tl.constexpr):
    c = tl.program_id(0)
    offs_n = tl.arange(0, 16)
    # N is small (<= 64); loop in tiles of 16 over rows
    total = tl.zeros((16,), dtype=tl.float32)
    total_sq = tl.zeros((16,), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)
    for r0 in range(0, N, 16):
        mask_n = (r0 + offs_n) < N
        vals = tl.load(emb_ptr + (r0 + offs_n) * D + c, mask=mask_n, other=0.0)
        vals = tl.where(mask_n, vals, 0.0)
        total += vals
        total_sq += vals * vals
        cnt += tl.where(mask_n, 1.0, 0.0)
    n = tl.sum(cnt)
    mean = tl.sum(total) / n
    # unbiased variance: (sum_sq - n*mean^2) / (n-1)
    var = (tl.sum(total_sq) - n * mean * mean) / (n - 1.0)
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_normalize(emb_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr, out_ptr,
                  N, D, eps, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(emb_ptr + row * D + offs, mask=mask)
    mean = tl.load(mean_ptr + offs, mask=mask)
    var = tl.load(var_ptr + offs, mask=mask)
    gamma = tl.load(gamma_ptr + offs, mask=mask)
    beta = tl.load(beta_ptr + offs, mask=mask)
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd * gamma + beta
    tl.store(out_ptr + row * D + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        weight = self.embedding.weight
        gamma = self.sync_batch_norm.weight
        beta = self.sync_batch_norm.bias
        eps = self.sync_batch_norm.eps

        N = x.shape[0]
        D = self._embedding_dim
        device = weight.device

        emb = torch.empty((N, D), dtype=weight.dtype, device=device)
        out = torch.empty((N, D), dtype=weight.dtype, device=device)

        BLOCK_D = triton.next_power_of_2(max(1, D))

        # pass 1: gather embedding rows
        _embedding_gather[(N,)](x, weight, emb, N, D, BLOCK_D=BLOCK_D)

        # pass 2: per-channel stats (one program per channel)
        mean = torch.empty((D,), dtype=weight.dtype, device=device)
        var = torch.empty((D,), dtype=weight.dtype, device=device)
        _bn_stats[(D,)](emb, mean, var, N, D, BLOCK_D=BLOCK_D)

        # pass 3: normalize
        _bn_normalize[(N,)](emb, mean, var, gamma, beta, out, N, D, eps,
                            BLOCK_D=BLOCK_D)
        return out
