import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(embed_ptr, idx_ptr, out_ptr, N, D,
                   BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    idx = tl.load(idx_ptr + offs_n, mask=mask, other=0)
    offs_d = tl.arange(0, D)
    vals = tl.load(embed_ptr + idx[:, None] * D + offs_d[None, :],
                   mask=mask[:, None], other=0.0)
    tl.store(out_ptr + offs_n[:, None] * D + offs_d[None, :], vals,
             mask=mask[:, None])


@triton.jit
def _bn_stats_kernel(x_ptr, mean_ptr, var_ptr, N, D,
                     BLOCK_N: tl.constexpr):
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    s = tl.zeros((D,), tl.float32)
    s2 = tl.zeros((D,), tl.float32)
    for n0 in range(0, N, BLOCK_N):
        nn_ = n0 + offs_n
        mask = nn_ < N
        v = tl.load(x_ptr + nn_[:, None] * D + offs_d[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        s += tl.sum(v, 0)
        s2 += tl.sum(v * v, 0)
    mean = s / N
    var = s2 / N - mean * mean
    tl.store(mean_ptr + offs_d, mean)
    tl.store(var_ptr + offs_d, var)


@triton.jit
def _bn_apply_kernel(x_ptr, mean_ptr, var_ptr, w_ptr, b_ptr, out_ptr,
                     N, D, eps,
                     BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]
    v = tl.load(x_ptr + offs_n[:, None] * D + offs_d[None, :],
                mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + offs_d)
    var = tl.load(var_ptr + offs_d)
    w = tl.load(w_ptr + offs_d)
    b = tl.load(b_ptr + offs_d)
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (v - mean[None, :]) * rstd[None, :] * w[None, :] + b[None, :]
    tl.store(out_ptr + offs_n[:, None] * D + offs_d[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.sync_batch_norm_dim = sync_batch_norm_dim
        # Same module attribute names as the reference so a state_dict
        # transfer matches (embedding.weight, sync_batch_norm.{weight,bias}).
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)
        self.eps = 1e-5

    def forward(self, x):
        idx = x
        N = idx.shape[0]
        D = self.embedding_dim
        eps = self.eps
        device = idx.device

        emb_w = self.embedding.weight
        bn_w = self.sync_batch_norm.weight
        bn_b = self.sync_batch_norm.bias

        out_gather = torch.empty((N, D), device=device, dtype=emb_w.dtype)
        BLOCK_N = 16
        grid = (triton.cdiv(N, BLOCK_N),)
        _gather_kernel[(grid,)](emb_w, idx, out_gather, N, D,
                                BLOCK_N=BLOCK_N)

        mean = torch.empty((D,), device=device, dtype=torch.float32)
        var = torch.empty((D,), device=device, dtype=torch.float32)
        _bn_stats_kernel[(1,)](out_gather, mean, var, N, D, BLOCK_N=16)

        out = torch.empty((N, D), device=device, dtype=out_gather.dtype)
        BLOCK_N2 = 16
        BLOCK_D = triton.next_power_of_2(D)
        grid2 = (triton.cdiv(N, BLOCK_N2), triton.cdiv(D, BLOCK_D))
        _bn_apply_kernel[grid2](out_gather, mean, var, bn_w, bn_b, out,
                                N, D, eps,
                                BLOCK_N=BLOCK_N2, BLOCK_D=BLOCK_D)
        return out
