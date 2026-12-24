import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_bnorm_kernel(
    weight_ptr,
    indices_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    N,
    D,
    Nf,
    Df,
    eps,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D
    mask2 = mask_n[:, None] & mask_d[None, :]
    idx = tl.load(indices_ptr + offs_n, mask=mask_n, other=0)
    rows = idx * D
    x = tl.load(weight_ptr + rows[:, None] + offs_d[None, :], mask=mask2, other=0.0)
    sum_x = tl.sum(x, axis=0)
    sum_xx = tl.sum(x * x, axis=0)
    col_mean = sum_x / Nf
    col_var = sum_xx / Nf - col_mean * col_mean
    gamma = tl.load(gamma_ptr + offs_d, mask=mask_d, other=0.0)
    beta = tl.load(beta_ptr + offs_d, mask=mask_d, other=0.0)
    scale = gamma / tl.sqrt(col_var + eps)
    bias = beta - col_mean * scale
    tl.store(out_ptr + offs_n[:, None] * D + offs_d[None, :],
             x * scale[None, :] + bias[None, :], mask=mask2)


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

        out = torch.empty((N, D), device=dev, dtype=torch.float32)
        _emb_bnorm_kernel[(1,)](
            w, idx, gamma, beta, out,
            N, D, float(N), float(D), eps,
            BLOCK_N=_next_pow2(N), BLOCK_D=_next_pow2(D),
        )
        return out
