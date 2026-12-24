import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_bn_kernel(idx_ptr, weight_ptr, gamma_ptr, beta_ptr, out_ptr,
                   N, D, eps,
                   BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # Single fused program: gather embedding rows, compute per-channel
    # mean/var over the N rows, normalize with affine, store.
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D
    mask2d = mask_n[:, None] & mask_d[None, :]

    idx = tl.load(idx_ptr + offs_n, mask=mask_n, other=0)
    row = idx[:, None] * D + offs_d[None, :]
    x = tl.load(weight_ptr + row, mask=mask2d, other=0.0)

    n = tl.cast(N, tl.float32)
    col_sum = tl.sum(x, axis=0)
    col_sq = tl.sum(x * x, axis=0)
    mean = col_sum / n
    # PyTorch BatchNorm/SyncBatchNorm normalization uses the BIAS (ddof=0) variance.
    var = (col_sq - n * mean * mean) / n
    rstd = 1.0 / tl.sqrt(var + eps)

    gamma = tl.load(gamma_ptr + offs_d, mask=mask_d, other=0.0)
    beta = tl.load(beta_ptr + offs_d, mask=mask_d, other=0.0)
    y = (x - mean[None, :]) * rstd[None, :] * gamma[None, :] + beta[None, :]
    tl.store(out_ptr + offs_n[:, None] * D + offs_d[None, :], y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)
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

        out = torch.empty((N, D), dtype=weight.dtype, device=device)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_D = triton.next_power_of_2(D)

        _emb_bn_kernel[(1,)](x, weight, gamma, beta, out, N, D, eps,
                             BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
        return out
