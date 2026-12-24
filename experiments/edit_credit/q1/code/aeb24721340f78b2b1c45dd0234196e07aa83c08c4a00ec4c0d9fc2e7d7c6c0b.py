import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(X, W, Out, clamp_min, clamp_max, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m, mask=mask_m, other=0.0)
    cmin = tl.full((), clamp_min, dtype=tl.float32)
    cmax = tl.full((), clamp_max, dtype=tl.float32)
    xc = tl.minimum(tl.maximum(x, cmin), cmax)
    idx = xc.to(tl.int64)

    base = W + idx[:, None] * N
    acc = tl.load(base + offs_n[None, :], mask=mask, other=0.0)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        N = self.embedding_dim
        W = self.embedding.weight
        out = torch.empty((M, N), dtype=W.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _clamp_gather_kernel[grid](x, W, out, self.clamp_min, self.clamp_max, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
