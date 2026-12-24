import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(X, Y, Out,
                         M, N,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x_ptr = X + offs_m[:, None] * N + offs_n[None, :]
    y_ptr = Y + offs_m[:, None] * N + offs_n[None, :]

    x = tl.load(x_ptr, mask=x_mask, other=0.0)
    y = tl.load(y_ptr, mask=y_mask, other=0.0)

    xy = tl.sum(x * y, axis=1)
    xx = tl.sum(x * x, axis=1)
    yy = tl.sum(y * y, axis=1)

    denom = tl.sqrt(xx) * tl.sqrt(yy)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = xy / denom
    sim = tl.clamp(sim, 0.0, 1.0)

    out_ptr = Out + offs_m
    tl.store(out_ptr, sim, mask=(offs_m < M))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M),)
        _cosine_clamp_kernel[grid](x, y, out, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


embedding_dim = 128
