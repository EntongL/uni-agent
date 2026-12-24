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

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]

    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N
    mask = mask_m & mask_n

    x = tl.load(x_ptrs, mask=mask, other=0.0)
    y = tl.load(y_ptrs, mask=mask, other=0.0)

    xf = x.to(tl.float32)
    yf = y.to(tl.float32)

    dot = tl.sum(xf * yf, axis=1)
    nx = tl.sqrt(tl.sum(xf * xf, axis=1))
    ny = tl.sqrt(tl.sum(yf * yf, axis=1))

    denom = nx * ny
    # avoid div by zero
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom

    sim = tl.maximum(sim, 0.0)
    sim = tl.minimum(sim, 1.0)

    out_ptrs = Out + offs_m
    tl.store(out_ptrs, sim.to(Out.dtype.element_ty), mask=offs_m < M)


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
