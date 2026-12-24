import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(X, Out, N, M, eps, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask = mask_m[:, None] & (offs_n[None, :] < M)
    x = tl.load(X + offs_m[:, None] * M + offs_n[None, :], mask=mask, other=0.0)
    ssq = tl.sum(x * x, axis=1)
    y = x / tl.sqrt(ssq + eps)[:, None]
    ysq = tl.sum(y * y, axis=1)
    out = tl.math.rsqrt(ysq + eps)
    tl.store(Out + offs_m, out, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.shape[1]
        out = torch.empty(N, 1, device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(M)
        BLOCK_M = 32
        grid = (triton.cdiv(N, BLOCK_M),)
        _normalize_rsqrt_kernel[grid](
            x, out, N, M, 1e-12,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
