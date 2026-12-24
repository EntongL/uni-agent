import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(X, OUT, D, scale,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    Dv = tl.arange(0, BLOCK_D)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    # Pass 1: exp-sum over all n
    s_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    for n0 in range(0, D, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        xq = tl.load(X + pid_b * D * D + offs_m[:, None] * D + Dv[None, :])
        xk = tl.load(X + pid_b * D * D + offs_n[:, None] * D + Dv[None, :])
        sc = tl.dot(xq, tl.trans(xk)) * scale
        s_sum += tl.sum(tl.exp(sc), axis=1)

    # Pass 2: weighted sum of value rows
    out = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    for n0 in range(0, D, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        xq = tl.load(X + pid_b * D * D + offs_m[:, None] * D + Dv[None, :])
        xk = tl.load(X + pid_b * D * D + offs_n[:, None] * D + Dv[None, :])
        sc = tl.dot(xq, tl.trans(xk)) * scale
        w = tl.exp(sc) / s_sum[:, None]
        xv = tl.load(X + pid_b * D * D + offs_n[:, None] * D + Dv[None, :])
        out += tl.dot(w, xv)

    tl.store(OUT + pid_b * D * D + offs_m[:, None] * D + Dv[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, D = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        scale = float(self.scaling_factor)
        BM = 16
        grid = (triton.cdiv(D, BM), B)
        _sdpa_kernel[grid](x, out, D, scale, BLOCK_M=BM, BLOCK_N=32, BLOCK_D=D)
        return out
