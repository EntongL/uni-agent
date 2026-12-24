import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_normalize_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X is the squeezed tensor of shape (M, N). Normalize along dim=0 (size M).
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    y = x / norm
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], y,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.squeeze(x)
        out = torch.empty_like(x)
        m, n = x.shape
        BLOCK_M = triton.next_power_of_2(m)
        BLOCK_N = 32
        grid = (triton.cdiv(n, BLOCK_N),)
        _squeeze_normalize_kernel[grid](x, out, m, n,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
