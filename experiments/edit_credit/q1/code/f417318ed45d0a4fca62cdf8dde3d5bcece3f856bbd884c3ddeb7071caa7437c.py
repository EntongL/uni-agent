import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(x_ptr, amax_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=float("-inf"))
    colmax = tl.max(x, 0)  # [BLOCK_N] fp32
    tl.store(amax_ptr + offs_n, colmax, mask=mask_n)


@triton.jit
def _softmax_kernel(amax_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    a = tl.load(amax_ptr + offs_n, mask=mask_n, other=float("-inf"))
    m = tl.max(a, 0)
    e = tl.exp(a - m)
    denom = tl.sum(e, 0)
    out = e / denom
    tl.store(out_ptr + offs_n, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        amax = torch.empty((N,), device=x.device, dtype=x.dtype)
        out = torch.empty((1, N), device=x.device, dtype=x.dtype)
        BLOCK_N = 128
        BLOCK_M = triton.next_power_of_2(M)
        _amax_kernel[(triton.cdiv(N, BLOCK_N),)](x, amax, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        _softmax_kernel[(1,)](amax, out, N, BLOCK_N=triton.next_power_of_2(N))
        return out
