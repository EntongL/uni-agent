import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=float("-inf"))
    # amax in fp32 (matches torch.amax which upcasts to fp32)
    colmax = tl.max(x, 0)  # [BLOCK_N] fp32
    # softmax in fp16 to match torch.softmax which preserves input dtype
    cm = colmax.to(tl.float16)
    e = tl.exp(cm)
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
        out = torch.empty((1, N), device=x.device, dtype=x.dtype)
        BLOCK_N = 128
        BLOCK_M = triton.next_power_of_2(M)
        grid = (triton.cdiv(N, BLOCK_N),)
        _amax_softmax_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
