import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_minmax_kernel(x_ptr, mn_ptr, mx_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # tanh(x) = (e^x - e^-x) / (e^x + e^-x); use 2x/(e^2x+1) form for stability
    ex = tl.exp(2.0 * x)
    tanh_x = (ex - 1.0) / (ex + 1.0)
    mn = tl.min(tl.where(mask, tanh_x, float("inf")))
    mx = tl.max(tl.where(mask, tanh_x, float("-inf")))
    tl.store(mn_ptr, mn)
    tl.store(mx_ptr, mx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        dev = x.device
        mn = torch.empty(1, dtype=x.dtype, device=dev)
        mx = torch.empty(1, dtype=x.dtype, device=dev)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _tanh_minmax_kernel[grid](x, mn, mx, numel, BLOCK_SIZE=BLOCK_SIZE)
        return torch.median(torch.cat([mn, mx]))
