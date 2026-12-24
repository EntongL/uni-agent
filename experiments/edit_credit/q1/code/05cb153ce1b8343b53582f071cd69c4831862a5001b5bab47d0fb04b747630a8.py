import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_eq_kernel(x_ptr, out_ptr, threshold, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(x)
    silu = x * e / (1.0 + e)
    eq = (x == threshold).to(silu.dtype)
    out = silu * eq
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_eq_kernel[grid](xflat, oflat, self.threshold, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
