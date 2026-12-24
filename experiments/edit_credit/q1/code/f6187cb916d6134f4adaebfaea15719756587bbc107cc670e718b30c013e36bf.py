import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_silu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    t = tl.math.tanh(x)
    silu = t * tl.sigmoid(t)
    tl.store(out_ptr + offs, silu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_silu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
