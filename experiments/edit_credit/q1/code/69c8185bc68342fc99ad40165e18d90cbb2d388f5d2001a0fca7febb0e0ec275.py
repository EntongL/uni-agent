import math

import torch
import triton
import triton.language as tl


HALF_PI = math.acos(0.0)


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, min_value, N, half_pi, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    # acos(x) = pi/2 - asin(x); guard asin domain to [-1,1]
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    a = half_pi - tl.asin(xc)
    r = tl.maximum(a, min_value)
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, HALF_PI, BLOCK_SIZE=BLOCK_SIZE)
        return out
