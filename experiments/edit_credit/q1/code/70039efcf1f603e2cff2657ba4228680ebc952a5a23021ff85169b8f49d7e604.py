import math

import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_erf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    block_end = tl.minimum(block_start + BLOCK_SIZE, n_elements)
    for off in range(block_start, block_end, BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        y = tl.log(1.0 + x)
        # Abramowitz & Stegun 7.1.26 polynomial approximation of erf
        sign = tl.where(y < 0, -1.0, 1.0)
        a = tl.abs(y)
        t = 1.0 / (1.0 + 0.3275911 * a)
        p = 1.061405429
        p = p * t - 0.055939960
        p = p * t + 0.150248098
        p = p * t - 0.013361399
        p = p * t + 0.000345277
        p = p * t
        y = sign * (1.0 - p * tl.exp(-a * a))
        tl.store(out_ptr + off, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _log1p_erf_kernel[(256,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
