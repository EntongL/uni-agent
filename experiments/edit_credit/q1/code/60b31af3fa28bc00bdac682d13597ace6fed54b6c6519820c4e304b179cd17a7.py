import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import math as math_tl


@triton.jit
def _log1p_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for off in range(block_start, n_elements, npg * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        ax = tl.abs(x)
        # log1p(x) in float64. For |x| < 0.5 use tl.log1p (exact float64 log1p,
        # matching torch.log1p). For |x| >= 0.5 use the identity
        # log1p(x) = log(x) + log(1 + 1/x); 1/x in (-1, -0.5] so the second
        # log is well-conditioned. math.log operates on float64 inputs.
        lp = tl.where(
            ax < 0.5,
            tl.log1p(x),
            math_tl.log(x) + math_tl.log(1.0 + 1.0 / x),
        )
        # cos of a float64 value -> float64, matching torch.cos on float64.
        y = math_tl.cos(lp)
        tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (256,)
        _log1p_cos_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
