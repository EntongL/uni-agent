import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_multiply_kernel(x_ptr, out_ptr, multiplier, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    result = sign * multiplier
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_multiply_kernel[grid](
            x, out, self.multiplier, n_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
