import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rem_tanh_kernel(X, OUT, denominator, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_off < n_elements
    x = tl.load(X + block_off, mask=mask)
    # torch.remainder(x, d) = x - d * floor(x / d)
    xr = x - denominator * tl.floor(x / denominator)
    y = tl.math.tanh(xr)
    tl.store(OUT + block_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rem_tanh_kernel[grid](x, out, self.denominator, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
