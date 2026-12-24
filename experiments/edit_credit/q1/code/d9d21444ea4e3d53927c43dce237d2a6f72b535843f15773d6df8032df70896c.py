import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _remainder_tanh_kernel(x_ptr, out_ptr, n_elements, denominator, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.remainder: result has sign of divisor (denominator > 0 here)
    # r = x - denominator * floor(x / denominator)
    q = tl.floor(x / denominator)
    r = x - denominator * q
    y = tl.math.tanh(r)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _remainder_tanh_kernel[grid](x, out, n_elements, self.denominator, BLOCK=BLOCK)
        return out
