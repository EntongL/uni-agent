import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_exp_kernel(x_ptr, out_ptr, divisor, exponential_base, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.exp((x / divisor) * exponential_base)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, exponential_base):
        super().__init__()
        self.divisor = divisor
        self.exponential_base = exponential_base

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _div_exp_kernel[grid](
            x, out,
            self.divisor, self.exponential_base,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
