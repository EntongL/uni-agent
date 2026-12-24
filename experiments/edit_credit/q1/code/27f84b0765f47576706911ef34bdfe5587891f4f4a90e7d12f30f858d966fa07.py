import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_multiply_kernel(x_ptr, out_ptr, n_elements, clamp_min, clamp_max, multiply_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    y = x * multiply_factor
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, multiply_factor):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.multiply_factor = multiply_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clamp_multiply_kernel[grid](
            x, out, n_elements,
            self.clamp_min, self.clamp_max, self.multiply_factor,
            BLOCK=BLOCK,
        )
        return out
