import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(x_ptr, out_ptr, factor_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    f = tl.load(factor_ptr)
    c = tl.cos(x.to(tl.float64)).to(tl.float32)
    q = tl.floor(c / f)
    r = c - q * f
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        factor = torch.tensor([self.factor], dtype=torch.float32)
        _cos_fmod_kernel[grid](x, out, factor, n_elements, BLOCK=BLOCK)
        return out
