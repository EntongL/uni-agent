import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, mod, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (erf formulation, matches nn.GELU)
    sqrt_half = tl.math.sqrt(0.5)
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * sqrt_half))
    # fmod (truncated quotient, IEEE fmod): a - b * trunc(a / b)
    result = gelu - mod * tl.math.trunc(gelu / mod)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_fmod_kernel[grid](x, out, self.mod, n_elements, BLOCK=BLOCK)
        return out
