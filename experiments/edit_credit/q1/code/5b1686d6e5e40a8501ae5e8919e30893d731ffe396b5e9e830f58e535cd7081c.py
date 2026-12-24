import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU: match PyTorch exactly
    # PyTorch: out = 0.5 * x * (1 + erf(x * 0.70710677))
    # Use float32 literal for 1/sqrt(2)
    SQRT1_2 = 0.70710677
    inner = x * SQRT1_2
    e = tl.math.erf(inner)
    y = 0.5 * x * (1.0 + e)
    # fmod
    ym = y / mod
    trunc_ym = tl.where(ym >= 0, tl.math.floor(ym), tl.math.ceil(ym))
    res = y - trunc_ym * mod
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_fmod_kernel[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
