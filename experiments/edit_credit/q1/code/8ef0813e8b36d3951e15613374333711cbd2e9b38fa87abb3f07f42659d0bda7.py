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
    # GELU, erf form: 0.5 * x * (1 + erf(x / sqrt(2)))
    # (matches F.gelu(x, approximate='none'), i.e. the reference nn.GELU).
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    # fmod via truncated quotient (IEEE fmod): a - b * trunc(a / b).
    # For |a| < b the quotient truncates to 0 -> fmod == a exactly.
    # For b <= |a| < 2b the quotient truncates to +-1 -> fmod == a - sign(a)*b.
    # GELU(|x|) < 3 for essentially all inputs, so the result is the GELU.
    small = tl.abs(gelu) < mod
    q = tl.where(small, 0.0, tl.math.floor(tl.where(small, 0.0, gelu) / mod))
    result = tl.where(small, gelu, gelu - mod * q)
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
