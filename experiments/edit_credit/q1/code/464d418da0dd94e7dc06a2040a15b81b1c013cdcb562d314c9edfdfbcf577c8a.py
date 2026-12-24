import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    v = x * x
    z = v * 0.70710678118654752440
    # erf computed with the device intrinsic; the trailing *1.0 keeps the 1+erf add-mul from
    # being folded into a fast-math FMA, matching the CPU fp32 golden (nn.GELU -> F.gelu -> erf).
    cdf = 0.5 * ((1.0 + tl.erf(z)) * 1.0)
    out = v * cdf
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
