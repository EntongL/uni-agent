import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_silu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    # exact GELU (approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * xf * (1.0 + tl.math.erf(xf * 0.7071067811865476))
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu = xf / (1.0 + tl.exp(-xf))
    tl.store(OUT + offs, gelu + silu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
