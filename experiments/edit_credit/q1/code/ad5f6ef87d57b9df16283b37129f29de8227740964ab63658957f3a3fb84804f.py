import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _diagnostic_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # exact tanh(x) from exp
    e2 = tl.exp(2.0 * x)
    tanhx = (e2 - 1.0) / (e2 + 1.0)
    # hs(tanh(x)) = clamp(0.2*tanh(x) + 0.5, 0, 1)
    y = 0.2 * tanhx + 0.5
    y = tl.maximum(y, 0.0)
    y = tl.minimum(y, 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _diagnostic_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
