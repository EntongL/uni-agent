import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_silu_kernel(X1, X2, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x1 = tl.load(X1 + offsets, mask=mask)
    x2 = tl.load(X2 + offsets, mask=mask)
    m = tl.minimum(x1, x2)
    # silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
    res = m / (1.0 + tl.exp(-m))
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        out = torch.empty_like(x1)
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        outc = out.contiguous()
        n_elements = outc.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_silu_kernel[grid](x1c, x2c, outc, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
