import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log10_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # SiLU(x) = x * sigmoid(x)
    silu_x = x * tl.sigmoid(x)
    # log10(silu_x) = ln(silu_x) * log10(e)
    res = tl.log(silu_x) * 0.4342944819032518
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_log10_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
