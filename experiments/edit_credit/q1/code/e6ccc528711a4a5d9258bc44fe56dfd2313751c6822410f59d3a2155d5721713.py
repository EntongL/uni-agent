import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # pow(x, 2) then abs -> x^2 (always non-negative)
    x2 = x * x
    res = tl.abs(x2)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_abs_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
